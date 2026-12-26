#!/usr/bin/env python3
"""
Universal Direct HuggingFace Safetensors -> FITQ-128 GGUF Multi-GPU Converter
for AmpereXceed-Dense / VoltaXceed-Dense / BlackwellXceed-Dense.

Supports ALL Dense architectures:
  - Google Gemma 4 Dense (`Gemma4ForConditionalGeneration` / `gemma4_unified`: 31B, 12B, E4B, E2B)
  - Google Gemma 2 / 3 Dense (auto-bakes zero-centered `+1.0` RMSNorm offset)
  - Qwen 2.5 / 3 / 3.5 Dense (`Qwen/Qwen3-32B`, `Qwen/Qwen3-0.6B`, abliterated/heretic)
  - Meta Llama 3 / 3.2 / 3.3 / 4 Dense (`Llama-3.3-70B-Instruct`, `Llama-3.2-1B-Instruct`, abliterated)
    with full Llama-3 smoothstep RoPE scaling metadata (`rope.scaling.type="llama3"`) & `rope.is_neox=1`
  - Mistral / Ministral Dense & Meta Muse-Glimmer-1.5-30B
  - Mixed-Tier Sensitivity-Aware FITQ-128 (`--attn-type FITQ_T4 --local-ffn-type FITQ_T3P5 --global-ffn-type FITQ_T4`)
  - Zero-PyTorch / Zero-NumPy multi-GPU streaming directly from BF16/F16/F32 safetensors into `fitq_encoder`.
"""
import argparse
import ctypes
import json
import math
import os
import queue
import struct
import threading
import time
from pathlib import Path

GGML_F32 = 0
GGML_F16 = 1
FITQ_TYPES = {
    "FITQ_T2":   (58, 34),
    "FITQ_T2P5": (59, 42),
    "FITQ_T3":   (60, 50),
    "FITQ_T3P5": (61, 58),
    "FITQ_T4":   (62, 66),
    "FITQ_T5":   (63, 82),
}

# GGUF v3 value type tags
VT_UINT32 = 4
VT_INT32 = 5
VT_FLOAT32 = 6
VT_BOOL = 7
VT_STRING = 8
VT_ARRAY = 9


def align_up(x: int, a: int = 32) -> int:
    return (x + a - 1) & ~(a - 1)


def write_str(f, s: str):
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def write_kv(f, key: str, vtype: int, payload: bytes):
    write_str(f, key)
    f.write(struct.pack("<I", vtype))
    f.write(payload)


def kv_str(key: str, val: str):
    b = val.encode("utf-8")
    return (key, VT_STRING, struct.pack("<Q", len(b)) + b)


def kv_u32(key: str, val: int):
    return (key, VT_UINT32, struct.pack("<I", int(val)))


def kv_f32(key: str, val: float):
    return (key, VT_FLOAT32, struct.pack("<f", float(val)))


def kv_bool(key: str, val: bool):
    return (key, VT_BOOL, struct.pack("<B", 1 if val else 0))


def kv_arr_str(key: str, items: list[str]):
    buf = bytearray(struct.pack("<IQ", VT_STRING, len(items)))
    for s in items:
        b = s.encode("utf-8")
        buf += struct.pack("<Q", len(b))
        buf += b
    return (key, VT_ARRAY, bytes(buf))


def kv_arr_i32(key: str, items: list[int]):
    buf = bytearray(struct.pack("<IQ", VT_INT32, len(items)))
    buf += struct.pack(f"<{len(items)}i", *items)
    return (key, VT_ARRAY, bytes(buf))


def kv_arr_f32(key: str, items: list[float]):
    buf = bytearray(struct.pack("<IQ", VT_FLOAT32, len(items)))
    buf += struct.pack(f"<{len(items)}f", *[float(x) for x in items])
    return (key, VT_ARRAY, bytes(buf))


def fp16_bytes_to_f32_bytes(raw: bytes, n: int) -> bytes:
    u16s = struct.unpack_from(f"<{n}H", raw)
    out = []
    for h in u16s:
        s = (h >> 15) << 31
        e = (h >> 10) & 0x1F
        m = h & 0x3FF
        if e == 31:
            u = s | 0x7F800000 | (m << 13)
        elif e != 0:
            u = s | ((e + 112) << 23) | (m << 13)
        elif m == 0:
            u = s
        else:
            e = 113
            while (m & 0x400) == 0:
                m <<= 1
                e -= 1
            u = s | (e << 23) | ((m & 0x3FF) << 13)
        out.append(u)
    return struct.pack(f"<{n}I", *out)


def bf16_bytes_to_f32_bytes(raw: bytes, n: int) -> bytes:
    u16s = struct.unpack_from(f"<{n}H", raw)
    return struct.pack(f"<{n}I", *(u << 16 for u in u16s))


def add_unit_offset_f32_bytes(f32_bytes: bytes, n: int) -> bytes:
    vals = struct.unpack_from(f"<{n}f", f32_bytes)
    return struct.pack(f"<{n}f", *(1.0 + v for v in vals))


def pwrite_all(fd: int, data: memoryview | bytes | bytearray, offset: int, write_lock: threading.Lock, f_obj):
    mv = memoryview(data)
    if hasattr(os, "pwrite"):
        written = 0
        total = len(mv)
        while written < total:
            n = os.pwrite(fd, mv[written:], offset + written)
            if n <= 0:
                raise IOError(f"Short pwrite at offset {offset + written}")
            written += n
    else:
        with write_lock:
            f_obj.seek(offset)
            f_obj.write(mv)


def load_encoder_dll(dll_path: str):
    lib = ctypes.CDLL(dll_path)
    lib.fitq128_encode_bf16.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
    ]
    lib.fitq128_encode_bf16.restype = ctypes.c_int

    lib.fitq128_encode_f32.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
    ]
    lib.fitq128_encode_f32.restype = ctypes.c_int
    return lib


def load_safetensors_headers(model_dir: Path):
    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.exists():
        wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        shard_names = sorted(set(wmap.values()))
    else:
        single = model_dir / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"No safetensors found in {model_dir}")
        shard_names = ["model.safetensors"]
        wmap = None

    tensors = {}
    for sname in shard_names:
        spath = model_dir / sname
        with open(spath, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            if wmap is None or wmap.get(k) == sname:
                tensors[k] = (
                    spath,
                    base + meta["data_offsets"][0],
                    base + meta["data_offsets"][1],
                    meta["dtype"],
                    meta["shape"],
                )
    return tensors


def detect_dense_arch(cfg_raw: dict, tcfg: dict) -> str:
    raw_mt = str(cfg_raw.get("model_type", tcfg.get("model_type", ""))).lower()
    if "muse_glimmer" in raw_mt or "muse-glimmer" in raw_mt:
        return "muse_glimmer"
    if "gemma4" in raw_mt:
        return "gemma4"
    if "gemma3" in raw_mt:
        return "gemma3"
    if "gemma2" in raw_mt:
        return "gemma2"
    if "qwen3" in raw_mt:
        return "qwen3"
    if "qwen2" in raw_mt or "qwen" in raw_mt:
        return "qwen2"
    if "mistral" in raw_mt or "ministral" in raw_mt:
        return "mistral"
    return "llama"


def _extract_tok_id(val, default: int) -> int:
    if val is None:
        return default
    if isinstance(val, list):
        return int(val[0]) if val else default
    return int(val)


def build_tokenizer_kvs(model_dir: Path, tcfg: dict, arch: str, cfg_raw: dict | None = None):
    tok_json = model_dir / "tokenizer.json"
    if not tok_json.exists():
        raise FileNotFoundError(f"Missing {tok_json}")
    print(f"[Tokenizer] Loading {tok_json} ...", flush=True)
    tj = json.loads(tok_json.read_text(encoding="utf-8"))
    tok_cfg = {}
    tok_cfg_path = model_dir / "tokenizer_config.json"
    if tok_cfg_path.exists():
        try:
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        except Exception:
            tok_cfg = {}

    m = tj["model"]
    vocab_obj = m["vocab"]
    added = tj.get("added_tokens", [])

    max_id = -1
    if isinstance(vocab_obj, dict):
        for _, tid in vocab_obj.items():
            if tid > max_id:
                max_id = tid
    else:
        max_id = len(vocab_obj) - 1
    for a in added:
        if a["id"] > max_id:
            max_id = a["id"]
    vocab_size = max(max_id + 1, int(tcfg.get("vocab_size", 0)))

    tokens = [f"<unused_pad_{i}>" for i in range(vocab_size)]
    ttypes = [1] * vocab_size  # 1 = normal, 3 = control/special, 4 = user_defined, 6 = byte

    if isinstance(vocab_obj, dict):
        for tok_str, tid in vocab_obj.items():
            tokens[tid] = tok_str
            if len(tok_str) == 6 and tok_str.startswith("<0x") and tok_str.endswith(">"):
                ttypes[tid] = 6
    else:
        for tid, entry in enumerate(vocab_obj):
            tok_str = entry[0] if isinstance(entry, list) else entry
            tokens[tid] = tok_str
            if len(tok_str) == 6 and tok_str.startswith("<0x") and tok_str.endswith(">"):
                ttypes[tid] = 6

    for a in added:
        tid = int(a["id"])
        tokens[tid] = a["content"]
        ttypes[tid] = 3 if a.get("special", False) else 4

    merges_raw = m.get("merges", [])
    merges = []
    for item in merges_raw:
        if isinstance(item, list):
            merges.append(f"{item[0]} {item[1]}")
        else:
            merges.append(str(item))

    # Determine SentencePiece ("llama") vs GPT-2 Byte-BPE ("gpt2")
    is_gemma = arch.startswith("gemma")
    is_qwen = arch.startswith("qwen")
    is_llama = (arch == "llama")
    is_muse = (arch == "muse_glimmer")

    decoder_str = json.dumps(tj.get("decoder") or {})
    pre_str = json.dumps(tj.get("pre_tokenizer") or {})
    norm_str = json.dumps(tj.get("normalizer") or {})
    is_byte_level = ("ByteLevel" in decoder_str) or ("ByteLevel" in pre_str)
    uses_spm_space = is_gemma or ((not is_byte_level) and ("\u2581" in norm_str or "Metaspace" in pre_str))
    ggml_tok_model = "llama" if uses_spm_space else "gpt2"

    cfg_raw = cfg_raw or {}
    eos_raw = tcfg.get("eos_token_id", cfg_raw.get("eos_token_id", 1))
    bos_raw = tcfg.get("bos_token_id", cfg_raw.get("bos_token_id", 2 if is_gemma else (128000 if is_llama else 1)))
    pad_raw = tcfg.get("pad_token_id", cfg_raw.get("pad_token_id", 0))
    eos_id = _extract_tok_id(eos_raw, 1)
    bos_id = _extract_tok_id(bos_raw, 2 if is_gemma else 1)
    pad_id = _extract_tok_id(pad_raw, 0)

    # Detect add_bos_token accurately per family (Gemma / Llama-3 / Muse -> True; Qwen -> False)
    if "add_bos_token" in tok_cfg and tok_cfg["add_bos_token"] is not None:
        add_bos = bool(tok_cfg["add_bos_token"])
    elif is_qwen:
        add_bos = False
    elif is_gemma or is_llama or is_muse:
        add_bos = True
    else:
        pp_str = json.dumps(tj.get("post_processor") or {})
        add_bos = "SpecialToken" in pp_str

    add_space_prefix = False
    pt = tj.get("pre_tokenizer") or {}
    if isinstance(pt, dict) and pt.get("type") == "Metaspace":
        add_space_prefix = bool(pt.get("add_prefix_space", False))

    kvs = [
        kv_str("tokenizer.ggml.model", ggml_tok_model),
        kv_arr_str("tokenizer.ggml.tokens", tokens),
        kv_arr_i32("tokenizer.ggml.token_type", ttypes),
        kv_u32("tokenizer.ggml.bos_token_id", bos_id),
        kv_u32("tokenizer.ggml.eos_token_id", eos_id),
        kv_u32("tokenizer.ggml.padding_token_id", pad_id),
        kv_u32("tokenizer.ggml.unknown_token_id", 3 if is_gemma else pad_id),
        kv_bool("tokenizer.ggml.add_bos_token", add_bos),
        kv_bool("tokenizer.ggml.add_space_prefix", add_space_prefix),
    ]
    if merges:
        kvs.append(kv_arr_str("tokenizer.ggml.merges", merges))
    chat_tmpl = tok_cfg.get("chat_template")
    if not isinstance(chat_tmpl, str) or not chat_tmpl.strip():
        jinja_path = model_dir / "chat_template.jinja"
        if jinja_path.exists():
            chat_tmpl = jinja_path.read_text(encoding="utf-8")
    if isinstance(chat_tmpl, str) and chat_tmpl.strip():
        kvs.append(kv_str("tokenizer.chat_template", chat_tmpl))
    print(
        f"[Tokenizer] Ready: model={ggml_tok_model}, vocab={len(tokens)}, merges={len(merges)}, "
        f"bos={bos_id} (add_bos={add_bos}), eos={eos_id}",
        flush=True,
    )
    return kvs


def build_dense_model_kvs(model_dir: Path, cfg_raw: dict, tcfg: dict, arch: str, display_name: str | None = None):
    n_layer = int(tcfg["num_hidden_layers"])
    n_embd = int(tcfg["hidden_size"])
    n_ff = int(tcfg["intermediate_size"])
    n_head = int(tcfg["num_attention_heads"])
    n_head_kv = int(tcfg.get("num_key_value_heads", n_head))
    head_dim = int(tcfg.get("head_dim", n_embd // n_head))
    ctx_len = int(tcfg.get("max_position_embeddings", 32768))
    rms_eps = float(tcfg.get("rms_norm_eps", 1e-5 if arch in ("llama", "muse_glimmer") else 1e-6))
    softcap = float(tcfg.get("final_logit_softcapping") or 0.0)
    attn_softcap = float(tcfg.get("attn_logit_softcapping") or 0.0)
    use_swa_flag = tcfg.get("use_sliding_window", True)
    swa_win = 0 if (use_swa_flag is False) else int(tcfg.get("sliding_window") or 0)
    layer_types = tcfg.get("layer_types") or []

    rope_params = tcfg.get("rope_parameters") or {}
    rope_scaling = tcfg.get("rope_scaling") or {}
    if isinstance(rope_params, dict) and "full_attention" in rope_params:
        rope_global = float(rope_params["full_attention"].get("rope_theta", 1000000.0))
        rope_prop = float(rope_params["full_attention"].get("partial_rotary_factor", 0.25))
        rope_local = float(rope_params.get("sliding_attention", {}).get("rope_theta", 10000.0))
    elif isinstance(rope_params, dict) and "rope_theta" in rope_params:
        rope_global = float(rope_params.get("rope_theta", 10000.0))
        rope_local = float(tcfg.get("rope_local_base_freq", rope_global))
        rope_prop = 1.0
    else:
        rope_global = float(tcfg.get("rope_theta", 500000.0 if arch == "muse_glimmer" else 10000.0))
        rope_local = float(tcfg.get("rope_local_base_freq", rope_global))
        rope_prop = 1.0

    # Detect Llama-3 / YaRN / Linear RoPE scaling from `rope_scaling` or `rope_parameters`
    rs_src = None
    rs_type = ""
    rs_cands = [rope_scaling, rope_params]
    if isinstance(rope_params, dict) and isinstance(rope_params.get("full_attention"), dict):
        rs_cands.append(rope_params["full_attention"])
    for cand in rs_cands:
        if isinstance(cand, dict):
            rt = str(cand.get("rope_type", cand.get("type", ""))).lower()
            if rt in ("llama3", "yarn", "linear"):
                rs_src = cand
                rs_type = rt
                break

    kvs = [
        kv_str("general.architecture", arch),
        kv_str("general.name", display_name or model_dir.name),
        kv_u32(f"{arch}.block_count", n_layer),
        kv_u32(f"{arch}.embedding_length", n_embd),
        kv_u32(f"{arch}.feed_forward_length", n_ff),
        kv_u32(f"{arch}.context_length", ctx_len),
        kv_u32(f"{arch}.attention.head_count", n_head),
        kv_u32(f"{arch}.attention.head_count_kv", n_head_kv),
        kv_u32(f"{arch}.attention.key_length", head_dim),
        kv_f32(f"{arch}.attention.layer_norm_rms_epsilon", rms_eps),
        # HF safetensors store Q/K weights in NeoX half-split order without Meta interleaved permutation!
        kv_u32(f"{arch}.rope.is_neox", 1),
    ]

    if arch == "muse_glimmer":
        if not layer_types:
            layer_types = ["full_attention" if (l % 4 == 3) else "sliding_attention" for l in range(n_layer)]
        layer_rope_theta = [
            float(x) for x in tcfg.get(
                "layer_rope_theta",
                [0.0 if layer_types[l] == "full_attention" else rope_global for l in range(n_layer)],
            )
        ]
        swa_pattern = [0 if layer_types[l] == "full_attention" else swa_win for l in range(n_layer)]
        kvs.extend([
            kv_f32(f"{arch}.attention.post_norm_rms_epsilon", float(tcfg.get("post_norm_eps", 1e-8))),
            kv_f32(f"{arch}.attention.qk_scale_factor", float(tcfg.get("qk_scale_factor", 3.87))),
            kv_u32(f"{arch}.attention.sliding_window", swa_win),
            kv_arr_i32(f"{arch}.attention.sliding_window_pattern", swa_pattern),
            kv_arr_f32(f"{arch}.rope.freq_base", layer_rope_theta),
            kv_u32(f"{arch}.has_embed_norm", 1),
            kv_f32(f"{arch}.output_multiplier", float(tcfg.get("output_multiplier", 0.19611613513818404))),
        ])
    else:
        kvs.append(kv_f32(f"{arch}.rope.freq_base", rope_global))
        if swa_win > 0:
            kvs.append(kv_u32(f"{arch}.attention.sliding_window", swa_win))
            kvs.append(kv_f32(f"{arch}.rope.freq_base_swa", rope_local))
            if layer_types and len(layer_types) == n_layer:
                swa_pattern = [0 if lt == "full_attention" else swa_win for lt in layer_types]
                kvs.append(kv_arr_i32(f"{arch}.attention.sliding_window_pattern", swa_pattern))
        if rope_prop < 1.0:
            kvs.append(kv_f32(f"{arch}.rope.proportion", rope_prop))
        if arch == "gemma4":
            kvs.append(kv_f32(f"{arch}.attention.scale", 1.0))
        else:
            qpas = tcfg.get("query_pre_attn_scalar")
            if qpas is not None and float(qpas) > 0.0:
                kvs.append(kv_f32(f"{arch}.attention.query_pre_attn_scalar", float(qpas)))

    if softcap > 0.0:
        kvs.append(kv_f32(f"{arch}.final_logit_softcapping", softcap))
    if attn_softcap > 0.0:
        kvs.append(kv_f32(f"{arch}.attn_logit_softcapping", attn_softcap))

    if rs_src is not None:
        def _opt_float(d, keys, default):
            for k in keys:
                val = d.get(k)
                if val is not None:
                    return float(val)
            return float(default)

        def _opt_int(d, keys, default):
            for k in keys:
                val = d.get(k)
                if val is not None:
                    return int(val)
            return int(default)

        if rs_type == "llama3":
            factor = _opt_float(rs_src, ("factor",), 8.0)
            low_f = _opt_float(rs_src, ("low_freq_factor",), 1.0)
            high_f = _opt_float(rs_src, ("high_freq_factor",), 4.0)
            orig_ctx = _opt_int(rs_src, ("original_max_position_embeddings",), 8192)
            kvs.extend([
                kv_str(f"{arch}.rope.scaling.type", "llama3"),
                kv_f32(f"{arch}.rope.scaling.factor", factor),
                kv_f32(f"{arch}.rope.scaling.low_freq_factor", low_f),
                kv_f32(f"{arch}.rope.scaling.high_freq_factor", high_f),
                kv_u32(f"{arch}.rope.scaling.original_context_length", orig_ctx),
            ])
            print(
                f"[RoPE] Llama-3 smoothstep scaling: factor={factor} "
                f"low={low_f} high={high_f} orig_ctx={orig_ctx}",
                flush=True,
            )
        elif rs_type == "yarn":
            def _yarn_get_mscale(scale: float, mscale: float = 1.0) -> float:
                if scale <= 1.0:
                    return 1.0
                return 0.1 * mscale * math.log(scale) + 1.0

            orig_ctx = _opt_int(rs_src, ("original_max_position_embeddings",), ctx_len)
            raw_factor = rs_src.get("factor")
            if raw_factor is not None:
                factor = float(raw_factor)
            elif orig_ctx > 0 and ctx_len > orig_ctx:
                factor = float(ctx_len) / float(orig_ctx)
            else:
                factor = 1.0
            beta_fast = _opt_float(rs_src, ("beta_fast", "yarn_beta_fast"), 32.0)
            beta_slow = _opt_float(rs_src, ("beta_slow", "yarn_beta_slow"), 1.0)

            # Follow HuggingFace Transformers `_compute_yarn_parameters` exact precedence:
            # 1) Explicit `attention_factor` / `attn_factor` takes priority;
            # 2) Otherwise if BOTH `mscale` and `mscale_all_dim` are truthy, compute their ratio;
            # 3) Otherwise use default `_yarn_get_mscale(factor, 1.0)`.
            # Serialize final multiplier in `attn_factor` with `yarn_log_multiplier=0.0` so loader never double-applies log scaling.
            explicit_af = rs_src.get("attention_factor")
            if explicit_af is None:
                explicit_af = rs_src.get("attn_factor")
            if explicit_af is not None:
                eff_attn_factor = float(explicit_af)
            else:
                mscale_val = rs_src.get("mscale")
                mscale_all_dim = rs_src.get("mscale_all_dim")
                if mscale_val and mscale_all_dim:
                    eff_attn_factor = _yarn_get_mscale(factor, float(mscale_val)) / _yarn_get_mscale(
                        factor, float(mscale_all_dim)
                    )
                else:
                    eff_attn_factor = _yarn_get_mscale(factor, 1.0)

            kvs.extend([
                kv_str(f"{arch}.rope.scaling.type", "yarn"),
                kv_f32(f"{arch}.rope.scaling.factor", factor),
                kv_u32(f"{arch}.rope.scaling.original_context_length", orig_ctx),
                kv_f32(f"{arch}.rope.scaling.yarn_beta_fast", beta_fast),
                kv_f32(f"{arch}.rope.scaling.yarn_beta_slow", beta_slow),
                kv_f32(f"{arch}.rope.scaling.attn_factor", eff_attn_factor),
                kv_f32(f"{arch}.rope.scaling.yarn_log_multiplier", 0.0),
            ])
            print(
                f"[RoPE] YaRN scaling: factor={factor} orig_ctx={orig_ctx} "
                f"beta_fast={beta_fast} beta_slow={beta_slow} attn_factor={eff_attn_factor:.5f}",
                flush=True,
            )
        elif rs_type == "linear":
            factor = _opt_float(rs_src, ("factor",), 1.0)
            kvs.extend([
                kv_str(f"{arch}.rope.scaling.type", "linear"),
                kv_f32(f"{arch}.rope.scaling.factor", factor),
                kv_f32(f"{arch}.rope.scale_linear", factor),
            ])
            print(f"[RoPE] Linear scaling: factor={factor}", flush=True)

    return kvs, layer_types


def run_reader_gpu_pipeline(jobs, devices, process_job, max_queue_size=12, out_buf_bytes=0):
    """Shared bounded-queue reader -> multi-GPU worker pipeline with deadlock-free abort on any exception."""
    ready_q = queue.Queue(maxsize=max_queue_size)
    abort_event = threading.Event()
    err_lock = threading.Lock()
    first_error = [None]

    def record_error(ex: BaseException):
        with err_lock:
            if first_error[0] is None:
                first_error[0] = ex
        abort_event.set()

    def put_or_abort(val) -> bool:
        while not abort_event.is_set():
            try:
                ready_q.put(val, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def get_or_abort():
        while not abort_event.is_set():
            try:
                return True, ready_q.get(timeout=0.1)
            except queue.Empty:
                continue
        return False, None

    def reader_worker():
        local_files = {}
        local_pos = {}
        try:
            for item in jobs:
                if abort_event.is_set():
                    break
                spath_s, src_off, in_b, dst_off, idx, p, nb = item
                f = local_files.get(spath_s)
                if f is None:
                    f = open(spath_s, "rb", buffering=32 * 1024 * 1024)
                    local_files[spath_s] = f
                    local_pos[spath_s] = 0
                if local_pos[spath_s] != src_off:
                    f.seek(src_off)
                    local_pos[spath_s] = src_off
                buf = bytearray(in_b)
                mv = memoryview(buf)
                got = 0
                while got < in_b:
                    n = f.readinto(mv[got:])
                    if not n:
                        raise IOError(f"Short read on {p['hf_name']} at {src_off + got}")
                    got += n
                local_pos[spath_s] += in_b
                if not put_or_abort((item, buf)):
                    break
        except BaseException as ex:
            record_error(ex)
        finally:
            for f in local_files.values():
                f.close()
            for _ in devices:
                if not put_or_abort(None):
                    break

    def gpu_worker(gpu_id: int):
        try:
            worker_state = {"out_buf_cache": bytearray(out_buf_bytes) if out_buf_bytes > 0 else bytearray()}
            while True:
                ok, entry = get_or_abort()
                if not ok or entry is None:
                    break
                if abort_event.is_set():
                    break
                item, buf = entry
                process_job(gpu_id, item, buf, worker_state)
        except BaseException as ex:
            record_error(ex)

    rth = threading.Thread(target=reader_worker, daemon=True)
    gths = [threading.Thread(target=gpu_worker, args=(gid,), daemon=True) for gid in devices]
    rth.start()
    for t in gths:
        t.start()
    rth.join()
    for t in gths:
        t.join()

    if first_error[0] is not None:
        raise first_error[0]


def resolve_fitq_ffn_tiers(local_arg: str | None, global_arg: str | None, has_local_layers: bool) -> tuple[str, str]:
    """Resolves (local_ffn, global_ffn) tiers: global-only models inherit explicit `--ffn-type` when `--global-ffn-type` is omitted."""
    eff_local = local_arg if local_arg is not None else "FITQ_T3"
    if global_arg is not None:
        eff_global = global_arg
    elif not has_local_layers and local_arg is not None:
        eff_global = local_arg
    else:
        eff_global = "FITQ_T4"
    return eff_local, eff_global


def main():
    ap = argparse.ArgumentParser(description="Universal Direct HF Safetensors -> FITQ-128 GGUF Multi-GPU Converter")
    ap.add_argument("hf_dir", help="Input HuggingFace checkpoint directory")
    ap.add_argument("out_gguf", help="Output FITQ-128 GGUF path (place on D: or M:, NOT C:!)")
    ap.add_argument("--dll", "--lib", dest="dll", default="", help="Path to fitq_encoder.dll / libfitq_encoder.so")
    ap.add_argument("--attn-type", default="FITQ_T4", choices=list(FITQ_TYPES.keys()))
    ap.add_argument("--local-ffn-type", "--ffn-type", dest="local_ffn_type", default=None, choices=list(FITQ_TYPES.keys()))
    ap.add_argument("--global-ffn-type", default=None, choices=list(FITQ_TYPES.keys()))
    ap.add_argument("--head-type", default="FITQ_T4", choices=list(FITQ_TYPES.keys()))
    ap.add_argument("--embd-type", default="", help="Optional separate FITQ tier for token_embd (defaults to --head-type)")
    ap.add_argument("--name", default="", help="Optional GGUF general.name override")
    ap.add_argument("--devices", default="", help="Comma-separated GPU IDs for parallel encoding (e.g. 0,1,2)")
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()

    devices = [int(x.strip()) for x in args.devices.split(",") if x.strip()] if args.devices.strip() else [args.device]
    if not devices:
        devices = [0]

    model_dir = Path(args.hf_dir)
    out_path = Path(args.out_gguf)
    embd_tier = args.embd_type if args.embd_type else args.head_type

    if not args.dll:
        script_root = Path(__file__).resolve().parents[2]
        for cand in (
            script_root / "build-cuda" / "fitq_encoder.dll",
            script_root / "build-cuda" / "libfitq_encoder.so",
            script_root / "bin" / "libfitq_encoder.so",
            script_root / "bin" / "fitq_encoder.dll",
        ):
            if cand.exists():
                args.dll = str(cand)
                break
    enc_lib = load_encoder_dll(args.dll)

    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg_raw.get("text_config", cfg_raw)
    arch = detect_dense_arch(cfg_raw, tcfg)
    n_layer = int(tcfg["num_hidden_layers"])
    n_head = int(tcfg["num_attention_heads"])
    head_dim = int(tcfg.get("head_dim", int(tcfg["hidden_size"]) // n_head))
    is_muse = (arch == "muse_glimmer")
    # Gemma 2/3 & Muse-Glimmer store zero-centered (1+w) norms; Gemma 4, Qwen, Llama store direct weights!
    centered_layer_norm = arch in ("muse_glimmer", "gemma2", "gemma3")
    centered_final_norm = arch in ("gemma2", "gemma3")

    kvs, layer_types = build_dense_model_kvs(model_dir, cfg_raw, tcfg, arch, display_name=args.name or None)
    kvs.extend(build_tokenizer_kvs(model_dir, tcfg, arch, cfg_raw))

    tensors = load_safetensors_headers(model_dir)
    prefix = "model.language_model." if "model.language_model.embed_tokens.weight" in tensors else "model."

    plan = []

    def add_tensor(hf_name: str, gguf_name: str, target_fitq_name: str | None, centered_norm: bool = False):
        if hf_name not in tensors:
            return False
        spath, d0, d1, dtype, shape = tensors[hf_name]
        if len(shape) == 0:
            gguf_shape = [1]
            n_elems = 1
        elif len(shape) == 1:
            gguf_shape = [int(shape[0])]
            n_elems = int(shape[0])
        elif len(shape) == 2:
            nrows, ncols = int(shape[0]), int(shape[1])
            gguf_shape = [ncols, nrows]
            n_elems = nrows * ncols
        else:
            raise ValueError(f"Unsupported tensor rank for {hf_name}: {shape}")

        if target_fitq_name and len(gguf_shape) == 2 and (gguf_shape[0] % 128 == 0):
            dst_type, blk_bytes = FITQ_TYPES[target_fitq_name]
            dst_nbytes = (n_elems // 128) * blk_bytes
        else:
            dst_type = GGML_F32
            dst_nbytes = n_elems * 4

        plan.append({
            "kind": "file",
            "hf_name": hf_name,
            "gguf_name": gguf_name,
            "spath": spath,
            "d0": d0,
            "d1": d1,
            "dtype": dtype,
            "shape": shape,
            "gguf_shape": gguf_shape,
            "n_elems": n_elems,
            "dst_type": dst_type,
            "dst_type_name": target_fitq_name if dst_type != GGML_F32 else "F32",
            "dst_nbytes": dst_nbytes,
            "centered_norm": centered_norm,
        })
        return True

    def add_synth_f32_vec(gguf_name: str, length: int, fill_val: float):
        plan.append({
            "kind": "synth",
            "hf_name": gguf_name,
            "gguf_name": gguf_name,
            "raw_bytes": struct.pack(f"<{length}f", *([float(fill_val)] * length)),
            "gguf_shape": [length],
            "n_elems": length,
            "dst_type": GGML_F32,
            "dst_type_name": "F32",
            "dst_nbytes": length * 4,
            "centered_norm": False,
        })

    if not add_tensor(prefix + "embed_tokens.weight", "token_embd.weight", embd_tier):
        raise KeyError(f"Missing {prefix}embed_tokens.weight")
    if not add_tensor(prefix + "norm.weight", "output_norm.weight", None, centered_norm=centered_final_norm):
        raise KeyError(f"Missing {prefix}norm.weight")

    tied = bool(tcfg.get("tie_word_embeddings", cfg_raw.get("tie_word_embeddings", False)))
    if not tied:
        head_hf = "lm_head.weight" if "lm_head.weight" in tensors else (prefix + "lm_head.weight")
        if head_hf in tensors:
            add_tensor(head_hf, "output.weight", args.head_type)

    qk_scale = float(tcfg.get("qk_scale_factor", 3.87))
    layer_is_global = []
    for l in range(n_layer):
        lp = f"{prefix}layers.{l}."
        has_v = (lp + "self_attn.v_proj.weight") in tensors
        layer_is_global.append((not has_v) or (l < len(layer_types) and layer_types[l] == "full_attention") or (not layer_types))
    has_local_layers = any(not g for g in layer_is_global)
    eff_local_ffn, eff_global_ffn = resolve_fitq_ffn_tiers(args.local_ffn_type, args.global_ffn_type, has_local_layers)

    for l in range(n_layer):
        lp = f"{prefix}layers.{l}."
        is_global = layer_is_global[l]
        ffn_tier = eff_global_ffn if is_global else eff_local_ffn

        add_tensor(lp + "input_layernorm.weight", f"blk.{l}.attn_norm.weight", None, centered_norm=centered_layer_norm)
        add_tensor(lp + "self_attn.q_proj.weight", f"blk.{l}.attn_q.weight", args.attn_type)
        add_tensor(lp + "self_attn.k_proj.weight", f"blk.{l}.attn_k.weight", args.attn_type)
        add_tensor(lp + "self_attn.v_proj.weight", f"blk.{l}.attn_v.weight", args.attn_type)
        add_tensor(lp + "self_attn.gate_proj.weight", f"blk.{l}.attn_gate.weight", args.attn_type)
        add_tensor(lp + "self_attn.o_proj.weight", f"blk.{l}.attn_output.weight", args.attn_type)
        add_tensor(lp + "self_attn.q_proj.bias", f"blk.{l}.attn_q.bias", None)
        add_tensor(lp + "self_attn.k_proj.bias", f"blk.{l}.attn_k.bias", None)
        add_tensor(lp + "self_attn.v_proj.bias", f"blk.{l}.attn_v.bias", None)
        if not add_tensor(lp + "self_attn.q_norm.weight", f"blk.{l}.attn_q_norm.weight", None, centered_norm=centered_final_norm) and is_muse:
            add_synth_f32_vec(f"blk.{l}.attn_q_norm.weight", head_dim, qk_scale)
        if not add_tensor(lp + "self_attn.k_norm.weight", f"blk.{l}.attn_k_norm.weight", None, centered_norm=centered_final_norm) and is_muse:
            add_synth_f32_vec(f"blk.{l}.attn_k_norm.weight", head_dim, 1.0)

        if (lp + "pre_feedforward_layernorm.weight") in tensors:
            add_tensor(lp + "post_attention_layernorm.weight", f"blk.{l}.post_attention_norm.weight", None, centered_norm=centered_layer_norm)
            add_tensor(lp + "pre_feedforward_layernorm.weight", f"blk.{l}.ffn_norm.weight", None, centered_norm=centered_layer_norm)
        else:
            add_tensor(lp + "post_attention_layernorm.weight", f"blk.{l}.ffn_norm.weight", None, centered_norm=centered_layer_norm)

        add_tensor(lp + "post_feedforward_layernorm.weight", f"blk.{l}.post_ffw_norm.weight", None, centered_norm=centered_layer_norm)
        add_tensor(lp + "layer_scalar", f"blk.{l}.layer_output_scale.weight", None)
        add_tensor(lp + "mlp.gate_proj.weight", f"blk.{l}.ffn_gate.weight", ffn_tier)
        add_tensor(lp + "mlp.up_proj.weight", f"blk.{l}.ffn_up.weight", ffn_tier)
        add_tensor(lp + "mlp.down_proj.weight", f"blk.{l}.ffn_down.weight", ffn_tier)

    cur_off = 0
    for p in plan:
        cur_off = align_up(cur_off, 32)
        p["dst_offset"] = cur_off
        cur_off += p["dst_nbytes"]

    total_est_gib = cur_off / (1024 ** 3)
    print(
        f"[Plan] arch={arch} | {len(plan)} tensors -> {out_path} (~{total_est_gib:.2f} GiB, "
        f"Attn={args.attn_type}, LocalFFN={eff_local_ffn}, GlobalFFN={eff_global_ffn}, "
        f"Head={args.head_type}, Embd={embd_tier}, GPUs={devices})",
        flush=True,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
    t_start = time.time()

    try:
        with open(tmp_path, "wb", buffering=0) as out:
            hdr_buf = bytearray()
            hdr_buf += b"GGUF"
            hdr_buf += struct.pack("<IQQ", 3, len(plan), len(kvs))

            class _BW:
                def write(self, b):
                    hdr_buf.extend(b)

            bw = _BW()
            for k, vt, payload in kvs:
                write_kv(bw, k, vt, payload)
            for p in plan:
                write_str(bw, p["gguf_name"])
                bw.write(struct.pack("<I", len(p["gguf_shape"])))
                for dim in p["gguf_shape"]:
                    bw.write(struct.pack("<Q", dim))
                bw.write(struct.pack("<IQ", p["dst_type"], p["dst_offset"]))

            out.write(hdr_buf)
            data_start = align_up(len(hdr_buf), 32)
            out.truncate(data_start + cur_off)
            fd = out.fileno()
            write_lock = threading.Lock()

            done_init = 0
            for p in plan:
                if p["kind"] == "synth":
                    pwrite_all(fd, p["raw_bytes"], data_start + p["dst_offset"], write_lock, out)
                    done_init += 1

            MAX_BLOCKS_PER_CALL = 262144  # 64 MiB BF16 per GPU batch
            jobs = []
            tensor_rem_chunks = {}
            for idx, p in enumerate(plan):
                if p["kind"] != "file":
                    continue
                raw_len = p["d1"] - p["d0"]
                base_dst = data_start + p["dst_offset"]
                if p["dst_type"] == GGML_F32:
                    tensor_rem_chunks[idx] = 1
                    jobs.append((str(p["spath"]), p["d0"], raw_len, base_dst, idx, p, 0))
                else:
                    dt = p["dtype"]
                    _, blk_bytes = FITQ_TYPES[p["dst_type_name"]]
                    total_blocks = p["n_elems"] // 128
                    elem_bytes = 2 if dt in ("BF16", "F16") else 4
                    done_blocks = 0
                    n_chunks = 0
                    while done_blocks < total_blocks:
                        nb = min(MAX_BLOCKS_PER_CALL, total_blocks - done_blocks)
                        in_b = nb * 128 * elem_bytes
                        src_off = p["d0"] + done_blocks * 128 * elem_bytes
                        dst_off = base_dst + done_blocks * blk_bytes
                        jobs.append((str(p["spath"]), src_off, in_b, dst_off, idx, p, nb))
                        done_blocks += nb
                        n_chunks += 1
                    tensor_rem_chunks[idx] = n_chunks

            jobs.sort(key=lambda j: (j[0], j[1]))
            total_src_bytes = sum(j[2] for j in jobs)
            print(
                f"[Pipeline] {len(jobs)} sequential I/O chunks ({total_src_bytes/(1024**3):.2f} GiB input) "
                f"-> {len(devices)}x FITQ-128 GPU workers {devices}",
                flush=True,
            )

            progress_lock = threading.Lock()
            state = {"done_src_bytes": 0, "done_tensors": done_init, "sqnr_sum": 0.0, "sqnr_cnt": 0}

            def process_fitq_job(gpu_id: int, item, buf, worker_state):
                spath_s, src_off, in_b, dst_off, idx, p, nb = item
                sqnr_val = None

                if p["dst_type"] == GGML_F32:
                    dt = p["dtype"]
                    if dt == "BF16":
                        f32_bytes = bf16_bytes_to_f32_bytes(buf, p["n_elems"])
                    elif dt == "F16":
                        f32_bytes = fp16_bytes_to_f32_bytes(buf, p["n_elems"])
                    elif dt == "F32":
                        f32_bytes = bytes(buf)
                    else:
                        raise ValueError(f"Unsupported norm dtype {dt} on {p['hf_name']}")
                    if p["centered_norm"]:
                        f32_bytes = add_unit_offset_f32_bytes(f32_bytes, p["n_elems"])
                    pwrite_all(fd, f32_bytes, dst_off, write_lock, out)
                else:
                    dt = p["dtype"]
                    _, blk_bytes = FITQ_TYPES[p["dst_type_name"]]
                    out_len = nb * blk_bytes
                    out_buf_cache = worker_state["out_buf_cache"]
                    if len(out_buf_cache) < out_len:
                        out_buf_cache = bytearray(out_len)
                        worker_state["out_buf_cache"] = out_buf_cache
                    last_sqnr = ctypes.c_double(0.0)
                    in_ptr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
                    out_ptr = ctypes.addressof(ctypes.c_char.from_buffer(out_buf_cache))
                    if dt == "BF16":
                        rc = enc_lib.fitq128_encode_bf16(
                            gpu_id, p["dst_type"], ctypes.c_void_p(in_ptr),
                            ctypes.c_int64(nb), ctypes.c_void_p(out_ptr), ctypes.byref(last_sqnr),
                        )
                    elif dt == "F32":
                        rc = enc_lib.fitq128_encode_f32(
                            gpu_id, p["dst_type"], ctypes.c_void_p(in_ptr),
                            ctypes.c_int64(nb), ctypes.c_void_p(out_ptr), ctypes.byref(last_sqnr),
                        )
                    elif dt == "F16":
                        f32_b = bytearray(fp16_bytes_to_f32_bytes(buf, nb * 128))
                        f32_ptr = ctypes.addressof(ctypes.c_char.from_buffer(f32_b))
                        rc = enc_lib.fitq128_encode_f32(
                            gpu_id, p["dst_type"], ctypes.c_void_p(f32_ptr),
                            ctypes.c_int64(nb), ctypes.c_void_p(out_ptr), ctypes.byref(last_sqnr),
                        )
                    else:
                        raise ValueError(f"Unsupported weight dtype {dt} on {p['hf_name']}")
                    if rc != 0:
                        raise RuntimeError(f"fitq128_encode failed on gpu={gpu_id} {p['hf_name']} with rc={rc}")
                    pwrite_all(fd, memoryview(out_buf_cache)[:out_len], dst_off, write_lock, out)
                    sqnr_val = last_sqnr.value

                with progress_lock:
                    state["done_src_bytes"] += in_b
                    if sqnr_val is not None:
                        state["sqnr_sum"] += sqnr_val
                        state["sqnr_cnt"] += 1
                    tensor_rem_chunks[idx] -= 1
                    if tensor_rem_chunks[idx] == 0:
                        state["done_tensors"] += 1
                        dt_n = state["done_tensors"]
                        if sqnr_val is not None and (
                            dt_n % 25 == 0
                            or p["gguf_name"] in ("token_embd.weight", "output.weight")
                            or dt_n == len(plan)
                        ):
                            el = max(0.001, time.time() - t_start)
                            pct = 100.0 * state["done_src_bytes"] / max(1, total_src_bytes)
                            mbs = (state["done_src_bytes"] / 1e6) / el
                            eta = max(0.0, (total_src_bytes - state["done_src_bytes"]) / 1e6 / max(0.1, mbs))
                            print(
                                f" [{dt_n:4d}/{len(plan):4d} | {pct:5.1f}%] gpu{gpu_id} {p['gguf_name']:<32s} "
                                f"-> {p['dst_type_name']:<9s} (SQNR={sqnr_val:5.2f} dB | "
                                f"{mbs:5.1f} MB/s | ETA={eta:4.0f}s)",
                                flush=True,
                            )

            run_reader_gpu_pipeline(
                jobs,
                devices,
                process_fitq_job,
                max_queue_size=max(12, len(devices) * 3),
                out_buf_bytes=MAX_BLOCKS_PER_CALL * 82,
            )
            os.fsync(fd)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    total_s = time.time() - t_start
    final_gib = out_path.stat().st_size / (1024 ** 3)
    avg_sqnr = state["sqnr_sum"] / max(1, state["sqnr_cnt"])
    print(f"[DONE] Saved {out_path} ({final_gib:.2f} GiB, mean SQNR={avg_sqnr:.2f} dB) in {total_s:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
