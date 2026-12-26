#!/usr/bin/env python3
"""
Direct HuggingFace `Muse-Glimmer-1.5-30B` Safetensors -> Native Volta `VTQ 1.0` GGUF Multi-GPU Converter
for VoltaXceed-Dense (`vxd`).

Default Recipe (All-`VTQ_T4` `4.125 bpw`, 100% Full-VRAM on a Single 16GB Tesla V100 `sm_70` with DFlash-2 + 32K INT8 KV!):
  - `embed_tokens` (`[202048, 6656]`): `VTQ_T4` (0.65 GiB, kept in Host RAM for O(1) CPU row lookup -> 0.00 GiB VRAM!)
  - `attn_{q,k,v,gate,output}` + `lm_head`: `VTQ_T4` (2.78 GiB VRAM, ~22.4 dB SQNR)
  - `ffn_{gate,up,down}` (52 layers): `VTQ_T4` (9.95 GiB VRAM, ~22.4 dB SQNR, +3.9 dB over FITQ_T3P5!)
  - 4 Centered per-layer RMSNorms (`1.0 + w` baked into FP32) + uncentered final `output_norm` + synthesized QK-Norm
    (`q_norm = 3.87`, `k_norm = 1.0`): 5.4 MiB VRAM
  - Total Target VRAM weights = 12.73 GiB (+ 1.61 GiB DFlash-2 VTQ_T4 + 0.26 GiB 32K KV + 0.26 GiB workspace = 14.86 GiB / 15.51 GiB!).
"""
import argparse
import ctypes
import json
import os
import queue
import struct
import threading
import time
from pathlib import Path

GGML_F32 = 0
VTQ_TYPES = {
    "VTQ_T2":   (64, 34),
    "VTQ_T2P5": (65, 42),
    "VTQ_T3":   (66, 50),
    "VTQ_T3P5": (67, 58),
    "VTQ_T4":   (68, 66),
    "VTQ_T5":   (69, 82),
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


def load_vtq_encoder_lib(lib_path: str):
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        lib_dir = str(Path(lib_path).resolve().parent)
        if os.path.isdir(lib_dir):
            os.add_dll_directory(lib_dir)
        cuda_path = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
        if cuda_path:
            for sub in ("bin", os.path.join("bin", "x64")):
                cdir = os.path.join(cuda_path, sub)
                if os.path.isdir(cdir):
                    os.add_dll_directory(cdir)
    lib = ctypes.CDLL(lib_path)
    for fn_name in ("vtq128_encode_bf16", "vtq128_encode_f16", "vtq128_encode_f32"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
        ]
        fn.restype = ctypes.c_int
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


def build_muse_tokenizer_kvs(model_dir: Path, tcfg: dict, cfg_raw: dict | None = None):
    tok_json = model_dir / "tokenizer.json"
    if not tok_json.exists():
        raise FileNotFoundError(f"Missing {tok_json}")
    print(f"[Tokenizer] Loading {tok_json} ...", flush=True)
    tj = json.loads(tok_json.read_text(encoding="utf-8"))
    m = tj["model"]
    vocab_obj = m["vocab"]
    added = tj.get("added_tokens", [])

    max_id = max(vocab_obj.values()) if isinstance(vocab_obj, dict) else (len(vocab_obj) - 1)
    for a in added:
        if a["id"] > max_id:
            max_id = a["id"]
    vocab_size = max(max_id + 1, int(tcfg.get("vocab_size", 202048)))

    tokens = [f"<|reserved_pad_{i}|>" for i in range(vocab_size)]
    ttypes = [1] * vocab_size
    if isinstance(vocab_obj, dict):
        for tok_str, tid in vocab_obj.items():
            tokens[tid] = tok_str
    else:
        for tid, entry in enumerate(vocab_obj):
            tokens[tid] = entry[0] if isinstance(entry, list) else entry

    for a in added:
        tid = int(a["id"])
        tokens[tid] = a["content"]
        if a.get("special", False):
            ttypes[tid] = 3

    merges = [
        f"{item[0]} {item[1]}" if isinstance(item, list) else str(item)
        for item in m.get("merges", [])
    ]

    root_cfg = cfg_raw if cfg_raw is not None else {}

    def _pick_tok_id(key: str, default: int) -> int:
        val = tcfg.get(key)
        if val is None:
            val = root_cfg.get(key)
        if isinstance(val, list):
            for elem in val:
                if elem is not None:
                    return int(elem)
            return int(default)
        return int(default) if val is None else int(val)

    bos_id = _pick_tok_id("bos_token_id", 200000)
    eos_id = _pick_tok_id("eos_token_id", 200001)
    pad_id = _pick_tok_id("pad_token_id", 200018)

    kvs = [
        kv_str("tokenizer.ggml.model", "gpt2"),
        kv_arr_str("tokenizer.ggml.tokens", tokens),
        kv_arr_i32("tokenizer.ggml.token_type", ttypes),
        kv_arr_str("tokenizer.ggml.merges", merges),
        kv_u32("tokenizer.ggml.bos_token_id", bos_id),
        kv_u32("tokenizer.ggml.eos_token_id", eos_id),
        kv_u32("tokenizer.ggml.padding_token_id", pad_id),
        kv_u32("tokenizer.ggml.unknown_token_id", pad_id),
        kv_bool("tokenizer.ggml.add_bos_token", True),
        kv_bool("tokenizer.ggml.add_space_prefix", False),
    ]
    print(f"[Tokenizer] Ready: model=gpt2 (o200k), vocab={len(tokens)}, merges={len(merges)}, bos={bos_id}, eos={eos_id}", flush=True)
    return kvs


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


def main():
    ap = argparse.ArgumentParser(description="Direct HF Muse-Glimmer-1.5-30B -> Native Volta VTQ 1.0 GGUF Multi-GPU Converter")
    ap.add_argument("hf_dir", help="Input HuggingFace Muse-Glimmer-1.5-30B directory")
    ap.add_argument("out_gguf", help="Output VTQ GGUF path (e.g. /home/admin/models/vtq_muse_glimmer/muse_glimmer_1_5_30b_vtq_t4.gguf)")
    ap.add_argument("--lib", "--dll", dest="lib", default="", help="Path to libvtq_encoder.so / vtq_encoder.dll")
    ap.add_argument("--attn-type", default="VTQ_T4", choices=list(VTQ_TYPES.keys()))
    ap.add_argument("--ffn-type", default="VTQ_T4", choices=list(VTQ_TYPES.keys()))
    ap.add_argument("--global-ffn-type", default="", help="Optional separate VTQ tier for full_attention FFNs (defaults to --ffn-type)")
    ap.add_argument("--head-type", default="VTQ_T4", choices=list(VTQ_TYPES.keys()))
    ap.add_argument("--embd-type", default="VTQ_T4", choices=list(VTQ_TYPES.keys()))
    ap.add_argument("--devices", default="", help="Comma-separated GPU IDs for parallel encoding (e.g. 0,1,2)")
    ap.add_argument("--device", type=int, default=0, help="Single GPU ID if --devices is not specified")
    args = ap.parse_args()

    if args.devices.strip():
        devices = [int(x.strip()) for x in args.devices.split(",") if x.strip()]
    else:
        devices = [args.device]
    if not devices:
        devices = [0]

    global_ffn_type = args.global_ffn_type if args.global_ffn_type else args.ffn_type
    model_dir = Path(args.hf_dir)
    out_path = Path(args.out_gguf)

    if not args.lib:
        script_root = Path(__file__).resolve().parents[2]
        for cand in (
            script_root / "bin" / "libvtq_encoder.so",
            script_root / "build-cuda" / "libvtq_encoder.so",
            script_root / "build-cuda" / "vtq_encoder.dll",
        ):
            if cand.exists():
                args.lib = str(cand)
                break
    enc_lib = load_vtq_encoder_lib(args.lib)

    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg_raw.get("text_config", cfg_raw)
    arch = "muse_glimmer"

    n_layer = int(tcfg["num_hidden_layers"])
    n_embd = int(tcfg["hidden_size"])
    n_ff = int(tcfg["intermediate_size"])
    n_head = int(tcfg["num_attention_heads"])
    n_head_kv = int(tcfg.get("num_key_value_heads", 2))
    head_dim = int(tcfg.get("head_dim", n_embd // n_head))
    ctx_len = int(tcfg.get("max_position_embeddings", 1048576))
    rms_eps = float(tcfg.get("rms_norm_eps", 1e-5))
    post_rms_eps = float(tcfg.get("post_norm_eps", 1e-8))
    qk_scale = float(tcfg.get("qk_scale_factor", 3.87))
    out_mult = float(tcfg.get("output_multiplier", 0.19611613513818404))
    softcap = float(tcfg.get("final_logit_softcapping", 20.0))
    swa_win = int(tcfg.get("sliding_window", 2048))
    layer_types = tcfg.get("layer_types", [
        "full_attention" if (l % 4 == 3) else "sliding_attention" for l in range(n_layer)
    ])
    default_theta = float(tcfg.get("rope_parameters", {}).get("rope_theta", 500000.0))
    layer_rope_theta = [float(x) for x in tcfg.get("layer_rope_theta", [
        0.0 if layer_types[l] == "full_attention" else default_theta for l in range(n_layer)
    ])]
    swa_pattern = [0 if layer_types[l] == "full_attention" else swa_win for l in range(n_layer)]

    kvs = [
        kv_str("general.architecture", arch),
        kv_str("general.name", model_dir.name),
        kv_u32(f"{arch}.block_count", n_layer),
        kv_u32(f"{arch}.embedding_length", n_embd),
        kv_u32(f"{arch}.feed_forward_length", n_ff),
        kv_u32(f"{arch}.context_length", ctx_len),
        kv_u32(f"{arch}.attention.head_count", n_head),
        kv_u32(f"{arch}.attention.head_count_kv", n_head_kv),
        kv_u32(f"{arch}.attention.key_length", head_dim),
        kv_f32(f"{arch}.attention.layer_norm_rms_epsilon", rms_eps),
        kv_f32(f"{arch}.attention.post_norm_rms_epsilon", post_rms_eps),
        kv_f32(f"{arch}.attention.qk_scale_factor", qk_scale),
        kv_u32(f"{arch}.attention.sliding_window", swa_win),
        kv_arr_i32(f"{arch}.attention.sliding_window_pattern", swa_pattern),
        kv_arr_f32(f"{arch}.rope.freq_base", layer_rope_theta),
        kv_u32(f"{arch}.has_embed_norm", 1),
        kv_f32(f"{arch}.output_multiplier", out_mult),
        kv_f32(f"{arch}.final_logit_softcapping", softcap),
    ]
    kvs.extend(build_muse_tokenizer_kvs(model_dir, tcfg, cfg_raw))

    tensors = load_safetensors_headers(model_dir)
    prefix = "model.language_model." if "model.language_model.embed_tokens.weight" in tensors else "model."

    plan = []

    def add_file_tensor(hf_name: str, gguf_name: str, vtq_tier: str | None, centered_norm: bool = False):
        if hf_name not in tensors:
            raise KeyError(f"Missing required tensor '{hf_name}'")
        spath, d0, d1, dtype, shape = tensors[hf_name]
        if len(shape) == 1:
            gguf_shape = [int(shape[0])]
            n_elems = int(shape[0])
        elif len(shape) == 2:
            nrows, ncols = int(shape[0]), int(shape[1])
            gguf_shape = [ncols, nrows]
            n_elems = nrows * ncols
        else:
            raise ValueError(f"Unsupported tensor rank for {hf_name}: {shape}")

        if vtq_tier and len(gguf_shape) == 2 and (gguf_shape[0] % 128 == 0):
            dst_type, blk_bytes = VTQ_TYPES[vtq_tier]
            dst_nbytes = (n_elems // 128) * blk_bytes
            tname = vtq_tier
        else:
            dst_type = GGML_F32
            dst_nbytes = n_elems * 4
            tname = "F32"

        plan.append({
            "kind": "file",
            "hf_name": hf_name,
            "gguf_name": gguf_name,
            "spath": spath,
            "d0": d0,
            "d1": d1,
            "dtype": dtype,
            "gguf_shape": gguf_shape,
            "n_elems": n_elems,
            "dst_type": dst_type,
            "dst_type_name": tname,
            "dst_nbytes": dst_nbytes,
            "centered_norm": centered_norm,
        })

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

    add_file_tensor(prefix + "embed_tokens.weight", "token_embd.weight", args.embd_type)
    add_file_tensor(prefix + "norm.weight", "output_norm.weight", None, centered_norm=False)
    head_hf = "lm_head.weight" if "lm_head.weight" in tensors else (prefix + "lm_head.weight")
    add_file_tensor(head_hf, "output.weight", args.head_type)

    for l in range(n_layer):
        lp = f"{prefix}layers.{l}."
        is_global = (layer_types[l] == "full_attention")
        ffn_tier = global_ffn_type if is_global else args.ffn_type

        add_file_tensor(lp + "input_layernorm.weight", f"blk.{l}.attn_norm.weight", None, centered_norm=True)
        add_file_tensor(lp + "post_attention_layernorm.weight", f"blk.{l}.post_attention_norm.weight", None, centered_norm=True)
        add_file_tensor(lp + "pre_feedforward_layernorm.weight", f"blk.{l}.ffn_norm.weight", None, centered_norm=True)
        add_file_tensor(lp + "post_feedforward_layernorm.weight", f"blk.{l}.post_ffw_norm.weight", None, centered_norm=True)

        add_synth_f32_vec(f"blk.{l}.attn_q_norm.weight", head_dim, qk_scale)
        add_synth_f32_vec(f"blk.{l}.attn_k_norm.weight", head_dim, 1.0)

        add_file_tensor(lp + "self_attn.q_proj.weight", f"blk.{l}.attn_q.weight", args.attn_type)
        add_file_tensor(lp + "self_attn.k_proj.weight", f"blk.{l}.attn_k.weight", args.attn_type)
        add_file_tensor(lp + "self_attn.v_proj.weight", f"blk.{l}.attn_v.weight", args.attn_type)
        add_file_tensor(lp + "self_attn.gate_proj.weight", f"blk.{l}.attn_gate.weight", args.attn_type)
        add_file_tensor(lp + "self_attn.o_proj.weight", f"blk.{l}.attn_output.weight", args.attn_type)

        add_file_tensor(lp + "mlp.gate_proj.weight", f"blk.{l}.ffn_gate.weight", ffn_tier)
        add_file_tensor(lp + "mlp.up_proj.weight", f"blk.{l}.ffn_up.weight", ffn_tier)
        add_file_tensor(lp + "mlp.down_proj.weight", f"blk.{l}.ffn_down.weight", ffn_tier)

    cur_off = 0
    for p in plan:
        cur_off = align_up(cur_off, 32)
        p["dst_offset"] = cur_off
        cur_off += p["dst_nbytes"]

    vram_bytes = sum(p["dst_nbytes"] for p in plan if p["gguf_name"] != "token_embd.weight")
    print(
        f"[Plan] {len(plan)} text tensors -> {out_path} "
        f"(File ~{cur_off/(1024**3):.2f} GiB | VRAM weights = {vram_bytes/(1024**3):.2f} GiB | "
        f"Attn={args.attn_type}, FFN={args.ffn_type}, Head={args.head_type}, Embd={args.embd_type} | GPUs={devices})",
        flush=True,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    with open(out_path, "wb", buffering=0) as out:
        hdr_buf = bytearray()
        hdr_buf += b"GGUF"
        hdr_buf += struct.pack("<IQQ", 3, len(plan), len(kvs))

        class _BufWriter:
            def write(self, b):
                hdr_buf.extend(b)

        bw = _BufWriter()
        for k, vt, payload in kvs:
            write_kv(bw, k, vt, payload)
        for p in plan:
            write_str(bw, p["gguf_name"])
            bw.write(struct.pack("<I", len(p["gguf_shape"])))
            for dim in p["gguf_shape"]:
                bw.write(struct.pack("<Q", dim))
            bw.write(struct.pack("<IQ", p["dst_type"], p["dst_offset"]))

        out.write(hdr_buf)
        hdr_end = len(hdr_buf)
        data_start = align_up(hdr_end, 32)
        out.truncate(data_start + cur_off)
        fd = out.fileno()
        write_lock = threading.Lock()

        done_tensors = 0
        for p in plan:
            if p["kind"] == "synth":
                pwrite_all(fd, p["raw_bytes"], data_start + p["dst_offset"], write_lock, out)
                done_tensors += 1

        MAX_BLOCKS_PER_CALL = 131072  # 32 MiB BF16 per GPU batch (matches vtq_encoder_sm70 kMaxChunkBlocks!)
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
                _, blk_bytes = VTQ_TYPES[p["dst_type_name"]]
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
            f"[Pipeline] {len(jobs)} sequential I/O chunks ({total_src_bytes/(1024**3):.2f} GiB BF16 text input, "
            f"vision tower skipped) -> {len(devices)}x Volta VTQ-128 GPU workers {devices}",
            flush=True,
        )

        ready_q = queue.Queue(maxsize=max(12, len(devices) * 4))
        err_lock = threading.Lock()
        first_error = [None]
        progress_lock = threading.Lock()
        state = {"done_src_bytes": 0, "done_tensors": done_tensors, "sqnr_sum": 0.0, "sqnr_cnt": 0}

        def record_error(ex: BaseException):
            with err_lock:
                if first_error[0] is None:
                    first_error[0] = ex

        def reader_worker():
            local_files = {}
            local_pos = {}
            try:
                for item in jobs:
                    if first_error[0] is not None:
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
                    ready_q.put((item, buf))
            except BaseException as ex:
                record_error(ex)
            finally:
                for f in local_files.values():
                    f.close()
                for _ in devices:
                    ready_q.put(None)

        def gpu_worker(gpu_id: int):
            out_buf_cache = bytearray(MAX_BLOCKS_PER_CALL * 82)
            try:
                while True:
                    entry = ready_q.get()
                    if entry is None:
                        break
                    if first_error[0] is not None:
                        continue
                    item, buf = entry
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
                            raise ValueError(f"Unsupported norm dtype {dt}")
                        if p["centered_norm"]:
                            f32_bytes = add_unit_offset_f32_bytes(f32_bytes, p["n_elems"])
                        pwrite_all(fd, f32_bytes, dst_off, write_lock, out)
                    else:
                        dt = p["dtype"]
                        _, blk_bytes = VTQ_TYPES[p["dst_type_name"]]
                        out_len = nb * blk_bytes
                        if len(out_buf_cache) < out_len:
                            out_buf_cache = bytearray(out_len)
                        last_sqnr = ctypes.c_double(0.0)
                        in_ptr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
                        out_ptr = ctypes.addressof(ctypes.c_char.from_buffer(out_buf_cache))
                        if dt == "BF16":
                            rc = enc_lib.vtq128_encode_bf16(
                                gpu_id, p["dst_type"], ctypes.c_void_p(in_ptr),
                                ctypes.c_int64(nb), ctypes.c_void_p(out_ptr), ctypes.byref(last_sqnr),
                            )
                        elif dt == "F16":
                            rc = enc_lib.vtq128_encode_f16(
                                gpu_id, p["dst_type"], ctypes.c_void_p(in_ptr),
                                ctypes.c_int64(nb), ctypes.c_void_p(out_ptr), ctypes.byref(last_sqnr),
                            )
                        elif dt == "F32":
                            rc = enc_lib.vtq128_encode_f32(
                                gpu_id, p["dst_type"], ctypes.c_void_p(in_ptr),
                                ctypes.c_int64(nb), ctypes.c_void_p(out_ptr), ctypes.byref(last_sqnr),
                            )
                        else:
                            raise ValueError(f"Unsupported weight dtype {dt} on {p['hf_name']}")
                        if rc != 0:
                            raise RuntimeError(f"vtq128_encode failed on gpu={gpu_id} {p['hf_name']} with rc={rc}")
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
                            if (
                                sqnr_val is not None
                                and (dt_n % 15 == 0 or p["gguf_name"] in ("token_embd.weight", "output.weight") or dt_n == len(plan))
                            ):
                                el = max(0.001, time.time() - t_start)
                                pct = 100.0 * state["done_src_bytes"] / max(1, total_src_bytes)
                                mbs = (state["done_src_bytes"] / 1e6) / el
                                eta = max(0.0, (total_src_bytes - state["done_src_bytes"]) / 1e6 / max(0.1, mbs))
                                print(
                                    f" [{dt_n:4d}/{len(plan):4d} | {pct:5.1f}%] gpu{gpu_id} {p['gguf_name']:<32s} "
                                    f"-> {p['dst_type_name']:<8s} (SQNR={sqnr_val:5.2f} dB | "
                                    f"{mbs:6.1f} MB/s | ETA={eta:4.0f}s)",
                                    flush=True,
                                )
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

        os.fsync(fd)

    total_s = time.time() - t_start
    avg_sqnr = state["sqnr_sum"] / max(1, state["sqnr_cnt"])
    print(
        f"[DONE] Saved {out_path} ({out_path.stat().st_size/(1024**3):.2f} GiB, "
        f"mean SQNR={avg_sqnr:.2f} dB) in {total_s:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
