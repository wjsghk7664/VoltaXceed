#!/usr/bin/env python3
"""
Direct HuggingFace `Muse-Glimmer-1.5-30B` Safetensors -> FITQ-128 GGUF GPU Converter for VoltaXceed-Dense (`vxd`).

Recipe A (Default — 100% Full-VRAM on a Single 16GB Tesla V100 `sm_70` with DFlash-2 + 32K INT8 KV Cache!):
  - `embed_tokens` (`[202048, 6656]`): `FITQ_T3P5` (0.57 GiB, kept in Host RAM for O(1) CPU row lookup -> 0 VRAM!)
  - `attn_{q,k,v,gate,output}` + `lm_head`: `FITQ_T4` (2.78 GiB VRAM, ~22 dB SQNR)
  - `ffn_{gate,up,down}` (52 layers): `FITQ_T3P5` (8.75 GiB VRAM, ~19.5 dB SQNR)
  - 4 Centered per-layer RMSNorms (`1.0 + w` baked into FP32) + uncentered final `output_norm` + synthesized QK-Norm
    (`q_norm = 3.87`, `k_norm = 1.0`): 5.4 MiB VRAM
  - Total Target VRAM weights = 11.53 GiB (+ 1.28 GiB DFlash-2 + 0.25 GiB 32K KV + 0.52 GiB workspace = 13.58 GiB / 16 GiB!).
"""
import argparse
import ctypes
import json
import queue
import struct
import threading
import time
from pathlib import Path

from convert_hf_gemma4_fitq import (
    FITQ_TYPES,
    GGML_F32,
    VT_ARRAY,
    VT_FLOAT32,
    align_up,
    bf16_bytes_to_f32_bytes,
    fp16_bytes_to_f32_bytes,
    kv_arr_i32,
    kv_arr_str,
    kv_bool,
    kv_f32,
    kv_str,
    kv_u32,
    load_encoder_dll,
    load_safetensors_headers,
    write_kv,
    write_str,
)


def kv_arr_f32(key: str, items: list[float]):
    buf = bytearray(struct.pack("<IQ", VT_FLOAT32, len(items)))
    buf += struct.pack(f"<{len(items)}f", *[float(x) for x in items])
    return (key, VT_ARRAY, bytes(buf))


def add_unit_offset_f32_bytes(f32_bytes: bytes, n: int) -> bytes:
    vals = struct.unpack_from(f"<{n}f", f32_bytes)
    return struct.pack(f"<{n}f", *(1.0 + v for v in vals))


def build_muse_tokenizer_kvs(model_dir: Path, tcfg: dict):
    tok_json = model_dir / "tokenizer.json"
    if not tok_json.exists():
        raise FileNotFoundError(f"Missing {tok_json}")
    print(f"[Tokenizer] Loading {tok_json} ...")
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

    bos_id = int(tcfg.get("bos_token_id", 200000))
    eos_cfg = tcfg.get("eos_token_id", 200001)
    eos_id = int(eos_cfg[0]) if isinstance(eos_cfg, list) else int(eos_cfg)
    pad_id = int(tcfg.get("pad_token_id", 200018))

    kvs = [
        kv_str("tokenizer.ggml.model", "gpt2"),
        kv_arr_str("tokenizer.ggml.tokens", tokens),
        kv_arr_i32("tokenizer.ggml.token_type", ttypes),
        kv_arr_str("tokenizer.ggml.merges", merges),
        kv_u32("tokenizer.ggml.bos_token_id", bos_id),
        kv_u32("tokenizer.ggml.eos_token_id", eos_id),
        kv_u32("tokenizer.ggml.padding_token_id", pad_id),
        kv_u32("tokenizer.ggml.unknown_token_id", pad_id),
        kv_bool("tokenizer.ggml.add_bos_token", True),  # Matches HF TemplateProcessing (<|begin_of_text|>)
        kv_bool("tokenizer.ggml.add_space_prefix", False),
    ]
    print(f"[Tokenizer] Ready: model=gpt2 (o200k), vocab={len(tokens)}, merges={len(merges)}, bos={bos_id}, eos={eos_id}")
    return kvs


def main():
    ap = argparse.ArgumentParser(description="Direct HF Muse-Glimmer-1.5-30B -> FITQ-128 GGUF GPU Converter")
    ap.add_argument("hf_dir", help="Input HuggingFace Muse-Glimmer-1.5-30B directory")
    ap.add_argument("out_gguf", help="Output FITQ-128 GGUF path (e.g. D:\\fitq_models\\muse_glimmer_1_5_30b_fitq_t3p5_t4.gguf)")
    ap.add_argument("--dll", default="", help="Path to fitq_encoder.dll / libfitq_encoder.so")
    ap.add_argument("--attn-type", default="FITQ_T4", choices=list(FITQ_TYPES.keys()))
    ap.add_argument("--ffn-type", default="FITQ_T3P5", choices=list(FITQ_TYPES.keys()))
    ap.add_argument("--global-ffn-type", default="", help="Optional separate FITQ tier for full_attention FFNs (defaults to --ffn-type)")
    ap.add_argument("--head-type", default="FITQ_T4", choices=list(FITQ_TYPES.keys()))
    ap.add_argument("--embd-type", default="FITQ_T3P5", choices=list(FITQ_TYPES.keys()))
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()

    global_ffn_type = args.global_ffn_type if args.global_ffn_type else args.ffn_type
    model_dir = Path(args.hf_dir)
    out_path = Path(args.out_gguf)

    if not args.dll:
        script_root = Path(__file__).resolve().parents[2]
        cand = script_root / "build-cuda" / "fitq_encoder.dll"
        if not cand.exists():
            cand = script_root / "build-cuda" / "libfitq_encoder.so"
        args.dll = str(cand)
    enc_lib = load_encoder_dll(args.dll)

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
    kvs.extend(build_muse_tokenizer_kvs(model_dir, tcfg))

    tensors = load_safetensors_headers(model_dir)
    prefix = "model.language_model." if "model.language_model.embed_tokens.weight" in tensors else "model."

    plan = []

    def add_file_tensor(hf_name: str, gguf_name: str, fitq_tier: str | None, centered_norm: bool = False):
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

        if fitq_tier and len(gguf_shape) == 2 and (gguf_shape[0] % 128 == 0):
            dst_type, blk_bytes = FITQ_TYPES[fitq_tier]
            dst_nbytes = (n_elems // 128) * blk_bytes
            tname = fitq_tier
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
    # Final norm is MuseGlimmerRMSNorm (UNCENTERED: no +1.0!)
    add_file_tensor(prefix + "norm.weight", "output_norm.weight", None, centered_norm=False)
    head_hf = "lm_head.weight" if "lm_head.weight" in tensors else (prefix + "lm_head.weight")
    add_file_tensor(head_hf, "output.weight", args.head_type)

    for l in range(n_layer):
        lp = f"{prefix}layers.{l}."
        is_global = (layer_types[l] == "full_attention")
        ffn_tier = global_ffn_type if is_global else args.ffn_type

        # All 4 per-layer norms are MuseGlimmerTextCenteredRMSNorm (bake 1.0 + w into F32!)
        add_file_tensor(lp + "input_layernorm.weight", f"blk.{l}.attn_norm.weight", None, centered_norm=True)
        add_file_tensor(lp + "post_attention_layernorm.weight", f"blk.{l}.post_attention_norm.weight", None, centered_norm=True)
        add_file_tensor(lp + "pre_feedforward_layernorm.weight", f"blk.{l}.ffn_norm.weight", None, centered_norm=True)
        add_file_tensor(lp + "post_feedforward_layernorm.weight", f"blk.{l}.post_ffw_norm.weight", None, centered_norm=True)

        # Synthesize weightless QK-Norm scale vectors (`q_norm = 3.87`, `k_norm = 1.0`)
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
    print(f"[Plan] {len(plan)} text tensors -> {out_path} "
          f"(File ~{cur_off/(1024**3):.2f} GiB | VRAM weights = {vram_bytes/(1024**3):.2f} GiB | "
          f"Attn={args.attn_type}, FFN={args.ffn_type}, Head={args.head_type})")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    with open(out_path, "wb", buffering=16 * 1024 * 1024) as out:
        out.write(b"GGUF")
        out.write(struct.pack("<IQQ", 3, len(plan), len(kvs)))
        for k, vt, payload in kvs:
            write_kv(out, k, vt, payload)
        for p in plan:
            write_str(out, p["gguf_name"])
            out.write(struct.pack("<I", len(p["gguf_shape"])))
            for dim in p["gguf_shape"]:
                out.write(struct.pack("<Q", dim))
            out.write(struct.pack("<IQ", p["dst_type"], p["dst_offset"]))

        hdr_end = out.tell()
        data_start = align_up(hdr_end, 32)
        out.truncate(data_start + cur_off)

        # Write synthesized vectors immediately
        done_tensors = 0
        for p in plan:
            if p["kind"] == "synth":
                out.seek(data_start + p["dst_offset"])
                out.write(p["raw_bytes"])
                done_tensors += 1

        MAX_BLOCKS_PER_CALL = 262144  # 64 MiB BF16 per GPU batch
        jobs = []
        for idx, p in enumerate(plan):
            if p["kind"] != "file":
                continue
            raw_len = p["d1"] - p["d0"]
            base_dst = data_start + p["dst_offset"]
            if p["dst_type"] == GGML_F32:
                jobs.append((str(p["spath"]), p["d0"], raw_len, base_dst, idx, p, 0, True))
            else:
                dt = p["dtype"]
                _, blk_bytes = FITQ_TYPES[p["dst_type_name"]]
                total_blocks = p["n_elems"] // 128
                elem_bytes = 2 if dt in ("BF16", "F16") else 4
                done_blocks = 0
                while done_blocks < total_blocks:
                    nb = min(MAX_BLOCKS_PER_CALL, total_blocks - done_blocks)
                    in_b = nb * 128 * elem_bytes
                    src_off = p["d0"] + done_blocks * 128 * elem_bytes
                    dst_off = base_dst + done_blocks * blk_bytes
                    is_last = (done_blocks + nb == total_blocks)
                    jobs.append((str(p["spath"]), src_off, in_b, dst_off, idx, p, nb, is_last))
                    done_blocks += nb

        jobs.sort(key=lambda j: (j[0], j[1]))
        total_src_bytes = sum(j[2] for j in jobs)
        print(f"[Pipeline] {len(jobs)} sequential I/O chunks ({total_src_bytes/(1024**3):.2f} GiB BF16 text input, "
              f"vision tower skipped) -> GPU FITQ-128 encoder", flush=True)

        job_q = queue.Queue()
        for j in jobs:
            job_q.put(j)
        job_q.put(None)
        ready_q = queue.Queue(maxsize=16)

        def reader_worker():
            local_files = {}
            local_pos = {}
            try:
                while True:
                    item = job_q.get()
                    if item is None:
                        break
                    spath_s, src_off, in_b, dst_off, idx, p, nb, is_last = item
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
                    ready_q.put((None, item, buf))
            except BaseException as ex:
                ready_q.put((ex, None, None))
            finally:
                for f in local_files.values():
                    f.close()
                ready_q.put(("EOF", None, None))

        th = threading.Thread(target=reader_worker, daemon=True)
        th.start()

        out_buf_cache = bytearray(MAX_BLOCKS_PER_CALL * 82)
        done_src_bytes = 0

        while True:
            err, item, buf = ready_q.get()
            if err == "EOF":
                break
            if err is not None:
                raise err

            spath_s, src_off, in_b, dst_off, idx, p, nb, is_last = item
            done_src_bytes += in_b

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
                out.seek(dst_off)
                out.write(f32_bytes)
                done_tensors += 1
            else:
                dt = p["dtype"]
                _, blk_bytes = FITQ_TYPES[p["dst_type_name"]]
                out_len = nb * blk_bytes
                if len(out_buf_cache) < out_len:
                    out_buf_cache = bytearray(out_len)
                last_sqnr = ctypes.c_double(0.0)
                in_ptr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
                out_ptr = ctypes.addressof(ctypes.c_char.from_buffer(out_buf_cache))

                if dt == "BF16":
                    rc = enc_lib.fitq128_encode_bf16(
                        args.device, p["dst_type"], ctypes.c_void_p(in_ptr),
                        ctypes.c_int64(nb), ctypes.c_void_p(out_ptr), ctypes.byref(last_sqnr)
                    )
                elif dt == "F32":
                    rc = enc_lib.fitq128_encode_f32(
                        args.device, p["dst_type"], ctypes.c_void_p(in_ptr),
                        ctypes.c_int64(nb), ctypes.c_void_p(out_ptr), ctypes.byref(last_sqnr)
                    )
                else:
                    f32_b = bytearray(fp16_bytes_to_f32_bytes(buf, nb * 128))
                    f32_ptr = ctypes.addressof(ctypes.c_char.from_buffer(f32_b))
                    rc = enc_lib.fitq128_encode_f32(
                        args.device, p["dst_type"], ctypes.c_void_p(f32_ptr),
                        ctypes.c_int64(nb), ctypes.c_void_p(out_ptr), ctypes.byref(last_sqnr)
                    )
                if rc != 0:
                    raise RuntimeError(f"fitq128_encode failed on {p['hf_name']} with rc={rc}")
                out.seek(dst_off)
                out.write(memoryview(out_buf_cache)[:out_len])

                if is_last:
                    done_tensors += 1
                    if done_tensors % 10 == 0 or p["gguf_name"] in ("token_embd.weight", "output.weight") or done_tensors == len(plan):
                        el = max(0.001, time.time() - t_start)
                        pct = 100.0 * done_src_bytes / max(1, total_src_bytes)
                        mbs = (done_src_bytes / 1e6) / el
                        eta = max(0.0, (total_src_bytes - done_src_bytes) / 1e6 / max(0.1, mbs))
                        print(f" [{done_tensors:4d}/{len(plan):4d} | {pct:5.1f}%] {p['gguf_name']:<32s} "
                              f"-> {p['dst_type_name']:<9s} (SQNR={last_sqnr.value:5.2f} dB | "
                              f"{mbs:5.1f} MB/s | ETA={eta:4.0f}s)", flush=True)

        out.flush()

    total_s = time.time() - t_start
    print(f"[DONE] Saved {out_path} ({out_path.stat().st_size/(1024**3):.2f} GiB) in {total_s:.1f}s!")


if __name__ == "__main__":
    main()
