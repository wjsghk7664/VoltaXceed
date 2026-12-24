#!/usr/bin/env python3
"""
Universal Direct HuggingFace Safetensors -> Native Volta/Blackwell `VTQ 1.0` GGUF Multi-GPU Converter
for VoltaXceed-Dense (`vxd`), AmpereXceed-Dense (`axd`), and BlackwellXceed-Dense (`bxd`).

Supports ALL Dense architectures:
  - Google Gemma 4 Dense (`gemma-4-31B-it`, `gemma-4-12B-it` / `gemma4_unified`, uncensored/heretic/abliterated)
  - Google Gemma 2 / 3 Dense (auto-bakes zero-centered `+1.0` RMSNorm offset)
  - Qwen 2.5 / 3 / 3.5 Dense (`Qwen/Qwen3-32B`, `Qwen/Qwen3-0.6B`, abliterated)
  - Meta Llama 3 / 3.2 / 3.3 / 4 Dense (`Llama-3.3-70B-Instruct`, `Llama-3.2-1B-Instruct`, abliterated)
    with full Llama-3 smoothstep RoPE scaling metadata (`rope.scaling.type="llama3"`) & `rope.is_neox=1`
  - Mistral Dense & Meta Muse-Glimmer-1.5-30B

Multi-GPU parallel encoding (`--devices 0,1,2,3,4,5`) + atomic temp-file writes + zero-PyTorch/zero-NumPy I/O.
"""
import argparse
import ctypes
import json
import os
import queue
import struct
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fitq128"))
from convert_hf_gemma4_fitq import (  # noqa: E402
    GGML_F32,
    add_unit_offset_f32_bytes,
    align_up,
    bf16_bytes_to_f32_bytes,
    build_dense_model_kvs,
    build_tokenizer_kvs,
    detect_dense_arch,
    fp16_bytes_to_f32_bytes,
    load_safetensors_headers,
    pwrite_all,
    run_reader_gpu_pipeline,
    write_kv,
    write_str,
)

VTQ_TYPES = {
    "VTQ_T2":   (64, 34),
    "VTQ_T2P5": (65, 42),
    "VTQ_T3":   (66, 50),
    "VTQ_T3P5": (67, 58),
    "VTQ_T4":   (68, 66),
    "VTQ_T5":   (69, 82),
}


def load_vtq_encoder_lib(lib_path: str):
    lib = ctypes.CDLL(lib_path)
    for fn_name in ("vtq128_encode_bf16", "vtq128_encode_f16", "vtq128_encode_f32"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
        ]
        fn.restype = ctypes.c_int
    return lib


def main():
    ap = argparse.ArgumentParser(description="Universal HF Dense Safetensors -> Native VTQ 1.0 GGUF Multi-GPU Converter")
    ap.add_argument("hf_dir", help="Input HuggingFace Dense checkpoint directory")
    ap.add_argument("out_gguf", help="Output VTQ GGUF path")
    ap.add_argument("--lib", "--dll", dest="lib", default="", help="Path to libvtq_encoder.so / vtq_encoder.dll")
    ap.add_argument("--attn-type", default="VTQ_T4", choices=list(VTQ_TYPES.keys()))
    ap.add_argument("--ffn-type", "--local-ffn-type", dest="ffn_type", default="VTQ_T4", choices=list(VTQ_TYPES.keys()))
    ap.add_argument("--global-ffn-type", default="", help="Optional separate VTQ tier for full_attention FFNs (defaults to --ffn-type)")
    ap.add_argument("--head-type", default="VTQ_T4", choices=list(VTQ_TYPES.keys()))
    ap.add_argument("--embd-type", default="", help="Optional separate VTQ tier for token_embd (defaults to --head-type)")
    ap.add_argument("--name", default="", help="Optional GGUF general.name override")
    ap.add_argument("--devices", default="", help="Comma-separated GPU IDs for parallel encoding (e.g. 0,1,2,3,4,5)")
    ap.add_argument("--device", type=int, default=0, help="Single GPU ID if --devices is not specified")
    args = ap.parse_args()

    devices = [int(x.strip()) for x in args.devices.split(",") if x.strip()] if args.devices.strip() else [args.device]
    if not devices:
        devices = [0]

    global_ffn_type = args.global_ffn_type if args.global_ffn_type else args.ffn_type
    embd_tier = args.embd_type if args.embd_type else args.head_type
    model_dir = Path(args.hf_dir)
    out_path = Path(args.out_gguf)

    if not args.lib:
        script_root = Path(__file__).resolve().parents[2]
        for cand in (
            script_root / "bin" / "libvtq_encoder.so",
            script_root / "build-cuda" / "libvtq_encoder.so",
            script_root / "build-cuda" / "vtq_encoder.dll",
            script_root / "build" / "libvtq_encoder.so",
            script_root / "build" / "Release" / "vtq_encoder.dll",
        ):
            if cand.exists():
                args.lib = str(cand)
                break
    enc_lib = load_vtq_encoder_lib(args.lib)

    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg_raw.get("text_config", cfg_raw)
    arch = detect_dense_arch(cfg_raw, tcfg)
    n_layer = int(tcfg["num_hidden_layers"])
    n_head = int(tcfg["num_attention_heads"])
    head_dim = int(tcfg.get("head_dim", int(tcfg["hidden_size"]) // n_head))
    is_muse = (arch == "muse_glimmer")
    centered_layer_norm = arch in ("muse_glimmer", "gemma2", "gemma3")
    centered_final_norm = arch in ("gemma2", "gemma3")

    kvs, layer_types = build_dense_model_kvs(model_dir, cfg_raw, tcfg, arch, display_name=args.name or None)
    kvs.extend(build_tokenizer_kvs(model_dir, tcfg, arch, cfg_raw))

    tensors = load_safetensors_headers(model_dir)
    prefix = "model.language_model." if "model.language_model.embed_tokens.weight" in tensors else "model."

    plan = []

    def add_file_tensor(hf_name: str, gguf_name: str, vtq_tier: str | None, centered_norm: bool = False):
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

    if not add_file_tensor(prefix + "embed_tokens.weight", "token_embd.weight", embd_tier):
        raise KeyError(f"Missing {prefix}embed_tokens.weight")
    if not add_file_tensor(prefix + "norm.weight", "output_norm.weight", None, centered_norm=centered_final_norm):
        raise KeyError(f"Missing {prefix}norm.weight")

    tied = bool(tcfg.get("tie_word_embeddings", cfg_raw.get("tie_word_embeddings", False)))
    if not tied:
        head_hf = "lm_head.weight" if "lm_head.weight" in tensors else (prefix + "lm_head.weight")
        if head_hf in tensors:
            add_file_tensor(head_hf, "output.weight", args.head_type)

    qk_scale = float(tcfg.get("qk_scale_factor", 3.87))
    for l in range(n_layer):
        lp = f"{prefix}layers.{l}."
        has_v = (lp + "self_attn.v_proj.weight") in tensors
        is_global = (not has_v) or (l < len(layer_types) and layer_types[l] == "full_attention") or (not layer_types)
        ffn_tier = global_ffn_type if is_global else args.ffn_type

        add_file_tensor(lp + "input_layernorm.weight", f"blk.{l}.attn_norm.weight", None, centered_norm=centered_layer_norm)
        add_file_tensor(lp + "self_attn.q_proj.weight", f"blk.{l}.attn_q.weight", args.attn_type)
        add_file_tensor(lp + "self_attn.k_proj.weight", f"blk.{l}.attn_k.weight", args.attn_type)
        add_file_tensor(lp + "self_attn.v_proj.weight", f"blk.{l}.attn_v.weight", args.attn_type)
        add_file_tensor(lp + "self_attn.gate_proj.weight", f"blk.{l}.attn_gate.weight", args.attn_type)
        add_file_tensor(lp + "self_attn.o_proj.weight", f"blk.{l}.attn_output.weight", args.attn_type)
        add_file_tensor(lp + "self_attn.q_proj.bias", f"blk.{l}.attn_q.bias", None)
        add_file_tensor(lp + "self_attn.k_proj.bias", f"blk.{l}.attn_k.bias", None)
        add_file_tensor(lp + "self_attn.v_proj.bias", f"blk.{l}.attn_v.bias", None)
        if not add_file_tensor(lp + "self_attn.q_norm.weight", f"blk.{l}.attn_q_norm.weight", None, centered_norm=centered_final_norm) and is_muse:
            add_synth_f32_vec(f"blk.{l}.attn_q_norm.weight", head_dim, qk_scale)
        if not add_file_tensor(lp + "self_attn.k_norm.weight", f"blk.{l}.attn_k_norm.weight", None, centered_norm=centered_final_norm) and is_muse:
            add_synth_f32_vec(f"blk.{l}.attn_k_norm.weight", head_dim, 1.0)

        if (lp + "pre_feedforward_layernorm.weight") in tensors:
            add_file_tensor(lp + "post_attention_layernorm.weight", f"blk.{l}.post_attention_norm.weight", None, centered_norm=centered_layer_norm)
            add_file_tensor(lp + "pre_feedforward_layernorm.weight", f"blk.{l}.ffn_norm.weight", None, centered_norm=centered_layer_norm)
        else:
            add_file_tensor(lp + "post_attention_layernorm.weight", f"blk.{l}.ffn_norm.weight", None, centered_norm=centered_layer_norm)

        add_file_tensor(lp + "post_feedforward_layernorm.weight", f"blk.{l}.post_ffw_norm.weight", None, centered_norm=centered_layer_norm)
        add_file_tensor(lp + "layer_scalar", f"blk.{l}.layer_output_scale.weight", None)
        add_file_tensor(lp + "mlp.gate_proj.weight", f"blk.{l}.ffn_gate.weight", ffn_tier)
        add_file_tensor(lp + "mlp.up_proj.weight", f"blk.{l}.ffn_up.weight", ffn_tier)
        add_file_tensor(lp + "mlp.down_proj.weight", f"blk.{l}.ffn_down.weight", ffn_tier)

    cur_off = 0
    for p in plan:
        cur_off = align_up(cur_off, 32)
        p["dst_offset"] = cur_off
        cur_off += p["dst_nbytes"]

    vram_bytes = sum(p["dst_nbytes"] for p in plan if (tied or p["gguf_name"] != "token_embd.weight"))
    print(
        f"[VTQ Plan] arch={arch} | {len(plan)} tensors -> {out_path} "
        f"(File ~{cur_off/(1024**3):.2f} GiB | VRAM weights ~{vram_bytes/(1024**3):.2f} GiB | "
        f"Attn={args.attn_type}, LocFFN={args.ffn_type}, GlobFFN={global_ffn_type}, "
        f"Head={args.head_type}, Embd={embd_tier} | GPUs={devices})",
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

            MAX_BLOCKS_PER_CALL = 131072  # 32 MiB BF16 per GPU batch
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
                f"[Pipeline] {len(jobs)} sequential I/O chunks ({total_src_bytes/(1024**3):.2f} GiB text input) "
                f"-> {len(devices)}x VTQ-128 GPU workers {devices}",
                flush=True,
            )

            progress_lock = threading.Lock()
            state = {"done_src_bytes": 0, "done_tensors": done_init, "sqnr_sum": 0.0, "sqnr_cnt": 0}

            def process_vtq_job(gpu_id: int, item, buf, worker_state):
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
                    _, blk_bytes = VTQ_TYPES[p["dst_type_name"]]
                    out_len = nb * blk_bytes
                    out_buf_cache = worker_state["out_buf_cache"]
                    if len(out_buf_cache) < out_len:
                        out_buf_cache = bytearray(out_len)
                        worker_state["out_buf_cache"] = out_buf_cache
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
                        if sqnr_val is not None and (
                            dt_n % 20 == 0
                            or p["gguf_name"] in ("token_embd.weight", "output.weight")
                            or dt_n == len(plan)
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

            run_reader_gpu_pipeline(
                jobs,
                devices,
                process_vtq_job,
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
    avg_sqnr = state["sqnr_sum"] / max(1, state["sqnr_cnt"])
    print(
        f"[DONE] Saved {out_path} ({out_path.stat().st_size/(1024**3):.2f} GiB, "
        f"mean SQNR={avg_sqnr:.2f} dB) in {total_s:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
