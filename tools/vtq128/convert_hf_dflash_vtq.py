#!/usr/bin/env python3
"""
Direct HuggingFace DFlash v1 & DFlash-2 (`DFlash2DraftModel`) Safetensors -> Native Volta `VTQ 1.0` GGUF GPU Converter
for VoltaXceed-Dense (`vxd`).

Supports:
  - `DFlash2DraftModel` (e.g. `Muse-Glimmer-1.5-30B-assistant`):
      * 5 non-causal (`is_causal = false`) sliding-window (`W = 2048`) layers
      * `GroupedDynamicCausalConv` (`base_kernel` -> `F32`, `kernel_projection` -> `VTQ_T4`)
      * `CandidateSelector` (`hidden_projection` -> `VTQ_T4`, `predecessor_codebook` & `successor_codebook` -> `Q8_0` 104.8 MiB)
  - `DFlashDraftModel` v1.
"""
import argparse
import ctypes
import json
import struct
import time
from pathlib import Path

from convert_hf_muse_glimmer_vtq import (
    GGML_F32,
    VTQ_TYPES,
    align_up,
    bf16_bytes_to_f32_bytes,
    fp16_bytes_to_f32_bytes,
    kv_arr_i32,
    kv_arr_str,
    kv_bool,
    kv_f32,
    kv_str,
    kv_u32,
    load_safetensors_headers,
    load_vtq_encoder_lib,
    write_kv,
    write_str,
)

GGML_Q8_0 = 8  # 34 bytes per 32 elements: fp16 scale + 32 x int8


def encode_bf16_or_f32_to_q8_0(raw: bytearray, dtype: str, n_elems: int) -> bytes:
    if n_elems % 32 != 0:
        raise ValueError(f"Q8_0 requires n_elems % 32 == 0, got {n_elems}")
    try:
        import numpy as np

        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            f32 = (u16.astype(np.uint32) << 16).view(np.float32)
        elif dtype == "F16":
            f32 = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        else:
            f32 = np.frombuffer(raw, dtype="<f4")
        blks = f32.reshape(-1, 32)
        amax = np.max(np.abs(blks), axis=1)
        scales_f16 = (amax / 127.0).astype("<f2")
        scales_f32 = scales_f16.astype(np.float32)
        inv = np.where(scales_f32 > 0.0, 1.0 / np.maximum(scales_f32, 1e-30), 0.0)[:, None]
        qs = np.clip(np.rint(blks * inv), -127, 127).astype(np.int8)
        nb = blks.shape[0]
        out = np.empty((nb, 34), dtype=np.uint8)
        out[:, :2] = scales_f16.view(np.uint8).reshape(nb, 2)
        out[:, 2:] = qs.view(np.uint8)
        return out.tobytes()
    except ImportError:
        if dtype == "BF16":
            f32_b = bf16_bytes_to_f32_bytes(raw, n_elems)
        elif dtype == "F16":
            f32_b = fp16_bytes_to_f32_bytes(raw, n_elems)
        else:
            f32_b = bytes(raw)
        nb = n_elems // 32
        out = bytearray(nb * 34)
        for b in range(nb):
            vals = struct.unpack_from("<32f", f32_b, b * 128)
            amax = max(abs(v) for v in vals)
            sc_bytes = struct.pack("<e", amax / 127.0)
            sc = struct.unpack("<e", sc_bytes)[0]
            inv = (1.0 / sc) if sc > 0.0 else 0.0
            out[b * 34 : b * 34 + 2] = sc_bytes
            for j, v in enumerate(vals):
                q = max(-127, min(127, int(round(v * inv))))
                out[b * 34 + 2 + j] = q & 0xFF
        return bytes(out)


def main():
    ap = argparse.ArgumentParser(description="Direct HF DFlash / DFlash-2 Safetensors -> Native Volta VTQ 1.0 GGUF GPU Converter")
    ap.add_argument("hf_dir", help="Input HuggingFace DFlash / DFlash-2 checkpoint directory")
    ap.add_argument("out_gguf", help="Output VTQ GGUF path (e.g. /home/admin/models/vtq_muse_glimmer/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf)")
    ap.add_argument("--lib", "--dll", dest="lib", default="", help="Path to libvtq_encoder.so / vtq_encoder.dll")
    ap.add_argument("--type", default="VTQ_T4", choices=list(VTQ_TYPES.keys()))
    ap.add_argument("--fc-type", default="", help="Optional separate VTQ tier for fc.weight (defaults to --type)")
    ap.add_argument("--codebook-type", default="Q8_0", choices=["Q8_0", "F32"])
    ap.add_argument("--device", type=int, default=1)
    args = ap.parse_args()

    fc_tier = args.fc_type if args.fc_type else args.type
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

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    dcfg = cfg.get("dflash_config", {})
    archs = cfg.get("architectures", [])
    is_dflash2 = ("DFlash2DraftModel" in archs) or ("selector_rank" in dcfg) or ("conv_kernel_size" in dcfg)

    n_layer = int(cfg["num_hidden_layers"])
    n_embd = int(cfg["hidden_size"])
    n_ff = int(cfg["intermediate_size"])
    n_head = int(cfg["num_attention_heads"])
    n_head_kv = int(cfg.get("num_key_value_heads", n_head))
    head_dim = int(cfg.get("head_dim", n_embd // n_head))
    block_size = int(dcfg.get("block_size", cfg.get("block_size", 16)))
    mask_token_id = int(dcfg.get("mask_token_id", cfg.get("mask_token_id", 0)))
    target_layer_ids = [int(x) for x in dcfg.get("target_layer_ids", cfg.get("target_layer_ids", []))]
    if not target_layer_ids:
        raise ValueError("Missing dflash_config.target_layer_ids in config.json")

    rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(
        cfg.get("rope_theta")
        or (cfg.get("rope_parameters") or {}).get("rope_theta")
        or 1000000.0
    )
    swa_win = int(cfg.get("sliding_window") or 0)
    softcap = float(dcfg.get("final_logit_softcapping", cfg.get("final_logit_softcapping") or 0.0))
    in_emb_scale = float(dcfg.get("input_embedding_scale", cfg.get("input_embedding_scale", 0.0)))
    out_mult = float(dcfg.get("output_multiplier", cfg.get("output_multiplier", 1.0)))
    layer_types = [str(x) for x in cfg.get("layer_types", ["full_attention"] * n_layer)]

    conv_k = int(dcfg.get("conv_kernel_size", cfg.get("conv_kernel_size", 0)) or 0)
    conv_g = int(dcfg.get("conv_group_size", cfg.get("conv_group_size", 0)) or 0)
    sel_rank = int(dcfg.get("selector_rank", cfg.get("selector_rank", 0)) or 0)
    sel_topk = int(dcfg.get("selector_top_k", cfg.get("selector_top_k", 0)) or 0)

    kvs = [
        kv_str("general.architecture", "dflash2" if is_dflash2 else "dflash"),
        kv_str("general.name", model_dir.name),
        kv_u32("dflash.block_count", n_layer),
        kv_u32("dflash.embedding_length", n_embd),
        kv_u32("dflash.feed_forward_length", n_ff),
        kv_u32("dflash.attention.head_count", n_head),
        kv_u32("dflash.attention.head_count_kv", n_head_kv),
        kv_u32("dflash.attention.key_length", head_dim),
        kv_u32("dflash.block_size", block_size),
        kv_u32("dflash.mask_token_id", mask_token_id),
        kv_arr_i32("dflash.target_layer_ids", target_layer_ids),
        kv_arr_str("dflash.layer_types", layer_types),
        kv_f32("dflash.attention.layer_norm_rms_epsilon", rms_eps),
        kv_f32("dflash.rope.freq_base", rope_theta),
        kv_u32("dflash.attention.sliding_window", swa_win),
        kv_f32("dflash.final_logit_softcapping", softcap),
        kv_f32("dflash.input_embedding_scale", in_emb_scale),
        kv_f32("dflash.output_multiplier", out_mult),
    ]
    if "is_causal" in cfg and cfg["is_causal"] is not None:
        kvs.append(kv_bool("dflash.attention.causal", bool(cfg["is_causal"])))
    if conv_k > 0 and conv_g > 0:
        kvs.append(kv_u32("dflash.conv_kernel_size", conv_k))
        kvs.append(kv_u32("dflash.conv_group_size", conv_g))
    if sel_rank > 0 and sel_topk > 0:
        kvs.append(kv_u32("dflash.selector_rank", sel_rank))
        kvs.append(kv_u32("dflash.selector_top_k", sel_topk))

    tensors = load_safetensors_headers(model_dir)
    prefix = "model." if "model.fc.weight" in tensors else ""

    plan = []

    def add_tensor(hf_name: str, gguf_name: str, tier_or_fmt: str | None, flatten_1d: bool = False):
        if hf_name not in tensors:
            raise KeyError(f"Missing required DFlash tensor '{hf_name}'")
        spath, d0, d1, dtype, shape = tensors[hf_name]
        n_elems = 1
        for s in shape:
            n_elems *= int(s)

        if flatten_1d or len(shape) == 1:
            gguf_shape = [n_elems]
        elif len(shape) == 2:
            nrows, ncols = int(shape[0]), int(shape[1])
            gguf_shape = [ncols, nrows]
        else:
            raise ValueError(f"Unsupported rank for {hf_name}: {shape}")

        if tier_or_fmt == "Q8_0" and len(gguf_shape) == 2 and (gguf_shape[0] % 32 == 0):
            dst_type = GGML_Q8_0
            dst_nbytes = (n_elems // 32) * 34
            tname = "Q8_0"
        elif tier_or_fmt in VTQ_TYPES and len(gguf_shape) == 2 and (gguf_shape[0] % 128 == 0):
            dst_type, blk_bytes = VTQ_TYPES[tier_or_fmt]
            dst_nbytes = (n_elems // 128) * blk_bytes
            tname = tier_or_fmt
        else:
            dst_type = GGML_F32
            dst_nbytes = n_elems * 4
            tname = "F32"

        plan.append({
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
        })

    add_tensor(prefix + "fc.weight", "fc.weight", fc_tier)
    add_tensor(prefix + "hidden_norm.weight", "hidden_norm.weight", None)
    add_tensor(prefix + "norm.weight", "output_norm.weight", None)

    for l in range(n_layer):
        lp = f"{prefix}layers.{l}."
        add_tensor(lp + "input_layernorm.weight", f"blk.{l}.attn_norm.weight", None)
        add_tensor(lp + "post_attention_layernorm.weight", f"blk.{l}.ffn_norm.weight", None)
        add_tensor(lp + "self_attn.q_norm.weight", f"blk.{l}.attn_q_norm.weight", None)
        add_tensor(lp + "self_attn.k_norm.weight", f"blk.{l}.attn_k_norm.weight", None)
        add_tensor(lp + "self_attn.q_proj.weight", f"blk.{l}.attn_q.weight", args.type)
        add_tensor(lp + "self_attn.k_proj.weight", f"blk.{l}.attn_k.weight", args.type)
        add_tensor(lp + "self_attn.v_proj.weight", f"blk.{l}.attn_v.weight", args.type)
        add_tensor(lp + "self_attn.o_proj.weight", f"blk.{l}.attn_output.weight", args.type)
        add_tensor(lp + "mlp.gate_proj.weight", f"blk.{l}.ffn_gate.weight", args.type)
        add_tensor(lp + "mlp.up_proj.weight", f"blk.{l}.ffn_up.weight", args.type)
        add_tensor(lp + "mlp.down_proj.weight", f"blk.{l}.ffn_down.weight", args.type)

        if (lp + "attention_conv.base_kernel") in tensors:
            add_tensor(lp + "attention_conv.base_kernel", f"blk.{l}.attn_conv_base.weight", None, flatten_1d=True)
            add_tensor(lp + "attention_conv.kernel_projection.weight", f"blk.{l}.attn_conv_proj.weight", args.type)
        if (lp + "mlp_conv.base_kernel") in tensors:
            add_tensor(lp + "mlp_conv.base_kernel", f"blk.{l}.ffn_conv_base.weight", None, flatten_1d=True)
            add_tensor(lp + "mlp_conv.kernel_projection.weight", f"blk.{l}.ffn_conv_proj.weight", args.type)

    sel_prefix = prefix + "candidate_selector."
    if (sel_prefix + "hidden_projection.weight") in tensors:
        add_tensor(sel_prefix + "hidden_projection.weight", "selector_hidden.weight", "VTQ_T4")
        pred_key = sel_prefix + ("predecessor_codebook.weight" if (sel_prefix + "predecessor_codebook.weight") in tensors else "predecessor_codebook")
        succ_key = sel_prefix + ("successor_codebook.weight" if (sel_prefix + "successor_codebook.weight") in tensors else "successor_codebook")
        add_tensor(pred_key, "selector_predecessor.weight", args.codebook_type)
        add_tensor(succ_key, "selector_successor.weight", args.codebook_type)

    cur_off = 0
    for p in plan:
        cur_off = align_up(cur_off, 32)
        p["dst_offset"] = cur_off
        cur_off += p["dst_nbytes"]

    print(
        f"[Plan] {len(plan)} {'DFlash-2' if is_dflash2 else 'DFlash'} tensors -> {out_path} "
        f"(~{cur_off / (1024**2):.1f} MiB, tier={args.type}, codebooks={args.codebook_type}, gpu={args.device})",
        flush=True,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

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

        open_files = {}
        try:
            for idx, p in enumerate(plan, 1):
                sp = str(p["spath"])
                f = open_files.get(sp)
                if f is None:
                    f = open(sp, "rb")
                    open_files[sp] = f
                f.seek(p["d0"])
                raw = bytearray(f.read(p["d1"] - p["d0"]))
                dst_off = data_start + p["dst_offset"]

                if p["dst_type"] == GGML_F32:
                    dt = p["dtype"]
                    if dt == "BF16":
                        b_out = bf16_bytes_to_f32_bytes(raw, p["n_elems"])
                    elif dt == "F16":
                        b_out = fp16_bytes_to_f32_bytes(raw, p["n_elems"])
                    elif dt == "F32":
                        b_out = raw
                    else:
                        raise ValueError(f"Unsupported norm dtype {dt}")
                    out.seek(dst_off)
                    out.write(b_out)
                elif p["dst_type"] == GGML_Q8_0:
                    b_out = encode_bf16_or_f32_to_q8_0(raw, p["dtype"], p["n_elems"])
                    out.seek(dst_off)
                    out.write(b_out)
                    print(
                        f" [{idx:2d}/{len(plan):2d}] {p['gguf_name']:<30s} -> Q8_0 "
                        f"({p['dst_nbytes']/(1024**2):6.2f} MiB)",
                        flush=True,
                    )
                else:
                    _, blk_bytes = VTQ_TYPES[p["dst_type_name"]]
                    nb = p["n_elems"] // 128
                    out_buf = bytearray(nb * blk_bytes)
                    sqnr = ctypes.c_double(0.0)
                    in_ptr = ctypes.addressof(ctypes.c_char.from_buffer(raw))
                    out_ptr = ctypes.addressof(ctypes.c_char.from_buffer(out_buf))
                    dt = p["dtype"]
                    if dt == "BF16":
                        rc = enc_lib.vtq128_encode_bf16(
                            args.device, p["dst_type"], ctypes.c_void_p(in_ptr),
                            ctypes.c_int64(nb), ctypes.c_void_p(out_ptr), ctypes.byref(sqnr),
                        )
                    elif dt == "F16":
                        rc = enc_lib.vtq128_encode_f16(
                            args.device, p["dst_type"], ctypes.c_void_p(in_ptr),
                            ctypes.c_int64(nb), ctypes.c_void_p(out_ptr), ctypes.byref(sqnr),
                        )
                    elif dt == "F32":
                        rc = enc_lib.vtq128_encode_f32(
                            args.device, p["dst_type"], ctypes.c_void_p(in_ptr),
                            ctypes.c_int64(nb), ctypes.c_void_p(out_ptr), ctypes.byref(sqnr),
                        )
                    else:
                        raise ValueError(f"Unsupported weight dtype {dt} on {p['hf_name']}")
                    if rc != 0:
                        raise RuntimeError(f"vtq128_encode failed on {p['hf_name']} rc={rc}")
                    out.seek(dst_off)
                    out.write(out_buf)
                    print(
                        f" [{idx:2d}/{len(plan):2d}] {p['gguf_name']:<30s} -> {p['dst_type_name']} "
                        f"({p['dst_nbytes']/(1024**2):6.2f} MiB, SQNR={sqnr.value:5.2f} dB)",
                        flush=True,
                    )
        finally:
            for f in open_files.values():
                f.close()
        out.flush()

    dt_s = time.time() - t0
    print(f"[DONE] Saved {out_path} ({out_path.stat().st_size / (1024**2):.2f} MiB) in {dt_s:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
