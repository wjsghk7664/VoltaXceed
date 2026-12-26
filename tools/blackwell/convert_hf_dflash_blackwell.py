#!/usr/bin/env python3
"""
BlackwellXceed-Dense (`bxd`) QAT NVFP4 / Compact VTQ DFlash-2 Drafter Converter
for `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (and BF16 assistant).

Default (`--mode nvfp4`, ~1.42 GiB VRAM, CPU-only ~3s):
  - `fc`, 5L `attn_{q,k,v,o}`, 5L `ffn_{gate,up,down}`: 100% bit-exact Meta QAT `GGML_NVFP4` + `.scale2`!
  - `conv.kernel_projection` & `selector.hidden_projection`: lossless `F16` (< 4 MiB)
  - `selector.{predecessor,successor}_codebook`: compact `Q8_0` (104.8 MiB, Split-Q8-256 kernel!)

Optional (`--mode VTQ_T3` / `VTQ_T3P5` / `VTQ_T4`, ~1.05..1.35 GiB VRAM for Windows 12GB DFlash-2!):
  - Encodes drafter matrices to compact `VTQ` on GPU via `libvtq_encoder.so`.

Copyright 2026 BlackwellXceed-Dense Contributors
SPDX-License-Identifier: Apache-2.0
"""
import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vtq128"))

from convert_hf_dflash_vtq import GGML_Q8_0, encode_bf16_or_f32_to_q8_0  # noqa: E402
from convert_hf_muse_glimmer_blackwell import (  # noqa: E402
    GGML_NVFP4,
    dequant_modelopt_nvfp4_to_f32,
    encode_f32_to_vtq,
    pack_modelopt_nvfp4_to_ggml,
    quantize_f32_to_ggml_nvfp4,
    read_raw,
    read_scalar_f32,
)
from convert_hf_muse_glimmer_vtq import (  # noqa: E402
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

GGML_F16 = 1


def raw_to_f32_np(raw: bytes, dtype: str, shape: list[int]) -> np.ndarray:
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
    return np.frombuffer(raw, dtype="<f4").reshape(shape)


def main():
    ap = argparse.ArgumentParser(description="BlackwellXceed-Dense DFlash-2 QAT NVFP4 / VTQ Converter")
    ap.add_argument("hf_dir", help="Input HF DFlash-2 directory (Muse-Glimmer-1.5-30B-NVFP4-assistant)")
    ap.add_argument("out_gguf", help="Output DFlash-2 GGUF path")
    ap.add_argument("--mode", default="NVFP4", type=str.upper, choices=["NVFP4"] + list(VTQ_TYPES.keys()))
    ap.add_argument("--codebook-type", default="Q8_0", type=str.upper, choices=["Q8_0", "F32"])
    ap.add_argument("--lib", "--dll", dest="lib", default="", help="Path to libvtq_encoder.so / vtq_encoder.dll (only if --mode VTQ_*)")
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()

    enc_lib = None
    if args.mode in VTQ_TYPES:
        lib_path = args.lib
        if not lib_path:
            script_root = Path(__file__).resolve().parents[2]
            for cand in (
                script_root / "build-cuda" / "Release" / "vtq_encoder.dll",
                script_root / "build" / "Release" / "vtq_encoder.dll",
                script_root / "build-cuda" / "vtq_encoder.dll",
                script_root / "bin" / "vtq_encoder.dll",
                script_root / "build-cuda" / "libvtq_encoder.so",
                script_root / "build" / "libvtq_encoder.so",
                script_root / "bin" / "libvtq_encoder.so",
            ):
                if cand.exists():
                    lib_path = str(cand)
                    break
        if not lib_path:
            raise FileNotFoundError("vtq_encoder library not found; pass --lib")
        enc_lib = load_vtq_encoder_lib(lib_path)

    model_dir = Path(args.hf_dir)
    out_path = Path(args.out_gguf)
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
        raise ValueError(f"DFlash config in {model_dir / 'config.json'} has empty target_layer_ids")
    rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(
        cfg.get("rope_theta")
        or (cfg.get("rope_parameters") or {}).get("rope_theta")
        or 1000000.0
    )
    swa_win = int(cfg.get("sliding_window") or 0)
    softcap = float(dcfg.get("final_logit_softcapping") or cfg.get("final_logit_softcapping") or 0.0)
    in_emb_scale = float(dcfg.get("input_embedding_scale") or cfg.get("input_embedding_scale") or 0.0)
    out_mult = float(dcfg.get("output_multiplier") or cfg.get("output_multiplier") or 1.0)
    layer_types = [str(x) for x in cfg.get("layer_types", ["full_attention"] * n_layer)]
    conv_k = int(dcfg.get("conv_kernel_size", cfg.get("conv_kernel_size", 0)) or 0)
    conv_g = int(dcfg.get("conv_group_size", cfg.get("conv_group_size", 0)) or 0)
    sel_rank = int(dcfg.get("selector_rank", cfg.get("selector_rank", 0)) or 0)
    sel_topk = int(dcfg.get("selector_top_k", cfg.get("selector_top_k", 0)) or 0)

    kvs = [
        kv_str("general.architecture", "dflash2" if is_dflash2 else "dflash"),
        kv_str("general.name", f"{model_dir.name}-{args.mode}"),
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
    causal_val = dcfg.get("is_causal", cfg.get("is_causal"))
    if causal_val is not None:
        kvs.append(kv_bool("dflash.attention.causal", bool(causal_val)))
    if conv_k > 0 and conv_g > 0:
        kvs.append(kv_u32("dflash.conv_kernel_size", conv_k))
        kvs.append(kv_u32("dflash.conv_group_size", conv_g))
    if sel_rank > 0 and sel_topk > 0:
        kvs.append(kv_u32("dflash.selector_rank", sel_rank))
        kvs.append(kv_u32("dflash.selector_top_k", sel_topk))

    tensors = load_safetensors_headers(model_dir)
    prefix = "model." if "model.fc.weight" in tensors else ""
    plan = []

    def add_tensor(hf_name: str, gguf_name: str, fmt: str, flatten_1d: bool = False):
        _, _, _, dtype, shape = tensors[hf_name]
        sc_key = hf_name + "_scale"
        sc2_key = hf_name + "_scale_2"
        src_is_nvfp4 = (dtype == "U8" and sc_key in tensors and sc2_key in tensors)
        if flatten_1d or len(shape) == 1:
            n_elems = 1
            for s in shape:
                n_elems *= int(s)
            gguf_shape = [n_elems]
            nrows, ncols = 1, n_elems
        else:
            nrows = int(shape[0])
            ncols = int(shape[1]) * 2 if src_is_nvfp4 else int(shape[1])
            n_elems = nrows * ncols
            gguf_shape = [ncols, nrows]

        if fmt == "NVFP4" and len(gguf_shape) == 2:
            if (ncols % 64) != 0:
                raise ValueError(f"NVFP4 requires ncols % 64 == 0, got ncols={ncols} for {hf_name}")
            entry = {
                "kind": "weight",
                "hf_name": hf_name,
                "gguf_name": gguf_name,
                "gguf_shape": gguf_shape,
                "nrows": nrows,
                "ncols": ncols,
                "n_elems": n_elems,
                "src_is_nvfp4": src_is_nvfp4,
                "sc_key": sc_key if src_is_nvfp4 else "",
                "sc2_key": sc2_key if src_is_nvfp4 else "",
                "fmt": "NVFP4",
                "dst_type": GGML_NVFP4,
                "dst_nbytes": (n_elems // 64) * 36,
            }
            plan.append(entry)
            plan.append({
                "kind": "scale2_ref",
                "parent": entry,
                "gguf_name": gguf_name + ".scale2",
                "gguf_shape": [1],
                "dst_type": GGML_F32,
                "dst_nbytes": 4,
            })
        elif fmt in VTQ_TYPES and len(gguf_shape) == 2 and (ncols % 128 == 0):
            dst_type, blk_bytes = VTQ_TYPES[fmt]
            plan.append({
                "kind": "weight",
                "hf_name": hf_name,
                "gguf_name": gguf_name,
                "gguf_shape": gguf_shape,
                "nrows": nrows,
                "ncols": ncols,
                "n_elems": n_elems,
                "src_is_nvfp4": src_is_nvfp4,
                "sc_key": sc_key if src_is_nvfp4 else "",
                "sc2_key": sc2_key if src_is_nvfp4 else "",
                "fmt": fmt,
                "dst_type": dst_type,
                "blk_bytes": blk_bytes,
                "dst_nbytes": (n_elems // 128) * blk_bytes,
            })
        elif fmt == "Q8_0" and len(gguf_shape) == 2 and (ncols % 32 == 0):
            plan.append({
                "kind": "q8",
                "hf_name": hf_name,
                "gguf_name": gguf_name,
                "gguf_shape": gguf_shape,
                "n_elems": n_elems,
                "dst_type": GGML_Q8_0,
                "dst_nbytes": (n_elems // 32) * 34,
            })
        elif fmt == "F16":
            plan.append({
                "kind": "f16",
                "hf_name": hf_name,
                "gguf_name": gguf_name,
                "gguf_shape": gguf_shape,
                "n_elems": n_elems,
                "dst_type": GGML_F16,
                "dst_nbytes": n_elems * 2,
            })
        else:
            plan.append({
                "kind": "f32",
                "hf_name": hf_name,
                "gguf_name": gguf_name,
                "gguf_shape": gguf_shape,
                "n_elems": n_elems,
                "dst_type": GGML_F32,
                "dst_nbytes": n_elems * 4,
            })

    add_tensor(prefix + "fc.weight", "fc.weight", args.mode)
    add_tensor(prefix + "hidden_norm.weight", "hidden_norm.weight", "F32")
    add_tensor(prefix + "norm.weight", "output_norm.weight", "F32")

    for l in range(n_layer):
        lp = f"{prefix}layers.{l}."
        add_tensor(lp + "input_layernorm.weight", f"blk.{l}.attn_norm.weight", "F32")
        add_tensor(lp + "post_attention_layernorm.weight", f"blk.{l}.ffn_norm.weight", "F32")
        add_tensor(lp + "self_attn.q_norm.weight", f"blk.{l}.attn_q_norm.weight", "F32")
        add_tensor(lp + "self_attn.k_norm.weight", f"blk.{l}.attn_k_norm.weight", "F32")
        add_tensor(lp + "self_attn.q_proj.weight", f"blk.{l}.attn_q.weight", args.mode)
        add_tensor(lp + "self_attn.k_proj.weight", f"blk.{l}.attn_k.weight", args.mode)
        add_tensor(lp + "self_attn.v_proj.weight", f"blk.{l}.attn_v.weight", args.mode)
        add_tensor(lp + "self_attn.o_proj.weight", f"blk.{l}.attn_output.weight", args.mode)
        add_tensor(lp + "mlp.gate_proj.weight", f"blk.{l}.ffn_gate.weight", args.mode)
        add_tensor(lp + "mlp.up_proj.weight", f"blk.{l}.ffn_up.weight", args.mode)
        add_tensor(lp + "mlp.down_proj.weight", f"blk.{l}.ffn_down.weight", args.mode)

        if (lp + "attention_conv.base_kernel") in tensors:
            add_tensor(lp + "attention_conv.base_kernel", f"blk.{l}.attn_conv_base.weight", "F32", flatten_1d=True)
            add_tensor(lp + "attention_conv.kernel_projection.weight", f"blk.{l}.attn_conv_proj.weight", "F16")
        if (lp + "mlp_conv.base_kernel") in tensors:
            add_tensor(lp + "mlp_conv.base_kernel", f"blk.{l}.ffn_conv_base.weight", "F32", flatten_1d=True)
            add_tensor(lp + "mlp_conv.kernel_projection.weight", f"blk.{l}.ffn_conv_proj.weight", "F16")

    sel_prefix = prefix + "candidate_selector."
    if (sel_prefix + "hidden_projection.weight") in tensors:
        add_tensor(sel_prefix + "hidden_projection.weight", "selector_hidden.weight", "F16")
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
        f"[Blackwell {'DFlash-2' if is_dflash2 else 'DFlash'} Plan] mode={args.mode}, codebooks={args.codebook_type} "
        f"({len(plan)} tensors, {cur_off / (1024**3):.2f} GiB) -> {out_path}",
        flush=True,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
    t0 = time.time()
    file_cache = {}
    try:
        with open(tmp_path, "wb", buffering=16 * 1024 * 1024) as out:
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
            if data_start > len(hdr_buf):
                out.write(b"\x00" * (data_start - len(hdr_buf)))

            cur_pos = 0
            for p in plan:
                if p["dst_offset"] > cur_pos:
                    out.write(b"\x00" * (p["dst_offset"] - cur_pos))
                    cur_pos = p["dst_offset"]

                kind = p["kind"]
                if kind == "f32":
                    raw, dtype, _ = read_raw(tensors, p["hf_name"], file_cache)
                    n = p["n_elems"]
                    if dtype == "BF16":
                        data = bf16_bytes_to_f32_bytes(raw, n)
                    elif dtype == "F16":
                        data = fp16_bytes_to_f32_bytes(raw, n)
                    else:
                        data = raw[: n * 4]
                elif kind == "f16":
                    raw, dtype, shape = read_raw(tensors, p["hf_name"], file_cache)
                    arr = raw_to_f32_np(raw, dtype, shape)
                    data = arr.astype("<f2").tobytes()
                elif kind == "q8":
                    raw, dtype, _ = read_raw(tensors, p["hf_name"], file_cache)
                    data = encode_bf16_or_f32_to_q8_0(bytearray(raw), dtype, p["n_elems"])
                elif kind == "scale2_ref":
                    data = struct.pack("<f", p["parent"]["resolved_scale2"])
                elif kind == "weight":
                    nrows, ncols = p["nrows"], p["ncols"]
                    if p["fmt"] == "NVFP4":
                        if p["src_is_nvfp4"]:
                            w_raw, _, _ = read_raw(tensors, p["hf_name"], file_cache)
                            sc_raw, _, _ = read_raw(tensors, p["sc_key"], file_cache)
                            s2 = read_scalar_f32(tensors, p["sc2_key"], file_cache)
                            data = pack_modelopt_nvfp4_to_ggml(w_raw, sc_raw, nrows, ncols)
                            p["resolved_scale2"] = s2
                        else:
                            raw, dtype, shape = read_raw(tensors, p["hf_name"], file_cache)
                            arr = raw_to_f32_np(raw, dtype, shape)
                            data, s2 = quantize_f32_to_ggml_nvfp4(arr)
                            p["resolved_scale2"] = s2
                    else:
                        if p["src_is_nvfp4"]:
                            w_raw, _, _ = read_raw(tensors, p["hf_name"], file_cache)
                            sc_raw, _, _ = read_raw(tensors, p["sc_key"], file_cache)
                            s2 = read_scalar_f32(tensors, p["sc2_key"], file_cache)
                            arr = dequant_modelopt_nvfp4_to_f32(w_raw, sc_raw, s2, nrows, ncols)
                        else:
                            raw, dtype, shape = read_raw(tensors, p["hf_name"], file_cache)
                            arr = raw_to_f32_np(raw, dtype, shape)
                        data, _ = encode_f32_to_vtq(enc_lib, args.device, p["dst_type"], p["blk_bytes"], arr)
                else:
                    raise RuntimeError(f"Unknown kind {kind}")

                assert len(data) == p["dst_nbytes"], f"Size mismatch on {p['gguf_name']}: {len(data)} != {p['dst_nbytes']}"
                out.write(data)
                cur_pos += len(data)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    finally:
        for f in file_cache.values():
            f.close()

    print(f"[DONE] Wrote {out_path} ({os.path.getsize(out_path) / (1024**3):.2f} GiB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
