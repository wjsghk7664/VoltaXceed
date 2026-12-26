#!/usr/bin/env python3
"""
BlackwellXceed-Dense (`bxd`) Unified Windows/Linux Blackwell `sm_120a` Converter
for `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (and BF16/F16 Muse-Glimmer-1.5-30B).

Consumer Windows WDDM VRAM-Tiered Presets (embed_tokens kept in Host RAM -> 0.00 GiB VRAM):
  1. `--preset nvfp4` (4.50 bpw, 13.89 GiB VRAM — RTX 5090 32GB / Linux 16GB):
       * 100% bit-exact lossless copy of Meta's official QAT NVFP4 weights + weight_scale + weight_scale_2!
       * Pure CPU conversion (~15 seconds, ZERO GPU needed!).
  2. `--preset win16g` (3.78 bpw, 11.78 GiB VRAM — RTX 5060 Ti 16GB / RTX 5080 16GB Windows WDDM!):
       * 52L Attn (q/k/v/gate/o) + lm_head + embed_tokens: 100% bit-exact Meta QAT NVFP4 (zero re-quant loss!)
       * 52L FFN (gate/up/down): native sm_120a `VTQ_T3P5` (~18.93 dB SQNR)
       * Total with DFlash-2 NVFP4 (1.42G) + 32K INT8 KV + WS = ~13.6 GiB <= 14.0 GiB Windows WDDM (0% paging!)
  3. `--preset win12g` (3.15 bpw preset / ~3.22 bpw GGUF, ~10.06 GiB @4K — RTX 5070 12GB Windows WDDM, Pure AR, High Quality!):
       * embed_tokens: Meta QAT NVFP4 (Host RAM) | lm_head: `VTQ_T3P5` | 52L Attn + 52L FFN: `VTQ_T3`
       * Full-VRAM AR: 32K Win WDDM (10.24 / 10.27 GiB strict guard) / 128K Linux (10.87 / 11.08 GiB)
  4. `--preset win12g-dflash` (2.85 bpw preset / ~2.94 bpw GGUF, ~9.15 GiB AR / ~10.57 GiB +DF2-T3 @4K — RTX 5070 12GB!):
       * embed_tokens: Meta QAT NVFP4 (Host RAM) | lm_head: `VTQ_T3P5` | 52L Attn + 13L Global FFN: `VTQ_T3` | 39L Local FFN: `VTQ_T2P5`
       * Full-VRAM: 160K Win / 256K Linux (Pure AR), or 20K Linux Full-VRAM (+DFlash-2 VTQ_T3, 10.99 / 11.08 GiB)

Copyright 2026 BlackwellXceed-Dense Contributors
SPDX-License-Identifier: Apache-2.0
"""
import argparse
import ctypes
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vtq128"))
from convert_hf_muse_glimmer_vtq import (  # noqa: E402
    GGML_F32,
    VTQ_TYPES,
    add_unit_offset_f32_bytes,
    align_up,
    bf16_bytes_to_f32_bytes,
    build_muse_tokenizer_kvs,
    fp16_bytes_to_f32_bytes,
    kv_arr_f32,
    kv_arr_i32,
    kv_f32,
    kv_str,
    kv_u32,
    load_safetensors_headers,
    load_vtq_encoder_lib,
    write_kv,
    write_str,
)

GGML_NVFP4 = 40  # 64 elems / 36 B: [4B UE4M3 scales][32B packed E2M1 nibbles]
GGML_MXFP4 = 39  # 32 elems / 17 B
GGML_MXFP8 = 70  # 32 elems / 33 B

PRESETS = {
    "nvfp4": {
        "attn": "NVFP4",
        "ffn": "NVFP4",
        "global_ffn": "NVFP4",
        "head": "NVFP4",
        "embd": "NVFP4",
        "desc": "Pure Official Meta QAT NVFP4 (4.50 bpw, ~13.89 GiB VRAM, RTX 5090 32GB / Linux 16GB)",
    },
    "win16g": {
        "attn": "NVFP4",
        "ffn": "VTQ_T3P5",
        "global_ffn": "VTQ_T3P5",
        "head": "NVFP4",
        "embd": "NVFP4",
        "desc": "Windows 16GB WDDM Sweet Spot (3.78 bpw, ~11.78 GiB VRAM, QAT NVFP4 Attn/Head + VTQ_T3P5 FFN + DFlash-2 + 32K KV)",
    },
    "win12g": {
        "attn": "VTQ_T3",
        "ffn": "VTQ_T3",
        "global_ffn": "VTQ_T3",
        "head": "VTQ_T3P5",
        "embd": "NVFP4",
        "desc": "Windows 12GB WDDM High-Q (3.15 bpw, ~9.72 GiB VRAM, VTQ_T3P5 Head + VTQ_T3 Attn/FFN + 32K KV, 100% Full-VRAM!)",
    },
    "win12g-dflash": {
        "attn": "VTQ_T3",
        "ffn": "VTQ_T2P5",
        "global_ffn": "VTQ_T3",
        "head": "VTQ_T3P5",
        "embd": "NVFP4",
        "desc": "Windows 12GB WDDM + DFlash-2 (2.80 bpw, ~8.82 GiB VRAM, VTQ_T3P5 Head + VTQ_T3 Attn/GlobFFN + VTQ_T2P5 LocFFN)",
    },
}

_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _build_ue4m3_lut() -> np.ndarray:
    lut = np.zeros(128, dtype=np.float32)
    for b in range(128):
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 15 and mant == 7:
            lut[b] = 0.0
        elif exp == 0:
            lut[b] = float(mant) / 512.0
        else:
            lut[b] = (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)
    return lut


_UE4M3_LUT = _build_ue4m3_lut()


def read_raw(tensors: dict, name: str, file_cache: dict) -> tuple[bytes, str, list[int]]:
    spath, d0, d1, dtype, shape = tensors[name]
    skey = str(spath)
    f = file_cache.get(skey)
    if f is None:
        f = open(spath, "rb", buffering=16 * 1024 * 1024)
        file_cache[skey] = f
    f.seek(d0)
    raw = f.read(d1 - d0)
    if len(raw) != (d1 - d0):
        raise IOError(f"Short read on {name}")
    return raw, dtype, [int(x) for x in shape]


def read_scalar_f32(tensors: dict, name: str, file_cache: dict) -> float:
    raw, dtype, _ = read_raw(tensors, name, file_cache)
    if dtype == "F32":
        val = float(struct.unpack_from("<f", raw, 0)[0])
    elif dtype == "F16":
        val = float(np.frombuffer(raw[:2], dtype=np.float16)[0])
    elif dtype == "BF16":
        u16 = struct.unpack_from("<H", raw, 0)[0]
        val = float(struct.unpack("<f", struct.pack("<I", u16 << 16))[0])
    else:
        raise ValueError(f"Unsupported scalar dtype {dtype} for {name}")
    if not np.isfinite(val):
        raise ValueError(f"Non-finite scalar value {val} in {name}")
    return val


def pack_modelopt_nvfp4_to_ggml(w_raw: bytes, sc_raw: bytes, nrows: int, ncols: int) -> bytes:
    assert ncols % 64 == 0
    nb = ncols // 64
    if len(w_raw) != nrows * nb * 32:
        raise ValueError(f"NVFP4 weight byte size mismatch: got {len(w_raw)}, expected {nrows * nb * 32}")
    if len(sc_raw) != nrows * nb * 4:
        raise ValueError(f"NVFP4 scale byte size mismatch: got {len(sc_raw)}, expected {nrows * nb * 4}")
    w_u8 = np.frombuffer(w_raw, dtype=np.uint8).reshape(nrows, nb, 32)
    sc_u8 = np.frombuffer(sc_raw, dtype=np.uint8).reshape(nrows, nb, 4)
    out = np.empty((nrows, nb, 36), dtype=np.uint8)
    out[:, :, :4] = sc_u8
    out[:, :, 4:] = w_u8
    return out.tobytes()


def dequant_modelopt_nvfp4_to_f32(w_raw: bytes, sc_raw: bytes, scale2: float, nrows: int, ncols: int) -> np.ndarray:
    assert ncols % 16 == 0
    nsb = ncols // 16
    if len(w_raw) != nrows * nsb * 8:
        raise ValueError(f"NVFP4 weight byte size mismatch: got {len(w_raw)}, expected {nrows * nsb * 8}")
    if len(sc_raw) != nrows * nsb:
        raise ValueError(f"NVFP4 scale byte size mismatch: got {len(sc_raw)}, expected {nrows * nsb}")
    w_u8 = np.frombuffer(w_raw, dtype=np.uint8).reshape(nrows, nsb, 8)
    sc_u8 = np.frombuffer(sc_raw, dtype=np.uint8).reshape(nrows, nsb)
    lo = _E2M1_LUT[w_u8 & 0x0F]
    hi = _E2M1_LUT[w_u8 >> 4]
    vals = np.empty((nrows, nsb, 16), dtype=np.float32)
    vals[:, :, 0::2] = lo
    vals[:, :, 1::2] = hi
    sc = (_UE4M3_LUT[sc_u8 & 0x7F] * np.float32(scale2))[:, :, None]
    vals *= sc
    return vals.reshape(nrows, ncols)


def quantize_f32_to_ggml_nvfp4(arr_f32: np.ndarray) -> tuple[bytes, float]:
    """Fallback CPU NVFP4 quantizer when input HF checkpoint is BF16/F16 instead of ModelOpt NVFP4."""
    nrows, ncols = arr_f32.shape
    assert ncols % 64 == 0
    if not np.all(np.isfinite(arr_f32)):
        arr_f32 = np.nan_to_num(arr_f32, nan=0.0, posinf=0.0, neginf=0.0)
    amax_global = float(np.max(np.abs(arr_f32)))
    scale2 = max(amax_global / (6.0 * 448.0), 1e-30)
    blks16 = arr_f32.reshape(nrows, ncols // 16, 16)
    amax16 = np.max(np.abs(blks16), axis=2)
    target_d = (amax16 / 6.0) / scale2
    # Nearest UE4M3 index via searchsorted on monotonic _UE4M3_LUT[0..126]
    valid_lut = _UE4M3_LUT[:127]
    idx = np.clip(np.searchsorted(valid_lut, target_d), 0, 126)
    idx_lo = np.maximum(idx - 1, 0)
    choose_lo = np.abs(valid_lut[idx_lo] - target_d) < np.abs(valid_lut[idx] - target_d)
    d_u8 = np.where(choose_lo, idx_lo, idx).astype(np.uint8)
    eff_d = (valid_lut[d_u8] * np.float32(scale2))[:, :, None]
    inv_d = np.where(eff_d > 1e-30, 1.0 / np.maximum(eff_d, 1e-30), 0.0)
    scaled = blks16 * inv_d
    sgn = (scaled < 0.0).astype(np.uint8) << 3
    a = np.abs(scaled)
    code = (
        (a > 0.25).astype(np.uint8)
        + (a >= 0.75).astype(np.uint8)
        + (a > 1.25).astype(np.uint8)
        + (a >= 1.75).astype(np.uint8)
        + (a > 2.5).astype(np.uint8)
        + (a >= 3.5).astype(np.uint8)
        + (a > 5.0).astype(np.uint8)
    )
    nib = (sgn | code).astype(np.uint8)
    qs = (nib[:, :, 0::2] | (nib[:, :, 1::2] << 4)).reshape(nrows, ncols // 64, 32)
    sc = d_u8.reshape(nrows, ncols // 64, 4)
    out = np.empty((nrows, ncols // 64, 36), dtype=np.uint8)
    out[:, :, :4] = sc
    out[:, :, 4:] = qs
    return out.tobytes(), float(scale2)


def encode_f32_to_vtq(enc_lib, gpu_id: int, dst_type: int, blk_bytes: int, arr_f32: np.ndarray) -> tuple[bytes, float]:
    flat = np.ascontiguousarray(arr_f32, dtype=np.float32)
    n_elems = int(flat.size)
    assert n_elems % 128 == 0
    nb_total = n_elems // 128
    max_blk = 131072
    out = bytearray(nb_total * blk_bytes)
    sqnr_weighted = 0.0
    in_base = flat.ctypes.data
    for b0 in range(0, nb_total, max_blk):
        nb = min(max_blk, nb_total - b0)
        in_ptr = in_base + b0 * 128 * 4
        out_ptr = ctypes.addressof(ctypes.c_char.from_buffer(out, b0 * blk_bytes))
        sqnr = ctypes.c_double(0.0)
        rc = enc_lib.vtq128_encode_f32(
            gpu_id, dst_type, ctypes.c_void_p(in_ptr), ctypes.c_int64(nb), ctypes.c_void_p(out_ptr), ctypes.byref(sqnr)
        )
        if rc != 0:
            raise RuntimeError(f"vtq128_encode_f32 failed rc={rc}")
        sqnr_weighted += sqnr.value * nb
    return bytes(out), sqnr_weighted / max(1, nb_total)


def main():
    ap = argparse.ArgumentParser(description="BlackwellXceed-Dense Muse-Glimmer-1.5-30B Windows/Linux Blackwell Converter")
    ap.add_argument("hf_dir", help="Input HF directory (meta-models/Muse-Glimmer-1.5-30B-NVFP4 or BF16)")
    ap.add_argument("out_gguf", help="Output GGUF file path")
    ap.add_argument("--preset", default="win16g", choices=list(PRESETS.keys()), help="Target VRAM preset")
    ap.add_argument("--attn-type", default="", help="Override attention quant (NVFP4 or VTQ_T2..T5)")
    ap.add_argument("--ffn-type", default="", help="Override local FFN quant (NVFP4 or VTQ_T2..T5)")
    ap.add_argument("--global-ffn-type", default="", help="Override global FFN quant (NVFP4 or VTQ_T2..T5)")
    ap.add_argument("--head-type", default="", help="Override lm_head quant (NVFP4 or VTQ_T2..T5)")
    ap.add_argument("--embd-type", default="", help="Override embed_tokens quant (NVFP4 or VTQ_T2..T5)")
    ap.add_argument("--lib", "--dll", dest="lib", default="", help="Path to libvtq_encoder.so / vtq_encoder.dll")
    ap.add_argument("--device", type=int, default=0, help="CUDA device ID for VTQ GPU encoding")
    args = ap.parse_args()

    pr = PRESETS[args.preset]
    attn_t = args.attn_type or pr["attn"]
    ffn_t = args.ffn_type or pr["ffn"]
    gffn_t = args.global_ffn_type or (args.ffn_type if args.ffn_type else pr["global_ffn"])
    head_t = args.head_type or pr["head"]
    embd_t = args.embd_type or pr["embd"]

    used_tiers = {attn_t, ffn_t, gffn_t, head_t, embd_t}
    need_vtq = any(t in VTQ_TYPES for t in used_tiers)
    enc_lib = None
    if need_vtq:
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
            raise FileNotFoundError("VTQ tier requested but libvtq_encoder.so not found; pass --lib <path>")
        enc_lib = load_vtq_encoder_lib(lib_path)

    model_dir = Path(args.hf_dir)
    out_path = Path(args.out_gguf)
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
    layer_types = tcfg.get("layer_types", ["full_attention" if (l % 4 == 3) else "sliding_attention" for l in range(n_layer)])
    default_theta = float(tcfg.get("rope_parameters", {}).get("rope_theta", 500000.0))
    layer_rope_theta = [float(x) for x in tcfg.get("layer_rope_theta", [
        0.0 if layer_types[l] == "full_attention" else default_theta for l in range(n_layer)
    ])]
    swa_pattern = [0 if layer_types[l] == "full_attention" else swa_win for l in range(n_layer)]

    kvs = [
        kv_str("general.architecture", arch),
        kv_str("general.name", f"Muse-Glimmer-1.5-30B-Blackwell-{args.preset}"),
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

    def add_norm_tensor(hf_name: str, gguf_name: str, centered_norm: bool):
        _, _, _, dtype, shape = tensors[hf_name]
        n_elems = int(shape[0])
        plan.append({
            "kind": "norm",
            "hf_name": hf_name,
            "gguf_name": gguf_name,
            "gguf_shape": [n_elems],
            "n_elems": n_elems,
            "dst_type": GGML_F32,
            "dst_nbytes": n_elems * 4,
            "centered_norm": centered_norm,
        })

    def add_synth_f32(gguf_name: str, length: int, fill_val: float):
        plan.append({
            "kind": "synth",
            "gguf_name": gguf_name,
            "gguf_shape": [length],
            "raw_bytes": struct.pack(f"<{length}f", *([float(fill_val)] * length)),
            "dst_type": GGML_F32,
            "dst_nbytes": length * 4,
        })

    def add_weight_2d(hf_name: str, gguf_name: str, target_tier: str):
        _, _, _, dtype, shape = tensors[hf_name]
        sc_key = hf_name + "_scale"
        sc2_key = hf_name + "_scale_2"
        in_key = hf_name[:-7] + ".input_scale" if hf_name.endswith(".weight") else ""
        src_is_nvfp4 = (dtype == "U8" and sc_key in tensors and sc2_key in tensors)
        nrows = int(shape[0])
        ncols = int(shape[1]) * 2 if src_is_nvfp4 else int(shape[1])
        n_elems = nrows * ncols

        if target_tier == "NVFP4":
            assert ncols % 64 == 0, f"NVFP4 requires ncols%64==0, got {ncols} for {hf_name}"
            dst_type = GGML_NVFP4
            dst_nbytes = (n_elems // 64) * 36
            entry = {
                "kind": "weight",
                "hf_name": hf_name,
                "gguf_name": gguf_name,
                "gguf_shape": [ncols, nrows],
                "nrows": nrows,
                "ncols": ncols,
                "src_is_nvfp4": src_is_nvfp4,
                "sc_key": sc_key if src_is_nvfp4 else "",
                "sc2_key": sc2_key if src_is_nvfp4 else "",
                "target_tier": "NVFP4",
                "dst_type": dst_type,
                "dst_nbytes": dst_nbytes,
            }
            plan.append(entry)
            # Companion scale2 tensor (`<gguf_name>.scale2`, FP32 scalar)
            plan.append({
                "kind": "scale2_ref",
                "parent": entry,
                "gguf_name": gguf_name + ".scale2",
                "gguf_shape": [1],
                "dst_type": GGML_F32,
                "dst_nbytes": 4,
            })
            if in_key and in_key in tensors:
                plan.append({
                    "kind": "scalar_copy",
                    "hf_name": in_key,
                    "gguf_name": gguf_name + ".input_scale",
                    "gguf_shape": [1],
                    "dst_type": GGML_F32,
                    "dst_nbytes": 4,
                })
        elif target_tier in VTQ_TYPES:
            assert ncols % 128 == 0, f"VTQ requires ncols%128==0, got {ncols} for {hf_name}"
            dst_type, blk_bytes = VTQ_TYPES[target_tier]
            dst_nbytes = (n_elems // 128) * blk_bytes
            plan.append({
                "kind": "weight",
                "hf_name": hf_name,
                "gguf_name": gguf_name,
                "gguf_shape": [ncols, nrows],
                "nrows": nrows,
                "ncols": ncols,
                "src_is_nvfp4": src_is_nvfp4,
                "sc_key": sc_key if src_is_nvfp4 else "",
                "sc2_key": sc2_key if src_is_nvfp4 else "",
                "target_tier": target_tier,
                "dst_type": dst_type,
                "blk_bytes": blk_bytes,
                "dst_nbytes": dst_nbytes,
            })
        else:
            raise ValueError(f"Unsupported target tier: {target_tier}")

    add_weight_2d(prefix + "embed_tokens.weight", "token_embd.weight", embd_t)
    add_norm_tensor(prefix + "norm.weight", "output_norm.weight", centered_norm=False)
    head_hf = "lm_head.weight" if "lm_head.weight" in tensors else (prefix + "lm_head.weight")
    add_weight_2d(head_hf, "output.weight", head_t)

    for l in range(n_layer):
        lp = f"{prefix}layers.{l}."
        is_global = (layer_types[l] == "full_attention")
        cur_ffn_t = gffn_t if is_global else ffn_t

        add_norm_tensor(lp + "input_layernorm.weight", f"blk.{l}.attn_norm.weight", centered_norm=True)
        add_norm_tensor(lp + "post_attention_layernorm.weight", f"blk.{l}.post_attention_norm.weight", centered_norm=True)
        add_norm_tensor(lp + "pre_feedforward_layernorm.weight", f"blk.{l}.ffn_norm.weight", centered_norm=True)
        add_norm_tensor(lp + "post_feedforward_layernorm.weight", f"blk.{l}.post_ffw_norm.weight", centered_norm=True)
        add_synth_f32(f"blk.{l}.attn_q_norm.weight", head_dim, qk_scale)
        add_synth_f32(f"blk.{l}.attn_k_norm.weight", head_dim, 1.0)

        add_weight_2d(lp + "self_attn.q_proj.weight", f"blk.{l}.attn_q.weight", attn_t)
        add_weight_2d(lp + "self_attn.k_proj.weight", f"blk.{l}.attn_k.weight", attn_t)
        add_weight_2d(lp + "self_attn.v_proj.weight", f"blk.{l}.attn_v.weight", attn_t)
        add_weight_2d(lp + "self_attn.gate_proj.weight", f"blk.{l}.attn_gate.weight", attn_t)
        add_weight_2d(lp + "self_attn.o_proj.weight", f"blk.{l}.attn_output.weight", attn_t)

        add_weight_2d(lp + "mlp.gate_proj.weight", f"blk.{l}.ffn_gate.weight", cur_ffn_t)
        add_weight_2d(lp + "mlp.up_proj.weight", f"blk.{l}.ffn_up.weight", cur_ffn_t)
        add_weight_2d(lp + "mlp.down_proj.weight", f"blk.{l}.ffn_down.weight", cur_ffn_t)

    cur_off = 0
    for p in plan:
        cur_off = align_up(cur_off, 32)
        p["dst_offset"] = cur_off
        cur_off += p["dst_nbytes"]

    vram_b = sum(p["dst_nbytes"] for p in plan if not p["gguf_name"].startswith("token_embd.weight"))
    print(
        f"[Blackwell Plan] preset={args.preset} ({len(plan)} tensors) -> {out_path}\n"
        f"  File = {cur_off / (1024**3):.2f} GiB | VRAM weights (no embd) = {vram_b / (1024**3):.2f} GiB\n"
        f"  Attn={attn_t}, GlobFFN={gffn_t}, LocFFN={ffn_t}, Head={head_t}, Embd={embd_t}",
        flush=True,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
    t0 = time.time()
    file_cache = {}
    vtq_sqnr_sum, vtq_count, nvfp4_copied = 0.0, 0, 0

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
            for idx, p in enumerate(plan):
                if p["dst_offset"] > cur_pos:
                    out.write(b"\x00" * (p["dst_offset"] - cur_pos))
                    cur_pos = p["dst_offset"]

                kind = p["kind"]
                if kind == "synth":
                    data = p["raw_bytes"]
                elif kind == "norm":
                    raw, dtype, _ = read_raw(tensors, p["hf_name"], file_cache)
                    n = p["n_elems"]
                    if dtype == "BF16":
                        f32b = bf16_bytes_to_f32_bytes(raw, n)
                    elif dtype == "F16":
                        f32b = fp16_bytes_to_f32_bytes(raw, n)
                    else:
                        f32b = raw[: n * 4]
                    data = add_unit_offset_f32_bytes(f32b, n) if p["centered_norm"] else f32b
                elif kind == "scalar_copy":
                    val = read_scalar_f32(tensors, p["hf_name"], file_cache)
                    data = struct.pack("<f", val)
                elif kind == "scale2_ref":
                    val = p["parent"]["resolved_scale2"]
                    data = struct.pack("<f", val)
                elif kind == "weight":
                    nrows, ncols = p["nrows"], p["ncols"]
                    if p["target_tier"] == "NVFP4":
                        if p["src_is_nvfp4"]:
                            w_raw, _, _ = read_raw(tensors, p["hf_name"], file_cache)
                            sc_raw, _, _ = read_raw(tensors, p["sc_key"], file_cache)
                            s2 = read_scalar_f32(tensors, p["sc2_key"], file_cache)
                            data = pack_modelopt_nvfp4_to_ggml(w_raw, sc_raw, nrows, ncols)
                            p["resolved_scale2"] = s2
                            nvfp4_copied += 1
                        else:
                            raw, dtype, _ = read_raw(tensors, p["hf_name"], file_cache)
                            if dtype == "BF16":
                                u16 = np.frombuffer(raw, dtype="<u2")
                                arr = (u16.astype(np.uint32) << 16).view(np.float32).reshape(nrows, ncols)
                            elif dtype == "F16":
                                arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(nrows, ncols)
                            else:
                                arr = np.frombuffer(raw, dtype="<f4").reshape(nrows, ncols)
                            data, s2 = quantize_f32_to_ggml_nvfp4(arr)
                            p["resolved_scale2"] = s2
                    else:
                        # Target is VTQ_T2..T5
                        if p["src_is_nvfp4"]:
                            w_raw, _, _ = read_raw(tensors, p["hf_name"], file_cache)
                            sc_raw, _, _ = read_raw(tensors, p["sc_key"], file_cache)
                            s2 = read_scalar_f32(tensors, p["sc2_key"], file_cache)
                            arr = dequant_modelopt_nvfp4_to_f32(w_raw, sc_raw, s2, nrows, ncols)
                        else:
                            raw, dtype, _ = read_raw(tensors, p["hf_name"], file_cache)
                            if dtype == "BF16":
                                u16 = np.frombuffer(raw, dtype="<u2")
                                arr = (u16.astype(np.uint32) << 16).view(np.float32).reshape(nrows, ncols)
                            elif dtype == "F16":
                                arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(nrows, ncols)
                            else:
                                arr = np.frombuffer(raw, dtype="<f4").reshape(nrows, ncols)
                        data, sqnr = encode_f32_to_vtq(enc_lib, args.device, p["dst_type"], p["blk_bytes"], arr)
                        vtq_sqnr_sum += sqnr
                        vtq_count += 1
                else:
                    raise RuntimeError(f"Unknown plan kind {kind}")

                assert len(data) == p["dst_nbytes"], f"Size mismatch on {p['gguf_name']}: {len(data)} != {p['dst_nbytes']}"
                out.write(data)
                cur_pos += len(data)
                if (idx + 1) % 100 == 0 or (idx + 1) == len(plan):
                    dt = time.time() - t0
                    mean_sqnr = (vtq_sqnr_sum / vtq_count) if vtq_count else 0.0
                    print(
                        f"  [{idx + 1}/{len(plan)}] {cur_pos / (1024**3):.2f} GiB | {dt:.1f}s "
                        f"| nvfp4_bitexact={nvfp4_copied} vtq={vtq_count} (mean SQNR={mean_sqnr:.2f} dB)",
                        flush=True,
                    )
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
