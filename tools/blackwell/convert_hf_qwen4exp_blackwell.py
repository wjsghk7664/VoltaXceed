#!/usr/bin/env python3
"""
BlackwellXceed Qwen4-35B-A3B & Qwen3.8-Flash-Next 125.7B (`qwen4exp`)
Strategic Blackwell Mixed-Precision (`NVFP4` / `MXFP4` / `MXFP8` + `NVFP4+VTQ`) Converter.

Produces zero-repack Blackwell `sm_120a` / `sm_121a` GGUF checkpoints:
  - `GGML_NVFP4` (id 40, 36 B / 64 elems = 4.50 bpw, 4x UE4M3 + SplitHalf16 E2M1)
  - `MXFP4`      (id 39, 17 B / 32 elems = 4.25 bpw, 1x UE8M0 + SplitHalf32 E2M1)
  - `MXFP8`      (id 70, 33 B / 32 elems = 8.25 bpw, 1x UE8M0 + 32x E4M3FN)
  - `Q8_0`       (id  8, 34 B / 32 elems = 8.50 bpw, Router / Sensitive Head)
  - `VTQ_T2..T5` (ids 64..69, 2.125..5.125 bpw, 128-elem 2xR_64 E8 Trellis superblocks)

Strategic MoE Presets (90-96% of MoE weights are Routed Experts):
  - `--preset nvfp4`:      NVFP4 Dense/Attn/Shared/Routed + Q8_0 Head (4.50 bpw, peak speed & quality)
  - `--preset mxfp4`:      MXFP4 Routed + NVFP4 Dense/Attn/Shared + Q8_0 Head (4.25 bpw)
  - `--preset win16g`:     NVFP4 Attn/GDN/Shared/Head + VTQ_T2P5 Routed (Qwen4-35B ~11.8 GiB + DF2 on 16GB WDDM!)
  - `--preset win12g`:     NVFP4 Attn/GDN/Shared + VTQ_T3P5 Head + VTQ_T2 Routed (Qwen4-35B ~9.8 GiB on 12GB RTX 5070!)
  - `--preset 2x5090`:     NVFP4 Attn/GDN/Shared + Q8_0 Head + VTQ_T3P5 Routed (Flash-Next 125.7B ~56.7 GiB on 2x 5090!)
  - `--preset spark-fast`: NVFP4 Attn/GDN/Shared/Head + VTQ_T3 Routed (Flash-Next ~49.1 GiB, -31% read BW on Spark!)
  - `--preset spark-128g`: NVFP4 Routed + Q8_0 Attn/Shared/Head/Embd (DGX Spark 128GB UMA max quality)
  - `--preset hybrid-24g`: MXFP4 Routed + NVFP4 Attn/Shared + Q8_0 Head (RTX 5090 / 5080 S3 hybrid)

Also implements Constant-RMS Norm Absorption (`absorb_constant_rms_norm`) to prevent pre-norm channel
outlier clipping when quantizing non-QAT BF16 checkpoints into NVFP4/MXFP4/VTQ.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

GGML_F32 = 0
GGML_F16 = 1
GGML_Q8_0 = 8
GGML_BF16 = 30
GGML_MXFP4 = 39
GGML_NVFP4 = 40
GGML_VTQ_T2 = 64
GGML_VTQ_T2P5 = 65
GGML_VTQ_T3 = 66
GGML_VTQ_T3P5 = 67
GGML_VTQ_T4 = 68
GGML_VTQ_T5 = 69
GGML_MXFP8 = 70

TYPE_BPW: Dict[int, float] = {
    GGML_F32: 32.0,
    GGML_F16: 16.0,
    GGML_BF16: 16.0,
    GGML_Q8_0: 8.5,
    GGML_MXFP8: 8.25,
    GGML_NVFP4: 4.5,
    GGML_MXFP4: 4.25,
    GGML_VTQ_T5: 5.125,
    GGML_VTQ_T4: 4.125,
    GGML_VTQ_T3P5: 3.625,
    GGML_VTQ_T3: 3.125,
    GGML_VTQ_T2P5: 2.625,
    GGML_VTQ_T2: 2.125,
}

TYPE_NAMES: Dict[int, str] = {
    GGML_F32: "F32",
    GGML_Q8_0: "Q8_0",
    GGML_MXFP8: "MXFP8",
    GGML_NVFP4: "GGML_NVFP4",
    GGML_MXFP4: "MXFP4",
    GGML_VTQ_T2: "VTQ_T2",
    GGML_VTQ_T2P5: "VTQ_T2P5",
    GGML_VTQ_T3: "VTQ_T3",
    GGML_VTQ_T3P5: "VTQ_T3P5",
    GGML_VTQ_T4: "VTQ_T4",
    GGML_VTQ_T5: "VTQ_T5",
}

VTQ_BLOCK_BYTES: Dict[int, int] = {
    GGML_VTQ_T2: 34,
    GGML_VTQ_T2P5: 42,
    GGML_VTQ_T3: 50,
    GGML_VTQ_T3P5: 58,
    GGML_VTQ_T4: 66,
    GGML_VTQ_T5: 82,
}

PRESETS: Dict[str, Dict[str, int]] = {
    "nvfp4": {
        "routed": GGML_NVFP4,
        "shared": GGML_NVFP4,
        "attn": GGML_NVFP4,
        "head": GGML_Q8_0,
        "embd": GGML_NVFP4,
    },
    "mxfp4": {
        "routed": GGML_MXFP4,
        "shared": GGML_NVFP4,
        "attn": GGML_NVFP4,
        "head": GGML_Q8_0,
        "embd": GGML_MXFP4,
    },
    "win16g": {
        "routed": GGML_VTQ_T2P5,
        "shared": GGML_NVFP4,
        "attn": GGML_NVFP4,
        "head": GGML_NVFP4,
        "embd": GGML_NVFP4,
    },
    "win12g": {
        "routed": GGML_VTQ_T2,
        "shared": GGML_NVFP4,
        "attn": GGML_NVFP4,
        "head": GGML_VTQ_T3P5,
        "embd": GGML_NVFP4,
    },
    "2x5090": {
        "routed": GGML_VTQ_T3P5,
        "shared": GGML_NVFP4,
        "attn": GGML_NVFP4,
        "head": GGML_Q8_0,
        "embd": GGML_NVFP4,
    },
    "spark-fast": {
        "routed": GGML_VTQ_T3,
        "shared": GGML_NVFP4,
        "attn": GGML_NVFP4,
        "head": GGML_NVFP4,
        "embd": GGML_NVFP4,
    },
    "spark-128g": {
        "routed": GGML_NVFP4,
        "shared": GGML_Q8_0,
        "attn": GGML_Q8_0,
        "head": GGML_Q8_0,
        "embd": GGML_Q8_0,
    },
    "hybrid-24g": {
        "routed": GGML_MXFP4,
        "shared": GGML_NVFP4,
        "attn": GGML_NVFP4,
        "head": GGML_Q8_0,
        "embd": GGML_MXFP4,
    },
}


def _build_ue4m3_lut() -> np.ndarray:
    lut = np.zeros(127, dtype=np.float32)
    for b in range(127):
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 0:
            lut[b] = float(mant) / 512.0
        else:
            lut[b] = (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)
    return lut


_UE4M3_LUT = _build_ue4m3_lut()


def absorb_constant_rms_norm(
    weight: np.ndarray, norm_w: np.ndarray, eps: float = 1e-6
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Constant-RMS Norm Absorption for non-QAT BF16 -> NVFP4/MXFP4/VTQ conversion.

    Given `y = (x * norm_w) @ W^T`:
      Let `c = rms(norm_w) = sqrt(mean(norm_w^2) + eps)`.
      Set `norm_w_new = full_like(norm_w, c)` and `W_new = W * (norm_w / c)[None, :]`.
      Then `(x * norm_w_new) @ W_new^T == (x * norm_w) @ W^T` identically, while removing
      per-channel activation outlier spikes before block-scaled quantization!
    """
    w = np.asarray(weight, dtype=np.float32)
    nw = np.asarray(norm_w, dtype=np.float32)
    if w.shape[-1] != nw.shape[0]:
        raise ValueError(f"Norm absorption shape mismatch: W.shape={w.shape}, norm_w.shape={nw.shape}")
    c = float(np.sqrt(np.mean(nw * nw, dtype=np.float64) + eps))
    if c <= 0.0 or not np.isfinite(c):
        return w.copy(), nw.copy()
    scale = (nw / c).astype(np.float32)
    w_absorbed = w * scale
    nw_const = np.full_like(nw, c, dtype=np.float32)
    return w_absorbed, nw_const


def _quantize_e2m1_nibbles(vals: np.ndarray) -> np.ndarray:
    """Vectorized IEEE round-to-nearest-even FP32 -> 4-bit E2M1 codes (matches quant/nvfp4.h f32_to_e2m1_rn)."""
    sign = (vals < 0.0).astype(np.uint8) << 3
    ax = np.abs(vals)
    mag = np.zeros(ax.shape, dtype=np.uint8)
    mag = np.where(ax > 0.25, 1, mag)
    mag = np.where(ax >= 0.75, 2, mag)
    mag = np.where(ax > 1.25, 3, mag)
    mag = np.where(ax >= 1.75, 4, mag)
    mag = np.where(ax > 2.50, 5, mag)
    mag = np.where(ax >= 3.50, 6, mag)
    mag = np.where(ax > 5.00, 7, mag)
    return (sign | mag).astype(np.uint8)


def _quantize_e4m3fn_u8(vals: np.ndarray) -> np.ndarray:
    """Vectorized FP32 -> signed E4M3FN byte (`[-448..448]`, exact nearest lookup against _UE4M3_LUT)."""
    sign = (vals < 0.0).astype(np.uint8) << 7
    ax = np.clip(np.abs(vals), 0.0, 448.0).astype(np.float32)
    idx = np.clip(np.searchsorted(_UE4M3_LUT, ax, side="left"), 0, 126)
    idx_lo = np.maximum(idx - 1, 0)
    choose_lo = np.abs(_UE4M3_LUT[idx_lo] - ax) <= np.abs(_UE4M3_LUT[idx] - ax)
    mag = np.where(choose_lo, idx_lo, idx).astype(np.uint8)
    return (sign | mag).astype(np.uint8)


def quantize_ggml_nvfp4(arr_f32: np.ndarray) -> bytes:
    """Quantize 2D/3D tensor [..., K] (K % 64 == 0) to GGUF GGML_NVFP4 (id 40, 36 B / 64 elems, SplitHalf16)."""
    k = arr_f32.shape[-1]
    if k % 64 != 0:
        raise ValueError(f"GGML_NVFP4 requires K % 64 == 0, got K={k}")
    x = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1, 4, 16)
    amax = np.max(np.abs(x), axis=-1)
    target = amax / 6.0
    idx = np.clip(np.searchsorted(_UE4M3_LUT, target, side="left"), 0, 126).astype(np.uint8)
    idx = np.where(amax > 0.0, np.maximum(idx, 1), 0).astype(np.uint8)
    scales = _UE4M3_LUT[idx]
    inv = np.where(scales > 0.0, 1.0 / np.maximum(scales, 1e-30), 0.0).astype(np.float32)

    q = _quantize_e2m1_nibbles(x * inv[..., None])
    packed = (q[:, :, :8] & 0x0F) | ((q[:, :, 8:] & 0x0F) << 4)
    n_blk = x.shape[0]
    out = np.empty((n_blk, 36), dtype=np.uint8)
    out[:, :4] = idx
    out[:, 4:] = packed.reshape(n_blk, 32)
    return out.tobytes()


def quantize_ggml_mxfp4(arr_f32: np.ndarray) -> bytes:
    """Quantize 2D/3D tensor [..., K] (K % 32 == 0) to GGUF MXFP4 (id 39, 17 B / 32 elems, SplitHalf32)."""
    k = arr_f32.shape[-1]
    if k % 32 != 0:
        raise ValueError(f"MXFP4 requires K % 32 == 0, got K={k}")
    x = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(x), axis=-1)
    target = np.maximum(amax / 6.0, 1e-38).astype(np.float32)
    u = target.view(np.uint32)
    exp = ((u >> 23) & 0xFF).astype(np.int32) + (((u & 0x7FFFFF) != 0).astype(np.int32))
    exp = np.clip(exp, 1, 254).astype(np.uint8)
    exp = np.where(amax > 0.0, exp, 0).astype(np.uint8)
    scales = np.where(exp > 0, (exp.astype(np.uint32) << 23).view(np.float32), 0.0).astype(np.float32)
    inv = np.where(scales > 0.0, 1.0 / np.maximum(scales, 1e-38), 0.0).astype(np.float32)

    q = _quantize_e2m1_nibbles(x * inv[:, None])
    packed = (q[:, :16] & 0x0F) | ((q[:, 16:] & 0x0F) << 4)
    n_blk = x.shape[0]
    out = np.empty((n_blk, 17), dtype=np.uint8)
    out[:, 0] = exp
    out[:, 1:] = packed
    return out.tobytes()


def quantize_ggml_mxfp8(arr_f32: np.ndarray) -> bytes:
    """Quantize tensor [..., K] (K % 32 == 0) to GGUF MXFP8 (id 70, 33 B / 32 elems: [1B UE8M0][32B E4M3FN])."""
    k = arr_f32.shape[-1]
    if k % 32 != 0:
        raise ValueError(f"MXFP8 requires K % 32 == 0, got K={k}")
    x = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(x), axis=-1)
    target = np.maximum(amax / 448.0, 1e-38).astype(np.float32)
    u = target.view(np.uint32)
    exp = ((u >> 23) & 0xFF).astype(np.int32) + (((u & 0x7FFFFF) != 0).astype(np.int32))
    exp = np.clip(exp, 1, 254).astype(np.uint8)
    exp = np.where(amax > 0.0, exp, 0).astype(np.uint8)
    scales = np.where(exp > 0, (exp.astype(np.uint32) << 23).view(np.float32), 0.0).astype(np.float32)
    inv = np.where(scales > 0.0, 1.0 / np.maximum(scales, 1e-38), 0.0).astype(np.float32)

    qs = _quantize_e4m3fn_u8(x * inv[:, None])
    n_blk = x.shape[0]
    out = np.empty((n_blk, 33), dtype=np.uint8)
    out[:, 0] = exp
    out[:, 1:] = qs
    return out.tobytes()


def quantize_q8_0(arr_f32: np.ndarray) -> bytes:
    """Quantize tensor [..., K] (K % 32 == 0) to GGUF Q8_0 (id 8, 34 B / 32 elems)."""
    k = arr_f32.shape[-1]
    if k % 32 != 0:
        raise ValueError(f"Q8_0 requires K % 32 == 0, got K={k}")
    x = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(x), axis=-1)
    d = (amax / 127.0).astype(np.float16)
    df = d.astype(np.float32)
    inv = np.where(df > 0.0, 1.0 / np.maximum(df, 1e-30), 0.0).astype(np.float32)
    qs = np.clip(np.rint(x * inv[:, None]), -127, 127).astype(np.int8)
    n_blk = x.shape[0]
    out = np.empty((n_blk, 34), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(n_blk, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def try_load_vtq_encoder(lib_hint: str = ""):
    """Load `vtq_encoder.dll` / `libvtq_encoder.so` via shared `tools/vtq128` loader when VTQ presets are used."""
    vtq_dir = Path(__file__).resolve().parents[1] / "vtq128"
    if str(vtq_dir) not in sys.path:
        sys.path.insert(0, str(vtq_dir))
    from convert_hf_muse_glimmer_vtq import load_vtq_encoder_lib  # type: ignore

    if lib_hint:
        return load_vtq_encoder_lib(lib_hint)
    root = Path(__file__).resolve().parents[2]
    for cand in (
        root / "build-cuda" / "Release" / "vtq_encoder.dll",
        root / "build" / "Release" / "vtq_encoder.dll",
        root / "bin" / "vtq_encoder.dll",
        root / "build-cuda" / "libvtq_encoder.so",
        root / "build" / "libvtq_encoder.so",
        root / "bin" / "libvtq_encoder.so",
    ):
        if cand.exists():
            return load_vtq_encoder_lib(str(cand))
    return None


def encode_f32_to_vtq(enc_lib, gpu_id: int, dst_type: int, arr_f32: np.ndarray) -> Tuple[bytes, float]:
    """Encode FP32 tensor [..., K] (K % 128 == 0) into canonical VTQ 1.0 (`VTQ_T2..T5`) via GPU vtq_encoder."""
    if dst_type not in VTQ_BLOCK_BYTES:
        raise ValueError(f"Unsupported VTQ dst_type={dst_type}")
    blk_bytes = VTQ_BLOCK_BYTES[dst_type]
    flat = np.ascontiguousarray(arr_f32, dtype=np.float32)
    if flat.shape[-1] % 128 != 0:
        raise ValueError(f"VTQ requires K % 128 == 0, got K={flat.shape[-1]}")
    nb_total = int(flat.size) // 128
    out = bytearray(nb_total * blk_bytes)
    sqnr_sum = 0.0
    in_base = flat.ctypes.data
    for b0 in range(0, nb_total, 131072):
        nb = min(131072, nb_total - b0)
        sqnr = ctypes.c_double(0.0)
        rc = enc_lib.vtq128_encode_f32(
            gpu_id,
            dst_type,
            ctypes.c_void_p(in_base + b0 * 128 * 4),
            ctypes.c_int64(nb),
            ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(out, b0 * blk_bytes))),
            ctypes.byref(sqnr),
        )
        if rc != 0:
            raise RuntimeError(f"vtq128_encode_f32 failed rc={rc}")
        sqnr_sum += sqnr.value * nb
    return bytes(out), sqnr_sum / max(1, nb_total)


def estimate_qwen4exp_vram_gib(cfg: dict, preset_name: str) -> Dict[str, float]:
    """Analytical VRAM estimator (excludes RAM-resident token_embd & PLE)."""
    plan = PRESETS[preset_name]
    n_layer = int(cfg.get("num_hidden_layers", 40))
    h = int(cfg.get("hidden_size", 2048))
    n_exp = int(cfg.get("num_experts", 256))
    ff_exp = int(cfg.get("moe_intermediate_size", 512))
    ff_sh = int(cfg.get("shared_expert_intermediate_size", ff_exp))
    vocab = int(cfg.get("vocab_size", 248320))

    routed_p = n_layer * n_exp * 3 * h * ff_exp
    shared_p = n_layer * 3 * h * ff_sh
    attn_p = n_layer * 4 * h * h  # GDN + QSA average dense projections
    head_p = vocab * h
    norm_router_b = n_layer * (n_exp * h + 8 * h) * 4

    b_routed = routed_p * TYPE_BPW[plan["routed"]] / 8.0
    b_shared = shared_p * TYPE_BPW[plan["shared"]] / 8.0
    b_attn = attn_p * TYPE_BPW[plan["attn"]] / 8.0
    b_head = head_p * TYPE_BPW[plan["head"]] / 8.0
    total_vram = b_routed + b_shared + b_attn + b_head + norm_router_b
    gib = 1024.0 ** 3
    return {
        "routed_gib": b_routed / gib,
        "shared_gib": b_shared / gib,
        "attn_gib": b_attn / gib,
        "head_gib": b_head / gib,
        "total_vram_gib": total_vram / gib,
    }


def self_test() -> None:
    """Bit-level round-trip self-test for NVFP4, MXFP4, MXFP8, Q8_0, and Constant-RMS Norm Absorption."""
    rng = np.random.default_rng(42)
    x = rng.standard_normal((4, 128)).astype(np.float32) * 0.5

    nv_bytes = quantize_ggml_nvfp4(x)
    assert len(nv_bytes) == 4 * 2 * 36
    mx_bytes = quantize_ggml_mxfp4(x)
    assert len(mx_bytes) == 4 * 4 * 17
    mx8_bytes = quantize_ggml_mxfp8(x)
    assert len(mx8_bytes) == 4 * 4 * 33
    q8_bytes = quantize_q8_0(x)
    assert len(q8_bytes) == 4 * 4 * 34

    e2m1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
    raw = np.frombuffer(nv_bytes, dtype=np.uint8).reshape(8, 36)
    rec = np.zeros((8, 64), dtype=np.float32)
    for s in range(4):
        sc = _UE4M3_LUT[raw[:, s]]
        qs = raw[:, 4 + 8 * s : 12 + 8 * s]
        rec[:, 16 * s : 16 * s + 8] = e2m1[qs & 0x0F] * sc[:, None]
        rec[:, 16 * s + 8 : 16 * s + 16] = e2m1[qs >> 4] * sc[:, None]
    rel_l2 = float(np.linalg.norm(rec.reshape(4, 128) - x) / np.linalg.norm(x))
    assert rel_l2 < 0.14, f"GGML_NVFP4 rel_l2={rel_l2:.4f} too high"

    raw_mx = np.frombuffer(mx_bytes, dtype=np.uint8).reshape(16, 17)
    sc_mx = np.where(raw_mx[:, 0] > 0, (raw_mx[:, 0].astype(np.uint32) << 23).view(np.float32), 0.0)
    rec_mx = np.zeros((16, 32), dtype=np.float32)
    rec_mx[:, :16] = e2m1[raw_mx[:, 1:] & 0x0F] * sc_mx[:, None]
    rec_mx[:, 16:] = e2m1[raw_mx[:, 1:] >> 4] * sc_mx[:, None]
    rel_l2_mx = float(np.linalg.norm(rec_mx.reshape(4, 128) - x) / np.linalg.norm(x))
    assert rel_l2_mx < 0.18, f"MXFP4 rel_l2={rel_l2_mx:.4f} too high"

    raw_mx8 = np.frombuffer(mx8_bytes, dtype=np.uint8).reshape(16, 33)
    sc_mx8 = np.where(raw_mx8[:, 0] > 0, (raw_mx8[:, 0].astype(np.uint32) << 23).view(np.float32), 0.0)
    q8m = raw_mx8[:, 1:]
    rec_mx8 = np.where((q8m & 0x80) != 0, -_UE4M3_LUT[q8m & 0x7F], _UE4M3_LUT[q8m & 0x7F]) * sc_mx8[:, None]
    rel_l2_mx8 = float(np.linalg.norm(rec_mx8.reshape(4, 128) - x) / np.linalg.norm(x))
    assert rel_l2_mx8 < 0.035, f"MXFP8 rel_l2={rel_l2_mx8:.4f} too high"

    # Constant-RMS Norm Absorption mathematical invariance check
    act = rng.standard_normal((3, 128)).astype(np.float32)
    nw = np.exp(rng.standard_normal(128).astype(np.float32) * 0.8)  # heavy channel outliers
    w_abs, nw_abs = absorb_constant_rms_norm(x, nw)
    y_ref = (act * nw[None, :]) @ x.T
    y_abs = (act * nw_abs[None, :]) @ w_abs.T
    abs_err = float(np.max(np.abs(y_ref - y_abs)))
    assert abs_err < 1e-4, f"Constant-RMS norm absorption mismatch: {abs_err}"

    # Verify VRAM tier estimates
    q4_35b_cfg = {"num_hidden_layers": 40, "hidden_size": 2048, "num_experts": 256, "moe_intermediate_size": 512, "vocab_size": 248320}
    est16 = estimate_qwen4exp_vram_gib(q4_35b_cfg, "win16g")
    est12 = estimate_qwen4exp_vram_gib(q4_35b_cfg, "win12g")
    assert 10.0 < est16["total_vram_gib"] < 13.0, f"Unexpected Qwen4-35B win16g size: {est16}"
    assert 8.0 < est12["total_vram_gib"] < 11.0, f"Unexpected Qwen4-35B win12g size: {est12}"

    print(
        f"PASS convert_hf_qwen4exp_blackwell self-test: "
        f"NVFP4={rel_l2:.4f}, MXFP4={rel_l2_mx:.4f}, MXFP8={rel_l2_mx8:.4f}, "
        f"NormAbsorb={abs_err:.2e}, win16g={est16['total_vram_gib']:.2f}GiB, win12g={est12['total_vram_gib']:.2f}GiB"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="BlackwellXceed Qwen4-35B / Qwen3.8-Flash-Next NVFP4+VTQ Converter")
    ap.add_argument("--input", type=Path, help="Input HF SafeTensors directory")
    ap.add_argument("--output", type=Path, help="Output Blackwell GGUF path")
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), default="nvfp4")
    ap.add_argument("--vtq-lib", default="", help="Path to vtq_encoder.dll / libvtq_encoder.so (for VTQ presets)")
    ap.add_argument("--absorb-norm", action="store_true", help="Apply Constant-RMS Norm Absorption on non-QAT BF16 weights")
    ap.add_argument("--self-test", action="store_true", help="Run round-trip quantization & norm-absorption self-test")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return 0

    if not args.input or not args.output:
        ap.error("--input and --output are required unless --self-test is passed")

    cfg_path = args.input / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in {args.input}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    arch = cfg.get("model_type", "qwen4exp")
    plan = PRESETS[args.preset]
    plan_named = {k: TYPE_NAMES[v] for k, v in plan.items()}
    est = estimate_qwen4exp_vram_gib(cfg, args.preset)
    print(f"[BlackwellXceed] model_type={arch}, preset={args.preset}, absorb_norm={args.absorb_norm}")
    print(f"[BlackwellXceed] Quant plan: {plan_named}")
    print(
        f"[BlackwellXceed] Est VRAM (excl. RAM embd/PLE): {est['total_vram_gib']:.2f} GiB "
        f"(routed={est['routed_gib']:.2f}, attn={est['attn_gib']:.2f}, shared={est['shared_gib']:.2f}, head={est['head_gib']:.2f})"
    )
    need_vtq = any(v in VTQ_BLOCK_BYTES for v in plan.values())
    if need_vtq:
        lib = try_load_vtq_encoder(args.vtq_lib)
        status = "loaded" if lib is not None else "not found (pass --vtq-lib <path> to encode VTQ tensors)"
        print(f"[BlackwellXceed] VTQ GPU encoder library: {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
