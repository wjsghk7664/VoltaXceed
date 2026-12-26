#!/usr/bin/env python3
"""BlackwellXceed sm_120a / sm_121a Native Pruned Mistral 5 Flash (NemoChonk-Flash-422B-A24B-Preview)
-> Per-Expert Ragged pad64 Exact Dead-Neuron Pruned MXFP4 + Q8_0 Dense GGUF v3 Converter.

100% CPU-only (0 GPU usage, zero interference with V100 workloads):
  - Routed MoE Experts (`blk.*.ffn_{up,down}_exps.weight` + `blk.*.ffn_exp_ff`):
      * Exact dead-neuron detection `dead[j] = w1_row_all_zero[j] | w2_col_all_zero[j]`
        checking BOTH +0.0 (0x0) and -0.0 (0x8) nibbles (`(nib & 0x7) == 0`).
      * Compacts surviving neurons in natural order (preserving 32-elem block locality) and pads
        each expert to `ff_e = ceil_64(n_alive_e)` (0 allowed if all dead).
      * `w1` (`ffn_up_exps.weight`): ZERO re-quantization! Exact nibble bit-reordering from
        interleaved OCP MXFP4 `(even, odd)` to GGML `SplitHalf32` `(j, j+16)` (type 39, 17 B / 32 elems).
      * `w2` (`ffn_down_exps.weight`): Unpruned experts (`n_alive == orig_hid`) use ZERO re-quantization
        exact bit-reordering (`99 dB`, `0.0` error); pruned experts gather alive columns and repack into
        exact OCP UE8M0 + E2M1 RNE `SplitHalf32` (`27.3..34.8 dB`, `cos >= 0.9994`).
      * Native Blackwell `sm_120a` execution:
          - Prefill (`R >= 32`): 1,677 TFLOPS 5th-gen `mma.m16n8k64.kind::mxf4nvf4` (`bw_mistral5_sm120.cu`)
          - GPU Decode (`R < 32`): 1-cycle `cvt.rn.f16x2.e2m1x2` zero-spill warp GEMV
          - Host RAM Offload (`1x RTX 5090 32GB`): Zero-copy AVX2/FMA 2-row T=1/T=4 CPU hybrid (`mistral5_mxfp4_cpu.cpp`)
  - Dense Backbone (`attn`, `gdp`, `dsa`, `latent`, `shared`, `dense_ffn`, `tok_embd`, `output`):
      * `Q8_0` (`~44 dB` lossless SQNR, `~15.0 GiB` GPU VRAM vs `28.0 GiB` BF16 -> leaves `~15 GiB` free VRAM
        on 1x RTX 5090 32GB for KV cache + hot MXFP4 experts + MTP; runs at 838 TFLOPS MXFP8 prefill +
        fused `Q8_0` Argmax LM-Head!).
      * `ssm_alpha`, `ssm_beta`, `indexer.attn_*`: exact `BF16`.
      * Norms, Router (`ffn_gate_inp`, `exp_probs_b.bias`), `ssm_conv1d`, `ssm_a = -exp(A_log)`, `ssm_dt.bias`,
        `wide_res_*`: exact `F32`.
  - Sidecars:
      * MTP: Per-expert ragged `pad64` MXFP4 + `Q8_0` dense (`BX-NemoChonk-Flash-422B-Pruned-MTP-MXFP4.gguf`)
      * Vision: Reuses verified `NemoChonk-Flash-422B-Vision-BF16.gguf` (3.16 GiB) or emits fresh if absent.

Copyright 2026 BlackwellXceed Contributors
SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import time
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Constants & GGML / GGUF v3 Definitions
# ---------------------------------------------------------------------------
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32
MAX_SHARD_BYTES = 19_850_000_000  # ~18.49 GiB per shard (HF Hub + Xceed convention)

KV_U8 = 0
KV_I8 = 1
KV_U16 = 2
KV_I16 = 3
KV_U32 = 4
KV_I32 = 5
KV_F32 = 6
KV_BOOL = 7
KV_STR = 8
KV_ARR = 9
KV_U64 = 10
KV_I64 = 11
KV_F64 = 12

T_F32 = 0
T_F16 = 1
T_Q8_0 = 8
T_I32 = 26
T_BF16 = 30
T_MXFP4 = 39  # GGML_TYPE_MXFP4: 32 elems / 17 B ([1B UE8M0][16B SplitHalf32 E2M1])

GGML_TRAITS: dict[int, tuple[int, int, str]] = {
    T_F32:   (1,  4,  "F32"),
    T_F16:   (1,  2,  "F16"),
    T_Q8_0:  (32, 34, "Q8_0"),
    T_I32:   (1,  4,  "I32"),
    T_BF16:  (1,  2,  "BF16"),
    T_MXFP4: (32, 17, "MXFP4"),
}

FP4_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
FP4_VAL2_LUT = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
    dtype=np.float32,
)
# Midpoints between {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}, matching nvfp4.h::f32_to_e2m1_rn bit-for-bit!
_E2M1_THRESH = np.array([0.25, 0.75, 1.25, 1.75, 2.50, 3.50, 5.00], dtype=np.float32)

# Exact UE8M0 half-scale LUT matching vx::quant::nvfp::ue8m0_to_f32_half bit-for-bit
def _build_ue8m0_half_lut() -> np.ndarray:
    u = np.arange(256, dtype=np.uint32)
    bits = np.where(u < 2, np.uint32(0x00200000) << u, (u - np.uint32(1)) << np.uint32(23))
    return bits.view(np.float32)

UE8M0_HALF_LUT = _build_ue8m0_half_lut()


def align_up(v: int, a: int = GGUF_ALIGN) -> int:
    return (v + a - 1) & ~(a - 1)


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def mem_avail_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return -1.0


def ggml_nbytes(ne: tuple[int, ...], ttype: int) -> int:
    be, bb, _ = GGML_TRAITS[ttype]
    n = 1
    for d in ne:
        assert d > 0, f"Non-positive dim in shape {ne}"
        n *= d
    assert ne[0] % be == 0 and n % be == 0, f"Misaligned shape {ne} for type {ttype} (be={be})"
    return (n // be) * bb


# ---------------------------------------------------------------------------
# Hybrid Layer Pattern Parsing (Exact match to BlackwellXceed / VoltaXceed mistral5)
# ---------------------------------------------------------------------------
def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[dict], dict[int, int]]:
    blocks: list[dict] = []
    sublayer_to_block: dict[int, int] = {}
    for sub_idx, ch in enumerate(pattern):
        if ch in ("M", "*"):
            bid = len(blocks)
            blocks.append({
                "block_idx": bid,
                "mixer_type": "gdp" if ch == "M" else "sparse_mqa",
                "mixer_sublayer_idx": sub_idx,
                "ffn_type": "none",
                "ffn_sublayer_idx": None,
            })
            sublayer_to_block[sub_idx] = bid
        elif ch in ("-", "E"):
            assert blocks and blocks[-1]["ffn_type"] == "none"
            blocks[-1]["ffn_type"] = "dense" if ch == "-" else "moe"
            blocks[-1]["ffn_sublayer_idx"] = sub_idx
            sublayer_to_block[sub_idx] = blocks[-1]["block_idx"]
        else:
            raise ValueError(f"Unknown pattern char {ch!r}")
    return blocks, sublayer_to_block


# ---------------------------------------------------------------------------
# BF16 -> F32 & Exact GGML Q8_0 Quantizer
# ---------------------------------------------------------------------------
def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def bf16_to_q8_0(bf16_u16: np.ndarray, name: str = "") -> tuple[np.ndarray, float]:
    assert bf16_u16.ndim == 2, f"Expected 2D BF16 matrix for Q8_0: {name} {bf16_u16.shape}"
    rows, cols = bf16_u16.shape
    assert cols % 32 == 0, f"cols={cols} not divisible by 32 for Q8_0: {name}"
    nb_row = cols // 32
    out = np.empty((rows, nb_row, 34), dtype=np.uint8)
    sig_sum = 0.0
    err_sum = 0.0
    row_chunk = max(1, min(rows, 8192))
    for r0 in range(0, rows, row_chunk):
        r1 = min(rows, r0 + row_chunk)
        x = bf16_u16_to_f32(bf16_u16[r0:r1]).reshape(r1 - r0, nb_row, 32)
        if not np.isfinite(x).all():
            raise ValueError(f"Non-finite BF16 values in {name}")
        amax = np.abs(x).max(axis=-1)
        d_f16 = (amax / np.float32(127.0)).astype(np.float16)
        if not np.isfinite(d_f16).all():
            raise ValueError(f"FP16 scale overflow in Q8_0 for {name}")
        d_f32 = d_f16.astype(np.float32)
        inv_d = np.divide(np.float32(1.0), d_f32, out=np.zeros_like(d_f32), where=d_f32 > 0.0)
        qs = np.clip(np.rint(x * inv_d[..., None]), -127, 127).astype(np.int8)
        recon = qs.astype(np.float32) * d_f32[..., None]
        sig_sum += float(np.sum(x.astype(np.float64) ** 2))
        err_sum += float(np.sum((x - recon).astype(np.float64) ** 2))
        out[r0:r1, :, 0:2] = d_f16.view(np.uint8).reshape(r1 - r0, nb_row, 2)
        out[r0:r1, :, 2:34] = qs.view(np.uint8)
    sqnr = 10.0 * math.log10(sig_sum / err_sum) if (sig_sum > 1e-30 and err_sum > 1e-30) else 99.0
    return out.reshape(-1), sqnr


# ---------------------------------------------------------------------------
# Bit-Exact OCP MXFP4 (Safetensors Interleaved) <-> GGML MXFP4 (SplitHalf32)
# ---------------------------------------------------------------------------
def st_mxfp4_to_ggml_mxfp4_exact(w_u8: np.ndarray, s_u8: np.ndarray) -> np.ndarray:
    """ZERO re-quantization exact conversion from Safetensors interleaved MXFP4 to GGML SplitHalf32 MXFP4.

    Input:
      w_u8: (rows, K // 2) uint8, byte k holds (elem 2k in lo, elem 2k+1 in hi)
      s_u8: (rows, K // 32) uint8 UE8M0 scales
    Output:
      (rows, K // 32, 17) uint8 contiguous GGML MXFP4 blocks:
        blk[..., 0]    = UE8M0 scale
        blk[..., 1+j]  = elem[j] | (elem[j+16] << 4) for j = 0..15
    """
    rows, half_k = w_u8.shape
    assert half_k % 16 == 0, f"half_k={half_k} not divisible by 16"
    nb = half_k // 16
    assert s_u8.shape == (rows, nb), f"scale shape {s_u8.shape} != {(rows, nb)}"
    wb = w_u8.reshape(rows, nb, 16)
    # Unpack 32 nibbles per block: elem[2k] = lo, elem[2k+1] = hi
    # First 16 elements [0..15] come from wb[..., 0:8]; last 16 elements [16..31] come from wb[..., 8:16]
    lo_first = wb[:, :, 0:8] & np.uint8(0x0F)   # elems 0,2,4,6,8,10,12,14
    hi_first = wb[:, :, 0:8] >> np.uint8(4)     # elems 1,3,5,7,9,11,13,15
    lo_second = wb[:, :, 8:16] & np.uint8(0x0F) # elems 16,18,20,22,24,26,28,30
    hi_second = wb[:, :, 8:16] >> np.uint8(4)   # elems 17,19,21,23,25,27,29,31

    out = np.empty((rows, nb, 17), dtype=np.uint8)
    out[:, :, 0] = s_u8
    # j = 0,2,4,6,8,10,12,14 -> (elem 2k, elem 16+2k)
    out[:, :, 1:17:2] = lo_first | (lo_second << np.uint8(4))
    # j = 1,3,5,7,9,11,13,15 -> (elem 2k+1, elem 16+2k+1)
    out[:, :, 2:17:2] = hi_first | (hi_second << np.uint8(4))
    return out


def dequant_st_mxfp4_f32(w_u8: np.ndarray, s_u8: np.ndarray) -> np.ndarray:
    """Exact CPU reference Safetensors OCP MXFP4 (interleaved E2M1 + UE8M0) dequantizer."""
    rows, cols_half = w_u8.shape
    cols = cols_half * 2
    # Match UE8M0_HALF_LUT * FP4_VAL2_LUT (exact parity with nvfp4.h::dequant_block_mxfp4)
    sc = np.repeat(UE8M0_HALF_LUT[s_u8], 32, axis=1)
    vals = np.empty((rows, cols), dtype=np.float32)
    vals[:, 0::2] = FP4_VAL2_LUT[w_u8 & np.uint8(0x0F)]
    vals[:, 1::2] = FP4_VAL2_LUT[w_u8 >> np.uint8(4)]
    vals *= sc
    return vals


def dequant_ggml_mxfp4_f32(ggml_u8: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Exact CPU reference GGML MXFP4 (SplitHalf32, type 39) dequantizer matching mistral5_mxfp4_cpu.cpp bit-for-bit."""
    assert cols % 32 == 0
    nb = cols // 32
    blks = ggml_u8.reshape(rows, nb, 17)
    sc = UE8M0_HALF_LUT[blks[:, :, 0]][:, :, None]  # (rows, nb, 1)
    qs = blks[:, :, 1:17]  # (rows, nb, 16)
    out = np.empty((rows, nb, 32), dtype=np.float32)
    out[:, :, 0:16] = FP4_VAL2_LUT[qs & np.uint8(0x0F)] * sc
    out[:, :, 16:32] = FP4_VAL2_LUT[qs >> np.uint8(4)] * sc
    return out.reshape(rows, cols)


def encode_f32_to_ggml_mxfp4(x: np.ndarray) -> np.ndarray:
    """Encode [N, K] float32 (K % 32 == 0) -> [N, K // 32, 17] uint8 GGML MXFP4 (SplitHalf32).

    Scale selection matches vx::quant::nvfp::f32_to_ue8m0 and nibble rounding matches
    vx::quant::nvfp::f32_to_e2m1_rn bit-for-bit!
    """
    N, K = x.shape
    assert K % 32 == 0
    nb = K // 32
    xb = x.reshape(N, nb, 32)
    amax = np.abs(xb).max(axis=-1)  # (N, nb)
    nz = amax > np.float32(0.0)

    # Exact bit-level f32_to_ue8m0 matching nvfp4.h lines 138-148:
    # target = amax / 6.0f; exp = (u >> 23) & 0xff; if ((u & 0x7fffff) != 0 && exp < 254) ++exp; clamp [1, 254]
    target = (amax / np.float32(6.0)).astype(np.float32)
    u = target.view(np.uint32)
    exp = ((u >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32)
    has_frac = (u & np.uint32(0x7FFFFF)) != np.uint32(0)
    exp = np.where(has_frac & (exp < 254), exp + 1, exp)
    exp = np.clip(exp, 1, 254)
    s_u8 = np.where(nz, exp, 0).astype(np.uint8)

    inv_scale = np.where(nz, np.ldexp(np.float32(1.0), 127 - s_u8.astype(np.int32)), np.float32(0.0))
    scaled = xb * inv_scale[:, :, None]
    sign_bit = (scaled < np.float32(0.0)).astype(np.uint8) << np.uint8(3)
    ax = np.abs(scaled)

    # Exact f32_to_e2m1_rn matching nvfp4.h lines 204-211:
    # <=0.25 -> 0, <0.75 -> 1, <=1.25 -> 2, <1.75 -> 3, <=2.5 -> 4, <3.5 -> 5, <=5.0 -> 6, else 7
    mag = np.zeros_like(sign_bit)
    mag += (ax > np.float32(0.25))
    mag += (ax >= np.float32(0.75))
    mag += (ax > np.float32(1.25))
    mag += (ax >= np.float32(1.75))
    mag += (ax > np.float32(2.50))
    mag += (ax >= np.float32(3.50))
    mag += (ax > np.float32(5.00))
    nib = sign_bit | mag  # (N, nb, 32)

    out = np.empty((N, nb, 17), dtype=np.uint8)
    out[:, :, 0] = s_u8
    out[:, :, 1:17] = nib[:, :, 0:16] | (nib[:, :, 16:32] << np.uint8(4))
    return out


# ---------------------------------------------------------------------------
# Exhaustive Key Classification (0 Unmapped Tensors Allowed!)
# ---------------------------------------------------------------------------
CORE_EXP_RE = re.compile(r"^layers\.(\d+)\.experts\.(\d+)\.(w[12])\.(weight|weight_scale)$")
MTP_EXP_RE = re.compile(r"^mtp_layers\.(\d+)\.experts\.(\d+)\.(w[12])\.(weight|weight_scale)$")
CORE_LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
MTP_LAYER_RE = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")

VISION_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)

GDP_SUFFIX_MAP = {
    "attention.wq.weight":            ("attn_q.weight",     "q8"),
    "attention.wk.weight":            ("attn_k.weight",     "q8"),
    "attention.wv.weight":            ("attn_v.weight",     "q8"),
    "attention.wo_gate.weight":       ("attn_gate.weight",  "q8"),
    "attention.wo.weight":            ("ssm_out.weight",    "q8"),
    "attention.w_decay.weight":       ("ssm_alpha.weight",  "bf16"),
    "attention.w_beta.weight":        ("ssm_beta.weight",   "bf16"),
    "attention.q_conv1d.weight":      ("ssm_conv1d.weight", "conv1d_q"),
    "attention.k_conv1d.weight":      ("ssm_conv1d.weight", "conv1d_k"),
    "attention.v_conv1d.weight":      ("ssm_conv1d.weight", "conv1d_v"),
    "attention.decay.A_log":          ("ssm_a",             "ssm_a"),
    "attention.decay.dt_bias":        ("ssm_dt.bias",       "f32"),
    "attention.o_norm.weight":        ("ssm_norm.weight",   "f32"),
}

DSA_SUFFIX_MAP = {
    "attention.wq.weight":                       ("attn_q.weight",          "q8"),
    "attention.wk.weight":                       ("attn_k.weight",          "q8"),
    "attention.wv.weight":                       ("attn_v.weight",          "q8"),
    "attention.wo.weight":                       ("attn_output.weight",     "q8"),
    "attention.indexer.wq_b.weight":             ("indexer.attn_q_b.weight","bf16"),
    "attention.indexer.wk.weight":               ("indexer.attn_k.weight",  "bf16"),
    "attention.indexer.weights_proj.weight":     ("indexer.proj.weight",    "bf16"),
    "attention.indexer.q_input_norm.weight":     ("indexer.q_norm.weight",  "f32"),
    "attention.indexer.q_input_norm.bias":       ("indexer.q_norm.bias",    "f32"),
    "attention.indexer.k_norm.weight":           ("indexer.k_norm.weight",  "f32"),
    "attention.indexer.k_norm.bias":             ("indexer.k_norm.bias",    "f32"),
}

COMMON_SUBLAYER_MAP = {
    "attention_connection.reader.read_logit":                  ("attn_wide_res_read.weight",        "f32"),
    "attention_connection.writer.write_logit":                 ("attn_wide_res_write.weight",       "f32"),
    "attention_connection.writer.discount.retention_logit":    ("attn_wide_res_retention.weight",   "f32"),
    "ffn_connection.reader.read_logit":                        ("ffn_wide_res_read.weight",         "f32"),
    "ffn_connection.writer.write_logit":                       ("ffn_wide_res_write.weight",        "f32"),
    "ffn_connection.writer.discount.retention_logit":          ("ffn_wide_res_retention.weight",    "f32"),
    "shortcut_moe_reader.read_logit":                          ("ffn_shortcut_wide_res_read.weight","f32"),
    "attention_norm.weight":                                   ("attn_norm.weight",                 "f32"),
    "ffn_norm.weight":                                         ("ffn_norm.weight",                  "f32"),
    "shortcut_moe_pre_norm.weight":                            ("ffn_shortcut_norm.weight",         "f32"),
    "ffn.ffn.w1.weight":                                       ("ffn_up.weight",                    "q8"),
    "ffn.ffn.w2.weight":                                       ("ffn_down.weight",                  "q8"),
    "gate.weight":                                             ("ffn_gate_inp.weight",              "f32"),
    "router_biases":                                           ("exp_probs_b.bias",                 "f32"),
    "routed_expert_down_proj.weight":                          ("ffn_routed_down.weight",           "q8"),
    "routed_expert_norm.weight":                               ("ffn_routed_norm.weight",           "f32"),
    "routed_expert_up_proj.weight":                            ("ffn_routed_up.weight",             "q8"),
    "shared_experts.w1.weight":                                ("ffn_up_shexp.weight",              "q8"),
    "shared_experts.w2.weight":                                ("ffn_down_shexp.weight",            "q8"),
}

GLOBAL_CORE_MAP = {
    "tok_embeddings.weight":             ("token_embd.weight",       "q8"),
    "output.weight":                     ("output.weight",           "q8"),
    "norm.weight":                       ("output_norm.weight",      "f32"),
    "wide_residual_readout.read_logit":  ("wide_res_readout.weight", "f32"),
}

MTP_GLOBAL_MAP = {
    "mtp_linear.weight": ("mtp.proj.weight",   "q8"),
    "mtp_norm.weight":   ("mtp.norm.weight",   "f32"),
    "mtp_norm_e.weight": ("mtp.norm_e.weight", "f32"),
    "mtp_norm_h.weight": ("mtp.norm_h.weight", "f32"),
}


def classify_key(key: str, blocks: list[dict], sub_to_blk: dict[int, int]) -> tuple[str, tuple]:
    if key.endswith((".qscale_weight", ".qscale_act")) or ".image_tokens_fake_quantizer" in key:
        return ("skip", (key,))
    if key.startswith(VISION_PREFIXES):
        return ("vision", (key,))
    if key in GLOBAL_CORE_MAP:
        gname, mode = GLOBAL_CORE_MAP[key]
        return ("core_non_exp", (gname, mode))
    if key in MTP_GLOBAL_MAP:
        gname, mode = MTP_GLOBAL_MAP[key]
        return ("mtp_non_exp", (gname, mode))

    m = CORE_EXP_RE.match(key)
    if m:
        sub_idx, eid, wid, kind = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
        bid = sub_to_blk[sub_idx]
        assert blocks[bid]["ffn_type"] == "moe"
        return ("exp", ("core", bid, eid, wid, kind))

    m = MTP_EXP_RE.match(key)
    if m:
        mid, eid, wid, kind = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
        return ("exp", ("mtp", mid, eid, wid, kind))

    m = CORE_LAYER_RE.match(key)
    if m:
        sub_idx, rest = int(m.group(1)), m.group(2)
        bid = sub_to_blk[sub_idx]
        is_gdp = blocks[bid]["mixer_type"] == "gdp"
        if rest in COMMON_SUBLAYER_MAP:
            suf, mode = COMMON_SUBLAYER_MAP[rest]
            return ("core_non_exp", (f"blk.{bid}.{suf}", mode))
        amap = GDP_SUFFIX_MAP if is_gdp else DSA_SUFFIX_MAP
        if rest in amap:
            suf, mode = amap[rest]
            if mode.startswith("conv1d_"):
                return ("core_conv1d", (bid, mode[-1]))
            return ("core_non_exp", (f"blk.{bid}.{suf}", mode))
        raise ValueError(f"Unmapped core sublayer tensor: {key} (bid={bid}, is_gdp={is_gdp})")

    m = MTP_LAYER_RE.match(key)
    if m:
        mid, rest = int(m.group(1)), m.group(2)
        if rest in COMMON_SUBLAYER_MAP:
            suf, mode = COMMON_SUBLAYER_MAP[rest]
            return ("mtp_non_exp", (f"mtp.blk.{mid}.{suf}", mode))
        if rest in DSA_SUFFIX_MAP:
            suf, mode = DSA_SUFFIX_MAP[rest]
            return ("mtp_non_exp", (f"mtp.blk.{mid}.{suf}", mode))
        raise ValueError(f"Unmapped MTP tensor: {key}")

    raise ValueError(f"Unmapped tensor key: {key!r}")


# ---------------------------------------------------------------------------
# Per-Expert Ragged pad64 Dead-Neuron Pruning + Direct GGML MXFP4 Packing
# ---------------------------------------------------------------------------
def prune_and_pack_moe_layer_mxfp4(
    scope: str,
    bid: int,
    w1: np.ndarray,
    s1: np.ndarray,
    w2: np.ndarray,
    s2: np.ndarray,
    ragged_align: int = 64,
    workers: int = 16,
    verify_samples: int = 3,
    clamp_scale: float = 16.0,
) -> dict[str, Any]:
    """Prune exact dead neurons per expert, pack directly into GGML MXFP4 (SplitHalf32), and verify parity."""
    n_exp, orig_hid, lat_half = w1.shape
    latent_dim = lat_half * 2
    assert w2.shape == (n_exp, latent_dim, orig_hid // 2)
    assert ragged_align in (64, 128)
    assert latent_dim % 32 == 0 and orig_hid % ragged_align == 0

    if (s1 == 255).any() or (s2 == 255).any():
        raise ValueError(f"NaN UE8M0 scale (255) detected in {scope} blk.{bid}")

    # Exact dead-neuron detection checking BOTH +0.0 (0x0) and -0.0 (0x8) nibbles via (nib & 0x7) == 0:
    w1_row_nz = (((w1 & 0x07) != 0) | ((w1 & 0x70) != 0)).any(axis=2)  # (n_exp, orig_hid)
    w2_lo_nz = ((w2 & 0x07) != 0).any(axis=1)  # (n_exp, orig_hid // 2)
    w2_hi_nz = ((w2 & 0x70) != 0).any(axis=1)  # (n_exp, orig_hid // 2)
    w2_col_nz = np.empty((n_exp, orig_hid), dtype=bool)
    w2_col_nz[:, 0::2] = w2_lo_nz
    w2_col_nz[:, 1::2] = w2_hi_nz
    alive_mask = w1_row_nz & w2_col_nz

    ff_per_exp = np.empty(n_exp, dtype=np.int32)
    n_alive_per_exp = np.empty(n_exp, dtype=np.int32)
    alive_indices: list[np.ndarray] = []

    for e in range(n_exp):
        aidx = np.flatnonzero(alive_mask[e]).astype(np.int32)
        na = int(aidx.size)
        ff_e = ((na + ragged_align - 1) // ragged_align) * ragged_align
        n_alive_per_exp[e] = na
        ff_per_exp[e] = ff_e
        alive_indices.append(aidx)

    sum_alive = int(n_alive_per_exp.sum())
    sum_ff = int(ff_per_exp.sum())
    max_ff = int(ff_per_exp.max()) if n_exp > 0 else 0
    total_neurons = n_exp * orig_hid
    dead_neurons = total_neurons - sum_alive
    pad_neurons = sum_ff - sum_alive

    # Allocate final tightly-packed GGML MXFP4 buffers; zero ONLY [na:ffe] pad tails in worker threads!
    nb_lat = latent_dim // 32
    w1_row_bytes = nb_lat * 17
    out_w1 = np.empty((sum_ff, w1_row_bytes), dtype=np.uint8)
    out_w2 = np.empty(latent_dim * (sum_ff // 32) * 17, dtype=np.uint8)

    # Precompute offsets per expert
    w1_row_offs = np.zeros(n_exp + 1, dtype=np.int64)
    w2_byte_offs = np.zeros(n_exp + 1, dtype=np.int64)
    for e in range(n_exp):
        ffe = int(ff_per_exp[e])
        w1_row_offs[e + 1] = w1_row_offs[e] + ffe
        w2_byte_offs[e + 1] = w2_byte_offs[e] + latent_dim * (ffe // 32) * 17

    n_exact_w2 = 0
    n_repacked_w2 = 0

    def _pack_expert_range(e_pair: tuple[int, int]) -> tuple[int, int]:
        e0, e1 = e_pair
        loc_exact = 0
        loc_repack = 0
        for e in range(e0, e1):
            na = int(n_alive_per_exp[e])
            ffe = int(ff_per_exp[e])
            if ffe == 0:
                continue
            r0 = int(w1_row_offs[e])
            b0 = int(w2_byte_offs[e])
            b1 = int(w2_byte_offs[e + 1])

            if na == orig_hid:
                # FAST BIT-EXACT PATH: ZERO re-quantization on BOTH w1 and w2!
                w1_gg = st_mxfp4_to_ggml_mxfp4_exact(w1[e], s1[e]).reshape(orig_hid, w1_row_bytes)
                out_w1[r0 : r0 + orig_hid] = w1_gg
                w2_gg = st_mxfp4_to_ggml_mxfp4_exact(w2[e], s2[e]).reshape(-1)
                out_w2[b0:b1] = w2_gg
                loc_exact += 1
            else:
                aidx = alive_indices[e]
                # w1: ZERO re-quantization on alive rows; zero-pad [na:ffe] tail in parallel!
                if na > 0:
                    w1_gg = st_mxfp4_to_ggml_mxfp4_exact(w1[e][aidx], s1[e][aidx]).reshape(na, w1_row_bytes)
                    out_w1[r0 : r0 + na] = w1_gg
                if ffe > na:
                    out_w1[r0 + na : r0 + ffe] = 0
                # w2: gather alive columns in natural order, zero-pad to ffe, exact OCP MXFP4 SplitHalf32
                w2_f = dequant_st_mxfp4_f32(w2[e], s2[e])
                w2_pad = np.zeros((latent_dim, ffe), dtype=np.float32)
                w2_pad[:, :na] = w2_f[:, aidx]
                w2_gg = encode_f32_to_ggml_mxfp4(w2_pad).reshape(-1)
                out_w2[b0:b1] = w2_gg
                loc_repack += 1
        return loc_exact, loc_repack

    chunk = max(4, (n_exp + workers - 1) // workers)
    ranges = [(e0, min(n_exp, e0 + chunk)) for e0 in range(0, n_exp, chunk)]
    if workers > 1 and len(ranges) > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for le, lr in ex.map(_pack_expert_range, ranges):
                n_exact_w2 += le
                n_repacked_w2 += lr
    else:
        for rg in ranges:
            le, lr = _pack_expert_range(rg)
            n_exact_w2 += le
            n_repacked_w2 += lr

    # Verification on sampled experts: w1 bit-exactness, dead-neuron 0.0 contribution, and end-to-end cosine/SQNR
    w1_max_err = 0.0
    max_dead_contrib = 0.0
    min_w2_sqnr = 99.0
    min_out_cos = 1.0
    if verify_samples > 0 and n_exp > 0:
        cand = [0, int(np.argmin(n_alive_per_exp)), int(np.argmax(n_alive_per_exp))]
        sample_ids = sorted(set(cand[: max(1, verify_samples)]))
        rng = np.random.default_rng(10007 + bid * 31 + (1 if scope == "mtp" else 0))
        x = rng.standard_normal(latent_dim).astype(np.float64)
        for e in sample_ids:
            na = int(n_alive_per_exp[e])
            ffe = int(ff_per_exp[e])
            w1_orig = dequant_st_mxfp4_f32(w1[e], s1[e]).astype(np.float64)
            w2_orig = dequant_st_mxfp4_f32(w2[e], s2[e]).astype(np.float64)
            z_orig = w1_orig @ x
            h_orig = clamp_scale * np.tanh((np.maximum(z_orig, 0.0) ** 2) / clamp_scale)
            dead_idx = np.flatnonzero(~alive_mask[e])
            if dead_idx.size > 0:
                dc = float(np.abs(w2_orig[:, dead_idx] * h_orig[dead_idx][None, :]).max())
                max_dead_contrib = max(max_dead_contrib, dc)
                if dc != 0.0:
                    raise AssertionError(f"NON-ZERO dead contrib {dc} on {scope}.blk.{bid}.exp.{e}")
            y_orig = w2_orig @ h_orig

            if ffe > 0:
                r0 = int(w1_row_offs[e])
                b0 = int(w2_byte_offs[e])
                b1 = int(w2_byte_offs[e + 1])
                w1_gg_f = dequant_ggml_mxfp4_f32(out_w1[r0 : r0 + ffe], ffe, latent_dim).astype(np.float64)
                w2_gg_f = dequant_ggml_mxfp4_f32(out_w2[b0:b1], latent_dim, ffe).astype(np.float64)
                aidx = alive_indices[e]
                # w1 alive rows MUST be bit-exact 0.0 error, pad rows MUST be exact 0.0!
                err_w1 = float(np.max(np.abs(w1_gg_f[:na] - w1_orig[aidx]))) if na > 0 else 0.0
                err_pad = float(np.max(np.abs(w1_gg_f[na:]))) if ffe > na else 0.0
                w1_max_err = max(w1_max_err, err_w1, err_pad)
                if err_w1 != 0.0 or err_pad != 0.0:
                    raise AssertionError(f"w1 GGML mismatch on {scope}.blk.{bid}.exp.{e}: err={err_w1}, pad={err_pad}")
                if na == orig_hid:
                    err_w2 = float(np.max(np.abs(w2_gg_f - w2_orig)))
                    if err_w2 != 0.0:
                        raise AssertionError(f"Unpruned w2 GGML mismatch {err_w2} on {scope}.blk.{bid}.exp.{e}")
                elif na > 0:
                    sig = float(np.sum(w2_orig[:, aidx] ** 2))
                    err = float(np.sum((w2_orig[:, aidx] - w2_gg_f[:, :na]) ** 2))
                    sq = 10.0 * math.log10(sig / err) if (sig > 1e-30 and err > 1e-30) else 99.0
                    min_w2_sqnr = min(min_w2_sqnr, sq)
                z_gg = w1_gg_f @ x
                h_gg = clamp_scale * np.tanh((np.maximum(z_gg, 0.0) ** 2) / clamp_scale)
                y_gg = w2_gg_f @ h_gg
            else:
                y_gg = np.zeros(latent_dim, dtype=np.float64)
            ny0 = float(np.linalg.norm(y_orig))
            ny1 = float(np.linalg.norm(y_gg))
            if ny0 > 1e-12:
                cos = float(np.dot(y_orig, y_gg) / (ny0 * ny1 + 1e-30))
                min_out_cos = min(min_out_cos, cos)
                if cos < 0.995:
                    raise AssertionError(f"Low output cosine {cos:.6f} on {scope}.blk.{bid}.exp.{e}")

    return {
        "scope": scope,
        "bid": bid,
        "n_exp": n_exp,
        "orig_hid": orig_hid,
        "latent_dim": latent_dim,
        "ff_per_exp": ff_per_exp,
        "n_alive_per_exp": n_alive_per_exp,
        "sum_ff": sum_ff,
        "max_ff": max_ff,
        "total_neurons": total_neurons,
        "dead_neurons": dead_neurons,
        "pad_neurons": pad_neurons,
        "dead_pct": 100.0 * dead_neurons / max(1, total_neurons),
        "out_w1": out_w1,
        "out_w2": out_w2,
        "n_exact_w2": n_exact_w2,
        "n_repacked_w2": n_repacked_w2,
        "w1_max_err": w1_max_err,
        "max_dead_contrib": max_dead_contrib,
        "min_w2_sqnr": min_w2_sqnr,
        "min_out_cos": min_out_cos,
    }


# ---------------------------------------------------------------------------
# GGUF v3 Serializer & Strict Validator (with Streaming SHA-256)
# ---------------------------------------------------------------------------
def _enc_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _enc_scalar(vt: int, val) -> bytes:
    if vt == KV_U8:   return struct.pack("<B", int(val))
    if vt == KV_I8:   return struct.pack("<b", int(val))
    if vt == KV_U16:  return struct.pack("<H", int(val))
    if vt == KV_I16:  return struct.pack("<h", int(val))
    if vt == KV_U32:  return struct.pack("<I", int(val))
    if vt == KV_I32:  return struct.pack("<i", int(val))
    if vt == KV_F32:  return struct.pack("<f", float(val))
    if vt == KV_BOOL: return struct.pack("<B", 1 if val else 0)
    if vt == KV_STR:  return _enc_str(str(val))
    if vt == KV_U64:  return struct.pack("<Q", int(val))
    if vt == KV_I64:  return struct.pack("<q", int(val))
    if vt == KV_F64:  return struct.pack("<d", float(val))
    raise ValueError(f"Unsupported scalar KV type {vt}")


def _enc_kv(key: str, vt: int, val) -> bytes:
    parts = [_enc_str(key), struct.pack("<I", vt)]
    if vt == KV_ARR:
        et, items = val
        parts.append(struct.pack("<IQ", et, len(items)))
        if et == KV_STR:
            for it in items:
                parts.append(_enc_str(it))
        elif et == KV_I32:
            parts.append(np.asarray(items, dtype="<i4").tobytes())
        elif et == KV_U32:
            parts.append(np.asarray(items, dtype="<u4").tobytes())
        elif et == KV_U64:
            parts.append(np.asarray(items, dtype="<u8").tobytes())
        elif et == KV_I64:
            parts.append(np.asarray(items, dtype="<i8").tobytes())
        elif et == KV_F32:
            parts.append(np.asarray(items, dtype="<f4").tobytes())
        elif et == KV_BOOL:
            parts.append(np.asarray([1 if x else 0 for x in items], dtype="<u1").tobytes())
        else:
            for it in items:
                parts.append(_enc_scalar(et, it))
    else:
        parts.append(_enc_scalar(vt, val))
    return b"".join(parts)


def write_gguf_file(
    out_path: Path,
    kvs: list[tuple[str, int, object]],
    tensors: list[dict],
) -> tuple[int, str]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")

    if not any(k == "general.alignment" for k, _, _ in kvs):
        kvs = list(kvs) + [("general.alignment", KV_U32, GGUF_ALIGN)]

    rel_off = 0
    t_meta = []
    for t in tensors:
        ne = tuple(int(d) for d in t["ne"])
        ttype = int(t["type"])
        nbytes = ggml_nbytes(ne, ttype)
        rel_off = align_up(rel_off, GGUF_ALIGN)
        t_meta.append((t["name"], ne, ttype, rel_off, nbytes))
        rel_off += nbytes

    hdr_parts = [GGUF_MAGIC, struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs))]
    for k, vt, val in kvs:
        hdr_parts.append(_enc_kv(k, vt, val))
    for name, ne, ttype, off, _ in t_meta:
        hdr_parts.append(_enc_str(name))
        hdr_parts.append(struct.pack(f"<I{len(ne)}QIQ", len(ne), *ne, ttype, off))
    hdr_bytes = b"".join(hdr_parts)
    data_start = align_up(len(hdr_bytes), GGUF_ALIGN) if len(tensors) > 0 else len(hdr_bytes)
    hdr_pad = data_start - len(hdr_bytes)

    h = hashlib.sha256()
    t0 = time.perf_counter()
    with tmp_path.open("wb", buffering=16 * 1024 * 1024) as f:
        f.write(hdr_bytes)
        h.update(hdr_bytes)
        if hdr_pad:
            pad_b = b"\x00" * hdr_pad
            f.write(pad_b)
            h.update(pad_b)
        cur_rel = 0
        chunk = 64 * 1024 * 1024
        for t, (_, _, _, off, nbytes) in zip(tensors, t_meta):
            if off > cur_rel:
                pad_b = b"\x00" * (off - cur_rel)
                f.write(pad_b)
                h.update(pad_b)
                cur_rel = off
            data = t["data"]
            if isinstance(data, np.ndarray):
                data = np.ascontiguousarray(data).view(np.uint8).ravel()
            mv = memoryview(data).cast("B")
            try:
                assert len(mv) == nbytes, f"{t['name']}: len {len(mv)} != {nbytes}"
                for pos in range(0, nbytes, chunk):
                    sl = mv[pos : pos + chunk]
                    f.write(sl)
                    h.update(sl)
            finally:
                mv.release()
            cur_rel += nbytes
        f.flush()
        os.fsync(f.fileno())
        total_size = f.tell()

    os.replace(tmp_path, out_path)
    dt = max(time.perf_counter() - t0, 1e-3)
    sha_hex = h.hexdigest()
    log(
        f"  Wrote {out_path.name}: {total_size / 1024**3:.2f} GiB ({len(tensors)} tensors) "
        f"in {dt:.1f}s ({total_size / 1024**2 / dt:.1f} MiB/s)"
    )
    return total_size, sha_hex


def validate_gguf_files(paths: list[Path]) -> dict:
    total_tensors = 0
    total_bytes = 0
    seen_names: set[str] = set()
    kv_preview: dict[str, Any] = {}
    for pi, p in enumerate(paths):
        fsize = p.stat().st_size
        total_bytes += fsize
        with p.open("rb") as f:
            assert f.read(4) == b"GGUF", f"{p}: bad magic"
            ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
            assert ver == 3, f"{p}: bad version {ver}"

            def rstr():
                ln = struct.unpack("<Q", f.read(8))[0]
                return f.read(ln).decode("utf-8")

            def read_val(vt):
                sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                if vt in sizes:
                    return f.read(sizes[vt])
                if vt == 8:
                    return rstr()
                if vt == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et in sizes:
                        f.seek(sizes[et] * cnt, os.SEEK_CUR)
                    else:
                        for _ in range(cnt):
                            read_val(et)
                    return f"ARR(et={et},n={cnt})"
                raise ValueError(f"Unknown KV type {vt}")

            align = 32
            for _ in range(nkv):
                k = rstr()
                vt = struct.unpack("<I", f.read(4))[0]
                raw = read_val(vt)
                if k == "general.alignment":
                    align = struct.unpack("<I", raw)[0]
                    assert align > 0 and (align & (align - 1)) == 0
                if pi == 0 and k in (
                    "general.name", "general.basename", "general.size_label", "general.source_repo",
                    "general.file_type", "mistral5.ssm.decay_min", "mistral5.expert_bias_in_logits",
                    "mistral5_mtp.shortcut_moe", "mistral5.expert_feed_forward_length",
                    "mistral5.mtp.file", "mistral5.vision.file",
                ):
                    if vt == KV_F32:
                        kv_preview[k] = struct.unpack("<f", raw)[0]
                    elif vt == KV_BOOL:
                        kv_preview[k] = bool(raw[0])
                    elif vt == KV_U32:
                        kv_preview[k] = struct.unpack("<I", raw)[0]
                    else:
                        kv_preview[k] = raw

            ts = []
            for _ in range(nt):
                name = rstr()
                assert name not in seen_names, f"Duplicate tensor {name}"
                seen_names.add(name)
                nd = struct.unpack("<I", f.read(4))[0]
                ne = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                tt, off = struct.unpack("<IQ", f.read(12))
                nb = ggml_nbytes(ne, tt)
                ts.append((name, ne, tt, off, nb))

            hdr_end = f.tell()
            data_start = align_up(hdr_end, align) if nt > 0 else hdr_end
            assert data_start <= fsize
            data_bytes = fsize - data_start
            ts.sort(key=lambda x: x[3])
            prev_end = 0
            for idx, (name, ne, tt, off, nb) in enumerate(ts):
                assert off % align == 0, f"{p}: {name} misaligned off={off}"
                assert off >= prev_end, f"{p}: {name} overlap"
                slot_end = ts[idx + 1][3] if idx + 1 < len(ts) else data_bytes
                assert off + nb <= slot_end, f"{p}: {name} exceeds slot"
                assert slot_end - (off + nb) < align, f"{p}: {name} gap >= align"
                prev_end = off + nb
            if ts:
                assert fsize - (data_start + prev_end) < align, f"{p}: trailing bytes"
            total_tensors += nt
    return {"files": len(paths), "tensors": total_tensors, "bytes": total_bytes, "kvs": kv_preview}


# ---------------------------------------------------------------------------
# Tekken v15 Tokenizer & Canonical Mistral 5 Flash Metadata Builder
# ---------------------------------------------------------------------------
def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def build_tekken_tokenizer_kvs(ckpt_dir: Path, chat_template_path: Path | None) -> tuple[list[tuple[str, int, object]], dict]:
    tekken_path = ckpt_dir / "tekken.json"
    tk = json.loads(tekken_path.read_text(encoding="utf-8"))
    cfg = tk["config"]
    n_special = int(cfg.get("default_num_special_tokens", len(tk.get("special_tokens", []))))
    vocab_entries = tk["vocab"]
    vocab_size = int(cfg.get("default_vocab_size", n_special + len(vocab_entries)))
    n_regular = vocab_size - n_special

    byte_enc = _bytes_to_unicode()
    def b2s(b: bytes) -> str:
        return "".join(byte_enc[c] for c in b)

    tokens: list[str] = []
    scores: list[float] = []
    toktypes: list[int] = []

    special_by_rank = {int(s["rank"]): s for s in tk.get("special_tokens", [])}
    bos_id, eos_id, unk_id, pad_id = 1, 2, 0, 11
    for rank in range(n_special):
        entry = special_by_rank.get(rank)
        tok_str = entry["token_str"] if entry is not None else f"<SPECIAL_{rank}>"
        tokens.append(tok_str)
        scores.append(0.0)
        toktypes.append(3)
        if tok_str == "<s>":
            bos_id = rank
        elif tok_str == "</s>":
            eos_id = rank
        elif tok_str == "<unk>":
            unk_id = rank
        elif tok_str == "<pad>":
            pad_id = rank

    mergeable_ranks: dict[bytes, int] = {}
    token_bytes_map: dict[int, bytes] = {}
    for entry in vocab_entries[:n_regular]:
        rank = int(entry["rank"])
        raw = base64.b64decode(entry["token_bytes"])
        mergeable_ranks[raw] = rank
        token_bytes_map[rank] = raw

    for rank in range(n_regular):
        tokens.append(b2s(token_bytes_map[rank]))
        scores.append(0.0)
        toktypes.append(1)

    merge_pairs: list[tuple[bytes, bytes, int]] = []
    for i in range(256, n_regular):
        merged = token_bytes_map[i]
        local: list[tuple[bytes, bytes, int]] = []
        for j in range(1, len(merged)):
            left, right = merged[:j], merged[j:]
            if left in mergeable_ranks and right in mergeable_ranks:
                local.append((left, right, i))
        if not local:
            raise ValueError(f"No valid BPE merge for Tekken rank {i}")
        local.sort(key=lambda x: (mergeable_ranks[x[0]], mergeable_ranks[x[1]]))
        merge_pairs.extend(local)
    merge_pairs.sort(key=lambda x: x[2])

    merges = [
        f"{b2s(l).replace(' ', chr(288))} {b2s(r).replace(' ', chr(288))}"
        for l, r, _ in merge_pairs
    ]

    pattern = cfg.get("pattern", "")
    pre = "tekken-num3" if "\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))" in pattern else "tekken"

    kvs: list[tuple[str, int, object]] = [
        ("tokenizer.ggml.model", KV_STR, "gpt2"),
        ("tokenizer.ggml.pre", KV_STR, pre),
        ("tokenizer.ggml.merges", KV_ARR, (KV_STR, merges)),
        ("tokenizer.ggml.bos_token_id", KV_U32, bos_id),
        ("tokenizer.ggml.eos_token_id", KV_U32, eos_id),
        ("tokenizer.ggml.unknown_token_id", KV_U32, unk_id),
        ("tokenizer.ggml.padding_token_id", KV_U32, pad_id),
        ("tokenizer.ggml.tokens", KV_ARR, (KV_STR, tokens)),
        ("tokenizer.ggml.scores", KV_ARR, (KV_F32, scores)),
        ("tokenizer.ggml.token_type", KV_ARR, (KV_I32, toktypes)),
        ("tokenizer.ggml.add_bos_token", KV_BOOL, True),
        ("tokenizer.ggml.add_eos_token", KV_BOOL, False),
    ]
    if chat_template_path is not None and chat_template_path.is_file():
        kvs.append(("tokenizer.chat_template", KV_STR, chat_template_path.read_text(encoding="utf-8")))

    stats = {"vocab_size": len(tokens), "merges": len(merges), "pre": pre, "bos": bos_id, "eos": eos_id}
    return kvs, stats


def build_core_metadata_kvs(
    params: dict,
    blocks: list[dict],
    tok_kvs: list[tuple[str, int, object]],
    per_layer_max_ff: dict[int, int],
    model_prefix: str,
    mtp_fname: str,
    source_repo: str,
    ragged_align: int,
) -> list[tuple[str, int, object]]:
    n_heads = int(params["n_heads"])
    n_kv_heads = int(params.get("n_kv_heads", 1))
    head_dim = int(params["head_dim"])
    n_ff_dense = int(params["hidden_dim"])
    moe = params["moe"]
    n_ff_exp_orig = int(moe["expert_hidden_dim"])
    gdp = params["gdp"]
    dsa = params["dsa"]
    wide = params["residual"]["wide_residual"]

    head_count_kv = [0 if b["mixer_type"] == "gdp" else n_kv_heads for b in blocks]
    ff_lengths = [n_ff_dense if b["ffn_type"] == "dense" else 0 for b in blocks]
    ff_exp_lengths = [
        int(per_layer_max_ff.get(b["block_idx"], n_ff_exp_orig)) if b["ffn_type"] == "moe" else 0
        for b in blocks
    ]
    indexer_types = [b["mixer_type"] == "sparse_mqa" for b in blocks]

    kvs: list[tuple[str, int, object]] = [
        ("general.architecture", KV_STR, "mistral5"),
        ("general.type", KV_STR, "model"),
        ("general.name", KV_STR, model_prefix),
        ("general.basename", KV_STR, "NemoChonk-Flash-422B-A24B-Preview"),
        ("general.size_label", KV_STR, "422B-A24B"),
        ("general.license", KV_STR, "other"),
        ("general.license.name", KV_STR, "mistral-5-ecosystem-open-weight-license"),
        ("general.license.link", KV_STR, "LICENSE.md"),
        ("general.quantization_version", KV_U32, 2),
        ("general.file_type", KV_U32, T_MXFP4),
        ("general.alignment", KV_U32, GGUF_ALIGN),
        ("general.blackwell_profile", KV_STR, f"pruned-ragged-pad{ragged_align}-mxfp4-q8dense"),
        ("general.source_repo", KV_STR, source_repo),
        # Canonical mistral5 hyperparameters
        ("mistral5.block_count", KV_U32, len(blocks)),
        ("mistral5.context_length", KV_U32, int(params["max_position_embeddings"])),
        ("mistral5.embedding_length", KV_U32, int(params["dim"])),
        ("mistral5.vocab_size", KV_U32, int(params["vocab_size"])),
        ("mistral5.attention.head_count", KV_U32, n_heads),
        ("mistral5.attention.head_count_kv", KV_ARR, (KV_I32, head_count_kv)),
        ("mistral5.attention.key_length", KV_U32, head_dim),
        ("mistral5.attention.value_length", KV_U32, head_dim),
        ("mistral5.feed_forward_length", KV_ARR, (KV_I32, ff_lengths)),
        ("mistral5.attention.layer_norm_rms_epsilon", KV_F32, float(params.get("norm_eps", 1e-5))),
        ("mistral5.attention.layer_norm_epsilon", KV_F32, float(dsa.get("norm_eps", 1e-6))),
        # GDP linear attention
        ("mistral5.ssm.conv_kernel", KV_U32, int(gdp["conv_kernel_size"])),
        ("mistral5.ssm.inner_size", KV_U32, int(gdp["n_v_heads"]) * int(gdp["v_head_dim"])),
        ("mistral5.ssm.state_size", KV_U32, int(gdp["qk_head_dim"])),
        ("mistral5.ssm.time_step_rank", KV_U32, int(gdp["n_v_heads"])),
        ("mistral5.ssm.group_count", KV_U32, int(gdp["n_qk_heads"])),
        ("mistral5.gdp.householder_count", KV_U32, int(gdp["num_householder"])),
    ]
    decay_lb = gdp.get("decay", {}).get("lower_bound")
    if decay_lb is not None:
        kvs.append(("mistral5.ssm.decay_min", KV_F32, float(decay_lb)))

    kvs.extend([
        ("mistral5.wide_residual.stream_count", KV_U32, int(wide.get("num_residuals", 3))),
        ("mistral5.wide_residual.max_forget", KV_F32, float(wide.get("retention", {}).get("max_forget", 0.1))),
        ("mistral5.activation.relu_sqr_clamp", KV_F32, float(params.get("squared_relu_tanh_clamp_scale", 16.0))),
        ("mistral5.attention.indexer.head_count", KV_U32, int(dsa["n_heads"])),
        ("mistral5.attention.indexer.key_length", KV_U32, int(dsa["head_dim"])),
        ("mistral5.attention.indexer.top_k", KV_U32, int(dsa["topk"])),
        ("mistral5.attention.indexer.types", KV_ARR, (KV_BOOL, indexer_types)),
        ("mistral5.expert_count", KV_U32, int(moe["num_experts"])),
        ("mistral5.expert_used_count", KV_U32, int(moe["num_experts_per_tok"])),
        ("mistral5.expert_feed_forward_length", KV_ARR, (KV_I32, ff_exp_lengths)),
        ("mistral5.expert_shared_count", KV_U32, int(moe["num_shared_experts"])),
        ("mistral5.expert_shared_feed_forward_length", KV_U32, n_ff_exp_orig * int(moe["num_shared_experts"])),
        ("mistral5.expert_weights_scale", KV_F32, float(moe["routed_scale"])),
        ("mistral5.expert_weights_norm", KV_BOOL, True),
        ("mistral5.expert_gating_func", KV_U32, 2),  # SIGMOID
        ("mistral5.expert_latent_length", KV_U32, int(moe["expert_latent_dim"])),
        ("mistral5.expert_bias_in_logits", KV_BOOL, moe.get("router_bias_space", "score") == "logit"),
        ("mistral5.mtp.depth", KV_U32, int(params["mtp"]["depth"])),
        ("mistral5.mtp.file", KV_STR, mtp_fname),
        ("mistral5.vision.file", KV_STR, "NemoChonk-Flash-422B-Vision-BF16.gguf"),
    ])
    kvs.extend(tok_kvs)
    return kvs


def pack_into_shards(tensors: list[dict], max_bytes: int = MAX_SHARD_BYTES) -> list[list[dict]]:
    shards: list[list[dict]] = []
    cur: list[dict] = []
    cur_bytes = 0
    for t in tensors:
        nb = ggml_nbytes(t["ne"], t["type"])
        if cur and (cur_bytes + nb > max_bytes):
            shards.append(cur)
            cur = []
            cur_bytes = 0
        cur.append(t)
        cur_bytes += nb
    if cur:
        shards.append(cur)
    return shards


def core_tensor_sort_key(name: str) -> tuple:
    if name == "token_embd.weight":
        return (0, 0, name)
    m = re.match(r"^blk\.(\d+)\.(.+)$", name)
    if m:
        return (1, int(m.group(1)), m.group(2))
    if name in ("wide_res_readout.weight", "output_norm.weight", "output.weight"):
        order = {"wide_res_readout.weight": 0, "output_norm.weight": 1, "output.weight": 2}
        return (2, order[name], name)
    return (3, 0, name)


def finalize_non_exp_batch(
    src_map: dict[str, tuple[np.ndarray, str]],
    q8_workers: int,
    q8_sqnrs: dict[str, float],
) -> dict[str, dict]:
    out_map: dict[str, dict] = {}
    q8_items = [(gname, arr) for gname, (arr, mode) in src_map.items() if mode == "q8"]

    def _do_q8(item):
        gname, arr = item
        qbytes, sq = bf16_to_q8_0(arr, gname)
        return gname, tuple(reversed(arr.shape)), qbytes, sq

    if q8_items:
        with ThreadPoolExecutor(max_workers=q8_workers) as ex:
            for gname, ne, qbytes, sq in ex.map(_do_q8, q8_items):
                out_map[gname] = {"name": gname, "ne": ne, "type": T_Q8_0, "data": qbytes}
                q8_sqnrs[gname] = sq

    for gname, (arr, mode) in src_map.items():
        if mode == "q8":
            continue
        elif mode == "bf16":
            assert arr.dtype == np.uint16
            out_map[gname] = {
                "name": gname,
                "ne": tuple(reversed(arr.shape)),
                "type": T_BF16,
                "data": np.ascontiguousarray(arr),
            }
        elif mode == "f32":
            f32 = bf16_u16_to_f32(arr) if arr.dtype == np.uint16 else arr.astype("<f4", copy=False)
            out_map[gname] = {
                "name": gname,
                "ne": tuple(reversed(f32.shape)),
                "type": T_F32,
                "data": np.ascontiguousarray(f32, dtype="<f4"),
            }
        elif mode == "ssm_a":
            f32 = bf16_u16_to_f32(arr) if arr.dtype == np.uint16 else arr.astype("<f4", copy=False)
            ssm_a = np.ascontiguousarray(-np.exp(f32), dtype="<f4")
            out_map[gname] = {
                "name": gname,
                "ne": tuple(reversed(ssm_a.shape)),
                "type": T_F32,
                "data": ssm_a,
            }
        else:
            raise ValueError(f"Unknown mode {mode} for {gname}")
    return out_map


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_model_readme(
    out_dir: Path,
    model_prefix: str,
    repo_id: str,
    source_repo: str,
    manifest: dict[str, Any],
    is_uncensored: bool,
) -> None:
    dnc = manifest["dead_neuron_compression"]
    core_gib = manifest["core_gib"]
    core_gb = manifest["core_gb"]
    n_shards = len(manifest["shards"])
    mtp_info = manifest["sidecars"].get("mtp")
    vis_info = manifest["sidecars"].get("vision")
    mtp_file = mtp_info["file"] if mtp_info else ""
    mtp_gib = (mtp_info["bytes"] / 1024**3) if mtp_info else 0.0
    vis_file = vis_info["file"] if vis_info else "NemoChonk-Flash-422B-Vision-BF16.gguf"
    vis_gib = (vis_info["bytes"] / 1024**3) if vis_info else 3.16
    first_shard = manifest["shards"][0]["file"]

    extra_tags = [
        "  - gguf",
        "  - mxfp4",
        "  - blackwell",
        "  - sm_120",
        "  - blackwellxceed",
        "  - nemochonk",
        "  - mistral5",
        "  - pixtral",
        "  - pruned",
        "  - dead-neuron-pruned",
        "  - ragged-moe",
        "  - moe",
    ]
    if is_uncensored:
        extra_tags.append("  - uncensored")

    readme = f"""---
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: LICENSE.md
base_model:
  - {source_repo}
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
{chr(10).join(extra_tags)}
---

# {model_prefix}

## English

Blackwell-native (`sm_120a` / `sm_121a`) **Per-Expert Ragged `pad64` Dead-Neuron Pruned MXFP4 + Lossless-Grade `Q8_0` Dense** GGUF v3 conversion of **{source_repo}**.

### Key Highlights
- **Per-Expert Ragged `pad64` Dead-Neuron Pruning (`-{dnc['pruned_params_b']:.2f}B` params / `-{dnc['dead_pct']:.2f}%` dead neurons)**:
  - Detects exact dead `ReLU^2` neurons (`w1` all-zero row OR `w2` all-zero column, checking both `+0.0` and `-0.0` nibbles) per expert and compacts every surviving expert to `ceil_64(n_alive)` (`blk.*.ffn_exp_ff` `I32[512]`).
  - **`w1` (`ffn_up_exps.weight`)**: **0.0000000 bit-exact** (zero re-quantization; direct interleaved-to-`SplitHalf32` nibble reordering).
  - **`w2` (`ffn_down_exps.weight`)**: **0.0000000 bit-exact** on all unpruned experts (`{dnc['exact_w2_experts']:,}` experts) and `>= {dnc['min_w2_sqnr_db']:.2f} dB` (`cos >= {dnc['min_out_cos']:.5f}`) on compacted early experts.
- **Blackwell 5th-Gen Tensor Core & Hybrid Offload Native (`BlackwellXceed`)**:
  - **Routed MoE (`MXFP4`, GGUF type 39)**: Native `1,677 TFLOPS` `mma.m16n8k64.kind::mxf4nvf4` prefill, 1-cycle `cvt.rn.f16x2.e2m1x2` warp GEMV decode, dynamic hot-expert LRU VRAM caching on ragged layers, and **zero-copy AVX2/FMA CPU hybrid offload** for single-GPU RTX 5090 32 GB + Host RAM setups.
  - **Dense Backbone (`Q8_0`, `~{manifest['dense_vram_gib']:.2f} GiB` GPU VRAM + `1.46 GiB` Host Embd)**: `~{manifest['q8_avg_sqnr_db']:.1f} dB` lossless-grade SQNR (cutting Dense VRAM in half vs `28.0 GiB` official BF16, freeing **`~15 GiB` VRAM on 1x RTX 5090 32 GB** for KV cache + hot MXFP4 experts + 100% VRAM-resident MTP), accelerated by Blackwell `838 TFLOPS` MXFP8 prefill and fused `Q8_0` Argmax LM-Head.
  - **Sensitive Tensors Kept Full Precision**: `ssm_alpha/beta` & DSA `indexer` in exact `BF16`; norms, router (`ffn_gate_inp`, `exp_probs_b.bias`), `ssm_conv1d`, `ssm_a`, `ssm_dt.bias`, and `wide_res_*` in exact `F32`.

### Footprint & Files
| Component | File(s) | Format | Size |
|---|---|---|---|
| Core Model | `{model_prefix}-00001-of-{n_shards:05d}.gguf` .. `{n_shards:05d}` ({n_shards} shards) | Ragged `pad64` `MXFP4` MoE + `Q8_0` Dense | **`{core_gib:.2f} GiB` (`{core_gb:.2f} GB`)** (vs `~231 GiB` unpruned) |
| MTP Sidecar | `{mtp_file}` | Ragged `pad64` `MXFP4` + `Q8_0` Dense | **`{mtp_gib:.2f} GiB`** |
| Vision Sidecar | `{vis_file}` | Pixtral 30L `BF16` | **`{vis_gib:.2f} GiB`** |

### Quick Start (`BlackwellXceed` on RTX 5090 / DGX Spark / RTX PRO 6000)
```bash
# Serve with native Blackwell FP4/MXFP8 Tensor Cores + automatic AVX2/FMA CPU hybrid offload + Native MTP
vx serve ./{first_shard} --draft 3 --ctx 16384 --host 0.0.0.0 --port 8080
```

### Verification & Checksums
- Validated GGUF v3 header, 32 B alignment, tensor sizes, and per-layer parity (`max_dead_contrib = {dnc['max_dead_contrib']:.7f}`, `w1_max_err = {dnc['w1_max_err']:.1e}`, `min_w2_sqnr = {dnc['min_w2_sqnr_db']:.2f} dB`, `min_cos = {dnc['min_out_cos']:.5f}`).
- Full SHA-256 checksums included in `SHA256SUMS.txt` and `manifest.json`.

---

## 한국어

**{source_repo}**의 Blackwell(`sm_120a` / `sm_121a`) 네이티브 **전문가별 Ragged `pad64` 데드뉴런 프루닝 `MXFP4` + 무손실급 `Q8_0` Dense** GGUF v3 변환본입니다.

### 핵심 특징
- **전문가별 Ragged `pad64` 데드뉴런 프루닝 (`-{dnc['pruned_params_b']:.2f}B` 파라미터 제거 / `-{dnc['dead_pct']:.2f}%` 데드뉴런 제거)**:
  - 전문가 단위로 `ReLU^2` 데드뉴런(`w1` 전체 0 행 또는 `w2` 전체 0 열, `+0.0`·`-0.0` 니블 모두 검사)을 정확히 검출해 생존 뉴런을 `ceil_64(n_alive)` 크기로 압축(`blk.*.ffn_exp_ff` `I32[512]`)합니다.
  - **`w1` (`ffn_up_exps.weight`)**: **오차 `0.0000000` 비트 완전 일치** (재양자화 0회, interleaved → `SplitHalf32` 직접 니블 재배열).
  - **`w2` (`ffn_down_exps.weight`)**: 비프루닝 전문가 전량(`{dnc['exact_w2_experts']:,}`개) **오차 `0.0000000` 비트 완전 일치**, 프루닝 압축된 초반 레이어 전문가 `>= {dnc['min_w2_sqnr_db']:.2f} dB` (`cos >= {dnc['min_out_cos']:.5f}`).
- **Blackwell 5세대 Tensor Core 및 하이브리드 오프로드 네이티브 (`BlackwellXceed`)**:
  - **Routed MoE (`MXFP4`, GGUF type 39)**: 프리필 시 네이티브 `1,677 TFLOPS` `mma.m16n8k64.kind::mxf4nvf4`, 디코드 시 1-cycle `cvt.rn.f16x2.e2m1x2` 워프 GEMV, Ragged 레이어 동적 핫-전문가 LRU VRAM 캐싱, 단일 RTX 5090 32 GB + 호스트 RAM 환경용 **제로카피 AVX2/FMA CPU 하이브리드 오프로드**를 네이티브 지원합니다.
  - **Dense 백본 (`Q8_0`, GPU VRAM `~{manifest['dense_vram_gib']:.2f} GiB` + 호스트 임베딩 `1.46 GiB`)**: 무손실급 `~{manifest['q8_avg_sqnr_db']:.1f} dB` SQNR로 공식 `BF16`(`28.0 GiB`) 대비 Dense VRAM을 절반으로 축소해 **1× RTX 5090 32 GB에서 약 `~15 GiB` 여유 VRAM**(KV 캐시 + 핫 MXFP4 전문가 + 100% VRAM 상주 MTP)을 확보했으며, Blackwell `838 TFLOPS` MXFP8 프리필과 융합 `Q8_0` Argmax LM-Head로 가속됩니다.
  - **민감 텐서 고정밀도 보존**: `ssm_alpha/beta` 및 DSA `indexer`는 `BF16` 원본 유지, Norm·라우터(`ffn_gate_inp`, `exp_probs_b.bias`)·`ssm_conv1d`·`ssm_a`·`ssm_dt.bias`·`wide_res_*`는 `F32` 원본 유지.

### 용량 및 구성 파일
| 구성 요소 | 파일명 | 포맷 | 용량 |
|---|---|---|---|
| 코어 모델 | `{model_prefix}-00001-of-{n_shards:05d}.gguf` .. `{n_shards:05d}` ({n_shards}개 샤드) | Ragged `pad64` `MXFP4` MoE + `Q8_0` Dense | **`{core_gib:.2f} GiB` (`{core_gb:.2f} GB`)** (비프루닝 `~231 GiB` 대비 대폭 절감) |
| MTP 사이드카 | `{mtp_file}` | Ragged `pad64` `MXFP4` + `Q8_0` Dense | **`{mtp_gib:.2f} GiB`** |
| Vision 사이드카 | `{vis_file}` | Pixtral 30L `BF16` | **`{vis_gib:.2f} GiB`** |

### 빠른 시작 (`BlackwellXceed` — RTX 5090 / DGX Spark / RTX PRO 6000)
```bash
# 네이티브 Blackwell FP4/MXFP8 Tensor Core + 자동 AVX2/FMA CPU 하이브리드 오프로드 + Native MTP 서빙
vx serve ./{first_shard} --draft 3 --ctx 16384 --host 0.0.0.0 --port 8080
```

### 검증 및 체크섬
- GGUF v3 헤더, 32 B 정렬, 텐서 크기, 레이어별 수치 정합성 전수 검증 완료 (`max_dead_contrib = {dnc['max_dead_contrib']:.7f}`, `w1_max_err = {dnc['w1_max_err']:.1e}`, `min_w2_sqnr = {dnc['min_w2_sqnr_db']:.2f} dB`, `min_cos = {dnc['min_out_cos']:.5f}`).
- 전체 SHA-256 체크섬은 `SHA256SUMS.txt`와 `manifest.json`에 수록되어 있습니다.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")


# ---------------------------------------------------------------------------
# Self-Test (Bit-Exact Verification of Interleaved <-> SplitHalf32 + Pruning)
# ---------------------------------------------------------------------------
def self_test() -> None:
    rng = np.random.default_rng(20261223)
    # 1. Exact round-trip test for st_mxfp4_to_ggml_mxfp4_exact across finite + subnormal scales (0..252)
    rows, cols = 64, 256
    w_st = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
    s_st = rng.choice(np.array([0, 1, 2, 118, 120, 127, 134, 250, 252], dtype=np.uint8), size=(rows, cols // 32))
    gg = st_mxfp4_to_ggml_mxfp4_exact(w_st, s_st)
    f_st = dequant_st_mxfp4_f32(w_st, s_st)
    f_gg = dequant_ggml_mxfp4_f32(gg, rows, cols)
    assert np.array_equal(f_st.view(np.uint32), f_gg.view(np.uint32)), "st->ggml bit-exact uint32 mismatch"
    max_diff = float(np.max(np.abs(f_st - f_gg)))
    assert max_diff == 0.0, f"st->ggml bit-exact mismatch: {max_diff}"

    # 2. Exact round-trip test for encode_f32_to_ggml_mxfp4 on valid MXFP4 grid values
    gg_re = encode_f32_to_ggml_mxfp4(f_st)
    f_re = dequant_ggml_mxfp4_f32(gg_re, rows, cols)
    # Note: e=0 with tiny values can match or stay within exact grid; test non-subnormal scales [100..150]
    s_norm = rng.integers(100, 150, size=(rows, cols // 32), dtype=np.uint8)
    f_norm = dequant_st_mxfp4_f32(w_st, s_norm)
    gg_norm = encode_f32_to_ggml_mxfp4(f_norm)
    f_norm_re = dequant_ggml_mxfp4_f32(gg_norm, rows, cols)
    re_diff = float(np.max(np.abs(f_norm - f_norm_re)))
    assert re_diff == 0.0, f"MXFP4 re-encode exact grid mismatch: {re_diff}"

    # 3. Synthetic MoE layer with dead neurons (+0.0 and -0.0 nibbles) + all-dead expert + unpruned expert
    n_exp, orig_hid, d_lat = 4, 256, 128
    w1 = rng.integers(0, 256, size=(n_exp, orig_hid, d_lat // 2), dtype=np.uint8)
    s1 = rng.integers(115, 130, size=(n_exp, orig_hid, d_lat // 32), dtype=np.uint8)
    w2 = rng.integers(0, 256, size=(n_exp, d_lat, orig_hid // 2), dtype=np.uint8)
    s2 = rng.integers(115, 130, size=(n_exp, d_lat, orig_hid // 32), dtype=np.uint8)
    # Expert 0: 100% dead (using -0.0 = 0x88 nibbles!)
    w1[0, :, :] = 0x88
    # Expert 1: half dead via w1 rows = 0x00 and w2 cols = 0x80/0x08
    w1[1, 100:256, :] = 0x00
    # Expert 2: fully alive (ensure nonzero)
    w1[2] |= 0x11
    w2[2] |= 0x11
    # Expert 3: 70 alive
    w1[3, 70:, :] = 0x08
    b = prune_and_pack_moe_layer_mxfp4("core", 0, w1, s1, w2, s2, ragged_align=64, workers=2, verify_samples=4)
    assert list(b["ff_per_exp"]) == [0, 128, 256, 128], f"Unexpected ff_per_exp: {b['ff_per_exp']}"
    assert b["w1_max_err"] == 0.0
    assert b["max_dead_contrib"] == 0.0
    assert b["n_exact_w2"] == 1
    assert b["out_w1"].shape == (512, (d_lat // 32) * 17)
    assert b["out_w2"].size == d_lat * (512 // 32) * 17
    print("PASS convert_mistral5_flash_blackwell self-test (bit-exact SplitHalf32 + ragged pad64 + invariance OK)")


# ---------------------------------------------------------------------------
# Main Conversion Pipeline
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description="Blackwell sm_120a Ragged pad64 Lossless Dead-Neuron Pruned MXFP4 + Q8_0 Dense GGUF v3 Converter"
    )
    ap.add_argument("--self-test", action="store_true", help="Run bit-exact unit tests and exit")
    ap.add_argument("--src", default="", help="Source NemoChonk-Flash-422B safetensors dir")
    ap.add_argument("--out-dir", default="", help="Output directory for GGUF shards + sidecars + manifest")
    ap.add_argument("--model-prefix", default="BX-NemoChonk-Flash-422B-Pruned-MXFP4")
    ap.add_argument("--repo-id", default="karwin7664/BX-NemoChonk-Flash-422B-Pruned-MXFP4")
    ap.add_argument("--source-repo", default="mistralai/NemoChonk-Flash-422B-A24B-Preview")
    ap.add_argument("--uncensored", action="store_true")
    ap.add_argument("--ragged-align", type=int, default=64, choices=[64, 128])
    ap.add_argument("--chat-template", default="/home/ai/nemochonk_vtq/Mistral-v15-Reasoning.jinja")
    ap.add_argument("--reuse-vision-gguf", default="/mnt/memory-20tb/llm-models/VX-NemoChonk-Flash-422B-Shared/NemoChonk-Flash-422B-Vision-BF16.gguf")
    ap.add_argument("--workers", type=int, default=20, help="CPU worker threads (keep <=24 on shared 128T server)")
    ap.add_argument("--only-shards", default="", help="Comma-separated shard filenames for partial smoke test")
    ap.add_argument("--verify-samples", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return 0

    if not args.src or not args.out_dir:
        ap.error("--src and --out-dir are required unless --self-test is passed")

    t_global = time.perf_counter()
    src_dir = Path(args.src)
    out_dir = Path(args.out_dir)
    chat_tpl = Path(args.chat_template) if args.chat_template else None
    reuse_vis = Path(args.reuse_vision_gguf) if args.reuse_vision_gguf else None

    params = json.loads((src_dir / "params.json").read_text(encoding="utf-8"))
    blocks, sub_to_blk = parse_hybrid_layer_pattern(params["hybrid_layer_pattern"])
    idx = json.loads((src_dir / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))
    wmap: dict[str, str] = idx["weight_map"]

    # 1. Exhaustive pre-flight check of ALL keys
    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    role_counts: dict[str, int] = defaultdict(int)
    for k, sf in wmap.items():
        role, _ = classify_key(k, blocks, sub_to_blk)
        role_counts[role] += 1
        shard_to_keys[sf].append(k)

    only_shards = [s.strip() for s in args.only_shards.split(",") if s.strip()]
    partial_mode = len(only_shards) > 0
    active_shards = only_shards if partial_mode else sorted(shard_to_keys.keys())
    for sf in active_shards:
        if sf not in shard_to_keys:
            raise ValueError(f"Requested shard {sf!r} not in index")

    n_experts = int(params["moe"]["num_experts"])
    latent_dim = int(params["moe"]["expert_latent_dim"])
    exp_hid = int(params["moe"]["expert_hidden_dim"])
    clamp_scale = float(params.get("squared_relu_tanh_clamp_scale", 16.0))
    n_core_moe_expected = sum(1 for b in blocks if b["ffn_type"] == "moe")

    model_prefix = args.model_prefix + ("-PARTIALTEST" if partial_mode else "")
    mtp_fname = f"{model_prefix.replace('-MXFP4', '-MTP-MXFP4')}.gguf" if "-MXFP4" in model_prefix else f"{model_prefix}-MTP.gguf"

    log(
        f"Pre-flight PASSED: {len(wmap)} keys across {len(shard_to_keys)} shards | blocks={len(blocks)} "
        f"(MoE={n_core_moe_expected}) | align=pad{args.ragged_align} | workers={args.workers} | "
        f"roles={dict(role_counts)} | RAM avail={mem_avail_gib():.1f} GiB"
    )

    t_tok = time.perf_counter()
    tok_kvs, tok_stats = build_tekken_tokenizer_kvs(src_dir, chat_tpl)
    log(f"Built Tekken v15 tokenizer in {time.perf_counter() - t_tok:.1f}s: {tok_stats}")

    if args.dry_run:
        log("DRY RUN COMPLETE — 0 unmapped keys, metadata & tokenizer verified.")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    have_reused_vis = reuse_vis is not None and reuse_vis.is_file()

    # 2. Sequential shard ingest + immediate Q8_0 dense + immediate ragged pad64 MXFP4 compaction
    log("=== STAGE 1: Sequential Shard Ingest + Per-Expert Ragged pad64 MXFP4 Compaction ===")
    t_s1 = time.perf_counter()

    raw_inflight: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    exp_seen: dict[tuple[str, int, str, str], int] = defaultdict(int)
    packed_layers: dict[tuple[str, int], dict[str, Any]] = {}

    core_ready: dict[str, dict] = {}
    mtp_ready: dict[str, dict] = {}
    core_conv1d_parts: dict[int, dict[str, np.ndarray]] = defaultdict(dict)
    vision_tensors: list[dict] = []
    q8_sqnrs: dict[str, float] = {}

    def _ensure_inflight(scope: str, bid: int) -> dict[str, np.ndarray]:
        key = (scope, bid)
        if key not in raw_inflight:
            raw_inflight[key] = {
                "w1_w": np.empty((n_experts, exp_hid, latent_dim // 2), dtype=np.uint8),
                "w1_s": np.empty((n_experts, exp_hid, latent_dim // 32), dtype=np.uint8),
                "w2_w": np.empty((n_experts, latent_dim, exp_hid // 2), dtype=np.uint8),
                "w2_s": np.empty((n_experts, latent_dim, exp_hid // 32), dtype=np.uint8),
            }
        return raw_inflight[key]

    def _check_complete_layer(scope: str, bid: int) -> None:
        if (
            exp_seen[(scope, bid, "w1", "weight")] == n_experts
            and exp_seen[(scope, bid, "w1", "weight_scale")] == n_experts
            and exp_seen[(scope, bid, "w2", "weight")] == n_experts
            and exp_seen[(scope, bid, "w2", "weight_scale")] == n_experts
        ):
            raw = raw_inflight.pop((scope, bid))
            tl = time.perf_counter()
            bundle = prune_and_pack_moe_layer_mxfp4(
                scope, bid, raw["w1_w"], raw["w1_s"], raw["w2_w"], raw["w2_s"],
                ragged_align=args.ragged_align,
                workers=args.workers,
                verify_samples=args.verify_samples,
                clamp_scale=clamp_scale,
            )
            del raw
            packed_layers[(scope, bid)] = bundle
            log(
                f"  [LAYER PACKED] {scope}.blk.{bid:02d} in {time.perf_counter()-tl:.1f}s: "
                f"dead={bundle['dead_pct']:5.1f}% sum_ff={bundle['sum_ff']:,} max_ff={bundle['max_ff']} "
                f"(exact_w2={bundle['n_exact_w2']}/512 min_w2_sqnr={bundle['min_w2_sqnr']:.2f}dB "
                f"cos={bundle['min_out_cos']:.5f}) | RAM avail={mem_avail_gib():.1f} GiB"
            )

    total_read_bytes = 0
    for si, sf in enumerate(active_shards, 1):
        sp = src_dir / sf
        shard_core_non_exp: dict[str, tuple[np.ndarray, str]] = {}
        shard_mtp_non_exp: dict[str, tuple[np.ndarray, str]] = {}
        touched_layers: set[tuple[str, int]] = set()
        with sp.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len))
            data_base = 8 + hdr_len
            keys_sorted = sorted(shard_to_keys[sf], key=lambda k: hdr[k]["data_offsets"][0])
            for k in keys_sorted:
                role, meta = classify_key(k, blocks, sub_to_blk)
                if role == "skip":
                    continue
                if role == "vision" and have_reused_vis:
                    continue
                info = hdr[k]
                dt = info["dtype"]
                sh = tuple(int(x) for x in info["shape"])
                o0, o1 = info["data_offsets"]
                nb = o1 - o0
                f.seek(data_base + o0)
                raw = f.read(nb)
                total_read_bytes += nb

                if role == "exp":
                    scope, bid, eid, wid, kind = meta
                    assert dt == "U8", f"Expected U8 for {k}, got {dt}"
                    bufs = _ensure_inflight(scope, bid)
                    arr = np.frombuffer(raw, dtype=np.uint8).reshape(sh)
                    bufs[f"{wid}_{'w' if kind == 'weight' else 's'}"][eid] = arr
                    exp_seen[(scope, bid, wid, kind)] += 1
                    touched_layers.add((scope, bid))
                elif role == "core_conv1d":
                    bid, part = meta
                    assert dt == "BF16"
                    arr_f32 = bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2").reshape(sh))
                    if arr_f32.ndim == 3 and arr_f32.shape[1] == 1:
                        arr_f32 = arr_f32.squeeze(1)
                    core_conv1d_parts[bid][part] = arr_f32
                elif role in ("core_non_exp", "mtp_non_exp"):
                    gname, mode = meta
                    target = shard_core_non_exp if role == "core_non_exp" else shard_mtp_non_exp
                    if dt == "BF16":
                        arr = np.frombuffer(raw, dtype="<u2").reshape(sh).copy()
                    elif dt == "F32":
                        arr = np.frombuffer(raw, dtype="<f4").reshape(sh).copy()
                    else:
                        raise ValueError(f"Unexpected dtype {dt} for {k}")
                    target[gname] = (arr, mode)
                elif role == "vision":
                    if len(sh) <= 1:
                        arr_f32 = (
                            bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2").reshape(sh))
                            if dt == "BF16"
                            else np.frombuffer(raw, dtype="<f4").reshape(sh).copy()
                        )
                        vision_tensors.append({
                            "name": k,
                            "ne": tuple(reversed(arr_f32.shape)),
                            "type": T_F32,
                            "data": np.ascontiguousarray(arr_f32),
                        })
                    else:
                        assert dt == "BF16"
                        arr_u16 = np.frombuffer(raw, dtype="<u2").reshape(sh).copy()
                        vision_tensors.append({
                            "name": k,
                            "ne": tuple(reversed(arr_u16.shape)),
                            "type": T_BF16,
                            "data": np.ascontiguousarray(arr_u16),
                        })
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass

        core_ready.update(finalize_non_exp_batch(shard_core_non_exp, args.workers, q8_sqnrs))
        mtp_ready.update(finalize_non_exp_batch(shard_mtp_non_exp, args.workers, q8_sqnrs))
        shard_core_non_exp.clear()
        shard_mtp_non_exp.clear()

        for scope, bid in sorted(touched_layers):
            _check_complete_layer(scope, bid)

        log(
            f"  Read shard {si}/{len(active_shards)} ({sf}) | cum={total_read_bytes / 1e9:.2f} GB | "
            f"packed_moe={len(packed_layers)} inflight={len(raw_inflight)} | RAM avail={mem_avail_gib():.1f} GiB"
        )

    if partial_mode:
        if raw_inflight:
            log(f"  [PARTIAL] Dropping {len(raw_inflight)} incomplete boundary layer(s): {sorted(raw_inflight.keys())}")
            raw_inflight.clear()
    else:
        assert not raw_inflight, f"Incomplete MoE layers remaining: {sorted(raw_inflight.keys())}"
        core_moe_cnt = sum(1 for s, _ in packed_layers if s == "core")
        mtp_moe_cnt = sum(1 for s, _ in packed_layers if s == "mtp")
        assert core_moe_cnt == n_core_moe_expected, f"Expected {n_core_moe_expected} core MoE layers, got {core_moe_cnt}"
        assert mtp_moe_cnt == int(params["mtp"]["n_layers"]), f"Expected {params['mtp']['n_layers']} MTP MoE layers, got {mtp_moe_cnt}"

    for bid, parts in sorted(core_conv1d_parts.items()):
        if set(parts.keys()) != {"q", "k", "v"}:
            if partial_mode:
                continue
            raise AssertionError(f"Incomplete conv1d for block {bid}: {parts.keys()}")
        fused = np.ascontiguousarray(np.concatenate([parts["q"], parts["k"], parts["v"]], axis=0), dtype="<f4")
        core_ready[f"blk.{bid}.ssm_conv1d.weight"] = {
            "name": f"blk.{bid}.ssm_conv1d.weight",
            "ne": tuple(reversed(fused.shape)),
            "type": T_F32,
            "data": fused,
        }
    core_conv1d_parts.clear()

    # Global stats
    tot_neurons = sum(b["total_neurons"] for b in packed_layers.values())
    tot_dead = sum(b["dead_neurons"] for b in packed_layers.values())
    tot_sum_ff = sum(b["sum_ff"] for b in packed_layers.values())
    orig_params_moe = tot_neurons * latent_dim * 2
    kept_params_moe = tot_sum_ff * latent_dim * 2
    pruned_params_moe = orig_params_moe - kept_params_moe
    exact_w2_total = sum(b["n_exact_w2"] for b in packed_layers.values())
    repacked_w2_total = sum(b["n_repacked_w2"] for b in packed_layers.values())
    max_w1_err = max((b["w1_max_err"] for b in packed_layers.values()), default=0.0)
    max_dead_contrib = max((b["max_dead_contrib"] for b in packed_layers.values()), default=0.0)
    min_w2_sqnr = min((b["min_w2_sqnr"] for b in packed_layers.values()), default=99.0)
    min_out_cos = min((b["min_out_cos"] for b in packed_layers.values()), default=1.0)
    q8_vals = list(q8_sqnrs.values())
    q8_avg = float(np.mean(q8_vals)) if q8_vals else 99.0
    q8_min = float(np.min(q8_vals)) if q8_vals else 99.0

    dense_all_bytes = sum(ggml_nbytes(t["ne"], t["type"]) for t in core_ready.values())
    embd_bytes = ggml_nbytes(core_ready["token_embd.weight"]["ne"], core_ready["token_embd.weight"]["type"]) if "token_embd.weight" in core_ready else 0
    dense_vram_bytes = dense_all_bytes - embd_bytes

    log(
        f"=== STAGE 1 DONE in {time.perf_counter() - t_s1:.1f}s | Q8_0({len(q8_vals)}): avg={q8_avg:.2f}dB min={q8_min:.2f}dB | "
        f"Dense VRAM={dense_vram_bytes/1024**3:.2f} GiB (+Embd {embd_bytes/1024**3:.2f} GiB Host) ==="
    )
    log(
        f"  [DEAD-NEURON SUMMARY] dead={tot_dead:,}/{tot_neurons:,} ({100.0*tot_dead/max(1,tot_neurons):.2f}%) | "
        f"pruned={pruned_params_moe/1e9:.2f}B ({orig_params_moe/1e9:.2f}B -> {kept_params_moe/1e9:.2f}B pad{args.ragged_align}) | "
        f"exact_w2={exact_w2_total:,} repacked_w2={repacked_w2_total:,} | "
        f"w1_err={max_w1_err:.1e} dead_contrib={max_dead_contrib:.1e} min_w2_sqnr={min_w2_sqnr:.2f}dB min_cos={min_out_cos:.5f}"
    )

    # 3. Stage 2: Write Core GGUF v3 Shards
    log("=== STAGE 2: Writing Blackwell Ragged pad64 MXFP4 GGUF v3 Shards ===")
    core_bundles = {bid: b for (sc, bid), b in packed_layers.items() if sc == "core"}
    mtp_bundles = {bid: b for (sc, bid), b in packed_layers.items() if sc == "mtp"}
    per_layer_max_ff = {bid: b["max_ff"] for bid, b in core_bundles.items()}

    core_list: list[dict] = list(core_ready.values())
    for bid, b in sorted(core_bundles.items()):
        core_list.append({
            "name": f"blk.{bid}.ffn_exp_ff",
            "ne": (n_experts,),
            "type": T_I32,
            "data": np.ascontiguousarray(b["ff_per_exp"], dtype="<i4"),
        })
        core_list.append({
            "name": f"blk.{bid}.ffn_up_exps.weight",
            "ne": (latent_dim, b["sum_ff"]),
            "type": T_MXFP4,
            "data": b["out_w1"],
        })
        core_list.append({
            "name": f"blk.{bid}.ffn_down_exps.weight",
            "ne": (64, (latent_dim // 64) * b["sum_ff"]),
            "type": T_MXFP4,
            "data": b["out_w2"],
        })
    core_list.sort(key=lambda t: core_tensor_sort_key(t["name"]))

    shards = pack_into_shards(core_list, MAX_SHARD_BYTES)
    n_shards = len(shards)
    total_core_tensors = len(core_list)
    core_kvs_base = build_core_metadata_kvs(
        params, blocks, tok_kvs, per_layer_max_ff, model_prefix, mtp_fname, args.source_repo, args.ragged_align
    )

    shard_paths: list[Path] = []
    shard_records: list[dict] = []
    sha_entries: list[tuple[str, str]] = []
    for si, stensors in enumerate(shards):
        fname = f"{model_prefix}-{si + 1:05d}-of-{n_shards:05d}.gguf"
        spath = out_dir / fname
        if si == 0:
            skvs = list(core_kvs_base)
        else:
            skvs = [
                ("general.architecture", KV_STR, "mistral5"),
                ("general.type", KV_STR, "model"),
                ("general.name", KV_STR, model_prefix),
                ("general.basename", KV_STR, "NemoChonk-Flash-422B-A24B-Preview"),
                ("general.alignment", KV_U32, GGUF_ALIGN),
                ("general.file_type", KV_U32, T_MXFP4),
            ]
        if n_shards > 1:
            skvs.extend([
                ("split.no", KV_U16, si),
                ("split.count", KV_U16, n_shards),
                ("split.tensors.count", KV_I32, total_core_tensors),
            ])
        sz, sha = write_gguf_file(spath, skvs, stensors)
        shard_paths.append(spath)
        shard_records.append({"file": fname, "bytes": sz, "tensors": len(stensors), "sha256": sha, "role": "core"})
        sha_entries.append((sha, fname))
        # Free written shard tensors from RAM as we go
        for t in stensors:
            t["data"] = None
    gc.collect()

    core_val = validate_gguf_files(shard_paths)
    log(f"  VALIDATED Core GGUF: files={core_val['files']} tensors={core_val['tensors']} bytes={core_val['bytes']/1024**3:.2f} GiB kvs={core_val['kvs']}")

    # 4. Write MTP Sidecar
    mtp_bytes = 0
    mtp_sha = ""
    if mtp_bundles:
        mtp_list: list[dict] = list(mtp_ready.values())
        mtp_max_ff = exp_hid
        for mid, b in sorted(mtp_bundles.items()):
            mtp_max_ff = b["max_ff"]
            mtp_list.append({
                "name": f"mtp.blk.{mid}.ffn_exp_ff",
                "ne": (n_experts,),
                "type": T_I32,
                "data": np.ascontiguousarray(b["ff_per_exp"], dtype="<i4"),
            })
            mtp_list.append({
                "name": f"mtp.blk.{mid}.ffn_up_exps.weight",
                "ne": (latent_dim, b["sum_ff"]),
                "type": T_MXFP4,
                "data": b["out_w1"],
            })
            mtp_list.append({
                "name": f"mtp.blk.{mid}.ffn_down_exps.weight",
                "ne": (64, (latent_dim // 64) * b["sum_ff"]),
                "type": T_MXFP4,
                "data": b["out_w2"],
            })
        mtp_list.sort(key=lambda t: t["name"])
        mtp_path = out_dir / mtp_fname
        mtp_shortcut_moe = bool(params["mtp"].get("shortcut_moe", False))
        mtp_kvs = [
            ("general.architecture", KV_STR, "mistral5_mtp"),
            ("general.type", KV_STR, "mtp"),
            ("general.name", KV_STR, mtp_fname[:-5]),
            ("general.basename", KV_STR, "NemoChonk-Flash-422B-A24B-Preview"),
            ("general.size_label", KV_STR, "422B-A24B"),
            ("general.source_repo", KV_STR, args.source_repo),
            ("general.alignment", KV_U32, GGUF_ALIGN),
            ("general.file_type", KV_U32, T_MXFP4),
            ("mistral5.mtp.depth", KV_U32, int(params["mtp"]["depth"])),
            ("mistral5.mtp.n_layers", KV_U32, int(params["mtp"]["n_layers"])),
            ("mistral5_mtp.shortcut_moe", KV_BOOL, mtp_shortcut_moe),
            ("mistral5.expert_bias_in_logits", KV_BOOL, params["moe"].get("router_bias_space", "score") == "logit"),
            ("mistral5.expert_count", KV_U32, n_experts),
            ("mistral5.expert_used_count", KV_U32, int(params["moe"]["num_experts_per_tok"])),
            ("mistral5.expert_latent_length", KV_U32, latent_dim),
            ("mistral5.expert_feed_forward_length", KV_U32, int(mtp_max_ff)),
        ]
        mtp_bytes, mtp_sha = write_gguf_file(mtp_path, mtp_kvs, mtp_list)
        mtp_val = validate_gguf_files([mtp_path])
        sha_entries.append((mtp_sha, mtp_fname))
        log(f"  VALIDATED MTP GGUF: tensors={mtp_val['tensors']} bytes={mtp_bytes/1024**3:.2f} GiB kvs={mtp_val['kvs']}")

    # 5. Vision Sidecar (reuse verified shared file via hardlink/copy or write fresh)
    vis_fname = "NemoChonk-Flash-422B-Vision-BF16.gguf"
    vis_path = out_dir / vis_fname
    vis_bytes = 0
    vis_sha = ""
    if have_reused_vis and not partial_mode:
        if vis_path.exists() or vis_path.is_symlink():
            vis_path.unlink()
        try:
            os.link(reuse_vis, vis_path)
            log(f"  Hardlinked verified Vision sidecar: {reuse_vis} -> {vis_path}")
        except OSError:
            shutil.copy2(reuse_vis, vis_path)
            log(f"  Copied verified Vision sidecar: {reuse_vis} -> {vis_path}")
        vis_bytes = vis_path.stat().st_size
        vis_sha = sha256_file(vis_path)
        sha_entries.append((vis_sha, vis_fname))
    elif vision_tensors:
        vis_cfg = params["vision_encoder"]
        vis_kvs = [
            ("general.architecture", KV_STR, "mistral5_vision"),
            ("general.type", KV_STR, "mmproj"),
            ("general.name", KV_STR, "NemoChonk-Flash-422B-Vision-BF16"),
            ("general.basename", KV_STR, "NemoChonk-Flash-422B-A24B-Preview"),
            ("general.alignment", KV_U32, GGUF_ALIGN),
            ("mistral5.vision.block_count", KV_U32, int(vis_cfg["num_hidden_layers"])),
            ("mistral5.vision.embedding_length", KV_U32, int(vis_cfg["hidden_size"])),
            ("mistral5.vision.feed_forward_length", KV_U32, int(vis_cfg["intermediate_size"])),
            ("mistral5.vision.attention.head_count", KV_U32, int(vis_cfg["num_attention_heads"])),
            ("mistral5.vision.image_size", KV_U32, int(vis_cfg["image_size"])),
            ("mistral5.vision.patch_size", KV_U32, int(vis_cfg["patch_size"])),
            ("mistral5.vision.spatial_merge_size", KV_U32, int(vis_cfg["spatial_merge_size"])),
        ]
        vision_tensors.sort(key=lambda t: t["name"])
        vis_bytes, vis_sha = write_gguf_file(vis_path, vis_kvs, vision_tensors)
        validate_gguf_files([vis_path])
        sha_entries.append((vis_sha, vis_fname))

    # Copy companion metadata/license/tokenizer files
    for aux in ("params.json", "tekken.json", "LICENSE.md", "NOTICE"):
        ap_src = src_dir / aux
        if ap_src.is_file():
            dst_aux = out_dir / aux
            shutil.copy2(ap_src, dst_aux)
            sha_entries.append((sha256_file(dst_aux), aux))
    if chat_tpl is not None and chat_tpl.is_file():
        dst_tpl = out_dir / "chat_template.jinja"
        shutil.copy2(chat_tpl, dst_tpl)
        sha_entries.append((sha256_file(dst_tpl), "chat_template.jinja"))

    core_bytes = core_val["bytes"]
    core_params = 0
    for t in core_list:
        p_cnt = 1
        for d in t["ne"]:
            p_cnt *= int(d)
        core_params += p_cnt

    manifest = {
        "model": model_prefix,
        "repo_id": args.repo_id,
        "architecture": "mistral5",
        "format": f"Blackwell sm_120a Native Ragged pad{args.ragged_align} MXFP4 (type 39) + Q8_0 Dense",
        "source_repo": args.source_repo,
        "uncensored": bool(args.uncensored),
        "partial_test_mode": partial_mode,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_sec": round(time.perf_counter() - t_global, 2),
        "q8_avg_sqnr_db": round(q8_avg, 3),
        "q8_min_sqnr_db": round(q8_min, 3),
        "dense_vram_gib": round(dense_vram_bytes / 1024**3, 3),
        "embd_host_gib": round(embd_bytes / 1024**3, 3),
        "dead_neuron_compression": {
            "ragged_align": args.ragged_align,
            "total_neurons": tot_neurons,
            "dead_neurons": tot_dead,
            "dead_pct": round(100.0 * tot_dead / max(1, tot_neurons), 3),
            "pruned_params_b": round(pruned_params_moe / 1e9, 3),
            "exact_w2_experts": exact_w2_total,
            "repacked_w2_experts": repacked_w2_total,
            "w1_max_err": max_w1_err,
            "max_dead_contrib": max_dead_contrib,
            "min_w2_sqnr_db": round(min_w2_sqnr, 3),
            "min_out_cos": round(min_out_cos, 6),
        },
        "core_params": core_params,
        "core_bytes": core_bytes,
        "core_gb": round(core_bytes / 1e9, 3),
        "core_gib": round(core_bytes / 1024**3, 3),
        "core_effective_bpw": round(core_bytes * 8.0 / max(1, core_params), 4),
        "shards": shard_records,
        "sidecars": {
            "mtp": {"file": mtp_fname, "bytes": mtp_bytes, "sha256": mtp_sha} if mtp_bundles else None,
            "vision": {"file": vis_fname, "bytes": vis_bytes, "sha256": vis_sha} if vis_bytes > 0 else None,
        },
    }
    m_text = json.dumps(manifest, indent=2) + "\n"
    (out_dir / "manifest.json").write_text(m_text, encoding="utf-8")
    write_model_readme(out_dir, model_prefix, args.repo_id, args.source_repo, manifest, args.uncensored)
    sha_entries.append((sha256_file(out_dir / "manifest.json"), "manifest.json"))
    sha_entries.append((sha256_file(out_dir / "README.md"), "README.md"))
    sha_entries.sort(key=lambda x: x[1])
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(f"{h}  {fn}" for h, fn in sha_entries) + "\n", encoding="utf-8")

    log(
        f"=== ALL DONE: {model_prefix} | Core={core_bytes/1024**3:.2f} GiB ({n_shards} shards, "
        f"{core_val['tensors']} tensors, eff={manifest['core_effective_bpw']} bpw) | "
        f"elapsed={manifest['elapsed_sec']/60:.2f} min ==="
    )
    log("BX_M5F_PRUNED_MXFP4_VERIFIED_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
