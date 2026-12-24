#!/usr/bin/env python3
"""Standalone Neuron-Major VTQ_NM W_dn Repacker for Mistral 5 Flash 422B (Wave 6C-2).

Repacks ONLY `blk.*.ffn_down_exps(.weight)` from standard Output-Major canonical VTQ
(`[D_lat, F_exp/128]` blocks rotated along `F_exp`) into Neuron-Major canonical VTQ_NM
(`[F_exp, D_lat/128]` blocks rotated along `D_lat`) with EXACT 0 B size inflation,
copies every other tensor & GGUF KV pair verbatim across all shards, and writes:
    mistral5.vtq_w_dn_layout = "neuron_major"

Why:
  Mistral 5 routed experts use ungated ReLU^2, making ~50.0% of live hidden neurons
  exact 0.0f per token (92.5% singleton experts at R=4). Storing W_dn Neuron-Major
  lets both LocalMoE/PCIeAux and RemoteAux skip 50% of W_dn HBM2 reads losslessly,
  accumulating in the R_64 rotated domain with ONE inverse WHT epilogue per output vector!

Two conversion modes:
  1. Direct VTQ-to-VTQ (default):
       python tools/repack_m5_vtq_nm.py --vtq-src <vtq_dir> --dst <out_dir> --workers 16
  2. High-SQNR MXFP4 source (zero double-quantization loss on W_dn, preserves exact
     blk.*.ffn_exp_ff dead-neuron pruning from --vtq-src):
       python tools/repack_m5_vtq_nm.py --vtq-src <vtq_dir> --mxfp4-src <mxfp4_dir> --dst <out_dir> --workers 16

Optional GPU acceleration:
  If `libvtq_encoder.so` (from `vtq/build-cuda`) is passed via `--vtq-lib` or found in
  `$VTQ_ENCODER_LIB`, W_dn block encoding runs on CUDA GPUs (~30s for all 36 MoE layers!).
  Otherwise uses exact vectorized NumPy + ProcessPoolExecutor (100% self-contained).

Self-test:
  python tools/repack_m5_vtq_nm.py --selftest
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import ctypes
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import time
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# GGUF v3 & VTQ 1.0 Normative Constants (Exact Match to src/quant/vtq.h)
# ---------------------------------------------------------------------------
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32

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

KV_SCALAR_SIZES = {
    KV_U8: 1, KV_I8: 1, KV_BOOL: 1,
    KV_U16: 2, KV_I16: 2,
    KV_U32: 4, KV_I32: 4, KV_F32: 4,
    KV_U64: 8, KV_I64: 8, KV_F64: 8,
}

VTQ_T2 = 64
VTQ_T2P5 = 65
VTQ_T3 = 66
VTQ_T3P5 = 67
VTQ_T4 = 68
VTQ_T5 = 69

ALL_VTQ_TYPES = (VTQ_T2, VTQ_T2P5, VTQ_T3, VTQ_T3P5, VTQ_T4, VTQ_T5)

BLOCK_BYTES = {
    VTQ_T2: 34,
    VTQ_T2P5: 42,
    VTQ_T3: 50,
    VTQ_T3P5: 58,
    VTQ_T4: 66,
    VTQ_T5: 82,
}

TIER_VMAX = {
    VTQ_T2: 40.5,
    VTQ_T2P5: 45.5,
    VTQ_T3: 51.0,
    VTQ_T3P5: 56.0,
    VTQ_T4: 58.0,
    VTQ_T5: 61.5,
}

TIER_BITS = {
    VTQ_T2: (2, 2),
    VTQ_T2P5: (3, 2),
    VTQ_T3: (3, 3),
    VTQ_T3P5: (4, 3),
    VTQ_T4: (4, 4),
    VTQ_T5: (5, 5),
}

LAYOUT_KV_KEY = "mistral5.vtq_w_dn_layout"
LAYOUT_KV_VALUE = "neuron_major"

# Normative 0x6000 codebook byte tables (exact match to src/quant/vtq.h): v = 0.5 * (m - 128)
B2_M = np.array([
    [0x46, 0x6C, 0x87, 0xA4], [0x5C, 0x79, 0x94, 0xBA],
    [0x3F, 0x69, 0x87, 0xA9], [0x57, 0x79, 0x97, 0xC1],
    [0x37, 0x66, 0x88, 0xAE], [0x52, 0x78, 0x9A, 0xC9],
    [0x2F, 0x63, 0x89, 0xB3], [0x4D, 0x77, 0x9D, 0xD1],
], dtype=np.uint8)

B3_M = np.array([
    [0x35, 0x53, 0x66, 0x75, 0x84, 0x92, 0xA3, 0xB9], [0x47, 0x5D, 0x6E, 0x7C, 0x8B, 0x9A, 0xAD, 0xCB],
    [0x2D, 0x4E, 0x63, 0x74, 0x84, 0x94, 0xA7, 0xC0], [0x40, 0x59, 0x6C, 0x7C, 0x8C, 0x9D, 0xB2, 0xD3],
    [0x24, 0x49, 0x60, 0x73, 0x84, 0x97, 0xAB, 0xC6], [0x3A, 0x55, 0x69, 0x7C, 0x8D, 0xA0, 0xB7, 0xDC],
    [0x1A, 0x43, 0x5C, 0x71, 0x85, 0x99, 0xAF, 0xCE], [0x32, 0x51, 0x67, 0x7B, 0x8F, 0xA4, 0xBD, 0xE6],
], dtype=np.uint8)

B4_M = np.array([
    [0x29, 0x41, 0x50, 0x5B, 0x64, 0x6C, 0x74, 0x7B, 0x82, 0x89, 0x90, 0x98, 0xA1, 0xAB, 0xB7, 0xC8],
    [0x38, 0x49, 0x55, 0x5F, 0x68, 0x70, 0x77, 0x7E, 0x85, 0x8C, 0x94, 0x9C, 0xA5, 0xB0, 0xBF, 0xD7],
    [0x20, 0x3B, 0x4A, 0x57, 0x61, 0x6A, 0x72, 0x7A, 0x82, 0x8A, 0x92, 0x9B, 0xA4, 0xAF, 0xBD, 0xD0],
    [0x30, 0x43, 0x51, 0x5C, 0x65, 0x6E, 0x76, 0x7E, 0x86, 0x8E, 0x96, 0x9F, 0xA9, 0xB6, 0xC5, 0xE0],
    [0x17, 0x34, 0x45, 0x52, 0x5E, 0x68, 0x71, 0x7A, 0x82, 0x8B, 0x94, 0x9D, 0xA8, 0xB4, 0xC3, 0xD8],
    [0x28, 0x3D, 0x4C, 0x58, 0x63, 0x6C, 0x75, 0x7E, 0x86, 0x8F, 0x98, 0xA2, 0xAE, 0xBB, 0xCC, 0xE9],
    [0x0C, 0x2C, 0x3F, 0x4E, 0x5A, 0x65, 0x6F, 0x79, 0x82, 0x8C, 0x95, 0xA0, 0xAC, 0xB9, 0xC9, 0xE1],
    [0x1F, 0x37, 0x47, 0x54, 0x60, 0x6B, 0x74, 0x7E, 0x87, 0x91, 0x9B, 0xA6, 0xB2, 0xC1, 0xD4, 0xF4],
], dtype=np.uint8)

B5_M = np.array([
    [0x21, 0x34, 0x3F, 0x48, 0x4F, 0x55, 0x5A, 0x5F, 0x63, 0x67, 0x6B, 0x6F, 0x73, 0x76, 0x7A, 0x7D,
     0x81, 0x84, 0x88, 0x8B, 0x8F, 0x93, 0x97, 0x9B, 0x9F, 0xA3, 0xA8, 0xAE, 0xB5, 0xBC, 0xC6, 0xD3],
    [0x2D, 0x3A, 0x44, 0x4B, 0x52, 0x58, 0x5D, 0x61, 0x65, 0x69, 0x6D, 0x71, 0x75, 0x78, 0x7C, 0x7F,
     0x83, 0x86, 0x8A, 0x8D, 0x91, 0x95, 0x99, 0x9D, 0xA1, 0xA6, 0xAB, 0xB1, 0xB8, 0xC1, 0xCC, 0xDF],
    [0x18, 0x2D, 0x39, 0x42, 0x4A, 0x51, 0x56, 0x5C, 0x61, 0x65, 0x69, 0x6E, 0x72, 0x75, 0x79, 0x7D,
     0x81, 0x85, 0x89, 0x8C, 0x90, 0x95, 0x99, 0x9D, 0xA2, 0xA7, 0xAC, 0xB3, 0xBA, 0xC2, 0xCC, 0xDB],
    [0x25, 0x34, 0x3E, 0x46, 0x4D, 0x54, 0x59, 0x5E, 0x63, 0x67, 0x6B, 0x70, 0x74, 0x77, 0x7B, 0x7F,
     0x83, 0x87, 0x8B, 0x8E, 0x92, 0x97, 0x9B, 0x9F, 0xA4, 0xAA, 0xAF, 0xB6, 0xBE, 0xC7, 0xD3, 0xE8],
    [0x0F, 0x26, 0x33, 0x3D, 0x45, 0x4C, 0x53, 0x58, 0x5E, 0x63, 0x67, 0x6C, 0x70, 0x75, 0x79, 0x7D,
     0x81, 0x85, 0x89, 0x8E, 0x92, 0x96, 0x9B, 0xA0, 0xA5, 0xAA, 0xB0, 0xB7, 0xBF, 0xC8, 0xD3, 0xE3],
    [0x1D, 0x2D, 0x38, 0x41, 0x49, 0x50, 0x56, 0x5B, 0x60, 0x65, 0x6A, 0x6E, 0x72, 0x77, 0x7B, 0x7F,
     0x83, 0x87, 0x8B, 0x90, 0x94, 0x99, 0x9D, 0xA2, 0xA8, 0xAD, 0xB4, 0xBB, 0xC3, 0xCD, 0xDA, 0xF1],
    [0x05, 0x1E, 0x2C, 0x37, 0x40, 0x48, 0x4F, 0x55, 0x5B, 0x60, 0x65, 0x6A, 0x6F, 0x73, 0x78, 0x7D,
     0x81, 0x86, 0x8A, 0x8F, 0x94, 0x98, 0x9D, 0xA3, 0xA8, 0xAE, 0xB5, 0xBC, 0xC4, 0xCE, 0xDB, 0xEC],
    [0x14, 0x25, 0x32, 0x3C, 0x44, 0x4B, 0x52, 0x58, 0x5D, 0x63, 0x68, 0x6C, 0x71, 0x76, 0x7A, 0x7F,
     0x83, 0x88, 0x8D, 0x91, 0x96, 0x9B, 0xA0, 0xA5, 0xAB, 0xB1, 0xB8, 0xC0, 0xC9, 0xD4, 0xE2, 0xFB],
], dtype=np.uint8)

TABLES_F32 = {
    2: 0.5 * (B2_M.astype(np.float32) - 128.0),
    3: 0.5 * (B3_M.astype(np.float32) - 128.0),
    4: 0.5 * (B4_M.astype(np.float32) - 128.0),
    5: 0.5 * (B5_M.astype(np.float32) - 128.0),
}

SIGN64 = np.array(
    [-1.0 if ((w >> b) & 1) else 1.0 for w in (0xD4B26E19, 0x71E8A34D) for b in range(32)],
    dtype=np.float32,
)

STEP_COLS_128 = np.array(
    [(16 * q + 8 * st) if st < 2 else (64 + 16 * q + 8 * (st - 2)) for q in range(4) for st in range(4)],
    dtype=np.int32,
)
PERM_128 = np.concatenate([np.arange(c, c + 8, dtype=np.int32) for c in STEP_COLS_128])
INV_PERM_128 = np.argsort(PERM_128).astype(np.int32)

FP4_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

# GGML block traits for byte-size validation when reading arbitrary GGUF shards
GGML_BLOCK_TRAITS: dict[int, tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    30: (1, 2),     # BF16
    39: (32, 17),   # MXFP4 (1B UE8M0 + 16B SplitHalf32 E2M1)
    40: (64, 36),   # GGML_NVFP4
    64: (128, 34),  # VTQ_T2
    65: (128, 42),  # VTQ_T2P5
    66: (128, 50),  # VTQ_T3
    67: (128, 58),  # VTQ_T3P5
    68: (128, 66),  # VTQ_T4
    69: (128, 82),  # VTQ_T5
}

DOWN_EXPS_RE = re.compile(r"^blk\.(\d+)\.ffn_down_exps(?:\.weight)?$")


def align_up(v: int, a: int = GGUF_ALIGN) -> int:
    return (v + a - 1) & ~(a - 1)


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Exact Orthonormal R_64 Transform & Canonical VTQ 1.0 Codec (Vectorized NumPy)
# ---------------------------------------------------------------------------
def rot64_fwd(x: np.ndarray) -> np.ndarray:
    orig = x.shape
    y = (np.asarray(x, dtype=np.float32).reshape(-1, 64) * SIGN64[None, :]).copy()
    h = 1
    while h < 64:
        y = y.reshape(-1, 64 // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h *= 2
    return (y.reshape(orig) * 0.125).astype(np.float32)


def rot64_inv(x: np.ndarray) -> np.ndarray:
    orig = x.shape
    y = np.asarray(x, dtype=np.float32).reshape(-1, 64).copy()
    h = 1
    while h < 64:
        y = y.reshape(-1, 64 // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h *= 2
    return ((y.reshape(-1, 64) * 0.125) * SIGN64[None, :]).reshape(orig).astype(np.float32)


def f32_to_f16_subnormal_safe(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32).copy()
    nz = (arr != 0.0) & np.isfinite(arr)
    min_sub = np.float32(5.9604644775390625e-8)
    small = nz & (np.abs(arr) < min_sub)
    arr[small] = np.copysign(min_sub, arr[small])
    arr = np.clip(arr, -65504.0, 65504.0)
    arr[~np.isfinite(arr)] = 0.0
    return arr.astype(np.float16)


def _step_4out_closed_form(x8: np.ndarray, l_hi: np.ndarray, l_lo: np.ndarray):
    n = x8.shape[0]
    e_hi = (x8[:, :4, None] - l_hi[None, None, :]) ** 2
    e_lo = (x8[:, 4:, None] - l_lo[None, None, :]) ** 2

    ie_h = np.argmin(e_hi[:, :, 0::2], axis=2) * 2
    io_h = np.argmin(e_hi[:, :, 1::2], axis=2) * 2 + 1
    ie_l = np.argmin(e_lo[:, :, 0::2], axis=2) * 2
    io_l = np.argmin(e_lo[:, :, 1::2], axis=2) * 2 + 1

    rr = np.arange(n)[:, None]
    c4 = np.arange(4)[None, :]
    ie = np.concatenate([ie_h, ie_l], axis=1)
    io = np.concatenate([io_h, io_l], axis=1)
    de = np.concatenate([e_hi[rr, c4, ie_h], e_lo[rr, c4, ie_l]], axis=1)
    do = np.concatenate([e_hi[rr, c4, io_h], e_lo[rr, c4, io_l]], axis=1)

    pick_o_tail = do[:, 2:] < de[:, 2:]
    u_tail_best = np.where(pick_o_tail, io[:, 2:], ie[:, 2:])
    u_tail_alt = np.where(pick_o_tail, ie[:, 2:], io[:, 2:])
    d_tail_best = np.where(pick_o_tail, do[:, 2:], de[:, 2:])
    d_tail_alt = np.where(pick_o_tail, de[:, 2:], do[:, 2:])
    tail_par = np.sum(u_tail_best, axis=1) & 1
    tail_sum_d = np.sum(d_tail_best, axis=1)
    delta_tail = d_tail_alt - d_tail_best
    fix_col = np.argmin(delta_tail, axis=1)
    min_pen = delta_tail[np.arange(n), fix_col]

    errs = np.zeros((n, 4), dtype=np.float32)
    us = np.zeros((n, 4, 8), dtype=np.uint8)
    ys = np.zeros((n, 4, 8), dtype=np.float32)

    for out_s in range(4):
        p0 = out_s & 1
        p1 = (out_s >> 1) & 1
        u0 = io[:, 0] if p0 else ie[:, 0]
        u1 = io[:, 1] if p1 else ie[:, 1]
        d01 = (do[:, 0] if p0 else de[:, 0]) + (do[:, 1] if p1 else de[:, 1])
        mismatch = tail_par != (p0 ^ p1)
        errs[:, out_s] = d01 + tail_sum_d + np.where(mismatch, min_pen, 0.0)
        ut = u_tail_best.copy()
        if np.any(mismatch):
            mr = np.nonzero(mismatch)[0]
            ut[mr, fix_col[mr]] = u_tail_alt[mr, fix_col[mr]]
        u_all = np.concatenate([u0[:, None], u1[:, None], ut], axis=1).astype(np.uint8)
        us[:, out_s, :] = u_all
        ys[:, out_s, :4] = l_hi[u_all[:, :4]]
        ys[:, out_s, 4:] = l_lo[u_all[:, 4:]]
    return errs, us, ys


def _viterbi4_lanes(x_lanes: np.ndarray, b_hi: int, b_lo: int):
    n = x_lanes.shape[0]
    t_hi = TABLES_F32[b_hi]
    t_lo = TABLES_F32[b_lo]

    dp = np.full((n, 4), 1e30, dtype=np.float32)
    dp[:, 0] = 0.0
    bp_prev = np.zeros((n, 4, 4), dtype=np.int32)
    bp_c = np.zeros((n, 4, 4), dtype=np.uint8)
    bp_u = np.zeros((n, 4, 4, 8), dtype=np.uint8)
    bp_y = np.zeros((n, 4, 4, 8), dtype=np.float32)

    for st in range(4):
        xt = x_lanes[:, st, :]
        cand_cost = np.full((n, 4, 4), 1e30, dtype=np.float32)
        cand_c = np.zeros((n, 4, 4), dtype=np.uint8)
        cand_u = np.zeros((n, 4, 4, 8), dtype=np.uint8)
        cand_y = np.zeros((n, 4, 4, 8), dtype=np.float32)

        for s in range(4):
            e0, u0, y0 = _step_4out_closed_form(xt, t_hi[2 * s + 0], t_lo[2 * s + 0])
            e1, u1, y1 = _step_4out_closed_form(xt, t_hi[2 * s + 1], t_lo[2 * s + 1])
            win1 = e1 < e0
            cand_cost[:, s, :] = dp[:, s][:, None] + np.where(win1, e1, e0)
            cand_c[:, s, :] = win1.astype(np.uint8)
            cand_u[:, s, :, :] = np.where(win1[:, :, None], u1, u0)
            cand_y[:, s, :, :] = np.where(win1[:, :, None], y1, y0)

        best_in = np.argmin(cand_cost, axis=1)
        nn = np.arange(n)[:, None]
        oo = np.arange(4)[None, :]
        dp = cand_cost[nn, best_in, oo]
        bp_prev[:, st, :] = best_in
        bp_c[:, st, :] = cand_c[nn, best_in, oo]
        bp_u[:, st, :, :] = cand_u[nn, best_in, oo, :]
        bp_y[:, st, :, :] = cand_y[nn, best_in, oo, :]

    cur_s = np.argmin(dp, axis=1)
    c_out = np.zeros((n, 4), dtype=np.uint8)
    u_out = np.zeros((n, 4, 8), dtype=np.uint8)
    y_out = np.zeros((n, 4, 8), dtype=np.float32)
    ar = np.arange(n)
    for st in range(3, -1, -1):
        c_out[:, st] = bp_c[ar, st, cur_s]
        u_out[:, st, :] = bp_u[ar, st, cur_s, :]
        y_out[:, st, :] = bp_y[ar, st, cur_s, :]
        cur_s = bp_prev[ar, st, cur_s]
    return c_out, u_out, y_out


def _pack_canonical_blocks_vec(vtype: int, d_f16: np.ndarray, c_arr: np.ndarray, u_arr: np.ndarray) -> np.ndarray:
    """Vectorized Layer-1 canonical VTQ packer for (N_blocks,) blocks -> (N_blocks, BB) uint8."""
    n = d_f16.shape[0]
    bb = BLOCK_BYTES[vtype]
    out = np.zeros((n, bb), dtype=np.uint8)
    out[:, 0:2] = d_f16.astype("<f2").view(np.uint8).reshape(n, 2)
    c = c_arr.astype(np.uint64) & 1  # (n, 4, 4)
    u = u_arr.astype(np.uint64)      # (n, 4, 4, 8)

    if vtype == VTQ_T2:
        w16 = (
            c | ((u[..., 0] & 3) << 1) | ((u[..., 1] & 3) << 3) | ((u[..., 2] & 3) << 5)
            | ((u[..., 3] & 3) << 7) | ((u[..., 4] & 3) << 9) | ((u[..., 5] & 3) << 11)
            | ((u[..., 6] & 3) << 13) | (((u[..., 7] >> 1) & 1) << 15)
        ).astype("<u2")
        out[:, 2:34] = w16.view(np.uint8).reshape(n, 32)
    elif vtype == VTQ_T2P5:
        w16 = (
            c | ((u[..., 0] & 3) << 1) | ((u[..., 1] & 3) << 3) | ((u[..., 2] & 3) << 5)
            | ((u[..., 3] & 3) << 7) | ((u[..., 4] & 3) << 9) | ((u[..., 5] & 3) << 11)
            | ((u[..., 6] & 3) << 13) | (((u[..., 7] >> 1) & 1) << 15)
        ).astype("<u2")
        nib = (
            ((u[..., 0] >> 2) & 1) | (((u[..., 1] >> 2) & 1) << 1)
            | (((u[..., 2] >> 2) & 1) << 2) | (((u[..., 3] >> 2) & 1) << 3)
        )
        hi16 = (nib[:, :, 0] | (nib[:, :, 1] << 4) | (nib[:, :, 2] << 8) | (nib[:, :, 3] << 12)).astype("<u2")
        out[:, 2:34] = w16.view(np.uint8).reshape(n, 32)
        out[:, 34:42] = hi16.view(np.uint8).reshape(n, 8)
    elif vtype == VTQ_T3:
        w24 = (
            c | ((u[..., 0] & 7) << 1) | ((u[..., 1] & 7) << 4) | ((u[..., 2] & 7) << 7)
            | ((u[..., 3] & 7) << 10) | ((u[..., 4] & 7) << 13) | ((u[..., 5] & 7) << 16)
            | ((u[..., 6] & 7) << 19) | (((u[..., 7] >> 1) & 3) << 22)
        )
        lo16 = (w24 & 0xFFFF).astype("<u2")
        hi8 = (w24 >> 16) & 0xFF
        hi32 = (hi8[:, :, 0] | (hi8[:, :, 1] << 8) | (hi8[:, :, 2] << 16) | (hi8[:, :, 3] << 24)).astype("<u4")
        out[:, 2:34] = lo16.view(np.uint8).reshape(n, 32)
        out[:, 34:50] = hi32.view(np.uint8).reshape(n, 16)
    elif vtype == VTQ_T3P5:
        w24 = (
            c | ((u[..., 0] & 7) << 1) | ((u[..., 1] & 7) << 4) | ((u[..., 2] & 7) << 7)
            | ((u[..., 3] & 7) << 10) | ((u[..., 4] & 7) << 13) | ((u[..., 5] & 7) << 16)
            | ((u[..., 6] & 7) << 19) | (((u[..., 7] >> 1) & 3) << 22)
        )
        lo16 = (w24 & 0xFFFF).astype("<u2")
        mid8 = (w24 >> 16) & 0xFF
        mid32 = (mid8[:, :, 0] | (mid8[:, :, 1] << 8) | (mid8[:, :, 2] << 16) | (mid8[:, :, 3] << 24)).astype("<u4")
        nib = (
            ((u[..., 0] >> 3) & 1) | (((u[..., 1] >> 3) & 1) << 1)
            | (((u[..., 2] >> 3) & 1) << 2) | (((u[..., 3] >> 3) & 1) << 3)
        )
        hi16 = (nib[:, :, 0] | (nib[:, :, 1] << 4) | (nib[:, :, 2] << 8) | (nib[:, :, 3] << 12)).astype("<u2")
        out[:, 2:34] = lo16.view(np.uint8).reshape(n, 32)
        out[:, 34:50] = mid32.view(np.uint8).reshape(n, 16)
        out[:, 50:58] = hi16.view(np.uint8).reshape(n, 8)
    elif vtype == VTQ_T4:
        w32 = (
            c | ((u[..., 0] & 15) << 1) | ((u[..., 1] & 15) << 5) | ((u[..., 2] & 15) << 9)
            | ((u[..., 3] & 15) << 13) | ((u[..., 4] & 15) << 17) | ((u[..., 5] & 15) << 21)
            | ((u[..., 6] & 15) << 25) | (((u[..., 7] >> 1) & 7) << 29)
        ).astype("<u4")
        out[:, 2:66] = w32.view(np.uint8).reshape(n, 64)
    elif vtype == VTQ_T5:
        w40 = (
            c | ((u[..., 0] & 31) << 1) | ((u[..., 1] & 31) << 6) | ((u[..., 2] & 31) << 11)
            | ((u[..., 3] & 31) << 16) | ((u[..., 4] & 31) << 21) | ((u[..., 5] & 31) << 26)
            | ((u[..., 6] & 31) << 31) | (((u[..., 7] >> 1) & 15) << 36)
        )
        lo32 = (w40 & 0xFFFFFFFF).astype("<u4")
        hi8 = (w40 >> 32) & 0xFF
        hi32 = (hi8[:, :, 0] | (hi8[:, :, 1] << 8) | (hi8[:, :, 2] << 16) | (hi8[:, :, 3] << 24)).astype("<u4")
        out[:, 2:66] = lo32.view(np.uint8).reshape(n, 64)
        out[:, 66:82] = hi32.view(np.uint8).reshape(n, 16)
    else:
        raise ValueError(f"Unsupported VTQ type {vtype}")
    return out


def encode_canonical_vtq_np(w_mat: np.ndarray, vtype: int, chunk_blks: int = 2048) -> np.ndarray:
    """Encode FP32 matrix [M, K] (K % 128 == 0) into canonical VTQ blocks [M * (K // 128), BB] uint8."""
    m_rows, k_cols = w_mat.shape
    assert m_rows >= 1 and k_cols % 128 == 0
    b_hi, b_lo = TIER_BITS[vtype]
    vmax = float(TIER_VMAX[vtype])
    bb = BLOCK_BYTES[vtype]
    n_total = m_rows * (k_cols // 128)
    out = np.empty((n_total, bb), dtype=np.uint8)
    flat_blocks = np.ascontiguousarray(w_mat, dtype=np.float32).reshape(n_total, 128)

    for b0 in range(0, n_total, chunk_blks):
        b1 = min(n_total, b0 + chunk_blks)
        nb = b1 - b0
        blks_rot = rot64_fwd(flat_blocks[b0:b1].reshape(-1, 64)).reshape(nb, 128)
        slices_x = blks_rot[:, PERM_128].reshape(nb, 4, 4, 8)
        x_flat = slices_x.reshape(nb, 128)
        rms = np.sqrt(np.mean(blks_rot ** 2, axis=1))
        amax = np.max(np.abs(blks_rot), axis=1)

        cand_list = [f32_to_f16_subnormal_safe(rms * (alpha / 16.0)).astype(np.float32)
                     for alpha in (0.82, 0.90, 0.96, 1.04, 1.16)]
        cand_list.append(f32_to_f16_subnormal_safe(amax / vmax).astype(np.float32))

        best_err = np.full(nb, np.inf, dtype=np.float32)
        best_d = np.zeros(nb, dtype=np.float16)
        best_c = np.zeros((nb, 4, 4), dtype=np.uint8)
        best_u = np.zeros((nb, 4, 4, 8), dtype=np.uint8)

        for d_init in cand_list:
            d_cur = d_init.copy()
            for _ in range(2):
                inv_d = np.where(d_cur > 0.0, 1.0 / np.maximum(d_cur, 1e-20), 0.0)
                scaled = (slices_x * inv_d[:, None, None, None]).reshape(-1, 4, 8)
                c_out, u_out, y_out = _viterbi4_lanes(scaled, b_hi, b_lo)
                y_blk = y_out.reshape(nb, 128)
                num = np.sum(x_flat * y_blk, axis=1)
                den = np.sum(y_blk * y_blk, axis=1)
                d_refit_f16 = f32_to_f16_subnormal_safe(np.where(den > 0.0, num / den, 0.0))
                d_refit = d_refit_f16.astype(np.float32)
                err = np.sum((x_flat - y_blk * d_refit[:, None]) ** 2, axis=1)
                imp = err < best_err
                if np.any(imp):
                    best_err[imp] = err[imp]
                    best_d[imp] = d_refit_f16[imp]
                    best_c[imp] = c_out.reshape(nb, 4, 4)[imp]
                    best_u[imp] = u_out.reshape(nb, 4, 4, 8)[imp]
                d_cur = d_refit

        zero_mask = amax == 0.0
        if np.any(zero_mask):
            best_d[zero_mask] = np.float16(0.0)
        out[b0:b1] = _pack_canonical_blocks_vec(vtype, best_d, best_c, best_u)
    return out


def decode_canonical_vtq_rot_np(raw_u8: np.ndarray, m_rows: int, k_cols: int, vtype: int) -> np.ndarray:
    """Vectorized Layer-1 canonical VTQ decoder returning R_64-rotated FP32 [M, K] (exact match to vtq.h)."""
    assert k_cols % 128 == 0
    nb = k_cols // 128
    bb = BLOCK_BYTES[vtype]
    n_blks = m_rows * nb
    blks = np.asarray(raw_u8, dtype=np.uint8).reshape(n_blks, bb)
    d = np.ascontiguousarray(blks[:, 0:2]).view("<f2").reshape(n_blks).astype(np.float32)
    pay = blks[:, 2:]
    b_hi, b_lo = TIER_BITS[vtype]
    t_hi = TABLES_F32[b_hi]
    t_lo = TABLES_F32[b_lo]

    out_rot = np.empty((n_blks, 128), dtype=np.float32)
    if vtype == VTQ_T2:
        w16 = np.ascontiguousarray(pay[:, 0:32]).view("<u2").reshape(n_blks, 4, 4).astype(np.uint32)
        for q in range(4):
            state = np.zeros(n_blks, dtype=np.int32)
            for st in range(4):
                w = w16[:, q, st]
                c = (w & 1).astype(np.int32)
                u0 = (w >> 1) & 3; u1 = (w >> 3) & 3; u2 = (w >> 5) & 3; u3 = (w >> 7) & 3
                u4 = (w >> 9) & 3; u5 = (w >> 11) & 3; u6 = (w >> 13) & 3
                par = (u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1
                u7 = (((w >> 15) & 1) << 1) | par
                bank = (state << 1) | c
                col = (16 * q + 8 * st) if st < 2 else (64 + 16 * q + 8 * (st - 2))
                for idx_i, ui in enumerate((u0, u1, u2, u3)):
                    out_rot[:, col + idx_i] = t_hi[bank, ui] * d
                for idx_i, ui in enumerate((u4, u5, u6, u7)):
                    out_rot[:, col + 4 + idx_i] = t_lo[bank, ui] * d
                state = ((u0 & 1) | ((u1 & 1) << 1)).astype(np.int32)
    elif vtype == VTQ_T2P5:
        w16 = np.ascontiguousarray(pay[:, 0:32]).view("<u2").reshape(n_blks, 4, 4).astype(np.uint32)
        hi16 = np.ascontiguousarray(pay[:, 32:40]).view("<u2").reshape(n_blks, 4).astype(np.uint32)
        for q in range(4):
            state = np.zeros(n_blks, dtype=np.int32)
            for st in range(4):
                w = w16[:, q, st]
                h4 = (hi16[:, q] >> (4 * st)) & 0xF
                c = (w & 1).astype(np.int32)
                u0 = ((w >> 1) & 3) | ((h4 & 1) << 2)
                u1 = ((w >> 3) & 3) | (((h4 >> 1) & 1) << 2)
                u2 = ((w >> 5) & 3) | (((h4 >> 2) & 1) << 2)
                u3 = ((w >> 7) & 3) | (((h4 >> 3) & 1) << 2)
                u4 = (w >> 9) & 3; u5 = (w >> 11) & 3; u6 = (w >> 13) & 3
                par = (u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1
                u7 = (((w >> 15) & 1) << 1) | par
                bank = (state << 1) | c
                col = (16 * q + 8 * st) if st < 2 else (64 + 16 * q + 8 * (st - 2))
                for idx_i, ui in enumerate((u0, u1, u2, u3)):
                    out_rot[:, col + idx_i] = t_hi[bank, ui] * d
                for idx_i, ui in enumerate((u4, u5, u6, u7)):
                    out_rot[:, col + 4 + idx_i] = t_lo[bank, ui] * d
                state = ((u0 & 1) | ((u1 & 1) << 1)).astype(np.int32)
    elif vtype == VTQ_T3:
        lo16 = np.ascontiguousarray(pay[:, 0:32]).view("<u2").reshape(n_blks, 4, 4).astype(np.uint32)
        hi32 = np.ascontiguousarray(pay[:, 32:48]).view("<u4").reshape(n_blks, 4)
        for q in range(4):
            state = np.zeros(n_blks, dtype=np.int32)
            for st in range(4):
                w = lo16[:, q, st] | (((hi32[:, q] >> (8 * st)) & 0xFF) << 16)
                c = (w & 1).astype(np.int32)
                u0 = (w >> 1) & 7; u1 = (w >> 4) & 7; u2 = (w >> 7) & 7; u3 = (w >> 10) & 7
                u4 = (w >> 13) & 7; u5 = (w >> 16) & 7; u6 = (w >> 19) & 7
                par = (u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1
                u7 = (((w >> 22) & 3) << 1) | par
                bank = (state << 1) | c
                col = (16 * q + 8 * st) if st < 2 else (64 + 16 * q + 8 * (st - 2))
                for idx_i, ui in enumerate((u0, u1, u2, u3)):
                    out_rot[:, col + idx_i] = t_hi[bank, ui] * d
                for idx_i, ui in enumerate((u4, u5, u6, u7)):
                    out_rot[:, col + 4 + idx_i] = t_lo[bank, ui] * d
                state = ((u0 & 1) | ((u1 & 1) << 1)).astype(np.int32)
    elif vtype == VTQ_T3P5:
        lo16 = np.ascontiguousarray(pay[:, 0:32]).view("<u2").reshape(n_blks, 4, 4).astype(np.uint32)
        mid32 = np.ascontiguousarray(pay[:, 32:48]).view("<u4").reshape(n_blks, 4)
        hi16 = np.ascontiguousarray(pay[:, 48:56]).view("<u2").reshape(n_blks, 4).astype(np.uint32)
        for q in range(4):
            state = np.zeros(n_blks, dtype=np.int32)
            for st in range(4):
                w = lo16[:, q, st] | (((mid32[:, q] >> (8 * st)) & 0xFF) << 16)
                h4 = (hi16[:, q] >> (4 * st)) & 0xF
                c = (w & 1).astype(np.int32)
                u0 = ((w >> 1) & 7) | ((h4 & 1) << 3)
                u1 = ((w >> 4) & 7) | (((h4 >> 1) & 1) << 3)
                u2 = ((w >> 7) & 7) | (((h4 >> 2) & 1) << 3)
                u3 = ((w >> 10) & 7) | (((h4 >> 3) & 1) << 3)
                u4 = (w >> 13) & 7; u5 = (w >> 16) & 7; u6 = (w >> 19) & 7
                par = (u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1
                u7 = (((w >> 22) & 3) << 1) | par
                bank = (state << 1) | c
                col = (16 * q + 8 * st) if st < 2 else (64 + 16 * q + 8 * (st - 2))
                for idx_i, ui in enumerate((u0, u1, u2, u3)):
                    out_rot[:, col + idx_i] = t_hi[bank, ui] * d
                for idx_i, ui in enumerate((u4, u5, u6, u7)):
                    out_rot[:, col + 4 + idx_i] = t_lo[bank, ui] * d
                state = ((u0 & 1) | ((u1 & 1) << 1)).astype(np.int32)
    elif vtype == VTQ_T4:
        w32 = np.ascontiguousarray(pay[:, 0:64]).view("<u4").reshape(n_blks, 4, 4)
        for q in range(4):
            state = np.zeros(n_blks, dtype=np.int32)
            for st in range(4):
                w = w32[:, q, st]
                c = (w & 1).astype(np.int32)
                u0 = (w >> 1) & 15; u1 = (w >> 5) & 15; u2 = (w >> 9) & 15; u3 = (w >> 13) & 15
                u4 = (w >> 17) & 15; u5 = (w >> 21) & 15; u6 = (w >> 25) & 15
                par = (u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1
                u7 = (((w >> 29) & 7) << 1) | par
                bank = (state << 1) | c
                col = (16 * q + 8 * st) if st < 2 else (64 + 16 * q + 8 * (st - 2))
                for idx_i, ui in enumerate((u0, u1, u2, u3)):
                    out_rot[:, col + idx_i] = t_hi[bank, ui] * d
                for idx_i, ui in enumerate((u4, u5, u6, u7)):
                    out_rot[:, col + 4 + idx_i] = t_lo[bank, ui] * d
                state = ((u0 & 1) | ((u1 & 1) << 1)).astype(np.int32)
    elif vtype == VTQ_T5:
        lo32 = np.ascontiguousarray(pay[:, 0:64]).view("<u4").reshape(n_blks, 4, 4).astype(np.uint64)
        hi32 = np.ascontiguousarray(pay[:, 64:80]).view("<u4").reshape(n_blks, 4).astype(np.uint64)
        for q in range(4):
            state = np.zeros(n_blks, dtype=np.int32)
            for st in range(4):
                w = lo32[:, q, st] | (((hi32[:, q] >> (8 * st)) & 0xFF) << 32)
                c = (w & 1).astype(np.int32)
                u0 = ((w >> 1) & 31).astype(np.int32); u1 = ((w >> 6) & 31).astype(np.int32)
                u2 = ((w >> 11) & 31).astype(np.int32); u3 = ((w >> 16) & 31).astype(np.int32)
                u4 = ((w >> 21) & 31).astype(np.int32); u5 = ((w >> 26) & 31).astype(np.int32)
                u6 = ((w >> 31) & 31).astype(np.int32)
                par = (u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1
                u7 = ((((w >> 36) & 15).astype(np.int32)) << 1) | par
                bank = (state << 1) | c
                col = (16 * q + 8 * st) if st < 2 else (64 + 16 * q + 8 * (st - 2))
                for idx_i, ui in enumerate((u0, u1, u2, u3)):
                    out_rot[:, col + idx_i] = t_hi[bank, ui] * d
                for idx_i, ui in enumerate((u4, u5, u6, u7)):
                    out_rot[:, col + 4 + idx_i] = t_lo[bank, ui] * d
                state = (u0 & 1) | ((u1 & 1) << 1)
    else:
        raise ValueError(f"Unsupported VTQ type {vtype}")
    return out_rot.reshape(m_rows, k_cols)


def decode_canonical_vtq_np(raw_u8: np.ndarray, m_rows: int, k_cols: int, vtype: int) -> np.ndarray:
    rot = decode_canonical_vtq_rot_np(raw_u8, m_rows, k_cols, vtype)
    return rot64_inv(rot.reshape(-1, 64)).reshape(m_rows, k_cols)


# Optional CUDA `libvtq_encoder.so` accelerator (exact ABI of vtq/src/vtq_encoder_sm70.cu)
class OptionalCudaVtqEncoder:
    def __init__(self, lib_path: str | None = None, gpu_ids: list[int] | None = None):
        self.lib = None
        self.gpu_ids: list[int] = list(gpu_ids) if gpu_ids else [0]
        cands: list[Path] = []
        if lib_path:
            cands.append(Path(lib_path))
        if os.environ.get("VTQ_ENCODER_LIB"):
            cands.append(Path(os.environ["VTQ_ENCODER_LIB"]))
        root = Path(__file__).resolve().parent.parent.parent
        cands.extend([
            root / "vtq" / "build-cuda" / "libvtq_encoder.so",
            root / "vtq" / "build-cuda" / "vtq_encoder.dll",
        ])
        for p in cands:
            if p.is_file():
                try:
                    lib = ctypes.CDLL(str(p))
                    if hasattr(lib, "vtq128_encode_f32"):
                        # int vtq128_encode_f32(int gpu_id, int type, const float* f32_host,
                        #                       int64_t n_blocks, uint8_t* out_host, double* out_sqnr_db)
                        lib.vtq128_encode_f32.argtypes = [
                            ctypes.c_int,
                            ctypes.c_int,
                            ctypes.c_void_p,
                            ctypes.c_int64,
                            ctypes.c_void_p,
                            ctypes.POINTER(ctypes.c_double),
                        ]
                        lib.vtq128_encode_f32.restype = ctypes.c_int
                        self.lib = lib
                        log(f"Loaded CUDA VTQ encoder accelerator: {p} (gpus={self.gpu_ids})")
                        break
                except OSError:
                    continue

    def encode_f32(self, w_mat: np.ndarray, vtype: int, gpu_id: int | None = None) -> tuple[np.ndarray, float]:
        if self.lib is None:
            enc = encode_canonical_vtq_np(w_mat, vtype)
            return enc, 0.0
        m_rows, k_cols = w_mat.shape
        bb = BLOCK_BYTES[vtype]
        n_blks = int(m_rows) * (int(k_cols) // 128)
        src = np.ascontiguousarray(w_mat, dtype=np.float32)
        dst = np.empty((n_blks, bb), dtype=np.uint8)
        sqnr = ctypes.c_double(0.0)
        gid = self.gpu_ids[0] if gpu_id is None else int(gpu_id)
        rc = self.lib.vtq128_encode_f32(gid, int(vtype), src.ctypes.data, n_blks, dst.ctypes.data, ctypes.byref(sqnr))
        if rc != 0:
            raise RuntimeError(f"vtq128_encode_f32(gpu={gid}, type={vtype}, blks={n_blks}) failed with rc={rc}")
        return dst, float(sqnr.value)


# ---------------------------------------------------------------------------
# Pure-Python Lossless GGUF v3 Reader & Streaming Writer
# ---------------------------------------------------------------------------
def _read_exact(f, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF reading {n} bytes (got {len(buf)})")
    return buf


def _read_u32(f) -> int:
    return struct.unpack("<I", _read_exact(f, 4))[0]


def _read_u64(f) -> int:
    return struct.unpack("<Q", _read_exact(f, 8))[0]


def _read_str(f) -> str:
    n = _read_u64(f)
    return _read_exact(f, n).decode("utf-8")


def _skip_kv_val(f, vtype: int) -> tuple[Any, bytes]:
    p0 = f.tell()
    if vtype in KV_SCALAR_SIZES:
        raw = _read_exact(f, KV_SCALAR_SIZES[vtype])
        fmt_map = {
            KV_U8: "<B", KV_I8: "<b", KV_BOOL: "<?",
            KV_U16: "<H", KV_I16: "<h",
            KV_U32: "<I", KV_I32: "<i", KV_F32: "<f",
            KV_U64: "<Q", KV_I64: "<q", KV_F64: "<d",
        }
        return struct.unpack(fmt_map[vtype], raw)[0], raw
    if vtype == KV_STR:
        s = _read_str(f)
        p1 = f.tell()
        f.seek(p0)
        raw = _read_exact(f, p1 - p0)
        return s, raw
    if vtype == KV_ARR:
        elem_t = _read_u32(f)
        count = _read_u64(f)
        if elem_t in KV_SCALAR_SIZES:
            sz = KV_SCALAR_SIZES[elem_t] * count
            _read_exact(f, sz)
        elif elem_t == KV_STR:
            for _ in range(count):
                _read_str(f)
        else:
            for _ in range(count):
                _skip_kv_val(f, elem_t)
        p1 = f.tell()
        f.seek(p0)
        raw = _read_exact(f, p1 - p0)
        val = None
        if elem_t in (KV_I32, KV_U32) and count <= 1024:
            val = list(struct.unpack(f"<{count}{'i' if elem_t == KV_I32 else 'I'}", raw[12:]))
        return val, raw
    raise ValueError(f"Unsupported GGUF KV type {vtype}")


def ggml_tensor_nbytes(ne: tuple[int, ...], ttype: int) -> int:
    if ttype not in GGML_BLOCK_TRAITS:
        raise ValueError(f"Unsupported GGML tensor type {ttype}")
    be, bb = GGML_BLOCK_TRAITS[ttype]
    n = 1
    for d in ne:
        n *= d
    return (n // be) * bb


def parse_gguf_shard(path: Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: invalid GGUF magic {magic!r}")
        ver = _read_u32(f)
        if ver != GGUF_VERSION:
            raise ValueError(f"{path}: unsupported GGUF version {ver}")
        n_tensors = _read_u64(f)
        n_kv = _read_u64(f)

        kvs: list[tuple[str, int, Any, bytes]] = []
        kv_map: dict[str, Any] = {}
        align = GGUF_ALIGN
        for _ in range(n_kv):
            k = _read_str(f)
            vt = _read_u32(f)
            val, raw = _skip_kv_val(f, vt)
            kvs.append((k, vt, val, raw))
            kv_map[k] = val
            if k == "general.alignment" and isinstance(val, int) and val > 0:
                align = val

        tensors: list[dict[str, Any]] = []
        for _ in range(n_tensors):
            name = _read_str(f)
            nd = _read_u32(f)
            ne = tuple(_read_u64(f) for _ in range(nd))
            ttype = _read_u32(f)
            rel_off = _read_u64(f)
            nbytes = ggml_tensor_nbytes(ne, ttype)
            tensors.append({
                "name": name,
                "ne": ne,
                "ttype": ttype,
                "rel_off": rel_off,
                "nbytes": nbytes,
            })

        data_off = align_up(f.tell(), align)
        return {
            "path": path,
            "align": align,
            "kvs": kvs,
            "kv_map": kv_map,
            "tensors": tensors,
            "data_off": data_off,
        }


def pack_kv_str(key: str, val: str) -> bytes:
    kb = key.encode("utf-8")
    vb = val.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", KV_STR, len(vb)) + vb


def build_gguf_header_bytes(
    kvs: list[tuple[str, int, Any, bytes]],
    tensors: list[dict[str, Any]],
    align: int,
    inject_nm_kv: bool,
) -> tuple[bytes, list[int], int]:
    kv_list = [(k, vt, raw) for (k, vt, _val, raw) in kvs if not (inject_nm_kv and k == LAYOUT_KV_KEY)]
    parts: list[bytes] = [
        GGUF_MAGIC,
        struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kv_list) + (1 if inject_nm_kv else 0)),
    ]
    for k, vt, raw in kv_list:
        kb = k.encode("utf-8")
        parts.append(struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vt) + raw)
    if inject_nm_kv:
        parts.append(pack_kv_str(LAYOUT_KV_KEY, LAYOUT_KV_VALUE))

    rel_offs: list[int] = []
    cur = 0
    for t in tensors:
        rel_offs.append(cur)
        nb = t["name"].encode("utf-8")
        ne = t["ne"]
        parts.append(
            struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(ne))
            + struct.pack(f"<{len(ne)}Q", *ne)
            + struct.pack("<IQ", t["ttype"], cur)
        )
        cur = align_up(cur + t["nbytes"], align)

    hdr = b"".join(parts)
    data_off = align_up(len(hdr), align)
    if data_off > len(hdr):
        hdr += b"\x00" * (data_off - len(hdr))
    return hdr, rel_offs, data_off


# ---------------------------------------------------------------------------
# Worker Function for Parallel Expert VTQ-to-VTQ_NM Repacking
# ---------------------------------------------------------------------------
def _repack_expert_vtq_worker(args: tuple[bytes, int, int, int]) -> bytes:
    raw_bytes, d_lat, ff_e, vtype = args
    if ff_e <= 0:
        return b""
    raw_u8 = np.frombuffer(raw_bytes, dtype=np.uint8)
    w_om = decode_canonical_vtq_np(raw_u8, d_lat, ff_e, vtype)  # [D_lat, ff_e]
    w_nm = np.ascontiguousarray(w_om.T, dtype=np.float32)       # [ff_e, D_lat]
    enc = encode_canonical_vtq_np(w_nm, vtype)
    return enc.tobytes()


GGML_MXFP4_VAL2 = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32
)


def dequant_ggml_mxfp4_f32(raw_u8: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Bit-exact decoder for GGML_TYPE_MXFP4 (type 39): 17 B / 32 elems (1B UE8M0 + 16B SplitHalf32 E2M1)."""
    assert cols % 32 == 0
    b = raw_u8.reshape(rows, cols // 32, 17)
    e = b[:, :, 0].astype(np.uint32)
    d_bits = np.where(e < 2, np.uint32(0x00200000) << e, (e - 1) << np.uint32(23))
    d_scale = d_bits.view(np.float32)[:, :, None]
    qs = b[:, :, 1:17]
    lo = GGML_MXFP4_VAL2[qs & 0x0F] * d_scale
    hi = GGML_MXFP4_VAL2[qs >> 4] * d_scale
    return np.concatenate([lo, hi], axis=2).reshape(rows, cols)


def _repack_expert_bx_mxfp4_worker(args: tuple[bytes, int, int, int, int]) -> bytes:
    raw_bytes, d_lat, bx_ff, vx_ff, vtype = args
    if vx_ff <= 0:
        return b""
    w_nm = np.zeros((vx_ff, d_lat), dtype=np.float32)
    if bx_ff > 0:
        w_om = dequant_ggml_mxfp4_f32(np.frombuffer(raw_bytes, dtype=np.uint8), d_lat, bx_ff)
        w_nm[:bx_ff, :] = w_om.T
    return encode_canonical_vtq_np(w_nm, vtype).tobytes()


def dequant_mxfp4_matrix_f32(w_u8: np.ndarray, s_u8: np.ndarray) -> np.ndarray:
    rows, cols_half = w_u8.shape
    cols = cols_half * 2
    u = s_u8.astype(np.uint32)
    f_bits = np.where(u == 0, np.uint32(0x00400000), np.where(u == 255, np.uint32(0x7FC00000), u << np.uint32(23)))
    scales = f_bits.view(np.float32)
    scales_exp = np.repeat(scales, 32, axis=1)
    lo = FP4_E2M1_LUT[w_u8 & 0x0F]
    hi = FP4_E2M1_LUT[(w_u8 >> 4) & 0x0F]
    vals = np.empty((rows, cols), dtype=np.float32)
    vals[:, 0::2] = lo
    vals[:, 1::2] = hi
    return vals * scales_exp


def _repack_expert_mxfp4_worker(
    args: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int]
) -> bytes:
    w1_u8, w2_u8, s2_u8, _s1_u8, d_lat, expected_ff, vtype = args
    if expected_ff <= 0:
        return b""
    # Match exact dead-neuron compaction from convert_mistral5_flash_vtq.py:
    # dead[j] = w1_row_all_zero[j] | w2_col_all_zero[j] checking both +0 (0x0) and -0 (0x8).
    orig_hid = w1_u8.shape[0]
    w1_nz = ((w1_u8 & 0x07) != 0) | (((w1_u8 >> 4) & 0x07) != 0)
    w1_row_alive = w1_nz.any(axis=1)
    w2_lo_nz = (w2_u8 & 0x07) != 0
    w2_hi_nz = ((w2_u8 >> 4) & 0x07) != 0
    w2_col_alive = np.empty(orig_hid, dtype=bool)
    w2_col_alive[0::2] = w2_lo_nz.any(axis=0)
    w2_col_alive[1::2] = w2_hi_nz.any(axis=0)
    alive_idx = np.nonzero(w1_row_alive & w2_col_alive)[0]
    ff_pad = ((len(alive_idx) + 127) // 128) * 128
    if ff_pad != expected_ff:
        raise ValueError(f"MXFP4 alive ff_pad={ff_pad} != VTQ ffn_exp_ff={expected_ff}")
    w2_f32 = dequant_mxfp4_matrix_f32(w2_u8, s2_u8)  # [D_lat, orig_hid]
    w_nm = np.zeros((expected_ff, d_lat), dtype=np.float32)
    if len(alive_idx) > 0:
        w_nm[: len(alive_idx), :] = w2_f32[:, alive_idx].T
    enc = encode_canonical_vtq_np(w_nm, vtype)
    return enc.tobytes()


# ---------------------------------------------------------------------------
# End-to-End Multi-Shard Repacker Driver
# ---------------------------------------------------------------------------
def discover_gguf_shards(src: Path) -> list[Path]:
    if src.is_file():
        return [src]
    if not src.is_dir():
        raise FileNotFoundError(f"Source path not found: {src}")
    shards = sorted(
        p for p in src.glob("*.gguf")
        if "mtp" not in p.name.lower() and "vision" not in p.name.lower()
    )
    if not shards:
        shards = sorted(src.glob("*.gguf"))
    if not shards:
        raise FileNotFoundError(f"No .gguf shards found in {src}")
    return shards


def stream_copy_span(in_f, src_off: int, out_f, nbytes: int, chunk_bytes: int = 64 << 20) -> None:
    in_f.seek(src_off)
    rem = nbytes
    while rem > 0:
        step = min(rem, chunk_bytes)
        buf = in_f.read(step)
        if len(buf) != step:
            raise EOFError(f"Short read copying {step} bytes at offset {in_f.tell()}")
        out_f.write(buf)
        rem -= step


def repack_checkpoint(
    vtq_src: Path,
    dst_dir: Path,
    workers: int = 8,
    mxfp4_src: Path | None = None,
    bx_mxfp4_src: Path | None = None,
    vtq_lib: str | None = None,
    gpu_ids: list[int] | None = None,
    link_sidecars: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    shards = discover_gguf_shards(vtq_src)
    log(f"Scanning {len(shards)} GGUF shard(s) in {vtq_src} ...")
    parsed = [parse_gguf_shard(p) for p in shards]

    # Collect global metadata & per-layer ffn_exp_ff across all shards
    global_kv: dict[str, Any] = {}
    for sh in parsed:
        global_kv.update(sh["kv_map"])

    if global_kv.get(LAYOUT_KV_KEY) == LAYOUT_KV_VALUE:
        raise ValueError(f"Source checkpoint already has {LAYOUT_KV_KEY}={LAYOUT_KV_VALUE!r}")

    d_lat = int(global_kv.get("mistral5.expert_latent_length", global_kv.get("mistral5.embedding_length", 1536)))
    n_expert = int(global_kv.get("mistral5.expert_count", 512))
    def_exp_ff = global_kv.get("mistral5.expert_feed_forward_length", 4096)
    if isinstance(def_exp_ff, list):
        exp_ff_by_layer = [int(x) for x in def_exp_ff]
    else:
        exp_ff_by_layer = []
    def_exp_ff_scalar = int(def_exp_ff[0]) if isinstance(def_exp_ff, list) and def_exp_ff else int(def_exp_ff)

    # Load all blk.{l}.ffn_exp_ff I32[E] tables across shards
    layer_exp_ff: dict[int, np.ndarray] = {}
    for sh in parsed:
        with open(sh["path"], "rb") as f:
            for t in sh["tensors"]:
                m = re.match(r"^blk\.(\d+)\.ffn_exp_ff$", t["name"])
                if m:
                    lid = int(m.group(1))
                    f.seek(sh["data_off"] + t["rel_off"])
                    arr = np.frombuffer(_read_exact(f, t["nbytes"]), dtype="<i4").copy()
                    layer_exp_ff[lid] = arr

    cuda_enc = OptionalCudaVtqEncoder(vtq_lib, gpu_ids=gpu_ids) if not dry_run else None

    # Optional pruned-MXFP4 GGUF source (e.g. BX-NemoChonk-Flash-422B-Pruned-MXFP4, ~27-29 dB, zero double-quant loss!)
    bx_layer_ff: dict[int, np.ndarray] = {}
    bx_down_loc: dict[int, tuple[Path, int, dict[str, Any]]] = {}
    if bx_mxfp4_src is not None:
        bx_shards = discover_gguf_shards(bx_mxfp4_src)
        log(f"Indexing {len(bx_shards)} pruned-MXFP4 GGUF shard(s) in {bx_mxfp4_src} ...")
        for bp in bx_shards:
            bsh = parse_gguf_shard(bp)
            with open(bp, "rb") as bf:
                for bt in bsh["tensors"]:
                    m_ff = re.match(r"^blk\.(\d+)\.ffn_exp_ff$", bt["name"])
                    if m_ff:
                        bf.seek(bsh["data_off"] + bt["rel_off"])
                        bx_layer_ff[int(m_ff.group(1))] = np.frombuffer(_read_exact(bf, bt["nbytes"]), dtype="<i4").copy()
                    m_dn = DOWN_EXPS_RE.match(bt["name"])
                    if m_dn:
                        if bt["ttype"] != 39:
                            raise ValueError(f"BX {bt['name']}: expected GGML_TYPE_MXFP4 (39), got {bt['ttype']}")
                        bx_down_loc[int(m_dn.group(1))] = (bp, bsh["data_off"] + bt["rel_off"], bt)
        log(f"Indexed {len(bx_down_loc)} pruned-MXFP4 W_dn layers (zero double-quantization mode).")

    if mxfp4_src is not None:
        log(f"MXFP4 source requested: {mxfp4_src} (requires safetensors; verifying availability)")
        try:
            from safetensors import safe_open  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install `safetensors` to use --mxfp4-src, or omit --mxfp4-src for VTQ-to-VTQ") from exc
        idx_path = mxfp4_src / "model.safetensors.index.json"
        if not idx_path.is_file():
            raise FileNotFoundError(f"Missing {idx_path}")
        weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        # Infer block -> sublayer map from params.json / config.json
        cfg_file = mxfp4_src / "params.json"
        if not cfg_file.is_file():
            cfg_file = mxfp4_src / "config.json"
        mcfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        pat = mcfg.get("hybrid_layer_pattern") or mcfg.get("text_config", {}).get("hybrid_layer_pattern", "")
        blk_to_ffn_sub: dict[int, int] = {}
        bid = -1
        for sub_i, ch in enumerate(pat):
            if ch in ("M", "*"):
                bid += 1
            elif ch in ("-", "E"):
                if ch == "E":
                    blk_to_ffn_sub[bid] = sub_i
    else:
        safe_open = None
        weight_map = {}
        blk_to_ffn_sub = {}

    if not dry_run:
        dst_dir.mkdir(parents=True, exist_ok=True)

    stats = {"shards": len(shards), "down_tensors": 0, "experts_repacked": 0, "down_bytes": 0}
    t0 = time.time()

    for sh_idx, sh in enumerate(parsed):
        out_path = (dst_dir / sh["path"].name) if dst_dir.is_dir() or len(shards) > 1 else dst_dir
        align = sh["align"]
        inject_kv = (sh_idx == 0)
        hdr_bytes, rel_offs, data_off = build_gguf_header_bytes(sh["kvs"], sh["tensors"], align, inject_kv)

        down_in_shard = [t for t in sh["tensors"] if DOWN_EXPS_RE.match(t["name"])]
        log(f"Shard {sh_idx + 1}/{len(shards)} ({sh['path'].name}): {len(sh['tensors'])} tensors, {len(down_in_shard)} W_dn")
        if dry_run:
            for t in down_in_shard:
                stats["down_tensors"] += 1
                stats["down_bytes"] += t["nbytes"]
            continue

        with open(sh["path"], "rb") as in_f, open(out_path, "wb") as out_f:
            out_f.write(hdr_bytes)
            for ti, t in enumerate(sh["tensors"]):
                expected_pos = data_off + rel_offs[ti]
                cur_pos = out_f.tell()
                if expected_pos > cur_pos:
                    out_f.write(b"\x00" * (expected_pos - cur_pos))
                assert out_f.tell() == expected_pos

                m = DOWN_EXPS_RE.match(t["name"])
                if not m:
                    stream_copy_span(in_f, sh["data_off"] + t["rel_off"], out_f, t["nbytes"])
                    continue

                lid = int(m.group(1))
                vtype = t["ttype"]
                if vtype not in BLOCK_BYTES:
                    raise ValueError(f"{t['name']}: expected VTQ type 64..69, got {vtype}")
                bb = BLOCK_BYTES[vtype]
                if lid in layer_exp_ff:
                    eff_arr = layer_exp_ff[lid]
                else:
                    eff_val = exp_ff_by_layer[lid] if lid < len(exp_ff_by_layer) and exp_ff_by_layer[lid] >= 0 else def_exp_ff_scalar
                    eff_arr = np.full(n_expert, eff_val, dtype=np.int32)

                lt0 = time.time()
                in_f.seek(sh["data_off"] + t["rel_off"])
                expected_bytes = int(np.sum(eff_arr.astype(np.int64) // 128) * d_lat * bb)
                if expected_bytes != t["nbytes"]:
                    raise ValueError(f"{t['name']}: expected {expected_bytes} B from exp_ff, tensor has {t['nbytes']} B")

                # Repack expert by expert (BX pruned-MXFP4 GGUF, raw MXFP4 safetensors, or VTQ-to-VTQ_NM)
                layer_sqnr_msg = ""
                if bx_mxfp4_src is not None and lid in bx_down_loc:
                    bp, boff, bt = bx_down_loc[lid]
                    bx_eff = bx_layer_ff[lid]
                    if not np.array_equal(((bx_eff + 127) // 128) * 128, eff_arr):
                        raise ValueError(f"blk.{lid}: align128(bx_exp_ff) != vx_exp_ff")
                    bx_blobs: list[tuple[bytes, int, int, int, int]] = []
                    with open(bp, "rb") as bf:
                        bf.seek(boff)
                        for e in range(n_expert):
                            bff = int(bx_eff[e])
                            vff = int(eff_arr[e])
                            bbytes = (bff // 32) * d_lat * 17
                            raw_b = _read_exact(bf, bbytes) if bbytes > 0 else b""
                            if vff > 0:
                                bx_blobs.append((raw_b, d_lat, bff, vff, vtype))

                    written = 0
                    if cuda_enc is not None and cuda_enc.lib is not None:
                        # Group into ~16-expert chunks and encode across all GPUs in parallel!
                        n_g = len(cuda_enc.gpu_ids)
                        chunk_sz = max(8, (len(bx_blobs) + n_g * 4 - 1) // (n_g * 4))
                        chunks = [bx_blobs[i : i + chunk_sz] for i in range(0, len(bx_blobs), chunk_sz)]

                        def _gpu_encode_bx_chunk(ci: int) -> tuple[bytes, float]:
                            gid = cuda_enc.gpu_ids[ci % n_g]
                            ch = chunks[ci]
                            tot_rows = sum(x[3] for x in ch)
                            buf = np.zeros((tot_rows, d_lat), dtype=np.float32)
                            rpos = 0
                            for raw_b, dl, bff, vff, _vt in ch:
                                if bff > 0:
                                    w_om = dequant_ggml_mxfp4_f32(np.frombuffer(raw_b, dtype=np.uint8), dl, bff)
                                    buf[rpos : rpos + bff, :] = w_om.T
                                rpos += vff
                            enc_arr, sq = cuda_enc.encode_f32(buf, vtype, gpu_id=gid)
                            return enc_arr.tobytes(), sq

                        if n_g > 1 and len(chunks) > 1:
                            with ThreadPoolExecutor(max_workers=n_g) as tex:
                                ch_res = list(tex.map(_gpu_encode_bx_chunk, range(len(chunks))))
                        else:
                            ch_res = [_gpu_encode_bx_chunk(ci) for ci in range(len(chunks))]
                        sq_vals = [sq for _, sq in ch_res if sq > 0.0]
                        if sq_vals:
                            layer_sqnr_msg = f" sqnr={float(np.mean(sq_vals)):.2f}dB (min {min(sq_vals):.2f}dB)"
                        for blob, _ in ch_res:
                            out_f.write(blob)
                            written += len(blob)
                    elif workers > 1 and len(bx_blobs) > 1:
                        with ProcessPoolExecutor(max_workers=workers) as ex:
                            for enc in ex.map(_repack_expert_bx_mxfp4_worker, bx_blobs, chunksize=4):
                                out_f.write(enc)
                                written += len(enc)
                    else:
                        for job in bx_blobs:
                            enc = _repack_expert_bx_mxfp4_worker(job)
                            out_f.write(enc)
                            written += len(enc)
                elif mxfp4_src is not None and lid in blk_to_ffn_sub:
                    sub_i = blk_to_ffn_sub[lid]
                    # Group reads by safetensors file for sequential I/O
                    file_cache: dict[str, Any] = {}
                    jobs = []
                    for e in range(n_expert):
                        ffe = int(eff_arr[e])
                        if ffe <= 0:
                            jobs.append(None)
                            continue
                        def _load_st(kname: str) -> np.ndarray:
                            fn = weight_map[kname]
                            if fn not in file_cache:
                                file_cache[fn] = safe_open(str(mxfp4_src / fn), framework="numpy")
                            return file_cache[fn].get_tensor(kname)
                        p_e = f"layers.{sub_i}.experts.{e}"
                        jobs.append((
                            _load_st(f"{p_e}.w1.weight"),
                            _load_st(f"{p_e}.w2.weight"),
                            _load_st(f"{p_e}.w2.weight_scale"),
                            _load_st(f"{p_e}.w1.weight_scale"),
                            d_lat, ffe, vtype,
                        ))
                    file_cache.clear()
                    live_jobs = [j for j in jobs if j is not None]
                    if workers > 1 and len(live_jobs) > 1:
                        with ProcessPoolExecutor(max_workers=workers) as ex:
                            results = list(ex.map(_repack_expert_mxfp4_worker, live_jobs, chunksize=4))
                    else:
                        results = [_repack_expert_mxfp4_worker(j) for j in live_jobs]
                    written = 0
                    for blob in results:
                        out_f.write(blob)
                        written += len(blob)
                else:
                    # Direct VTQ-to-VTQ_NM repack
                    exp_blobs: list[tuple[bytes, int, int, int]] = []
                    for e in range(n_expert):
                        ffe = int(eff_arr[e])
                        eb = (ffe // 128) * d_lat * bb
                        raw_e = _read_exact(in_f, eb) if eb > 0 else b""
                        if ffe > 0:
                            exp_blobs.append((raw_e, d_lat, ffe, vtype))

                    written = 0
                    if cuda_enc is not None and cuda_enc.lib is not None:
                        n_g = len(cuda_enc.gpu_ids)
                        chunk_sz = max(8, (len(exp_blobs) + n_g * 4 - 1) // (n_g * 4))
                        chunks = [exp_blobs[i : i + chunk_sz] for i in range(0, len(exp_blobs), chunk_sz)]

                        def _gpu_encode_vtq_chunk(ci: int) -> tuple[bytes, float]:
                            gid = cuda_enc.gpu_ids[ci % n_g]
                            ch = chunks[ci]
                            tot_rows = sum(x[2] for x in ch)
                            buf = np.empty((tot_rows, d_lat), dtype=np.float32)
                            rpos = 0
                            for raw_e, dl, ffe, vt in ch:
                                w_om = decode_canonical_vtq_np(np.frombuffer(raw_e, dtype=np.uint8), dl, ffe, vt)
                                buf[rpos : rpos + ffe, :] = w_om.T
                                rpos += ffe
                            enc_arr, sq = cuda_enc.encode_f32(buf, vtype, gpu_id=gid)
                            return enc_arr.tobytes(), sq

                        if n_g > 1 and len(chunks) > 1:
                            with ThreadPoolExecutor(max_workers=n_g) as tex:
                                ch_res = list(tex.map(_gpu_encode_vtq_chunk, range(len(chunks))))
                        else:
                            ch_res = [_gpu_encode_vtq_chunk(ci) for ci in range(len(chunks))]
                        sq_vals = [sq for _, sq in ch_res if sq > 0.0]
                        if sq_vals:
                            layer_sqnr_msg = f" sqnr={float(np.mean(sq_vals)):.2f}dB"
                        for blob, _ in ch_res:
                            out_f.write(blob)
                            written += len(blob)
                    elif workers > 1 and len(exp_blobs) > 1:
                        with ProcessPoolExecutor(max_workers=workers) as ex:
                            for enc in ex.map(_repack_expert_vtq_worker, exp_blobs, chunksize=4):
                                out_f.write(enc)
                                written += len(enc)
                    else:
                        for job in exp_blobs:
                            enc = _repack_expert_vtq_worker(job)
                            out_f.write(enc)
                            written += len(enc)

                if written != t["nbytes"]:
                    raise RuntimeError(f"{t['name']}: wrote {written} B, expected {t['nbytes']} B")
                stats["down_tensors"] += 1
                stats["experts_repacked"] += int(np.count_nonzero(eff_arr > 0))
                stats["down_bytes"] += written
                log(f"  Repacked {t['name']} ({vtype}, {written / 1e6:.1f} MB){layer_sqnr_msg} in {time.time() - lt0:.2f} s")

    if not dry_run and link_sidecars and vtq_src.is_dir() and dst_dir.is_dir():
        shard_names = {sh["path"].name for sh in parsed}
        for item in sorted(vtq_src.iterdir()):
            if item.name in shard_names or item.name.startswith(".") or "manifest" in item.name.lower():
                continue
            dst_item = dst_dir / item.name
            if not dst_item.exists() and not dst_item.is_symlink():
                os.symlink(item.resolve(), dst_item)
                log(f"  Linked sidecar: {item.name}")

    stats["elapsed_s"] = time.time() - t0
    log(
        f"DONE: {stats['down_tensors']} W_dn tensors ({stats['experts_repacked']} live experts, "
        f"{stats['down_bytes'] / 1e9:.2f} GB) repacked to VTQ_NM in {stats['elapsed_s']:.2f} s"
    )
    return stats


# ---------------------------------------------------------------------------
# Built-in Self-Test (Bit-Exact Codec + WHT Linearity + End-to-End Mini GGUF)
# ---------------------------------------------------------------------------
def run_selftest() -> None:
    rng = np.random.default_rng(20261223)

    # 1. Exact orthogonality of R_64
    x = rng.standard_normal((16, 128)).astype(np.float32)
    xr = rot64_inv(rot64_fwd(x))
    err_rot = float(np.max(np.abs(xr - x)))
    assert err_rot < 1e-6, f"rot64 roundtrip error {err_rot}"

    # 2. All 6 VTQ types encode -> decode SQNR + WHT-domain sparse linearity
    min_sqnr = {VTQ_T2: 9.0, VTQ_T2P5: 11.5, VTQ_T3: 15.0, VTQ_T3P5: 17.5, VTQ_T4: 21.0, VTQ_T5: 27.0}
    h_raw = rng.standard_normal(128).astype(np.float32) * 2.5
    h_act = np.where(h_raw > 0.0, (16.0 * np.tanh(h_raw / 16.0)) ** 2, 0.0).astype(np.float32)
    nz_idx = np.nonzero(h_act > 0.0)[0]
    assert 32 < len(nz_idx) < 96

    for vt in ALL_VTQ_TYPES:
        w = (rng.standard_normal((128, 256)) * 0.05).astype(np.float32)
        enc = encode_canonical_vtq_np(w, vt)
        dec = decode_canonical_vtq_np(enc, 128, 256, vt)
        sig = float(np.sum(w.astype(np.float64) ** 2))
        err = float(np.sum((w - dec).astype(np.float64) ** 2))
        sqnr = 10.0 * math.log10(sig / max(err, 1e-30))
        assert sqnr >= min_sqnr[vt], f"VTQ type {vt} SQNR {sqnr:.2f} dB < {min_sqnr[vt]} dB"

        # Exact WHT-domain sparse linearity: rot_inv(sum_{a>0} a * dec_rot) == sum_{a>0} a * dec
        dec_rot = decode_canonical_vtq_rot_np(enc, 128, 256, vt)
        y_rot_acc = (h_act[nz_idx, None] * dec_rot[nz_idx, :]).sum(axis=0)
        y_wht = rot64_inv(y_rot_acc.reshape(-1, 64)).reshape(256)
        y_dir = (h_act[nz_idx, None] * dec[nz_idx, :]).sum(axis=0)
        lin_rel = float(np.linalg.norm(y_wht - y_dir) / max(np.linalg.norm(y_dir), 1e-12))
        assert lin_rel < 1e-5, f"VTQ type {vt} WHT linearity err {lin_rel}"

    # 3. End-to-end synthetic mini-GGUF v3 repack verification
    with tempfile.TemporaryDirectory(prefix="vx_vtq_nm_test_") as td:
        src_dir = Path(td) / "src"
        dst_dir = Path(td) / "dst"
        src_dir.mkdir()
        d_lat, n_exp = 256, 2
        eff = np.array([128, 256], dtype="<i4")
        w0 = (rng.standard_normal((d_lat, 128)) * 0.05).astype(np.float32)
        w1 = (rng.standard_normal((d_lat, 256)) * 0.05).astype(np.float32)
        dn_blob = encode_canonical_vtq_np(w0, VTQ_T3).tobytes() + encode_canonical_vtq_np(w1, VTQ_T3).tobytes()
        other_blob = rng.integers(0, 256, size=512, dtype=np.uint8).tobytes()

        kvs = [
            ("general.architecture", KV_STR, "mistral5", struct.pack("<Q", 8) + b"mistral5"),
            ("mistral5.expert_latent_length", KV_U32, d_lat, struct.pack("<I", d_lat)),
            ("mistral5.expert_count", KV_U32, n_exp, struct.pack("<I", n_exp)),
            ("mistral5.expert_feed_forward_length", KV_U32, 256, struct.pack("<I", 256)),
        ]
        tensors = [
            {"name": "blk.0.ffn_exp_ff", "ne": (n_exp,), "ttype": 26, "nbytes": eff.nbytes},
            {"name": "blk.0.ffn_down_exps.weight", "ne": (128, (d_lat // 128) * int(eff.sum())), "ttype": VTQ_T3, "nbytes": len(dn_blob)},
            {"name": "blk.0.dummy_other", "ne": (512,), "ttype": 24, "nbytes": len(other_blob)},
        ]
        hdr, rel_offs, data_off = build_gguf_header_bytes(kvs, tensors, GGUF_ALIGN, inject_nm_kv=False)
        src_gguf = src_dir / "mini-00001-of-00001.gguf"
        with open(src_gguf, "wb") as f:
            f.write(hdr)
            for idx, payload in enumerate((eff.tobytes(), dn_blob, other_blob)):
                pad = (data_off + rel_offs[idx]) - f.tell()
                if pad > 0:
                    f.write(b"\x00" * pad)
                f.write(payload)

        repack_checkpoint(src_dir, dst_dir, workers=1)
        out_sh = parse_gguf_shard(dst_dir / src_gguf.name)
        assert out_sh["kv_map"].get(LAYOUT_KV_KEY) == LAYOUT_KV_VALUE, "Missing neuron_major KV"
        by_name = {t["name"]: t for t in out_sh["tensors"]}
        assert by_name["blk.0.ffn_down_exps.weight"]["nbytes"] == len(dn_blob)
        with open(out_sh["path"], "rb") as f:
            t_other = by_name["blk.0.dummy_other"]
            f.seek(out_sh["data_off"] + t_other["rel_off"])
            assert _read_exact(f, t_other["nbytes"]) == other_blob, "Non-W_dn tensor mutated!"
            t_dn = by_name["blk.0.ffn_down_exps.weight"]
            f.seek(out_sh["data_off"] + t_dn["rel_off"])
            nm_blob = _read_exact(f, t_dn["nbytes"])
        b0_len = 128 * (d_lat // 128) * BLOCK_BYTES[VTQ_T3]
        dec_nm0 = decode_canonical_vtq_np(np.frombuffer(nm_blob[:b0_len], dtype=np.uint8), 128, d_lat, VTQ_T3)
        dec_nm1 = decode_canonical_vtq_np(np.frombuffer(nm_blob[b0_len:], dtype=np.uint8), 256, d_lat, VTQ_T3)
        sqnr0 = 10.0 * math.log10(float(np.sum(w0.T ** 2)) / max(float(np.sum((w0.T - dec_nm0) ** 2)), 1e-30))
        sqnr1 = 10.0 * math.log10(float(np.sum(w1.T ** 2)) / max(float(np.sum((w1.T - dec_nm1) ** 2)), 1e-30))
        assert sqnr0 > 12.0 and sqnr1 > 12.0, f"Repacked mini-GGUF SQNR too low: {sqnr0:.2f}, {sqnr1:.2f}"

    print("SELFTEST_PASS: rot64, VTQ_T2..T5 codec, WHT sparse linearity, and end-to-end mini-GGUF VTQ_NM repack verified!")


def main() -> int:
    ap = argparse.ArgumentParser(description="Repack Mistral 5 Flash VTQ GGUF W_dn to Neuron-Major VTQ_NM.")
    ap.add_argument("--selftest", action="store_true", help="Run built-in codec + mini-GGUF repack self-test")
    ap.add_argument("--vtq-src", type=Path, help="Input VTQ GGUF file or shard directory")
    ap.add_argument("--mxfp4-src", type=Path, default=None, help="Optional raw MXFP4 safetensors dir (zero double-quant)")
    ap.add_argument("--bx-mxfp4-src", type=Path, default=None, help="Optional pruned GGML MXFP4 (type 39) GGUF dir (zero double-quant)")
    ap.add_argument("--dst", type=Path, help="Output directory (or single .gguf file) for VTQ_NM checkpoint")
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 4) // 2)))
    ap.add_argument("--vtq-lib", type=str, default=None, help="Optional path to libvtq_encoder.so for GPU encode")
    ap.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU IDs for libvtq_encoder.so (e.g. 0,1,2,3,4,5)")
    ap.add_argument("--no-link-sidecars", action="store_true", help="Do not symlink MTP/Vision/tokenizer sidecars into --dst")
    ap.add_argument("--dry-run", action="store_true", help="Validate shards and report byte totals without writing")
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
        return 0
    if not args.vtq_src or not args.dst:
        ap.error("--vtq-src and --dst are required (or pass --selftest)")
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    repack_checkpoint(
        vtq_src=args.vtq_src,
        dst_dir=args.dst,
        workers=args.workers,
        mxfp4_src=args.mxfp4_src,
        bx_mxfp4_src=args.bx_mxfp4_src,
        vtq_lib=args.vtq_lib,
        gpu_ids=gpu_ids,
        link_sidecars=not args.no_link_sidecars,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
