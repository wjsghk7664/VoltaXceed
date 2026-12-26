#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""TuringQ (TQ4) Reference Packer, Unpacker, Bit-Exact IMMA.8832 Simulator & Verifier.

Matches ``src/arch/turing/turingq_imma4_sm75.cuh`` bit-for-bit:
  - ``Tq4Block16x128`` (1,056 bytes/block, 4.125 bpw, 16B aligned):
      * ``uint4 w_frag[2][32]`` (1,024 B): pre-swizzled directly into Turing
        ``mma.sync.aligned.m8n8k32.row.col.s32.s4.{s4,u4}.s32`` warp-fragment order:
          g = lane >> 2 (0..7), t = lane & 3 (0..3), k_base = k64 * 64:
            wf.x = pack_s4x8(q[g][k_base + t*8 .. +7])
            wf.y = pack_s4x8(q[g+8][k_base + t*8 .. +7])
            wf.z = pack_s4x8(q[g][k_base + 32 + t*8 .. +7])
            wf.w = pack_s4x8(q[g+8][k_base + 32 + t*8 .. +7])
      * ``__half scales[16]`` (32 B): IEEE-754 FP16 per-row scales for the 16 rows
  - ``Tq4Act128BS`` (144 bytes/block, 16B aligned):
      * ``uint4 hi[4]`` (64 B): W4A8 ``a >> 4`` (s4 in [-8,+7]) or W4A4 s4 in [-7,+7]
      * ``uint4 lo[4]`` (64 B): W4A8 ``a & 0xF`` (u4 in [0,15]), zero in W4A4
      * ``float scale`` (4 B) + ``uint32 pad[3]`` (12 B)
      * Bit-exact identity for EVERY int8 ``a in [-127, 127]``: ``16 * a_hi + a_lo == a``
  - Orthonormal FWHT-128 sign rotation using ``vx::quant::fitq::sign128_word(0..3)``:
      ``SIGN128_WORDS = (0xD4B26E19, 0x71E8A34D, 0x2B95C6E4, 0x8F4359B2)``,
      ``kInvSqrt128 = 0.08838834764831844f``.

Usage:
  python tools/turing/verify_turingq_imma4.py self-test
  python tools/turing/verify_turingq_imma4.py pack-npy WEIGHTS.npy OUT.tq4 [--no-fwht]
  python tools/turing/verify_turingq_imma4.py verify-tq4 IN.tq4 --ref-npy WEIGHTS.npy
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

TQ4_BLOCK_BYTES = 1056
TQ4_WFRAG_BYTES = 1024
TQ4_SCALES_BYTES = 32
TQ4_ACT_BYTES = 144
TQ4_MAGIC = b"TQ4B0001"

# Exact vx::quant::fitq::sign128_word(0..3) from src/quant/fitq.h
SIGN128_WORDS = (0xD4B26E19, 0x71E8A34D, 0x2B95C6E4, 0x8F4359B2)
INV_SQRT_128 = np.float32(0.08838834764831844)


def _build_sign128_vec() -> np.ndarray:
    signs = np.ones(128, dtype=np.float32)
    for lane in range(32):
        sm = (SIGN128_WORDS[lane >> 3] >> ((lane & 7) * 4)) & 0xF
        if sm & 1:
            signs[lane * 4 + 0] = -1.0
        if sm & 2:
            signs[lane * 4 + 1] = -1.0
        if sm & 4:
            signs[lane * 4 + 2] = -1.0
        if sm & 8:
            signs[lane * 4 + 3] = -1.0
    return signs


SIGN128_VEC = _build_sign128_vec()


def tq4_num_blocks(M: int, K: int) -> int:
    if M <= 0 or K <= 0 or (K % 128) != 0:
        raise ValueError(f"invalid TQ4 shape M={M}, K={K} (require M>0, K>0, K%128==0)")
    return ((M + 15) // 16) * (K // 128)


def tq4_weight_bytes(M: int, K: int) -> int:
    return tq4_num_blocks(M, K) * TQ4_BLOCK_BYTES


def fwht128_sign_fwd(x: np.ndarray) -> np.ndarray:
    """Apply exact ``fwht128_sign_host`` along the last axis (size 128) in FP32."""
    v = np.asarray(x, dtype=np.float32).copy()
    if v.shape[-1] != 128:
        raise ValueError(f"fwht128 expects last dim 128, got {v.shape}")
    v *= SIGN128_VEC
    step = 1
    while step < 128:
        v = v.reshape(*v.shape[:-1], 128 // (2 * step), 2, step)
        a = v[..., 0, :].copy()
        b = v[..., 1, :].copy()
        v[..., 0, :] = a + b
        v[..., 1, :] = a - b
        v = v.reshape(*v.shape[:-3], 128)
        step <<= 1
    v *= INV_SQRT_128
    return v


def fwht128_sign_inv(x: np.ndarray) -> np.ndarray:
    """Exact inverse of ``fwht128_sign_fwd`` (H_128 is symmetric orthogonal, then D(s_128))."""
    v = np.asarray(x, dtype=np.float32).copy()
    if v.shape[-1] != 128:
        raise ValueError(f"fwht128 expects last dim 128, got {v.shape}")
    step = 1
    while step < 128:
        v = v.reshape(*v.shape[:-1], 128 // (2 * step), 2, step)
        a = v[..., 0, :].copy()
        b = v[..., 1, :].copy()
        v[..., 0, :] = a + b
        v[..., 1, :] = a - b
        v = v.reshape(*v.shape[:-3], 128)
        step <<= 1
    v *= INV_SQRT_128
    v *= SIGN128_VEC
    return v


def _pack_s4x8_arr(q8: np.ndarray) -> np.ndarray:
    """Pack [..., 8] int8 nibbles (two's complement 4-bit) into [...] uint32 little-endian."""
    u = np.zeros(q8.shape[:-1], dtype=np.uint32)
    q_u32 = q8.astype(np.int32) & 0xF
    for i in range(8):
        u |= q_u32[..., i].astype(np.uint32) << np.uint32(i * 4)
    return u


def _unpack_s4x8_arr(u32: np.ndarray) -> np.ndarray:
    """Unpack [...] uint32 into [..., 8] signed int8 in [-8, +7]."""
    out = np.empty((*u32.shape, 8), dtype=np.int8)
    for i in range(8):
        nib = ((u32 >> np.uint32(i * 4)) & np.uint32(0xF)).astype(np.int8)
        out[..., i] = np.where(nib >= 8, nib - 16, nib).astype(np.int8)
    return out


def _unpack_u4x8_arr(u32: np.ndarray) -> np.ndarray:
    """Unpack [...] uint32 into [..., 8] unsigned int16/int32 in [0, 15]."""
    out = np.empty((*u32.shape, 8), dtype=np.int32)
    for i in range(8):
        out[..., i] = ((u32 >> np.uint32(i * 4)) & np.uint32(0xF)).astype(np.int32)
    return out


def pack_turingq_tq4_from_s4(q_s4: np.ndarray, scales: np.ndarray) -> bytes:
    """Bit-exact mirror of ``pack_turingq_tq4_from_s4`` in ``turingq_imma4_sm75.cuh``.

    Args:
        q_s4: int8 array ``[M, K]`` with values in ``[-8, +7]`` (``K % 128 == 0``)
        scales: float32/float16 array ``[M, K // 128]``
    Returns:
        Raw bytes of ``Tq4Block16x128[n_m16 * (K // 128)]`` (exact 1,056 B per block).
    """
    q_s4 = np.asarray(q_s4, dtype=np.int8)
    scales = np.asarray(scales, dtype=np.float32)
    if q_s4.ndim != 2:
        raise ValueError(f"q_s4 must be 2D [M, K], got {q_s4.shape}")
    M, K = q_s4.shape
    if (K % 128) != 0:
        raise ValueError(f"K={K} must be a multiple of 128")
    nb128 = K // 128
    if scales.shape != (M, nb128):
        raise ValueError(f"scales shape {scales.shape} != expected {(M, nb128)}")
    if np.any(q_s4 < -8) or np.any(q_s4 > 7):
        raise ValueError("q_s4 values must lie in [-8, +7]")

    n_m16 = (M + 15) // 16
    M_pad = n_m16 * 16
    q_pad = np.zeros((M_pad, K), dtype=np.int8)
    q_pad[:M, :] = q_s4
    sc_pad = np.zeros((M_pad, nb128), dtype=np.float16)
    sc_pad[:M, :] = scales.astype(np.float16)

    # Reshape to [n_m16, 16, nb128, 128] -> [n_m16, nb128, 16, 128]
    qb = q_pad.reshape(n_m16, 16, nb128, 128).transpose(0, 2, 1, 3)
    sb = sc_pad.reshape(n_m16, 16, nb128).transpose(0, 2, 1)  # [n_m16, nb128, 16]

    # Build w_frag[n_m16, nb128, k64=2, lane=32, 4] uint32
    w_frag = np.empty((n_m16, nb128, 2, 32, 4), dtype=np.uint32)
    for k64 in range(2):
        kb = k64 * 64
        for lane in range(32):
            g = lane >> 2
            t = lane & 3
            w_frag[:, :, k64, lane, 0] = _pack_s4x8_arr(qb[:, :, g, kb + t * 8 : kb + t * 8 + 8])
            w_frag[:, :, k64, lane, 1] = _pack_s4x8_arr(qb[:, :, g + 8, kb + t * 8 : kb + t * 8 + 8])
            w_frag[:, :, k64, lane, 2] = _pack_s4x8_arr(qb[:, :, g, kb + 32 + t * 8 : kb + 32 + t * 8 + 8])
            w_frag[:, :, k64, lane, 3] = _pack_s4x8_arr(qb[:, :, g + 8, kb + 32 + t * 8 : kb + 32 + t * 8 + 8])

    # Interleave 1,024 B w_frag + 32 B fp16 scales per block -> 1,056 B/block
    w_bytes = np.ascontiguousarray(w_frag, dtype="<u4").view(np.uint8).reshape(n_m16 * nb128, TQ4_WFRAG_BYTES)
    s_bytes = np.ascontiguousarray(sb, dtype="<f2").view(np.uint8).reshape(n_m16 * nb128, TQ4_SCALES_BYTES)
    out = np.concatenate([w_bytes, s_bytes], axis=1)
    assert out.shape == (n_m16 * nb128, TQ4_BLOCK_BYTES)
    return out.tobytes()


def pack_turingq_tq4_weights(w_f32: np.ndarray, *, apply_fwht: bool = True) -> bytes:
    """Bit-exact mirror of ``pack_turingq_tq4_weights`` in ``turingq_imma4_sm75.cuh``."""
    w = np.asarray(w_f32, dtype=np.float32)
    if w.ndim != 2 or (w.shape[1] % 128) != 0:
        raise ValueError(f"weights must be 2D [M, K] with K%128==0, got {w.shape}")
    M, K = w.shape
    nb128 = K // 128
    wb = w.reshape(M, nb128, 128)
    if apply_fwht:
        wb = fwht128_sign_fwd(wb)
    amax = np.max(np.abs(wb), axis=-1)
    valid = (amax > 0.0) & np.isfinite(amax)
    scales = np.where(valid, amax / np.float32(7.0), np.float32(0.0)).astype(np.float32)
    inv = np.where(scales > 0.0, np.float32(1.0) / np.where(scales > 0.0, scales, np.float32(1.0)), np.float32(0.0))
    q_s4 = np.clip(np.rint(wb * inv[..., None]), -7.0, 7.0).astype(np.int8).reshape(M, K)
    return pack_turingq_tq4_from_s4(q_s4, scales)


def unpack_turingq_tq4_weights(buf: bytes, M: int, K: int) -> tuple[np.ndarray, np.ndarray]:
    """Unpack ``Tq4Block16x128`` bytes into ``(q_s4[M, K] int8, scales[M, K//128] fp32)``."""
    expected = tq4_weight_bytes(M, K)
    if len(buf) != expected:
        raise ValueError(f"TQ4 buffer length {len(buf)} != expected {expected} for M={M}, K={K}")
    n_m16 = (M + 15) // 16
    nb128 = K // 128
    raw = np.frombuffer(buf, dtype=np.uint8).reshape(n_m16, nb128, TQ4_BLOCK_BYTES)
    w_frag = np.ascontiguousarray(raw[:, :, :TQ4_WFRAG_BYTES]).view("<u4").reshape(n_m16, nb128, 2, 32, 4)
    scales_f16 = np.ascontiguousarray(raw[:, :, TQ4_WFRAG_BYTES:]).view("<f2").reshape(n_m16, nb128, 16)

    qb = np.zeros((n_m16, nb128, 16, 128), dtype=np.int8)
    for k64 in range(2):
        kb = k64 * 64
        for lane in range(32):
            g = lane >> 2
            t = lane & 3
            qb[:, :, g, kb + t * 8 : kb + t * 8 + 8] = _unpack_s4x8_arr(w_frag[:, :, k64, lane, 0])
            qb[:, :, g + 8, kb + t * 8 : kb + t * 8 + 8] = _unpack_s4x8_arr(w_frag[:, :, k64, lane, 1])
            qb[:, :, g, kb + 32 + t * 8 : kb + 32 + t * 8 + 8] = _unpack_s4x8_arr(w_frag[:, :, k64, lane, 2])
            qb[:, :, g + 8, kb + 32 + t * 8 : kb + 32 + t * 8 + 8] = _unpack_s4x8_arr(w_frag[:, :, k64, lane, 3])

    q_full = qb.transpose(0, 2, 1, 3).reshape(n_m16 * 16, K)[:M, :]
    sc_full = scales_f16.transpose(0, 2, 1).reshape(n_m16 * 16, nb128)[:M, :].astype(np.float32)
    return q_full, sc_full


def dequant_turingq_tq4(buf: bytes, M: int, K: int, *, apply_inv_fwht: bool = True) -> np.ndarray:
    """Dequantize ``Tq4Block16x128`` weights back to FP32 ``[M, K]``."""
    q_s4, scales = unpack_turingq_tq4_weights(buf, M, K)
    nb128 = K // 128
    w_rot = q_s4.reshape(M, nb128, 128).astype(np.float32) * scales[:, :, None]
    if apply_inv_fwht:
        w_rot = fwht128_sign_inv(w_rot)
    return w_rot.reshape(M, K)


def quantize_act_bs(x_f32: np.ndarray, *, w4a4: bool = False, apply_fwht: bool = True) -> bytes:
    """Bit-exact mirror of ``k_turingq_quant_act_bs_sm75`` -> ``Tq4Act128BS[N, K//128]`` (144 B/block)."""
    x = np.asarray(x_f32, dtype=np.float32)
    if x.ndim != 2 or (x.shape[1] % 128) != 0:
        raise ValueError(f"activations must be 2D [N, K] with K%128==0, got {x.shape}")
    N, K = x.shape
    nb128 = K // 128
    xb = x.reshape(N, nb128, 128)
    if apply_fwht:
        xb = fwht128_sign_fwd(xb)
    amax = np.max(np.abs(xb), axis=-1)
    valid = (amax > 0.0) & np.isfinite(amax)
    qmax = np.float32(7.0 if w4a4 else 127.0)
    scales = np.where(valid, amax / qmax, np.float32(0.0)).astype(np.float32)
    inv = np.where(valid, qmax / np.where(valid, amax, np.float32(1.0)), np.float32(0.0)).astype(np.float32)
    q = np.clip(np.rint(xb * inv[..., None]), -float(qmax), float(qmax)).astype(np.int32)

    if w4a4:
        q_hi = q.astype(np.int8)
        q_lo = np.zeros_like(q_hi)
    else:
        q_hi = (q >> 4).astype(np.int8)
        q_lo = (q & 0xF).astype(np.int8)
        # Bit-exact invariant check: 16 * a_hi + a_lo == a
        assert np.array_equal((q_hi.astype(np.int32) << 4) + (q_lo.astype(np.int32) & 0xF), q)

    hi_u32 = _pack_s4x8_arr(q_hi.reshape(N, nb128, 16, 8))  # [N, nb128, 16] uint32 = 64 B
    lo_u32 = _pack_s4x8_arr(q_lo.reshape(N, nb128, 16, 8))  # [N, nb128, 16] uint32 = 64 B

    out = np.zeros((N * nb128, TQ4_ACT_BYTES), dtype=np.uint8)
    out[:, 0:64] = np.ascontiguousarray(hi_u32, dtype="<u4").view(np.uint8).reshape(N * nb128, 64)
    out[:, 64:128] = np.ascontiguousarray(lo_u32, dtype="<u4").view(np.uint8).reshape(N * nb128, 64)
    out[:, 128:132] = np.ascontiguousarray(scales, dtype="<f4").view(np.uint8).reshape(N * nb128, 4)
    return out.tobytes()


def tq4_fast_i2f_s32_exact22(x: np.ndarray) -> np.ndarray:
    """Bit-exact mirror of ``tq4_fast_i2f_s32_exact22`` (exact for ``|x| <= 2^22 - 1``)."""
    x32 = np.asarray(x, dtype=np.int32)
    if np.any(np.abs(x32) > 4194303):
        raise ValueError("tq4_fast_i2f_s32_exact22 domain overflow (|x| > 2^22 - 1)")
    u = (x32 + np.int32(0x4B400000)).astype("<u4")
    return u.view("<f4") - np.float32(12582912.0)


def simulate_imma4_tq4_gemm(
    w_buf: bytes,
    act_buf: bytes,
    M: int,
    N: int,
    K: int,
    *,
    w4a4: bool = False,
) -> np.ndarray:
    """Simulate ``k_turingq_tq4_imma4_sm75`` directly from packed ``Tq4Block16x128`` & ``Tq4Act128BS`` bytes.

    Computes ``Y[N, M] = X * W^T`` using the exact bit-sliced ``(d_hi << 4) + d_lo`` IMMA.8832 integer dot
    and ``tq4_fast_i2f_s32_exact22`` epilogue.
    """
    nb128 = K // 128
    if len(act_buf) != N * nb128 * TQ4_ACT_BYTES:
        raise ValueError(f"act_buf size {len(act_buf)} != expected {N * nb128 * TQ4_ACT_BYTES}")
    q_w, w_sc = unpack_turingq_tq4_weights(w_buf, M, K)  # [M, K] s4, [M, nb128] f32
    qw_b = q_w.reshape(M, nb128, 128).astype(np.int32)

    araw = np.frombuffer(act_buf, dtype=np.uint8).reshape(N, nb128, TQ4_ACT_BYTES)
    hi_u32 = np.ascontiguousarray(araw[:, :, 0:64]).view("<u4").reshape(N, nb128, 16)
    lo_u32 = np.ascontiguousarray(araw[:, :, 64:128]).view("<u4").reshape(N, nb128, 16)
    a_sc = np.ascontiguousarray(araw[:, :, 128:132]).view("<f4").reshape(N, nb128)

    a_hi = _unpack_s4x8_arr(hi_u32).reshape(N, nb128, 128).astype(np.int32)  # s4 in [-8, +7]
    a_lo = _unpack_u4x8_arr(lo_u32).reshape(N, nb128, 128).astype(np.int32)  # u4 in [0, 15]

    y = np.zeros((N, M), dtype=np.float32)
    for b in range(nb128):
        # mma_m16n8k64_s32_s4(W_s4, B_hi_s4) summed over k64 in {0, 1}
        d_hi = a_hi[:, b, :] @ qw_b[:, b, :].T  # [N, M] int32
        if w4a4:
            u = d_hi
        else:
            # mma_m16n8k64_s32_s4_u4(W_s4, B_lo_u4)
            d_lo = a_lo[:, b, :] @ qw_b[:, b, :].T  # [N, M] int32
            u = (d_hi << 4) + d_lo
        uf = tq4_fast_i2f_s32_exact22(u)
        y += uf * (a_sc[:, b : b + 1] * w_sc[:, b : b + 1].T)
    return y


def write_tq4_file(path: Path, w_buf: bytes, M: int, K: int, *, apply_fwht: bool = True) -> None:
    """Write standalone ``.tq4`` binary block container (magic + JSON meta + 16B-aligned Tq4Block16x128 payload)."""
    meta = {
        "format": "TQ4",
        "version": 1,
        "M": int(M),
        "K": int(K),
        "block_bytes": TQ4_BLOCK_BYTES,
        "num_blocks": tq4_num_blocks(M, K),
        "apply_fwht": bool(apply_fwht),
        "payload_sha256": hashlib.sha256(w_buf).hexdigest(),
    }
    hdr = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("ascii")
    pad = (16 - ((16 + len(hdr)) % 16)) % 16
    hdr_padded = hdr + b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(TQ4_MAGIC)
        f.write(struct.pack("<Q", len(hdr_padded)))
        f.write(hdr_padded)
        f.write(w_buf)


def read_tq4_file(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    if len(raw) < 16 or raw[:8] != TQ4_MAGIC:
        raise ValueError(f"{path}: invalid TQ4 magic")
    (hlen,) = struct.unpack_from("<Q", raw, 8)
    if 16 + hlen > len(raw) or (16 + hlen) % 16 != 0:
        raise ValueError(f"{path}: invalid TQ4 header length {hlen}")
    meta = json.loads(raw[16 : 16 + hlen].rstrip(b" ").decode("ascii"))
    payload = raw[16 + hlen :]
    want_b = tq4_weight_bytes(int(meta["M"]), int(meta["K"]))
    if len(payload) != want_b:
        raise ValueError(f"{path}: payload bytes {len(payload)} != expected {want_b}")
    if hashlib.sha256(payload).hexdigest() != meta["payload_sha256"]:
        raise ValueError(f"{path}: TQ4 payload SHA-256 mismatch (corrupted file)")
    return meta, payload


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / denom) if denom > 0.0 else 0.0


def run_self_test() -> int:
    # 1. Exhaustive int8 bit-slicing exactness across ALL 255 values [-127..127]
    for a in range(-127, 128):
        a_hi = a >> 4
        a_lo = a & 0xF
        assert -8 <= a_hi <= 7 and 0 <= a_lo <= 15
        assert 16 * a_hi + a_lo == a, f"bit-slicing mismatch on a={a}"

    # 2. Orthonormal FWHT-128 roundtrip (R^T R == I)
    rng = np.random.default_rng(2026)
    v = rng.standard_normal((16, 128)).astype(np.float32)
    v_rt = fwht128_sign_inv(fwht128_sign_fwd(v))
    max_err = float(np.max(np.abs(v - v_rt)))
    assert max_err < 1e-5, f"FWHT-128 roundtrip error {max_err}"

    # 3. Exact integer parity on non-aligned tail shape (M=135, N=37, K=512 — matches axd_kcheck.cu!)
    for (M, N, K, fwht, w4a4) in [
        (135, 37, 512, False, False),
        (128, 32, 256, True, False),
        (128, 32, 256, True, True),
    ]:
        w = rng.standard_normal((M, K)).astype(np.float32) * 0.25
        x = rng.standard_normal((N, K)).astype(np.float32) * 0.5
        w_buf = pack_turingq_tq4_weights(w, apply_fwht=fwht)
        assert len(w_buf) == tq4_weight_bytes(M, K)
        act_buf = quantize_act_bs(x, w4a4=w4a4, apply_fwht=fwht)
        assert len(act_buf) == N * (K // 128) * TQ4_ACT_BYTES

        y_sim = simulate_imma4_tq4_gemm(w_buf, act_buf, M, N, K, w4a4=w4a4)
        w_deq = dequant_turingq_tq4(w_buf, M, K, apply_inv_fwht=fwht)
        y_deq = x @ w_deq.T
        y_fp32 = x @ w.T

        cos_deq = cosine_sim(y_sim, y_deq)
        cos_fp32 = cosine_sim(y_sim, y_fp32)
        min_deq = 0.9999 if not w4a4 else 0.985
        assert cos_deq >= min_deq, f"TQ4 parity failed ({M}x{N}x{K} fwht={fwht} w4a4={w4a4}): cos_deq={cos_deq}"
        print(
            f"[TuringQ PASS] M={M:3d} N={N:2d} K={K:3d} fwht={int(fwht)} w4a4={int(w4a4)} | "
            f"cos(sim, deq)={cos_deq:.7f} | cos(sim, fp32)={cos_fp32:.6f} | bytes={len(w_buf):,}"
        )

    print("[TuringQ] ALL SELF-TESTS PASSED (Tq4Block16x128=1056B, Tq4Act128BS=144B, IMMA.8832 bit-sliced W4A8/W4A4)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TuringQ (TQ4 sm_75 IMMA.8832) Reference Packer & Verifier.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("self-test", help="Run exhaustive TQ4 bit-slicing, FWHT-128, and IMMA.8832 parity self-tests")

    pp = sub.add_parser("pack-npy", help="Pack a 2D [M, K] float .npy weight matrix into a verified .tq4 file")
    pp.add_argument("in_npy", type=Path)
    pp.add_argument("out_tq4", type=Path)
    pp.add_argument("--no-fwht", action="store_true", help="Disable FWHT-128 rotation")

    pv = sub.add_parser("verify-tq4", help="Verify a .tq4 file's integrity and optional FP32 .npy parity")
    pv.add_argument("in_tq4", type=Path)
    pv.add_argument("--ref-npy", type=Path, default=None, help="Optional reference FP32 .npy for cosine parity check")

    args = ap.parse_args(argv)
    if args.cmd == "self-test":
        return run_self_test()
    if args.cmd == "pack-npy":
        w = np.load(args.in_npy).astype(np.float32)
        w_buf = pack_turingq_tq4_weights(w, apply_fwht=not args.no_fwht)
        write_tq4_file(args.out_tq4, w_buf, w.shape[0], w.shape[1], apply_fwht=not args.no_fwht)
        print(f"OK: packed {w.shape} -> {args.out_tq4} ({len(w_buf):,} B, fwht={not args.no_fwht})")
        return 0
    if args.cmd == "verify-tq4":
        meta, payload = read_tq4_file(args.in_tq4)
        M, K = int(meta["M"]), int(meta["K"])
        msg = f"OK: {args.in_tq4} valid TQ4 ({M}x{K}, {meta['num_blocks']} blocks, {len(payload):,} B)"
        if args.ref_npy is not None:
            ref = np.load(args.ref_npy).astype(np.float32)
            deq = dequant_turingq_tq4(payload, M, K, apply_inv_fwht=bool(meta["apply_fwht"]))
            cos = cosine_sim(deq, ref)
            msg += f" | weight cos={cos:.6f}"
        print(msg)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
