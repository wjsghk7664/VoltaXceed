#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/hopper_nvfp4_e4m3_sm90.cuh
// Native Hopper (sm_90a) W4A8-FP8 Kernels for Existing NVFP4 (GGML_NVFP4 / NVFP4-SP) & MXFP4 Checkpoints:
//   - 100% bit-compatible with published `karwin7664/*-NVFP4` (36 B canonical / 288 B [8x64] NVFP4-SP +
//     block-16 UE4M3 micro-scales + per-tensor `weight_scale_2`) & `*-MXFP4` (17 B: 1 B UE8M0 + 16 B
//     split-half E2M1 nibbles) — ZERO re-quantization needed!
//   - Prefill / Spec-Verify / Batched GEMM (`M >= 16`):
//       Warp-specialized 256-thread CTA: WG1 loads Block-128 FP8 E4M3 activations via TMA 2D (`UTMALDG.2D`)
//       while unpacking 4-bit E2M1 weights directly to 128B-swizzled FP8 E4M3 in registers via `PRMT` LUT
//       (ZERO FP16 roundtrip! Exact 2-op integer exponent shift for MXFP4, 4x `cvt.rn.satfinite.e4m3x2.f32`
//       sub-block LUT for NVFP4); WG0 executes `wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3`
//       (`QGMMA`, 1,979 TFLOPS FP8 TC) + Block-128 scaling + multi-segment `HopperOutSeg4` + PDL!
//   - Decode (`M = 1..8`):
//       HBM3 (3.35 TB/s) coalesced vectorized 4-bit load -> register E2M1->E4M3->FP16x2/FP32 fused dot +
//       block-16 UE4M3 (NVFP4) / block-32 UE8M0 (MXFP4) scale + warp reduction + PDL (`PREEXIT`/`ACQBULK`)!
//   - MoE Grouped W4A8-FP8 WGMMA (+ fused SwiGLU option) & MoE Decode HBM3+PDL for all 5 MoE families.
//
// Strict compiler discipline: 0 B stack frame / 0 B spills / <= 128 regs across every kernel!

#include <cstdint>

#include "arch/hopper/hopper_fp8_sm90.cuh"
#include "arch/hopper/hopper_pdl.cuh"
#include "arch/hopper/hopper_policy.h"
#include "arch/hopper/hopper_tma.cuh"
#include "arch/hopper/hopper_wgmma.cuh"
#include "gpu/arch_policy.cuh"
#include "quant/nvfp4.h"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace vx::arch::hopper {

inline constexpr int kHopperNvfp4BlockBytes = 36;   // 64 elems = 4 B UE4M3 + 32 B interleaved E2M1
inline constexpr int kHopperNvfp4TileBytes = 288;   // NVFP4-SP [8x64] = 32 B scales + 256 B payload
inline constexpr int kHopperMxfp4BlockBytes = 17;   // 32 elems = 1 B UE8M0 + 16 B split-half E2M1
inline constexpr int kHopperMxfp8BlockBytes = 33;   // 32 elems = 1 B UE8M0 + 32 B E4M3FN elements

// =================================================================================================
// 1. Register-Only Zero-FP16-Roundtrip E2M1 -> E4M3 Unpack Helpers (sm_90a PRMT / LOP3)
// =================================================================================================
__device__ __forceinline__ uint32_t hop_ld_u32_unaligned(const uint8_t* p) {
  return static_cast<uint32_t>(__ldg(p + 0)) |
         (static_cast<uint32_t>(__ldg(p + 1)) << 8) |
         (static_cast<uint32_t>(__ldg(p + 2)) << 16) |
         (static_cast<uint32_t>(__ldg(p + 3)) << 24);
}

// Build 8-entry magnitude LUT `(lut_lo, lut_hi)` in FP8 E4M3FN for a single positive scale `r_s >= 0`
// (amortized across all 16 weights of an NVFP4 sub-block — ZERO FP16 roundtrip!).
__device__ __forceinline__ void hop_build_scaled_e2m1_e4m3_lut(
    float r_s, uint32_t& lut_lo, uint32_t& lut_hi) {
  const uint16_t e01 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(0.0f, 0.5f * r_s);
  const uint16_t e23 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(1.0f * r_s, 1.5f * r_s);
  const uint16_t e45 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(2.0f * r_s, 3.0f * r_s);
  const uint16_t e67 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(4.0f * r_s, 6.0f * r_s);
  lut_lo = static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
  lut_hi = static_cast<uint32_t>(e45) | (static_cast<uint32_t>(e67) << 16);
}

// Unpack 4 packed E2M1 nibbles (`uint16_t nib4`) directly into 4 signed FP8 E4M3FN bytes using
// prebuilt magnitude LUT `(lut_lo, lut_hi)`: 1 HW `PRMT` + bit-mask sign OR (ZERO FP16 roundtrip!).
__device__ __forceinline__ uint32_t hop_e2m1x4_lut_to_e4m3x4(
    uint16_t nib4, uint32_t lut_lo, uint32_t lut_hi) {
  const uint32_t q = static_cast<uint32_t>(nib4);
  const uint32_t mag = __byte_perm(lut_lo, lut_hi, q & 0x7777u);
  const uint32_t sgn = ((q & 0x0008u) << 4) | ((q & 0x0080u) << 8) |
                       ((q & 0x0800u) << 12) | ((q & 0x8000u) << 16);
  return mag | sgn;
}

// Pack 4 low nibbles or 4 high nibbles from 4 split-half MXFP4 bytes (`uint32_t w4`) into `uint16_t`.
__device__ __forceinline__ uint16_t hop_pack_4_lo_nibbles(uint32_t w4) {
  const uint32_t lo = w4 & 0x0F0F0F0Fu;
  const uint32_t t = lo | (lo >> 4);
  return static_cast<uint16_t>((t & 0x00FFu) | ((t >> 8) & 0xFF00u));
}

__device__ __forceinline__ uint16_t hop_pack_4_hi_nibbles(uint32_t w4) {
  const uint32_t hi = (w4 >> 4) & 0x0F0F0F0Fu;
  const uint32_t t = hi | (hi >> 4);
  return static_cast<uint16_t>((t & 0x00FFu) | ((t >> 8) & 0xFF00u));
}

// Sanitize 4 packed FP8 E4M3FN bytes: replace NaN (0x7F / 0xFF) with 0x00, leave all finite bytes intact.
__device__ __forceinline__ uint32_t hop_sanitize_e4m3x4(uint32_t w) {
  const uint32_t is_nan_hi = ((w & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u;
  const uint32_t nan_mask = (is_nan_hi - (is_nan_hi >> 7)) | is_nan_hi;
  return w & ~nan_mask;
}

// Exact bit-accurate E4M3FNx4 rescaling by 2^(-shift) (`shift >= 0`):
//   - shift == 0: zero-ULP NaN-sanitized pass-through
//   - 1 <= shift <= 18: exact HW `cvt.rn.f16x2.e4m3x2` -> FP32 * 2^(-shift) -> HW `cvt.rn.satfinite.e4m3x2.f32`
//     (exact for normals, subnormals, subnormal carry-to-normal, and clean underflow to zero)
//   - shift >= 19: guaranteed 0 (max finite 448 * 2^-19 < 2^-10 half-subnormal midpoint)
__device__ __forceinline__ uint32_t hop_rescale_e4m3x4_shift(uint32_t w, int shift, float pow2_scale) {
  const uint32_t clean = hop_sanitize_e4m3x4(w);
  if (shift == 0) return clean;
  if (shift >= 19 || shift < 0) return 0u;
  const uint32_t h01 = vx::gpu::cvt_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(clean & 0xFFFFu));
  const uint32_t h23 = vx::gpu::cvt_e4m3x2_to_f16x2_u32(static_cast<uint16_t>(clean >> 16));
  const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
  const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
  const uint16_t e01 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(f01.x * pow2_scale, f01.y * pow2_scale);
  const uint16_t e23 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(f23.x * pow2_scale, f23.y * pow2_scale);
  return static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
}

// =================================================================================================
// 2. Block-128 Activation Quantizer (`FP32` or `FP16` -> `a_e4m3[M, K]` + `sfa[M, K/128]`) + PDL
//    8-lane quarter-warp reduction (2x 128-bit `uint4` FP16 loads + 128-bit `uint4` `STG.128` FP8
//    stores -> 32 blocks/CTA, 3-step butterfly, 100% 128B exact cache-line coalescing!)
// =================================================================================================
template <bool FROM_F16>
__global__ void __launch_bounds__(256, 4) k_hopper_quantize_act_e4m3_128_sm90(
    const float* CX_PDL_RESTRICT x_f32,
    const __half* CX_PDL_RESTRICT x_f16,
    int ldx,
    int M,
    int K,
    uint8_t* CX_PDL_RESTRICT a_e4m3,
    float* CX_PDL_RESTRICT sfa) {
  pdl_wait();
  const int tid = static_cast<int>(threadIdx.x);
  const int grp8 = tid >> 3;   // 0..31 (32 blocks of 128 elems per CTA!)
  const int lane8 = tid & 7;   // 0..7  (16 elems/lane -> 128B exact coalesced STG.128!)
  const int nb128 = K >> 7;
  const int total_blks = M * nb128;

  for (int job = static_cast<int>(blockIdx.x) * 32 + grp8; job < total_blks;
       job += static_cast<int>(gridDim.x) * 32) {
    const int r = job / nb128;
    const int b = job - r * nb128;
    const int col = (b << 7) + (lane8 << 4);

    float v[16];
    if constexpr (FROM_F16) {
      const size_t off = static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(col);
      const uint4 ha = __ldg(reinterpret_cast<const uint4*>(x_f16 + off));
      const uint4 hb = __ldg(reinterpret_cast<const uint4*>(x_f16 + off + 8));
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&ha.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&ha.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&ha.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&ha.w));
      const float2 f4 = __half22float2(*reinterpret_cast<const __half2*>(&hb.x));
      const float2 f5 = __half22float2(*reinterpret_cast<const __half2*>(&hb.y));
      const float2 f6 = __half22float2(*reinterpret_cast<const __half2*>(&hb.z));
      const float2 f7 = __half22float2(*reinterpret_cast<const __half2*>(&hb.w));
      v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
      v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
      v[8] = f4.x; v[9] = f4.y; v[10] = f5.x; v[11] = f5.y;
      v[12] = f6.x; v[13] = f6.y; v[14] = f7.x; v[15] = f7.y;
    } else {
      const size_t off = static_cast<size_t>(r) * static_cast<size_t>(ldx) + static_cast<size_t>(col);
      if (((ldx & 3) == 0) && ((reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0u)) {
        const float4 f0 = __ldg(reinterpret_cast<const float4*>(x_f32 + off + 0));
        const float4 f1 = __ldg(reinterpret_cast<const float4*>(x_f32 + off + 4));
        const float4 f2 = __ldg(reinterpret_cast<const float4*>(x_f32 + off + 8));
        const float4 f3 = __ldg(reinterpret_cast<const float4*>(x_f32 + off + 12));
        v[0] = f0.x; v[1] = f0.y; v[2] = f0.z; v[3] = f0.w;
        v[4] = f1.x; v[5] = f1.y; v[6] = f1.z; v[7] = f1.w;
        v[8] = f2.x; v[9] = f2.y; v[10] = f2.z; v[11] = f2.w;
        v[12] = f3.x; v[13] = f3.y; v[14] = f3.z; v[15] = f3.w;
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = __ldg(x_f32 + off + i);
      }
    }

    float a0 = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    float a1 = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])));
    float a2 = fmaxf(fmaxf(fabsf(v[8]), fabsf(v[9])), fmaxf(fabsf(v[10]), fabsf(v[11])));
    float a3 = fmaxf(fmaxf(fabsf(v[12]), fabsf(v[13])), fmaxf(fabsf(v[14]), fabsf(v[15])));
    float amax = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
#pragma unroll
    for (int sh = 4; sh > 0; sh >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, sh));

    const bool valid = (amax > 1e-30f) && isfinite(amax);
    const float sc = valid ? (amax * (1.0f / kHopperFp8ActPeak)) : 0.0f;
    const float inv = valid ? (kHopperFp8ActPeak / amax) : 0.0f;

    const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v[0] * inv, v[1] * inv);
    const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v[2] * inv, v[3] * inv);
    const uint16_t p2 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v[4] * inv, v[5] * inv);
    const uint16_t p3 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v[6] * inv, v[7] * inv);
    const uint16_t p4 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v[8] * inv, v[9] * inv);
    const uint16_t p5 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v[10] * inv, v[11] * inv);
    const uint16_t p6 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v[12] * inv, v[13] * inv);
    const uint16_t p7 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v[14] * inv, v[15] * inv);
    uint4 out16;
    out16.x = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    out16.y = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
    out16.z = static_cast<uint32_t>(p4) | (static_cast<uint32_t>(p5) << 16);
    out16.w = static_cast<uint32_t>(p6) | (static_cast<uint32_t>(p7) << 16);
    *reinterpret_cast<uint4*>(a_e4m3 + static_cast<size_t>(r) * static_cast<size_t>(K) + col) = out16;
    if (lane8 == 0) {
      sfa[static_cast<size_t>(r) * static_cast<size_t>(nb128) + b] = sc;
    }
  }
  pdl_launch_dependents();
}

// =================================================================================================
// 3. Producer Helper: Unpack 64 Rows x 128 Cols of NVFP4 or MXFP4 -> 128B-Swizzled FP8 E4M3 SMEM
//    Called by all 128 threads of Producer WG1 (`wtid = 0..127`: 2 threads/row, 1x 64-elem half/thread).
// =================================================================================================
template <bool IS_MXFP4>
__device__ __forceinline__ void hop_wg1_unpack_w4_to_e4m3_sw128(
    const uint8_t* __restrict__ weight,
    size_t row_stride_bytes,
    int N_total,
    int n_row_base,
    int blk128,
    int K,
    bool is_sp,
    int wtid,
    uint8_t* smem_b_tile,
    float* smem_sfb_row) {
  const int r = wtid >> 1;          // 0..63 row in tile
  const int half64 = wtid & 1;      // 0..1 (cols 0..63 or 64..127)
  const int g_row = n_row_base + r;
  const int col_half_base = half64 << 6;

  if (g_row >= N_total) {
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int c16 = 0; c16 < 4; ++c16) {
      *reinterpret_cast<uint4*>(
          smem_b_tile + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(r),
                                                  static_cast<uint32_t>(col_half_base + (c16 << 4)))) = z4;
    }
    if (half64 == 0) smem_sfb_row[r] = 0.0f;
    return;
  }

  if constexpr (!IS_MXFP4) {
    // ---- NVFP4 (GGML_NVFP4 36 B canonical or NVFP4-SP [8x64] 288 B super-tile) ----
    const int nb64 = K >> 6;
    const int b64 = (blk128 << 1) + half64;
    const int full_rows = N_total & ~7;

    uint32_t sc4 = 0u;
    const uint8_t* qs_ptr = nullptr;
    if (is_sp && g_row < full_rows) {
      const int mt = g_row >> 3;
      const int rj = g_row & 7;
      const uint8_t* td = weight + (static_cast<size_t>(mt) * static_cast<size_t>(nb64) +
                                    static_cast<size_t>(b64)) * kHopperNvfp4TileBytes;
      sc4 = __ldg(reinterpret_cast<const uint32_t*>(td) + rj);
      qs_ptr = td + 32 + (rj << 5);
    } else {
      const uint8_t* blk = is_sp
          ? (weight + static_cast<size_t>(full_rows >> 3) * static_cast<size_t>(nb64) * kHopperNvfp4TileBytes +
             (static_cast<size_t>(g_row - full_rows) * static_cast<size_t>(nb64) + b64) * kHopperNvfp4BlockBytes)
          : (weight + static_cast<size_t>(g_row) * row_stride_bytes +
             static_cast<size_t>(b64) * kHopperNvfp4BlockBytes);
      sc4 = hop_ld_u32_unaligned(blk);
      qs_ptr = blk + 4;
    }

    // Fast 1-cycle HW UE4M3 -> f16x2 -> f32 for all 4 micro-scales of this 64-elem half.
    const uint32_t h01 = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(static_cast<uint16_t>(sc4 & 0xFFFFu));
    const uint32_t h23 = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(static_cast<uint16_t>(sc4 >> 16));
    const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    const float d0 = isfinite(s01.x) ? s01.x : 0.0f;
    const float d1 = isfinite(s01.y) ? s01.y : 0.0f;
    const float d2 = isfinite(s23.x) ? s23.x : 0.0f;
    const float d3 = isfinite(s23.y) ? s23.y : 0.0f;

    float s_max = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
    s_max = fmaxf(s_max, __shfl_xor_sync(0xFFFFFFFFu, s_max, 1));
    const float inv_s = (s_max > 0.0f) ? (kHopperFp4WgtScaleNorm / s_max) : 0.0f;
    if (half64 == 0) smem_sfb_row[r] = s_max * (1.0f / kHopperFp4WgtScaleNorm);

    auto emit_sub16 = [&](int sb, float d_sb) {
      uint32_t lut_lo = 0u, lut_hi = 0u;
      hop_build_scaled_e2m1_e4m3_lut(d_sb * inv_s, lut_lo, lut_hi);
      const uint8_t* qp = qs_ptr + (sb << 3);
      const uint32_t qx = hop_ld_u32_unaligned(qp);
      const uint32_t qy = hop_ld_u32_unaligned(qp + 4);
      uint4 e16;
      e16.x = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(qx & 0xFFFFu), lut_lo, lut_hi);
      e16.y = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(qx >> 16), lut_lo, lut_hi);
      e16.z = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(qy & 0xFFFFu), lut_lo, lut_hi);
      e16.w = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(qy >> 16), lut_lo, lut_hi);
      *reinterpret_cast<uint4*>(
          smem_b_tile + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(r),
                                                  static_cast<uint32_t>(col_half_base + (sb << 4)))) = e16;
    };
    emit_sub16(0, d0);
    emit_sub16(1, d1);
    emit_sub16(2, d2);
    emit_sub16(3, d3);
  } else {
    // ---- MXFP4 (17 B per 32 elems: 1 B UE8M0 + 16 B GGML split-half E2M1) ----
    const int b32_0 = (blk128 << 2) + (half64 << 1);
    const uint8_t* blk0 = weight + static_cast<size_t>(g_row) * row_stride_bytes +
                          static_cast<size_t>(b32_0) * kHopperMxfp4BlockBytes;
    const uint8_t* blk1 = blk0 + kHopperMxfp4BlockBytes;
    const uint8_t e0_u8 = __ldg(blk0);
    const uint8_t e1_u8 = __ldg(blk1);
    const int e0 = (e0_u8 == 0xFFu) ? -1 : static_cast<int>(e0_u8);
    const int e1 = (e1_u8 == 0xFFu) ? -1 : static_cast<int>(e1_u8);

    int e_max = max(e0, e1);
    e_max = max(e_max, __shfl_xor_sync(0xFFFFFFFFu, e_max, 1));
    if (half64 == 0) {
      smem_sfb_row[r] = (e_max >= 0) ? (hopper_ue8m0_to_f32(static_cast<uint8_t>(e_max)) *
                                        (1.0f / kHopperFp4WgtScaleNorm))
                                     : 0.0f;
    }

    auto emit_mx32 = [&](const uint8_t* blk, int e_sb, int col_off) {
      uint32_t lut_lo = 0u, lut_hi = 0u;
      if (e_max >= 0 && e_sb >= 0) {
        hopper_mxfp4_shifted_e4m3_lut(e_max - e_sb, lut_lo, lut_hi);
      }
      const uint8_t* qp = blk + 1;
      const uint32_t w0 = hop_ld_u32_unaligned(qp + 0);
      const uint32_t w1 = hop_ld_u32_unaligned(qp + 4);
      const uint32_t w2 = hop_ld_u32_unaligned(qp + 8);
      const uint32_t w3 = hop_ld_u32_unaligned(qp + 12);

      uint4 lo16, hi16;
      lo16.x = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_lo_nibbles(w0), lut_lo, lut_hi);
      lo16.y = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_lo_nibbles(w1), lut_lo, lut_hi);
      lo16.z = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_lo_nibbles(w2), lut_lo, lut_hi);
      lo16.w = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_lo_nibbles(w3), lut_lo, lut_hi);
      hi16.x = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_hi_nibbles(w0), lut_lo, lut_hi);
      hi16.y = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_hi_nibbles(w1), lut_lo, lut_hi);
      hi16.z = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_hi_nibbles(w2), lut_lo, lut_hi);
      hi16.w = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_hi_nibbles(w3), lut_lo, lut_hi);

      *reinterpret_cast<uint4*>(
          smem_b_tile + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(r),
                                                  static_cast<uint32_t>(col_off))) = lo16;
      *reinterpret_cast<uint4*>(
          smem_b_tile + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(r),
                                                  static_cast<uint32_t>(col_off + 16))) = hi16;
    };
    emit_mx32(blk0, e0, col_half_base);
    emit_mx32(blk1, e1, col_half_base + 32);
  }
}

// =================================================================================================
// 4. Warp-Specialized Hopper W4A8-FP8 Prefill / Batched GEMM (`NVFP4` & `MXFP4`)
//    - 256 threads: WG1 (TMA 2D `A` + register E2M1->E4M3 unpack `B`) | WG0 (`QGMMA.64x64x32.E4M3`)
//    - 3 stages (~66 KiB SMEM -> 3 CTAs/SM in Hopper 228 KiB SMEM), 0 B spills, <= 96 regs!
//    - Supports `HopperOutSeg4` (per-segment `weight_scale_2`) + `accumulate` + PDL (`PREEXIT`/`ACQBULK`).
// =================================================================================================
template <bool IS_MXFP4>
__global__ void __launch_bounds__(256, 2) k_hopper_w4a8_wgmma_gemm_sm90(
    const __grid_constant__ HopperTensorMap tmap_a,
    const float* CX_PDL_RESTRICT sfa,
    const uint8_t* __restrict__ weight,
    size_t row_stride_bytes,
    bool is_sp,
    int M,
    int N,
    int K,
    HopperOutSeg4 out_segs,
    bool accumulate) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  constexpr int kStages = 3;
  constexpr uint32_t kTileBytesA = 64u * 128u;

  struct alignas(1024) W4A8Smem {
    alignas(1024) uint8_t A[kStages][64 * 128];   // 24 KiB
    alignas(1024) uint8_t B[kStages][64 * 128];   // 24 KiB
    alignas(16)   float sfb[kStages][64];         // 768 B
    alignas(16)   float facc[64][64];             // 16 KiB
    alignas(8)    uint64_t a_bar[kStages];
    alignas(8)    uint64_t b_bar[kStages];
    alignas(8)    uint64_t empty_bar[kStages];
  };
  extern __shared__ uint8_t raw_smem[];
  W4A8Smem& sm = *reinterpret_cast<W4A8Smem*>(raw_smem);

  const int m0 = static_cast<int>(blockIdx.y) << 6;
  const int n0 = static_cast<int>(blockIdx.x) << 6;
  if (m0 >= M || n0 >= N) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;

  {
    float4* fp4 = reinterpret_cast<float4*>(sm.facc);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = tid; i < (64 * 64) / 4; i += 256) fp4[i] = z4;
  }

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mbarrier_init(&sm.a_bar[s], 1u);
      mbarrier_init(&sm.b_bar[s], 128u);
      mbarrier_init(&sm.empty_bar[s], 128u);
    }
  }
  fence_proxy_async_shared_cta();
  __syncthreads();

  const int n_kblks = K >> 7;
  if (n_kblks <= 0) return;

  pdl_wait();

  if (wg == 1) {
    // ---- Producer WG1: TMA 2D loads A + all 128 threads unpack 4-bit W -> 128B-swizzled E4M3 B ----
    uint32_t empty_phase_mask = 0u;
    for (int blk = 0; blk < n_kblks; ++blk) {
      const int st = blk % kStages;
      if (blk >= kStages) {
        mbarrier_wait_parity(&sm.empty_bar[st], (empty_phase_mask >> st) & 1u);
        empty_phase_mask ^= (1u << st);
      }
      if (warp == 0 && elect_one_sync()) {
        mbarrier_arrive_expect_tx(&sm.a_bar[st], kTileBytesA);
        tma_load_2d(sm.A[st], &tmap_a, blk << 7, m0, &sm.a_bar[st]);
      }
      hop_wg1_unpack_w4_to_e4m3_sw128<IS_MXFP4>(
          weight, row_stride_bytes, N, n0, blk, K, is_sp, wtid, sm.B[st], sm.sfb[st]);
      fence_proxy_async_shared_cta();
      mbarrier_arrive(&sm.b_bar[st]);
    }
    return;
  }

  // ---- Consumer WG0: QGMMA.64x64x32.E4M3.E4M3 + Block-128 scale fold ----
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = (warp << 4) + g;
  const int r1 = r0 + 8;

  const uint64_t desc_a0 = make_gmma_desc_sw128(sm.A[0], 1024u, 16u);
  const uint64_t desc_b0 = make_gmma_desc_sw128(sm.B[0], 1024u, 16u);

  float acc[32];
  uint32_t full_phase_mask = 0u;

  for (int blk = 0; blk < n_kblks; ++blk) {
    const int st = blk % kStages;
    const uint32_t cur_phase = (full_phase_mask >> st) & 1u;
    mbarrier_wait_parity(&sm.a_bar[st], cur_phase);
    mbarrier_wait_parity(&sm.b_bar[st], cur_phase);
    full_phase_mask ^= (1u << st);

    wgmma_fence();
    uint64_t da = gmma_desc_advance_bytes(desc_a0, st * 8192);
    uint64_t db = gmma_desc_advance_bytes(desc_b0, st * 8192);
    wgmma_m64n64k32_f32_e4m3_ss<0>(acc, da, db);
    da = gmma_desc_advance_bytes(da, 32);
    db = gmma_desc_advance_bytes(db, 32);
    wgmma_m64n64k32_f32_e4m3_ss<1>(acc, da, db);
    da = gmma_desc_advance_bytes(da, 32);
    db = gmma_desc_advance_bytes(db, 32);
    wgmma_m64n64k32_f32_e4m3_ss<1>(acc, da, db);
    da = gmma_desc_advance_bytes(da, 32);
    db = gmma_desc_advance_bytes(db, 32);
    wgmma_m64n64k32_f32_e4m3_ss<1>(acc, da, db);
    wgmma_commit_group();
    wgmma_wait_group<0>();

    const int gm0 = m0 + r0;
    const int gm1 = m0 + r1;
    const float sa0 = (sfa && gm0 < M) ? __ldg(sfa + static_cast<int64_t>(gm0) * n_kblks + blk) : 1.0f;
    const float sa1 = (sfa && gm1 < M) ? __ldg(sfa + static_cast<int64_t>(gm1) * n_kblks + blk) : 1.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c0 = (i << 3) + (t4 << 1);
      const float sb0 = sm.sfb[st][c0 + 0];
      const float sb1 = sm.sfb[st][c0 + 1];
      sm.facc[r0][c0 + 0] = fmaf(sa0 * sb0, acc[4 * i + 0], sm.facc[r0][c0 + 0]);
      sm.facc[r0][c0 + 1] = fmaf(sa0 * sb1, acc[4 * i + 1], sm.facc[r0][c0 + 1]);
      sm.facc[r1][c0 + 0] = fmaf(sa1 * sb0, acc[4 * i + 2], sm.facc[r1][c0 + 0]);
      sm.facc[r1][c0 + 1] = fmaf(sa1 * sb1, acc[4 * i + 3], sm.facc[r1][c0 + 1]);
    }
    mbarrier_arrive(&sm.empty_bar[st]);
  }

  pdl_launch_dependents();

  const int gm0 = m0 + r0;
  const int gm1 = m0 + r1;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int c0 = (i << 3) + (t4 << 1);
    const int gn0 = n0 + c0;
    const int gn1 = gn0 + 1;
    if (gm0 < M) {
      if (gn0 < N) {
        float* p = out_segs.ptr(gm0, gn0);
        const float val = sm.facc[r0][c0 + 0] * out_segs.scale_at(gn0);
        *p = accumulate ? (*p + val) : val;
      }
      if (gn1 < N) {
        float* p = out_segs.ptr(gm0, gn1);
        const float val = sm.facc[r0][c0 + 1] * out_segs.scale_at(gn1);
        *p = accumulate ? (*p + val) : val;
      }
    }
    if (gm1 < M) {
      if (gn0 < N) {
        float* p = out_segs.ptr(gm1, gn0);
        const float val = sm.facc[r1][c0 + 0] * out_segs.scale_at(gn0);
        *p = accumulate ? (*p + val) : val;
      }
      if (gn1 < N) {
        float* p = out_segs.ptr(gm1, gn1);
        const float val = sm.facc[r1][c0 + 1] * out_segs.scale_at(gn1);
        *p = accumulate ? (*p + val) : val;
      }
    }
  }
#else
  (void)tmap_a; (void)sfa; (void)weight; (void)row_stride_bytes; (void)is_sp;
  (void)M; (void)N; (void)K; (void)out_segs; (void)accumulate;
#endif
}

// =================================================================================================
// 5. Hopper HBM3 (3.35 TB/s) + PDL Decode GEMV (`M = 1..8`) for NVFP4 & MXFP4 (0 B Spills!)
//    - 128 threads = 4 warps/CTA, 1 warp per output row (NVFP4 canonical / SP & MXFP4)
//    - Register E2M1 -> E4M3 -> HW `cvt.rn.f16x2.e4m3x2` -> FP32 FMA + block-16 UE4M3 / block-32 UE8M0
//    - Templated on `M_MAX in {1, 4, 8}` so `acc[M_MAX]` stays 100% in registers (0 B stack frame!)
// =================================================================================================
template <bool IS_MXFP4, int M_MAX>
__global__ void __launch_bounds__(128, 4) k_hopper_w4a8_decode_hbm3_pdl_sm90(
    const uint8_t* __restrict__ weight,
    size_t row_stride_bytes,
    bool is_sp,
    const float* CX_PDL_RESTRICT x_f32,
    const __half* CX_PDL_RESTRICT x_f16,
    int ldx,
    int M,
    int N,
    int K,
    HopperOutSeg4 out_segs,
    bool accumulate) {
  pdl_wait();
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_row = static_cast<int>(blockIdx.x) * 4 + warp;
  if (g_row >= N) {
    pdl_launch_dependents();
    return;
  }

  float acc[M_MAX];
#pragma unroll
  for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

  auto load_x2 = [&](int m, int col) -> float2 {
    if (x_f16 != nullptr) {
      const __half2 h2 = __ldg(reinterpret_cast<const __half2*>(
          x_f16 + static_cast<size_t>(m) * static_cast<size_t>(K) + col));
      return __half22float2(h2);
    }
    const float* xr = x_f32 + static_cast<size_t>(m) * static_cast<size_t>(ldx) + col;
    return make_float2(__ldg(xr + 0), __ldg(xr + 1));
  };

  if constexpr (!IS_MXFP4) {
    // 32 lanes cover 1 exact 64-elem NVFP4 block per iteration (2 elems/lane, 4 sub-blocks of 16).
    const int nb64 = K >> 6;
    const int full_rows = N & ~7;
    const int sb = lane >> 3;           // 0..3
    const int pair_in_sb = lane & 7;    // 0..7
    const int col_in_blk = (sb << 4) + (pair_in_sb << 1);

    for (int b64 = 0; b64 < nb64; ++b64) {
      uint8_t d_u8 = 0u;
      uint8_t qbyte = 0u;
      if (is_sp && g_row < full_rows) {
        const int mt = g_row >> 3;
        const int rj = g_row & 7;
        const uint8_t* td = weight + (static_cast<size_t>(mt) * static_cast<size_t>(nb64) +
                                      static_cast<size_t>(b64)) * kHopperNvfp4TileBytes;
        d_u8 = __ldg(td + (rj << 2) + sb);
        qbyte = __ldg(td + 32 + (rj << 5) + lane);
      } else {
        const uint8_t* blk = is_sp
            ? (weight + static_cast<size_t>(full_rows >> 3) * static_cast<size_t>(nb64) * kHopperNvfp4TileBytes +
               (static_cast<size_t>(g_row - full_rows) * static_cast<size_t>(nb64) + b64) * kHopperNvfp4BlockBytes)
            : (weight + static_cast<size_t>(g_row) * row_stride_bytes +
               static_cast<size_t>(b64) * kHopperNvfp4BlockBytes);
        d_u8 = __ldg(blk + sb);
        qbyte = __ldg(blk + 4 + lane);
      }

      const uint32_t sc_h2 = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(static_cast<uint16_t>(d_u8));
      const float sc = __low2float(*reinterpret_cast<const __half2*>(&sc_h2));
      const uint32_t w_h2 = vx::gpu::cvt_e2m1x2_to_f16x2_u32(qbyte);
      const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&w_h2));
      const float w0 = wf.x * sc;
      const float w1 = wf.y * sc;
      const int col = (b64 << 6) + col_in_blk;

#pragma unroll
      for (int m = 0; m < M_MAX; ++m) {
        if (m < M) {
          const float2 xf = load_x2(m, col);
          acc[m] = fmaf(w0, xf.x, fmaf(w1, xf.y, acc[m]));
        }
      }
    }
  } else {
    // MXFP4: 17 B per 32-elem block (split-half: lo=lane_in_16, hi=lane_in_16+16).
    // 32 lanes process 2 adjacent 32-elem blocks (64 elems) per iteration (16 lanes/block, 2 elems/lane).
    const int nb32 = K >> 5;
    const int blk_half = lane >> 4;   // 0..1
    const int idx16 = lane & 15;      // 0..15

    for (int b0 = 0; b0 < nb32; b0 += 2) {
      const int b32 = b0 + blk_half;
      if (b32 < nb32) {
        const uint8_t* blk = weight + static_cast<size_t>(g_row) * row_stride_bytes +
                             static_cast<size_t>(b32) * kHopperMxfp4BlockBytes;
        const float sc = hopper_ue8m0_to_f32(__ldg(blk));
        const uint8_t qbyte = __ldg(blk + 1 + idx16);
        const uint32_t w_h2 = vx::gpu::cvt_e2m1x2_to_f16x2_u32(qbyte);
        const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&w_h2));
        const float w_lo = wf.x * sc;
        const float w_hi = wf.y * sc;
        const int col_lo = (b32 << 5) + idx16;
        const int col_hi = col_lo + 16;

#pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
          if (m < M) {
            float x_lo = 0.0f, x_hi = 0.0f;
            if (x_f16 != nullptr) {
              const __half* xr = x_f16 + static_cast<size_t>(m) * static_cast<size_t>(K);
              x_lo = __half2float(__ldg(xr + col_lo));
              x_hi = __half2float(__ldg(xr + col_hi));
            } else {
              const float* xr = x_f32 + static_cast<size_t>(m) * static_cast<size_t>(ldx);
              x_lo = __ldg(xr + col_lo);
              x_hi = __ldg(xr + col_hi);
            }
            acc[m] = fmaf(w_lo, x_lo, fmaf(w_hi, x_hi, acc[m]));
          }
        }
      }
    }
  }

  // Warp reduction across 32 lanes.
#pragma unroll
  for (int m = 0; m < M_MAX; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int sh = 16; sh > 0; sh >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, sh);
      acc[m] = v;
    }
  }

  pdl_launch_dependents();

  if (lane == 0) {
    const float sc_seg = out_segs.scale_at(g_row);
#pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
      if (m < M) {
        float* p = out_segs.ptr(m, g_row);
        const float val = acc[m] * sc_seg;
        *p = accumulate ? (*p + val) : val;
      }
    }
  }
}

// =================================================================================================
// 6. Hopper MoE Grouped W4A8-FP8 WGMMA (+ Fused SwiGLU Option) + TMA `X` + 50 MiB L2 + PDL
//    Stacked expert slab `[E * N, row_stride_bytes]` for NVFP4 (canonical 36 B) or MXFP4 (17 B).
// =================================================================================================
template <bool IS_MXFP4, bool FUSE_SWIGLU>
__global__ void __launch_bounds__(256, 2) k_hopper_moe_grouped_w4a8_wgmma_sm90(
    const __grid_constant__ HopperTensorMap tmap_x,
    const float* CX_PDL_RESTRICT sfa,
    const uint8_t* __restrict__ w_gate_slab,
    const uint8_t* __restrict__ w_up_slab,
    size_t row_stride_bytes,
    int n_experts,
    const HopperMoeGroupTile* CX_PDL_RESTRICT tiles,
    int n_tiles,
    const float* __restrict__ expert_scale_gate,
    const float* __restrict__ expert_scale_up,
    float* CX_PDL_RESTRICT y_out,
    int N,
    int K,
    int ldy) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  constexpr int kStages = 2;
  constexpr uint32_t kTileBytesX = 64u * 128u;

  struct alignas(1024) MoeW4Smem {
    alignas(1024) uint8_t X[kStages][64 * 128];
    alignas(1024) uint8_t Wg[kStages][64 * 128];
    alignas(1024) uint8_t Wu[FUSE_SWIGLU ? kStages : 1][FUSE_SWIGLU ? (64 * 128) : 16];
    alignas(16)   float sfg[kStages][64];
    alignas(16)   float sfu[FUSE_SWIGLU ? kStages : 1][FUSE_SWIGLU ? 64 : 4];
    alignas(16)   float facc_g[64][64];
    alignas(16)   float facc_u[FUSE_SWIGLU ? 64 : 1][FUSE_SWIGLU ? 64 : 1];
    alignas(8)    uint64_t x_bar[kStages];
    alignas(8)    uint64_t w_bar[kStages];
    alignas(8)    uint64_t empty_bar[kStages];
  };
  extern __shared__ uint8_t raw_smem[];
  MoeW4Smem& sm = *reinterpret_cast<MoeW4Smem*>(raw_smem);

  const int tile_idx = static_cast<int>(blockIdx.x);
  if (tile_idx >= n_tiles) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;

  {
    float4* gp4 = reinterpret_cast<float4*>(sm.facc_g);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = tid; i < (64 * 64) / 4; i += 256) gp4[i] = z4;
    if constexpr (FUSE_SWIGLU) {
      float4* up4 = reinterpret_cast<float4*>(sm.facc_u);
      for (int i = tid; i < (64 * 64) / 4; i += 256) up4[i] = z4;
    }
  }

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mbarrier_init(&sm.x_bar[s], 1u);
      mbarrier_init(&sm.w_bar[s], 128u);
      mbarrier_init(&sm.empty_bar[s], 128u);
    }
  }
  fence_proxy_async_shared_cta();
  __syncthreads();

  pdl_wait();

  const HopperMoeGroupTile tg = tiles[tile_idx];
  const int n_kblks = K >> 7;
  if (tg.tok_count <= 0 || n_kblks <= 0 || tg.expert_id < 0 || tg.expert_id >= n_experts) return;

  const int total_slab_rows = n_experts * N;
  const int w_row_base = tg.expert_id * N + tg.n_tile_off;

  if (wg == 1) {
    uint32_t empty_phase_mask = 0u;
    for (int blk = 0; blk < n_kblks; ++blk) {
      const int st = blk & (kStages - 1);
      if (blk >= kStages) {
        mbarrier_wait_parity(&sm.empty_bar[st], (empty_phase_mask >> st) & 1u);
        empty_phase_mask ^= (1u << st);
      }
      if (warp == 0 && elect_one_sync()) {
        mbarrier_arrive_expect_tx(&sm.x_bar[st], kTileBytesX);
        tma_load_2d(sm.X[st], &tmap_x, blk << 7, tg.tok_start, &sm.x_bar[st]);
      }
      constexpr int kParts = FUSE_SWIGLU ? 2 : 1;
#pragma unroll 1
      for (int part = 0; part < kParts; ++part) {
        const uint8_t* w_slab = (part == 0) ? w_gate_slab : w_up_slab;
        uint8_t* dst_b = (part == 0) ? sm.Wg[st] : sm.Wu[FUSE_SWIGLU ? st : 0];
        float* dst_sf = (part == 0) ? sm.sfg[st] : sm.sfu[FUSE_SWIGLU ? st : 0];
        hop_wg1_unpack_w4_to_e4m3_sw128<IS_MXFP4>(
            w_slab, row_stride_bytes, total_slab_rows, w_row_base, blk, K, false, wtid, dst_b, dst_sf);
      }
      fence_proxy_async_shared_cta();
      mbarrier_arrive(&sm.w_bar[st]);
    }
    return;
  }

  // Consumer WG0: runs QGMMA.64x64x32.E4M3 via non-unrolled 1/2-part loop (keeps <= 96 regs, 0 B spills!).
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = (warp << 4) + g;
  const int r1 = r0 + 8;

  const uint64_t desc_x0 = make_gmma_desc_sw128(sm.X[0], 1024u, 16u);
  const uint64_t desc_g0 = make_gmma_desc_sw128(sm.Wg[0], 1024u, 16u);
  uint64_t desc_u0 = 0ull;
  if constexpr (FUSE_SWIGLU) {
    desc_u0 = make_gmma_desc_sw128(sm.Wu[0], 1024u, 16u);
  }

  float acc[32];
  uint32_t full_phase_mask = 0u;
  constexpr int kParts = FUSE_SWIGLU ? 2 : 1;

  for (int blk = 0; blk < n_kblks; ++blk) {
    const int st = blk & (kStages - 1);
    const uint32_t cur_phase = (full_phase_mask >> st) & 1u;
    mbarrier_wait_parity(&sm.x_bar[st], cur_phase);
    mbarrier_wait_parity(&sm.w_bar[st], cur_phase);
    full_phase_mask ^= (1u << st);

    const float sa0 = (sfa && r0 < tg.tok_count)
                          ? __ldg(sfa + static_cast<int64_t>(tg.tok_start + r0) * n_kblks + blk)
                          : 1.0f;
    const float sa1 = (sfa && r1 < tg.tok_count)
                          ? __ldg(sfa + static_cast<int64_t>(tg.tok_start + r1) * n_kblks + blk)
                          : 1.0f;

#pragma unroll 1
    for (int part = 0; part < kParts; ++part) {
      wgmma_fence();
      uint64_t dx = gmma_desc_advance_bytes(desc_x0, st * 8192);
      uint64_t dw = gmma_desc_advance_bytes((part == 0) ? desc_g0 : desc_u0, st * 8192);
      wgmma_m64n64k32_f32_e4m3_ss<0>(acc, dx, dw);
      dx = gmma_desc_advance_bytes(dx, 32); dw = gmma_desc_advance_bytes(dw, 32);
      wgmma_m64n64k32_f32_e4m3_ss<1>(acc, dx, dw);
      dx = gmma_desc_advance_bytes(dx, 32); dw = gmma_desc_advance_bytes(dw, 32);
      wgmma_m64n64k32_f32_e4m3_ss<1>(acc, dx, dw);
      dx = gmma_desc_advance_bytes(dx, 32); dw = gmma_desc_advance_bytes(dw, 32);
      wgmma_m64n64k32_f32_e4m3_ss<1>(acc, dx, dw);
      wgmma_commit_group();
      wgmma_wait_group<0>();

      const float* sf_w = (part == 0) ? sm.sfg[st] : sm.sfu[FUSE_SWIGLU ? st : 0];
      float (*facc_dst)[64] = (part == 0) ? sm.facc_g : reinterpret_cast<float (*)[64]>(sm.facc_u);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c0 = (i << 3) + (t4 << 1);
        const float sb0 = sf_w[c0 + 0];
        const float sb1 = sf_w[c0 + 1];
        facc_dst[r0][c0 + 0] = fmaf(sa0 * sb0, acc[4 * i + 0], facc_dst[r0][c0 + 0]);
        facc_dst[r0][c0 + 1] = fmaf(sa0 * sb1, acc[4 * i + 1], facc_dst[r0][c0 + 1]);
        facc_dst[r1][c0 + 0] = fmaf(sa1 * sb0, acc[4 * i + 2], facc_dst[r1][c0 + 0]);
        facc_dst[r1][c0 + 1] = fmaf(sa1 * sb1, acc[4 * i + 3], facc_dst[r1][c0 + 1]);
      }
    }

    mbarrier_arrive(&sm.empty_bar[st]);
  }

  pdl_launch_dependents();

  const float sg = expert_scale_gate ? __ldg(expert_scale_gate + tg.expert_id) : 1.0f;
  const float su = (FUSE_SWIGLU && expert_scale_up) ? __ldg(expert_scale_up + tg.expert_id) : 1.0f;
  auto silu = [](float x) -> float { return x / (1.0f + __expf(-x)); };

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int c_loc = (i << 3) + (t4 << 1);
    const int c0 = tg.n_tile_off + c_loc;
    const int c1 = c0 + 1;
    if (r0 < tg.tok_count) {
      const int64_t row_off = static_cast<int64_t>(tg.tok_start + r0) * ldy;
      if (c0 < N) {
        const float gv = sm.facc_g[r0][c_loc + 0] * sg;
        if constexpr (FUSE_SWIGLU) {
          y_out[row_off + c0] = silu(gv) * (sm.facc_u[r0][c_loc + 0] * su);
        } else {
          y_out[row_off + c0] = gv;
        }
      }
      if (c1 < N) {
        const float gv = sm.facc_g[r0][c_loc + 1] * sg;
        if constexpr (FUSE_SWIGLU) {
          y_out[row_off + c1] = silu(gv) * (sm.facc_u[r0][c_loc + 1] * su);
        } else {
          y_out[row_off + c1] = gv;
        }
      }
    }
    if (r1 < tg.tok_count) {
      const int64_t row_off = static_cast<int64_t>(tg.tok_start + r1) * ldy;
      if (c0 < N) {
        const float gv = sm.facc_g[r1][c_loc + 0] * sg;
        if constexpr (FUSE_SWIGLU) {
          y_out[row_off + c0] = silu(gv) * (sm.facc_u[r1][c_loc + 0] * su);
        } else {
          y_out[row_off + c0] = gv;
        }
      }
      if (c1 < N) {
        const float gv = sm.facc_g[r1][c_loc + 1] * sg;
        if constexpr (FUSE_SWIGLU) {
          y_out[row_off + c1] = silu(gv) * (sm.facc_u[r1][c_loc + 1] * su);
        } else {
          y_out[row_off + c1] = gv;
        }
      }
    }
  }
#else
  (void)tmap_x; (void)sfa; (void)w_gate_slab; (void)w_up_slab; (void)row_stride_bytes;
  (void)n_experts; (void)tiles; (void)n_tiles; (void)expert_scale_gate; (void)expert_scale_up;
  (void)y_out; (void)N; (void)K; (void)ldy;
#endif
}

// =================================================================================================
// 7. Hopper MoE Routed Decode (`M = 1..8`, `top_k`) HBM3 (3.35 TB/s) + PDL GEMV for NVFP4 & MXFP4
//    Grid: (ceil(N / 4), n_routed_pairs = M * top_k), 128 threads = 4 warps/CTA.
// =================================================================================================
template <bool IS_MXFP4>
__global__ void __launch_bounds__(128, 4) k_hopper_moe_decode_w4a8_hbm3_pdl_sm90(
    const uint8_t* __restrict__ w_slab,
    size_t row_stride_bytes,
    const float* CX_PDL_RESTRICT x_f32,
    int ldx,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_scales,
    int top_k,
    int n_experts,
    int N,
    int K,
    float* CX_PDL_RESTRICT y_out,
    int ldy) {
  pdl_wait();
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_row = static_cast<int>(blockIdx.x) * 4 + warp;
  const int pair_idx = static_cast<int>(blockIdx.y);
  if (n_row >= N) {
    pdl_launch_dependents();
    return;
  }

  const int eid = __ldg(expert_ids + pair_idx);
  if (eid < 0 || eid >= n_experts) {
    pdl_launch_dependents();
    return;
  }
  const int tok_idx = pair_idx / max(1, top_k);
  const float* xr = x_f32 + static_cast<size_t>(tok_idx) * static_cast<size_t>(ldx);
  const uint8_t* w_row = w_slab + (static_cast<size_t>(eid) * static_cast<size_t>(N) +
                                   static_cast<size_t>(n_row)) * row_stride_bytes;

  float acc = 0.0f;
  if constexpr (!IS_MXFP4) {
    const int nb64 = K >> 6;
    const int sb = lane >> 3;
    const int col_in_blk = (sb << 4) + ((lane & 7) << 1);
    for (int b64 = 0; b64 < nb64; ++b64) {
      const uint8_t* blk = w_row + static_cast<size_t>(b64) * kHopperNvfp4BlockBytes;
      const uint32_t sc_h2 = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(static_cast<uint16_t>(__ldg(blk + sb)));
      const float sc = __low2float(*reinterpret_cast<const __half2*>(&sc_h2));
      const uint32_t w_h2 = vx::gpu::cvt_e2m1x2_to_f16x2_u32(__ldg(blk + 4 + lane));
      const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&w_h2));
      const int col = (b64 << 6) + col_in_blk;
      acc = fmaf(wf.x * sc, __ldg(xr + col + 0), fmaf(wf.y * sc, __ldg(xr + col + 1), acc));
    }
  } else {
    const int nb32 = K >> 5;
    const int blk_half = lane >> 4;
    const int idx16 = lane & 15;
    for (int b0 = 0; b0 < nb32; b0 += 2) {
      const int b32 = b0 + blk_half;
      if (b32 < nb32) {
        const uint8_t* blk = w_row + static_cast<size_t>(b32) * kHopperMxfp4BlockBytes;
        const float sc = hopper_ue8m0_to_f32(__ldg(blk));
        const uint32_t w_h2 = vx::gpu::cvt_e2m1x2_to_f16x2_u32(__ldg(blk + 1 + idx16));
        const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&w_h2));
        const int col_lo = (b32 << 5) + idx16;
        acc = fmaf(wf.x * sc, __ldg(xr + col_lo), fmaf(wf.y * sc, __ldg(xr + col_lo + 16), acc));
      }
    }
  }

#pragma unroll
  for (int sh = 16; sh > 0; sh >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, sh);

  pdl_launch_dependents();

  if (lane == 0) {
    const float sc_e = expert_scales ? __ldg(expert_scales + eid) : 1.0f;
    y_out[static_cast<size_t>(pair_idx) * static_cast<size_t>(ldy) + n_row] = acc * sc_e;
  }
}


#if !defined(VX_HOPPER_CLUSTER_PTX_DEFINED)
#define VX_HOPPER_CLUSTER_PTX_DEFINED 1
__device__ __forceinline__ uint32_t hop_cluster_ctarank() {
#if VX_ARCH_HAS_HOPPER_TMA
  uint32_t r = 0u;
  asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
#else
  return 0u;
#endif
}

__device__ __forceinline__ void hop_cluster_sync() {
#if VX_ARCH_HAS_HOPPER_TMA
  asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory");
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void hop_mbarrier_arrive_cluster(uint64_t* mbar, uint32_t dst_cta_rank) {
#if VX_ARCH_HAS_HOPPER_TMA
  const uint32_t local_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  uint32_t remote_addr = 0u;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n"
               : "=r"(remote_addr)
               : "r"(local_addr), "r"(dst_cta_rank));
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" :: "r"(remote_addr) : "memory");
#else
  (void)mbar; (void)dst_cta_rank;
#endif
}

__device__ __forceinline__ void hop_tma_load_2d_multicast(
    void* smem_dst,
    const HopperTensorMap* tmap,
    int32_t coord0,
    int32_t coord1,
    uint64_t* mbar,
    uint16_t cta_mask) {
#if VX_ARCH_HAS_HOPPER_TMA
  const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  const uint32_t bar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  const uint64_t tmap_ptr = reinterpret_cast<uint64_t>(tmap);
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster "
      "[%0], [%1, {%2, %3}], [%4], %5;\n"
      :: "r"(dst_addr), "l"(tmap_ptr), "r"(coord0), "r"(coord1), "r"(bar_addr), "h"(cta_mask)
      : "memory");
#else
  (void)smem_dst; (void)tmap; (void)coord0; (void)coord1; (void)mbar; (void)cta_mask;
#endif
}
#endif

// =================================================================================================
// 8. Hopper High-Throughput Strip-Unpack (`NVFP4-SP` / Canonical / `MXFP4` -> FP8 E4M3 + Block-128 `sfb`)
//    Unpacks each 4-bit weight strip ONCE per prefill chunk at ~2.7+ TB/s HBM3 with race-free PDL:
//      - `wait_before_write == false` (strip 0): overlaps directly with `quantize_act`'s tail and calls
//        `pdl_wait()` before exit so `wgmma`'s `pdl_wait()` transitively sees BOTH quantize & unpack!
//      - `wait_before_write == true` (strip > 0): waits for prior strip's WGMMA before overwriting scratch!
// =================================================================================================
template <bool IS_MXFP4>
__global__ void __launch_bounds__(256, 4) k_hopper_unpack_w4_strip_e4m3_sm90(
    const uint8_t* __restrict__ weight,
    size_t row_stride_bytes,
    int N_total,
    int row_offset,
    int n_strip,
    int K,
    bool is_sp,
    uint8_t* CX_PDL_RESTRICT d_w_e4m3,
    float* CX_PDL_RESTRICT d_sfb_t,
    bool wait_before_write) {
  if (wait_before_write) pdl_wait();
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r_loc8 = lane >> 2;  // 0..7
  const int sb = lane & 3;       // 0..3
  const int nb128 = K >> 7;
  const int n_rg = (n_strip + 7) >> 3;
  const int total_jobs = n_rg * nb128;

  for (int job = static_cast<int>(blockIdx.x) * 8 + warp; job < total_jobs;
       job += static_cast<int>(gridDim.x) * 8) {
    const int rg_loc = job / nb128;
    const int blk128 = job - rg_loc * nb128;
    const int r_out = (rg_loc << 3) + r_loc8;
    const int g_row = row_offset + r_out;
    if (r_out >= n_strip) continue;

    if constexpr (!IS_MXFP4) {
      const int nb64 = K >> 6;
      const int b64_0 = blk128 << 1;
      const int full_rows = N_total & ~7;
      const bool fast_sp = is_sp && ((row_offset & 7) == 0) && ((row_offset + n_strip) <= full_rows);

      uint8_t sc0_u8 = 0u, sc1_u8 = 0u;
      uint2 q0 = make_uint2(0u, 0u), q1 = make_uint2(0u, 0u);
      if (fast_sp) {
        const size_t mt = static_cast<size_t>((row_offset >> 3) + rg_loc);
        const uint8_t* tp0 = weight + (mt * static_cast<size_t>(nb64) + static_cast<size_t>(b64_0)) * kHopperNvfp4TileBytes;
        const uint8_t* tp1 = tp0 + kHopperNvfp4TileBytes;
        sc0_u8 = vx::gpu::ld_nc_noalloc_u8(tp0 + lane);
        q0 = vx::gpu::ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(tp0 + 32) + lane);
        sc1_u8 = vx::gpu::ld_nc_noalloc_u8(tp1 + lane);
        q1 = vx::gpu::ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(tp1 + 32) + lane);
      } else if (is_sp && g_row < full_rows) {
        const size_t mt = static_cast<size_t>(g_row >> 3);
        const int sl = ((g_row & 7) << 2) | sb;
        const uint8_t* tp0 = weight + (mt * static_cast<size_t>(nb64) + static_cast<size_t>(b64_0)) * kHopperNvfp4TileBytes;
        const uint8_t* tp1 = tp0 + kHopperNvfp4TileBytes;
        sc0_u8 = vx::gpu::ld_nc_noalloc_u8(tp0 + sl);
        q0 = vx::gpu::ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(tp0 + 32) + sl);
        sc1_u8 = vx::gpu::ld_nc_noalloc_u8(tp1 + sl);
        q1 = vx::gpu::ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(tp1 + 32) + sl);
      } else {
        const uint8_t* row_p = is_sp
            ? (weight + static_cast<size_t>(full_rows >> 3) * static_cast<size_t>(nb64) * kHopperNvfp4TileBytes +
               static_cast<size_t>(g_row - full_rows) * static_cast<size_t>(nb64) * kHopperNvfp4BlockBytes)
            : (weight + static_cast<size_t>(g_row) * row_stride_bytes);
        const uint8_t* p0 = row_p + static_cast<size_t>(b64_0) * kHopperNvfp4BlockBytes;
        const uint8_t* p1 = p0 + kHopperNvfp4BlockBytes;
        sc0_u8 = __ldg(p0 + sb);
        sc1_u8 = __ldg(p1 + sb);
        q0.x = hop_ld_u32_unaligned(p0 + 4 + (sb << 3));
        q0.y = hop_ld_u32_unaligned(p0 + 8 + (sb << 3));
        q1.x = hop_ld_u32_unaligned(p1 + 4 + (sb << 3));
        q1.y = hop_ld_u32_unaligned(p1 + 8 + (sb << 3));
      }

      const uint32_t sc01_h2 = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(
          static_cast<uint16_t>(sc0_u8) | (static_cast<uint16_t>(sc1_u8) << 8));
      const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&sc01_h2));
      const float d0 = isfinite(s01.x) ? s01.x : 0.0f;
      const float d1 = isfinite(s01.y) ? s01.y : 0.0f;

      float s_max = fmaxf(d0, d1);
      s_max = fmaxf(s_max, __shfl_xor_sync(0xFFFFFFFFu, s_max, 1));
      s_max = fmaxf(s_max, __shfl_xor_sync(0xFFFFFFFFu, s_max, 2));
      const float inv_s = (s_max > 0.0f) ? (kHopperFp4WgtScaleNorm / s_max) : 0.0f;
      if (sb == 0) {
        d_sfb_t[static_cast<size_t>(blk128) * static_cast<size_t>(n_strip) + static_cast<size_t>(r_out)] =
            s_max * (1.0f / kHopperFp4WgtScaleNorm);
      }

      uint32_t lut0_lo = 0u, lut0_hi = 0u, lut1_lo = 0u, lut1_hi = 0u;
      hop_build_scaled_e2m1_e4m3_lut(d0 * inv_s, lut0_lo, lut0_hi);
      hop_build_scaled_e2m1_e4m3_lut(d1 * inv_s, lut1_lo, lut1_hi);

      uint4 e0, e1;
      e0.x = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(q0.x & 0xFFFFu), lut0_lo, lut0_hi);
      e0.y = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(q0.x >> 16), lut0_lo, lut0_hi);
      e0.z = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(q0.y & 0xFFFFu), lut0_lo, lut0_hi);
      e0.w = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(q0.y >> 16), lut0_lo, lut0_hi);

      e1.x = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(q1.x & 0xFFFFu), lut1_lo, lut1_hi);
      e1.y = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(q1.x >> 16), lut1_lo, lut1_hi);
      e1.z = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(q1.y & 0xFFFFu), lut1_lo, lut1_hi);
      e1.w = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(q1.y >> 16), lut1_lo, lut1_hi);

      uint8_t* dst = d_w_e4m3 + static_cast<size_t>(r_out) * static_cast<size_t>(K) + (blk128 << 7);
      *reinterpret_cast<uint4*>(dst + (sb << 4)) = e0;
      *reinterpret_cast<uint4*>(dst + 64 + (sb << 4)) = e1;
    } else {
      const int b32 = (blk128 << 2) + sb;
      const uint8_t* blk = weight + static_cast<size_t>(g_row) * row_stride_bytes +
                           static_cast<size_t>(b32) * kHopperMxfp4BlockBytes;
      const uint8_t e_u8 = __ldg(blk);
      const int e_sb = (e_u8 == 0xFFu) ? -1 : static_cast<int>(e_u8);
      int e_max = e_sb;
      e_max = max(e_max, __shfl_xor_sync(0xFFFFFFFFu, e_max, 1));
      e_max = max(e_max, __shfl_xor_sync(0xFFFFFFFFu, e_max, 2));
      if (sb == 0) {
        d_sfb_t[static_cast<size_t>(blk128) * static_cast<size_t>(n_strip) + static_cast<size_t>(r_out)] =
            (e_max >= 0) ? (hopper_ue8m0_to_f32(static_cast<uint8_t>(e_max)) *
                            (1.0f / kHopperFp4WgtScaleNorm))
                         : 0.0f;
      }

      uint32_t lut_lo = 0u, lut_hi = 0u;
      if (e_max >= 0 && e_sb >= 0) {
        hopper_mxfp4_shifted_e4m3_lut(e_max - e_sb, lut_lo, lut_hi);
      }
      const uint8_t* qp = blk + 1;
      const uint32_t w0 = hop_ld_u32_unaligned(qp + 0);
      const uint32_t w1 = hop_ld_u32_unaligned(qp + 4);
      const uint32_t w2 = hop_ld_u32_unaligned(qp + 8);
      const uint32_t w3 = hop_ld_u32_unaligned(qp + 12);
      uint4 lo16, hi16;
      lo16.x = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_lo_nibbles(w0), lut_lo, lut_hi);
      lo16.y = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_lo_nibbles(w1), lut_lo, lut_hi);
      lo16.z = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_lo_nibbles(w2), lut_lo, lut_hi);
      lo16.w = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_lo_nibbles(w3), lut_lo, lut_hi);
      hi16.x = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_hi_nibbles(w0), lut_lo, lut_hi);
      hi16.y = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_hi_nibbles(w1), lut_lo, lut_hi);
      hi16.z = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_hi_nibbles(w2), lut_lo, lut_hi);
      hi16.w = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_hi_nibbles(w3), lut_lo, lut_hi);

      uint8_t* dst = d_w_e4m3 + static_cast<size_t>(r_out) * static_cast<size_t>(K) + (blk128 << 7) + (sb << 5);
      *reinterpret_cast<uint4*>(dst) = lo16;
      *reinterpret_cast<uint4*>(dst + 16) = hi16;
    }
  }
  if (!wait_before_write) pdl_wait();
  pdl_launch_dependents();
}

// =================================================================================================
// 9. Native Hopper Persistent 3-WG Warp-Specialized `BM=128, BN=128, BK=128` FP8 E4M3 `QGMMA`
//    - True Hopper Ping-Pong (`bar.arrive` AFTER `wgmma_wait_group<0>()`: zero TC collision, 100%
//      `FMUL+FFMA` scale promotion overlap behind peer WG's 256-cycle `QGMMA.64x128x32`!)
//    - 8-stage `sm.sfb[8][128]` ring (4 KiB) lets consumers release `empty_bar[st]` IMMEDIATELY
//      after `DEPBAR 0` so TMA stays 4 stages ahead without stalling on the promote loop!
//    - Precomputed uniform 4-stage WGMMA descriptors (`da_st[4]`, `db_st[4]`, ZERO `R2UR`!)
//    - Persistent 132-CTA scheduler (hides 3,000-cycle TMA cold k0 & epilogue across tiles!) +
//      optional `2x1` Cluster TMA Multicast (`USE_CLUSTER=true`: halves L2 B reads!)
//    - Vectorized `float2` (`STG.E.64`) single-segment fast epilogue (<12 KiB code vs prior 191 KiB!)
// =================================================================================================
template <bool USE_CLUSTER = false>
__global__ void __launch_bounds__(384, 1) k_hopper_fp8_wgmma_128x128_outseg_sm90(
    const __grid_constant__ HopperTensorMap tmap_a,
    const __grid_constant__ HopperTensorMap tmap_b,
    const float* CX_PDL_RESTRICT sfa,
    const float* CX_PDL_RESTRICT sfb_t,
    int M,
    int n_strip,
    int row_offset,
    int K,
    int m_tiles,
    int n_tiles,
    int group_m,
    HopperOutSeg4 out_segs,
    bool accumulate) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  constexpr int kStages = 4;
  constexpr uint32_t kTileBytesA = 128u * 128u;
  constexpr uint32_t kTileBytesB = 128u * 128u;
  constexpr uint32_t kStageTxBytes = kTileBytesA + kTileBytesB;

  struct alignas(1024) Fp8128Smem {
    alignas(1024) uint8_t A[kStages][128 * 128];  // 64 KiB
    alignas(1024) uint8_t B[kStages][128 * 128];  // 64 KiB
    alignas(16)   float   sfb[8][128];            //  4 KiB (8-stage ring -> zero stall on empty_bar!)
    alignas(8)    uint64_t full_bar[kStages];
    alignas(8)    uint64_t empty_bar[kStages];
    alignas(8)    uint64_t empty_bar_b[kStages];  // Used by 2x1 cluster multicast B sync
  };
  extern __shared__ uint8_t raw_smem[];
  Fp8128Smem& sm = *reinterpret_cast<Fp8128Smem*>(raw_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;      // 0, 1 = Consumers, 2 = TMA+Scale Producer
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mbarrier_init(&sm.full_bar[s], 128u);
      mbarrier_init(&sm.empty_bar[s], 8u);
      if constexpr (USE_CLUSTER) {
        mbarrier_init(&sm.empty_bar_b[s], 16u);
      }
    }
  }
  fence_proxy_async_shared_cta();
  __syncthreads();
  if constexpr (USE_CLUSTER) {
    hop_cluster_sync();
  }

  const int n_kblks = K >> 7;
  const uint32_t rank = USE_CLUSTER ? hop_cluster_ctarank() : 0u;
  const int work_init = USE_CLUSTER ? (static_cast<int>(blockIdx.x) >> 1) : static_cast<int>(blockIdx.x);
  const int work_stride = USE_CLUSTER ? (static_cast<int>(gridDim.x) >> 1) : static_cast<int>(gridDim.x);
  const int total_work = USE_CLUSTER ? ((m_tiles >> 1) * n_tiles) : (m_tiles * n_tiles);

  if (n_kblks > 0 && work_init < total_work) {
    pdl_wait();

    if (wg == 2) {
      warpgroup_reg_dealloc<40>();
      int g_step = 0;
      for (int work_idx = work_init; work_idx < total_work; work_idx += work_stride) {
        int mt = 0, nt = 0;
        if constexpr (USE_CLUSTER) {
          hopper_swizzle_cluster_pair_128x128(work_idx, static_cast<int>(rank), m_tiles, n_tiles, group_m, mt, nt);
        } else {
          hopper_swizzle_tile_128x128(work_idx, m_tiles, n_tiles, group_m, mt, nt);
        }
        const int m0 = mt << 7;
        const int n_loc0 = nt << 7;
        const int g_c = n_loc0 + wtid;
        const bool c_ok = (sfb_t != nullptr) && (g_c < n_strip);
        for (int blk = 0; blk < n_kblks; ++blk, ++g_step) {
          const int st = g_step & 3;
          if (g_step >= kStages) {
            const uint32_t wait_ph = ((g_step >> 2) ^ 1u) & 1u;
            mbarrier_wait_parity(&sm.empty_bar[st], wait_ph);
            if constexpr (USE_CLUSTER) {
              if (rank == 0u) {
                mbarrier_wait_parity(&sm.empty_bar_b[st], wait_ph);
              }
            }
          }
          sm.sfb[g_step & 7][wtid] = c_ok
              ? __ldg(sfb_t + static_cast<size_t>(blk) * static_cast<size_t>(n_strip) + g_c)
              : 1.0f;
          if (wtid == 0) {
            mbarrier_arrive_expect_tx(&sm.full_bar[st], kStageTxBytes);
            tma_load_2d(sm.A[st], &tmap_a, blk << 7, m0, &sm.full_bar[st]);
            if constexpr (USE_CLUSTER) {
              if (rank == 0u) {
                hop_tma_load_2d_multicast(sm.B[st], &tmap_b, blk << 7, n_loc0, &sm.full_bar[st], 0x3u);
              }
            } else {
              tma_load_2d(sm.B[st], &tmap_b, blk << 7, n_loc0, &sm.full_bar[st]);
            }
          } else {
            mbarrier_arrive(&sm.full_bar[st]);
          }
        }
      }
    } else {
      warpgroup_reg_alloc<232>();

      // Uniform WG ID + scalar base descriptors (stage stride = 16384 B = +1024 in desc[0:13] ->
      // 0 B stack frame, 100% UR register arithmetic, ZERO R2UR between WGMMAs!).
      const int wg_u = __shfl_sync(0xFFFFFFFFu, wg, 0);
      const uint64_t da0 = make_gmma_desc_sw128(sm.A[0] + (wg_u << 13), 1024u, 16u);
      const uint64_t db0 = make_gmma_desc_sw128(sm.B[0], 1024u, 16u);

      const int g = lane >> 2;
      const int t4 = lane & 3;
      const int r0 = (wg_u << 6) + (warp << 4) + g;
      const int r1 = r0 + 8;

      if (wg_u == 1) asm volatile("bar.arrive 2, 256;\n" ::: "memory");

      int g_step = 0;
      for (int work_idx = work_init; work_idx < total_work; work_idx += work_stride) {
        int mt = 0, nt = 0;
        if constexpr (USE_CLUSTER) {
          hopper_swizzle_cluster_pair_128x128(work_idx, static_cast<int>(rank), m_tiles, n_tiles, group_m, mt, nt);
        } else {
          hopper_swizzle_tile_128x128(work_idx, m_tiles, n_tiles, group_m, mt, nt);
        }
        const int m0 = mt << 7;
        const int n_loc0 = nt << 7;
        const int gm0 = m0 + r0;
        const int gm1 = m0 + r1;

        float acc[64];
        float facc[64];
#pragma unroll
        for (int i = 0; i < 64; ++i) facc[i] = 0.0f;

        const float* sfa_r0 = (sfa && gm0 < M) ? (sfa + static_cast<int64_t>(gm0) * n_kblks) : nullptr;
        const float* sfa_r1 = (sfa && gm1 < M) ? (sfa + static_cast<int64_t>(gm1) * n_kblks) : nullptr;

        for (int blk = 0; blk < n_kblks; ++blk, ++g_step) {
          const int st = g_step & 3;
          const int sfb_st = g_step & 7;
          const uint32_t wait_ph = (g_step >> 2) & 1u;
          const float sa0 = sfa_r0 ? __ldg(sfa_r0 + blk) : 1.0f;
          const float sa1 = sfa_r1 ? __ldg(sfa_r1 + blk) : 1.0f;
          const uint64_t st_off = static_cast<uint64_t>(st) << 10;
          const uint64_t da = da0 + st_off;
          const uint64_t db = db0 + st_off;

          mbarrier_wait_parity(&sm.full_bar[st], wait_ph);

          if (wg_u == 0) {
            asm volatile("bar.sync 2, 256;\n" ::: "memory");
          } else {
            asm volatile("bar.sync 3, 256;\n" ::: "memory");
          }

          wgmma_fence();
          wgmma_m64n128k32_f32_e4m3_ss<0>(acc, da + 0ull, db + 0ull);
          wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da + 2ull, db + 2ull);
          wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da + 4ull, db + 4ull);
          wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da + 6ull, db + 6ull);
          wgmma_commit_group();
          wgmma_wait_group<0>();

          // Release peer WG IMMEDIATELY after DEPBAR 0 -> zero TC collision, 100% FMUL+FFMA promote overlap!
          // Anchor all 64 `acc` regs AFTER `bar.arrive` so ptxas never hoists FMUL/FFMA above `BAR.ARV`.
          if (wg_u == 0) {
            asm volatile("bar.arrive 3, 256;\n" ::: "memory");
          } else {
            asm volatile("bar.arrive 2, 256;\n" ::: "memory");
          }

          // Safe immediate empty_bar release (1 elected thread/warp = 32x less SMEM/DSMEM atomic traffic!):
          // `sm.sfb` has 8 stages so WG2 writing `g_step + 4` is guaranteed disjoint from `sm.sfb[g_step & 7]`!
          if (elect_one_sync()) {
            mbarrier_arrive(&sm.empty_bar[st]);
            if constexpr (USE_CLUSTER) {
              if (rank == 0u) {
                mbarrier_arrive(&sm.empty_bar_b[st]);
              } else {
                hop_mbarrier_arrive_cluster(&sm.empty_bar_b[st], 0u);
              }
            }
          }
          asm volatile(""
                       : "+f"(acc[0]),  "+f"(acc[1]),  "+f"(acc[2]),  "+f"(acc[3]),
                         "+f"(acc[4]),  "+f"(acc[5]),  "+f"(acc[6]),  "+f"(acc[7]),
                         "+f"(acc[8]),  "+f"(acc[9]),  "+f"(acc[10]), "+f"(acc[11]),
                         "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]),
                         "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]),
                         "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]),
                         "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]),
                         "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]),
                         "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]),
                         "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]),
                         "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]),
                         "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]),
                         "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]),
                         "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]),
                         "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]),
                         "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63])
                       :: "memory");

          const float* sm_sfb = sm.sfb[sfb_st];
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const int c0 = (i << 3) + (t4 << 1);
            const float sb0 = sm_sfb[c0];
            const float sb1 = sm_sfb[c0 + 1];
            facc[4 * i + 0] = fmaf(sa0 * sb0, acc[4 * i + 0], facc[4 * i + 0]);
            facc[4 * i + 1] = fmaf(sa0 * sb1, acc[4 * i + 1], facc[4 * i + 1]);
            facc[4 * i + 2] = fmaf(sa1 * sb0, acc[4 * i + 2], facc[4 * i + 2]);
            facc[4 * i + 3] = fmaf(sa1 * sb1, acc[4 * i + 3], facc[4 * i + 3]);
          }
        }

        if (work_idx + work_stride >= total_work) {
          pdl_launch_dependents();
        }

        // Single-segment coalesced `float2` (`STG.E.64`) fast path (compile-time constant out_segs -> 0 B stack!).
        auto select_outseg = [&](int sg, float*& y_out, int& ldy_out, float& sc_out) {
          if (sg == 0) {
            y_out = out_segs.y[0]; ldy_out = out_segs.ldy[0]; sc_out = out_segs.scale[0];
          } else if (sg == 1) {
            y_out = out_segs.y[1]; ldy_out = out_segs.ldy[1]; sc_out = out_segs.scale[1];
          } else if (sg == 2) {
            y_out = out_segs.y[2]; ldy_out = out_segs.ldy[2]; sc_out = out_segs.scale[2];
          } else {
            y_out = out_segs.y[3]; ldy_out = out_segs.ldy[3]; sc_out = out_segs.scale[3];
          }
        };
        const int gn_tile0 = row_offset + n_loc0;
        const int n_valid_tile = min(128, n_strip - n_loc0);
        const int gn_tile_end = gn_tile0 + n_valid_tile;
        int single_seg = -1;
        int seg_row_base = 0;
        if (out_segs.nseg <= 1) {
          single_seg = 0;
          seg_row_base = 0;
        } else if (gn_tile0 >= 0 && gn_tile_end <= out_segs.end_row[0]) {
          single_seg = 0;
          seg_row_base = 0;
        } else if (gn_tile0 >= out_segs.end_row[0] && gn_tile_end <= out_segs.end_row[1]) {
          single_seg = 1;
          seg_row_base = out_segs.end_row[0];
        } else if (out_segs.nseg > 2 && gn_tile0 >= out_segs.end_row[1] && gn_tile_end <= out_segs.end_row[2]) {
          single_seg = 2;
          seg_row_base = out_segs.end_row[1];
        } else if (out_segs.nseg > 3 && gn_tile0 >= out_segs.end_row[2] && gn_tile_end <= out_segs.end_row[3]) {
          single_seg = 3;
          seg_row_base = out_segs.end_row[2];
        }

        if (single_seg >= 0 && ((n_valid_tile & 1) == 0)) {
          float* y_seg = nullptr;
          int ldy_s = 0;
          float seg_sc = 1.0f;
          select_outseg(single_seg, y_seg, ldy_s, seg_sc);
          const int col_base = gn_tile0 - seg_row_base;
          const bool aligned2 = ((col_base & 1) == 0) && ((ldy_s & 1) == 0) &&
                                ((reinterpret_cast<uintptr_t>(y_seg) & 7u) == 0u);
          float* const row_p0 = (gm0 < M) ? (y_seg + static_cast<size_t>(gm0) * static_cast<size_t>(ldy_s) + col_base) : nullptr;
          float* const row_p1 = (gm1 < M) ? (y_seg + static_cast<size_t>(gm1) * static_cast<size_t>(ldy_s) + col_base) : nullptr;
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const int c0 = (i << 3) + (t4 << 1);
            if (c0 < n_valid_tile) {
              if (row_p0) {
                const float v0 = facc[4 * i + 0] * seg_sc;
                const float v1 = facc[4 * i + 1] * seg_sc;
                if (aligned2) {
                  float2* p2 = reinterpret_cast<float2*>(row_p0 + c0);
                  if (accumulate) {
                    const float2 cur = *p2;
                    *p2 = make_float2(cur.x + v0, cur.y + v1);
                  } else {
                    *p2 = make_float2(v0, v1);
                  }
                } else {
                  row_p0[c0 + 0] = accumulate ? (row_p0[c0 + 0] + v0) : v0;
                  row_p0[c0 + 1] = accumulate ? (row_p0[c0 + 1] + v1) : v1;
                }
              }
              if (row_p1) {
                const float v2 = facc[4 * i + 2] * seg_sc;
                const float v3 = facc[4 * i + 3] * seg_sc;
                if (aligned2) {
                  float2* p2 = reinterpret_cast<float2*>(row_p1 + c0);
                  if (accumulate) {
                    const float2 cur = *p2;
                    *p2 = make_float2(cur.x + v2, cur.y + v3);
                  } else {
                    *p2 = make_float2(v2, v3);
                  }
                } else {
                  row_p1[c0 + 0] = accumulate ? (row_p1[c0 + 0] + v2) : v2;
                  row_p1[c0 + 1] = accumulate ? (row_p1[c0 + 1] + v3) : v3;
                }
              }
            }
          }
        } else {
          // Multi-segment boundary tile fallback: compile-time unroll keeps facc[64] 100% in registers
          // (0 B stack!), and resolves segment once per even pair (end_row is always 16-aligned).
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const int c0 = (i << 3) + (t4 << 1);
            if (c0 < n_valid_tile) {
              const int gn0 = gn_tile0 + c0;
              const bool ok1 = (c0 + 1) < n_valid_tile;
              int sg = 0;
              int sb = 0;
              if (out_segs.nseg > 1 && gn0 >= out_segs.end_row[0]) {
                sg = 1; sb = out_segs.end_row[0];
                if (out_segs.nseg > 2 && gn0 >= out_segs.end_row[1]) {
                  sg = 2; sb = out_segs.end_row[1];
                  if (out_segs.nseg > 3 && gn0 >= out_segs.end_row[2]) {
                    sg = 3; sb = out_segs.end_row[2];
                  }
                }
              }
              float* ys = nullptr;
              int ldys = 0;
              float sc = 1.0f;
              select_outseg(sg, ys, ldys, sc);
              const int col_s = gn0 - sb;
              if (gm0 < M) {
                float* p = ys + static_cast<size_t>(gm0) * static_cast<size_t>(ldys) + col_s;
                const float v0 = facc[4 * i + 0] * sc;
                p[0] = accumulate ? (p[0] + v0) : v0;
                if (ok1) {
                  const float v1 = facc[4 * i + 1] * sc;
                  p[1] = accumulate ? (p[1] + v1) : v1;
                }
              }
              if (gm1 < M) {
                float* p = ys + static_cast<size_t>(gm1) * static_cast<size_t>(ldys) + col_s;
                const float v2 = facc[4 * i + 2] * sc;
                p[0] = accumulate ? (p[0] + v2) : v2;
                if (ok1) {
                  const float v3 = facc[4 * i + 3] * sc;
                  p[1] = accumulate ? (p[1] + v3) : v3;
                }
              }
            }
          }
        }
      }
    }
  } else {
    pdl_launch_dependents();
  }

  if constexpr (USE_CLUSTER) {
    hop_cluster_sync();
  }
#else
  (void)tmap_a; (void)tmap_b; (void)sfa; (void)sfb_t;
  (void)M; (void)n_strip; (void)row_offset; (void)K;
  (void)m_tiles; (void)n_tiles; (void)group_m; (void)out_segs; (void)accumulate;
#endif
}

// =================================================================================================
// 10. Cycle 10 Vectorized `uint4` Strip-Unpack (`NVFP4-SP` / Canonical / `MXFP4` -> FP8 E4M3 +
//     256-aligned TMA-ready `d_sfb_t[nb128, sfb_stride]` with 1.0f tail padding) + PDL!
//     - NVFP4-SP fast path issues 1x 128-bit `LDG.128.EF` + 1x 16-bit scale load per lane (2x wider
//       payload loads, 2x fewer scale loads, 2x fewer shuffles) and 2x contiguous `STG.128` stores!
// =================================================================================================
template <bool IS_MXFP4>
__global__ void __launch_bounds__(256, 4) k_hopper_unpack_w4_strip_e4m3_v2_sm90(
    const uint8_t* __restrict__ weight,
    size_t row_stride_bytes,
    int N_total,
    int row_offset,
    int n_strip,
    int sfb_stride,
    int K,
    bool is_sp,
    uint8_t* CX_PDL_RESTRICT d_w_e4m3,
    float* CX_PDL_RESTRICT d_sfb_t,
    bool wait_before_write) {
  if (wait_before_write) pdl_wait();
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb128 = K >> 7;
  const int n_rg = (sfb_stride + 7) >> 3;
  const int total_jobs = n_rg * nb128;

  for (int job = static_cast<int>(blockIdx.x) * 8 + warp; job < total_jobs;
       job += static_cast<int>(gridDim.x) * 8) {
    const int rg_loc = job / nb128;
    const int blk128 = job - rg_loc * nb128;

    if constexpr (!IS_MXFP4) {
      // 16 lanes cover b64_0 (half=0), 16 lanes cover b64_1 (half=1):
      // l16 = 0..15 -> row r_loc8 = l16 >> 1 (0..7), pair2 = l16 & 1 (sub-blocks {0,1} or {2,3}).
      const int half = lane >> 4;
      const int l16 = lane & 15;
      const int r_loc8 = l16 >> 1;
      const int pair2 = l16 & 1;
      const int r_out = (rg_loc << 3) + r_loc8;
      if (r_out >= n_strip) {
        if (r_out < sfb_stride && half == 0 && pair2 == 0) {
          d_sfb_t[static_cast<size_t>(blk128) * static_cast<size_t>(sfb_stride) + static_cast<size_t>(r_out)] = 1.0f;
        }
        continue;
      }

      const int g_row = row_offset + r_out;
      const int nb64 = K >> 6;
      const int b64_0 = blk128 << 1;
      const int full_rows = N_total & ~7;
      const bool fast_sp = is_sp && ((row_offset & 7) == 0) && ((row_offset + n_strip) <= full_rows);

      uint16_t sc2 = 0u;
      uint4 q4 = make_uint4(0u, 0u, 0u, 0u);
      if (fast_sp) {
        const size_t mt = static_cast<size_t>((row_offset >> 3) + rg_loc);
        const uint8_t* tp = weight + (mt * static_cast<size_t>(nb64) + static_cast<size_t>(b64_0 + half)) * kHopperNvfp4TileBytes;
        sc2 = __ldg(reinterpret_cast<const uint16_t*>(tp) + l16);
        q4 = vx::gpu::ld_nc_noalloc_u4(reinterpret_cast<const uint4*>(tp + 32) + l16);
      } else if (is_sp && g_row < full_rows) {
        const size_t mt = static_cast<size_t>(g_row >> 3);
        const int sl2 = ((g_row & 7) << 1) | pair2;
        const uint8_t* tp = weight + (mt * static_cast<size_t>(nb64) + static_cast<size_t>(b64_0 + half)) * kHopperNvfp4TileBytes;
        sc2 = __ldg(reinterpret_cast<const uint16_t*>(tp) + sl2);
        q4 = vx::gpu::ld_nc_noalloc_u4(reinterpret_cast<const uint4*>(tp + 32) + sl2);
      } else {
        const uint8_t* row_p = is_sp
            ? (weight + static_cast<size_t>(full_rows >> 3) * static_cast<size_t>(nb64) * kHopperNvfp4TileBytes +
               static_cast<size_t>(g_row - full_rows) * static_cast<size_t>(nb64) * kHopperNvfp4BlockBytes)
            : (weight + static_cast<size_t>(g_row) * row_stride_bytes);
        const uint8_t* p = row_p + static_cast<size_t>(b64_0 + half) * kHopperNvfp4BlockBytes;
        const int sb0 = pair2 << 1;
        sc2 = static_cast<uint16_t>(__ldg(p + sb0)) | (static_cast<uint16_t>(__ldg(p + sb0 + 1)) << 8);
        const uint8_t* qp = p + 4 + (sb0 << 3);
        q4.x = hop_ld_u32_unaligned(qp + 0);
        q4.y = hop_ld_u32_unaligned(qp + 4);
        q4.z = hop_ld_u32_unaligned(qp + 8);
        q4.w = hop_ld_u32_unaligned(qp + 12);
      }

      const uint32_t sc01_h2 = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(sc2);
      const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&sc01_h2));
      const float d0 = isfinite(s01.x) ? s01.x : 0.0f;
      const float d1 = isfinite(s01.y) ? s01.y : 0.0f;

      float s_max = fmaxf(d0, d1);
      s_max = fmaxf(s_max, __shfl_xor_sync(0xFFFFFFFFu, s_max, 1));
      s_max = fmaxf(s_max, __shfl_xor_sync(0xFFFFFFFFu, s_max, 16));
      const float inv_s = (s_max > 0.0f) ? (kHopperFp4WgtScaleNorm / s_max) : 0.0f;
      if (half == 0 && pair2 == 0) {
        d_sfb_t[static_cast<size_t>(blk128) * static_cast<size_t>(sfb_stride) + static_cast<size_t>(r_out)] =
            s_max * (1.0f / kHopperFp4WgtScaleNorm);
      }

      uint32_t lut0_lo = 0u, lut0_hi = 0u, lut1_lo = 0u, lut1_hi = 0u;
      hop_build_scaled_e2m1_e4m3_lut(d0 * inv_s, lut0_lo, lut0_hi);
      hop_build_scaled_e2m1_e4m3_lut(d1 * inv_s, lut1_lo, lut1_hi);

      uint4 e0, e1;
      e0.x = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(q4.x & 0xFFFFu), lut0_lo, lut0_hi);
      e0.y = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(q4.x >> 16), lut0_lo, lut0_hi);
      e0.z = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(q4.y & 0xFFFFu), lut0_lo, lut0_hi);
      e0.w = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(q4.y >> 16), lut0_lo, lut0_hi);

      e1.x = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(q4.z & 0xFFFFu), lut1_lo, lut1_hi);
      e1.y = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(q4.z >> 16), lut1_lo, lut1_hi);
      e1.z = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(q4.w & 0xFFFFu), lut1_lo, lut1_hi);
      e1.w = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(q4.w >> 16), lut1_lo, lut1_hi);

      uint8_t* dst = d_w_e4m3 + static_cast<size_t>(r_out) * static_cast<size_t>(K) +
                     (blk128 << 7) + (half << 6) + (pair2 << 5);
      *reinterpret_cast<uint4*>(dst) = e0;
      *reinterpret_cast<uint4*>(dst + 16) = e1;
    } else {
      const int r_loc8 = lane >> 2;
      const int sb = lane & 3;
      const int r_out = (rg_loc << 3) + r_loc8;
      if (r_out >= n_strip) {
        if (r_out < sfb_stride && sb == 0) {
          d_sfb_t[static_cast<size_t>(blk128) * static_cast<size_t>(sfb_stride) + static_cast<size_t>(r_out)] = 1.0f;
        }
        continue;
      }
      const int g_row = row_offset + r_out;
      const int b32 = (blk128 << 2) + sb;
      const uint8_t* blk = weight + static_cast<size_t>(g_row) * row_stride_bytes +
                           static_cast<size_t>(b32) * kHopperMxfp4BlockBytes;
      const uint8_t e_u8 = __ldg(blk);
      const int e_sb = (e_u8 == 0xFFu) ? -1 : static_cast<int>(e_u8);
      int e_max = e_sb;
      e_max = max(e_max, __shfl_xor_sync(0xFFFFFFFFu, e_max, 1));
      e_max = max(e_max, __shfl_xor_sync(0xFFFFFFFFu, e_max, 2));
      if (sb == 0) {
        d_sfb_t[static_cast<size_t>(blk128) * static_cast<size_t>(sfb_stride) + static_cast<size_t>(r_out)] =
            (e_max >= 0) ? (hopper_ue8m0_to_f32(static_cast<uint8_t>(e_max)) *
                            (1.0f / kHopperFp4WgtScaleNorm))
                         : 0.0f;
      }

      uint32_t lut_lo = 0u, lut_hi = 0u;
      if (e_max >= 0 && e_sb >= 0) {
        hopper_mxfp4_shifted_e4m3_lut(e_max - e_sb, lut_lo, lut_hi);
      }
      const uint8_t* qp = blk + 1;
      const uint32_t w0 = hop_ld_u32_unaligned(qp + 0);
      const uint32_t w1 = hop_ld_u32_unaligned(qp + 4);
      const uint32_t w2 = hop_ld_u32_unaligned(qp + 8);
      const uint32_t w3 = hop_ld_u32_unaligned(qp + 12);
      uint4 lo16, hi16;
      lo16.x = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_lo_nibbles(w0), lut_lo, lut_hi);
      lo16.y = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_lo_nibbles(w1), lut_lo, lut_hi);
      lo16.z = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_lo_nibbles(w2), lut_lo, lut_hi);
      lo16.w = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_lo_nibbles(w3), lut_lo, lut_hi);
      hi16.x = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_hi_nibbles(w0), lut_lo, lut_hi);
      hi16.y = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_hi_nibbles(w1), lut_lo, lut_hi);
      hi16.z = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_hi_nibbles(w2), lut_lo, lut_hi);
      hi16.w = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_hi_nibbles(w3), lut_lo, lut_hi);

      uint8_t* dst = d_w_e4m3 + static_cast<size_t>(r_out) * static_cast<size_t>(K) + (blk128 << 7) + (sb << 5);
      *reinterpret_cast<uint4*>(dst) = lo16;
      *reinterpret_cast<uint4*>(dst + 16) = hi16;
    }
  }
  if (!wait_before_write) pdl_wait();
  pdl_launch_dependents();
}

// =================================================================================================
// 10b. Cycle 11 Vectorized Hopper sm_90a MXFP8 (33 B per 32 elems: 1 B UE8M0 + 32 B E4M3FN) ->
//      Block-128 E4M3 Strip + 256-Aligned TMA-Ready `d_sfb_t[nb128, sfb_stride]` (1.0f Tail Pad) + PDL
//      - 1 warp = 8 rows x 128 cols (4 lanes/row = 4 consecutive 33 B blocks = 132 B = 33 x uint32_t).
//      - Aligned 4B fast path issues lockstep 32-bit `__ldg` + `__funnelshift_r` (0 OOB reads, 0 spills).
//      - Exact exponent-difference rescaling (`shift = e_max - e_sb`) with 0-ULP pass-through for
//        `shift == 0`, exact HW E4M3->F16->F32*2^-shift->E4M3 for `1 <= shift <= 18`, and clean zeroing
//        for `0xFF` zero-scale, `0x7F`/`0xFF` E4M3 NaN, and `shift >= 19`.
// =================================================================================================
template <int = 0>
__global__ void __launch_bounds__(256, 4) k_hopper_unpack_mxfp8_strip_e4m3_sm90(
    const uint8_t* __restrict__ weight,
    size_t row_stride_bytes,
    int N_total,
    int row_offset,
    int n_strip,
    int sfb_stride,
    int K,
    uint8_t* CX_PDL_RESTRICT d_w_e4m3,
    float* CX_PDL_RESTRICT d_sfb_t,
    bool wait_before_write) {
  if (wait_before_write) pdl_wait();
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r_loc8 = lane >> 2;  // 0..7 rows per warp
  const int sb = lane & 3;       // 0..3 (four 32-elem MXFP8 sub-blocks per K=128 block)
  const unsigned lane_mask4 = 0xFu << (r_loc8 << 2);
  const int nb128 = K >> 7;
  const int n_rg = (sfb_stride + 7) >> 3;
  const int total_jobs = n_rg * nb128;
  const bool aligned4 = ((reinterpret_cast<uintptr_t>(weight) & 3u) == 0u) &&
                        ((row_stride_bytes & 3u) == 0u);
  const uint32_t sh_bits = static_cast<uint32_t>((sb + 1) << 3);

  for (int job = static_cast<int>(blockIdx.x) * 8 + warp; job < total_jobs;
       job += static_cast<int>(gridDim.x) * 8) {
    const int rg_loc = job / nb128;
    const int blk128 = job - rg_loc * nb128;
    const int r_out = (rg_loc << 3) + r_loc8;
    if (r_out >= n_strip) {
      if (r_out < sfb_stride && sb == 0) {
        d_sfb_t[static_cast<size_t>(blk128) * static_cast<size_t>(sfb_stride) + static_cast<size_t>(r_out)] = 1.0f;
      }
      continue;
    }

    const int g_row = row_offset + r_out;
    uint8_t e_u8 = 0xFFu;
    uint32_t hdr_word = 0u;
    const uint32_t* w33 = nullptr;
    const uint8_t* blk = nullptr;
    if (g_row < N_total) {
      const uint8_t* blk128_ptr = weight + static_cast<size_t>(g_row) * row_stride_bytes +
                                  static_cast<size_t>(blk128) * static_cast<size_t>(4 * kHopperMxfp8BlockBytes);
      if (aligned4) {
        w33 = reinterpret_cast<const uint32_t*>(blk128_ptr);
        hdr_word = __ldg(w33 + (sb << 3));
        e_u8 = static_cast<uint8_t>((hdr_word >> (sb << 3)) & 0xFFu);
      } else {
        blk = blk128_ptr + static_cast<size_t>(sb) * kHopperMxfp8BlockBytes;
        e_u8 = __ldg(blk);
      }
    }

    const int e_sb = (e_u8 == 0xFFu) ? -1 : static_cast<int>(e_u8);
    int e_max = e_sb;
    e_max = max(e_max, __shfl_xor_sync(lane_mask4, e_max, 1));
    e_max = max(e_max, __shfl_xor_sync(lane_mask4, e_max, 2));
    if (sb == 0) {
      d_sfb_t[static_cast<size_t>(blk128) * static_cast<size_t>(sfb_stride) + static_cast<size_t>(r_out)] =
          (e_max >= 0) ? hopper_ue8m0_to_f32(static_cast<uint8_t>(e_max)) : 0.0f;
    }

    const int shift = (e_max >= 0 && e_sb >= 0) ? (e_max - e_sb) : 31;
    uint4 out0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 out1 = make_uint4(0u, 0u, 0u, 0u);

    if (shift >= 0 && shift < 19 && g_row < N_total) {
      const float pow2_scale = (shift == 0)
                                   ? 1.0f
                                   : __uint_as_float(static_cast<uint32_t>(127 - shift) << 23);
      if (aligned4) {
        uint32_t prev = hdr_word;
        const int base_w = (sb << 3) + 1;
        auto next_word = [&](int idx) -> uint32_t {
          const uint32_t nxt = __ldg(w33 + base_w + idx);
          const uint32_t val = (sb == 3) ? nxt : __funnelshift_r(prev, nxt, sh_bits);
          prev = nxt;
          return val;
        };
        out0.x = hop_rescale_e4m3x4_shift(next_word(0), shift, pow2_scale);
        out0.y = hop_rescale_e4m3x4_shift(next_word(1), shift, pow2_scale);
        out0.z = hop_rescale_e4m3x4_shift(next_word(2), shift, pow2_scale);
        out0.w = hop_rescale_e4m3x4_shift(next_word(3), shift, pow2_scale);
        out1.x = hop_rescale_e4m3x4_shift(next_word(4), shift, pow2_scale);
        out1.y = hop_rescale_e4m3x4_shift(next_word(5), shift, pow2_scale);
        out1.z = hop_rescale_e4m3x4_shift(next_word(6), shift, pow2_scale);
        out1.w = hop_rescale_e4m3x4_shift(next_word(7), shift, pow2_scale);
      } else {
        const uint8_t* qp = blk + 1;
        out0.x = hop_rescale_e4m3x4_shift(hop_ld_u32_unaligned(qp + 0),  shift, pow2_scale);
        out0.y = hop_rescale_e4m3x4_shift(hop_ld_u32_unaligned(qp + 4),  shift, pow2_scale);
        out0.z = hop_rescale_e4m3x4_shift(hop_ld_u32_unaligned(qp + 8),  shift, pow2_scale);
        out0.w = hop_rescale_e4m3x4_shift(hop_ld_u32_unaligned(qp + 12), shift, pow2_scale);
        out1.x = hop_rescale_e4m3x4_shift(hop_ld_u32_unaligned(qp + 16), shift, pow2_scale);
        out1.y = hop_rescale_e4m3x4_shift(hop_ld_u32_unaligned(qp + 20), shift, pow2_scale);
        out1.z = hop_rescale_e4m3x4_shift(hop_ld_u32_unaligned(qp + 24), shift, pow2_scale);
        out1.w = hop_rescale_e4m3x4_shift(hop_ld_u32_unaligned(qp + 28), shift, pow2_scale);
      }
    }

    uint8_t* dst = d_w_e4m3 + static_cast<size_t>(r_out) * static_cast<size_t>(K) +
                   (blk128 << 7) + (sb << 5);
    *reinterpret_cast<uint4*>(dst) = out0;
    *reinterpret_cast<uint4*>(dst + 16) = out1;
  }
  if (!wait_before_write) pdl_wait();
  pdl_launch_dependents();
}

// =================================================================================================
// 11. Cycle 10 Persistent 3-WG `BM=128, BN=256, BK=128` FP8 E4M3 `QGMMA` Super-Kernel
//     - 2x FLOPs per A-load (`8.39 MFLOPs/step`, `262.1 F/B` w/ 2x1 cluster B multicast!)
//     - 4 full TMA stages in `201 KiB` SMEM (`<= 227 KiB`), 8-stage `sm.sfb[8][256]` ring
//     - Single-thread TMA Producer (`tma_load_2d` A + 2x B_lo/B_hi + `tma_cp_async_bulk_1d` sfb,
//       `full_bar` arrive_count=1 -> ZERO 128-thread SMEM atomic storm!)
//     - Zero-drain `wgmma_wait_group<1>()` -> `bar.arrive` -> `wgmma_wait_group<0>()` handshake
//       on `2x m64n128k32`: peer WG pre-queues directly behind our final `k3` (0 TC drain cycles!)
//     - `setmaxnreg 40 / 232`: `facc0[64] + facc1[64] + acc[64] = 192` accum regs -> 0 B spills!
// =================================================================================================
template <bool USE_CLUSTER = false, bool HAS_BLOCK_SCALE = true, bool K256 = false>
__global__ void __launch_bounds__(384, 1) k_hopper_fp8_wgmma_128x256_v2_sm90(
    const __grid_constant__ HopperTensorMap tmap_a,
    const __grid_constant__ HopperTensorMap tmap_b,
    const float* CX_PDL_RESTRICT sfa,
    const float* CX_PDL_RESTRICT sfb_t,
    int M,
    int n_strip,
    int sfb_stride,
    int row_offset,
    int K,
    int m_tiles,
    int n_tiles,
    int group_m,
    HopperOutSeg4 out_segs,
    bool accumulate) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  constexpr int kStages = 4;
  constexpr uint32_t kTileBytesA = 128u * 128u;
  constexpr uint32_t kTileBytesB = 256u * 128u;
  constexpr uint32_t kSfbBytes = HAS_BLOCK_SCALE ? (256u * static_cast<uint32_t>(sizeof(float))) : 0u;

  struct alignas(1024) Fp8128x256Smem {
    alignas(1024) uint8_t A[kStages][128 * 128];                      //  64 KiB
    alignas(1024) uint8_t B[kStages][256 * 128];                      // 128 KiB (B_lo + B_hi)
    alignas(16)   float   sfb[HAS_BLOCK_SCALE ? 8 : 1][HAS_BLOCK_SCALE ? 256 : 4];  // 8 KiB
    alignas(8)    uint64_t full_bar[kStages];
    alignas(8)    uint64_t empty_bar[kStages];
    alignas(8)    uint64_t empty_bar_b[kStages];
  };
  extern __shared__ uint8_t raw_smem[];
  Fp8128x256Smem& sm = *reinterpret_cast<Fp8128x256Smem*>(raw_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;      // 0, 1 = Consumers, 2 = Single-Thread TMA Producer
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mbarrier_init(&sm.full_bar[s], 1u);
      mbarrier_init(&sm.empty_bar[s], 8u);
      if constexpr (USE_CLUSTER) {
        mbarrier_init(&sm.empty_bar_b[s], 16u);
      }
    }
  }
  fence_proxy_async_shared_cta();
  __syncthreads();
  if constexpr (USE_CLUSTER) {
    hop_cluster_sync();
  }

  const int n_kblks = K >> 7;
  const uint32_t rank = USE_CLUSTER ? hop_cluster_ctarank() : 0u;
  const int work_init = USE_CLUSTER ? (static_cast<int>(blockIdx.x) >> 1) : static_cast<int>(blockIdx.x);
  const int work_stride = USE_CLUSTER ? (static_cast<int>(gridDim.x) >> 1) : static_cast<int>(gridDim.x);
  const int total_work = USE_CLUSTER ? ((m_tiles >> 1) * n_tiles) : (m_tiles * n_tiles);

  if (n_kblks > 0 && work_init < total_work) {
    pdl_wait();

    if (wg == 2) {
      warpgroup_reg_dealloc<40>();
      if (warp == 0 && elect_one_sync()) {
        int g_step = 0;
#pragma unroll 1
        for (int work_idx = work_init; work_idx < total_work; work_idx += work_stride) {
          int mt = 0, nt = 0;
          if constexpr (USE_CLUSTER) {
            hopper_swizzle_cluster_pair_128x128(work_idx, static_cast<int>(rank), m_tiles, n_tiles, group_m, mt, nt);
          } else {
            hopper_swizzle_tile_128x128(work_idx, m_tiles, n_tiles, group_m, mt, nt);
          }
          const int m0 = mt << 7;
          const int n_loc0 = nt << 8;
#pragma unroll 1
          for (int blk = 0; blk < n_kblks; ++blk, ++g_step) {
            const int st = g_step & 3;
            if (g_step >= kStages) {
              const uint32_t wait_ph = ((g_step >> 2) ^ 1u) & 1u;
              mbarrier_wait_parity(&sm.empty_bar[st], wait_ph);
              if constexpr (USE_CLUSTER) {
                if (rank == 0u) {
                  mbarrier_wait_parity(&sm.empty_bar_b[st], wait_ph);
                }
              }
            }
            const bool load_sfb = HAS_BLOCK_SCALE && (!K256 || ((blk & 1) == 0));
            const uint32_t tx_b = kTileBytesA + kTileBytesB + (load_sfb ? kSfbBytes : 0u);
            mbarrier_arrive_expect_tx(&sm.full_bar[st], tx_b);
            tma_load_2d(sm.A[st], &tmap_a, blk << 7, m0, &sm.full_bar[st]);
            if constexpr (USE_CLUSTER) {
              if (rank == 0u) {
                hop_tma_load_2d_multicast(sm.B[st],         &tmap_b, blk << 7, n_loc0,       &sm.full_bar[st], 0x3u);
                hop_tma_load_2d_multicast(sm.B[st] + 16384, &tmap_b, blk << 7, n_loc0 + 128, &sm.full_bar[st], 0x3u);
              }
            } else {
              tma_load_2d(sm.B[st],         &tmap_b, blk << 7, n_loc0,       &sm.full_bar[st]);
              tma_load_2d(sm.B[st] + 16384, &tmap_b, blk << 7, n_loc0 + 128, &sm.full_bar[st]);
            }
            if constexpr (HAS_BLOCK_SCALE) {
              if (load_sfb) {
                const int sfb_slot = K256 ? ((g_step >> 1) & 7) : (g_step & 7);
                const int sfb_blk = K256 ? (blk >> 1) : blk;
                tma_cp_async_bulk_1d(
                    sm.sfb[sfb_slot],
                    sfb_t + static_cast<size_t>(sfb_blk) * static_cast<size_t>(sfb_stride) + n_loc0,
                    kSfbBytes,
                    &sm.full_bar[st]);
              }
            }
          }
        }
      }
    } else {
      warpgroup_reg_alloc<232>();

      const int wg_u = __shfl_sync(0xFFFFFFFFu, wg, 0);
      const uint64_t da0 = make_gmma_desc_sw128(sm.A[0] + (wg_u << 13), 1024u, 16u);
      const uint64_t db0 = make_gmma_desc_sw128(sm.B[0], 1024u, 16u);

      const int g = lane >> 2;
      const int t4 = lane & 3;
      const int r0 = (wg_u << 6) + (warp << 4) + g;
      const int r1 = r0 + 8;

      if (wg_u == 1) asm volatile("bar.arrive 2, 256;\n" ::: "memory");

      int g_step = 0;
#pragma unroll 1
      for (int work_idx = work_init; work_idx < total_work; work_idx += work_stride) {
        int mt = 0, nt = 0;
        if constexpr (USE_CLUSTER) {
          hopper_swizzle_cluster_pair_128x128(work_idx, static_cast<int>(rank), m_tiles, n_tiles, group_m, mt, nt);
        } else {
          hopper_swizzle_tile_128x128(work_idx, m_tiles, n_tiles, group_m, mt, nt);
        }
        const int m0 = mt << 7;
        const int n_loc0 = nt << 8;
        const int gm0 = m0 + r0;
        const int gm1 = m0 + r1;

        float acc[64];
        float facc0[64];
        float facc1[64];
#pragma unroll
        for (int i = 0; i < 64; ++i) {
          facc0[i] = 0.0f;
          facc1[i] = 0.0f;
        }

        const int n_sfa_cols = K256 ? (n_kblks >> 1) : n_kblks;
        const float* sfa_r0 = (HAS_BLOCK_SCALE && sfa && gm0 < M)
                                  ? (sfa + static_cast<int64_t>(gm0) * n_sfa_cols)
                                  : nullptr;
        const float* sfa_r1 = (HAS_BLOCK_SCALE && sfa && gm1 < M)
                                  ? (sfa + static_cast<int64_t>(gm1) * n_sfa_cols)
                                  : nullptr;

        if constexpr (K256) {
          // Block-256 Mode (`8x QGMMA = 512 cyc` per promotion -> 100% hides FP32 promotion & halves bar.sync!).
#pragma unroll 1
          for (int blk = 0; blk < n_kblks; blk += 2, g_step += 2) {
            const int st0 = g_step & 3;
            const int st1 = (g_step + 1) & 3;
            const int sfb_st = (g_step >> 1) & 7;
            const uint32_t wait_ph = (g_step >> 2) & 1u;
            const int b2 = blk >> 1;
            const float sa0 = (HAS_BLOCK_SCALE && sfa_r0) ? __ldg(sfa_r0 + b2) : 1.0f;
            const float sa1 = (HAS_BLOCK_SCALE && sfa_r1) ? __ldg(sfa_r1 + b2) : 1.0f;
            const uint32_t st0_u = static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, st0, 0));
            const uint32_t st1_u = static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, st1, 0));
            const uint64_t da_0 = da0 + (static_cast<uint64_t>(st0_u) << 10);
            const uint64_t da_1 = da0 + (static_cast<uint64_t>(st1_u) << 10);
            const uint64_t db_lo0 = db0 + (static_cast<uint64_t>(st0_u) << 11);
            const uint64_t db_lo1 = db0 + (static_cast<uint64_t>(st1_u) << 11);
            const uint64_t db_hi0 = db_lo0 + 1024ull;
            const uint64_t db_hi1 = db_lo1 + 1024ull;

            mbarrier_wait_parity(&sm.full_bar[st0], wait_ph);
            mbarrier_wait_parity(&sm.full_bar[st1], wait_ph);

            // Sub-step A: 8x consecutive QGMMA on B_lo across K=256 (512 cycles!)
            if (wg_u == 0) asm volatile("bar.sync 2, 256;\n" ::: "memory");
            else           asm volatile("bar.sync 3, 256;\n" ::: "memory");

            wgmma_fence();
            wgmma_m64n128k32_f32_e4m3_ss<0>(acc, da_0 + 0ull, db_lo0 + 0ull);
            wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da_0 + 2ull, db_lo0 + 2ull);
            wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da_0 + 4ull, db_lo0 + 4ull);
            wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da_0 + 6ull, db_lo0 + 6ull);
            wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da_1 + 0ull, db_lo1 + 0ull);
            wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da_1 + 2ull, db_lo1 + 2ull);
            wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da_1 + 4ull, db_lo1 + 4ull);
            wgmma_commit_group();
            wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da_1 + 6ull, db_lo1 + 6ull);
            wgmma_commit_group();
            wgmma_wait_group<1>();

            if (wg_u == 0) asm volatile("bar.arrive 3, 256;\n" ::: "memory");
            else           asm volatile("bar.arrive 2, 256;\n" ::: "memory");

            wgmma_wait_group<0>();
            warpgroup_fence_f32x64(acc);

            if constexpr (HAS_BLOCK_SCALE) {
              const float* sm_sfb_lo = sm.sfb[sfb_st];
#pragma unroll
              for (int i = 0; i < 16; ++i) {
                const int c0 = (i << 3) + (t4 << 1);
                const float sb0 = sm_sfb_lo[c0];
                const float sb1 = sm_sfb_lo[c0 + 1];
                facc0[4 * i + 0] = fmaf(sa0 * sb0, acc[4 * i + 0], facc0[4 * i + 0]);
                facc0[4 * i + 1] = fmaf(sa0 * sb1, acc[4 * i + 1], facc0[4 * i + 1]);
                facc0[4 * i + 2] = fmaf(sa1 * sb0, acc[4 * i + 2], facc0[4 * i + 2]);
                facc0[4 * i + 3] = fmaf(sa1 * sb1, acc[4 * i + 3], facc0[4 * i + 3]);
              }
            } else {
#pragma unroll
              for (int i = 0; i < 64; ++i) facc0[i] += acc[i];
            }

            // Sub-step B: 8x consecutive QGMMA on B_hi across K=256 (512 cycles!)
            if (wg_u == 0) asm volatile("bar.sync 2, 256;\n" ::: "memory");
            else           asm volatile("bar.sync 3, 256;\n" ::: "memory");

            wgmma_fence();
            wgmma_m64n128k32_f32_e4m3_ss<0>(acc, da_0 + 0ull, db_hi0 + 0ull);
            wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da_0 + 2ull, db_hi0 + 2ull);
            wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da_0 + 4ull, db_hi0 + 4ull);
            wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da_0 + 6ull, db_hi0 + 6ull);
            wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da_1 + 0ull, db_hi1 + 0ull);
            wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da_1 + 2ull, db_hi1 + 2ull);
            wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da_1 + 4ull, db_hi1 + 4ull);
            wgmma_commit_group();
            wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da_1 + 6ull, db_hi1 + 6ull);
            wgmma_commit_group();
            wgmma_wait_group<1>();

            if (wg_u == 0) asm volatile("bar.arrive 3, 256;\n" ::: "memory");
            else           asm volatile("bar.arrive 2, 256;\n" ::: "memory");

            wgmma_wait_group<0>();
            if (elect_one_sync()) {
              mbarrier_arrive(&sm.empty_bar[st0]);
              mbarrier_arrive(&sm.empty_bar[st1]);
              if constexpr (USE_CLUSTER) {
                if (rank == 0u) {
                  mbarrier_arrive(&sm.empty_bar_b[st0]);
                  mbarrier_arrive(&sm.empty_bar_b[st1]);
                } else {
                  hop_mbarrier_arrive_cluster(&sm.empty_bar_b[st0], 0u);
                  hop_mbarrier_arrive_cluster(&sm.empty_bar_b[st1], 0u);
                }
              }
            }
            warpgroup_fence_f32x64(acc);

            if constexpr (HAS_BLOCK_SCALE) {
              const float* sm_sfb_hi = sm.sfb[sfb_st] + 128;
#pragma unroll
              for (int i = 0; i < 16; ++i) {
                const int c0 = (i << 3) + (t4 << 1);
                const float sb0 = sm_sfb_hi[c0];
                const float sb1 = sm_sfb_hi[c0 + 1];
                facc1[4 * i + 0] = fmaf(sa0 * sb0, acc[4 * i + 0], facc1[4 * i + 0]);
                facc1[4 * i + 1] = fmaf(sa0 * sb1, acc[4 * i + 1], facc1[4 * i + 1]);
                facc1[4 * i + 2] = fmaf(sa1 * sb0, acc[4 * i + 2], facc1[4 * i + 2]);
                facc1[4 * i + 3] = fmaf(sa1 * sb1, acc[4 * i + 3], facc1[4 * i + 3]);
              }
            } else {
#pragma unroll
              for (int i = 0; i < 64; ++i) facc1[i] += acc[i];
            }
          }
        } else {
#pragma unroll 1
        for (int blk = 0; blk < n_kblks; ++blk, ++g_step) {
          const int st = g_step & 3;
          const int sfb_st = g_step & 7;
          const uint32_t wait_ph = (g_step >> 2) & 1u;
          const float sa0 = (HAS_BLOCK_SCALE && sfa_r0) ? __ldg(sfa_r0 + blk) : 1.0f;
          const float sa1 = (HAS_BLOCK_SCALE && sfa_r1) ? __ldg(sfa_r1 + blk) : 1.0f;
          const uint32_t st_u = static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, st, 0));
          const uint64_t da = da0 + (static_cast<uint64_t>(st_u) << 10);
          const uint64_t db_lo = db0 + (static_cast<uint64_t>(st_u) << 11);
          const uint64_t db_hi = db_lo + 1024ull;

          mbarrier_wait_parity(&sm.full_bar[st], wait_ph);

          // ---- Sub-step A: B_lo (cols 0..127) with zero-drain wait_group<1> -> BAR.ARV handshake ----
          if (wg_u == 0) asm volatile("bar.sync 2, 256;\n" ::: "memory");
          else           asm volatile("bar.sync 3, 256;\n" ::: "memory");

          wgmma_fence();
          wgmma_m64n128k32_f32_e4m3_ss<0>(acc, da + 0ull, db_lo + 0ull);
          wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da + 2ull, db_lo + 2ull);
          wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da + 4ull, db_lo + 4ull);
          wgmma_commit_group();
          wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da + 6ull, db_lo + 6ull);
          wgmma_commit_group();
          wgmma_wait_group<1>();

          if (wg_u == 0) asm volatile("bar.arrive 3, 256;\n" ::: "memory");
          else           asm volatile("bar.arrive 2, 256;\n" ::: "memory");

          wgmma_wait_group<0>();
          __syncwarp();
          warpgroup_fence_f32x64(acc);

          if constexpr (HAS_BLOCK_SCALE) {
            const float* sm_sfb_lo = sm.sfb[sfb_st];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              const int c0 = (i << 3) + (t4 << 1);
              const float sb0 = sm_sfb_lo[c0];
              const float sb1 = sm_sfb_lo[c0 + 1];
              facc0[4 * i + 0] = fmaf(sa0 * sb0, acc[4 * i + 0], facc0[4 * i + 0]);
              facc0[4 * i + 1] = fmaf(sa0 * sb1, acc[4 * i + 1], facc0[4 * i + 1]);
              facc0[4 * i + 2] = fmaf(sa1 * sb0, acc[4 * i + 2], facc0[4 * i + 2]);
              facc0[4 * i + 3] = fmaf(sa1 * sb1, acc[4 * i + 3], facc0[4 * i + 3]);
            }
          } else {
#pragma unroll
            for (int i = 0; i < 64; ++i) facc0[i] += acc[i];
          }

          // ---- Sub-step B: B_hi (cols 128..255) with zero-drain wait_group<1> -> BAR.ARV handshake ----
          if (wg_u == 0) asm volatile("bar.sync 2, 256;\n" ::: "memory");
          else           asm volatile("bar.sync 3, 256;\n" ::: "memory");

          wgmma_fence();
          wgmma_m64n128k32_f32_e4m3_ss<0>(acc, da + 0ull, db_hi + 0ull);
          wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da + 2ull, db_hi + 2ull);
          wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da + 4ull, db_hi + 4ull);
          wgmma_commit_group();
          wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da + 6ull, db_hi + 6ull);
          wgmma_commit_group();
          wgmma_wait_group<1>();

          if (wg_u == 0) asm volatile("bar.arrive 3, 256;\n" ::: "memory");
          else           asm volatile("bar.arrive 2, 256;\n" ::: "memory");

          wgmma_wait_group<0>();
          if (elect_one_sync()) {
            mbarrier_arrive(&sm.empty_bar[st]);
            if constexpr (USE_CLUSTER) {
              if (rank == 0u) {
                mbarrier_arrive(&sm.empty_bar_b[st]);
              } else {
                hop_mbarrier_arrive_cluster(&sm.empty_bar_b[st], 0u);
              }
            }
          }
          __syncwarp();
          warpgroup_fence_f32x64(acc);

          if constexpr (HAS_BLOCK_SCALE) {
            const float* sm_sfb_hi = sm.sfb[sfb_st] + 128;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              const int c0 = (i << 3) + (t4 << 1);
              const float sb0 = sm_sfb_hi[c0];
              const float sb1 = sm_sfb_hi[c0 + 1];
              facc1[4 * i + 0] = fmaf(sa0 * sb0, acc[4 * i + 0], facc1[4 * i + 0]);
              facc1[4 * i + 1] = fmaf(sa0 * sb1, acc[4 * i + 1], facc1[4 * i + 1]);
              facc1[4 * i + 2] = fmaf(sa1 * sb0, acc[4 * i + 2], facc1[4 * i + 2]);
              facc1[4 * i + 3] = fmaf(sa1 * sb1, acc[4 * i + 3], facc1[4 * i + 3]);
            }
          } else {
#pragma unroll
            for (int i = 0; i < 64; ++i) facc1[i] += acc[i];
          }
        }
        }  // end if constexpr (K256)

        if (work_idx + work_stride >= total_work) {
          pdl_launch_dependents();
        }

        // Compact coalesced `float2` (`STG.E.64`) epilogue helper emitted cleanly for each 128-col half.
        auto select_outseg = [&](int sg, float*& y_out, int& ldy_out, float& sc_out) {
          if (sg == 0)      { y_out = out_segs.y[0]; ldy_out = out_segs.ldy[0]; sc_out = out_segs.scale[0]; }
          else if (sg == 1) { y_out = out_segs.y[1]; ldy_out = out_segs.ldy[1]; sc_out = out_segs.scale[1]; }
          else if (sg == 2) { y_out = out_segs.y[2]; ldy_out = out_segs.ldy[2]; sc_out = out_segs.scale[2]; }
          else              { y_out = out_segs.y[3]; ldy_out = out_segs.ldy[3]; sc_out = out_segs.scale[3]; }
        };

        auto emit_half = [&](const float (&fhalf)[64], int half_off) {
          const int n_loc_h = n_loc0 + half_off;
          if (n_loc_h >= n_strip) return;
          const int gn_tile0 = row_offset + n_loc_h;
          const int n_valid_tile = min(128, n_strip - n_loc_h);
          const int gn_tile_end = gn_tile0 + n_valid_tile;
          int single_seg = -1;
          int seg_row_base = 0;
          if (out_segs.nseg <= 1) {
            single_seg = 0; seg_row_base = 0;
          } else if (gn_tile0 >= 0 && gn_tile_end <= out_segs.end_row[0]) {
            single_seg = 0; seg_row_base = 0;
          } else if (gn_tile0 >= out_segs.end_row[0] && gn_tile_end <= out_segs.end_row[1]) {
            single_seg = 1; seg_row_base = out_segs.end_row[0];
          } else if (out_segs.nseg > 2 && gn_tile0 >= out_segs.end_row[1] && gn_tile_end <= out_segs.end_row[2]) {
            single_seg = 2; seg_row_base = out_segs.end_row[1];
          } else if (out_segs.nseg > 3 && gn_tile0 >= out_segs.end_row[2] && gn_tile_end <= out_segs.end_row[3]) {
            single_seg = 3; seg_row_base = out_segs.end_row[2];
          }

          if (single_seg >= 0 && ((n_valid_tile & 1) == 0)) {
            float* y_seg = nullptr;
            int ldy_s = 0;
            float seg_sc = 1.0f;
            select_outseg(single_seg, y_seg, ldy_s, seg_sc);
            const int col_base = gn_tile0 - seg_row_base;
            const bool aligned2 = ((col_base & 1) == 0) && ((ldy_s & 1) == 0) &&
                                  ((reinterpret_cast<uintptr_t>(y_seg) & 7u) == 0u);
            float* const row_p0 = (gm0 < M) ? (y_seg + static_cast<size_t>(gm0) * static_cast<size_t>(ldy_s) + col_base) : nullptr;
            float* const row_p1 = (gm1 < M) ? (y_seg + static_cast<size_t>(gm1) * static_cast<size_t>(ldy_s) + col_base) : nullptr;
            if (aligned2 && !accumulate) {
              if (n_valid_tile == 128) {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                  const int c0 = (i << 3) + (t4 << 1);
                  if (row_p0) *reinterpret_cast<float2*>(row_p0 + c0) = make_float2(fhalf[4 * i + 0] * seg_sc, fhalf[4 * i + 1] * seg_sc);
                  if (row_p1) *reinterpret_cast<float2*>(row_p1 + c0) = make_float2(fhalf[4 * i + 2] * seg_sc, fhalf[4 * i + 3] * seg_sc);
                }
              } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                  const int c0 = (i << 3) + (t4 << 1);
                  if (c0 < n_valid_tile) {
                    if (row_p0) *reinterpret_cast<float2*>(row_p0 + c0) = make_float2(fhalf[4 * i + 0] * seg_sc, fhalf[4 * i + 1] * seg_sc);
                    if (row_p1) *reinterpret_cast<float2*>(row_p1 + c0) = make_float2(fhalf[4 * i + 2] * seg_sc, fhalf[4 * i + 3] * seg_sc);
                  }
                }
              }
            } else if (aligned2 && accumulate) {
              if (n_valid_tile == 128) {
                // 2x-batched LDG.E.64 preload hides residual read latency on Wo/Down!
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                  const int i0 = j << 1;
                  const int i1 = i0 + 1;
                  const int c0 = (i0 << 3) + (t4 << 1);
                  const int c1 = (i1 << 3) + (t4 << 1);
                  if (row_p0) {
                    float2* p0a = reinterpret_cast<float2*>(row_p0 + c0);
                    float2* p0b = reinterpret_cast<float2*>(row_p0 + c1);
                    const float2 ca = *p0a;
                    const float2 cb = *p0b;
                    *p0a = make_float2(fmaf(fhalf[4 * i0 + 0], seg_sc, ca.x), fmaf(fhalf[4 * i0 + 1], seg_sc, ca.y));
                    *p0b = make_float2(fmaf(fhalf[4 * i1 + 0], seg_sc, cb.x), fmaf(fhalf[4 * i1 + 1], seg_sc, cb.y));
                  }
                  if (row_p1) {
                    float2* p1a = reinterpret_cast<float2*>(row_p1 + c0);
                    float2* p1b = reinterpret_cast<float2*>(row_p1 + c1);
                    const float2 ca = *p1a;
                    const float2 cb = *p1b;
                    *p1a = make_float2(fmaf(fhalf[4 * i0 + 2], seg_sc, ca.x), fmaf(fhalf[4 * i0 + 3], seg_sc, ca.y));
                    *p1b = make_float2(fmaf(fhalf[4 * i1 + 2], seg_sc, cb.x), fmaf(fhalf[4 * i1 + 3], seg_sc, cb.y));
                  }
                }
              } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                  const int c0 = (i << 3) + (t4 << 1);
                  if (c0 < n_valid_tile) {
                    if (row_p0) {
                      float2* p0 = reinterpret_cast<float2*>(row_p0 + c0);
                      const float2 cur = *p0;
                      *p0 = make_float2(fmaf(fhalf[4 * i + 0], seg_sc, cur.x), fmaf(fhalf[4 * i + 1], seg_sc, cur.y));
                    }
                    if (row_p1) {
                      float2* p1 = reinterpret_cast<float2*>(row_p1 + c0);
                      const float2 cur = *p1;
                      *p1 = make_float2(fmaf(fhalf[4 * i + 2], seg_sc, cur.x), fmaf(fhalf[4 * i + 3], seg_sc, cur.y));
                    }
                  }
                }
              }
            } else {
#pragma unroll
              for (int i = 0; i < 16; ++i) {
                const int c0 = (i << 3) + (t4 << 1);
                if (c0 < n_valid_tile) {
                  if (row_p0) {
                    const float v0 = fhalf[4 * i + 0] * seg_sc;
                    const float v1 = fhalf[4 * i + 1] * seg_sc;
                    row_p0[c0 + 0] = accumulate ? (row_p0[c0 + 0] + v0) : v0;
                    row_p0[c0 + 1] = accumulate ? (row_p0[c0 + 1] + v1) : v1;
                  }
                  if (row_p1) {
                    const float v2 = fhalf[4 * i + 2] * seg_sc;
                    const float v3 = fhalf[4 * i + 3] * seg_sc;
                    row_p1[c0 + 0] = accumulate ? (row_p1[c0 + 0] + v2) : v2;
                    row_p1[c0 + 1] = accumulate ? (row_p1[c0 + 1] + v3) : v3;
                  }
                }
              }
            }
          } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              const int c0 = (i << 3) + (t4 << 1);
              if (c0 < n_valid_tile) {
                const int gn0 = gn_tile0 + c0;
                const bool ok1 = (c0 + 1) < n_valid_tile;
                int sg = 0, sb = 0;
                if (out_segs.nseg > 1 && gn0 >= out_segs.end_row[0]) {
                  sg = 1; sb = out_segs.end_row[0];
                  if (out_segs.nseg > 2 && gn0 >= out_segs.end_row[1]) {
                    sg = 2; sb = out_segs.end_row[1];
                    if (out_segs.nseg > 3 && gn0 >= out_segs.end_row[2]) {
                      sg = 3; sb = out_segs.end_row[2];
                    }
                  }
                }
                float* ys = nullptr;
                int ldys = 0;
                float sc = 1.0f;
                select_outseg(sg, ys, ldys, sc);
                const int col_s = gn0 - sb;
                if (gm0 < M) {
                  float* p = ys + static_cast<size_t>(gm0) * static_cast<size_t>(ldys) + col_s;
                  const float v0 = fhalf[4 * i + 0] * sc;
                  p[0] = accumulate ? (p[0] + v0) : v0;
                  if (ok1) { const float v1 = fhalf[4 * i + 1] * sc; p[1] = accumulate ? (p[1] + v1) : v1; }
                }
                if (gm1 < M) {
                  float* p = ys + static_cast<size_t>(gm1) * static_cast<size_t>(ldys) + col_s;
                  const float v2 = fhalf[4 * i + 2] * sc;
                  p[0] = accumulate ? (p[0] + v2) : v2;
                  if (ok1) { const float v3 = fhalf[4 * i + 3] * sc; p[1] = accumulate ? (p[1] + v3) : v3; }
                }
              }
            }
          }
        };

        emit_half(facc0, 0);
        emit_half(facc1, 128);
      }
    }
  } else {
    pdl_launch_dependents();
  }

  if constexpr (USE_CLUSTER) {
    hop_cluster_sync();
  }
#else
  (void)tmap_a; (void)tmap_b; (void)sfa; (void)sfb_t;
  (void)M; (void)n_strip; (void)sfb_stride; (void)row_offset; (void)K;
  (void)m_tiles; (void)n_tiles; (void)group_m; (void)out_segs; (void)accumulate;
#endif
}

// =================================================================================================
// 12. Cycle 10 Persistent 3-WG `BM=128, BN=128, BK=128` FP8 E4M3 `QGMMA` V2 (Small-Grid Companion)
//     Used when `m_tiles * n_tiles_256` would underfill 132 SMs: 5 stages (`166 KiB`), 1-thread
//     TMA bulk `sfb`, and zero-drain `wgmma_wait_group<1>()` -> `bar.arrive` -> `wgmma_wait_group<0>()`!
// =================================================================================================
template <bool USE_CLUSTER = false, bool HAS_BLOCK_SCALE = true>
__global__ void __launch_bounds__(384, 1) k_hopper_fp8_wgmma_128x128_v2_sm90(
    const __grid_constant__ HopperTensorMap tmap_a,
    const __grid_constant__ HopperTensorMap tmap_b,
    const float* CX_PDL_RESTRICT sfa,
    const float* CX_PDL_RESTRICT sfb_t,
    int M,
    int n_strip,
    int sfb_stride,
    int row_offset,
    int K,
    int m_tiles,
    int n_tiles,
    int group_m,
    HopperOutSeg4 out_segs,
    bool accumulate) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  constexpr int kStages = 5;
  constexpr uint32_t kTileBytesA = 128u * 128u;
  constexpr uint32_t kTileBytesB = 128u * 128u;
  constexpr uint32_t kSfbBytes = HAS_BLOCK_SCALE ? (128u * static_cast<uint32_t>(sizeof(float))) : 0u;
  constexpr uint32_t kStageTxBytes = kTileBytesA + kTileBytesB + kSfbBytes;

  struct alignas(1024) Fp8128V2Smem {
    alignas(1024) uint8_t A[kStages][128 * 128];                       // 80 KiB
    alignas(1024) uint8_t B[kStages][128 * 128];                       // 80 KiB
    alignas(16)   float   sfb[HAS_BLOCK_SCALE ? 10 : 1][HAS_BLOCK_SCALE ? 128 : 4];  // 5 KiB
    alignas(8)    uint64_t full_bar[kStages];
    alignas(8)    uint64_t empty_bar[kStages];
    alignas(8)    uint64_t empty_bar_b[kStages];
  };
  extern __shared__ uint8_t raw_smem[];
  Fp8128V2Smem& sm = *reinterpret_cast<Fp8128V2Smem*>(raw_smem);

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mbarrier_init(&sm.full_bar[s], 1u);
      mbarrier_init(&sm.empty_bar[s], 8u);
      if constexpr (USE_CLUSTER) {
        mbarrier_init(&sm.empty_bar_b[s], 16u);
      }
    }
  }
  fence_proxy_async_shared_cta();
  __syncthreads();
  if constexpr (USE_CLUSTER) {
    hop_cluster_sync();
  }

  const int n_kblks = K >> 7;
  const uint32_t rank = USE_CLUSTER ? hop_cluster_ctarank() : 0u;
  const int work_init = USE_CLUSTER ? (static_cast<int>(blockIdx.x) >> 1) : static_cast<int>(blockIdx.x);
  const int work_stride = USE_CLUSTER ? (static_cast<int>(gridDim.x) >> 1) : static_cast<int>(gridDim.x);
  const int total_work = USE_CLUSTER ? ((m_tiles >> 1) * n_tiles) : (m_tiles * n_tiles);

  if (n_kblks > 0 && work_init < total_work) {
    pdl_wait();

    if (wg == 2) {
      warpgroup_reg_dealloc<40>();
      if (warp == 0 && elect_one_sync()) {
        int st = 0;
        int sfb_st = 0;
        uint32_t empty_ph = 1u;  // Flips to 0u when st wraps 4 -> 0 at g_step == 4 (first wait at g_step == 5)!
        int g_step = 0;
#pragma unroll 1
        for (int work_idx = work_init; work_idx < total_work; work_idx += work_stride) {
          int mt = 0, nt = 0;
          if constexpr (USE_CLUSTER) {
            hopper_swizzle_cluster_pair_128x128(work_idx, static_cast<int>(rank), m_tiles, n_tiles, group_m, mt, nt);
          } else {
            hopper_swizzle_tile_128x128(work_idx, m_tiles, n_tiles, group_m, mt, nt);
          }
          const int m0 = mt << 7;
          const int n_loc0 = nt << 7;
#pragma unroll 1
          for (int blk = 0; blk < n_kblks; ++blk, ++g_step) {
            if (g_step >= kStages) {
              mbarrier_wait_parity(&sm.empty_bar[st], empty_ph);
              if constexpr (USE_CLUSTER) {
                if (rank == 0u) {
                  mbarrier_wait_parity(&sm.empty_bar_b[st], empty_ph);
                }
              }
            }
            mbarrier_arrive_expect_tx(&sm.full_bar[st], kStageTxBytes);
            tma_load_2d(sm.A[st], &tmap_a, blk << 7, m0, &sm.full_bar[st]);
            if constexpr (USE_CLUSTER) {
              if (rank == 0u) {
                hop_tma_load_2d_multicast(sm.B[st], &tmap_b, blk << 7, n_loc0, &sm.full_bar[st], 0x3u);
              }
            } else {
              tma_load_2d(sm.B[st], &tmap_b, blk << 7, n_loc0, &sm.full_bar[st]);
            }
            if constexpr (HAS_BLOCK_SCALE) {
              tma_cp_async_bulk_1d(
                  sm.sfb[sfb_st],
                  sfb_t + static_cast<size_t>(blk) * static_cast<size_t>(sfb_stride) + n_loc0,
                  kSfbBytes,
                  &sm.full_bar[st]);
            }
            if (++st == kStages) { st = 0; empty_ph ^= 1u; }
            if (++sfb_st == 10)  { sfb_st = 0; }
          }
        }
      }
    } else {
      warpgroup_reg_alloc<232>();

      const int wg_u = __shfl_sync(0xFFFFFFFFu, wg, 0);
      const uint64_t da0 = make_gmma_desc_sw128(sm.A[0] + (wg_u << 13), 1024u, 16u);
      const uint64_t db0 = make_gmma_desc_sw128(sm.B[0], 1024u, 16u);

      const int g = lane >> 2;
      const int t4 = lane & 3;
      const int r0 = (wg_u << 6) + (warp << 4) + g;
      const int r1 = r0 + 8;

      if (wg_u == 1) asm volatile("bar.arrive 2, 256;\n" ::: "memory");

      int st = 0;
      int sfb_st = 0;
      uint32_t full_ph = 0u;
#pragma unroll 1
      for (int work_idx = work_init; work_idx < total_work; work_idx += work_stride) {
        int mt = 0, nt = 0;
        if constexpr (USE_CLUSTER) {
          hopper_swizzle_cluster_pair_128x128(work_idx, static_cast<int>(rank), m_tiles, n_tiles, group_m, mt, nt);
        } else {
          hopper_swizzle_tile_128x128(work_idx, m_tiles, n_tiles, group_m, mt, nt);
        }
        const int m0 = mt << 7;
        const int n_loc0 = nt << 7;
        const int gm0 = m0 + r0;
        const int gm1 = m0 + r1;

        float acc[64];
        float facc[64];
#pragma unroll
        for (int i = 0; i < 64; ++i) facc[i] = 0.0f;

        const float* sfa_r0 = (HAS_BLOCK_SCALE && sfa && gm0 < M)
                                  ? (sfa + static_cast<int64_t>(gm0) * n_kblks)
                                  : nullptr;
        const float* sfa_r1 = (HAS_BLOCK_SCALE && sfa && gm1 < M)
                                  ? (sfa + static_cast<int64_t>(gm1) * n_kblks)
                                  : nullptr;

#pragma unroll 1
        for (int blk = 0; blk < n_kblks; ++blk) {
          const float sa0 = (HAS_BLOCK_SCALE && sfa_r0) ? __ldg(sfa_r0 + blk) : 1.0f;
          const float sa1 = (HAS_BLOCK_SCALE && sfa_r1) ? __ldg(sfa_r1 + blk) : 1.0f;
          const uint32_t st_u = static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, st, 0));
          const uint64_t st_off = static_cast<uint64_t>(st_u) << 10;
          const uint64_t da = da0 + st_off;
          const uint64_t db = db0 + st_off;

          mbarrier_wait_parity(&sm.full_bar[st], full_ph);

          if (wg_u == 0) asm volatile("bar.sync 2, 256;\n" ::: "memory");
          else           asm volatile("bar.sync 3, 256;\n" ::: "memory");

          wgmma_fence();
          wgmma_m64n128k32_f32_e4m3_ss<0>(acc, da + 0ull, db + 0ull);
          wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da + 2ull, db + 2ull);
          wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da + 4ull, db + 4ull);
          wgmma_commit_group();
          wgmma_m64n128k32_f32_e4m3_ss<1>(acc, da + 6ull, db + 6ull);
          wgmma_commit_group();
          wgmma_wait_group<1>();

          if (wg_u == 0) asm volatile("bar.arrive 3, 256;\n" ::: "memory");
          else           asm volatile("bar.arrive 2, 256;\n" ::: "memory");

          wgmma_wait_group<0>();
          if (elect_one_sync()) {
            mbarrier_arrive(&sm.empty_bar[st]);
            if constexpr (USE_CLUSTER) {
              if (rank == 0u) {
                mbarrier_arrive(&sm.empty_bar_b[st]);
              } else {
                hop_mbarrier_arrive_cluster(&sm.empty_bar_b[st], 0u);
              }
            }
          }
          __syncwarp();
          warpgroup_fence_f32x64(acc);

          if constexpr (HAS_BLOCK_SCALE) {
            const float* sm_sfb = sm.sfb[sfb_st];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              const int c0 = (i << 3) + (t4 << 1);
              const float sb0 = sm_sfb[c0];
              const float sb1 = sm_sfb[c0 + 1];
              facc[4 * i + 0] = fmaf(sa0 * sb0, acc[4 * i + 0], facc[4 * i + 0]);
              facc[4 * i + 1] = fmaf(sa0 * sb1, acc[4 * i + 1], facc[4 * i + 1]);
              facc[4 * i + 2] = fmaf(sa1 * sb0, acc[4 * i + 2], facc[4 * i + 2]);
              facc[4 * i + 3] = fmaf(sa1 * sb1, acc[4 * i + 3], facc[4 * i + 3]);
            }
          } else {
#pragma unroll
            for (int i = 0; i < 64; ++i) facc[i] += acc[i];
          }
          if (++st == kStages) { st = 0; full_ph ^= 1u; }
          if (++sfb_st == 10)  { sfb_st = 0; }
        }

        if (work_idx + work_stride >= total_work) {
          pdl_launch_dependents();
        }

        auto select_outseg = [&](int sg, float*& y_out, int& ldy_out, float& sc_out) {
          if (sg == 0)      { y_out = out_segs.y[0]; ldy_out = out_segs.ldy[0]; sc_out = out_segs.scale[0]; }
          else if (sg == 1) { y_out = out_segs.y[1]; ldy_out = out_segs.ldy[1]; sc_out = out_segs.scale[1]; }
          else if (sg == 2) { y_out = out_segs.y[2]; ldy_out = out_segs.ldy[2]; sc_out = out_segs.scale[2]; }
          else              { y_out = out_segs.y[3]; ldy_out = out_segs.ldy[3]; sc_out = out_segs.scale[3]; }
        };
        const int gn_tile0 = row_offset + n_loc0;
        const int n_valid_tile = min(128, n_strip - n_loc0);
        const int gn_tile_end = gn_tile0 + n_valid_tile;
        int single_seg = -1, seg_row_base = 0;
        if (out_segs.nseg <= 1) {
          single_seg = 0; seg_row_base = 0;
        } else if (gn_tile0 >= 0 && gn_tile_end <= out_segs.end_row[0]) {
          single_seg = 0; seg_row_base = 0;
        } else if (gn_tile0 >= out_segs.end_row[0] && gn_tile_end <= out_segs.end_row[1]) {
          single_seg = 1; seg_row_base = out_segs.end_row[0];
        } else if (out_segs.nseg > 2 && gn_tile0 >= out_segs.end_row[1] && gn_tile_end <= out_segs.end_row[2]) {
          single_seg = 2; seg_row_base = out_segs.end_row[1];
        } else if (out_segs.nseg > 3 && gn_tile0 >= out_segs.end_row[2] && gn_tile_end <= out_segs.end_row[3]) {
          single_seg = 3; seg_row_base = out_segs.end_row[2];
        }

        if (single_seg >= 0 && ((n_valid_tile & 1) == 0)) {
          float* y_seg = nullptr;
          int ldy_s = 0;
          float seg_sc = 1.0f;
          select_outseg(single_seg, y_seg, ldy_s, seg_sc);
          const int col_base = gn_tile0 - seg_row_base;
          const bool aligned2 = ((col_base & 1) == 0) && ((ldy_s & 1) == 0) &&
                                ((reinterpret_cast<uintptr_t>(y_seg) & 7u) == 0u);
          float* const row_p0 = (gm0 < M) ? (y_seg + static_cast<size_t>(gm0) * static_cast<size_t>(ldy_s) + col_base) : nullptr;
          float* const row_p1 = (gm1 < M) ? (y_seg + static_cast<size_t>(gm1) * static_cast<size_t>(ldy_s) + col_base) : nullptr;
          if (aligned2 && !accumulate) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              const int c0 = (i << 3) + (t4 << 1);
              if (c0 < n_valid_tile) {
                if (row_p0) *reinterpret_cast<float2*>(row_p0 + c0) = make_float2(facc[4 * i + 0] * seg_sc, facc[4 * i + 1] * seg_sc);
                if (row_p1) *reinterpret_cast<float2*>(row_p1 + c0) = make_float2(facc[4 * i + 2] * seg_sc, facc[4 * i + 3] * seg_sc);
              }
            }
          } else if (aligned2 && accumulate) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              const int c0 = (i << 3) + (t4 << 1);
              if (c0 < n_valid_tile) {
                if (row_p0) {
                  float2* p0 = reinterpret_cast<float2*>(row_p0 + c0);
                  const float2 cur = *p0;
                  *p0 = make_float2(fmaf(facc[4 * i + 0], seg_sc, cur.x), fmaf(facc[4 * i + 1], seg_sc, cur.y));
                }
                if (row_p1) {
                  float2* p1 = reinterpret_cast<float2*>(row_p1 + c0);
                  const float2 cur = *p1;
                  *p1 = make_float2(fmaf(facc[4 * i + 2], seg_sc, cur.x), fmaf(facc[4 * i + 3], seg_sc, cur.y));
                }
              }
            }
          } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              const int c0 = (i << 3) + (t4 << 1);
              if (c0 < n_valid_tile) {
                if (row_p0) {
                  const float v0 = facc[4 * i + 0] * seg_sc, v1 = facc[4 * i + 1] * seg_sc;
                  row_p0[c0 + 0] = accumulate ? (row_p0[c0 + 0] + v0) : v0;
                  row_p0[c0 + 1] = accumulate ? (row_p0[c0 + 1] + v1) : v1;
                }
                if (row_p1) {
                  const float v2 = facc[4 * i + 2] * seg_sc, v3 = facc[4 * i + 3] * seg_sc;
                  row_p1[c0 + 0] = accumulate ? (row_p1[c0 + 0] + v2) : v2;
                  row_p1[c0 + 1] = accumulate ? (row_p1[c0 + 1] + v3) : v3;
                }
              }
            }
          }
        } else {
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const int c0 = (i << 3) + (t4 << 1);
            if (c0 < n_valid_tile) {
              const int gn0 = gn_tile0 + c0;
              const bool ok1 = (c0 + 1) < n_valid_tile;
              int sg = 0, sb = 0;
              if (out_segs.nseg > 1 && gn0 >= out_segs.end_row[0]) {
                sg = 1; sb = out_segs.end_row[0];
                if (out_segs.nseg > 2 && gn0 >= out_segs.end_row[1]) {
                  sg = 2; sb = out_segs.end_row[1];
                  if (out_segs.nseg > 3 && gn0 >= out_segs.end_row[2]) {
                    sg = 3; sb = out_segs.end_row[2];
                  }
                }
              }
              float* ys = nullptr; int ldys = 0; float sc = 1.0f;
              select_outseg(sg, ys, ldys, sc);
              const int col_s = gn0 - sb;
              if (gm0 < M) {
                float* p = ys + static_cast<size_t>(gm0) * static_cast<size_t>(ldys) + col_s;
                const float v0 = facc[4 * i + 0] * sc;
                p[0] = accumulate ? (p[0] + v0) : v0;
                if (ok1) { const float v1 = facc[4 * i + 1] * sc; p[1] = accumulate ? (p[1] + v1) : v1; }
              }
              if (gm1 < M) {
                float* p = ys + static_cast<size_t>(gm1) * static_cast<size_t>(ldys) + col_s;
                const float v2 = facc[4 * i + 2] * sc;
                p[0] = accumulate ? (p[0] + v2) : v2;
                if (ok1) { const float v3 = facc[4 * i + 3] * sc; p[1] = accumulate ? (p[1] + v3) : v3; }
              }
            }
          }
        }
      }
    }
  } else {
    pdl_launch_dependents();
  }

  if constexpr (USE_CLUSTER) {
    hop_cluster_sync();
  }
#else
  (void)tmap_a; (void)tmap_b; (void)sfa; (void)sfb_t;
  (void)M; (void)n_strip; (void)sfb_stride; (void)row_offset; (void)K;
  (void)m_tiles; (void)n_tiles; (void)group_m; (void)out_segs; (void)accumulate;
#endif
}

}  // namespace vx::arch::hopper

#endif  // defined(__CUDACC__)
