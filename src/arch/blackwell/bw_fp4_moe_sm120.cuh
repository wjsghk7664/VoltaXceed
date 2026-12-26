#pragma once
// src/arch/blackwell/bw_fp4_moe_sm120.cuh
// BlackwellXceed 5th-Gen Tensor Core Block-Scaled FP4 (NVFP4 + MXFP4) Unified MoE & Dense Engine (sm_120a / sm_121a).
//
// Unified across all 4 priority MoE model families:
//   - P1/P2 Qwen4-35B-A3B & Qwen3.8-Flash-Next 125.7B: GGUF GGML_NVFP4 (40), MXFP4 (39), VX_NVFP4 (54)
//   - P3    Mistral 5 Nano 95B & Flash 422B:           Raw HF MXFP4/NVFP4 & GGUF MXFP4/NVFP4 (uniform & ragged exp_ff!)
//   - P4    DeepSeek-V4.1-Flash-1214 (384E + 128E):    Raw HF SafeTensors MXFP4 (0-conversion!)
//
// Core innovations:
//   1. Zero-Repack Nibble-Order Matching:
//      Parameterizes dynamic FP4 activation quantization by Fp4ActOrder (SplitHalf16 for GGML_NVFP4 & VX_NVFP4,
//      SplitHalf32 for GGUF MXFP4, Adjacent for Raw HF MXFP4/NVFP4), making hardware `mma.m16n8k64.kind::mxf4nvf4`
//      compute the exact mathematical dot product with ZERO weight repacking and ZERO inner-loop nibble shuffles!
//   2. On-The-Fly In-CTA pf_x4 Quantization for MoE PfTile (`k_bw_fp4_moe_pfx4_sm120`):
//      Reads `pf_x4`-swizzled `a.xh` (+ `a.xl` when HILO/2-Term) with exact 2^-4 exponent shift (preventing UE4M3
//      saturation on [2^14..2^15) pf_prep_x rows), quantizes directly in registers (0 warp shuffles!) into SMEM,
//      and executes 5th-gen `mma.m16n8k64` with ZERO global scratch, ZERO extra launch, 100% CUDA Graph safety!
//   3. Dense W4A4 Prefill (`k_bw_fp4_gemm_sm120`):
//      1-Term (128x128, 36 KiB SMEM -> 2 CTAs/SM) & 2-Term Residual (64x128, 36 KiB SMEM -> 2 CTAs/SM, Zero-KLD),
//      L2-adaptive 2D CTA swizzle (group_m = 4/6/8), supporting both raw_x and pf_x4 inputs.
//   4. High-Speed Decode & SpecTree (M=1..32) Grouped MoE (`k_bw_fp4_hc3_gu_swiglu_sm120` & `k_bw_fp4_hc3_down_sm120`):
//      1-cycle `cvt.rn.f16x2.e2m1x2` + `ld.global.nc.L1::no_allocate`, reading weights ONCE across 1..32 tokens.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>

#include "arch/blackwell/bw_common_sm120.cuh"
#include "gpu/arch_policy.cuh"
#include "kern/hc3_expert.cuh"
#include "kern/pf_gemm.cuh"

namespace vx::arch::blackwell {

#if defined(__CUDACC__)

// Exact power-of-2 pre-scale for pf_prep_x activations (row max in [2^14, 2^15)):
// 2^-4 brings max into [1024, 2048) so `max / 6.0 <= 341.3 < 448.0` (UE4M3 finite cap) with ZERO mantissa rounding!
inline constexpr float kPfX4Fp4PreScale = 0.0625f;   // 2^-4
inline constexpr float kPfX4Fp4PostScale = 16.0f;    // 2^+4

// =================================================================================================
// 1. Dynamic FP4 Activation Quantizers (Row-Major & pf_x4, NVFP4 UE4M3-16 & MXFP4 UE8M0-32)
// =================================================================================================

// Helper: quantize 16 contiguous floats in registers into 8 packed E2M1 bytes (Adjacent or SplitHalf16) + UE4M3 scale.
template <Fp4ActOrder ORDER, bool TWO_TERM>
__device__ __forceinline__ void bw_quant16_nvfp4_regs(
    const float (&v)[16],
    uint32_t& out1_w0, uint32_t& out1_w1, uint8_t& out1_sc,
    uint32_t& out2_w0, uint32_t& out2_w1, uint8_t& out2_sc) {
  static_assert(ORDER == Fp4ActOrder::Adjacent || ORDER == Fp4ActOrder::SplitHalf16,
                "NVFP4 supports Adjacent or SplitHalf16");
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));

  float s1_val = 0.0f, inv_s1 = 0.0f;
  ue4m3_scale_from_amax(amax, out1_sc, s1_val, inv_s1);

  uint8_t q1[8];
  float rem[16];
  float rmax = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int i_lo = (ORDER == Fp4ActOrder::Adjacent) ? (2 * j) : j;
    const int i_hi = (ORDER == Fp4ActOrder::Adjacent) ? (2 * j + 1) : (j + 8);
    const uint8_t pk = vx::gpu::cvt_f32x2_to_e2m1x2_u8(v[i_lo] * inv_s1, v[i_hi] * inv_s1);
    q1[j] = pk;
    if constexpr (TWO_TERM) {
      const float2 df = __half22float2(fp4x2_to_half2_dev(pk));
      const float r_lo = v[i_lo] - s1_val * df.x;
      const float r_hi = v[i_hi] - s1_val * df.y;
      rem[i_lo] = r_lo;
      rem[i_hi] = r_hi;
      rmax = fmaxf(rmax, fmaxf(fabsf(r_lo), fabsf(r_hi)));
    }
  }
  out1_w0 = static_cast<uint32_t>(q1[0]) | (static_cast<uint32_t>(q1[1]) << 8) |
            (static_cast<uint32_t>(q1[2]) << 16) | (static_cast<uint32_t>(q1[3]) << 24);
  out1_w1 = static_cast<uint32_t>(q1[4]) | (static_cast<uint32_t>(q1[5]) << 8) |
            (static_cast<uint32_t>(q1[6]) << 16) | (static_cast<uint32_t>(q1[7]) << 24);

  if constexpr (TWO_TERM) {
    float s2_val = 0.0f, inv_s2 = 0.0f;
    ue4m3_scale_from_amax(rmax, out2_sc, s2_val, inv_s2);
    uint8_t q2[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int i_lo = (ORDER == Fp4ActOrder::Adjacent) ? (2 * j) : j;
      const int i_hi = (ORDER == Fp4ActOrder::Adjacent) ? (2 * j + 1) : (j + 8);
      q2[j] = vx::gpu::cvt_f32x2_to_e2m1x2_u8(rem[i_lo] * inv_s2, rem[i_hi] * inv_s2);
    }
    out2_w0 = static_cast<uint32_t>(q2[0]) | (static_cast<uint32_t>(q2[1]) << 8) |
              (static_cast<uint32_t>(q2[2]) << 16) | (static_cast<uint32_t>(q2[3]) << 24);
    out2_w1 = static_cast<uint32_t>(q2[4]) | (static_cast<uint32_t>(q2[5]) << 8) |
              (static_cast<uint32_t>(q2[6]) << 16) | (static_cast<uint32_t>(q2[7]) << 24);
  } else {
    out2_w0 = 0u;
    out2_w1 = 0u;
    out2_sc = 0u;
  }
}

// 1-Term convenience overload: quantizes 16 floats into uint2 (8 E2M1 bytes) + UE4M3 scale.
template <Fp4ActOrder ORDER>
__device__ __forceinline__ void bw_quant16_nvfp4_regs(
    const float (&v)[16], uint2& out_q8, uint8_t& out_sc) {
  uint32_t d0 = 0u, d1 = 0u;
  uint8_t dsc = 0u;
  bw_quant16_nvfp4_regs<ORDER, false>(v, out_q8.x, out_q8.y, out_sc, d0, d1, dsc);
}

// Helper: quantize 32 contiguous floats in registers into 16 packed E2M1 bytes (Adjacent or SplitHalf32) + UE8M0 scale.
template <Fp4ActOrder ORDER, bool TWO_TERM>
__device__ __forceinline__ void bw_quant32_mxfp4_regs(
    const float (&v)[32],
    uint4& out1_q, uint8_t& out1_sc,
    uint4& out2_q, uint8_t& out2_sc) {
  static_assert(ORDER == Fp4ActOrder::Adjacent || ORDER == Fp4ActOrder::SplitHalf32,
                "MXFP4 supports Adjacent or SplitHalf32");
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));

  float inv_s1 = 0.0f;
  ue8m0_scale_from_amax<6>(amax, out1_sc, inv_s1);
  const float s1_val = ue8m0_to_f32_dev(out1_sc);

  uint8_t q1[16];
  float rem[32];
  float rmax = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int i_lo = (ORDER == Fp4ActOrder::Adjacent) ? (2 * j) : j;
    const int i_hi = (ORDER == Fp4ActOrder::Adjacent) ? (2 * j + 1) : (j + 16);
    const uint8_t pk = vx::gpu::cvt_f32x2_to_e2m1x2_u8(v[i_lo] * inv_s1, v[i_hi] * inv_s1);
    q1[j] = pk;
    if constexpr (TWO_TERM) {
      const float2 df = __half22float2(fp4x2_to_half2_dev(pk));
      const float r_lo = v[i_lo] - s1_val * df.x;
      const float r_hi = v[i_hi] - s1_val * df.y;
      rem[i_lo] = r_lo;
      rem[i_hi] = r_hi;
      rmax = fmaxf(rmax, fmaxf(fabsf(r_lo), fabsf(r_hi)));
    }
  }
  auto pack16 = [](const uint8_t (&b)[16]) -> uint4 {
    return make_uint4(
        static_cast<uint32_t>(b[0])  | (static_cast<uint32_t>(b[1]) << 8)  | (static_cast<uint32_t>(b[2]) << 16)  | (static_cast<uint32_t>(b[3]) << 24),
        static_cast<uint32_t>(b[4])  | (static_cast<uint32_t>(b[5]) << 8)  | (static_cast<uint32_t>(b[6]) << 16)  | (static_cast<uint32_t>(b[7]) << 24),
        static_cast<uint32_t>(b[8])  | (static_cast<uint32_t>(b[9]) << 8)  | (static_cast<uint32_t>(b[10]) << 16) | (static_cast<uint32_t>(b[11]) << 24),
        static_cast<uint32_t>(b[12]) | (static_cast<uint32_t>(b[13]) << 8) | (static_cast<uint32_t>(b[14]) << 16) | (static_cast<uint32_t>(b[15]) << 24));
  };
  out1_q = pack16(q1);

  if constexpr (TWO_TERM) {
    float inv_s2 = 0.0f;
    ue8m0_scale_from_amax<6>(rmax, out2_sc, inv_s2);
    uint8_t q2[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int i_lo = (ORDER == Fp4ActOrder::Adjacent) ? (2 * j) : j;
      const int i_hi = (ORDER == Fp4ActOrder::Adjacent) ? (2 * j + 1) : (j + 16);
      q2[j] = vx::gpu::cvt_f32x2_to_e2m1x2_u8(rem[i_lo] * inv_s2, rem[i_hi] * inv_s2);
    }
    out2_q = pack16(q2);
  } else {
    out2_q = make_uint4(0u, 0u, 0u, 0u);
    out2_sc = 0u;
  }
}

// 1-Term convenience overload: quantizes 32 floats into uint4 (16 E2M1 bytes) + UE8M0 scale.
template <Fp4ActOrder ORDER>
__device__ __forceinline__ void bw_quant32_mxfp4_regs(
    const float (&v)[32], uint4& out_q16, uint8_t& out_sc) {
  uint4 dq = make_uint4(0u, 0u, 0u, 0u);
  uint8_t dsc = 0u;
  bw_quant32_mxfp4_regs<ORDER, false>(v, out_q16, out_sc, dq, dsc);
}

// Row-major FP32/FP16 -> NVFP4 activation quantizer (dense GEMM).
template <typename SrcT, Fp4ActOrder ORDER, bool TWO_TERM>
__global__ void __launch_bounds__(256, 4) k_bw_quant_act_nvfp4(
    const SrcT* __restrict__ x, int64_t ldx, int n_rows, int K,
    uint8_t* __restrict__ a1_codes, uint8_t* __restrict__ a1_scales,
    uint8_t* __restrict__ a2_codes, uint8_t* __restrict__ a2_scales) {
  const int tid = static_cast<int>(threadIdx.x);
  const int nb16 = K >> 4;
  const int64_t total_blks = static_cast<int64_t>(n_rows) * nb16;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;

  for (int64_t bi = static_cast<int64_t>(blockIdx.x) * 256 + tid; bi < total_blks; bi += stride) {
    const int r = static_cast<int>(bi / nb16);
    const int b = static_cast<int>(bi - static_cast<int64_t>(r) * nb16);
    const SrcT* xp = x + static_cast<int64_t>(r) * ldx + static_cast<int64_t>(b) * 16;
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      if constexpr (std::is_same_v<SrcT, float>) v[i] = __ldg(xp + i);
      else v[i] = __half2float(__ldg(xp + i));
    }
    uint32_t w0, w1, u0, u1;
    uint8_t s1, s2;
    bw_quant16_nvfp4_regs<ORDER, TWO_TERM>(v, w0, w1, s1, u0, u1, s2);
    reinterpret_cast<uint2*>(a1_codes)[bi] = make_uint2(w0, w1);
    a1_scales[bi] = s1;
    if constexpr (TWO_TERM) {
      reinterpret_cast<uint2*>(a2_codes)[bi] = make_uint2(u0, u1);
      a2_scales[bi] = s2;
    }
  }
}

// Row-major FP32/FP16 -> MXFP4 activation quantizer (dense GEMM, 8-lane sub-warp per 32 elems).
template <typename SrcT, Fp4ActOrder ORDER, bool TWO_TERM>
__global__ void __launch_bounds__(256, 4) k_bw_quant_act_mxfp4(
    const SrcT* __restrict__ x, int64_t ldx, int n_rows, int K,
    uint8_t* __restrict__ a1_codes, uint8_t* __restrict__ a1_scales,
    uint8_t* __restrict__ a2_codes, uint8_t* __restrict__ a2_scales) {
  static_assert(ORDER == Fp4ActOrder::Adjacent || ORDER == Fp4ActOrder::SplitHalf32,
                "MXFP4 supports Adjacent or SplitHalf32");
  const int tid = static_cast<int>(threadIdx.x);
  const int sub_w = tid >> 3;
  const int sub_l = tid & 7;
  const int nb32 = K >> 5;
  const int64_t total_blks = static_cast<int64_t>(n_rows) * nb32;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 32;

  for (int64_t bi = static_cast<int64_t>(blockIdx.x) * 32 + sub_w; bi < total_blks; bi += stride) {
    const int r = static_cast<int>(bi / nb32);
    const int b = static_cast<int>(bi - static_cast<int64_t>(r) * nb32);
    const SrcT* bp = x + static_cast<int64_t>(r) * ldx + static_cast<int64_t>(b) * 32;
    float v0, v1, v2, v3;
    if constexpr (ORDER == Fp4ActOrder::Adjacent) {
      const SrcT* xp = bp + sub_l * 4;
      if constexpr (std::is_same_v<SrcT, float>) {
        v0 = __ldg(xp + 0); v1 = __ldg(xp + 1); v2 = __ldg(xp + 2); v3 = __ldg(xp + 3);
      } else {
        v0 = __half2float(__ldg(xp + 0)); v1 = __half2float(__ldg(xp + 1));
        v2 = __half2float(__ldg(xp + 2)); v3 = __half2float(__ldg(xp + 3));
      }
    } else {
      const int j0 = sub_l * 2;
      if constexpr (std::is_same_v<SrcT, float>) {
        v0 = __ldg(bp + j0);     v1 = __ldg(bp + 16 + j0);
        v2 = __ldg(bp + j0 + 1); v3 = __ldg(bp + 16 + j0 + 1);
      } else {
        v0 = __half2float(__ldg(bp + j0));     v1 = __half2float(__ldg(bp + 16 + j0));
        v2 = __half2float(__ldg(bp + j0 + 1)); v3 = __half2float(__ldg(bp + 16 + j0 + 1));
      }
    }

    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));

    uint8_t s1_b = 0u;
    float inv_s1 = 0.0f;
    ue8m0_scale_from_amax<6>(mx, s1_b, inv_s1);

    const uint8_t b0 = vx::gpu::cvt_f32x2_to_e2m1x2_u8(v0 * inv_s1, v1 * inv_s1);
    const uint8_t b1 = vx::gpu::cvt_f32x2_to_e2m1x2_u8(v2 * inv_s1, v3 * inv_s1);
    reinterpret_cast<uint16_t*>(a1_codes)[bi * 8 + sub_l] =
        static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
    if (sub_l == 0) a1_scales[bi] = s1_b;

    if constexpr (TWO_TERM) {
      const float s1_val = ue8m0_to_f32_dev(s1_b);
      const float2 d0 = __half22float2(fp4x2_to_half2_dev(b0));
      const float2 d1 = __half22float2(fp4x2_to_half2_dev(b1));
      const float r0 = v0 - s1_val * d0.x, r1 = v1 - s1_val * d0.y;
      const float r2 = v2 - s1_val * d1.x, r3 = v3 - s1_val * d1.y;
      float rmx = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
      rmx = fmaxf(rmx, __shfl_xor_sync(0xFFFFFFFFu, rmx, 4));
      rmx = fmaxf(rmx, __shfl_xor_sync(0xFFFFFFFFu, rmx, 2));
      rmx = fmaxf(rmx, __shfl_xor_sync(0xFFFFFFFFu, rmx, 1));
      uint8_t s2_b = 0u;
      float inv_s2 = 0.0f;
      ue8m0_scale_from_amax<6>(rmx, s2_b, inv_s2);
      const uint8_t c0 = vx::gpu::cvt_f32x2_to_e2m1x2_u8(r0 * inv_s2, r1 * inv_s2);
      const uint8_t c1 = vx::gpu::cvt_f32x2_to_e2m1x2_u8(r2 * inv_s2, r3 * inv_s2);
      reinterpret_cast<uint16_t*>(a2_codes)[bi * 8 + sub_l] =
          static_cast<uint16_t>(c0) | (static_cast<uint16_t>(c1) << 8);
      if (sub_l == 0) a2_scales[bi] = s2_b;
    }
  }
}

// pf_x4-swizzled (xh [+ xl]) -> NVFP4 or MXFP4 activation quantizer (dense GEMM when raw_x == nullptr).
// Scales inputs by kPfX4Fp4PreScale (2^-4) so UE4M3 never saturates; epilogue multiplies by xs[r] * 16.0f.
// 100% coalesced: groups of 8 consecutive threads read 8 consecutive rows from pf_x4!
template <bool IS_MX, Fp4ActOrder ORDER, bool TWO_TERM>
__global__ void __launch_bounds__(256, 2) k_bw_quant_act_pfx4_fp4(
    const __half* __restrict__ xh, const __half* __restrict__ xl,
    int n_rows, int K,
    uint8_t* __restrict__ a1_codes, uint8_t* __restrict__ a1_scales,
    uint8_t* __restrict__ a2_codes, uint8_t* __restrict__ a2_scales) {
  const int tid = static_cast<int>(threadIdx.x);
  const int r8 = tid & 7;      // 0..7 consecutive rows (128B coalesced pf_x4 cache line!)
  const int grp = tid >> 3;    // 0..31 groups per CTA
  const int nb32 = K >> 5;
  const int n_rg = (n_rows + 7) >> 3;
  const int64_t total_g = static_cast<int64_t>(n_rg) * nb32;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 32;

  for (int64_t gi = static_cast<int64_t>(blockIdx.x) * 32 + grp; gi < total_g; gi += stride) {
    const int rg = static_cast<int>(gi / nb32);
    const int b32 = static_cast<int>(gi - static_cast<int64_t>(rg) * nb32);
    const int r = rg * 8 + r8;
    if (r >= n_rows) continue;

    const uint4* xh4 = reinterpret_cast<const uint4*>(xh) + vx::kern::pf_x4(r, K) + static_cast<int64_t>(b32) * 32;
    const uint4* xl4 = (TWO_TERM && xl) ? (reinterpret_cast<const uint4*>(xl) + vx::kern::pf_x4(r, K) + static_cast<int64_t>(b32) * 32)
                                        : nullptr;
    float v[32];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint4 vh = __ldg(xh4 + 8 * c);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&vh.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&vh.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&vh.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&vh.w));
      if constexpr (TWO_TERM) {
        if (xl4) {
          const uint4 vl = __ldg(xl4 + 8 * c);
          const float2 l0 = __half22float2(*reinterpret_cast<const __half2*>(&vl.x));
          const float2 l1 = __half22float2(*reinterpret_cast<const __half2*>(&vl.y));
          const float2 l2 = __half22float2(*reinterpret_cast<const __half2*>(&vl.z));
          const float2 l3 = __half22float2(*reinterpret_cast<const __half2*>(&vl.w));
          v[c * 8 + 0] = (f0.x + l0.x) * kPfX4Fp4PreScale; v[c * 8 + 1] = (f0.y + l0.y) * kPfX4Fp4PreScale;
          v[c * 8 + 2] = (f1.x + l1.x) * kPfX4Fp4PreScale; v[c * 8 + 3] = (f1.y + l1.y) * kPfX4Fp4PreScale;
          v[c * 8 + 4] = (f2.x + l2.x) * kPfX4Fp4PreScale; v[c * 8 + 5] = (f2.y + l2.y) * kPfX4Fp4PreScale;
          v[c * 8 + 6] = (f3.x + l3.x) * kPfX4Fp4PreScale; v[c * 8 + 7] = (f3.y + l3.y) * kPfX4Fp4PreScale;
        } else {
          v[c * 8 + 0] = f0.x * kPfX4Fp4PreScale; v[c * 8 + 1] = f0.y * kPfX4Fp4PreScale;
          v[c * 8 + 2] = f1.x * kPfX4Fp4PreScale; v[c * 8 + 3] = f1.y * kPfX4Fp4PreScale;
          v[c * 8 + 4] = f2.x * kPfX4Fp4PreScale; v[c * 8 + 5] = f2.y * kPfX4Fp4PreScale;
          v[c * 8 + 6] = f3.x * kPfX4Fp4PreScale; v[c * 8 + 7] = f3.y * kPfX4Fp4PreScale;
        }
      } else {
        v[c * 8 + 0] = f0.x * kPfX4Fp4PreScale; v[c * 8 + 1] = f0.y * kPfX4Fp4PreScale;
        v[c * 8 + 2] = f1.x * kPfX4Fp4PreScale; v[c * 8 + 3] = f1.y * kPfX4Fp4PreScale;
        v[c * 8 + 4] = f2.x * kPfX4Fp4PreScale; v[c * 8 + 5] = f2.y * kPfX4Fp4PreScale;
        v[c * 8 + 6] = f3.x * kPfX4Fp4PreScale; v[c * 8 + 7] = f3.y * kPfX4Fp4PreScale;
      }
    }

    const int64_t row_code_off = static_cast<int64_t>(r) * (K >> 1) + static_cast<int64_t>(b32) * 16;
    if constexpr (IS_MX) {
      uint4 q1, q2;
      uint8_t s1, s2;
      bw_quant32_mxfp4_regs<ORDER, TWO_TERM>(v, q1, s1, q2, s2);
      *reinterpret_cast<uint4*>(a1_codes + row_code_off) = q1;
      a1_scales[static_cast<int64_t>(r) * nb32 + b32] = s1;
      if constexpr (TWO_TERM) {
        *reinterpret_cast<uint4*>(a2_codes + row_code_off) = q2;
        a2_scales[static_cast<int64_t>(r) * nb32 + b32] = s2;
      }
    } else {
      float lo16[16], hi16[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) { lo16[i] = v[i]; hi16[i] = v[16 + i]; }
      uint32_t w0, w1, w2, w3, u0, u1, u2, u3;
      uint8_t s10, s11, s20, s21;
      bw_quant16_nvfp4_regs<ORDER, TWO_TERM>(lo16, w0, w1, s10, u0, u1, s20);
      bw_quant16_nvfp4_regs<ORDER, TWO_TERM>(hi16, w2, w3, s11, u2, u3, s21);
      *reinterpret_cast<uint4*>(a1_codes + row_code_off) = make_uint4(w0, w1, w2, w3);
      const int64_t sc_off = static_cast<int64_t>(r) * (K >> 4) + static_cast<int64_t>(b32) * 2;
      a1_scales[sc_off + 0] = s10;
      a1_scales[sc_off + 1] = s11;
      if constexpr (TWO_TERM) {
        *reinterpret_cast<uint4*>(a2_codes + row_code_off) = make_uint4(u0, u1, u2, u3);
        a2_scales[sc_off + 0] = s20;
        a2_scales[sc_off + 1] = s21;
      }
    }
  }
}

// =================================================================================================
// 2. Weight Staging Helpers for All 5 FP4 Layouts into XOR-Swizzled SMEM (`BK = 128`, 64 bytes/row)
// =================================================================================================
template <Fp4WeightLayout WLAY, int BN, int NTHREADS = 256>
__device__ __forceinline__ void bw_stage_fp4_b_tile(
    int tid, int kt, int row_begin, int N, int K,
    const uint8_t* __restrict__ w_codes_or_raw,
    const uint8_t* __restrict__ w_scales_opt,
    int64_t row_bytes,
    uint8_t* __restrict__ sm_b_codes,
    uint32_t (*sm_b_scales)[BN]) {
  if constexpr (WLAY == Fp4WeightLayout::RawMxfp4) {
    constexpr int kB16 = BN * 4;
    const int k_half = K >> 1;
    const int nb32 = K >> 5;
#pragma unroll
    for (int i = tid; i < kB16; i += NTHREADS) {
      const int r = i >> 2;
      const int q16 = i & 3;
      const int gr = row_begin + r;
      const bool pred = (gr < N);
      const size_t src_off = static_cast<size_t>(pred ? gr : 0) * k_half + static_cast<size_t>(kt) * 64 + (q16 << 4);
      vx::gpu::cp_async_ca_16B_pred(sm_b_codes + sw64_byte(r, q16 << 4), w_codes_or_raw + src_off, pred);
    }
    if (tid < BN) {
      const int gr = row_begin + tid;
      const bool pred = (gr < N);
      const size_t sc_off = static_cast<size_t>(pred ? gr : 0) * nb32 + static_cast<size_t>(kt) * 4;
      vx::gpu::cp_async_ca_4B_pred(&sm_b_scales[0][tid], w_scales_opt + sc_off, pred);
    }
  } else if constexpr (WLAY == Fp4WeightLayout::RawNvfp4) {
    constexpr int kB16 = BN * 4;
    const int k_half = K >> 1;
    const int nb16 = K >> 4;
#pragma unroll
    for (int i = tid; i < kB16; i += NTHREADS) {
      const int r = i >> 2;
      const int q16 = i & 3;
      const int gr = row_begin + r;
      const bool pred = (gr < N);
      const size_t src_off = static_cast<size_t>(pred ? gr : 0) * k_half + static_cast<size_t>(kt) * 64 + (q16 << 4);
      vx::gpu::cp_async_ca_16B_pred(sm_b_codes + sw64_byte(r, q16 << 4), w_codes_or_raw + src_off, pred);
    }
    constexpr int kScWork = BN * 2;
#pragma unroll
    for (int i = tid; i < kScWork; i += NTHREADS) {
      const int r = i >> 1;
      const int k64 = i & 1;
      const int gr = row_begin + r;
      const bool pred = (gr < N);
      const size_t sc_off = static_cast<size_t>(pred ? gr : 0) * nb16 + static_cast<size_t>(kt) * 8 + k64 * 4;
      vx::gpu::cp_async_ca_4B_pred(&sm_b_scales[k64][r], w_scales_opt + sc_off, pred);
    }
  } else if constexpr (WLAY == Fp4WeightLayout::GgmlNvfp4) {
    constexpr int kWork = BN * 4;
#pragma unroll
    for (int i = tid; i < kWork; i += NTHREADS) {
      const int r = i >> 2;
      const int k64 = (i >> 1) & 1;
      const int h16 = i & 1;
      const int gr = row_begin + r;
      uint4 qv = make_uint4(0u, 0u, 0u, 0u);
      uint32_t sc = 0u;
      if (gr < N) {
        const uint8_t* bp = w_codes_or_raw + static_cast<int64_t>(gr) * row_bytes +
                            static_cast<int64_t>(kt * 2 + k64) * 36;
        if (h16 == 0) sc = sanitize_ue4m3x4(ld_u32_fast_aligned4(bp));
        const uint8_t* qp = bp + 4 + h16 * 16;
        qv = make_uint4(ld_u32_fast_aligned4(qp + 0), ld_u32_fast_aligned4(qp + 4),
                        ld_u32_fast_aligned4(qp + 8), ld_u32_fast_aligned4(qp + 12));
      }
      *reinterpret_cast<uint4*>(sm_b_codes + sw64_byte(r, k64 * 32 + h16 * 16)) = qv;
      if (h16 == 0) sm_b_scales[k64][r] = sc;
    }
  } else if constexpr (WLAY == Fp4WeightLayout::GgmlMxfp4) {
    constexpr int kWork = BN * 4;
#pragma unroll
    for (int i = tid; i < kWork; i += NTHREADS) {
      const int r = i >> 2;
      const int b32 = i & 3;
      const int gr = row_begin + r;
      uint4 qv = make_uint4(0u, 0u, 0u, 0u);
      uint8_t sb = 0u;
      if (gr < N) {
        const uint8_t* bp = w_codes_or_raw + static_cast<int64_t>(gr) * row_bytes +
                            static_cast<int64_t>(kt * 4 + b32) * 17;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(bp);
        const unsigned off = static_cast<unsigned>(addr & 3u);
        const uint32_t* base = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
        const uint32_t w0 = __ldg(base + 0);
        const uint32_t w1 = __ldg(base + 1);
        const uint32_t w2 = __ldg(base + 2);
        const uint32_t w3 = __ldg(base + 3);
        const uint32_t w4 = __ldg(base + 4);
        sb = static_cast<uint8_t>((w0 >> (off * 8u)) & 0xFFu);
        if (sb == 0xFFu) sb = 0u;
        if (off == 3u) {
          qv = make_uint4(w1, w2, w3, w4);
        } else {
          const unsigned sh = (off + 1u) * 8u;
          qv = make_uint4(__funnelshift_r(w0, w1, sh), __funnelshift_r(w1, w2, sh),
                          __funnelshift_r(w2, w3, sh), __funnelshift_r(w3, w4, sh));
        }
      }
      *reinterpret_cast<uint4*>(sm_b_codes + sw64_byte(r, b32 * 16)) = qv;
      reinterpret_cast<uint8_t*>(&sm_b_scales[0][r])[b32] = sb;
    }
  } else if constexpr (WLAY == Fp4WeightLayout::VxNvfp4) {
    constexpr int kWork = BN * 4;
#pragma unroll
    for (int i = tid; i < kWork; i += NTHREADS) {
      const int r = i >> 2;
      const int b32 = i & 3;
      const int k64 = b32 >> 1;
      const int h32 = b32 & 1;
      const int gr = row_begin + r;
      uint4 qv = make_uint4(0u, 0u, 0u, 0u);
      uint16_t s01 = 0u;
      if (gr < N) {
        const uint8_t* bp = w_codes_or_raw + static_cast<int64_t>(gr) * row_bytes +
                            static_cast<int64_t>(kt * 4 + b32) * 18;
        const uint32_t head = ld_unaligned_u32(bp);
        const uint8_t sb0 = static_cast<uint8_t>(head & 0xFFu);
        const uint8_t sb1 = static_cast<uint8_t>((head >> 8) & 0xFFu);
        // T_NVFP4 (VX_NVFP4) stores signed FP8 E4M3FN scales; fold sign bit into E2M1 nibble sign bits for unsigned UE4M3 MMA!
        const uint32_t flip0 = (sb0 & 0x80u) ? 0x88888888u : 0u;
        const uint32_t flip1 = (sb1 & 0x80u) ? 0x88888888u : 0u;
        const uint32_t u0 = ((sb0 & 0x7Fu) == 0x7Fu) ? 0u : static_cast<uint32_t>(sb0 & 0x7Fu);
        const uint32_t u1 = ((sb1 & 0x7Fu) == 0x7Fu) ? 0u : static_cast<uint32_t>(sb1 & 0x7Fu);
        s01 = static_cast<uint16_t>(u0 | (u1 << 8));
        const uint8_t* qp = bp + 2;
        const uint32_t w0 = ld_unaligned_u32(qp + 0);
        const uint32_t w1 = ld_unaligned_u32(qp + 4);
        const uint32_t w2 = ld_unaligned_u32(qp + 8);
        const uint32_t w3 = ld_unaligned_u32(qp + 12);
        const uint32_t lo0 = ((w0 & 0x0F0F0F0Fu) | ((w2 & 0x0F0F0F0Fu) << 4)) ^ flip0;
        const uint32_t lo1 = ((w1 & 0x0F0F0F0Fu) | ((w3 & 0x0F0F0F0Fu) << 4)) ^ flip0;
        const uint32_t hi0 = (((w0 >> 4) & 0x0F0F0F0Fu) | (w2 & 0xF0F0F0F0u)) ^ flip1;
        const uint32_t hi1 = (((w1 >> 4) & 0x0F0F0F0Fu) | (w3 & 0xF0F0F0F0u)) ^ flip1;
        qv = make_uint4(lo0, lo1, hi0, hi1);
      }
      *reinterpret_cast<uint4*>(sm_b_codes + sw64_byte(r, b32 * 16)) = qv;
      reinterpret_cast<uint16_t*>(&sm_b_scales[k64][r])[h32] = s01;
    }
  }
}

// Shared SMEM layout for both Dense and MoE 5th-gen FP4 GEMMs (<= 36 KiB -> >= 2 CTAs/SM on 99 KiB sm_120a/121a).
template <bool IS_MX, bool TWO_TERM, int BM, int BN, int STAGES>
struct alignas(128) BwFp4Smem {
  static constexpr int kScK = IS_MX ? 1 : 2;
  alignas(128) uint8_t a1_codes[STAGES][BM * 64];
  alignas(16) uint32_t a1_scales[STAGES][kScK][BM];
  alignas(128) uint8_t a2_codes[TWO_TERM ? STAGES : 1][TWO_TERM ? (BM * 64) : 16];
  alignas(16) uint32_t a2_scales[TWO_TERM ? STAGES : 1][kScK][TWO_TERM ? BM : 1];
  alignas(128) uint8_t b_codes[STAGES][BN * 64];
  alignas(16) uint32_t b_scales[STAGES][kScK][BN];
  alignas(16) int s_x[BM];
  alignas(16) int s_o[BM];
  alignas(16) float s_w[BM];
  alignas(16) float s_s[BM];
};

// =================================================================================================
// 3A. Dense 5th-Gen `m16n8k64` Block-Scaled Prefill GEMM (`a1/a2` pre-quantized in scratch)
//     Family 1 (Compact 36 KiB SMEM, 256t, 2 CTAs/SM): `128x128` 1T / `64x128` 2T + Deterministic Split-K
//     Family 2 (Large 81 KiB Dynamic SMEM, 512t, 3-Stage 1-Barrier Ring): `128x256` 1T / `128x128` 2T
//     (ported from BlackwellXceed-Dense bxd-v031 -> 1,240-1,343 TFLOPS on RTX 5090!).
// =================================================================================================
template <Fp4WeightLayout WLAY, bool TWO_TERM, int BM, int BN, bool SPLIT_K = false>
__global__ void __launch_bounds__(256, 2) k_bw_fp4_dense_sm120(
    const vx::kern::PfGemmArgs a,
    const uint8_t* __restrict__ w_scales_opt,
    const uint8_t* __restrict__ a1_codes,
    const uint8_t* __restrict__ a1_scales,
    const uint8_t* __restrict__ a2_codes,
    const uint8_t* __restrict__ a2_scales,
    const float* __restrict__ xs_opt,
    float out_scale,
    int group_m,
    int split_k = 1,
    float* __restrict__ d_split_partial = nullptr,
    unsigned int* __restrict__ d_split_cnt = nullptr) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  static constexpr bool kIsMx = fp4_layout_is_mxfp4(WLAY);
  static constexpr int kWM = BM / 2;       // 2 token warps
  static constexpr int kWN = BN / 4;       // 4 row warps
  static constexpr int kMmaM = kWM / 16;   // 2 (BM=64) or 4 (BM=128)
  static constexpr int kMmaN = kWN / 8;    // 2 (BN=64) or 4 (BN=128)

  __shared__ BwFp4Smem<kIsMx, TWO_TERM, BM, BN, 2> sm;

  const int N = a.M;
  const int K = a.K;
  const int nkt = K >> 7;
  const int k_half = K >> 1;
  const int nb_sc = kIsMx ? (K >> 5) : (K >> 4);

  const int tok_tiles = (a.n_tok + BM - 1) / BM;
  const int row_tiles = (N + BN - 1) / BN;
  const int cta_id = static_cast<int>(blockIdx.x);
  if (cta_id >= tok_tiles * row_tiles) return;

  const int gm = max(1, min(group_m, tok_tiles));
  const int num_pid_in_group = gm * row_tiles;
  const int group_id = cta_id / num_pid_in_group;
  const int first_m = group_id * gm;
  const int group_size_m = min(tok_tiles - first_m, gm);
  const int rem = cta_id - group_id * num_pid_in_group;
  const int tok_tile = first_m + (rem % group_size_m);
  const int row_tile = rem / group_size_m;
  const int token_begin = tok_tile * BM;
  const int row_begin = row_tile * BN;
  const int ntok = min(BM, a.n_tok - token_begin);
  if (ntok <= 0 || row_begin >= N) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;
  const int warp_n = warp & 3;

  auto issue_stage = [&](int stage, int kt) {
    constexpr int kA16 = BM * 4;
#pragma unroll
    for (int i = tid; i < kA16; i += 256) {
      const int r = i >> 2;
      const int q16 = i & 3;
      const bool pred = (r < ntok);
      const size_t src_off = static_cast<size_t>(pred ? (token_begin + r) : 0) * k_half +
                             static_cast<size_t>(kt) * 64 + (q16 << 4);
      vx::gpu::cp_async_cg_16B_pred(sm.a1_codes[stage] + sw64_byte(r, q16 << 4), a1_codes + src_off, pred);
      if constexpr (TWO_TERM) {
        vx::gpu::cp_async_cg_16B_pred(sm.a2_codes[stage] + sw64_byte(r, q16 << 4), a2_codes + src_off, pred);
      }
    }
    if constexpr (kIsMx) {
      if (tid < BM) {
        const bool pred = (tid < ntok);
        const size_t sc_off = static_cast<size_t>(pred ? (token_begin + tid) : 0) * nb_sc + static_cast<size_t>(kt) * 4;
        vx::gpu::cp_async_ca_4B_pred(&sm.a1_scales[stage][0][tid], a1_scales + sc_off, pred);
        if constexpr (TWO_TERM) {
          vx::gpu::cp_async_ca_4B_pred(&sm.a2_scales[stage][0][tid], a2_scales + sc_off, pred);
        }
      }
    } else {
      constexpr int kASc = BM * 2;
#pragma unroll
      for (int i = tid; i < kASc; i += 256) {
        const int r = i >> 1;
        const int k64 = i & 1;
        const bool pred = (r < ntok);
        const size_t sc_off = static_cast<size_t>(pred ? (token_begin + r) : 0) * nb_sc +
                              static_cast<size_t>(kt) * 8 + k64 * 4;
        vx::gpu::cp_async_ca_4B_pred(&sm.a1_scales[stage][k64][r], a1_scales + sc_off, pred);
        if constexpr (TWO_TERM) {
          vx::gpu::cp_async_ca_4B_pred(&sm.a2_scales[stage][k64][r], a2_scales + sc_off, pred);
        }
      }
    }
    bw_stage_fp4_b_tile<WLAY, BN, 256>(tid, kt, row_begin, N, K, a.w, w_scales_opt, a.row_bytes,
                                       sm.b_codes[stage], sm.b_scales[stage]);
    vx::gpu::cp_async_commit();
  };

  const int a_matrix = lane >> 3;
  const int a_row_off = (lane & 7) + ((a_matrix & 1) << 3);
  const int a_col_byte = (a_matrix >> 1) * 16;
  const int b4_row_off = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int b4_col_byte = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
  const int sfb_row = lane >> 2;

  float acc[kMmaM][kMmaN][4] = {};

  {
    const int k_begin = SPLIT_K ? ((nkt * static_cast<int>(blockIdx.y)) / max(1, split_k)) : 0;
    const int k_end = SPLIT_K ? ((nkt * (static_cast<int>(blockIdx.y) + 1)) / max(1, split_k)) : nkt;

    if (k_begin < k_end) issue_stage(0, k_begin);

    for (int kt = k_begin; kt < k_end; ++kt) {
      const int local_kt = kt - k_begin;
      if (kt + 1 < k_end) {
        issue_stage((local_kt + 1) & 1, kt + 1);
        vx::gpu::cp_async_wait<1>();
      } else {
        vx::gpu::cp_async_wait<0>();
      }
      __syncthreads();

      const int st = local_kt & 1;
      auto run_k64 = [&]<int K64>() {
        constexpr int kScSlot = kIsMx ? 0 : K64;
        auto do_mma = [&](float& d0, float& d1, float& d2, float& d3,
                          uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                          uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
          if constexpr (kIsMx) {
            constexpr int kMxBid = (K64 == 0) ? 0 : 2;
            mma_m16n8k64_mxfp4_ue8m0_sel<kMxBid>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
          } else {
            vx::gpu::mma_m16n8k64_nvfp4_ue4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
          }
        };
        if constexpr (!TWO_TERM) {
          uint32_t bf[kMmaN][2];
          uint32_t bsc[kMmaN];
#pragma unroll
          for (int p = 0; p < kMmaN / 2; ++p) {
            const int r_base = warp_n * kWN + p * 16;
            uint32_t b4[4];
            vx::gpu::ldmatrix_m8n8_x4_b16(b4, sm.b_codes[st] + sw64_byte(r_base + b4_row_off, K64 * 32 + b4_col_byte));
            bf[p * 2][0] = b4[0]; bf[p * 2][1] = b4[1];
            bf[p * 2 + 1][0] = b4[2]; bf[p * 2 + 1][1] = b4[3];
            uint32_t s0 = sm.b_scales[st][kScSlot][r_base + sfb_row];
            uint32_t s1 = sm.b_scales[st][kScSlot][r_base + 8 + sfb_row];
            if constexpr (WLAY == Fp4WeightLayout::RawMxfp4) { s0 = sanitize_ue8m0x4(s0); s1 = sanitize_ue8m0x4(s1); }
            else if constexpr (WLAY == Fp4WeightLayout::RawNvfp4) { s0 = sanitize_ue4m3x4(s0); s1 = sanitize_ue4m3x4(s1); }
            bsc[p * 2] = s0; bsc[p * 2 + 1] = s1;
          }
#pragma unroll
          for (int mm = 0; mm < kMmaM; ++mm) {
            const int m_base = warp_m * kWM + mm * 16;
            uint32_t af[4];
            vx::gpu::ldmatrix_m8n8_x4_b16(af, sm.a1_codes[st] + sw64_byte(m_base + a_row_off, K64 * 32 + a_col_byte));
            const uint32_t raw_sa = sm.a1_scales[st][kScSlot][m_base + sfa_row];
            const uint32_t asc = kIsMx ? sanitize_ue8m0x4(raw_sa) : sanitize_ue4m3x4(raw_sa);
#pragma unroll
            for (int mn = 0; mn < kMmaN; ++mn) {
              do_mma(acc[mm][mn][0], acc[mm][mn][1], acc[mm][mn][2], acc[mm][mn][3],
                     af[0], af[1], af[2], af[3], bf[mn][0], bf[mn][1], asc, bsc[mn]);
            }
          }
        } else {
          uint32_t bf[kMmaN][2];
          uint32_t bsc[kMmaN];
#pragma unroll
          for (int p = 0; p < kMmaN / 2; ++p) {
            const int r_base = warp_n * kWN + p * 16;
            uint32_t b4[4];
            vx::gpu::ldmatrix_m8n8_x4_b16(b4, sm.b_codes[st] + sw64_byte(r_base + b4_row_off, K64 * 32 + b4_col_byte));
            bf[p * 2][0] = b4[0]; bf[p * 2][1] = b4[1];
            bf[p * 2 + 1][0] = b4[2]; bf[p * 2 + 1][1] = b4[3];
            uint32_t s0 = sm.b_scales[st][kScSlot][r_base + sfb_row];
            uint32_t s1 = sm.b_scales[st][kScSlot][r_base + 8 + sfb_row];
            if constexpr (WLAY == Fp4WeightLayout::RawMxfp4) { s0 = sanitize_ue8m0x4(s0); s1 = sanitize_ue8m0x4(s1); }
            else if constexpr (WLAY == Fp4WeightLayout::RawNvfp4) { s0 = sanitize_ue4m3x4(s0); s1 = sanitize_ue4m3x4(s1); }
            bsc[p * 2] = s0; bsc[p * 2 + 1] = s1;
          }
          uint32_t af[kMmaM][4];
          uint32_t asc[kMmaM];
#pragma unroll
          for (int mm = 0; mm < kMmaM; ++mm) {
            const int m_base = warp_m * kWM + mm * 16;
            vx::gpu::ldmatrix_m8n8_x4_b16(af[mm], sm.a1_codes[st] + sw64_byte(m_base + a_row_off, K64 * 32 + a_col_byte));
            const uint32_t raw_sa = sm.a1_scales[st][kScSlot][m_base + sfa_row];
            asc[mm] = kIsMx ? sanitize_ue8m0x4(raw_sa) : sanitize_ue4m3x4(raw_sa);
          }
#pragma unroll
          for (int mm = 0; mm < kMmaM; ++mm)
#pragma unroll
            for (int mn = 0; mn < kMmaN; ++mn)
              do_mma(acc[mm][mn][0], acc[mm][mn][1], acc[mm][mn][2], acc[mm][mn][3],
                     af[mm][0], af[mm][1], af[mm][2], af[mm][3], bf[mn][0], bf[mn][1], asc[mm], bsc[mn]);
#pragma unroll
          for (int mm = 0; mm < kMmaM; ++mm) {
            const int m_base = warp_m * kWM + mm * 16;
            vx::gpu::ldmatrix_m8n8_x4_b16(af[mm], sm.a2_codes[st] + sw64_byte(m_base + a_row_off, K64 * 32 + a_col_byte));
            const uint32_t raw_sa = sm.a2_scales[st][kScSlot][m_base + sfa_row];
            asc[mm] = kIsMx ? sanitize_ue8m0x4(raw_sa) : sanitize_ue4m3x4(raw_sa);
          }
#pragma unroll
          for (int mm = 0; mm < kMmaM; ++mm)
#pragma unroll
            for (int mn = 0; mn < kMmaN; ++mn)
              do_mma(acc[mm][mn][0], acc[mm][mn][1], acc[mm][mn][2], acc[mm][mn][3],
                     af[mm][0], af[mm][1], af[mm][2], af[mm][3], bf[mn][0], bf[mn][1], asc[mm], bsc[mn]);
        }
      };
      run_k64.template operator()<0>();
      run_k64.template operator()<1>();
      __syncthreads();
    }
  }
  vx::gpu::cp_async_wait<0>();

  if constexpr (SPLIT_K) {
    const int split_id = static_cast<int>(blockIdx.y);
    const int eff_sk = max(1, split_k);
    constexpr int kRegsPerThread = kMmaM * kMmaN * 4;
    constexpr int kTileElems = 256 * kRegsPerThread;  // Exact BM * BN
    const size_t tile_base = static_cast<size_t>(cta_id) * static_cast<size_t>(eff_sk) * kTileElems;
    float* my_dst = d_split_partial + tile_base + static_cast<size_t>(split_id) * kTileElems;
    int ridx = 0;
#pragma unroll
    for (int mm = 0; mm < kMmaM; ++mm) {
#pragma unroll
      for (int mn = 0; mn < kMmaN; ++mn) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          my_dst[ridx * 256 + tid] = acc[mm][mn][j];
          ++ridx;
        }
      }
    }
    __syncthreads();
    __threadfence();
    __shared__ int s_is_last;
    if (tid == 0) {
      const unsigned int prev = atomicAdd(d_split_cnt + cta_id, 1u);
      const int last = (static_cast<int>(prev) + 1 == eff_sk) ? 1 : 0;
      if (last) d_split_cnt[cta_id] = 0u;
      s_is_last = last;
    }
    __syncthreads();
    if (!s_is_last) return;
    __threadfence();

    ridx = 0;
#pragma unroll
    for (int mm = 0; mm < kMmaM; ++mm) {
#pragma unroll
      for (int mn = 0; mn < kMmaN; ++mn) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float sum = 0.0f;
#pragma unroll 1
          for (int s = 0; s < eff_sk; ++s) {
            const float* p_val = d_split_partial + tile_base + static_cast<size_t>(s) * kTileElems + static_cast<size_t>(ridx) * 256 + tid;
            float val;
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(p_val));
            sum += val;
          }
          acc[mm][mn][j] = sum;
          ++ridx;
        }
      }
    }
  }

  const int group = lane >> 2;
  const int tig = lane & 3;
#pragma unroll
  for (int mm = 0; mm < kMmaM; ++mm) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tok_loc = warp_m * kWM + mm * 16 + group + h * 8;
      if (tok_loc >= ntok) continue;
      const int orow = token_begin + tok_loc;
      const float row_sc = xs_opt ? (__ldg(xs_opt + orow) * kPfX4Fp4PostScale * out_scale) : out_scale;
#pragma unroll
      for (int mn = 0; mn < kMmaN; ++mn) {
        const int col0 = row_begin + warp_n * kWN + mn * 8 + tig * 2;
        if (col0 < N)
          a.y[static_cast<int64_t>(orow) * a.ldy + col0] = vx::kern::epilogue(a.epi, acc[mm][mn][h * 2 + 0] * row_sc);
        if (col0 + 1 < N)
          a.y[static_cast<int64_t>(orow) * a.ldy + col0 + 1] = vx::kern::epilogue(a.epi, acc[mm][mn][h * 2 + 1] * row_sc);
      }
    }
  }
#else
  (void)a; (void)w_scales_opt; (void)a1_codes; (void)a1_scales; (void)a2_codes; (void)a2_scales;
  (void)xs_opt; (void)out_scale; (void)group_m; (void)split_k; (void)d_split_partial; (void)d_split_cnt;
#endif
}

// ---- Kernel Family 2 (Large 81 KiB Dynamic SMEM, 512t = 16 warps, 3-Stage 1-Barrier Ring Buffer!) ----
template <bool IS_MX>
struct alignas(128) BwFp4SmemLarge1T {
  static constexpr int kBM = 128;
  static constexpr int kBN = 256;
  static constexpr int kBK = 128;
  static constexpr int kStages = 3;
  static constexpr int kScK = IS_MX ? 1 : 2;
  alignas(128) uint8_t a1_codes[kStages][kBM * 64];     // 24 KiB
  alignas(128) uint8_t b_codes[kStages][kBN * 64];      // 48 KiB
  alignas(16) uint32_t a1_scales[kStages][kScK][kBM];   // 1.5..3 KiB
  alignas(16) uint32_t b_scales[kStages][kScK][kBN];    // 3..6 KiB
};  // <= 81.0 KiB (`<= 99 KiB` on sm_120a/121a -> 1 CTA/SM, 16 warps = 4 warps/scheduler!)

template <bool IS_MX>
struct alignas(128) BwFp4SmemLarge2T {
  static constexpr int kBM = 128;
  static constexpr int kBN = 128;
  static constexpr int kBK = 128;
  static constexpr int kStages = 3;
  static constexpr int kScK = IS_MX ? 1 : 2;
  alignas(128) uint8_t a1_codes[kStages][kBM * 64];     // 24 KiB
  alignas(128) uint8_t a2_codes[kStages][kBM * 64];     // 24 KiB
  alignas(128) uint8_t b_codes[kStages][kBN * 64];      // 24 KiB
  alignas(16) uint32_t a1_scales[kStages][kScK][kBM];   // 1.5..3 KiB
  alignas(16) uint32_t a2_scales[kStages][kScK][kBM];   // 1.5..3 KiB
  alignas(16) uint32_t b_scales[kStages][kScK][kBN];    // 1.5..3 KiB
};  // <= 81.0 KiB!

template <Fp4WeightLayout WLAY>
__global__ void __launch_bounds__(512, 1) k_bw_fp4_dense_large_1t_s3_sm120(
    const vx::kern::PfGemmArgs a,
    const uint8_t* __restrict__ w_scales_opt,
    const uint8_t* __restrict__ a1_codes,
    const uint8_t* __restrict__ a1_scales,
    const float* __restrict__ xs_opt,
    float out_scale,
    int group_m) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  static constexpr bool kIsMx = fp4_layout_is_mxfp4(WLAY);
  using Sm = BwFp4SmemLarge1T<kIsMx>;
  static constexpr int kBM = Sm::kBM;  // 128
  static constexpr int kBN = Sm::kBN;  // 256
  static constexpr int kWM = 64;       // 2 warps along M -> 4 x 16
  static constexpr int kWN = 32;       // 8 warps along N -> 4 x 8
  static constexpr int kMmaM = 4;
  static constexpr int kMmaN = 4;

  extern __shared__ __align__(128) uint8_t sm_raw[];
  Sm& sm = *reinterpret_cast<Sm*>(sm_raw);

  const int N = a.M;
  const int K = a.K;
  const int nkt = K >> 7;
  const int k_half = K >> 1;
  const int nb_sc = kIsMx ? (K >> 5) : (K >> 4);

  const int tok_tiles = (a.n_tok + kBM - 1) / kBM;
  const int row_tiles = (N + kBN - 1) / kBN;
  const int cta_id = static_cast<int>(blockIdx.x);
  if (cta_id >= tok_tiles * row_tiles) return;

  const int gm = max(1, min(group_m, tok_tiles));
  const int num_pid_in_group = gm * row_tiles;
  const int group_id = cta_id / num_pid_in_group;
  const int first_m = group_id * gm;
  const int group_size_m = min(tok_tiles - first_m, gm);
  const int rem = cta_id - group_id * num_pid_in_group;
  const int tok_tile = first_m + (rem % group_size_m);
  const int row_tile = rem / group_size_m;
  const int token_begin = tok_tile * kBM;
  const int row_begin = row_tile * kBN;
  const int ntok = min(kBM, a.n_tok - token_begin);
  if (ntok <= 0 || row_begin >= N) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 3;  // 0..1
  const int warp_n = warp & 7;   // 0..7

  const int a_r = tid >> 2;
  const int a_c16 = tid & 3;
  const bool a_pred = (a_r < ntok);
  const int a_dst_off = sw64_byte(a_r, a_c16 << 4);
  const uint8_t* a_src_base = a1_codes + static_cast<size_t>(a_pred ? (token_begin + a_r) : 0) * k_half + (a_c16 << 4);

  auto issue_stage = [&](int stage, int kt) {
    vx::gpu::cp_async_cg_16B_pred(sm.a1_codes[stage] + a_dst_off, a_src_base + static_cast<size_t>(kt) * 64, a_pred);
    if constexpr (kIsMx) {
      if (tid < kBM) {
        const bool pred = (tid < ntok);
        const size_t sc_off = static_cast<size_t>(pred ? (token_begin + tid) : 0) * nb_sc + static_cast<size_t>(kt) * 4;
        vx::gpu::cp_async_ca_4B_pred(&sm.a1_scales[stage][0][tid], a1_scales + sc_off, pred);
      }
    } else {
      if (tid < kBM * 2) {
        const int r = tid >> 1;
        const int k64 = tid & 1;
        const bool pred = (r < ntok);
        const size_t sc_off = static_cast<size_t>(pred ? (token_begin + r) : 0) * nb_sc +
                              static_cast<size_t>(kt) * 8 + k64 * 4;
        vx::gpu::cp_async_ca_4B_pred(&sm.a1_scales[stage][k64][r], a1_scales + sc_off, pred);
      }
    }
    bw_stage_fp4_b_tile<WLAY, kBN, 512>(tid, kt, row_begin, N, K, a.w, w_scales_opt, a.row_bytes,
                                        sm.b_codes[stage], sm.b_scales[stage]);
    vx::gpu::cp_async_commit();
  };

  const int a_matrix = lane >> 3;
  const int a_row_off = (lane & 7) + ((a_matrix & 1) << 3);
  const int a_col_byte = (a_matrix >> 1) * 16;
  const int b4_row_off = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int b4_col_byte = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
  const int sfb_row = lane >> 2;

  float acc[kMmaM][kMmaN][4] = {};

  if (nkt > 0) issue_stage(0, 0);
  if (nkt > 1) issue_stage(1, 1);

  for (int kt = 0; kt < nkt; ++kt) {
    if (kt + 1 < nkt) vx::gpu::cp_async_wait<1>();
    else vx::gpu::cp_async_wait<0>();
    __syncthreads();
    if (kt + 2 < nkt) issue_stage((kt + 2) % 3, kt + 2);

    const int st = kt % 3;
    auto run_k64 = [&]<int K64>() {
      constexpr int kScSlot = kIsMx ? 0 : K64;
      auto do_mma = [&](float& d0, float& d1, float& d2, float& d3,
                        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                        uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
        if constexpr (kIsMx) {
          constexpr int kMxBid = (K64 == 0) ? 0 : 2;
          mma_m16n8k64_mxfp4_ue8m0_sel<kMxBid>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        } else {
          vx::gpu::mma_m16n8k64_nvfp4_ue4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
      };

      uint32_t bf[4][2];
      uint32_t bsc[4];
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r0 = warp_n * kWN + p * 16;
        uint32_t b4[4];
        vx::gpu::ldmatrix_m8n8_x4_b16(b4, sm.b_codes[st] + sw64_byte(r0 + b4_row_off, K64 * 32 + b4_col_byte));
        bf[p * 2][0] = b4[0]; bf[p * 2][1] = b4[1];
        bf[p * 2 + 1][0] = b4[2]; bf[p * 2 + 1][1] = b4[3];
        uint32_t s0 = sm.b_scales[st][kScSlot][r0 + sfb_row];
        uint32_t s1 = sm.b_scales[st][kScSlot][r0 + 8 + sfb_row];
        if constexpr (WLAY == Fp4WeightLayout::RawMxfp4) { s0 = sanitize_ue8m0x4(s0); s1 = sanitize_ue8m0x4(s1); }
        else if constexpr (WLAY == Fp4WeightLayout::RawNvfp4) { s0 = sanitize_ue4m3x4(s0); s1 = sanitize_ue4m3x4(s1); }
        bsc[p * 2] = s0; bsc[p * 2 + 1] = s1;
      }

      uint32_t af_cur[4];
      uint32_t asc_cur;
      {
        const int mb0 = warp_m * kWM;
        vx::gpu::ldmatrix_m8n8_x4_b16(af_cur, sm.a1_codes[st] + sw64_byte(mb0 + a_row_off, K64 * 32 + a_col_byte));
        const uint32_t raw_sa = sm.a1_scales[st][kScSlot][mb0 + sfa_row];
        asc_cur = kIsMx ? sanitize_ue8m0x4(raw_sa) : sanitize_ue4m3x4(raw_sa);
      }
#pragma unroll
      for (int mm = 0; mm < kMmaM; ++mm) {
        uint32_t af_nxt[4];
        uint32_t asc_nxt = 0u;
        if (mm + 1 < kMmaM) {
          const int mbn = warp_m * kWM + (mm + 1) * 16;
          vx::gpu::ldmatrix_m8n8_x4_b16(af_nxt, sm.a1_codes[st] + sw64_byte(mbn + a_row_off, K64 * 32 + a_col_byte));
          const uint32_t raw_sa = sm.a1_scales[st][kScSlot][mbn + sfa_row];
          asc_nxt = kIsMx ? sanitize_ue8m0x4(raw_sa) : sanitize_ue4m3x4(raw_sa);
        }
#pragma unroll
        for (int mn = 0; mn < kMmaN; ++mn) {
          do_mma(acc[mm][mn][0], acc[mm][mn][1], acc[mm][mn][2], acc[mm][mn][3],
                 af_cur[0], af_cur[1], af_cur[2], af_cur[3],
                 bf[mn][0], bf[mn][1], asc_cur, bsc[mn]);
        }
        if (mm + 1 < kMmaM) {
          af_cur[0] = af_nxt[0]; af_cur[1] = af_nxt[1];
          af_cur[2] = af_nxt[2]; af_cur[3] = af_nxt[3];
          asc_cur = asc_nxt;
        }
      }
    };
    run_k64.template operator()<0>();
    run_k64.template operator()<1>();
  }

  const int group = lane >> 2;
  const int tig = lane & 3;
#pragma unroll
  for (int mm = 0; mm < kMmaM; ++mm) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tok_loc = warp_m * kWM + mm * 16 + group + h * 8;
      if (tok_loc >= ntok) continue;
      const int orow = token_begin + tok_loc;
      const float row_sc = xs_opt ? (__ldg(xs_opt + orow) * kPfX4Fp4PostScale * out_scale) : out_scale;
#pragma unroll
      for (int mn = 0; mn < kMmaN; ++mn) {
        const int col0 = row_begin + warp_n * kWN + mn * 8 + tig * 2;
        if (col0 < N)
          a.y[static_cast<int64_t>(orow) * a.ldy + col0] = vx::kern::epilogue(a.epi, acc[mm][mn][h * 2 + 0] * row_sc);
        if (col0 + 1 < N)
          a.y[static_cast<int64_t>(orow) * a.ldy + col0 + 1] = vx::kern::epilogue(a.epi, acc[mm][mn][h * 2 + 1] * row_sc);
      }
    }
  }
#else
  (void)a; (void)w_scales_opt; (void)a1_codes; (void)a1_scales; (void)xs_opt; (void)out_scale; (void)group_m;
#endif
}

template <Fp4WeightLayout WLAY>
__global__ void __launch_bounds__(512, 1) k_bw_fp4_dense_large_2t_s3_sm120(
    const vx::kern::PfGemmArgs a,
    const uint8_t* __restrict__ w_scales_opt,
    const uint8_t* __restrict__ a1_codes,
    const uint8_t* __restrict__ a1_scales,
    const uint8_t* __restrict__ a2_codes,
    const uint8_t* __restrict__ a2_scales,
    const float* __restrict__ xs_opt,
    float out_scale,
    int group_m) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  static constexpr bool kIsMx = fp4_layout_is_mxfp4(WLAY);
  using Sm = BwFp4SmemLarge2T<kIsMx>;
  static constexpr int kBM = Sm::kBM;  // 128
  static constexpr int kBN = Sm::kBN;  // 128
  static constexpr int kWM = 32;       // 4 warps along M -> 2 x 16
  static constexpr int kWN = 32;       // 4 warps along N -> 4 x 8
  static constexpr int kMmaM = 2;
  static constexpr int kMmaN = 4;

  extern __shared__ __align__(128) uint8_t sm_raw[];
  Sm& sm = *reinterpret_cast<Sm*>(sm_raw);

  const int N = a.M;
  const int K = a.K;
  const int nkt = K >> 7;
  const int k_half = K >> 1;
  const int nb_sc = kIsMx ? (K >> 5) : (K >> 4);

  const int tok_tiles = (a.n_tok + kBM - 1) / kBM;
  const int row_tiles = (N + kBN - 1) / kBN;
  const int cta_id = static_cast<int>(blockIdx.x);
  if (cta_id >= tok_tiles * row_tiles) return;

  const int gm = max(1, min(group_m, tok_tiles));
  const int num_pid_in_group = gm * row_tiles;
  const int group_id = cta_id / num_pid_in_group;
  const int first_m = group_id * gm;
  const int group_size_m = min(tok_tiles - first_m, gm);
  const int rem = cta_id - group_id * num_pid_in_group;
  const int tok_tile = first_m + (rem % group_size_m);
  const int row_tile = rem / group_size_m;
  const int token_begin = tok_tile * kBM;
  const int row_begin = row_tile * kBN;
  const int ntok = min(kBM, a.n_tok - token_begin);
  if (ntok <= 0 || row_begin >= N) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;  // 0..3
  const int warp_n = warp & 3;   // 0..3

  const int a_r = tid >> 2;
  const int a_c16 = tid & 3;
  const bool a_pred = (a_r < ntok);
  const int a_dst_off = sw64_byte(a_r, a_c16 << 4);
  const size_t a_row_off = static_cast<size_t>(a_pred ? (token_begin + a_r) : 0) * k_half + (a_c16 << 4);

  auto issue_stage = [&](int stage, int kt) {
    const size_t a_off = a_row_off + static_cast<size_t>(kt) * 64;
    vx::gpu::cp_async_cg_16B_pred(sm.a1_codes[stage] + a_dst_off, a1_codes + a_off, a_pred);
    vx::gpu::cp_async_cg_16B_pred(sm.a2_codes[stage] + a_dst_off, a2_codes + a_off, a_pred);
    if constexpr (kIsMx) {
      if (tid < kBM) {
        const bool pred = (tid < ntok);
        const size_t sc_off = static_cast<size_t>(pred ? (token_begin + tid) : 0) * nb_sc + static_cast<size_t>(kt) * 4;
        vx::gpu::cp_async_ca_4B_pred(&sm.a1_scales[stage][0][tid], a1_scales + sc_off, pred);
        vx::gpu::cp_async_ca_4B_pred(&sm.a2_scales[stage][0][tid], a2_scales + sc_off, pred);
      }
    } else {
      if (tid < kBM * 2) {
        const int r = tid >> 1;
        const int k64 = tid & 1;
        const bool pred = (r < ntok);
        const size_t sc_off = static_cast<size_t>(pred ? (token_begin + r) : 0) * nb_sc +
                              static_cast<size_t>(kt) * 8 + k64 * 4;
        vx::gpu::cp_async_ca_4B_pred(&sm.a1_scales[stage][k64][r], a1_scales + sc_off, pred);
        vx::gpu::cp_async_ca_4B_pred(&sm.a2_scales[stage][k64][r], a2_scales + sc_off, pred);
      }
    }
    bw_stage_fp4_b_tile<WLAY, kBN, 512>(tid, kt, row_begin, N, K, a.w, w_scales_opt, a.row_bytes,
                                        sm.b_codes[stage], sm.b_scales[stage]);
    vx::gpu::cp_async_commit();
  };

  const int a_matrix = lane >> 3;
  const int a_row_off_l = (lane & 7) + ((a_matrix & 1) << 3);
  const int a_col_byte = (a_matrix >> 1) * 16;
  const int b4_row_off = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int b4_col_byte = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
  const int sfb_row = lane >> 2;

  float acc[kMmaM][kMmaN][4] = {};

  if (nkt > 0) issue_stage(0, 0);
  if (nkt > 1) issue_stage(1, 1);

  for (int kt = 0; kt < nkt; ++kt) {
    if (kt + 1 < nkt) vx::gpu::cp_async_wait<1>();
    else vx::gpu::cp_async_wait<0>();
    __syncthreads();
    if (kt + 2 < nkt) issue_stage((kt + 2) % 3, kt + 2);

    const int st = kt % 3;
    auto run_k64 = [&]<int K64>() {
      constexpr int kScSlot = kIsMx ? 0 : K64;
      auto do_mma = [&](float& d0, float& d1, float& d2, float& d3,
                        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                        uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
        if constexpr (kIsMx) {
          constexpr int kMxBid = (K64 == 0) ? 0 : 2;
          mma_m16n8k64_mxfp4_ue8m0_sel<kMxBid>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        } else {
          vx::gpu::mma_m16n8k64_nvfp4_ue4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
      };

      uint32_t bf[4][2];
      uint32_t bsc[4];
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r0 = warp_n * kWN + p * 16;
        uint32_t b4[4];
        vx::gpu::ldmatrix_m8n8_x4_b16(b4, sm.b_codes[st] + sw64_byte(r0 + b4_row_off, K64 * 32 + b4_col_byte));
        bf[p * 2][0] = b4[0]; bf[p * 2][1] = b4[1];
        bf[p * 2 + 1][0] = b4[2]; bf[p * 2 + 1][1] = b4[3];
        uint32_t s0 = sm.b_scales[st][kScSlot][r0 + sfb_row];
        uint32_t s1 = sm.b_scales[st][kScSlot][r0 + 8 + sfb_row];
        if constexpr (WLAY == Fp4WeightLayout::RawMxfp4) { s0 = sanitize_ue8m0x4(s0); s1 = sanitize_ue8m0x4(s1); }
        else if constexpr (WLAY == Fp4WeightLayout::RawNvfp4) { s0 = sanitize_ue4m3x4(s0); s1 = sanitize_ue4m3x4(s1); }
        bsc[p * 2] = s0; bsc[p * 2 + 1] = s1;
      }

      uint32_t af[kMmaM][4];
      uint32_t asc[kMmaM];
#pragma unroll
      for (int mm = 0; mm < kMmaM; ++mm) {
        const int mb = warp_m * kWM + mm * 16;
        vx::gpu::ldmatrix_m8n8_x4_b16(af[mm], sm.a1_codes[st] + sw64_byte(mb + a_row_off_l, K64 * 32 + a_col_byte));
        const uint32_t raw_sa = sm.a1_scales[st][kScSlot][mb + sfa_row];
        asc[mm] = kIsMx ? sanitize_ue8m0x4(raw_sa) : sanitize_ue4m3x4(raw_sa);
      }
#pragma unroll
      for (int mm = 0; mm < kMmaM; ++mm)
#pragma unroll
        for (int mn = 0; mn < kMmaN; ++mn)
          do_mma(acc[mm][mn][0], acc[mm][mn][1], acc[mm][mn][2], acc[mm][mn][3],
                 af[mm][0], af[mm][1], af[mm][2], af[mm][3], bf[mn][0], bf[mn][1], asc[mm], bsc[mn]);

#pragma unroll
      for (int mm = 0; mm < kMmaM; ++mm) {
        const int mb = warp_m * kWM + mm * 16;
        vx::gpu::ldmatrix_m8n8_x4_b16(af[mm], sm.a2_codes[st] + sw64_byte(mb + a_row_off_l, K64 * 32 + a_col_byte));
        const uint32_t raw_sa = sm.a2_scales[st][kScSlot][mb + sfa_row];
        asc[mm] = kIsMx ? sanitize_ue8m0x4(raw_sa) : sanitize_ue4m3x4(raw_sa);
      }
#pragma unroll
      for (int mm = 0; mm < kMmaM; ++mm)
#pragma unroll
        for (int mn = 0; mn < kMmaN; ++mn)
          do_mma(acc[mm][mn][0], acc[mm][mn][1], acc[mm][mn][2], acc[mm][mn][3],
                 af[mm][0], af[mm][1], af[mm][2], af[mm][3], bf[mn][0], bf[mn][1], asc[mm], bsc[mn]);
    };
    run_k64.template operator()<0>();
    run_k64.template operator()<1>();
  }

  const int group = lane >> 2;
  const int tig = lane & 3;
#pragma unroll
  for (int mm = 0; mm < kMmaM; ++mm) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tok_loc = warp_m * kWM + mm * 16 + group + h * 8;
      if (tok_loc >= ntok) continue;
      const int orow = token_begin + tok_loc;
      const float row_sc = xs_opt ? (__ldg(xs_opt + orow) * kPfX4Fp4PostScale * out_scale) : out_scale;
#pragma unroll
      for (int mn = 0; mn < kMmaN; ++mn) {
        const int col0 = row_begin + warp_n * kWN + mn * 8 + tig * 2;
        if (col0 < N)
          a.y[static_cast<int64_t>(orow) * a.ldy + col0] = vx::kern::epilogue(a.epi, acc[mm][mn][h * 2 + 0] * row_sc);
        if (col0 + 1 < N)
          a.y[static_cast<int64_t>(orow) * a.ldy + col0 + 1] = vx::kern::epilogue(a.epi, acc[mm][mn][h * 2 + 1] * row_sc);
      }
    }
  }
#else
  (void)a; (void)w_scales_opt; (void)a1_codes; (void)a1_scales; (void)a2_codes; (void)a2_scales;
  (void)xs_opt; (void)out_scale; (void)group_m;
#endif
}

// =================================================================================================
// 3B. MoE PfTile 5th-Gen `m16n8k64` GEMM with On-The-Fly In-CTA `pf_x4` Quantization!
//     - ZERO global scratch, ZERO extra kernel launch, 100% CUDA Graph safe!
//     - Supports BOTH T32 (`BM=32, BN=128`) and T64 (`BM=64, BN=64`) PfTiles, `PF_OUT_STORE` & `PF_OUT_FX`.
//     - Each thread reads 4x coalesced `uint4` (32 FP16 elems) of one row from `pf_x4`, quantizes in registers
//       with ZERO warp shuffles, and feeds 5th-gen `mma.m16n8k64`!
// =================================================================================================
template <Fp4WeightLayout WLAY, bool TWO_TERM, int BM, int BN>
__global__ void __launch_bounds__(256, 2) k_bw_fp4_moe_pfx4_sm120(const vx::kern::PfGemmArgs a) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  static constexpr bool kIsMx = fp4_layout_is_mxfp4(WLAY);
  static constexpr Fp4ActOrder kOrder = act_order_for_weight(WLAY);
  static constexpr int kWarpM = BM / 32;  // 1 (BM=32, T32) or 2 (BM=64, T64)
  static constexpr int kWarpN = 8 / kWarpM;
  static constexpr int kWM = BM / kWarpM;   // always 32 -> kMmaM = 2
  static constexpr int kWN = BN / kWarpN;   // always 16 -> kMmaN = 2
  static constexpr int kMmaM = kWM / 16;
  static constexpr int kMmaN = kWN / 8;
  static_assert(kMmaM == 2 && kMmaN == 2, "MoE tile uses 32x16 warp tiles (BM=32/BN=128 or BM=64/BN=64)");

  // Single-stage SMEM (<= 14 KiB -> high occupancy, 0 spills, overlapped in-register fetch)
  __shared__ BwFp4Smem<kIsMx, TWO_TERM, BM, BN, 1> sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= a.n_tiles[0]) return;
  const vx::kern::PfTile tl = a.tiles[tile_idx];
  if (tl.w == 0) {
    if (tid == 0 && a.flags) atomicOr(a.flags, 2u);
    return;
  }
  const int ntok = tl.n;
  if (ntok <= 0) return;

  const int N = a.M;
  const int K = a.K;
  const int row_begin = static_cast<int>(blockIdx.x) * BN;
  if (row_begin >= N) return;
  const uint8_t* wbase = reinterpret_cast<const uint8_t*>(tl.w) + a.w_off;

  if (tid < BM) {
    if (tid < ntok) {
      const int pos = tl.first + tid;
      const int cell = a.order[pos];
      const int xr = a.pos_x ? pos : (cell / a.x_div);
      sm.s_x[tid] = xr;
      sm.s_o[tid] = a.pos_o ? pos : (cell / a.o_div);
      sm.s_w[tid] = a.wts ? a.wts[cell] : 1.0f;
      sm.s_s[tid] = (xr >= 0 && a.xs) ? (__ldg(a.xs + xr) * kPfX4Fp4PostScale) : kPfX4Fp4PostScale;
    } else {
      sm.s_x[tid] = -1;
      sm.s_o[tid] = -1;
      sm.s_w[tid] = 0.0f;
      sm.s_s[tid] = 0.0f;
    }
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = (kWarpM == 1) ? 0 : (warp >> 2);
  const int warp_n = (kWarpM == 1) ? warp : (warp & 3);

  const int a_matrix = lane >> 3;
  const int a_row_off = (lane & 7) + ((a_matrix & 1) << 3);
  const int a_col_byte = (a_matrix >> 1) * 16;
  const int b4_row_off = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int b4_col_byte = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
  const int sfb_row = lane >> 2;

  float acc[kMmaM][kMmaN][4] = {};
  const int nkt = K >> 7;

  // Thread coordinates for 100%-coalesced pf_x4 load & zero-shuffle in-register FP4 quantization:
  // BM * 4 blocks of 32 elements: BM=64 -> 256 blocks (1 block/thread); BM=32 -> 128 blocks (tid < 128 active).
  const int a_rg = tid >> 5;          // 0..7 (for BM=64) or 0..3 (for BM=32)
  const int a_b32 = (tid >> 3) & 3;   // 0..3
  const int a_r8 = tid & 7;           // 0..7 consecutive rows
  const int a_row = a_rg * 8 + a_r8;
  const bool a_active = (a_row < BM);
  const int a_gt = a_active ? sm.s_x[a_row] : -1;

  for (int kt = 0; kt < nkt; ++kt) {
    // 1) Quantize BM x 128 activations on the fly into sw64_byte SMEM (0 warp shuffles!).
    if (a_active) {
      if (a_gt >= 0) {
        const uint4* xh4 = reinterpret_cast<const uint4*>(a.xh) + vx::kern::pf_x4(a_gt, K) +
                           static_cast<int64_t>(kt * 4 + a_b32) * 32;
        const uint4* xl4 = (TWO_TERM && a.xl)
                               ? (reinterpret_cast<const uint4*>(a.xl) + vx::kern::pf_x4(a_gt, K) +
                                  static_cast<int64_t>(kt * 4 + a_b32) * 32)
                               : nullptr;
        float v[32];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const uint4 vh = __ldg(xh4 + 8 * c);
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&vh.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&vh.y));
          const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&vh.z));
          const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&vh.w));
          if constexpr (TWO_TERM) {
            if (xl4) {
              const uint4 vl = __ldg(xl4 + 8 * c);
              const float2 l0 = __half22float2(*reinterpret_cast<const __half2*>(&vl.x));
              const float2 l1 = __half22float2(*reinterpret_cast<const __half2*>(&vl.y));
              const float2 l2 = __half22float2(*reinterpret_cast<const __half2*>(&vl.z));
              const float2 l3 = __half22float2(*reinterpret_cast<const __half2*>(&vl.w));
              v[c * 8 + 0] = (f0.x + l0.x) * kPfX4Fp4PreScale; v[c * 8 + 1] = (f0.y + l0.y) * kPfX4Fp4PreScale;
              v[c * 8 + 2] = (f1.x + l1.x) * kPfX4Fp4PreScale; v[c * 8 + 3] = (f1.y + l1.y) * kPfX4Fp4PreScale;
              v[c * 8 + 4] = (f2.x + l2.x) * kPfX4Fp4PreScale; v[c * 8 + 5] = (f2.y + l2.y) * kPfX4Fp4PreScale;
              v[c * 8 + 6] = (f3.x + l3.x) * kPfX4Fp4PreScale; v[c * 8 + 7] = (f3.y + l3.y) * kPfX4Fp4PreScale;
            } else {
              v[c * 8 + 0] = f0.x * kPfX4Fp4PreScale; v[c * 8 + 1] = f0.y * kPfX4Fp4PreScale;
              v[c * 8 + 2] = f1.x * kPfX4Fp4PreScale; v[c * 8 + 3] = f1.y * kPfX4Fp4PreScale;
              v[c * 8 + 4] = f2.x * kPfX4Fp4PreScale; v[c * 8 + 5] = f2.y * kPfX4Fp4PreScale;
              v[c * 8 + 6] = f3.x * kPfX4Fp4PreScale; v[c * 8 + 7] = f3.y * kPfX4Fp4PreScale;
            }
          } else {
            v[c * 8 + 0] = f0.x * kPfX4Fp4PreScale; v[c * 8 + 1] = f0.y * kPfX4Fp4PreScale;
            v[c * 8 + 2] = f1.x * kPfX4Fp4PreScale; v[c * 8 + 3] = f1.y * kPfX4Fp4PreScale;
            v[c * 8 + 4] = f2.x * kPfX4Fp4PreScale; v[c * 8 + 5] = f2.y * kPfX4Fp4PreScale;
            v[c * 8 + 6] = f3.x * kPfX4Fp4PreScale; v[c * 8 + 7] = f3.y * kPfX4Fp4PreScale;
          }
        }
        if constexpr (kIsMx) {
          uint4 q1, q2;
          uint8_t s1, s2;
          bw_quant32_mxfp4_regs<kOrder, TWO_TERM>(v, q1, s1, q2, s2);
          *reinterpret_cast<uint4*>(sm.a1_codes[0] + sw64_byte(a_row, a_b32 * 16)) = q1;
          reinterpret_cast<uint8_t*>(&sm.a1_scales[0][0][a_row])[a_b32] = s1;
          if constexpr (TWO_TERM) {
            *reinterpret_cast<uint4*>(sm.a2_codes[0] + sw64_byte(a_row, a_b32 * 16)) = q2;
            reinterpret_cast<uint8_t*>(&sm.a2_scales[0][0][a_row])[a_b32] = s2;
          }
        } else {
          float lo16[16], hi16[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) { lo16[i] = v[i]; hi16[i] = v[16 + i]; }
          uint32_t w0, w1, w2, w3, u0, u1, u2, u3;
          uint8_t s10, s11, s20, s21;
          bw_quant16_nvfp4_regs<kOrder, TWO_TERM>(lo16, w0, w1, s10, u0, u1, s20);
          bw_quant16_nvfp4_regs<kOrder, TWO_TERM>(hi16, w2, w3, s11, u2, u3, s21);
          *reinterpret_cast<uint4*>(sm.a1_codes[0] + sw64_byte(a_row, a_b32 * 16)) = make_uint4(w0, w1, w2, w3);
          const int k64 = a_b32 >> 1;
          const int h32 = a_b32 & 1;
          reinterpret_cast<uint16_t*>(&sm.a1_scales[0][k64][a_row])[h32] =
              static_cast<uint16_t>(s10) | (static_cast<uint16_t>(s11) << 8);
          if constexpr (TWO_TERM) {
            *reinterpret_cast<uint4*>(sm.a2_codes[0] + sw64_byte(a_row, a_b32 * 16)) = make_uint4(u0, u1, u2, u3);
            reinterpret_cast<uint16_t*>(&sm.a2_scales[0][k64][a_row])[h32] =
                static_cast<uint16_t>(s20) | (static_cast<uint16_t>(s21) << 8);
          }
        }
      } else {
        *reinterpret_cast<uint4*>(sm.a1_codes[0] + sw64_byte(a_row, a_b32 * 16)) = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (kIsMx) {
          reinterpret_cast<uint8_t*>(&sm.a1_scales[0][0][a_row])[a_b32] = 0u;
          if constexpr (TWO_TERM) {
            *reinterpret_cast<uint4*>(sm.a2_codes[0] + sw64_byte(a_row, a_b32 * 16)) = make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<uint8_t*>(&sm.a2_scales[0][0][a_row])[a_b32] = 0u;
          }
        } else {
          const int k64 = a_b32 >> 1;
          const int h32 = a_b32 & 1;
          reinterpret_cast<uint16_t*>(&sm.a1_scales[0][k64][a_row])[h32] = 0u;
          if constexpr (TWO_TERM) {
            *reinterpret_cast<uint4*>(sm.a2_codes[0] + sw64_byte(a_row, a_b32 * 16)) = make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<uint16_t*>(&sm.a2_scales[0][k64][a_row])[h32] = 0u;
          }
        }
      }
    }

    // 2) Stage BN x 128 FP4 weights + scales into sw64_byte SMEM.
    bw_stage_fp4_b_tile<WLAY, BN>(tid, kt, row_begin, N, K, wbase, nullptr, a.row_bytes,
                                  sm.b_codes[0], sm.b_scales[0]);
    __syncthreads();

    // 3) 5th-gen mma.m16n8k64 (K64 = 0, 1).
    auto run_k64 = [&]<int K64>() {
      constexpr int kScSlot = kIsMx ? 0 : K64;
      auto do_mma = [&](float& d0, float& d1, float& d2, float& d3,
                        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                        uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
        if constexpr (kIsMx) {
          constexpr int kMxBid = (K64 == 0) ? 0 : 2;
          mma_m16n8k64_mxfp4_ue8m0_sel<kMxBid>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        } else {
          vx::gpu::mma_m16n8k64_nvfp4_ue4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
      };
      const int r_base = warp_n * kWN;
      uint32_t bf[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(bf, sm.b_codes[0] + sw64_byte(r_base + b4_row_off, K64 * 32 + b4_col_byte));
      const uint32_t bsc0 = sm.b_scales[0][kScSlot][r_base + sfb_row];
      const uint32_t bsc1 = sm.b_scales[0][kScSlot][r_base + 8 + sfb_row];

      uint32_t af[kMmaM][4];
      uint32_t asc[kMmaM];
#pragma unroll
      for (int mm = 0; mm < kMmaM; ++mm) {
        const int m_base = warp_m * kWM + mm * 16;
        vx::gpu::ldmatrix_m8n8_x4_b16(af[mm], sm.a1_codes[0] + sw64_byte(m_base + a_row_off, K64 * 32 + a_col_byte));
        asc[mm] = sm.a1_scales[0][kScSlot][m_base + sfa_row];
      }
#pragma unroll
      for (int mm = 0; mm < kMmaM; ++mm) {
        do_mma(acc[mm][0][0], acc[mm][0][1], acc[mm][0][2], acc[mm][0][3],
               af[mm][0], af[mm][1], af[mm][2], af[mm][3], bf[0], bf[1], asc[mm], bsc0);
        do_mma(acc[mm][1][0], acc[mm][1][1], acc[mm][1][2], acc[mm][1][3],
               af[mm][0], af[mm][1], af[mm][2], af[mm][3], bf[2], bf[3], asc[mm], bsc1);
      }
      if constexpr (TWO_TERM) {
#pragma unroll
        for (int mm = 0; mm < kMmaM; ++mm) {
          const int m_base = warp_m * kWM + mm * 16;
          vx::gpu::ldmatrix_m8n8_x4_b16(af[mm], sm.a2_codes[0] + sw64_byte(m_base + a_row_off, K64 * 32 + a_col_byte));
          asc[mm] = sm.a2_scales[0][kScSlot][m_base + sfa_row];
        }
#pragma unroll
        for (int mm = 0; mm < kMmaM; ++mm) {
          do_mma(acc[mm][0][0], acc[mm][0][1], acc[mm][0][2], acc[mm][0][3],
                 af[mm][0], af[mm][1], af[mm][2], af[mm][3], bf[0], bf[1], asc[mm], bsc0);
          do_mma(acc[mm][1][0], acc[mm][1][1], acc[mm][1][2], acc[mm][1][3],
                 af[mm][0], af[mm][1], af[mm][2], af[mm][3], bf[2], bf[3], asc[mm], bsc1);
        }
      }
    };
    run_k64.template operator()<0>();
    run_k64.template operator()<1>();
    __syncthreads();
  }

  // Epilogue: multiply by sm.s_s[tok_loc] (= a.xs[s_x] * 16.0f) and write PF_OUT_STORE or PF_OUT_FX!
  const int group = lane >> 2;
  const int tig = lane & 3;
#pragma unroll
  for (int mm = 0; mm < kMmaM; ++mm) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tok_loc = warp_m * kWM + mm * 16 + group + h * 8;
      if (tok_loc >= ntok) continue;
      const int orow = sm.s_o[tok_loc];
      const float rsc = sm.s_s[tok_loc];
      const float rwt = sm.s_w[tok_loc];
#pragma unroll
      for (int mn = 0; mn < kMmaN; ++mn) {
        const int col0 = row_begin + warp_n * kWN + mn * 8 + tig * 2;
        const float v0 = acc[mm][mn][h * 2 + 0] * rsc;
        const float v1 = acc[mm][mn][h * 2 + 1] * rsc;
        if (col0 < N) {
          if (a.mode == vx::kern::PF_OUT_STORE) {
            a.y[static_cast<int64_t>(orow) * a.ldy + col0] = vx::kern::epilogue(a.epi, v0);
          } else {
            const float t = v0 * rwt;
            if (!(fabsf(t) < vx::kern::kPfFxLimit) && a.flags) atomicOr(a.flags, 1u);
            const long long f = __float2ll_rn(t * 68719476736.0f);
            atomicAdd(a.yfx + static_cast<int64_t>(orow) * N + col0, static_cast<unsigned long long>(f));
          }
        }
        if (col0 + 1 < N) {
          if (a.mode == vx::kern::PF_OUT_STORE) {
            a.y[static_cast<int64_t>(orow) * a.ldy + col0 + 1] = vx::kern::epilogue(a.epi, v1);
          } else {
            const float t = v1 * rwt;
            if (!(fabsf(t) < vx::kern::kPfFxLimit) && a.flags) atomicOr(a.flags, 1u);
            const long long f = __float2ll_rn(t * 68719476736.0f);
            atomicAdd(a.yfx + static_cast<int64_t>(orow) * N + col0 + 1, static_cast<unsigned long long>(f));
          }
        }
      }
    }
  }
#else
  (void)a;
#endif
}

// =================================================================================================
// 4. Native Blackwell 1-Cycle `cvt.rn.f16x2.e2m1x2` Zero-Spill Decode & SpecTree (M=1..32) FP4 Kernels
//    Streams L1-cached activations directly via `__ldg` per 8-element micro-chunk (ZERO `xh[4][32]`
//    local-memory spills, ZERO stack frame, 38-52 regs/thread, 100% single-read GDDR7 weights!).
// =================================================================================================
// Exact FP32 dot product over 8 weights (unpacked from 1-cycle cvt.rn.f16x2.e2m1x2) x 8 FP32 activations:
// Eliminates FP16x2 rounding/overflow on Mistral 5 clamped_relu2 ([0..256]) at zero decode latency cost!
__device__ __forceinline__ float bw_dot_w8_stream_f32(const __half2 (&w)[4], const float* __restrict__ xp, int off) {
  const float4* p = reinterpret_cast<const float4*>(xp + off);
  const float4 a = __ldg(p + 0);
  const float4 b = __ldg(p + 1);
  const float2 w0 = __half22float2(w[0]);
  const float2 w1 = __half22float2(w[1]);
  const float2 w2 = __half22float2(w[2]);
  const float2 w3 = __half22float2(w[3]);
  float s = fmaf(w0.x, a.x, w0.y * a.y);
  s = fmaf(w1.x, a.z, fmaf(w1.y, a.w, s));
  s = fmaf(w2.x, b.x, fmaf(w2.y, b.y, s));
  s = fmaf(w3.x, b.z, fmaf(w3.y, b.w, s));
  return s;
}

template <typename SrcT>
__device__ __forceinline__ __half2 bw_dot_w8_stream(const __half2 (&w)[4], const SrcT* __restrict__ xp, int off) {
  if constexpr (std::is_same_v<SrcT, float>) {
    const float4* p = reinterpret_cast<const float4*>(xp + off);
    const float4 a = __ldg(p + 0);
    const float4 b = __ldg(p + 1);
    __half2 acc = __hmul2(w[0], __floats2half2_rn(a.x, a.y));
    acc = __hfma2(w[1], __floats2half2_rn(a.z, a.w), acc);
    acc = __hfma2(w[2], __floats2half2_rn(b.x, b.y), acc);
    acc = __hfma2(w[3], __floats2half2_rn(b.z, b.w), acc);
    return acc;
  } else {
    // Plain 128-bit load (NOT __ldg!) so `xp` can reside in either __shared__ (sm_x_raw) or global memory!
    const uint4 v = *reinterpret_cast<const uint4*>(xp + off);
    __half2 acc = __hmul2(w[0], *reinterpret_cast<const __half2*>(&v.x));
    acc = __hfma2(w[1], *reinterpret_cast<const __half2*>(&v.y), acc);
    acc = __hfma2(w[2], *reinterpret_cast<const __half2*>(&v.z), acc);
    acc = __hfma2(w[3], *reinterpret_cast<const __half2*>(&v.w), acc);
    return acc;
  }
}

template <Fp4WeightLayout WLAY, typename SrcT, int NT>
__device__ __forceinline__ void bw_fp4_dot_block64_stream(
    const uint8_t* __restrict__ w_ptr,
    const uint8_t* __restrict__ w_sc_ptr,
    int b64,
    const SrcT* const (&x_blk)[NT],
    int cnt,
    float (&acc)[NT]) {
  if constexpr (WLAY == Fp4WeightLayout::GgmlNvfp4) {
    const uint8_t* bp = w_ptr + static_cast<int64_t>(b64) * 36;
    const uint32_t sc4 = sanitize_ue4m3x4(ld_u32_fast_aligned4(bp));
#pragma unroll 1
    for (int s = 0; s < 4; ++s) {
      const float sc = ue4m3_to_f32_dev(static_cast<uint8_t>((sc4 >> (8 * s)) & 0xFFu));
      const uint32_t q0 = ld_u32_fast_aligned4(bp + 4 + s * 8);
      const uint32_t q1 = ld_u32_fast_aligned4(bp + 8 + s * 8);
      const __half2 h0 = fp4x2_to_half2_dev(static_cast<uint8_t>(q0 & 0xFFu));
      const __half2 h1 = fp4x2_to_half2_dev(static_cast<uint8_t>((q0 >> 8) & 0xFFu));
      const __half2 h2 = fp4x2_to_half2_dev(static_cast<uint8_t>((q0 >> 16) & 0xFFu));
      const __half2 h3 = fp4x2_to_half2_dev(static_cast<uint8_t>((q0 >> 24) & 0xFFu));
      const __half2 h4 = fp4x2_to_half2_dev(static_cast<uint8_t>(q1 & 0xFFu));
      const __half2 h5 = fp4x2_to_half2_dev(static_cast<uint8_t>((q1 >> 8) & 0xFFu));
      const __half2 h6 = fp4x2_to_half2_dev(static_cast<uint8_t>((q1 >> 16) & 0xFFu));
      const __half2 h7 = fp4x2_to_half2_dev(static_cast<uint8_t>((q1 >> 24) & 0xFFu));
      const __half2 w_lo[4] = {
          __halves2half2(__low2half(h0), __low2half(h1)),
          __halves2half2(__low2half(h2), __low2half(h3)),
          __halves2half2(__low2half(h4), __low2half(h5)),
          __halves2half2(__low2half(h6), __low2half(h7))};
      const __half2 w_hi[4] = {
          __halves2half2(__high2half(h0), __high2half(h1)),
          __halves2half2(__high2half(h2), __high2half(h3)),
          __halves2half2(__high2half(h4), __high2half(h5)),
          __halves2half2(__high2half(h6), __high2half(h7))};
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        if (t < cnt) {
          const __half2 p = __hadd2(bw_dot_w8_stream(w_lo, x_blk[t], s * 16),
                                    bw_dot_w8_stream(w_hi, x_blk[t], s * 16 + 8));
          acc[t] = fmaf(sc, __low2float(p) + __high2float(p), acc[t]);
        }
      }
    }
  } else if constexpr (WLAY == Fp4WeightLayout::GgmlMxfp4) {
#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
      const uint8_t* bp = w_ptr + static_cast<int64_t>(b64 * 2 + h) * 17;
      const uintptr_t addr = reinterpret_cast<uintptr_t>(bp);
      const unsigned off = static_cast<unsigned>(addr & 3u);
      const uint32_t* base = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
      const uint32_t r0 = ld_nc_noalloc_u32(base + 0);
      const uint32_t r1 = ld_nc_noalloc_u32(base + 1);
      const uint32_t r2 = ld_nc_noalloc_u32(base + 2);
      const uint32_t r3 = ld_nc_noalloc_u32(base + 3);
      const uint32_t r4 = ld_nc_noalloc_u32(base + 4);
      const uint8_t sb = static_cast<uint8_t>((r0 >> (off * 8u)) & 0xFFu);
      const float sc = ue8m0_to_f32_dev(sb);
      uint32_t qw[4];
      if (off == 3u) {
        qw[0] = r1; qw[1] = r2; qw[2] = r3; qw[3] = r4;
      } else {
        const unsigned sh = (off + 1u) * 8u;
        qw[0] = __funnelshift_r(r0, r1, sh);
        qw[1] = __funnelshift_r(r1, r2, sh);
        qw[2] = __funnelshift_r(r2, r3, sh);
        qw[3] = __funnelshift_r(r3, r4, sh);
      }
      if constexpr (std::is_same_v<SrcT, float>) {
        float pt[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) pt[t] = 0.0f;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const uint32_t q0 = qw[c * 2 + 0];
          const uint32_t q1 = qw[c * 2 + 1];
          const __half2 h0 = fp4x2_to_half2_dev(static_cast<uint8_t>(q0 & 0xFFu));
          const __half2 h1 = fp4x2_to_half2_dev(static_cast<uint8_t>((q0 >> 8) & 0xFFu));
          const __half2 h2 = fp4x2_to_half2_dev(static_cast<uint8_t>((q0 >> 16) & 0xFFu));
          const __half2 h3 = fp4x2_to_half2_dev(static_cast<uint8_t>((q0 >> 24) & 0xFFu));
          const __half2 h4 = fp4x2_to_half2_dev(static_cast<uint8_t>(q1 & 0xFFu));
          const __half2 h5 = fp4x2_to_half2_dev(static_cast<uint8_t>((q1 >> 8) & 0xFFu));
          const __half2 h6 = fp4x2_to_half2_dev(static_cast<uint8_t>((q1 >> 16) & 0xFFu));
          const __half2 h7 = fp4x2_to_half2_dev(static_cast<uint8_t>((q1 >> 24) & 0xFFu));
          const __half2 w_lo[4] = {
              __halves2half2(__low2half(h0), __low2half(h1)),
              __halves2half2(__low2half(h2), __low2half(h3)),
              __halves2half2(__low2half(h4), __low2half(h5)),
              __halves2half2(__low2half(h6), __low2half(h7))};
          const __half2 w_hi[4] = {
              __halves2half2(__high2half(h0), __high2half(h1)),
              __halves2half2(__high2half(h2), __high2half(h3)),
              __halves2half2(__high2half(h4), __high2half(h5)),
              __halves2half2(__high2half(h6), __high2half(h7))};
#pragma unroll
          for (int t = 0; t < NT; ++t) {
            if (t < cnt) {
              pt[t] += bw_dot_w8_stream_f32(w_lo, x_blk[t], h * 32 + c * 8);
              pt[t] += bw_dot_w8_stream_f32(w_hi, x_blk[t], h * 32 + 16 + c * 8);
            }
          }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          if (t < cnt) acc[t] = fmaf(sc, pt[t], acc[t]);
        }
      } else {
        __half2 pt[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) pt[t] = __float2half2_rn(0.0f);
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const uint32_t q0 = qw[c * 2 + 0];
          const uint32_t q1 = qw[c * 2 + 1];
          const __half2 h0 = fp4x2_to_half2_dev(static_cast<uint8_t>(q0 & 0xFFu));
          const __half2 h1 = fp4x2_to_half2_dev(static_cast<uint8_t>((q0 >> 8) & 0xFFu));
          const __half2 h2 = fp4x2_to_half2_dev(static_cast<uint8_t>((q0 >> 16) & 0xFFu));
          const __half2 h3 = fp4x2_to_half2_dev(static_cast<uint8_t>((q0 >> 24) & 0xFFu));
          const __half2 h4 = fp4x2_to_half2_dev(static_cast<uint8_t>(q1 & 0xFFu));
          const __half2 h5 = fp4x2_to_half2_dev(static_cast<uint8_t>((q1 >> 8) & 0xFFu));
          const __half2 h6 = fp4x2_to_half2_dev(static_cast<uint8_t>((q1 >> 16) & 0xFFu));
          const __half2 h7 = fp4x2_to_half2_dev(static_cast<uint8_t>((q1 >> 24) & 0xFFu));
          const __half2 w_lo[4] = {
              __halves2half2(__low2half(h0), __low2half(h1)),
              __halves2half2(__low2half(h2), __low2half(h3)),
              __halves2half2(__low2half(h4), __low2half(h5)),
              __halves2half2(__low2half(h6), __low2half(h7))};
          const __half2 w_hi[4] = {
              __halves2half2(__high2half(h0), __high2half(h1)),
              __halves2half2(__high2half(h2), __high2half(h3)),
              __halves2half2(__high2half(h4), __high2half(h5)),
              __halves2half2(__high2half(h6), __high2half(h7))};
#pragma unroll
          for (int t = 0; t < NT; ++t) {
            if (t < cnt) {
              pt[t] = __hadd2(pt[t], bw_dot_w8_stream(w_lo, x_blk[t], h * 32 + c * 8));
              pt[t] = __hadd2(pt[t], bw_dot_w8_stream(w_hi, x_blk[t], h * 32 + 16 + c * 8));
            }
          }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          if (t < cnt) acc[t] = fmaf(sc, __low2float(pt[t]) + __high2float(pt[t]), acc[t]);
        }
      }
    }
  } else if constexpr (WLAY == Fp4WeightLayout::VxNvfp4) {
#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
      const uint8_t* bp = w_ptr + static_cast<int64_t>(b64 * 2 + h) * 18;
      const uint32_t hd = ld_unaligned_u32(bp);
      const uint8_t sb0 = static_cast<uint8_t>(hd & 0xFFu);
      const uint8_t sb1 = static_cast<uint8_t>((hd >> 8) & 0xFFu);
      const float m0 = ((sb0 & 0x7Fu) == 0x7Fu) ? 0.0f : ue4m3_to_f32_dev(static_cast<uint8_t>(sb0 & 0x7Fu));
      const float m1 = ((sb1 & 0x7Fu) == 0x7Fu) ? 0.0f : ue4m3_to_f32_dev(static_cast<uint8_t>(sb1 & 0x7Fu));
      const float s0 = (sb0 & 0x80u) ? -m0 : m0;
      const float s1 = (sb1 & 0x80u) ? -m1 : m1;
      __half2 p0[NT], p1[NT];
#pragma unroll
      for (int t = 0; t < NT; ++t) { p0[t] = __float2half2_rn(0.0f); p1[t] = __float2half2_rn(0.0f); }
#pragma unroll 1
      for (int c = 0; c < 2; ++c) {
        const uint32_t q0 = ld_unaligned_u32(bp + 2 + c * 8);
        const uint32_t q1 = ld_unaligned_u32(bp + 6 + c * 8);
        const __half2 h0 = fp4x2_to_half2_dev(static_cast<uint8_t>(q0 & 0xFFu));
        const __half2 h1 = fp4x2_to_half2_dev(static_cast<uint8_t>((q0 >> 8) & 0xFFu));
        const __half2 h2 = fp4x2_to_half2_dev(static_cast<uint8_t>((q0 >> 16) & 0xFFu));
        const __half2 h3 = fp4x2_to_half2_dev(static_cast<uint8_t>((q0 >> 24) & 0xFFu));
        const __half2 h4 = fp4x2_to_half2_dev(static_cast<uint8_t>(q1 & 0xFFu));
        const __half2 h5 = fp4x2_to_half2_dev(static_cast<uint8_t>((q1 >> 8) & 0xFFu));
        const __half2 h6 = fp4x2_to_half2_dev(static_cast<uint8_t>((q1 >> 16) & 0xFFu));
        const __half2 h7 = fp4x2_to_half2_dev(static_cast<uint8_t>((q1 >> 24) & 0xFFu));
        const __half2 w_lo[4] = {
            __halves2half2(__low2half(h0), __low2half(h1)),
            __halves2half2(__low2half(h2), __low2half(h3)),
            __halves2half2(__low2half(h4), __low2half(h5)),
            __halves2half2(__low2half(h6), __low2half(h7))};
        const __half2 w_hi[4] = {
            __halves2half2(__high2half(h0), __high2half(h1)),
            __halves2half2(__high2half(h2), __high2half(h3)),
            __halves2half2(__high2half(h4), __high2half(h5)),
            __halves2half2(__high2half(h6), __high2half(h7))};
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          if (t < cnt) {
            p0[t] = __hadd2(p0[t], bw_dot_w8_stream(w_lo, x_blk[t], h * 32 + c * 8));
            p1[t] = __hadd2(p1[t], bw_dot_w8_stream(w_hi, x_blk[t], h * 32 + 16 + c * 8));
          }
        }
      }
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        if (t < cnt) {
          acc[t] = fmaf(s0, __low2float(p0[t]) + __high2float(p0[t]), acc[t]);
          acc[t] = fmaf(s1, __low2float(p1[t]) + __high2float(p1[t]), acc[t]);
        }
      }
    }
  } else if constexpr (WLAY == Fp4WeightLayout::RawMxfp4) {
    const uint4 q0 = ld_nc_noalloc_u128(w_ptr + static_cast<int64_t>(b64) * 32);
    const uint4 q1 = ld_nc_noalloc_u128(w_ptr + static_cast<int64_t>(b64) * 32 + 16);
    const float sc0 = ue8m0_to_f32_dev(__ldg(w_sc_ptr + b64 * 2 + 0));
    const float sc1 = ue8m0_to_f32_dev(__ldg(w_sc_ptr + b64 * 2 + 1));
    const uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      __half2 pt[NT];
#pragma unroll
      for (int t = 0; t < NT; ++t) pt[t] = __float2half2_rn(0.0f);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint32_t qw = words[h * 4 + c];
        const __half2 w8[4] = {
            fp4x2_to_half2_dev(static_cast<uint8_t>(qw & 0xFFu)),
            fp4x2_to_half2_dev(static_cast<uint8_t>((qw >> 8) & 0xFFu)),
            fp4x2_to_half2_dev(static_cast<uint8_t>((qw >> 16) & 0xFFu)),
            fp4x2_to_half2_dev(static_cast<uint8_t>((qw >> 24) & 0xFFu))};
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          if (t < cnt) pt[t] = __hadd2(pt[t], bw_dot_w8_stream(w8, x_blk[t], h * 32 + c * 8));
        }
      }
      const float sc = (h == 0) ? sc0 : sc1;
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        if (t < cnt) acc[t] = fmaf(sc, __low2float(pt[t]) + __high2float(pt[t]), acc[t]);
      }
    }
  } else {
    const uint4 q0 = ld_nc_noalloc_u128(w_ptr + static_cast<int64_t>(b64) * 32);
    const uint4 q1 = ld_nc_noalloc_u128(w_ptr + static_cast<int64_t>(b64) * 32 + 16);
    const uint32_t sc4 = sanitize_ue4m3x4(ld_unaligned_u32(w_sc_ptr + b64 * 4));
    const uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float sc = ue4m3_to_f32_dev(static_cast<uint8_t>((sc4 >> (8 * s)) & 0xFFu));
      __half2 pt[NT];
#pragma unroll
      for (int t = 0; t < NT; ++t) pt[t] = __float2half2_rn(0.0f);
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const uint32_t qw = words[s * 2 + c];
        const __half2 w8[4] = {
            fp4x2_to_half2_dev(static_cast<uint8_t>(qw & 0xFFu)),
            fp4x2_to_half2_dev(static_cast<uint8_t>((qw >> 8) & 0xFFu)),
            fp4x2_to_half2_dev(static_cast<uint8_t>((qw >> 16) & 0xFFu)),
            fp4x2_to_half2_dev(static_cast<uint8_t>((qw >> 24) & 0xFFu))};
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          if (t < cnt) pt[t] = __hadd2(pt[t], bw_dot_w8_stream(w8, x_blk[t], s * 16 + c * 8));
        }
      }
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        if (t < cnt) acc[t] = fmaf(sc, __low2float(pt[t]) + __high2float(pt[t]), acc[t]);
      }
    }
  }
}

#if defined(BW_DEFINE_HC3_KERNELS)
template <Fp4WeightLayout WLAY, bool USE_SMEM_X>
__global__ void __launch_bounds__(256, 2) k_bw_fp4_hc3_gu_swiglu_sm120(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups_ptr,
    const int32_t* __restrict__ ent_tok,
    const int32_t* __restrict__ ent_dst,
    const float* __restrict__ x,
    int64_t up_off, int64_t gu_row_bytes,
    int n_ff, int K,
    float swiglu_limit,
    float* __restrict__ hbuf) {
  extern __shared__ __align__(16) __half sm_x_raw[];
  const int n_groups = *n_groups_ptr;
  if (n_groups <= 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid_row = (row < n_ff);
  const int nb64 = K >> 6;

  for (int g = static_cast<int>(blockIdx.y); g < n_groups; g += static_cast<int>(gridDim.y)) {
    const uint64_t base_addr = grp_ptr[g];
    if (base_addr == 0ull) continue;
    const uint8_t* w_gate = reinterpret_cast<const uint8_t*>(base_addr) +
                            static_cast<int64_t>(valid_row ? row : 0) * gu_row_bytes;
    const uint8_t* w_up   = w_gate + up_off;
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    for (int eb = e0; eb < e1; eb += 4) {
      const int cnt = min(4, e1 - eb);
      int toks[4] = {0, 0, 0, 0}, dsts[4] = {0, 0, 0, 0};
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < cnt) { toks[t] = ent_tok[eb + t]; dsts[t] = ent_dst[eb + t]; }
      }
      if constexpr (USE_SMEM_X) {
        // Cooperatively convert `cnt <= 4` FP32 input rows -> FP16 ONCE across all 256 threads in SMEM,
        // eliminating 8x redundant FP32->FP16 conversions across warps and halving activation bandwidth!
        for (int t = 0; t < cnt; ++t) {
          const float* src_r = x + static_cast<int64_t>(toks[t]) * K;
          __half* dst_r = sm_x_raw + static_cast<size_t>(t) * K;
          for (int c = tid * 4; c < K; c += 256 * 4) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(src_r + c));
            const __half2 h0 = __floats2half2_rn(v.x, v.y);
            const __half2 h1 = __floats2half2_rn(v.z, v.w);
            *reinterpret_cast<uint2*>(dst_r + c) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
          }
        }
        __syncthreads();
        if (valid_row) {
          if (cnt == 1) {
            float ag[1] = {0.0f}, au[1] = {0.0f};
            for (int b64 = lane; b64 < nb64; b64 += 32) {
              const __half* xb[1] = {sm_x_raw + static_cast<int64_t>(b64) * 64};
              bw_fp4_dot_block64_stream<WLAY, __half, 1>(w_gate, nullptr, b64, xb, 1, ag);
              bw_fp4_dot_block64_stream<WLAY, __half, 1>(w_up, nullptr, b64, xb, 1, au);
            }
            float vg = ag[0], vu = au[0];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
              vg += __shfl_down_sync(0xFFFFFFFFu, vg, o);
              vu += __shfl_down_sync(0xFFFFFFFFu, vu, o);
            }
            if (lane == 0) hbuf[static_cast<int64_t>(dsts[0]) * n_ff + row] = bw_clamped_swiglu(vg, vu, swiglu_limit);
          } else {
            float ag[4] = {}, au[4] = {};
            const __half* xrow[4] = {
                sm_x_raw, sm_x_raw + K, sm_x_raw + 2 * K, sm_x_raw + 3 * K};
            for (int b64 = lane; b64 < nb64; b64 += 32) {
              const int64_t off = static_cast<int64_t>(b64) * 64;
              const __half* xb[4] = {xrow[0] + off, xrow[1] + off, xrow[2] + off, xrow[3] + off};
              bw_fp4_dot_block64_stream<WLAY, __half, 4>(w_gate, nullptr, b64, xb, cnt, ag);
              bw_fp4_dot_block64_stream<WLAY, __half, 4>(w_up, nullptr, b64, xb, cnt, au);
            }
#pragma unroll
            for (int t = 0; t < 4; ++t) {
              if (t >= cnt) break;
              float vg = ag[t], vu = au[t];
#pragma unroll
              for (int o = 16; o > 0; o >>= 1) {
                vg += __shfl_down_sync(0xFFFFFFFFu, vg, o);
                vu += __shfl_down_sync(0xFFFFFFFFu, vu, o);
              }
              if (lane == 0) hbuf[static_cast<int64_t>(dsts[t]) * n_ff + row] = bw_clamped_swiglu(vg, vu, swiglu_limit);
            }
          }
        }
        __syncthreads();
      } else {
        (void)sm_x_raw;
        if (valid_row) {
          if (cnt == 1) {
            float ag[1] = {0.0f}, au[1] = {0.0f};
            const float* x0 = x + static_cast<int64_t>(toks[0]) * K;
            for (int b64 = lane; b64 < nb64; b64 += 32) {
              const float* xb[1] = {x0 + static_cast<int64_t>(b64) * 64};
              bw_fp4_dot_block64_stream<WLAY, float, 1>(w_gate, nullptr, b64, xb, 1, ag);
              bw_fp4_dot_block64_stream<WLAY, float, 1>(w_up, nullptr, b64, xb, 1, au);
            }
            float vg = ag[0], vu = au[0];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
              vg += __shfl_down_sync(0xFFFFFFFFu, vg, o);
              vu += __shfl_down_sync(0xFFFFFFFFu, vu, o);
            }
            if (lane == 0) hbuf[static_cast<int64_t>(dsts[0]) * n_ff + row] = bw_clamped_swiglu(vg, vu, swiglu_limit);
          } else {
            float ag[4] = {}, au[4] = {};
            const float* xrow[4] = {
                x + static_cast<int64_t>(toks[0]) * K,
                x + static_cast<int64_t>(toks[1]) * K,
                x + static_cast<int64_t>(toks[2]) * K,
                x + static_cast<int64_t>(toks[3]) * K};
            for (int b64 = lane; b64 < nb64; b64 += 32) {
              const int64_t off = static_cast<int64_t>(b64) * 64;
              const float* xb[4] = {xrow[0] + off, xrow[1] + off, xrow[2] + off, xrow[3] + off};
              bw_fp4_dot_block64_stream<WLAY, float, 4>(w_gate, nullptr, b64, xb, cnt, ag);
              bw_fp4_dot_block64_stream<WLAY, float, 4>(w_up, nullptr, b64, xb, cnt, au);
            }
#pragma unroll
            for (int t = 0; t < 4; ++t) {
              if (t >= cnt) break;
              float vg = ag[t], vu = au[t];
#pragma unroll
              for (int o = 16; o > 0; o >>= 1) {
                vg += __shfl_down_sync(0xFFFFFFFFu, vg, o);
                vu += __shfl_down_sync(0xFFFFFFFFu, vu, o);
              }
              if (lane == 0) hbuf[static_cast<int64_t>(dsts[t]) * n_ff + row] = bw_clamped_swiglu(vg, vu, swiglu_limit);
            }
          }
        }
      }
    }
  }
}

template <Fp4WeightLayout WLAY>
__global__ void __launch_bounds__(256, 2) k_bw_fp4_hc3_down_sm120(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups_ptr,
    const int32_t* __restrict__ ent_dst,
    const float* __restrict__ hbuf,
    int64_t down_off, int64_t d_row_bytes,
    int n_ff, int n_embd,
    float* __restrict__ dbuf) {
  const int n_groups = *n_groups_ptr;
  if (n_groups <= 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int sub_w = tid >> 3;
  const int sub_l = tid & 7;
  const int row = static_cast<int>(blockIdx.x) * 32 + sub_w;
  if (row >= n_embd) return;
  const int nb64 = n_ff >> 6;

  for (int g = static_cast<int>(blockIdx.y); g < n_groups; g += static_cast<int>(gridDim.y)) {
    const uint64_t base_addr = grp_ptr[g];
    if (base_addr == 0ull) continue;
    const uint8_t* w_dn = reinterpret_cast<const uint8_t*>(base_addr) + down_off + static_cast<int64_t>(row) * d_row_bytes;
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    for (int eb = e0; eb < e1; eb += 4) {
      const int cnt = min(4, e1 - eb);
      int dsts[4] = {0, 0, 0, 0};
#pragma unroll
      for (int t = 0; t < 4; ++t) if (t < cnt) dsts[t] = ent_dst[eb + t];
      if (cnt == 1) {
        float acc[1] = {0.0f};
        const float* h0 = hbuf + static_cast<int64_t>(dsts[0]) * n_ff;
        for (int b64 = sub_l; b64 < nb64; b64 += 8) {
          const float* hb[1] = {h0 + static_cast<int64_t>(b64) * 64};
          bw_fp4_dot_block64_stream<WLAY, float, 1>(w_dn, nullptr, b64, hb, 1, acc);
        }
        float v = acc[0];
        v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
        if (sub_l == 0) dbuf[static_cast<int64_t>(dsts[0]) * n_embd + row] = v;
      } else {
        float acc[4] = {};
        const float* hrow[4] = {
            hbuf + static_cast<int64_t>(dsts[0]) * n_ff,
            hbuf + static_cast<int64_t>(dsts[1]) * n_ff,
            hbuf + static_cast<int64_t>(dsts[2]) * n_ff,
            hbuf + static_cast<int64_t>(dsts[3]) * n_ff};
        for (int b64 = sub_l; b64 < nb64; b64 += 8) {
          const int64_t off = static_cast<int64_t>(b64) * 64;
          const float* hb[4] = {hrow[0] + off, hrow[1] + off, hrow[2] + off, hrow[3] + off};
          bw_fp4_dot_block64_stream<WLAY, float, 4>(w_dn, nullptr, b64, hb, cnt, acc);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          if (t >= cnt) break;
          float v = acc[t];
          v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
          v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
          v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
          if (sub_l == 0) dbuf[static_cast<int64_t>(dsts[t]) * n_embd + row] = v;
        }
      }
    }
  }
}
#endif  // defined(BW_DEFINE_HC3_KERNELS)

// =================================================================================================
// 5. Per-Device Scratch Pool & Host Launchers (Prefill Dense, Prefill MoE, Raw HF, Decode HC3)
// =================================================================================================
struct BwFp4Scratch {
  std::mutex mu;
  uint8_t* a1_codes = nullptr;
  uint8_t* a1_scales = nullptr;
  uint8_t* a2_codes = nullptr;
  uint8_t* a2_scales = nullptr;
  size_t cap_codes = 0;
  size_t cap_scales = 0;
  uint8_t* up_codes = nullptr;
  uint8_t* up_scales = nullptr;
  size_t cap_up_codes = 0;
  size_t cap_up_scales = 0;
  const float* up_src = nullptr;
  int up_R = 0;
  int up_K = 0;
  uint32_t up_wtype = 0;
  const void* last_src = nullptr;
  int64_t last_ldx = 0;
  int last_rows = 0;
  int last_K = 0;
  int last_order = -1;
  bool last_is_mx = false;
  bool last_two_term = false;
  bool last_from_pfx4 = false;

  bool ensure_up(size_t need_codes, size_t need_scales) {
    if (need_codes > cap_up_codes) {
      if (up_codes) cudaFree(up_codes);
      up_codes = nullptr;
      cap_up_codes = 0;
      const size_t alloc_c = std::max<size_t>(need_codes, 4u * 1024u * 1024u);
      if (cudaMalloc(&up_codes, alloc_c) != cudaSuccess) { (void)cudaGetLastError(); return false; }
      cap_up_codes = alloc_c;
      clear_up();
    }
    if (need_scales > cap_up_scales) {
      if (up_scales) cudaFree(up_scales);
      up_scales = nullptr;
      cap_up_scales = 0;
      const size_t alloc_s = std::max<size_t>(need_scales, 256u * 1024u);
      if (cudaMalloc(&up_scales, alloc_s) != cudaSuccess) { (void)cudaGetLastError(); return false; }
      cap_up_scales = alloc_s;
      clear_up();
    }
    return true;
  }

  bool up_matches(const float* src, int R, int K, uint32_t wtype) const {
    return up_codes != nullptr && up_scales != nullptr &&
           up_src == src && up_R == R && up_K == K && up_wtype == wtype;
  }

  void clear_up() {
    up_src = nullptr;
    up_R = 0;
    up_K = 0;
    up_wtype = 0;
  }

  bool ensure(size_t need_codes, size_t need_scales, bool need_two_term = true) {
    if (need_codes > cap_codes) {
      if (a1_codes) cudaFree(a1_codes);
      if (a2_codes) cudaFree(a2_codes);
      a1_codes = nullptr;
      a2_codes = nullptr;
      cap_codes = 0;
      const size_t alloc_c = std::max<size_t>(need_codes, 4u * 1024u * 1024u);
      if (cudaMalloc(&a1_codes, alloc_c) != cudaSuccess) { (void)cudaGetLastError(); return false; }
      if (need_two_term) {
        if (cudaMalloc(&a2_codes, alloc_c) != cudaSuccess) {
          (void)cudaGetLastError();
          cudaFree(a1_codes);
          a1_codes = nullptr;
          return false;
        }
      }
      cap_codes = alloc_c;
      invalidate();
    } else if (need_two_term && !a2_codes) {
      if (cudaMalloc(&a2_codes, cap_codes) != cudaSuccess) { (void)cudaGetLastError(); return false; }
      invalidate();
    }
    if (need_scales > cap_scales) {
      if (a1_scales) cudaFree(a1_scales);
      if (a2_scales) cudaFree(a2_scales);
      a1_scales = nullptr;
      a2_scales = nullptr;
      cap_scales = 0;
      const size_t alloc_s = std::max<size_t>(need_scales, 512u * 1024u);
      if (cudaMalloc(&a1_scales, alloc_s) != cudaSuccess) { (void)cudaGetLastError(); return false; }
      if (need_two_term) {
        if (cudaMalloc(&a2_scales, alloc_s) != cudaSuccess) {
          (void)cudaGetLastError();
          cudaFree(a1_scales);
          a1_scales = nullptr;
          return false;
        }
      }
      cap_scales = alloc_s;
      invalidate();
    } else if (need_two_term && !a2_scales) {
      if (cudaMalloc(&a2_scales, cap_scales) != cudaSuccess) { (void)cudaGetLastError(); return false; }
      invalidate();
    }
    return true;
  }

  void invalidate() {
    last_src = nullptr;
    last_rows = 0;
    last_K = 0;
    last_order = -1;
  }
};

inline BwFp4Scratch& bw_fp4_scratch(int dev) {
  static BwFp4Scratch s_pool[64];
  return s_pool[(dev >= 0 && dev < 64) ? dev : 0];
}

inline void bw_fp4_invalidate_cache(int dev) {
  if (dev < 0 || dev >= 64) return;
  auto& sc = bw_fp4_scratch(dev);
  std::lock_guard<std::mutex> lk(sc.mu);
  sc.invalidate();
}

// Per-(device, stream) deterministic Split-K scratch for low-CTA dense W4A4 shapes (ported from bxd-v031).
struct BwFp4SplitKScratch {
  float* d_partial = nullptr;
  unsigned int* d_cnt = nullptr;
  int max_tile_splits = 0;  // Capacity in 128x128 FP32 tiles (2x capacity for 64x128 2-Term tiles!)
  int max_tiles = 0;
};

inline bool bw_w4a4_splitk_enabled() {
  static const int on = bw_env_int("VX_BW_W4A4_SPLITK", 1);
  return on != 0;
}

inline int bw_w4a4_tile_override() {
  static const int ov = [] {
    const char* s = std::getenv("VX_BW_W4A4_TILE");
    if (!s || !*s) return 0;
    if (std::strcmp(s, "large") == 0 || std::strcmp(s, "1") == 0) return 1;
    if (std::strcmp(s, "compact") == 0 || std::strcmp(s, "2") == 0) return 2;
    return 0;
  }();
  return ov;
}

inline BwFp4SplitKScratch get_bw_fp4_splitk_scratch(int dev, cudaStream_t stream) {
  struct Slot {
    bool used = false;
    cudaStream_t st = nullptr;
    BwFp4SplitKScratch sc{};
  };
  static std::mutex s_mu;
  static Slot table[16][4] = {};
  std::lock_guard<std::mutex> lk(s_mu);
  const int d = (dev >= 0 && dev < 16) ? dev : 0;
  for (int i = 0; i < 4; ++i) {
    if (table[d][i].used && table[d][i].st == stream) return table[d][i].sc;
  }
  int free_idx = -1;
  for (int i = 0; i < 4; ++i) {
    if (!table[d][i].used) { free_idx = i; break; }
  }
  if (free_idx < 0) return BwFp4SplitKScratch{};
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamGetCaptureInfo(stream, &cap, nullptr) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
    return BwFp4SplitKScratch{};
  }
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
    (void)cudaGetLastError();
    return BwFp4SplitKScratch{};
  }
  int cap_128 = 0;
  if (free_b > (2048ull << 20)) cap_128 = 512;
  else if (free_b > (512ull << 20)) cap_128 = 256;
  else if (free_b > (256ull << 20)) cap_128 = 128;
  if (cap_128 <= 0) return BwFp4SplitKScratch{};

  BwFp4SplitKScratch sc{};
  const size_t part_b = static_cast<size_t>(cap_128) * 128ull * 128ull * sizeof(float);
  constexpr int kMaxCntTiles = 512;
  if (cudaMalloc(&sc.d_partial, part_b) != cudaSuccess ||
      cudaMalloc(&sc.d_cnt, static_cast<size_t>(kMaxCntTiles) * sizeof(unsigned int)) != cudaSuccess) {
    (void)cudaGetLastError();
    if (sc.d_partial) (void)cudaFree(sc.d_partial);
    if (sc.d_cnt) (void)cudaFree(sc.d_cnt);
    return BwFp4SplitKScratch{};
  }
  (void)cudaMemset(sc.d_cnt, 0, static_cast<size_t>(kMaxCntTiles) * sizeof(unsigned int));
  sc.max_tile_splits = cap_128;
  sc.max_tiles = kMaxCntTiles;
  table[d][free_idx].used = true;
  table[d][free_idx].st = stream;
  table[d][free_idx].sc = sc;
  return sc;
}

// Unified Adaptive Dispatcher for Dense 5th-Gen FP4 GEMM:
//   - Large 3-Stage 1-Barrier Ring (`128x256` 1T / `128x128` 2T, 512t, 81 KiB SMEM)
//   - Compact 2-Stage (`128x128` 1T / `64x128` 2T, 256t, 36 KiB SMEM, 2 CTAs/SM) + Auto Split-K on low-CTA shapes
//   - One-time per-SKU empirical micro-autotuner (`Compact` vs `Large`, cached per shape bucket)
template <Fp4WeightLayout WLAY, bool TWO_TERM>
inline void launch_bw_fp4_dense_adaptive(
    const vx::kern::PfGemmArgs& a,
    const uint8_t* w_scales_opt,
    const uint8_t* a1_codes, const uint8_t* a1_scales,
    const uint8_t* a2_codes, const uint8_t* a2_scales,
    const float* xs_opt, float out_scale,
    int dev, const DeviceTraits& dt, cudaStream_t s) {
  static constexpr bool kIsMx = fp4_layout_is_mxfp4(WLAY);
  const int M = a.n_tok;
  const int N = a.M;
  const int K = a.K;
  const int nkt = K >> 7;
  const int gm_large = select_bw_w4a4_group_m(dt, M, K, TWO_TERM, true);
  const int gm_compact = select_bw_w4a4_group_m(dt, M, K, TWO_TERM, false);

  constexpr int kBmL = 128;
  constexpr int kBnL = TWO_TERM ? 128 : 256;
  constexpr int kBmS = TWO_TERM ? 64 : 128;
  constexpr int kBnS = 128;
  constexpr int kSmemL = TWO_TERM ? static_cast<int>(sizeof(BwFp4SmemLarge2T<kIsMx>))
                                  : static_cast<int>(sizeof(BwFp4SmemLarge1T<kIsMx>));

  const bool hw_can_large = (dt.optin_smem >= kSmemL);
  const int tile_ov = bw_w4a4_tile_override();
  bool use_large = false;
  bool can_autotune = false;
  if (tile_ov == 1) {
    use_large = hw_can_large;
  } else if (tile_ov == 2) {
    use_large = false;
  } else if (hw_can_large && M >= 96 && N >= kBnL) {
    const int ctas_l = ((M + kBmL - 1) / kBmL) * ((N + kBnL - 1) / kBnL);
    const int ctas_s = ((M + kBmS - 1) / kBmS) * ((N + kBnS - 1) / kBnS);
    const int slots_l = std::max(1, dt.sms);
    const int slots_s = std::max(1, dt.sms * 2);
    const float waves_l = static_cast<float>((ctas_l + slots_l - 1) / slots_l);
    const float waves_s = static_cast<float>((ctas_s + slots_s - 1) / slots_s);
    const float eff_l = static_cast<float>(ctas_l) / (waves_l * static_cast<float>(slots_l));
    const float eff_s = static_cast<float>(ctas_s) / (waves_s * static_cast<float>(slots_s));
    use_large = (ctas_l >= slots_l) && (eff_l * 1.05f >= eff_s);
    can_autotune = (M >= 128) && (ctas_l >= slots_l);
  }

  static int large_ready[16] = {};  // 0=uninit, 1=ok, -1=fallback
  const int r_slot = (dev >= 0 && dev < 16) ? dev : 0;
  if (large_ready[r_slot] == 0 && (use_large || can_autotune)) {
    const void* fn = TWO_TERM ? reinterpret_cast<const void*>(k_bw_fp4_dense_large_2t_s3_sm120<WLAY>)
                              : reinterpret_cast<const void*>(k_bw_fp4_dense_large_1t_s3_sm120<WLAY>);
    const cudaError_t e1 = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemL);
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (e1 == cudaSuccess) {
      large_ready[r_slot] = 1;
    } else {
      (void)cudaGetLastError();
      large_ready[r_slot] = -1;
    }
  }

  auto run_large = [&]() {
    const unsigned grid = static_cast<unsigned>(((M + kBmL - 1) / kBmL) * ((N + kBnL - 1) / kBnL));
    if constexpr (!TWO_TERM) {
      k_bw_fp4_dense_large_1t_s3_sm120<WLAY><<<grid, 512, kSmemL, s>>>(
          a, w_scales_opt, a1_codes, a1_scales, xs_opt, out_scale, gm_large);
    } else {
      k_bw_fp4_dense_large_2t_s3_sm120<WLAY><<<grid, 512, kSmemL, s>>>(
          a, w_scales_opt, a1_codes, a1_scales, a2_codes, a2_scales, xs_opt, out_scale, gm_large);
    }
  };

  auto run_compact = [&]() {
    const int base_ctas = ((M + kBmS - 1) / kBmS) * ((N + kBnS - 1) / kBnS);
    const int target_ctas = std::max(1, dt.sms * 2);
    if (bw_w4a4_splitk_enabled() && base_ctas > 0 && base_ctas < target_ctas && nkt >= 4) {
      const BwFp4SplitKScratch sk = get_bw_fp4_splitk_scratch(dev, s);
      const int max_sk_slots = TWO_TERM ? (sk.max_tile_splits * 2) : sk.max_tile_splits;
      if (sk.d_partial && sk.d_cnt && base_ctas <= sk.max_tiles && max_sk_slots >= base_ctas * 2) {
        const int want_s = (target_ctas + base_ctas - 1) / base_ctas;
        const int S = std::min({8, nkt / 2, max_sk_slots / base_ctas, want_s});
        if (S >= 2) {
          const dim3 grid(static_cast<unsigned>(base_ctas), static_cast<unsigned>(S));
          k_bw_fp4_dense_sm120<WLAY, TWO_TERM, kBmS, kBnS, true><<<grid, 256, 0, s>>>(
              a, w_scales_opt, a1_codes, a1_scales, a2_codes, a2_scales, xs_opt, out_scale, gm_compact,
              S, sk.d_partial, sk.d_cnt);
          return;
        }
      }
    }
    k_bw_fp4_dense_sm120<WLAY, TWO_TERM, kBmS, kBnS, false><<<static_cast<unsigned>(base_ctas), 256, 0, s>>>(
        a, w_scales_opt, a1_codes, a1_scales, a2_codes, a2_scales, xs_opt, out_scale, gm_compact);
  };

  // Per-(device, shape-bucket) one-time empirical autotune cache (0=untuned, 1=large, 2=compact).
  static int8_t autotune_cache[8][2][2][2] = {};
  const int dev_slot = dev & 7;
  const int big_m = (M >= 1024) ? 1 : 0;
  const int wide_n = (N >= 8192) ? 1 : 0;
  const int deep_k = (K >= 4096) ? 1 : 0;
  int8_t& cached = autotune_cache[dev_slot][big_m][wide_n][deep_k];

  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  const bool capturing = (cudaStreamGetCaptureInfo(s, &cap, nullptr) == cudaSuccess && cap != cudaStreamCaptureStatusNone);

  if (can_autotune && large_ready[r_slot] == 1 && cached == 0 && !capturing) {
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
      run_compact();
      (void)cudaEventRecord(ev0, s);
      run_compact();
      (void)cudaEventRecord(ev1, s);
      (void)cudaEventSynchronize(ev1);
      float ms_c = 1e9f;
      (void)cudaEventElapsedTime(&ms_c, ev0, ev1);

      run_large();
      (void)cudaEventRecord(ev0, s);
      run_large();
      (void)cudaEventRecord(ev1, s);
      (void)cudaEventSynchronize(ev1);
      float ms_l = 1e9f;
      (void)cudaEventElapsedTime(&ms_l, ev0, ev1);

      cached = (ms_l < ms_c) ? 1 : 2;
      if (std::getenv("VX_BW_W4A4_VERBOSE")) {
        std::printf("[BW-W4A4-AUTOTUNE] lay=%d 2T=%d M=%d N=%d K=%d: compact=%.3fms (gm=%d) vs large=%.3fms (gm=%d) -> %s\n",
                    static_cast<int>(WLAY), TWO_TERM ? 1 : 0, M, N, K, ms_c, gm_compact, ms_l, gm_large,
                    cached == 1 ? "LARGE" : "COMPACT");
      }
      (void)cudaEventDestroy(ev0);
      (void)cudaEventDestroy(ev1);
      return;  // `run_large()` already wrote exact output (`PF_OUT_STORE`)!
    }
    if (ev0) (void)cudaEventDestroy(ev0);
    if (ev1) (void)cudaEventDestroy(ev1);
  }

  const bool pick_large = (large_ready[r_slot] == 1) &&
                          (can_autotune && cached != 0 ? (cached == 1) : use_large);
  if (pick_large) run_large();
  else run_compact();
}

// Unified PfGemmArgs Blackwell FP4 prefill launcher (Dense & MoE T32/T64, GGUF NVFP4 / MXFP4 / VX_NVFP4).
template <Fp4WeightLayout WLAY, bool TWO_TERM>
inline bool launch_bw_pf_fp4_gguf(const vx::kern::PfGemmArgs& a, dim3 grid, cudaStream_t s, int cc, bool is_t64) {
  if (!is_blackwell_sm12x(cc)) return false;
  if (a.K <= 0 || (a.K & 127) != 0 || a.M <= 0) return false;
  static const int env_on = bw_env_int("VX_BW_FP4_PF", 1);
  if (env_on == 0) return false;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  const DeviceTraits dt = query_device_traits(dev, s);
  if (!dt.has_fp4_tc) return false;

  // Path A: MoE PfTile (on-the-fly in-CTA pf_x4 quantizer -> 0 global scratch, 100% CUDA Graph safe!).
  if (a.tiles) {
    if (!a.xh || !a.xs || !a.n_tiles || !a.order) return false;
    if (is_t64) {
      const dim3 g64(static_cast<unsigned>((a.M + 63) / 64), grid.y);
      k_bw_fp4_moe_pfx4_sm120<WLAY, TWO_TERM, 64, 64><<<g64, 256, 0, s>>>(a);
    } else {
      const dim3 g32(static_cast<unsigned>((a.M + 127) / 128), grid.y);
      k_bw_fp4_moe_pfx4_sm120<WLAY, TWO_TERM, 32, 128><<<g32, 256, 0, s>>>(a);
    }
    return true;
  }

  // Path B: Dense (`!a.tiles`), pre-quantizes activations once per source tensor into per-device cache.
  if (!a.w || a.n_tok <= 0) return false;
  if (!a.raw_x && (!a.xh || !a.xs)) return false;

  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return false;

  constexpr bool kIsMx = fp4_layout_is_mxfp4(WLAY);
  constexpr Fp4ActOrder kOrder = act_order_for_weight(WLAY);
  const bool use_raw = (a.raw_x != nullptr);
  const void* src_key = use_raw ? static_cast<const void*>(a.raw_x) : static_cast<const void*>(a.xh);

  const size_t need_codes = static_cast<size_t>(a.n_tok) * static_cast<size_t>(a.K >> 1);
  const size_t need_scales = static_cast<size_t>(a.n_tok) * static_cast<size_t>(kIsMx ? (a.K >> 5) : (a.K >> 4));

  auto& sc = bw_fp4_scratch(dev);
  std::lock_guard<std::mutex> lk(sc.mu);
  if (!sc.ensure(need_codes, need_scales)) return false;

  const bool cache_hit = (sc.last_src == src_key) &&
                         (!use_raw || sc.last_ldx == a.raw_ldx) &&
                         (sc.last_rows == a.n_tok) && (sc.last_K == a.K) &&
                         (sc.last_order == static_cast<int>(kOrder)) &&
                         (sc.last_is_mx == kIsMx) &&
                         (sc.last_from_pfx4 == !use_raw) &&
                         (sc.last_two_term || !TWO_TERM);

  if (!cache_hit) {
    if (use_raw) {
      if constexpr (kIsMx) {
        const int64_t total_blks = static_cast<int64_t>(a.n_tok) * (a.K >> 5);
        const unsigned qg = static_cast<unsigned>(std::clamp<int64_t>((total_blks + 31) / 32, 1, 65535));
        k_bw_quant_act_mxfp4<float, kOrder, TWO_TERM><<<qg, 256, 0, s>>>(
            a.raw_x, a.raw_ldx, a.n_tok, a.K, sc.a1_codes, sc.a1_scales, sc.a2_codes, sc.a2_scales);
      } else {
        const int64_t total_blks = static_cast<int64_t>(a.n_tok) * (a.K >> 4);
        const unsigned qg = static_cast<unsigned>(std::clamp<int64_t>((total_blks + 255) / 256, 1, 65535));
        k_bw_quant_act_nvfp4<float, kOrder, TWO_TERM><<<qg, 256, 0, s>>>(
            a.raw_x, a.raw_ldx, a.n_tok, a.K, sc.a1_codes, sc.a1_scales, sc.a2_codes, sc.a2_scales);
      }
    } else {
      const int64_t total_g = static_cast<int64_t>((a.n_tok + 7) >> 3) * (a.K >> 5);
      const unsigned qg = static_cast<unsigned>(std::clamp<int64_t>((total_g + 31) / 32, 1, 65535));
      k_bw_quant_act_pfx4_fp4<kIsMx, kOrder, TWO_TERM><<<qg, 256, 0, s>>>(
          a.xh, a.xl, a.n_tok, a.K, sc.a1_codes, sc.a1_scales, sc.a2_codes, sc.a2_scales);
    }
    sc.last_src = src_key;
    sc.last_ldx = use_raw ? a.raw_ldx : 0;
    sc.last_rows = a.n_tok;
    sc.last_K = a.K;
    sc.last_order = static_cast<int>(kOrder);
    sc.last_is_mx = kIsMx;
    sc.last_from_pfx4 = !use_raw;
    sc.last_two_term = TWO_TERM;
  }

  const float* xs_opt = use_raw ? nullptr : a.xs;
  launch_bw_fp4_dense_adaptive<WLAY, TWO_TERM>(
      a, nullptr, sc.a1_codes, sc.a1_scales, sc.a2_codes, sc.a2_scales, xs_opt, 1.0f, dev, dt, s);
  return true;
}

// Direct Raw HF SafeTensors MXFP4 / NVFP4 linear GEMM (Mistral 5 Flash/Nano & DS4.1 384E/128E).
template <Fp4WeightLayout WLAY, bool TWO_TERM = false>
inline bool launch_bw_raw_fp4_linear(
    const uint8_t* w_codes, const uint8_t* w_scales, int N, int K,
    const float* x, int64_t ldx, int M,
    float* y, int64_t ldy, float out_scale, int epi, cudaStream_t s) {
  static_assert(WLAY == Fp4WeightLayout::RawMxfp4 || WLAY == Fp4WeightLayout::RawNvfp4,
                "launch_bw_raw_fp4_linear requires RawMxfp4 or RawNvfp4");
  if (M <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  const DeviceTraits dt = query_device_traits(dev, s);
  if (!is_blackwell_sm12x(dt.cc) || !dt.has_fp4_tc) return false;

  constexpr bool kIsMx = (WLAY == Fp4WeightLayout::RawMxfp4);
  const size_t need_codes = static_cast<size_t>(M) * static_cast<size_t>(K >> 1);
  const size_t need_scales = static_cast<size_t>(M) * static_cast<size_t>(kIsMx ? (K >> 5) : (K >> 4));

  auto& sc = bw_fp4_scratch(dev);
  std::lock_guard<std::mutex> lk(sc.mu);
  if (!sc.ensure(need_codes, need_scales)) return false;

  if constexpr (kIsMx) {
    const int64_t total_blks = static_cast<int64_t>(M) * (K >> 5);
    const unsigned qg = static_cast<unsigned>(std::clamp<int64_t>((total_blks + 31) / 32, 1, 65535));
    k_bw_quant_act_mxfp4<float, Fp4ActOrder::Adjacent, TWO_TERM><<<qg, 256, 0, s>>>(
        x, ldx, M, K, sc.a1_codes, sc.a1_scales, sc.a2_codes, sc.a2_scales);
  } else {
    const int64_t total_blks = static_cast<int64_t>(M) * (K >> 4);
    const unsigned qg = static_cast<unsigned>(std::clamp<int64_t>((total_blks + 255) / 256, 1, 65535));
    k_bw_quant_act_nvfp4<float, Fp4ActOrder::Adjacent, TWO_TERM><<<qg, 256, 0, s>>>(
        x, ldx, M, K, sc.a1_codes, sc.a1_scales, sc.a2_codes, sc.a2_scales);
  }
  sc.invalidate();

  vx::kern::PfGemmArgs a{};
  a.w = w_codes;
  a.M = N;
  a.K = K;
  a.n_tok = M;
  a.mode = vx::kern::PF_OUT_STORE;
  a.y = y;
  a.ldy = ldy;
  a.epi = epi;

  launch_bw_fp4_dense_adaptive<WLAY, TWO_TERM>(
      a, w_scales, sc.a1_codes, sc.a1_scales, sc.a2_codes, sc.a2_scales, nullptr, out_scale, dev, dt, s);
  return true;
}

#if defined(BW_DEFINE_HC3_KERNELS)
// Blackwell native FP4 hc3 decode/SpecTree routed MoE launcher (GGML_NVFP4, MXFP4, VX_NVFP4).
inline bool try_launch_bw_hc3_fp4_decode(
    int gu_type, int down_type,
    const vx::kern::hc3::Groups* G,
    const float* x, const vx::kern::Dims& d,
    int64_t slab, int64_t down_row,
    float* hbuf, float* dbuf, int cells,
    cudaStream_t s, int cc, float swiglu_limit = 0.0f) {
  if (!is_blackwell_sm12x(cc)) return false;
  static const int env_on = bw_env_int("VX_BW_FP4_HC3", 1);
  if (env_on == 0) return false;
  if (d.H <= 0 || (d.H & 63) != 0 || d.ff <= 0 || (d.ff & 63) != 0 || cells <= 0) return false;

  auto to_wlay = [](int t) -> int {
    if (t == vx::kern::T_GGML_NVFP4) return static_cast<int>(Fp4WeightLayout::GgmlNvfp4);
    if (t == vx::kern::T_MXFP4) return static_cast<int>(Fp4WeightLayout::GgmlMxfp4);
    if (t == vx::kern::T_NVFP4) return static_cast<int>(Fp4WeightLayout::VxNvfp4);
    return -1;
  };
  const int gu_l = to_wlay(gu_type);
  const int dn_l = to_wlay(down_type);
  if (gu_l < 0 || dn_l < 0) return false;

  const int64_t gu_rb = slab / d.ff;
  const unsigned gy = static_cast<unsigned>(std::min(cells, 256));
  const dim3 g_gu(static_cast<unsigned>((d.ff + 7) / 8), gy);
  const dim3 g_dn(static_cast<unsigned>((d.H + 31) / 32), gy);
  const bool use_smem_x = (d.H <= 4096) && ((d.H & 3) == 0);
  const size_t gu_smem = use_smem_x ? (4ull * static_cast<size_t>(d.H) * sizeof(__half)) : 0ull;

  auto launch_gu = [&]<Fp4WeightLayout WL>() {
    if (use_smem_x) {
      k_bw_fp4_hc3_gu_swiglu_sm120<WL, true><<<g_gu, 256, gu_smem, s>>>(
          G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, G->ent_dst,
          x, slab, gu_rb, d.ff, d.H, swiglu_limit, hbuf);
    } else {
      k_bw_fp4_hc3_gu_swiglu_sm120<WL, false><<<g_gu, 256, 0, s>>>(
          G->grp_ptr, G->grp_start, &G->n_groups, G->ent_tok, G->ent_dst,
          x, slab, gu_rb, d.ff, d.H, swiglu_limit, hbuf);
    }
  };
  if (gu_l == static_cast<int>(Fp4WeightLayout::GgmlNvfp4)) {
    launch_gu.template operator()<Fp4WeightLayout::GgmlNvfp4>();
  } else if (gu_l == static_cast<int>(Fp4WeightLayout::GgmlMxfp4)) {
    launch_gu.template operator()<Fp4WeightLayout::GgmlMxfp4>();
  } else {
    launch_gu.template operator()<Fp4WeightLayout::VxNvfp4>();
  }

  if (dn_l == static_cast<int>(Fp4WeightLayout::GgmlNvfp4)) {
    k_bw_fp4_hc3_down_sm120<Fp4WeightLayout::GgmlNvfp4><<<g_dn, 256, 0, s>>>(
        G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst,
        hbuf, 2 * slab, down_row, d.ff, d.H, dbuf);
  } else if (dn_l == static_cast<int>(Fp4WeightLayout::GgmlMxfp4)) {
    k_bw_fp4_hc3_down_sm120<Fp4WeightLayout::GgmlMxfp4><<<g_dn, 256, 0, s>>>(
        G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst,
        hbuf, 2 * slab, down_row, d.ff, d.H, dbuf);
  } else {
    k_bw_fp4_hc3_down_sm120<Fp4WeightLayout::VxNvfp4><<<g_dn, 256, 0, s>>>(
        G->grp_ptr, G->grp_start, &G->n_groups, G->ent_dst,
        hbuf, 2 * slab, down_row, d.ff, d.H, dbuf);
  }
  return true;
}
#endif  // defined(BW_DEFINE_HC3_KERNELS)

#endif  // defined(__CUDACC__)

}  // namespace vx::arch::blackwell
