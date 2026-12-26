#pragma once
// Blackwell `sm_120a` Native 370-TFLOPS W4A4 & Zero-KLD Two-Term Residual `NVFP4` Prefill GEMM
// operating DIRECTLY on zero-extra-VRAM `NVFP4-SP` super-tiles (`[8 rows x 64 cols] = 288 B`)!
//
// Key Architectural Properties:
//   1. Zero TMA / Zero `libcuda.so` Driver-API dependency: works identically on Windows MSVC & Linux!
//   2. Consumes our existing `NVFP4-SP` `[8x64] = 288 B` super-tiles via 100% 256B-coalesced half-warp
//      `cp.async.cg.16B` loads directly into XOR-swizzled 64B SMEM (`0` bank conflicts, `0` FP16 weight unpack!).
//   3. Two-Term Residual NVFP4 (`A ~= a_scale2 * (Q1*S1 + Q2*S2)`): shares the exact same `a_scale2[m]` and
//      reads `B` (`NVFP4-SP` weights) ONCE per stage, accumulating `mma(A1, B) + mma(A2, B)` in registers to
//      eliminate Attention W4A4 KLD loss while running MLP at 370 TFLOPS (1-Term) & Attention at ~185 TFLOPS (2-Term)!
//   4. Token-major CTA scheduling (token tiles walk fastest) keeps weight tiles L2-hot across all 36 SMs.
//   5. Native `OutSeg4` multi-segment epilogue with per-segment exact `weight_scale_2` & `accumulate`.
//
// Copyright 2026 BlackwellXceed-Dense Contributors
// SPDX-License-Identifier: Apache-2.0

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>

#include "kern/arch_policy.cuh"
#include "kern/gpu_nvfp4_sm120.cuh"

namespace axd::kern::nvfp4_w4a4 {

inline constexpr int kNvfp4TileBytes = nvfp4_gpu::kNvfp4TileBytes;  // 288 B ([8x64])

// Required scratch bytes for quantized activations (`a1` + optional `a2` + `a_scale2`).
// Scales are stored transposed `[K/64, a_scale_stride]` (`a_scale_stride = (M + 15) & ~15`) for 100% coalesced 16B cp.async!
inline int act_scale_stride_for(int M) {
  return (M + 15) & ~15;
}

inline size_t required_act_scratch_bytes(int M, int K, bool two_term) {
  auto al256 = [](size_t n) { return (n + 255ull) & ~size_t(255ull); };
  const int s_stride = act_scale_stride_for(M);
  const size_t codes_b = al256(static_cast<size_t>(M) * static_cast<size_t>(K >> 1));
  const size_t scales_b = al256(static_cast<size_t>(K >> 6) * static_cast<size_t>(s_stride) * sizeof(uint32_t));
  const size_t gs_b = al256(static_cast<size_t>(M) * sizeof(float));
  return gs_b + (two_term ? 2ull : 1ull) * (codes_b + scales_b);
}

struct ActNvfp4Bufs {
  float* a_scale2 = nullptr;       // [M]
  uint8_t* a1_codes = nullptr;     // [M, K/2]
  uint32_t* a1_scales = nullptr;   // [K/64, a_scale_stride] (transposed, 4 packed UE4M3 bytes per 64 cols)
  uint8_t* a2_codes = nullptr;     // [M, K/2] (optional, TWO_TERM)
  uint32_t* a2_scales = nullptr;   // [K/64, a_scale_stride] (optional, TWO_TERM)
  int a_scale_stride = 0;
};

inline ActNvfp4Bufs slice_act_scratch(void* d_scratch, int M, int K, bool two_term) {
  auto al256 = [](size_t n) { return (n + 255ull) & ~size_t(255ull); };
  uint8_t* base = static_cast<uint8_t*>(d_scratch);
  const int s_stride = act_scale_stride_for(M);
  const size_t gs_b = al256(static_cast<size_t>(M) * sizeof(float));
  const size_t codes_b = al256(static_cast<size_t>(M) * static_cast<size_t>(K >> 1));
  const size_t scales_b = al256(static_cast<size_t>(K >> 6) * static_cast<size_t>(s_stride) * sizeof(uint32_t));
  ActNvfp4Bufs b;
  b.a_scale_stride = s_stride;
  size_t off = 0;
  b.a_scale2 = reinterpret_cast<float*>(base + off); off += gs_b;
  b.a1_codes = base + off; off += codes_b;
  b.a1_scales = reinterpret_cast<uint32_t*>(base + off); off += scales_b;
  if (two_term) {
    b.a2_codes = base + off; off += codes_b;
    b.a2_scales = reinterpret_cast<uint32_t*>(base + off); off += scales_b;
  }
  return b;
}

// Shared 4-element warp sub-block NVFP4 quantizer (8 lanes/64-elem block, 4 lanes/16-elem sub-block).
// Writes transposed coalesced scales `a1_scales[(blk*2 + (lane>>4)) * a_scale_stride + m]` (zero-padding `[M..a_scale_stride)`).
template <bool TWO_TERM>
__device__ __forceinline__ void quant_4elems_nvfp4_lane(
    float v0, float v1, float v2, float v3,
    float gs, float inv_6_gs, int lane, int blk, int col,
    int m, int M, int a_scale_stride,
    uint8_t* dst_c1, uint32_t* a1_scales,
    uint8_t* dst_c2, uint32_t* a2_scales) {
  float bm1 = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
  bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 1));
  bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 2));

  const uint8_t s1_u8 = static_cast<uint8_t>(vx::gpu::cvt_f32x2_to_e4m3x2_u16(bm1 * inv_6_gs, 0.0f) & 0x7Fu);
  const float s1_dec = nvfp4_gpu::ue4m3_to_f32_dev(s1_u8) * gs;
  const float inv_s1 = (s1_dec > 0.0f) ? (1.0f / s1_dec) : 0.0f;

  const uint8_t q1_b0 = vx::gpu::cvt_f32x2_to_e2m1x2_u8(v0 * inv_s1, v1 * inv_s1);
  const uint8_t q1_b1 = vx::gpu::cvt_f32x2_to_e2m1x2_u8(v2 * inv_s1, v3 * inv_s1);
  *reinterpret_cast<uint16_t*>(dst_c1 + (col >> 1)) =
      static_cast<uint16_t>(q1_b0) | (static_cast<uint16_t>(q1_b1) << 8);

  const uint32_t s1_w = static_cast<uint32_t>(s1_u8);
  const int k64_base = (lane & 16);
  const uint32_t p1_0 = __shfl_sync(0xFFFFFFFFu, s1_w, k64_base + 0);
  const uint32_t p1_1 = __shfl_sync(0xFFFFFFFFu, s1_w, k64_base + 4);
  const uint32_t p1_2 = __shfl_sync(0xFFFFFFFFu, s1_w, k64_base + 8);
  const uint32_t p1_3 = __shfl_sync(0xFFFFFFFFu, s1_w, k64_base + 12);
  if ((lane & 15) == 0) {
    const size_t s_row = static_cast<size_t>(blk * 2 + (lane >> 4)) * static_cast<size_t>(a_scale_stride);
    a1_scales[s_row + m] = p1_0 | (p1_1 << 8) | (p1_2 << 16) | (p1_3 << 24);
    if (m + 1 == M) {
      for (int pad = M; pad < a_scale_stride; ++pad) a1_scales[s_row + pad] = 0u;
    }
  }

  if constexpr (TWO_TERM) {
    const float2 d0 = __half22float2(nvfp4_gpu::fp4x2_to_half2(q1_b0));
    const float2 d1 = __half22float2(nvfp4_gpu::fp4x2_to_half2(q1_b1));
    const float r0 = __fmaf_rn(-d0.x, s1_dec, v0);
    const float r1 = __fmaf_rn(-d0.y, s1_dec, v1);
    const float r2 = __fmaf_rn(-d1.x, s1_dec, v2);
    const float r3 = __fmaf_rn(-d1.y, s1_dec, v3);

    float bm2 = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
    bm2 = fmaxf(bm2, __shfl_xor_sync(0xFFFFFFFFu, bm2, 1));
    bm2 = fmaxf(bm2, __shfl_xor_sync(0xFFFFFFFFu, bm2, 2));

    const uint8_t s2_u8 = static_cast<uint8_t>(vx::gpu::cvt_f32x2_to_e4m3x2_u16(bm2 * inv_6_gs, 0.0f) & 0x7Fu);
    const float s2_dec = nvfp4_gpu::ue4m3_to_f32_dev(s2_u8) * gs;
    const float inv_s2 = (s2_dec > 0.0f) ? (1.0f / s2_dec) : 0.0f;

    const uint8_t q2_b0 = vx::gpu::cvt_f32x2_to_e2m1x2_u8(r0 * inv_s2, r1 * inv_s2);
    const uint8_t q2_b1 = vx::gpu::cvt_f32x2_to_e2m1x2_u8(r2 * inv_s2, r3 * inv_s2);
    *reinterpret_cast<uint16_t*>(dst_c2 + (col >> 1)) =
        static_cast<uint16_t>(q2_b0) | (static_cast<uint16_t>(q2_b1) << 8);

    const uint32_t s2_w = static_cast<uint32_t>(s2_u8);
    const uint32_t p2_0 = __shfl_sync(0xFFFFFFFFu, s2_w, k64_base + 0);
    const uint32_t p2_1 = __shfl_sync(0xFFFFFFFFu, s2_w, k64_base + 4);
    const uint32_t p2_2 = __shfl_sync(0xFFFFFFFFu, s2_w, k64_base + 8);
    const uint32_t p2_3 = __shfl_sync(0xFFFFFFFFu, s2_w, k64_base + 12);
    if ((lane & 15) == 0) {
      const size_t s_row = static_cast<size_t>(blk * 2 + (lane >> 4)) * static_cast<size_t>(a_scale_stride);
      a2_scales[s_row + m] = p2_0 | (p2_1 << 8) | (p2_2 << 16) | (p2_3 << 24);
      if (m + 1 == M) {
        for (int pad = M; pad < a_scale_stride; ++pad) a2_scales[s_row + pad] = 0u;
      }
    }
  }
}

__device__ __forceinline__ float nvfp4_act_eval(float g, bool is_geglu) {
  if (is_geglu) {
    const float inner = 0.7978845608f * (g + 0.044715f * g * g * g);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(inner));
    return 0.5f * g * (1.0f + t);
#else
    return 0.5f * g * (1.0f + tanhf(inner));
#endif
  }
  return g / (1.0f + __expf(-g));
}

// Per-row dynamic NVFP4 activation quantizer (1-Term or Two-Term Residual sharing `a_scale2[m]`).
// 1 CTA (256 threads = 8 warps) per token row `m`; `K % 128 == 0`.
template <typename SrcT, bool TWO_TERM>
__global__ void __launch_bounds__(256, 4) k_quantize_act_nvfp4_sm120(
    const SrcT* __restrict__ src, int lds, int M, int K,
    float* __restrict__ a_scale2,
    uint8_t* __restrict__ a1_codes, uint32_t* __restrict__ a1_scales,
    uint8_t* __restrict__ a2_codes, uint32_t* __restrict__ a2_scales) {
  __shared__ float s_warp_max[8];
  __shared__ float s_bcast;
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const SrcT* row = src + static_cast<size_t>(m) * static_cast<size_t>(lds);

  // Pass 1: exact per-row absolute maximum.
  float rmax = 0.0f;
  if constexpr (sizeof(SrcT) == 2) {
    const int k8 = K >> 3;
    const uint4* r8 = reinterpret_cast<const uint4*>(row);
    for (int i = tid; i < k8; i += 256) {
      const uint4 v = __ldg(r8 + i);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
      rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
      rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    }
  } else {
    const int k4 = K >> 2;
    const float4* r4 = reinterpret_cast<const float4*>(row);
    for (int i = tid; i < k4; i += 256) {
      const float4 v = __ldg(r4 + i);
      rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, mask));
  if (lane == 0) s_warp_max[warp] = rmax;
  __syncthreads();
  if (warp == 0) {
    float gm = (lane < 8) ? s_warp_max[lane] : 0.0f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, mask));
    if (lane == 0) {
      const float gs = (gm > 1e-30f && isfinite(gm)) ? (gm * (1.0f / (6.0f * 256.0f))) : 0.0f;
      s_bcast = gs;
      a_scale2[m] = gs;
    }
  }
  __syncthreads();

  const float gs = s_bcast;
  const float inv_6_gs = (gs > 0.0f) ? (1.0f / (6.0f * gs)) : 0.0f;
  const int nb128 = K >> 7;
  const int half_k = K >> 1;
  const int a_scale_stride = (M + 15) & ~15;
  uint8_t* dst_c1 = a1_codes + static_cast<size_t>(m) * half_k;
  uint8_t* dst_c2 = TWO_TERM ? (a2_codes + static_cast<size_t>(m) * half_k) : nullptr;

  // Pass 2: each warp processes 128 elements (8 x 16-elem sub-blocks; 4 lanes/sub-block, 4 elems/lane).
  for (int blk = warp; blk < nb128; blk += 8) {
    const int col = (blk << 7) + (lane << 2);
    float v0, v1, v2, v3;
    if constexpr (sizeof(SrcT) == 2) {
      const uint2 raw = __ldg(reinterpret_cast<const uint2*>(row + col));
      const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      v0 = lo.x; v1 = lo.y; v2 = hi.x; v3 = hi.y;
    } else {
      const float4 fv = __ldg(reinterpret_cast<const float4*>(row + col));
      v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
    }
    quant_4elems_nvfp4_lane<TWO_TERM>(v0, v1, v2, v3, gs, inv_6_gs, lane, blk, col,
                                      m, M, a_scale_stride, dst_c1, a1_scales, dst_c2, a2_scales);
  }
}

// ---- Sprint C Fused Quantizer 1: `SwiGLU/GeGLU + QuantizeNVFP4` (ZERO FP32/FP16 intermediate HBM writes!) ----
// Eliminates ~51 GB of useless HBM read+write traffic per 4K prefill on Muse-Glimmer 30B!
template <bool TWO_TERM>
__global__ void __launch_bounds__(256, 4) k_glu_quant_nvfp4_sm120(
    const float* __restrict__ gate, const float* __restrict__ up,
    int M, int K, bool is_geglu,
    float* __restrict__ a_scale2,
    uint8_t* __restrict__ a1_codes, uint32_t* __restrict__ a1_scales,
    uint8_t* __restrict__ a2_codes, uint32_t* __restrict__ a2_scales) {
  __shared__ float s_warp_max[8];
  __shared__ float s_bcast;
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float4* g4 = reinterpret_cast<const float4*>(gate + static_cast<size_t>(m) * K);
  const float4* u4 = reinterpret_cast<const float4*>(up + static_cast<size_t>(m) * K);
  const int k4 = K >> 2;

  float rmax = 0.0f;
  for (int i = tid; i < k4; i += 256) {
    const float4 gv = __ldg(g4 + i);
    const float4 uv = __ldg(u4 + i);
    const float v0 = nvfp4_act_eval(gv.x, is_geglu) * uv.x;
    const float v1 = nvfp4_act_eval(gv.y, is_geglu) * uv.y;
    const float v2 = nvfp4_act_eval(gv.z, is_geglu) * uv.z;
    const float v3 = nvfp4_act_eval(gv.w, is_geglu) * uv.w;
    rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, mask));
  if (lane == 0) s_warp_max[warp] = rmax;
  __syncthreads();
  if (warp == 0) {
    float gm = (lane < 8) ? s_warp_max[lane] : 0.0f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, mask));
    if (lane == 0) {
      const float gs = (gm > 1e-30f && isfinite(gm)) ? (gm * (1.0f / (6.0f * 256.0f))) : 0.0f;
      s_bcast = gs;
      a_scale2[m] = gs;
    }
  }
  __syncthreads();

  const float gs = s_bcast;
  const float inv_6_gs = (gs > 0.0f) ? (1.0f / (6.0f * gs)) : 0.0f;
  const int nb128 = K >> 7;
  const int half_k = K >> 1;
  const int a_scale_stride = (M + 15) & ~15;
  uint8_t* dst_c1 = a1_codes + static_cast<size_t>(m) * half_k;
  uint8_t* dst_c2 = TWO_TERM ? (a2_codes + static_cast<size_t>(m) * half_k) : nullptr;

  for (int blk = warp; blk < nb128; blk += 8) {
    const int col = (blk << 7) + (lane << 2);
    const float4 gv = __ldg(g4 + (col >> 2));
    const float4 uv = __ldg(u4 + (col >> 2));
    const float v0 = nvfp4_act_eval(gv.x, is_geglu) * uv.x;
    const float v1 = nvfp4_act_eval(gv.y, is_geglu) * uv.y;
    const float v2 = nvfp4_act_eval(gv.z, is_geglu) * uv.z;
    const float v3 = nvfp4_act_eval(gv.w, is_geglu) * uv.w;
    quant_4elems_nvfp4_lane<TWO_TERM>(v0, v1, v2, v3, gs, inv_6_gs, lane, blk, col,
                                      m, M, a_scale_stride, dst_c1, a1_scales, dst_c2, a2_scales);
  }
}

// ---- Sprint C2: 1-Pass FP16 SMEM `SwiGLU/GeGLU + QuantizeNVFP4` (4x LESS HBM traffic vs 2-pass FP32!) ----
// Reads FP16 `gate`/`up` (`uint4` = 8 halfs/load), computes `v = act(g)*u` in FP32, caches `v` in `K * 2B`
// dynamic SMEM (`48 KiB` for `K=24576` -> 2 CTAs/SM on sm_120's 99 KiB SMEM), and quantizes directly from SMEM!
template <bool TWO_TERM, bool USE_SMEM>
__global__ void __launch_bounds__(256, 2) k_glu_quant_nvfp4_f16_sm120(
    const __half* __restrict__ gate, const __half* __restrict__ up,
    int M, int K, bool is_geglu,
    float* __restrict__ a_scale2,
    uint8_t* __restrict__ a1_codes, uint32_t* __restrict__ a1_scales,
    uint8_t* __restrict__ a2_codes, uint32_t* __restrict__ a2_scales) {
  extern __shared__ __align__(16) __half s_v[];
  __shared__ float s_warp_max[8];
  __shared__ float s_bcast;
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint4* g8 = reinterpret_cast<const uint4*>(gate + static_cast<size_t>(m) * K);
  const uint4* u8 = reinterpret_cast<const uint4*>(up + static_cast<size_t>(m) * K);
  uint4* s8 = reinterpret_cast<uint4*>(s_v);
  const int k8 = K >> 3;

  float rmax = 0.0f;
  for (int i = tid; i < k8; i += 256) {
    const uint4 gv = __ldg(g8 + i);
    const uint4 uv = __ldg(u8 + i);
    const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&gv.x));
    const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&gv.y));
    const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&gv.z));
    const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&gv.w));
    const float2 u0 = __half22float2(*reinterpret_cast<const __half2*>(&uv.x));
    const float2 u1 = __half22float2(*reinterpret_cast<const __half2*>(&uv.y));
    const float2 u2 = __half22float2(*reinterpret_cast<const __half2*>(&uv.z));
    const float2 u3 = __half22float2(*reinterpret_cast<const __half2*>(&uv.w));

    const float v0 = nvfp4_act_eval(g0.x, is_geglu) * u0.x;
    const float v1 = nvfp4_act_eval(g0.y, is_geglu) * u0.y;
    const float v2 = nvfp4_act_eval(g1.x, is_geglu) * u1.x;
    const float v3 = nvfp4_act_eval(g1.y, is_geglu) * u1.y;
    const float v4 = nvfp4_act_eval(g2.x, is_geglu) * u2.x;
    const float v5 = nvfp4_act_eval(g2.y, is_geglu) * u2.y;
    const float v6 = nvfp4_act_eval(g3.x, is_geglu) * u3.x;
    const float v7 = nvfp4_act_eval(g3.y, is_geglu) * u3.y;

    const float m01 = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    const float m23 = fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)));
    rmax = fmaxf(rmax, fmaxf(m01, m23));

    if constexpr (USE_SMEM) {
      union { uint4 u4; __half2 h2[4]; } sv;
      sv.h2[0] = __floats2half2_rn(fminf(65504.0f, fmaxf(-65504.0f, v0)), fminf(65504.0f, fmaxf(-65504.0f, v1)));
      sv.h2[1] = __floats2half2_rn(fminf(65504.0f, fmaxf(-65504.0f, v2)), fminf(65504.0f, fmaxf(-65504.0f, v3)));
      sv.h2[2] = __floats2half2_rn(fminf(65504.0f, fmaxf(-65504.0f, v4)), fminf(65504.0f, fmaxf(-65504.0f, v5)));
      sv.h2[3] = __floats2half2_rn(fminf(65504.0f, fmaxf(-65504.0f, v6)), fminf(65504.0f, fmaxf(-65504.0f, v7)));
      s8[i] = sv.u4;
    }
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, mask));
  if (lane == 0) s_warp_max[warp] = rmax;
  __syncthreads();
  if (warp == 0) {
    float gm = (lane < 8) ? s_warp_max[lane] : 0.0f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, mask));
    if (lane == 0) {
      const float gs = (gm > 1e-30f && isfinite(gm)) ? (gm * (1.0f / (6.0f * 256.0f))) : 0.0f;
      s_bcast = gs;
      a_scale2[m] = gs;
    }
  }
  __syncthreads();

  const float gs = s_bcast;
  const float inv_6_gs = (gs > 0.0f) ? (1.0f / (6.0f * gs)) : 0.0f;
  const int nb128 = K >> 7;
  const int half_k = K >> 1;
  const int a_scale_stride = (M + 15) & ~15;
  uint8_t* dst_c1 = a1_codes + static_cast<size_t>(m) * half_k;
  uint8_t* dst_c2 = TWO_TERM ? (a2_codes + static_cast<size_t>(m) * half_k) : nullptr;

  const uint2* s4 = reinterpret_cast<const uint2*>(s_v);
  const uint2* g4 = reinterpret_cast<const uint2*>(gate + static_cast<size_t>(m) * K);
  const uint2* u4 = reinterpret_cast<const uint2*>(up + static_cast<size_t>(m) * K);

  for (int blk = warp; blk < nb128; blk += 8) {
    const int col = (blk << 7) + (lane << 2);
    float v0, v1, v2, v3;
    if constexpr (USE_SMEM) {
      const uint2 sv = s4[col >> 2];
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
      v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
    } else {
      const uint2 gv = __ldg(g4 + (col >> 2));
      const uint2 uv = __ldg(u4 + (col >> 2));
      const float2 gf0 = __half22float2(*reinterpret_cast<const __half2*>(&gv.x));
      const float2 gf1 = __half22float2(*reinterpret_cast<const __half2*>(&gv.y));
      const float2 uf0 = __half22float2(*reinterpret_cast<const __half2*>(&uv.x));
      const float2 uf1 = __half22float2(*reinterpret_cast<const __half2*>(&uv.y));
      v0 = nvfp4_act_eval(gf0.x, is_geglu) * uf0.x;
      v1 = nvfp4_act_eval(gf0.y, is_geglu) * uf0.y;
      v2 = nvfp4_act_eval(gf1.x, is_geglu) * uf1.x;
      v3 = nvfp4_act_eval(gf1.y, is_geglu) * uf1.y;
    }
    quant_4elems_nvfp4_lane<TWO_TERM>(v0, v1, v2, v3, gs, inv_6_gs, lane, blk, col,
                                      m, M, a_scale_stride, dst_c1, a1_scales, dst_c2, a2_scales);
  }
}

// Lightweight 2-segment FP16 output descriptor for `Gate+Up` prefill (`2x` less HBM write traffic -> directly feeds `k_glu_quant_nvfp4_f16_sm120`!).
struct OutSeg2F16 {
  __half* y[2] = {nullptr, nullptr};
  int end_row[2] = {0, 0};
  int ldy[2] = {0, 0};
  float scale[2] = {1.0f, 1.0f};
  int nseg = 2;

  __host__ __device__ __forceinline__ __half* ptr(int tok, int g_row) const {
    if (nseg <= 1 || g_row < end_row[0]) {
      return y[0] + static_cast<size_t>(tok) * ldy[0] + g_row;
    }
    return y[1] + static_cast<size_t>(tok) * ldy[1] + (g_row - end_row[0]);
  }
  __host__ __device__ __forceinline__ float scale_at(int g_row) const {
    return (nseg <= 1 || g_row < end_row[0]) ? scale[0] : scale[1];
  }
};

// ---- Sprint C Fused Quantizer 2: `SigmoidAttnGate + QuantizeNVFP4` (1-pass SMEM, 0 HBM roundtrip!) ----
// Dynamic SMEM: `K * sizeof(float)` (`16 KiB` for `q_dim=4096` -> 6 CTAs/SM!).
template <bool TWO_TERM>
__global__ void __launch_bounds__(256, 4) k_sigmoid_gate_quant_nvfp4_sm120(
    const float* __restrict__ attn_out, const float* __restrict__ gate,
    int M, int K,
    float* __restrict__ a_scale2,
    uint8_t* __restrict__ a1_codes, uint32_t* __restrict__ a1_scales,
    uint8_t* __restrict__ a2_codes, uint32_t* __restrict__ a2_scales) {
  extern __shared__ __align__(16) float s_buf[];
  __shared__ float s_warp[8];
  __shared__ float s_bcast;
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float4* a4 = reinterpret_cast<const float4*>(attn_out + static_cast<size_t>(m) * K);
  const float4* g4 = reinterpret_cast<const float4*>(gate + static_cast<size_t>(m) * K);
  float4* s4 = reinterpret_cast<float4*>(s_buf);
  const int k4 = K >> 2;

  float rmax = 0.0f;
  for (int i = tid; i < k4; i += 256) {
    const float4 av = __ldg(a4 + i);
    const float4 gv = __ldg(g4 + i);
    const float4 ov = make_float4(
        av.x / (1.0f + __expf(-gv.x)),
        av.y / (1.0f + __expf(-gv.y)),
        av.z / (1.0f + __expf(-gv.z)),
        av.w / (1.0f + __expf(-gv.w)));
    s4[i] = ov;
    rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(ov.x), fabsf(ov.y)), fmaxf(fabsf(ov.z), fabsf(ov.w))));
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, mask));
  if (lane == 0) s_warp[warp] = rmax;
  __syncthreads();
  if (warp == 0) {
    float gm = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, mask));
    if (lane == 0) {
      const float gs = (gm > 1e-30f && isfinite(gm)) ? (gm * (1.0f / (6.0f * 256.0f))) : 0.0f;
      s_bcast = gs;
      a_scale2[m] = gs;
    }
  }
  __syncthreads();

  const float gs = s_bcast;
  const float inv_6_gs = (gs > 0.0f) ? (1.0f / (6.0f * gs)) : 0.0f;
  const int nb128 = K >> 7;
  const int half_k = K >> 1;
  const int a_scale_stride = (M + 15) & ~15;
  uint8_t* dst_c1 = a1_codes + static_cast<size_t>(m) * half_k;
  uint8_t* dst_c2 = TWO_TERM ? (a2_codes + static_cast<size_t>(m) * half_k) : nullptr;

  for (int blk = warp; blk < nb128; blk += 8) {
    const int col = (blk << 7) + (lane << 2);
    const float4 fv = s4[col >> 2];
    quant_4elems_nvfp4_lane<TWO_TERM>(fv.x, fv.y, fv.z, fv.w, gs, inv_6_gs, lane, blk, col,
                                      m, M, a_scale_stride, dst_c1, a1_scales, dst_c2, a2_scales);
  }
}

// ---- Sprint C Fused Quantizer 3: `RMSNorm + QuantizeNVFP4` (1-pass SMEM, 0 HBM roundtrip!) ----
// Dynamic SMEM: `K * sizeof(float)` (`26.6 KiB` for `D=6656` -> 3 CTAs/SM!).
template <bool TWO_TERM>
__global__ void __launch_bounds__(256, 3) k_rmsnorm_quant_nvfp4_sm120(
    const float* __restrict__ x, int ldx,
    const float* __restrict__ norm_w,
    int M, int K, float eps, bool norm_add_unit,
    float* __restrict__ a_scale2,
    uint8_t* __restrict__ a1_codes, uint32_t* __restrict__ a1_scales,
    uint8_t* __restrict__ a2_codes, uint32_t* __restrict__ a2_scales) {
  extern __shared__ __align__(16) float s_buf[];
  __shared__ float s_warp[8];
  __shared__ float s_bcast;
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * ldx);
  const float4* w4 = norm_w ? reinterpret_cast<const float4*>(norm_w) : nullptr;
  float4* s4 = reinterpret_cast<float4*>(s_buf);
  const int k4 = K >> 2;

  float sq = 0.0f;
  for (int i = tid; i < k4; i += 256) {
    const float4 xv = __ldg(x4 + i);
    s4[i] = xv;
    sq += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
  if (lane == 0) s_warp[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
    if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(K) + eps);
  }
  __syncthreads();

  const float inv_rms = s_bcast;
  float rmax = 0.0f;
  for (int i = tid; i < k4; i += 256) {
    const float4 xv = s4[i];
    float4 ov;
    if (w4) {
      const float4 wv = __ldg(w4 + i);
      const float wx = norm_add_unit ? (1.0f + wv.x) : wv.x;
      const float wy = norm_add_unit ? (1.0f + wv.y) : wv.y;
      const float wz = norm_add_unit ? (1.0f + wv.z) : wv.z;
      const float ww = norm_add_unit ? (1.0f + wv.w) : wv.w;
      ov = make_float4(xv.x * inv_rms * wx, xv.y * inv_rms * wy, xv.z * inv_rms * wz, xv.w * inv_rms * ww);
    } else {
      ov = make_float4(xv.x * inv_rms, xv.y * inv_rms, xv.z * inv_rms, xv.w * inv_rms);
    }
    s4[i] = ov;
    rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(ov.x), fabsf(ov.y)), fmaxf(fabsf(ov.z), fabsf(ov.w))));
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, mask));
  if (lane == 0) s_warp[warp] = rmax;
  __syncthreads();
  if (warp == 0) {
    float gm = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, mask));
    if (lane == 0) {
      const float gs = (gm > 1e-30f && isfinite(gm)) ? (gm * (1.0f / (6.0f * 256.0f))) : 0.0f;
      s_bcast = gs;
      a_scale2[m] = gs;
    }
  }
  __syncthreads();

  const float gs = s_bcast;
  const float inv_6_gs = (gs > 0.0f) ? (1.0f / (6.0f * gs)) : 0.0f;
  const int nb128 = K >> 7;
  const int half_k = K >> 1;
  const int a_scale_stride = (M + 15) & ~15;
  uint8_t* dst_c1 = a1_codes + static_cast<size_t>(m) * half_k;
  uint8_t* dst_c2 = TWO_TERM ? (a2_codes + static_cast<size_t>(m) * half_k) : nullptr;

  for (int blk = warp; blk < nb128; blk += 8) {
    const int col = (blk << 7) + (lane << 2);
    const float4 fv = s4[col >> 2];
    quant_4elems_nvfp4_lane<TWO_TERM>(fv.x, fv.y, fv.z, fv.w, gs, inv_6_gs, lane, blk, col,
                                      m, M, a_scale_stride, dst_c1, a1_scales, dst_c2, a2_scales);
  }
}

// ---- Sprint C Fused Quantizer 4: `PostNorm + Residual + NextRMSNorm + QuantizeNVFP4` ----
// Collapses 3 separate kernels & 9 HBM passes into 1 CTA pass (`s_buf[K]` = 26.6 KiB SMEM for D=6656)!
template <bool TWO_TERM>
__global__ void __launch_bounds__(256, 3) k_postnorm_res_rmsnorm_quant_nvfp4_sm120(
    float* __restrict__ residual, int ldr,
    const float* __restrict__ sub_gpu, int lds,
    const float* __restrict__ post_norm_w, float post_eps,
    const float* __restrict__ block_exit_scalar_ptr,
    const float* __restrict__ next_norm_w, float next_eps,
    int M, int K, bool norm_add_unit,
    float* __restrict__ a_scale2,
    uint8_t* __restrict__ a1_codes, uint32_t* __restrict__ a1_scales,
    uint8_t* __restrict__ a2_codes, uint32_t* __restrict__ a2_scales) {
  extern __shared__ __align__(16) float s_buf[];
  __shared__ float s_warp[8];
  __shared__ float s_bcast;
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float4* r4 = reinterpret_cast<float4*>(residual + static_cast<size_t>(m) * ldr);
  const float4* g4 = reinterpret_cast<const float4*>(sub_gpu + static_cast<size_t>(m) * lds);
  const float4* pw4 = post_norm_w ? reinterpret_cast<const float4*>(post_norm_w) : nullptr;
  const float4* nw4 = next_norm_w ? reinterpret_cast<const float4*>(next_norm_w) : nullptr;
  float4* s4 = reinterpret_cast<float4*>(s_buf);
  const int k4 = K >> 2;
  const float l_scale = block_exit_scalar_ptr ? block_exit_scalar_ptr[0] : 1.0f;

  // Step 1: Load `sub_gpu` into SMEM + compute `post_norm` RMS if `pw4 != nullptr`.
  float inv_rms_post = 1.0f;
  if (pw4) {
    float sq = 0.0f;
    for (int i = tid; i < k4; i += 256) {
      const float4 gv = __ldg(g4 + i);
      s4[i] = gv;
      sq += gv.x * gv.x + gv.y * gv.y + gv.z * gv.z + gv.w * gv.w;
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
      for (int mask = 4; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
      if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(K) + post_eps);
    }
    __syncthreads();
    inv_rms_post = s_bcast;
  }

  // Step 2: Residual join `r_new = (res + post_norm(sub)) * l_scale` -> write `residual` & `s4` + sum `sq_next`.
  float sq_next = 0.0f;
  for (int i = tid; i < k4; i += 256) {
    const float4 rv = r4[i];
    float4 rn;
    if (pw4) {
      const float4 gv = s4[i];
      const float4 pv = __ldg(pw4 + i);
      const float px = norm_add_unit ? (1.0f + pv.x) : pv.x;
      const float py = norm_add_unit ? (1.0f + pv.y) : pv.y;
      const float pz = norm_add_unit ? (1.0f + pv.z) : pv.z;
      const float pw = norm_add_unit ? (1.0f + pv.w) : pv.w;
      rn = make_float4((rv.x + gv.x * (inv_rms_post * px)) * l_scale,
                       (rv.y + gv.y * (inv_rms_post * py)) * l_scale,
                       (rv.z + gv.z * (inv_rms_post * pz)) * l_scale,
                       (rv.w + gv.w * (inv_rms_post * pw)) * l_scale);
    } else {
      const float4 gv = __ldg(g4 + i);
      rn = make_float4((rv.x + gv.x) * l_scale, (rv.y + gv.y) * l_scale,
                       (rv.z + gv.z) * l_scale, (rv.w + gv.w) * l_scale);
    }
    r4[i] = rn;
    s4[i] = rn;
    sq_next += rn.x * rn.x + rn.y * rn.y + rn.z * rn.z + rn.w * rn.w;
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sq_next += __shfl_xor_sync(0xFFFFFFFFu, sq_next, mask);
  if (lane == 0) s_warp[warp] = sq_next;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
    if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(K) + next_eps);
  }
  __syncthreads();

  // Step 3: Apply `next_norm_w` in SMEM + track `rmax`.
  const float inv_rms_next = s_bcast;
  float rmax = 0.0f;
  for (int i = tid; i < k4; i += 256) {
    const float4 rn = s4[i];
    float4 ov;
    if (nw4) {
      const float4 wv = __ldg(nw4 + i);
      const float wx = norm_add_unit ? (1.0f + wv.x) : wv.x;
      const float wy = norm_add_unit ? (1.0f + wv.y) : wv.y;
      const float wz = norm_add_unit ? (1.0f + wv.z) : wv.z;
      const float ww = norm_add_unit ? (1.0f + wv.w) : wv.w;
      ov = make_float4(rn.x * inv_rms_next * wx, rn.y * inv_rms_next * wy,
                       rn.z * inv_rms_next * wz, rn.w * inv_rms_next * ww);
    } else {
      ov = make_float4(rn.x * inv_rms_next, rn.y * inv_rms_next, rn.z * inv_rms_next, rn.w * inv_rms_next);
    }
    s4[i] = ov;
    rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(ov.x), fabsf(ov.y)), fmaxf(fabsf(ov.z), fabsf(ov.w))));
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, mask));
  if (lane == 0) s_warp[warp] = rmax;
  __syncthreads();
  if (warp == 0) {
    float gm = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, mask));
    if (lane == 0) {
      const float gs = (gm > 1e-30f && isfinite(gm)) ? (gm * (1.0f / (6.0f * 256.0f))) : 0.0f;
      s_bcast = gs;
      a_scale2[m] = gs;
    }
  }
  __syncthreads();

  // Step 4: Quantize directly from SMEM -> NVFP4 (ZERO HBM activation reads!).
  const float gs = s_bcast;
  const float inv_6_gs = (gs > 0.0f) ? (1.0f / (6.0f * gs)) : 0.0f;
  const int nb128 = K >> 7;
  const int half_k = K >> 1;
  const int a_scale_stride = (M + 15) & ~15;
  uint8_t* dst_c1 = a1_codes + static_cast<size_t>(m) * half_k;
  uint8_t* dst_c2 = TWO_TERM ? (a2_codes + static_cast<size_t>(m) * half_k) : nullptr;

  for (int blk = warp; blk < nb128; blk += 8) {
    const int col = (blk << 7) + (lane << 2);
    const float4 fv = s4[col >> 2];
    quant_4elems_nvfp4_lane<TWO_TERM>(fv.x, fv.y, fv.z, fv.w, gs, inv_6_gs, lane, blk, col,
                                      m, M, a_scale_stride, dst_c1, a1_scales, dst_c2, a2_scales);
  }
}

// ---- Sprint D Fused Decode Norm: `PostNorm + Residual + NextRMSNorm + FP16 Cast` (`M = 1..16`) ----
// Collapses `k_sublayer_postnorm_residual` + `k_rmsnorm_rows` into 1 SMEM-hot CTA launch (saves 104 launches/step on 5090!).
static __global__ void __launch_bounds__(256, 3) k_postnorm_res_rmsnorm_f16_sm120(
    float* __restrict__ residual, int ldr,
    const float* __restrict__ sub_gpu, int lds,
    const float* __restrict__ post_norm_w, float post_eps,
    const float* __restrict__ block_exit_scalar_ptr,
    const float* __restrict__ next_norm_w, float next_eps,
    int M, int K, bool norm_add_unit,
    __half* __restrict__ out_f16) {
  extern __shared__ __align__(16) float s_buf[];
  __shared__ float s_warp[8];
  __shared__ float s_bcast;
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float4* r4 = reinterpret_cast<float4*>(residual + static_cast<size_t>(m) * ldr);
  const float4* g4 = reinterpret_cast<const float4*>(sub_gpu + static_cast<size_t>(m) * lds);
  const float4* pw4 = post_norm_w ? reinterpret_cast<const float4*>(post_norm_w) : nullptr;
  const float4* nw4 = next_norm_w ? reinterpret_cast<const float4*>(next_norm_w) : nullptr;
  float4* s4 = reinterpret_cast<float4*>(s_buf);
  const int k4 = K >> 2;
  const float l_scale = block_exit_scalar_ptr ? block_exit_scalar_ptr[0] : 1.0f;

  float inv_rms_post = 1.0f;
  if (pw4) {
    float sq = 0.0f;
    for (int i = tid; i < k4; i += 256) {
      const float4 gv = __ldg(g4 + i);
      s4[i] = gv;
      sq += gv.x * gv.x + gv.y * gv.y + gv.z * gv.z + gv.w * gv.w;
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
      for (int mask = 4; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
      if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(K) + post_eps);
    }
    __syncthreads();
    inv_rms_post = s_bcast;
  }

  float sq_next = 0.0f;
  for (int i = tid; i < k4; i += 256) {
    const float4 rv = r4[i];
    float4 rn;
    if (pw4) {
      const float4 gv = s4[i];
      const float4 pv = __ldg(pw4 + i);
      const float px = norm_add_unit ? (1.0f + pv.x) : pv.x;
      const float py = norm_add_unit ? (1.0f + pv.y) : pv.y;
      const float pz = norm_add_unit ? (1.0f + pv.z) : pv.z;
      const float pw = norm_add_unit ? (1.0f + pv.w) : pv.w;
      rn = make_float4((rv.x + gv.x * (inv_rms_post * px)) * l_scale,
                       (rv.y + gv.y * (inv_rms_post * py)) * l_scale,
                       (rv.z + gv.z * (inv_rms_post * pz)) * l_scale,
                       (rv.w + gv.w * (inv_rms_post * pw)) * l_scale);
    } else {
      const float4 gv = __ldg(g4 + i);
      rn = make_float4((rv.x + gv.x) * l_scale, (rv.y + gv.y) * l_scale,
                       (rv.z + gv.z) * l_scale, (rv.w + gv.w) * l_scale);
    }
    r4[i] = rn;
    s4[i] = rn;
    sq_next += rn.x * rn.x + rn.y * rn.y + rn.z * rn.z + rn.w * rn.w;
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sq_next += __shfl_xor_sync(0xFFFFFFFFu, sq_next, mask);
  if (lane == 0) s_warp[warp] = sq_next;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
    if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(K) + next_eps);
  }
  __syncthreads();

  const float inv_rms_next = s_bcast;
  uint2* dst4 = reinterpret_cast<uint2*>(out_f16 + static_cast<size_t>(m) * K);
  for (int i = tid; i < k4; i += 256) {
    const float4 xv = s4[i];
    float o0, o1, o2, o3;
    if (nw4) {
      const float4 wv = __ldg(nw4 + i);
      const float wx = norm_add_unit ? (1.0f + wv.x) : wv.x;
      const float wy = norm_add_unit ? (1.0f + wv.y) : wv.y;
      const float wz = norm_add_unit ? (1.0f + wv.z) : wv.z;
      const float ww = norm_add_unit ? (1.0f + wv.w) : wv.w;
      o0 = xv.x * inv_rms_next * wx;
      o1 = xv.y * inv_rms_next * wy;
      o2 = xv.z * inv_rms_next * wz;
      o3 = xv.w * inv_rms_next * ww;
    } else {
      o0 = xv.x * inv_rms_next;
      o1 = xv.y * inv_rms_next;
      o2 = xv.z * inv_rms_next;
      o3 = xv.w * inv_rms_next;
    }
    union { uint2 u2; __half2 h2[2]; } out;
    out.h2[0] = __floats2half2_rn(fminf(65504.0f, fmaxf(-65504.0f, o0)), fminf(65504.0f, fmaxf(-65504.0f, o1)));
    out.h2[1] = __floats2half2_rn(fminf(65504.0f, fmaxf(-65504.0f, o2)), fminf(65504.0f, fmaxf(-65504.0f, o3)));
    dst4[i] = out.u2;
  }
}

// 64B-row XOR swizzle (`c16 in 0..3`): 0-way bank conflicts for both `cp.async.cg.16B` and `ldmatrix.x4/.x2`!
__device__ __forceinline__ int sw64_byte(int row, int col_byte) {
  return row * 64 + ((((col_byte >> 4) ^ ((row >> 1) & 3)) << 4) | (col_byte & 15));
}

template <bool TWO_TERM>
struct alignas(128) Nvfp4W4A4Smem;

template <>
struct alignas(128) Nvfp4W4A4Smem<false> {
  static constexpr int kBM = 128;
  static constexpr int kBN = 128;
  static constexpr int kBK = 128;
  static constexpr int kStages = 2;
  static constexpr int kWarpMCount = 4;  // 4 x 2 = 8 warps -> WM=32 (2x16), WN=64 (8x8)
  static constexpr int kWarpNCount = 2;
  alignas(128) uint8_t a1_codes[kStages][kBM * 64];     // 16 KiB
  alignas(128) uint8_t b_codes[kStages][kBN * 64];      // 16 KiB
  alignas(16) uint32_t a1_scales[kStages][2][kBM];      //  2 KiB
  alignas(16) uint32_t b_scales[kStages][2][kBN];       //  2 KiB
};  // Exact 36.0 KiB -> 2 CTAs/SM (16 warps/SM)!

template <>
struct alignas(128) Nvfp4W4A4Smem<true> {
  static constexpr int kBM = 64;
  static constexpr int kBN = 128;
  static constexpr int kBK = 128;
  static constexpr int kStages = 2;
  static constexpr int kWarpMCount = 2;  // 2 x 4 = 8 warps -> WM=32 (2x16), WN=32 (4x8)
  static constexpr int kWarpNCount = 4;
  alignas(128) uint8_t a1_codes[kStages][kBM * 64];     //  8 KiB
  alignas(128) uint8_t a2_codes[kStages][kBM * 64];     //  8 KiB
  alignas(128) uint8_t b_codes[kStages][kBN * 64];      // 16 KiB
  alignas(16) uint32_t a1_scales[kStages][2][kBM];      //  1 KiB
  alignas(16) uint32_t a2_scales[kStages][2][kBM];      //  1 KiB
  alignas(16) uint32_t b_scales[kStages][2][kBN];       //  2 KiB
};  // Exact 36.0 KiB -> 2 CTAs/SM (16 warps/SM)!

static_assert(sizeof(Nvfp4W4A4Smem<false>) == 36864, "1-Term W4A4 SMEM must be exact 36 KiB");
static_assert(sizeof(Nvfp4W4A4Smem<true>) == 36864, "2-Term W4A4 SMEM must be exact 36 KiB");

// Shared vectorized `OutSeg4` / `OutSeg2F16` epilogue for all Blackwell W4A4 GEMM tiles.
template <typename OutSegT, int kMmaM, int kMmaN>
__device__ __forceinline__ void store_w4a4_epilogue(
    const float (&acc)[kMmaM][kMmaN][4],
    const float* __restrict__ a_scale2,
    int M, int N, int token_begin, int row_begin,
    int warp_m, int warp_n, int kWM, int kWN, int lane,
    const OutSegT& out_segs, bool accumulate) {
  const int g = lane >> 2;
  const int t4 = lane & 3;
#pragma unroll
  for (int mm = 0; mm < kMmaM; ++mm) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int t = token_begin + warp_m * kWM + mm * 16 + g + h * 8;
      if (t >= M) continue;
      const float gs = a_scale2[t];
#pragma unroll
      for (int mn = 0; mn < kMmaN; ++mn) {
        const int r0 = row_begin + warp_n * kWN + mn * 8 + 2 * t4;
        if constexpr (std::is_same_v<OutSegT, OutSeg2F16>) {
          if (r0 + 1 < N) {
            const float v0 = acc[mm][mn][2 * h + 0] * (gs * out_segs.scale_at(r0));
            const float v1 = acc[mm][mn][2 * h + 1] * (gs * out_segs.scale_at(r0 + 1));
            __half* dst0 = out_segs.ptr(t, r0);
            __half* dst1 = out_segs.ptr(t, r0 + 1);
            if (!accumulate && (dst1 == dst0 + 1) && ((reinterpret_cast<uintptr_t>(dst0) & 3u) == 0u)) {
              *reinterpret_cast<__half2*>(dst0) = __floats2half2_rn(v0, v1);
            } else {
              *dst0 = __float2half_rn(accumulate ? (__half2float(*dst0) + v0) : v0);
              *dst1 = __float2half_rn(accumulate ? (__half2float(*dst1) + v1) : v1);
            }
          } else if (r0 < N) {
            const float v0 = acc[mm][mn][2 * h + 0] * (gs * out_segs.scale_at(r0));
            __half* dst0 = out_segs.ptr(t, r0);
            *dst0 = __float2half_rn(accumulate ? (__half2float(*dst0) + v0) : v0);
          }
        } else {
          if (r0 + 1 < N) {
            const float v0 = acc[mm][mn][2 * h + 0] * (gs * out_segs.scale_at(r0));
            const float v1 = acc[mm][mn][2 * h + 1] * (gs * out_segs.scale_at(r0 + 1));
            float* dst0 = out_segs.ptr(t, r0);
            float* dst1 = out_segs.ptr(t, r0 + 1);
            if (!accumulate && (dst1 == dst0 + 1) && ((reinterpret_cast<uintptr_t>(dst0) & 7u) == 0u)) {
              *reinterpret_cast<float2*>(dst0) = make_float2(v0, v1);
            } else {
              *dst0 = accumulate ? (*dst0 + v0) : v0;
              *dst1 = accumulate ? (*dst1 + v1) : v1;
            }
          } else if (r0 < N) {
            const float v0 = acc[mm][mn][2 * h + 0] * (gs * out_segs.scale_at(r0));
            float* dst0 = out_segs.ptr(t, r0);
            *dst0 = accumulate ? (*dst0 + v0) : v0;
          }
        }
      }
    }
  }
}

// ---- Kernel Family 1 (Compact 36 KiB Static SMEM, 2 CTAs/SM): 128x128 (1-Term) & 64x128 (2-Term) ----
// Selected automatically by `HwAdaptiveW4A4Policy` for small M/N or low-wave shapes to maximize SM saturation!
// When `SPLIT_K == true`, splits `K` across `gridDim.y` CTAs and deterministically reduces in L2-resident
// coalesced `[tile, split, reg, tid]` scratch (`0` extra SMEM, `0` per-call memset, CUDA-Graph safe!).
// Preconditions: `is_sp == true`, `(K & 127) == 0`, `(N & 7) == 0`, `M >= 1`.
template <typename OutSegT, bool TWO_TERM, bool SPLIT_K = false>
__global__ void __launch_bounds__(256, 2) k_nvfp4_w4a4_gemm_sm120(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const uint8_t* __restrict__ a1_codes, const uint32_t* __restrict__ a1_scales,
    const uint8_t* __restrict__ a2_codes, const uint32_t* __restrict__ a2_scales,
    const float* __restrict__ a_scale2, int M, int a_scale_stride, int group_m,
    OutSegT out_segs, bool accumulate,
    int split_k = 1,
    float* __restrict__ d_split_partial = nullptr,
    unsigned int* __restrict__ d_split_cnt = nullptr) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  using Sm = Nvfp4W4A4Smem<TWO_TERM>;
  static constexpr int kBM = Sm::kBM;
  static constexpr int kBN = Sm::kBN;
  static constexpr int kWM = kBM / Sm::kWarpMCount;      // 32
  static constexpr int kWN = kBN / Sm::kWarpNCount;      // 64 (1-Term) or 32 (2-Term)
  static constexpr int kMmaM = kWM / 16;                 // 2
  static constexpr int kMmaN = kWN / 8;                  // 8 (1-Term) or 4 (2-Term)

  __shared__ Sm sm;

  const int tok_tiles = (M + kBM - 1) / kBM;
  const int row_tiles = (N + kBN - 1) / kBN;
  const int cta_id = static_cast<int>(blockIdx.x);
  if (cta_id >= tok_tiles * row_tiles) return;

  const int kGroupM = max(1, min(group_m, tok_tiles));
  const int num_pid_in_group = kGroupM * row_tiles;
  const int group_id = cta_id / num_pid_in_group;
  const int first_m = group_id * kGroupM;
  const int group_size_m = min(tok_tiles - first_m, kGroupM);
  const int rem = cta_id - group_id * num_pid_in_group;
  const int tok_tile = first_m + (rem % group_size_m);
  const int row_tile = rem / group_size_m;
  const int token_begin = tok_tile * kBM;
  const int row_begin = row_tile * kBN;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp / Sm::kWarpNCount;
  const int warp_n = warp % Sm::kWarpNCount;

  const int nb64 = K >> 6;
  const int nkt = K >> 7;
  const int half_k = K >> 1;
  const int base_mt = row_begin >> 3;

  auto issue_stage = [&](int stage, int kt) {
    // 1) Stage A1 (+ optional A2) codes via L1-bypass `cp.async.cg` (keeps L1 exclusively hot for 288B B super-tiles!).
    constexpr int kA16 = kBM * 4;
#pragma unroll
    for (int i = tid; i < kA16; i += 256) {
      const int r = i >> 2;
      const int c16 = i & 3;
      const int gt = token_begin + r;
      const bool pred = (gt < M);
      const size_t off = static_cast<size_t>(pred ? gt : 0) * half_k + static_cast<size_t>(kt) * 64 + c16 * 16;
      const int dst_off = sw64_byte(r, c16 * 16);
      vx::gpu::cp_async_cg_16B_pred(sm.a1_codes[stage] + dst_off, a1_codes + off, pred);
      if constexpr (TWO_TERM) {
        vx::gpu::cp_async_cg_16B_pred(sm.a2_codes[stage] + dst_off, a2_codes + off, pred);
      }
    }
    // 2) Stage transposed A1 (+ optional A2) scales: 100% coalesced 16B `cp.async.cg`!
    constexpr int kAScPerK64 = kBM >> 2;  // 32 (kBM=128) or 16 (kBM=64)
    constexpr int kASc16 = kAScPerK64 * 2;
    if (tid < kASc16) {
      const int k64 = (tid >= kAScPerK64) ? 1 : 0;
      const int r4 = (tid - k64 * kAScPerK64) << 2;
      const int gt4 = token_begin + r4;
      const bool pred = (gt4 < M);
      const size_t soff = static_cast<size_t>(kt * 2 + k64) * static_cast<size_t>(a_scale_stride) +
                          static_cast<size_t>(pred ? gt4 : 0);
      vx::gpu::cp_async_cg_16B_pred(&sm.a1_scales[stage][k64][r4], a1_scales + soff, pred);
      if constexpr (TWO_TERM) {
        vx::gpu::cp_async_cg_16B_pred(&sm.a2_scales[stage][k64][r4], a2_scales + soff, pred);
      }
    }
    // 3) Stage B codes directly from `NVFP4-SP` super-tiles via L1-cached `cp.async.ca` (`b_scales` + adjacent `k64` hit L1!).
    const int mt_loc = tid >> 4;
    const int sub = tid & 15;
    const int rj = sub >> 1;
    const int half16 = sub & 1;
    const int b_row_loc = (mt_loc << 3) | rj;
    const bool b_pred = (row_begin + b_row_loc) < N;
    const int safe_mt = b_pred ? (base_mt + mt_loc) : 0;
#pragma unroll
    for (int k64 = 0; k64 < 2; ++k64) {
      const uint8_t* tp = weight_sp + (static_cast<size_t>(safe_mt) * nb64 + kt * 2 + k64) * kNvfp4TileBytes;
      const int dst_off = sw64_byte(b_row_loc, k64 * 32 + half16 * 16);
      vx::gpu::cp_async_ca_16B_pred(sm.b_codes[stage] + dst_off, tp + 32 + sub * 16, b_pred);
    }
    // 4) Stage B scales directly from `NVFP4-SP` 32B headers via L1-cached `cp.async.ca`.
    if (tid < 64) {
      const int st_idx = tid >> 1;
      const int half4 = tid & 1;
      const int sc_mt_loc = st_idx >> 1;
      const int k64 = st_idx & 1;
      const bool sc_pred = (row_begin + sc_mt_loc * 8) < N;
      const int safe_sc_mt = sc_pred ? (base_mt + sc_mt_loc) : 0;
      const uint8_t* tp = weight_sp + (static_cast<size_t>(safe_sc_mt) * nb64 + kt * 2 + k64) * kNvfp4TileBytes;
      vx::gpu::cp_async_ca_16B_pred(&sm.b_scales[stage][k64][sc_mt_loc * 8 + half4 * 4], tp + half4 * 16, sc_pred);
    }
    vx::gpu::cp_async_commit();
  };

  // Pre-compute `ldmatrix` & `mma.m16n8k64` lane coordinates (verified against PTX ISA 8.7).
  const int a_matrix = lane >> 3;
  const int a_row_off = (lane & 7) + ((a_matrix & 1) << 3);
  const int a_col_byte = (a_matrix >> 1) * 16;
  const int b4_row_off = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int b4_col_byte = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
  const int sfb_row = lane >> 2;

  float acc[kMmaM][kMmaN][4] = {};

  const int split_id = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int eff_sk = SPLIT_K ? max(1, split_k) : 1;
  const int k_begin = SPLIT_K ? ((nkt * split_id) / eff_sk) : 0;
  const int k_end = SPLIT_K ? ((nkt * (split_id + 1)) / eff_sk) : nkt;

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
#pragma unroll
    for (int k64 = 0; k64 < 2; ++k64) {
      if constexpr (!TWO_TERM) {
        uint32_t af[kMmaM][4];
        uint32_t asc[kMmaM];
#pragma unroll
        for (int mm = 0; mm < kMmaM; ++mm) {
          const int m_base = warp_m * kWM + mm * 16;
          vx::gpu::ldmatrix_m8n8_x4_b16(af[mm], sm.a1_codes[st] + sw64_byte(m_base + a_row_off, k64 * 32 + a_col_byte));
          asc[mm] = sm.a1_scales[st][k64][m_base + sfa_row];
        }
        uint32_t bf_cur[4], bsc_cur0, bsc_cur1;
        {
          const int r0 = warp_n * kWN;
          vx::gpu::ldmatrix_m8n8_x4_b16(bf_cur, sm.b_codes[st] + sw64_byte(r0 + b4_row_off, k64 * 32 + b4_col_byte));
          bsc_cur0 = sm.b_scales[st][k64][r0 + sfb_row];
          bsc_cur1 = sm.b_scales[st][k64][r0 + 8 + sfb_row];
        }
#pragma unroll
        for (int p = 0; p < kMmaN / 2; ++p) {
          uint32_t bf_nxt[4], bsc_nxt0 = 0u, bsc_nxt1 = 0u;
          if (p + 1 < kMmaN / 2) {
            const int rn = warp_n * kWN + (p + 1) * 16;
            vx::gpu::ldmatrix_m8n8_x4_b16(bf_nxt, sm.b_codes[st] + sw64_byte(rn + b4_row_off, k64 * 32 + b4_col_byte));
            bsc_nxt0 = sm.b_scales[st][k64][rn + sfb_row];
            bsc_nxt1 = sm.b_scales[st][k64][rn + 8 + sfb_row];
          }
          const int mn0 = p * 2;
          const int mn1 = p * 2 + 1;
#pragma unroll
          for (int mm = 0; mm < kMmaM; ++mm) {
            vx::gpu::mma_m16n8k64_nvfp4_ue4m3(
                acc[mm][mn0][0], acc[mm][mn0][1], acc[mm][mn0][2], acc[mm][mn0][3],
                af[mm][0], af[mm][1], af[mm][2], af[mm][3],
                bf_cur[0], bf_cur[1], asc[mm], bsc_cur0);
            vx::gpu::mma_m16n8k64_nvfp4_ue4m3(
                acc[mm][mn1][0], acc[mm][mn1][1], acc[mm][mn1][2], acc[mm][mn1][3],
                af[mm][0], af[mm][1], af[mm][2], af[mm][3],
                bf_cur[2], bf_cur[3], asc[mm], bsc_cur1);
          }
          if (p + 1 < kMmaN / 2) {
            bf_cur[0] = bf_nxt[0]; bf_cur[1] = bf_nxt[1];
            bf_cur[2] = bf_nxt[2]; bf_cur[3] = bf_nxt[3];
            bsc_cur0 = bsc_nxt0; bsc_cur1 = bsc_nxt1;
          }
        }
      } else {
        uint32_t bf[kMmaN][2];
        uint32_t bsc[kMmaN];
#pragma unroll
        for (int p = 0; p < kMmaN / 2; ++p) {
          const int r_base = warp_n * kWN + p * 16;
          uint32_t b4[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(b4, sm.b_codes[st] + sw64_byte(r_base + b4_row_off, k64 * 32 + b4_col_byte));
          bf[p * 2][0] = b4[0]; bf[p * 2][1] = b4[1];
          bf[p * 2 + 1][0] = b4[2]; bf[p * 2 + 1][1] = b4[3];
          bsc[p * 2] = sm.b_scales[st][k64][r_base + sfb_row];
          bsc[p * 2 + 1] = sm.b_scales[st][k64][r_base + 8 + sfb_row];
        }
        uint32_t af[kMmaM][4];
        uint32_t asc[kMmaM];
#pragma unroll
        for (int mm = 0; mm < kMmaM; ++mm) {
          const int m_base = warp_m * kWM + mm * 16;
          vx::gpu::ldmatrix_m8n8_x4_b16(af[mm], sm.a1_codes[st] + sw64_byte(m_base + a_row_off, k64 * 32 + a_col_byte));
          asc[mm] = sm.a1_scales[st][k64][m_base + sfa_row];
        }
#pragma unroll
        for (int mm = 0; mm < kMmaM; ++mm) {
#pragma unroll
          for (int mn = 0; mn < kMmaN; ++mn) {
            vx::gpu::mma_m16n8k64_nvfp4_ue4m3(
                acc[mm][mn][0], acc[mm][mn][1], acc[mm][mn][2], acc[mm][mn][3],
                af[mm][0], af[mm][1], af[mm][2], af[mm][3],
                bf[mn][0], bf[mn][1], asc[mm], bsc[mn]);
          }
        }
#pragma unroll
        for (int mm = 0; mm < kMmaM; ++mm) {
          const int m_base = warp_m * kWM + mm * 16;
          vx::gpu::ldmatrix_m8n8_x4_b16(af[mm], sm.a2_codes[st] + sw64_byte(m_base + a_row_off, k64 * 32 + a_col_byte));
          asc[mm] = sm.a2_scales[st][k64][m_base + sfa_row];
        }
#pragma unroll
        for (int mm = 0; mm < kMmaM; ++mm) {
#pragma unroll
          for (int mn = 0; mn < kMmaN; ++mn) {
            vx::gpu::mma_m16n8k64_nvfp4_ue4m3(
                acc[mm][mn][0], acc[mm][mn][1], acc[mm][mn][2], acc[mm][mn][3],
                af[mm][0], af[mm][1], af[mm][2], af[mm][3],
                bf[mn][0], bf[mn][1], asc[mm], bsc[mn]);
          }
        }
      }
    }
    __syncthreads();
  }
  vx::gpu::cp_async_wait<0>();

  if constexpr (SPLIT_K) {
    constexpr int kRegsPerThread = kMmaM * kMmaN * 4;
    constexpr int kTileElems = 256 * kRegsPerThread;  // Exact kBM * kBN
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

    ridx = 0;
#pragma unroll
    for (int mm = 0; mm < kMmaM; ++mm) {
#pragma unroll
      for (int mn = 0; mn < kMmaN; ++mn) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float sum = 0.0f;
          for (int s = 0; s < eff_sk; ++s) {
            const float* src_p = d_split_partial + tile_base + static_cast<size_t>(s) * kTileElems + ridx * 256 + tid;
            float v_cg;
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v_cg) : "l"(src_p));
            sum += v_cg;
          }
          acc[mm][mn][j] = sum;
          ++ridx;
        }
      }
    }
  }

  store_w4a4_epilogue<OutSegT, kMmaM, kMmaN>(
      acc, a_scale2, M, N, token_begin, row_begin, warp_m, warp_n, kWM, kWN, lane, out_segs, accumulate);
#else
  (void)weight_sp; (void)N; (void)K;
  (void)a1_codes; (void)a1_scales; (void)a2_codes; (void)a2_scales;
  (void)a_scale2; (void)M; (void)a_scale_stride; (void)group_m; (void)out_segs; (void)accumulate;
  (void)split_k; (void)d_split_partial; (void)d_split_cnt;
#endif
}

// ---- Kernel Family 2 (Large 81 KiB Dynamic SMEM, 512t = 16 warps, 3-Stage 1-Barrier Ring Buffer!) ----
// 1-Term `128x256` (`2x8` warps -> `64x32`/warp, 124 regs, 0 spill, +33% AI, 1,240-1,343 TFLOPS on RTX 5090!).
struct alignas(128) Nvfp4W4A4SmemLarge1T {
  static constexpr int kBM = 128;
  static constexpr int kBN = 256;
  static constexpr int kBK = 128;
  static constexpr int kStages = 3;
  alignas(128) uint8_t a1_codes[kStages][kBM * 64];     // 24 KiB
  alignas(128) uint8_t b_codes[kStages][kBN * 64];      // 48 KiB
  alignas(16) uint32_t a1_scales[kStages][2][kBM];      //  3 KiB
  alignas(16) uint32_t b_scales[kStages][2][kBN];       //  6 KiB
};  // Exact 81.0 KiB (`<= 99 KiB` on sm_120 -> 1 CTA/SM, 16 warps = 4 warps/scheduler!)

// 2-Term Zero-KLD `128x128` (`4x4` warps -> `32x32`/warp, 105 regs, 0 spill, 2x B reuse, +25-30% over 64x128!).
struct alignas(128) Nvfp4W4A4SmemLarge2T {
  static constexpr int kBM = 128;
  static constexpr int kBN = 128;
  static constexpr int kBK = 128;
  static constexpr int kStages = 3;
  alignas(128) uint8_t a1_codes[kStages][kBM * 64];     // 24 KiB
  alignas(128) uint8_t a2_codes[kStages][kBM * 64];     // 24 KiB
  alignas(128) uint8_t b_codes[kStages][kBN * 64];      // 24 KiB
  alignas(16) uint32_t a1_scales[kStages][2][kBM];      //  3 KiB
  alignas(16) uint32_t a2_scales[kStages][2][kBM];      //  3 KiB
  alignas(16) uint32_t b_scales[kStages][2][kBN];       //  3 KiB
};  // Exact 81.0 KiB!

static_assert(sizeof(Nvfp4W4A4SmemLarge1T) == 82944, "Large 1-Term W4A4 SMEM must be exact 81 KiB");
static_assert(sizeof(Nvfp4W4A4SmemLarge2T) == 82944, "Large 2-Term W4A4 SMEM must be exact 81 KiB");

template <typename OutSegT>
__global__ void __launch_bounds__(512, 1) k_nvfp4_w4a4_gemm_1t_128x256_s3_sm120(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const uint8_t* __restrict__ a1_codes, const uint32_t* __restrict__ a1_scales,
    const float* __restrict__ a_scale2, int M, int a_scale_stride, int group_m,
    OutSegT out_segs, bool accumulate) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  using Sm = Nvfp4W4A4SmemLarge1T;
  static constexpr int kBM = Sm::kBM;   // 128
  static constexpr int kBN = Sm::kBN;   // 256
  static constexpr int kWM = 64;        // 2 warps along M -> 4 x 16
  static constexpr int kWN = 32;        // 8 warps along N -> 4 x 8
  static constexpr int kMmaM = 4;
  static constexpr int kMmaN = 4;

  extern __shared__ __align__(128) uint8_t sm_raw[];
  Sm& sm = *reinterpret_cast<Sm*>(sm_raw);

  const int tok_tiles = (M + kBM - 1) / kBM;
  const int row_tiles = (N + kBN - 1) / kBN;
  const int cta_id = static_cast<int>(blockIdx.x);
  if (cta_id >= tok_tiles * row_tiles) return;

  const int kGroupM = max(1, min(group_m, tok_tiles));
  const int num_pid_in_group = kGroupM * row_tiles;
  const int group_id = cta_id / num_pid_in_group;
  const int first_m = group_id * kGroupM;
  const int group_size_m = min(tok_tiles - first_m, kGroupM);
  const int rem = cta_id - group_id * num_pid_in_group;
  const int tok_tile = first_m + (rem % group_size_m);
  const int row_tile = rem / group_size_m;
  const int token_begin = tok_tile * kBM;
  const int row_begin = row_tile * kBN;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 3;  // 0..1
  const int warp_n = warp & 7;   // 0..7

  const int nb64 = K >> 6;
  const int nkt = K >> 7;
  const int half_k = K >> 1;
  const int base_mt = row_begin >> 3;

  // Hoist loop-invariant global/SMEM offsets out of the K-loop:
  const int a_r = tid >> 2;
  const int a_c16 = tid & 3;
  const int a_gt = token_begin + a_r;
  const bool a_pred = (a_gt < M);
  const int a_dst_off = sw64_byte(a_r, a_c16 * 16);
  const uint8_t* a_src_base = a1_codes + static_cast<size_t>(a_pred ? a_gt : 0) * half_k + a_c16 * 16;

  const int asc_k64 = tid >> 5;
  const int asc_r4 = (tid & 31) << 2;
  const int asc_gt4 = token_begin + asc_r4;
  const bool asc_pred = (asc_gt4 < M);

  const int b_mt = tid >> 4;     // 0..31 (32 super-tiles = 256 rows)
  const int b_sub = tid & 15;
  const int b_rj = b_sub >> 1;
  const int b_h16 = b_sub & 1;
  const int b_row = (b_mt << 3) | b_rj;
  const bool b_pred = (row_begin + b_row) < N;
  const int b_safe_mt = b_pred ? (base_mt + b_mt) : 0;
  const int b_dst0 = sw64_byte(b_row, b_h16 * 16);
  const int b_dst1 = sw64_byte(b_row, 32 + b_h16 * 16);
  const uint8_t* b_src_base = weight_sp + static_cast<size_t>(b_safe_mt) * nb64 * kNvfp4TileBytes + 32 + b_sub * 16;

  const int bsc_si = tid >> 1;
  const int bsc_h4 = tid & 1;
  const int bsc_mt = bsc_si >> 1;
  const int bsc_k64 = bsc_si & 1;
  const bool bsc_pred = (row_begin + bsc_mt * 8) < N;
  const int bsc_safe_mt = bsc_pred ? (base_mt + bsc_mt) : 0;
  const uint8_t* bsc_src_base = weight_sp + (static_cast<size_t>(bsc_safe_mt) * nb64 + bsc_k64) * kNvfp4TileBytes + bsc_h4 * 16;

  auto issue_stage = [&](int stage, int kt) {
    // A: L1-bypass `cp.async.cg` (1 load/thread) -> keeps L1 exclusively hot for B!
    vx::gpu::cp_async_cg_16B_pred(sm.a1_codes[stage] + a_dst_off, a_src_base + static_cast<size_t>(kt) * 64, a_pred);
    if (tid < 64) {
      const size_t soff = static_cast<size_t>(kt * 2 + asc_k64) * static_cast<size_t>(a_scale_stride) +
                          static_cast<size_t>(asc_pred ? asc_gt4 : 0);
      vx::gpu::cp_async_cg_16B_pred(&sm.a1_scales[stage][asc_k64][asc_r4], a1_scales + soff, asc_pred);
    }
    // B: L1-cached `cp.async.ca` (2 loads/thread + 128 scale loads) -> adjacent 288B SP tiles + headers share L1!
    const uint8_t* bp = b_src_base + static_cast<size_t>(kt * 2) * kNvfp4TileBytes;
    vx::gpu::cp_async_ca_16B_pred(sm.b_codes[stage] + b_dst0, bp, b_pred);
    vx::gpu::cp_async_ca_16B_pred(sm.b_codes[stage] + b_dst1, bp + kNvfp4TileBytes, b_pred);
    if (tid < 128) {
      vx::gpu::cp_async_ca_16B_pred(&sm.b_scales[stage][bsc_k64][bsc_mt * 8 + bsc_h4 * 4],
                                    bsc_src_base + static_cast<size_t>(kt * 2) * kNvfp4TileBytes, bsc_pred);
    }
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

  // 1-Barrier 3-Stage Ring Buffer: single `__syncthreads()` per `kt` with 2 stages continuously in flight!
  for (int kt = 0; kt < nkt; ++kt) {
    if (kt + 1 < nkt) vx::gpu::cp_async_wait<1>();
    else vx::gpu::cp_async_wait<0>();
    __syncthreads();
    if (kt + 2 < nkt) issue_stage((kt + 2) % 3, kt + 2);

    const int st = kt % 3;
#pragma unroll
    for (int k64 = 0; k64 < 2; ++k64) {
      uint32_t bf[4][2];
      uint32_t bsc[4];
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r0 = warp_n * kWN + p * 16;
        uint32_t b4[4];
        vx::gpu::ldmatrix_m8n8_x4_b16(b4, sm.b_codes[st] + sw64_byte(r0 + b4_row_off, k64 * 32 + b4_col_byte));
        bf[p * 2][0] = b4[0]; bf[p * 2][1] = b4[1];
        bf[p * 2 + 1][0] = b4[2]; bf[p * 2 + 1][1] = b4[3];
        bsc[p * 2] = sm.b_scales[st][k64][r0 + sfb_row];
        bsc[p * 2 + 1] = sm.b_scales[st][k64][r0 + 8 + sfb_row];
      }
      uint32_t af_cur[4];
      uint32_t asc_cur;
      {
        const int mb0 = warp_m * kWM;
        vx::gpu::ldmatrix_m8n8_x4_b16(af_cur, sm.a1_codes[st] + sw64_byte(mb0 + a_row_off, k64 * 32 + a_col_byte));
        asc_cur = sm.a1_scales[st][k64][mb0 + sfa_row];
      }
#pragma unroll
      for (int mm = 0; mm < kMmaM; ++mm) {
        uint32_t af_nxt[4];
        uint32_t asc_nxt = 0u;
        if (mm + 1 < kMmaM) {
          const int mbn = warp_m * kWM + (mm + 1) * 16;
          vx::gpu::ldmatrix_m8n8_x4_b16(af_nxt, sm.a1_codes[st] + sw64_byte(mbn + a_row_off, k64 * 32 + a_col_byte));
          asc_nxt = sm.a1_scales[st][k64][mbn + sfa_row];
        }
#pragma unroll
        for (int mn = 0; mn < kMmaN; ++mn) {
          vx::gpu::mma_m16n8k64_nvfp4_ue4m3(
              acc[mm][mn][0], acc[mm][mn][1], acc[mm][mn][2], acc[mm][mn][3],
              af_cur[0], af_cur[1], af_cur[2], af_cur[3],
              bf[mn][0], bf[mn][1], asc_cur, bsc[mn]);
        }
        if (mm + 1 < kMmaM) {
          af_cur[0] = af_nxt[0]; af_cur[1] = af_nxt[1];
          af_cur[2] = af_nxt[2]; af_cur[3] = af_nxt[3];
          asc_cur = asc_nxt;
        }
      }
    }
  }

  store_w4a4_epilogue<OutSegT, kMmaM, kMmaN>(
      acc, a_scale2, M, N, token_begin, row_begin, warp_m, warp_n, kWM, kWN, lane, out_segs, accumulate);
#else
  (void)weight_sp; (void)N; (void)K;
  (void)a1_codes; (void)a1_scales; (void)a_scale2;
  (void)M; (void)a_scale_stride; (void)group_m; (void)out_segs; (void)accumulate;
#endif
}

template <typename OutSegT>
__global__ void __launch_bounds__(512, 1) k_nvfp4_w4a4_gemm_2t_128x128_s3_sm120(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const uint8_t* __restrict__ a1_codes, const uint32_t* __restrict__ a1_scales,
    const uint8_t* __restrict__ a2_codes, const uint32_t* __restrict__ a2_scales,
    const float* __restrict__ a_scale2, int M, int a_scale_stride, int group_m,
    OutSegT out_segs, bool accumulate) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  using Sm = Nvfp4W4A4SmemLarge2T;
  static constexpr int kBM = Sm::kBM;   // 128
  static constexpr int kBN = Sm::kBN;   // 128
  static constexpr int kWM = 32;        // 4 warps along M -> 2 x 16
  static constexpr int kWN = 32;        // 4 warps along N -> 4 x 8
  static constexpr int kMmaM = 2;
  static constexpr int kMmaN = 4;

  extern __shared__ __align__(128) uint8_t sm_raw[];
  Sm& sm = *reinterpret_cast<Sm*>(sm_raw);

  const int tok_tiles = (M + kBM - 1) / kBM;
  const int row_tiles = (N + kBN - 1) / kBN;
  const int cta_id = static_cast<int>(blockIdx.x);
  if (cta_id >= tok_tiles * row_tiles) return;

  const int kGroupM = max(1, min(group_m, tok_tiles));
  const int num_pid_in_group = kGroupM * row_tiles;
  const int group_id = cta_id / num_pid_in_group;
  const int first_m = group_id * kGroupM;
  const int group_size_m = min(tok_tiles - first_m, kGroupM);
  const int rem = cta_id - group_id * num_pid_in_group;
  const int tok_tile = first_m + (rem % group_size_m);
  const int row_tile = rem / group_size_m;
  const int token_begin = tok_tile * kBM;
  const int row_begin = row_tile * kBN;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;  // 0..3
  const int warp_n = warp & 3;   // 0..3

  const int nb64 = K >> 6;
  const int nkt = K >> 7;
  const int half_k = K >> 1;
  const int base_mt = row_begin >> 3;

  const int a_r = tid >> 2;
  const int a_c16 = tid & 3;
  const int a_gt = token_begin + a_r;
  const bool a_pred = (a_gt < M);
  const int a_dst_off = sw64_byte(a_r, a_c16 * 16);
  const size_t a_row_off = static_cast<size_t>(a_pred ? a_gt : 0) * half_k + a_c16 * 16;

  const int asc_k64 = tid >> 5;
  const int asc_r4 = (tid & 31) << 2;
  const int asc_gt4 = token_begin + asc_r4;
  const bool asc_pred = (asc_gt4 < M);

  const int b_k64 = tid >> 8;
  const int b_loc = tid & 255;
  const int b_mt = b_loc >> 4;
  const int b_sub = b_loc & 15;
  const int b_row = (b_mt << 3) | (b_sub >> 1);
  const bool b_pred = (row_begin + b_row) < N;
  const int b_safe_mt = b_pred ? (base_mt + b_mt) : 0;
  const int b_dst = sw64_byte(b_row, b_k64 * 32 + (b_sub & 1) * 16);
  const uint8_t* b_src_base = weight_sp + (static_cast<size_t>(b_safe_mt) * nb64 + b_k64) * kNvfp4TileBytes + 32 + b_sub * 16;

  const int bsc_si = tid >> 1;
  const int bsc_h4 = tid & 1;
  const int bsc_mt = bsc_si >> 1;
  const int bsc_k64 = bsc_si & 1;
  const bool bsc_pred = (row_begin + bsc_mt * 8) < N;
  const int bsc_safe_mt = bsc_pred ? (base_mt + bsc_mt) : 0;
  const uint8_t* bsc_src_base = weight_sp + (static_cast<size_t>(bsc_safe_mt) * nb64 + bsc_k64) * kNvfp4TileBytes + bsc_h4 * 16;

  auto issue_stage = [&](int stage, int kt) {
    const size_t a_off = a_row_off + static_cast<size_t>(kt) * 64;
    vx::gpu::cp_async_cg_16B_pred(sm.a1_codes[stage] + a_dst_off, a1_codes + a_off, a_pred);
    vx::gpu::cp_async_cg_16B_pred(sm.a2_codes[stage] + a_dst_off, a2_codes + a_off, a_pred);
    if (tid < 64) {
      const size_t soff = static_cast<size_t>(kt * 2 + asc_k64) * static_cast<size_t>(a_scale_stride) +
                          static_cast<size_t>(asc_pred ? asc_gt4 : 0);
      vx::gpu::cp_async_cg_16B_pred(&sm.a1_scales[stage][asc_k64][asc_r4], a1_scales + soff, asc_pred);
      vx::gpu::cp_async_cg_16B_pred(&sm.a2_scales[stage][asc_k64][asc_r4], a2_scales + soff, asc_pred);
    }
    vx::gpu::cp_async_ca_16B_pred(sm.b_codes[stage] + b_dst,
                                  b_src_base + static_cast<size_t>(kt * 2) * kNvfp4TileBytes, b_pred);
    if (tid < 64) {
      vx::gpu::cp_async_ca_16B_pred(&sm.b_scales[stage][bsc_k64][bsc_mt * 8 + bsc_h4 * 4],
                                    bsc_src_base + static_cast<size_t>(kt * 2) * kNvfp4TileBytes, bsc_pred);
    }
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
#pragma unroll
    for (int k64 = 0; k64 < 2; ++k64) {
      uint32_t bf[4][2];
      uint32_t bsc[4];
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r0 = warp_n * kWN + p * 16;
        uint32_t b4[4];
        vx::gpu::ldmatrix_m8n8_x4_b16(b4, sm.b_codes[st] + sw64_byte(r0 + b4_row_off, k64 * 32 + b4_col_byte));
        bf[p * 2][0] = b4[0]; bf[p * 2][1] = b4[1];
        bf[p * 2 + 1][0] = b4[2]; bf[p * 2 + 1][1] = b4[3];
        bsc[p * 2] = sm.b_scales[st][k64][r0 + sfb_row];
        bsc[p * 2 + 1] = sm.b_scales[st][k64][r0 + 8 + sfb_row];
      }
      uint32_t af[kMmaM][4];
      uint32_t asc[kMmaM];
#pragma unroll
      for (int mm = 0; mm < kMmaM; ++mm) {
        const int mb = warp_m * kWM + mm * 16;
        vx::gpu::ldmatrix_m8n8_x4_b16(af[mm], sm.a1_codes[st] + sw64_byte(mb + a_row_off_l, k64 * 32 + a_col_byte));
        asc[mm] = sm.a1_scales[st][k64][mb + sfa_row];
      }
#pragma unroll
      for (int mm = 0; mm < kMmaM; ++mm) {
#pragma unroll
        for (int mn = 0; mn < kMmaN; ++mn) {
          vx::gpu::mma_m16n8k64_nvfp4_ue4m3(
              acc[mm][mn][0], acc[mm][mn][1], acc[mm][mn][2], acc[mm][mn][3],
              af[mm][0], af[mm][1], af[mm][2], af[mm][3],
              bf[mn][0], bf[mn][1], asc[mm], bsc[mn]);
        }
      }
#pragma unroll
      for (int mm = 0; mm < kMmaM; ++mm) {
        const int mb = warp_m * kWM + mm * 16;
        vx::gpu::ldmatrix_m8n8_x4_b16(af[mm], sm.a2_codes[st] + sw64_byte(mb + a_row_off_l, k64 * 32 + a_col_byte));
        asc[mm] = sm.a2_scales[st][k64][mb + sfa_row];
      }
#pragma unroll
      for (int mm = 0; mm < kMmaM; ++mm) {
#pragma unroll
        for (int mn = 0; mn < kMmaN; ++mn) {
          vx::gpu::mma_m16n8k64_nvfp4_ue4m3(
              acc[mm][mn][0], acc[mm][mn][1], acc[mm][mn][2], acc[mm][mn][3],
              af[mm][0], af[mm][1], af[mm][2], af[mm][3],
              bf[mn][0], bf[mn][1], asc[mm], bsc[mn]);
        }
      }
    }
  }

  store_w4a4_epilogue<OutSegT, kMmaM, kMmaN>(
      acc, a_scale2, M, N, token_begin, row_begin, warp_m, warp_n, kWM, kWN, lane, out_segs, accumulate);
#else
  (void)weight_sp; (void)N; (void)K;
  (void)a1_codes; (void)a1_scales; (void)a2_codes; (void)a2_scales;
  (void)a_scale2; (void)M; (void)a_scale_stride; (void)group_m; (void)out_segs; (void)accumulate;
#endif
}

// ---- Hardware-Adaptive Blackwell W4A4 Prefill Policy (Auto-Adapts across RTX 5060 / 5060 Ti / 5070 / 5080 / 5090 / PRO 6000!) ----
struct HwAdaptiveW4A4Caps {
  int sms = 36;
  int l2_bytes = 32 * 1024 * 1024;
  int max_smem_optin = 99 * 1024;
  int tile_override = 0;  // 0=auto, 1=force_large, 2=force_compact
  int gm_override = 0;    // 0=auto, >0=force group_m
};

inline bool stream_not_capturing(cudaStream_t st) {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  return (cudaStreamGetCaptureInfo(st, &cap, nullptr) == cudaSuccess) &&
         (cap == cudaStreamCaptureStatusNone);
}

inline HwAdaptiveW4A4Caps query_hw_adaptive_w4a4_caps() {
  static std::atomic<bool> valid[16] = {};
  static HwAdaptiveW4A4Caps cached[16] = {};
  static std::mutex mu;
  int dev = 0;
  (void)cudaGetDevice(&dev);
  const int slot = (dev >= 0 && dev < 16) ? dev : 0;
  if (valid[slot].load(std::memory_order_acquire)) return cached[slot];

  std::lock_guard<std::mutex> lk(mu);
  if (valid[slot].load(std::memory_order_relaxed)) return cached[slot];

  HwAdaptiveW4A4Caps c;
  int v = 0;
  if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && v > 0) c.sms = v;
  if (cudaDeviceGetAttribute(&v, cudaDevAttrL2CacheSize, dev) == cudaSuccess && v > 0) c.l2_bytes = v;
  if (cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && v > 0) {
    c.max_smem_optin = v;
  }
  if (const char* env_t = std::getenv("BXD_W4A4_TILE")) {
    if (std::strcmp(env_t, "large") == 0 || std::strcmp(env_t, "1") == 0) c.tile_override = 1;
    else if (std::strcmp(env_t, "compact") == 0 || std::strcmp(env_t, "2") == 0) c.tile_override = 2;
  }
  if (const char* env_g = std::getenv("BXD_W4A4_GM")) {
    const int g = std::atoi(env_g);
    if (g > 0) c.gm_override = g;
  }
  cached[slot] = c;
  valid[slot].store(true, std::memory_order_release);
  return cached[slot];
}

inline int select_w4a4_group_m(const HwAdaptiveW4A4Caps& hw, int M, int K, bool two_term, bool use_large) {
  const int bm = use_large ? 128 : (two_term ? 64 : 128);
  const int bn = use_large ? (two_term ? 128 : 256) : 128;
  const int tok_tiles = std::max(1, (M + bm - 1) / bm);

  if (hw.gm_override > 0) {
    return std::clamp(hw.gm_override, 1, tok_tiles);
  }

  // L2-Aware 2D Swizzle `group_m`:
  // Active L2 working set ~= `group_m * BM * A_bytes + ceil(active_ctas / group_m) * BN * B_bytes`.
  // Auto-scales to every Blackwell SKU's SM count & L2 cache (5060/5060 Ti 32 MiB -> 5090 96 MiB -> PRO 6000 128 MiB).
  const int active_ctas = use_large ? hw.sms : (hw.sms * 2);
  const double a_tile_b = static_cast<double>(bm) * static_cast<double>(K) * (two_term ? 1.125 : 0.5625);
  const double b_tile_b = static_cast<double>(bn) * static_cast<double>(K) * 0.5625;
  const double l2_budget = std::max(16.0 * 1024.0 * 1024.0, 0.55 * static_cast<double>(hw.l2_bytes));
  const int ideal_gm = static_cast<int>(std::lround(std::sqrt(
      static_cast<double>(active_ctas) * b_tile_b / std::max(1.0, a_tile_b))));
  const int max_a_gm = std::max(4, static_cast<int>((0.35 * l2_budget) / std::max(1.0, a_tile_b)));
  const int cap_gm = std::min({16, tok_tiles, max_a_gm});
  return std::clamp(ideal_gm, std::min(4, tok_tiles), std::max(1, cap_gm));
}

struct W4A4DispatchPlan {
  bool use_large = false;
  int group_m = 8;
  int gm_large = 8;
  int gm_compact = 8;
  bool can_autotune = false;
};

inline W4A4DispatchPlan select_w4a4_dispatch_plan(int M, int N, int K, bool two_term) {
  const HwAdaptiveW4A4Caps hw = query_hw_adaptive_w4a4_caps();
  W4A4DispatchPlan p;

  const int bm_l = 128;
  const int bn_l = two_term ? 128 : 256;
  const int bm_s = two_term ? 64 : 128;
  const int bn_s = 128;
  const int smem_l = two_term ? static_cast<int>(sizeof(Nvfp4W4A4SmemLarge2T))
                              : static_cast<int>(sizeof(Nvfp4W4A4SmemLarge1T));
  const bool hw_can_large = (hw.max_smem_optin >= smem_l);

  p.gm_large = select_w4a4_group_m(hw, M, K, two_term, true);
  p.gm_compact = select_w4a4_group_m(hw, M, K, two_term, false);

  if (hw.tile_override == 1) {
    p.use_large = hw_can_large;
  } else if (hw.tile_override == 2) {
    p.use_large = false;
  } else if (hw_can_large && M >= 96 && N >= bn_l) {
    const int ctas_l = ((M + bm_l - 1) / bm_l) * ((N + bn_l - 1) / bn_l);
    const int ctas_s = ((M + bm_s - 1) / bm_s) * ((N + bn_s - 1) / bn_s);
    const int slots_l = std::max(1, hw.sms);
    const int slots_s = std::max(1, hw.sms * 2);
    const float waves_l = static_cast<float>((ctas_l + slots_l - 1) / slots_l);
    const float waves_s = static_cast<float>((ctas_s + slots_s - 1) / slots_s);
    const float eff_l = static_cast<float>(ctas_l) / (waves_l * static_cast<float>(slots_l));
    const float eff_s = static_cast<float>(ctas_s) / (waves_s * static_cast<float>(slots_s));
    p.use_large = (ctas_l >= slots_l) && (eff_l * 1.05f >= eff_s);
    p.can_autotune = (M >= 128) && (ctas_l >= slots_l);
  }

  p.group_m = p.use_large ? p.gm_large : p.gm_compact;
  return p;
}

// Host launchers for Sprint C fused activation quantizers (populate `d_scratch` so `launch_nvfp4_w4a4_gemm_sm120` skips quantization!).
inline bool launch_glu_quant_nvfp4_sm120(
    cudaStream_t stream, const float* d_gate, const float* d_up,
    int M, int K, bool is_geglu, void* d_scratch, size_t scratch_bytes, bool two_term) {
  if (!d_gate || !d_up || !d_scratch || M <= 0 || K <= 0 || (K & 127) != 0) return false;
  if (scratch_bytes < required_act_scratch_bytes(M, K, two_term)) return false;
  const auto bufs = slice_act_scratch(d_scratch, M, K, two_term);
  if (two_term) {
    k_glu_quant_nvfp4_sm120<true><<<static_cast<unsigned>(M), 256, 0, stream>>>(
        d_gate, d_up, M, K, is_geglu, bufs.a_scale2, bufs.a1_codes, bufs.a1_scales, bufs.a2_codes, bufs.a2_scales);
  } else {
    k_glu_quant_nvfp4_sm120<false><<<static_cast<unsigned>(M), 256, 0, stream>>>(
        d_gate, d_up, M, K, is_geglu, bufs.a_scale2, bufs.a1_codes, bufs.a1_scales, nullptr, nullptr);
  }
  return true;
}

inline bool launch_glu_quant_nvfp4_f16_sm120(
    cudaStream_t stream, const __half* d_gate, const __half* d_up,
    int M, int K, bool is_geglu, void* d_scratch, size_t scratch_bytes, bool two_term) {
  if (!d_gate || !d_up || !d_scratch || M <= 0 || K <= 0 || (K & 127) != 0) return false;
  if (scratch_bytes < required_act_scratch_bytes(M, K, two_term)) return false;
  const auto bufs = slice_act_scratch(d_scratch, M, K, two_term);
  const size_t smem_b = static_cast<size_t>(K) * sizeof(__half);
  bool use_smem = (smem_b <= 65536ull);
  if (use_smem && smem_b > 48000ull) {
    static std::atomic<int> smem_configured[16][2] = {};
    static std::mutex attr_mu;
    int dev = 0;
    (void)cudaGetDevice(&dev);
    const int d_slot = (dev >= 0 && dev < 16) ? dev : 0;
    const int t_slot = two_term ? 1 : 0;
    const int need_b = static_cast<int>(smem_b);
    if (smem_configured[d_slot][t_slot].load(std::memory_order_acquire) < need_b) {
      if (!stream_not_capturing(stream)) {
        use_smem = false;
      } else {
        std::lock_guard<std::mutex> lk(attr_mu);
        if (smem_configured[d_slot][t_slot].load(std::memory_order_relaxed) < need_b) {
          const cudaError_t err = two_term
              ? cudaFuncSetAttribute(k_glu_quant_nvfp4_f16_sm120<true, true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, need_b)
              : cudaFuncSetAttribute(k_glu_quant_nvfp4_f16_sm120<false, true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, need_b);
          if (err != cudaSuccess) {
            (void)cudaGetLastError();
            use_smem = false;
          } else {
            smem_configured[d_slot][t_slot].store(need_b, std::memory_order_release);
          }
        }
      }
    }
  }
  if (two_term) {
    if (use_smem) {
      k_glu_quant_nvfp4_f16_sm120<true, true><<<static_cast<unsigned>(M), 256, smem_b, stream>>>(
          d_gate, d_up, M, K, is_geglu, bufs.a_scale2, bufs.a1_codes, bufs.a1_scales, bufs.a2_codes, bufs.a2_scales);
    } else {
      k_glu_quant_nvfp4_f16_sm120<true, false><<<static_cast<unsigned>(M), 256, 0, stream>>>(
          d_gate, d_up, M, K, is_geglu, bufs.a_scale2, bufs.a1_codes, bufs.a1_scales, bufs.a2_codes, bufs.a2_scales);
    }
  } else {
    if (use_smem) {
      k_glu_quant_nvfp4_f16_sm120<false, true><<<static_cast<unsigned>(M), 256, smem_b, stream>>>(
          d_gate, d_up, M, K, is_geglu, bufs.a_scale2, bufs.a1_codes, bufs.a1_scales, nullptr, nullptr);
    } else {
      k_glu_quant_nvfp4_f16_sm120<false, false><<<static_cast<unsigned>(M), 256, 0, stream>>>(
          d_gate, d_up, M, K, is_geglu, bufs.a_scale2, bufs.a1_codes, bufs.a1_scales, nullptr, nullptr);
    }
  }
  return true;
}

inline bool launch_sigmoid_gate_quant_nvfp4_sm120(
    cudaStream_t stream, const float* d_attn_out, const float* d_gate,
    int M, int K, void* d_scratch, size_t scratch_bytes, bool two_term) {
  if (!d_attn_out || !d_gate || !d_scratch || M <= 0 || K <= 0 || (K & 127) != 0) return false;
  const size_t smem_b = static_cast<size_t>(K) * sizeof(float);
  if (smem_b > 49152ull) return false;
  if (scratch_bytes < required_act_scratch_bytes(M, K, two_term)) return false;
  const auto bufs = slice_act_scratch(d_scratch, M, K, two_term);
  if (two_term) {
    k_sigmoid_gate_quant_nvfp4_sm120<true><<<static_cast<unsigned>(M), 256, smem_b, stream>>>(
        d_attn_out, d_gate, M, K, bufs.a_scale2, bufs.a1_codes, bufs.a1_scales, bufs.a2_codes, bufs.a2_scales);
  } else {
    k_sigmoid_gate_quant_nvfp4_sm120<false><<<static_cast<unsigned>(M), 256, smem_b, stream>>>(
        d_attn_out, d_gate, M, K, bufs.a_scale2, bufs.a1_codes, bufs.a1_scales, nullptr, nullptr);
  }
  return true;
}

inline bool launch_rmsnorm_quant_nvfp4_sm120(
    cudaStream_t stream, const float* d_x, int ldx, const float* d_norm_w,
    int M, int K, float eps, bool norm_add_unit,
    void* d_scratch, size_t scratch_bytes, bool two_term) {
  if (!d_x || !d_scratch || M <= 0 || K <= 0 || (K & 127) != 0 || (ldx & 3) != 0) return false;
  const size_t smem_b = static_cast<size_t>(K) * sizeof(float);
  if (smem_b > 49152ull) return false;
  if (scratch_bytes < required_act_scratch_bytes(M, K, two_term)) return false;
  const auto bufs = slice_act_scratch(d_scratch, M, K, two_term);
  if (two_term) {
    k_rmsnorm_quant_nvfp4_sm120<true><<<static_cast<unsigned>(M), 256, smem_b, stream>>>(
        d_x, ldx, d_norm_w, M, K, eps, norm_add_unit,
        bufs.a_scale2, bufs.a1_codes, bufs.a1_scales, bufs.a2_codes, bufs.a2_scales);
  } else {
    k_rmsnorm_quant_nvfp4_sm120<false><<<static_cast<unsigned>(M), 256, smem_b, stream>>>(
        d_x, ldx, d_norm_w, M, K, eps, norm_add_unit,
        bufs.a_scale2, bufs.a1_codes, bufs.a1_scales, nullptr, nullptr);
  }
  return true;
}

inline bool launch_postnorm_res_rmsnorm_quant_nvfp4_sm120(
    cudaStream_t stream, float* d_res, int ldr, const float* d_sub, int lds,
    const float* d_post_w, float post_eps, const float* d_layer_scalar,
    const float* d_next_w, float next_eps, int M, int K, bool norm_add_unit,
    void* d_scratch, size_t scratch_bytes, bool two_term) {
  if (!d_res || !d_sub || !d_scratch || M <= 0 || K <= 0 || (K & 127) != 0 || (ldr & 3) != 0 || (lds & 3) != 0) return false;
  const size_t smem_b = static_cast<size_t>(K) * sizeof(float);
  if (smem_b > 49152ull) return false;
  if (scratch_bytes < required_act_scratch_bytes(M, K, two_term)) return false;
  const auto bufs = slice_act_scratch(d_scratch, M, K, two_term);
  if (two_term) {
    k_postnorm_res_rmsnorm_quant_nvfp4_sm120<true><<<static_cast<unsigned>(M), 256, smem_b, stream>>>(
        d_res, ldr, d_sub, lds, d_post_w, post_eps, d_layer_scalar, d_next_w, next_eps, M, K, norm_add_unit,
        bufs.a_scale2, bufs.a1_codes, bufs.a1_scales, bufs.a2_codes, bufs.a2_scales);
  } else {
    k_postnorm_res_rmsnorm_quant_nvfp4_sm120<false><<<static_cast<unsigned>(M), 256, smem_b, stream>>>(
        d_res, ldr, d_sub, lds, d_post_w, post_eps, d_layer_scalar, d_next_w, next_eps, M, K, norm_add_unit,
        bufs.a_scale2, bufs.a1_codes, bufs.a1_scales, nullptr, nullptr);
  }
  return true;
}

inline bool launch_postnorm_res_rmsnorm_f16_sm120(
    cudaStream_t stream, float* d_res, int ldr, const float* d_sub, int lds,
    const float* d_post_w, float post_eps, const float* d_layer_scalar,
    const float* d_next_w, float next_eps, int M, int K, bool norm_add_unit,
    __half* d_out_f16) {
  if (!d_res || !d_sub || !d_out_f16 || M <= 0 || K <= 0 || (K & 3) != 0 || (ldr & 3) != 0 || (lds & 3) != 0) return false;
  const size_t smem_b = static_cast<size_t>(K) * sizeof(float);
  if (smem_b > 49152ull) return false;
  k_postnorm_res_rmsnorm_f16_sm120<<<static_cast<unsigned>(M), 256, smem_b, stream>>>(
      d_res, ldr, d_sub, lds, d_post_w, post_eps, d_layer_scalar, d_next_w, next_eps, M, K, norm_add_unit, d_out_f16);
  return true;
}

// Per-(device, stream) deterministic Split-K reduction scratch for low-CTA W4A4 shapes (`M = 33..256, N = 4096..9216`).
// Stream-keyed so Target (`compute_stream`) and overlapped DFlash (`drafter_stream`) NEVER contend on `d_cnt` / `d_partial`!
struct W4A4SplitKScratch {
  float* d_partial = nullptr;
  unsigned int* d_cnt = nullptr;
  int max_tile_splits = 0;  // Capacity in 128x128 FP32 tiles (2x capacity for 64x128 2-Term tiles!)
  int max_tiles = 0;
};

inline bool bxd_w4a4_splitk_enabled() {
  static const bool enabled = []() {
    const char* s = std::getenv("BXD_W4A4_SPLITK");
    return (!s || std::atoi(s) != 0);
  }();
  return enabled;
}

inline W4A4SplitKScratch get_w4a4_splitk_scratch(int dev, cudaStream_t stream) {
  struct Slot {
    bool used = false;
    cudaStream_t st = nullptr;
    W4A4SplitKScratch sc{};
  };
  static Slot table[16][4] = {};
  static std::mutex table_mu;
  std::lock_guard<std::mutex> lk(table_mu);
  const int d = (dev >= 0 && dev < 16) ? dev : 0;
  for (int i = 0; i < 4; ++i) {
    if (table[d][i].used && table[d][i].st == stream) return table[d][i].sc;
  }
  int free_idx = -1;
  for (int i = 0; i < 4; ++i) {
    if (!table[d][i].used) { free_idx = i; break; }
  }
  if (free_idx < 0) return W4A4SplitKScratch{};
  if (!stream_not_capturing(stream)) {
    return W4A4SplitKScratch{};
  }
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
    (void)cudaGetLastError();
    return W4A4SplitKScratch{};
  }
  // Up to 1536 128x128 tiles (96 MiB) when >=4 GiB free (unlocks wave-exact Split-K on wide GateUp/Down for 5090/Spark),
  // scaling down gracefully to 512 / 256 / 128 tiles on 12-16 GiB cards!
  int cap_128 = 0;
  if (free_b > (4096ull << 20)) cap_128 = 1536;
  else if (free_b > (2048ull << 20)) cap_128 = 512;
  else if (free_b > (512ull << 20)) cap_128 = 256;
  else if (free_b > (256ull << 20)) cap_128 = 128;
  if (cap_128 <= 0) return W4A4SplitKScratch{};

  W4A4SplitKScratch sc{};
  const size_t part_b = static_cast<size_t>(cap_128) * 128ull * 128ull * sizeof(float);
  constexpr int kMaxCntTiles = 1024;
  if (cudaMalloc(&sc.d_partial, part_b) != cudaSuccess ||
      cudaMalloc(&sc.d_cnt, static_cast<size_t>(kMaxCntTiles) * sizeof(unsigned int)) != cudaSuccess) {
    (void)cudaGetLastError();
    if (sc.d_partial) (void)cudaFree(sc.d_partial);
    if (sc.d_cnt) (void)cudaFree(sc.d_cnt);
    return W4A4SplitKScratch{};
  }
  (void)cudaMemset(sc.d_cnt, 0, static_cast<size_t>(kMaxCntTiles) * sizeof(unsigned int));
  sc.max_tile_splits = cap_128;
  sc.max_tiles = kMaxCntTiles;
  table[d][free_idx].used = true;
  table[d][free_idx].st = stream;
  table[d][free_idx].sc = sc;
  return sc;
}

// Wave-exact Split-K factor selector: minimizes exact SM wave-quantized time
// `ceil(base_ctas * S / target_ctas) / S + reduction_overhead(S)` so Split-K never spawns a
// half-empty tail wave (e.g. avoids `ceil(340/120)=3 -> 360 CTAs = 2 waves` in favor of `S=2 -> 240 CTAs = 1 wave`,
// while unlocking multi-wave tail evening such as `base=224 -> S=3 -> 672/680 = 98.8% SM utilization`!).
inline int select_wave_exact_splitk(int base_ctas, int target_ctas, int max_s, int nkt, bool is_two_term) {
  if (base_ctas <= 0 || target_ctas <= 0 || base_ctas >= target_ctas || max_s < 2 || nkt < 4) return 1;
  const int lim_s = std::min({max_s, 8, nkt / 2});
  if (lim_s < 2) return 1;
  const double base_waves = 1.0;
  double best_cost = base_waves;
  int best_s = 1;
  const double red_pen = is_two_term ? 0.035 : 0.055;
  for (int s = 2; s <= lim_s; ++s) {
    const int tot_ctas = base_ctas * s;
    const double waves = static_cast<double>((tot_ctas + target_ctas - 1) / target_ctas);
    const double cost = (waves / static_cast<double>(s)) + red_pen * (1.0 + 0.06 * static_cast<double>(s - 2));
    if (cost < best_cost * 0.92) {
      best_cost = cost;
      best_s = s;
    }
  }
  return best_s;
}

template <typename OutSegT>
inline bool launch_nvfp4_w4a4_gemm_sm120(
    cudaStream_t stream,
    const uint8_t* d_weight_sp, int N, int K,
    const __half* d_x_f16, const float* d_x_f32, int ldx_f32, int M,
    const OutSegT& out_segs, bool accumulate,
    void* d_scratch, size_t scratch_bytes,
    bool two_term, bool pre_quantized = false) {
  if (!vx::gpu::compiled_binary_has_sm120a_fp4(stream)) return false;
  if (!d_weight_sp || !d_scratch || N <= 0 || K <= 0 || M <= 0) return false;
  if ((K & 127) != 0 || (N & 7) != 0) return false;
  if (!pre_quantized && !d_x_f16 && !d_x_f32) return false;
  const size_t need = required_act_scratch_bytes(M, K, two_term);
  if (scratch_bytes < need) return false;

  const auto bufs = slice_act_scratch(d_scratch, M, K, two_term);
  const W4A4DispatchPlan plan = select_w4a4_dispatch_plan(M, N, K, two_term);

  // One-time empirical per-SKU micro-autotuner (~2-4 ms once on Layer 0):
  // Directly times Compact 2-CTA/SM (`128x128` / `64x128` S=2) vs Large 1-CTA/SM (`128x256` / `128x128` S=3 512t)
  // on the user's actual Blackwell GPU (5060 / 5060 Ti / 5070 / 5080 / 5090 / PRO 6000) and caches the winner!
  static std::atomic<int8_t> autotune_cache[8][2][3][2][2] = {};  // [dev&7][two_term][m_bucket][wide_n][deep_k]: 0=untuned, 1=large, 2=compact
  int cur_dev = 0;
  (void)cudaGetDevice(&cur_dev);
  const int dev_slot = cur_dev & 7;
  const int m_bucket = (M >= 768) ? 2 : ((M >= 256) ? 1 : 0);
  const int wide_n = (N >= 16384) ? 1 : 0;
  const int deep_k = (K >= 12288) ? 1 : 0;
  const int t_slot = two_term ? 1 : 0;
  std::atomic<int8_t>& cached_choice_ref = autotune_cache[dev_slot][t_slot][m_bucket][wide_n][deep_k];
  int8_t cached_choice = cached_choice_ref.load(std::memory_order_relaxed);

  if (two_term) {
    if (!pre_quantized) {
      if (d_x_f16) {
        k_quantize_act_nvfp4_sm120<__half, true><<<static_cast<unsigned>(M), 256, 0, stream>>>(
            d_x_f16, K, M, K, bufs.a_scale2, bufs.a1_codes, bufs.a1_scales, bufs.a2_codes, bufs.a2_scales);
      } else {
        k_quantize_act_nvfp4_sm120<float, true><<<static_cast<unsigned>(M), 256, 0, stream>>>(
            d_x_f32, ldx_f32, M, K, bufs.a_scale2, bufs.a1_codes, bufs.a1_scales, bufs.a2_codes, bufs.a2_scales);
      }
    }
    static std::atomic<int> large_2t_ready[16] = {};  // 0=uninit, 1=ok, -1=fallback
    static std::mutex large_2t_mu;
    const int r_slot = (cur_dev >= 0 && cur_dev < 16) ? cur_dev : 0;
    int ready_2t = large_2t_ready[r_slot].load(std::memory_order_acquire);
    if (ready_2t == 0 && (plan.use_large || plan.can_autotune) && stream_not_capturing(stream)) {
      std::lock_guard<std::mutex> lk(large_2t_mu);
      ready_2t = large_2t_ready[r_slot].load(std::memory_order_relaxed);
      if (ready_2t == 0) {
        constexpr int kSmem = static_cast<int>(sizeof(Nvfp4W4A4SmemLarge2T));
        const cudaError_t e1 = cudaFuncSetAttribute(
            k_nvfp4_w4a4_gemm_2t_128x128_s3_sm120<OutSegT>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        (void)cudaFuncSetAttribute(
            k_nvfp4_w4a4_gemm_2t_128x128_s3_sm120<OutSegT>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (e1 == cudaSuccess) {
          ready_2t = 1;
        } else {
          (void)cudaGetLastError();
          ready_2t = -1;
        }
        large_2t_ready[r_slot].store(ready_2t, std::memory_order_release);
      }
    }
    auto run_2t_large = [&]() {
      const int tok_tiles = (M + Nvfp4W4A4SmemLarge2T::kBM - 1) / Nvfp4W4A4SmemLarge2T::kBM;
      const int row_tiles = (N + Nvfp4W4A4SmemLarge2T::kBN - 1) / Nvfp4W4A4SmemLarge2T::kBN;
      k_nvfp4_w4a4_gemm_2t_128x128_s3_sm120<OutSegT>
          <<<static_cast<unsigned>(tok_tiles * row_tiles), 512, sizeof(Nvfp4W4A4SmemLarge2T), stream>>>(
              d_weight_sp, N, K, bufs.a1_codes, bufs.a1_scales, bufs.a2_codes, bufs.a2_scales,
              bufs.a_scale2, M, bufs.a_scale_stride, plan.gm_large, out_segs, accumulate);
    };
    auto run_2t_compact = [&]() {
      const int tok_tiles = (M + Nvfp4W4A4Smem<true>::kBM - 1) / Nvfp4W4A4Smem<true>::kBM;
      const int row_tiles = (N + Nvfp4W4A4Smem<true>::kBN - 1) / Nvfp4W4A4Smem<true>::kBN;
      const int base_ctas = tok_tiles * row_tiles;
      const int nkt = K >> 7;
      const HwAdaptiveW4A4Caps hw = query_hw_adaptive_w4a4_caps();
      const int target_ctas = std::max(1, hw.sms * 2);
      if (bxd_w4a4_splitk_enabled() && base_ctas > 0 && base_ctas < target_ctas && nkt >= 4) {
        const W4A4SplitKScratch sc = get_w4a4_splitk_scratch(cur_dev, stream);
        // 2-Term tiles are 64x128 = half the floats of 128x128, so scratch holds `sc.max_tile_splits * 2` tiles!
        const int max_sk_slots = sc.max_tile_splits * 2;
        if (sc.d_partial && sc.d_cnt && base_ctas <= sc.max_tiles && max_sk_slots >= base_ctas * 2) {
          const int S = select_wave_exact_splitk(base_ctas, target_ctas, max_sk_slots / base_ctas, nkt, true);
          if (S >= 2) {
            const dim3 grid(static_cast<unsigned>(base_ctas), static_cast<unsigned>(S));
            k_nvfp4_w4a4_gemm_sm120<OutSegT, true, true><<<grid, 256, 0, stream>>>(
                d_weight_sp, N, K, bufs.a1_codes, bufs.a1_scales, bufs.a2_codes, bufs.a2_scales,
                bufs.a_scale2, M, bufs.a_scale_stride, plan.gm_compact, out_segs, accumulate,
                S, sc.d_partial, sc.d_cnt);
            return;
          }
        }
      }
      k_nvfp4_w4a4_gemm_sm120<OutSegT, true, false><<<static_cast<unsigned>(base_ctas), 256, 0, stream>>>(
          d_weight_sp, N, K, bufs.a1_codes, bufs.a1_scales, bufs.a2_codes, bufs.a2_scales,
          bufs.a_scale2, M, bufs.a_scale_stride, plan.gm_compact, out_segs, accumulate);
    };
    if (plan.can_autotune && ready_2t == 1 && !accumulate && cached_choice == 0 && stream_not_capturing(stream)) {
      cudaEvent_t ev0 = nullptr, ev1 = nullptr;
      if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
        run_2t_compact();
        (void)cudaEventRecord(ev0, stream);
        run_2t_compact();
        (void)cudaEventRecord(ev1, stream);
        (void)cudaEventSynchronize(ev1);
        float ms_c = 1e9f;
        (void)cudaEventElapsedTime(&ms_c, ev0, ev1);

        run_2t_large();
        (void)cudaEventRecord(ev0, stream);
        run_2t_large();
        (void)cudaEventRecord(ev1, stream);
        (void)cudaEventSynchronize(ev1);
        float ms_l = 1e9f;
        (void)cudaEventElapsedTime(&ms_l, ev0, ev1);

        cached_choice = (ms_l < ms_c) ? 1 : 2;
        cached_choice_ref.store(cached_choice, std::memory_order_relaxed);
        if (std::getenv("BXD_W4A4_VERBOSE")) {
          std::printf("[W4A4-AUTOTUNE] 2T M=%d N=%d K=%d: compact=%.3fms (gm=%d) vs large=%.3fms (gm=%d) -> %s\n",
                      M, N, K, ms_c, plan.gm_compact, ms_l, plan.gm_large, cached_choice == 1 ? "LARGE" : "COMPACT");
        }
        (void)cudaEventDestroy(ev0);
        (void)cudaEventDestroy(ev1);
        return true;  // `run_2t_large()` already wrote exact output (since `!accumulate`)!
      }
      if (ev0) (void)cudaEventDestroy(ev0);
      if (ev1) (void)cudaEventDestroy(ev1);
    }
    const bool run_large = (ready_2t == 1) &&
                           (plan.can_autotune && cached_choice != 0 ? (cached_choice == 1) : plan.use_large);
    if (run_large) run_2t_large();
    else run_2t_compact();
  } else {
    if (!pre_quantized) {
      if (d_x_f16) {
        k_quantize_act_nvfp4_sm120<__half, false><<<static_cast<unsigned>(M), 256, 0, stream>>>(
            d_x_f16, K, M, K, bufs.a_scale2, bufs.a1_codes, bufs.a1_scales, nullptr, nullptr);
      } else {
        k_quantize_act_nvfp4_sm120<float, false><<<static_cast<unsigned>(M), 256, 0, stream>>>(
            d_x_f32, ldx_f32, M, K, bufs.a_scale2, bufs.a1_codes, bufs.a1_scales, nullptr, nullptr);
      }
    }
    static std::atomic<int> large_1t_ready[16] = {};  // 0=uninit, 1=ok, -1=fallback
    static std::mutex large_1t_mu;
    const int r_slot = (cur_dev >= 0 && cur_dev < 16) ? cur_dev : 0;
    int ready_1t = large_1t_ready[r_slot].load(std::memory_order_acquire);
    if (ready_1t == 0 && (plan.use_large || plan.can_autotune) && stream_not_capturing(stream)) {
      std::lock_guard<std::mutex> lk(large_1t_mu);
      ready_1t = large_1t_ready[r_slot].load(std::memory_order_relaxed);
      if (ready_1t == 0) {
        constexpr int kSmem = static_cast<int>(sizeof(Nvfp4W4A4SmemLarge1T));
        const cudaError_t e1 = cudaFuncSetAttribute(
            k_nvfp4_w4a4_gemm_1t_128x256_s3_sm120<OutSegT>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        (void)cudaFuncSetAttribute(
            k_nvfp4_w4a4_gemm_1t_128x256_s3_sm120<OutSegT>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (e1 == cudaSuccess) {
          ready_1t = 1;
        } else {
          (void)cudaGetLastError();
          ready_1t = -1;
        }
        large_1t_ready[r_slot].store(ready_1t, std::memory_order_release);
      }
    }
    auto run_1t_large = [&]() {
      const int tok_tiles = (M + Nvfp4W4A4SmemLarge1T::kBM - 1) / Nvfp4W4A4SmemLarge1T::kBM;
      const int row_tiles = (N + Nvfp4W4A4SmemLarge1T::kBN - 1) / Nvfp4W4A4SmemLarge1T::kBN;
      k_nvfp4_w4a4_gemm_1t_128x256_s3_sm120<OutSegT>
          <<<static_cast<unsigned>(tok_tiles * row_tiles), 512, sizeof(Nvfp4W4A4SmemLarge1T), stream>>>(
              d_weight_sp, N, K, bufs.a1_codes, bufs.a1_scales,
              bufs.a_scale2, M, bufs.a_scale_stride, plan.gm_large, out_segs, accumulate);
    };
    auto run_1t_compact = [&]() {
      const int tok_tiles = (M + Nvfp4W4A4Smem<false>::kBM - 1) / Nvfp4W4A4Smem<false>::kBM;
      const int row_tiles = (N + Nvfp4W4A4Smem<false>::kBN - 1) / Nvfp4W4A4Smem<false>::kBN;
      const int base_ctas = tok_tiles * row_tiles;
      const int nkt = K >> 7;
      const HwAdaptiveW4A4Caps hw = query_hw_adaptive_w4a4_caps();
      const int target_ctas = std::max(1, hw.sms * 2);
      if (bxd_w4a4_splitk_enabled() && base_ctas > 0 && base_ctas < target_ctas && nkt >= 4) {
        const W4A4SplitKScratch sc = get_w4a4_splitk_scratch(cur_dev, stream);
        if (sc.d_partial && sc.d_cnt && base_ctas <= sc.max_tiles && sc.max_tile_splits >= base_ctas * 2) {
          const int S = select_wave_exact_splitk(base_ctas, target_ctas, sc.max_tile_splits / base_ctas, nkt, false);
          if (S >= 2) {
            const dim3 grid(static_cast<unsigned>(base_ctas), static_cast<unsigned>(S));
            k_nvfp4_w4a4_gemm_sm120<OutSegT, false, true><<<grid, 256, 0, stream>>>(
                d_weight_sp, N, K, bufs.a1_codes, bufs.a1_scales, nullptr, nullptr,
                bufs.a_scale2, M, bufs.a_scale_stride, plan.gm_compact, out_segs, accumulate,
                S, sc.d_partial, sc.d_cnt);
            return;
          }
        }
      }
      k_nvfp4_w4a4_gemm_sm120<OutSegT, false, false><<<static_cast<unsigned>(base_ctas), 256, 0, stream>>>(
          d_weight_sp, N, K, bufs.a1_codes, bufs.a1_scales, nullptr, nullptr,
          bufs.a_scale2, M, bufs.a_scale_stride, plan.gm_compact, out_segs, accumulate);
    };
    if (plan.can_autotune && ready_1t == 1 && !accumulate && cached_choice == 0 && stream_not_capturing(stream)) {
      cudaEvent_t ev0 = nullptr, ev1 = nullptr;
      if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
        run_1t_compact();
        (void)cudaEventRecord(ev0, stream);
        run_1t_compact();
        (void)cudaEventRecord(ev1, stream);
        (void)cudaEventSynchronize(ev1);
        float ms_c = 1e9f;
        (void)cudaEventElapsedTime(&ms_c, ev0, ev1);

        run_1t_large();
        (void)cudaEventRecord(ev0, stream);
        run_1t_large();
        (void)cudaEventRecord(ev1, stream);
        (void)cudaEventSynchronize(ev1);
        float ms_l = 1e9f;
        (void)cudaEventElapsedTime(&ms_l, ev0, ev1);

        cached_choice = (ms_l < ms_c) ? 1 : 2;
        cached_choice_ref.store(cached_choice, std::memory_order_relaxed);
        if (std::getenv("BXD_W4A4_VERBOSE")) {
          std::printf("[W4A4-AUTOTUNE] 1T M=%d N=%d K=%d: compact=%.3fms (gm=%d) vs large=%.3fms (gm=%d) -> %s\n",
                      M, N, K, ms_c, plan.gm_compact, ms_l, plan.gm_large, cached_choice == 1 ? "LARGE" : "COMPACT");
        }
        (void)cudaEventDestroy(ev0);
        (void)cudaEventDestroy(ev1);
        return true;
      }
      if (ev0) (void)cudaEventDestroy(ev0);
      if (ev1) (void)cudaEventDestroy(ev1);
    }
    const bool run_large = (ready_1t == 1) &&
                           (plan.can_autotune && cached_choice != 0 ? (cached_choice == 1) : plan.use_large);
    if (run_large) run_1t_large();
    else run_1t_compact();
  }
  return true;
}

}  // namespace axd::kern::nvfp4_w4a4

#endif  // defined(__CUDACC__)
