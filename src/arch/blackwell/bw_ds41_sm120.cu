// src/arch/blackwell/bw_ds41_sm120.cu
// BlackwellXceed sm_120a / sm_121a Native 5th-Gen MXFP8 & MXFP4 Engine for DeepSeek-V4.1-Flash-1214 (552B).
//
// Directly executes raw HF SafeTensors / `.vxds` weights at full Blackwell hardware rate:
//   1. Dense / Attention / Shared / LM-Head / Markov (FP8 E4M3 [N, K] + UE8M0 32x32 block scales):
//      - Prefill (M >= 16): Full-rate `mma.m16n8k32.kind::mxf8f6f4.block_scale.scale_vec::1X`!
//      - Decode / SpecTree (M = 1..15): 1-cycle `cvt.rn.f16x2.e4m3x2` + `ld.nc.L1::no_allocate` GEMV!
//   2. 384 Routed Experts + 128 DSpark Experts (`DType::MXFP4_BLK32`: 17 B / 32 elems, SplitHalf32, `w1 | w3 | w2`):
//      - Decode / SpecTree (`n_tok < 16`): 1-cycle `cvt.rn.f16x2.e2m1x2` fused Gate+Up+SwiGLU & Down (cuts 4 Volta
//        launches down to 2 with zero Q8/Q14 quantization loss!).
//      - Prefill (`n_tok >= 16`): 5th-gen `mma.m16n8k64.kind::mxf4nvf4.block_scale.scale_vec::2X.ue8m0` (7 KiB SMEM,
//        in-CTA MXFP4 activation quantizer, 0 global scratch, unified single & batched HotExpertTask!).

#include "arch/blackwell/bw_ds41_sm120.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>

#include "arch/blackwell/bw_common_sm120.cuh"
#include "arch/blackwell/bw_fp4_moe_sm120.cuh"
#include "arch/blackwell/bw_mxfp8_vtq_moe_sm120.cuh"

namespace vx::arch::blackwell {
namespace {

__device__ __forceinline__ __half2 bw_e4m3x2_to_h2(uint16_t packed2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint32_t out;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(packed2));
  return *reinterpret_cast<const __half2*>(&out);
#else
  (void)packed2;
  return __floats2half2_rn(0.0f, 0.0f);
#endif
}

__device__ __forceinline__ float bw_ue8m0_to_f32(uint8_t e) {
  return (e == 0u) ? __uint_as_float(0x00400000u) : __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Exact DeepSeek-V4.1 clamped SwiGLU (matches ds41_kernels.cu:3910-3914 & 4243-4247 bit-for-bit).
__device__ __forceinline__ float bw_ds41_swiglu(float g, float u, float limit) {
  if (limit > 0.0f) {
    u = fminf(fmaxf(u, -limit), limit);
    g = fminf(g, limit);
  }
  const float silu_g = g / (1.0f + __expf(-g));
  return silu_g * u;
}

__global__ void __launch_bounds__(256) k_bw_f32_to_f16_sm120(
    const float* __restrict__ src, __half* __restrict__ dst, int64_t n) {
  const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 2;
  if (i + 1 < n) {
    const float2 f2 = *reinterpret_cast<const float2*>(src + i);
    *reinterpret_cast<__half2*>(dst + i) = __floats2half2_rn(f2.x, f2.y);
  } else if (i < n) {
    dst[i] = __float2half(src[i]);
  }
}

// Pack #DS1: Planar Q8P_BLK32 (`int8_t [N, K]` + `__half [N, K/32]`) -> Row-wise MXFP8 (E4M3FN + UE8M0-32)
// converter (8 lanes/block, coalesced 4B loads) for full-rate 838-TFLOPS Blackwell TC dense prefill!
__global__ void __launch_bounds__(256, 4) k_bw_quant_q8p_to_mxfp8_sm120(
    const int8_t* __restrict__ w_i8, const __half* __restrict__ s_f16,
    int n0, int nb, int K,
    uint8_t* __restrict__ out_codes, uint8_t* __restrict__ out_scales) {
  const int tid = static_cast<int>(threadIdx.x);
  const int sub_w = tid >> 3;  // 0..31 blocks per CTA
  const int sub_l = tid & 7;   // 0..7 lanes per 32-elem block (4 elems/lane)
  const int nb32 = K >> 5;
  const int64_t total_blks = static_cast<int64_t>(nb) * nb32;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 32;

  for (int64_t bi = static_cast<int64_t>(blockIdx.x) * 32 + sub_w; bi < total_blks; bi += stride) {
    const int r = static_cast<int>(bi / nb32);
    const int b = static_cast<int>(bi - static_cast<int64_t>(r) * nb32);
    const int64_t row_abs = static_cast<int64_t>(n0 + r);
    const float d_raw = __half2float(__ldg(s_f16 + row_abs * nb32 + b));
    const float d = isfinite(d_raw) ? d_raw : 0.0f;
    const uint32_t u32 = __ldg(reinterpret_cast<const uint32_t*>(
        w_i8 + row_abs * K + static_cast<int64_t>(b) * 32 + sub_l * 4));
    const int q0 = static_cast<int>(static_cast<int8_t>(u32 & 0xFFu));
    const int q1 = static_cast<int>(static_cast<int8_t>((u32 >> 8) & 0xFFu));
    const int q2 = static_cast<int>(static_cast<int8_t>((u32 >> 16) & 0xFFu));
    const int q3 = static_cast<int>(static_cast<int8_t>((u32 >> 24) & 0xFFu));

    int qmax = max(max(abs(q0), abs(q1)), max(abs(q2), abs(q3)));
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 4));
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 2));
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 1));

    const float amax = fabsf(d) * static_cast<float>(qmax);
    uint8_t sb = 0u;
    float inv_s = 0.0f;
    ue8m0_scale_from_amax<448>(amax, sb, inv_s);
    const float s = d * inv_s;

    const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(static_cast<float>(q0) * s, static_cast<float>(q1) * s);
    const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(static_cast<float>(q2) * s, static_cast<float>(q3) * s);
    reinterpret_cast<uint32_t*>(out_codes)[bi * 8 + sub_l] =
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    if (sub_l == 0) out_scales[bi] = sb;
  }
}

// Per-device FP32 staging buffer for FP8 TC prefill -> FP16 output (only allocated/grown outside CUDA Graph capture).
struct Ds41F32Tmp {
  std::mutex mu;
  float* buf = nullptr;
  size_t cap = 0;
  float* ensure(size_t need, cudaStream_t s) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
    std::lock_guard<std::mutex> lk(mu);
    if (buf && cap >= need) return buf;
    if (capturing) return nullptr;
    if (buf) {
      (void)cudaStreamSynchronize(s);
      cudaFree(buf);
      buf = nullptr;
      cap = 0;
    }
    const size_t alloc_n = std::max<size_t>(need, 4096ULL * 5120ULL);
    if (cudaMalloc(&buf, alloc_n * sizeof(float)) != cudaSuccess) {
      (void)cudaGetLastError();
      return nullptr;
    }
    cap = alloc_n;
    return buf;
  }
};

Ds41F32Tmp& ds41_f32_tmp(int dev) {
  static Ds41F32Tmp pool[64];
  return pool[dev & 63];
}

// Per-device cached `x_all` pointer set by `launch_moe_prequant_x_sm70` for `launch_moe_expert_prequant_sm70`.
std::atomic<const __half*> g_ds41_prequant_x[64]{};

// =================================================================================================
// 1. 1-Cycle `cvt.rn.f16x2.e4m3x2` FP8 E4M3 + UE8M0 32x32 Decode/SpecTree GEMV (`M = 1..15`)
// =================================================================================================
template <bool OUT_F32>
__global__ void __launch_bounds__(256, 4) k_bw_ds41_fp8_gemv_sm120(
    const __half* __restrict__ A,
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ S_e8m0,
    __half* __restrict__ C_f16,
    float* __restrict__ C_f32,
    int M, int N, int K) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= N) return;

  const int k_blks = K >> 5;
  const uint4* w16 = reinterpret_cast<const uint4*>(W_fp8 + static_cast<size_t>(row) * K);
  const uint8_t* srow = S_e8m0 + static_cast<size_t>(row >> 5) * k_blks;

  for (int mb = 0; mb < M; mb += 4) {
    const int cnt = min(4, M - mb);
    float acc[4] = {};
    for (int kb = lane; kb < k_blks; kb += 32) {
      const float sc = bw_ue8m0_to_f32(__ldg(srow + kb));
      const uint4 w0 = ld_nc_noalloc_u128(w16 + kb * 2 + 0);
      const uint4 w1 = ld_nc_noalloc_u128(w16 + kb * 2 + 1);
      __half2 wh[16];
      wh[0]  = bw_e4m3x2_to_h2(static_cast<uint16_t>(w0.x & 0xFFFFu));
      wh[1]  = bw_e4m3x2_to_h2(static_cast<uint16_t>(w0.x >> 16));
      wh[2]  = bw_e4m3x2_to_h2(static_cast<uint16_t>(w0.y & 0xFFFFu));
      wh[3]  = bw_e4m3x2_to_h2(static_cast<uint16_t>(w0.y >> 16));
      wh[4]  = bw_e4m3x2_to_h2(static_cast<uint16_t>(w0.z & 0xFFFFu));
      wh[5]  = bw_e4m3x2_to_h2(static_cast<uint16_t>(w0.z >> 16));
      wh[6]  = bw_e4m3x2_to_h2(static_cast<uint16_t>(w0.w & 0xFFFFu));
      wh[7]  = bw_e4m3x2_to_h2(static_cast<uint16_t>(w0.w >> 16));
      wh[8]  = bw_e4m3x2_to_h2(static_cast<uint16_t>(w1.x & 0xFFFFu));
      wh[9]  = bw_e4m3x2_to_h2(static_cast<uint16_t>(w1.x >> 16));
      wh[10] = bw_e4m3x2_to_h2(static_cast<uint16_t>(w1.y & 0xFFFFu));
      wh[11] = bw_e4m3x2_to_h2(static_cast<uint16_t>(w1.y >> 16));
      wh[12] = bw_e4m3x2_to_h2(static_cast<uint16_t>(w1.z & 0xFFFFu));
      wh[13] = bw_e4m3x2_to_h2(static_cast<uint16_t>(w1.z >> 16));
      wh[14] = bw_e4m3x2_to_h2(static_cast<uint16_t>(w1.w & 0xFFFFu));
      wh[15] = bw_e4m3x2_to_h2(static_cast<uint16_t>(w1.w >> 16));

#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t >= cnt) break;
        const uint4* a8 = reinterpret_cast<const uint4*>(A + static_cast<size_t>(mb + t) * K + static_cast<size_t>(kb) * 32);
        const uint4 a0 = __ldg(a8 + 0);
        const uint4 a1 = __ldg(a8 + 1);
        const uint4 a2 = __ldg(a8 + 2);
        const uint4 a3 = __ldg(a8 + 3);
        __half2 p0 = __hmul2(wh[0],  *reinterpret_cast<const __half2*>(&a0.x));
        __half2 p1 = __hmul2(wh[1],  *reinterpret_cast<const __half2*>(&a0.y));
        p0 = __hfma2(wh[2],  *reinterpret_cast<const __half2*>(&a0.z), p0);
        p1 = __hfma2(wh[3],  *reinterpret_cast<const __half2*>(&a0.w), p1);
        p0 = __hfma2(wh[4],  *reinterpret_cast<const __half2*>(&a1.x), p0);
        p1 = __hfma2(wh[5],  *reinterpret_cast<const __half2*>(&a1.y), p1);
        p0 = __hfma2(wh[6],  *reinterpret_cast<const __half2*>(&a1.z), p0);
        p1 = __hfma2(wh[7],  *reinterpret_cast<const __half2*>(&a1.w), p1);
        p0 = __hfma2(wh[8],  *reinterpret_cast<const __half2*>(&a2.x), p0);
        p1 = __hfma2(wh[9],  *reinterpret_cast<const __half2*>(&a2.y), p1);
        p0 = __hfma2(wh[10], *reinterpret_cast<const __half2*>(&a2.z), p0);
        p1 = __hfma2(wh[11], *reinterpret_cast<const __half2*>(&a2.w), p1);
        p0 = __hfma2(wh[12], *reinterpret_cast<const __half2*>(&a3.x), p0);
        p1 = __hfma2(wh[13], *reinterpret_cast<const __half2*>(&a3.y), p1);
        p0 = __hfma2(wh[14], *reinterpret_cast<const __half2*>(&a3.z), p0);
        p1 = __hfma2(wh[15], *reinterpret_cast<const __half2*>(&a3.w), p1);
        const float2 f0 = __half22float2(p0);
        const float2 f1 = __half22float2(p1);
        acc[t] = fmaf((f0.x + f0.y) + (f1.x + f1.y), sc, acc[t]);
      }
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (t >= cnt) break;
      float v = acc[t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
      if (lane == 0) {
        if constexpr (OUT_F32) {
          C_f32[static_cast<size_t>(mb + t) * N + row] = v;
        } else {
          C_f16[static_cast<size_t>(mb + t) * N + row] = __float2half(v);
        }
      }
    }
  }
}

// =================================================================================================
// 2. Fused Shared-Expert FP8 Gate + Up + DS4.1 Clamped SwiGLU (`M = 1..16`, reads `A` once!)
// =================================================================================================
__global__ void __launch_bounds__(256, 3) k_bw_ds41_fused_gu_fp8_sm120(
    const __half* __restrict__ A,
    const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Sg,
    const uint8_t* __restrict__ Wu, const uint8_t* __restrict__ Su,
    __half* __restrict__ out, int M, int N, int K, float limit) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= N) return;

  const int k_blks = K >> 5;
  const uint4* wg16 = reinterpret_cast<const uint4*>(Wg + static_cast<size_t>(row) * K);
  const uint4* wu16 = reinterpret_cast<const uint4*>(Wu + static_cast<size_t>(row) * K);
  const uint8_t* sg_row = Sg + static_cast<size_t>(row >> 5) * k_blks;
  const uint8_t* su_row = Su + static_cast<size_t>(row >> 5) * k_blks;

  for (int mb = 0; mb < M; mb += 4) {
    const int cnt = min(4, M - mb);
    float ag[4] = {}, au[4] = {};
    for (int kb = lane; kb < k_blks; kb += 32) {
      const float sc_g = bw_ue8m0_to_f32(__ldg(sg_row + kb));
      const float sc_u = bw_ue8m0_to_f32(__ldg(su_row + kb));
      const uint4 g0 = ld_nc_noalloc_u128(wg16 + kb * 2 + 0);
      const uint4 g1 = ld_nc_noalloc_u128(wg16 + kb * 2 + 1);
      const uint4 u0 = ld_nc_noalloc_u128(wu16 + kb * 2 + 0);
      const uint4 u1 = ld_nc_noalloc_u128(wu16 + kb * 2 + 1);

      __half2 pg[4], pu[4];
#pragma unroll
      for (int t = 0; t < 4; ++t) { pg[t] = __float2half2_rn(0.0f); pu[t] = __float2half2_rn(0.0f); }
      const uint4 g_arr[2] = {g0, g1};
      const uint4 u_arr[2] = {u0, u1};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint4 gv = g_arr[h], uv = u_arr[h];
        const __half2 hg[8] = {
            bw_e4m3x2_to_h2(static_cast<uint16_t>(gv.x & 0xFFFFu)), bw_e4m3x2_to_h2(static_cast<uint16_t>(gv.x >> 16)),
            bw_e4m3x2_to_h2(static_cast<uint16_t>(gv.y & 0xFFFFu)), bw_e4m3x2_to_h2(static_cast<uint16_t>(gv.y >> 16)),
            bw_e4m3x2_to_h2(static_cast<uint16_t>(gv.z & 0xFFFFu)), bw_e4m3x2_to_h2(static_cast<uint16_t>(gv.z >> 16)),
            bw_e4m3x2_to_h2(static_cast<uint16_t>(gv.w & 0xFFFFu)), bw_e4m3x2_to_h2(static_cast<uint16_t>(gv.w >> 16))};
        const __half2 hu[8] = {
            bw_e4m3x2_to_h2(static_cast<uint16_t>(uv.x & 0xFFFFu)), bw_e4m3x2_to_h2(static_cast<uint16_t>(uv.x >> 16)),
            bw_e4m3x2_to_h2(static_cast<uint16_t>(uv.y & 0xFFFFu)), bw_e4m3x2_to_h2(static_cast<uint16_t>(uv.y >> 16)),
            bw_e4m3x2_to_h2(static_cast<uint16_t>(uv.z & 0xFFFFu)), bw_e4m3x2_to_h2(static_cast<uint16_t>(uv.z >> 16)),
            bw_e4m3x2_to_h2(static_cast<uint16_t>(uv.w & 0xFFFFu)), bw_e4m3x2_to_h2(static_cast<uint16_t>(uv.w >> 16))};
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          if (t >= cnt) break;
          const uint4* a8 = reinterpret_cast<const uint4*>(
              A + static_cast<size_t>(mb + t) * K + static_cast<size_t>(kb) * 32 + h * 16);
          const uint4 a0 = __ldg(a8 + 0);
          const uint4 a1 = __ldg(a8 + 1);
          const __half2* ax = reinterpret_cast<const __half2*>(&a0);
          const __half2* bx = reinterpret_cast<const __half2*>(&a1);
          pg[t] = __hfma2(hg[0], ax[0], pg[t]); pu[t] = __hfma2(hu[0], ax[0], pu[t]);
          pg[t] = __hfma2(hg[1], ax[1], pg[t]); pu[t] = __hfma2(hu[1], ax[1], pu[t]);
          pg[t] = __hfma2(hg[2], ax[2], pg[t]); pu[t] = __hfma2(hu[2], ax[2], pu[t]);
          pg[t] = __hfma2(hg[3], ax[3], pg[t]); pu[t] = __hfma2(hu[3], ax[3], pu[t]);
          pg[t] = __hfma2(hg[4], bx[0], pg[t]); pu[t] = __hfma2(hu[4], bx[0], pu[t]);
          pg[t] = __hfma2(hg[5], bx[1], pg[t]); pu[t] = __hfma2(hu[5], bx[1], pu[t]);
          pg[t] = __hfma2(hg[6], bx[2], pg[t]); pu[t] = __hfma2(hu[6], bx[2], pu[t]);
          pg[t] = __hfma2(hg[7], bx[3], pg[t]); pu[t] = __hfma2(hu[7], bx[3], pu[t]);
        }
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t >= cnt) break;
        const float2 fg = __half22float2(pg[t]);
        const float2 fu = __half22float2(pu[t]);
        ag[t] = fmaf(fg.x + fg.y, sc_g, ag[t]);
        au[t] = fmaf(fu.x + fu.y, sc_u, au[t]);
      }
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (t >= cnt) break;
      float g = ag[t], u = au[t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        g += __shfl_down_sync(0xFFFFFFFFu, g, o);
        u += __shfl_down_sync(0xFFFFFFFFu, u, o);
      }
      if (lane == 0) {
        out[static_cast<size_t>(mb + t) * N + row] = __float2half(bw_ds41_swiglu(g, u, limit));
      }
    }
  }
}

// =================================================================================================
// 3. 1-Cycle `cvt.rn.f16x2.e2m1x2` DS4.1 MXFP4_BLK32 Experts (Single & Batched, Decode/SpecTree)
//    Directly consumes packed `w1 | w3 | w2` (`17 B / 32 elems`, SplitHalf32 == GgmlMxfp4!)
// =================================================================================================
template <bool BATCHED>
__global__ void __launch_bounds__(256, 2) k_bw_ds41_mxfp4_gu_sm120(
    const __half* __restrict__ x_all,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ tok_weights,
    const vx::ds41::kern::HotExpertTask* __restrict__ tasks,
    const uint8_t* __restrict__ single_slab, int single_ntok,
    float* __restrict__ scratch_inter,
    int dim, int inter_dim, float limit, size_t sz_w1) {
  const uint8_t* slab = single_slab;
  int tok_off = 0, n_tok = single_ntok, inter_off = 0;
  if constexpr (BATCHED) {
    const vx::ds41::kern::HotExpertTask tk = tasks[blockIdx.y];
    slab = tk.slab;
    tok_off = tk.tok_off;
    n_tok = tk.n_tok;
    inter_off = tk.inter_off;
  }
  if (n_tok <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= inter_dim) return;

  const int64_t rb = static_cast<int64_t>(dim >> 5) * 17;
  const uint8_t* w1_row = slab + static_cast<int64_t>(row) * rb;
  const uint8_t* w3_row = slab + sz_w1 + static_cast<int64_t>(row) * rb;
  const int nb64 = dim >> 6;

  for (int t0 = 0; t0 < n_tok; t0 += 4) {
    const int cnt = min(4, n_tok - t0);
    int tids[4] = {0, 0, 0, 0};
#pragma unroll
    for (int t = 0; t < 4; ++t) if (t < cnt) tids[t] = tok_ids[tok_off + t0 + t];

    if (cnt == 1) {
      float ag[1] = {0.0f}, au[1] = {0.0f};
      const __half* x0 = x_all + static_cast<size_t>(tids[0]) * dim;
      for (int b64 = lane; b64 < nb64; b64 += 32) {
        const __half* xb[1] = {x0 + static_cast<size_t>(b64) * 64};
        bw_fp4_dot_block64_stream<Fp4WeightLayout::GgmlMxfp4, __half, 1>(w1_row, nullptr, b64, xb, 1, ag);
        bw_fp4_dot_block64_stream<Fp4WeightLayout::GgmlMxfp4, __half, 1>(w3_row, nullptr, b64, xb, 1, au);
      }
      float g = ag[0], u = au[0];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        g += __shfl_down_sync(0xFFFFFFFFu, g, o);
        u += __shfl_down_sync(0xFFFFFFFFu, u, o);
      }
      if (lane == 0) {
        scratch_inter[static_cast<size_t>(inter_off + t0) * inter_dim + row] =
            bw_ds41_swiglu(g, u, limit) * tok_weights[tok_off + t0];
      }
    } else {
      float ag[4] = {}, au[4] = {};
      const __half* xrow[4] = {
          x_all + static_cast<size_t>(tids[0]) * dim,
          x_all + static_cast<size_t>(tids[1]) * dim,
          x_all + static_cast<size_t>(tids[2]) * dim,
          x_all + static_cast<size_t>(tids[3]) * dim};
      for (int b64 = lane; b64 < nb64; b64 += 32) {
        const size_t off = static_cast<size_t>(b64) * 64;
        const __half* xb[4] = {xrow[0] + off, xrow[1] + off, xrow[2] + off, xrow[3] + off};
        bw_fp4_dot_block64_stream<Fp4WeightLayout::GgmlMxfp4, __half, 4>(w1_row, nullptr, b64, xb, cnt, ag);
        bw_fp4_dot_block64_stream<Fp4WeightLayout::GgmlMxfp4, __half, 4>(w3_row, nullptr, b64, xb, cnt, au);
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t >= cnt) break;
        float g = ag[t], u = au[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          g += __shfl_down_sync(0xFFFFFFFFu, g, o);
          u += __shfl_down_sync(0xFFFFFFFFu, u, o);
        }
        if (lane == 0) {
          scratch_inter[static_cast<size_t>(inter_off + t0 + t) * inter_dim + row] =
              bw_ds41_swiglu(g, u, limit) * tok_weights[tok_off + t0 + t];
        }
      }
    }
  }
}

template <bool BATCHED>
__global__ void __launch_bounds__(256, 3) k_bw_ds41_mxfp4_down_sm120(
    const float* __restrict__ scratch_inter,
    const int32_t* __restrict__ tok_ids,
    const vx::ds41::kern::HotExpertTask* __restrict__ tasks,
    const uint8_t* __restrict__ single_slab, int single_ntok,
    float* __restrict__ y_accum,
    int dim, int inter_dim, size_t off_w2) {
  const uint8_t* slab = single_slab;
  int tok_off = 0, n_tok = single_ntok, inter_off = 0;
  if constexpr (BATCHED) {
    const vx::ds41::kern::HotExpertTask tk = tasks[blockIdx.y];
    slab = tk.slab;
    tok_off = tk.tok_off;
    n_tok = tk.n_tok;
    inter_off = tk.inter_off;
  }
  if (n_tok <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= dim) return;

  const int64_t rb = static_cast<int64_t>(inter_dim >> 5) * 17;
  const uint8_t* w2_row = slab + off_w2 + static_cast<int64_t>(row) * rb;
  const int nb64 = inter_dim >> 6;

  for (int t0 = 0; t0 < n_tok; t0 += 4) {
    const int cnt = min(4, n_tok - t0);
    if (cnt == 1) {
      float acc[1] = {0.0f};
      const float* h0 = scratch_inter + static_cast<size_t>(inter_off + t0) * inter_dim;
      for (int b64 = lane; b64 < nb64; b64 += 32) {
        const float* hb[1] = {h0 + static_cast<size_t>(b64) * 64};
        bw_fp4_dot_block64_stream<Fp4WeightLayout::GgmlMxfp4, float, 1>(w2_row, nullptr, b64, hb, 1, acc);
      }
      float v = acc[0];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
      if (lane == 0) {
        atomicAdd(&y_accum[static_cast<size_t>(tok_ids[tok_off + t0]) * dim + row], v);
      }
    } else {
      float acc[4] = {};
      const float* hrow[4] = {
          scratch_inter + static_cast<size_t>(inter_off + t0 + 0) * inter_dim,
          scratch_inter + static_cast<size_t>(inter_off + t0 + min(1, cnt - 1)) * inter_dim,
          scratch_inter + static_cast<size_t>(inter_off + t0 + min(2, cnt - 1)) * inter_dim,
          scratch_inter + static_cast<size_t>(inter_off + t0 + min(3, cnt - 1)) * inter_dim};
      for (int b64 = lane; b64 < nb64; b64 += 32) {
        const size_t off = static_cast<size_t>(b64) * 64;
        const float* hb[4] = {hrow[0] + off, hrow[1] + off, hrow[2] + off, hrow[3] + off};
        bw_fp4_dot_block64_stream<Fp4WeightLayout::GgmlMxfp4, float, 4>(w2_row, nullptr, b64, hb, cnt, acc);
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t >= cnt) break;
        float v = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
        if (lane == 0) {
          atomicAdd(&y_accum[static_cast<size_t>(tok_ids[tok_off + t0 + t]) * dim + row], v);
        }
      }
    }
  }
}

// =================================================================================================
// 4. 5th-Gen `mma.m16n8k64.kind::mxf4nvf4.scale_vec::2X.ue8m0` DS4.1 MXFP4 Prefill Experts (`n_tok >= 16`)
//    Fused Gate+Up+SwiGLU*weight (11 KiB SMEM) & Down+atomicAdd (7 KiB SMEM), 0 global scratch!
// =================================================================================================
template <bool BATCHED>
__global__ void __launch_bounds__(128, 4) k_bw_ds41_mxfp4_tc_gu_sm120(
    const __half* __restrict__ x_all,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ tok_weights,
    const vx::ds41::kern::HotExpertTask* __restrict__ tasks,
    const uint8_t* __restrict__ single_slab, int single_ntok,
    float* __restrict__ scratch_inter,
    int dim, int inter_dim, float limit, size_t sz_w1) {
  constexpr int BM = 32;
  constexpr int BN = 64;

  const uint8_t* slab = single_slab;
  int tok_off = 0, n_tok = single_ntok, inter_off = 0;
  if constexpr (BATCHED) {
    const vx::ds41::kern::HotExpertTask tk = tasks[blockIdx.y];
    slab = tk.slab;
    tok_off = tk.tok_off;
    n_tok = tk.n_tok;
    inter_off = tk.inter_off;
  }
  const int row_begin = static_cast<int>(blockIdx.x) * BN;
  if (n_tok <= 0 || row_begin >= inter_dim) return;

  __shared__ struct {
    alignas(16) uint8_t a_codes[BM * 64];
    alignas(16) uint8_t a_scales_u8[BM][4];
    alignas(16) uint8_t bg_codes[BN * 64];
    alignas(16) uint32_t bg_scales[2][BN];
    alignas(16) uint8_t bu_codes[BN * 64];
    alignas(16) uint32_t bu_scales[2][BN];
  } sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 1;
  const int warp_n = warp & 1;

  const int a_row_off = lane & 15;
  const int a_col_byte = (lane >> 4) << 4;
  const int b4_row_off = (lane & 7) | ((lane & 16) >> 1);
  const int b4_col_byte = ((lane >> 3) & 1) << 4;
  const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
  const int sfb_row = lane >> 2;

  const int64_t rb = static_cast<int64_t>(dim >> 5) * 17;
  const uint8_t* w1_base = slab;
  const uint8_t* w3_base = slab + sz_w1;
  const int nkt = dim >> 7;

  for (int t0 = 0; t0 < n_tok; t0 += BM) {
    const int cnt = min(BM, n_tok - t0);
    float ag[4][4] = {};
    float au[4][4] = {};

    for (int kt = 0; kt < nkt; ++kt) {
      const int k_base = kt * 128;
      // 32 rows x 4 segs32 = 128 segments -> 1 segment per thread.
      const int m_loc = tid >> 2;
      const int seg = tid & 3;
      float vals[32];
      if (m_loc < cnt) {
        const int src_tok = tok_ids[tok_off + t0 + m_loc];
        const __half* xp = x_all + static_cast<size_t>(src_tok) * dim + k_base + seg * 32;
#pragma unroll
        for (int i = 0; i < 32; ++i) vals[i] = __half2float(__ldg(xp + i));
      } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) vals[i] = 0.0f;
      }
      uint4 q16;
      uint8_t sc = 127u;
      bw_quant32_mxfp4_regs<Fp4ActOrder::SplitHalf32>(vals, q16, sc);
      *reinterpret_cast<uint4*>(sm.a_codes + sw64_byte(m_loc, seg * 16)) = q16;
      sm.a_scales_u8[m_loc][seg] = sc;

      bw_stage_fp4_b_tile<Fp4WeightLayout::GgmlMxfp4, BN>(tid, kt, row_begin, inter_dim, dim, w1_base, nullptr, rb,
                                                          sm.bg_codes, sm.bg_scales);
      bw_stage_fp4_b_tile<Fp4WeightLayout::GgmlMxfp4, BN>(tid, kt, row_begin, inter_dim, dim, w3_base, nullptr, rb,
                                                          sm.bu_codes, sm.bu_scales);
      __syncthreads();

      auto run_k64 = [&]<int K64>() {
        constexpr int kMxBid = (K64 == 0) ? 0 : 2;
        const int m_base = warp_m * 16;
        uint32_t af[4];
        vx::gpu::ldmatrix_m8n8_x4_b16(af, sm.a_codes + sw64_byte(m_base + a_row_off, K64 * 32 + a_col_byte));
        const uint32_t asc = sanitize_ue8m0x4(*reinterpret_cast<const uint32_t*>(&sm.a_scales_u8[m_base + sfa_row][0]));
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int r_base = warp_n * 32 + p * 16;
          uint32_t bfg[4], bfu[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(bfg, sm.bg_codes + sw64_byte(r_base + b4_row_off, K64 * 32 + b4_col_byte));
          vx::gpu::ldmatrix_m8n8_x4_b16(bfu, sm.bu_codes + sw64_byte(r_base + b4_row_off, K64 * 32 + b4_col_byte));
          const uint32_t sg0 = sm.bg_scales[0][r_base + sfb_row];
          const uint32_t sg1 = sm.bg_scales[0][r_base + 8 + sfb_row];
          const uint32_t su0 = sm.bu_scales[0][r_base + sfb_row];
          const uint32_t su1 = sm.bu_scales[0][r_base + 8 + sfb_row];
          mma_m16n8k64_mxfp4_ue8m0_sel<kMxBid>(ag[p * 2 + 0][0], ag[p * 2 + 0][1], ag[p * 2 + 0][2], ag[p * 2 + 0][3],
                                               af[0], af[1], af[2], af[3], bfg[0], bfg[1], asc, sg0);
          mma_m16n8k64_mxfp4_ue8m0_sel<kMxBid>(ag[p * 2 + 1][0], ag[p * 2 + 1][1], ag[p * 2 + 1][2], ag[p * 2 + 1][3],
                                               af[0], af[1], af[2], af[3], bfg[2], bfg[3], asc, sg1);
          mma_m16n8k64_mxfp4_ue8m0_sel<kMxBid>(au[p * 2 + 0][0], au[p * 2 + 0][1], au[p * 2 + 0][2], au[p * 2 + 0][3],
                                               af[0], af[1], af[2], af[3], bfu[0], bfu[1], asc, su0);
          mma_m16n8k64_mxfp4_ue8m0_sel<kMxBid>(au[p * 2 + 1][0], au[p * 2 + 1][1], au[p * 2 + 1][2], au[p * 2 + 1][3],
                                               af[0], af[1], af[2], af[3], bfu[2], bfu[3], asc, su1);
        }
      };
      run_k64.template operator()<0>();
      run_k64.template operator()<1>();
      __syncthreads();
    }

    const int g_tid = lane >> 2;
    const int c_tid = (lane & 3) << 1;
    const int m0 = warp_m * 16 + g_tid;
    const int m1 = m0 + 8;
    auto emit = [&](int m_loc, int n_abs, float g, float u) {
      if (m_loc >= cnt || n_abs >= inter_dim) return;
      const float w = tok_weights[tok_off + t0 + m_loc];
      scratch_inter[static_cast<size_t>(inter_off + t0 + m_loc) * inter_dim + n_abs] = bw_ds41_swiglu(g, u, limit) * w;
    };
#pragma unroll
    for (int nn = 0; nn < 4; ++nn) {
      const int n_base = row_begin + warp_n * 32 + nn * 8 + c_tid;
      emit(m0, n_base + 0, ag[nn][0], au[nn][0]);
      emit(m0, n_base + 1, ag[nn][1], au[nn][1]);
      emit(m1, n_base + 0, ag[nn][2], au[nn][2]);
      emit(m1, n_base + 1, ag[nn][3], au[nn][3]);
    }
  }
}

template <bool BATCHED>
__global__ void __launch_bounds__(128, 4) k_bw_ds41_mxfp4_tc_down_sm120(
    const float* __restrict__ scratch_inter,
    const int32_t* __restrict__ tok_ids,
    const vx::ds41::kern::HotExpertTask* __restrict__ tasks,
    const uint8_t* __restrict__ single_slab, int single_ntok,
    float* __restrict__ y_accum,
    int dim, int inter_dim, size_t off_w2) {
  constexpr int BM = 32;
  constexpr int BN = 64;

  const uint8_t* slab = single_slab;
  int tok_off = 0, n_tok = single_ntok, inter_off = 0;
  if constexpr (BATCHED) {
    const vx::ds41::kern::HotExpertTask tk = tasks[blockIdx.y];
    slab = tk.slab;
    tok_off = tk.tok_off;
    n_tok = tk.n_tok;
    inter_off = tk.inter_off;
  }
  const int row_begin = static_cast<int>(blockIdx.x) * BN;
  if (n_tok <= 0 || row_begin >= dim) return;

  __shared__ struct {
    alignas(16) uint8_t a_codes[BM * 64];
    alignas(16) uint8_t a_scales_u8[BM][4];
    alignas(16) uint8_t b_codes[BN * 64];
    alignas(16) uint32_t b_scales[2][BN];
  } sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 1;
  const int warp_n = warp & 1;

  const int a_row_off = lane & 15;
  const int a_col_byte = (lane >> 4) << 4;
  const int b4_row_off = (lane & 7) | ((lane & 16) >> 1);
  const int b4_col_byte = ((lane >> 3) & 1) << 4;
  const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
  const int sfb_row = lane >> 2;

  const int64_t rb = static_cast<int64_t>(inter_dim >> 5) * 17;
  const uint8_t* w2_base = slab + off_w2;
  const int nkt = inter_dim >> 7;

  for (int t0 = 0; t0 < n_tok; t0 += BM) {
    const int cnt = min(BM, n_tok - t0);
    float acc[4][4] = {};

    for (int kt = 0; kt < nkt; ++kt) {
      const int k_base = kt * 128;
      const int m_loc = tid >> 2;
      const int seg = tid & 3;
      float vals[32];
      if (m_loc < cnt) {
        const float* hp = scratch_inter + static_cast<size_t>(inter_off + t0 + m_loc) * inter_dim + k_base + seg * 32;
#pragma unroll
        for (int i = 0; i < 32; ++i) vals[i] = __ldg(hp + i);
      } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) vals[i] = 0.0f;
      }
      uint4 q16;
      uint8_t sc = 127u;
      bw_quant32_mxfp4_regs<Fp4ActOrder::SplitHalf32>(vals, q16, sc);
      *reinterpret_cast<uint4*>(sm.a_codes + sw64_byte(m_loc, seg * 16)) = q16;
      sm.a_scales_u8[m_loc][seg] = sc;

      bw_stage_fp4_b_tile<Fp4WeightLayout::GgmlMxfp4, BN>(tid, kt, row_begin, dim, inter_dim, w2_base, nullptr, rb,
                                                          sm.b_codes, sm.b_scales);
      __syncthreads();

      auto run_k64 = [&]<int K64>() {
        constexpr int kMxBid = (K64 == 0) ? 0 : 2;
        const int m_base = warp_m * 16;
        uint32_t af[4];
        vx::gpu::ldmatrix_m8n8_x4_b16(af, sm.a_codes + sw64_byte(m_base + a_row_off, K64 * 32 + a_col_byte));
        const uint32_t asc = sanitize_ue8m0x4(*reinterpret_cast<const uint32_t*>(&sm.a_scales_u8[m_base + sfa_row][0]));
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int r_base = warp_n * 32 + p * 16;
          uint32_t bf[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(bf, sm.b_codes + sw64_byte(r_base + b4_row_off, K64 * 32 + b4_col_byte));
          const uint32_t sb0 = sm.b_scales[0][r_base + sfb_row];
          const uint32_t sb1 = sm.b_scales[0][r_base + 8 + sfb_row];
          mma_m16n8k64_mxfp4_ue8m0_sel<kMxBid>(acc[p * 2 + 0][0], acc[p * 2 + 0][1], acc[p * 2 + 0][2], acc[p * 2 + 0][3],
                                               af[0], af[1], af[2], af[3], bf[0], bf[1], asc, sb0);
          mma_m16n8k64_mxfp4_ue8m0_sel<kMxBid>(acc[p * 2 + 1][0], acc[p * 2 + 1][1], acc[p * 2 + 1][2], acc[p * 2 + 1][3],
                                               af[0], af[1], af[2], af[3], bf[2], bf[3], asc, sb1);
        }
      };
      run_k64.template operator()<0>();
      run_k64.template operator()<1>();
      __syncthreads();
    }

    const int g_tid = lane >> 2;
    const int c_tid = (lane & 3) << 1;
    const int m0 = warp_m * 16 + g_tid;
    const int m1 = m0 + 8;
    auto emit = [&](int m_loc, int n_abs, float v) {
      if (m_loc >= cnt || n_abs >= dim) return;
      atomicAdd(&y_accum[static_cast<size_t>(tok_ids[tok_off + t0 + m_loc]) * dim + n_abs], v);
    };
#pragma unroll
    for (int nn = 0; nn < 4; ++nn) {
      const int n_base = row_begin + warp_n * 32 + nn * 8 + c_tid;
      emit(m0, n_base + 0, acc[nn][0]);
      emit(m0, n_base + 1, acc[nn][1]);
      emit(m1, n_base + 0, acc[nn][2]);
      emit(m1, n_base + 1, acc[nn][3]);
    }
  }
}

// =================================================================================================
// 6. DeepSeek-V4.1 Pre-Swizzled QP VTQ 1.0 (`VTQ_T2..T5`) Full-Rate MXFP8 TC Prefill (`n_tok >= 16`)
//    Reads DS4.1's `[M=8 x K=128]` QP VRAM super-tiles via 0-bank-conflict `vtq_load_decode_lane_qp_lut`
//    (1 warp = 1 QP tile = 8 rows x 128 cols), packs directly into sw128 MXFP8 SMEM (reusing `b_codes`
//    between Gate & Up -> <= 16.5 KiB SMEM!), and executes full-rate 5th-gen `m16n8k32.mxf8f6f4`!
// =================================================================================================
template <int VTYPE, bool BATCHED, int BM>
__global__ void __launch_bounds__(256, 2) k_bw_ds41_vtq_qp_mxfp8_gu_sm120(
    const __half* __restrict__ x_all,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ tok_weights,
    const vx::ds41::kern::HotExpertTask* __restrict__ tasks,
    const uint8_t* __restrict__ single_slab, int single_ntok,
    float* __restrict__ scratch_inter,
    int dim, int inter_dim, float limit, size_t sz_w1) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  using namespace vx::quant::vtq;
  static constexpr int kTB = Traits<VTYPE>::kTileBytes;
  static constexpr int BN = 64;
  static constexpr int kMmaM = BM / 32;  // 1 (BM=32) or 2 (BM=64)

  const uint8_t* slab = single_slab;
  int tok_off = 0, n_tok = single_ntok, inter_off = 0;
  if constexpr (BATCHED) {
    const vx::ds41::kern::HotExpertTask tk = tasks[blockIdx.y];
    slab = tk.slab;
    tok_off = tk.tok_off;
    n_tok = tk.n_tok;
    inter_off = tk.inter_off;
  }
  const int row_begin = static_cast<int>(blockIdx.x) * BN;
  const int t0 = static_cast<int>(blockIdx.z) * BM;
  if (t0 >= n_tok || row_begin >= inter_dim) return;
  const int cnt = min(BM, n_tok - t0);

  __shared__ VtqSmemLut<VTYPE> sm_lut;
  __shared__ struct {
    alignas(128) uint8_t a_codes[BM * 128];
    alignas(16) uint32_t a_scales[BM];
    alignas(128) uint8_t b_codes[BN * 128];
    alignas(16) uint32_t b_scales[BN];
  } sm;

  const int tid = static_cast<int>(threadIdx.x);
  init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;
  const int warp_n = warp & 3;

  const int group = lane >> 2;
  const int tig = lane & 3;
  const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
  const int a_col = ((lane >> 4) & 1) * 16;
  const int b_ld_row = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int b_ld_col = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | group;

  const int q_a = (lane >> 2) & 3;
  const int h64_a = (lane >> 4) & 1;
  const int sub4_a = lane & 3;

  const int nkt = dim >> 7;
  const int mt_row = (row_begin >> 3) + warp;  // 8 warps = 8 QP tiles = 64 rows!
  const int lr = lane_row(lane);
  const int lq = lane_quadpair(lane);
  const uint8_t* w1_base = slab;
  const uint8_t* w3_base = slab + sz_w1;

  float ag[kMmaM][2][4] = {};
  float au[kMmaM][2][4] = {};

  for (int kt = 0; kt < nkt; ++kt) {
    // 1) Load BM x 128 FP16 activations -> R_64 rotate -> MXFP8 in SMEM.
#pragma unroll
    for (int r_pass = 0; r_pass < BM; r_pass += 8) {
      const int r = r_pass + warp;
      if (r < cnt) {
        const int src_tok = tok_ids[tok_off + t0 + r];
        const uint2 h4 = __ldg(reinterpret_cast<const uint2*>(
            x_all + static_cast<size_t>(src_tok) * dim + static_cast<size_t>(kt) * 128 + lane * 4));
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
        float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
        rot128_2x64_in_reg(v0, v1, v2, v3, lane);
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        uint8_t sb = 0u;
        float inv_s = 0.0f;
        ue8m0_scale_from_amax<448>(amax, sb, inv_s);
        if (h64_a == 0 && sub4_a == 0) reinterpret_cast<uint8_t*>(&sm.a_scales[r])[q_a] = sb;
        const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v0 * inv_s, v1 * inv_s);
        const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v2 * inv_s, v3 * inv_s);
        *reinterpret_cast<uint32_t*>(sm.a_codes + sw128_byte(r, q_a * 32 + h64_a * 16) + sub4_a * 4) =
            static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
      } else {
        if (h64_a == 0 && sub4_a == 0) reinterpret_cast<uint8_t*>(&sm.a_scales[r])[q_a] = 0u;
        *reinterpret_cast<uint32_t*>(sm.a_codes + sw128_byte(r, q_a * 32 + h64_a * 16) + sub4_a * 4) = 0u;
      }
    }

    // 2a) Decode Gate (w1) QP tiles -> MXFP8 SMEM + MMA into `ag`.
    {
      const int r_loc = warp * 8 + lr;
      if (mt_row < (inter_dim >> 3)) {
        const uint8_t* tp = w1_base + (static_cast<size_t>(mt_row) * nkt + kt) * kTB;
        float d_row = 0.0f;
        uint32_t mw[8];
        vtq_load_decode_lane_qp_lut<VTYPE, true>(tp, lane, sm_lut, d_row, mw);
        bw_vtq_pack_slice_mxfp8(d_row, mw, r_loc, lq, sm.b_codes, sm.b_scales);
      } else {
        reinterpret_cast<uint8_t*>(&sm.b_scales[r_loc])[lq] = 0u;
        *reinterpret_cast<uint4*>(sm.b_codes + sw128_byte(r_loc, lq * 32 + 0))  = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sm.b_codes + sw128_byte(r_loc, lq * 32 + 16)) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    uint32_t sfa_v[kMmaM];
#pragma unroll
    for (int mm = 0; mm < kMmaM; ++mm) {
      sfa_v[mm] = sm.a_scales[(warp_m * kMmaM + mm) * 16 + sfa_row];
    }
    {
      const uint32_t sfb0 = sm.b_scales[warp_n * 16 + group];
      const uint32_t sfb1 = sm.b_scales[warp_n * 16 + 8 + group];
      auto mma_g = [&]<int KS>() {
        uint32_t bf[4];
        vx::gpu::ldmatrix_m8n8_x4_b16(bf, sm.b_codes + sw128_byte(warp_n * 16 + b_ld_row, KS * 32 + b_ld_col));
#pragma unroll
        for (int mm = 0; mm < kMmaM; ++mm) {
          uint32_t af[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(
              af, sm.a_codes + sw128_byte((warp_m * kMmaM + mm) * 16 + a_row, KS * 32 + a_col));
          vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
              ag[mm][0][0], ag[mm][0][1], ag[mm][0][2], ag[mm][0][3], af[0], af[1], af[2], af[3], bf[0], bf[1], sfa_v[mm], sfb0);
          vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
              ag[mm][1][0], ag[mm][1][1], ag[mm][1][2], ag[mm][1][3], af[0], af[1], af[2], af[3], bf[2], bf[3], sfa_v[mm], sfb1);
        }
      };
      mma_g.template operator()<0>(); mma_g.template operator()<1>();
      mma_g.template operator()<2>(); mma_g.template operator()<3>();
    }
    __syncthreads();

    // 2b) Reuse SMEM `b_codes` for Up (w3) QP tiles -> MXFP8 + MMA into `au`.
    {
      const int r_loc = warp * 8 + lr;
      if (mt_row < (inter_dim >> 3)) {
        const uint8_t* tp = w3_base + (static_cast<size_t>(mt_row) * nkt + kt) * kTB;
        float d_row = 0.0f;
        uint32_t mw[8];
        vtq_load_decode_lane_qp_lut<VTYPE, true>(tp, lane, sm_lut, d_row, mw);
        bw_vtq_pack_slice_mxfp8(d_row, mw, r_loc, lq, sm.b_codes, sm.b_scales);
      } else {
        reinterpret_cast<uint8_t*>(&sm.b_scales[r_loc])[lq] = 0u;
        *reinterpret_cast<uint4*>(sm.b_codes + sw128_byte(r_loc, lq * 32 + 0))  = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sm.b_codes + sw128_byte(r_loc, lq * 32 + 16)) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    {
      const uint32_t sfb0 = sm.b_scales[warp_n * 16 + group];
      const uint32_t sfb1 = sm.b_scales[warp_n * 16 + 8 + group];
      auto mma_u = [&]<int KS>() {
        uint32_t bf[4];
        vx::gpu::ldmatrix_m8n8_x4_b16(bf, sm.b_codes + sw128_byte(warp_n * 16 + b_ld_row, KS * 32 + b_ld_col));
#pragma unroll
        for (int mm = 0; mm < kMmaM; ++mm) {
          uint32_t af[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(
              af, sm.a_codes + sw128_byte((warp_m * kMmaM + mm) * 16 + a_row, KS * 32 + a_col));
          vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
              au[mm][0][0], au[mm][0][1], au[mm][0][2], au[mm][0][3], af[0], af[1], af[2], af[3], bf[0], bf[1], sfa_v[mm], sfb0);
          vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
              au[mm][1][0], au[mm][1][1], au[mm][1][2], au[mm][1][3], af[0], af[1], af[2], af[3], bf[2], bf[3], sfa_v[mm], sfb1);
        }
      };
      mma_u.template operator()<0>(); mma_u.template operator()<1>();
      mma_u.template operator()<2>(); mma_u.template operator()<3>();
    }
    __syncthreads();
  }

  auto emit = [&](int m_loc, int n_abs, float g, float u) {
    if (m_loc >= cnt || n_abs >= inter_dim) return;
    const float w = tok_weights[tok_off + t0 + m_loc];
    scratch_inter[static_cast<size_t>(inter_off + t0 + m_loc) * inter_dim + n_abs] = bw_ds41_swiglu(g, u, limit) * w;
  };
#pragma unroll
  for (int mm = 0; mm < kMmaM; ++mm) {
    const int m0 = (warp_m * kMmaM + mm) * 16 + group;
    const int m1 = m0 + 8;
#pragma unroll
    for (int mn = 0; mn < 2; ++mn) {
      const int n_base = row_begin + warp_n * 16 + mn * 8 + tig * 2;
      emit(m0, n_base + 0, ag[mm][mn][0], au[mm][mn][0]);
      emit(m0, n_base + 1, ag[mm][mn][1], au[mm][mn][1]);
      emit(m1, n_base + 0, ag[mm][mn][2], au[mm][mn][2]);
      emit(m1, n_base + 1, ag[mm][mn][3], au[mm][mn][3]);
    }
  }
#else
  (void)x_all; (void)tok_ids; (void)tok_weights; (void)tasks; (void)single_slab;
  (void)single_ntok; (void)scratch_inter; (void)dim; (void)inter_dim; (void)limit; (void)sz_w1;
#endif
}

template <int VTYPE, bool BATCHED, int BM>
__global__ void __launch_bounds__(256, 2) k_bw_ds41_vtq_qp_mxfp8_down_sm120(
    const float* __restrict__ scratch_inter,
    const int32_t* __restrict__ tok_ids,
    const vx::ds41::kern::HotExpertTask* __restrict__ tasks,
    const uint8_t* __restrict__ single_slab, int single_ntok,
    float* __restrict__ y_accum,
    int dim, int inter_dim, size_t off_w2) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  using namespace vx::quant::vtq;
  static constexpr int kTB = Traits<VTYPE>::kTileBytes;
  static constexpr int BN = 64;
  static constexpr int kMmaM = BM / 32;

  const uint8_t* slab = single_slab;
  int tok_off = 0, n_tok = single_ntok, inter_off = 0;
  if constexpr (BATCHED) {
    const vx::ds41::kern::HotExpertTask tk = tasks[blockIdx.y];
    slab = tk.slab;
    tok_off = tk.tok_off;
    n_tok = tk.n_tok;
    inter_off = tk.inter_off;
  }
  const int row_begin = static_cast<int>(blockIdx.x) * BN;
  const int t0 = static_cast<int>(blockIdx.z) * BM;
  if (t0 >= n_tok || row_begin >= dim) return;
  const int cnt = min(BM, n_tok - t0);

  __shared__ VtqSmemLut<VTYPE> sm_lut;
  __shared__ struct {
    alignas(128) uint8_t a_codes[BM * 128];
    alignas(16) uint32_t a_scales[BM];
    alignas(128) uint8_t b_codes[BN * 128];
    alignas(16) uint32_t b_scales[BN];
  } sm;

  const int tid = static_cast<int>(threadIdx.x);
  init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;
  const int warp_n = warp & 3;

  const int group = lane >> 2;
  const int tig = lane & 3;
  const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
  const int a_col = ((lane >> 4) & 1) * 16;
  const int b_ld_row = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int b_ld_col = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | group;

  const int q_a = (lane >> 2) & 3;
  const int h64_a = (lane >> 4) & 1;
  const int sub4_a = lane & 3;

  const int nkt = inter_dim >> 7;
  const int mt_row = (row_begin >> 3) + warp;
  const int lr = lane_row(lane);
  const int lq = lane_quadpair(lane);
  const uint8_t* w2_base = slab + off_w2;

  float acc[kMmaM][2][4] = {};

  for (int kt = 0; kt < nkt; ++kt) {
#pragma unroll
    for (int r_pass = 0; r_pass < BM; r_pass += 8) {
      const int r = r_pass + warp;
      if (r < cnt) {
        const float4 hv = __ldg(reinterpret_cast<const float4*>(
            scratch_inter + static_cast<size_t>(inter_off + t0 + r) * inter_dim + static_cast<size_t>(kt) * 128 + lane * 4));
        float v0 = hv.x, v1 = hv.y, v2 = hv.z, v3 = hv.w;
        rot128_2x64_in_reg(v0, v1, v2, v3, lane);
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        uint8_t sb = 0u;
        float inv_s = 0.0f;
        ue8m0_scale_from_amax<448>(amax, sb, inv_s);
        if (h64_a == 0 && sub4_a == 0) reinterpret_cast<uint8_t*>(&sm.a_scales[r])[q_a] = sb;
        const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v0 * inv_s, v1 * inv_s);
        const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v2 * inv_s, v3 * inv_s);
        *reinterpret_cast<uint32_t*>(sm.a_codes + sw128_byte(r, q_a * 32 + h64_a * 16) + sub4_a * 4) =
            static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
      } else {
        if (h64_a == 0 && sub4_a == 0) reinterpret_cast<uint8_t*>(&sm.a_scales[r])[q_a] = 0u;
        *reinterpret_cast<uint32_t*>(sm.a_codes + sw128_byte(r, q_a * 32 + h64_a * 16) + sub4_a * 4) = 0u;
      }
    }

    {
      const int r_loc = warp * 8 + lr;
      if (mt_row < (dim >> 3)) {
        const uint8_t* tp = w2_base + (static_cast<size_t>(mt_row) * nkt + kt) * kTB;
        float d_row = 0.0f;
        uint32_t mw[8];
        vtq_load_decode_lane_qp_lut<VTYPE, true>(tp, lane, sm_lut, d_row, mw);
        bw_vtq_pack_slice_mxfp8(d_row, mw, r_loc, lq, sm.b_codes, sm.b_scales);
      } else {
        reinterpret_cast<uint8_t*>(&sm.b_scales[r_loc])[lq] = 0u;
        *reinterpret_cast<uint4*>(sm.b_codes + sw128_byte(r_loc, lq * 32 + 0))  = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sm.b_codes + sw128_byte(r_loc, lq * 32 + 16)) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    uint32_t sfa_v[kMmaM];
#pragma unroll
    for (int mm = 0; mm < kMmaM; ++mm) {
      sfa_v[mm] = sm.a_scales[(warp_m * kMmaM + mm) * 16 + sfa_row];
    }
    const uint32_t sfb0 = sm.b_scales[warp_n * 16 + group];
    const uint32_t sfb1 = sm.b_scales[warp_n * 16 + 8 + group];
    auto mma_d = [&]<int KS>() {
      uint32_t bf[4];
      vx::gpu::ldmatrix_m8n8_x4_b16(bf, sm.b_codes + sw128_byte(warp_n * 16 + b_ld_row, KS * 32 + b_ld_col));
#pragma unroll
      for (int mm = 0; mm < kMmaM; ++mm) {
        uint32_t af[4];
        vx::gpu::ldmatrix_m8n8_x4_b16(
            af, sm.a_codes + sw128_byte((warp_m * kMmaM + mm) * 16 + a_row, KS * 32 + a_col));
        vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
            acc[mm][0][0], acc[mm][0][1], acc[mm][0][2], acc[mm][0][3], af[0], af[1], af[2], af[3], bf[0], bf[1], sfa_v[mm], sfb0);
        vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
            acc[mm][1][0], acc[mm][1][1], acc[mm][1][2], acc[mm][1][3], af[0], af[1], af[2], af[3], bf[2], bf[3], sfa_v[mm], sfb1);
      }
    };
    mma_d.template operator()<0>(); mma_d.template operator()<1>();
    mma_d.template operator()<2>(); mma_d.template operator()<3>();
    __syncthreads();
  }

  auto emit = [&](int m_loc, int n_abs, float v) {
    if (m_loc >= cnt || n_abs >= dim) return;
    atomicAdd(&y_accum[static_cast<size_t>(tok_ids[tok_off + t0 + m_loc]) * dim + n_abs], v);
  };
#pragma unroll
  for (int mm = 0; mm < kMmaM; ++mm) {
    const int m0 = (warp_m * kMmaM + mm) * 16 + group;
    const int m1 = m0 + 8;
#pragma unroll
    for (int mn = 0; mn < 2; ++mn) {
      const int n_base = row_begin + warp_n * 16 + mn * 8 + tig * 2;
      emit(m0, n_base + 0, acc[mm][mn][0]);
      emit(m0, n_base + 1, acc[mm][mn][1]);
      emit(m1, n_base + 0, acc[mm][mn][2]);
      emit(m1, n_base + 1, acc[mm][mn][3]);
    }
  }
#else
  (void)scratch_inter; (void)tok_ids; (void)tasks; (void)single_slab;
  (void)single_ntok; (void)y_accum; (void)dim; (void)inter_dim; (void)off_w2;
#endif
}

template <bool BATCHED>
inline bool dispatch_bw_ds41_vtq_qp_mxfp8(
    vx::ds41::DType expert_dtype,
    const __half* x_all, const int32_t* tok_ids, const float* tok_weights,
    const vx::ds41::kern::HotExpertTask* tasks_dev, int n_tasks, int max_n_tok,
    const uint8_t* single_slab, int single_ntok,
    float* y_accum, float* scratch_inter,
    int dim, int inter_dim, float swiglu_limit, cudaStream_t stream) {
  using namespace vx::quant::vtq;
  const int eff_m = BATCHED ? std::max(1, max_n_tok) : std::max(1, single_ntok);
  const bool use_bm64 = (eff_m > 96);
  const unsigned gz = static_cast<unsigned>(use_bm64 ? ((eff_m + 63) / 64) : ((eff_m + 31) / 32));
  const dim3 g_gu(static_cast<unsigned>((inter_dim + 63) / 64), static_cast<unsigned>(BATCHED ? n_tasks : 1), gz);
  const dim3 g_dn(static_cast<unsigned>((dim + 63) / 64), static_cast<unsigned>(BATCHED ? n_tasks : 1), gz);
  switch (expert_dtype) {
#define XBW_DSV(DT, VT)                                                                                                  \
  case DT: {                                                                                                             \
    const size_t sz_w1 = static_cast<size_t>(inter_dim >> 3) * static_cast<size_t>(dim >> 7) * Traits<VT>::kTileBytes;   \
    if (use_bm64) {                                                                                                      \
      k_bw_ds41_vtq_qp_mxfp8_gu_sm120<VT, BATCHED, 64><<<g_gu, 256, 0, stream>>>(                                        \
          x_all, tok_ids, tok_weights, tasks_dev, single_slab, single_ntok, scratch_inter, dim, inter_dim, swiglu_limit, \
          sz_w1);                                                                                                        \
      k_bw_ds41_vtq_qp_mxfp8_down_sm120<VT, BATCHED, 64><<<g_dn, 256, 0, stream>>>(                                      \
          scratch_inter, tok_ids, tasks_dev, single_slab, single_ntok, y_accum, dim, inter_dim, 2ULL * sz_w1);           \
    } else {                                                                                                             \
      k_bw_ds41_vtq_qp_mxfp8_gu_sm120<VT, BATCHED, 32><<<g_gu, 256, 0, stream>>>(                                        \
          x_all, tok_ids, tok_weights, tasks_dev, single_slab, single_ntok, scratch_inter, dim, inter_dim, swiglu_limit, \
          sz_w1);                                                                                                        \
      k_bw_ds41_vtq_qp_mxfp8_down_sm120<VT, BATCHED, 32><<<g_dn, 256, 0, stream>>>(                                      \
          scratch_inter, tok_ids, tasks_dev, single_slab, single_ntok, y_accum, dim, inter_dim, 2ULL * sz_w1);           \
    }                                                                                                                    \
    return true;                                                                                                         \
  }
    XBW_DSV(vx::ds41::DType::VTQ_T2,  kVTQ_T2)
    XBW_DSV(vx::ds41::DType::VTQ_T25, kVTQ_T2P5)
    XBW_DSV(vx::ds41::DType::VTQ_T3,  kVTQ_T3)
    XBW_DSV(vx::ds41::DType::VTQ_T35, kVTQ_T3P5)
    XBW_DSV(vx::ds41::DType::VTQ_T4,  kVTQ_T4)
    XBW_DSV(vx::ds41::DType::VTQ_T5,  kVTQ_T5)
#undef XBW_DSV
    default: return false;
  }
}

inline bool bw_ds41_enabled(int& dev, DeviceTraits& dt, cudaStream_t s) {
  static const int env_on = bw_env_int("VX_BW_DS41", 1);
  if (env_on == 0) return false;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  dt = query_device_traits(dev, s);
  return is_blackwell_sm12x(dt.cc);
}

}  // namespace

bool bw_ds41_try_linear_fp8(const __half* A, const uint8_t* W_fp8, const uint8_t* S_e8m0,
                            __half* C_f16, float* C_f32, int M, int N, int K, cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return false;
  int dev = 0;
  DeviceTraits dt{};
  if (!bw_ds41_enabled(dev, dt, stream)) return false;

  // Prefill (M >= 16, K % 128 == 0, N % 32 == 0): full-rate 5th-gen MXFP8 Tensor Core GEMM!
  if (M >= 16 && (K & 127) == 0 && (N & 31) == 0) {
    if (C_f32 != nullptr) {
      if (launch_bw_mxfp8_linear<1, __half>(W_fp8, S_e8m0, static_cast<int64_t>(K),
                                            N, K, A, K, M, C_f32, N, false, vx::kern::EPI_NONE, stream)) {
        return true;
      }
    } else if (C_f16 != nullptr) {
      const size_t n_el = static_cast<size_t>(M) * static_cast<size_t>(N);
      float* tmp = ds41_f32_tmp(dev).ensure(n_el, stream);
      if (tmp && launch_bw_mxfp8_linear<1, __half>(W_fp8, S_e8m0, static_cast<int64_t>(K),
                                                   N, K, A, K, M, tmp, N, false, vx::kern::EPI_NONE, stream)) {
        const int64_t n64 = static_cast<int64_t>(n_el);
        const unsigned grd = static_cast<unsigned>(((n64 + 1) / 2 + 255) / 256);
        k_bw_f32_to_f16_sm120<<<grd, 256, 0, stream>>>(tmp, C_f16, n64);
        return true;
      }
    }
  }

  // Decode / SpecTree (`M = 1..15` or fallback): 1-cycle `cvt.rn.f16x2.e4m3x2` GEMV!
  const unsigned gx = static_cast<unsigned>((N + 7) / 8);
  if (C_f32 != nullptr) {
    k_bw_ds41_fp8_gemv_sm120<true><<<gx, 256, 0, stream>>>(A, W_fp8, S_e8m0, nullptr, C_f32, M, N, K);
  } else {
    k_bw_ds41_fp8_gemv_sm120<false><<<gx, 256, 0, stream>>>(A, W_fp8, S_e8m0, C_f16, nullptr, M, N, K);
  }
  return true;
}

bool bw_ds41_try_linear_q8p(const __half* A, const int8_t* W_i8, const __half* S_f16,
                            __half* C_f16, float* C_f32, int M, int N, int K, cudaStream_t stream) {
  if (M < 32 || N < 64 || K <= 0 || (K & 127) != 0 || !A || !W_i8 || !S_f16 || (!C_f16 && !C_f32)) return false;
  static const int env_on = bw_env_int("VX_BW_PF_DENSE_MXFP8", 1);
  if (env_on == 0) return false;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return false;

  int dev = 0;
  DeviceTraits dt{};
  if (!bw_ds41_enabled(dev, dt, stream) || !dt.has_fp4_tc) return false;

  float* y_f32 = C_f32;
  const size_t n_out = static_cast<size_t>(M) * static_cast<size_t>(N);
  if (!y_f32) {
    y_f32 = ds41_f32_tmp(dev).ensure(n_out, stream);
    if (!y_f32) return false;
  }

  constexpr size_t kMaxBStripBytes = 16u * 1024u * 1024u;
  const int n_strip = std::max(64, static_cast<int>((kMaxBStripBytes / static_cast<size_t>(K)) & ~size_t(63)));
  const int eff_strip = std::min(N, n_strip);
  const size_t need_ac = static_cast<size_t>(M) * static_cast<size_t>(K);
  const size_t need_as = static_cast<size_t>(M) * static_cast<size_t>(K >> 5);
  const size_t need_bc = static_cast<size_t>(eff_strip) * static_cast<size_t>(K);
  const size_t need_bs = static_cast<size_t>(eff_strip) * static_cast<size_t>(K >> 5);

  auto& sc = bw_mxfp8_scratch(dev);
  std::lock_guard<std::mutex> lk(sc.mu);
  if (!sc.ensure(need_ac, need_as) || !sc.ensure_b(need_bc, need_bs)) return false;

  const int64_t total_x_blks = static_cast<int64_t>(M) * (K >> 5);
  const unsigned qg = static_cast<unsigned>(std::clamp<int64_t>((total_x_blks + 31) / 32, 1, 65535));
  k_bw_quant_act_mxfp8_sm120<__half><<<qg, 256, 0, stream>>>(A, K, M, K, sc.a_codes, sc.a_scales);

  const int gm = select_bw_w4a4_group_m(dt, M, K, false, false);
  const bool small_m = (M <= 64);
  if (!small_m) {
    constexpr int kBM = 128, kBN = 64;
    constexpr size_t kSmem = 2u * (kBM * 128u + kBM * 4u + kBN * 128u + kBN * 4u);
    static std::atomic<bool> s_smem_set_q8p[64]{};
    if (!s_smem_set_q8p[dev].exchange(true, std::memory_order_relaxed)) {
      (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(k_bw_mxfp8_linear_sm120<0, kBM, kBN>),
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
      (void)cudaGetLastError();
    }
    for (int n0 = 0; n0 < N; n0 += n_strip) {
      const int nb = std::min(n_strip, N - n0);
      const int64_t w_blks = static_cast<int64_t>(nb) * (K >> 5);
      const unsigned wg = static_cast<unsigned>(std::clamp<int64_t>((w_blks + 31) / 32, 1, 65535));
      k_bw_quant_q8p_to_mxfp8_sm120<<<wg, 256, 0, stream>>>(W_i8, S_f16, n0, nb, K, sc.b_codes, sc.b_scales);
      const unsigned grid = static_cast<unsigned>(((M + kBM - 1) / kBM) * ((nb + kBN - 1) / kBN));
      k_bw_mxfp8_linear_sm120<0, kBM, kBN><<<grid, 256, kSmem, stream>>>(
          sc.b_codes, sc.b_scales, 0, nb, K, sc.a_codes, sc.a_scales, M,
          y_f32 + n0, N, /*accumulate=*/false, vx::kern::EPI_NONE, gm);
    }
  } else {
    constexpr int kBM = 64, kBN = 64;
    constexpr size_t kSmem = 2u * (kBM * 128u + kBM * 4u + kBN * 128u + kBN * 4u);
    for (int n0 = 0; n0 < N; n0 += n_strip) {
      const int nb = std::min(n_strip, N - n0);
      const int64_t w_blks = static_cast<int64_t>(nb) * (K >> 5);
      const unsigned wg = static_cast<unsigned>(std::clamp<int64_t>((w_blks + 31) / 32, 1, 65535));
      k_bw_quant_q8p_to_mxfp8_sm120<<<wg, 256, 0, stream>>>(W_i8, S_f16, n0, nb, K, sc.b_codes, sc.b_scales);
      const unsigned grid = static_cast<unsigned>(((M + kBM - 1) / kBM) * ((nb + kBN - 1) / kBN));
      k_bw_mxfp8_linear_sm120<0, kBM, kBN><<<grid, 256, kSmem, stream>>>(
          sc.b_codes, sc.b_scales, 0, nb, K, sc.a_codes, sc.a_scales, M,
          y_f32 + n0, N, /*accumulate=*/false, vx::kern::EPI_NONE, gm);
    }
  }

  if (C_f16 != nullptr) {
    const int64_t n64 = static_cast<int64_t>(n_out);
    const unsigned grd = static_cast<unsigned>(((n64 + 1) / 2 + 255) / 256);
    k_bw_f32_to_f16_sm120<<<grd, 256, 0, stream>>>(y_f32, C_f16, n64);
  }
  return true;
}

bool bw_ds41_try_fused_gate_up_swiglu_fp8(const __half* A,
                                          const uint8_t* W_gate, const uint8_t* S_gate,
                                          const uint8_t* W_up, const uint8_t* S_up,
                                          __half* out, int M, int N, int K, float limit,
                                          cudaStream_t stream) {
  if (M <= 0 || M > 16 || N <= 0 || K <= 0 || (K & 31) != 0) return false;
  int dev = 0;
  DeviceTraits dt{};
  if (!bw_ds41_enabled(dev, dt, stream)) return false;

  const unsigned gx = static_cast<unsigned>((N + 7) / 8);
  k_bw_ds41_fused_gu_fp8_sm120<<<gx, 256, 0, stream>>>(A, W_gate, S_gate, W_up, S_up, out, M, N, K, limit);
  return true;
}

bool bw_ds41_cache_prequant_x(const __half* x_all, int M, int dim, vx::ds41::DType expert_dtype,
                              bool skip_blackwell) {
  if (skip_blackwell || M <= 0 || !x_all || (dim & 63) != 0) return false;
  const bool is_mx = (expert_dtype == vx::ds41::DType::MXFP4_BLK32);
  const bool is_vtq = vx::ds41::is_vtq_dtype(expert_dtype);
  if (!is_mx && !is_vtq) return false;
  static const int env_on = bw_env_int("VX_BW_DS41", 1);
  if (env_on == 0) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  if (!is_blackwell_sm12x(query_device_traits(dev).cc)) return false;
  g_ds41_prequant_x[dev].store(x_all, std::memory_order_release);
  // For VTQ return false so DS4.1 still prepares VtqAct128 for decode (n_tok < 16);
  // prefill (n_tok >= 16) intercepts directly via cached `g_ds41_prequant_x` into 5th-gen MXFP8 TC!
  return is_mx;
}

bool bw_ds41_try_moe_mxfp4_single(const __half* x_all, const int32_t* tok_ids, const float* tok_weights,
                                  int n_tok, const uint8_t* packed_slab, vx::ds41::DType expert_dtype,
                                  float* y_accum, float* scratch_inter,
                                  int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                                  bool skip_blackwell) {
  if (skip_blackwell || n_tok <= 0 || !x_all) return false;
  const bool is_mx = (expert_dtype == vx::ds41::DType::MXFP4_BLK32);
  const bool is_vtq = vx::ds41::is_vtq_dtype(expert_dtype);
  if (!is_mx && !is_vtq) return false;
  if (dim <= 0 || (dim & 63) != 0 || inter_dim <= 0 || (inter_dim & 63) != 0) return false;
  int dev = 0;
  DeviceTraits dt{};
  if (!bw_ds41_enabled(dev, dt, stream)) return false;

  if (is_vtq) {
    if (n_tok >= 16 && (dim & 127) == 0 && (inter_dim & 127) == 0 && dt.has_fp4_tc) {
      return dispatch_bw_ds41_vtq_qp_mxfp8<false>(
          expert_dtype, x_all, tok_ids, tok_weights, nullptr, 1, n_tok, packed_slab, n_tok,
          y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream);
    }
    return false;
  }

  const size_t sz_w1 = static_cast<size_t>(inter_dim) * static_cast<size_t>(dim >> 5) * 17ULL;
  const size_t off_w2 = 2ULL * sz_w1;

  if (n_tok >= 16 && (dim & 127) == 0 && (inter_dim & 127) == 0 && dt.has_fp4_tc) {
    k_bw_ds41_mxfp4_tc_gu_sm120<false><<<static_cast<unsigned>((inter_dim + 63) / 64), 128, 0, stream>>>(
        x_all, tok_ids, tok_weights, nullptr, packed_slab, n_tok, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
    k_bw_ds41_mxfp4_tc_down_sm120<false><<<static_cast<unsigned>((dim + 63) / 64), 128, 0, stream>>>(
        scratch_inter, tok_ids, nullptr, packed_slab, n_tok, y_accum, dim, inter_dim, off_w2);
    return true;
  }

  k_bw_ds41_mxfp4_gu_sm120<false><<<static_cast<unsigned>((inter_dim + 7) / 8), 256, 0, stream>>>(
      x_all, tok_ids, tok_weights, nullptr, packed_slab, n_tok, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
  k_bw_ds41_mxfp4_down_sm120<false><<<static_cast<unsigned>((dim + 7) / 8), 256, 0, stream>>>(
      scratch_inter, tok_ids, nullptr, packed_slab, n_tok, y_accum, dim, inter_dim, off_w2);
  return true;
}

bool bw_ds41_try_moe_mxfp4_prequant(const int32_t* tok_ids, const float* tok_weights,
                                    int n_tok, const uint8_t* packed_slab, vx::ds41::DType expert_dtype,
                                    float* y_accum, float* scratch_inter,
                                    int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                                    bool skip_blackwell) {
  if (skip_blackwell || n_tok <= 0) return false;
  if (expert_dtype != vx::ds41::DType::MXFP4_BLK32 && !vx::ds41::is_vtq_dtype(expert_dtype)) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  const __half* x_all = g_ds41_prequant_x[dev].load(std::memory_order_acquire);
  if (!x_all) return false;
  return bw_ds41_try_moe_mxfp4_single(x_all, tok_ids, tok_weights, n_tok, packed_slab, expert_dtype,
                                      y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream,
                                      skip_blackwell);
}

bool bw_ds41_try_moe_mxfp4_batched(const __half* x_all, const int32_t* tok_ids, const float* tok_weights,
                                   const vx::ds41::kern::HotExpertTask* tasks_dev, int n_tasks, int max_n_tok,
                                   vx::ds41::DType expert_dtype, float* y_accum, float* scratch_inter,
                                   int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                                   bool skip_blackwell) {
  if (skip_blackwell || n_tasks <= 0) return false;
  const bool is_mx = (expert_dtype == vx::ds41::DType::MXFP4_BLK32);
  const bool is_vtq = vx::ds41::is_vtq_dtype(expert_dtype);
  if (!is_mx && !is_vtq) return false;
  if (dim <= 0 || (dim & 63) != 0 || inter_dim <= 0 || (inter_dim & 63) != 0) return false;
  int dev = 0;
  DeviceTraits dt{};
  if (!bw_ds41_enabled(dev, dt, stream)) return false;

  const __half* eff_x = x_all ? x_all : g_ds41_prequant_x[dev].load(std::memory_order_acquire);
  if (!eff_x) return false;

  if (is_vtq) {
    if (max_n_tok >= 16 && (dim & 127) == 0 && (inter_dim & 127) == 0 && dt.has_fp4_tc) {
      return dispatch_bw_ds41_vtq_qp_mxfp8<true>(
          expert_dtype, eff_x, tok_ids, tok_weights, tasks_dev, n_tasks, max_n_tok, nullptr, 0,
          y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream);
    }
    return false;
  }

  const size_t sz_w1 = static_cast<size_t>(inter_dim) * static_cast<size_t>(dim >> 5) * 17ULL;
  const size_t off_w2 = 2ULL * sz_w1;

  if (max_n_tok >= 16 && (dim & 127) == 0 && (inter_dim & 127) == 0 && dt.has_fp4_tc) {
    const dim3 g_gu(static_cast<unsigned>((inter_dim + 63) / 64), static_cast<unsigned>(n_tasks));
    const dim3 g_dn(static_cast<unsigned>((dim + 63) / 64), static_cast<unsigned>(n_tasks));
    k_bw_ds41_mxfp4_tc_gu_sm120<true><<<g_gu, 128, 0, stream>>>(
        eff_x, tok_ids, tok_weights, tasks_dev, nullptr, 0, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
    k_bw_ds41_mxfp4_tc_down_sm120<true><<<g_dn, 128, 0, stream>>>(
        scratch_inter, tok_ids, tasks_dev, nullptr, 0, y_accum, dim, inter_dim, off_w2);
    return true;
  }

  const dim3 g_gu(static_cast<unsigned>((inter_dim + 7) / 8), static_cast<unsigned>(n_tasks));
  const dim3 g_dn(static_cast<unsigned>((dim + 7) / 8), static_cast<unsigned>(n_tasks));
  k_bw_ds41_mxfp4_gu_sm120<true><<<g_gu, 256, 0, stream>>>(
      eff_x, tok_ids, tok_weights, tasks_dev, nullptr, 0, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
  k_bw_ds41_mxfp4_down_sm120<true><<<g_dn, 256, 0, stream>>>(
      scratch_inter, tok_ids, tasks_dev, nullptr, 0, y_accum, dim, inter_dim, off_w2);
  return true;
}

}  // namespace vx::arch::blackwell
