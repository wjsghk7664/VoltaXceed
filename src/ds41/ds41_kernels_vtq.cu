// Native Volta (sm_70) Q8P_BLK32 (Planar GGUF_Q8_0) & VTQ_T2..T5 (Pre-Swizzled Quadpair) Kernels
// for DeepSeek-V4.1-Flash (deepseek_v41):
//   1. Q8P_BLK32 Dense Linear & Fused Shared-Expert SwiGLU:
//      - M >= 2: Zero-SMEM 0x6400/0x6480 s8x4_to_half2x2 + Volta HMMA.884 Tensor Core (8 CTAs/SM)
//        with warp-shuffled per-row FP16 scales.
//      - M == 1: Coalesced uint4 (16 int8 weights) + 2x uint4 (16 FP16 activations) warp GEMV.
//   2. Q8P_BLK32 DSpark 0-Sync Markov Add / Argmax / Top-2 (1-wave 80/160-CTA k=256).
//   3. VTQ_T2..T5 Routed-Expert & 0-Sync DSpark MoE:
//      - Single-pass fused R_64 in-register rotation -> VtqAct128 (INT8 dp4a decode) + Quadpair FP16 (prefill).
//      - Register-specialized decode kernels (MAX_NC = 1/2/8/16, DirectRegBook, 0 SMEM, 0 LDC):
//          * MAX_NC=1/2: ultra-lean dp4a (8-12 CTAs/SM) + Split-K4 Down saturation.
//          * MAX_NC=8/16: 0x6000 HMMA.884 with sequential Half-0/Half-1 register reuse (STACK:0).
//      - Wave 3B Prefill FP16-Act 32-Cell Zero-Bank-Conflict SMEM HMMA.884 (MAX_NTILES=2/4):
//          * Paired Gate/Up warps (32 rows/CTA) + 8-warp Down (64 rows/CTA), XOR-swizzled 4/8 KB SMEM,
//            weight-only d*8.0f scaling (zero per-block sx rescaling), overlapped HBM2 weight decode.
#include "ds41/ds41_kernels.cuh"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>

#include "gpu/cublas_loader.h"
#include "gpu/launch_bounds.cuh"
#include "kern/ops.cuh"
#include "kern/vtq_direct.cuh"
#if defined(CX_ARCH_PACK_BLACKWELL)
#include "arch/blackwell/bw_ds41_sm120.h"
#endif
#if defined(CX_ARCH_PACK_ADA)
#include "arch/ada/ada_l2_policy.cuh"
#endif

namespace vx::ds41::kern {

namespace {

__device__ __forceinline__ float warp_sum_v(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ float apply_clamped_swiglu(float g, float u, float limit, float w) {
  if (limit > 0.0f) {
    u = fminf(fmaxf(u, -limit), limit);
    g = fminf(g, limit);
  }
  return (g / (1.0f + __expf(-g))) * u * w;
}

// Native Volta sm_70 FP16 Tensor Core MMA (8x8x4, row x col -> f32) matching ds41_kernels.cu lane layout
[[maybe_unused]] __device__ __forceinline__ void hmma16816_q8p(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
[[maybe_unused]] __device__ __forceinline__ void hmma884_q8p(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
  const int lane = threadIdx.x & 31;
  const int src_r0 = lane & 0x1d;
  const int src_r1 = src_r0 | 2;
  const uint32_t ar0_0 = __shfl_sync(0xffffffffu, a0, src_r0);
  const uint32_t ar0_1 = __shfl_sync(0xffffffffu, a1, src_r0);
  const uint32_t ar1_0 = __shfl_sync(0xffffffffu, a0, src_r1);
  const uint32_t ar1_1 = __shfl_sync(0xffffffffu, a1, src_r1);
  const float2 fa0_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_0));
  const float2 fa0_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_1));
  const float2 fa1_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_0));
  const float2 fa1_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_1));
#pragma unroll
  for (int ci = 0; ci < 4; ++ci) {
    const int src_c = (lane & 0x0e) | (ci & 1) | ((ci & 2) << 3);
    const uint32_t bc0 = __shfl_sync(0xffffffffu, b0, src_c);
    const uint32_t bc1 = __shfl_sync(0xffffffffu, b1, src_c);
    const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&bc0));
    const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&bc1));
    const int idx0 = (ci & 1) + ((ci & 2) << 1);
    const int idx1 = idx0 + 2;
    d[idx0] += fa0_0.x * fb0.x + fa0_0.y * fb0.y + fa0_1.x * fb1.x + fa0_1.y * fb1.y;
    d[idx1] += fa1_0.x * fb0.x + fa1_0.y * fb0.y + fa1_1.x * fb1.x + fa1_1.y * fb1.y;
  }
#endif
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_m16n8k16_f16_vtq(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k32_s8_vtq(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// Bit-exact s8x4 -> two zero-centered half2 words scaled by 2^-8 (-0.5 .. +127/256) via 0x4400 - 4.5 (0x4480).
// Scaled by 2^-8 so 4-term half2 FMA sums never overflow FP16 while preserving normal precision and native HFMA2 speed.
__device__ __forceinline__ void s8x4_to_half2x2_div256(int32_t s8x4, uint32_t& b01, uint32_t& b23) {
  const uint32_t u = static_cast<uint32_t>(s8x4) ^ 0x80808080u;
  constexpr uint32_t kExp4400 = 0x44004400u;
  constexpr uint32_t kBias4p5 = 0x44804480u;
  const uint32_t r01 = __byte_perm(u, kExp4400, 0x5150u);
  const uint32_t r23 = __byte_perm(u, kExp4400, 0x5352u);
  const __half2 bias = *reinterpret_cast<const __half2*>(&kBias4p5);
  *reinterpret_cast<__half2*>(&b01) = __hsub2(*reinterpret_cast<const __half2*>(&r01), bias);
  *reinterpret_cast<__half2*>(&b23) = __hsub2(*reinterpret_cast<const __half2*>(&r23), bias);
}

__device__ __forceinline__ float dot_s8x16_f16x16_div256_f32(uint4 wv, uint4 a0, uint4 a1) {
  uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u, h4 = 0u, h5 = 0u, h6 = 0u, h7 = 0u;
  s8x4_to_half2x2_div256(static_cast<int32_t>(wv.x), h0, h1);
  s8x4_to_half2x2_div256(static_cast<int32_t>(wv.y), h2, h3);
  s8x4_to_half2x2_div256(static_cast<int32_t>(wv.z), h4, h5);
  s8x4_to_half2x2_div256(static_cast<int32_t>(wv.w), h6, h7);
  __half2 acc_a = __hmul2(*reinterpret_cast<const __half2*>(&h0), *reinterpret_cast<const __half2*>(&a0.x));
  __half2 acc_b = __hmul2(*reinterpret_cast<const __half2*>(&h1), *reinterpret_cast<const __half2*>(&a0.y));
  acc_a = __hfma2(*reinterpret_cast<const __half2*>(&h2), *reinterpret_cast<const __half2*>(&a0.z), acc_a);
  acc_b = __hfma2(*reinterpret_cast<const __half2*>(&h3), *reinterpret_cast<const __half2*>(&a0.w), acc_b);
  acc_a = __hfma2(*reinterpret_cast<const __half2*>(&h4), *reinterpret_cast<const __half2*>(&a1.x), acc_a);
  acc_b = __hfma2(*reinterpret_cast<const __half2*>(&h5), *reinterpret_cast<const __half2*>(&a1.y), acc_b);
  acc_a = __hfma2(*reinterpret_cast<const __half2*>(&h6), *reinterpret_cast<const __half2*>(&a1.z), acc_a);
  acc_b = __hfma2(*reinterpret_cast<const __half2*>(&h7), *reinterpret_cast<const __half2*>(&a1.w), acc_b);
  const float2 fa = __half22float2(acc_a);
  const float2 fb = __half22float2(acc_b);
  return (fa.x + fa.y) + (fb.x + fb.y);
}

__device__ __forceinline__ float dot_s8x4_f32x4(uint32_t w_s8x4, float e0, float e1, float e2, float e3) {
  uint32_t h01 = 0u, h23 = 0u;
  vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(w_s8x4), h01, h23);
  const float2 wf01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
  const float2 wf23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
  return fmaf(e0, wf01.x, fmaf(e1, wf01.y, fmaf(e2, wf23.x, e3 * wf23.y)));
}

// ============================================================================================================
// 1. Q8P_BLK32 Dense Linear GEMV / Tensor Core GEMM + Fused Shared-Expert Gate+Up+SwiGLU
// ============================================================================================================

static int ds41_vtq_cached_cc_packed() {
  static std::atomic<int> cc_cache[64];
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
  int v = cc_cache[dev].load(std::memory_order_relaxed);
  if (v == 0) {
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj > 0) {
      (void)cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
      v = maj * 10 + min;
      cc_cache[dev].store(v, std::memory_order_relaxed);
    }
  }
  return v;
}

static inline int ds41_vtq_cached_cc_major() {
  return ds41_vtq_cached_cc_packed() / 10;
}

static inline bool ds41_vtq_is_ampere_plus() {
  return ds41_vtq_cached_cc_major() >= 8;
}

template <int ROWS_PER_BLK, int SK_WARPS, bool OUT_F32>
__global__ void __launch_bounds__(ROWS_PER_BLK * SK_WARPS * 32, 8)
k_linear_q8p_m1_coop_sm80(const __half* __restrict__ A, const int8_t* __restrict__ W,
                          const __half* __restrict__ S, void* __restrict__ C_void,
                          int N, int K) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r_loc = wid / SK_WARPS;
  const int ks = wid - r_loc * SK_WARPS;
  const int n = blockIdx.x * ROWS_PER_BLK + r_loc;
  const bool valid = (n < N);

  const int k_blks = K >> 5;
  const int k16_cnt = K >> 4;
  const int c_beg = (k16_cnt * ks) / SK_WARPS;
  const int c_end = (k16_cnt * (ks + 1)) / SK_WARPS;
  const uint4* w16 = valid ? reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K) : nullptr;
  const uint4* a8 = reinterpret_cast<const uint4*>(A);
  const __half* srow = valid ? (S + static_cast<size_t>(n) * k_blks) : nullptr;

  float acc = 0.0f;
  if (valid) {
    for (int c16 = c_beg + lane; c16 < c_end; c16 += 32) {
      const uint4 wv = __ldg(w16 + c16);
      const uint4 a0 = __ldg(a8 + c16 * 2 + 0);
      const uint4 a1 = __ldg(a8 + c16 * 2 + 1);
      const float sc = __half2float(__ldg(srow + (c16 >> 1)));
      acc = fmaf(dot_s8x16_f16x16_div256_f32(wv, a0, a1), sc, acc);
    }
    acc = warp_sum_v(acc);
  }
  __shared__ float s_part[ROWS_PER_BLK][SK_WARPS];
  if (lane == 0) s_part[r_loc][ks] = acc;
  __syncthreads();
  if (ks == 0 && lane == 0 && valid) {
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < SK_WARPS; ++i) tot += s_part[r_loc][i];
    tot *= 256.0f;
    if constexpr (OUT_F32) {
      reinterpret_cast<float*>(C_void)[n] = tot;
    } else {
      reinterpret_cast<__half*>(C_void)[n] = __float2half(tot);
    }
  }
}

// 2-row/warp M=1 Q8P_BLK32 GEMV for large-N projections (N >= 2048):
// Shares activation loads (a0, a1) across 2 weight rows and doubles GDDR6X memory-level parallelism.
template <int WARPS, bool OUT_F32>
__global__ void __launch_bounds__(WARPS * 32, 6)
k_linear_q8p_m1_2row_sm80(const __half* __restrict__ A, const int8_t* __restrict__ W,
                          const __half* __restrict__ S, void* __restrict__ C_void,
                          int N, int K) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n0 = (static_cast<int>(blockIdx.x) * WARPS + wid) * 2;
  if (n0 >= N) return;
  const int n1 = (n0 + 1 < N) ? (n0 + 1) : n0;

  const int k_blks = K >> 5;
  const int k16_cnt = K >> 4;
  const uint4* w16_0 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n0) * K);
  const uint4* w16_1 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n1) * K);
  const uint4* a8 = reinterpret_cast<const uint4*>(A);
  const __half* srow0 = S + static_cast<size_t>(n0) * k_blks;
  const __half* srow1 = S + static_cast<size_t>(n1) * k_blks;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int c16 = lane; c16 < k16_cnt; c16 += 32) {
    const uint4 wv0 = __ldg(w16_0 + c16);
    const uint4 wv1 = __ldg(w16_1 + c16);
    const uint4 a0 = __ldg(a8 + c16 * 2 + 0);
    const uint4 a1 = __ldg(a8 + c16 * 2 + 1);
    const float sc0 = __half2float(__ldg(srow0 + (c16 >> 1)));
    const float sc1 = __half2float(__ldg(srow1 + (c16 >> 1)));
    acc0 = fmaf(dot_s8x16_f16x16_div256_f32(wv0, a0, a1), sc0, acc0);
    acc1 = fmaf(dot_s8x16_f16x16_div256_f32(wv1, a0, a1), sc1, acc1);
  }
  acc0 = warp_sum_v(acc0) * 256.0f;
  acc1 = warp_sum_v(acc1) * 256.0f;
  if (lane == 0) {
    if constexpr (OUT_F32) {
      reinterpret_cast<float*>(C_void)[n0] = acc0;
      if (n0 + 1 < N) reinterpret_cast<float*>(C_void)[n0 + 1] = acc1;
    } else {
      reinterpret_cast<__half*>(C_void)[n0] = __float2half(acc0);
      if (n0 + 1 < N) reinterpret_cast<__half*>(C_void)[n0 + 1] = __float2half(acc1);
    }
  }
}

// Volta sm_70+ 2-row/warp M=1 Q8P_BLK32 GEMV:
// Shares activation loads across 2 output rows, doubles HBM2 MLP, and loads each block-32 scale
// ONCE per 32 weights (vs twice in the 1-row kernel) with 0-ULP bit-exact FP32 accumulation!
template <int WARPS, bool OUT_F32>
__global__ void __launch_bounds__(WARPS * 32, 6)
k_linear_q8p_m1_2row_sm70(const __half* __restrict__ A, const int8_t* __restrict__ W,
                          const __half* __restrict__ S, void* __restrict__ C_void,
                          int N, int K) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int n0 = (static_cast<int>(blockIdx.x) * WARPS + wid) * 2;
  if (n0 >= N) return;
  const int n1 = (n0 + 1 < N) ? (n0 + 1) : n0;

  const int k_blks = K >> 5;
  const uint4* w16_0 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n0) * K);
  const uint4* w16_1 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n1) * K);
  const uint4* a8 = reinterpret_cast<const uint4*>(A);
  const __half* srow0 = S + static_cast<size_t>(n0) * k_blks;
  const __half* srow1 = S + static_cast<size_t>(n1) * k_blks;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int kb = lane; kb < k_blks; kb += 32) {
    const float sc0 = __half2float(__ldg(srow0 + kb));
    const float sc1 = __half2float(__ldg(srow1 + kb));
    const int c0 = kb * 2;
    const uint4 w0_lo = __ldg(w16_0 + c0 + 0);
    const uint4 w1_lo = __ldg(w16_1 + c0 + 0);
    const uint4 a0 = __ldg(a8 + c0 * 2 + 0);
    const uint4 a1 = __ldg(a8 + c0 * 2 + 1);
    const float p0_lo = dot_s8x16_f16x16_div256_f32(w0_lo, a0, a1);
    const float p1_lo = dot_s8x16_f16x16_div256_f32(w1_lo, a0, a1);
    const uint4 w0_hi = __ldg(w16_0 + c0 + 1);
    const uint4 w1_hi = __ldg(w16_1 + c0 + 1);
    const uint4 a2 = __ldg(a8 + c0 * 2 + 2);
    const uint4 a3 = __ldg(a8 + c0 * 2 + 3);
    const float p0_hi = dot_s8x16_f16x16_div256_f32(w0_hi, a2, a3);
    const float p1_hi = dot_s8x16_f16x16_div256_f32(w1_hi, a2, a3);
    acc0 = fmaf(p0_lo + p0_hi, sc0, acc0);
    acc1 = fmaf(p1_lo + p1_hi, sc1, acc1);
  }
  acc0 = warp_sum_v(acc0) * 256.0f;
  acc1 = warp_sum_v(acc1) * 256.0f;
  if (lane == 0) {
    if constexpr (OUT_F32) {
      reinterpret_cast<float*>(C_void)[n0] = acc0;
      if (n0 + 1 < N) reinterpret_cast<float*>(C_void)[n0 + 1] = acc1;
    } else {
      reinterpret_cast<__half*>(C_void)[n0] = __float2half(acc0);
      if (n0 + 1 < N) reinterpret_cast<__half*>(C_void)[n0 + 1] = __float2half(acc1);
    }
  }
}

template <int WARPS, bool OUT_F32>
__global__ void __launch_bounds__(WARPS * 32, VX_CLAMP_MIN_BLOCKS(WARPS * 32, 8))
k_linear_q8p_m1_sm70(const __half* __restrict__ A, const int8_t* __restrict__ W,
                     const __half* __restrict__ S, void* __restrict__ C_void,
                     int N, int K) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * WARPS + wid;
  if (n >= N) return;

  const int k_blks = K >> 5;
  const int k16_cnt = K >> 4;
  const uint4* w16 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K);
  const uint4* a8 = reinterpret_cast<const uint4*>(A);
  const __half* srow = S + static_cast<size_t>(n) * k_blks;

  float acc = 0.0f;
  for (int c16 = lane; c16 < k16_cnt; c16 += 32) {
    const uint4 wv = __ldg(w16 + c16);
    const uint4 a0 = __ldg(a8 + c16 * 2 + 0);
    const uint4 a1 = __ldg(a8 + c16 * 2 + 1);
    const float sc = __half2float(__ldg(srow + (c16 >> 1)));
    acc = fmaf(dot_s8x16_f16x16_div256_f32(wv, a0, a1), sc, acc);
  }
  acc = warp_sum_v(acc) * 256.0f;
  if (lane == 0) {
    if constexpr (OUT_F32) {
      reinterpret_cast<float*>(C_void)[n] = acc;
    } else {
      reinterpret_cast<__half*>(C_void)[n] = __float2half(acc);
    }
  }
}

// Clean-room Ampere sm_80 Transposed 16-Row/Warp W[16,16] @ A[8,16]^T Q8P TC kernel:
// 16 output rows per warp on operand A, 8 tokens on operand B -> 100% full TC fill on DSpark M=2..8,
// ZERO scale __shfl_sync instructions (d_my0/d_my1 stay local in-register!), half the grid & act loads!
template <int WARPS, int NP, bool OUT_F32>
__global__ void __launch_bounds__(WARPS * 32, (NP == 1) ? 8 : 4)
k_linear_q8p_tc_m16_sm80(const __half* __restrict__ A, const int8_t* __restrict__ W,
                         const __half* __restrict__ S, void* __restrict__ C_void,
                         int M_total, int m_base, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int row0 = (blockIdx.x * WARPS + wid) * 16;
  if (row0 >= N) return;

  const int r0 = (row0 + gid < N) ? (row0 + gid) : (N - 1);
  const int r1 = (row0 + gid + 8 < N) ? (row0 + gid + 8) : (N - 1);
  const int k_blks = K >> 5;
  const int m_lim = min(M_total, m_base + 8 * NP);
  const uint2* w8_0 = reinterpret_cast<const uint2*>(W + static_cast<size_t>(r0) * K);
  const uint2* w8_1 = reinterpret_cast<const uint2*>(W + static_cast<size_t>(r1) * K);
  const __half* srow0 = S + static_cast<size_t>(r0) * k_blks;
  const __half* srow1 = S + static_cast<size_t>(r1) * k_blks;

  float acc[NP][4];
#pragma unroll
  for (int p = 0; p < NP; ++p) acc[p][0] = acc[p][1] = acc[p][2] = acc[p][3] = 0.0f;

  for (int kb = 0; kb < k_blks; ++kb) {
    const uint2 wv0 = __ldg(w8_0 + kb * 4 + tid4);
    const uint2 wv1 = __ldg(w8_1 + kb * 4 + tid4);
    const float sc0 = __half2float(__ldg(srow0 + kb));
    const float sc1 = __half2float(__ldg(srow1 + kb));
    uint32_t a0_lo, a2_lo, a0_hi, a2_hi;
    uint32_t a1_lo, a3_lo, a1_hi, a3_hi;
    vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wv0.x), a0_lo, a2_lo);
    vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wv0.y), a0_hi, a2_hi);
    vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wv1.x), a1_lo, a3_lo);
    vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wv1.y), a1_hi, a3_hi);
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const int tok = m_base + 8 * p + gid;
      const uint4 av = (tok < m_lim)
                           ? __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(tok) * K) + kb * 4 + tid4)
                           : make_uint4(0u, 0u, 0u, 0u);
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      mma_m16n8k16_f16_vtq(d0, d1, d2, d3, a0_lo, a1_lo, a2_lo, a3_lo, av.x, av.y);
      mma_m16n8k16_f16_vtq(d0, d1, d2, d3, a0_hi, a1_hi, a2_hi, a3_hi, av.z, av.w);
      acc[p][0] = fmaf(d0, sc0, acc[p][0]);
      acc[p][1] = fmaf(d1, sc0, acc[p][1]);
      acc[p][2] = fmaf(d2, sc1, acc[p][2]);
      acc[p][3] = fmaf(d3, sc1, acc[p][3]);
    }
  }

  const int out_r0 = row0 + gid;
  const int out_r1 = row0 + gid + 8;
#pragma unroll
  for (int p = 0; p < NP; ++p) {
    const int t0 = m_base + 8 * p + 2 * tid4;
    const int t1 = t0 + 1;
    if (t0 < m_lim) {
      if (out_r0 < N) {
        const size_t idx = static_cast<size_t>(t0) * N + out_r0;
        if constexpr (OUT_F32) reinterpret_cast<float*>(C_void)[idx] = acc[p][0];
        else reinterpret_cast<__half*>(C_void)[idx] = __float2half(acc[p][0]);
      }
      if (out_r1 < N) {
        const size_t idx = static_cast<size_t>(t0) * N + out_r1;
        if constexpr (OUT_F32) reinterpret_cast<float*>(C_void)[idx] = acc[p][2];
        else reinterpret_cast<__half*>(C_void)[idx] = __float2half(acc[p][2]);
      }
    }
    if (t1 < m_lim) {
      if (out_r0 < N) {
        const size_t idx = static_cast<size_t>(t1) * N + out_r0;
        if constexpr (OUT_F32) reinterpret_cast<float*>(C_void)[idx] = acc[p][1];
        else reinterpret_cast<__half*>(C_void)[idx] = __float2half(acc[p][1]);
      }
      if (out_r1 < N) {
        const size_t idx = static_cast<size_t>(t1) * N + out_r1;
        if constexpr (OUT_F32) reinterpret_cast<float*>(C_void)[idx] = acc[p][3];
        else reinterpret_cast<__half*>(C_void)[idx] = __float2half(acc[p][3]);
      }
    }
  }
#else
  (void)A; (void)W; (void)S; (void)C_void; (void)M_total; (void)m_base; (void)N; (void)K;
#endif
}

template <int WARPS, int NP, bool OUT_F32>
__global__ void __launch_bounds__(WARPS * 32, (NP == 1) ? 8 : 4)
k_linear_q8p_tc_sm70(const __half* __restrict__ A, const int8_t* __restrict__ W,
                     const __half* __restrict__ S, void* __restrict__ C_void,
                     int M_total, int m_base, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int row0 = (blockIdx.x * WARPS + wid) * 8;
  if (row0 >= N) return;

  const int my_row = (row0 + gid < N) ? (row0 + gid) : (N - 1);
  const int k_blks = K >> 5;
  const int m_lim = min(M_total, m_base + 8 * NP);
  const uint2* w8 = reinterpret_cast<const uint2*>(W + static_cast<size_t>(my_row) * K);
  const __half* srow = S + static_cast<size_t>(my_row) * k_blks;
  const int sc_lane0 = (2 * tid4) * 4;
  const int sc_lane1 = sc_lane0 + 4;

  constexpr int NP16 = (NP + 1) >> 1;
  float acc[NP16][4];
#pragma unroll
  for (int p = 0; p < NP16; ++p) acc[p][0] = acc[p][1] = acc[p][2] = acc[p][3] = 0.0f;

  for (int kb = 0; kb < k_blks; ++kb) {
    const uint2 wv = __ldg(w8 + kb * 4 + tid4);
    const float d_my = __half2float(__ldg(srow + kb));
    const float sc0 = __shfl_sync(0xffffffffu, d_my, sc_lane0);
    const float sc1 = __shfl_sync(0xffffffffu, d_my, sc_lane1);
    uint32_t b0, b1, b2, b3;
    vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wv.x), b0, b1);
    vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wv.y), b2, b3);
#pragma unroll
    for (int p = 0; p < NP16; ++p) {
      const int t0 = m_base + 16 * p + gid;
      const int t1 = t0 + 8;
      const uint4 av0 = (t0 < m_lim)
                            ? __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(t0) * K) + kb * 4 + tid4)
                            : make_uint4(0u, 0u, 0u, 0u);
      const uint4 av1 = (t1 < m_lim)
                            ? __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(t1) * K) + kb * 4 + tid4)
                            : make_uint4(0u, 0u, 0u, 0u);
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      mma_m16n8k16_f16_vtq(d0, d1, d2, d3, av0.x, av1.x, av0.y, av1.y, b0, b1);
      mma_m16n8k16_f16_vtq(d0, d1, d2, d3, av0.z, av1.z, av0.w, av1.w, b2, b3);
      acc[p][0] = fmaf(d0, sc0, acc[p][0]);
      acc[p][1] = fmaf(d1, sc1, acc[p][1]);
      acc[p][2] = fmaf(d2, sc0, acc[p][2]);
      acc[p][3] = fmaf(d3, sc1, acc[p][3]);
    }
  }

  const int r0 = row0 + 2 * tid4;
  const int r1 = r0 + 1;
#pragma unroll
  for (int p = 0; p < NP16; ++p) {
    const int t0 = m_base + 16 * p + gid;
    const int t1 = t0 + 8;
    if (t0 < m_lim) {
      if (r0 < N) {
        const size_t idx = static_cast<size_t>(t0) * N + r0;
        if constexpr (OUT_F32) reinterpret_cast<float*>(C_void)[idx] = acc[p][0];
        else reinterpret_cast<__half*>(C_void)[idx] = __float2half(acc[p][0]);
      }
      if (r1 < N) {
        const size_t idx = static_cast<size_t>(t0) * N + r1;
        if constexpr (OUT_F32) reinterpret_cast<float*>(C_void)[idx] = acc[p][1];
        else reinterpret_cast<__half*>(C_void)[idx] = __float2half(acc[p][1]);
      }
    }
    if (t1 < m_lim) {
      if (r0 < N) {
        const size_t idx = static_cast<size_t>(t1) * N + r0;
        if constexpr (OUT_F32) reinterpret_cast<float*>(C_void)[idx] = acc[p][2];
        else reinterpret_cast<__half*>(C_void)[idx] = __float2half(acc[p][2]);
      }
      if (r1 < N) {
        const size_t idx = static_cast<size_t>(t1) * N + r1;
        if constexpr (OUT_F32) reinterpret_cast<float*>(C_void)[idx] = acc[p][3];
        else reinterpret_cast<__half*>(C_void)[idx] = __float2half(acc[p][3]);
      }
    }
  }
#else
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int qp = (lane & 15) >> 2;
  const int t4 = lane & 3;
  const int h = lane >> 4;
  const int row0 = (blockIdx.x * WARPS + wid) * 8;
  if (row0 >= N) return;

  const int my_row = (row0 + t4 + 4 * h < N) ? (row0 + t4 + 4 * h) : (N - 1);
  const int my_tok = t4 + 4 * h;
  const int rr = 4 * qp + (lane & 1) + (lane & 16);
  const int k_blks = K >> 5;
  const int k_blks_round = (k_blks + 3) & ~3;
  const uint4* w16 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(my_row) * K);
  const __half* srow = S + static_cast<size_t>(my_row) * k_blks;

  float acc[NP][8];
#pragma unroll
  for (int p = 0; p < NP; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[p][i] = 0.0f;
  }

  for (int kb0 = 0; kb0 < k_blks_round; kb0 += 4) {
    const int kb = kb0 + qp;
    const bool valid = (kb < k_blks);
    const uint4 wlo = valid ? __ldg(w16 + kb * 2 + 0) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 whi = valid ? __ldg(w16 + kb * 2 + 1) : make_uint4(0u, 0u, 0u, 0u);
    const float d_my = valid ? __half2float(__ldg(srow + kb)) : 0.0f;
    const float sa = __shfl_sync(0xffffffffu, d_my, rr);
    const float sb = __shfl_sync(0xffffffffu, d_my, rr + 2);

    float cs[NP][8];
#pragma unroll
    for (int p = 0; p < NP; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) cs[p][i] = 0.0f;
    }

    auto mma_chunk = [&](uint32_t wa, uint32_t wb, int c) {
      uint32_t a0, a1, a2, a3;
      vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wa), a0, a1);
      vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wb), a2, a3);
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        const int t = m_base + 8 * p + my_tok;
        const uint4 bv = (valid && t < M_total)
                             ? __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(t) * K) + kb * 4 + c)
                             : make_uint4(0u, 0u, 0u, 0u);
        hmma884_q8p(cs[p], a0, a1, bv.x, bv.y);
        hmma884_q8p(cs[p], a2, a3, bv.z, bv.w);
      }
    };
    mma_chunk(wlo.x, wlo.y, 0);
    mma_chunk(wlo.z, wlo.w, 1);
    mma_chunk(whi.x, whi.y, 2);
    mma_chunk(whi.z, whi.w, 3);

#pragma unroll
    for (int p = 0; p < NP; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[p][i] = fmaf(cs[p][i], ((i & 2) == 0) ? sa : sb, acc[p][i]);
      }
    }
  }

#pragma unroll
  for (int p = 0; p < NP; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 4);
      acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 8);
    }
  }

  if (qp == 0) {
#pragma unroll
    for (int p = 0; p < NP; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = row0 + (lane & 1) + (i & 2) + 4 * h;
        const int t = m_base + 8 * p + (i & 4) + (lane & 2) + (i & 1);
        if (t < M_total && r < N) {
          const size_t idx = static_cast<size_t>(t) * N + r;
          if constexpr (OUT_F32) {
            reinterpret_cast<float*>(C_void)[idx] = acc[p][i];
          } else {
            reinterpret_cast<__half*>(C_void)[idx] = __float2half(acc[p][i]);
          }
        }
      }
    }
  }
#endif
}

// Wave D.1: Zero-Atomic Intra-CTA Split-K Volta HMMA.884 Q8P Linear for small-N (N <= 1536, 2 <= M <= 8)
// Eliminates 1-warp/CTA occupancy starvation on wkv (N=512, 8x warps/SM) and wq_a/idx_wqb (N<=1280, 4x warps/SM).
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
[[maybe_unused]] __device__ __forceinline__ void q8p_hmma_chunk_m8(float (&cs)[8], uint32_t wa, uint32_t wb,
                                                  const uint4* a16, int kb, int c, bool valid) {
  uint32_t a0, a1, a2, a3;
  vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wa), a0, a1);
  vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wb), a2, a3);
  const uint4 bv = (valid && a16 != nullptr) ? __ldg(a16 + kb * 4 + c) : make_uint4(0u, 0u, 0u, 0u);
  hmma884_q8p(cs, a0, a1, bv.x, bv.y);
  hmma884_q8p(cs, a2, a3, bv.z, bv.w);
}
#endif

template <int SPLIT_K, bool OUT_F32>
__global__ void __launch_bounds__(SPLIT_K * 32, (SPLIT_K <= 4) ? 8 : 4)
k_linear_q8p_tc_splitk_sm70(const __half* __restrict__ A, const int8_t* __restrict__ W,
                            const __half* __restrict__ S, void* __restrict__ C_void,
                            int M_total, int m_base, int N, int K) {
  static_assert(SPLIT_K == 4 || SPLIT_K == 8, "SPLIT_K must be 4 or 8");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int row0 = static_cast<int>(blockIdx.x) * 8;
  if (row0 >= N) return;

  const int my_row = (row0 + gid < N) ? (row0 + gid) : (N - 1);
  const int k_blks = K >> 5;
  const int m_lim = min(M_total, m_base + 8);
  const uint2* w8 = reinterpret_cast<const uint2*>(W + static_cast<size_t>(my_row) * K);
  const __half* srow = S + static_cast<size_t>(my_row) * k_blks;
  const int t_act = m_base + gid;
  const uint4* a16 = (t_act < m_lim) ? reinterpret_cast<const uint4*>(A + static_cast<size_t>(t_act) * K) : nullptr;
  const int sc_lane0 = (2 * tid4) * 4;
  const int sc_lane1 = sc_lane0 + 4;

  float acc0 = 0.0f, acc1 = 0.0f;
  for (int kb = wid; kb < k_blks; kb += SPLIT_K) {
    const uint2 wv = __ldg(w8 + kb * 4 + tid4);
    const float d_my = __half2float(__ldg(srow + kb));
    const float sc0 = __shfl_sync(0xffffffffu, d_my, sc_lane0);
    const float sc1 = __shfl_sync(0xffffffffu, d_my, sc_lane1);
    uint32_t b0, b1, b2, b3;
    vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wv.x), b0, b1);
    vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wv.y), b2, b3);
    const uint4 av = (a16 != nullptr) ? __ldg(a16 + kb * 4 + tid4) : make_uint4(0u, 0u, 0u, 0u);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    mma_m16n8k16_f16_vtq(d0, d1, d2, d3, av.x, 0u, av.y, 0u, b0, b1);
    mma_m16n8k16_f16_vtq(d0, d1, d2, d3, av.z, 0u, av.w, 0u, b2, b3);
    acc0 = fmaf(d0, sc0, acc0);
    acc1 = fmaf(d1, sc1, acc1);
  }

  __shared__ float smem[SPLIT_K][65];
  smem[wid][gid * 8 + 2 * tid4 + 0] = acc0;
  smem[wid][gid * 8 + 2 * tid4 + 1] = acc1;
  __syncthreads();

  if (tid < 64) {
    const int t_loc = tid >> 3;
    const int r_loc = tid & 7;
    const int t = m_base + t_loc;
    const int r = row0 + r_loc;
    if (t < m_lim && r < N) {
      float s = smem[0][tid];
#pragma unroll
      for (int w = 1; w < SPLIT_K; ++w) s += smem[w][tid];
      const size_t idx = static_cast<size_t>(t) * N + r;
      if constexpr (OUT_F32) {
        reinterpret_cast<float*>(C_void)[idx] = s;
      } else {
        reinterpret_cast<__half*>(C_void)[idx] = __float2half(s);
      }
    }
  }
#else
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane & 15) >> 2;
  const int t4 = lane & 3;
  const int h = lane >> 4;
  const int row0 = static_cast<int>(blockIdx.x) * 8;
  if (row0 >= N) return;

  const int my_row = (row0 + t4 + 4 * h < N) ? (row0 + t4 + 4 * h) : (N - 1);
  const int my_tok = t4 + 4 * h;
  const int rr = 4 * qp + (lane & 1) + (lane & 16);
  const int k_blks = K >> 5;
  const int k_blks_round = (k_blks + 3) & ~3;
  const uint4* w16 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(my_row) * K);
  const __half* srow = S + static_cast<size_t>(my_row) * k_blks;
  const int t_act = m_base + my_tok;
  const uint4* a16 = (t_act < M_total) ? reinterpret_cast<const uint4*>(A + static_cast<size_t>(t_act) * K) : nullptr;

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int kb0 = wid * 4; kb0 < k_blks_round; kb0 += SPLIT_K * 4) {
    const int kb = kb0 + qp;
    const bool valid = (kb < k_blks);
    const uint4 wlo = valid ? __ldg(w16 + kb * 2 + 0) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 whi = valid ? __ldg(w16 + kb * 2 + 1) : make_uint4(0u, 0u, 0u, 0u);
    const float d_my = valid ? __half2float(__ldg(srow + kb)) : 0.0f;
    const float sa = __shfl_sync(0xffffffffu, d_my, rr);
    const float sb = __shfl_sync(0xffffffffu, d_my, rr + 2);

    float cs[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    q8p_hmma_chunk_m8(cs, wlo.x, wlo.y, a16, kb, 0, valid);
    q8p_hmma_chunk_m8(cs, wlo.z, wlo.w, a16, kb, 1, valid);
    q8p_hmma_chunk_m8(cs, whi.x, whi.y, a16, kb, 2, valid);
    q8p_hmma_chunk_m8(cs, whi.z, whi.w, a16, kb, 3, valid);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[i] = fmaf(cs[i], ((i & 2) == 0) ? sa : sb, acc[i]);
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
  }

  __shared__ float smem[SPLIT_K][65];
  if (qp == 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r_loc = (lane & 1) + (i & 2) + 4 * h;
      const int t_loc = (i & 4) + (lane & 2) + (i & 1);
      smem[wid][t_loc * 8 + r_loc] = acc[i];
    }
  }
  __syncthreads();

  if (tid < 64) {
    const int t_loc = tid >> 3;
    const int r_loc = tid & 7;
    const int t = m_base + t_loc;
    const int r = row0 + r_loc;
    if (t < M_total && r < N) {
      float s = smem[0][tid];
#pragma unroll
      for (int w = 1; w < SPLIT_K; ++w) s += smem[w][tid];
      const size_t idx = static_cast<size_t>(t) * N + r;
      if constexpr (OUT_F32) {
        reinterpret_cast<float*>(C_void)[idx] = s;
      } else {
        reinterpret_cast<__half*>(C_void)[idx] = __float2half(s);
      }
    }
  }
#endif
}

// ---- Dynamic dlopen("libcublas.so.12") Volta Per-(Device, Stream) Prefill GEMM Pool (0-link dep!) --------

struct Ds41CublasApi {
  using Handle = void*;
  using Status = int;
  static constexpr int kOpN = 0;
  static constexpr int kOpT = 1;
  static constexpr int kR16F = 2;
  static constexpr int kR32F = 0;
  static constexpr int kCompute32F = 68;     // CUBLAS_COMPUTE_32F
  static constexpr int kGemmDefault = -1;    // CUBLAS_GEMM_DEFAULT
  static constexpr int kGemmDefaultTC = 99;  // CUBLAS_GEMM_DEFAULT_TENSOR_OP
  static constexpr int kMathTC = 1;          // CUBLAS_TENSOR_OP_MATH

  std::mutex mu;
  std::atomic<int> state{0};  // 0 = untried, 1 = ok, -1 = failed
  void* lib = nullptr;
  Status (*create_fn)(Handle*) = nullptr;
  Status (*destroy_fn)(Handle) = nullptr;
  Status (*set_stream_fn)(Handle, cudaStream_t) = nullptr;
  Status (*set_math_fn)(Handle, int) = nullptr;
  Status (*set_ws_fn)(Handle, void*, size_t) = nullptr;
  Status (*gemm_ex_fn)(Handle, int, int, int, int, int, const void*,
                       const void*, int, int, const void*, int, int,
                       const void*, void*, int, int, int, int) = nullptr;
  Status (*sgemm_fn)(Handle, int, int, int, int, int, const float*,
                     const float*, int, const float*, int,
                     const float*, float*, int) = nullptr;

  bool load() {
    const int st = state.load(std::memory_order_acquire);
    if (st != 0) return st > 0;
    std::lock_guard<std::mutex> lk(mu);
    const int st2 = state.load(std::memory_order_relaxed);
    if (st2 != 0) return st2 > 0;
    if (const char* e = std::getenv("VXDS_NO_CUBLAS_PREFILL"); e && std::atoi(e) != 0) {
      state.store(-1, std::memory_order_release);
      return false;
    }
    lib = vx::gpu::dlopen_cublas(reinterpret_cast<const void*>(&cudaGetDevice));
    if (!lib) {
      state.store(-1, std::memory_order_release);
      return false;
    }
    auto sym = [&](const char* nm) -> void* { return vx::gpu::dlsym_cublas(lib, nm); };
    create_fn = reinterpret_cast<decltype(create_fn)>(sym("cublasCreate_v2"));
    destroy_fn = reinterpret_cast<decltype(destroy_fn)>(sym("cublasDestroy_v2"));
    set_stream_fn = reinterpret_cast<decltype(set_stream_fn)>(sym("cublasSetStream_v2"));
    set_math_fn = reinterpret_cast<decltype(set_math_fn)>(sym("cublasSetMathMode"));
    set_ws_fn = reinterpret_cast<decltype(set_ws_fn)>(sym("cublasSetWorkspace_v2"));
    gemm_ex_fn = reinterpret_cast<decltype(gemm_ex_fn)>(sym("cublasGemmEx"));
    sgemm_fn = reinterpret_cast<decltype(sgemm_fn)>(sym("cublasSgemm_v2"));
    const bool ok = (create_fn && set_stream_fn && gemm_ex_fn);
    if (!ok) {
      vx::gpu::dlclose_cublas(lib);
      lib = nullptr;
      state.store(-1, std::memory_order_release);
      return false;
    }
    state.store(1, std::memory_order_release);
    return true;
  }
};

struct Ds41CublasSlot {
  std::atomic<uintptr_t> stream_key{0};  // 0 = free, 1 = null/default stream, else (uintptr_t)stream
  std::atomic<bool> ready{false};
  std::mutex slot_mu;  // per-stream lock: zero cross-stream contention between stream and aux_stream!
  void* handle = nullptr;
  void* ws = nullptr;
  size_t ws_bytes = 0;
  cudaStream_t bound_stream = nullptr;
  bool stream_bound = false;
  __half* w_f16 = nullptr;
  size_t w_f16_elems = 0;
};

struct Ds41CublasDev {
  static constexpr int kMaxStreamSlots = 8;
  static constexpr size_t kScratchElems = 12ULL * 1024ULL * 1024ULL;       // 24 MiB FP16 / 6M FP32
  static constexpr size_t kSmallScratchElems = 4ULL * 1024ULL * 1024ULL;   //  8 MiB OOM fallback
  static constexpr size_t kWsBytes = 4ULL * 1024ULL * 1024ULL;             //  4 MiB cuBLAS workspace
  std::mutex alloc_mu;  // ONLY locked once on first-time slot registration per stream
  Ds41CublasSlot slots[kMaxStreamSlots];
  // Fallback overflow slot if > 8 distinct streams are used on one device
  bool overflow_tried = false;
  bool overflow_usable = false;
  Ds41CublasSlot overflow;
  cudaEvent_t overflow_ev = nullptr;
  cudaStream_t overflow_last_stream = nullptr;
};

static Ds41CublasApi g_ds41_cublas_api;
static Ds41CublasDev g_ds41_cublas_dev[16];

// cublasSetStream_v2 detaches any previously attached user workspace; always bind stream BEFORE attaching S.ws,
// and only re-bind when stream actually changes (zero syscalls on per-stream fast path).
static bool bind_cublas_slot_stream_locked(Ds41CublasSlot& S, cudaStream_t stream) {
  if (S.stream_bound && S.bound_stream == stream) return true;
  if (g_ds41_cublas_api.set_stream_fn(S.handle, stream) != 0) {
    S.stream_bound = false;
    return false;
  }
  if (S.ws != nullptr && S.ws_bytes > 0 && g_ds41_cublas_api.set_ws_fn != nullptr) {
    if (g_ds41_cublas_api.set_ws_fn(S.handle, S.ws, S.ws_bytes) != 0) {
      S.stream_bound = false;
      return false;
    }
  }
  S.bound_stream = stream;
  S.stream_bound = true;
  return true;
}

static bool init_cublas_slot_handle(Ds41CublasSlot& S, cudaStream_t stream) {
  if (g_ds41_cublas_api.create_fn(&S.handle) != 0 || S.handle == nullptr) {
    S.handle = nullptr;
    return false;
  }
  if (g_ds41_cublas_api.set_math_fn) g_ds41_cublas_api.set_math_fn(S.handle, Ds41CublasApi::kMathTC);
  if (g_ds41_cublas_api.set_ws_fn && cudaMalloc(&S.ws, Ds41CublasDev::kWsBytes) == cudaSuccess) {
    S.ws_bytes = Ds41CublasDev::kWsBytes;
  } else {
    cudaGetLastError();
    S.ws = nullptr;
    S.ws_bytes = 0;
  }
  S.bound_stream = nullptr;
  S.stream_bound = false;
  if (!bind_cublas_slot_stream_locked(S, stream)) {
    if (S.ws != nullptr) {
      cudaFree(S.ws);
      S.ws = nullptr;
      S.ws_bytes = 0;
    }
    if (g_ds41_cublas_api.destroy_fn) g_ds41_cublas_api.destroy_fn(S.handle);
    S.handle = nullptr;
    return false;
  }
  return true;
}

static bool ensure_cublas_slot_scratch_locked(Ds41CublasSlot& S, bool gate_active,
                                              bool small_w_scratch = false) {
  if (S.w_f16 != nullptr) return true;
  // Codex R9 P0-2: Never call cudaMalloc() for lazy cuBLAS weight scratch under an uncommitted TP4 collective gate!
  if (!ds41_cublas_alloc_allowed(true, gate_active)) return false;
  if (!small_w_scratch) {
    if (cudaMalloc(&S.w_f16, Ds41CublasDev::kScratchElems * sizeof(__half)) == cudaSuccess) {
      S.w_f16_elems = Ds41CublasDev::kScratchElems;
      return true;
    }
    cudaGetLastError();
  }
  if (cudaMalloc(&S.w_f16, Ds41CublasDev::kSmallScratchElems * sizeof(__half)) == cudaSuccess) {
    S.w_f16_elems = Ds41CublasDev::kSmallScratchElems;
    return true;
  }
  cudaGetLastError();
  S.w_f16 = nullptr;
  S.w_f16_elems = 0;
  return false;
}

struct Ds41CublasLease {
  Ds41CublasDev* dev = nullptr;
  Ds41CublasSlot* slot = nullptr;
  cudaStream_t stream = nullptr;
  bool is_overflow = false;
  std::unique_lock<std::mutex> lk;

  ~Ds41CublasLease() {
    if (is_overflow && dev != nullptr) {
      if (dev->overflow_ev != nullptr) cudaEventRecord(dev->overflow_ev, stream);
      dev->overflow_last_stream = stream;
    }
  }
};

static bool acquire_ds41_cublas_lease(int dev, cudaStream_t stream, bool need_w_scratch, Ds41CublasLease& out,
                                      bool small_w_scratch = false) {
  if (dev < 0 || dev >= 16) return false;
  const bool gate_active = ds41_coll_gate_is_active_on_dev(dev);
  if (gate_active && g_ds41_cublas_api.state.load(std::memory_order_acquire) != 1) return false;
  if (!g_ds41_cublas_api.load()) return false;
  auto& D = g_ds41_cublas_dev[dev];
  const uintptr_t skey = (stream == nullptr) ? static_cast<uintptr_t>(1u) : reinterpret_cast<uintptr_t>(stream);

  // Lock-free lookup across per-stream slots (zero global mutex contention between stream & aux_stream!).
  for (int i = 0; i < Ds41CublasDev::kMaxStreamSlots; ++i) {
    if (D.slots[i].stream_key.load(std::memory_order_acquire) == skey &&
        D.slots[i].ready.load(std::memory_order_acquire)) {
      auto& S = D.slots[i];
      out.lk = std::unique_lock<std::mutex>(S.slot_mu);
      if (need_w_scratch && !ensure_cublas_slot_scratch_locked(S, gate_active, small_w_scratch)) return false;
      if (!bind_cublas_slot_stream_locked(S, stream)) return false;
      out.dev = &D;
      out.slot = &S;
      out.stream = stream;
      out.is_overflow = false;
      return true;
    }
  }

  // First-time registration for this (dev, stream) pair, or overflow slot if > 4 streams on one device.
  Ds41CublasSlot* chosen = nullptr;
  bool use_overflow = false;
  {
    std::lock_guard<std::mutex> alk(D.alloc_mu);
    for (int i = 0; i < Ds41CublasDev::kMaxStreamSlots; ++i) {
      if (D.slots[i].stream_key.load(std::memory_order_relaxed) == skey &&
          D.slots[i].ready.load(std::memory_order_relaxed)) {
        chosen = &D.slots[i];
        break;
      }
    }
    if (chosen == nullptr) {
      // Codex R9 P0-2: Under an active uncommitted TP4 collective gate, NEVER call cublasCreate(),
      // cublasDestroy(), cudaMalloc(), or cudaEventCreate() — only reuse already-initialized slots!
      if (!ds41_cublas_alloc_allowed(true, gate_active)) {
        if (!D.overflow_usable) return false;
        chosen = &D.overflow;
        use_overflow = true;
      } else {
        for (int i = 0; i < Ds41CublasDev::kMaxStreamSlots; ++i) {
          if (D.slots[i].stream_key.load(std::memory_order_relaxed) == 0u) {
            if (!init_cublas_slot_handle(D.slots[i], stream)) return false;
            D.slots[i].stream_key.store(skey, std::memory_order_release);
            D.slots[i].ready.store(true, std::memory_order_release);
            chosen = &D.slots[i];
            break;
          }
        }
      }
    }
    if (chosen == nullptr) {
      if (!D.overflow_tried) {
        if (!ds41_cublas_alloc_allowed(true, gate_active)) return false;
        D.overflow_tried = true;
        if (init_cublas_slot_handle(D.overflow, stream)) {
          cudaEventCreateWithFlags(&D.overflow_ev, cudaEventDisableTiming);
          D.overflow_usable = true;
        }
      }
      if (!D.overflow_usable) return false;
      chosen = &D.overflow;
      use_overflow = true;
    }
  }

  out.lk = std::unique_lock<std::mutex>(chosen->slot_mu);
  if (need_w_scratch && !ensure_cublas_slot_scratch_locked(*chosen, gate_active, small_w_scratch)) return false;
  if (use_overflow) {
    if (D.overflow_last_stream != nullptr && D.overflow_last_stream != stream && D.overflow_ev != nullptr) {
      cudaStreamWaitEvent(stream, D.overflow_ev, 0);
    }
  }
  if (!bind_cublas_slot_stream_locked(*chosen, stream)) return false;
  out.dev = &D;
  out.slot = chosen;
  out.stream = stream;
  out.is_overflow = use_overflow;
  return true;
}

// 2D-grid zero-division Q8P_BLK32 -> FP16 weight tile dequantizer (128-bit coalesced uint4 loads/stores + native HMUL2).
__global__ void __launch_bounds__(128, 8)
k_dequant_q8p_to_f16_sm70(const int8_t* __restrict__ W, const __half* __restrict__ S,
                          __half* __restrict__ dst, int N_rows, int K) {
  const int r = static_cast<int>(blockIdx.x) * 4 + static_cast<int>(threadIdx.y);
  const int c16 = static_cast<int>(blockIdx.y) * 32 + static_cast<int>(threadIdx.x);
  const int k16 = K >> 4;
  if (r >= N_rows || c16 >= k16) return;
  const int k_blks = K >> 5;
  const uint4 w16 = __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(r) * static_cast<size_t>(K)) + c16);
  const __half sc_h = __ldg(S + static_cast<size_t>(r) * static_cast<size_t>(k_blks) + (c16 >> 1));
  const __half2 sc2 = __half2half2(sc_h);

  auto deq4 = [&](uint32_t w4, uint32_t& o01, uint32_t& o23) {
    uint32_t h01 = 0u, h23 = 0u;
    vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(w4), h01, h23);
    const __half2 p01 = __hmul2(*reinterpret_cast<const __half2*>(&h01), sc2);
    const __half2 p23 = __hmul2(*reinterpret_cast<const __half2*>(&h23), sc2);
    o01 = *reinterpret_cast<const uint32_t*>(&p01);
    o23 = *reinterpret_cast<const uint32_t*>(&p23);
  };
  uint4 out0, out1;
  deq4(w16.x, out0.x, out0.y);
  deq4(w16.y, out0.z, out0.w);
  deq4(w16.z, out1.x, out1.y);
  deq4(w16.w, out1.z, out1.w);
  uint4* d8 = reinterpret_cast<uint4*>(dst + static_cast<size_t>(r) * static_cast<size_t>(K));
  d8[c16 * 2 + 0] = out0;
  d8[c16 * 2 + 1] = out1;
}

__device__ __forceinline__ uint32_t e4m3x2_lo_to_f16x2_div256_v(uint32_t w) {
  const uint32_t t = __byte_perm(w, 0u, 0x1404u);
  return (t & 0x80008000u) | ((t >> 1) & 0x3f803f80u);
}

__device__ __forceinline__ uint32_t e4m3x2_hi_to_f16x2_div256_v(uint32_t w) {
  const uint32_t t = __byte_perm(w, 0u, 0x3424u);
  return (t & 0x80008000u) | ((t >> 1) & 0x3f803f80u);
}

__device__ __forceinline__ float ue8m0_fast_f32_v(uint32_t e) {
  return (e == 0u) ? __uint_as_float(0x00400000u) : __uint_as_float(e << 23);
}

// 2D-grid zero-division FP8 E4M3 + UE8M0 (32x32) -> FP16 weight tile dequantizer (128-bit coalesced loads/stores).
__global__ void __launch_bounds__(128, 8)
k_dequant_fp8_to_f16_sm70(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                          __half* __restrict__ dst, int N_rows, int K) {
  const int r = static_cast<int>(blockIdx.x) * 4 + static_cast<int>(threadIdx.y);
  const int c16 = static_cast<int>(blockIdx.y) * 32 + static_cast<int>(threadIdx.x);
  const int k16 = K >> 4;
  if (r >= N_rows || c16 >= k16) return;
  const int k_blks = K >> 5;
  const uint4 w16 = __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(r) * static_cast<size_t>(K)) + c16);
  const uint32_t e8 = static_cast<uint32_t>(
      __ldg(S + static_cast<size_t>(r >> 5) * static_cast<size_t>(k_blks) + (c16 >> 1)));

  uint4 out0, out1;
  if (e8 >= 105u && e8 <= 134u) {
    // 2^(e8 - 119) is an exact normal FP16 power of 2 -> bit-exact single-instruction HMUL2!
    const uint16_t sc_bits = static_cast<uint16_t>((e8 - 104u) << 10);
    const uint32_t sc_pack = static_cast<uint32_t>(sc_bits) | (static_cast<uint32_t>(sc_bits) << 16);
    const __half2 sc2 = *reinterpret_cast<const __half2*>(&sc_pack);
    auto deq4_fast = [&](uint32_t w4, uint32_t& o01, uint32_t& o23) {
      const uint32_t h01 = e4m3x2_lo_to_f16x2_div256_v(w4);
      const uint32_t h23 = e4m3x2_hi_to_f16x2_div256_v(w4);
      const __half2 p01 = __hmul2(*reinterpret_cast<const __half2*>(&h01), sc2);
      const __half2 p23 = __hmul2(*reinterpret_cast<const __half2*>(&h23), sc2);
      o01 = *reinterpret_cast<const uint32_t*>(&p01);
      o23 = *reinterpret_cast<const uint32_t*>(&p23);
    };
    deq4_fast(w16.x, out0.x, out0.y);
    deq4_fast(w16.y, out0.z, out0.w);
    deq4_fast(w16.z, out1.x, out1.y);
    deq4_fast(w16.w, out1.z, out1.w);
  } else {
    const float sc256 = ue8m0_fast_f32_v(e8) * 256.0f;
    auto deq4_f32 = [&](uint32_t w4, uint32_t& o01, uint32_t& o23) {
      const uint32_t h01 = e4m3x2_lo_to_f16x2_div256_v(w4);
      const uint32_t h23 = e4m3x2_hi_to_f16x2_div256_v(w4);
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
      const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
      const __half2 p01 = __float22half2_rn(make_float2(f01.x * sc256, f01.y * sc256));
      const __half2 p23 = __float22half2_rn(make_float2(f23.x * sc256, f23.y * sc256));
      o01 = *reinterpret_cast<const uint32_t*>(&p01);
      o23 = *reinterpret_cast<const uint32_t*>(&p23);
    };
    deq4_f32(w16.x, out0.x, out0.y);
    deq4_f32(w16.y, out0.z, out0.w);
    deq4_f32(w16.z, out1.x, out1.y);
    deq4_f32(w16.w, out1.z, out1.w);
  }
  uint4* d8 = reinterpret_cast<uint4*>(dst + static_cast<size_t>(r) * static_cast<size_t>(K));
  d8[c16 * 2 + 0] = out0;
  d8[c16 * 2 + 1] = out1;
}

__global__ void __launch_bounds__(256, 4)
k_cast_f16_to_f32_vec8_sm70(const __half* __restrict__ src, float* __restrict__ dst, size_t n_vec8) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vec8) return;
  const uint4 h8 = __ldg(reinterpret_cast<const uint4*>(src) + idx);
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h8.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h8.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h8.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h8.w));
  float4* d4 = reinterpret_cast<float4*>(dst);
  d4[idx * 2 + 0] = make_float4(f0.x, f0.y, f1.x, f1.y);
  d4[idx * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
}

__global__ void __launch_bounds__(256, 4)
k_cast_f16_to_f32_scalar_sm70(const __half* __restrict__ src, float* __restrict__ dst, size_t n_elems) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_elems) return;
  dst[idx] = __half2float(__ldg(src + idx));
}

template <bool OUT_F32>
static bool try_cublas_linear_q8p(const __half* A, const int8_t* W, const __half* S,
                                  void* C, int M, int N, int K, cudaStream_t stream) {
  if (M < 64 || (K & 31) != 0 || K <= 0 || N <= 0) return false;
  if ((reinterpret_cast<uintptr_t>(W) & 15u) != 0u) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  Ds41CublasLease lease;
  if (!acquire_ds41_cublas_lease(dev, stream, true, lease)) return false;

  const int max_n_tile = static_cast<int>(lease.slot->w_f16_elems / static_cast<size_t>(K)) & ~7;
  if (max_n_tile < 8) return false;

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const int k_blks = K >> 5;
  const dim3 blk(32, 4);
  const unsigned grd_y = static_cast<unsigned>(((K >> 4) + 31) / 32);
  const size_t tile_bytes = static_cast<size_t>(std::min(max_n_tile, N)) * static_cast<size_t>(K) * sizeof(__half);
#if defined(CX_ARCH_PACK_ADA)
  const auto ada_tel = vx::arch::ada::query_ada_telemetry(dev, stream);
  const auto& ada_env = vx::arch::ada::cached_ada_env_config();
  vx::arch::ada::AdaL2PersistGuard l2_guard(
      stream, ada_tel, ada_env, vx::arch::ada::AdaWorkloadKind::Prefill,
      (ada_tel.cc() >= 89) ? static_cast<void*>(lease.slot->w_f16) : nullptr, tile_bytes);
#else
  (void)tile_bytes;
#endif
  for (int n0 = 0; n0 < N; n0 += max_n_tile) {
    const int nc = std::min(max_n_tile, N - n0);
    const dim3 grd(static_cast<unsigned>((nc + 3) / 4), grd_y);
    k_dequant_q8p_to_f16_sm70<<<grd, blk, 0, stream>>>(
        W + static_cast<size_t>(n0) * static_cast<size_t>(K),
        S + static_cast<size_t>(n0) * static_cast<size_t>(k_blks),
        lease.slot->w_f16, nc, K);
    void* c_ptr = OUT_F32 ? static_cast<void*>(reinterpret_cast<float*>(C) + n0)
                          : static_cast<void*>(reinterpret_cast<__half*>(C) + n0);
    const int rc = g_ds41_cublas_api.gemm_ex_fn(
        lease.slot->handle, Ds41CublasApi::kOpT, Ds41CublasApi::kOpN,
        nc, M, K, &alpha,
        lease.slot->w_f16, Ds41CublasApi::kR16F, K,
        A, Ds41CublasApi::kR16F, K,
        &beta,
        c_ptr, OUT_F32 ? Ds41CublasApi::kR32F : Ds41CublasApi::kR16F, N,
        Ds41CublasApi::kCompute32F, Ds41CublasApi::kGemmDefaultTC);
    if (rc != 0) return false;
  }
  return true;
}

template <bool OUT_F32>
static bool try_cublas_linear_fp8_impl(const __half* A, const uint8_t* W, const uint8_t* S,
                                       void* C, int M, int N, int K, cudaStream_t stream) {
  if (M <= 16 || (K & 31) != 0 || K <= 0 || N <= 0) return false;
  if ((reinterpret_cast<uintptr_t>(W) & 15u) != 0u) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  Ds41CublasLease lease;
  if (!acquire_ds41_cublas_lease(dev, stream, true, lease)) return false;

  // Tile N in multiples of 32 so S_e8m0[n0 >> 5] stays 100% aligned to 32-row scale superblocks!
  const int max_n_tile = static_cast<int>(lease.slot->w_f16_elems / static_cast<size_t>(K)) & ~31;
  if (max_n_tile < 32) return false;

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const int k_blks = K >> 5;
  const dim3 blk(32, 4);
  const unsigned grd_y = static_cast<unsigned>(((K >> 4) + 31) / 32);
  for (int n0 = 0; n0 < N; n0 += max_n_tile) {
    const int nc = std::min(max_n_tile, N - n0);
    const dim3 grd(static_cast<unsigned>((nc + 3) / 4), grd_y);
    k_dequant_fp8_to_f16_sm70<<<grd, blk, 0, stream>>>(
        W + static_cast<size_t>(n0) * static_cast<size_t>(K),
        S + static_cast<size_t>(n0 >> 5) * static_cast<size_t>(k_blks),
        lease.slot->w_f16, nc, K);
    void* c_ptr = OUT_F32 ? static_cast<void*>(reinterpret_cast<float*>(C) + n0)
                          : static_cast<void*>(reinterpret_cast<__half*>(C) + n0);
    const int rc = g_ds41_cublas_api.gemm_ex_fn(
        lease.slot->handle, Ds41CublasApi::kOpT, Ds41CublasApi::kOpN,
        nc, M, K, &alpha,
        lease.slot->w_f16, Ds41CublasApi::kR16F, K,
        A, Ds41CublasApi::kR16F, K,
        &beta,
        c_ptr, OUT_F32 ? Ds41CublasApi::kR32F : Ds41CublasApi::kR16F, N,
        Ds41CublasApi::kCompute32F, Ds41CublasApi::kGemmDefaultTC);
    if (rc != 0) return false;
  }
  return true;
}

template <bool OUT_F32>
void dispatch_linear_q8p_sm70(const __half* A, const int8_t* W, const __half* S,
                              void* C, int M, int N, int K, cudaStream_t stream,
                              bool allow_cublas = true, bool* cublas_failed_out = nullptr) {
  if (M <= 0 || N <= 0 || K <= 0) return;
#if defined(CX_ARCH_PACK_BLACKWELL)
  if (M >= 32 && vx::arch::blackwell::bw_ds41_try_linear_q8p(
          A, W, S, OUT_F32 ? nullptr : reinterpret_cast<__half*>(C),
          OUT_F32 ? reinterpret_cast<float*>(C) : nullptr, M, N, K, stream)) {
    return;
  }
#endif
  if (allow_cublas && ds41_cublas_available() && M >= 64) {
    if (try_cublas_linear_q8p<OUT_F32>(A, W, S, C, M, N, K, stream)) return;
    if (cublas_failed_out != nullptr) {
      *cublas_failed_out = true;
      return;
    }
  }
  const int cc_q8 = ds41_vtq_cached_cc_packed();
  const int cc_maj_q8 = cc_q8 / 10;
  if (M == 1) {
    if (cc_maj_q8 >= 8 && K >= 1024 && N <= 2048) {
      k_linear_q8p_m1_coop_sm80<1, 4, OUT_F32><<<N, 128, 0, stream>>>(A, W, S, C, N, K);
    } else if (cc_q8 == 80 && K >= 1024 && N <= 20480) {
      const int grd = (N + 1) / 2;
      k_linear_q8p_m1_coop_sm80<2, 2, OUT_F32><<<grd, 128, 0, stream>>>(A, W, S, C, N, K);
    } else if (cc_maj_q8 >= 8 && N >= 2048) {
      const int grd = (N + 7) / 8;
      k_linear_q8p_m1_2row_sm80<4, OUT_F32><<<grd, 128, 0, stream>>>(A, W, S, C, N, K);
    } else if (N >= 1536 && (K & 31) == 0 && (K >> 5) >= 32) {
      const int grd = (N + 7) / 8;  // 4 warps/CTA * 2 rows/warp = 8 rows/CTA -> high SM saturation!
      k_linear_q8p_m1_2row_sm70<4, OUT_F32><<<grd, 128, 0, stream>>>(A, W, S, C, N, K);
    } else if (N <= 1024) {
      const int grd = (N + 1) / 2;
      k_linear_q8p_m1_sm70<2, OUT_F32><<<grd, 64, 0, stream>>>(A, W, S, C, N, K);
    } else if (N <= 4096) {
      const int grd = (N + 3) / 4;
      k_linear_q8p_m1_sm70<4, OUT_F32><<<grd, 128, 0, stream>>>(A, W, S, C, N, K);
    } else {
      const int grd = (N + 7) / 8;
      k_linear_q8p_m1_sm70<8, OUT_F32><<<grd, 256, 0, stream>>>(A, W, S, C, N, K);
    }
    return;
  }
  if (M >= 2 && M <= 16 && (K & 31) == 0 && (N & 7) == 0 && N <= 1536 && K >= 1024) {
    const int grd = (N + 7) / 8;
    if (N <= 768 && K >= 2048) {
      for (int mb = 0; mb < M; mb += 8) {
        k_linear_q8p_tc_splitk_sm70<8, OUT_F32><<<grd, 256, 0, stream>>>(A, W, S, C, M, mb, N, K);
      }
    } else {
      for (int mb = 0; mb < M; mb += 8) {
        k_linear_q8p_tc_splitk_sm70<4, OUT_F32><<<grd, 128, 0, stream>>>(A, W, S, C, M, mb, N, K);
      }
    }
    return;
  }
  if (ds41_vtq_is_ampere_plus() && (K & 31) == 0 && (N & 15) == 0 && N > 1536) {
    auto launch_w16 = [&]<int kWarps>() {
      const int grd = (N + kWarps * 16 - 1) / (kWarps * 16);
      if (M <= 8) {
        k_linear_q8p_tc_m16_sm80<kWarps, 1, OUT_F32><<<grd, kWarps * 32, 0, stream>>>(A, W, S, C, M, 0, N, K);
      } else {
        for (int mb = 0; mb < M; mb += 16) {
          if (M - mb <= 8) {
            k_linear_q8p_tc_m16_sm80<kWarps, 1, OUT_F32><<<grd, kWarps * 32, 0, stream>>>(A, W, S, C, M, mb, N, K);
          } else {
            k_linear_q8p_tc_m16_sm80<kWarps, 2, OUT_F32><<<grd, kWarps * 32, 0, stream>>>(A, W, S, C, M, mb, N, K);
          }
        }
      }
    };
    if (N >= 8192) {
      launch_w16.template operator()<4>();
    } else {
      launch_w16.template operator()<2>();
    }
    return;
  }
  auto launch_w = [&]<int kWarps>() {
    const int grd = (N + kWarps * 8 - 1) / (kWarps * 8);
    if (M <= 8) {
      k_linear_q8p_tc_sm70<kWarps, 1, OUT_F32><<<grd, kWarps * 32, 0, stream>>>(A, W, S, C, M, 0, N, K);
    } else {
      for (int mb = 0; mb < M; mb += 16) {
        if (M - mb <= 8) {
          k_linear_q8p_tc_sm70<kWarps, 1, OUT_F32><<<grd, kWarps * 32, 0, stream>>>(A, W, S, C, M, mb, N, K);
        } else {
          k_linear_q8p_tc_sm70<kWarps, 2, OUT_F32><<<grd, kWarps * 32, 0, stream>>>(A, W, S, C, M, mb, N, K);
        }
      }
    }
  };
  if (N >= 4096) {
    launch_w.template operator()<4>();
  } else if (N > 1536) {
    launch_w.template operator()<2>();
  } else {
    launch_w.template operator()<1>();
  }
}

// ---- Wave 6C Lever 3: Native Q8P_BLK32 Block-Diagonal `attn.wo_a` (100% Lossless on GGUF Q8_0!) ----
// o: [M, n_groups, grp_in] FP16, W: [n_groups * o_lora_rank, grp_in] int8, S: [n_groups * o_lora_rank, grp_in/32] FP16
// out: [M, n_groups, o_lora_rank] FP16. Exact 0-spill sm_70 mirror of k_linear_q8p_{m1,tc,tc_splitk}_sm70!

__global__ void __launch_bounds__(128, 8)
k_blockdiag_woa_q8p_m1_coop2(const __half* __restrict__ o,
                             const int8_t* __restrict__ W,
                             const __half* __restrict__ S,
                             __half* __restrict__ out,
                             int n_groups, int o_lora_rank, int grp_in) {
  // 2 rows/CTA x 2 warps/row cooperative Split-K -> 2x warps/SM on A100!
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r_loc = wid >> 1;
  const int ks = wid & 1;
  const int N_tot = n_groups * o_lora_rank;
  const int row = static_cast<int>(blockIdx.x) * 2 + r_loc;
  const bool valid = (row < N_tot);
  const int g = valid ? (row / o_lora_rank) : 0;
  const int k_blks = grp_in >> 5;
  const int k16_cnt = grp_in >> 4;
  const int c_beg = (k16_cnt * ks) >> 1;
  const int c_end = (k16_cnt * (ks + 1)) >> 1;
  float acc = 0.0f;
  if (valid) {
    const uint4* w16 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * static_cast<size_t>(grp_in));
    const uint4* a8 = reinterpret_cast<const uint4*>(o + static_cast<size_t>(g) * static_cast<size_t>(grp_in));
    const __half* srow = S + static_cast<size_t>(row) * static_cast<size_t>(k_blks);
    for (int c16 = c_beg + lane; c16 < c_end; c16 += 32) {
      const uint4 wv = __ldg(w16 + c16);
      const uint4 a0 = __ldg(a8 + c16 * 2 + 0);
      const uint4 a1 = __ldg(a8 + c16 * 2 + 1);
      const float sc = __half2float(__ldg(srow + (c16 >> 1)));
      acc = fmaf(dot_s8x16_f16x16_div256_f32(wv, a0, a1), sc, acc);
    }
    acc = warp_sum_v(acc);
  }
  __shared__ float s_part[2][2];
  if (lane == 0) s_part[r_loc][ks] = acc;
  __syncthreads();
  if (ks == 0 && lane == 0 && valid) {
    out[row] = __float2half((s_part[r_loc][0] + s_part[r_loc][1]) * 256.0f);
  }
}

template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32, VX_CLAMP_MIN_BLOCKS(WARPS * 32, 8))
k_blockdiag_woa_q8p_m1_sm70(const __half* __restrict__ o,
                            const int8_t* __restrict__ W,
                            const __half* __restrict__ S,
                            __half* __restrict__ out,
                            int n_groups, int o_lora_rank, int grp_in) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int N_tot = n_groups * o_lora_rank;
  const int row = static_cast<int>(blockIdx.x) * WARPS + wid;
  if (row >= N_tot) return;

  const int g = row / o_lora_rank;
  const int k_blks = grp_in >> 5;
  const int k16_cnt = grp_in >> 4;
  const uint4* w16 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * static_cast<size_t>(grp_in));
  const uint4* a8 = reinterpret_cast<const uint4*>(o + static_cast<size_t>(g) * static_cast<size_t>(grp_in));
  const __half* srow = S + static_cast<size_t>(row) * static_cast<size_t>(k_blks);

  float acc = 0.0f;
  for (int c16 = lane; c16 < k16_cnt; c16 += 32) {
    const uint4 wv = __ldg(w16 + c16);
    const uint4 a0 = __ldg(a8 + c16 * 2 + 0);
    const uint4 a1 = __ldg(a8 + c16 * 2 + 1);
    const float sc = __half2float(__ldg(srow + (c16 >> 1)));
    acc = fmaf(dot_s8x16_f16x16_div256_f32(wv, a0, a1), sc, acc);
  }
  acc = warp_sum_v(acc) * 256.0f;
  if (lane == 0) {
    out[row] = __float2half(acc);
  }
}

template <int WARPS, int NP>
__global__ void __launch_bounds__(WARPS * 32, (NP == 1) ? ((WARPS >= 4) ? 6 : 8) : 4)
k_blockdiag_woa_q8p_tc_sm70(const __half* __restrict__ o,
                            const int8_t* __restrict__ W,
                            const __half* __restrict__ S,
                            __half* __restrict__ out,
                            int M_total, int m_base,
                            int n_groups, int o_lora_rank, int grp_in) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int N_tot = n_groups * o_lora_rank;
  const int row0 = (static_cast<int>(blockIdx.x) * WARPS + wid) * 8;
  if (row0 >= N_tot) return;

  const int g = row0 / o_lora_rank;
  const int my_row = (row0 + gid < N_tot) ? (row0 + gid) : (N_tot - 1);
  const int k_blks = grp_in >> 5;
  const int m_lim = min(M_total, m_base + 8 * NP);
  const uint2* w8 = reinterpret_cast<const uint2*>(W + static_cast<size_t>(my_row) * static_cast<size_t>(grp_in));
  const __half* srow = S + static_cast<size_t>(my_row) * static_cast<size_t>(k_blks);
  const size_t o_stride = static_cast<size_t>(n_groups) * static_cast<size_t>(grp_in);
  const size_t g_off = static_cast<size_t>(g) * static_cast<size_t>(grp_in);
  const int sc_lane0 = (2 * tid4) * 4;
  const int sc_lane1 = sc_lane0 + 4;

  constexpr int NP16 = (NP + 1) >> 1;
  float acc[NP16][4];
#pragma unroll
  for (int p = 0; p < NP16; ++p) acc[p][0] = acc[p][1] = acc[p][2] = acc[p][3] = 0.0f;

  for (int kb = 0; kb < k_blks; ++kb) {
    const uint2 wv = __ldg(w8 + kb * 4 + tid4);
    const float d_my = __half2float(__ldg(srow + kb));
    const float sc0 = __shfl_sync(0xffffffffu, d_my, sc_lane0);
    const float sc1 = __shfl_sync(0xffffffffu, d_my, sc_lane1);
    uint32_t b0, b1, b2, b3;
    vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wv.x), b0, b1);
    vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wv.y), b2, b3);
#pragma unroll
    for (int p = 0; p < NP16; ++p) {
      const int t0 = m_base + 16 * p + gid;
      const int t1 = t0 + 8;
      const uint4 av0 = (t0 < m_lim)
                            ? __ldg(reinterpret_cast<const uint4*>(o + static_cast<size_t>(t0) * o_stride + g_off) +
                                    kb * 4 + tid4)
                            : make_uint4(0u, 0u, 0u, 0u);
      const uint4 av1 = (t1 < m_lim)
                            ? __ldg(reinterpret_cast<const uint4*>(o + static_cast<size_t>(t1) * o_stride + g_off) +
                                    kb * 4 + tid4)
                            : make_uint4(0u, 0u, 0u, 0u);
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      mma_m16n8k16_f16_vtq(d0, d1, d2, d3, av0.x, av1.x, av0.y, av1.y, b0, b1);
      mma_m16n8k16_f16_vtq(d0, d1, d2, d3, av0.z, av1.z, av0.w, av1.w, b2, b3);
      acc[p][0] = fmaf(d0, sc0, acc[p][0]);
      acc[p][1] = fmaf(d1, sc1, acc[p][1]);
      acc[p][2] = fmaf(d2, sc0, acc[p][2]);
      acc[p][3] = fmaf(d3, sc1, acc[p][3]);
    }
  }

  const int r0 = row0 + 2 * tid4;
  const int r1 = r0 + 1;
#pragma unroll
  for (int p = 0; p < NP16; ++p) {
    const int t0 = m_base + 16 * p + gid;
    const int t1 = t0 + 8;
    if (t0 < m_lim) {
      if (r0 < N_tot) out[static_cast<size_t>(t0) * static_cast<size_t>(N_tot) + r0] = __float2half(acc[p][0]);
      if (r1 < N_tot) out[static_cast<size_t>(t0) * static_cast<size_t>(N_tot) + r1] = __float2half(acc[p][1]);
    }
    if (t1 < m_lim) {
      if (r0 < N_tot) out[static_cast<size_t>(t1) * static_cast<size_t>(N_tot) + r0] = __float2half(acc[p][2]);
      if (r1 < N_tot) out[static_cast<size_t>(t1) * static_cast<size_t>(N_tot) + r1] = __float2half(acc[p][3]);
    }
  }
#else
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int qp = (lane & 15) >> 2;
  const int t4 = lane & 3;
  const int h = lane >> 4;
  const int N_tot = n_groups * o_lora_rank;
  const int row0 = (static_cast<int>(blockIdx.x) * WARPS + wid) * 8;
  if (row0 >= N_tot) return;

  const int g = row0 / o_lora_rank;
  const int my_row = (row0 + t4 + 4 * h < N_tot) ? (row0 + t4 + 4 * h) : (N_tot - 1);
  const int my_tok = t4 + 4 * h;
  const int rr = 4 * qp + (lane & 1) + (lane & 16);
  const int k_blks = grp_in >> 5;
  const int k_blks_round = (k_blks + 3) & ~3;
  const uint4* w16 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(my_row) * static_cast<size_t>(grp_in));
  const __half* srow = S + static_cast<size_t>(my_row) * static_cast<size_t>(k_blks);
  const size_t o_stride = static_cast<size_t>(n_groups) * static_cast<size_t>(grp_in);
  const size_t g_off = static_cast<size_t>(g) * static_cast<size_t>(grp_in);

  float acc[NP][8];
#pragma unroll
  for (int p = 0; p < NP; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[p][i] = 0.0f;
  }

  for (int kb0 = 0; kb0 < k_blks_round; kb0 += 4) {
    const int kb = kb0 + qp;
    const bool valid = (kb < k_blks);
    const uint4 wlo = valid ? __ldg(w16 + kb * 2 + 0) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 whi = valid ? __ldg(w16 + kb * 2 + 1) : make_uint4(0u, 0u, 0u, 0u);
    const float d_my = valid ? __half2float(__ldg(srow + kb)) : 0.0f;
    const float sa = __shfl_sync(0xffffffffu, d_my, rr);
    const float sb = __shfl_sync(0xffffffffu, d_my, rr + 2);

    float cs[NP][8];
#pragma unroll
    for (int p = 0; p < NP; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) cs[p][i] = 0.0f;
    }
    auto mma_pair = [&](uint32_t wa, uint32_t wb, int c) {
      uint32_t a0, a1, a2, a3;
      vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wa), a0, a1);
      vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wb), a2, a3);
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        const int t = m_base + 8 * p + my_tok;
        const uint4 bv = (valid && t < M_total)
                             ? __ldg(reinterpret_cast<const uint4*>(o + static_cast<size_t>(t) * o_stride + g_off) +
                                     kb * 4 + c)
                             : make_uint4(0u, 0u, 0u, 0u);
        hmma884_q8p(cs[p], a0, a1, bv.x, bv.y);
        hmma884_q8p(cs[p], a2, a3, bv.z, bv.w);
      }
    };
    mma_pair(wlo.x, wlo.y, 0);
    mma_pair(wlo.z, wlo.w, 1);
    mma_pair(whi.x, whi.y, 2);
    mma_pair(whi.z, whi.w, 3);

#pragma unroll
    for (int p = 0; p < NP; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[p][i] = fmaf(cs[p][i], ((i & 2) == 0) ? sa : sb, acc[p][i]);
      }
    }
  }

#pragma unroll
  for (int p = 0; p < NP; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 4);
      acc[p][i] += __shfl_xor_sync(0xffffffffu, acc[p][i], 8);
    }
  }

  if (qp == 0) {
#pragma unroll
    for (int p = 0; p < NP; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = row0 + (lane & 1) + (i & 2) + 4 * h;
        const int t = m_base + 8 * p + (i & 4) + (lane & 2) + (i & 1);
        if (t < M_total && r < N_tot) {
          out[static_cast<size_t>(t) * static_cast<size_t>(N_tot) + r] = __float2half(acc[p][i]);
        }
      }
    }
  }
#endif
}

template <int SPLIT_K>
__global__ void __launch_bounds__(SPLIT_K * 32, (SPLIT_K <= 4) ? 8 : 4)
k_blockdiag_woa_q8p_tc_splitk_sm70(const __half* __restrict__ o,
                                   const int8_t* __restrict__ W,
                                   const __half* __restrict__ S,
                                   __half* __restrict__ out,
                                   int M_total, int m_base,
                                   int n_groups, int o_lora_rank, int grp_in) {
  static_assert(SPLIT_K == 4 || SPLIT_K == 8, "SPLIT_K must be 4 or 8");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int N_tot = n_groups * o_lora_rank;
  const int row0 = static_cast<int>(blockIdx.x) * 8;
  if (row0 >= N_tot) return;

  const int g = row0 / o_lora_rank;
  const int my_row = (row0 + gid < N_tot) ? (row0 + gid) : (N_tot - 1);
  const int k_blks = grp_in >> 5;
  const int m_lim = min(M_total, m_base + 8);
  const uint2* w8 = reinterpret_cast<const uint2*>(W + static_cast<size_t>(my_row) * static_cast<size_t>(grp_in));
  const __half* srow = S + static_cast<size_t>(my_row) * static_cast<size_t>(k_blks);
  const int t_act = m_base + gid;
  const size_t o_stride = static_cast<size_t>(n_groups) * static_cast<size_t>(grp_in);
  const size_t g_off = static_cast<size_t>(g) * static_cast<size_t>(grp_in);
  const uint4* a16 =
      (t_act < m_lim) ? reinterpret_cast<const uint4*>(o + static_cast<size_t>(t_act) * o_stride + g_off) : nullptr;
  const int sc_lane0 = (2 * tid4) * 4;
  const int sc_lane1 = sc_lane0 + 4;

  float acc0 = 0.0f, acc1 = 0.0f;
  for (int kb = wid; kb < k_blks; kb += SPLIT_K) {
    const uint2 wv = __ldg(w8 + kb * 4 + tid4);
    const float d_my = __half2float(__ldg(srow + kb));
    const float sc0 = __shfl_sync(0xffffffffu, d_my, sc_lane0);
    const float sc1 = __shfl_sync(0xffffffffu, d_my, sc_lane1);
    uint32_t b0, b1, b2, b3;
    vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wv.x), b0, b1);
    vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wv.y), b2, b3);
    const uint4 av = (a16 != nullptr) ? __ldg(a16 + kb * 4 + tid4) : make_uint4(0u, 0u, 0u, 0u);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    mma_m16n8k16_f16_vtq(d0, d1, d2, d3, av.x, 0u, av.y, 0u, b0, b1);
    mma_m16n8k16_f16_vtq(d0, d1, d2, d3, av.z, 0u, av.w, 0u, b2, b3);
    acc0 = fmaf(d0, sc0, acc0);
    acc1 = fmaf(d1, sc1, acc1);
  }

  __shared__ float smem[SPLIT_K][65];
  smem[wid][gid * 8 + 2 * tid4 + 0] = acc0;
  smem[wid][gid * 8 + 2 * tid4 + 1] = acc1;
  __syncthreads();

  if (tid < 64) {
    const int t_loc = tid >> 3;
    const int r_loc = tid & 7;
    const int t = m_base + t_loc;
    const int r = row0 + r_loc;
    if (t < m_lim && r < N_tot) {
      float s = smem[0][tid];
#pragma unroll
      for (int w = 1; w < SPLIT_K; ++w) s += smem[w][tid];
      out[static_cast<size_t>(t) * static_cast<size_t>(N_tot) + r] = __float2half(s);
    }
  }
#else
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane & 15) >> 2;
  const int t4 = lane & 3;
  const int h = lane >> 4;
  const int N_tot = n_groups * o_lora_rank;
  const int row0 = static_cast<int>(blockIdx.x) * 8;
  if (row0 >= N_tot) return;

  const int g = row0 / o_lora_rank;
  const int my_row = (row0 + t4 + 4 * h < N_tot) ? (row0 + t4 + 4 * h) : (N_tot - 1);
  const int my_tok = t4 + 4 * h;
  const int rr = 4 * qp + (lane & 1) + (lane & 16);
  const int k_blks = grp_in >> 5;
  const int k_blks_round = (k_blks + 3) & ~3;
  const uint4* w16 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(my_row) * static_cast<size_t>(grp_in));
  const __half* srow = S + static_cast<size_t>(my_row) * static_cast<size_t>(k_blks);
  const int t_act = m_base + my_tok;
  const size_t o_stride = static_cast<size_t>(n_groups) * static_cast<size_t>(grp_in);
  const size_t g_off = static_cast<size_t>(g) * static_cast<size_t>(grp_in);
  const uint4* a16 =
      (t_act < M_total) ? reinterpret_cast<const uint4*>(o + static_cast<size_t>(t_act) * o_stride + g_off) : nullptr;

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int kb0 = wid * 4; kb0 < k_blks_round; kb0 += SPLIT_K * 4) {
    const int kb = kb0 + qp;
    const bool valid = (kb < k_blks);
    const uint4 wlo = valid ? __ldg(w16 + kb * 2 + 0) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 whi = valid ? __ldg(w16 + kb * 2 + 1) : make_uint4(0u, 0u, 0u, 0u);
    const float d_my = valid ? __half2float(__ldg(srow + kb)) : 0.0f;
    const float sa = __shfl_sync(0xffffffffu, d_my, rr);
    const float sb = __shfl_sync(0xffffffffu, d_my, rr + 2);

    float cs[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    q8p_hmma_chunk_m8(cs, wlo.x, wlo.y, a16, kb, 0, valid);
    q8p_hmma_chunk_m8(cs, wlo.z, wlo.w, a16, kb, 1, valid);
    q8p_hmma_chunk_m8(cs, whi.x, whi.y, a16, kb, 2, valid);
    q8p_hmma_chunk_m8(cs, whi.z, whi.w, a16, kb, 3, valid);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[i] = fmaf(cs[i], ((i & 2) == 0) ? sa : sb, acc[i]);
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
  }

  __shared__ float smem[SPLIT_K][65];
  if (qp == 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r_loc = (lane & 1) + (i & 2) + 4 * h;
      const int t_loc = (i & 4) + (lane & 2) + (i & 1);
      smem[wid][t_loc * 8 + r_loc] = acc[i];
    }
  }
  __syncthreads();

  if (tid < 64) {
    const int t_loc = tid >> 3;
    const int r_loc = tid & 7;
    const int t = m_base + t_loc;
    const int r = row0 + r_loc;
    if (t < M_total && r < N_tot) {
      float s = smem[0][tid];
#pragma unroll
      for (int w = 1; w < SPLIT_K; ++w) s += smem[w][tid];
      out[static_cast<size_t>(t) * static_cast<size_t>(N_tot) + r] = __float2half(s);
    }
  }
#endif
}

static bool try_cublas_blockdiag_woa_q8p(const __half* o, const int8_t* wo_a_i8, const __half* wo_a_s,
                                         __half* out, int M, int n_groups, int o_lora_rank, int grp_in,
                                         cudaStream_t stream) {
  if (M < 64 || n_groups <= 0 || o_lora_rank <= 0 || grp_in <= 0 || (grp_in & 31) != 0) return false;
  if ((reinterpret_cast<uintptr_t>(wo_a_i8) & 15u) != 0u) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  Ds41CublasLease lease;
  if (!acquire_ds41_cublas_lease(dev, stream, true, lease)) return false;

  const int max_n_tile = static_cast<int>(lease.slot->w_f16_elems / static_cast<size_t>(grp_in)) & ~7;
  if (max_n_tile < 8) return false;

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const int k_blks = grp_in >> 5;
  const int ldb = n_groups * grp_in;
  const int ldc = n_groups * o_lora_rank;
  const dim3 blk(32, 4);
  const unsigned grd_y = static_cast<unsigned>(((grp_in >> 4) + 31) / 32);

  // Wave 6C.2: Batch Q8P->FP16 dequant across up to `max_g_tile` contiguous groups in ONE kernel launch
  // (`w_f16` holds up to 3 groups = 24 MiB on TP1, all 2 groups = 16 MiB on TP4), then dispatch standard
  // non-overlapping per-group `cublasGemmEx`. Avoids `cublasGemmStridedBatchedEx`'s interleaved `strideC < ldc`
  // overlap contract hazard AND saves +30-80 MiB of separate CUDA 12 lazy-loaded batched cubin VRAM!
  const int max_g_tile = ds41_woa_q8p_group_tile(max_n_tile, n_groups, o_lora_rank);
  if (max_g_tile >= 2) {
    const size_t grp_elems = static_cast<size_t>(o_lora_rank) * static_cast<size_t>(grp_in);
    for (int g = 0; g < n_groups; g += max_g_tile) {
      const int bg = std::min(max_g_tile, n_groups - g);
      const int nc_tot = bg * o_lora_rank;
      const size_t r_off = static_cast<size_t>(g) * static_cast<size_t>(o_lora_rank);
      const dim3 grd(static_cast<unsigned>((nc_tot + 3) / 4), grd_y);
      k_dequant_q8p_to_f16_sm70<<<grd, blk, 0, stream>>>(
          wo_a_i8 + r_off * static_cast<size_t>(grp_in),
          wo_a_s + r_off * static_cast<size_t>(k_blks),
          lease.slot->w_f16, nc_tot, grp_in);
      for (int bi = 0; bi < bg; ++bi) {
        const int gg = g + bi;
        const __half* w_bi = lease.slot->w_f16 + static_cast<size_t>(bi) * grp_elems;
        const __half* o_g = o + static_cast<size_t>(gg) * static_cast<size_t>(grp_in);
        __half* out_g = out + static_cast<size_t>(gg) * static_cast<size_t>(o_lora_rank);
        const int rc = g_ds41_cublas_api.gemm_ex_fn(
            lease.slot->handle, Ds41CublasApi::kOpT, Ds41CublasApi::kOpN,
            o_lora_rank, M, grp_in, &alpha,
            w_bi, Ds41CublasApi::kR16F, grp_in,
            o_g, Ds41CublasApi::kR16F, ldb,
            &beta,
            out_g, Ds41CublasApi::kR16F, ldc,
            Ds41CublasApi::kCompute32F, Ds41CublasApi::kGemmDefaultTC);
        if (rc != 0) return false;
      }
    }
    return true;
  }

  for (int g = 0; g < n_groups; ++g) {
    const int row_base = g * o_lora_rank;
    const __half* o_g = o + static_cast<size_t>(g) * static_cast<size_t>(grp_in);
    for (int n0 = 0; n0 < o_lora_rank; n0 += max_n_tile) {
      const int nc = std::min(max_n_tile, o_lora_rank - n0);
      const size_t r_off = static_cast<size_t>(row_base + n0);
      const dim3 grd(static_cast<unsigned>((nc + 3) / 4), grd_y);
      k_dequant_q8p_to_f16_sm70<<<grd, blk, 0, stream>>>(
          wo_a_i8 + r_off * static_cast<size_t>(grp_in),
          wo_a_s + r_off * static_cast<size_t>(k_blks),
          lease.slot->w_f16, nc, grp_in);
      __half* out_ptr = out + r_off;
      const int rc = g_ds41_cublas_api.gemm_ex_fn(
          lease.slot->handle, Ds41CublasApi::kOpT, Ds41CublasApi::kOpN,
          nc, M, grp_in, &alpha,
          lease.slot->w_f16, Ds41CublasApi::kR16F, grp_in,
          o_g, Ds41CublasApi::kR16F, ldb,
          &beta,
          out_ptr, Ds41CublasApi::kR16F, ldc,
          Ds41CublasApi::kCompute32F, Ds41CublasApi::kGemmDefaultTC);
      if (rc != 0) return false;
    }
  }
  return true;
}

__global__ void __launch_bounds__(128, 8)
k_fused_gate_up_swiglu_q8p_m1_coop4(const __half* __restrict__ A,
                                    const int8_t* __restrict__ Wg, const __half* __restrict__ Sg,
                                    const int8_t* __restrict__ Wu, const __half* __restrict__ Su,
                                    __half* __restrict__ out, int N, int K, float limit) {
  // 4 warps/row cooperative Split-K for M=1 Shared Gate+Up+SwiGLU (1,152 CTAs = 4,608 warps on A100!)
  const int row = static_cast<int>(blockIdx.x);
  if (row >= N) return;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int k_blks = K >> 5;
  const int k16_cnt = K >> 4;
  const int c_beg = (k16_cnt * wid) >> 2;
  const int c_end = (k16_cnt * (wid + 1)) >> 2;
  const uint4* wg16 = reinterpret_cast<const uint4*>(Wg + static_cast<size_t>(row) * K);
  const uint4* wu16 = reinterpret_cast<const uint4*>(Wu + static_cast<size_t>(row) * K);
  const uint4* a8 = reinterpret_cast<const uint4*>(A);
  const __half* sg_row = Sg + static_cast<size_t>(row) * k_blks;
  const __half* su_row = Su + static_cast<size_t>(row) * k_blks;

  float acc_g = 0.0f, acc_u = 0.0f;
  for (int c16 = c_beg + lane; c16 < c_end; c16 += 32) {
    const int kb = c16 >> 1;
    const uint4 wg = __ldg(wg16 + c16);
    const uint4 wu = __ldg(wu16 + c16);
    const uint4 a0 = __ldg(a8 + c16 * 2 + 0);
    const uint4 a1 = __ldg(a8 + c16 * 2 + 1);
    const float sc_g = __half2float(__ldg(sg_row + kb));
    const float sc_u = __half2float(__ldg(su_row + kb));
    acc_g = fmaf(dot_s8x16_f16x16_div256_f32(wg, a0, a1), sc_g, acc_g);
    acc_u = fmaf(dot_s8x16_f16x16_div256_f32(wu, a0, a1), sc_u, acc_u);
  }
  acc_g = warp_sum_v(acc_g);
  acc_u = warp_sum_v(acc_u);
  __shared__ float s_g[4], s_u[4];
  if (lane == 0) {
    s_g[wid] = acc_g;
    s_u[wid] = acc_u;
  }
  __syncthreads();
  if (wid == 0 && lane == 0) {
    const float gt = ((s_g[0] + s_g[1]) + (s_g[2] + s_g[3])) * 256.0f;
    const float ut = ((s_u[0] + s_u[1]) + (s_u[2] + s_u[3])) * 256.0f;
    out[row] = __float2half(apply_clamped_swiglu(gt, ut, limit, 1.0f));
  }
}

__global__ void __launch_bounds__(128, 8)
k_fused_gate_up_swiglu_q8p_m1_sm70(const __half* __restrict__ A,
                                   const int8_t* __restrict__ Wg, const __half* __restrict__ Sg,
                                   const int8_t* __restrict__ Wu, const __half* __restrict__ Su,
                                   __half* __restrict__ out, int N, int K, float limit) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + wid;
  if (row >= N) return;

  const int k_blks = K >> 5;
  const int k16_cnt = K >> 4;
  const uint4* wg16 = reinterpret_cast<const uint4*>(Wg + static_cast<size_t>(row) * K);
  const uint4* wu16 = reinterpret_cast<const uint4*>(Wu + static_cast<size_t>(row) * K);
  const uint4* a8 = reinterpret_cast<const uint4*>(A);
  const __half* sg_row = Sg + static_cast<size_t>(row) * k_blks;
  const __half* su_row = Su + static_cast<size_t>(row) * k_blks;

  float acc_g = 0.0f, acc_u = 0.0f;
  for (int c16 = lane; c16 < k16_cnt; c16 += 32) {
    const int kb = c16 >> 1;
    const uint4 wg = __ldg(wg16 + c16);
    const uint4 wu = __ldg(wu16 + c16);
    const uint4 a0 = __ldg(a8 + c16 * 2 + 0);
    const uint4 a1 = __ldg(a8 + c16 * 2 + 1);
    const float sc_g = __half2float(__ldg(sg_row + kb));
    const float sc_u = __half2float(__ldg(su_row + kb));

    const float dg = dot_s8x16_f16x16_div256_f32(wg, a0, a1);
    const float du = dot_s8x16_f16x16_div256_f32(wu, a0, a1);
    acc_g = fmaf(dg, sc_g, acc_g);
    acc_u = fmaf(du, sc_u, acc_u);
  }
  acc_g = warp_sum_v(acc_g) * 256.0f;
  acc_u = warp_sum_v(acc_u) * 256.0f;
  if (lane == 0) {
    out[row] = __float2half(apply_clamped_swiglu(acc_g, acc_u, limit, 1.0f));
  }
}

template <int WARPS, int NP>
__global__ void __launch_bounds__(WARPS * 32, (NP == 1) ? ((WARPS >= 4) ? 6 : 8) : 4)
k_fused_gate_up_swiglu_q8p_tc_sm70(const __half* __restrict__ A,
                                   const int8_t* __restrict__ Wg, const __half* __restrict__ Sg,
                                   const int8_t* __restrict__ Wu, const __half* __restrict__ Su,
                                   __half* __restrict__ out,
                                   int M_total, int N, int K, float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int row0 = (blockIdx.x * WARPS + wid) * 8;
  if (row0 >= N) return;

  const int my_row = (row0 + gid < N) ? (row0 + gid) : (N - 1);
  const int k_blks = K >> 5;
  const int m_lim = min(M_total, 8 * NP);
  const uint2* wg8 = reinterpret_cast<const uint2*>(Wg + static_cast<size_t>(my_row) * K);
  const uint2* wu8 = reinterpret_cast<const uint2*>(Wu + static_cast<size_t>(my_row) * K);
  const __half* sg_row = Sg + static_cast<size_t>(my_row) * k_blks;
  const __half* su_row = Su + static_cast<size_t>(my_row) * k_blks;
  const int sc_lane0 = (2 * tid4) * 4;
  const int sc_lane1 = sc_lane0 + 4;

  constexpr int NP16 = (NP + 1) >> 1;
  float acc_g[NP16][4], acc_u[NP16][4];
#pragma unroll
  for (int p = 0; p < NP16; ++p) {
    acc_g[p][0] = acc_g[p][1] = acc_g[p][2] = acc_g[p][3] = 0.0f;
    acc_u[p][0] = acc_u[p][1] = acc_u[p][2] = acc_u[p][3] = 0.0f;
  }

  for (int kb = 0; kb < k_blks; ++kb) {
    const uint2 wgv = __ldg(wg8 + kb * 4 + tid4);
    const uint2 wuv = __ldg(wu8 + kb * 4 + tid4);
    const float dg_my = __half2float(__ldg(sg_row + kb));
    const float du_my = __half2float(__ldg(su_row + kb));
    const float sg0 = __shfl_sync(0xffffffffu, dg_my, sc_lane0);
    const float sg1 = __shfl_sync(0xffffffffu, dg_my, sc_lane1);
    const float su0 = __shfl_sync(0xffffffffu, du_my, sc_lane0);
    const float su1 = __shfl_sync(0xffffffffu, du_my, sc_lane1);
    uint32_t gb0, gb1, gb2, gb3, ub0, ub1, ub2, ub3;
    vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wgv.x), gb0, gb1);
    vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wgv.y), gb2, gb3);
    vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wuv.x), ub0, ub1);
    vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wuv.y), ub2, ub3);
#pragma unroll
    for (int p = 0; p < NP16; ++p) {
      const int t0 = 16 * p + gid;
      const int t1 = t0 + 8;
      const uint4 av0 = (t0 < m_lim)
                            ? __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(t0) * K) + kb * 4 + tid4)
                            : make_uint4(0u, 0u, 0u, 0u);
      const uint4 av1 = (t1 < m_lim)
                            ? __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(t1) * K) + kb * 4 + tid4)
                            : make_uint4(0u, 0u, 0u, 0u);
      float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
      float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;
      mma_m16n8k16_f16_vtq(dg0, dg1, dg2, dg3, av0.x, av1.x, av0.y, av1.y, gb0, gb1);
      mma_m16n8k16_f16_vtq(dg0, dg1, dg2, dg3, av0.z, av1.z, av0.w, av1.w, gb2, gb3);
      mma_m16n8k16_f16_vtq(du0, du1, du2, du3, av0.x, av1.x, av0.y, av1.y, ub0, ub1);
      mma_m16n8k16_f16_vtq(du0, du1, du2, du3, av0.z, av1.z, av0.w, av1.w, ub2, ub3);
      acc_g[p][0] = fmaf(dg0, sg0, acc_g[p][0]);
      acc_g[p][1] = fmaf(dg1, sg1, acc_g[p][1]);
      acc_g[p][2] = fmaf(dg2, sg0, acc_g[p][2]);
      acc_g[p][3] = fmaf(dg3, sg1, acc_g[p][3]);
      acc_u[p][0] = fmaf(du0, su0, acc_u[p][0]);
      acc_u[p][1] = fmaf(du1, su1, acc_u[p][1]);
      acc_u[p][2] = fmaf(du2, su0, acc_u[p][2]);
      acc_u[p][3] = fmaf(du3, su1, acc_u[p][3]);
    }
  }

  const int r0 = row0 + 2 * tid4;
  const int r1 = r0 + 1;
#pragma unroll
  for (int p = 0; p < NP16; ++p) {
    const int t0 = 16 * p + gid;
    const int t1 = t0 + 8;
    if (t0 < m_lim) {
      if (r0 < N) out[static_cast<size_t>(t0) * N + r0] = __float2half(apply_clamped_swiglu(acc_g[p][0], acc_u[p][0], limit, 1.0f));
      if (r1 < N) out[static_cast<size_t>(t0) * N + r1] = __float2half(apply_clamped_swiglu(acc_g[p][1], acc_u[p][1], limit, 1.0f));
    }
    if (t1 < m_lim) {
      if (r0 < N) out[static_cast<size_t>(t1) * N + r0] = __float2half(apply_clamped_swiglu(acc_g[p][2], acc_u[p][2], limit, 1.0f));
      if (r1 < N) out[static_cast<size_t>(t1) * N + r1] = __float2half(apply_clamped_swiglu(acc_g[p][3], acc_u[p][3], limit, 1.0f));
    }
  }
#else
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int qp = (lane & 15) >> 2;
  const int t4 = lane & 3;
  const int h = lane >> 4;
  const int row0 = (blockIdx.x * WARPS + wid) * 8;
  if (row0 >= N) return;

  const int my_row = (row0 + t4 + 4 * h < N) ? (row0 + t4 + 4 * h) : (N - 1);
  const int my_tok = t4 + 4 * h;
  const int rr = 4 * qp + (lane & 1) + (lane & 16);
  const int k_blks = K >> 5;
  const int k_blks_round = (k_blks + 3) & ~3;
  const uint4* wg16 = reinterpret_cast<const uint4*>(Wg + static_cast<size_t>(my_row) * K);
  const uint4* wu16 = reinterpret_cast<const uint4*>(Wu + static_cast<size_t>(my_row) * K);
  const __half* sg_row = Sg + static_cast<size_t>(my_row) * k_blks;
  const __half* su_row = Su + static_cast<size_t>(my_row) * k_blks;

  float acc_g[NP][8], acc_u[NP][8];
#pragma unroll
  for (int p = 0; p < NP; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc_g[p][i] = 0.0f;
      acc_u[p][i] = 0.0f;
    }
  }

  for (int kb0 = 0; kb0 < k_blks_round; kb0 += 4) {
    const int kb = kb0 + qp;
    const bool valid = (kb < k_blks);
    const uint4 wg_lo = valid ? __ldg(wg16 + kb * 2 + 0) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 wg_hi = valid ? __ldg(wg16 + kb * 2 + 1) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 wu_lo = valid ? __ldg(wu16 + kb * 2 + 0) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 wu_hi = valid ? __ldg(wu16 + kb * 2 + 1) : make_uint4(0u, 0u, 0u, 0u);
    const float dg_my = valid ? __half2float(__ldg(sg_row + kb)) : 0.0f;
    const float du_my = valid ? __half2float(__ldg(su_row + kb)) : 0.0f;
    const float sga = __shfl_sync(0xffffffffu, dg_my, rr);
    const float sgb = __shfl_sync(0xffffffffu, dg_my, rr + 2);
    const float sua = __shfl_sync(0xffffffffu, du_my, rr);
    const float sub_s = __shfl_sync(0xffffffffu, du_my, rr + 2);

    float csg[NP][8], csu[NP][8];
#pragma unroll
    for (int p = 0; p < NP; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        csg[p][i] = 0.0f;
        csu[p][i] = 0.0f;
      }
    }

    auto mma_pair = [&](uint32_t wga, uint32_t wgb, uint32_t wua, uint32_t wub, int c) {
      uint32_t ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3;
      vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wga), ga0, ga1);
      vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wgb), ga2, ga3);
      vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wua), ua0, ua1);
      vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wub), ua2, ua3);
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        const int t = 8 * p + my_tok;
        const uint4 bv = (valid && t < M_total)
                             ? __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(t) * K) + kb * 4 + c)
                             : make_uint4(0u, 0u, 0u, 0u);
        hmma884_q8p(csg[p], ga0, ga1, bv.x, bv.y);
        hmma884_q8p(csg[p], ga2, ga3, bv.z, bv.w);
        hmma884_q8p(csu[p], ua0, ua1, bv.x, bv.y);
        hmma884_q8p(csu[p], ua2, ua3, bv.z, bv.w);
      }
    };
    mma_pair(wg_lo.x, wg_lo.y, wu_lo.x, wu_lo.y, 0);
    mma_pair(wg_lo.z, wg_lo.w, wu_lo.z, wu_lo.w, 1);
    mma_pair(wg_hi.x, wg_hi.y, wu_hi.x, wu_hi.y, 2);
    mma_pair(wg_hi.z, wg_hi.w, wu_hi.z, wu_hi.w, 3);

#pragma unroll
    for (int p = 0; p < NP; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc_g[p][i] = fmaf(csg[p][i], ((i & 2) == 0) ? sga : sgb, acc_g[p][i]);
        acc_u[p][i] = fmaf(csu[p][i], ((i & 2) == 0) ? sua : sub_s, acc_u[p][i]);
      }
    }
  }

#pragma unroll
  for (int p = 0; p < NP; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc_g[p][i] += __shfl_xor_sync(0xffffffffu, acc_g[p][i], 4);
      acc_g[p][i] += __shfl_xor_sync(0xffffffffu, acc_g[p][i], 8);
      acc_u[p][i] += __shfl_xor_sync(0xffffffffu, acc_u[p][i], 4);
      acc_u[p][i] += __shfl_xor_sync(0xffffffffu, acc_u[p][i], 8);
    }
  }

  if (qp == 0) {
#pragma unroll
    for (int p = 0; p < NP; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = row0 + (lane & 1) + (i & 2) + 4 * h;
        const int t = 8 * p + (i & 4) + (lane & 2) + (i & 1);
        if (t < M_total && r < N) {
          out[static_cast<size_t>(t) * N + r] =
              __float2half(apply_clamped_swiglu(acc_g[p][i], acc_u[p][i], limit, 1.0f));
        }
      }
    }
  }
#endif
}

// Wave D.1: Zero-Atomic Intra-CTA Split-K Fused Gate+Up+SwiGLU Q8P HMMA.884 (sh_w1+sh_w3 N=576: 72 -> 576 warps = 8x!)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
[[maybe_unused]] __device__ __forceinline__ void q8p_hmma_pair_m8(float (&csg)[8], float (&csu)[8],
                                                 uint32_t wga, uint32_t wgb,
                                                 uint32_t wua, uint32_t wub,
                                                 const uint4* a16, int kb, int c, bool valid) {
  uint32_t ga0, ga1, ga2, ga3, ua0, ua1, ua2, ua3;
  vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wga), ga0, ga1);
  vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wgb), ga2, ga3);
  vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wua), ua0, ua1);
  vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wub), ua2, ua3);
  const uint4 bv = (valid && a16 != nullptr) ? __ldg(a16 + kb * 4 + c) : make_uint4(0u, 0u, 0u, 0u);
  hmma884_q8p(csg, ga0, ga1, bv.x, bv.y);
  hmma884_q8p(csg, ga2, ga3, bv.z, bv.w);
  hmma884_q8p(csu, ua0, ua1, bv.x, bv.y);
  hmma884_q8p(csu, ua2, ua3, bv.z, bv.w);
}
#endif

template <int SPLIT_K>
__global__ void __launch_bounds__(SPLIT_K * 32, (SPLIT_K <= 4) ? 6 : 3)
k_fused_gate_up_swiglu_q8p_tc_splitk_sm70(const __half* __restrict__ A,
                                          const int8_t* __restrict__ Wg, const __half* __restrict__ Sg,
                                          const int8_t* __restrict__ Wu, const __half* __restrict__ Su,
                                          __half* __restrict__ out,
                                          int M_total, int m_base, int N, int K, float limit) {
  static_assert(SPLIT_K == 4 || SPLIT_K == 8, "SPLIT_K must be 4 or 8");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int row0 = static_cast<int>(blockIdx.x) * 8;
  if (row0 >= N) return;

  const int my_row = (row0 + gid < N) ? (row0 + gid) : (N - 1);
  const int k_blks = K >> 5;
  const int m_lim = min(M_total, m_base + 8);
  const uint2* wg8 = reinterpret_cast<const uint2*>(Wg + static_cast<size_t>(my_row) * K);
  const uint2* wu8 = reinterpret_cast<const uint2*>(Wu + static_cast<size_t>(my_row) * K);
  const __half* sg_row = Sg + static_cast<size_t>(my_row) * k_blks;
  const __half* su_row = Su + static_cast<size_t>(my_row) * k_blks;
  const int t_act = m_base + gid;
  const uint4* a16 = (t_act < m_lim) ? reinterpret_cast<const uint4*>(A + static_cast<size_t>(t_act) * K) : nullptr;
  const int sc_lane0 = (2 * tid4) * 4;
  const int sc_lane1 = sc_lane0 + 4;

  float acc_g0 = 0.0f, acc_g1 = 0.0f;
  float acc_u0 = 0.0f, acc_u1 = 0.0f;
  for (int kb = wid; kb < k_blks; kb += SPLIT_K) {
    const uint2 wgv = __ldg(wg8 + kb * 4 + tid4);
    const uint2 wuv = __ldg(wu8 + kb * 4 + tid4);
    const float dg_my = __half2float(__ldg(sg_row + kb));
    const float du_my = __half2float(__ldg(su_row + kb));
    const float sg0 = __shfl_sync(0xffffffffu, dg_my, sc_lane0);
    const float sg1 = __shfl_sync(0xffffffffu, dg_my, sc_lane1);
    const float su0 = __shfl_sync(0xffffffffu, du_my, sc_lane0);
    const float su1 = __shfl_sync(0xffffffffu, du_my, sc_lane1);
    uint32_t gb0, gb1, gb2, gb3, ub0, ub1, ub2, ub3;
    vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wgv.x), gb0, gb1);
    vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wgv.y), gb2, gb3);
    vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wuv.x), ub0, ub1);
    vx::kern::vtq_k::s8x4_to_half2x2(static_cast<int32_t>(wuv.y), ub2, ub3);
    const uint4 av = (a16 != nullptr) ? __ldg(a16 + kb * 4 + tid4) : make_uint4(0u, 0u, 0u, 0u);
    float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
    float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;
    mma_m16n8k16_f16_vtq(dg0, dg1, dg2, dg3, av.x, 0u, av.y, 0u, gb0, gb1);
    mma_m16n8k16_f16_vtq(dg0, dg1, dg2, dg3, av.z, 0u, av.w, 0u, gb2, gb3);
    mma_m16n8k16_f16_vtq(du0, du1, du2, du3, av.x, 0u, av.y, 0u, ub0, ub1);
    mma_m16n8k16_f16_vtq(du0, du1, du2, du3, av.z, 0u, av.w, 0u, ub2, ub3);
    acc_g0 = fmaf(dg0, sg0, acc_g0);
    acc_g1 = fmaf(dg1, sg1, acc_g1);
    acc_u0 = fmaf(du0, su0, acc_u0);
    acc_u1 = fmaf(du1, su1, acc_u1);
  }

  __shared__ float smem_g[SPLIT_K][65];
  __shared__ float smem_u[SPLIT_K][65];
  smem_g[wid][gid * 8 + 2 * tid4 + 0] = acc_g0;
  smem_g[wid][gid * 8 + 2 * tid4 + 1] = acc_g1;
  smem_u[wid][gid * 8 + 2 * tid4 + 0] = acc_u0;
  smem_u[wid][gid * 8 + 2 * tid4 + 1] = acc_u1;
  __syncthreads();

  if (tid < 64) {
    const int t_loc = tid >> 3;
    const int r_loc = tid & 7;
    const int t = m_base + t_loc;
    const int r = row0 + r_loc;
    if (t < m_lim && r < N) {
      float sg = smem_g[0][tid];
      float su = smem_u[0][tid];
#pragma unroll
      for (int w = 1; w < SPLIT_K; ++w) {
        sg += smem_g[w][tid];
        su += smem_u[w][tid];
      }
      out[static_cast<size_t>(t) * N + r] =
          __float2half(apply_clamped_swiglu(sg, su, limit, 1.0f));
    }
  }
#else
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane & 15) >> 2;
  const int t4 = lane & 3;
  const int h = lane >> 4;
  const int row0 = static_cast<int>(blockIdx.x) * 8;
  if (row0 >= N) return;

  const int my_row = (row0 + t4 + 4 * h < N) ? (row0 + t4 + 4 * h) : (N - 1);
  const int my_tok = t4 + 4 * h;
  const int rr = 4 * qp + (lane & 1) + (lane & 16);
  const int k_blks = K >> 5;
  const int k_blks_round = (k_blks + 3) & ~3;
  const uint4* wg16 = reinterpret_cast<const uint4*>(Wg + static_cast<size_t>(my_row) * K);
  const uint4* wu16 = reinterpret_cast<const uint4*>(Wu + static_cast<size_t>(my_row) * K);
  const __half* sg_row = Sg + static_cast<size_t>(my_row) * k_blks;
  const __half* su_row = Su + static_cast<size_t>(my_row) * k_blks;
  const int t_act = m_base + my_tok;
  const uint4* a16 = (t_act < M_total) ? reinterpret_cast<const uint4*>(A + static_cast<size_t>(t_act) * K) : nullptr;

  float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int kb0 = wid * 4; kb0 < k_blks_round; kb0 += SPLIT_K * 4) {
    const int kb = kb0 + qp;
    const bool valid = (kb < k_blks);
    const uint4 wg_lo = valid ? __ldg(wg16 + kb * 2 + 0) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 wg_hi = valid ? __ldg(wg16 + kb * 2 + 1) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 wu_lo = valid ? __ldg(wu16 + kb * 2 + 0) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 wu_hi = valid ? __ldg(wu16 + kb * 2 + 1) : make_uint4(0u, 0u, 0u, 0u);
    const float dg_my = valid ? __half2float(__ldg(sg_row + kb)) : 0.0f;
    const float du_my = valid ? __half2float(__ldg(su_row + kb)) : 0.0f;
    const float sga = __shfl_sync(0xffffffffu, dg_my, rr);
    const float sgb = __shfl_sync(0xffffffffu, dg_my, rr + 2);
    const float sua = __shfl_sync(0xffffffffu, du_my, rr);
    const float sub_s = __shfl_sync(0xffffffffu, du_my, rr + 2);

    float csg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float csu[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    q8p_hmma_pair_m8(csg, csu, wg_lo.x, wg_lo.y, wu_lo.x, wu_lo.y, a16, kb, 0, valid);
    q8p_hmma_pair_m8(csg, csu, wg_lo.z, wg_lo.w, wu_lo.z, wu_lo.w, a16, kb, 1, valid);
    q8p_hmma_pair_m8(csg, csu, wg_hi.x, wg_hi.y, wu_hi.x, wu_hi.y, a16, kb, 2, valid);
    q8p_hmma_pair_m8(csg, csu, wg_hi.z, wg_hi.w, wu_hi.z, wu_hi.w, a16, kb, 3, valid);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc_g[i] = fmaf(csg[i], ((i & 2) == 0) ? sga : sgb, acc_g[i]);
      acc_u[i] = fmaf(csu[i], ((i & 2) == 0) ? sua : sub_s, acc_u[i]);
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc_g[i] += __shfl_xor_sync(0xffffffffu, acc_g[i], 4);
    acc_g[i] += __shfl_xor_sync(0xffffffffu, acc_g[i], 8);
    acc_u[i] += __shfl_xor_sync(0xffffffffu, acc_u[i], 4);
    acc_u[i] += __shfl_xor_sync(0xffffffffu, acc_u[i], 8);
  }

  __shared__ float smem_g[SPLIT_K][65];
  __shared__ float smem_u[SPLIT_K][65];
  if (qp == 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r_loc = (lane & 1) + (i & 2) + 4 * h;
      const int t_loc = (i & 4) + (lane & 2) + (i & 1);
      smem_g[wid][t_loc * 8 + r_loc] = acc_g[i];
      smem_u[wid][t_loc * 8 + r_loc] = acc_u[i];
    }
  }
  __syncthreads();

  if (tid < 64) {
    const int t_loc = tid >> 3;
    const int r_loc = tid & 7;
    const int t = m_base + t_loc;
    const int r = row0 + r_loc;
    if (t < M_total && r < N) {
      float sg = smem_g[0][tid];
      float su = smem_u[0][tid];
#pragma unroll
      for (int w = 1; w < SPLIT_K; ++w) {
        sg += smem_g[w][tid];
        su += smem_u[w][tid];
      }
      out[static_cast<size_t>(t) * N + r] =
          __float2half(apply_clamped_swiglu(sg, su, limit, 1.0f));
    }
  }
#endif
}

// ============================================================================================================
// 2. Q8P_BLK32 DSpark 0-Sync Markov Bias Add / Argmax / Top-2 (1-wave 80/160-CTA k=256)
// ============================================================================================================

__device__ __forceinline__ void top2_push_q8p(float& v1, int32_t& i1, float& v2, int32_t& i2, float cv, int32_t ci) {
  if (ci < 0) return;
  if (cv > v1 || (cv == v1 && ci < i1)) {
    if (ci != i1) {
      v2 = v1;
      i2 = i1;
    }
    v1 = cv;
    i1 = ci;
  } else if (ci != i1 && (cv > v2 || (cv == v2 && ci < i2))) {
    v2 = cv;
    i2 = ci;
  }
}

__global__ void __launch_bounds__(256, VX_CLAMP_MIN_BLOCKS(256, 6))
k_dspark_markov_add_q8p_k256(const int32_t* __restrict__ d_prev_tok,
                             const __half* __restrict__ markov_embed,
                             const int8_t* __restrict__ W,
                             const __half* __restrict__ S,
                             float* __restrict__ logits_in_out, int N) {
  __shared__ float s_emb[256];
  const int32_t tok = *d_prev_tok;
  s_emb[threadIdx.x] = __half2float(markov_embed[static_cast<size_t>(tok) * 256 + threadIdx.x]);
  __syncthreads();

  const int row_in_blk = threadIdx.x >> 4;
  const int hl = threadIdx.x & 15;
  const int n = blockIdx.x * 16 + row_in_blk;
  if (n >= N) return;

  const float* e = s_emb + (hl << 4);
  const uint4 w16 = __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * 256) + hl);
  const float sc = __half2float(__ldg(S + static_cast<size_t>(n) * 8 + (hl >> 1)));
  float acc = (dot_s8x4_f32x4(w16.x, e[0], e[1], e[2], e[3]) +
               dot_s8x4_f32x4(w16.y, e[4], e[5], e[6], e[7]) +
               dot_s8x4_f32x4(w16.z, e[8], e[9], e[10], e[11]) +
               dot_s8x4_f32x4(w16.w, e[12], e[13], e[14], e[15])) * sc;
  acc += __shfl_xor_sync(0xffffffffu, acc, 8);
  acc += __shfl_xor_sync(0xffffffffu, acc, 4);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  if (hl == 0) {
    logits_in_out[n] += acc;
  }
}

__global__ void k_dspark_markov_add_q8p_generic(const int32_t* __restrict__ d_prev_tok,
                                                const __half* __restrict__ markov_embed,
                                                const int8_t* __restrict__ W,
                                                const __half* __restrict__ S,
                                                float* __restrict__ logits_in_out,
                                                int N, int K) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 8 + wid;
  if (n >= N) return;
  const int32_t tok = *d_prev_tok;
  const __half* emb = markov_embed + static_cast<size_t>(tok) * K;
  const int8_t* wrow = W + static_cast<size_t>(n) * K;
  const __half* srow = S + static_cast<size_t>(n) * (K >> 5);
  float acc = 0.0f;
  for (int k = lane; k < K; k += 32) {
    const float sc = __half2float(__ldg(srow + (k >> 5)));
    acc += static_cast<float>(wrow[k]) * sc * __half2float(emb[k]);
  }
  acc = warp_sum_v(acc);
  if (lane == 0) logits_in_out[n] += acc;
}

__global__ void __launch_bounds__(256, VX_CLAMP_MIN_BLOCKS(256, 6))
k_dspark_markov_top2_q8p_k256_stage1(const int32_t* __restrict__ d_prev_tok,
                                     const __half* __restrict__ markov_embed,
                                     const int8_t* __restrict__ W,
                                     const __half* __restrict__ S,
                                     const float* __restrict__ logits_in,
                                     float* __restrict__ blk_val,
                                     int32_t* __restrict__ blk_idx,
                                     int N, int vocab_offset) {
  __shared__ float s_emb[256];
  __shared__ float s_v1[8], s_v2[8];
  __shared__ int32_t s_i1[8], s_i2[8];

  const int32_t tok = *d_prev_tok;
  s_emb[threadIdx.x] = __half2float(markov_embed[static_cast<size_t>(tok) * 256 + threadIdx.x]);
  __syncthreads();

  const int row_in_blk = threadIdx.x >> 4;
  const int hl = threadIdx.x & 15;
  const float* e = s_emb + (hl << 4);
  const float e0 = e[0],  e1 = e[1],  e2 = e[2],  e3 = e[3];
  const float e4 = e[4],  e5 = e[5],  e6 = e[6],  e7 = e[7];
  const float e8 = e[8],  e9 = e[9],  e10 = e[10], e11 = e[11];
  const float e12 = e[12], e13 = e[13], e14 = e[14], e15 = e[15];

  float bv1 = -1e30f, bv2 = -1e30f;
  int32_t bi1 = -1, bi2 = -1;
  const int step = gridDim.x * 16;
  for (int n = blockIdx.x * 16 + row_in_blk; n < N; n += step) {
    const uint4 w16 = __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * 256) + hl);
    const float sc = __half2float(__ldg(S + static_cast<size_t>(n) * 8 + (hl >> 1)));
    float acc = (dot_s8x4_f32x4(w16.x, e0, e1, e2, e3) +
                 dot_s8x4_f32x4(w16.y, e4, e5, e6, e7) +
                 dot_s8x4_f32x4(w16.z, e8, e9, e10, e11) +
                 dot_s8x4_f32x4(w16.w, e12, e13, e14, e15)) * sc;
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (hl == 0) {
      const float v = __ldg(logits_in + n) + acc;
      top2_push_q8p(bv1, bi1, bv2, bi2, v, n + vocab_offset);
    }
  }

  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    float ov1 = __shfl_xor_sync(0xffffffffu, bv1, off);
    int32_t oi1 = __shfl_xor_sync(0xffffffffu, bi1, off);
    float ov2 = __shfl_xor_sync(0xffffffffu, bv2, off);
    int32_t oi2 = __shfl_xor_sync(0xffffffffu, bi2, off);
    top2_push_q8p(bv1, bi1, bv2, bi2, ov1, oi1);
    top2_push_q8p(bv1, bi1, bv2, bi2, ov2, oi2);
  }
  if (lane == 0) {
    s_v1[wid] = bv1;
    s_i1[wid] = bi1;
    s_v2[wid] = bv2;
    s_i2[wid] = bi2;
  }
  __syncthreads();
  if (wid == 0) {
    const int nw = blockDim.x >> 5;
    float v1 = (lane < nw) ? s_v1[lane] : -1e30f;
    int32_t i1 = (lane < nw) ? s_i1[lane] : -1;
    float v2 = (lane < nw) ? s_v2[lane] : -1e30f;
    int32_t i2 = (lane < nw) ? s_i2[lane] : -1;
    for (int off = 16; off > 0; off >>= 1) {
      float ov1 = __shfl_xor_sync(0xffffffffu, v1, off);
      int32_t oi1 = __shfl_xor_sync(0xffffffffu, i1, off);
      float ov2 = __shfl_xor_sync(0xffffffffu, v2, off);
      int32_t oi2 = __shfl_xor_sync(0xffffffffu, i2, off);
      top2_push_q8p(v1, i1, v2, i2, ov1, oi1);
      top2_push_q8p(v1, i1, v2, i2, ov2, oi2);
    }
    if (lane == 0) {
      blk_val[blockIdx.x * 2 + 0] = v1;
      blk_idx[blockIdx.x * 2 + 0] = i1;
      blk_val[blockIdx.x * 2 + 1] = v2;
      blk_idx[blockIdx.x * 2 + 1] = i2;
    }
  }
}

__global__ void k_q8p_top2_stage2(const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
                                  Top2Out* __restrict__ out_top2, int32_t* __restrict__ out_id1, int n_blks) {
  __shared__ float s_v1[8], s_v2[8];
  __shared__ int32_t s_i1[8], s_i2[8];
  const int tid = threadIdx.x;
  float v1 = -1e30f, v2 = -1e30f;
  int32_t i1 = -1, i2 = -1;
  if (tid < n_blks) {
    v1 = blk_val[tid * 2 + 0];
    i1 = blk_idx[tid * 2 + 0];
    v2 = blk_val[tid * 2 + 1];
    i2 = blk_idx[tid * 2 + 1];
  }
  const int lane = tid & 31;
  const int wid = tid >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    float ov1 = __shfl_xor_sync(0xffffffffu, v1, off);
    int32_t oi1 = __shfl_xor_sync(0xffffffffu, i1, off);
    float ov2 = __shfl_xor_sync(0xffffffffu, v2, off);
    int32_t oi2 = __shfl_xor_sync(0xffffffffu, i2, off);
    top2_push_q8p(v1, i1, v2, i2, ov1, oi1);
    top2_push_q8p(v1, i1, v2, i2, ov2, oi2);
  }
  if (lane == 0) {
    s_v1[wid] = v1;
    s_i1[wid] = i1;
    s_v2[wid] = v2;
    s_i2[wid] = i2;
  }
  __syncthreads();
  if (wid == 0) {
    const int nw = blockDim.x >> 5;
    float rv1 = (lane < nw) ? s_v1[lane] : -1e30f;
    int32_t ri1 = (lane < nw) ? s_i1[lane] : -1;
    float rv2 = (lane < nw) ? s_v2[lane] : -1e30f;
    int32_t ri2 = (lane < nw) ? s_i2[lane] : -1;
    for (int off = 16; off > 0; off >>= 1) {
      float ov1 = __shfl_xor_sync(0xffffffffu, rv1, off);
      int32_t oi1 = __shfl_xor_sync(0xffffffffu, ri1, off);
      float ov2 = __shfl_xor_sync(0xffffffffu, rv2, off);
      int32_t oi2 = __shfl_xor_sync(0xffffffffu, ri2, off);
      top2_push_q8p(rv1, ri1, rv2, ri2, ov1, oi1);
      top2_push_q8p(rv1, ri1, rv2, ri2, ov2, oi2);
    }
    if (lane == 0) {
      if (out_top2) {
        out_top2->id1 = (ri1 >= 0) ? ri1 : 0;
        out_top2->id2 = (ri2 >= 0) ? ri2 : ((ri1 >= 0) ? ri1 : 0);
        out_top2->val1 = rv1;
        out_top2->val2 = rv2;
      }
      if (out_id1) *out_id1 = (ri1 >= 0) ? ri1 : 0;
    }
  }
}

// ---- Wave A.2: Q8P Markov Head Top-4+Z (TreeSpark) & Top-32 (Zero-Sync GPU T > 0 Sampling) ----
__device__ __forceinline__ bool top4_better_q8p(float nv, int32_t nid, float ov, int32_t oid) {
  return (nv > ov) || (nv == ov && (oid < 0 || nid < oid));
}

// Static-index register-only top-4 insertion (avoids nvcc 12.9 sm_70 local-array dynamic indexing
// miscompilation when combined with __shfl_xor_sync warp reductions).
__device__ __forceinline__ void top4_push_q8p(float v[4], int32_t id[4], float nv, int32_t nid) {
  if (nid < 0) return;
  if (nid == id[0] || nid == id[1] || nid == id[2] || nid == id[3]) return;
  if (top4_better_q8p(nv, nid, v[0], id[0])) {
    v[3] = v[2]; id[3] = id[2];
    v[2] = v[1]; id[2] = id[1];
    v[1] = v[0]; id[1] = id[0];
    v[0] = nv;   id[0] = nid;
  } else if (top4_better_q8p(nv, nid, v[1], id[1])) {
    v[3] = v[2]; id[3] = id[2];
    v[2] = v[1]; id[2] = id[1];
    v[1] = nv;   id[1] = nid;
  } else if (top4_better_q8p(nv, nid, v[2], id[2])) {
    v[3] = v[2]; id[3] = id[2];
    v[2] = nv;   id[2] = nid;
  } else if (top4_better_q8p(nv, nid, v[3], id[3])) {
    v[3] = nv;   id[3] = nid;
  }
}

__device__ __forceinline__ void lse_combine_q8p(float& m, float& s, float om, float os) {
  if (!(os > 0.0f)) return;
  if (!(s > 0.0f)) {
    m = om;
    s = os;
  } else if (om > m) {
    s = s * expf(m - om) + os;
    m = om;
  } else {
    s = s + os * expf(om - m);
  }
}

__device__ __forceinline__ bool topk_better_q8p(float va, int32_t ia, float vb, int32_t ib) {
  if (ia < 0) return false;
  if (ib < 0) return true;
  return (va > vb) || (va == vb && ia < ib);
}

__global__ void __launch_bounds__(256, 4)
k_dspark_markov_top4z_q8p_k256_stage1(const GpuTreeSparkState* __restrict__ st,
                                      const __half* __restrict__ markov_embed,
                                      const int8_t* __restrict__ W,
                                      const __half* __restrict__ S,
                                      const float* __restrict__ logits_all,
                                      float* __restrict__ blk_val6,
                                      int32_t* __restrict__ blk_idx4,
                                      int N, float inv_temp, int vocab_offset) {
  const int exp_depth = st->exp_depth;
  if (exp_depth < 0) {
    if (threadIdx.x == 0) {
      for (int k = 0; k < 4; ++k) {
        blk_val6[blockIdx.x * 6 + k] = -1e30f;
        blk_idx4[blockIdx.x * 4 + k] = -1;
      }
      blk_val6[blockIdx.x * 6 + 4] = -1e30f;
      blk_val6[blockIdx.x * 6 + 5] = 0.0f;
    }
    return;
  }
  __shared__ float s_emb[256];
  __shared__ float s_v[8][4];
  __shared__ int32_t s_i[8][4];
  __shared__ float s_lm[8], s_ls[8];

  const int32_t tok = st->exp_tok;
  s_emb[threadIdx.x] = __half2float(markov_embed[static_cast<size_t>(tok) * 256 + threadIdx.x]);
  __syncthreads();

  const float* logits_in = logits_all + static_cast<size_t>(exp_depth) * N;
  const int row_in_blk = threadIdx.x >> 4;
  const int hl = threadIdx.x & 15;
  const float* e = s_emb + (hl << 4);
  const float e0 = e[0],  e1 = e[1],  e2 = e[2],  e3 = e[3];
  const float e4 = e[4],  e5 = e[5],  e6 = e[6],  e7 = e[7];
  const float e8 = e[8],  e9 = e[9],  e10 = e[10], e11 = e[11];
  const float e12 = e[12], e13 = e[13], e14 = e[14], e15 = e[15];

  float bv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  int32_t bi[4] = {-1, -1, -1, -1};
  float lm = -1e30f;
  float ls = 0.0f;

  const int step = gridDim.x * 16;
  for (int n = blockIdx.x * 16 + row_in_blk; n < N; n += step) {
    const uint4 w16 = __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * 256) + hl);
    const float sc = __half2float(__ldg(S + static_cast<size_t>(n) * 8 + (hl >> 1)));
    float acc = (dot_s8x4_f32x4(w16.x, e0, e1, e2, e3) +
                 dot_s8x4_f32x4(w16.y, e4, e5, e6, e7) +
                 dot_s8x4_f32x4(w16.z, e8, e9, e10, e11) +
                 dot_s8x4_f32x4(w16.w, e12, e13, e14, e15)) * sc;
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (hl == 0) {
      const float v = __ldg(logits_in + n) + acc;
      top4_push_q8p(bv, bi, v, n + vocab_offset);
      if (isfinite(v)) lse_combine_q8p(lm, ls, v * inv_temp, 1.0f);
    }
  }

  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    float ov[4];
    int32_t oi[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      ov[k] = __shfl_xor_sync(0xffffffffu, bv[k], off);
      oi[k] = __shfl_xor_sync(0xffffffffu, bi[k], off);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) top4_push_q8p(bv, bi, ov[k], oi[k]);
    const float om = __shfl_xor_sync(0xffffffffu, lm, off);
    const float os = __shfl_xor_sync(0xffffffffu, ls, off);
    lse_combine_q8p(lm, ls, om, os);
  }
  if (lane == 0) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      s_v[wid][k] = bv[k];
      s_i[wid][k] = bi[k];
    }
    s_lm[wid] = lm;
    s_ls[wid] = ls;
  }
  __syncthreads();
  if (wid == 0) {
    const int nw = blockDim.x >> 5;
    float rv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t ri[4] = {-1, -1, -1, -1};
    float rm = -1e30f;
    float rs = 0.0f;
    if (lane < nw) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        rv[k] = s_v[lane][k];
        ri[k] = s_i[lane][k];
      }
      rm = s_lm[lane];
      rs = s_ls[lane];
    }
    for (int off = 16; off > 0; off >>= 1) {
      float ov[4];
      int32_t oi[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        ov[k] = __shfl_xor_sync(0xffffffffu, rv[k], off);
        oi[k] = __shfl_xor_sync(0xffffffffu, ri[k], off);
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) top4_push_q8p(rv, ri, ov[k], oi[k]);
      const float om = __shfl_xor_sync(0xffffffffu, rm, off);
      const float os = __shfl_xor_sync(0xffffffffu, rs, off);
      lse_combine_q8p(rm, rs, om, os);
    }
    if (lane == 0) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        blk_val6[blockIdx.x * 6 + k] = rv[k];
        blk_idx4[blockIdx.x * 4 + k] = ri[k];
      }
      blk_val6[blockIdx.x * 6 + 4] = rm;
      blk_val6[blockIdx.x * 6 + 5] = rs;
    }
  }
}

__global__ void k_q8p_top4z_stage2(const float* __restrict__ blk_val6, const int32_t* __restrict__ blk_idx4,
                                   Top4ZOut* __restrict__ out_top4z, int n_blks) {
  __shared__ float s_v[8][4];
  __shared__ int32_t s_i[8][4];
  __shared__ float s_lm[8], s_ls[8];
  const int tid = threadIdx.x;
  float v[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  int32_t id[4] = {-1, -1, -1, -1};
  float lm = -1e30f;
  float ls = 0.0f;
  if (tid < n_blks) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      v[k] = blk_val6[tid * 6 + k];
      id[k] = blk_idx4[tid * 4 + k];
    }
    lm = blk_val6[tid * 6 + 4];
    ls = blk_val6[tid * 6 + 5];
  }
  const int lane = tid & 31;
  const int wid = tid >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    float ov[4];
    int32_t oi[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      ov[k] = __shfl_xor_sync(0xffffffffu, v[k], off);
      oi[k] = __shfl_xor_sync(0xffffffffu, id[k], off);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) top4_push_q8p(v, id, ov[k], oi[k]);
    const float om = __shfl_xor_sync(0xffffffffu, lm, off);
    const float os = __shfl_xor_sync(0xffffffffu, ls, off);
    lse_combine_q8p(lm, ls, om, os);
  }
  if (lane == 0) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      s_v[wid][k] = v[k];
      s_i[wid][k] = id[k];
    }
    s_lm[wid] = lm;
    s_ls[wid] = ls;
  }
  __syncthreads();
  if (wid == 0) {
    const int nw = blockDim.x >> 5;
    float rv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t ri[4] = {-1, -1, -1, -1};
    float rm = -1e30f;
    float rs = 0.0f;
    if (lane < nw) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        rv[k] = s_v[lane][k];
        ri[k] = s_i[lane][k];
      }
      rm = s_lm[lane];
      rs = s_ls[lane];
    }
    for (int off = 16; off > 0; off >>= 1) {
      float ov[4];
      int32_t oi[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        ov[k] = __shfl_xor_sync(0xffffffffu, rv[k], off);
        oi[k] = __shfl_xor_sync(0xffffffffu, ri[k], off);
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) top4_push_q8p(rv, ri, ov[k], oi[k]);
      const float om = __shfl_xor_sync(0xffffffffu, rm, off);
      const float os = __shfl_xor_sync(0xffffffffu, rs, off);
      lse_combine_q8p(rm, rs, om, os);
    }
    if (lane == 0 && out_top4z != nullptr) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        out_top4z->id[k] = ri[k];
        out_top4z->val[k] = rv[k];
      }
      out_top4z->max_val = rm;
      out_top4z->lse_sum = rs;
    }
  }
}

__global__ void __launch_bounds__(256, 4)
k_dspark_markov_top32_q8p_k256_stage1(const int32_t* __restrict__ d_prev_tok,
                                      const __half* __restrict__ markov_embed,
                                      const int8_t* __restrict__ W,
                                      const __half* __restrict__ S,
                                      const float* __restrict__ logits_in,
                                      float* __restrict__ blk_val32,
                                      int32_t* __restrict__ blk_idx32,
                                      int N, int vocab_offset) {
  __shared__ float s_emb[256];
  __shared__ float sv[64];
  __shared__ int32_t si[64];

  const int32_t tok = *d_prev_tok;
  s_emb[threadIdx.x] = __half2float(markov_embed[static_cast<size_t>(tok) * 256 + threadIdx.x]);
  __syncthreads();

  const int row_in_blk = threadIdx.x >> 4;
  const int hl = threadIdx.x & 15;
  const float* e = s_emb + (hl << 4);
  const float e0 = e[0],  e1 = e[1],  e2 = e[2],  e3 = e[3];
  const float e4 = e[4],  e5 = e[5],  e6 = e[6],  e7 = e[7];
  const float e8 = e[8],  e9 = e[9],  e10 = e[10], e11 = e[11];
  const float e12 = e[12], e13 = e[13], e14 = e[14], e15 = e[15];

  float bv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  int32_t bi[4] = {-1, -1, -1, -1};
  const int step = gridDim.x * 16;
  for (int n = blockIdx.x * 16 + row_in_blk; n < N; n += step) {
    const uint4 w16 = __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * 256) + hl);
    const float sc = __half2float(__ldg(S + static_cast<size_t>(n) * 8 + (hl >> 1)));
    float acc = (dot_s8x4_f32x4(w16.x, e0, e1, e2, e3) +
                 dot_s8x4_f32x4(w16.y, e4, e5, e6, e7) +
                 dot_s8x4_f32x4(w16.z, e8, e9, e10, e11) +
                 dot_s8x4_f32x4(w16.w, e12, e13, e14, e15)) * sc;
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (hl == 0) {
      const float v = __ldg(logits_in + n) + acc;
      top4_push_q8p(bv, bi, v, n + vocab_offset);
    }
  }
  if (hl == 0) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      sv[row_in_blk * 4 + k] = bv[k];
      si[row_in_blk * 4 + k] = bi[k];
    }
  }
  __syncthreads();
  const int tid = static_cast<int>(threadIdx.x);
  for (int k = 2; k <= 64; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      if (tid < 64) {
        const int ixj = tid ^ j;
        if (ixj > tid) {
          const bool want_asc = ((tid & k) != 0);
          const float va = sv[tid], vb = sv[ixj];
          const int32_t ia = si[tid], ib = si[ixj];
          const bool a_better = topk_better_q8p(va, ia, vb, ib);
          if ((!want_asc && !a_better) || (want_asc && a_better)) {
            sv[tid] = vb; si[tid] = ib;
            sv[ixj] = va; si[ixj] = ia;
          }
        }
      }
      __syncthreads();
    }
  }
  if (tid < 32) {
    blk_val32[blockIdx.x * 32 + tid] = sv[tid];
    blk_idx32[blockIdx.x * 32 + tid] = si[tid];
  }
}

__global__ void __launch_bounds__(256, 1)
k_q8p_top32_stage2(const float* __restrict__ blk_val32, const int32_t* __restrict__ blk_idx32,
                   Top32SampleOut* __restrict__ out_top32, int n_blks) {
  __shared__ float s_v[8];
  __shared__ int32_t s_i[8];
  __shared__ int32_t s_pos[8];
  __shared__ int32_t s_win_pos;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int total = n_blks * 32;
  uint32_t used_mask = 0u;

  for (int k = 0; k < 32; ++k) {
    float bv = -1e30f;
    int32_t bi = -1;
    int32_t bp = -1;
    int slot = 0;
    for (int p = tid; p < total; p += 256, ++slot) {
      if ((used_mask & (1u << slot)) != 0u) continue;
      const float v = blk_val32[p];
      const int32_t id = blk_idx32[p];
      if (topk_better_q8p(v, id, bv, bi)) { bv = v; bi = id; bp = p; }
    }
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      const int32_t op = __shfl_xor_sync(0xffffffffu, bp, off);
      if (topk_better_q8p(ov, oi, bv, bi)) { bv = ov; bi = oi; bp = op; }
    }
    if (lane == 0) { s_v[wid] = bv; s_i[wid] = bi; s_pos[wid] = bp; }
    __syncthreads();
    if (wid == 0) {
      float rv = (lane < 8) ? s_v[lane] : -1e30f;
      int32_t ri = (lane < 8) ? s_i[lane] : -1;
      int32_t rp = (lane < 8) ? s_pos[lane] : -1;
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, rv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, ri, off);
        const int32_t op = __shfl_xor_sync(0xffffffffu, rp, off);
        if (topk_better_q8p(ov, oi, rv, ri)) { rv = ov; ri = oi; rp = op; }
      }
      if (lane == 0) {
        out_top32->val[k] = rv;
        out_top32->id[k] = ri;
        s_win_pos = rp;
      }
    }
    __syncthreads();
    const int win_p = s_win_pos;
    if (win_p >= 0 && (win_p & 255) == tid) {
      const int win_slot = win_p >> 8;
      if (win_slot < 32) used_mask |= (1u << win_slot);
    }
  }
}

// ============================================================================================================
// 3. VTQ_T2..T5 Pre-Swizzled [M=8 x K=128] Quadpair Routed-Expert & 0-Sync DSpark Kernels
// ============================================================================================================

inline bool use_vtq_prefill_f16() {
  static const bool on = []() {
    if (const char* e = std::getenv("VXDS_VTQ_PREFILL_F16")) return std::atoi(e) != 0;
    return true;
  }();
  return on;
}

struct DevVtqScratch {
  vx::kern::vtq_k::VtqAct128* x_vtq = nullptr;
  vx::kern::vtq_k::VtqAct128* mid_vtq = nullptr;
  __half* x_rot_f16 = nullptr;
  __half* mid_rot_f16 = nullptr;
  __half* cublas_x_gather = nullptr;
  float* cublas_tmp_f32 = nullptr;
  float* top2_val = nullptr;
  int32_t* top2_idx = nullptr;
  size_t x_cap_blks = 0;
  size_t mid_cap_blks = 0;
  size_t x_f16_cap_blks = 0;
  size_t mid_f16_cap_blks = 0;
  int cublas_tok_cap = 0;
  int cublas_dim_cap = 0;
  int x_f16_rows = 0;
  int x_f16_nb = 0;
  bool x_f16_valid = false;
};

static std::atomic<uint64_t> g_vtq_scratch_gen[16] = {};

static bool ensure_dev_vtq_cublas_tmp(DevVtqScratch& s, int dim, int inter_dim) {
  const int max_d = std::max(dim, inter_dim);
  if (s.cublas_x_gather != nullptr && s.cublas_tmp_f32 != nullptr &&
      s.cublas_tok_cap >= 128 && s.cublas_dim_cap >= max_d) {
    return true;
  }
  int dev = 0;
  const int dev_slot = (cudaGetDevice(&dev) == cudaSuccess) ? (dev & 15) : 0;
  if (!ds41_scratch_alloc_allowed(true, ds41_coll_gate_is_active_on_dev(dev))) return false;
  if (s.cublas_x_gather || s.cublas_tmp_f32) {
    (void)cudaDeviceSynchronize();
    g_vtq_scratch_gen[dev_slot].fetch_add(1, std::memory_order_release);
  }
  if (s.cublas_x_gather) { cudaFree(s.cublas_x_gather); s.cublas_x_gather = nullptr; }
  if (s.cublas_tmp_f32) { cudaFree(s.cublas_tmp_f32); s.cublas_tmp_f32 = nullptr; }
  s.cublas_tok_cap = 0;
  s.cublas_dim_cap = 0;
  for (int cap : {256, 128}) {
    __half* xg = nullptr;
    float* tf = nullptr;
    if (cudaMalloc(&xg, static_cast<size_t>(cap) * static_cast<size_t>(max_d) * sizeof(__half)) == cudaSuccess &&
        xg != nullptr &&
        cudaMalloc(&tf, static_cast<size_t>(cap) * static_cast<size_t>(max_d) * sizeof(float)) == cudaSuccess &&
        tf != nullptr) {
      s.cublas_x_gather = xg;
      s.cublas_tmp_f32 = tf;
      s.cublas_tok_cap = cap;
      s.cublas_dim_cap = max_d;
      g_vtq_scratch_gen[dev_slot].fetch_add(1, std::memory_order_release);
      return true;
    }
    if (xg) cudaFree(xg);
    if (tf) cudaFree(tf);
    (void)cudaGetLastError();
  }
  return false;
}

bool ensure_dev_vtq_scratch(size_t need_x_blks, size_t need_mid_blks,
                            size_t need_x_f16_blks, size_t need_mid_f16_blks,
                            bool need_top2, DevVtqScratch** out_scr,
                            bool strict_f16_required = false) {
  static DevVtqScratch g_vtq_scr[16];
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    if (out_scr) *out_scr = nullptr;
    return false;
  }
  const int dev_slot = dev & 15;
  const bool gate_active = ds41_coll_gate_is_active_on_dev(dev);
  auto& s = g_vtq_scr[dev_slot];
  if (out_scr) *out_scr = &s;
  bool any_reallocated = false;

  if (need_x_blks > s.x_cap_blks || (need_x_blks > 0 && s.x_vtq == nullptr)) {
    if (!ds41_scratch_alloc_allowed(true, gate_active)) return false;
    if (s.x_vtq) {
      (void)cudaDeviceSynchronize();
      g_vtq_scratch_gen[dev_slot].fetch_add(1, std::memory_order_release);
      any_reallocated = true;
      cudaFree(s.x_vtq);
      s.x_vtq = nullptr;
      s.x_cap_blks = 0;
    }
    const size_t want = (need_x_blks < 16384ULL) ? 16384ULL : (need_x_blks + (need_x_blks >> 3));
    vx::kern::vtq_k::VtqAct128* p = nullptr;
    if (cudaMalloc(&p, want * sizeof(vx::kern::vtq_k::VtqAct128)) == cudaSuccess && p != nullptr) {
      s.x_vtq = p;
      s.x_cap_blks = want;
      any_reallocated = true;
    } else {
      (void)cudaGetLastError();
      p = nullptr;
      if (cudaMalloc(&p, need_x_blks * sizeof(vx::kern::vtq_k::VtqAct128)) == cudaSuccess && p != nullptr) {
        s.x_vtq = p;
        s.x_cap_blks = need_x_blks;
        any_reallocated = true;
      } else {
        // Preserve cudaErrorMemoryAllocation for upstream CUDA error checks and fail cleanly.
        s.x_vtq = nullptr;
        s.x_cap_blks = 0;
        s.x_f16_valid = false;
        s.x_f16_rows = 0;
        s.x_f16_nb = 0;
        return false;
      }
    }
  }
  if (need_mid_blks > s.mid_cap_blks || (need_mid_blks > 0 && s.mid_vtq == nullptr)) {
    if (!ds41_scratch_alloc_allowed(true, gate_active)) return false;
    if (s.mid_vtq) {
      (void)cudaDeviceSynchronize();
      g_vtq_scratch_gen[dev_slot].fetch_add(1, std::memory_order_release);
      any_reallocated = true;
      cudaFree(s.mid_vtq);
      s.mid_vtq = nullptr;
      s.mid_cap_blks = 0;
    }
    const size_t want = (need_mid_blks < 16384ULL) ? 16384ULL : (need_mid_blks + (need_mid_blks >> 3));
    vx::kern::vtq_k::VtqAct128* p = nullptr;
    if (cudaMalloc(&p, want * sizeof(vx::kern::vtq_k::VtqAct128)) == cudaSuccess && p != nullptr) {
      s.mid_vtq = p;
      s.mid_cap_blks = want;
      any_reallocated = true;
    } else {
      (void)cudaGetLastError();
      p = nullptr;
      if (cudaMalloc(&p, need_mid_blks * sizeof(vx::kern::vtq_k::VtqAct128)) == cudaSuccess && p != nullptr) {
        s.mid_vtq = p;
        s.mid_cap_blks = need_mid_blks;
        any_reallocated = true;
      } else {
        s.mid_vtq = nullptr;
        s.mid_cap_blks = 0;
        return false;
      }
    }
  }
  if (need_top2 && (!s.top2_val || !s.top2_idx)) {
    if (!ds41_scratch_alloc_allowed(true, gate_active)) return false;
    if (s.top2_val || s.top2_idx) {
      (void)cudaDeviceSynchronize();
      g_vtq_scratch_gen[dev_slot].fetch_add(1, std::memory_order_release);
      any_reallocated = true;
    }
    if (s.top2_val) { cudaFree(s.top2_val); s.top2_val = nullptr; }
    if (s.top2_idx) { cudaFree(s.top2_idx); s.top2_idx = nullptr; }
    float* tv = nullptr;
    int32_t* ti = nullptr;
    if (cudaMalloc(&tv, 8192 * sizeof(float)) == cudaSuccess && tv != nullptr &&
        cudaMalloc(&ti, 8192 * sizeof(int32_t)) == cudaSuccess && ti != nullptr) {
      s.top2_val = tv;
      s.top2_idx = ti;
      any_reallocated = true;
    } else {
      if (tv) cudaFree(tv);
      if (ti) cudaFree(ti);
      s.top2_val = nullptr;
      s.top2_idx = nullptr;
      return false;
    }
  }
  // HMMA FP16 prefill rotated buffers: non-strict cleanly falls back to dp4a VtqAct128;
  // Codex R6 P0-2: when `strict_f16_required` is true (`strict_lossless`), OOM MUST fail instead of degrading precision!
  if (need_x_f16_blks > s.x_f16_cap_blks || (need_x_f16_blks > 0 && s.x_rot_f16 == nullptr)) {
    if (!ds41_scratch_alloc_allowed(true, gate_active)) {
      s.x_f16_valid = false;
      if (strict_f16_required) return false;
    } else {
      if (s.x_rot_f16) {
        (void)cudaDeviceSynchronize();
        g_vtq_scratch_gen[dev_slot].fetch_add(1, std::memory_order_release);
        any_reallocated = true;
        cudaFree(s.x_rot_f16);
        s.x_rot_f16 = nullptr;
        s.x_f16_cap_blks = 0;
        s.x_f16_valid = false;
        s.x_f16_rows = 0;
        s.x_f16_nb = 0;
      }
      const size_t want = std::max<size_t>(16384ULL, need_x_f16_blks + (need_x_f16_blks >> 2));
      __half* p = nullptr;
      if (cudaMalloc(&p, want * 128ULL * sizeof(__half)) == cudaSuccess && p != nullptr) {
        s.x_rot_f16 = p;
        s.x_f16_cap_blks = want;
        any_reallocated = true;
      } else {
        (void)cudaGetLastError();
        p = nullptr;
        if (cudaMalloc(&p, need_x_f16_blks * 128ULL * sizeof(__half)) == cudaSuccess && p != nullptr) {
          s.x_rot_f16 = p;
          s.x_f16_cap_blks = need_x_f16_blks;
          any_reallocated = true;
        } else {
          s.x_rot_f16 = nullptr;
          s.x_f16_cap_blks = 0;
          s.x_f16_valid = false;
          s.x_f16_rows = 0;
          s.x_f16_nb = 0;
          if (strict_f16_required) {
            return false;  // Preserve cudaErrorMemoryAllocation for caller!
          }
          (void)cudaGetLastError();
        }
      }
    }
  }
  if (need_mid_f16_blks > s.mid_f16_cap_blks || (need_mid_f16_blks > 0 && s.mid_rot_f16 == nullptr)) {
    if (!ds41_scratch_alloc_allowed(true, gate_active)) {
      if (strict_f16_required) return false;
    } else {
      if (s.mid_rot_f16) {
        (void)cudaDeviceSynchronize();
        g_vtq_scratch_gen[dev_slot].fetch_add(1, std::memory_order_release);
        any_reallocated = true;
        cudaFree(s.mid_rot_f16);
        s.mid_rot_f16 = nullptr;
        s.mid_f16_cap_blks = 0;
      }
      const size_t want = std::max<size_t>(16384ULL, need_mid_f16_blks + (need_mid_f16_blks >> 2));
      __half* p = nullptr;
      if (cudaMalloc(&p, want * 128ULL * sizeof(__half)) == cudaSuccess && p != nullptr) {
        s.mid_rot_f16 = p;
        s.mid_f16_cap_blks = want;
        any_reallocated = true;
      } else {
        (void)cudaGetLastError();
        p = nullptr;
        if (cudaMalloc(&p, need_mid_f16_blks * 128ULL * sizeof(__half)) == cudaSuccess && p != nullptr) {
          s.mid_rot_f16 = p;
          s.mid_f16_cap_blks = need_mid_f16_blks;
          any_reallocated = true;
        } else {
          s.mid_rot_f16 = nullptr;
          s.mid_f16_cap_blks = 0;
          if (strict_f16_required) {
            return false;  // Preserve cudaErrorMemoryAllocation for caller!
          }
          (void)cudaGetLastError();
        }
      }
    }
  }
  if (any_reallocated) {
    g_vtq_scratch_gen[dev_slot].fetch_add(1, std::memory_order_release);
  }
  return true;
}

// Single-pass fused R_64 rotation -> VtqAct128 (INT8 for dp4a decode) + Quadpair FP16 (for 32-cell SMEM HMMA prefill).
// Reads x_all ONCE and runs rot128_2x64_in_reg ONCE (zero integer division!).
template <bool WRITE_VTQ, bool WRITE_F16>
__global__ void __launch_bounds__(128, 8)
k_prequant_x_vtq_and_rot_f16(const __half* __restrict__ src, int n_rows, int nb_128,
                             vx::kern::vtq_k::VtqAct128* __restrict__ dst_vtq,
                             __half* __restrict__ dst_f16) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g_blk = static_cast<int>(blockIdx.x) * 4 + wid;
  if (g_blk >= n_rows * nb_128) return;

  const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src) + static_cast<size_t>(g_blk) * 32 + lane);
  const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  float v0 = f01.x;
  float v1 = f01.y;
  float v2 = f23.x;
  float v3 = f23.y;

  vx::quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);

  const int q_dst = (lane >> 2) & 3;
  const int w_dst = ((lane >> 4) << 2) | (lane & 3);

  if constexpr (WRITE_F16) {
    const float c0 = fminf(fmaxf(v0, -65504.0f), 65504.0f);
    const float c1 = fminf(fmaxf(v1, -65504.0f), 65504.0f);
    const float c2 = fminf(fmaxf(v2, -65504.0f), 65504.0f);
    const float c3 = fminf(fmaxf(v3, -65504.0f), 65504.0f);
    const __half2 h0 = __floats2half2_rn(c0, c1);
    const __half2 h1 = __floats2half2_rn(c2, c3);
    reinterpret_cast<uint2*>(dst_f16)[static_cast<size_t>(g_blk) * 32 + q_dst * 8 + w_dst] =
        make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
  } else {
    (void)dst_f16;
  }

  if constexpr (WRITE_VTQ) {
    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
    const float scale = (mx > 0.0f && isfinite(mx)) ? (mx * (1.0f / 127.0f)) : 0.0f;
    const float inv_s = (mx > 0.0f && isfinite(mx)) ? (127.0f / mx) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
    const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
    const int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
    const int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));

    vx::kern::vtq_k::VtqAct128* dst = dst_vtq + g_blk;
    dst->qs[q_dst][w_dst] = vx::kern::vtq_k::pack_s8x4(q0, q1, q2, q3);

    int32_t s_slice = q0 + q1 + q2 + q3;
    s_slice += __shfl_xor_sync(0xFFFFFFFFu, s_slice, 1);
    s_slice += __shfl_xor_sync(0xFFFFFFFFu, s_slice, 2);
    s_slice += __shfl_xor_sync(0xFFFFFFFFu, s_slice, 16);
    if ((lane & 19) == 0) {
      dst->sum_q[q_dst] = static_cast<int16_t>(s_slice);
    }
    if (lane == 0) {
      dst->scale = scale;
      dst->pad = 0u;
    }
  } else {
    (void)dst_vtq;
  }
}

// Fast zero-division FP32 -> Quadpair-ordered R_64 rotated FP16 for SwiGLU intermediate -> W2 prefill!
__global__ void __launch_bounds__(128, 8)
k_rot_f32_to_f16_qp(const float* __restrict__ src, int n_rows, int nb_128,
                    __half* __restrict__ dst_f16) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g_blk = static_cast<int>(blockIdx.x) * 4 + wid;
  if (g_blk >= n_rows * nb_128) return;

  const float4 raw = __ldg(reinterpret_cast<const float4*>(src) + static_cast<size_t>(g_blk) * 32 + lane);
  float v0 = raw.x;
  float v1 = raw.y;
  float v2 = raw.z;
  float v3 = raw.w;
  vx::quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);

  v0 = fminf(fmaxf(v0, -65504.0f), 65504.0f);
  v1 = fminf(fmaxf(v1, -65504.0f), 65504.0f);
  v2 = fminf(fmaxf(v2, -65504.0f), 65504.0f);
  v3 = fminf(fmaxf(v3, -65504.0f), 65504.0f);
  const __half2 h0 = __floats2half2_rn(v0, v1);
  const __half2 h1 = __floats2half2_rn(v2, v3);
  const int q_dst = (lane >> 2) & 3;
  const int w_dst = ((lane >> 4) << 2) | (lane & 3);
  reinterpret_cast<uint2*>(dst_f16)[static_cast<size_t>(g_blk) * 32 + q_dst * 8 + w_dst] =
      make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

template <typename InT>
__global__ void __launch_bounds__(128, 8)
k_quantize_rows_to_vtq_act128(const InT* __restrict__ src, int n_rows, int nb_128,
                              vx::kern::vtq_k::VtqAct128* __restrict__ dst) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g_blk = static_cast<int>(blockIdx.x) * 4 + wid;
  if (g_blk >= n_rows * nb_128) return;

  float v0, v1, v2, v3;
  if constexpr (sizeof(InT) == 2) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src) + static_cast<size_t>(g_blk) * 32 + lane);
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    v0 = f01.x;
    v1 = f01.y;
    v2 = f23.x;
    v3 = f23.y;
  } else {
    const float4 raw = __ldg(reinterpret_cast<const float4*>(src) + static_cast<size_t>(g_blk) * 32 + lane);
    v0 = raw.x;
    v1 = raw.y;
    v2 = raw.z;
    v3 = raw.w;
  }
  vx::kern::vtq_k::quant_vtq_act128_in_reg(v0, v1, v2, v3, lane, dst + g_blk);
}

// Wave 6B P0-1: Device-count VtqAct128 row quantizer reading `*d_n_rows` so single-pass unified MoE
// quantizes ONLY the exact active `total_inter` rows inside CUDA Graphs!
template <typename InT>
__global__ void __launch_bounds__(128, 8)
k_quantize_rows_to_vtq_act128_dev(const InT* __restrict__ src, const int32_t* __restrict__ d_n_rows, int nb_128,
                                  vx::kern::vtq_k::VtqAct128* __restrict__ dst) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int n_rows = *d_n_rows;
  const int g_blk = static_cast<int>(blockIdx.x) * 4 + wid;
  if (g_blk >= n_rows * nb_128) return;

  float v0, v1, v2, v3;
  if constexpr (sizeof(InT) == 2) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src) + static_cast<size_t>(g_blk) * 32 + lane);
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    v0 = f01.x;
    v1 = f01.y;
    v2 = f23.x;
    v3 = f23.y;
  } else {
    const float4 raw = __ldg(reinterpret_cast<const float4*>(src) + static_cast<size_t>(g_blk) * 32 + lane);
    v0 = raw.x;
    v1 = raw.y;
    v2 = raw.z;
    v3 = raw.w;
  }
  vx::kern::vtq_k::quant_vtq_act128_in_reg(v0, v1, v2, v3, lane, dst + g_blk);
}

// Register-specialized zero-SMEM decode / small-batch VTQ Gate+Up kernel:
//   MAX_NC == 1: Pure 1-token dp4a (~38-44 regs -> 10-12 CTAs/SM on V100!)
//   MAX_NC == 2: Lean 1..2-token dp4a (~48-56 regs -> 8-10 CTAs/SM on V100!)
//   MAX_NC >= 8: 1..2-token dp4a + 3..8-token 1-tile HMMA.884 (0x6000)
template <int VTYPE, int MAX_NC>
__device__ __forceinline__ void run_vtq_expert_gu_tile(
    const vx::kern::vtq_k::VtqAct128* __restrict__ x_vtq,
    const int32_t* __restrict__ tok_ids, const float* __restrict__ tok_weights,
    HotExpertTask tk, float* __restrict__ scratch_inter,
    int dim, int inter_dim, float limit, size_t sz_w1, int m_tile, int lane) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  constexpr int TB = Traits<VTYPE>::kTileBytes;

  if (tk.n_tok <= 0) return;
  const int m_tiles = inter_dim >> 3;
  if (m_tile >= m_tiles) return;

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);

  const int NB = dim >> 7;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int row0 = m_tile * 8;

  const uint8_t* wg = tk.slab + static_cast<size_t>(m_tile) * NB * TB;
  const uint8_t* wu = wg + sz_w1;
  const int32_t* tids = tok_ids + tk.tok_off;
  const float* twts = tok_weights + tk.tok_off;
  float* out = scratch_inter + static_cast<size_t>(tk.inter_off) * inter_dim + row0;

  if constexpr (MAX_NC == 1) {
    for (int ec = 0; ec < tk.n_tok; ++ec) {
      const int i0 = __ldg(tids + ec);
      const VtqAct128* a0_base = x_vtq + static_cast<size_t>(i0) * NB;
      float g0 = 0.0f;
      float u0 = 0.0f;
#pragma unroll 1
      for (int b = 0; b < NB; ++b) {
        const VtqAct128* a0 = a0_base + b;
        const int4 p0 = __ldg(reinterpret_cast<const int4*>(a0->qs[q]));
        const int4 t0 = __ldg(reinterpret_cast<const int4*>(a0->qs[q]) + 1);
        const int sq0 = 128 * static_cast<int>(__ldg(&a0->sum_q[q]));
        const float s0 = 0.5f * __ldg(&a0->scale);

        float dg;
        uint32_t mwg[8];
        direct_decode_reg<VTYPE>(wg + static_cast<size_t>(b) * TB, lane, rbook, dg, mwg);
        {
          int u = dp4a_u8s8(mwg[0], p0.x, 0), v = dp4a_u8s8(mwg[4], t0.x, 0);
          u = dp4a_u8s8(mwg[1], p0.y, u); v = dp4a_u8s8(mwg[5], t0.y, v);
          u = dp4a_u8s8(mwg[2], p0.z, u); v = dp4a_u8s8(mwg[6], t0.z, v);
          u = dp4a_u8s8(mwg[3], p0.w, u); v = dp4a_u8s8(mwg[7], t0.w, v);
          int sum0 = u + v - sq0;
          sum0 += __shfl_xor_sync(0xffffffffu, sum0, 4);
          sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
          g0 = fmaf(static_cast<float>(sum0), dg * s0, g0);
        }

        float du;
        uint32_t mwu[8];
        direct_decode_reg<VTYPE>(wu + static_cast<size_t>(b) * TB, lane, rbook, du, mwu);
        {
          int u = dp4a_u8s8(mwu[0], p0.x, 0), v = dp4a_u8s8(mwu[4], t0.x, 0);
          u = dp4a_u8s8(mwu[1], p0.y, u); v = dp4a_u8s8(mwu[5], t0.y, v);
          u = dp4a_u8s8(mwu[2], p0.z, u); v = dp4a_u8s8(mwu[6], t0.z, v);
          u = dp4a_u8s8(mwu[3], p0.w, u); v = dp4a_u8s8(mwu[7], t0.w, v);
          int sum0 = u + v - sq0;
          sum0 += __shfl_xor_sync(0xffffffffu, sum0, 4);
          sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
          u0 = fmaf(static_cast<float>(sum0), du * s0, u0);
        }
      }
      if (q == 0) {
        out[static_cast<size_t>(ec) * inter_dim + j] = apply_clamped_swiglu(g0, u0, limit, __ldg(twts + ec));
      }
    }
  } else {
    for (int ec = 0; ec < tk.n_tok;) {
      const int rem = tk.n_tok - ec;
      const int nc = min(rem, MAX_NC);
      if (nc <= 2) {
        const int i0 = __ldg(tids + ec);
        const int i1 = (nc == 2) ? __ldg(tids + ec + 1) : i0;
        const VtqAct128* a0_base = x_vtq + static_cast<size_t>(i0) * NB;
        const VtqAct128* a1_base = x_vtq + static_cast<size_t>(i1) * NB;
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
#pragma unroll 1
        for (int b = 0; b < NB; ++b) {
          const VtqAct128* a0 = a0_base + b;
          const int4 p0 = __ldg(reinterpret_cast<const int4*>(a0->qs[q]));
          const int4 t0 = __ldg(reinterpret_cast<const int4*>(a0->qs[q]) + 1);
          const int sq0 = 128 * static_cast<int>(__ldg(&a0->sum_q[q]));
          const float s0 = 0.5f * __ldg(&a0->scale);

          int4 p1 = make_int4(0, 0, 0, 0), t1 = make_int4(0, 0, 0, 0);
          int sq1 = 0;
          float s1 = 0.0f;
          if (nc == 2) {
            const VtqAct128* a1 = a1_base + b;
            p1 = __ldg(reinterpret_cast<const int4*>(a1->qs[q]));
            t1 = __ldg(reinterpret_cast<const int4*>(a1->qs[q]) + 1);
            sq1 = 128 * static_cast<int>(__ldg(&a1->sum_q[q]));
            s1 = 0.5f * __ldg(&a1->scale);
          }

          float dg;
          uint32_t mwg[8];
          direct_decode_reg<VTYPE>(wg + static_cast<size_t>(b) * TB, lane, rbook, dg, mwg);
          {
            int u = dp4a_u8s8(mwg[0], p0.x, 0), v = dp4a_u8s8(mwg[4], t0.x, 0);
            u = dp4a_u8s8(mwg[1], p0.y, u); v = dp4a_u8s8(mwg[5], t0.y, v);
            u = dp4a_u8s8(mwg[2], p0.z, u); v = dp4a_u8s8(mwg[6], t0.z, v);
            u = dp4a_u8s8(mwg[3], p0.w, u); v = dp4a_u8s8(mwg[7], t0.w, v);
            int sum0 = u + v - sq0;
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 4);
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
            g0 = fmaf(static_cast<float>(sum0), dg * s0, g0);
            if (nc == 2) {
              int u1i = dp4a_u8s8(mwg[0], p1.x, 0), v1i = dp4a_u8s8(mwg[4], t1.x, 0);
              u1i = dp4a_u8s8(mwg[1], p1.y, u1i); v1i = dp4a_u8s8(mwg[5], t1.y, v1i);
              u1i = dp4a_u8s8(mwg[2], p1.z, u1i); v1i = dp4a_u8s8(mwg[6], t1.z, v1i);
              u1i = dp4a_u8s8(mwg[3], p1.w, u1i); v1i = dp4a_u8s8(mwg[7], t1.w, v1i);
              int sum1 = u1i + v1i - sq1;
              sum1 += __shfl_xor_sync(0xffffffffu, sum1, 4);
              sum1 += __shfl_xor_sync(0xffffffffu, sum1, 8);
              g1 = fmaf(static_cast<float>(sum1), dg * s1, g1);
            }
          }

          float du;
          uint32_t mwu[8];
          direct_decode_reg<VTYPE>(wu + static_cast<size_t>(b) * TB, lane, rbook, du, mwu);
          {
            int u = dp4a_u8s8(mwu[0], p0.x, 0), v = dp4a_u8s8(mwu[4], t0.x, 0);
            u = dp4a_u8s8(mwu[1], p0.y, u); v = dp4a_u8s8(mwu[5], t0.y, v);
            u = dp4a_u8s8(mwu[2], p0.z, u); v = dp4a_u8s8(mwu[6], t0.z, v);
            u = dp4a_u8s8(mwu[3], p0.w, u); v = dp4a_u8s8(mwu[7], t0.w, v);
            int sum0 = u + v - sq0;
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 4);
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
            u0 = fmaf(static_cast<float>(sum0), du * s0, u0);
            if (nc == 2) {
              int u1i = dp4a_u8s8(mwu[0], p1.x, 0), v1i = dp4a_u8s8(mwu[4], t1.x, 0);
              u1i = dp4a_u8s8(mwu[1], p1.y, u1i); v1i = dp4a_u8s8(mwu[5], t1.y, v1i);
              u1i = dp4a_u8s8(mwu[2], p1.z, u1i); v1i = dp4a_u8s8(mwu[6], t1.z, v1i);
              u1i = dp4a_u8s8(mwu[3], p1.w, u1i); v1i = dp4a_u8s8(mwu[7], t1.w, v1i);
              int sum1 = u1i + v1i - sq1;
              sum1 += __shfl_xor_sync(0xffffffffu, sum1, 4);
              sum1 += __shfl_xor_sync(0xffffffffu, sum1, 8);
              u1 = fmaf(static_cast<float>(sum1), du * s1, u1);
            }
          }
        }
        if (q == 0) {
          out[static_cast<size_t>(ec) * inter_dim + j] = apply_clamped_swiglu(g0, u0, limit, __ldg(twts + ec));
          if (nc == 2) {
            out[static_cast<size_t>(ec + 1) * inter_dim + j] = apply_clamped_swiglu(g1, u1, limit, __ldg(twts + ec + 1));
          }
        }
      } else if constexpr (MAX_NC >= 8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        // Native Ampere sm_80 624-TOPS INT8 IMMA (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32)!
        const int gid = lane >> 2;
        const int tid4 = lane & 3;
        const int src_w = 4 * tid4 + (gid & 3) + 16 * (gid >> 2);
        const int r_lo = 2 * tid4;
        const int r_hi = r_lo + 1;
        const int src_d0 = (r_lo & 3) + 16 * (r_lo >> 2);
        const int src_d1 = (r_hi & 3) + 16 * (r_hi >> 2);

        const int nc0 = min(nc, 8);
        const int nc1 = (MAX_NC >= 16) ? max(0, nc - 8) : 0;
        const int id0 = __ldg(tids + ec + (gid < nc0 ? gid : 0));
        const VtqAct128* ax0_base = x_vtq + static_cast<size_t>(id0) * NB;
        const VtqAct128* ax1_base =
            (nc1 > 0) ? (x_vtq + static_cast<size_t>(__ldg(tids + ec + 8 + (gid < nc1 ? gid : 0))) * NB) : nullptr;
        float acc_g0 = 0.0f, acc_g1 = 0.0f, acc_g2 = 0.0f, acc_g3 = 0.0f;
        float acc_u0 = 0.0f, acc_u1 = 0.0f, acc_u2 = 0.0f, acc_u3 = 0.0f;

#pragma unroll 1
        for (int b = 0; b < NB; ++b) {
          const VtqAct128* ax0 = ax0_base + b;
          const int4 p0 = __ldg(reinterpret_cast<const int4*>(ax0->qs[tid4]));
          const int4 t0 = __ldg(reinterpret_cast<const int4*>(ax0->qs[tid4]) + 1);
          const float sx0 = __ldg(&ax0->scale);

          int4 p1 = make_int4(0, 0, 0, 0), t1 = make_int4(0, 0, 0, 0);
          float sx1 = 0.0f;
          if (ax1_base != nullptr) {
            const VtqAct128* ax1 = ax1_base + b;
            p1 = __ldg(reinterpret_cast<const int4*>(ax1->qs[tid4]));
            t1 = __ldg(reinterpret_cast<const int4*>(ax1->qs[tid4]) + 1);
            sx1 = __ldg(&ax1->scale);
          }

          const uint32_t a0_arr[8] = {
              static_cast<uint32_t>(p0.x), static_cast<uint32_t>(p0.y), static_cast<uint32_t>(p0.z), static_cast<uint32_t>(p0.w),
              static_cast<uint32_t>(t0.x), static_cast<uint32_t>(t0.y), static_cast<uint32_t>(t0.z), static_cast<uint32_t>(t0.w)};
          const uint32_t a1_arr[8] = {
              static_cast<uint32_t>(p1.x), static_cast<uint32_t>(p1.y), static_cast<uint32_t>(p1.z), static_cast<uint32_t>(p1.w),
              static_cast<uint32_t>(t1.x), static_cast<uint32_t>(t1.y), static_cast<uint32_t>(t1.z), static_cast<uint32_t>(t1.w)};

          {
            float dg;
            uint32_t mw[8];
            direct_decode_reg<VTYPE>(wg + static_cast<size_t>(b) * TB, lane, rbook, dg, mw);
            const float d0_s = 0.5f * __shfl_sync(0xffffffffu, dg, src_d0);
            const float d1_s = 0.5f * __shfl_sync(0xffffffffu, dg, src_d1);
            int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              const uint32_t b0 = __shfl_sync(0xffffffffu, mw[2 * p + 0] ^ 0x80808080u, src_w);
              const uint32_t b1 = __shfl_sync(0xffffffffu, mw[2 * p + 1] ^ 0x80808080u, src_w);
              mma_m16n8k32_s8_vtq(s0, s1, s2, s3,
                                  a0_arr[2 * p + 0], a1_arr[2 * p + 0], a0_arr[2 * p + 1], a1_arr[2 * p + 1],
                                  b0, b1);
            }
            acc_g0 = fmaf(d0_s * sx0, static_cast<float>(s0), acc_g0);
            acc_g1 = fmaf(d1_s * sx0, static_cast<float>(s1), acc_g1);
            if (ax1_base != nullptr) {
              acc_g2 = fmaf(d0_s * sx1, static_cast<float>(s2), acc_g2);
              acc_g3 = fmaf(d1_s * sx1, static_cast<float>(s3), acc_g3);
            }
          }
          {
            float du;
            uint32_t mw[8];
            direct_decode_reg<VTYPE>(wu + static_cast<size_t>(b) * TB, lane, rbook, du, mw);
            const float d0_s = 0.5f * __shfl_sync(0xffffffffu, du, src_d0);
            const float d1_s = 0.5f * __shfl_sync(0xffffffffu, du, src_d1);
            int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              const uint32_t b0 = __shfl_sync(0xffffffffu, mw[2 * p + 0] ^ 0x80808080u, src_w);
              const uint32_t b1 = __shfl_sync(0xffffffffu, mw[2 * p + 1] ^ 0x80808080u, src_w);
              mma_m16n8k32_s8_vtq(s0, s1, s2, s3,
                                  a0_arr[2 * p + 0], a1_arr[2 * p + 0], a0_arr[2 * p + 1], a1_arr[2 * p + 1],
                                  b0, b1);
            }
            acc_u0 = fmaf(d0_s * sx0, static_cast<float>(s0), acc_u0);
            acc_u1 = fmaf(d1_s * sx0, static_cast<float>(s1), acc_u1);
            if (ax1_base != nullptr) {
              acc_u2 = fmaf(d0_s * sx1, static_cast<float>(s2), acc_u2);
              acc_u3 = fmaf(d1_s * sx1, static_cast<float>(s3), acc_u3);
            }
          }
        }
        if (gid < nc0) {
          const float tw0 = __ldg(twts + ec + gid);
          out[static_cast<size_t>(ec + gid) * inter_dim + r_lo] = apply_clamped_swiglu(acc_g0, acc_u0, limit, tw0);
          out[static_cast<size_t>(ec + gid) * inter_dim + r_hi] = apply_clamped_swiglu(acc_g1, acc_u1, limit, tw0);
        }
        if (gid < nc1) {
          const float tw1 = __ldg(twts + ec + 8 + gid);
          out[static_cast<size_t>(ec + 8 + gid) * inter_dim + r_lo] = apply_clamped_swiglu(acc_g2, acc_u2, limit, tw1);
          out[static_cast<size_t>(ec + 8 + gid) * inter_dim + r_hi] = apply_clamped_swiglu(acc_g3, acc_u3, limit, tw1);
        }
#else
        const int ra = (lane & 1) + 4 * (lane >> 4);
        const int ca = 4 * q + (lane & 2);
        const int rr = 4 * q + (lane & 1) + (lane & 16);
        if (nc <= 8 || MAX_NC < 16) {
          const int id = __ldg(tids + ec + (j < nc ? j : 0));
          const VtqAct128* ax_base = x_vtq + static_cast<size_t>(id) * NB;
          float acc_g[8] = {}, acc_u[8] = {};
#pragma unroll 1
          for (int b = 0; b < NB; ++b) {
            const VtqAct128* ax = ax_base + b;
            const int4 p = __ldg(reinterpret_cast<const int4*>(ax->qs[q]));
            const int4 t = __ldg(reinterpret_cast<const int4*>(ax->qs[q]) + 1);
            const int32_t packed[8] = {p.x, p.y, p.z, p.w, t.x, t.y, t.z, t.w};
            const float sx = __ldg(&ax->scale);
            float sc_l[4];
#pragma unroll
            for (int z = 0; z < 4; ++z) sc_l[z] = __shfl_sync(0xffffffffu, sx, ca + (z & 1) + 8 * (z & 2));

            // Sequential Gate then Up reuse of mw[8] + sub[8] -> STACK:0 across all 6 VTQ tiers!
            {
              float dg;
              uint32_t mw[8];
              direct_decode_reg<VTYPE>(wg + static_cast<size_t>(b) * TB, lane, rbook, dg, mw);
              float sub[8] = {};
#pragma unroll
              for (int z = 0; z < 8; ++z) {
                uint32_t a0, a1, b0, b1;
                bytes4_to_half2x2_0x6000(mw[z], a0, a1);
                s8x4_to_half2x2(packed[z], b0, b1);
                vtq_mma_m8n8k4(sub, a0, a1, b0, b1);
              }
              const float sa = __shfl_sync(0xffffffffu, dg, rr);
              const float sb = __shfl_sync(0xffffffffu, dg, rr + 2);
#pragma unroll
              for (int z = 0; z < 4; ++z) {
                const int i = (z & 1) + 2 * (z & 2);
                acc_g[i]     = fmaf(sa * sc_l[z], sub[i],     acc_g[i]);
                acc_g[i + 2] = fmaf(sb * sc_l[z], sub[i + 2], acc_g[i + 2]);
              }
            }
            {
              float du;
              uint32_t mw[8];
              direct_decode_reg<VTYPE>(wu + static_cast<size_t>(b) * TB, lane, rbook, du, mw);
              float sub[8] = {};
#pragma unroll
              for (int z = 0; z < 8; ++z) {
                uint32_t a0, a1, b0, b1;
                bytes4_to_half2x2_0x6000(mw[z], a0, a1);
                s8x4_to_half2x2(packed[z], b0, b1);
                vtq_mma_m8n8k4(sub, a0, a1, b0, b1);
              }
              const float sa = __shfl_sync(0xffffffffu, du, rr);
              const float sb = __shfl_sync(0xffffffffu, du, rr + 2);
#pragma unroll
              for (int z = 0; z < 4; ++z) {
                const int i = (z & 1) + 2 * (z & 2);
                acc_u[i]     = fmaf(sa * sc_l[z], sub[i],     acc_u[i]);
                acc_u[i + 2] = fmaf(sb * sc_l[z], sub[i + 2], acc_u[i + 2]);
              }
            }
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc_g[i] += __shfl_xor_sync(0xffffffffu, acc_g[i], 4);
            acc_g[i] += __shfl_xor_sync(0xffffffffu, acc_g[i], 8);
            acc_u[i] += __shfl_xor_sync(0xffffffffu, acc_u[i], 4);
            acc_u[i] += __shfl_xor_sync(0xffffffffu, acc_u[i], 8);
            const int c = (lane & 2) + (i & 1) + (i & 4);
            if (q == 0 && c < nc) {
              out[static_cast<size_t>(ec + c) * inter_dim + ra + (i & 2)] =
                  apply_clamped_swiglu(acc_g[i], acc_u[i], limit, __ldg(twts + ec + c));
            }
          }
        } else if constexpr (MAX_NC >= 16) {
          // Wave A.1: 16-node TreeSpark single-pass Gate+Up HMMA.884 (decodes wg & wu ONCE across Half-0 + Half-1!)
          const int nc1 = nc - 8;
          const int id0 = __ldg(tids + ec + j);
          const int id1 = __ldg(tids + ec + 8 + (j < nc1 ? j : 0));
          const VtqAct128* ax0_base = x_vtq + static_cast<size_t>(id0) * NB;
          const VtqAct128* ax1_base = x_vtq + static_cast<size_t>(id1) * NB;
          float acc_g0[8] = {}, acc_g1[8] = {}, acc_u0[8] = {}, acc_u1[8] = {};
#pragma unroll 1
          for (int b = 0; b < NB; ++b) {
            // Gate: decode wg ONCE, reuse across Half-0 (0..7) and Half-1 (8..nc-1)
            {
              float dg;
              uint32_t mw[8];
              direct_decode_reg<VTYPE>(wg + static_cast<size_t>(b) * TB, lane, rbook, dg, mw);
              const float sa = __shfl_sync(0xffffffffu, dg, rr);
              const float sb = __shfl_sync(0xffffffffu, dg, rr + 2);
              {
                const VtqAct128* ax0 = ax0_base + b;
                const int4 p0 = __ldg(reinterpret_cast<const int4*>(ax0->qs[q]));
                const int4 t0 = __ldg(reinterpret_cast<const int4*>(ax0->qs[q]) + 1);
                const int32_t pk0[8] = {p0.x, p0.y, p0.z, p0.w, t0.x, t0.y, t0.z, t0.w};
                const float sx0 = __ldg(&ax0->scale);
                float sub[8] = {};
#pragma unroll
                for (int z = 0; z < 8; ++z) {
                  uint32_t a0, a1, b0, b1;
                  bytes4_to_half2x2_0x6000(mw[z], a0, a1);
                  s8x4_to_half2x2(pk0[z], b0, b1);
                  vtq_mma_m8n8k4(sub, a0, a1, b0, b1);
                }
#pragma unroll
                for (int z = 0; z < 4; ++z) {
                  const int i = (z & 1) + 2 * (z & 2);
                  const float sc0 = __shfl_sync(0xffffffffu, sx0, ca + (z & 1) + 8 * (z & 2));
                  acc_g0[i]     = fmaf(sa * sc0, sub[i],     acc_g0[i]);
                  acc_g0[i + 2] = fmaf(sb * sc0, sub[i + 2], acc_g0[i + 2]);
                }
              }
              {
                const VtqAct128* ax1 = ax1_base + b;
                const int4 p1 = __ldg(reinterpret_cast<const int4*>(ax1->qs[q]));
                const int4 t1 = __ldg(reinterpret_cast<const int4*>(ax1->qs[q]) + 1);
                const int32_t pk1[8] = {p1.x, p1.y, p1.z, p1.w, t1.x, t1.y, t1.z, t1.w};
                const float sx1 = __ldg(&ax1->scale);
                float sub[8] = {};
#pragma unroll
                for (int z = 0; z < 8; ++z) {
                  uint32_t a0, a1, b0, b1;
                  bytes4_to_half2x2_0x6000(mw[z], a0, a1);
                  s8x4_to_half2x2(pk1[z], b0, b1);
                  vtq_mma_m8n8k4(sub, a0, a1, b0, b1);
                }
#pragma unroll
                for (int z = 0; z < 4; ++z) {
                  const int i = (z & 1) + 2 * (z & 2);
                  const float sc1 = __shfl_sync(0xffffffffu, sx1, ca + (z & 1) + 8 * (z & 2));
                  acc_g1[i]     = fmaf(sa * sc1, sub[i],     acc_g1[i]);
                  acc_g1[i + 2] = fmaf(sb * sc1, sub[i + 2], acc_g1[i + 2]);
                }
              }
            }
            // Up: decode wu ONCE, reuse across Half-0 and Half-1
            {
              float du;
              uint32_t mw[8];
              direct_decode_reg<VTYPE>(wu + static_cast<size_t>(b) * TB, lane, rbook, du, mw);
              const float sa = __shfl_sync(0xffffffffu, du, rr);
              const float sb = __shfl_sync(0xffffffffu, du, rr + 2);
              {
                const VtqAct128* ax0 = ax0_base + b;
                const int4 p0 = __ldg(reinterpret_cast<const int4*>(ax0->qs[q]));
                const int4 t0 = __ldg(reinterpret_cast<const int4*>(ax0->qs[q]) + 1);
                const int32_t pk0[8] = {p0.x, p0.y, p0.z, p0.w, t0.x, t0.y, t0.z, t0.w};
                const float sx0 = __ldg(&ax0->scale);
                float sub[8] = {};
#pragma unroll
                for (int z = 0; z < 8; ++z) {
                  uint32_t a0, a1, b0, b1;
                  bytes4_to_half2x2_0x6000(mw[z], a0, a1);
                  s8x4_to_half2x2(pk0[z], b0, b1);
                  vtq_mma_m8n8k4(sub, a0, a1, b0, b1);
                }
#pragma unroll
                for (int z = 0; z < 4; ++z) {
                  const int i = (z & 1) + 2 * (z & 2);
                  const float sc0 = __shfl_sync(0xffffffffu, sx0, ca + (z & 1) + 8 * (z & 2));
                  acc_u0[i]     = fmaf(sa * sc0, sub[i],     acc_u0[i]);
                  acc_u0[i + 2] = fmaf(sb * sc0, sub[i + 2], acc_u0[i + 2]);
                }
              }
              {
                const VtqAct128* ax1 = ax1_base + b;
                const int4 p1 = __ldg(reinterpret_cast<const int4*>(ax1->qs[q]));
                const int4 t1 = __ldg(reinterpret_cast<const int4*>(ax1->qs[q]) + 1);
                const int32_t pk1[8] = {p1.x, p1.y, p1.z, p1.w, t1.x, t1.y, t1.z, t1.w};
                const float sx1 = __ldg(&ax1->scale);
                float sub[8] = {};
#pragma unroll
                for (int z = 0; z < 8; ++z) {
                  uint32_t a0, a1, b0, b1;
                  bytes4_to_half2x2_0x6000(mw[z], a0, a1);
                  s8x4_to_half2x2(pk1[z], b0, b1);
                  vtq_mma_m8n8k4(sub, a0, a1, b0, b1);
                }
#pragma unroll
                for (int z = 0; z < 4; ++z) {
                  const int i = (z & 1) + 2 * (z & 2);
                  const float sc1 = __shfl_sync(0xffffffffu, sx1, ca + (z & 1) + 8 * (z & 2));
                  acc_u1[i]     = fmaf(sa * sc1, sub[i],     acc_u1[i]);
                  acc_u1[i + 2] = fmaf(sb * sc1, sub[i + 2], acc_u1[i + 2]);
                }
              }
            }
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc_g0[i] += __shfl_xor_sync(0xffffffffu, acc_g0[i], 4);
            acc_g0[i] += __shfl_xor_sync(0xffffffffu, acc_g0[i], 8);
            acc_g1[i] += __shfl_xor_sync(0xffffffffu, acc_g1[i], 4);
            acc_g1[i] += __shfl_xor_sync(0xffffffffu, acc_g1[i], 8);
            acc_u0[i] += __shfl_xor_sync(0xffffffffu, acc_u0[i], 4);
            acc_u0[i] += __shfl_xor_sync(0xffffffffu, acc_u0[i], 8);
            acc_u1[i] += __shfl_xor_sync(0xffffffffu, acc_u1[i], 4);
            acc_u1[i] += __shfl_xor_sync(0xffffffffu, acc_u1[i], 8);
            const int c = (lane & 2) + (i & 1) + (i & 4);
            if (q == 0) {
              out[static_cast<size_t>(ec + c) * inter_dim + ra + (i & 2)] =
                  apply_clamped_swiglu(acc_g0[i], acc_u0[i], limit, __ldg(twts + ec + c));
              if (c < nc1) {
                out[static_cast<size_t>(ec + 8 + c) * inter_dim + ra + (i & 2)] =
                    apply_clamped_swiglu(acc_g1[i], acc_u1[i], limit, __ldg(twts + ec + 8 + c));
              }
            }
          }
        }
#endif
      }
      ec += nc;
    }
  }
}

// Register-specialized zero-SMEM decode / small-batch VTQ Down kernel:
//   MAX_NC == 1: Pure 1-token dp4a (~36-42 regs -> 10-12 CTAs/SM on V100!)
//   MAX_NC == 2: Lean 1..2-token dp4a (~44-50 regs -> 8-10 CTAs/SM on V100!)
//   MAX_NC == 8: 1..2-token dp4a + 3..8-token 1-tile HMMA (~60 regs, 24 fewer regs than 2-tile!)
//   MAX_NC == 16: Sequential Half-0 / Half-1 reuse of sub[8] & pk[8] (saves 16 regs, STACK:0 OOM fallback!)
template <int VTYPE, int MAX_NC, bool SPLIT_K4 = false, bool DIRECT_STORE = false>
__device__ __forceinline__ void run_vtq_expert_down_tile(
    const vx::kern::vtq_k::VtqAct128* __restrict__ mid_vtq,
    const int32_t* __restrict__ tok_ids, HotExpertTask tk,
    float* __restrict__ y_accum, int dim, int inter_dim,
    size_t off_w2, int m_tile, int lane, int ks = 0) {
  static_assert(!(DIRECT_STORE && SPLIT_K4), "DIRECT_STORE cannot combine with SPLIT_K4");
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  constexpr int TB = Traits<VTYPE>::kTileBytes;

  if (tk.n_tok <= 0) return;
  const int m_tiles = dim >> 3;
  if (m_tile >= m_tiles) return;

  const int NB = inter_dim >> 7;
  const int b_beg = SPLIT_K4 ? ((NB * ks) >> 2) : 0;
  const int b_end = SPLIT_K4 ? ((NB * (ks + 1)) >> 2) : NB;
  if (b_beg >= b_end) return;

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);

  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int row0 = m_tile * 8;

  const uint8_t* w2 = tk.slab + off_w2 + static_cast<size_t>(m_tile) * NB * TB;
  const int32_t* tids = tok_ids + tk.tok_off;

  if constexpr (MAX_NC == 1) {
    for (int ec = 0; ec < tk.n_tok; ++ec) {
      const int r0 = tk.inter_off + ec;
      const VtqAct128* a0_base = mid_vtq + static_cast<size_t>(r0) * NB;
      float acc0 = 0.0f;
#pragma unroll 1
      for (int b = b_beg; b < b_end; ++b) {
        float d;
        uint32_t mw[8];
        direct_decode_reg<VTYPE>(w2 + static_cast<size_t>(b) * TB, lane, rbook, d, mw);
        const VtqAct128* a0 = a0_base + b;
        const int diff0 = direct_dot(mw, a0, q);
        acc0 = fmaf(static_cast<float>(diff0), 0.5f * d * __ldg(&a0->scale), acc0);
      }
      if (q == 0) {
        const size_t y_idx = static_cast<size_t>(__ldg(tids + ec)) * dim + row0 + j;
        if constexpr (DIRECT_STORE) y_accum[y_idx] = acc0;
        else atomicAdd(&y_accum[y_idx], acc0);
      }
    }
  } else {
    for (int ec = 0; ec < tk.n_tok;) {
      const int rem = tk.n_tok - ec;
      int nc;
      if constexpr (MAX_NC == 2) {
        nc = min(rem, 2);
      } else if constexpr (MAX_NC == 8) {
        nc = min(rem, 8);
      } else {
        nc = (rem == 9 || rem == 10) ? 8 : min(rem, 16);
      }
      if (nc <= 2) {
        const int r0 = tk.inter_off + ec;
        const int r1 = (nc == 2) ? (tk.inter_off + ec + 1) : r0;
        const VtqAct128* a0_base = mid_vtq + static_cast<size_t>(r0) * NB;
        const VtqAct128* a1_base = mid_vtq + static_cast<size_t>(r1) * NB;
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
        for (int b = b_beg; b < b_end; ++b) {
          float d;
          uint32_t mw[8];
          direct_decode_reg<VTYPE>(w2 + static_cast<size_t>(b) * TB, lane, rbook, d, mw);
          const VtqAct128* a0 = a0_base + b;
          const int diff0 = direct_dot(mw, a0, q);
          acc0 = fmaf(static_cast<float>(diff0), 0.5f * d * __ldg(&a0->scale), acc0);
          if (nc == 2) {
            const VtqAct128* a1 = a1_base + b;
            const int diff1 = direct_dot(mw, a1, q);
            acc1 = fmaf(static_cast<float>(diff1), 0.5f * d * __ldg(&a1->scale), acc1);
          }
        }
        if (q == 0) {
          const size_t y0 = static_cast<size_t>(__ldg(tids + ec)) * dim + row0 + j;
          if constexpr (DIRECT_STORE) y_accum[y0] = acc0;
          else atomicAdd(&y_accum[y0], acc0);
          if (nc == 2) {
            const size_t y1 = static_cast<size_t>(__ldg(tids + ec + 1)) * dim + row0 + j;
            if constexpr (DIRECT_STORE) y_accum[y1] = acc1;
            else atomicAdd(&y_accum[y1], acc1);
          }
        }
      } else if constexpr (MAX_NC >= 8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        // Native Ampere sm_80 624-TOPS INT8 IMMA (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32)!
        const int gid = lane >> 2;
        const int tid4 = lane & 3;
        const int src_w = 4 * tid4 + (gid & 3) + 16 * (gid >> 2);
        const int r_lo = 2 * tid4;
        const int r_hi = r_lo + 1;
        const int src_d0 = (r_lo & 3) + 16 * (r_lo >> 2);
        const int src_d1 = (r_hi & 3) + 16 * (r_hi >> 2);

        const int nc0 = min(nc, 8);
        const int nc1 = (MAX_NC >= 16) ? max(0, nc - 8) : 0;
        const int r0_src = tk.inter_off + ec + (gid < nc0 ? gid : 0);
        const VtqAct128* ax0_base = mid_vtq + static_cast<size_t>(r0_src) * NB;
        const VtqAct128* ax1_base =
            (nc1 > 0) ? (mid_vtq + static_cast<size_t>(tk.inter_off + ec + 8 + (gid < nc1 ? gid : 0)) * NB) : nullptr;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

#pragma unroll 1
        for (int b = b_beg; b < b_end; ++b) {
          float dw;
          uint32_t mw[8];
          direct_decode_reg<VTYPE>(w2 + static_cast<size_t>(b) * TB, lane, rbook, dw, mw);
          const float d0_s = 0.5f * __shfl_sync(0xffffffffu, dw, src_d0);
          const float d1_s = 0.5f * __shfl_sync(0xffffffffu, dw, src_d1);

          const VtqAct128* ax0 = ax0_base + b;
          const int4 p0 = __ldg(reinterpret_cast<const int4*>(ax0->qs[tid4]));
          const int4 t0 = __ldg(reinterpret_cast<const int4*>(ax0->qs[tid4]) + 1);
          const float sx0 = __ldg(&ax0->scale);

          int4 p1 = make_int4(0, 0, 0, 0), t1 = make_int4(0, 0, 0, 0);
          float sx1 = 0.0f;
          if (ax1_base != nullptr) {
            const VtqAct128* ax1 = ax1_base + b;
            p1 = __ldg(reinterpret_cast<const int4*>(ax1->qs[tid4]));
            t1 = __ldg(reinterpret_cast<const int4*>(ax1->qs[tid4]) + 1);
            sx1 = __ldg(&ax1->scale);
          }

          const uint32_t a0_arr[8] = {
              static_cast<uint32_t>(p0.x), static_cast<uint32_t>(p0.y), static_cast<uint32_t>(p0.z), static_cast<uint32_t>(p0.w),
              static_cast<uint32_t>(t0.x), static_cast<uint32_t>(t0.y), static_cast<uint32_t>(t0.z), static_cast<uint32_t>(t0.w)};
          const uint32_t a1_arr[8] = {
              static_cast<uint32_t>(p1.x), static_cast<uint32_t>(p1.y), static_cast<uint32_t>(p1.z), static_cast<uint32_t>(p1.w),
              static_cast<uint32_t>(t1.x), static_cast<uint32_t>(t1.y), static_cast<uint32_t>(t1.z), static_cast<uint32_t>(t1.w)};

          int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const uint32_t b0 = __shfl_sync(0xffffffffu, mw[2 * p + 0] ^ 0x80808080u, src_w);
            const uint32_t b1 = __shfl_sync(0xffffffffu, mw[2 * p + 1] ^ 0x80808080u, src_w);
            mma_m16n8k32_s8_vtq(s0, s1, s2, s3,
                                a0_arr[2 * p + 0], a1_arr[2 * p + 0], a0_arr[2 * p + 1], a1_arr[2 * p + 1],
                                b0, b1);
          }
          acc0 = fmaf(d0_s * sx0, static_cast<float>(s0), acc0);
          acc1 = fmaf(d1_s * sx0, static_cast<float>(s1), acc1);
          if (ax1_base != nullptr) {
            acc2 = fmaf(d0_s * sx1, static_cast<float>(s2), acc2);
            acc3 = fmaf(d1_s * sx1, static_cast<float>(s3), acc3);
          }
        }
        if (gid < nc0) {
          const size_t y0_base = static_cast<size_t>(__ldg(tids + ec + gid)) * dim + row0;
          if constexpr (DIRECT_STORE) {
            y_accum[y0_base + r_lo] = acc0;
            y_accum[y0_base + r_hi] = acc1;
          } else {
            atomicAdd(&y_accum[y0_base + r_lo], acc0);
            atomicAdd(&y_accum[y0_base + r_hi], acc1);
          }
        }
        if (gid < nc1) {
          const size_t y1_base = static_cast<size_t>(__ldg(tids + ec + 8 + gid)) * dim + row0;
          if constexpr (DIRECT_STORE) {
            y_accum[y1_base + r_lo] = acc2;
            y_accum[y1_base + r_hi] = acc3;
          } else {
            atomicAdd(&y_accum[y1_base + r_lo], acc2);
            atomicAdd(&y_accum[y1_base + r_hi], acc3);
          }
        }
#else
        const int ra = (lane & 1) + 4 * (lane >> 4);
        const int ca = 4 * q + (lane & 2);
        const int rr = 4 * q + (lane & 1) + (lane & 16);
        if (nc <= 8) {
          const int r_src = tk.inter_off + ec + (j < nc ? j : 0);
          const VtqAct128* ax_base = mid_vtq + static_cast<size_t>(r_src) * NB;
          float acc[8] = {};
#pragma unroll 1
          for (int b = b_beg; b < b_end; ++b) {
            const VtqAct128* ax = ax_base + b;
            const int4 p = __ldg(reinterpret_cast<const int4*>(ax->qs[q]));
            const int4 t = __ldg(reinterpret_cast<const int4*>(ax->qs[q]) + 1);
            const int32_t packed[8] = {p.x, p.y, p.z, p.w, t.x, t.y, t.z, t.w};
            const float sx = __ldg(&ax->scale);
            float d;
            uint32_t mw[8];
            direct_decode_reg<VTYPE>(w2 + static_cast<size_t>(b) * TB, lane, rbook, d, mw);
            float sub[8] = {};
#pragma unroll
            for (int z = 0; z < 8; ++z) {
              uint32_t a0, a1, b0, b1;
              bytes4_to_half2x2_0x6000(mw[z], a0, a1);
              s8x4_to_half2x2(packed[z], b0, b1);
              vtq_mma_m8n8k4(sub, a0, a1, b0, b1);
            }
            const float sa = __shfl_sync(0xffffffffu, d, rr);
            const float sb = __shfl_sync(0xffffffffu, d, rr + 2);
#pragma unroll
            for (int z = 0; z < 4; ++z) {
              const int i = (z & 1) + 2 * (z & 2);
              const float scale = __shfl_sync(0xffffffffu, sx, ca + (z & 1) + 8 * (z & 2));
              acc[i]     = fmaf(sa * scale, sub[i],     acc[i]);
              acc[i + 2] = fmaf(sb * scale, sub[i + 2], acc[i + 2]);
            }
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
            const int c = (lane & 2) + (i & 1) + (i & 4);
            if (q == 0 && c < nc) {
              const size_t y_idx = static_cast<size_t>(__ldg(tids + ec + c)) * dim + row0 + ra + (i & 2);
              if constexpr (DIRECT_STORE) y_accum[y_idx] = acc[i];
              else atomicAdd(&y_accum[y_idx], acc[i]);
            }
          }
        } else if constexpr (MAX_NC >= 16) {
          // Sequential Half-0 / Half-1 reuse of single sub[8] & pk[8] -> saves 16 regs, zero spills!
          const int nc1 = nc - 8;
          const int r0 = tk.inter_off + ec + j;
          const int r1 = tk.inter_off + ec + 8 + (j < nc1 ? j : 0);
          const VtqAct128* ax0_base = mid_vtq + static_cast<size_t>(r0) * NB;
          const VtqAct128* ax1_base = mid_vtq + static_cast<size_t>(r1) * NB;
          float acc0[8] = {}, acc1[8] = {};
#pragma unroll 1
          for (int b = b_beg; b < b_end; ++b) {
            float d;
            uint32_t mw[8];
            direct_decode_reg<VTYPE>(w2 + static_cast<size_t>(b) * TB, lane, rbook, d, mw);
            const float sa = __shfl_sync(0xffffffffu, d, rr);
            const float sb = __shfl_sync(0xffffffffu, d, rr + 2);
            {
              const VtqAct128* ax0 = ax0_base + b;
              const int4 p0 = __ldg(reinterpret_cast<const int4*>(ax0->qs[q]));
              const int4 t0 = __ldg(reinterpret_cast<const int4*>(ax0->qs[q]) + 1);
              const int32_t pk0[8] = {p0.x, p0.y, p0.z, p0.w, t0.x, t0.y, t0.z, t0.w};
              const float sx0 = __ldg(&ax0->scale);
              float sub[8] = {};
#pragma unroll
              for (int z = 0; z < 8; ++z) {
                uint32_t a0, a1, b0, b1;
                bytes4_to_half2x2_0x6000(mw[z], a0, a1);
                s8x4_to_half2x2(pk0[z], b0, b1);
                vtq_mma_m8n8k4(sub, a0, a1, b0, b1);
              }
#pragma unroll
              for (int z = 0; z < 4; ++z) {
                const int i = (z & 1) + 2 * (z & 2);
                const float sc0 = __shfl_sync(0xffffffffu, sx0, ca + (z & 1) + 8 * (z & 2));
                acc0[i]     = fmaf(sa * sc0, sub[i],     acc0[i]);
                acc0[i + 2] = fmaf(sb * sc0, sub[i + 2], acc0[i + 2]);
              }
            }
            {
              const VtqAct128* ax1 = ax1_base + b;
              const int4 p1 = __ldg(reinterpret_cast<const int4*>(ax1->qs[q]));
              const int4 t1 = __ldg(reinterpret_cast<const int4*>(ax1->qs[q]) + 1);
              const int32_t pk1[8] = {p1.x, p1.y, p1.z, p1.w, t1.x, t1.y, t1.z, t1.w};
              const float sx1 = __ldg(&ax1->scale);
              float sub[8] = {};
#pragma unroll
              for (int z = 0; z < 8; ++z) {
                uint32_t a0, a1, b0, b1;
                bytes4_to_half2x2_0x6000(mw[z], a0, a1);
                s8x4_to_half2x2(pk1[z], b0, b1);
                vtq_mma_m8n8k4(sub, a0, a1, b0, b1);
              }
#pragma unroll
              for (int z = 0; z < 4; ++z) {
                const int i = (z & 1) + 2 * (z & 2);
                const float sc1 = __shfl_sync(0xffffffffu, sx1, ca + (z & 1) + 8 * (z & 2));
                acc1[i]     = fmaf(sa * sc1, sub[i],     acc1[i]);
                acc1[i + 2] = fmaf(sb * sc1, sub[i + 2], acc1[i + 2]);
              }
            }
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 4);
            acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 8);
            acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 4);
            acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 8);
            const int c = (lane & 2) + (i & 1) + (i & 4);
            if (q == 0) {
              const size_t y0 = static_cast<size_t>(__ldg(tids + ec + c)) * dim + row0 + ra + (i & 2);
              if constexpr (DIRECT_STORE) y_accum[y0] = acc0[i];
              else atomicAdd(&y_accum[y0], acc0[i]);
              if (c < nc1) {
                const size_t y1 = static_cast<size_t>(__ldg(tids + ec + 8 + c)) * dim + row0 + ra + (i & 2);
                if constexpr (DIRECT_STORE) y_accum[y1] = acc1[i];
                else atomicAdd(&y_accum[y1], acc1[i]);
              }
            }
          }
        }
#endif
      }
      ec += nc;
    }
  }
}

// Clean-room Ampere sm_80 4-warp Cooperative In-CTA Split-K for M=1 VTQ Gate+Up+SwiGLU:
// 1 CTA (128 threads = 4 warps) cooperates on ONE m_tile (8 output rows), splitting NB=40 into
// 4x10 blocks/warp + 256B SMEM reduction before exact SwiGLU! Raises A100 occupancy 4x (8 -> 32 warps/SM)
// with ZERO global atomics and ZERO extra global writes!

template <int VTYPE>
__device__ __forceinline__ void run_vtq_expert_gu_tile_m1_coop4(
    const vx::kern::vtq_k::VtqAct128* __restrict__ x_vtq,
    const int32_t* __restrict__ tok_ids, const float* __restrict__ tok_weights,
    HotExpertTask tk, float* __restrict__ scratch_inter,
    int dim, int inter_dim, float limit, size_t sz_w1,
    int m_tile, int wid, int lane, float (&s_g)[4][8], float (&s_u)[4][8]) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  constexpr int TB = Traits<VTYPE>::kTileBytes;

  const int m_tiles = inter_dim >> 3;
  if (tk.n_tok <= 0 || m_tile >= m_tiles) return;

  const int NB = dim >> 7;
  const int b_beg = (NB * wid) >> 2;
  const int b_end = (NB * (wid + 1)) >> 2;

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);

  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int row0 = m_tile * 8;

  const uint8_t* wg = tk.slab + static_cast<size_t>(m_tile) * NB * TB;
  const uint8_t* wu = tk.slab + sz_w1 + static_cast<size_t>(m_tile) * NB * TB;
  const int32_t* tids = tok_ids + tk.tok_off;
  const float* twts = tok_weights + tk.tok_off;
  float* out = scratch_inter + static_cast<size_t>(tk.inter_off) * inter_dim + row0;

  const int i0 = __ldg(tids);
  const VtqAct128* a0_base = x_vtq + static_cast<size_t>(i0) * NB;
  float g0 = 0.0f, u0 = 0.0f;
#pragma unroll 1
  for (int b = b_beg; b < b_end; ++b) {
    const VtqAct128* a0 = a0_base + b;
    const int4 p0 = __ldg(reinterpret_cast<const int4*>(a0->qs[q]));
    const int4 t0 = __ldg(reinterpret_cast<const int4*>(a0->qs[q]) + 1);
    const int sq0 = 128 * static_cast<int>(__ldg(&a0->sum_q[q]));
    const float s0 = 0.5f * __ldg(&a0->scale);

    float dg;
    uint32_t mwg[8];
    direct_decode_reg<VTYPE>(wg + static_cast<size_t>(b) * TB, lane, rbook, dg, mwg);
    {
      int u = dp4a_u8s8(mwg[0], p0.x, 0), v = dp4a_u8s8(mwg[4], t0.x, 0);
      u = dp4a_u8s8(mwg[1], p0.y, u); v = dp4a_u8s8(mwg[5], t0.y, v);
      u = dp4a_u8s8(mwg[2], p0.z, u); v = dp4a_u8s8(mwg[6], t0.z, v);
      u = dp4a_u8s8(mwg[3], p0.w, u); v = dp4a_u8s8(mwg[7], t0.w, v);
      int sum0 = u + v - sq0;
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 4);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
      g0 = fmaf(static_cast<float>(sum0), dg * s0, g0);
    }

    float du;
    uint32_t mwu[8];
    direct_decode_reg<VTYPE>(wu + static_cast<size_t>(b) * TB, lane, rbook, du, mwu);
    {
      int u = dp4a_u8s8(mwu[0], p0.x, 0), v = dp4a_u8s8(mwu[4], t0.x, 0);
      u = dp4a_u8s8(mwu[1], p0.y, u); v = dp4a_u8s8(mwu[5], t0.y, v);
      u = dp4a_u8s8(mwu[2], p0.z, u); v = dp4a_u8s8(mwu[6], t0.z, v);
      u = dp4a_u8s8(mwu[3], p0.w, u); v = dp4a_u8s8(mwu[7], t0.w, v);
      int sum0 = u + v - sq0;
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 4);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
      u0 = fmaf(static_cast<float>(sum0), du * s0, u0);
    }
  }
  if (q == 0) {
    s_g[wid][j] = g0;
    s_u[wid][j] = u0;
  }
  __syncthreads();
  if (wid == 0 && q == 0) {
    const float gtot = (s_g[0][j] + s_g[1][j]) + (s_g[2][j] + s_g[3][j]);
    const float utot = (s_u[0][j] + s_u[1][j]) + (s_u[2][j] + s_u[3][j]);
    out[j] = apply_clamped_swiglu(gtot, utot, limit, __ldg(twts));
  }
}

template <int VTYPE>
__global__ void __launch_bounds__(128, 8)
k_moe_experts_batched_vtq_gu_m1_coop4(const vx::kern::vtq_k::VtqAct128* __restrict__ x_vtq,
                                      const int32_t* __restrict__ tok_ids, const float* __restrict__ tok_weights,
                                      const HotExpertTask* __restrict__ tasks, float* __restrict__ scratch_inter,
                                      int dim, int inter_dim, float limit, size_t sz_w1) {
  __shared__ float s_g[4][8];
  __shared__ float s_u[4][8];
  const HotExpertTask tk = tasks[blockIdx.y];
  const int m_tile = static_cast<int>(blockIdx.x);
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  run_vtq_expert_gu_tile_m1_coop4<VTYPE>(x_vtq, tok_ids, tok_weights, tk, scratch_inter,
                                         dim, inter_dim, limit, sz_w1, m_tile, wid, lane, s_g, s_u);
}

template <int VTYPE, int MAX_NC, int WARPS = 4>
__global__ void __launch_bounds__(WARPS * 32, (WARPS <= 2) ? ((MAX_NC == 1) ? 16 : 12) : ((MAX_NC == 1) ? 8 : ((MAX_NC == 2) ? 6 : ((MAX_NC <= 8) ? 4 : 3))))
k_moe_experts_batched_vtq_gu(const vx::kern::vtq_k::VtqAct128* __restrict__ x_vtq,
                             const int32_t* __restrict__ tok_ids, const float* __restrict__ tok_weights,
                             const HotExpertTask* __restrict__ tasks, float* __restrict__ scratch_inter,
                             int dim, int inter_dim, float limit, size_t sz_w1) {
  const HotExpertTask tk = tasks[blockIdx.y];
  const int m_tile = static_cast<int>(blockIdx.x) * WARPS + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  run_vtq_expert_gu_tile<VTYPE, MAX_NC>(x_vtq, tok_ids, tok_weights, tk, scratch_inter,
                                        dim, inter_dim, limit, sz_w1, m_tile, lane);
}

// Clean-room Ampere sm_80 In-CTA 4-Warp Cooperative Split-K for M=1 VTQ Down:
// 4 warps split NB=18 inside the CTA, reduce in 128B SMEM, then issue ONE atomicAdd per row!
// Cuts DSpark batched_vtq_down<66,1> (64.1 us) by >2x with ZERO extra atomic contention!
template <int VTYPE>
__global__ void __launch_bounds__(128, 8)
k_moe_experts_batched_vtq_down_m1_coop4(const vx::kern::vtq_k::VtqAct128* __restrict__ mid_vtq,
                                        const int32_t* __restrict__ tok_ids,
                                        const HotExpertTask* __restrict__ tasks,
                                        float* __restrict__ y_accum,
                                        int dim, int inter_dim, size_t off_w2) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  const HotExpertTask tk = tasks[blockIdx.y];
  const int m_tile = static_cast<int>(blockIdx.x);
  const int m_tiles = dim >> 3;
  if (tk.n_tok <= 0 || m_tile >= m_tiles) return;

  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int NB = inter_dim >> 7;
  const int b_beg = (NB * wid) >> 2;
  const int b_end = (NB * (wid + 1)) >> 2;

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int row0 = m_tile * 8;
  const uint8_t* w2 = tk.slab + off_w2 + static_cast<size_t>(m_tile) * NB * TB;
  const int32_t* tids = tok_ids + tk.tok_off;
  const VtqAct128* a0_base = mid_vtq + static_cast<size_t>(tk.inter_off) * NB;

  float acc0 = 0.0f;
#pragma unroll 1
  for (int b = b_beg; b < b_end; ++b) {
    float d;
    uint32_t mw[8];
    direct_decode_reg<VTYPE>(w2 + static_cast<size_t>(b) * TB, lane, rbook, d, mw);
    const VtqAct128* a0 = a0_base + b;
    const int diff0 = direct_dot(mw, a0, q);
    acc0 = fmaf(static_cast<float>(diff0), 0.5f * d * __ldg(&a0->scale), acc0);
  }
  __shared__ float s_y[4][8];
  if (q == 0) s_y[wid][j] = acc0;
  __syncthreads();
  if (wid == 0 && q == 0) {
    const float tot = (s_y[0][j] + s_y[1][j]) + (s_y[2][j] + s_y[3][j]);
    const size_t y_idx = static_cast<size_t>(__ldg(tids)) * dim + row0 + j;
    atomicAdd(&y_accum[y_idx], tot);
  }
}

template <int VTYPE, int MAX_NC, bool SPLIT_K4 = false, bool DIRECT_STORE = false>
__global__ void __launch_bounds__(128, (MAX_NC == 1) ? 8 : ((MAX_NC == 2) ? 6 : 4))
k_moe_experts_batched_vtq_down(const vx::kern::vtq_k::VtqAct128* __restrict__ mid_vtq,
                               const int32_t* __restrict__ tok_ids, const HotExpertTask* __restrict__ tasks,
                               float* __restrict__ y_accum, int dim, int inter_dim, size_t off_w2) {
  const HotExpertTask tk = tasks[blockIdx.y];
  const int m_tile = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  run_vtq_expert_down_tile<VTYPE, MAX_NC, SPLIT_K4, DIRECT_STORE>(mid_vtq, tok_ids, tk, y_accum,
                                                                  dim, inter_dim, off_w2, m_tile, lane,
                                                                  SPLIT_K4 ? static_cast<int>(blockIdx.z) : 0);
}

template <int VTYPE, int MAX_NC>
__global__ void __launch_bounds__(128, (MAX_NC == 1) ? 8 : ((MAX_NC == 2) ? 6 : ((MAX_NC <= 8) ? 4 : 3)))
k_moe_expert_single_vtq_gu(const vx::kern::vtq_k::VtqAct128* __restrict__ x_vtq,
                           const int32_t* __restrict__ tok_ids, const float* __restrict__ tok_weights,
                           HotExpertTask tk, float* __restrict__ scratch_inter,
                           int dim, int inter_dim, float limit, size_t sz_w1) {
  const int m_tile = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  run_vtq_expert_gu_tile<VTYPE, MAX_NC>(x_vtq, tok_ids, tok_weights, tk, scratch_inter,
                                        dim, inter_dim, limit, sz_w1, m_tile, lane);
}

template <int VTYPE, int MAX_NC, bool SPLIT_K4 = false, bool DIRECT_STORE = false>
__global__ void __launch_bounds__(128, (MAX_NC == 1) ? 8 : ((MAX_NC == 2) ? 6 : 4))
k_moe_expert_single_vtq_down(const vx::kern::vtq_k::VtqAct128* __restrict__ mid_vtq,
                             const int32_t* __restrict__ tok_ids, HotExpertTask tk,
                             float* __restrict__ y_accum, int dim, int inter_dim, size_t off_w2) {
  const int m_tile = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  run_vtq_expert_down_tile<VTYPE, MAX_NC, SPLIT_K4, DIRECT_STORE>(mid_vtq, tok_ids, tk, y_accum, dim, inter_dim, off_w2, m_tile, lane,
                                                                  SPLIT_K4 ? static_cast<int>(blockIdx.z) : 0);
}

// ============================================================================================================
// Wave 6B P0-1: Zero-Spill Persistent Single-Pass Mixed-Tier VTQ Decode Kernels
//   - Eliminates 2-pass mixed-tier launch & 21,504 empty CTA grid explosion inside CUDA Graphs!
//   - Dynamic `nt <= 2` (`dp4a`, 6 CTAs/SM) vs `nt >= 3` (`HMMA.884`, 4 CTAs/SM) specialization!
//   - Optional `DIRECT_STORE` writes non-atomically into `det_y_slots_dev` (zero memset + det=True)!
// ============================================================================================================
template <int VTYPE0, int VTYPE1>
__global__ void __launch_bounds__(128, (VTYPE0 == VTYPE1 && VTYPE0 != 65 && VTYPE0 != 67) ? 6 : ((VTYPE0 == VTYPE1) ? 5 : 4))
k_moe_vtq_persist_small_gu(const vx::kern::vtq_k::VtqAct128* __restrict__ x_vtq,
                           const int32_t* __restrict__ tok_ids, const float* __restrict__ tok_weights,
                           const HotExpertTask* __restrict__ tasks, const uint8_t* __restrict__ task_tiers,
                           const int32_t* __restrict__ counts, float* __restrict__ scratch_inter,
                           int dim, int inter_dim, float limit, size_t sz_w1_0, size_t sz_w1_1) {
  const int n_small = counts[0];
  if (n_small <= 0) return;
  const int tiles_per_exp = ((inter_dim >> 3) + 3) >> 2;
  const int total_work = n_small * tiles_per_exp;
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
    const int ti = w / tiles_per_exp;
    const int blk_x = w - ti * tiles_per_exp;
    const HotExpertTask tk = tasks[ti];
    const int m_tile = blk_x * 4 + wid;
    if constexpr (VTYPE0 == VTYPE1) {
      run_vtq_expert_gu_tile<VTYPE0, 2>(x_vtq, tok_ids, tok_weights, tk, scratch_inter,
                                        dim, inter_dim, limit, sz_w1_0, m_tile, lane);
    } else {
      if (task_tiers[ti] == 0u) {
        run_vtq_expert_gu_tile<VTYPE0, 2>(x_vtq, tok_ids, tok_weights, tk, scratch_inter,
                                          dim, inter_dim, limit, sz_w1_0, m_tile, lane);
      } else {
        run_vtq_expert_gu_tile<VTYPE1, 2>(x_vtq, tok_ids, tok_weights, tk, scratch_inter,
                                          dim, inter_dim, limit, sz_w1_1, m_tile, lane);
      }
    }
  }
}

template <int VTYPE0, int VTYPE1>
__global__ void __launch_bounds__(128, 4)
k_moe_vtq_persist_large_gu(const vx::kern::vtq_k::VtqAct128* __restrict__ x_vtq,
                           const int32_t* __restrict__ tok_ids, const float* __restrict__ tok_weights,
                           const HotExpertTask* __restrict__ tasks, const uint8_t* __restrict__ task_tiers,
                           const int32_t* __restrict__ counts, float* __restrict__ scratch_inter,
                           int dim, int inter_dim, float limit, size_t sz_w1_0, size_t sz_w1_1) {
  const int n_large = counts[1];
  if (n_large <= 0) return;
  const int n_small = counts[0];
  const int tiles_per_exp = ((inter_dim >> 3) + 3) >> 2;
  const int total_work = n_large * tiles_per_exp;
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
    const int li = w / tiles_per_exp;
    const int blk_x = w - li * tiles_per_exp;
    const int ti = n_small + li;
    const HotExpertTask tk = tasks[ti];
    const int m_tile = blk_x * 4 + wid;
    if constexpr (VTYPE0 == VTYPE1) {
      run_vtq_expert_gu_tile<VTYPE0, 8>(x_vtq, tok_ids, tok_weights, tk, scratch_inter,
                                        dim, inter_dim, limit, sz_w1_0, m_tile, lane);
    } else {
      if (task_tiers[ti] == 0u) {
        run_vtq_expert_gu_tile<VTYPE0, 8>(x_vtq, tok_ids, tok_weights, tk, scratch_inter,
                                          dim, inter_dim, limit, sz_w1_0, m_tile, lane);
      } else {
        run_vtq_expert_gu_tile<VTYPE1, 8>(x_vtq, tok_ids, tok_weights, tk, scratch_inter,
                                          dim, inter_dim, limit, sz_w1_1, m_tile, lane);
      }
    }
  }
}

template <int VTYPE0, int VTYPE1>
__global__ void __launch_bounds__(128, (VTYPE0 == VTYPE1 && VTYPE0 != 65 && VTYPE0 != 67) ? 8 : 6)
k_moe_vtq_persist_m1_gu(const vx::kern::vtq_k::VtqAct128* __restrict__ x_vtq,
                        const int32_t* __restrict__ tok_ids, const float* __restrict__ tok_weights,
                        const HotExpertTask* __restrict__ tasks, const uint8_t* __restrict__ task_tiers,
                        const int32_t* __restrict__ counts, float* __restrict__ scratch_inter,
                        int dim, int inter_dim, float limit, size_t sz_w1_0, size_t sz_w1_1) {
  const int n_small = counts[0];
  if (n_small <= 0) return;
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ float s_g[4][8];
  __shared__ float s_u[4][8];
  const int tiles_per_exp = inter_dim >> 3;
  const int total_work = n_small * tiles_per_exp;
  for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
    const int ti = w / tiles_per_exp;
    const int m_tile = w - ti * tiles_per_exp;
    const HotExpertTask tk = tasks[ti];
    if constexpr (VTYPE0 == VTYPE1) {
      run_vtq_expert_gu_tile_m1_coop4<VTYPE0>(x_vtq, tok_ids, tok_weights, tk, scratch_inter,
                                              dim, inter_dim, limit, sz_w1_0, m_tile, wid, lane, s_g, s_u);
    } else {
      if (task_tiers[ti] == 0u) {
        run_vtq_expert_gu_tile_m1_coop4<VTYPE0>(x_vtq, tok_ids, tok_weights, tk, scratch_inter,
                                                dim, inter_dim, limit, sz_w1_0, m_tile, wid, lane, s_g, s_u);
      } else {
        run_vtq_expert_gu_tile_m1_coop4<VTYPE1>(x_vtq, tok_ids, tok_weights, tk, scratch_inter,
                                                dim, inter_dim, limit, sz_w1_1, m_tile, wid, lane, s_g, s_u);
      }
    }
    __syncthreads();
  }
#else
  const int tiles_per_exp = ((inter_dim >> 3) + 3) >> 2;
  const int total_work = n_small * tiles_per_exp;
  for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
    const int ti = w / tiles_per_exp;
    const int blk_x = w - ti * tiles_per_exp;
    const HotExpertTask tk = tasks[ti];
    const int m_tile = blk_x * 4 + wid;
    if constexpr (VTYPE0 == VTYPE1) {
      run_vtq_expert_gu_tile<VTYPE0, 1>(x_vtq, tok_ids, tok_weights, tk, scratch_inter,
                                        dim, inter_dim, limit, sz_w1_0, m_tile, lane);
    } else {
      if (task_tiers[ti] == 0u) {
        run_vtq_expert_gu_tile<VTYPE0, 1>(x_vtq, tok_ids, tok_weights, tk, scratch_inter,
                                          dim, inter_dim, limit, sz_w1_0, m_tile, lane);
      } else {
        run_vtq_expert_gu_tile<VTYPE1, 1>(x_vtq, tok_ids, tok_weights, tk, scratch_inter,
                                          dim, inter_dim, limit, sz_w1_1, m_tile, lane);
      }
    }
  }
#endif
}

template <int VTYPE0, int VTYPE1>
__global__ void __launch_bounds__(128, (VTYPE0 == VTYPE1) ? 8 : 6)
k_moe_vtq_persist_m1_down_sk4(const vx::kern::vtq_k::VtqAct128* __restrict__ mid_vtq,
                              const int32_t* __restrict__ tok_ids, const HotExpertTask* __restrict__ tasks,
                              const uint8_t* __restrict__ task_tiers, const int32_t* __restrict__ counts,
                              float* __restrict__ y_accum, int dim, int inter_dim,
                              size_t off_w2_0, size_t off_w2_1) {
  const int n_small = counts[0];
  if (n_small <= 0) return;
  const int tiles_per_exp = ((dim >> 3) + 3) >> 2;
  const int total_work = n_small * tiles_per_exp;
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int sk_idx = static_cast<int>(blockIdx.z);
  for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
    const int ti = w / tiles_per_exp;
    const int blk_x = w - ti * tiles_per_exp;
    const HotExpertTask tk = tasks[ti];
    const int m_tile = blk_x * 4 + wid;
    if constexpr (VTYPE0 == VTYPE1) {
      run_vtq_expert_down_tile<VTYPE0, 1, true, false>(
          mid_vtq, tok_ids, tk, y_accum, dim, inter_dim, off_w2_0, m_tile, lane, sk_idx);
    } else {
      if (task_tiers[ti] == 0u) {
        run_vtq_expert_down_tile<VTYPE0, 1, true, false>(
            mid_vtq, tok_ids, tk, y_accum, dim, inter_dim, off_w2_0, m_tile, lane, sk_idx);
      } else {
        run_vtq_expert_down_tile<VTYPE1, 1, true, false>(
            mid_vtq, tok_ids, tk, y_accum, dim, inter_dim, off_w2_1, m_tile, lane, sk_idx);
      }
    }
  }
}

template <int VTYPE0, int VTYPE1, bool DIRECT_STORE>
__global__ void __launch_bounds__(128, (VTYPE0 == VTYPE1) ? 6 : 4)
k_moe_vtq_persist_small_down(const vx::kern::vtq_k::VtqAct128* __restrict__ mid_vtq,
                             const int32_t* __restrict__ tok_ids, const HotExpertTask* __restrict__ tasks,
                             const uint8_t* __restrict__ task_tiers, const int32_t* __restrict__ counts,
                             float* __restrict__ y_accum, int dim, int inter_dim,
                             size_t off_w2_0, size_t off_w2_1) {
  const int n_small = counts[0];
  if (n_small <= 0) return;
  const int tiles_per_exp = ((dim >> 3) + 3) >> 2;
  const int total_work = n_small * tiles_per_exp;
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
    const int ti = w / tiles_per_exp;
    const int blk_x = w - ti * tiles_per_exp;
    const HotExpertTask tk = tasks[ti];
    const int m_tile = blk_x * 4 + wid;
    if constexpr (VTYPE0 == VTYPE1) {
      run_vtq_expert_down_tile<VTYPE0, 2, false, DIRECT_STORE>(
          mid_vtq, tok_ids, tk, y_accum, dim, inter_dim, off_w2_0, m_tile, lane, 0);
    } else {
      if (task_tiers[ti] == 0u) {
        run_vtq_expert_down_tile<VTYPE0, 2, false, DIRECT_STORE>(
            mid_vtq, tok_ids, tk, y_accum, dim, inter_dim, off_w2_0, m_tile, lane, 0);
      } else {
        run_vtq_expert_down_tile<VTYPE1, 2, false, DIRECT_STORE>(
            mid_vtq, tok_ids, tk, y_accum, dim, inter_dim, off_w2_1, m_tile, lane, 0);
      }
    }
  }
}

template <int VTYPE0, int VTYPE1, bool DIRECT_STORE>
__global__ void __launch_bounds__(128, 4)
k_moe_vtq_persist_large_down(const vx::kern::vtq_k::VtqAct128* __restrict__ mid_vtq,
                             const int32_t* __restrict__ tok_ids, const HotExpertTask* __restrict__ tasks,
                             const uint8_t* __restrict__ task_tiers, const int32_t* __restrict__ counts,
                             float* __restrict__ y_accum, int dim, int inter_dim,
                             size_t off_w2_0, size_t off_w2_1) {
  const int n_large = counts[1];
  if (n_large <= 0) return;
  const int n_small = counts[0];
  const int tiles_per_exp = ((dim >> 3) + 3) >> 2;
  const int total_work = n_large * tiles_per_exp;
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  for (int w = static_cast<int>(blockIdx.x); w < total_work; w += static_cast<int>(gridDim.x)) {
    const int li = w / tiles_per_exp;
    const int blk_x = w - li * tiles_per_exp;
    const int ti = n_small + li;
    const HotExpertTask tk = tasks[ti];
    const int m_tile = blk_x * 4 + wid;
    if constexpr (VTYPE0 == VTYPE1) {
      run_vtq_expert_down_tile<VTYPE0, 8, false, DIRECT_STORE>(
          mid_vtq, tok_ids, tk, y_accum, dim, inter_dim, off_w2_0, m_tile, lane, 0);
    } else {
      if (task_tiers[ti] == 0u) {
        run_vtq_expert_down_tile<VTYPE0, 8, false, DIRECT_STORE>(
            mid_vtq, tok_ids, tk, y_accum, dim, inter_dim, off_w2_0, m_tile, lane, 0);
      } else {
        run_vtq_expert_down_tile<VTYPE1, 8, false, DIRECT_STORE>(
            mid_vtq, tok_ids, tk, y_accum, dim, inter_dim, off_w2_1, m_tile, lane, 0);
      }
    }
  }
}

// ============================================================================================================
// 4. Wave 3B Volta sm_70 FP16-Act 32-Cell Zero-Bank-Conflict SMEM HMMA.884 Prefill VTQ Kernels
//    - Feeds R_64-rotated FP16 activations directly into Volta HMMA.884 with per-row weight scale (d * 8.0f)
//      pre-multiplied into A-fragments and 0.125f applied ONCE at epilogue (ZERO per-128-block sx rescaling,
//      ZERO s8x4_to_half2x2, ZERO sub[8] zero/FMA overhead, ~10x higher activation precision than INT8!).
//    - XOR-swizzled SMEM `x_sm[32][kMaxCells]` (4 KB for MAX_NTILES=2 -> 4-5 CTAs/SM; 8 KB for MAX_NTILES=4 ->
//      3-4 CTAs/SM) guarantees 0.00% bank conflicts on BOTH cooperative STS.64 stores and HMMA LDS.64 loads!
//    - Paired Gate/Up warps (4 Gate + 4 Up = 32 rows/CTA) cut GU accumulator regs in half (32 vs 64 regs ->
//      STACK:0 across all 6 VTQ tiers!) and reuse x_sm as g_sm[4][kMaxCells][8] for fused SwiGLU at epilogue!
//    - 8-warp Down (64 rows/CTA = 80 CTAs/expert for dim=5120 -> 100% 80-SM V100 wave saturation!).
//    - Overlaps VTQ HBM2 weight load + DirectRegBook decode with SMEM activation load BEFORE __syncthreads()!
// ============================================================================================================

// Wave C.2: Double-Buffered 4-Way Direct-VTQ HMMA.884 Prefill Pipeline (halves __syncthreads() 80 -> 41 & overlaps load/HMMA!)
template <int VTYPE, int NTILES, int MAX_CELLS>
__device__ __forceinline__ void ds_vtq_f16_gu_pass(
    const uint8_t* __restrict__ w_my, bool valid_tile,
    const vx::kern::vtq_k::DirectRegBook<VTYPE>& rbook,
    const int32_t* __restrict__ tids, const float* __restrict__ twts,
    const uint4* __restrict__ x_qp_u4, uint2 (&x_sm)[2][32][MAX_CELLS],
    int (&sh_ids)[MAX_CELLS], float (&sh_twts)[MAX_CELLS],
    int ec, int nc, int NB, int inter_dim, int row0, float limit,
    int tid, int pair_id, int is_up, int lane, int q, int j, int ra,
    float* __restrict__ out_base) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  constexpr int kSwzMask = MAX_CELLS - 1;
  static_assert(sizeof(x_sm) >= 4ULL * static_cast<size_t>(MAX_CELLS) * 8ULL * sizeof(float),
                "x_sm must accommodate g_sm epilogue staging");

  if (tid < nc) {
    sh_ids[tid] = __ldg(tids + ec + tid);
    sh_twts[tid] = __ldg(twts + ec + tid);
  }
  __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  (void)q; (void)j; (void)ra;
  constexpr int NP16 = (NTILES + 1) >> 1;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int src_lane = 4 * tid4 + (gid & 3) + 16 * (gid >> 2);
  float acc[NP16][4];
#pragma unroll
  for (int p = 0; p < NP16; ++p) acc[p][0] = acc[p][1] = acc[p][2] = acc[p][3] = 0.0f;

  const int total_u4 = nc << 4;
  const int nc_m1 = nc - 1;

  for (int idx = tid; idx < total_u4; idx += 256) {
    const int c_loc = idx >> 4;
    const int u4_i = idx & 15;
    const int id = sh_ids[c_loc];
    const uint4 raw = __ldg(x_qp_u4 + (static_cast<size_t>(id) * NB + 0) * 16 + u4_i);
    const int col = c_loc ^ (u4_i & kSwzMask);
    x_sm[0][u4_i * 2 + 0][col] = make_uint2(raw.x, raw.y);
    x_sm[0][u4_i * 2 + 1][col] = make_uint2(raw.z, raw.w);
  }
  float d_cur = 0.0f;
  uint32_t mw_cur[8] = {};
  if (valid_tile) {
    direct_decode_reg<VTYPE>(w_my, lane, rbook, d_cur, mw_cur);
  }
  __syncthreads();

#pragma unroll 1
  for (int b = 0; b < NB; ++b) {
    const int cur = b & 1;
    const int nxt = cur ^ 1;
    if (b + 1 < NB) {
      for (int idx = tid; idx < total_u4; idx += 256) {
        const int c_loc = idx >> 4;
        const int u4_i = idx & 15;
        const int id = sh_ids[c_loc];
        const uint4 raw = __ldg(x_qp_u4 + (static_cast<size_t>(id) * NB + (b + 1)) * 16 + u4_i);
        const int col = c_loc ^ (u4_i & kSwzMask);
        x_sm[nxt][u4_i * 2 + 0][col] = make_uint2(raw.x, raw.y);
        x_sm[nxt][u4_i * 2 + 1][col] = make_uint2(raw.z, raw.w);
      }
    }

    if (valid_tile) {
      const __half2 d_h2 = __float2half2_rn(d_cur * 8.0f);
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        uint32_t a0_u, a1_u;
        bytes4_to_half2x2_0x6000(mw_cur[z], a0_u, a1_u);
        const __half2 ha0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
        const __half2 ha1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
        const uint32_t b0 = __shfl_sync(0xffffffffu, *reinterpret_cast<const uint32_t*>(&ha0), src_lane);
        const uint32_t b1 = __shfl_sync(0xffffffffu, *reinterpret_cast<const uint32_t*>(&ha1), src_lane);
        const int u2_off = tid4 * 8 + z;
        const int swz = (tid4 * 4 + (z >> 1)) & kSwzMask;
#pragma unroll
        for (int p = 0; p < NP16; ++p) {
          const int c0 = min(p * 16 + gid, nc_m1);
          const int c1 = min(p * 16 + 8 + gid, nc_m1);
          const uint2 xv0 = x_sm[cur][u2_off][c0 ^ swz];
          const uint2 xv1 = x_sm[cur][u2_off][c1 ^ swz];
          mma_m16n8k16_f16_vtq(acc[p][0], acc[p][1], acc[p][2], acc[p][3],
                               xv0.x, xv1.x, xv0.y, xv1.y, b0, b1);
        }
      }
    }

    if (b + 1 < NB) {
      if (valid_tile) {
        direct_decode_reg<VTYPE>(w_my + static_cast<size_t>(b + 1) * TB, lane, rbook, d_cur, mw_cur);
      }
      __syncthreads();
    }
  }
  __syncthreads();

  float (*g_sm)[MAX_CELLS][8] = reinterpret_cast<float (*)[MAX_CELLS][8]>(&x_sm[0][0][0]);
  const int r_lo = 2 * tid4;
  const int r_hi = r_lo + 1;
  if (valid_tile && is_up == 0) {
#pragma unroll
    for (int p = 0; p < NP16; ++p) {
      const int c0 = p * 16 + gid;
      const int c1 = c0 + 8;
      if (c0 < nc) {
        g_sm[pair_id][c0][r_lo] = acc[p][0] * 0.125f;
        g_sm[pair_id][c0][r_hi] = acc[p][1] * 0.125f;
      }
      if (c1 < nc) {
        g_sm[pair_id][c1][r_lo] = acc[p][2] * 0.125f;
        g_sm[pair_id][c1][r_hi] = acc[p][3] * 0.125f;
      }
    }
  }
  __syncthreads();
  if (valid_tile && is_up != 0) {
#pragma unroll
    for (int p = 0; p < NP16; ++p) {
      const int c0 = p * 16 + gid;
      const int c1 = c0 + 8;
      if (c0 < nc) {
        const float tw0 = sh_twts[c0];
        out_base[static_cast<size_t>(ec + c0) * inter_dim + row0 + r_lo] =
            apply_clamped_swiglu(g_sm[pair_id][c0][r_lo], acc[p][0] * 0.125f, limit, tw0);
        out_base[static_cast<size_t>(ec + c0) * inter_dim + row0 + r_hi] =
            apply_clamped_swiglu(g_sm[pair_id][c0][r_hi], acc[p][1] * 0.125f, limit, tw0);
      }
      if (c1 < nc) {
        const float tw1 = sh_twts[c1];
        out_base[static_cast<size_t>(ec + c1) * inter_dim + row0 + r_lo] =
            apply_clamped_swiglu(g_sm[pair_id][c1][r_lo], acc[p][2] * 0.125f, limit, tw1);
        out_base[static_cast<size_t>(ec + c1) * inter_dim + row0 + r_hi] =
            apply_clamped_swiglu(g_sm[pair_id][c1][r_hi], acc[p][3] * 0.125f, limit, tw1);
      }
    }
  }
#else
  float acc[NTILES][8];
#pragma unroll
  for (int t = 0; t < NTILES; ++t) {
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;
  }

  const int total_u4 = nc << 4;  // nc * 16 uint4s = nc * 256 B
  const int nc_m1 = nc - 1;

  // Prologue: load tile b=0 into stage 0 and decode weight b=0
  for (int idx = tid; idx < total_u4; idx += 256) {
    const int c_loc = idx >> 4;
    const int u4_i = idx & 15;
    const int id = sh_ids[c_loc];
    const uint4 raw = __ldg(x_qp_u4 + (static_cast<size_t>(id) * NB + 0) * 16 + u4_i);
    const int col = c_loc ^ (u4_i & kSwzMask);
    x_sm[0][u4_i * 2 + 0][col] = make_uint2(raw.x, raw.y);
    x_sm[0][u4_i * 2 + 1][col] = make_uint2(raw.z, raw.w);
  }
  float d_cur = 0.0f;
  uint32_t mw_cur[8] = {};
  if (valid_tile) {
    direct_decode_reg<VTYPE>(w_my, lane, rbook, d_cur, mw_cur);
  }
  __syncthreads();

#pragma unroll 1
  for (int b = 0; b < NB; ++b) {
    const int cur = b & 1;
    const int nxt = cur ^ 1;
    // 1. Overlap next K-block SMEM fill (stage nxt) with current K-block HMMA (stage cur)
    if (b + 1 < NB) {
      for (int idx = tid; idx < total_u4; idx += 256) {
        const int c_loc = idx >> 4;
        const int u4_i = idx & 15;
        const int id = sh_ids[c_loc];
        const uint4 raw = __ldg(x_qp_u4 + (static_cast<size_t>(id) * NB + (b + 1)) * 16 + u4_i);
        const int col = c_loc ^ (u4_i & kSwzMask);
        x_sm[nxt][u4_i * 2 + 0][col] = make_uint2(raw.x, raw.y);
        x_sm[nxt][u4_i * 2 + 1][col] = make_uint2(raw.z, raw.w);
      }
    }

    // 2. Back-to-back Volta HMMA.884 on stage cur with 0-bank-conflict LDS.64
    if (valid_tile) {
      const __half2 d_h2 = __float2half2_rn(d_cur * 8.0f);
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        uint32_t a0_u, a1_u;
        bytes4_to_half2x2_0x6000(mw_cur[z], a0_u, a1_u);
        const __half2 ha0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
        const __half2 ha1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
        const int u2_off = q * 8 + z;
        const int swz = (q * 4 + (z >> 1)) & kSwzMask;
#pragma unroll
        for (int t = 0; t < NTILES; ++t) {
          const int c_idx = min(t * 8 + j, nc_m1);
          const uint2 bv = x_sm[cur][u2_off][c_idx ^ swz];
          vtq_mma_m8n8k4(acc[t], a0, a1, bv.x, bv.y);
        }
      }
    }

    // 3. Decode next K-block weight and issue ONE single __syncthreads() per K-block!
    if (b + 1 < NB) {
      if (valid_tile) {
        direct_decode_reg<VTYPE>(w_my + static_cast<size_t>(b + 1) * TB, lane, rbook, d_cur, mw_cur);
      }
      __syncthreads();
    }
  }
  __syncthreads();

  // 4. Reuse x_sm as g_sm[4][MAX_CELLS][8] so even warps (Gate) hand off to odd warps (Up) for fused SwiGLU
  float (*g_sm)[MAX_CELLS][8] = reinterpret_cast<float (*)[MAX_CELLS][8]>(&x_sm[0][0][0]);
  if (valid_tile && is_up == 0) {
#pragma unroll
    for (int t = 0; t < NTILES; ++t) {
      const int rem_t = nc - t * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[t][i] += __shfl_xor_sync(0xffffffffu, acc[t][i], 4);
        acc[t][i] += __shfl_xor_sync(0xffffffffu, acc[t][i], 8);
        const int c = (lane & 2) + (i & 1) + (i & 4);
        if (q == 0 && c < rem_t) {
          g_sm[pair_id][t * 8 + c][ra + (i & 2)] = acc[t][i] * 0.125f;
        }
      }
    }
  }
  __syncthreads();
  if (valid_tile && is_up != 0) {
#pragma unroll
    for (int t = 0; t < NTILES; ++t) {
      const int rem_t = nc - t * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[t][i] += __shfl_xor_sync(0xffffffffu, acc[t][i], 4);
        acc[t][i] += __shfl_xor_sync(0xffffffffu, acc[t][i], 8);
        const int c = (lane & 2) + (i & 1) + (i & 4);
        if (q == 0 && c < rem_t) {
          const int c_loc = t * 8 + c;
          const int r_loc = ra + (i & 2);
          const float gv = g_sm[pair_id][c_loc][r_loc];
          const float uv = acc[t][i] * 0.125f;
          out_base[static_cast<size_t>(ec + c_loc) * inter_dim + row0 + r_loc] =
              apply_clamped_swiglu(gv, uv, limit, sh_twts[c_loc]);
        }
      }
    }
  }
#endif
}

template <int VTYPE, int NTILES, int MAX_CELLS, bool DIRECT_STORE = false>
__device__ __forceinline__ void ds_vtq_f16_down_pass(
    const uint8_t* __restrict__ w2, bool valid_tile,
    const vx::kern::vtq_k::DirectRegBook<VTYPE>& rbook,
    const int32_t* __restrict__ tids,
    const uint4* __restrict__ mid_qp_u4, uint2 (&x_sm)[2][32][MAX_CELLS], int (&sh_tids)[MAX_CELLS],
    int inter_off, int ec, int nc, int NB, int dim, int row0,
    int tid, int lane, int q, int j, int ra,
    float* __restrict__ y_accum) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  constexpr int kSwzMask = MAX_CELLS - 1;

  if (tid < nc) {
    sh_tids[tid] = __ldg(tids + ec + tid);
  }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  (void)q; (void)j; (void)ra;
  constexpr int NP16 = (NTILES + 1) >> 1;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int src_lane = 4 * tid4 + (gid & 3) + 16 * (gid >> 2);
  float acc[NP16][4];
#pragma unroll
  for (int p = 0; p < NP16; ++p) acc[p][0] = acc[p][1] = acc[p][2] = acc[p][3] = 0.0f;

  const int total_u4 = nc << 4;
  const int nc_m1 = nc - 1;
  const int r_base = inter_off + ec;

  for (int idx = tid; idx < total_u4; idx += 256) {
    const int c_loc = idx >> 4;
    const int u4_i = idx & 15;
    const uint4 raw = __ldg(mid_qp_u4 + (static_cast<size_t>(r_base + c_loc) * NB + 0) * 16 + u4_i);
    const int col = c_loc ^ (u4_i & kSwzMask);
    x_sm[0][u4_i * 2 + 0][col] = make_uint2(raw.x, raw.y);
    x_sm[0][u4_i * 2 + 1][col] = make_uint2(raw.z, raw.w);
  }
  float d_cur = 0.0f;
  uint32_t mw_cur[8] = {};
  if (valid_tile) {
    direct_decode_reg<VTYPE>(w2, lane, rbook, d_cur, mw_cur);
  }
  __syncthreads();

#pragma unroll 1
  for (int b = 0; b < NB; ++b) {
    const int cur = b & 1;
    const int nxt = cur ^ 1;
    if (b + 1 < NB) {
      for (int idx = tid; idx < total_u4; idx += 256) {
        const int c_loc = idx >> 4;
        const int u4_i = idx & 15;
        const uint4 raw = __ldg(mid_qp_u4 + (static_cast<size_t>(r_base + c_loc) * NB + (b + 1)) * 16 + u4_i);
        const int col = c_loc ^ (u4_i & kSwzMask);
        x_sm[nxt][u4_i * 2 + 0][col] = make_uint2(raw.x, raw.y);
        x_sm[nxt][u4_i * 2 + 1][col] = make_uint2(raw.z, raw.w);
      }
    }

    if (valid_tile) {
      const __half2 d_h2 = __float2half2_rn(d_cur * 8.0f);
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        uint32_t a0_u, a1_u;
        bytes4_to_half2x2_0x6000(mw_cur[z], a0_u, a1_u);
        const __half2 ha0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
        const __half2 ha1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
        const uint32_t b0 = __shfl_sync(0xffffffffu, *reinterpret_cast<const uint32_t*>(&ha0), src_lane);
        const uint32_t b1 = __shfl_sync(0xffffffffu, *reinterpret_cast<const uint32_t*>(&ha1), src_lane);
        const int u2_off = tid4 * 8 + z;
        const int swz = (tid4 * 4 + (z >> 1)) & kSwzMask;
#pragma unroll
        for (int p = 0; p < NP16; ++p) {
          const int c0 = min(p * 16 + gid, nc_m1);
          const int c1 = min(p * 16 + 8 + gid, nc_m1);
          const uint2 xv0 = x_sm[cur][u2_off][c0 ^ swz];
          const uint2 xv1 = x_sm[cur][u2_off][c1 ^ swz];
          mma_m16n8k16_f16_vtq(acc[p][0], acc[p][1], acc[p][2], acc[p][3],
                               xv0.x, xv1.x, xv0.y, xv1.y, b0, b1);
        }
      }
    }

    if (b + 1 < NB) {
      if (valid_tile) {
        direct_decode_reg<VTYPE>(w2 + static_cast<size_t>(b + 1) * TB, lane, rbook, d_cur, mw_cur);
      }
      __syncthreads();
    }
  }

  if (valid_tile) {
    const int r0 = row0 + 2 * tid4;
    const int r1 = r0 + 1;
#pragma unroll
    for (int p = 0; p < NP16; ++p) {
      const int c0 = p * 16 + gid;
      const int c1 = c0 + 8;
      if (c0 < nc) {
        const size_t y0_row = static_cast<size_t>(sh_tids[c0]) * dim;
        const float v0 = acc[p][0] * 0.125f;
        const float v1 = acc[p][1] * 0.125f;
        if constexpr (DIRECT_STORE) {
          y_accum[y0_row + r0] = v0;
          y_accum[y0_row + r1] = v1;
        } else {
          atomicAdd(&y_accum[y0_row + r0], v0);
          atomicAdd(&y_accum[y0_row + r1], v1);
        }
      }
      if (c1 < nc) {
        const size_t y1_row = static_cast<size_t>(sh_tids[c1]) * dim;
        const float v2 = acc[p][2] * 0.125f;
        const float v3 = acc[p][3] * 0.125f;
        if constexpr (DIRECT_STORE) {
          y_accum[y1_row + r0] = v2;
          y_accum[y1_row + r1] = v3;
        } else {
          atomicAdd(&y_accum[y1_row + r0], v2);
          atomicAdd(&y_accum[y1_row + r1], v3);
        }
      }
    }
  }
#else
  float acc[NTILES][8];
#pragma unroll
  for (int t = 0; t < NTILES; ++t) {
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;
  }

  const int total_u4 = nc << 4;
  const int nc_m1 = nc - 1;
  const int r_base = inter_off + ec;

  // Prologue: load b=0 into stage 0 and decode w2 b=0
  for (int idx = tid; idx < total_u4; idx += 256) {
    const int c_loc = idx >> 4;
    const int u4_i = idx & 15;
    const uint4 raw = __ldg(mid_qp_u4 + (static_cast<size_t>(r_base + c_loc) * NB + 0) * 16 + u4_i);
    const int col = c_loc ^ (u4_i & kSwzMask);
    x_sm[0][u4_i * 2 + 0][col] = make_uint2(raw.x, raw.y);
    x_sm[0][u4_i * 2 + 1][col] = make_uint2(raw.z, raw.w);
  }
  float d_cur = 0.0f;
  uint32_t mw_cur[8] = {};
  if (valid_tile) {
    direct_decode_reg<VTYPE>(w2, lane, rbook, d_cur, mw_cur);
  }
  __syncthreads();

#pragma unroll 1
  for (int b = 0; b < NB; ++b) {
    const int cur = b & 1;
    const int nxt = cur ^ 1;
    if (b + 1 < NB) {
      for (int idx = tid; idx < total_u4; idx += 256) {
        const int c_loc = idx >> 4;
        const int u4_i = idx & 15;
        const uint4 raw = __ldg(mid_qp_u4 + (static_cast<size_t>(r_base + c_loc) * NB + (b + 1)) * 16 + u4_i);
        const int col = c_loc ^ (u4_i & kSwzMask);
        x_sm[nxt][u4_i * 2 + 0][col] = make_uint2(raw.x, raw.y);
        x_sm[nxt][u4_i * 2 + 1][col] = make_uint2(raw.z, raw.w);
      }
    }

    if (valid_tile) {
      const __half2 d_h2 = __float2half2_rn(d_cur * 8.0f);
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        uint32_t a0_u, a1_u;
        bytes4_to_half2x2_0x6000(mw_cur[z], a0_u, a1_u);
        const __half2 ha0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
        const __half2 ha1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
        const int u2_off = q * 8 + z;
        const int swz = (q * 4 + (z >> 1)) & kSwzMask;
#pragma unroll
        for (int t = 0; t < NTILES; ++t) {
          const int c_idx = min(t * 8 + j, nc_m1);
          const uint2 bv = x_sm[cur][u2_off][c_idx ^ swz];
          vtq_mma_m8n8k4(acc[t], a0, a1, bv.x, bv.y);
        }
      }
    }

    if (b + 1 < NB) {
      if (valid_tile) {
        direct_decode_reg<VTYPE>(w2 + static_cast<size_t>(b + 1) * TB, lane, rbook, d_cur, mw_cur);
      }
      __syncthreads();
    }
  }

  if (valid_tile) {
#pragma unroll
    for (int t = 0; t < NTILES; ++t) {
      const int rem_t = nc - t * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[t][i] += __shfl_xor_sync(0xffffffffu, acc[t][i], 4);
        acc[t][i] += __shfl_xor_sync(0xffffffffu, acc[t][i], 8);
        const int c = (lane & 2) + (i & 1) + (i & 4);
        if (q == 0 && c < rem_t) {
          const size_t y_idx = static_cast<size_t>(sh_tids[t * 8 + c]) * dim + row0 + ra + (i & 2);
          const float out_v = acc[t][i] * 0.125f;
          if constexpr (DIRECT_STORE) y_accum[y_idx] = out_v;
          else atomicAdd(&y_accum[y_idx], out_v);
        }
      }
    }
  }
#endif
}

template <int VTYPE, int MAX_NTILES>
__device__ __forceinline__ void run_vtq_prefill_f16_gu_task(
    const __half* __restrict__ x_rot_f16,
    const int32_t* __restrict__ tok_ids, const float* __restrict__ tok_weights,
    HotExpertTask tk, float* __restrict__ scratch_inter,
    int dim, int inter_dim, float limit, size_t sz_w1) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  constexpr int kMaxCells = MAX_NTILES * 8;
  const int NB = dim >> 7;
  if (tk.n_tok <= 0 || NB <= 0) return;

  __shared__ alignas(16) uint2 x_sm[2][32][kMaxCells];
  __shared__ int sh_ids[kMaxCells];
  __shared__ float sh_twts[kMaxCells];

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int pair_id = wid >> 1;
  const int is_up = wid & 1;
  const int lane = tid & 31;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int ra = (lane & 1) + 4 * (lane >> 4);

  const int m_tile = static_cast<int>(blockIdx.x) * 4 + pair_id;
  const int m_tiles = inter_dim >> 3;
  const bool valid_tile = (m_tile < m_tiles);
  const int row0 = m_tile * 8;

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);

  const uint8_t* w_my = valid_tile
                            ? (tk.slab + (is_up ? sz_w1 : 0ULL) + static_cast<size_t>(m_tile) * NB * TB)
                            : nullptr;
  const int32_t* tids = tok_ids + tk.tok_off;
  const float* twts = tok_weights + tk.tok_off;
  const uint4* x_qp_u4 = reinterpret_cast<const uint4*>(x_rot_f16);
  float* out_base = scratch_inter + static_cast<size_t>(tk.inter_off) * inter_dim;

  for (int ec = 0; ec < tk.n_tok;) {
    const int rem = tk.n_tok - ec;
    const int nc = (MAX_NTILES == 4 && rem > kMaxCells && rem <= 2 * kMaxCells)
                       ? ((rem + 1) >> 1)
                       : min(kMaxCells, rem);
    if constexpr (MAX_NTILES == 1) {
      ds_vtq_f16_gu_pass<VTYPE, 1, kMaxCells>(
          w_my, valid_tile, rbook, tids, twts, x_qp_u4, x_sm, sh_ids, sh_twts,
          ec, nc, NB, inter_dim, row0, limit, tid, pair_id, is_up, lane, q, j, ra, out_base);
    } else if constexpr (MAX_NTILES == 2) {
      if (nc <= 8) {
        ds_vtq_f16_gu_pass<VTYPE, 1, kMaxCells>(
            w_my, valid_tile, rbook, tids, twts, x_qp_u4, x_sm, sh_ids, sh_twts,
            ec, nc, NB, inter_dim, row0, limit, tid, pair_id, is_up, lane, q, j, ra, out_base);
      } else {
        ds_vtq_f16_gu_pass<VTYPE, 2, kMaxCells>(
            w_my, valid_tile, rbook, tids, twts, x_qp_u4, x_sm, sh_ids, sh_twts,
            ec, nc, NB, inter_dim, row0, limit, tid, pair_id, is_up, lane, q, j, ra, out_base);
      }
    } else {
      if (nc <= 8) {
        ds_vtq_f16_gu_pass<VTYPE, 1, kMaxCells>(
            w_my, valid_tile, rbook, tids, twts, x_qp_u4, x_sm, sh_ids, sh_twts,
            ec, nc, NB, inter_dim, row0, limit, tid, pair_id, is_up, lane, q, j, ra, out_base);
      } else if (nc <= 16) {
        ds_vtq_f16_gu_pass<VTYPE, 2, kMaxCells>(
            w_my, valid_tile, rbook, tids, twts, x_qp_u4, x_sm, sh_ids, sh_twts,
            ec, nc, NB, inter_dim, row0, limit, tid, pair_id, is_up, lane, q, j, ra, out_base);
      } else if (nc <= 24) {
        ds_vtq_f16_gu_pass<VTYPE, 3, kMaxCells>(
            w_my, valid_tile, rbook, tids, twts, x_qp_u4, x_sm, sh_ids, sh_twts,
            ec, nc, NB, inter_dim, row0, limit, tid, pair_id, is_up, lane, q, j, ra, out_base);
      } else {
        ds_vtq_f16_gu_pass<VTYPE, 4, kMaxCells>(
            w_my, valid_tile, rbook, tids, twts, x_qp_u4, x_sm, sh_ids, sh_twts,
            ec, nc, NB, inter_dim, row0, limit, tid, pair_id, is_up, lane, q, j, ra, out_base);
      }
    }
    ec += nc;
    if (ec < tk.n_tok) __syncthreads();
  }
}

template <int VTYPE, int MAX_NTILES, bool DIRECT_STORE = false>
__device__ __forceinline__ void run_vtq_prefill_f16_down_task(
    const __half* __restrict__ mid_rot_f16,
    const int32_t* __restrict__ tok_ids, HotExpertTask tk,
    float* __restrict__ y_accum, int dim, int inter_dim, size_t off_w2) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  constexpr int kMaxCells = MAX_NTILES * 8;
  const int NB = inter_dim >> 7;
  if (tk.n_tok <= 0 || NB <= 0) return;

  __shared__ alignas(16) uint2 x_sm[2][32][kMaxCells];
  __shared__ int sh_tids[kMaxCells];

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int ra = (lane & 1) + 4 * (lane >> 4);

  const int m_tile = static_cast<int>(blockIdx.x) * 8 + wid;
  const int m_tiles = dim >> 3;
  const bool valid_tile = (m_tile < m_tiles);
  const int row0 = m_tile * 8;

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);

  const uint8_t* w2 = valid_tile
                          ? (tk.slab + off_w2 + static_cast<size_t>(m_tile) * NB * TB)
                          : nullptr;
  const int32_t* tids = tok_ids + tk.tok_off;
  const uint4* mid_qp_u4 = reinterpret_cast<const uint4*>(mid_rot_f16);

  for (int ec = 0; ec < tk.n_tok;) {
    const int rem = tk.n_tok - ec;
    const int nc = (MAX_NTILES == 4 && rem > kMaxCells && rem <= 2 * kMaxCells)
                       ? ((rem + 1) >> 1)
                       : min(kMaxCells, rem);
    if constexpr (MAX_NTILES == 1) {
      ds_vtq_f16_down_pass<VTYPE, 1, kMaxCells, DIRECT_STORE>(
          w2, valid_tile, rbook, tids, mid_qp_u4, x_sm, sh_tids,
          tk.inter_off, ec, nc, NB, dim, row0, tid, lane, q, j, ra, y_accum);
    } else if constexpr (MAX_NTILES == 2) {
      if (nc <= 8) {
        ds_vtq_f16_down_pass<VTYPE, 1, kMaxCells, DIRECT_STORE>(
            w2, valid_tile, rbook, tids, mid_qp_u4, x_sm, sh_tids,
            tk.inter_off, ec, nc, NB, dim, row0, tid, lane, q, j, ra, y_accum);
      } else {
        ds_vtq_f16_down_pass<VTYPE, 2, kMaxCells, DIRECT_STORE>(
            w2, valid_tile, rbook, tids, mid_qp_u4, x_sm, sh_tids,
            tk.inter_off, ec, nc, NB, dim, row0, tid, lane, q, j, ra, y_accum);
      }
    } else {
      if (nc <= 8) {
        ds_vtq_f16_down_pass<VTYPE, 1, kMaxCells, DIRECT_STORE>(
            w2, valid_tile, rbook, tids, mid_qp_u4, x_sm, sh_tids,
            tk.inter_off, ec, nc, NB, dim, row0, tid, lane, q, j, ra, y_accum);
      } else if (nc <= 16) {
        ds_vtq_f16_down_pass<VTYPE, 2, kMaxCells, DIRECT_STORE>(
            w2, valid_tile, rbook, tids, mid_qp_u4, x_sm, sh_tids,
            tk.inter_off, ec, nc, NB, dim, row0, tid, lane, q, j, ra, y_accum);
      } else if (nc <= 24) {
        ds_vtq_f16_down_pass<VTYPE, 3, kMaxCells, DIRECT_STORE>(
            w2, valid_tile, rbook, tids, mid_qp_u4, x_sm, sh_tids,
            tk.inter_off, ec, nc, NB, dim, row0, tid, lane, q, j, ra, y_accum);
      } else {
        ds_vtq_f16_down_pass<VTYPE, 4, kMaxCells, DIRECT_STORE>(
            w2, valid_tile, rbook, tids, mid_qp_u4, x_sm, sh_tids,
            tk.inter_off, ec, nc, NB, dim, row0, tid, lane, q, j, ra, y_accum);
      }
    }
    ec += nc;
    if (ec < tk.n_tok) __syncthreads();
  }
}

template <int VTYPE, int MAX_NTILES>
__global__ void __launch_bounds__(256, (MAX_NTILES == 1) ? 4 : ((MAX_NTILES <= 2) ? 3 : 2))
k_moe_vtq_prefill_f16_batched_gu(const __half* __restrict__ x_rot_f16,
                                 const int32_t* __restrict__ tok_ids, const float* __restrict__ tok_weights,
                                 const HotExpertTask* __restrict__ tasks, float* __restrict__ scratch_inter,
                                 int dim, int inter_dim, float limit, size_t sz_w1) {
  const HotExpertTask tk = tasks[blockIdx.y];
  run_vtq_prefill_f16_gu_task<VTYPE, MAX_NTILES>(x_rot_f16, tok_ids, tok_weights, tk, scratch_inter,
                                                 dim, inter_dim, limit, sz_w1);
}

template <int VTYPE, int MAX_NTILES, bool DIRECT_STORE = false>
__global__ void __launch_bounds__(256, (MAX_NTILES == 1) ? 4 : ((MAX_NTILES <= 2) ? 3 : 2))
k_moe_vtq_prefill_f16_batched_down(const __half* __restrict__ mid_rot_f16,
                                   const int32_t* __restrict__ tok_ids, const HotExpertTask* __restrict__ tasks,
                                   float* __restrict__ y_accum, int dim, int inter_dim, size_t off_w2) {
  const HotExpertTask tk = tasks[blockIdx.y];
  run_vtq_prefill_f16_down_task<VTYPE, MAX_NTILES, DIRECT_STORE>(mid_rot_f16, tok_ids, tk, y_accum, dim, inter_dim, off_w2);
}

template <int VTYPE, int MAX_NTILES>
__global__ void __launch_bounds__(256, (MAX_NTILES == 1) ? 4 : ((MAX_NTILES <= 2) ? 3 : 2))
k_moe_vtq_prefill_f16_single_gu(const __half* __restrict__ x_rot_f16,
                                const int32_t* __restrict__ tok_ids, const float* __restrict__ tok_weights,
                                HotExpertTask tk, float* __restrict__ scratch_inter,
                                int dim, int inter_dim, float limit, size_t sz_w1) {
  run_vtq_prefill_f16_gu_task<VTYPE, MAX_NTILES>(x_rot_f16, tok_ids, tok_weights, tk, scratch_inter,
                                                 dim, inter_dim, limit, sz_w1);
}

template <int VTYPE, int MAX_NTILES, bool DIRECT_STORE = false>
__global__ void __launch_bounds__(256, (MAX_NTILES == 1) ? 4 : ((MAX_NTILES <= 2) ? 3 : 2))
k_moe_vtq_prefill_f16_single_down(const __half* __restrict__ mid_rot_f16,
                                  const int32_t* __restrict__ tok_ids, HotExpertTask tk,
                                  float* __restrict__ y_accum, int dim, int inter_dim, size_t off_w2) {
  run_vtq_prefill_f16_down_task<VTYPE, MAX_NTILES, DIRECT_STORE>(mid_rot_f16, tok_ids, tk, y_accum, dim, inter_dim, off_w2);
}

// ============================================================================================================
// Wave G: Large-nt VTQ -> FP16 -> cublasGemmEx (alpha=0.125f) Tensor Core Accelerator (0 extra weight VRAM!)
// ============================================================================================================
// Decodes a Quadpair VTQ matrix [N, K] (N multiple of 8, K = NB * 128) into FP16 [N, K] scaled by 8.0f
// in the EXACT same (b, q, z, elem) quadpair K-order as `x_rot_f16` / `mid_rot_f16`, so `cublasGemmEx(..., alpha=0.125f)`
// computes the exact R_64-rotated matmul with ZERO re-rotation and ZERO stack spills!
template <int VTYPE>
__global__ void __launch_bounds__(256, 4)
k_dequant_vtq_qp_to_f16(const uint8_t* __restrict__ w_qp, __half* __restrict__ dst_f16,
                        int n_rows, int nb_128) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  constexpr int TB = Traits<VTYPE>::kTileBytes;

  __shared__ uint2 s_tile[8][8][33];  // 16.5 KB/CTA, zero bank conflict padded stride
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int warp_global = static_cast<int>(blockIdx.x) * 8 + wid;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int total_tiles = (n_rows >> 3) * nb_128;
  if (warp_global >= total_tiles) return;

  const int mt = warp_global / nb_128;
  const int b = warp_global - mt * nb_128;
  const int r_in8 = lane_row(lane);
  const int q = lane_quadpair(lane);

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);
  float d_cur = 0.0f;
  uint32_t mw[8];
  direct_decode_reg<VTYPE>(w_qp + static_cast<size_t>(warp_global) * TB, lane, rbook, d_cur, mw);

  const __half2 d_h2 = __float2half2_rn(d_cur * 8.0f);
  uint2* sm = &s_tile[wid][r_in8][q * 8];
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    uint32_t a0_u, a1_u;
    bytes4_to_half2x2_0x6000(mw[z], a0_u, a1_u);
    const __half2 ha0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
    const __half2 ha1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
    sm[z] = make_uint2(*reinterpret_cast<const uint32_t*>(&ha0),
                       *reinterpret_cast<const uint32_t*>(&ha1));
  }
  __syncwarp();

  // 100%-coalesced 16-lane STG.128 (256B contiguous per row -> 16x fewer L2/DRAM write transactions!)
  uint4* dst_u4 = reinterpret_cast<uint4*>(dst_f16);
  const int r_loc = lane >> 4;   // 0..1
  const int c16 = lane & 15;     // 0..15 (16 uint4s = 128 halfs)
#pragma unroll
  for (int r2 = 0; r2 < 8; r2 += 2) {
    const int rr = r2 + r_loc;
    const uint2 lo = s_tile[wid][rr][c16 * 2 + 0];
    const uint2 hi = s_tile[wid][rr][c16 * 2 + 1];
    dst_u4[(static_cast<size_t>(mt * 8 + rr) * static_cast<size_t>(nb_128) + static_cast<size_t>(b)) * 16ULL + c16] =
        make_uint4(lo.x, lo.y, hi.x, hi.y);
  }
}

__global__ void __launch_bounds__(256, 4)
k_gather_f16_rows_vec8(const __half* __restrict__ src_f16, const int32_t* __restrict__ tok_ids,
                       __half* __restrict__ dst_f16, int nc, int dim) {
  const int row = static_cast<int>(blockIdx.y);
  if (row >= nc) return;
  const int id = __ldg(tok_ids + row);
  const int vec_cols = dim >> 3;  // 8 FP16 per uint4
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (c >= vec_cols) return;
  const uint4* s = reinterpret_cast<const uint4*>(src_f16 + static_cast<size_t>(id) * static_cast<size_t>(dim));
  uint4* d = reinterpret_cast<uint4*>(dst_f16 + static_cast<size_t>(row) * static_cast<size_t>(dim));
  d[c] = __ldg(s + c);
}

__global__ void __launch_bounds__(256, 4)
k_swiglu_clamp_weighted_f32_inplace(float* __restrict__ g_io, const float* __restrict__ u_in,
                                    const float* __restrict__ tok_weights,
                                    int nc, int inter_dim, float limit) {
  const int row = static_cast<int>(blockIdx.y);
  if (row >= nc) return;
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (c >= inter_dim) return;
  const float tw = __ldg(tok_weights + row);
  const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(inter_dim) + static_cast<size_t>(c);
  g_io[idx] = apply_clamped_swiglu(g_io[idx], u_in[idx], limit, tw);
}

__global__ void __launch_bounds__(256, 4)
k_scatter_add_f32_rows(const float* __restrict__ src_f32, const int32_t* __restrict__ tok_ids,
                       float* __restrict__ y_accum, int nc, int dim) {
  const int row = static_cast<int>(blockIdx.y);
  if (row >= nc) return;
  const int id = __ldg(tok_ids + row);
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (c >= dim) return;
  const float v = src_f32[static_cast<size_t>(row) * static_cast<size_t>(dim) + static_cast<size_t>(c)];
  atomicAdd(&y_accum[static_cast<size_t>(id) * static_cast<size_t>(dim) + static_cast<size_t>(c)], v);
}

__global__ void __launch_bounds__(256, 4)
k_scatter_store_f32_rows(const float* __restrict__ src_f32, const int32_t* __restrict__ tok_ids,
                         float* __restrict__ y_accum, int nc, int dim) {
  const int row = static_cast<int>(blockIdx.y);
  if (row >= nc) return;
  const int id = __ldg(tok_ids + row);
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (c >= dim) return;
  y_accum[static_cast<size_t>(id) * static_cast<size_t>(dim) + static_cast<size_t>(c)] =
      src_f32[static_cast<size_t>(row) * static_cast<size_t>(dim) + static_cast<size_t>(c)];
}

template <int VTYPE>
static VtqCublasStatus try_vtq_cublas_single(DevVtqScratch& scr,
                                             const int32_t* tok_ids, const float* tok_weights,
                                             int n_tok, const uint8_t* packed_slab,
                                             float* y_accum, float* scratch_inter,
                                             int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                                             const int32_t* down_tok_ids = nullptr) {
  using namespace vx::quant::vtq;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  if (n_tok <= 0 || (dim & 127) != 0 || (inter_dim & 127) != 0) return VtqCublasStatus::Unavailable;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return VtqCublasStatus::Failed;
  Ds41CublasLease lease;
  if (!acquire_ds41_cublas_lease(dev, stream, /*need_scratch=*/true, lease)) return VtqCublasStatus::Unavailable;
  if (!lease.slot || !lease.slot->w_f16) return VtqCublasStatus::Unavailable;

  const int max_n_gu = static_cast<int>(lease.slot->w_f16_elems / static_cast<size_t>(dim)) & ~7;
  const int max_n_dn = static_cast<int>(lease.slot->w_f16_elems / static_cast<size_t>(inter_dim)) & ~7;
  if (max_n_gu < 8 || max_n_dn < 8) return VtqCublasStatus::Unavailable;
  if (!ensure_dev_vtq_cublas_tmp(scr, dim, inter_dim)) return VtqCublasStatus::Unavailable;

  const int nb_gu = dim >> 7;
  const int nb_dn = inter_dim >> 7;
  const size_t sz_w1 = static_cast<size_t>(inter_dim >> 3) * static_cast<size_t>(nb_gu) * TB;
  const uint8_t* w1 = packed_slab;
  const uint8_t* w3 = packed_slab + sz_w1;
  const uint8_t* w2 = packed_slab + 2 * sz_w1;

  const float alpha = 0.125f;
  const float beta = 0.0f;
  const int tok_cap = scr.cublas_tok_cap;

#if defined(CX_ARCH_PACK_ADA)
  const auto ada_tel = vx::arch::ada::query_ada_telemetry(dev, stream);
  const auto& ada_env = vx::arch::ada::cached_ada_env_config();
  const size_t w_f16_bytes = lease.slot->w_f16_elems * sizeof(__half);
  vx::arch::ada::AdaL2PersistGuard l2_wf16(
      stream, ada_tel, ada_env, vx::arch::ada::AdaWorkloadKind::Prefill,
      (ada_tel.cc() >= 89) ? static_cast<void*>(lease.slot->w_f16) : nullptr, w_f16_bytes);
#endif

  for (int c0 = 0; c0 < n_tok; c0 += tok_cap) {
    const int nc = std::min(tok_cap, n_tok - c0);
    const dim3 grd_gath(static_cast<unsigned>(((dim >> 3) + 255) / 256), static_cast<unsigned>(nc));
    k_gather_f16_rows_vec8<<<grd_gath, 256, 0, stream>>>(
        scr.x_rot_f16, tok_ids + c0, scr.cublas_x_gather, nc, dim);

    float* g_dst = scratch_inter + static_cast<size_t>(c0) * static_cast<size_t>(inter_dim);
    // Gate (W1): [nc, inter_dim] = 0.125 * X[nc, dim] @ (8 * W1[inter_dim, dim])^T
    for (int n0 = 0; n0 < inter_dim; n0 += max_n_gu) {
      const int n_ch = std::min(max_n_gu, inter_dim - n0);
      const int n_tiles = (n_ch >> 3) * nb_gu;
      const unsigned grd_dq = static_cast<unsigned>((n_tiles + 7) / 8);
      k_dequant_vtq_qp_to_f16<VTYPE><<<grd_dq, 256, 0, stream>>>(
          w1 + static_cast<size_t>(n0 >> 3) * static_cast<size_t>(nb_gu) * TB,
          lease.slot->w_f16, n_ch, nb_gu);
      const int rc = g_ds41_cublas_api.gemm_ex_fn(
          lease.slot->handle, Ds41CublasApi::kOpT, Ds41CublasApi::kOpN,
          n_ch, nc, dim, &alpha,
          lease.slot->w_f16, Ds41CublasApi::kR16F, dim,
          scr.cublas_x_gather, Ds41CublasApi::kR16F, dim,
          &beta,
          g_dst + n0, Ds41CublasApi::kR32F, inter_dim,
          Ds41CublasApi::kCompute32F, Ds41CublasApi::kGemmDefaultTC);
      if (rc != 0) return VtqCublasStatus::Failed;
    }

    // Up (W3): [nc, inter_dim] into cublas_tmp_f32
    for (int n0 = 0; n0 < inter_dim; n0 += max_n_gu) {
      const int n_ch = std::min(max_n_gu, inter_dim - n0);
      const int n_tiles = (n_ch >> 3) * nb_gu;
      const unsigned grd_dq = static_cast<unsigned>((n_tiles + 7) / 8);
      k_dequant_vtq_qp_to_f16<VTYPE><<<grd_dq, 256, 0, stream>>>(
          w3 + static_cast<size_t>(n0 >> 3) * static_cast<size_t>(nb_gu) * TB,
          lease.slot->w_f16, n_ch, nb_gu);
      const int rc = g_ds41_cublas_api.gemm_ex_fn(
          lease.slot->handle, Ds41CublasApi::kOpT, Ds41CublasApi::kOpN,
          n_ch, nc, dim, &alpha,
          lease.slot->w_f16, Ds41CublasApi::kR16F, dim,
          scr.cublas_x_gather, Ds41CublasApi::kR16F, dim,
          &beta,
          scr.cublas_tmp_f32 + n0, Ds41CublasApi::kR32F, inter_dim,
          Ds41CublasApi::kCompute32F, Ds41CublasApi::kGemmDefaultTC);
      if (rc != 0) return VtqCublasStatus::Failed;
    }

    const dim3 grd_swi(static_cast<unsigned>((inter_dim + 255) / 256), static_cast<unsigned>(nc));
    k_swiglu_clamp_weighted_f32_inplace<<<grd_swi, 256, 0, stream>>>(
        g_dst, scr.cublas_tmp_f32, tok_weights + c0, nc, inter_dim, swiglu_limit);

    const int qm_grd = (nc * nb_dn + 3) / 4;
    k_rot_f32_to_f16_qp<<<qm_grd, 128, 0, stream>>>(g_dst, nc, nb_dn, scr.mid_rot_f16);

    // Down (W2): [nc, dim] = 0.125 * mid_rot_f16[nc, inter_dim] @ (8 * W2[dim, inter_dim])^T
    for (int n0 = 0; n0 < dim; n0 += max_n_dn) {
      const int n_ch = std::min(max_n_dn, dim - n0);
      const int n_tiles = (n_ch >> 3) * nb_dn;
      const unsigned grd_dq = static_cast<unsigned>((n_tiles + 7) / 8);
      k_dequant_vtq_qp_to_f16<VTYPE><<<grd_dq, 256, 0, stream>>>(
          w2 + static_cast<size_t>(n0 >> 3) * static_cast<size_t>(nb_dn) * TB,
          lease.slot->w_f16, n_ch, nb_dn);
      const int rc = g_ds41_cublas_api.gemm_ex_fn(
          lease.slot->handle, Ds41CublasApi::kOpT, Ds41CublasApi::kOpN,
          n_ch, nc, inter_dim, &alpha,
          lease.slot->w_f16, Ds41CublasApi::kR16F, inter_dim,
          scr.mid_rot_f16, Ds41CublasApi::kR16F, inter_dim,
          &beta,
          scr.cublas_tmp_f32 + n0, Ds41CublasApi::kR32F, dim,
          Ds41CublasApi::kCompute32F, Ds41CublasApi::kGemmDefaultTC);
      if (rc != 0) return VtqCublasStatus::Failed;
    }

    const dim3 grd_scat(static_cast<unsigned>((dim + 255) / 256), static_cast<unsigned>(nc));
    if (down_tok_ids != nullptr) {
      k_scatter_store_f32_rows<<<grd_scat, 256, 0, stream>>>(
          scr.cublas_tmp_f32, down_tok_ids + c0, y_accum, nc, dim);
    } else {
      k_scatter_add_f32_rows<<<grd_scat, 256, 0, stream>>>(
          scr.cublas_tmp_f32, tok_ids + c0, y_accum, nc, dim);
    }
  }
  return VtqCublasStatus::Success;
}

// ============================================================================================================
// 5. GPU-Side Bit-Exact Canonical 1D -> Pre-Swizzled [M=8 x K=128] Quadpair Super-Tile Swizzler (~25 us/expert)
// ============================================================================================================
__device__ __forceinline__ void copy_u16_n(uint8_t* dst, const uint8_t* src, int n_u16) {
  auto* d16 = reinterpret_cast<uint16_t*>(dst);
  const auto* s16 = reinterpret_cast<const uint16_t*>(src);
#pragma unroll
  for (int i = 0; i < n_u16; ++i) d16[i] = s16[i];
}

template <int VTYPE>
__global__ void __launch_bounds__(256, 4)
k_vtq_canon_to_qp_expert_sm70(const uint8_t* __restrict__ src_all, uint8_t* __restrict__ dst_all,
                              int inter_dim, int dim, int nb_gu, int nb_dn, size_t sz_w1) {
  using namespace vx::quant::vtq;
  constexpr int BB = Traits<VTYPE>::kBlockBytes;
  constexpr int TB = Traits<VTYPE>::kTileBytes;

  const int warp_global = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int tiles_gu = (inter_dim >> 3) * nb_gu;
  const int tiles_dn = (dim >> 3) * nb_dn;
  const int total_tiles = 2 * tiles_gu + tiles_dn;
  if (warp_global >= total_tiles) return;

  const uint8_t* src_mat = nullptr;
  uint8_t* dst_mat = nullptr;
  int nb = 0;
  int ti = warp_global;
  if (ti < tiles_gu) {
    src_mat = src_all;
    dst_mat = dst_all;
    nb = nb_gu;
  } else if (ti < 2 * tiles_gu) {
    ti -= tiles_gu;
    src_mat = src_all + sz_w1;
    dst_mat = dst_all + sz_w1;
    nb = nb_gu;
  } else {
    ti -= 2 * tiles_gu;
    src_mat = src_all + 2 * sz_w1;
    dst_mat = dst_all + 2 * sz_w1;
    nb = nb_dn;
  }

  const int mt = ti / nb;
  const int b = ti - mt * nb;
  const int64_t src_row_stride = static_cast<int64_t>(nb) * BB;
  uint8_t* td = dst_mat + static_cast<int64_t>(ti) * TB;

  const int j = lane_row(lane);
  const int q = lane_quadpair(lane);
  const uint8_t* sb = src_mat + static_cast<int64_t>(mt * 8 + j) * src_row_stride + static_cast<int64_t>(b) * BB;
  if (q == 0) {
    *reinterpret_cast<uint16_t*>(td + 2 * j) = *reinterpret_cast<const uint16_t*>(sb);
  }
  const uint8_t* pay_s = sb + 2;
  uint8_t* pay_d = td + 16;
  if constexpr (VTYPE == kVTQ_T2) {
    copy_u16_n(pay_d + lane * 8, pay_s + q * 8, 4);
  } else if constexpr (VTYPE == kVTQ_T2P5) {
    copy_u16_n(pay_d + lane * 8, pay_s + q * 8, 4);
    copy_u16_n(pay_d + 256 + lane * 2, pay_s + 32 + q * 2, 1);
  } else if constexpr (VTYPE == kVTQ_T3) {
    copy_u16_n(pay_d + lane * 8, pay_s + q * 8, 4);
    copy_u16_n(pay_d + 256 + lane * 4, pay_s + 32 + q * 4, 2);
  } else if constexpr (VTYPE == kVTQ_T3P5) {
    copy_u16_n(pay_d + lane * 8, pay_s + q * 8, 4);
    copy_u16_n(pay_d + 256 + lane * 4, pay_s + 32 + q * 4, 2);
    copy_u16_n(pay_d + 384 + lane * 2, pay_s + 48 + q * 2, 1);
  } else if constexpr (VTYPE == kVTQ_T4) {
    copy_u16_n(pay_d + lane * 16, pay_s + q * 16, 8);
  } else {
    copy_u16_n(pay_d + lane * 16, pay_s + q * 16, 8);
    copy_u16_n(pay_d + 512 + lane * 4, pay_s + 64 + q * 4, 2);
  }
}

template <int VTYPE>
void dispatch_vtq_batched(const DevVtqScratch& scr, bool use_f16_prefill,
                          const int32_t* tok_ids, const float* tok_weights,
                          const HotExpertTask* tasks_dev, int n_tasks, int max_n_tok, int n_inter,
                          float* y_accum, float* scratch_inter,
                          int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                          int layer_M = 0, const int32_t* down_tok_ids = nullptr) {
  const int nb_gu = dim >> 7;
  const int nb_dn = inter_dim >> 7;
  if (nb_gu <= 0 || nb_dn <= 0) return;
  const int32_t* const dn_ids = (down_tok_ids != nullptr) ? down_tok_ids : tok_ids;
  const size_t sz_w1 = static_cast<size_t>(inter_dim >> 3) * nb_gu * vx::quant::vtq::Traits<VTYPE>::kTileBytes;
  const size_t off_w2 = 2 * sz_w1;
  const int qm_grd = (n_inter * nb_dn + 3) / 4;

  const bool direct_store = (down_tok_ids != nullptr);
  if (use_f16_prefill) {
    const dim3 grd_gu(static_cast<unsigned>((inter_dim + 31) / 32), static_cast<unsigned>(n_tasks));
    const dim3 grd_dn(static_cast<unsigned>((dim + 63) / 64), static_cast<unsigned>(n_tasks));
    auto launch_f16_dn = [&]<int NT>() {
      if (direct_store) {
        k_moe_vtq_prefill_f16_batched_down<VTYPE, NT, true><<<grd_dn, 256, 0, stream>>>(
            scr.mid_rot_f16, dn_ids, tasks_dev, y_accum, dim, inter_dim, off_w2);
      } else {
        k_moe_vtq_prefill_f16_batched_down<VTYPE, NT, false><<<grd_dn, 256, 0, stream>>>(
            scr.mid_rot_f16, dn_ids, tasks_dev, y_accum, dim, inter_dim, off_w2);
      }
    };
    if (max_n_tok <= 8) {
      k_moe_vtq_prefill_f16_batched_gu<VTYPE, 1><<<grd_gu, 256, 0, stream>>>(
          scr.x_rot_f16, tok_ids, tok_weights, tasks_dev, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
      k_rot_f32_to_f16_qp<<<qm_grd, 128, 0, stream>>>(scratch_inter, n_inter, nb_dn, scr.mid_rot_f16);
      launch_f16_dn.template operator()<1>();
    } else if (max_n_tok <= 16) {
      k_moe_vtq_prefill_f16_batched_gu<VTYPE, 2><<<grd_gu, 256, 0, stream>>>(
          scr.x_rot_f16, tok_ids, tok_weights, tasks_dev, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
      k_rot_f32_to_f16_qp<<<qm_grd, 128, 0, stream>>>(scratch_inter, n_inter, nb_dn, scr.mid_rot_f16);
      launch_f16_dn.template operator()<2>();
    } else {
      k_moe_vtq_prefill_f16_batched_gu<VTYPE, 4><<<grd_gu, 256, 0, stream>>>(
          scr.x_rot_f16, tok_ids, tok_weights, tasks_dev, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
      k_rot_f32_to_f16_qp<<<qm_grd, 128, 0, stream>>>(scratch_inter, n_inter, nb_dn, scr.mid_rot_f16);
      launch_f16_dn.template operator()<4>();
    }
    return;
  }

  const dim3 grd_gu(static_cast<unsigned>(((inter_dim >> 3) + 3) >> 2), static_cast<unsigned>(n_tasks));
  const bool use_split_k = !direct_store && ds41_vtq_w2_use_split_k(n_tasks, max_n_tok, nb_dn, layer_M);
  auto launch_dec_dn = [&]<int NC>() {
    if (direct_store) {
      const dim3 grd_dn(static_cast<unsigned>(((dim >> 3) + 3) >> 2), static_cast<unsigned>(n_tasks));
      k_moe_experts_batched_vtq_down<VTYPE, NC, false, true><<<grd_dn, 128, 0, stream>>>(
          scr.mid_vtq, dn_ids, tasks_dev, y_accum, dim, inter_dim, off_w2);
      return;
    }
    if constexpr (NC == 1) {
      if (ds41_vtq_is_ampere_plus() && nb_dn >= 8 && n_tasks <= 48) {
        const dim3 grd_dn_c4(static_cast<unsigned>(dim >> 3), static_cast<unsigned>(n_tasks));
        k_moe_experts_batched_vtq_down_m1_coop4<VTYPE><<<grd_dn_c4, 128, 0, stream>>>(
            scr.mid_vtq, dn_ids, tasks_dev, y_accum, dim, inter_dim, off_w2);
        return;
      }
    }
    if constexpr (NC <= 2) {
      if (use_split_k) {
        const dim3 grd_dn(static_cast<unsigned>(((dim >> 3) + 3) >> 2), static_cast<unsigned>(n_tasks), 4u);
        k_moe_experts_batched_vtq_down<VTYPE, NC, true, false><<<grd_dn, 128, 0, stream>>>(
            scr.mid_vtq, dn_ids, tasks_dev, y_accum, dim, inter_dim, off_w2);
        return;
      }
    }
    const dim3 grd_dn(static_cast<unsigned>(((dim >> 3) + 3) >> 2), static_cast<unsigned>(n_tasks));
    k_moe_experts_batched_vtq_down<VTYPE, NC, false, false><<<grd_dn, 128, 0, stream>>>(
        scr.mid_vtq, dn_ids, tasks_dev, y_accum, dim, inter_dim, off_w2);
  };
  if (max_n_tok <= 1) {
    if (ds41_vtq_is_ampere_plus() && nb_gu >= 16 && n_tasks <= 24) {
      const dim3 grd_gu_c4(static_cast<unsigned>(inter_dim >> 3), static_cast<unsigned>(n_tasks));
      k_moe_experts_batched_vtq_gu_m1_coop4<VTYPE><<<grd_gu_c4, 128, 0, stream>>>(
          scr.x_vtq, tok_ids, tok_weights, tasks_dev, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
    } else {
      k_moe_experts_batched_vtq_gu<VTYPE, 1><<<grd_gu, 128, 0, stream>>>(
          scr.x_vtq, tok_ids, tok_weights, tasks_dev, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
    }
    k_quantize_rows_to_vtq_act128<float><<<qm_grd, 128, 0, stream>>>(
        scratch_inter, n_inter, nb_dn, scr.mid_vtq);
    launch_dec_dn.template operator()<1>();
  } else if (max_n_tok == 2) {
    k_moe_experts_batched_vtq_gu<VTYPE, 2><<<grd_gu, 128, 0, stream>>>(
        scr.x_vtq, tok_ids, tok_weights, tasks_dev, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
    k_quantize_rows_to_vtq_act128<float><<<qm_grd, 128, 0, stream>>>(
        scratch_inter, n_inter, nb_dn, scr.mid_vtq);
    launch_dec_dn.template operator()<2>();
  } else if (max_n_tok <= 8) {
    k_moe_experts_batched_vtq_gu<VTYPE, 8><<<grd_gu, 128, 0, stream>>>(
        scr.x_vtq, tok_ids, tok_weights, tasks_dev, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
    k_quantize_rows_to_vtq_act128<float><<<qm_grd, 128, 0, stream>>>(
        scratch_inter, n_inter, nb_dn, scr.mid_vtq);
    launch_dec_dn.template operator()<8>();
  } else {
    k_moe_experts_batched_vtq_gu<VTYPE, 16><<<grd_gu, 128, 0, stream>>>(
        scr.x_vtq, tok_ids, tok_weights, tasks_dev, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
    k_quantize_rows_to_vtq_act128<float><<<qm_grd, 128, 0, stream>>>(
        scratch_inter, n_inter, nb_dn, scr.mid_vtq);
    launch_dec_dn.template operator()<16>();
  }
}

template <int VTYPE>
bool dispatch_vtq_single(DevVtqScratch& scr, bool use_f16_prefill,
                         const int32_t* tok_ids, const float* tok_weights,
                         int n_tok, const uint8_t* packed_slab,
                         float* y_accum, float* scratch_inter,
                         int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                         int layer_M = 0, int vtq_cublas_min_override = -1,
                         const int32_t* down_tok_ids = nullptr) {
  const int nb_gu = dim >> 7;
  const int nb_dn = inter_dim >> 7;
  if (nb_gu <= 0 || nb_dn <= 0) return true;
  const bool direct_store = (down_tok_ids != nullptr);
  const int32_t* const dn_ids = direct_store ? down_tok_ids : tok_ids;
  const size_t sz_w1 = static_cast<size_t>(inter_dim >> 3) * nb_gu * vx::quant::vtq::Traits<VTYPE>::kTileBytes;
  const size_t off_w2 = 2 * sz_w1;
  const HotExpertTask tk{packed_slab, 0, n_tok, 0};
  const int qm_grd = (n_tok * nb_dn + 3) / 4;

  if (use_f16_prefill) {
    const int min_cublas_nt = (vtq_cublas_min_override >= 0) ? vtq_cublas_min_override : vtq_cublas_min_nt();
    if (min_cublas_nt > 0 && n_tok >= min_cublas_nt) {
      const VtqCublasStatus cst = try_vtq_cublas_single<VTYPE>(
          scr, tok_ids, tok_weights, n_tok, packed_slab,
          y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, down_tok_ids);
      bool fallback_hmma = false;
      if (!ds41_vtq_cublas_should_continue(cst, &fallback_hmma)) {
        return false;
      }
      if (!fallback_hmma) return true;
    }
    const unsigned grd_gu = static_cast<unsigned>((inter_dim + 31) / 32);
    const unsigned grd_dn = static_cast<unsigned>((dim + 63) / 64);
    auto launch_s_f16_dn = [&]<int NT>() {
      if (direct_store) {
        k_moe_vtq_prefill_f16_single_down<VTYPE, NT, true><<<grd_dn, 256, 0, stream>>>(
            scr.mid_rot_f16, dn_ids, tk, y_accum, dim, inter_dim, off_w2);
      } else {
        k_moe_vtq_prefill_f16_single_down<VTYPE, NT, false><<<grd_dn, 256, 0, stream>>>(
            scr.mid_rot_f16, dn_ids, tk, y_accum, dim, inter_dim, off_w2);
      }
    };
    if (n_tok <= 8) {
      k_moe_vtq_prefill_f16_single_gu<VTYPE, 1><<<grd_gu, 256, 0, stream>>>(
          scr.x_rot_f16, tok_ids, tok_weights, tk, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
      k_rot_f32_to_f16_qp<<<qm_grd, 128, 0, stream>>>(scratch_inter, n_tok, nb_dn, scr.mid_rot_f16);
      launch_s_f16_dn.template operator()<1>();
    } else if (n_tok <= 16) {
      k_moe_vtq_prefill_f16_single_gu<VTYPE, 2><<<grd_gu, 256, 0, stream>>>(
          scr.x_rot_f16, tok_ids, tok_weights, tk, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
      k_rot_f32_to_f16_qp<<<qm_grd, 128, 0, stream>>>(scratch_inter, n_tok, nb_dn, scr.mid_rot_f16);
      launch_s_f16_dn.template operator()<2>();
    } else {
      k_moe_vtq_prefill_f16_single_gu<VTYPE, 4><<<grd_gu, 256, 0, stream>>>(
          scr.x_rot_f16, tok_ids, tok_weights, tk, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
      k_rot_f32_to_f16_qp<<<qm_grd, 128, 0, stream>>>(scratch_inter, n_tok, nb_dn, scr.mid_rot_f16);
      launch_s_f16_dn.template operator()<4>();
    }
    return true;
  }

  const unsigned grd_gu = static_cast<unsigned>(((inter_dim >> 3) + 3) >> 2);
  const bool use_split_k = !direct_store && ds41_vtq_w2_use_split_k(/*n_tasks=*/1, n_tok, nb_dn, layer_M);
  auto launch_s_dec_dn = [&]<int NC>() {
    if (direct_store) {
      const unsigned grd_dn = static_cast<unsigned>(((dim >> 3) + 3) >> 2);
      k_moe_expert_single_vtq_down<VTYPE, NC, false, true><<<grd_dn, 128, 0, stream>>>(
          scr.mid_vtq, dn_ids, tk, y_accum, dim, inter_dim, off_w2);
      return;
    }
    if constexpr (NC <= 2) {
      if (use_split_k) {
        const dim3 grd_dn(static_cast<unsigned>(((dim >> 3) + 3) >> 2), 1u, 4u);
        k_moe_expert_single_vtq_down<VTYPE, NC, true, false><<<grd_dn, 128, 0, stream>>>(
            scr.mid_vtq, dn_ids, tk, y_accum, dim, inter_dim, off_w2);
        return;
      }
    }
    const unsigned grd_dn = static_cast<unsigned>(((dim >> 3) + 3) >> 2);
    k_moe_expert_single_vtq_down<VTYPE, NC, false, false><<<grd_dn, 128, 0, stream>>>(
        scr.mid_vtq, dn_ids, tk, y_accum, dim, inter_dim, off_w2);
  };
  if (n_tok == 1) {
    k_moe_expert_single_vtq_gu<VTYPE, 1><<<grd_gu, 128, 0, stream>>>(
        scr.x_vtq, tok_ids, tok_weights, tk, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
    k_quantize_rows_to_vtq_act128<float><<<qm_grd, 128, 0, stream>>>(
        scratch_inter, n_tok, nb_dn, scr.mid_vtq);
    launch_s_dec_dn.template operator()<1>();
  } else if (n_tok == 2) {
    k_moe_expert_single_vtq_gu<VTYPE, 2><<<grd_gu, 128, 0, stream>>>(
        scr.x_vtq, tok_ids, tok_weights, tk, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
    k_quantize_rows_to_vtq_act128<float><<<qm_grd, 128, 0, stream>>>(
        scratch_inter, n_tok, nb_dn, scr.mid_vtq);
    launch_s_dec_dn.template operator()<2>();
  } else if (n_tok <= 8) {
    k_moe_expert_single_vtq_gu<VTYPE, 8><<<grd_gu, 128, 0, stream>>>(
        scr.x_vtq, tok_ids, tok_weights, tk, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
    k_quantize_rows_to_vtq_act128<float><<<qm_grd, 128, 0, stream>>>(
        scratch_inter, n_tok, nb_dn, scr.mid_vtq);
    launch_s_dec_dn.template operator()<8>();
  } else {
    k_moe_expert_single_vtq_gu<VTYPE, 16><<<grd_gu, 128, 0, stream>>>(
        scr.x_vtq, tok_ids, tok_weights, tk, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
    k_quantize_rows_to_vtq_act128<float><<<qm_grd, 128, 0, stream>>>(
        scratch_inter, n_tok, nb_dn, scr.mid_vtq);
    launch_s_dec_dn.template operator()<16>();
  }
  return true;
}

template <int VTYPE0, int VTYPE1>
void dispatch_vtq_unified_pair(const DevVtqScratch& scr,
                               const int32_t* tok_ids, const float* tok_weights,
                               const HotExpertTask* tasks_dev, const uint8_t* task_tiers_dev,
                               const int32_t* moe_counts_dev,
                               int B, int K,
                               float* y_accum, float* scratch_inter,
                               int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                               float* det_y_slots_dev,
                               const int32_t* tok_slots_dev,
                               const uint8_t* slot_mask_dev) {
  const int total = B * K;
  const int nb_gu = dim >> 7;
  const int nb_dn = inter_dim >> 7;
  const int tiles_gu = ((inter_dim >> 3) + 3) >> 2;
  const int tiles_dn = ((dim >> 3) + 3) >> 2;
  const size_t sz_w1_0 = static_cast<size_t>(inter_dim >> 3) * nb_gu * vx::quant::vtq::Traits<VTYPE0>::kTileBytes;
  const size_t sz_w1_1 = static_cast<size_t>(inter_dim >> 3) * nb_gu * vx::quant::vtq::Traits<VTYPE1>::kTileBytes;
  const size_t off_w2_0 = 2 * sz_w1_0;
  const size_t off_w2_1 = 2 * sz_w1_1;

  static std::atomic<int> cached_sm_cnt[16] = {};
  int dev_p = 0;
  int sm_cnt = 80;
  if (cudaGetDevice(&dev_p) == cudaSuccess && dev_p >= 0 && dev_p < 16) {
    int v = cached_sm_cnt[dev_p].load(std::memory_order_relaxed);
    if (v <= 0) {
      int attr = 80;
      if (cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, dev_p) == cudaSuccess && attr > 0) {
        v = attr;
      } else {
        v = 80;
      }
      cached_sm_cnt[dev_p].store(v, std::memory_order_relaxed);
    }
    sm_cnt = v;
  }
  const int cap_small = std::max(480, sm_cnt * 6);
  const int cap_large = std::max(320, sm_cnt * 4);
  const bool use_direct = (det_y_slots_dev != nullptr && tok_slots_dev != nullptr && slot_mask_dev != nullptr);
  if (B == 1 && !use_direct) {
    const unsigned g_m1_gu = static_cast<unsigned>(
        ds41_vtq_is_ampere_plus() ? std::min(std::max(864, sm_cnt * 8), total * (inter_dim >> 3))
                                  : std::min(cap_small, total * tiles_gu));
    k_moe_vtq_persist_m1_gu<VTYPE0, VTYPE1><<<g_m1_gu, 128, 0, stream>>>(
        scr.x_vtq, tok_ids, tok_weights, tasks_dev, task_tiers_dev, moe_counts_dev,
        scratch_inter, dim, inter_dim, swiglu_limit, sz_w1_0, sz_w1_1);
    const unsigned qm_grd_m1 = static_cast<unsigned>((total * nb_dn + 3) / 4);
    k_quantize_rows_to_vtq_act128_dev<float><<<qm_grd_m1, 128, 0, stream>>>(
        scratch_inter, moe_counts_dev + 2, nb_dn, scr.mid_vtq);
    if (nb_dn >= 4) {
      const dim3 g_m1_dn(static_cast<unsigned>(std::min(std::max(324, sm_cnt * 3), total * tiles_dn)), 1u, 4u);
      k_moe_vtq_persist_m1_down_sk4<VTYPE0, VTYPE1><<<g_m1_dn, 128, 0, stream>>>(
          scr.mid_vtq, tok_ids, tasks_dev, task_tiers_dev, moe_counts_dev,
          y_accum, dim, inter_dim, off_w2_0, off_w2_1);
    } else {
      const unsigned g_s_dn_m1 = static_cast<unsigned>(std::min(cap_small, total * tiles_dn));
      k_moe_vtq_persist_small_down<VTYPE0, VTYPE1, false><<<g_s_dn_m1, 128, 0, stream>>>(
          scr.mid_vtq, tok_ids, tasks_dev, task_tiers_dev, moe_counts_dev,
          y_accum, dim, inter_dim, off_w2_0, off_w2_1);
    }
    return;
  }

  const unsigned g_s_gu = static_cast<unsigned>(std::min(cap_small, total * tiles_gu));
  k_moe_vtq_persist_small_gu<VTYPE0, VTYPE1><<<g_s_gu, 128, 0, stream>>>(
      scr.x_vtq, tok_ids, tok_weights, tasks_dev, task_tiers_dev, moe_counts_dev,
      scratch_inter, dim, inter_dim, swiglu_limit, sz_w1_0, sz_w1_1);
  if (B >= 3) {
    const unsigned g_l_gu = static_cast<unsigned>(std::min(cap_large, std::max(1, total / 3) * tiles_gu));
    k_moe_vtq_persist_large_gu<VTYPE0, VTYPE1><<<g_l_gu, 128, 0, stream>>>(
        scr.x_vtq, tok_ids, tok_weights, tasks_dev, task_tiers_dev, moe_counts_dev,
        scratch_inter, dim, inter_dim, swiglu_limit, sz_w1_0, sz_w1_1);
  }

  const unsigned qm_grd = static_cast<unsigned>((total * nb_dn + 3) / 4);
  k_quantize_rows_to_vtq_act128_dev<float><<<qm_grd, 128, 0, stream>>>(
      scratch_inter, moe_counts_dev + 2, nb_dn, scr.mid_vtq);

  const unsigned g_s_dn = static_cast<unsigned>(std::min(cap_small, total * tiles_dn));
  if (use_direct) {
    k_moe_vtq_persist_small_down<VTYPE0, VTYPE1, true><<<g_s_dn, 128, 0, stream>>>(
        scr.mid_vtq, tok_slots_dev, tasks_dev, task_tiers_dev, moe_counts_dev,
        det_y_slots_dev, dim, inter_dim, off_w2_0, off_w2_1);
    if (B >= 3) {
      const unsigned g_l_dn = static_cast<unsigned>(std::min(cap_large, std::max(1, total / 3) * tiles_dn));
      k_moe_vtq_persist_large_down<VTYPE0, VTYPE1, true><<<g_l_dn, 128, 0, stream>>>(
          scr.mid_vtq, tok_slots_dev, tasks_dev, task_tiers_dev, moe_counts_dev,
          det_y_slots_dev, dim, inter_dim, off_w2_0, off_w2_1);
    }
    launch_reduce_moe_slots_masked_f32(det_y_slots_dev, slot_mask_dev, y_accum, B, K, dim, stream);
  } else {
    k_moe_vtq_persist_small_down<VTYPE0, VTYPE1, false><<<g_s_dn, 128, 0, stream>>>(
        scr.mid_vtq, tok_ids, tasks_dev, task_tiers_dev, moe_counts_dev,
        y_accum, dim, inter_dim, off_w2_0, off_w2_1);
    if (B >= 3) {
      const unsigned g_l_dn = static_cast<unsigned>(std::min(cap_large, std::max(1, total / 3) * tiles_dn));
      k_moe_vtq_persist_large_down<VTYPE0, VTYPE1, false><<<g_l_dn, 128, 0, stream>>>(
          scr.mid_vtq, tok_ids, tasks_dev, task_tiers_dev, moe_counts_dev,
          y_accum, dim, inter_dim, off_w2_0, off_w2_1);
    }
  }
}

}  // namespace

// ============================================================================================================
// Public Launchers
// ============================================================================================================

void launch_linear_q8p_sm70(const __half* A, const int8_t* W_i8, const __half* S_f16,
                            __half* C, int M, int N, int K, cudaStream_t stream,
                            bool allow_cublas, bool* cublas_failed_out) {
  dispatch_linear_q8p_sm70<false>(A, W_i8, S_f16, C, M, N, K, stream, allow_cublas, cublas_failed_out);
}

void launch_linear_q8p_to_f32_sm70(const __half* A, const int8_t* W_i8, const __half* S_f16,
                                   float* C, int M, int N, int K, cudaStream_t stream,
                                   bool allow_cublas, bool* cublas_failed_out) {
  dispatch_linear_q8p_sm70<true>(A, W_i8, S_f16, C, M, N, K, stream, allow_cublas, cublas_failed_out);
}

void launch_blockdiag_woa_q8p_sm70(const __half* o, const int8_t* wo_a_i8, const __half* wo_a_s, __half* out,
                                   int M, int n_groups, int o_lora_rank, int grp_in, cudaStream_t stream,
                                   bool allow_cublas, bool* cublas_failed_out) {
  if (M <= 0 || n_groups <= 0 || o_lora_rank <= 0 || grp_in <= 0 || !o || !wo_a_i8 || !wo_a_s || !out) return;
  if (allow_cublas && ds41_cublas_available() && M >= 64) {
    if (try_cublas_blockdiag_woa_q8p(o, wo_a_i8, wo_a_s, out, M, n_groups, o_lora_rank, grp_in, stream)) return;
    if (cublas_failed_out != nullptr) {
      *cublas_failed_out = true;
      return;
    }
  }
  const int N_tot = n_groups * o_lora_rank;
  if (M == 1 && (grp_in & 31) == 0) {
    if (ds41_vtq_is_ampere_plus() && grp_in >= 1024 && N_tot <= 8192) {
      const int grd = (N_tot + 1) / 2;
      k_blockdiag_woa_q8p_m1_coop2<<<grd, 128, 0, stream>>>(o, wo_a_i8, wo_a_s, out, n_groups, o_lora_rank, grp_in);
    } else if (N_tot <= 2048) {
      const int grd = (N_tot + 3) / 4;
      k_blockdiag_woa_q8p_m1_sm70<4><<<grd, 128, 0, stream>>>(o, wo_a_i8, wo_a_s, out, n_groups, o_lora_rank, grp_in);
    } else {
      const int grd = (N_tot + 7) / 8;
      k_blockdiag_woa_q8p_m1_sm70<8><<<grd, 256, 0, stream>>>(o, wo_a_i8, wo_a_s, out, n_groups, o_lora_rank, grp_in);
    }
    return;
  }
  if ((o_lora_rank & 7) == 0 && (grp_in & 31) == 0) {
    if (M >= 2 && M <= 16 && N_tot <= 2048 && grp_in >= 1024) {
      const int grd = (N_tot + 7) / 8;
      for (int mb = 0; mb < M; mb += 8) {
        k_blockdiag_woa_q8p_tc_splitk_sm70<4><<<grd, 128, 0, stream>>>(
            o, wo_a_i8, wo_a_s, out, M, mb, n_groups, o_lora_rank, grp_in);
      }
      return;
    }
    auto launch_w = [&]<int kWarps>() {
      const int grd = (N_tot + kWarps * 8 - 1) / (kWarps * 8);
      if (M <= 8) {
        k_blockdiag_woa_q8p_tc_sm70<kWarps, 1><<<grd, kWarps * 32, 0, stream>>>(
            o, wo_a_i8, wo_a_s, out, M, 0, n_groups, o_lora_rank, grp_in);
      } else {
        for (int mb = 0; mb < M; mb += 16) {
          if (M - mb <= 8) {
            k_blockdiag_woa_q8p_tc_sm70<kWarps, 1><<<grd, kWarps * 32, 0, stream>>>(
                o, wo_a_i8, wo_a_s, out, M, mb, n_groups, o_lora_rank, grp_in);
          } else {
            k_blockdiag_woa_q8p_tc_sm70<kWarps, 2><<<grd, kWarps * 32, 0, stream>>>(
                o, wo_a_i8, wo_a_s, out, M, mb, n_groups, o_lora_rank, grp_in);
          }
        }
      }
    };
    if (N_tot >= 8192) {
      launch_w.template operator()<4>();
    } else if (N_tot >= 4096) {
      launch_w.template operator()<2>();
    } else {
      launch_w.template operator()<1>();
    }
    return;
  }
  // Generic fallback for non-multiple-of-8 o_lora_rank (unused by DS4.1 where o_lora_rank=1024, grp_in=4096).
  for (int m = 0; m < M; ++m) {
    const int grd = (N_tot + 3) / 4;
    k_blockdiag_woa_q8p_m1_sm70<4><<<grd, 128, 0, stream>>>(
        o + static_cast<size_t>(m) * static_cast<size_t>(n_groups) * static_cast<size_t>(grp_in),
        wo_a_i8, wo_a_s,
        out + static_cast<size_t>(m) * static_cast<size_t>(N_tot),
        n_groups, o_lora_rank, grp_in);
  }
}

bool ds41_try_cublas_blockdiag_woa_f16(const __half* o, const __half* wo_a, __half* out,
                                       int M, int n_groups, int o_lora_rank, int grp_in, cudaStream_t stream) {
  if (M < 64 || n_groups <= 0 || o_lora_rank <= 0 || grp_in <= 0) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  Ds41CublasLease lease;
  if (!acquire_ds41_cublas_lease(dev, stream, false, lease)) return false;

  const float alpha = 1.0f;
  const float beta = 0.0f;
  const int ldb = n_groups * grp_in;
  const int ldc = n_groups * o_lora_rank;
  for (int g = 0; g < n_groups; ++g) {
    const __half* wo_g = wo_a + static_cast<size_t>(g) * static_cast<size_t>(o_lora_rank) * static_cast<size_t>(grp_in);
    const __half* o_g = o + static_cast<size_t>(g) * static_cast<size_t>(grp_in);
    __half* out_g = out + static_cast<size_t>(g) * static_cast<size_t>(o_lora_rank);
    const int rc = g_ds41_cublas_api.gemm_ex_fn(
        lease.slot->handle, Ds41CublasApi::kOpT, Ds41CublasApi::kOpN,
        o_lora_rank, M, grp_in, &alpha,
        wo_g, Ds41CublasApi::kR16F, grp_in,
        o_g, Ds41CublasApi::kR16F, ldb,
        &beta,
        out_g, Ds41CublasApi::kR16F, ldc,
        Ds41CublasApi::kCompute32F, Ds41CublasApi::kGemmDefaultTC);
    if (rc != 0) return false;
  }
  return true;
}

bool ds41_try_cublas_linear_fp8(const __half* A, const uint8_t* W_fp8, const uint8_t* S_e8m0,
                                __half* C, int M, int N, int K, cudaStream_t stream) {
  return try_cublas_linear_fp8_impl<false>(A, W_fp8, S_e8m0, C, M, N, K, stream);
}

bool ds41_try_cublas_linear_fp8_to_f32(const __half* A, const uint8_t* W_fp8, const uint8_t* S_e8m0,
                                       float* C, int M, int N, int K, cudaStream_t stream) {
  return try_cublas_linear_fp8_impl<true>(A, W_fp8, S_e8m0, C, M, N, K, stream);
}

bool ds41_try_cublas_linear_f32(const __half* A, const float* W, float* C,
                                int M, int N, int K, cudaStream_t stream) {
  if (M < 8 || N <= 0 || K <= 0) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  Ds41CublasLease lease;
  if (!acquire_ds41_cublas_lease(dev, stream, true, lease)) return false;

  const size_t scratch_f32_elems = lease.slot->w_f16_elems >> 1;
  const int max_m_tile = static_cast<int>(scratch_f32_elems / static_cast<size_t>(K));
  if (max_m_tile < 8) return false;

  float* a_f32 = reinterpret_cast<float*>(lease.slot->w_f16);
  const float alpha = 1.0f;
  const float beta = 0.0f;
  for (int m0 = 0; m0 < M; m0 += max_m_tile) {
    const int mc = std::min(max_m_tile, M - m0);
    const __half* a_src = A + static_cast<size_t>(m0) * static_cast<size_t>(K);
    const size_t n_elems = static_cast<size_t>(mc) * static_cast<size_t>(K);
    if ((reinterpret_cast<uintptr_t>(a_src) & 15u) == 0u && (n_elems & 7ULL) == 0ULL) {
      const size_t n_vec8 = n_elems >> 3;
      const unsigned grd = static_cast<unsigned>((n_vec8 + 255ULL) / 256ULL);
      k_cast_f16_to_f32_vec8_sm70<<<grd, 256, 0, stream>>>(a_src, a_f32, n_vec8);
    } else {
      const unsigned grd = static_cast<unsigned>((n_elems + 255ULL) / 256ULL);
      k_cast_f16_to_f32_scalar_sm70<<<grd, 256, 0, stream>>>(a_src, a_f32, n_elems);
    }
    float* c_ptr = C + static_cast<size_t>(m0) * static_cast<size_t>(N);
    int rc = -1;
    if (g_ds41_cublas_api.sgemm_fn != nullptr) {
      rc = g_ds41_cublas_api.sgemm_fn(
          lease.slot->handle, Ds41CublasApi::kOpT, Ds41CublasApi::kOpN,
          N, mc, K, &alpha,
          W, K,
          a_f32, K,
          &beta,
          c_ptr, N);
    } else {
      rc = g_ds41_cublas_api.gemm_ex_fn(
          lease.slot->handle, Ds41CublasApi::kOpT, Ds41CublasApi::kOpN,
          N, mc, K, &alpha,
          W, Ds41CublasApi::kR32F, K,
          a_f32, Ds41CublasApi::kR32F, K,
          &beta,
          c_ptr, Ds41CublasApi::kR32F, N,
          Ds41CublasApi::kCompute32F, Ds41CublasApi::kGemmDefault);
    }
    if (rc != 0) return false;
  }
  return true;
}

bool ds41_try_cublas_moe_router_f32(const __half* x, const float* w_gate, float* raw_logits_out,
                                    int M, int D, int n_experts, cudaStream_t stream) {
  if (M < 16) return false;
  return ds41_try_cublas_linear_f32(x, w_gate, raw_logits_out, M, n_experts, D, stream);
}

void launch_fused_gate_up_swiglu_q8p_sm70(const __half* A,
                                          const int8_t* W_gate, const __half* S_gate,
                                          const int8_t* W_up, const __half* S_up,
                                          __half* out, __half* tmp_g, __half* tmp_u,
                                          int M, int N, int K, float limit, cudaStream_t stream,
                                          bool allow_cublas, bool* cublas_failed_out) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if (M == 1) {
    if (ds41_vtq_is_ampere_plus() && K >= 1024 && (K & 63) == 0 && N <= 4096) {
      k_fused_gate_up_swiglu_q8p_m1_coop4<<<N, 128, 0, stream>>>(A, W_gate, S_gate, W_up, S_up, out, N, K, limit);
    } else {
      const int grd = (N + 3) / 4;
      k_fused_gate_up_swiglu_q8p_m1_sm70<<<grd, 128, 0, stream>>>(A, W_gate, S_gate, W_up, S_up, out, N, K, limit);
    }
    return;
  }
  if (M >= 2 && M <= 16 && (K & 31) == 0 && (N & 7) == 0 && N <= 1536 && K >= 1024) {
    const int grd = (N + 7) / 8;
    if (N <= 768 && K >= 2048) {
      for (int mb = 0; mb < M; mb += 8) {
        k_fused_gate_up_swiglu_q8p_tc_splitk_sm70<8><<<grd, 256, 0, stream>>>(
            A, W_gate, S_gate, W_up, S_up, out, M, mb, N, K, limit);
      }
    } else {
      for (int mb = 0; mb < M; mb += 8) {
        k_fused_gate_up_swiglu_q8p_tc_splitk_sm70<4><<<grd, 128, 0, stream>>>(
            A, W_gate, S_gate, W_up, S_up, out, M, mb, N, K, limit);
      }
    }
    return;
  }
  if (M <= 8) {
    if (N <= 1536) {
      const int grd = (N + 7) / 8;
      k_fused_gate_up_swiglu_q8p_tc_sm70<1, 1><<<grd, 32, 0, stream>>>(
          A, W_gate, S_gate, W_up, S_up, out, M, N, K, limit);
    } else if (N < 4096) {
      const int grd = (N + 15) / 16;
      k_fused_gate_up_swiglu_q8p_tc_sm70<2, 1><<<grd, 64, 0, stream>>>(
          A, W_gate, S_gate, W_up, S_up, out, M, N, K, limit);
    } else {
      const int grd = (N + 31) / 32;
      k_fused_gate_up_swiglu_q8p_tc_sm70<4, 1><<<grd, 128, 0, stream>>>(
          A, W_gate, S_gate, W_up, S_up, out, M, N, K, limit);
    }
    return;
  }
  if (M <= 16) {
    if (N <= 1536) {
      const int grd = (N + 7) / 8;
      k_fused_gate_up_swiglu_q8p_tc_sm70<1, 2><<<grd, 32, 0, stream>>>(
          A, W_gate, S_gate, W_up, S_up, out, M, N, K, limit);
    } else if (N < 4096) {
      const int grd = (N + 15) / 16;
      k_fused_gate_up_swiglu_q8p_tc_sm70<2, 2><<<grd, 64, 0, stream>>>(
          A, W_gate, S_gate, W_up, S_up, out, M, N, K, limit);
    } else {
      const int grd = (N + 31) / 32;
      k_fused_gate_up_swiglu_q8p_tc_sm70<4, 2><<<grd, 128, 0, stream>>>(
          A, W_gate, S_gate, W_up, S_up, out, M, N, K, limit);
    }
    return;
  }
  launch_linear_q8p_sm70(A, W_gate, S_gate, tmp_g, M, N, K, stream, allow_cublas, cublas_failed_out);
  if (cublas_failed_out && *cublas_failed_out) return;
  launch_linear_q8p_sm70(A, W_up, S_up, tmp_u, M, N, K, stream, allow_cublas, cublas_failed_out);
  if (cublas_failed_out && *cublas_failed_out) return;
  launch_swiglu_clamp_f16(tmp_g, tmp_u, out, M, N, limit, stream);
}

void launch_dspark_markov_add_q8p_sm70(const int32_t* d_prev_tok, const __half* markov_embed,
                                       const int8_t* w_i8, const __half* s_f16,
                                       float* logits_in_out, int vocab_size, int markov_rank,
                                       cudaStream_t stream) {
  if (vocab_size <= 0 || markov_rank <= 0) return;
  if (markov_rank == 256) {
    const int grd = (vocab_size + 15) / 16;
    k_dspark_markov_add_q8p_k256<<<grd, 256, 0, stream>>>(
        d_prev_tok, markov_embed, w_i8, s_f16, logits_in_out, vocab_size);
    return;
  }
  const int grd = (vocab_size + 7) / 8;
  k_dspark_markov_add_q8p_generic<<<grd, 256, 0, stream>>>(
      d_prev_tok, markov_embed, w_i8, s_f16, logits_in_out, vocab_size, markov_rank);
}

int vtq_cublas_min_nt() {
  static const int v = []() {
    if (const char* e = std::getenv("VXDS_VTQ_CUBLAS_MIN_NT"); e && *e) {
      const int x = std::atoi(e);
      return (x <= 0) ? 0 : x;
    }
    // On Ada sm_89 (72 MiB L2 + 12 us SMEM-coalesced dequant -> cublasGemmEx), lowering the
    // crossover to 16 routes medium prefill experts off scalar vtq_mma_m8n8k4 onto native Tensor Cores
    // while keeping DSpark (seqlen <= 8) strictly on the batched decode path.
    int dev = 0, cc_maj = 0, cc_min = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
      if (cc_maj == 8 && cc_min >= 9) return 16;
    }
    return kDs41DefaultVtqCublasMinNt;
  }();
  return v;
}

bool vtq_prefill_f16_enabled() {
  return use_vtq_prefill_f16();
}

uint64_t dev_vtq_scratch_generation(int dev) {
  return g_vtq_scratch_gen[dev & 15].load(std::memory_order_acquire);
}

bool preallocate_dev_vtq_scratch_for_step(int dev, size_t need_x_blks, size_t need_mid_blks,
                                          size_t need_x_f16_blks, size_t need_mid_f16_blks,
                                          bool need_top2, bool strict_f16_required) {
  if (need_x_blks == 0 && need_mid_blks == 0 && need_x_f16_blks == 0 && need_mid_f16_blks == 0 && !need_top2) {
    return true;
  }
  if (cudaSetDevice(dev) != cudaSuccess) return false;
  DevVtqScratch* scr = nullptr;
  return ensure_dev_vtq_scratch(need_x_blks, need_mid_blks, need_x_f16_blks, need_mid_f16_blks,
                                need_top2, &scr, strict_f16_required) && (scr != nullptr);
}

bool preallocate_ds41_cublas_lease(int dev, cudaStream_t stream, bool need_w_scratch,
                                   bool small_w_scratch) {
  if (dev < 0 || dev >= 16) return false;
  if (cudaSetDevice(dev) != cudaSuccess) return false;
  Ds41CublasLease lease;
  if (!acquire_ds41_cublas_lease(dev, stream, need_w_scratch, lease, small_w_scratch)) return false;
  // Wave 6C.2: Under CUDA 12 default `CUDA_MODULE_LOADING=LAZY`, `cublasCreate_v2()` does NOT load
  // `libcublas` / `libcublasLt` GEMM cubins into VRAM until the first GEMM call! Execute 3 tiny 64x64x64
  // warmup GEMMs (FP16->FP16 TC, FP16->FP32 TC, FP32 SGEMM) ONCE per device inside the already-allocated
  // `w_f16` scratch (0 extra cudaMalloc, <0.1 ms) BEFORE `cudaMemGetInfo()` expert pool budgeting so lazy
  // cubin loading can NEVER blindside `NVLink4 GPU 2` mid-serving on the first `M >= 64` prompt!
  static std::atomic<bool> g_cublas_gemm_warmed[16] = {};
  if (need_w_scratch && !g_cublas_gemm_warmed[dev].load(std::memory_order_acquire) &&
      !ds41_coll_gate_is_active_on_dev(dev) &&
      lease.slot != nullptr && lease.slot->handle != nullptr &&
      lease.slot->w_f16 != nullptr && lease.slot->w_f16_elems >= 65536ULL &&
      !g_cublas_gemm_warmed[dev].exchange(true, std::memory_order_acq_rel)) {
    constexpr int kWm = 64;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    __half* const base_h = lease.slot->w_f16;
    if (cudaMemsetAsync(base_h, 0, 65536ULL * sizeof(__half), stream) == cudaSuccess) {
      const __half* const a16 = base_h + 0;
      const __half* const b16 = base_h + 4096;
      __half* const c16 = base_h + 8192;
      float* const c32 = reinterpret_cast<float*>(base_h + 16384);
      const float* const a32 = reinterpret_cast<const float*>(base_h + 24576);
      const float* const b32 = reinterpret_cast<const float*>(base_h + 32768);
      if (g_ds41_cublas_api.gemm_ex_fn != nullptr) {
        (void)g_ds41_cublas_api.gemm_ex_fn(
            lease.slot->handle, Ds41CublasApi::kOpT, Ds41CublasApi::kOpN,
            kWm, kWm, kWm, &alpha,
            a16, Ds41CublasApi::kR16F, kWm,
            b16, Ds41CublasApi::kR16F, kWm,
            &beta,
            c16, Ds41CublasApi::kR16F, kWm,
            Ds41CublasApi::kCompute32F, Ds41CublasApi::kGemmDefaultTC);
        (void)g_ds41_cublas_api.gemm_ex_fn(
            lease.slot->handle, Ds41CublasApi::kOpT, Ds41CublasApi::kOpN,
            kWm, kWm, kWm, &alpha,
            a16, Ds41CublasApi::kR16F, kWm,
            b16, Ds41CublasApi::kR16F, kWm,
            &beta,
            c32, Ds41CublasApi::kR32F, kWm,
            Ds41CublasApi::kCompute32F, Ds41CublasApi::kGemmDefaultTC);
      }
      if (g_ds41_cublas_api.sgemm_fn != nullptr) {
        (void)g_ds41_cublas_api.sgemm_fn(
            lease.slot->handle, Ds41CublasApi::kOpT, Ds41CublasApi::kOpN,
            kWm, kWm, kWm, &alpha,
            a32, kWm,
            b32, kWm,
            &beta,
            c32, kWm);
      }
      (void)cudaStreamSynchronize(stream);
    }
    (void)cudaGetLastError();
  }
  return true;
}

bool ds41_cublas_available() {
  return g_ds41_cublas_api.load();
}

bool launch_dspark_markov_argmax_q8p_sm70(const int32_t* d_prev_tok, const __half* markov_embed,
                                          const int8_t* w_i8, const __half* s_f16,
                                          const float* logits_in, int32_t* out_id,
                                          int vocab_size, int markov_rank,
                                          cudaStream_t stream) {
  if (vocab_size <= 0) return true;
  if (markov_rank == 256) {
    return launch_dspark_markov_top2_q8p_sm70(d_prev_tok, markov_embed, w_i8, s_f16,
                                              logits_in, nullptr, out_id, vocab_size, markov_rank, stream, 0);
  }
  launch_dspark_markov_add_q8p_sm70(d_prev_tok, markov_embed, w_i8, s_f16,
                                    const_cast<float*>(logits_in), vocab_size, markov_rank, stream);
  launch_argmax_f32(logits_in, out_id, vocab_size, stream);
  return true;
}

bool launch_dspark_markov_top2_q8p_sm70(const int32_t* d_prev_tok, const __half* markov_embed,
                                        const int8_t* w_i8, const __half* s_f16,
                                        const float* logits_in, Top2Out* out_top2, int32_t* out_id1,
                                        int vocab_size, int markov_rank, cudaStream_t stream,
                                        int vocab_offset) {
  if (vocab_size <= 0) return true;
  if (markov_rank == 256) {
    DevVtqScratch* scr = nullptr;
    if (!ensure_dev_vtq_scratch(0ULL, 0ULL, 0ULL, 0ULL, /*need_top2=*/true, &scr) ||
        !scr || !scr->top2_val || !scr->top2_idx) {
      return false;
    }
    const int n_blks = (vocab_size <= 40960) ? 80 : 160;
    k_dspark_markov_top2_q8p_k256_stage1<<<n_blks, 256, 0, stream>>>(
        d_prev_tok, markov_embed, w_i8, s_f16, logits_in, scr->top2_val, scr->top2_idx, vocab_size, vocab_offset);
    k_q8p_top2_stage2<<<1, 256, 0, stream>>>(scr->top2_val, scr->top2_idx, out_top2, out_id1, n_blks);
    return true;
  }
  launch_dspark_markov_add_q8p_sm70(d_prev_tok, markov_embed, w_i8, s_f16,
                                    const_cast<float*>(logits_in), vocab_size, markov_rank, stream);
  launch_argmax_f32(logits_in, out_id1, vocab_size, stream);
  return true;
}

bool launch_dspark_markov_top4z_q8p_sm70(const GpuTreeSparkState* st, const __half* markov_embed,
                                         const int8_t* w_i8, const __half* s_f16,
                                         const float* logits_all, Top4ZOut* out_top4z,
                                         int vocab_size, int markov_rank, float inv_temp,
                                         cudaStream_t stream, int vocab_offset) {
  (void)markov_rank;
  if (vocab_size <= 0) return true;
  DevVtqScratch* scr = nullptr;
  if (!ensure_dev_vtq_scratch(0ULL, 0ULL, 0ULL, 0ULL, /*need_top2=*/true, &scr) ||
      !scr || !scr->top2_val || !scr->top2_idx) {
    return false;
  }
  const int n_blks = (vocab_size <= 40960) ? 80 : 160;
  k_dspark_markov_top4z_q8p_k256_stage1<<<n_blks, 256, 0, stream>>>(
      st, markov_embed, w_i8, s_f16, logits_all, scr->top2_val, scr->top2_idx, vocab_size, inv_temp, vocab_offset);
  k_q8p_top4z_stage2<<<1, 256, 0, stream>>>(scr->top2_val, scr->top2_idx, out_top4z, n_blks);
  return true;
}

bool launch_dspark_markov_top32_q8p_sm70(const int32_t* d_prev_tok, const __half* markov_embed,
                                         const int8_t* w_i8, const __half* s_f16,
                                         const float* logits_in, Top32SampleOut* out_top32,
                                         int vocab_size, int markov_rank, cudaStream_t stream,
                                         int vocab_offset) {
  (void)markov_rank;
  if (vocab_size <= 0) return true;
  DevVtqScratch* scr = nullptr;
  if (!ensure_dev_vtq_scratch(0ULL, 0ULL, 0ULL, 0ULL, /*need_top2=*/true, &scr) ||
      !scr || !scr->top2_val || !scr->top2_idx) {
    return false;
  }
  const int n_blks = (vocab_size <= 40960) ? 80 : 160;
  k_dspark_markov_top32_q8p_k256_stage1<<<n_blks, 256, 0, stream>>>(
      d_prev_tok, markov_embed, w_i8, s_f16, logits_in, scr->top2_val, scr->top2_idx, vocab_size, vocab_offset);
  k_q8p_top32_stage2<<<1, 256, 0, stream>>>(scr->top2_val, scr->top2_idx, out_top32, n_blks);
  return true;
}

bool launch_moe_prequant_x_vtq_sm70(const __half* x_all, int M, int dim, cudaStream_t stream,
                                    int vtq_prefill_f16_override, bool strict_lossless,
                                    bool need_f16_scratch) {
  if (M <= 0 || dim <= 0) return true;
  const int nb_gu = dim >> 7;
  const bool allow_f16 = (vtq_prefill_f16_override >= 0) ? (vtq_prefill_f16_override != 0) : use_vtq_prefill_f16();
  // Codex R7 P1-2: Allocate/require FP16 rotated activation scratch ONLY when at least one scheduled
  // VTQ expert on this GPU actually selects the FP16 rotated-activation path (`need_f16_scratch == true`).
  const bool want_f16 = allow_f16 && need_f16_scratch;
  const size_t n_blks = static_cast<size_t>(M) * nb_gu;
  DevVtqScratch* scr = nullptr;
  if (!ensure_dev_vtq_scratch(n_blks, 0ULL, want_f16 ? n_blks : 0ULL, 0ULL, false, &scr,
                              /*strict_f16_required=*/strict_lossless && want_f16) ||
      !scr || !scr->x_vtq) {
    return false;
  }
  const bool x_f16_ok = (scr->x_rot_f16 != nullptr) && (scr->x_f16_cap_blks >= n_blks);
  if (!ds41_vtq_f16_scratch_fallback_allowed(strict_lossless, want_f16, x_f16_ok)) {
    return false;
  }
  const int grd = (M * nb_gu + 3) / 4;
  if (want_f16 && x_f16_ok) {
    k_prequant_x_vtq_and_rot_f16<true, true><<<grd, 128, 0, stream>>>(x_all, M, nb_gu, scr->x_vtq, scr->x_rot_f16);
    scr->x_f16_valid = true;
    scr->x_f16_rows = M;
    scr->x_f16_nb = nb_gu;
  } else {
    k_prequant_x_vtq_and_rot_f16<true, false><<<grd, 128, 0, stream>>>(x_all, M, nb_gu, scr->x_vtq, nullptr);
    scr->x_f16_valid = false;
    scr->x_f16_rows = 0;
    scr->x_f16_nb = 0;
  }
  return true;
}

bool launch_moe_expert_prequant_vtq_sm70(const int32_t* tok_ids, const float* tok_weights,
                                         int n_tok, const uint8_t* packed_slab, DType expert_dtype,
                                         float* y_accum, float* scratch_inter,
                                         int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                                         int layer_M, int vtq_cublas_min_override,
                                         int vtq_prefill_f16_override, bool strict_lossless,
                                         const int32_t* down_tok_ids) {
  if (n_tok <= 0) return true;
  const int nb_gu = dim >> 7;
  const int nb_dn = inter_dim >> 7;
  const size_t mid_blks = static_cast<size_t>(n_tok) * nb_dn;
  const bool allow_f16 = (vtq_prefill_f16_override >= 0) ? (vtq_prefill_f16_override != 0) : use_vtq_prefill_f16();
  const bool want_mid_f16 = (layer_M > 0) ? ds41_vtq_single_uses_f16(allow_f16, layer_M, n_tok)
                                          : (allow_f16 && (n_tok >= 4));
  const bool strict_need_mid = strict_lossless && (layer_M > 0) && want_mid_f16;
  DevVtqScratch* scr = nullptr;
  if (!ensure_dev_vtq_scratch(0ULL, 0ULL, 0ULL, want_mid_f16 ? mid_blks : 0ULL, false, &scr,
                              /*strict_f16_required=*/strict_need_mid) ||
      !scr) {
    return false;
  }
  const int eff_M = (layer_M > 0) ? layer_M : scr->x_f16_rows;
  const bool should_use_f16 = ds41_vtq_single_uses_f16(allow_f16, eff_M, n_tok);
  const bool f16_ready = scr->x_f16_valid && scr->x_rot_f16 != nullptr &&
                         scr->mid_rot_f16 != nullptr && scr->mid_f16_cap_blks >= mid_blks &&
                         scr->x_f16_nb == nb_gu;
  if (!ds41_vtq_f16_scratch_fallback_allowed(strict_lossless, should_use_f16, f16_ready)) {
    return false;
  }
  const bool use_f16 = should_use_f16 && f16_ready;
  if (!use_f16) {
    if (!scr->x_vtq ||
        !ensure_dev_vtq_scratch(0ULL, mid_blks, 0ULL, 0ULL, false, &scr) ||
        !scr->mid_vtq) {
      return false;
    }
  }
  using namespace vx::quant::vtq;
  switch (expert_dtype) {
    case DType::VTQ_T2:   return dispatch_vtq_single<kVTQ_T2>(*scr, use_f16, tok_ids, tok_weights, n_tok, packed_slab, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, layer_M, vtq_cublas_min_override, down_tok_ids);
    case DType::VTQ_T25:  return dispatch_vtq_single<kVTQ_T2P5>(*scr, use_f16, tok_ids, tok_weights, n_tok, packed_slab, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, layer_M, vtq_cublas_min_override, down_tok_ids);
    case DType::VTQ_T3:   return dispatch_vtq_single<kVTQ_T3>(*scr, use_f16, tok_ids, tok_weights, n_tok, packed_slab, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, layer_M, vtq_cublas_min_override, down_tok_ids);
    case DType::VTQ_T35:  return dispatch_vtq_single<kVTQ_T3P5>(*scr, use_f16, tok_ids, tok_weights, n_tok, packed_slab, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, layer_M, vtq_cublas_min_override, down_tok_ids);
    case DType::VTQ_T4:   return dispatch_vtq_single<kVTQ_T4>(*scr, use_f16, tok_ids, tok_weights, n_tok, packed_slab, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, layer_M, vtq_cublas_min_override, down_tok_ids);
    case DType::VTQ_T5:   return dispatch_vtq_single<kVTQ_T5>(*scr, use_f16, tok_ids, tok_weights, n_tok, packed_slab, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, layer_M, vtq_cublas_min_override, down_tok_ids);
    default: return false;
  }
}

bool launch_moe_expert_vtq_sm70(const __half* x_all, const int32_t* tok_ids, const float* tok_weights,
                                int n_tok, const uint8_t* packed_slab, DType expert_dtype,
                                float* y_accum, float* scratch_inter,
                                int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                                int layer_M, int vtq_cublas_min_override,
                                int vtq_prefill_f16_override, bool strict_lossless) {
  if (n_tok <= 0) return true;
  // Caution: tok_ids may index rows up to max(tok_ids) in x_all; prequant caller should prefer prequant_x_vtq_sm70(x_all, M).
  // When called standalone with x_all[0..n_tok-1] & identity tok_ids, prequantize n_tok rows.
  const bool allow_f16 = (vtq_prefill_f16_override >= 0) ? (vtq_prefill_f16_override != 0) : use_vtq_prefill_f16();
  const int eff_M = (layer_M > 0) ? layer_M : n_tok;
  const bool need_f16 = ds41_vtq_single_uses_f16(allow_f16, eff_M, n_tok);
  if (!launch_moe_prequant_x_vtq_sm70(x_all, n_tok, dim, stream, vtq_prefill_f16_override, strict_lossless, need_f16)) return false;
  return launch_moe_expert_prequant_vtq_sm70(tok_ids, tok_weights, n_tok, packed_slab, expert_dtype,
                                             y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream,
                                             layer_M, vtq_cublas_min_override, vtq_prefill_f16_override, strict_lossless);
}

bool launch_moe_experts_batched_vtq_sm70(const __half* x_all, const int32_t* tok_ids, const float* tok_weights,
                                         const HotExpertTask* tasks_dev, int n_tasks, int max_n_tok,
                                         DType expert_dtype, float* y_accum, float* scratch_inter,
                                         int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                                         int total_inter_rows, int M_prequant, int layer_M,
                                         int vtq_prefill_f16_override, bool strict_lossless,
                                         const int32_t* down_tok_ids) {
  if (n_tasks <= 0) return true;
  const int nb_gu = dim >> 7;
  const int nb_dn = inter_dim >> 7;
  const int n_inter = (total_inter_rows > 0) ? total_inter_rows : (n_tasks * std::max(1, max_n_tok));
  const size_t mid_blks = static_cast<size_t>(std::max(1, n_inter)) * nb_dn;
  const bool do_prequant = (M_prequant > 0 && x_all != nullptr);
  const bool allow_f16 = (vtq_prefill_f16_override >= 0) ? (vtq_prefill_f16_override != 0) : use_vtq_prefill_f16();
  const int known_M = do_prequant ? M_prequant : layer_M;
  const bool want_x_f16 = do_prequant && ds41_vtq_batched_uses_f16(allow_f16, M_prequant, max_n_tok);
  const bool maybe_f16_mid = (known_M > 0)
                                 ? ds41_vtq_batched_uses_f16(allow_f16, known_M, max_n_tok)
                                 : (allow_f16 && (max_n_tok > 8 || (max_n_tok >= 2 && (M_prequant == 0 || M_prequant >= 32))));
  const bool strict_f16_req = strict_lossless && (want_x_f16 || ((known_M > 0) && maybe_f16_mid));

  DevVtqScratch* scr = nullptr;
  if (!ensure_dev_vtq_scratch(
          do_prequant ? static_cast<size_t>(M_prequant) * nb_gu : 0ULL,
          0ULL,
          want_x_f16 ? static_cast<size_t>(M_prequant) * nb_gu : 0ULL,
          maybe_f16_mid ? mid_blks : 0ULL,
          false, &scr, strict_f16_req) ||
      !scr) {
    return false;
  }

  if (do_prequant) {
    if (!scr->x_vtq) return false;
    const size_t x_need_blks = static_cast<size_t>(M_prequant) * nb_gu;
    const bool x_f16_ok = (scr->x_rot_f16 != nullptr) && (scr->x_f16_cap_blks >= x_need_blks);
    if (!ds41_vtq_f16_scratch_fallback_allowed(strict_lossless, want_x_f16, x_f16_ok)) {
      return false;
    }
    const int qx_grd = (M_prequant * nb_gu + 3) / 4;
    if (want_x_f16 && x_f16_ok) {
      k_prequant_x_vtq_and_rot_f16<true, true><<<qx_grd, 128, 0, stream>>>(
          x_all, M_prequant, nb_gu, scr->x_vtq, scr->x_rot_f16);
      scr->x_f16_valid = true;
      scr->x_f16_rows = M_prequant;
      scr->x_f16_nb = nb_gu;
    } else {
      k_prequant_x_vtq_and_rot_f16<true, false><<<qx_grd, 128, 0, stream>>>(
          x_all, M_prequant, nb_gu, scr->x_vtq, nullptr);
      scr->x_f16_valid = false;
      scr->x_f16_rows = 0;
      scr->x_f16_nb = 0;
    }
  }

  const int eff_rows = (known_M > 0) ? known_M : scr->x_f16_rows;
  const bool should_use_f16 = ds41_vtq_batched_uses_f16(allow_f16, eff_rows, max_n_tok);
  const bool f16_ready = scr->x_f16_valid && scr->x_rot_f16 != nullptr &&
                         scr->mid_rot_f16 != nullptr && scr->mid_f16_cap_blks >= mid_blks &&
                         scr->x_f16_nb == nb_gu;
  if (!ds41_vtq_f16_scratch_fallback_allowed(strict_lossless, should_use_f16, f16_ready)) {
    return false;
  }
  const bool use_f16 = should_use_f16 && f16_ready;
  if (!use_f16) {
    if (!scr->x_vtq ||
        !ensure_dev_vtq_scratch(0ULL, mid_blks, 0ULL, 0ULL, false, &scr) ||
        !scr->mid_vtq) {
      return false;
    }
  }
  using namespace vx::quant::vtq;
  switch (expert_dtype) {
    case DType::VTQ_T2:   dispatch_vtq_batched<kVTQ_T2>(*scr, use_f16, tok_ids, tok_weights, tasks_dev, n_tasks, max_n_tok, n_inter, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, layer_M, down_tok_ids); break;
    case DType::VTQ_T25:  dispatch_vtq_batched<kVTQ_T2P5>(*scr, use_f16, tok_ids, tok_weights, tasks_dev, n_tasks, max_n_tok, n_inter, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, layer_M, down_tok_ids); break;
    case DType::VTQ_T3:   dispatch_vtq_batched<kVTQ_T3>(*scr, use_f16, tok_ids, tok_weights, tasks_dev, n_tasks, max_n_tok, n_inter, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, layer_M, down_tok_ids); break;
    case DType::VTQ_T35:  dispatch_vtq_batched<kVTQ_T3P5>(*scr, use_f16, tok_ids, tok_weights, tasks_dev, n_tasks, max_n_tok, n_inter, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, layer_M, down_tok_ids); break;
    case DType::VTQ_T4:   dispatch_vtq_batched<kVTQ_T4>(*scr, use_f16, tok_ids, tok_weights, tasks_dev, n_tasks, max_n_tok, n_inter, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, layer_M, down_tok_ids); break;
    case DType::VTQ_T5:   dispatch_vtq_batched<kVTQ_T5>(*scr, use_f16, tok_ids, tok_weights, tasks_dev, n_tasks, max_n_tok, n_inter, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, layer_M, down_tok_ids); break;
    default: break;
  }
  return true;
}

bool launch_dspark_moe_gpu_unified_vtq_sm70(
    const __half* x_dev, const int32_t* tok_ids_dev, const float* tok_wts_dev,
    const HotExpertTask* tasks_dev, const uint8_t* task_tiers_dev,
    const int32_t* moe_counts_dev,
    int B, int K, DType dtype_tier0, DType dtype_tier1,
    float* y_accum, float* scratch_inter,
    int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
    bool strict_lossless,
    float* det_y_slots_dev,
    const int32_t* tok_slots_dev,
    const uint8_t* slot_mask_dev) {
  (void)strict_lossless;
  const int total = B * K;
  if (total <= 0) return true;
  const int nb_gu = dim >> 7;
  const int nb_dn = inter_dim >> 7;
  if (nb_gu <= 0 || nb_dn <= 0 || !x_dev || !tasks_dev || !task_tiers_dev || !moe_counts_dev) return false;
  const size_t x_blks = static_cast<size_t>(B) * static_cast<size_t>(nb_gu);
  const size_t mid_blks = static_cast<size_t>(total) * static_cast<size_t>(nb_dn);
  DevVtqScratch* scr = nullptr;
  if (!ensure_dev_vtq_scratch(x_blks, mid_blks, 0ULL, 0ULL, false, &scr, false) ||
      !scr || !scr->x_vtq || !scr->mid_vtq) {
    return false;
  }
  const int qx_grd = (B * nb_gu + 3) / 4;
  k_prequant_x_vtq_and_rot_f16<true, false><<<qx_grd, 128, 0, stream>>>(x_dev, B, nb_gu, scr->x_vtq, nullptr);
  scr->x_f16_valid = false;
  scr->x_f16_rows = 0;
  scr->x_f16_nb = 0;

  using namespace vx::quant::vtq;
  auto go = [&]<int VT0, int VT1>() {
    const bool use_det = strict_lossless && (det_y_slots_dev != nullptr);
    dispatch_vtq_unified_pair<VT0, VT1>(
        *scr, tok_ids_dev, tok_wts_dev, tasks_dev, task_tiers_dev, moe_counts_dev,
        B, K, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream,
        use_det ? det_y_slots_dev : nullptr,
        use_det ? tok_slots_dev : nullptr,
        use_det ? slot_mask_dev : nullptr);
  };
  if (dtype_tier0 == dtype_tier1) {
    switch (dtype_tier0) {
      case DType::VTQ_T2:  go.template operator()<kVTQ_T2, kVTQ_T2>(); return true;
      case DType::VTQ_T25: go.template operator()<kVTQ_T2P5, kVTQ_T2P5>(); return true;
      case DType::VTQ_T3:  go.template operator()<kVTQ_T3, kVTQ_T3>(); return true;
      case DType::VTQ_T35: go.template operator()<kVTQ_T3P5, kVTQ_T3P5>(); return true;
      case DType::VTQ_T4:  go.template operator()<kVTQ_T4, kVTQ_T4>(); return true;
      case DType::VTQ_T5:  go.template operator()<kVTQ_T5, kVTQ_T5>(); return true;
      default: return false;
    }
  }
  if (dtype_tier0 == DType::VTQ_T3 && dtype_tier1 == DType::VTQ_T2) { go.template operator()<kVTQ_T3, kVTQ_T2>(); return true; }
  if (dtype_tier0 == DType::VTQ_T2 && dtype_tier1 == DType::VTQ_T3) { go.template operator()<kVTQ_T2, kVTQ_T3>(); return true; }
  if (dtype_tier0 == DType::VTQ_T4 && dtype_tier1 == DType::VTQ_T2) { go.template operator()<kVTQ_T4, kVTQ_T2>(); return true; }
  if (dtype_tier0 == DType::VTQ_T2 && dtype_tier1 == DType::VTQ_T4) { go.template operator()<kVTQ_T2, kVTQ_T4>(); return true; }
  if (dtype_tier0 == DType::VTQ_T4 && dtype_tier1 == DType::VTQ_T3) { go.template operator()<kVTQ_T4, kVTQ_T3>(); return true; }
  if (dtype_tier0 == DType::VTQ_T3 && dtype_tier1 == DType::VTQ_T4) { go.template operator()<kVTQ_T3, kVTQ_T4>(); return true; }
  if (dtype_tier0 == DType::VTQ_T35 && dtype_tier1 == DType::VTQ_T2) { go.template operator()<kVTQ_T3P5, kVTQ_T2>(); return true; }
  if (dtype_tier0 == DType::VTQ_T2 && dtype_tier1 == DType::VTQ_T35) { go.template operator()<kVTQ_T2, kVTQ_T3P5>(); return true; }
  if (dtype_tier0 == DType::VTQ_T25 && dtype_tier1 == DType::VTQ_T2) { go.template operator()<kVTQ_T2P5, kVTQ_T2>(); return true; }
  if (dtype_tier0 == DType::VTQ_T2 && dtype_tier1 == DType::VTQ_T25) { go.template operator()<kVTQ_T2, kVTQ_T2P5>(); return true; }
  return false;
}

void launch_vtq_canon_to_qp_expert_sm70(DType expert_dtype, const uint8_t* src_canon, uint8_t* dst_qp,
                                        int dim, int inter_dim, cudaStream_t stream) {
  if (!src_canon || !dst_qp || dim <= 0 || inter_dim <= 0) return;
  const int nb_gu = dim >> 7;
  const int nb_dn = inter_dim >> 7;
  const int total_tiles = 2 * (inter_dim >> 3) * nb_gu + (dim >> 3) * nb_dn;
  const int grd = (total_tiles + 7) / 8;
  using namespace vx::quant::vtq;
  switch (expert_dtype) {
#define XSWIZ(DT, VT)                                                                                     \
  case DT: {                                                                                              \
    const size_t sz_w1 = static_cast<size_t>(inter_dim >> 3) * nb_gu * Traits<VT>::kTileBytes;            \
    k_vtq_canon_to_qp_expert_sm70<VT><<<grd, 256, 0, stream>>>(                                           \
        src_canon, dst_qp, inter_dim, dim, nb_gu, nb_dn, sz_w1);                                          \
    break;                                                                                                \
  }
    XSWIZ(DType::VTQ_T2,  kVTQ_T2)
    XSWIZ(DType::VTQ_T25, kVTQ_T2P5)
    XSWIZ(DType::VTQ_T3,  kVTQ_T3)
    XSWIZ(DType::VTQ_T35, kVTQ_T3P5)
    XSWIZ(DType::VTQ_T4,  kVTQ_T4)
    XSWIZ(DType::VTQ_T5,  kVTQ_T5)
#undef XSWIZ
    default: break;
  }
}

}  // namespace vx::ds41::kern
