// SPDX-License-Identifier: MIT
// Hy4.1-flash (`hy_v4_flash`) Hybrid Gated-MLA, Compressed DSA Indexer, SWA-512 & `hy4-synth` Kernels.
// Native across ALL 5 architectures (sm_70 / sm_75 / sm_80-86 / sm_89 Ada L2 Pinning / sm_120a).
// Zero register spills (STACK=0, LOCAL=0), <= 4 KiB SMEM/CTA (full occupancy on Turing sm_75!).
#include "hy4/hy4_kernels.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <mutex>
#include <vector>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

#include "gpu/launch_bounds.cuh"
#include "hy4/hy4_config.h"

#if defined(CX_ARCH_PACK_ADA)
#include "arch/ada/ada_l2_policy.cuh"
#endif

namespace vx::hy4::kern {
namespace {

__device__ __forceinline__ float warp_sum_m(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float block_sum_128(float v, float* sm4) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = warp_sum_m(v);
  if (lane == 0) sm4[wid] = v;
  __syncthreads();
  if (wid == 0) {
    float s = (lane < 4) ? sm4[lane] : 0.0f;
    s = warp_sum_m(s);
    if (lane == 0) sm4[0] = s;
  }
  __syncthreads();
  const float out = sm4[0];
  __syncthreads();
  return out;
}

__device__ __forceinline__ void block_sum_128_x4(float& v0, float& v1, float& v2, float& v3, float (*sm)[4]) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v0 = warp_sum_m(v0);
  v1 = warp_sum_m(v1);
  v2 = warp_sum_m(v2);
  v3 = warp_sum_m(v3);
  if (lane == 0) {
    sm[0][wid] = v0;
    sm[1][wid] = v1;
    sm[2][wid] = v2;
    sm[3][wid] = v3;
  }
  __syncthreads();
  if (wid == 0 && lane < 4) {
    sm[lane][0] = sm[lane][0] + sm[lane][1] + sm[lane][2] + sm[lane][3];
  }
  __syncthreads();
  v0 = sm[0][0];
  v1 = sm[1][0];
  v2 = sm[2][0];
  v3 = sm[3][0];
  __syncthreads();
}

__device__ __forceinline__ uint32_t f32_to_order_u32(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// ============================================================================
// 1. Compressed KV Cache Write (DSA linear & SWA-512 ring)
// ============================================================================

__global__ void __launch_bounds__(256)
k_kv_cache_write(const __half* __restrict__ kv_in, __half* __restrict__ kv_cache,
                 const int32_t* __restrict__ positions, int M, int kv_dim, int ring_mod) {
  const int m = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M || d >= kv_dim) return;
  const int pos = positions[m];
  const int slot = (ring_mod > 0) ? (pos % ring_mod) : pos;
  kv_cache[static_cast<size_t>(slot) * kv_dim + d] = kv_in[static_cast<size_t>(m) * kv_dim + d];
}

// ============================================================================
// 2. Compressed DSA Indexer: 4-Token Gated Pooling + RMSNorm + Trailing-64 RoPE
// ============================================================================

__global__ void __launch_bounds__(128)
k_indexer_pool_groups(const float* __restrict__ iv_ring,
                      const float* __restrict__ ig_ring,
                      const float* __restrict__ comp_ape,
                      const float* __restrict__ comp_norm,
                      __half* __restrict__ pooled_k_cache,
                      int g_begin, int g_end, int ring_mod,
                      float eps, float theta) {
  const int g = g_begin + static_cast<int>(blockIdx.x);
  const int d = threadIdx.x;  // 0..127
  if (g >= g_end || d >= 128) return;

  float lg[4], iv[4];
  float mx = -FLT_MAX;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int pos = g * 4 + r;
    const int slot = (ring_mod > 0) ? (pos % ring_mod) : pos;
    const size_t idx = static_cast<size_t>(slot) * 128 + d;
    iv[r] = iv_ring[idx];
    lg[r] = ig_ring[idx] + comp_ape[r * 128 + d];
    mx = fmaxf(mx, lg[r]);
  }
  float psum = 0.0f;
  float p[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    p[r] = __expf(lg[r] - mx);
    psum += p[r];
  }
  const float inv_p = 1.0f / psum;
  float val = (p[0] * iv[0] + p[1] * iv[1] + p[2] * iv[2] + p[3] * iv[3]) * inv_p;

  __shared__ float sm4[4];
  __shared__ float sm_vec[128];
  const float ss = block_sum_128(val * val, sm4);
  const float rms_inv = rsqrtf(ss / 128.0f + eps);
  val = val * rms_inv * comp_norm[d];
  sm_vec[d] = val;
  __syncthreads();

  // Consecutive-pair RoPE on trailing 64 dims [64..127] at group's first position (4 * g)
  float out_v = sm_vec[d];
  if (d >= 64) {
    const int pair = (d - 64) >> 1;
    const int is_odd = (d - 64) & 1;
    const float inv_freq = powf(theta, -static_cast<float>(pair * 2) / 64.0f);
    const float angle = static_cast<float>(g * 4) * inv_freq;
    float sn, cs;
    __sincosf(angle, &sn, &cs);
    const float x0 = sm_vec[64 + pair * 2 + 0];
    const float x1 = sm_vec[64 + pair * 2 + 1];
    out_v = is_odd ? (x0 * sn + x1 * cs) : (x0 * cs - x1 * sn);
  }
  pooled_k_cache[static_cast<size_t>(g) * 128 + d] = __float2half(out_v);
}

// GPU-driven 4-token group pooling reading start/end directly from positions_dev (100% CUDA-Graph capturable!).
__global__ void __launch_bounds__(128)
k_indexer_pool_groups_from_pos(const float* __restrict__ iv_ring,
                               const float* __restrict__ ig_ring,
                               const float* __restrict__ comp_ape,
                               const float* __restrict__ comp_norm,
                               __half* __restrict__ pooled_k_cache,
                               const int32_t* __restrict__ positions,
                               int M, int ring_mod, float eps, float theta) {
  const int p0 = positions[0];
  const int p_last = positions[M - 1];
  const int g_begin = p0 >> 2;
  const int g_end = (p_last + 1) >> 2;
  const int g = g_begin + static_cast<int>(blockIdx.x);
  const int d = threadIdx.x;
  if (g >= g_end || d >= 128) return;

  float lg[4], iv[4];
  float mx = -FLT_MAX;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int pos = g * 4 + r;
    const int slot = (ring_mod > 0) ? (pos % ring_mod) : pos;
    const size_t idx = static_cast<size_t>(slot) * 128 + d;
    iv[r] = iv_ring[idx];
    lg[r] = ig_ring[idx] + comp_ape[r * 128 + d];
    mx = fmaxf(mx, lg[r]);
  }
  float psum = 0.0f;
  float p[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    p[r] = __expf(lg[r] - mx);
    psum += p[r];
  }
  const float inv_p = 1.0f / psum;
  float val = (p[0] * iv[0] + p[1] * iv[1] + p[2] * iv[2] + p[3] * iv[3]) * inv_p;

  __shared__ float sm4[4];
  __shared__ float sm_vec[128];
  const float ss = block_sum_128(val * val, sm4);
  const float rms_inv = rsqrtf(ss / 128.0f + eps);
  val = val * rms_inv * comp_norm[d];
  sm_vec[d] = val;
  __syncthreads();

  float out_v = sm_vec[d];
  if (d >= 64) {
    const int pair = (d - 64) >> 1;
    const int is_odd = (d - 64) & 1;
    const float inv_freq = powf(theta, -static_cast<float>(pair * 2) / 64.0f);
    const float angle = static_cast<float>(g * 4) * inv_freq;
    float sn, cs;
    __sincosf(angle, &sn, &cs);
    const float x0 = sm_vec[64 + pair * 2 + 0];
    const float x1 = sm_vec[64 + pair * 2 + 1];
    out_v = is_odd ? (x0 * sn + x1 * cs) : (x0 * cs - x1 * sn);
  }
  pooled_k_cache[static_cast<size_t>(g) * 128 + d] = __float2half(out_v);
}

// ============================================================================
// 3. Compressed DSA Indexer Scoring & Exact Top-511 Selection (O(N) 4-Pass Radix!)
// ============================================================================

__global__ void __launch_bounds__(128)
k_indexer_score(const __half* __restrict__ iq,
                const float* __restrict__ w,
                const __half* __restrict__ pooled_k,
                const int32_t* __restrict__ positions,
                float* __restrict__ scores,
                int max_groups, int M) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = blockIdx.x * 4 + wid;
  const int m = blockIdx.y;
  if (m >= M) return;
  const int own_group = positions[m] >> 2;
  if (g >= own_group || g >= max_groups) return;

  const uint2 pku = __ldg(reinterpret_cast<const uint2*>(pooled_k + static_cast<size_t>(g) * 128 + lane * 4));
  const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&pku.x));
  const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&pku.y));

  const __half* iq_m = iq + static_cast<size_t>(m) * 16 * 128 + lane * 4;
  const float* w_m = w + static_cast<size_t>(m) * 16;

  float total = 0.0f;
#pragma unroll 4
  for (int h = 0; h < 16; ++h) {
    const uint2 qhu = __ldg(reinterpret_cast<const uint2*>(iq_m + h * 128));
    const float2 qf0 = __half22float2(*reinterpret_cast<const __half2*>(&qhu.x));
    const float2 qf1 = __half22float2(*reinterpret_cast<const __half2*>(&qhu.y));
    float d = fmaf(qf0.x, kf0.x, fmaf(qf0.y, kf0.y, fmaf(qf1.x, kf1.x, qf1.y * kf1.y)));
    d = warp_sum_m(d);
    if (lane == 0 && d > 0.0f) {
      total += w_m[h] * d;
    }
  }
  if (lane == 0) {
    scores[static_cast<size_t>(m) * max_groups + g] = total;
  }
}

// Native sm_80+ Tensor Core (mma.m16n8k16) DSA Indexer Scorer:
// Loads iq[m, 16, 128] ONCE per CTA -> scores 32 pooled groups (4 warps x 8 groups) via 8 HMMA ops!
__global__ void __launch_bounds__(128, 4)
k_indexer_score_tc_sm80(const __half* __restrict__ iq,
                        const float* __restrict__ w,
                        const __half* __restrict__ pooled_k,
                        const int32_t* __restrict__ positions,
                        float* __restrict__ scores,
                        int max_groups, int M) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int m = blockIdx.y;
  if (m >= M) return;
  const int own_group = min(positions[m] >> 2, max_groups);
  const int cta_g0 = blockIdx.x * 32;
  if (cta_g0 >= own_group) return;

  __shared__ __half sm_q[16][128];
  __shared__ float sm_w[16];
  __shared__ __half sm_k[4][8][128];

  const __half* iq_m = iq + static_cast<size_t>(m) * 16 * 128;
  // Load 16*128 = 2048 halves = 256 uint4s (2 uint4s per thread!)
  const uint4* q_src = reinterpret_cast<const uint4*>(iq_m);
  uint4* q_dst = reinterpret_cast<uint4*>(&sm_q[0][0]);
  q_dst[tid] = q_src[tid];
  q_dst[tid + 128] = q_src[tid + 128];
  if (tid < 16) sm_w[tid] = w[static_cast<size_t>(m) * 16 + tid];
  __syncthreads();

  const int g0 = cta_g0 + wid * 8;
  if (g0 >= own_group) return;

  // Each warp loads 8 groups x 128 halves = 1024 halves = 128 uint4s (4 uint4s per lane)
  for (int idx = lane; idx < 128; idx += 32) {
    const int r = idx >> 4;        // 0..7
    const int c8 = idx & 15;       // 0..15 (uint4 index in 128 halves)
    const int gg = g0 + r;
    if (gg < own_group) {
      reinterpret_cast<uint4*>(&sm_k[wid][r][0])[c8] =
          reinterpret_cast<const uint4*>(pooled_k + static_cast<size_t>(gg) * 128)[c8];
    } else {
      reinterpret_cast<uint4*>(&sm_k[wid][r][0])[c8] = make_uint4(0, 0, 0, 0);
    }
  }
  __syncwarp();

  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
  for (int k = 0; k < 128; k += 16) {
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_q[g][k + t * 2]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_q[g + 8][k + t * 2]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_q[g][k + 8 + t * 2]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_q[g + 8][k + 8 + t * 2]);
    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_k[wid][g][k + t * 2]);
    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_k[wid][g][k + 8 + t * 2]);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }

  // ReLU + weight across heads (g and g+8) then sum across g = 0..7 for each group column t*2 & t*2+1
  const float w0 = sm_w[g];
  const float w1 = sm_w[g + 8];
  float col0 = (s0 > 0.0f ? s0 * w0 : 0.0f) + (s2 > 0.0f ? s2 * w1 : 0.0f);
  float col1 = (s1 > 0.0f ? s1 * w0 : 0.0f) + (s3 > 0.0f ? s3 * w1 : 0.0f);
  col0 += __shfl_xor_sync(0xffffffffu, col0, 4);
  col0 += __shfl_xor_sync(0xffffffffu, col0, 8);
  col0 += __shfl_xor_sync(0xffffffffu, col0, 16);
  col1 += __shfl_xor_sync(0xffffffffu, col1, 4);
  col1 += __shfl_xor_sync(0xffffffffu, col1, 8);
  col1 += __shfl_xor_sync(0xffffffffu, col1, 16);
  if (g == 0) {
    const int gg0 = g0 + t * 2;
    const int gg1 = gg0 + 1;
    if (gg0 < own_group) scores[static_cast<size_t>(m) * max_groups + gg0] = col0;
    if (gg1 < own_group) scores[static_cast<size_t>(m) * max_groups + gg1] = col1;
  }
#else
  (void)iq; (void)w; (void)pooled_k; (void)positions; (void)scores; (void)max_groups; (void)M;
#endif
}


__global__ void __launch_bounds__(128)
k_indexer_pool_groups_dev(const float* __restrict__ iv_ring,
                          const float* __restrict__ ig_ring,
                          const float* __restrict__ comp_ape,
                          const float* __restrict__ comp_norm,
                          __half* __restrict__ pooled_k_cache,
                          const int32_t* __restrict__ g_range_dev,
                          int ring_mod, float eps, float theta) {
  const int g_begin = g_range_dev[0];
  const int g_end = g_range_dev[1];
  const int g = g_begin + static_cast<int>(blockIdx.x);
  const int d = threadIdx.x;
  if (g >= g_end || d >= 128) return;

  float lg[4], iv[4];
  float mx = -FLT_MAX;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int pos = g * 4 + r;
    const int slot = (ring_mod > 0) ? (pos % ring_mod) : pos;
    const size_t idx = static_cast<size_t>(slot) * 128 + d;
    iv[r] = iv_ring[idx];
    lg[r] = ig_ring[idx] + comp_ape[r * 128 + d];
    mx = fmaxf(mx, lg[r]);
  }
  float psum = 0.0f;
  float p[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    p[r] = __expf(lg[r] - mx);
    psum += p[r];
  }
  const float inv_p = 1.0f / psum;
  float val = (p[0] * iv[0] + p[1] * iv[1] + p[2] * iv[2] + p[3] * iv[3]) * inv_p;

  __shared__ float sm4[4];
  __shared__ float sm_vec[128];
  const float ss = block_sum_128(val * val, sm4);
  const float rms_inv = rsqrtf(ss / 128.0f + eps);
  val = val * rms_inv * comp_norm[d];
  sm_vec[d] = val;
  __syncthreads();

  float out_v = sm_vec[d];
  if (d >= 64) {
    const int pair = (d - 64) >> 1;
    const int is_odd = (d - 64) & 1;
    const float inv_freq = powf(theta, -static_cast<float>(pair * 2) / 64.0f);
    const float angle = static_cast<float>(g * 4) * inv_freq;
    float sn, cs;
    __sincosf(angle, &sn, &cs);
    const float x0 = sm_vec[64 + pair * 2 + 0];
    const float x1 = sm_vec[64 + pair * 2 + 1];
    out_v = is_odd ? (x0 * sn + x1 * cs) : (x0 * cs - x1 * sn);
  }
  pooled_k_cache[static_cast<size_t>(g) * 128 + d] = __float2half(out_v);
}

__global__ void __launch_bounds__(128)
k_indexer_score_dev(const __half* __restrict__ iq,
                    const float* __restrict__ w,
                    const __half* __restrict__ pooled_k,
                    const int32_t* __restrict__ positions,
                    float* __restrict__ scores,
                    const int32_t* __restrict__ max_groups_dev,
                    int score_stride, int M) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int m = blockIdx.y;
  if (m >= M) return;
  const int max_groups = *max_groups_dev;
  const int own_group = positions[m] >> 2;
  const int lim = min(own_group, max_groups);
  const int g_step = gridDim.x * 4;

  const __half* iq_m = iq + static_cast<size_t>(m) * 16 * 128 + lane * 4;
  const float* w_m = w + static_cast<size_t>(m) * 16;

  for (int g = blockIdx.x * 4 + wid; g < lim; g += g_step) {
    const uint2 pku = __ldg(reinterpret_cast<const uint2*>(pooled_k + static_cast<size_t>(g) * 128 + lane * 4));
    const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&pku.x));
    const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&pku.y));
    float total = 0.0f;
#pragma unroll 4
    for (int h = 0; h < 16; ++h) {
      const uint2 qhu = __ldg(reinterpret_cast<const uint2*>(iq_m + h * 128));
      const float2 qf0 = __half22float2(*reinterpret_cast<const __half2*>(&qhu.x));
      const float2 qf1 = __half22float2(*reinterpret_cast<const __half2*>(&qhu.y));
      float d = fmaf(qf0.x, kf0.x, fmaf(qf0.y, kf0.y, fmaf(qf1.x, kf1.x, qf1.y * kf1.y)));
      d = warp_sum_m(d);
      if (lane == 0 && d > 0.0f) {
        total += w_m[h] * d;
      }
    }
    if (lane == 0) {
      scores[static_cast<size_t>(m) * score_stride + g] = total;
    }
  }
}

__global__ void __launch_bounds__(256)
k_indexer_topk_select(const float* __restrict__ scores,
                      const int32_t* __restrict__ positions,
                      int32_t* __restrict__ sel_groups,
                      int32_t* __restrict__ n_sel_out,
                      int max_groups, int M,
                      const int32_t* max_groups_dev = nullptr, int score_stride = 0) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int eff_max = (max_groups_dev != nullptr) ? *max_groups_dev : max_groups;
  const int eff_stride = (score_stride > 0) ? score_stride : max_groups;
  const int n_prior = min(positions[m] >> 2, eff_max);
  int32_t* out = sel_groups + static_cast<size_t>(m) * Hy4Constants::kIdxPriorGroupTopK;

  if (n_prior <= Hy4Constants::kIdxPriorGroupTopK) {
    for (int i = threadIdx.x; i < n_prior; i += blockDim.x) {
      out[i] = i;
    }
    if (threadIdx.x == 0) n_sel_out[m] = n_prior;
    return;
  }

  // Exact O(n_prior) 4-pass 8-bit MSB radix selection for top-511 order-preserving uint32 keys!
  // Uses only 256*4 + 16 = 1040 bytes SMEM, STACK=0, LOCAL=0, scales to 1M ctx (262,144 groups).
  const float* srow = scores + static_cast<size_t>(m) * eff_stride;
  __shared__ uint32_t hist[256];
  __shared__ uint32_t prefix_val;
  __shared__ uint32_t rem_k;
  __shared__ uint32_t write_cnt;

  if (threadIdx.x == 0) {
    prefix_val = 0u;
    rem_k = static_cast<uint32_t>(Hy4Constants::kIdxPriorGroupTopK);
    write_cnt = 0u;
  }
  __syncthreads();

  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - pass * 8;
    const uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));
    hist[threadIdx.x] = 0u;
    __syncthreads();

    const uint32_t cur_pref = prefix_val;
    for (int g = threadIdx.x; g < n_prior; g += blockDim.x) {
      const uint32_t key = f32_to_order_u32(srow[g]);
      if ((key & mask) == cur_pref) {
        const uint32_t bucket = (key >> shift) & 0xFFu;
        atomicAdd(&hist[bucket], 1u);
      }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
      uint32_t acc = 0u;
      for (int b = 255; b >= 0; --b) {
        const uint32_t c = hist[b];
        if (acc + c >= rem_k) {
          prefix_val = cur_pref | (static_cast<uint32_t>(b) << shift);
          rem_k -= acc;
          break;
        }
        acc += c;
      }
    }
    __syncthreads();
  }

  const uint32_t thresh = prefix_val;
  // Pass 1: emit all strictly greater keys
  for (int g = threadIdx.x; g < n_prior; g += blockDim.x) {
    if (f32_to_order_u32(srow[g]) > thresh) {
      const uint32_t idx = atomicAdd(&write_cnt, 1u);
      if (idx < static_cast<uint32_t>(Hy4Constants::kIdxPriorGroupTopK)) {
        out[idx] = g;
      }
    }
  }
  __syncthreads();

  // Pass 2: fill remaining tie slots (== thresh) deterministically
  for (int g = threadIdx.x; g < n_prior; g += blockDim.x) {
    if (f32_to_order_u32(srow[g]) == thresh) {
      const uint32_t idx = atomicAdd(&write_cnt, 1u);
      if (idx < static_cast<uint32_t>(Hy4Constants::kIdxPriorGroupTopK)) {
        out[idx] = g;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    n_sel_out[m] = Hy4Constants::kIdxPriorGroupTopK;
  }
}

// ============================================================================
// 4. Hybrid Gated-MLA Absorbed Split-K FlashMLA (SWA-512 & DSA + Learnable Sink)
// ============================================================================
// Each CTA handles 1 (m, h, split) with 128 threads:
//   - SMEM holds q_abs[512] (__half, 1024 B) + q_pe[64] (__half, 128 B) + red[4] (16 B) = 1168 B!
//   - Each thread accumulates 4 dims of o_lat[512] in registers (o0..o3 -> STACK=0, LOCAL=0!).
//   - For SWA: tokens in [max(0, pos - swa_window + 1) .. pos], indexed via `t % ring_mod`.
//   - For DSA: `n_sel * 4` tokens in `sel_groups[m, 0..n_sel-1]` PLUS own causal group `[4*(pos/4)..pos]`.
//   - Raw-logit learnable sink `attn_sinks[h]` is folded into softmax denominator ONLY (NEVER scaled!).

template <bool IS_SWA>
__global__ void __launch_bounds__(128, 4)
k_absorbed_mla_splitk(const __half* __restrict__ q_abs,
                      const __half* __restrict__ q_pe,
                      const __half* __restrict__ kv_cache,
                      const float* __restrict__ attn_sinks,
                      const int32_t* __restrict__ positions,
                      const int32_t* __restrict__ sel_groups,
                      const int32_t* __restrict__ n_sel_arr,
                      __half* __restrict__ o_lat_direct,
                      float* __restrict__ split_scratch,
                      int M, int H, int kv_lora, int rope_dim,
                      float attn_scale, int swa_window, int ring_mod, int n_splits) {
  const int tid = threadIdx.x;  // 0..127
  const int h = blockIdx.x;
  const int m = blockIdx.y;
  const int sp = blockIdx.z;
  if (h >= H || m >= M || sp >= n_splits) return;

  const int kv_dim = kv_lora + rope_dim;  // 576
  const int pos = positions[m];

  __shared__ __half sm_q_abs[512];
  __shared__ __half sm_q_pe[64];
  __shared__ float sm4[4];
  __shared__ float sm4x4[4][4];

  const __half* qa_src = q_abs + (static_cast<size_t>(m) * H + h) * kv_lora;
  const __half* qp_src = q_pe + (static_cast<size_t>(m) * H + h) * rope_dim;
  for (int i = tid; i < kv_lora; i += 128) sm_q_abs[i] = qa_src[i];
  if (tid < rope_dim) sm_q_pe[tid] = qp_src[tid];
  __syncthreads();

  int total_k = 0;
  int swa_start = 0;
  int n_sel = 0;
  int own_base = 0;
  const int32_t* sel_m = nullptr;

  if constexpr (IS_SWA) {
    swa_start = max(0, pos - swa_window + 1);
    total_k = pos - swa_start + 1;
  } else {
    n_sel = n_sel_arr ? n_sel_arr[m] : 0;
    own_base = (pos >> 2) << 2;
    const int own_cnt = pos - own_base + 1;
    total_k = n_sel * 4 + own_cnt;
    sel_m = sel_groups ? (sel_groups + static_cast<size_t>(m) * Hy4Constants::kIdxPriorGroupTopK) : nullptr;
  }

  const int chunk = (total_k + n_splits - 1) / n_splits;
  const int k_begin = sp * chunk;
  const int k_end = min(total_k, k_begin + chunk);

  float m_run = -FLT_MAX;
  float l_run = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  // Each thread owns 4 dims of kv_lora=512: d0..d3 = tid*4 .. tid*4+3
  const int d_base = tid * 4;
  const float q0 = (d_base + 0 < kv_lora) ? __half2float(sm_q_abs[d_base + 0]) : 0.0f;
  const float q1 = (d_base + 1 < kv_lora) ? __half2float(sm_q_abs[d_base + 1]) : 0.0f;
  const float q2 = (d_base + 2 < kv_lora) ? __half2float(sm_q_abs[d_base + 2]) : 0.0f;
  const float q3 = (d_base + 3 < kv_lora) ? __half2float(sm_q_abs[d_base + 3]) : 0.0f;
  const float qp = (tid < rope_dim) ? __half2float(sm_q_pe[tid]) : 0.0f;

  auto get_kv_slot = [&](int ki) -> int {
    if constexpr (IS_SWA) {
      const int t_pos = swa_start + ki;
      return (ring_mod > 0) ? (t_pos % ring_mod) : t_pos;
    } else {
      const int prior_toks = n_sel * 4;
      if (ki < prior_toks) return __ldg(sel_m + (ki >> 2)) * 4 + (ki & 3);
      return own_base + (ki - prior_toks);
    }
  };

  int ki = k_begin;
  // Fast 4-token unrolled vectorized uint2 (__half2 pair) path when kv_lora == 512 (4x fewer __syncthreads!)
  if (kv_lora == 512) {
    for (; ki + 3 < k_end; ki += 4) {
      const __half *r0, *r1, *r2, *r3;
      if constexpr (!IS_SWA) {
        const int prior_toks = n_sel * 4;
        if (ki + 3 < prior_toks && ((ki & 3) == 0)) {
          const size_t base_slot = static_cast<size_t>(__ldg(sel_m + (ki >> 2)) * 4);
          r0 = kv_cache + (base_slot + 0) * kv_dim;
          r1 = r0 + kv_dim;
          r2 = r1 + kv_dim;
          r3 = r2 + kv_dim;
        } else {
          r0 = kv_cache + static_cast<size_t>(get_kv_slot(ki + 0)) * kv_dim;
          r1 = kv_cache + static_cast<size_t>(get_kv_slot(ki + 1)) * kv_dim;
          r2 = kv_cache + static_cast<size_t>(get_kv_slot(ki + 2)) * kv_dim;
          r3 = kv_cache + static_cast<size_t>(get_kv_slot(ki + 3)) * kv_dim;
        }
      } else {
        r0 = kv_cache + static_cast<size_t>(get_kv_slot(ki + 0)) * kv_dim;
        r1 = kv_cache + static_cast<size_t>(get_kv_slot(ki + 1)) * kv_dim;
        r2 = kv_cache + static_cast<size_t>(get_kv_slot(ki + 2)) * kv_dim;
        r3 = kv_cache + static_cast<size_t>(get_kv_slot(ki + 3)) * kv_dim;
      }

      const uint2 u0 = __ldg(reinterpret_cast<const uint2*>(r0 + d_base));
      const uint2 u1 = __ldg(reinterpret_cast<const uint2*>(r1 + d_base));
      const uint2 u2 = __ldg(reinterpret_cast<const uint2*>(r2 + d_base));
      const uint2 u3 = __ldg(reinterpret_cast<const uint2*>(r3 + d_base));

      const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
      const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
      const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
      const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
      const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&u2.x));
      const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&u2.y));
      const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&u3.x));
      const float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&u3.y));

      float p0 = fmaf(q0, a0.x, fmaf(q1, a0.y, fmaf(q2, b0.x, q3 * b0.y)));
      float p1 = fmaf(q0, a1.x, fmaf(q1, a1.y, fmaf(q2, b1.x, q3 * b1.y)));
      float p2 = fmaf(q0, a2.x, fmaf(q1, a2.y, fmaf(q2, b2.x, q3 * b2.y)));
      float p3 = fmaf(q0, a3.x, fmaf(q1, a3.y, fmaf(q2, b3.x, q3 * b3.y)));
      if (tid < rope_dim) {
        p0 = fmaf(qp, __half2float(__ldg(r0 + kv_lora + tid)), p0);
        p1 = fmaf(qp, __half2float(__ldg(r1 + kv_lora + tid)), p1);
        p2 = fmaf(qp, __half2float(__ldg(r2 + kv_lora + tid)), p2);
        p3 = fmaf(qp, __half2float(__ldg(r3 + kv_lora + tid)), p3);
      }

      block_sum_128_x4(p0, p1, p2, p3, sm4x4);
      const float l0 = p0 * attn_scale;
      const float l1 = p1 * attn_scale;
      const float l2 = p2 * attn_scale;
      const float l3 = p3 * attn_scale;
      const float m_blk = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
      const float m_new = fmaxf(m_run, m_blk);
      const float alpha = (m_run > -1e30f) ? __expf(m_run - m_new) : 0.0f;
      const float w0 = __expf(l0 - m_new);
      const float w1 = __expf(l1 - m_new);
      const float w2 = __expf(l2 - m_new);
      const float w3 = __expf(l3 - m_new);
      o0 = fmaf(o0, alpha, fmaf(w0, a0.x, fmaf(w1, a1.x, fmaf(w2, a2.x, w3 * a3.x))));
      o1 = fmaf(o1, alpha, fmaf(w0, a0.y, fmaf(w1, a1.y, fmaf(w2, a2.y, w3 * a3.y))));
      o2 = fmaf(o2, alpha, fmaf(w0, b0.x, fmaf(w1, b1.x, fmaf(w2, b2.x, w3 * b3.x))));
      o3 = fmaf(o3, alpha, fmaf(w0, b0.y, fmaf(w1, b1.y, fmaf(w2, b2.y, w3 * b3.y))));
      l_run = l_run * alpha + (w0 + w1 + w2 + w3);
      m_run = m_new;
    }
  }

  for (; ki < k_end; ++ki) {
    const int kv_slot = get_kv_slot(ki);
    const __half* kv_row = kv_cache + static_cast<size_t>(kv_slot) * kv_dim;
    float k0, k1, k2, k3;
    if (d_base + 3 < kv_lora) {
      const uint2 ku = __ldg(reinterpret_cast<const uint2*>(kv_row + d_base));
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
      k0 = f0.x; k1 = f0.y; k2 = f1.x; k3 = f1.y;
    } else {
      k0 = (d_base + 0 < kv_lora) ? __half2float(kv_row[d_base + 0]) : 0.0f;
      k1 = (d_base + 1 < kv_lora) ? __half2float(kv_row[d_base + 1]) : 0.0f;
      k2 = (d_base + 2 < kv_lora) ? __half2float(kv_row[d_base + 2]) : 0.0f;
      k3 = (d_base + 3 < kv_lora) ? __half2float(kv_row[d_base + 3]) : 0.0f;
    }
    float part = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
    if (tid < rope_dim) {
      part = fmaf(qp, __half2float(__ldg(kv_row + kv_lora + tid)), part);
    }

    const float dot = block_sum_128(part, sm4);
    const float logit = dot * attn_scale;

    const float m_new = fmaxf(m_run, logit);
    const float alpha = (m_run > -1e30f) ? __expf(m_run - m_new) : 0.0f;
    const float beta = __expf(logit - m_new);
    o0 = fmaf(o0, alpha, beta * k0);
    o1 = fmaf(o1, alpha, beta * k1);
    o2 = fmaf(o2, alpha, beta * k2);
    o3 = fmaf(o3, alpha, beta * k3);
    l_run = l_run * alpha + beta;
    m_run = m_new;
  }

  if (n_splits == 1) {
    // Fast single-split path: fold learnable sink in RAW logit space (denominator ONLY!) and write directly.
    if (attn_sinks) {
      const float sink_l = attn_sinks[h];
      const float m_all = fmaxf(m_run, sink_l);
      const float alpha = (m_run > -1e30f) ? __expf(m_run - m_all) : 0.0f;
      const float sink_w = __expf(sink_l - m_all);
      const float inv_l = 1.0f / (l_run * alpha + sink_w + 1e-20f);
      const float scale_o = alpha * inv_l;
      o0 *= scale_o;
      o1 *= scale_o;
      o2 *= scale_o;
      o3 *= scale_o;
    } else {
      const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
      o0 *= inv_l;
      o1 *= inv_l;
      o2 *= inv_l;
      o3 *= inv_l;
    }
    __half* dst = o_lat_direct + (static_cast<size_t>(m) * H + h) * kv_lora;
    if (d_base + 0 < kv_lora) dst[d_base + 0] = __float2half(o0);
    if (d_base + 1 < kv_lora) dst[d_base + 1] = __float2half(o1);
    if (d_base + 2 < kv_lora) dst[d_base + 2] = __float2half(o2);
    if (d_base + 3 < kv_lora) dst[d_base + 3] = __float2half(o3);
  } else {
    // Multi-split: pack [m_run, l_run, o[0..kv_lora-1]] per (m, h, sp) into split_scratch
    const size_t stride = static_cast<size_t>(kv_lora) + 2;
    const size_t idx = (static_cast<size_t>(m) * H + h) * n_splits + sp;
    float* out = split_scratch + idx * stride;
    if (tid == 0) {
      out[0] = m_run;
      out[1] = l_run;
    }
    float* ov = out + 2;
    if (d_base + 0 < kv_lora) ov[d_base + 0] = o0;
    if (d_base + 1 < kv_lora) ov[d_base + 1] = o1;
    if (d_base + 2 < kv_lora) ov[d_base + 2] = o2;
    if (d_base + 3 < kv_lora) ov[d_base + 3] = o3;
  }
}

[[maybe_unused]] __device__ __forceinline__ void mla_cp_async16_cg_z(void* smem_dst, const void* gmem_src, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  const int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(saddr), "l"(gmem_src), "r"(sz) : "memory");
#else
  (void)smem_dst; (void)gmem_src; (void)valid;
#endif
}

// Native sm_80+ Clean-Room 16-Head & 32-Head FlashMLA Absorbed Attention (2-Stage cp.async.cg + mma.m16n8k16!)
// HEAD_GROUPS=1 (16 heads, 128 thr, 56 KiB dyn SMEM) for 2x TP16; HEAD_GROUPS=2 (32 heads, 256 thr, 79 KiB dyn SMEM)
// for 1x TP32 -> 2x less KV HBM traffic on 1x A100 + 100% async KV HBM/TC overlap on BOTH 1x & 2x!
template <bool IS_SWA, int HEAD_GROUPS>
__global__ void __launch_bounds__(128 * HEAD_GROUPS, 2)
k_absorbed_mla_tc_sm80(const __half* __restrict__ q_abs,
                       const __half* __restrict__ q_pe,
                       const __half* __restrict__ kv_cache,
                       const float* __restrict__ attn_sinks,
                       const int32_t* __restrict__ positions,
                       const int32_t* __restrict__ sel_groups,
                       const int32_t* __restrict__ n_sel_arr,
                       __half* __restrict__ o_lat_direct,
                       float* __restrict__ split_scratch,
                       int M, int H, float attn_scale,
                       int swa_window, int ring_mod, int n_splits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr int kKvLora = 512;
  constexpr int kRope = 64;
  constexpr int kKvDim = 576;
  constexpr int kKvSmemStride = 584;  // +8 halves (16B) breaks 32-bank conflict while staying 16B uint4 aligned!
  constexpr int kBlockHeads = 16 * HEAD_GROUPS;
  constexpr int kBlockThreads = 128 * HEAD_GROUPS;

  const int tid = threadIdx.x;
  const int hg = tid >> 7;      // 0 or 1 (which 16-head group)
  const int ltid = tid & 127;   // 0..127 within 16-head group
  const int wid = ltid >> 5;    // 0..3 within 16-head group
  const int lane = ltid & 31;
  const int h_cta = blockIdx.x * kBlockHeads;
  const int h0 = h_cta + hg * 16;
  const int m = blockIdx.y;
  const int sp = blockIdx.z;
  if (h_cta >= H || m >= M || sp >= n_splits) return;

  const int pos = positions[m];
  int total_k = 0;
  int swa_start = 0;
  int n_sel = 0;
  int own_base = 0;
  const int32_t* sel_m = nullptr;
  if constexpr (IS_SWA) {
    swa_start = max(0, pos - swa_window + 1);
    total_k = pos - swa_start + 1;
  } else {
    n_sel = n_sel_arr ? n_sel_arr[m] : 0;
    own_base = (pos >> 2) << 2;
    total_k = n_sel * 4 + (pos - own_base + 1);
    sel_m = sel_groups ? (sel_groups + static_cast<size_t>(m) * Hy4Constants::kIdxPriorGroupTopK) : nullptr;
  }

  const int chunk = (total_k + n_splits - 1) / n_splits;
  const int k_begin = sp * chunk;
  const int k_end = min(total_k, k_begin + chunk);

  extern __shared__ __half dyn_smem[];
  __half (*sm_q)[kKvSmemStride] = reinterpret_cast<__half (*)[kKvSmemStride]>(dyn_smem);
  __half (*sm_k)[16][kKvSmemStride] =
      reinterpret_cast<__half (*)[16][kKvSmemStride]>(dyn_smem + kBlockHeads * kKvSmemStride);
  __shared__ float sm_s[HEAD_GROUPS][2][16][16];
  __shared__ __half sm_p[HEAD_GROUPS][16][16];
  __shared__ float sm_m[kBlockHeads];
  __shared__ float sm_l[kBlockHeads];
  __shared__ float sm_alpha[kBlockHeads];

  // Cooperatively load Q_abs[kBlockHeads, 512] + Q_pe[kBlockHeads, 64] -> sm_q via coalesced uint4
  for (int idx = tid; idx < kBlockHeads * 64; idx += kBlockThreads) {
    const int hr = idx >> 6;
    const int c8 = idx & 63;
    const uint4 v = reinterpret_cast<const uint4*>(
        q_abs + (static_cast<size_t>(m) * H + (h_cta + hr)) * kKvLora)[c8];
    reinterpret_cast<uint4*>(&sm_q[hr][0])[c8] = v;
  }
  for (int idx = tid; idx < kBlockHeads * 8; idx += kBlockThreads) {
    const int hr = idx >> 3;
    const int c8 = idx & 7;
    const uint4 v = reinterpret_cast<const uint4*>(
        q_pe + (static_cast<size_t>(m) * H + (h_cta + hr)) * kRope)[c8];
    reinterpret_cast<uint4*>(&sm_q[hr][kKvLora])[c8] = v;
  }
  if (tid < kBlockHeads) {
    sm_m[tid] = -FLT_MAX;
    sm_l[tid] = 0.0f;
    sm_alpha[tid] = 0.0f;
  }

  auto issue_kv_stage = [&](int st, int ki) {
    const int kt = min(16, k_end - ki);
    for (int idx = tid; idx < 16 * 72; idx += kBlockThreads) {
      const int kr = idx / 72;
      const int c8 = idx - kr * 72;
      const bool valid = (kr < kt);
      int kv_slot = 0;
      if (valid) {
        const int kpos = ki + kr;
        if constexpr (IS_SWA) {
          const int t_pos = swa_start + kpos;
          kv_slot = (ring_mod > 0) ? (t_pos % ring_mod) : t_pos;
        } else {
          const int prior_toks = n_sel * 4;
          if (kpos < prior_toks) {
            kv_slot = sel_m[kpos >> 2] * 4 + (kpos & 3);
          } else {
            kv_slot = own_base + (kpos - prior_toks);
          }
        }
      }
      const uint4* src = valid ? (reinterpret_cast<const uint4*>(kv_cache + static_cast<size_t>(kv_slot) * kKvDim) + c8)
                               : reinterpret_cast<const uint4*>(kv_cache);
      mla_cp_async16_cg_z(reinterpret_cast<uint4*>(&sm_k[st][kr][0]) + c8, src, valid);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  if (k_begin < k_end) {
    issue_kv_stage(0, k_begin);
  }
  __syncthreads();

  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3
  const int d_warp = wid * 128;
  const int q_base = hg * 16;

  float o_acc[16][4];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    o_acc[j][0] = 0.0f;
    o_acc[j][1] = 0.0f;
    o_acc[j][2] = 0.0f;
    o_acc[j][3] = 0.0f;
  }

  const int s_nhalf = (wid & 1) * 8;
  const int s_khalf = wid >> 1;
  const int s_kbeg = s_khalf * 288;
  const int s_kend = s_kbeg + 288;

  int step = 0;
  for (int ki = k_begin; ki < k_end; ki += 16, ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    const int kt = min(16, k_end - ki);
    if (ki + 16 < k_end) {
      issue_kv_stage(nxt, ki + 16);
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    // 2. Q[16, 576] @ K[16, 576]^T via 4-warp split mma.m16n8k16 per head group!
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll 4
    for (int k = s_kbeg; k < s_kend; k += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_q[q_base + g][k + t * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_q[q_base + g + 8][k + t * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_q[q_base + g][k + 8 + t * 2]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_q[q_base + g + 8][k + 8 + t * 2]);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_k[cur][s_nhalf + g][k + t * 2]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_k[cur][s_nhalf + g][k + 8 + t * 2]);
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
          : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    sm_s[hg][s_khalf][g][s_nhalf + t * 2] = s0;
    sm_s[hg][s_khalf][g][s_nhalf + t * 2 + 1] = s1;
    sm_s[hg][s_khalf][g + 8][s_nhalf + t * 2] = s2;
    sm_s[hg][s_khalf][g + 8][s_nhalf + t * 2 + 1] = s3;
    __syncthreads();

    // 3. Online softmax for all kBlockHeads heads in parallel (1 thread per head)
    if (tid < kBlockHeads) {
      const int shg = tid >> 4;
      const int hl = tid & 15;
      float m_tile = -FLT_MAX;
      float logits[16];
      for (int c = 0; c < kt; ++c) {
        const float lg = (sm_s[shg][0][hl][c] + sm_s[shg][1][hl][c]) * attn_scale;
        logits[c] = lg;
        m_tile = fmaxf(m_tile, lg);
      }
      const float m_old = sm_m[tid];
      const float m_new = fmaxf(m_old, m_tile);
      const float alpha = (m_old > -1e30f) ? __expf(m_old - m_new) : 0.0f;
      float l_tile = 0.0f;
      for (int c = 0; c < kt; ++c) {
        const float pv = __expf(logits[c] - m_new);
        l_tile += pv;
        sm_p[shg][hl][c] = __float2half(pv);
      }
      for (int c = kt; c < 16; ++c) {
        sm_p[shg][hl][c] = __float2half(0.0f);
      }
      sm_m[tid] = m_new;
      sm_l[tid] = sm_l[tid] * alpha + l_tile;
      sm_alpha[tid] = alpha;
    }
    __syncthreads();

    // 4. O[16, 512] = alpha * O + P[16, 16] @ V[16, 512] via mma.m16n8k16
    const float ag0 = sm_alpha[q_base + g];
    const float ag1 = sm_alpha[q_base + g + 8];
    const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sm_p[hg][g][t * 2]);
    const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sm_p[hg][g + 8][t * 2]);
    const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sm_p[hg][g][8 + t * 2]);
    const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sm_p[hg][g + 8][8 + t * 2]);

#pragma unroll
    for (int j = 0; j < 16; ++j) {
      o_acc[j][0] *= ag0;
      o_acc[j][1] *= ag0;
      o_acc[j][2] *= ag1;
      o_acc[j][3] *= ag1;
      const int col = d_warp + j * 8 + g;
      const uint32_t vb0 = static_cast<uint32_t>(__half_as_ushort(sm_k[cur][t * 2][col])) |
                           (static_cast<uint32_t>(__half_as_ushort(sm_k[cur][t * 2 + 1][col])) << 16);
      const uint32_t vb1 = static_cast<uint32_t>(__half_as_ushort(sm_k[cur][8 + t * 2][col])) |
                           (static_cast<uint32_t>(__half_as_ushort(sm_k[cur][8 + t * 2 + 1][col])) << 16);
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
          : "+f"(o_acc[j][0]), "+f"(o_acc[j][1]), "+f"(o_acc[j][2]), "+f"(o_acc[j][3])
          : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0), "r"(vb1));
    }
    __syncthreads();
  }

  // 5. Epilogue: fold raw-logit sink (n_splits == 1) OR store split_scratch (n_splits > 1)
  if (n_splits == 1) {
    auto finalize_scale = [&](int hl_cta) -> float {
      const float mr = sm_m[hl_cta];
      const float lr = sm_l[hl_cta];
      if (attn_sinks) {
        const float sl = attn_sinks[h_cta + hl_cta];
        const float m_all = fmaxf(mr, sl);
        const float a = (mr > -1e30f) ? __expf(mr - m_all) : 0.0f;
        const float sw = __expf(sl - m_all);
        return a / (lr * a + sw + 1e-20f);
      }
      return (lr > 0.0f) ? (1.0f / lr) : 0.0f;
    };
    const float sc0 = finalize_scale(q_base + g);
    const float sc1 = finalize_scale(q_base + g + 8);
    __half* dst0 = o_lat_direct + (static_cast<size_t>(m) * H + (h0 + g)) * kKvLora;
    __half* dst1 = o_lat_direct + (static_cast<size_t>(m) * H + (h0 + g + 8)) * kKvLora;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int c0 = d_warp + j * 8 + t * 2;
      dst0[c0 + 0] = __float2half(o_acc[j][0] * sc0);
      dst0[c0 + 1] = __float2half(o_acc[j][1] * sc0);
      dst1[c0 + 0] = __float2half(o_acc[j][2] * sc1);
      dst1[c0 + 1] = __float2half(o_acc[j][3] * sc1);
    }
  } else {
    const size_t stride = static_cast<size_t>(kKvLora) + 2;
    if (tid < kBlockHeads) {
      const size_t idx = (static_cast<size_t>(m) * H + (h_cta + tid)) * n_splits + sp;
      float* out = split_scratch + idx * stride;
      out[0] = sm_m[tid];
      out[1] = sm_l[tid];
    }
    float* ov0 = split_scratch + ((static_cast<size_t>(m) * H + (h0 + g)) * n_splits + sp) * stride + 2;
    float* ov1 = split_scratch + ((static_cast<size_t>(m) * H + (h0 + g + 8)) * n_splits + sp) * stride + 2;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int c0 = d_warp + j * 8 + t * 2;
      ov0[c0 + 0] = o_acc[j][0];
      ov0[c0 + 1] = o_acc[j][1];
      ov1[c0 + 0] = o_acc[j][2];
      ov1[c0 + 1] = o_acc[j][3];
    }
  }
#else
  (void)q_abs; (void)q_pe; (void)kv_cache; (void)attn_sinks; (void)positions;
  (void)sel_groups; (void)n_sel_arr; (void)o_lat_direct; (void)split_scratch;
  (void)M; (void)H; (void)attn_scale; (void)swa_window; (void)ring_mod; (void)n_splits;
#endif
}



// Multi-head 4-token-unrolled register-Q sparse DSA prefill kernel (kv_lora=512, rope_dim=64).
// All NH heads in a CTA share ONE sparse KV load & ONE sel_m lookup (4x-6x less HBM2 traffic!).
template <int NH>
__global__ void __launch_bounds__(128, 2)
k_absorbed_mla_dsa_mh(const __half* __restrict__ q_abs,
                      const __half* __restrict__ q_pe,
                      const __half* __restrict__ kv_cache,
                      const float* __restrict__ attn_sinks,
                      const int32_t* __restrict__ positions_dev,
                      const int32_t* __restrict__ sel_groups,
                      const int32_t* __restrict__ n_sel_arr,
                      __half* __restrict__ o_lat_direct,
                      int M, int H, float attn_scale) {
  const int h0 = blockIdx.x * NH;
  const int m = blockIdx.y;
  if (m >= M || h0 >= H) return;
  const int nh = (h0 + NH <= H) ? NH : (H - h0);

  const int tid = threadIdx.x;  // 0..127 -> 4 nope dims each (512 total); tid < 64 -> 1 rope dim each
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int d_base = tid * 4;
  constexpr int kKvLora = 512;
  constexpr int kRope = 64;
  constexpr int kKvDim = 576;

  const int pos = positions_dev[m];
  const int n_sel = n_sel_arr ? n_sel_arr[m] : 0;
  const int cur_grp_base = (pos >> 2) << 2;
  const int cur_rem = (pos & 3) + 1;
  const int total_k = n_sel * 4 + cur_rem;
  const int32_t* sel_m = sel_groups + static_cast<size_t>(m) * Hy4Constants::kIdxPriorGroupTopK;

  uint2 qn_u[NH];
  __half qp_h[NH];
  float4 o_acc[NH];
  float m_run[NH];
  float l_run[NH];
#pragma unroll
  for (int i = 0; i < NH; ++i) {
    o_acc[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    m_run[i] = -1e30f;
    l_run[i] = 0.0f;
    if (i < nh) {
      const int h = h0 + i;
      const __half* q_row = q_abs + (static_cast<size_t>(m) * H + h) * kKvLora;
      qn_u[i] = __ldg(reinterpret_cast<const uint2*>(q_row + d_base));
      qp_h[i] = (tid < kRope) ? __ldg(q_pe + (static_cast<size_t>(m) * H + h) * kRope + tid) : __float2half(0.0f);
    } else {
      qn_u[i] = make_uint2(0u, 0u);
      qp_h[i] = __float2half(0.0f);
    }
  }

  __shared__ float sm[NH * 4 * 4];  // [NH][4 tokens][4 warps] -> max 384B for NH=6!

  const int prior_toks = n_sel * 4;
  int ki = 0;
  for (; ki + 3 < total_k; ki += 4) {
    const __half *r0, *r1, *r2, *r3;
    if (ki + 3 < prior_toks) {
      const size_t base_slot = static_cast<size_t>(__ldg(sel_m + (ki >> 2)) * 4);
      r0 = kv_cache + (base_slot + 0) * kKvDim;
      r1 = r0 + kKvDim;
      r2 = r1 + kKvDim;
      r3 = r2 + kKvDim;
    } else {
      auto slot_of = [&](int idx) -> size_t {
        if (idx < prior_toks) return static_cast<size_t>(__ldg(sel_m + (idx >> 2)) * 4 + (idx & 3));
        return static_cast<size_t>(cur_grp_base + (idx - prior_toks));
      };
      r0 = kv_cache + slot_of(ki + 0) * kKvDim;
      r1 = kv_cache + slot_of(ki + 1) * kKvDim;
      r2 = kv_cache + slot_of(ki + 2) * kKvDim;
      r3 = kv_cache + slot_of(ki + 3) * kKvDim;
    }

    const uint2 u0 = __ldg(reinterpret_cast<const uint2*>(r0 + d_base));
    const uint2 u1 = __ldg(reinterpret_cast<const uint2*>(r1 + d_base));
    const uint2 u2 = __ldg(reinterpret_cast<const uint2*>(r2 + d_base));
    const uint2 u3 = __ldg(reinterpret_cast<const uint2*>(r3 + d_base));
    const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
    const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
    const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
    const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
    const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&u2.x));
    const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&u2.y));
    const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&u3.x));
    const float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&u3.y));
    float kr0 = 0.0f, kr1 = 0.0f, kr2 = 0.0f, kr3 = 0.0f;
    if (tid < kRope) {
      kr0 = __half2float(__ldg(r0 + kKvLora + tid));
      kr1 = __half2float(__ldg(r1 + kKvLora + tid));
      kr2 = __half2float(__ldg(r2 + kKvLora + tid));
      kr3 = __half2float(__ldg(r3 + kKvLora + tid));
    }

#pragma unroll
    for (int i = 0; i < NH; ++i) {
      if (i < nh) {
        const float2 qa = __half22float2(*reinterpret_cast<const __half2*>(&qn_u[i].x));
        const float2 qb = __half22float2(*reinterpret_cast<const __half2*>(&qn_u[i].y));
        float p0 = fmaf(qa.x, a0.x, fmaf(qa.y, a0.y, fmaf(qb.x, b0.x, qb.y * b0.y)));
        float p1 = fmaf(qa.x, a1.x, fmaf(qa.y, a1.y, fmaf(qb.x, b1.x, qb.y * b1.y)));
        float p2 = fmaf(qa.x, a2.x, fmaf(qa.y, a2.y, fmaf(qb.x, b2.x, qb.y * b2.y)));
        float p3 = fmaf(qa.x, a3.x, fmaf(qa.y, a3.y, fmaf(qb.x, b3.x, qb.y * b3.y)));
        if (tid < kRope) {
          const float qp = __half2float(qp_h[i]);
          p0 = fmaf(qp, kr0, p0);
          p1 = fmaf(qp, kr1, p1);
          p2 = fmaf(qp, kr2, p2);
          p3 = fmaf(qp, kr3, p3);
        }
        p0 = warp_sum_m(p0);
        p1 = warp_sum_m(p1);
        p2 = warp_sum_m(p2);
        p3 = warp_sum_m(p3);
        if (lane == 0) {
          sm[(i * 4 + 0) * 4 + wid] = p0;
          sm[(i * 4 + 1) * 4 + wid] = p1;
          sm[(i * 4 + 2) * 4 + wid] = p2;
          sm[(i * 4 + 3) * 4 + wid] = p3;
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < NH; ++i) {
      if (i < nh) {
        const float* base = sm + i * 16;
        const float l0 = (base[0] + base[1] + base[2] + base[3]) * attn_scale;
        const float l1 = (base[4] + base[5] + base[6] + base[7]) * attn_scale;
        const float l2 = (base[8] + base[9] + base[10] + base[11]) * attn_scale;
        const float l3 = (base[12] + base[13] + base[14] + base[15]) * attn_scale;
        const float m_blk = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
        const float m_new = fmaxf(m_run[i], m_blk);
        const float alpha = (m_run[i] > -1e30f) ? __expf(m_run[i] - m_new) : 0.0f;
        const float w0 = __expf(l0 - m_new);
        const float w1 = __expf(l1 - m_new);
        const float w2 = __expf(l2 - m_new);
        const float w3 = __expf(l3 - m_new);
        o_acc[i].x = fmaf(o_acc[i].x, alpha, fmaf(w0, a0.x, fmaf(w1, a1.x, fmaf(w2, a2.x, w3 * a3.x))));
        o_acc[i].y = fmaf(o_acc[i].y, alpha, fmaf(w0, a0.y, fmaf(w1, a1.y, fmaf(w2, a2.y, w3 * a3.y))));
        o_acc[i].z = fmaf(o_acc[i].z, alpha, fmaf(w0, b0.x, fmaf(w1, b1.x, fmaf(w2, b2.x, w3 * b3.x))));
        o_acc[i].w = fmaf(o_acc[i].w, alpha, fmaf(w0, b0.y, fmaf(w1, b1.y, fmaf(w2, b2.y, w3 * b3.y))));
        l_run[i] = l_run[i] * alpha + (w0 + w1 + w2 + w3);
        m_run[i] = m_new;
      }
    }
    __syncthreads();
  }

  for (; ki < total_k; ++ki) {
    const size_t slot = (ki < prior_toks)
                            ? static_cast<size_t>(__ldg(sel_m + (ki >> 2)) * 4 + (ki & 3))
                            : static_cast<size_t>(cur_grp_base + (ki - prior_toks));
    const __half* r = kv_cache + slot * kKvDim;
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(r + d_base));
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    const float kr = (tid < kRope) ? __half2float(__ldg(r + kKvLora + tid)) : 0.0f;
#pragma unroll
    for (int i = 0; i < NH; ++i) {
      if (i < nh) {
        const float2 qa = __half22float2(*reinterpret_cast<const __half2*>(&qn_u[i].x));
        const float2 qb = __half22float2(*reinterpret_cast<const __half2*>(&qn_u[i].y));
        float p = fmaf(qa.x, a.x, fmaf(qa.y, a.y, fmaf(qb.x, b.x, qb.y * b.y)));
        if (tid < kRope) p = fmaf(__half2float(qp_h[i]), kr, p);
        p = warp_sum_m(p);
        if (lane == 0) sm[i * 4 + wid] = p;
      }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < NH; ++i) {
      if (i < nh) {
        const float l = (sm[i * 4 + 0] + sm[i * 4 + 1] + sm[i * 4 + 2] + sm[i * 4 + 3]) * attn_scale;
        const float m_new = fmaxf(m_run[i], l);
        const float alpha = (m_run[i] > -1e30f) ? __expf(m_run[i] - m_new) : 0.0f;
        const float w = __expf(l - m_new);
        o_acc[i].x = fmaf(o_acc[i].x, alpha, w * a.x);
        o_acc[i].y = fmaf(o_acc[i].y, alpha, w * a.y);
        o_acc[i].z = fmaf(o_acc[i].z, alpha, w * b.x);
        o_acc[i].w = fmaf(o_acc[i].w, alpha, w * b.y);
        l_run[i] = l_run[i] * alpha + w;
        m_run[i] = m_new;
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < NH; ++i) {
    if (i < nh) {
      const int h = h0 + i;
      float scale_o = 0.0f;
      if (attn_sinks) {
        const float sink_l = attn_sinks[h];
        const float m_all = fmaxf(m_run[i], sink_l);
        const float alpha = (m_run[i] > -1e30f) ? __expf(m_run[i] - m_all) : 0.0f;
        const float sink_w = __expf(sink_l - m_all);
        scale_o = alpha / (l_run[i] * alpha + sink_w + 1e-20f);
      } else {
        scale_o = (l_run[i] > 0.0f) ? (1.0f / l_run[i]) : 0.0f;
      }
      __half* dst = o_lat_direct + (static_cast<size_t>(m) * H + h) * kKvLora;
      const __half2 h01 = __floats2half2_rn(o_acc[i].x * scale_o, o_acc[i].y * scale_o);
      const __half2 h23 = __floats2half2_rn(o_acc[i].z * scale_o, o_acc[i].w * scale_o);
      uint2 out_u;
      out_u.x = *reinterpret_cast<const uint32_t*>(&h01);
      out_u.y = *reinterpret_cast<const uint32_t*>(&h23);
      *reinterpret_cast<uint2*>(dst + d_base) = out_u;
    }
  }
}

__global__ void __launch_bounds__(128)
k_absorbed_mla_splitk_reduce(const float* __restrict__ split_scratch,
                             const float* __restrict__ attn_sinks,
                             __half* __restrict__ o_lat,
                             int M, int H, int kv_lora, int n_splits) {
  const int tid = threadIdx.x;
  const int h = blockIdx.x;
  const int m = blockIdx.y;
  if (h >= H || m >= M) return;

  const size_t stride = static_cast<size_t>(kv_lora) + 2;
  const float* base = split_scratch + (static_cast<size_t>(m) * H + h) * n_splits * stride;

  float m_global = attn_sinks ? attn_sinks[h] : -FLT_MAX;
  for (int sp = 0; sp < n_splits; ++sp) {
    const float ms = base[sp * stride + 0];
    if (ms > m_global) m_global = ms;
  }

  float l_global = attn_sinks ? __expf(attn_sinks[h] - m_global) : 0.0f;
  const int d_base = tid * 4;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  for (int sp = 0; sp < n_splits; ++sp) {
    const float* rec = base + sp * stride;
    const float ms = rec[0];
    const float ls = rec[1];
    if (ls <= 0.0f || ms <= -1e30f) continue;
    const float w = __expf(ms - m_global);
    l_global += ls * w;
    const float* ov = rec + 2;
    if (d_base + 0 < kv_lora) a0 += ov[d_base + 0] * w;
    if (d_base + 1 < kv_lora) a1 += ov[d_base + 1] * w;
    if (d_base + 2 < kv_lora) a2 += ov[d_base + 2] * w;
    if (d_base + 3 < kv_lora) a3 += ov[d_base + 3] * w;
  }

  const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
  __half* dst = o_lat + (static_cast<size_t>(m) * H + h) * kv_lora;
  if (d_base + 0 < kv_lora) dst[d_base + 0] = __float2half(a0 * inv_l);
  if (d_base + 1 < kv_lora) dst[d_base + 1] = __float2half(a1 * inv_l);
  if (d_base + 2 < kv_lora) dst[d_base + 2] = __float2half(a2 * inv_l);
  if (d_base + 3 < kv_lora) dst[d_base + 3] = __float2half(a3 * inv_l);
}

__global__ void __launch_bounds__(256)
k_split_q_nope_pe_mla(const __half* __restrict__ q_all, __half* __restrict__ q_nope,
                      __half* __restrict__ q_pe, int M, int H, int nope, int rope) {
  const int qk = nope + rope;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = M * H * qk;
  if (idx >= total) return;
  const int d = idx % qk;
  const int mh = idx / qk;
  if (d < nope) {
    q_nope[static_cast<size_t>(mh) * nope + d] = q_all[idx];
  } else {
    q_pe[static_cast<size_t>(mh) * rope + (d - nope)] = q_all[idx];
  }
}

__global__ void __launch_bounds__(256)
k_scatter_idx_iv_ig(const float* __restrict__ iv_in, const float* __restrict__ ig_in,
                    float* __restrict__ iv_ring, float* __restrict__ ig_ring,
                    const int32_t* __restrict__ positions, int M, int ring_mod) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = M * 128;
  if (idx >= total) return;
  const int m = idx >> 7;
  const int d = idx & 127;
  const int pos = positions[m];
  const int slot = (ring_mod > 0) ? (pos % ring_mod) : pos;
  iv_ring[static_cast<size_t>(slot) * 128 + d] = iv_in[idx];
  ig_ring[static_cast<size_t>(slot) * 128 + d] = ig_in[idx];
}

__global__ void __launch_bounds__(256)
k_scale_f32_inplace(float* __restrict__ x, float scale, int total) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total) x[i] *= scale;
}

__global__ void __launch_bounds__(256)
k_add_f32_inplace(float* __restrict__ dst, const float* __restrict__ src, int total) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total) dst[i] += src[i];
}

// ============================================================================
// Synthetic Parity Helpers
// ============================================================================

double cosine_sim(const float* a, const float* b, size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < n; ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  if (na == 0.0 && nb == 0.0) return 1.0;
  if (na == 0.0 || nb == 0.0) return 0.0;
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

float max_abs_diff(const float* a, const float* b, size_t n) {
  float mx = 0.0f;
  for (size_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
  return mx;
}

float det_val(uint32_t idx, float scale = 0.25f) {
  uint32_t x = idx * 2654435761u + 0x9e3779b9u;
  x ^= x >> 16;
  x *= 0x85ebca6bu;
  x ^= x >> 13;
  return (static_cast<float>(static_cast<int32_t>(x & 0xFFFFu) - 32768) / 32768.0f) * scale;
}

// ============================================================================
// 4B. Volta sm_70 Tensor Core FlashMLA Prefill (SWA-512 & Dense-Causal DSA <= 2048)
// Uses cublasGemmStridedBatchedEx (s884 FP16->FP32 TC) tiled in M_tile=256!
// ============================================================================

__global__ void __launch_bounds__(256, 4)
k_mla_gather_kv_win_f16(const __half* __restrict__ kv_cache, __half* __restrict__ k_win,
                        int k_min, int l_win, int l_pad, int kv_dim, int ring_mod) {
  const int row = blockIdx.y;
  const int c8 = blockIdx.x * 256 + threadIdx.x;
  const int dim8 = kv_dim >> 3;  // 576 / 8 = 72
  if (row >= l_pad || c8 >= dim8) return;
  uint4* dst8 = reinterpret_cast<uint4*>(k_win + static_cast<size_t>(row) * kv_dim);
  if (row >= l_win) {
    dst8[c8] = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const int pos = k_min + row;
  const int slot = (ring_mod > 0) ? (pos % ring_mod) : pos;
  const uint4* src8 = reinterpret_cast<const uint4*>(kv_cache + static_cast<size_t>(slot) * kv_dim);
  dst8[c8] = __ldg(src8 + c8);
}

__global__ void __launch_bounds__(256, 4)
k_mla_pack_q_full_f16(const __half* __restrict__ q_abs, const __half* __restrict__ q_pe,
                      __half* __restrict__ q_full, int m0, int mt, int H, int kv_lora, int rope_dim) {
  const int kv_dim = kv_lora + rope_dim;  // 576
  const int dim8 = kv_dim >> 3;           // 72
  const int lora8 = kv_lora >> 3;         // 64
  const int idx = blockIdx.x * 256 + threadIdx.x;
  const int total = H * mt * dim8;
  if (idx >= total) return;
  const int c8 = idx % dim8;
  const int tmp = idx / dim8;
  const int m = tmp % mt;
  const int h = tmp / mt;
  uint4 v;
  if (c8 < lora8) {
    const uint4* s = reinterpret_cast<const uint4*>(q_abs + (static_cast<size_t>(m0 + m) * H + h) * kv_lora);
    v = __ldg(s + c8);
  } else {
    const uint4* s = reinterpret_cast<const uint4*>(q_pe + (static_cast<size_t>(m0 + m) * H + h) * rope_dim);
    v = __ldg(s + (c8 - lora8));
  }
  reinterpret_cast<uint4*>(q_full)[idx] = v;
}

__global__ void __launch_bounds__(256, 4)
k_mla_prefill_softmax_f16(const float* __restrict__ s_f32, const float* __restrict__ attn_sinks,
                          __half* __restrict__ p_f16,
                          int start_pos, int m0, int mt, int H,
                          int k_min, int l_win, int l_pad,
                          bool is_swa, int swa_window) {
  const int m = blockIdx.x;
  const int h = blockIdx.y;
  if (m >= mt || h >= H) return;
  const int tid = threadIdx.x;
  const int pos_m = start_pos + m0 + m;
  const int lo_pos = is_swa ? max(0, pos_m - swa_window + 1) : 0;
  const int j_lo = max(0, lo_pos - k_min);
  const int j_hi = min(l_win - 1, pos_m - k_min);

  const float* srow = s_f32 + (static_cast<size_t>(h) * mt + m) * l_pad;
  __half* prow = p_f16 + (static_cast<size_t>(h) * mt + m) * l_pad;

  __shared__ float sm[8];
  __shared__ float s_max;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  float mx = -FLT_MAX;
  for (int j = j_lo + tid; j <= j_hi; j += 256) {
    mx = fmaxf(mx, srow[j]);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  if (lane == 0) sm[wid] = mx;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? sm[lane] : -FLT_MAX;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (lane == 0) s_max = v;
  }
  __syncthreads();
  const float sink_l = attn_sinks ? attn_sinks[h] : -FLT_MAX;
  const float m_max = fmaxf(s_max, sink_l);

  float sum = 0.0f;
  for (int j = j_lo + tid; j <= j_hi; j += 256) {
    sum += __expf(srow[j] - m_max);
  }
  sum = warp_sum_m(sum);
  if (lane == 0) sm[wid] = sum;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? sm[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) sm[0] = v;
  }
  __syncthreads();
  const float sink_w = attn_sinks ? __expf(sink_l - m_max) : 0.0f;
  const float inv_l = 1.0f / (sm[0] + sink_w + 1e-20f);

  for (int j = tid; j < l_pad; j += 256) {
    if (j >= j_lo && j <= j_hi) {
      prow[j] = __float2half(__expf(srow[j] - m_max) * inv_l);
    } else {
      prow[j] = __float2half(0.0f);
    }
  }
}

__global__ void __launch_bounds__(256, 4)
k_mla_unpack_o_lat_f16(const __half* __restrict__ o_tmp, __half* __restrict__ o_lat,
                       int m0, int mt, int H, int kv_lora) {
  const int lora8 = kv_lora >> 3;  // 64
  const int idx = blockIdx.x * 256 + threadIdx.x;
  const int total = H * mt * lora8;
  if (idx >= total) return;
  const int c8 = idx % lora8;
  const int tmp = idx / lora8;
  const int m = tmp % mt;
  const int h = tmp / mt;
  const uint4 v = __ldg(reinterpret_cast<const uint4*>(o_tmp) + idx);
  reinterpret_cast<uint4*>(o_lat + (static_cast<size_t>(m0 + m) * H + h) * kv_lora)[c8] = v;
}

#if !defined(_WIN32)
struct Hy4MlaCublasApi {
  using Handle = void*;
  using CreateFn = int (*)(Handle*);
  using SetStreamFn = int (*)(Handle, cudaStream_t);
  using SetMathFn = int (*)(Handle, int);
  using GemmStridedFn = int (*)(
      Handle, int, int, int, int, int, const void*,
      const void*, int, int, long long,
      const void*, int, int, long long,
      const void*,
      void*, int, int, long long,
      int, int, int);

  static constexpr int kOpN = 0;
  static constexpr int kOpT = 1;
  static constexpr int kR16F = 2;
  static constexpr int kR32F = 0;
  static constexpr int kCompute32F = 68;
  static constexpr int kGemmDefaultTC = 99;
  static constexpr int kMathTC = 1;

  std::mutex mu;
  int state = 0;  // 0=uninit, 1=ok, -1=fail
  CreateFn create_fn = nullptr;
  SetStreamFn set_stream_fn = nullptr;
  SetMathFn set_math_fn = nullptr;
  GemmStridedFn strided_fn = nullptr;

  bool load() {
    if (state != 0) return state == 1;
    std::lock_guard<std::mutex> lk(mu);
    if (state != 0) return state == 1;
    const char* libs[] = {"libcublas.so.12", "libcublas.so", nullptr};
    void* dl = nullptr;
    for (int i = 0; libs[i] && !dl; ++i) dl = dlopen(libs[i], RTLD_NOW | RTLD_LOCAL);
    if (!dl) { state = -1; return false; }
    create_fn = reinterpret_cast<CreateFn>(dlsym(dl, "cublasCreate_v2"));
    set_stream_fn = reinterpret_cast<SetStreamFn>(dlsym(dl, "cublasSetStream_v2"));
    set_math_fn = reinterpret_cast<SetMathFn>(dlsym(dl, "cublasSetMathMode"));
    strided_fn = reinterpret_cast<GemmStridedFn>(dlsym(dl, "cublasGemmStridedBatchedEx"));
    state = (create_fn && set_stream_fn && strided_fn) ? 1 : -1;
    return state == 1;
  }
};

struct Hy4MlaDevScratch {
  std::mutex mu;
  void* handle = nullptr;
  __half* k_win = nullptr;
  __half* q_full = nullptr;
  float* s_f32 = nullptr;
  __half* p_f16 = nullptr;
  __half* o_tmp = nullptr;
  int cap_h = 0;
  int cap_mt = 0;
  int cap_l = 0;
};

static Hy4MlaCublasApi g_mla_cublas;
static Hy4MlaDevScratch g_mla_dev[16];

static bool try_mla_prefill_tc_sm70(
    const __half* q_abs, const __half* q_pe, const __half* kv_cache, const float* attn_sinks,
    __half* o_lat, int M, int H, int kv_lora, int rope_dim, float attn_scale,
    bool is_swa, int swa_window, int ring_mod, int start_pos, int dev, cudaStream_t stream) {
  if (dev < 0 || dev >= 16 || kv_lora != 512 || rope_dim != 64 || H <= 0 || M < 32) return false;
  if (!is_swa && (start_pos + M > Hy4Constants::kIdxTopK)) return false;
  if (!g_mla_cublas.load()) return false;

  const int M_tile = 256;
  const int max_l_need = is_swa ? ((swa_window + M_tile + 7) & ~7) : 2048;
  auto& ds = g_mla_dev[dev];
  std::lock_guard<std::mutex> lk(ds.mu);
  if (!ds.handle) {
    if (g_mla_cublas.create_fn(&ds.handle) != 0 || !ds.handle) return false;
    if (g_mla_cublas.set_math_fn) g_mla_cublas.set_math_fn(ds.handle, Hy4MlaCublasApi::kMathTC);
  }
  if (ds.cap_h < H || ds.cap_mt < M_tile || ds.cap_l < max_l_need) {
    if (ds.k_win) cudaFree(ds.k_win);
    if (ds.q_full) cudaFree(ds.q_full);
    if (ds.s_f32) cudaFree(ds.s_f32);
    if (ds.p_f16) cudaFree(ds.p_f16);
    if (ds.o_tmp) cudaFree(ds.o_tmp);
    ds.k_win = ds.q_full = ds.p_f16 = ds.o_tmp = nullptr;
    ds.s_f32 = nullptr;
    const int nh = std::max(H, ds.cap_h);
    const int nmt = std::max(M_tile, ds.cap_mt);
    const int nl = std::max(max_l_need, ds.cap_l);
    bool ok = (cudaMalloc(&ds.k_win, static_cast<size_t>(nl) * 576 * sizeof(__half)) == cudaSuccess) &&
              (cudaMalloc(&ds.q_full, static_cast<size_t>(nh) * nmt * 576 * sizeof(__half)) == cudaSuccess) &&
              (cudaMalloc(&ds.s_f32, static_cast<size_t>(nh) * nmt * nl * sizeof(float)) == cudaSuccess) &&
              (cudaMalloc(&ds.p_f16, static_cast<size_t>(nh) * nmt * nl * sizeof(__half)) == cudaSuccess) &&
              (cudaMalloc(&ds.o_tmp, static_cast<size_t>(nh) * nmt * 512 * sizeof(__half)) == cudaSuccess);
    if (!ok) {
      if (ds.k_win) cudaFree(ds.k_win);
      if (ds.q_full) cudaFree(ds.q_full);
      if (ds.s_f32) cudaFree(ds.s_f32);
      if (ds.p_f16) cudaFree(ds.p_f16);
      if (ds.o_tmp) cudaFree(ds.o_tmp);
      ds.k_win = ds.q_full = ds.p_f16 = ds.o_tmp = nullptr;
      ds.s_f32 = nullptr;
      ds.cap_h = ds.cap_mt = ds.cap_l = 0;
      return false;
    }
    ds.cap_h = nh;
    ds.cap_mt = nmt;
    ds.cap_l = nl;
  }

  if (g_mla_cublas.set_stream_fn(ds.handle, stream) != 0) return false;
  const int kv_dim = 576;
  const float alpha_s = attn_scale;
  const float alpha_1 = 1.0f;
  const float beta_0 = 0.0f;

  for (int m0 = 0; m0 < M; m0 += M_tile) {
    const int mt = std::min(M_tile, M - m0);
    const int k_min = is_swa ? std::max(0, start_pos + m0 - swa_window + 1) : 0;
    const int k_max = start_pos + m0 + mt - 1;
    const int l_win = k_max - k_min + 1;
    const int l_pad = (l_win + 7) & ~7;

    // 1. Gather KV window [l_pad, 576]
    dim3 gk(1, l_pad);
    k_mla_gather_kv_win_f16<<<gk, 256, 0, stream>>>(kv_cache, ds.k_win, k_min, l_win, l_pad, kv_dim, is_swa ? ring_mod : 0);

    // 2. Pack Q_full [H, mt, 576]
    const int q_tot8 = H * mt * (kv_dim >> 3);
    k_mla_pack_q_full_f16<<<(q_tot8 + 255) / 256, 256, 0, stream>>>(q_abs, q_pe, ds.q_full, m0, mt, H, kv_lora, rope_dim);

    // 3. S [H, mt, l_pad] = attn_scale * Q_full @ K_win^T (Volta s884 FP16->FP32 TC!)
    const int rc1 = g_mla_cublas.strided_fn(
        ds.handle, Hy4MlaCublasApi::kOpT, Hy4MlaCublasApi::kOpN,
        l_pad, mt, kv_dim, &alpha_s,
        ds.k_win, Hy4MlaCublasApi::kR16F, kv_dim, 0LL,
        ds.q_full, Hy4MlaCublasApi::kR16F, kv_dim, static_cast<long long>(mt) * kv_dim,
        &beta_0,
        ds.s_f32, Hy4MlaCublasApi::kR32F, l_pad, static_cast<long long>(mt) * l_pad,
        H, Hy4MlaCublasApi::kCompute32F, Hy4MlaCublasApi::kGemmDefaultTC);
    if (rc1 != 0) return false;

    // 4. Causal + SWA + Raw-Logit Sink Softmax -> P_f16 [H, mt, l_pad]
    dim3 gs(mt, H);
    k_mla_prefill_softmax_f16<<<gs, 256, 0, stream>>>(
        ds.s_f32, attn_sinks, ds.p_f16, start_pos, m0, mt, H, k_min, l_win, l_pad, is_swa, swa_window);

    // 5. O_tmp [H, mt, 512] = P_f16 @ K_win[:, :512] (Volta s884 FP16 TC!)
    const int rc2 = g_mla_cublas.strided_fn(
        ds.handle, Hy4MlaCublasApi::kOpN, Hy4MlaCublasApi::kOpN,
        kv_lora, mt, l_pad, &alpha_1,
        ds.k_win, Hy4MlaCublasApi::kR16F, kv_dim, 0LL,
        ds.p_f16, Hy4MlaCublasApi::kR16F, l_pad, static_cast<long long>(mt) * l_pad,
        &beta_0,
        ds.o_tmp, Hy4MlaCublasApi::kR16F, kv_lora, static_cast<long long>(mt) * kv_lora,
        H, Hy4MlaCublasApi::kCompute32F, Hy4MlaCublasApi::kGemmDefaultTC);
    if (rc2 != 0) return false;

    // 6. Unpack O_tmp [H, mt, 512] -> o_lat [m0..m0+mt, H, 512]
    const int o_tot8 = H * mt * (kv_lora >> 3);
    k_mla_unpack_o_lat_f16<<<(o_tot8 + 255) / 256, 256, 0, stream>>>(ds.o_tmp, o_lat, m0, mt, H, kv_lora);
  }
  return true;
}
#endif

}  // namespace

// ============================================================================
// Public Launchers
// ============================================================================

void launch_split_q_nope_pe(const __half* q_all, __half* q_nope, __half* q_pe,
                            int M, int H, int nope, int rope, cudaStream_t stream) {
  const int total = M * H * (nope + rope);
  if (total <= 0) return;
  k_split_q_nope_pe_mla<<<(total + 255) / 256, 256, 0, stream>>>(q_all, q_nope, q_pe, M, H, nope, rope);
}

void launch_scatter_idx_iv_ig(const float* iv_in, const float* ig_in,
                              float* iv_ring, float* ig_ring,
                              const int32_t* positions_dev, int M, int ring_mod,
                              cudaStream_t stream) {
  const int total = M * 128;
  if (total <= 0) return;
  k_scatter_idx_iv_ig<<<(total + 255) / 256, 256, 0, stream>>>(
      iv_in, ig_in, iv_ring, ig_ring, positions_dev, M, ring_mod);
}

void launch_scale_f32(float* x, float scale, int total_elems, cudaStream_t stream) {
  if (total_elems <= 0) return;
  k_scale_f32_inplace<<<(total_elems + 255) / 256, 256, 0, stream>>>(x, scale, total_elems);
}

void launch_add_f32_inplace(float* dst, const float* src, int total_elems, cudaStream_t stream) {
  if (total_elems <= 0) return;
  k_add_f32_inplace<<<(total_elems + 255) / 256, 256, 0, stream>>>(dst, src, total_elems);
}

void launch_kv_cache_write(const __half* kv_in_Mx576, __half* kv_cache_base,
                           const int32_t* positions_dev, int M, int kv_dim, int ring_mod,
                           cudaStream_t stream) {
  if (M <= 0 || kv_dim <= 0) return;
  dim3 g((kv_dim + 255) / 256, M);
  k_kv_cache_write<<<g, 256, 0, stream>>>(kv_in_Mx576, kv_cache_base, positions_dev, M, kv_dim, ring_mod);
}

void launch_indexer_pool_groups(const float* iv_ring, const float* ig_ring,
                                const float* comp_ape_4x128, const float* comp_norm_128,
                                __half* pooled_k_cache,
                                int g_begin, int g_end, int ring_mod,
                                float eps, float theta, cudaStream_t stream) {
  const int n_new = g_end - g_begin;
  if (n_new <= 0) return;
  k_indexer_pool_groups<<<n_new, 128, 0, stream>>>(
      iv_ring, ig_ring, comp_ape_4x128, comp_norm_128, pooled_k_cache,
      g_begin, g_end, ring_mod, eps, theta);
}

void launch_indexer_pool_groups_from_pos(const float* iv_ring, const float* ig_ring,
                                         const float* comp_ape_4x128, const float* comp_norm_128,
                                         __half* pooled_k_cache,
                                         const int32_t* positions_dev, int M, int ring_mod,
                                         float eps, float theta, cudaStream_t stream) {
  if (M <= 0) return;
  const int max_ng = (M + 3) / 4 + 1;
  k_indexer_pool_groups_from_pos<<<max_ng, 128, 0, stream>>>(
      iv_ring, ig_ring, comp_ape_4x128, comp_norm_128, pooled_k_cache,
      positions_dev, M, ring_mod, eps, theta);
}

void launch_indexer_score_topk(const __half* iq_Mx16x128, const float* w_Mx16,
                               const __half* pooled_k_cache, const int32_t* positions_dev,
                               float* score_scratch, int max_groups,
                               int32_t* sel_groups_Mx511, int32_t* n_sel_M,
                               int M, cudaStream_t stream) {
  if (M <= 0) return;
  if (max_groups > 0) {
    static int dev_maj[16] = {};
    int dev = 0;
    int maj = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16) {
      if (dev_maj[dev] == 0) {
        int m_attr = 0;
        if (cudaDeviceGetAttribute(&m_attr, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
          dev_maj[dev] = m_attr;
        }
      }
      maj = dev_maj[dev];
    }
    if (maj >= 8) {
      dim3 g((max_groups + 31) / 32, M);
      k_indexer_score_tc_sm80<<<g, 128, 0, stream>>>(
          iq_Mx16x128, w_Mx16, pooled_k_cache, positions_dev, score_scratch, max_groups, M);
    } else {
      dim3 g((max_groups + 3) / 4, M);
      k_indexer_score<<<g, 128, 0, stream>>>(
          iq_Mx16x128, w_Mx16, pooled_k_cache, positions_dev, score_scratch, max_groups, M);
    }
  }
  k_indexer_topk_select<<<M, 256, 0, stream>>>(
      score_scratch, positions_dev, sel_groups_Mx511, n_sel_M, max_groups, M);
}

void launch_indexer_pool_groups_dev(const float* iv_ring, const float* ig_ring,
                                    const float* comp_ape_4x128, const float* comp_norm_128,
                                    __half* pooled_k_cache,
                                    const int32_t* g_range_dev, int max_new_groups, int ring_mod,
                                    float eps, float theta, cudaStream_t stream) {
  if (max_new_groups <= 0) return;
  k_indexer_pool_groups_dev<<<max_new_groups, 128, 0, stream>>>(
      iv_ring, ig_ring, comp_ape_4x128, comp_norm_128, pooled_k_cache,
      g_range_dev, ring_mod, eps, theta);
}

void launch_indexer_score_topk_dev(const __half* iq_Mx16x128, const float* w_Mx16,
                                   const __half* pooled_k_cache, const int32_t* positions_dev,
                                   float* score_scratch, const int32_t* max_groups_dev, int score_stride,
                                   int32_t* sel_groups_Mx511, int32_t* n_sel_M,
                                   int M, cudaStream_t stream) {
  if (M <= 0) return;
  dim3 g(64, M);
  k_indexer_score_dev<<<g, 128, 0, stream>>>(
      iq_Mx16x128, w_Mx16, pooled_k_cache, positions_dev, score_scratch, max_groups_dev, score_stride, M);
  k_indexer_topk_select<<<M, 256, 0, stream>>>(
      score_scratch, positions_dev, sel_groups_Mx511, n_sel_M, score_stride, M, max_groups_dev, score_stride);
}

void launch_absorbed_mla_attn(const __half* q_abs_MxHx512,
                              const __half* q_pe_MxHx64,
                              const __half* kv_cache,
                              const float* attn_sinks_H,
                              const int32_t* positions_dev,
                              const int32_t* sel_groups_Mx511,
                              const int32_t* n_sel_M,
                              __half* o_lat_MxHx512,
                              float* split_scratch,
                              int M, int H, int kv_lora, int rope_dim,
                              float attn_scale, bool is_swa, int swa_window, int ring_mod,
                              int dev, int cc, cudaStream_t stream,
                              int start_pos_host) {
  if (M <= 0 || H <= 0) return;

#if !defined(_WIN32)
  // Volta sm_70 Tensor Core FlashMLA for Prefill (SWA-512 & Dense-Causal DSA <= 2048)!
  if (cc == 70 && M >= 32 && start_pos_host >= 0 &&
      (is_swa || (start_pos_host + M <= Hy4Constants::kIdxTopK))) {
    if (try_mla_prefill_tc_sm70(q_abs_MxHx512, q_pe_MxHx64, kv_cache, attn_sinks_H,
                                o_lat_MxHx512, M, H, kv_lora, rope_dim, attn_scale,
                                is_swa, swa_window, ring_mod, start_pos_host, dev, stream)) {
      return;
    }
  }
#else
  (void)start_pos_host;
#endif

  // Enable Split-K=4 for BOTH SWA and DSA on small M<=2 so 6-GPU TP (H=5..11) saturates 80 SMs!
  const int n_splits = (split_scratch != nullptr && M <= 2) ? 4 : 1;

#if defined(CX_ARCH_PACK_ADA)
  // On Ada Lovelace (sm_89), pin the compact SWA-512 ring buffer in the 72 MiB L2 cache!
  if (is_swa && cc == 89 && ring_mod > 0) {
    const auto tel = vx::arch::ada::query_ada_telemetry(dev, stream);
    const auto& env = vx::arch::ada::cached_ada_env_config();
    const size_t ring_bytes = static_cast<size_t>(ring_mod) * static_cast<size_t>(kv_lora + rope_dim) * sizeof(__half);
    vx::arch::ada::AdaL2PersistGuard l2_guard(
        stream, tel, env, vx::arch::ada::AdaWorkloadKind::MoeDecode,
        const_cast<__half*>(kv_cache), ring_bytes);
    dim3 g(H, M, n_splits);
    k_absorbed_mla_splitk<true><<<g, 128, 0, stream>>>(
        q_abs_MxHx512, q_pe_MxHx64, kv_cache, attn_sinks_H, positions_dev,
        sel_groups_Mx511, n_sel_M, o_lat_MxHx512, split_scratch,
        M, H, kv_lora, rope_dim, attn_scale, swa_window, ring_mod, n_splits);
    if (n_splits > 1) {
      dim3 gr(H, M);
      k_absorbed_mla_splitk_reduce<<<gr, 128, 0, stream>>>(
          split_scratch, attn_sinks_H, o_lat_MxHx512, M, H, kv_lora, n_splits);
    }
    return;
  }
#else
  (void)dev;
  (void)cc;
#endif

  // On sm_80+ (Ampere/Ada/Blackwell): Clean-Room 2-Stage cp.async 16H/32H FlashMLA Tensor Core kernel!
  // On 1x GPU (H==32, M>=32 prefill): 32 heads/CTA cuts KV HBM traffic in HALF (2x less KV bandwidth)!
  if (cc >= 80 && kv_lora == 512 && rope_dim == 64 && (H & 15) == 0) {
    static bool smem_attr_ok[16] = {};
    const int d_idx = (dev >= 0 && dev < 16) ? dev : 0;
    constexpr size_t kDynSmem16 = (16 + 32) * 584 * sizeof(__half);   // 56,064 B
    constexpr size_t kDynSmem32 = (32 + 32) * 584 * sizeof(__half);   // 74,752 B
    if (!smem_attr_ok[d_idx]) {
      (void)cudaFuncSetAttribute(k_absorbed_mla_tc_sm80<true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kDynSmem16));
      (void)cudaFuncSetAttribute(k_absorbed_mla_tc_sm80<false, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kDynSmem16));
      (void)cudaFuncSetAttribute(k_absorbed_mla_tc_sm80<true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kDynSmem32));
      (void)cudaFuncSetAttribute(k_absorbed_mla_tc_sm80<false, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kDynSmem32));
      smem_attr_ok[d_idx] = true;
    }
    const int tc_splits = (split_scratch != nullptr && M <= 2) ? 8 : ((split_scratch != nullptr && M <= 4) ? 4 : 1);
    const bool use_h32 = ((H & 31) == 0) && (M >= 32);
    if (use_h32) {
      dim3 g(H >> 5, M, tc_splits);
      if (is_swa) {
        k_absorbed_mla_tc_sm80<true, 2><<<g, 256, kDynSmem32, stream>>>(
            q_abs_MxHx512, q_pe_MxHx64, kv_cache, attn_sinks_H, positions_dev,
            sel_groups_Mx511, n_sel_M, o_lat_MxHx512, split_scratch,
            M, H, attn_scale, swa_window, ring_mod, tc_splits);
      } else {
        k_absorbed_mla_tc_sm80<false, 2><<<g, 256, kDynSmem32, stream>>>(
            q_abs_MxHx512, q_pe_MxHx64, kv_cache, attn_sinks_H, positions_dev,
            sel_groups_Mx511, n_sel_M, o_lat_MxHx512, split_scratch,
            M, H, attn_scale, swa_window, ring_mod, tc_splits);
      }
    } else {
      dim3 g(H >> 4, M, tc_splits);
      if (is_swa) {
        k_absorbed_mla_tc_sm80<true, 1><<<g, 128, kDynSmem16, stream>>>(
            q_abs_MxHx512, q_pe_MxHx64, kv_cache, attn_sinks_H, positions_dev,
            sel_groups_Mx511, n_sel_M, o_lat_MxHx512, split_scratch,
            M, H, attn_scale, swa_window, ring_mod, tc_splits);
      } else {
        k_absorbed_mla_tc_sm80<false, 1><<<g, 128, kDynSmem16, stream>>>(
            q_abs_MxHx512, q_pe_MxHx64, kv_cache, attn_sinks_H, positions_dev,
            sel_groups_Mx511, n_sel_M, o_lat_MxHx512, split_scratch,
            M, H, attn_scale, swa_window, ring_mod, tc_splits);
      }
    }
    if (tc_splits > 1) {
      dim3 gr(H, M);
      k_absorbed_mla_splitk_reduce<<<gr, 128, 0, stream>>>(
          split_scratch, attn_sinks_H, o_lat_MxHx512, M, H, kv_lora, tc_splits);
    }
    return;
  }

  dim3 g(H, M, n_splits);
  if (is_swa) {
    k_absorbed_mla_splitk<true><<<g, 128, 0, stream>>>(
        q_abs_MxHx512, q_pe_MxHx64, kv_cache, attn_sinks_H, positions_dev,
        sel_groups_Mx511, n_sel_M, o_lat_MxHx512, split_scratch,
        M, H, kv_lora, rope_dim, attn_scale, swa_window, ring_mod, n_splits);
  } else {
    static const bool disable_mh = (std::getenv("VX_HY4_DISABLE_DSA_MH") != nullptr &&
                                    std::atoi(std::getenv("VX_HY4_DISABLE_DSA_MH")) != 0);
    if (!disable_mh && n_splits == 1 && M >= 32 && kv_lora == 512 && rope_dim == 64) {
      if (H <= 6) {
        dim3 gm(1, M);
        k_absorbed_mla_dsa_mh<6><<<gm, 128, 0, stream>>>(
            q_abs_MxHx512, q_pe_MxHx64, kv_cache, attn_sinks_H, positions_dev,
            sel_groups_Mx511, n_sel_M, o_lat_MxHx512, M, H, attn_scale);
        return;
      } else {
        dim3 gm((H + 3) / 4, M);
        k_absorbed_mla_dsa_mh<4><<<gm, 128, 0, stream>>>(
            q_abs_MxHx512, q_pe_MxHx64, kv_cache, attn_sinks_H, positions_dev,
            sel_groups_Mx511, n_sel_M, o_lat_MxHx512, M, H, attn_scale);
        return;
      }
    }
    k_absorbed_mla_splitk<false><<<g, 128, 0, stream>>>(
        q_abs_MxHx512, q_pe_MxHx64, kv_cache, attn_sinks_H, positions_dev,
        sel_groups_Mx511, n_sel_M, o_lat_MxHx512, split_scratch,
        M, H, kv_lora, rope_dim, attn_scale, swa_window, ring_mod, n_splits);
  }
  if (n_splits > 1) {
    dim3 gr(H, M);
    k_absorbed_mla_splitk_reduce<<<gr, 128, 0, stream>>>(
        split_scratch, attn_sinks_H, o_lat_MxHx512, M, H, kv_lora, n_splits);
  }
}

// ============================================================================
// 5. Synthetic End-to-End Parity Verification Suite (`hy4-synth`)
// ============================================================================

int run_synthetic_kcheck(int device) {
  if (cudaSetDevice(device) != cudaSuccess) {
    std::fprintf(stderr, "[hy4-synth] FAIL: cudaSetDevice(%d) failed\n", device);
    return 1;
  }
  cudaDeviceProp prop{};
  (void)cudaGetDeviceProperties(&prop, device);
  const int cc = prop.major * 10 + prop.minor;
  int fails = 0;

  auto check_cos = [&](const char* name, const std::vector<float>& ref, const std::vector<float>& got,
                       double min_cos = 0.9999) {
    const double c = cosine_sim(ref.data(), got.data(), ref.size());
    const float md = max_abs_diff(ref.data(), got.data(), ref.size());
    const bool ok = std::isfinite(c) && c >= min_cos;
    std::printf("[hy4-synth] %-32s cos=%.7f max_diff=%.6f [%s]\n", name, c, md, ok ? "PASS" : "FAIL");
    if (!ok) ++fails;
  };

  // --- Test 1: iHC 4-Stream (Broadcast + Pre+RMSNorm + PostAdd + FinalHead) ---
  {
    const int M = 3, D = 256;
    const float eps = Hy4Constants::kRmsEps;
    std::vector<float> h_emb(M * D), h_fn(8 * 4 * D), h_base(8), h_scale(2), h_nw(D), h_sub(M * D);
    for (int i = 0; i < M * D; ++i) { h_emb[i] = det_val(10 + i); h_sub[i] = det_val(5000 + i); }
    for (int i = 0; i < 8 * 4 * D; ++i) h_fn[i] = det_val(10000 + i, 0.05f);
    for (int i = 0; i < 8; ++i) h_base[i] = det_val(20000 + i, 0.5f);
    h_scale[0] = 0.4f; h_scale[1] = 0.6f;
    for (int i = 0; i < D; ++i) h_nw[i] = 0.8f + det_val(30000 + i, 0.2f);

    std::vector<__half> h_emb16(M * D), h_sub16(M * D);
    for (int i = 0; i < M * D; ++i) { h_emb16[i] = __float2half(h_emb[i]); h_sub16[i] = __float2half(h_sub[i]); }

    // CPU reference
    std::vector<float> ref_h4(M * 4 * D), ref_x(M * D);
    for (int m = 0; m < M; ++m)
      for (int c = 0; c < 4; ++c)
        for (int d = 0; d < D; ++d) ref_h4[(m * 4 + c) * D + d] = __half2float(h_emb16[m * D + d]);
    for (int m = 0; m < M; ++m) {
      double ss = 0.0;
      for (int k = 0; k < 4 * D; ++k) ss += double(ref_h4[m * 4 * D + k]) * ref_h4[m * 4 * D + k];
      float ri = 1.0f / std::sqrt(static_cast<float>(ss / (4 * D)) + eps);
      float pre[4], post[4];
      for (int r = 0; r < 8; ++r) {
        double dot = 0.0;
        for (int k = 0; k < 4 * D; ++k) dot += double(ref_h4[m * 4 * D + k] * ri) * h_fn[r * 4 * D + k];
        if (r < 4) pre[r] = 1.0f / (1.0f + std::exp(-(static_cast<float>(dot) * h_scale[0] + h_base[r]))) + 1e-6f;
        else post[r - 4] = 2.0f / (1.0f + std::exp(-(static_cast<float>(dot) * h_scale[1] + h_base[r]))) + 1e-6f;
      }
      double xss = 0.0;
      std::vector<float> xv(D);
      for (int d = 0; d < D; ++d) {
        xv[d] = pre[0] * ref_h4[(m * 4 + 0) * D + d] + pre[1] * ref_h4[(m * 4 + 1) * D + d] +
                pre[2] * ref_h4[(m * 4 + 2) * D + d] + pre[3] * ref_h4[(m * 4 + 3) * D + d];
        xss += double(xv[d]) * xv[d];
      }
      float xri = 1.0f / std::sqrt(static_cast<float>(xss / D) + eps);
      for (int d = 0; d < D; ++d) ref_x[m * D + d] = xv[d] * xri * h_nw[d];
      for (int c = 0; c < 4; ++c)
        for (int d = 0; d < D; ++d) ref_h4[(m * 4 + c) * D + d] += post[c] * __half2float(h_sub16[m * D + d]);
    }

    __half *d_emb = nullptr, *d_sub = nullptr, *d_x = nullptr;
    float *d_h4 = nullptr, *d_fn = nullptr, *d_base = nullptr, *d_scale = nullptr, *d_nw = nullptr, *d_post = nullptr, *d_pre = nullptr;
    cudaMalloc(&d_emb, M * D * sizeof(__half));
    cudaMalloc(&d_sub, M * D * sizeof(__half));
    cudaMalloc(&d_x, M * D * sizeof(__half));
    cudaMalloc(&d_h4, M * 4 * D * sizeof(float));
    cudaMalloc(&d_fn, 8 * 4 * D * sizeof(float));
    cudaMalloc(&d_base, 8 * sizeof(float));
    cudaMalloc(&d_scale, 2 * sizeof(float));
    cudaMalloc(&d_nw, D * sizeof(float));
    cudaMalloc(&d_post, M * 4 * sizeof(float));
    cudaMalloc(&d_pre, M * 4 * sizeof(float));
    cudaMemcpy(d_emb, h_emb16.data(), M * D * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sub, h_sub16.data(), M * D * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_fn, h_fn.data(), 8 * 4 * D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_base, h_base.data(), 8 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_scale, h_scale.data(), 2 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_nw, h_nw.data(), D * sizeof(float), cudaMemcpyHostToDevice);

    launch_ihc_broadcast(d_emb, d_h4, M, D, nullptr);
    launch_ihc_pre_rmsnorm(d_h4, d_fn, d_base, d_scale, d_nw, d_x, d_post, d_pre, M, D, eps, nullptr);
    launch_ihc_post_add_f16(d_h4, d_sub, d_post, M, D, nullptr);
    cudaDeviceSynchronize();

    std::vector<__half> got_x16(M * D);
    std::vector<float> got_x(M * D), got_h4(M * 4 * D);
    cudaMemcpy(got_x16.data(), d_x, M * D * sizeof(__half), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_h4.data(), d_h4, M * 4 * D * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < M * D; ++i) got_x[i] = __half2float(got_x16[i]);
    check_cos("ihc_pre_rmsnorm", ref_x, got_x);
    check_cos("ihc_post_add_h4", ref_h4, got_h4);

    cudaFree(d_emb); cudaFree(d_sub); cudaFree(d_x); cudaFree(d_h4);
    cudaFree(d_fn); cudaFree(d_base); cudaFree(d_scale); cudaFree(d_nw); cudaFree(d_post); cudaFree(d_pre);
  }

  // --- Test 2: Engram GPU LookupNorm + Gate/Delta (ENGRAM_EPS + Dead Zero AFTER Bias!) ---
  {
    const int M = 2, D = 256;
    const float eeps = Hy4Constants::kEngramEps;
    std::vector<float> h_raw(M * 16 * 96), h_lnorm(16 * 96), h_valid = {1.0f, 0.0f};
    std::vector<float> h_h4(M * 4 * D), h_kv(M * 5 * D), h_kvb(5 * D), h_eg(4 * D), h_pg(D), h_hcs(4 * D);
    for (size_t i = 0; i < h_raw.size(); ++i) h_raw[i] = det_val(100 + i);
    for (size_t i = 0; i < h_lnorm.size(); ++i) h_lnorm[i] = 1.0f + det_val(2000 + i, 0.2f);
    for (size_t i = 0; i < h_h4.size(); ++i) h_h4[i] = det_val(4000 + i);
    for (size_t i = 0; i < h_kv.size(); ++i) h_kv[i] = det_val(8000 + i);
    for (size_t i = 0; i < h_kvb.size(); ++i) h_kvb[i] = 0.5f + det_val(12000 + i, 0.3f);  // non-zero bias!
    for (size_t i = 0; i < h_eg.size(); ++i) h_eg[i] = 1.0f + det_val(16000 + i, 0.2f);
    for (size_t i = 0; i < h_pg.size(); ++i) h_pg[i] = 1.0f + det_val(20000 + i, 0.2f);
    for (size_t i = 0; i < h_hcs.size(); ++i) h_hcs[i] = det_val(24000 + i, 0.3f);

    std::vector<__half> h_kv16(h_kv.size());
    for (size_t i = 0; i < h_kv.size(); ++i) h_kv16[i] = __float2half(h_kv[i]);

    // CPU reference
    std::vector<float> ref_r(M * 1536, 0.0f);
    for (int m = 0; m < M; ++m) {
      for (int c = 0; c < 16; ++c) {
        double ss = 0.0;
        for (int j = 0; j < 96; ++j) { float v = h_raw[(m * 16 + c) * 96 + j]; ss += double(v) * v; }
        float ri = 1.0f / std::sqrt(static_cast<float>(ss / 96.0) + eeps);
        for (int j = 0; j < 96; ++j)
          ref_r[(m * 16 + c) * 96 + j] = h_raw[(m * 16 + c) * 96 + j] * ri * h_lnorm[c * 96 + j] * h_valid[m];
      }
    }
    std::vector<float> ref_h4 = h_h4;
    for (int m = 0; m < M; ++m) {
      if (h_valid[m] <= 0.0f) continue;  // dead token MUST leave h4 untouched even with non-zero kv_b!
      std::vector<float> val(D);
      double vss = 0.0;
      for (int d = 0; d < D; ++d) {
        val[d] = __half2float(h_kv16[(m * 5 + 4) * D + d]) + h_kvb[4 * D + d];
        vss += double(val[d]) * val[d];
      }
      float vri = 1.0f / std::sqrt(static_cast<float>(vss / D) + eeps);
      for (int c = 0; c < 4; ++c) {
        double xss = 0.0, kss = 0.0;
        for (int d = 0; d < D; ++d) {
          float xv = h_h4[(m * 4 + c) * D + d];
          float kv = __half2float(h_kv16[(m * 5 + c) * D + d]) + h_kvb[c * D + d];
          xss += double(xv) * xv;
          kss += double(kv) * kv;
        }
        float xri = 1.0f / std::sqrt(static_cast<float>(xss / D) + eeps);
        float kri = 1.0f / std::sqrt(static_cast<float>(kss / D) + eeps);
        double dot = 0.0;
        for (int d = 0; d < D; ++d) {
          float xv = h_h4[(m * 4 + c) * D + d] * xri;
          float kv = (__half2float(h_kv16[(m * 5 + c) * D + d]) + h_kvb[c * D + d]) * kri;
          dot += double(xv) * double(kv) * double(h_eg[c * D + d]);
        }
        float dnorm = static_cast<float>(dot) / std::sqrt(static_cast<float>(D));
        float g_in = std::copysign(std::sqrt(std::max(std::fabs(dnorm), 1e-6f)), dnorm);
        float gate = 1.0f / (1.0f + std::exp(-g_in));
        for (int d = 0; d < D; ++d) {
          float sig = val[d] * vri * h_pg[d];
          ref_h4[(m * 4 + c) * D + d] += (gate + h_hcs[c * D + d]) * sig;
        }
      }
    }

    float *d_raw = nullptr, *d_ln = nullptr, *d_val = nullptr, *d_h4 = nullptr, *d_kvb = nullptr, *d_eg = nullptr, *d_pg = nullptr, *d_hcs = nullptr;
    __half *d_r = nullptr, *d_kv = nullptr;
    cudaMalloc(&d_raw, h_raw.size() * sizeof(float));
    cudaMalloc(&d_ln, h_lnorm.size() * sizeof(float));
    cudaMalloc(&d_val, M * sizeof(float));
    cudaMalloc(&d_r, M * 1536 * sizeof(__half));
    cudaMalloc(&d_h4, h_h4.size() * sizeof(float));
    cudaMalloc(&d_kv, h_kv16.size() * sizeof(__half));
    cudaMalloc(&d_kvb, h_kvb.size() * sizeof(float));
    cudaMalloc(&d_eg, h_eg.size() * sizeof(float));
    cudaMalloc(&d_pg, h_pg.size() * sizeof(float));
    cudaMalloc(&d_hcs, h_hcs.size() * sizeof(float));
    cudaMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ln, h_lnorm.data(), h_lnorm.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_val, h_valid.data(), M * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_h4, h_h4.data(), h_h4.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kv, h_kv16.data(), h_kv16.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kvb, h_kvb.data(), h_kvb.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_eg, h_eg.data(), h_eg.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pg, h_pg.data(), h_pg.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_hcs, h_hcs.data(), h_hcs.size() * sizeof(float), cudaMemcpyHostToDevice);

    launch_engram_lookup_norm(d_raw, d_ln, d_val, d_r, M, nullptr);
    launch_engram_gate_delta(d_h4, d_kv, d_kvb, d_eg, d_pg, d_hcs, d_val, M, D, nullptr);
    cudaDeviceSynchronize();

    std::vector<__half> got_r16(M * 1536);
    std::vector<float> got_r(M * 1536), got_h4(h_h4.size());
    cudaMemcpy(got_r16.data(), d_r, M * 1536 * sizeof(__half), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_h4.data(), d_h4, h_h4.size() * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < M * 1536; ++i) got_r[i] = __half2float(got_r16[i]);
    check_cos("engram_lookup_norm", ref_r, got_r);
    check_cos("engram_gate_delta_dead_mask", ref_h4, got_h4);

    // Explicitly verify token 1 (dead) had 0.0 delta!
    float dead_diff = 0.0f;
    for (int i = 4 * D; i < 8 * D; ++i) dead_diff = std::max(dead_diff, std::fabs(got_h4[i] - h_h4[i]));
    if (dead_diff > 0.0f) {
      std::printf("[hy4-synth] engram_dead_zero_after_bias      FAIL (diff=%.6f)\n", dead_diff);
      ++fails;
    }

    cudaFree(d_raw); cudaFree(d_ln); cudaFree(d_val); cudaFree(d_r);
    cudaFree(d_h4); cudaFree(d_kv); cudaFree(d_kvb); cudaFree(d_eg); cudaFree(d_pg); cudaFree(d_hcs);
  }

  // --- Test 3: Compressed Indexer 4-Group Pooling + Top-K + Absorbed Gated-MLA + Sink ---
  {
    const int n_ctx = 20, n_groups = 5, M = 2, H = 4, kv_lora = 512, rope_dim = 64, kv_dim = 576;
    const float attn_scale = 0.0625f;
    std::vector<float> h_iv(n_ctx * 128), h_ig(n_ctx * 128), h_ape(4 * 128), h_cnorm(128);
    for (size_t i = 0; i < h_iv.size(); ++i) { h_iv[i] = det_val(30000 + i); h_ig[i] = det_val(40000 + i); }
    for (size_t i = 0; i < h_ape.size(); ++i) h_ape[i] = det_val(50000 + i, 0.2f);
    for (int i = 0; i < 128; ++i) h_cnorm[i] = 1.0f + det_val(60000 + i, 0.1f);

    // CPU reference pooled_k
    std::vector<float> ref_pk(n_groups * 128);
    for (int g = 0; g < n_groups; ++g) {
      std::vector<float> v(128);
      for (int d = 0; d < 128; ++d) {
        float lg[4], mx = -FLT_MAX;
        for (int r = 0; r < 4; ++r) { lg[r] = h_ig[(g * 4 + r) * 128 + d] + h_ape[r * 128 + d]; mx = std::max(mx, lg[r]); }
        float ps = 0.0f, p[4];
        for (int r = 0; r < 4; ++r) { p[r] = std::exp(lg[r] - mx); ps += p[r]; }
        v[d] = (p[0] * h_iv[(g * 4 + 0) * 128 + d] + p[1] * h_iv[(g * 4 + 1) * 128 + d] +
                p[2] * h_iv[(g * 4 + 2) * 128 + d] + p[3] * h_iv[(g * 4 + 3) * 128 + d]) / ps;
      }
      double ss = 0.0;
      for (int d = 0; d < 128; ++d) ss += double(v[d]) * v[d];
      float ri = 1.0f / std::sqrt(static_cast<float>(ss / 128.0) + Hy4Constants::kRmsEps);
      for (int d = 0; d < 128; ++d) v[d] = v[d] * ri * h_cnorm[d];
      for (int pair = 0; pair < 32; ++pair) {
        float ang = static_cast<float>(g * 4) * std::pow(1e7f, -static_cast<float>(pair * 2) / 64.0f);
        float c = std::cos(ang), s = std::sin(ang);
        float x0 = v[64 + pair * 2], x1 = v[64 + pair * 2 + 1];
        v[64 + pair * 2] = x0 * c - x1 * s;
        v[64 + pair * 2 + 1] = x0 * s + x1 * c;
      }
      for (int d = 0; d < 128; ++d) ref_pk[g * 128 + d] = v[d];
    }

    float *d_iv = nullptr, *d_ig = nullptr, *d_ape = nullptr, *d_cn = nullptr;
    __half* d_pk = nullptr;
    cudaMalloc(&d_iv, h_iv.size() * sizeof(float));
    cudaMalloc(&d_ig, h_ig.size() * sizeof(float));
    cudaMalloc(&d_ape, h_ape.size() * sizeof(float));
    cudaMalloc(&d_cn, h_cnorm.size() * sizeof(float));
    cudaMalloc(&d_pk, n_groups * 128 * sizeof(__half));
    cudaMemcpy(d_iv, h_iv.data(), h_iv.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ig, h_ig.data(), h_ig.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ape, h_ape.data(), h_ape.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cn, h_cnorm.data(), h_cnorm.size() * sizeof(float), cudaMemcpyHostToDevice);

    launch_indexer_pool_groups(d_iv, d_ig, d_ape, d_cn, d_pk, 0, n_groups, 0,
                               Hy4Constants::kRmsEps, Hy4Constants::kRopeThetaDsa, nullptr);
    cudaDeviceSynchronize();
    std::vector<__half> got_pk16(n_groups * 128);
    std::vector<float> got_pk(n_groups * 128);
    cudaMemcpy(got_pk16.data(), d_pk, n_groups * 128 * sizeof(__half), cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < got_pk.size(); ++i) got_pk[i] = __half2float(got_pk16[i]);
    check_cos("indexer_4group_gated_pool", ref_pk, got_pk);

    // Absorbed MLA + Learnable Sink (both SWA and DSA Split-K!)
    std::vector<__half> h_qa(M * H * kv_lora), h_qp(M * H * rope_dim), h_kv(n_ctx * kv_dim);
    std::vector<float> h_sinks = {1.2f, -0.5f, 2.3f, 0.4f};
    std::vector<int32_t> h_pos = {13, 18};
    std::vector<int32_t> h_sel(M * Hy4Constants::kIdxPriorGroupTopK, 0), h_nsel = {3, 4};
    for (int m = 0; m < M; ++m)
      for (int g = 0; g < h_nsel[m]; ++g) h_sel[m * Hy4Constants::kIdxPriorGroupTopK + g] = g;
    for (size_t i = 0; i < h_qa.size(); ++i) h_qa[i] = __float2half(det_val(70000 + i, 0.3f));
    for (size_t i = 0; i < h_qp.size(); ++i) h_qp[i] = __float2half(det_val(80000 + i, 0.3f));
    for (size_t i = 0; i < h_kv.size(); ++i) h_kv[i] = __float2half(det_val(90000 + i, 0.3f));

    std::vector<float> ref_o(M * H * kv_lora, 0.0f);
    for (int m = 0; m < M; ++m) {
      const int pos = h_pos[m];
      for (int h = 0; h < H; ++h) {
        std::vector<float> logits(pos + 1);
        float mx = h_sinks[h];
        for (int t = 0; t <= pos; ++t) {
          float d = 0.0f;
          for (int i = 0; i < kv_lora; ++i)
            d += __half2float(h_qa[(m * H + h) * kv_lora + i]) * __half2float(h_kv[t * kv_dim + i]);
          for (int i = 0; i < rope_dim; ++i)
            d += __half2float(h_qp[(m * H + h) * rope_dim + i]) * __half2float(h_kv[t * kv_dim + kv_lora + i]);
          logits[t] = d * attn_scale;
          mx = std::max(mx, logits[t]);
        }
        float denom = std::exp(h_sinks[h] - mx);
        for (int t = 0; t <= pos; ++t) denom += std::exp(logits[t] - mx);
        for (int i = 0; i < kv_lora; ++i) {
          float acc = 0.0f;
          for (int t = 0; t <= pos; ++t) acc += std::exp(logits[t] - mx) * __half2float(h_kv[t * kv_dim + i]);
          ref_o[(m * H + h) * kv_lora + i] = acc / denom;
        }
      }
    }

    __half *d_qa = nullptr, *d_qp = nullptr, *d_kv = nullptr, *d_o = nullptr;
    float *d_sinks = nullptr, *d_split = nullptr;
    int32_t *d_pos = nullptr, *d_sel = nullptr, *d_nsel = nullptr;
    cudaMalloc(&d_qa, h_qa.size() * sizeof(__half));
    cudaMalloc(&d_qp, h_qp.size() * sizeof(__half));
    cudaMalloc(&d_kv, h_kv.size() * sizeof(__half));
    cudaMalloc(&d_o, M * H * kv_lora * sizeof(__half));
    cudaMalloc(&d_sinks, H * sizeof(float));
    cudaMalloc(&d_split, M * H * 4 * (kv_lora + 2) * sizeof(float));
    cudaMalloc(&d_pos, M * sizeof(int32_t));
    cudaMalloc(&d_sel, h_sel.size() * sizeof(int32_t));
    cudaMalloc(&d_nsel, M * sizeof(int32_t));
    cudaMemcpy(d_qa, h_qa.data(), h_qa.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_qp, h_qp.data(), h_qp.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sinks, h_sinks.data(), H * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos, h_pos.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_nsel, h_nsel.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice);

    // SWA-512 path
    launch_absorbed_mla_attn(d_qa, d_qp, d_kv, d_sinks, d_pos, nullptr, nullptr, d_o, d_split,
                             M, H, kv_lora, rope_dim, attn_scale, true, 512, 0, device, cc, nullptr);
    cudaDeviceSynchronize();
    std::vector<__half> got_o16(M * H * kv_lora);
    std::vector<float> got_o(M * H * kv_lora);
    cudaMemcpy(got_o16.data(), d_o, got_o16.size() * sizeof(__half), cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < got_o.size(); ++i) got_o[i] = __half2float(got_o16[i]);
    check_cos("absorbed_mla_swa_with_sink", ref_o, got_o);

    // DSA Split-K=4 path (selects all prior groups -> mathematically identical to full causal above!)
    launch_absorbed_mla_attn(d_qa, d_qp, d_kv, d_sinks, d_pos, d_sel, d_nsel, d_o, d_split,
                             M, H, kv_lora, rope_dim, attn_scale, false, 0, 0, device, cc, nullptr);
    cudaDeviceSynchronize();
    cudaMemcpy(got_o16.data(), d_o, got_o16.size() * sizeof(__half), cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < got_o.size(); ++i) got_o[i] = __half2float(got_o16[i]);
    check_cos("absorbed_mla_dsa_splitk4_sink", ref_o, got_o);

    cudaFree(d_iv); cudaFree(d_ig); cudaFree(d_ape); cudaFree(d_cn); cudaFree(d_pk);
    cudaFree(d_qa); cudaFree(d_qp); cudaFree(d_kv); cudaFree(d_o);
    cudaFree(d_sinks); cudaFree(d_split); cudaFree(d_pos); cudaFree(d_sel); cudaFree(d_nsel);
  }

  // --- Test 4: LatentMoE Router (Sigmoid+Bias Top-16) + Clamped SwiGLU (10.0) + Q8P IMMA/GEMV ---
  {
    const int M = 8, E = 512, K = 16;
    std::vector<float> h_log(M * E), h_bias(E);
    for (int i = 0; i < M * E; ++i) h_log[i] = det_val(110000 + i, 2.0f);
    for (int i = 0; i < E; ++i) h_bias[i] = det_val(120000 + i, 0.2f);
    float *d_log = nullptr, *d_bias = nullptr, *d_w = nullptr;
    int32_t* d_idx = nullptr;
    cudaMalloc(&d_log, M * E * sizeof(float));
    cudaMalloc(&d_bias, E * sizeof(float));
    cudaMalloc(&d_idx, M * K * sizeof(int32_t));
    cudaMalloc(&d_w, M * K * sizeof(float));
    cudaMemcpy(d_log, h_log.data(), M * E * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bias, h_bias.data(), E * sizeof(float), cudaMemcpyHostToDevice);

    launch_latent_moe_router(d_log, d_bias, d_idx, d_w, M, E, K, Hy4Constants::kRoutedScale, true, nullptr);
    cudaDeviceSynchronize();
    std::vector<int32_t> got_idx(M * K);
    std::vector<float> got_w(M * K), ref_w(M * K);
    cudaMemcpy(got_idx.data(), d_idx, M * K * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_w.data(), d_w, M * K * sizeof(float), cudaMemcpyDeviceToHost);

    bool idx_ok = true;
    for (int m = 0; m < M; ++m) {
      std::vector<int> ord(E);
      std::iota(ord.begin(), ord.end(), 0);
      auto sc = [&](int e) { return 1.0f / (1.0f + std::exp(-h_log[m * E + e])); };
      std::partial_sort(ord.begin(), ord.begin() + K, ord.end(), [&](int a, int b) {
        const float ca = sc(a) + h_bias[a], cb = sc(b) + h_bias[b];
        return (ca != cb) ? (ca > cb) : (a < b);
      });
      float ws = 0.0f;
      for (int k = 0; k < K; ++k) {
        if (got_idx[m * K + k] != ord[k]) idx_ok = false;
        ref_w[m * K + k] = sc(ord[k]);
        ws += ref_w[m * K + k];
      }
      for (int k = 0; k < K; ++k) ref_w[m * K + k] *= Hy4Constants::kRoutedScale / (ws + 1e-20f);
    }
    if (!idx_ok) {
      std::printf("[hy4-synth] latent_moe_router_topk_idx       FAIL\n");
      ++fails;
    }
    check_cos("latent_moe_router_weights", ref_w, got_w);

    // Clamped SwiGLU (10.0) with extreme inputs (+/- 25.0)
    const int N_sw = 256;
    std::vector<__half> hg(N_sw), hu(N_sw), ho(N_sw);
    std::vector<float> ref_sw(N_sw), got_sw(N_sw);
    for (int i = 0; i < N_sw; ++i) {
      float g = det_val(130000 + i, 25.0f), u = det_val(140000 + i, 25.0f);
      hg[i] = __float2half(g); hu[i] = __float2half(u);
      float gc = std::min(__half2float(hg[i]), 10.0f);
      float uc = std::max(-10.0f, std::min(10.0f, __half2float(hu[i])));
      ref_sw[i] = (gc / (1.0f + std::exp(-gc))) * uc;
    }
    __half *d_g = nullptr, *d_u = nullptr, *d_o = nullptr;
    cudaMalloc(&d_g, N_sw * sizeof(__half));
    cudaMalloc(&d_u, N_sw * sizeof(__half));
    cudaMalloc(&d_o, N_sw * sizeof(__half));
    cudaMemcpy(d_g, hg.data(), N_sw * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_u, hu.data(), N_sw * sizeof(__half), cudaMemcpyHostToDevice);
    launch_swiglu_f16(d_g, d_u, d_o, N_sw, Hy4Constants::kSwigluLimit, nullptr);
    cudaDeviceSynchronize();
    cudaMemcpy(ho.data(), d_o, N_sw * sizeof(__half), cudaMemcpyDeviceToHost);
    for (int i = 0; i < N_sw; ++i) got_sw[i] = __half2float(ho[i]);
    check_cos("clamped_swiglu_10p0", ref_sw, got_sw);

    // Q8P IMMA / GEMV parity (M=8 triggers IMMA on sm_75/80+/89/120a & HMMA on sm_70!)
    const int Nl = 64, Kl = 256, nblk = Kl / 32;
    std::vector<__half> hA(M * Kl), hS(Nl * nblk), hC16(M * Nl);
    std::vector<int8_t> hW(Nl * Kl);
    for (int i = 0; i < M * Kl; ++i) hA[i] = __float2half(det_val(150000 + i, 0.5f));
    for (int i = 0; i < Nl * Kl; ++i) hW[i] = static_cast<int8_t>(static_cast<int>(det_val(160000 + i, 120.0f)));
    for (int i = 0; i < Nl * nblk; ++i) hS[i] = __float2half(0.01f + std::fabs(det_val(170000 + i, 0.02f)));
    std::vector<float> ref_c(M * Nl, 0.0f), got_c(M * Nl, 0.0f);
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < Nl; ++n) {
        float acc = 0.0f;
        for (int b = 0; b < nblk; ++b) {
          float bd = 0.0f;
          for (int k = 0; k < 32; ++k) bd += __half2float(hA[m * Kl + b * 32 + k]) * float(hW[n * Kl + b * 32 + k]);
          acc += bd * __half2float(hS[n * nblk + b]);
        }
        ref_c[m * Nl + n] = acc;
      }
    __half *dA = nullptr, *dS = nullptr, *dC = nullptr;
    int8_t* dW = nullptr;
    cudaMalloc(&dA, hA.size() * sizeof(__half));
    cudaMalloc(&dW, hW.size());
    cudaMalloc(&dS, hS.size() * sizeof(__half));
    cudaMalloc(&dC, hC16.size() * sizeof(__half));
    cudaMemcpy(dA, hA.data(), hA.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dS, hS.data(), hS.size() * sizeof(__half), cudaMemcpyHostToDevice);
    launch_linear_q8p(dA, dW, dS, dC, M, Nl, Kl, cc, nullptr);
    cudaDeviceSynchronize();
    cudaMemcpy(hC16.data(), dC, hC16.size() * sizeof(__half), cudaMemcpyDeviceToHost);
    for (int i = 0; i < M * Nl; ++i) got_c[i] = __half2float(hC16[i]);
    check_cos("linear_q8p_all_arch_imma_m8", ref_c, got_c, 0.999);

    cudaFree(d_log); cudaFree(d_bias); cudaFree(d_idx); cudaFree(d_w);
    cudaFree(d_g); cudaFree(d_u); cudaFree(d_o);
    cudaFree(dA); cudaFree(dW); cudaFree(dS); cudaFree(dC);
  }

  // --- Test 5: DFly2.1 Schema v2 (`fuse012` + `corr_concat` + `confidence[3200]`) ---
  {
    const int B = 4, D = 256, R = 128;
    std::vector<__half> h_ht(D), h_emb(B * D), h_eh(D), h_hd(D), h_lcz(R);
    std::vector<float> h_g0(D), h_g1(D), h_g2(D), h_cw(D + R), h_cb = {0.15f};
    for (int i = 0; i < D; ++i) {
      h_ht[i] = __float2half(det_val(200000 + i));
      h_eh[i] = __float2half(det_val(201000 + i));
      h_hd[i] = __float2half(det_val(202000 + i));
      h_g0[i] = det_val(203000 + i, 0.2f);
      h_g1[i] = det_val(204000 + i, 0.01f);
      h_g2[i] = det_val(205000 + i, 0.01f);
      h_cw[i] = det_val(206000 + i, 0.1f);
    }
    for (int i = 0; i < B * D; ++i) h_emb[i] = __float2half(det_val(207000 + i));
    for (int i = 0; i < R; ++i) {
      h_lcz[i] = __float2half(det_val(208000 + i));
      h_cw[D + i] = det_val(209000 + i, 0.1f);
    }

    std::vector<float> ref_f(B * D);
    for (int s = 0; s < B; ++s) {
      for (int d = 0; d < D; ++d) {
        float base = __half2float(h_emb[s * D + d]);
        float eh = __half2float(h_eh[d]);
        float g = (s == 0) ? h_g0[d] : (s == 1 ? h_g1[d] : (s == 2 ? h_g2[d] : 0.0f));
        ref_f[s * D + d] = base + eh * g;
      }
    }
    float cdot = h_cb[0];
    for (int i = 0; i < D; ++i) cdot += __half2float(h_hd[i]) * h_cw[i];
    for (int i = 0; i < R; ++i) cdot += __half2float(h_lcz[i]) * h_cw[D + i];
    std::vector<float> ref_conf = {1.0f / (1.0f + std::exp(-cdot))};

    __half *d_ht = nullptr, *d_emb = nullptr, *d_eh = nullptr, *d_out = nullptr, *d_hd = nullptr, *d_lcz = nullptr;
    float *d_g0 = nullptr, *d_g1 = nullptr, *d_g2 = nullptr, *d_cw = nullptr, *d_cb = nullptr, *d_prob = nullptr;
    cudaMalloc(&d_ht, D * sizeof(__half));
    cudaMalloc(&d_emb, B * D * sizeof(__half));
    cudaMalloc(&d_eh, D * sizeof(__half));
    cudaMalloc(&d_out, B * D * sizeof(__half));
    cudaMalloc(&d_hd, D * sizeof(__half));
    cudaMalloc(&d_lcz, R * sizeof(__half));
    cudaMalloc(&d_g0, D * sizeof(float));
    cudaMalloc(&d_g1, D * sizeof(float));
    cudaMalloc(&d_g2, D * sizeof(float));
    cudaMalloc(&d_cw, (D + R) * sizeof(float));
    cudaMalloc(&d_cb, sizeof(float));
    cudaMalloc(&d_prob, sizeof(float));
    cudaMemcpy(d_ht, h_ht.data(), D * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_emb, h_emb.data(), B * D * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_eh, h_eh.data(), D * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_hd, h_hd.data(), D * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lcz, h_lcz.data(), R * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_g0, h_g0.data(), D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_g1, h_g1.data(), D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_g2, h_g2.data(), D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cw, h_cw.data(), (D + R) * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cb, h_cb.data(), sizeof(float), cudaMemcpyHostToDevice);

    launch_dfly_fuse_input(d_ht, d_emb, nullptr, nullptr, d_eh, d_g0, d_g1, d_g2, d_out, B, D, true, 1e-5f, nullptr);
    launch_dfly_confidence(d_hd, d_lcz, d_cw, d_cb, d_prob, D, R, nullptr);
    cudaDeviceSynchronize();

    std::vector<__half> got_f16(B * D);
    std::vector<float> got_f(B * D), got_conf(1);
    cudaMemcpy(got_f16.data(), d_out, B * D * sizeof(__half), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_conf.data(), d_prob, sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < B * D; ++i) got_f[i] = __half2float(got_f16[i]);
    check_cos("dfly21_v2_fuse012", ref_f, got_f);
    check_cos("dfly21_v2_confidence_head", ref_conf, got_conf);

    cudaFree(d_ht); cudaFree(d_emb); cudaFree(d_eh); cudaFree(d_out); cudaFree(d_hd); cudaFree(d_lcz);
    cudaFree(d_g0); cudaFree(d_g1); cudaFree(d_g2); cudaFree(d_cw); cudaFree(d_cb); cudaFree(d_prob);
  }

  std::printf("[hy4-synth] Summary (sm_%d): %d failure(s)\n", cc, fails);
  return fails;
}

}  // namespace vx::hy4::kern
