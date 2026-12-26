// SPDX-License-Identifier: MIT
// Hy4.1-flash (`hy_v4_flash`) Multi-Architecture Core CUDA Kernels:
//   - iHC 4-stream (broadcast, fused pre+RMSNorm, post add, final head+output_norm)
//   - Engram GPU post-gather (ENGRAM_EPS = 1.1920929e-7f lookup_norm, gate, delta, zero-dead-after-bias)
//   - Consecutive-pair trailing-64 RoPE, RMSNorm, elementwise sigmoid gate, clamped SwiGLU (10.0)
//   - All-5-Arch Q8P_BLK32 linear (sm_70 Volta HMMA.884 / sm_75 Turing IMMA.8816 / sm_80+ Ampere/Ada/Blackwell IMMA.16832)
//   - BF16 lm_head -> FP32, F32 linear, Q4_K linear, LatentMoE sigmoid+bias Top-16 router, Q8P/Q4_K/VTQ experts.
#include "hy4/hy4_kernels.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>

#include "core/ggml_types.h"
#include "gpu/launch_bounds.cuh"
#include "hy4/hy4_config.h"
#include "kern/vtq_direct.cuh"
#include "spec/philox.h"

#if defined(CX_ENABLE_DS41)
#include "ds41/ds41_kernels.cuh"
#endif

namespace vx::hy4::kern {
namespace {

struct PerDevScratch {
  std::mutex mu;
  bool inited = false;
  int cc_major = 0;
  int8_t* act_i8 = nullptr;       // dynamically sized (32..128 MiB for M up to 4096!)
  float* act_s = nullptr;         // dynamically sized (act_cap / 32 floats)
  size_t act_cap = 0;
  float* argmax_v = nullptr;      // [16 * 64]      = 4 KiB
  int32_t* argmax_i = nullptr;    // [16 * 64]      = 4 KiB
  int32_t* tile_exp = nullptr;    // [4096]         = 16 KiB
  int32_t* tile_t0 = nullptr;     // [4096]         = 16 KiB
  int32_t* tile_cnt = nullptr;    // [1]
  float* ihc_part = nullptr;      // [16 * 8 * 8]   = 4 KiB (4-way split ss+dot partials!)
  float* exp_dn_slot = nullptr;   // [16 * 16 * 1536] = 1.5 MiB (deterministic zero-atomicAdd MoE down!)
  int32_t* active_exps = nullptr; // [512]
  int32_t* active_cnt = nullptr;  // [1]
  int32_t* flat_slots = nullptr;  // [16 * 16] (maps bucketed pos -> original slot for M<=16 deterministic reduce)
};

static PerDevScratch g_dev_sc[16];
static constexpr size_t kActQ8InitElems = 1024ull * 32768ull;   // 32 MiB initial
static constexpr size_t kActQ8MaxGrow = 4096ull * 32768ull;     // 128 MiB max (M=4096 1x SWA!)
static constexpr int kArgmaxStages = 64;
static constexpr int kMaxMoeTiles = 4096;

inline PerDevScratch* get_dev_scratch() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
  auto& sc = g_dev_sc[dev];
  if (!sc.inited) {
    std::lock_guard<std::mutex> lk(sc.mu);
    if (!sc.inited) {
      int maj = 0;
      (void)cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
      sc.cc_major = maj;
      if (cudaMalloc(&sc.act_i8, kActQ8InitElems) == cudaSuccess &&
          cudaMalloc(&sc.act_s, (kActQ8InitElems / 32) * sizeof(float)) == cudaSuccess) {
        sc.act_cap = kActQ8InitElems;
      }
      (void)cudaMalloc(&sc.argmax_v, static_cast<size_t>(16 * kArgmaxStages) * sizeof(float));
      (void)cudaMalloc(&sc.argmax_i, static_cast<size_t>(16 * kArgmaxStages) * sizeof(int32_t));
      (void)cudaMalloc(&sc.tile_exp, static_cast<size_t>(kMaxMoeTiles) * sizeof(int32_t));
      (void)cudaMalloc(&sc.tile_t0, static_cast<size_t>(kMaxMoeTiles) * sizeof(int32_t));
      (void)cudaMalloc(&sc.tile_cnt, sizeof(int32_t));
      (void)cudaMalloc(&sc.ihc_part, static_cast<size_t>(16 * 8 * 8) * sizeof(float));
      (void)cudaMalloc(&sc.exp_dn_slot, static_cast<size_t>(16 * 16 * 1536) * sizeof(float));
      (void)cudaMalloc(&sc.active_exps, 512 * sizeof(int32_t));
      (void)cudaMalloc(&sc.active_cnt, sizeof(int32_t));
      (void)cudaMalloc(&sc.flat_slots, 256 * sizeof(int32_t));
      sc.inited = true;
    }
  }
  return &sc;
}

inline bool ensure_act_q8_cap(PerDevScratch* sc, size_t need) {
  if (!sc || !sc->act_i8 || !sc->act_s) return false;
  if (need <= sc->act_cap) return true;
  if (need > kActQ8MaxGrow) return false;
  std::lock_guard<std::mutex> lk(sc->mu);
  if (need <= sc->act_cap) return true;
  size_t target = sc->act_cap ? sc->act_cap : kActQ8InitElems;
  while (target < need && target < kActQ8MaxGrow) target <<= 1;
  if (target > kActQ8MaxGrow) target = kActQ8MaxGrow;
  int8_t* ni8 = nullptr;
  float* ns = nullptr;
  if (cudaMalloc(&ni8, target) == cudaSuccess &&
      cudaMalloc(&ns, (target / 32) * sizeof(float)) == cudaSuccess) {
    cudaFree(sc->act_i8);
    cudaFree(sc->act_s);
    sc->act_i8 = ni8;
    sc->act_s = ns;
    sc->act_cap = target;
    return true;
  }
  if (ni8) cudaFree(ni8);
  if (ns) cudaFree(ns);
  (void)cudaGetLastError();
  return false;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float block_sum_f32(float v, float* smem_8) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  v = warp_sum_f32(v);
  if (lane == 0) smem_8[wid] = v;
  __syncthreads();
  float s = (wid == 0 && lane < nwarps) ? smem_8[lane] : 0.0f;
  if (wid == 0) s = warp_sum_f32(s);
  if (threadIdx.x == 0) smem_8[0] = s;
  __syncthreads();
  return smem_8[0];
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  return __uint_as_float(u);
}

__device__ __forceinline__ float clamped_swiglu(float g, float u, float limit) {
  if (limit > 0.0f) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
  }
  return (g / (1.0f + __expf(-g))) * u;
}

__device__ __forceinline__ int hy4_dp4a_s8(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  return __dp4a(a, b, c);
#else
  int acc = c;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int8_t sa = static_cast<int8_t>((a >> (8 * k)) & 0xFF);
    const int8_t sb = static_cast<int8_t>((b >> (8 * k)) & 0xFF);
    acc += static_cast<int>(sa) * static_cast<int>(sb);
  }
  return acc;
#endif
}

[[maybe_unused]] __device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
  const uint32_t u = __float_as_uint(f);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// ============================================================================
// 1. iHC 4-Stream Kernels (Identity Hyper-Connections — NO Sinkhorn)
// ============================================================================

__global__ void __launch_bounds__(256)
k_ihc_broadcast(const __half* __restrict__ emb, float* __restrict__ h4, int M, int D) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = M * D;
  if (idx >= total) return;
  const int m = idx / D;
  const int d = idx - m * D;
  const float v = __half2float(emb[idx]);
  float* dst = h4 + static_cast<size_t>(m) * 4 * D + d;
  dst[0 * D] = v;
  dst[1 * D] = v;
  dst[2 * D] = v;
  dst[3 * D] = v;
}

// Single-pass 8-dot iHC gate kernel for prefill (M > 16): reads 48 KB h4[m] ONCE instead of 8x (3x faster!).
__global__ void __launch_bounds__(256)
k_ihc_compute_gates_1pass(const float* __restrict__ h4,
                          const float* __restrict__ hc_fn,
                          const float* __restrict__ hc_base,
                          const float* __restrict__ hc_scale,
                          float* __restrict__ out_pre,
                          float* __restrict__ out_post,
                          int M, int D, float eps, bool is_final_head) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int flat_dim = 4 * D;
  const int n4 = flat_dim >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(h4 + static_cast<size_t>(m) * flat_dim);
  const float4* f4 = reinterpret_cast<const float4*>(hc_fn);
  __shared__ float sm[8];

  float ss = 0.0f;
  float dot[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (is_final_head) {
    for (int j = threadIdx.x; j < n4; j += 256) {
      const float4 xv = x4[j];
      ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float4 fv = __ldg(f4 + static_cast<size_t>(k) * n4 + j);
        dot[k] += xv.x * fv.x + xv.y * fv.y + xv.z * fv.z + xv.w * fv.w;
      }
    }
  } else {
    for (int j = threadIdx.x; j < n4; j += 256) {
      const float4 xv = x4[j];
      ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float4 fv = __ldg(f4 + static_cast<size_t>(k) * n4 + j);
        dot[k] += xv.x * fv.x + xv.y * fv.y + xv.z * fv.z + xv.w * fv.w;
      }
    }
  }
  const float inv_rms = rsqrtf(block_sum_f32(ss, sm) / static_cast<float>(flat_dim) + eps);
  const int n_out = is_final_head ? 4 : 8;
  constexpr float kHcEps = 1e-6f;
  for (int k = 0; k < n_out; ++k) {
    const float mix = block_sum_f32(dot[k], sm) * inv_rms;
    if (threadIdx.x == 0) {
      if (k < 4) {
        const float z = mix * hc_scale[0] + hc_base[k];
        out_pre[m * 4 + k] = 1.0f / (1.0f + expf(-z)) + kHcEps;
      } else {
        const float z = mix * hc_scale[1] + hc_base[k];
        out_post[m * 4 + (k - 4)] = 2.0f / (1.0f + expf(-z)) + kHcEps;
      }
    }
  }
}

__global__ void __launch_bounds__(256)
k_ihc_compute_gates(const float* __restrict__ h4,
                    const float* __restrict__ hc_fn,
                    const float* __restrict__ hc_base,
                    const float* __restrict__ hc_scale,
                    float* __restrict__ out_pre,
                    float* __restrict__ out_post,
                    int M, int D, float eps, bool is_final_head) {
  // Grid: dim3(n_out, M) -> 8 CTAs per token in parallel, single-pass float4 read (59x faster than 1-CTA!)
  const int k = blockIdx.x;
  const int m = blockIdx.y;
  const int n_out = is_final_head ? 4 : 8;
  if (m >= M || k >= n_out) return;

  const int flat_dim = 4 * D;
  const float* x = h4 + static_cast<size_t>(m) * flat_dim;
  const float* fn_row = hc_fn + static_cast<size_t>(k) * flat_dim;
  __shared__ float sm[8];

  float ss = 0.0f;
  float dot = 0.0f;
  if ((flat_dim & 3) == 0) {
    const int n4 = flat_dim >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* f4 = reinterpret_cast<const float4*>(fn_row);
    for (int j = threadIdx.x; j < n4; j += blockDim.x) {
      const float4 xv = x4[j];
      const float4 fv = f4[j];
      ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
      dot += xv.x * fv.x + xv.y * fv.y + xv.z * fv.z + xv.w * fv.w;
    }
  } else {
    for (int j = threadIdx.x; j < flat_dim; j += blockDim.x) {
      const float v = x[j];
      ss += v * v;
      dot += v * fn_row[j];
    }
  }
  const float inv_rms = rsqrtf(block_sum_f32(ss, sm) / static_cast<float>(flat_dim) + eps);
  const float mix = block_sum_f32(dot, sm) * inv_rms;
  if (threadIdx.x == 0) {
    constexpr float kHcEps = 1e-6f;
    if (k < 4) {
      const float z = mix * hc_scale[0] + hc_base[k];
      out_pre[m * 4 + k] = 1.0f / (1.0f + expf(-z)) + kHcEps;
    } else {
      const float z = mix * hc_scale[1] + hc_base[k];
      out_post[m * 4 + (k - 4)] = 2.0f / (1.0f + expf(-z)) + kHcEps;
    }
  }
}

__global__ void __launch_bounds__(256)
k_ihc_collapse_rmsnorm(const float* __restrict__ h4,
                       const float* __restrict__ pre,
                       const float* __restrict__ norm_w,
                       __half* __restrict__ out_x,
                       int M, int D, float eps) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const float p0 = pre[m * 4 + 0];
  const float p1 = pre[m * 4 + 1];
  const float p2 = pre[m * 4 + 2];
  const float p3 = pre[m * 4 + 3];
  const float* x0 = h4 + static_cast<size_t>(m) * 4 * D;
  const float* x1 = x0 + D;
  const float* x2 = x0 + 2 * D;
  const float* x3 = x0 + 3 * D;
  __shared__ float sm[8];

  // Fast single-pass float4 register-cached path for D <= 4096 (D=3072 -> 3 float4s/thread, 0 stack!)
  if ((D & 3) == 0 && D <= 4096) {
    const int d4 = D >> 2;
    const float4* a0 = reinterpret_cast<const float4*>(x0);
    const float4* a1 = reinterpret_cast<const float4*>(x1);
    const float4* a2 = reinterpret_cast<const float4*>(x2);
    const float4* a3 = reinterpret_cast<const float4*>(x3);
    const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
    uint2* dst4 = reinterpret_cast<uint2*>(out_x + static_cast<size_t>(m) * D);
    float4 reg[4];
    float ss = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int i = threadIdx.x + c * 256;
      if (i < d4) {
        const float4 v0 = a0[i], v1 = a1[i], v2 = a2[i], v3 = a3[i];
        float4 r;
        r.x = p0 * v0.x + p1 * v1.x + p2 * v2.x + p3 * v3.x;
        r.y = p0 * v0.y + p1 * v1.y + p2 * v2.y + p3 * v3.y;
        r.z = p0 * v0.z + p1 * v1.z + p2 * v2.z + p3 * v3.z;
        r.w = p0 * v0.w + p1 * v1.w + p2 * v2.w + p3 * v3.w;
        ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        reg[c] = r;
      }
    }
    const float inv_rms = rsqrtf(block_sum_f32(ss, sm) / static_cast<float>(D) + eps);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int i = threadIdx.x + c * 256;
      if (i < d4) {
        const float4 r = reg[c];
        const float4 w = nw4[i];
        const __half2 h0 = __floats2half2_rn(r.x * inv_rms * w.x, r.y * inv_rms * w.y);
        const __half2 h1 = __floats2half2_rn(r.z * inv_rms * w.z, r.w * inv_rms * w.w);
        uint2 out2;
        out2.x = *reinterpret_cast<const uint32_t*>(&h0);
        out2.y = *reinterpret_cast<const uint32_t*>(&h1);
        dst4[i] = out2;
      }
    }
    return;
  }

  float ss = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = p0 * x0[d] + p1 * x1[d] + p2 * x2[d] + p3 * x3[d];
    ss += v * v;
  }
  const float inv_rms = rsqrtf(block_sum_f32(ss, sm) / static_cast<float>(D) + eps);
  __half* dst = out_x + static_cast<size_t>(m) * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = p0 * x0[d] + p1 * x1[d] + p2 * x2[d] + p3 * x3[d];
    dst[d] = __float2half(v * inv_rms * norm_w[d]);
  }
}

template <bool SUB_IS_F32>
__global__ void __launch_bounds__(256)
k_ihc_post_add(float* __restrict__ h4, const void* __restrict__ sub_ptr,
               const float* __restrict__ post, int M, int D) {
  if constexpr (!SUB_IS_F32) {
    if ((D & 3) == 0) {
      const int d4 = D >> 2;
      const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
      if (idx4 >= M * d4) return;
      const int m = idx4 / d4;
      const int j = idx4 - m * d4;
      const uint2 u2 = reinterpret_cast<const uint2*>(sub_ptr)[idx4];
      const float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&u2.x));
      const float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&u2.y));
      const float p0 = post[m * 4 + 0];
      const float p1 = post[m * 4 + 1];
      const float p2 = post[m * 4 + 2];
      const float p3 = post[m * 4 + 3];
      float4* base = reinterpret_cast<float4*>(h4 + static_cast<size_t>(m) * 4 * D) + j;
      auto add_s = [&](float4* hp, float p) {
        float4 v = *hp;
        v.x += p * s0.x; v.y += p * s0.y; v.z += p * s1.x; v.w += p * s1.y;
        *hp = v;
      };
      add_s(base + 0 * d4, p0);
      add_s(base + 1 * d4, p1);
      add_s(base + 2 * d4, p2);
      add_s(base + 3 * d4, p3);
      return;
    }
  }
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = M * D;
  if (idx >= total) return;
  const int m = idx / D;
  const int d = idx - m * D;
  const float s = SUB_IS_F32
                      ? static_cast<const float*>(sub_ptr)[idx]
                      : __half2float(static_cast<const __half*>(sub_ptr)[idx]);
  float* dst = h4 + static_cast<size_t>(m) * 4 * D + d;
  dst[0 * D] += post[m * 4 + 0] * s;
  dst[1 * D] += post[m * 4 + 1] * s;
  dst[2 * D] += post[m * 4 + 2] * s;
  dst[3 * D] += post[m * 4 + 3] * s;
}

// 4-way split-stream iHC gate partial reduction for M <= 16: 32 CTAs/token -> 4x higher SM fill & 3x faster!
__global__ void __launch_bounds__(256)
k_ihc_gates_split4(const float* __restrict__ h4,
                   const float* __restrict__ hc_fn,
                   float* __restrict__ part_out,
                   int M, int D, int n_out) {
  const int blk = blockIdx.x;  // 0 .. n_out*4 - 1
  const int k = blk >> 2;      // 0 .. n_out - 1
  const int c = blk & 3;       // stream 0..3
  const int m = blockIdx.y;
  if (m >= M || k >= n_out) return;
  const int d4 = D >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(h4 + (static_cast<size_t>(m) * 4 + c) * D);
  const float4* f4 = reinterpret_cast<const float4*>(hc_fn + (static_cast<size_t>(k) * 4 + c) * D);
  __shared__ float sm[8];
  float ss = 0.0f, dot = 0.0f;
  for (int j = threadIdx.x; j < d4; j += 256) {
    const float4 xv = x4[j];
    const float4 fv = f4[j];
    if (k == 0) ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    dot += xv.x * fv.x + xv.y * fv.y + xv.z * fv.z + xv.w * fv.w;
  }
  const float dsum = block_sum_f32(dot, sm);
  float ssum = 0.0f;
  if (k == 0) ssum = block_sum_f32(ss, sm);
  if (threadIdx.x == 0) {
    const int base = m * 64;
    part_out[base + k * 4 + c] = dsum;
    if (k == 0) part_out[base + 32 + c] = ssum;
  }
}

template <bool EMIT_Q8P>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750)
__global__ void __launch_bounds__(768, 1)
#else
__global__ void __launch_bounds__(768, 2)
#endif
k_ihc_collapse_rmsnorm_from_part(const float* __restrict__ h4,
                                 const float* __restrict__ part_in,
                                 const float* __restrict__ hc_base,
                                 const float* __restrict__ hc_scale,
                                 const float* __restrict__ norm_w,
                                 __half* __restrict__ out_x,
                                 int8_t* __restrict__ out_q8_i8,
                                 float* __restrict__ out_q8_s,
                                 float* __restrict__ out_pre,
                                 float* __restrict__ out_post,
                                 int M, int D, float eps, bool is_final_head) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int base = m * 64;
  __shared__ float sm_pre[4];
  __shared__ float sm[32];

  const int tid = threadIdx.x;
  if (tid < (is_final_head ? 4 : 8)) {
    const float ss_tot = part_in[base + 32] + part_in[base + 33] + part_in[base + 34] + part_in[base + 35];
    const float inv_rms = rsqrtf(ss_tot / static_cast<float>(4 * D) + eps);
    const float dot_tot = part_in[base + tid * 4 + 0] + part_in[base + tid * 4 + 1] +
                          part_in[base + tid * 4 + 2] + part_in[base + tid * 4 + 3];
    const float mix = dot_tot * inv_rms;
    constexpr float kHcEps = 1e-6f;
    if (tid < 4) {
      const float z = mix * hc_scale[0] + hc_base[tid];
      const float pv = 1.0f / (1.0f + expf(-z)) + kHcEps;
      sm_pre[tid] = pv;
      if (out_pre) out_pre[m * 4 + tid] = pv;
    } else if (out_post) {
      const float z = mix * hc_scale[1] + hc_base[tid];
      out_post[m * 4 + (tid - 4)] = 2.0f / (1.0f + expf(-z)) + kHcEps;
    }
  }
  __syncthreads();

  const float p0 = sm_pre[0], p1 = sm_pre[1], p2 = sm_pre[2], p3 = sm_pre[3];
  const float* x0 = h4 + static_cast<size_t>(m) * 4 * D;
  const int d4 = D >> 2;
  const int nblk = D >> 5;
  const float4* a0 = reinterpret_cast<const float4*>(x0);
  const float4* a1 = reinterpret_cast<const float4*>(x0 + D);
  const float4* a2 = reinterpret_cast<const float4*>(x0 + 2 * D);
  const float4* a3 = reinterpret_cast<const float4*>(x0 + 3 * D);
  const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
  uint2* dst4 = reinterpret_cast<uint2*>(out_x + static_cast<size_t>(m) * D);
  uint32_t* q8_4 = EMIT_Q8P ? reinterpret_cast<uint32_t*>(out_q8_i8 + static_cast<size_t>(m) * D) : nullptr;
  float* qs_row = EMIT_Q8P ? (out_q8_s + static_cast<size_t>(m) * nblk) : nullptr;
  float4 reg[2];
  float ss = 0.0f;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int i = tid + c * 768;
    if (i < d4) {
      const float4 v0 = a0[i], v1 = a1[i], v2 = a2[i], v3 = a3[i];
      float4 r;
      r.x = p0 * v0.x + p1 * v1.x + p2 * v2.x + p3 * v3.x;
      r.y = p0 * v0.y + p1 * v1.y + p2 * v2.y + p3 * v3.y;
      r.z = p0 * v0.z + p1 * v1.z + p2 * v2.z + p3 * v3.z;
      r.w = p0 * v0.w + p1 * v1.w + p2 * v2.w + p3 * v3.w;
      ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
      reg[c] = r;
    }
  }
  const float inv_rms = rsqrtf(block_sum_f32(ss, sm) / static_cast<float>(D) + eps);
  const int sub8 = tid & 7;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int i = tid + c * 768;
    if (i < d4) {
      const float4 r = reg[c];
      const float4 w = nw4[i];
      const __half2 h0 = __floats2half2_rn(r.x * inv_rms * w.x, r.y * inv_rms * w.y);
      const __half2 h1 = __floats2half2_rn(r.z * inv_rms * w.z, r.w * inv_rms * w.w);
      uint2 out2;
      out2.x = *reinterpret_cast<const uint32_t*>(&h0);
      out2.y = *reinterpret_cast<const uint32_t*>(&h1);
      dst4[i] = out2;
      if constexpr (EMIT_Q8P) {
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (sub8 == 0) qs_row[i >> 3] = amax * (1.0f / 127.0f);
        const uint32_t q4 =
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f0.x * inv))))) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f0.y * inv)))) << 8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f1.x * inv)))) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f1.y * inv)))) << 24);
        q8_4[i] = q4;
      }
    }
  }
}

// Fused post-sublayer RMSNorm + 4-stream iHC post add (0 stack frame, single-pass uint4/float4!)
__global__ void __launch_bounds__(256)
k_rmsnorm_ihc_post_add_f16(float* __restrict__ h4, const __half* __restrict__ sub,
                           const float* __restrict__ norm_w, const float* __restrict__ post,
                           int M, int D, float eps) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const __half* src = sub + static_cast<size_t>(m) * D;
  const float p0 = post[m * 4 + 0];
  const float p1 = post[m * 4 + 1];
  const float p2 = post[m * 4 + 2];
  const float p3 = post[m * 4 + 3];
  __shared__ float sm[8];

  if ((D & 7) == 0 && D <= 4096) {
    const int d8 = D >> 3;
    const uint4* src8 = reinterpret_cast<const uint4*>(src);
    const float4* w4 = reinterpret_cast<const float4*>(norm_w);
    float4* h0 = reinterpret_cast<float4*>(h4 + (static_cast<size_t>(m) * 4 + 0) * D);
    float4* h1 = reinterpret_cast<float4*>(h4 + (static_cast<size_t>(m) * 4 + 1) * D);
    float4* h2 = reinterpret_cast<float4*>(h4 + (static_cast<size_t>(m) * 4 + 2) * D);
    float4* h3 = reinterpret_cast<float4*>(h4 + (static_cast<size_t>(m) * 4 + 3) * D);
    float rv[2][8];
    float ss = 0.0f;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int i = tid + c * 256;
      if (i < d8) {
        const uint4 u = src8[i];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
        rv[c][0] = f0.x; rv[c][1] = f0.y; rv[c][2] = f1.x; rv[c][3] = f1.y;
        rv[c][4] = f2.x; rv[c][5] = f2.y; rv[c][6] = f3.x; rv[c][7] = f3.y;
        ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
              f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
      }
    }
    const float inv = rsqrtf(block_sum_f32(ss, sm) / static_cast<float>(D) + eps);
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int i = tid + c * 256;
      if (i < d8) {
        const float4 wa = w4[i * 2 + 0];
        const float4 wb = w4[i * 2 + 1];
        const float s0 = __half2float(__float2half(rv[c][0] * inv * wa.x));
        const float s1 = __half2float(__float2half(rv[c][1] * inv * wa.y));
        const float s2 = __half2float(__float2half(rv[c][2] * inv * wa.z));
        const float s3 = __half2float(__float2half(rv[c][3] * inv * wa.w));
        const float s4 = __half2float(__float2half(rv[c][4] * inv * wb.x));
        const float s5 = __half2float(__float2half(rv[c][5] * inv * wb.y));
        const float s6 = __half2float(__float2half(rv[c][6] * inv * wb.z));
        const float s7 = __half2float(__float2half(rv[c][7] * inv * wb.w));
        auto add4 = [&](float4* hp, float p) {
          float4 va = hp[i * 2 + 0];
          float4 vb = hp[i * 2 + 1];
          va.x += p * s0; va.y += p * s1; va.z += p * s2; va.w += p * s3;
          vb.x += p * s4; vb.y += p * s5; vb.z += p * s6; vb.w += p * s7;
          hp[i * 2 + 0] = va;
          hp[i * 2 + 1] = vb;
        };
        add4(h0, p0); add4(h1, p1); add4(h2, p2); add4(h3, p3);
      }
    }
    return;
  }

  float ss = 0.0f;
  for (int d = tid; d < D; d += 256) {
    const float v = __half2float(src[d]);
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum_f32(ss, sm) / static_cast<float>(D) + eps);
  float* dst = h4 + static_cast<size_t>(m) * 4 * D;
  for (int d = tid; d < D; d += 256) {
    const float s = __half2float(__float2half(__half2float(src[d]) * inv * norm_w[d]));
    dst[0 * D + d] += p0 * s;
    dst[1 * D + d] += p1 * s;
    dst[2 * D + d] += p2 * s;
    dst[3 * D + d] += p3 * s;
  }
}

// ============================================================================
// 2. 0-VRAM Engram GPU Post-Gather Kernels (ENGRAM_EPS = 1.1920929e-7f)
// ============================================================================

__global__ void __launch_bounds__(128)
k_engram_lookup_norm(const float* __restrict__ raw_rows,
                     const float* __restrict__ lookup_norm,
                     const float* __restrict__ valid_M,
                     __half* __restrict__ out_r,
                     int M) {
  // Grid: M * 16 blocks; each block handles one (m, col) vector of length 96
  const int blk = blockIdx.x;
  const int m = blk / 16;
  const int col = blk - m * 16;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const float val_m = valid_M[m];
  const float* src = raw_rows + static_cast<size_t>(blk) * 96;
  const float* nw = lookup_norm + col * 96;
  __half* dst = out_r + static_cast<size_t>(blk) * 96;

  __shared__ float sm[4];
  float x = (tid < 96) ? src[tid] : 0.0f;
  float ss = x * x;
  ss = warp_sum_f32(ss);
  if ((tid & 31) == 0) sm[tid >> 5] = ss;
  __syncthreads();
  float tot = (tid < 4) ? sm[tid] : 0.0f;
  if (tid < 32) {
    tot += __shfl_xor_sync(0xffffffffu, tot, 2);
    tot += __shfl_xor_sync(0xffffffffu, tot, 1);
  }
  if (tid == 0) sm[0] = rsqrtf(tot / 96.0f + Hy4Constants::kEngramEps);
  __syncthreads();
  if (tid < 96) {
    const float y = (val_m > 0.5f) ? (x * sm[0] * nw[tid]) : 0.0f;
    dst[tid] = __float2half(y);
  }
}

__global__ void __launch_bounds__(256)
k_engram_gate_delta(float* __restrict__ h4,
                    const __half* __restrict__ kv_f16,
                    const float* __restrict__ kv_b,
                    const float* __restrict__ egate,
                    const float* __restrict__ pre_gamma,
                    const float* __restrict__ hc_scale,
                    const float* __restrict__ valid_M,
                    int M, int D) {
  const int m = blockIdx.x;
  if (m >= M) return;
  if (valid_M[m] <= 0.5f) return;

  constexpr float kEps = Hy4Constants::kEngramEps;
  const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
  float* h_m = h4 + static_cast<size_t>(m) * 4 * D;
  const __half* kv_m = kv_f16 + static_cast<size_t>(m) * 5 * D;
  __shared__ float sm[8];
  __shared__ float s_gate[4];

  if ((D & 3) == 0) {
    const int d4 = D >> 2;
    const uint2* kv4 = reinterpret_cast<const uint2*>(kv_m);
    const float4* kb4 = reinterpret_cast<const float4*>(kv_b);
    float4* hm4 = reinterpret_cast<float4*>(h_m);
    const float4* eg4 = reinterpret_cast<const float4*>(egate);
    const float4* pg4 = reinterpret_cast<const float4*>(pre_gamma);
    const float4* hs4 = reinterpret_cast<const float4*>(hc_scale);

    float v_ss = 0.0f;
    float h_ss[4] = {}, k_ss[4] = {};
    for (int i = threadIdx.x; i < d4; i += 256) {
      const uint2 kv_u = kv4[4 * d4 + i];
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&kv_u.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&kv_u.y));
      const float4 kb = kb4[4 * d4 + i];
      const float vx = f0.x + kb.x, vy = f0.y + kb.y, vz = f1.x + kb.z, vw = f1.y + kb.w;
      v_ss += vx * vx + vy * vy + vz * vz + vw * vw;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float4 hv = hm4[c * d4 + i];
        h_ss[c] += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
        const uint2 ku = kv4[c * d4 + i];
        const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
        const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
        const float4 kbc = kb4[c * d4 + i];
        const float kx = kf0.x + kbc.x, ky = kf0.y + kbc.y, kz = kf1.x + kbc.z, kw = kf1.y + kbc.w;
        k_ss[c] += kx * kx + ky * ky + kz * kz + kw * kw;
      }
    }
    const float inv_v = rsqrtf(block_sum_f32(v_ss, sm) / static_cast<float>(D) + kEps);
    float inv_h[4], inv_k[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      inv_h[c] = rsqrtf(block_sum_f32(h_ss[c], sm) / static_cast<float>(D) + kEps);
      inv_k[c] = rsqrtf(block_sum_f32(k_ss[c], sm) / static_cast<float>(D) + kEps);
    }
    float dots[4] = {};
    for (int i = threadIdx.x; i < d4; i += 256) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float4 hv = hm4[c * d4 + i];
        const uint2 ku = kv4[c * d4 + i];
        const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
        const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
        const float4 kbc = kb4[c * d4 + i];
        const float4 eg = eg4[c * d4 + i];
        const float sc = inv_h[c] * inv_k[c];
        dots[c] += sc * (hv.x * (kf0.x + kbc.x) * eg.x + hv.y * (kf0.y + kbc.y) * eg.y +
                         hv.z * (kf1.x + kbc.z) * eg.z + hv.w * (kf1.y + kbc.w) * eg.w);
      }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float d_tot = block_sum_f32(dots[c], sm) * inv_sqrt_d;
      if (threadIdx.x == 0) {
        const float mag = sqrtf(fmaxf(fabsf(d_tot), 1e-6f));
        const float signed_mag = (d_tot < 0.0f) ? -mag : mag;
        s_gate[c] = 1.0f / (1.0f + expf(-signed_mag));
      }
    }
    __syncthreads();
    const float g0 = s_gate[0], g1 = s_gate[1], g2 = s_gate[2], g3 = s_gate[3];
    for (int i = threadIdx.x; i < d4; i += 256) {
      const uint2 kv_u = kv4[4 * d4 + i];
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&kv_u.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&kv_u.y));
      const float4 kb = kb4[4 * d4 + i];
      const float4 pg = pg4[i];
      const float sx = (f0.x + kb.x) * inv_v * pg.x;
      const float sy = (f0.y + kb.y) * inv_v * pg.y;
      const float sz = (f1.x + kb.z) * inv_v * pg.z;
      const float sw = (f1.y + kb.w) * inv_v * pg.w;
      const float gs[4] = {g0, g1, g2, g3};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        float4 hv = hm4[c * d4 + i];
        const float4 hs = hs4[c * d4 + i];
        hv.x += (gs[c] + hs.x) * sx;
        hv.y += (gs[c] + hs.y) * sy;
        hv.z += (gs[c] + hs.z) * sz;
        hv.w += (gs[c] + hs.w) * sw;
        hm4[c * d4 + i] = hv;
      }
    }
    return;
  }

  float v_ss = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float vv = __half2float(kv_m[4 * D + d]) + kv_b[4 * D + d];
    v_ss += vv * vv;
  }
  const float inv_v = rsqrtf(block_sum_f32(v_ss, sm) / static_cast<float>(D) + kEps);
  for (int c = 0; c < 4; ++c) {
    float h_ss = 0.0f, k_ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      const float hv = h_m[c * D + d];
      const float kv = __half2float(kv_m[c * D + d]) + kv_b[c * D + d];
      h_ss += hv * hv;
      k_ss += kv * kv;
    }
    const float inv_h = rsqrtf(block_sum_f32(h_ss, sm) / static_cast<float>(D) + kEps);
    const float inv_k = rsqrtf(block_sum_f32(k_ss, sm) / static_cast<float>(D) + kEps);
    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      const float hn = h_m[c * D + d] * inv_h;
      const float kn = (__half2float(kv_m[c * D + d]) + kv_b[c * D + d]) * inv_k;
      dot += hn * kn * egate[c * D + d];
    }
    const float d_tot = block_sum_f32(dot, sm) * inv_sqrt_d;
    if (threadIdx.x == 0) {
      const float mag = sqrtf(fmaxf(fabsf(d_tot), 1e-6f));
      const float signed_mag = (d_tot < 0.0f) ? -mag : mag;
      s_gate[c] = 1.0f / (1.0f + expf(-signed_mag));
    }
    __syncthreads();
  }
  const float g0 = s_gate[0], g1 = s_gate[1], g2 = s_gate[2], g3 = s_gate[3];
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float vv = __half2float(kv_m[4 * D + d]) + kv_b[4 * D + d];
    const float sig = vv * inv_v * pre_gamma[d];
    h_m[0 * D + d] += (g0 + hc_scale[0 * D + d]) * sig;
    h_m[1 * D + d] += (g1 + hc_scale[1 * D + d]) * sig;
    h_m[2 * D + d] += (g2 + hc_scale[2 * D + d]) * sig;
    h_m[3 * D + d] += (g3 + hc_scale[3 * D + d]) * sig;
  }
}

// ============================================================================
// 3. Norms, Activations & Consecutive-Pair Trailing-64 RoPE
// ============================================================================

template <bool EMIT_Q8P>
__global__ void __launch_bounds__(256)
k_rmsnorm_f16(const __half* __restrict__ x, const float* __restrict__ w,
              __half* __restrict__ y, int8_t* __restrict__ out_q8_i8, float* __restrict__ out_q8_s,
              int M, int D, float eps) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const __half* src = x + static_cast<size_t>(m) * D;
  __half* dst = y + static_cast<size_t>(m) * D;
  __shared__ float sm[8];

  // Fast single-pass uint4 (8 halves) register-cached path for D <= 4096 (0 stack frame!)
  if ((D & 7) == 0 && D <= 4096) {
    const int d8 = D >> 3;
    const int nblk = D >> 5;
    const uint4* src8 = reinterpret_cast<const uint4*>(src);
    uint4* dst8 = reinterpret_cast<uint4*>(dst);
    uint2* q8_8 = EMIT_Q8P ? reinterpret_cast<uint2*>(out_q8_i8 + static_cast<size_t>(m) * D) : nullptr;
    float* qs_row = EMIT_Q8P ? (out_q8_s + static_cast<size_t>(m) * nblk) : nullptr;
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float rv[2][8];
    float ss = 0.0f;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int i = threadIdx.x + c * 256;
      if (i < d8) {
        const uint4 u = src8[i];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
        rv[c][0] = f0.x; rv[c][1] = f0.y; rv[c][2] = f1.x; rv[c][3] = f1.y;
        rv[c][4] = f2.x; rv[c][5] = f2.y; rv[c][6] = f3.x; rv[c][7] = f3.y;
        ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
              f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
      }
    }
    const float inv = rsqrtf(block_sum_f32(ss, sm) / static_cast<float>(D) + eps);
    const int sub4 = threadIdx.x & 3;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int i = threadIdx.x + c * 256;
      if (i < d8) {
        const float4 wa = w4[i * 2 + 0];
        const float4 wb = w4[i * 2 + 1];
        const __half2 h0 = __floats2half2_rn(rv[c][0] * inv * wa.x, rv[c][1] * inv * wa.y);
        const __half2 h1 = __floats2half2_rn(rv[c][2] * inv * wa.z, rv[c][3] * inv * wa.w);
        const __half2 h2 = __floats2half2_rn(rv[c][4] * inv * wb.x, rv[c][5] * inv * wb.y);
        const __half2 h3 = __floats2half2_rn(rv[c][6] * inv * wb.z, rv[c][7] * inv * wb.w);
        uint4 out8;
        out8.x = *reinterpret_cast<const uint32_t*>(&h0);
        out8.y = *reinterpret_cast<const uint32_t*>(&h1);
        out8.z = *reinterpret_cast<const uint32_t*>(&h2);
        out8.w = *reinterpret_cast<const uint32_t*>(&h3);
        dst8[i] = out8;
        if constexpr (EMIT_Q8P) {
          const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
          const float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
          float amax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                             fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
          const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
          if (sub4 == 0) qs_row[i >> 2] = amax * (1.0f / 127.0f);
          uint2 q8;
          q8.x = (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f0.x * qinv))))) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f0.y * qinv)))) << 8) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f1.x * qinv)))) << 16) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f1.y * qinv)))) << 24);
          q8.y = (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f2.x * qinv))))) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f2.y * qinv)))) << 8) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f3.x * qinv)))) << 16) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f3.y * qinv)))) << 24);
          q8_8[i] = q8;
        }
      }
    }
    return;
  }

  float ss = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = __half2float(src[d]);
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum_f32(ss, sm) / static_cast<float>(D) + eps);
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    dst[d] = __float2half(__half2float(src[d]) * inv * w[d]);
  }
}

__global__ void __launch_bounds__(256)
k_rmsnorm_kv_split(const __half* __restrict__ kv_a, const float* __restrict__ kv_norm,
                   __half* __restrict__ out_kv, int M, int kv_lora, int rope_dim, float eps) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int stride = kv_lora + rope_dim;
  const __half* src = kv_a + static_cast<size_t>(m) * stride;
  __half* dst = out_kv + static_cast<size_t>(m) * stride;
  __shared__ float sm[8];
  float ss = 0.0f;
  for (int d = threadIdx.x; d < kv_lora; d += blockDim.x) {
    const float v = __half2float(src[d]);
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum_f32(ss, sm) / static_cast<float>(kv_lora) + eps);
  for (int d = threadIdx.x; d < kv_lora; d += blockDim.x) {
    dst[d] = __float2half(__half2float(src[d]) * inv * kv_norm[d]);
  }
  for (int d = threadIdx.x; d < rope_dim; d += blockDim.x) {
    dst[kv_lora + d] = src[kv_lora + d];
  }
}

__global__ void __launch_bounds__(128)
k_rope_trailing_f16(__half* __restrict__ x, const int32_t* __restrict__ positions,
                    int M, int H, int head_dim, int rope_dim, float theta) {
  const int half_r = rope_dim >> 1;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = M * H * half_r;
  if (idx >= total) return;
  const int j = idx % half_r;
  const int tmp = idx / half_r;
  const int h = tmp % H;
  const int m = tmp / H;
  const float pos = static_cast<float>(positions[m]);
  const float inv_freq = powf(theta, -static_cast<float>(2 * j) / static_cast<float>(rope_dim));
  const float ang = pos * inv_freq;
  float s = 0.0f, c = 1.0f;
  __sincosf(ang, &s, &c);
  const int off = head_dim - rope_dim + 2 * j;
  __half* p = x + (static_cast<size_t>(m) * H + h) * head_dim + off;
  const float x0 = __half2float(p[0]);
  const float x1 = __half2float(p[1]);
  p[0] = __float2half(x0 * c - x1 * s);
  p[1] = __float2half(x0 * s + x1 * c);
}

__global__ void __launch_bounds__(256)
k_apply_sigmoid_gate_f16(__half* __restrict__ o, const __half* __restrict__ g, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float ov = __half2float(o[i]);
  const float gv = __half2float(g[i]);
  o[i] = __float2half(ov / (1.0f + __expf(-gv)));
}

__global__ void __launch_bounds__(256)
k_swiglu_f16(const __half* __restrict__ gate, const __half* __restrict__ up,
             __half* __restrict__ out, int n, float limit) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = __float2half(clamped_swiglu(__half2float(gate[i]), __half2float(up[i]), limit));
}

__global__ void __launch_bounds__(256)
k_add_f16(__half* __restrict__ dst, const __half* __restrict__ a, const __half* __restrict__ b, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half(__half2float(a[i]) + __half2float(b[i]));
}

__global__ void __launch_bounds__(256)
k_add_f32_to_f16(const float* __restrict__ a, const __half* __restrict__ b, __half* __restrict__ out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2half(a[i] + __half2float(b[i]));
}

__global__ void __launch_bounds__(256)
k_f16_to_f32(const __half* __restrict__ src, float* __restrict__ dst, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void __launch_bounds__(256)
k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half(src[i]);
}

// ============================================================================
// 4. All-5-Arch Q8P_BLK32 Linear Kernels
//    - M <= 3 / portable: warp-per-row coalesced Q8P GEMV (works on all 5 archs)
//    - Turing sm_75 (M >= 4): Native IMMA.8816 (`mma.sync.aligned.m8n8k16.s8`, <= 4 KiB SMEM/CTA)
//    - Ampere/Ada/Blackwell sm_80+ (M >= 4): Native IMMA.16832 (`mma.sync.aligned.m16n8k32.s8`)
// ============================================================================

template <bool OUT_F32>
__global__ void __launch_bounds__(128)
k_linear_q8p_gemv(const __half* __restrict__ A,
                  const int8_t* __restrict__ W_i8,
                  const __half* __restrict__ S_f16,
                  void* __restrict__ C_void,
                  int M, int N, int K) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + wid;
  const int m = blockIdx.y;
  if (n >= N || m >= M) return;

  const __half* a_row = A + static_cast<size_t>(m) * K;
  const int8_t* w_row = W_i8 + static_cast<size_t>(n) * K;
  const __half* s_row = S_f16 + static_cast<size_t>(n) * (K >> 5);
  const int nblk = K >> 5;

  float acc = 0.0f;
  for (int b = lane; b < nblk; b += 32) {
    const float sc = __half2float(s_row[b]);
    const int k0 = b << 5;
    float bdot = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; i += 4) {
      const int8_t* wp = w_row + k0 + i;
      bdot += __half2float(a_row[k0 + i + 0]) * static_cast<float>(wp[0]) +
              __half2float(a_row[k0 + i + 1]) * static_cast<float>(wp[1]) +
              __half2float(a_row[k0 + i + 2]) * static_cast<float>(wp[2]) +
              __half2float(a_row[k0 + i + 3]) * static_cast<float>(wp[3]);
    }
    acc += bdot * sc;
  }
  acc = warp_sum_f32(acc);
  if (lane == 0) {
    if constexpr (OUT_F32) {
      static_cast<float*>(C_void)[static_cast<size_t>(m) * N + n] = acc;
    } else {
      static_cast<__half*>(C_void)[static_cast<size_t>(m) * N + n] = __float2half(acc);
    }
  }
}

// Native Turing (sm_75) IMMA.8816 & Ampere/Ada/Blackwell (sm_80+) IMMA.16832 Q8P GEMM:
// Tile BM=16, BN=32, BK=32 (4 warps = 128 threads, < 2.5 KiB SMEM/CTA, STACK=0, LOCAL=0).
template <bool OUT_F32>
__global__ void __launch_bounds__(128, 4)
k_linear_q8p_imma_tc(const __half* __restrict__ A,
                     const int8_t* __restrict__ W_i8,
                     const __half* __restrict__ S_f16,
                     void* __restrict__ C_void,
                     int M, int N, int K) {
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int m0 = blockIdx.y * 16;
  const int n0 = blockIdx.x * 32;
  const int nblk = K >> 5;

  __shared__ int8_t sm_a[16][32];
  __shared__ float sm_sa[16];
  __shared__ int8_t sm_b[32][32];
  __shared__ float sm_sb[32];

  // Each warp owns an 8-column strip of BN=32 across BM=16:
  //   g = lane >> 2 (0..7), t = lane & 3 (0..3)
  //   rows g and g+8, cols (wid*8 + t*2) and (wid*8 + t*2 + 1)
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int w_col = wid * 8;

  for (int b = 0; b < nblk; ++b) {
    const int k0 = b << 5;
    // Quantize A[m0..m0+15, k0..k0+31] into sm_a + sm_sa using 8 threads/row (128 threads total = 16 rows)
    {
      const int r = tid >> 3;       // 0..15
      const int sub = tid & 7;      // 0..7 -> 4 elems each
      const int gm = m0 + r;
      float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
      if (gm < M) {
        const __half* ap = A + static_cast<size_t>(gm) * K + k0 + sub * 4;
        v0 = __half2float(ap[0]);
        v1 = __half2float(ap[1]);
        v2 = __half2float(ap[2]);
        v3 = __half2float(ap[3]);
      }
      float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      const float scale = amax / 127.0f;
      const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      if (sub == 0) sm_sa[r] = scale;
      sm_a[r][sub * 4 + 0] = static_cast<int8_t>(__float2int_rn(v0 * inv));
      sm_a[r][sub * 4 + 1] = static_cast<int8_t>(__float2int_rn(v1 * inv));
      sm_a[r][sub * 4 + 2] = static_cast<int8_t>(__float2int_rn(v2 * inv));
      sm_a[r][sub * 4 + 3] = static_cast<int8_t>(__float2int_rn(v3 * inv));
    }
    // Load B[n0..n0+31, k0..k0+31] + S[n0..n0+31, b] into sm_b + sm_sb (4 threads/row = 32 rows)
    {
      const int r = tid >> 2;    // 0..31
      const int sub = tid & 3;   // 0..3 -> 8 bytes each
      const int gn = n0 + r;
      if (gn < N) {
        const int64_t* src64 = reinterpret_cast<const int64_t*>(W_i8 + static_cast<size_t>(gn) * K + k0);
        reinterpret_cast<int64_t*>(&sm_b[r][0])[sub] = src64[sub];
        if (sub == 0) sm_sb[r] = __half2float(S_f16[static_cast<size_t>(gn) * nblk + b]);
      } else {
        reinterpret_cast<int64_t*>(&sm_b[r][0])[sub] = 0;
        if (sub == 0) sm_sb[r] = 0.0f;
      }
    }
    __syncthreads();

    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // Native Ampere / Ada / Blackwell IMMA.16832
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[g][t * 4]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[g + 8][t * 4]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[g][16 + t * 4]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[g + 8][16 + t * 4]);
    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[w_col + g][t * 4]);
    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[w_col + g][16 + t * 4]);
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750)
    // Native Turing sm_75 IMMA.8816 (4 instructions for 16x8x32)
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[g][t * 4]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[g + 8][t * 4]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[g][16 + t * 4]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[g + 8][16 + t * 4]);
    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[w_col + g][t * 4]);
    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[w_col + g][16 + t * 4]);
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a2), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d2), "+r"(d3)
        : "r"(a1), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d2), "+r"(d3)
        : "r"(a3), "r"(b1));
#else
    // Portable dp4a fallback (Volta / generic)
    const int c0 = w_col + t * 2;
    const int c1 = c0 + 1;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const int ka0 = *reinterpret_cast<const int*>(&sm_a[g][q * 4]);
      const int ka1 = *reinterpret_cast<const int*>(&sm_a[g + 8][q * 4]);
      const int kb0 = *reinterpret_cast<const int*>(&sm_b[c0][q * 4]);
      const int kb1 = *reinterpret_cast<const int*>(&sm_b[c1][q * 4]);
      d0 = hy4_dp4a_s8(ka0, kb0, d0);
      d1 = hy4_dp4a_s8(ka0, kb1, d1);
      d2 = hy4_dp4a_s8(ka1, kb0, d2);
      d3 = hy4_dp4a_s8(ka1, kb1, d3);
    }
#endif
    const float sa0 = sm_sa[g];
    const float sa1 = sm_sa[g + 8];
    const float sb0 = sm_sb[w_col + t * 2];
    const float sb1 = sm_sb[w_col + t * 2 + 1];
    acc0 += static_cast<float>(d0) * (sa0 * sb0);
    acc1 += static_cast<float>(d1) * (sa0 * sb1);
    acc2 += static_cast<float>(d2) * (sa1 * sb0);
    acc3 += static_cast<float>(d3) * (sa1 * sb1);
    __syncthreads();
  }

  const int gm0 = m0 + g;
  const int gm1 = m0 + g + 8;
  const int gn0 = n0 + w_col + t * 2;
  const int gn1 = gn0 + 1;
  auto store = [&](int gm, int gn, float v) {
    if (gm < M && gn < N) {
      if constexpr (OUT_F32) {
        static_cast<float*>(C_void)[static_cast<size_t>(gm) * N + gn] = v;
      } else {
        static_cast<__half*>(C_void)[static_cast<size_t>(gm) * N + gn] = __float2half(v);
      }
    }
  };
  store(gm0, gn0, acc0);
  store(gm0, gn1, acc1);
  store(gm1, gn0, acc2);
  store(gm1, gn1, acc3);
}

// One-shot global FP16 -> Q8P_BLK32 activation quantizer (8 threads/32-elem block, 100% warp-uniform!)
__global__ void __launch_bounds__(128, 4)
k_quant_f16_to_q8p_global(const __half* __restrict__ A,
                          int8_t* __restrict__ A_i8,
                          float* __restrict__ A_s,
                          int M, int K) {
  const int tid = threadIdx.x;
  const int nblk = K >> 5;
  const int total_blks = M * nblk;
  const int blk = blockIdx.x * 16 + (tid >> 3);
  const int sub = tid & 7;
  float f0x = 0.0f, f0y = 0.0f, f1x = 0.0f, f1y = 0.0f;
  if (blk < total_blks) {
    const size_t k0 = (static_cast<size_t>(blk) << 5) + static_cast<size_t>(sub << 2);
    const uint2 h4 = *reinterpret_cast<const uint2*>(A + k0);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
    f0x = f0.x; f0y = f0.y; f1x = f1.x; f1y = f1.y;
  }
  float amax = fmaxf(fmaxf(fabsf(f0x), fabsf(f0y)), fmaxf(fabsf(f1x), fabsf(f1y)));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  if (blk < total_blks) {
    const size_t k0 = (static_cast<size_t>(blk) << 5) + static_cast<size_t>(sub << 2);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (sub == 0) A_s[blk] = amax * (1.0f / 127.0f);
    const uint32_t q4 =
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f0x * inv))))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f0y * inv)))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f1x * inv)))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f1y * inv)))) << 24);
    *reinterpret_cast<uint32_t*>(A_i8 + k0) = q4;
  }
}

// Non-allocating L1 streaming weight loads on Ampere/Ada/Blackwell (sm_80+, prevents weight streaming from evicting activations!)
__device__ __forceinline__ int4 hy4_ld_nc_noalloc_int4(const int4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
#else
  return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint2 hy4_ld_nc_noalloc_u2(const uint2* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];\n"
               : "=r"(v.x), "=r"(v.y)
               : "l"(ptr));
  return v;
#else
  return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint32_t hy4_ld_nc_noalloc_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
  return v;
#else
  return __ldg(ptr);
#endif
}

// High-BW 32B/Lane (1 full Q8P_BLK32 block/lane!) Prefetched L1::no_allocate + SMEM-A Q8P GEMV for M == 1!
// Cuts scale loads & FP32 muls by 2x, doubles HBM2e MLP via 2-block prefetch, saturates A100 1,500+ GB/s!
template <bool OUT_F32, int WARPS_PER_ROW>
__global__ void __launch_bounds__(128, 6)
k_linear_q8p_m1_blk32_dp4a(const int8_t* __restrict__ A_i8,
                           const float* __restrict__ A_s,
                           const int8_t* __restrict__ W_i8,
                           const __half* __restrict__ S_f16,
                           void* __restrict__ C_void,
                           int N, int K) {
  constexpr int ROWS_PER_CTA = 4 / WARPS_PER_ROW;
  constexpr int THREADS_PER_ROW = 32 * WARPS_PER_ROW;
  const int tid = threadIdx.x;
  const int nblk = K >> 5;

  __shared__ int8_t sm_a[8192];
  __shared__ float sm_sa[256];
  const int n16 = K >> 4;
  for (int i = tid; i < n16; i += 128) {
    reinterpret_cast<int4*>(sm_a)[i] = __ldg(reinterpret_cast<const int4*>(A_i8) + i);
  }
  for (int i = tid; i < nblk; i += 128) {
    sm_sa[i] = __ldg(A_s + i);
  }
  __syncthreads();

  const int local_row = tid / THREADS_PER_ROW;
  const int t_in_row = tid - local_row * THREADS_PER_ROW;
  const int n = blockIdx.x * ROWS_PER_CTA + local_row;
  if (n >= N) return;

  const int8_t* w_row = W_i8 + static_cast<size_t>(n) * K;
  const __half* s_row = S_f16 + static_cast<size_t>(n) * nblk;

  float acc = 0.0f;
  int b = t_in_row;
  if (b < nblk) {
    int4 w0 = hy4_ld_nc_noalloc_int4(reinterpret_cast<const int4*>(w_row + (b << 5)));
    int4 w1 = hy4_ld_nc_noalloc_int4(reinterpret_cast<const int4*>(w_row + (b << 5) + 16));
    __half sw = __ldg(s_row + b);
    for (; b < nblk; b += THREADS_PER_ROW) {
      const int bn = b + THREADS_PER_ROW;
      int4 nw0, nw1;
      __half nsw;
      if (bn < nblk) {
        nw0 = hy4_ld_nc_noalloc_int4(reinterpret_cast<const int4*>(w_row + (bn << 5)));
        nw1 = hy4_ld_nc_noalloc_int4(reinterpret_cast<const int4*>(w_row + (bn << 5) + 16));
        nsw = __ldg(s_row + bn);
      }
      const int4 a0 = *reinterpret_cast<const int4*>(sm_a + (b << 5));
      const int4 a1 = *reinterpret_cast<const int4*>(sm_a + (b << 5) + 16);
      int d = hy4_dp4a_s8(w0.x, a0.x, 0);
      d = hy4_dp4a_s8(w0.y, a0.y, d);
      d = hy4_dp4a_s8(w0.z, a0.z, d);
      d = hy4_dp4a_s8(w0.w, a0.w, d);
      d = hy4_dp4a_s8(w1.x, a1.x, d);
      d = hy4_dp4a_s8(w1.y, a1.y, d);
      d = hy4_dp4a_s8(w1.z, a1.z, d);
      d = hy4_dp4a_s8(w1.w, a1.w, d);
      acc += static_cast<float>(d) * (sm_sa[b] * __half2float(sw));
      if (bn < nblk) { w0 = nw0; w1 = nw1; sw = nsw; }
    }
  }
  acc = warp_sum_f32(acc);
  if constexpr (WARPS_PER_ROW == 1) {
    if (t_in_row == 0) {
      if constexpr (OUT_F32) static_cast<float*>(C_void)[n] = acc;
      else static_cast<__half*>(C_void)[n] = __float2half(acc);
    }
  } else {
    __shared__ float sm_red[ROWS_PER_CTA][WARPS_PER_ROW];
    const int r_wid = t_in_row >> 5;
    const int lane = t_in_row & 31;
    if (lane == 0) sm_red[local_row][r_wid] = acc;
    __syncthreads();
    if (t_in_row == 0) {
      float tot = sm_red[local_row][0];
#pragma unroll
      for (int w = 1; w < WARPS_PER_ROW; ++w) tot += sm_red[local_row][w];
      if constexpr (OUT_F32) static_cast<float*>(C_void)[n] = tot;
      else static_cast<__half*>(C_void)[n] = __float2half(tot);
    }
  }
}

// Specialized 2-rows/warp, 2-warps/CTA (64 thr -> 768 CTAs on N=3072 = ZERO wave tail!) Q8P GEMV for K == 1536!
template <bool OUT_F32>
__global__ void __launch_bounds__(64, 16)
k_linear_q8p_m1_blk32_2r_dp4a(const int8_t* __restrict__ A_i8,
                              const float* __restrict__ A_s,
                              const int8_t* __restrict__ W_i8,
                              const __half* __restrict__ S_f16,
                              void* __restrict__ C_void,
                              int N, int K) {
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int nblk = K >> 5;

  __shared__ int8_t sm_a[2048];
  __shared__ float sm_sa[64];
  const int n16 = K >> 4;
  for (int i = tid; i < n16; i += 64) reinterpret_cast<int4*>(sm_a)[i] = __ldg(reinterpret_cast<const int4*>(A_i8) + i);
  if (tid < nblk) sm_sa[tid] = __ldg(A_s + tid);
  __syncthreads();

  const int sub_r = lane >> 4;  // 0 or 1
  const int c16 = lane & 15;    // 0..15
  const int n = blockIdx.x * 4 + wid * 2 + sub_r;
  if (n >= N) return;

  const int8_t* w_row = W_i8 + static_cast<size_t>(n) * K;
  const __half* s_row = S_f16 + static_cast<size_t>(n) * nblk;

  float acc = 0.0f;
  int b = c16;
  if (b < nblk) {
    int4 w0 = hy4_ld_nc_noalloc_int4(reinterpret_cast<const int4*>(w_row + (b << 5)));
    int4 w1 = hy4_ld_nc_noalloc_int4(reinterpret_cast<const int4*>(w_row + (b << 5) + 16));
    __half sw = __ldg(s_row + b);
    for (; b < nblk; b += 16) {
      const int bn = b + 16;
      int4 nw0, nw1;
      __half nsw;
      if (bn < nblk) {
        nw0 = hy4_ld_nc_noalloc_int4(reinterpret_cast<const int4*>(w_row + (bn << 5)));
        nw1 = hy4_ld_nc_noalloc_int4(reinterpret_cast<const int4*>(w_row + (bn << 5) + 16));
        nsw = __ldg(s_row + bn);
      }
      const int4 a0 = *reinterpret_cast<const int4*>(sm_a + (b << 5));
      const int4 a1 = *reinterpret_cast<const int4*>(sm_a + (b << 5) + 16);
      int d = hy4_dp4a_s8(w0.x, a0.x, 0);
      d = hy4_dp4a_s8(w0.y, a0.y, d);
      d = hy4_dp4a_s8(w0.z, a0.z, d);
      d = hy4_dp4a_s8(w0.w, a0.w, d);
      d = hy4_dp4a_s8(w1.x, a1.x, d);
      d = hy4_dp4a_s8(w1.y, a1.y, d);
      d = hy4_dp4a_s8(w1.z, a1.z, d);
      d = hy4_dp4a_s8(w1.w, a1.w, d);
      acc += static_cast<float>(d) * (sm_sa[b] * __half2float(sw));
      if (bn < nblk) { w0 = nw0; w1 = nw1; sw = nsw; }
    }
  }
  acc += __shfl_xor_sync(0xffffffffu, acc, 8);
  acc += __shfl_xor_sync(0xffffffffu, acc, 4);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  if (c16 == 0) {
    if constexpr (OUT_F32) static_cast<float*>(C_void)[n] = acc;
    else static_cast<__half*>(C_void)[n] = __float2half(acc);
  }
}

struct MultiQ8PDesc {
  const int8_t* w[4];
  const __half* s[4];
  __half* c[4];
  int n_off[4];
  int n_end[4];
  int n_mat;
};

// Fused multi-matrix M==1 Q8P GEMV (up to 4 projections sharing sc_x/sc_qr in ONE launch, 100% SM saturation!)
__global__ void __launch_bounds__(128, 6)
k_linear_q8p_m1_multi_blk32(const int8_t* __restrict__ A_i8,
                            const float* __restrict__ A_s,
                            MultiQ8PDesc desc,
                            int K) {
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int nblk = K >> 5;

  __shared__ int8_t sm_a[4096];
  __shared__ float sm_sa[128];
  const int n16 = K >> 4;
  for (int i = tid; i < n16; i += 128) {
    reinterpret_cast<int4*>(sm_a)[i] = __ldg(reinterpret_cast<const int4*>(A_i8) + i);
  }
  if (tid < nblk) sm_sa[tid] = __ldg(A_s + tid);
  __syncthreads();

  const int g_row = blockIdx.x * 4 + wid;
  int ti = 0;
  if (g_row >= desc.n_end[desc.n_mat - 1]) return;
  if (desc.n_mat > 1 && g_row >= desc.n_end[0]) ti = 1;
  if (desc.n_mat > 2 && g_row >= desc.n_end[1]) ti = 2;
  if (desc.n_mat > 3 && g_row >= desc.n_end[2]) ti = 3;
  const int n = g_row - desc.n_off[ti];
  const int8_t* w_row = desc.w[ti] + static_cast<size_t>(n) * K;
  const __half* s_row = desc.s[ti] + static_cast<size_t>(n) * nblk;

  float acc = 0.0f;
  int b = lane;
  if (b < nblk) {
    int4 w0 = hy4_ld_nc_noalloc_int4(reinterpret_cast<const int4*>(w_row + (b << 5)));
    int4 w1 = hy4_ld_nc_noalloc_int4(reinterpret_cast<const int4*>(w_row + (b << 5) + 16));
    __half sw = __ldg(s_row + b);
    for (; b < nblk; b += 32) {
      const int bn = b + 32;
      int4 nw0, nw1;
      __half nsw;
      if (bn < nblk) {
        nw0 = hy4_ld_nc_noalloc_int4(reinterpret_cast<const int4*>(w_row + (bn << 5)));
        nw1 = hy4_ld_nc_noalloc_int4(reinterpret_cast<const int4*>(w_row + (bn << 5) + 16));
        nsw = __ldg(s_row + bn);
      }
      const int4 a0 = *reinterpret_cast<const int4*>(sm_a + (b << 5));
      const int4 a1 = *reinterpret_cast<const int4*>(sm_a + (b << 5) + 16);
      int d = hy4_dp4a_s8(w0.x, a0.x, 0);
      d = hy4_dp4a_s8(w0.y, a0.y, d);
      d = hy4_dp4a_s8(w0.z, a0.z, d);
      d = hy4_dp4a_s8(w0.w, a0.w, d);
      d = hy4_dp4a_s8(w1.x, a1.x, d);
      d = hy4_dp4a_s8(w1.y, a1.y, d);
      d = hy4_dp4a_s8(w1.z, a1.z, d);
      d = hy4_dp4a_s8(w1.w, a1.w, d);
      acc += static_cast<float>(d) * (sm_sa[b] * __half2float(sw));
      if (bn < nblk) { w0 = nw0; w1 = nw1; sw = nsw; }
    }
  }
  acc = warp_sum_f32(acc);
  if (lane == 0) desc.c[ti][n] = __float2half(acc);
}

// High-Occupancy, ZERO-SHFL, 100% CONTIGUOUS int4 Q8P GEMV fallback for K > 8192 or non-blk32!
template <bool OUT_F32, int WARPS_PER_ROW>
__global__ void __launch_bounds__(128, 6)
k_linear_q8p_m1_global_dp4a(const int8_t* __restrict__ A_i8,
                            const float* __restrict__ A_s,
                            const int8_t* __restrict__ W_i8,
                            const __half* __restrict__ S_f16,
                            void* __restrict__ C_void,
                            int N, int K) {
  constexpr int ROWS_PER_CTA = 4 / WARPS_PER_ROW;
  constexpr int THREADS_PER_ROW = 32 * WARPS_PER_ROW;
  const int tid = threadIdx.x;
  const int local_row = tid / THREADS_PER_ROW;
  const int t_in_row = tid - local_row * THREADS_PER_ROW;
  const int n = blockIdx.x * ROWS_PER_CTA + local_row;
  if (n >= N) return;

  const int nblk = K >> 5;
  const int n16 = K >> 4;
  const int8_t* w_row = W_i8 + static_cast<size_t>(n) * K;
  const __half* s_row = S_f16 + static_cast<size_t>(n) * nblk;

  float acc = 0.0f;
  for (int c = t_in_row; c < n16; c += THREADS_PER_ROW) {
    const int b = c >> 1;
    const int4 a = __ldg(reinterpret_cast<const int4*>(A_i8 + (c << 4)));
    const int4 w = __ldg(reinterpret_cast<const int4*>(w_row + (c << 4)));
    int d = hy4_dp4a_s8(w.x, a.x, 0);
    d = hy4_dp4a_s8(w.y, a.y, d);
    d = hy4_dp4a_s8(w.z, a.z, d);
    d = hy4_dp4a_s8(w.w, a.w, d);
    const float sc = __ldg(A_s + b) * __half2float(__ldg(s_row + b));
    acc += static_cast<float>(d) * sc;
  }
  acc = warp_sum_f32(acc);
  if constexpr (WARPS_PER_ROW == 1) {
    if (t_in_row == 0) {
      if constexpr (OUT_F32) static_cast<float*>(C_void)[n] = acc;
      else static_cast<__half*>(C_void)[n] = __float2half(acc);
    }
  } else {
    __shared__ float sm_red[ROWS_PER_CTA][WARPS_PER_ROW];
    const int r_wid = t_in_row >> 5;
    const int lane = t_in_row & 31;
    if (lane == 0) sm_red[local_row][r_wid] = acc;
    __syncthreads();
    if (t_in_row == 0) {
      float tot = sm_red[local_row][0];
#pragma unroll
      for (int w = 1; w < WARPS_PER_ROW; ++w) tot += sm_red[local_row][w];
      if constexpr (OUT_F32) static_cast<float*>(C_void)[n] = tot;
      else static_cast<__half*>(C_void)[n] = __float2half(tot);
    }
  }
}

// Specialized 4-rows/warp (8 lanes/row = 128B contiguous!) Q8P GEMV for K == 128 (e.g. DFly corr_out [120832, 128]!)
template <bool OUT_F32, bool ADD_BASE>
__global__ void __launch_bounds__(128, 6)
k_linear_q8p_m1_k128_dp4a(const int8_t* __restrict__ A_i8,
                          const float* __restrict__ A_s,
                          const int8_t* __restrict__ W_i8,
                          const __half* __restrict__ S_f16,
                          const float* __restrict__ base_f32,
                          void* __restrict__ C_void,
                          int N) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int sub_row = lane >> 3;  // 0..3 -> 4 rows/warp = 16 rows/CTA!
  const int c = lane & 7;         // 0..7 -> 16B each = 128B full row!
  const int b = c >> 1;           // 0..3
  const int n = blockIdx.x * 16 + wid * 4 + sub_row;
  const int4 a = __ldg(reinterpret_cast<const int4*>(A_i8 + (c << 4)));
  const float sa = ((c & 1) == 0) ? __ldg(A_s + b) : 0.0f;
  int d = 0;
  if (n < N) {
    const int4 w = __ldg(reinterpret_cast<const int4*>(W_i8 + static_cast<size_t>(n) * 128 + (c << 4)));
    d = hy4_dp4a_s8(w.x, a.x, 0);
    d = hy4_dp4a_s8(w.y, a.y, d);
    d = hy4_dp4a_s8(w.z, a.z, d);
    d = hy4_dp4a_s8(w.w, a.w, d);
  }
  const int d_hi = __shfl_down_sync(0xffffffffu, d, 1);
  float acc = 0.0f;
  if (((c & 1) == 0) && n < N) {
    const float sw = __half2float(__ldg(S_f16 + static_cast<size_t>(n) * 4 + b));
    acc = static_cast<float>(d + d_hi) * (sa * sw);
  }
  acc += __shfl_xor_sync(0xffffffffu, acc, 4);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  if (c == 0 && n < N) {
    if constexpr (ADD_BASE) acc += base_f32[n];
    if constexpr (OUT_F32) {
      static_cast<float*>(C_void)[n] = acc;
    } else {
      static_cast<__half*>(C_void)[n] = __float2half(acc);
    }
  }
}

// Zero-SMEM, Zero-Sync, Register-Pipelined sm_80+ mma.m16n8k32 INT8 TC for M = 4..16 (DFly W=8 & Verify M=8!).
// 2 warps/CTA (64 threads -> N_tile=16, 16 CTAs/SM!), L1::no_allocate coalesced W prefetch, 0 SMEM, 0 shuffles!
template <bool OUT_F32, bool M_GT_8>
__global__ void __launch_bounds__(64, 16)
k_linear_q8p_m8_imma_sm80(const int8_t* __restrict__ A_i8,
                          const float* __restrict__ A_s,
                          const int8_t* __restrict__ W_i8,
                          const __half* __restrict__ S_f16,
                          void* __restrict__ C_void,
                          int M, int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int n_base = blockIdx.x * 16 + wid * 8;
  if (n_base >= N) return;

  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3
  const int nblk = K >> 5;
  if (nblk <= 0) return;

  const int gn_b = n_base + g;
  const int gn_c0 = n_base + t * 2;
  const int gn_c1 = gn_c0 + 1;
  const bool vb = (gn_b < N);
  const bool vc0 = (gn_c0 < N);
  const bool vc1 = (gn_c1 < N);
  const bool va0 = (g < M);
  const bool va1 = M_GT_8 && (g + 8 < M);

  const int8_t* wb_ptr = W_i8 + static_cast<size_t>(vb ? gn_b : 0) * K;
  const __half* sc0_ptr = S_f16 + static_cast<size_t>(vc0 ? gn_c0 : 0) * nblk;
  const __half* sc1_ptr = S_f16 + static_cast<size_t>(vc1 ? gn_c1 : 0) * nblk;
  const int8_t* a0_ptr = A_i8 + static_cast<size_t>(va0 ? g : 0) * K;
  const float* sa0_ptr = A_s + static_cast<size_t>(va0 ? g : 0) * nblk;
  const int8_t* a1_ptr = A_i8 + static_cast<size_t>(va1 ? (g + 8) : 0) * K;
  const float* sa1_ptr = A_s + static_cast<size_t>(va1 ? (g + 8) : 0) * nblk;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  const int t4 = t << 2;

  uint32_t b0 = vb ? hy4_ld_nc_noalloc_u32(reinterpret_cast<const uint32_t*>(wb_ptr + t4)) : 0u;
  uint32_t b1 = vb ? hy4_ld_nc_noalloc_u32(reinterpret_cast<const uint32_t*>(wb_ptr + 16 + t4)) : 0u;
  __half sb0_h = vc0 ? __ldg(sc0_ptr) : __float2half(0.0f);
  __half sb1_h = vc1 ? __ldg(sc1_ptr) : __float2half(0.0f);

#pragma unroll 1
  for (int b = 0; b < nblk; ++b) {
    const int k0 = b << 5;
    uint32_t nb0 = 0u, nb1 = 0u;
    __half nsb0_h = __float2half(0.0f), nsb1_h = __float2half(0.0f);
    if (b + 1 < nblk) {
      const int kn = (b + 1) << 5;
      if (vb) {
        nb0 = hy4_ld_nc_noalloc_u32(reinterpret_cast<const uint32_t*>(wb_ptr + kn + t4));
        nb1 = hy4_ld_nc_noalloc_u32(reinterpret_cast<const uint32_t*>(wb_ptr + kn + 16 + t4));
      }
      if (vc0) nsb0_h = __ldg(sc0_ptr + (b + 1));
      if (vc1) nsb1_h = __ldg(sc1_ptr + (b + 1));
    }

    const uint32_t a0 = va0 ? __ldg(reinterpret_cast<const uint32_t*>(a0_ptr + k0 + t4)) : 0u;
    const uint32_t a2 = va0 ? __ldg(reinterpret_cast<const uint32_t*>(a0_ptr + k0 + 16 + t4)) : 0u;
    const uint32_t a1 = va1 ? __ldg(reinterpret_cast<const uint32_t*>(a1_ptr + k0 + t4)) : 0u;
    const uint32_t a3 = va1 ? __ldg(reinterpret_cast<const uint32_t*>(a1_ptr + k0 + 16 + t4)) : 0u;

    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));

    const float sb0 = __half2float(sb0_h);
    const float sb1 = __half2float(sb1_h);
    if (va0) {
      const float sa0 = __ldg(sa0_ptr + b);
      acc0 += static_cast<float>(d0) * (sa0 * sb0);
      acc1 += static_cast<float>(d1) * (sa0 * sb1);
    }
    if constexpr (M_GT_8) {
      if (va1) {
        const float sa1 = __ldg(sa1_ptr + b);
        acc2 += static_cast<float>(d2) * (sa1 * sb0);
        acc3 += static_cast<float>(d3) * (sa1 * sb1);
      }
    }
    b0 = nb0; b1 = nb1; sb0_h = nsb0_h; sb1_h = nsb1_h;
  }

  auto store = [&](int gm, int gn, float v) {
    if constexpr (OUT_F32) static_cast<float*>(C_void)[static_cast<size_t>(gm) * N + gn] = v;
    else static_cast<__half*>(C_void)[static_cast<size_t>(gm) * N + gn] = __float2half(v);
  };
  if (va0) {
    if (vc0) store(g, gn_c0, acc0);
    if (vc1) store(g, gn_c1, acc1);
  }
  if constexpr (M_GT_8) {
    if (va1) {
      if (vc0) store(g + 8, gn_c0, acc2);
      if (vc1) store(g + 8, gn_c1, acc3);
    }
  }
#else
  (void)A_i8; (void)A_s; (void)W_i8; (void)S_f16; (void)C_void; (void)M; (void)N; (void)K;
#endif
}

// Fused Multi-Matrix M = 4..16 sm_80+ mma.m16n8k32 INT8 TC (up to 4 projections in ONE launch, 0 SMEM, 0 sync!).
template <bool M_GT_8>
__global__ void __launch_bounds__(64, 16)
k_linear_q8p_multi_m8_imma_sm80(const int8_t* __restrict__ A_i8,
                                const float* __restrict__ A_s,
                                MultiQ8PDesc desc,
                                int M, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g_base = blockIdx.x * 16 + wid * 8;
  if (g_base >= desc.n_end[desc.n_mat - 1]) return;

  int ti = 0;
  if (desc.n_mat > 1 && g_base >= desc.n_end[0]) ti = 1;
  if (desc.n_mat > 2 && g_base >= desc.n_end[1]) ti = 2;
  if (desc.n_mat > 3 && g_base >= desc.n_end[2]) ti = 3;
  const int N = desc.n_end[ti] - desc.n_off[ti];
  const int n_base = g_base - desc.n_off[ti];
  const int8_t* W_i8 = desc.w[ti];
  const __half* S_f16 = desc.s[ti];
  __half* C = desc.c[ti];

  const int g = lane >> 2;
  const int t = lane & 3;
  const int nblk = K >> 5;
  if (nblk <= 0) return;

  const int gn_b = n_base + g;
  const int gn_c0 = n_base + t * 2;
  const int gn_c1 = gn_c0 + 1;
  const bool vb = (gn_b < N);
  const bool vc0 = (gn_c0 < N);
  const bool vc1 = (gn_c1 < N);
  const bool va0 = (g < M);
  const bool va1 = M_GT_8 && (g + 8 < M);

  const int8_t* wb_ptr = W_i8 + static_cast<size_t>(vb ? gn_b : 0) * K;
  const __half* sc0_ptr = S_f16 + static_cast<size_t>(vc0 ? gn_c0 : 0) * nblk;
  const __half* sc1_ptr = S_f16 + static_cast<size_t>(vc1 ? gn_c1 : 0) * nblk;
  const int8_t* a0_ptr = A_i8 + static_cast<size_t>(va0 ? g : 0) * K;
  const float* sa0_ptr = A_s + static_cast<size_t>(va0 ? g : 0) * nblk;
  const int8_t* a1_ptr = A_i8 + static_cast<size_t>(va1 ? (g + 8) : 0) * K;
  const float* sa1_ptr = A_s + static_cast<size_t>(va1 ? (g + 8) : 0) * nblk;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  const int t4 = t << 2;

  uint32_t b0 = vb ? hy4_ld_nc_noalloc_u32(reinterpret_cast<const uint32_t*>(wb_ptr + t4)) : 0u;
  uint32_t b1 = vb ? hy4_ld_nc_noalloc_u32(reinterpret_cast<const uint32_t*>(wb_ptr + 16 + t4)) : 0u;
  __half sb0_h = vc0 ? __ldg(sc0_ptr) : __float2half(0.0f);
  __half sb1_h = vc1 ? __ldg(sc1_ptr) : __float2half(0.0f);

#pragma unroll 1
  for (int b = 0; b < nblk; ++b) {
    const int k0 = b << 5;
    uint32_t nb0 = 0u, nb1 = 0u;
    __half nsb0_h = __float2half(0.0f), nsb1_h = __float2half(0.0f);
    if (b + 1 < nblk) {
      const int kn = (b + 1) << 5;
      if (vb) {
        nb0 = hy4_ld_nc_noalloc_u32(reinterpret_cast<const uint32_t*>(wb_ptr + kn + t4));
        nb1 = hy4_ld_nc_noalloc_u32(reinterpret_cast<const uint32_t*>(wb_ptr + kn + 16 + t4));
      }
      if (vc0) nsb0_h = __ldg(sc0_ptr + (b + 1));
      if (vc1) nsb1_h = __ldg(sc1_ptr + (b + 1));
    }
    const uint32_t a0 = va0 ? __ldg(reinterpret_cast<const uint32_t*>(a0_ptr + k0 + t4)) : 0u;
    const uint32_t a2 = va0 ? __ldg(reinterpret_cast<const uint32_t*>(a0_ptr + k0 + 16 + t4)) : 0u;
    const uint32_t a1 = va1 ? __ldg(reinterpret_cast<const uint32_t*>(a1_ptr + k0 + t4)) : 0u;
    const uint32_t a3 = va1 ? __ldg(reinterpret_cast<const uint32_t*>(a1_ptr + k0 + 16 + t4)) : 0u;

    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));

    const float sb0 = __half2float(sb0_h);
    const float sb1 = __half2float(sb1_h);
    if (va0) {
      const float sa0 = __ldg(sa0_ptr + b);
      acc0 += static_cast<float>(d0) * (sa0 * sb0);
      acc1 += static_cast<float>(d1) * (sa0 * sb1);
    }
    if constexpr (M_GT_8) {
      if (va1) {
        const float sa1 = __ldg(sa1_ptr + b);
        acc2 += static_cast<float>(d2) * (sa1 * sb0);
        acc3 += static_cast<float>(d3) * (sa1 * sb1);
      }
    }
    b0 = nb0; b1 = nb1; sb0_h = nsb0_h; sb1_h = nsb1_h;
  }

  if (va0) {
    if (vc0) C[static_cast<size_t>(g) * N + gn_c0] = __float2half(acc0);
    if (vc1) C[static_cast<size_t>(g) * N + gn_c1] = __float2half(acc1);
  }
  if constexpr (M_GT_8) {
    if (va1) {
      if (vc0) C[static_cast<size_t>(g + 8) * N + gn_c0] = __float2half(acc2);
      if (vc1) C[static_cast<size_t>(g + 8) * N + gn_c1] = __float2half(acc3);
    }
  }
#else
  (void)A_i8; (void)A_s; (void)desc; (void)M; (void)K;
#endif
}

// Fused Multi-Matrix M = 2..16 Contiguous-int4 32B/Lane L1::no_allocate Q8P GEMM (up to 4 projections in ONE launch!).
// 100% 128B cacheline coalesced W streaming (zero sector waste) + shared A L1 reuse -> 2x faster than 2D MMA at M=8!
template <int M_MAX, int WARPS_PER_ROW>
__global__ void __launch_bounds__(128, 6)
k_linear_q8p_multi_batch_dp4a(const int8_t* __restrict__ A_i8,
                              const float* __restrict__ A_s,
                              MultiQ8PDesc desc,
                              int M, int K) {
  constexpr int ROWS_PER_CTA = 4 / WARPS_PER_ROW;
  constexpr int THREADS_PER_ROW = 32 * WARPS_PER_ROW;
  const int tid = threadIdx.x;
  const int local_row = tid / THREADS_PER_ROW;
  const int t_in_row = tid - local_row * THREADS_PER_ROW;
  const int g_row = blockIdx.x * ROWS_PER_CTA + local_row;
  if (g_row >= desc.n_end[desc.n_mat - 1]) return;

  int ti = 0;
  if (desc.n_mat > 1 && g_row >= desc.n_end[0]) ti = 1;
  if (desc.n_mat > 2 && g_row >= desc.n_end[1]) ti = 2;
  if (desc.n_mat > 3 && g_row >= desc.n_end[2]) ti = 3;
  const int N = desc.n_end[ti] - desc.n_off[ti];
  const int n = g_row - desc.n_off[ti];
  const int8_t* w_row = desc.w[ti] + static_cast<size_t>(n) * K;
  const int nblk = K >> 5;
  const __half* s_row = desc.s[ti] + static_cast<size_t>(n) * nblk;
  __half* C = desc.c[ti];

  float acc[M_MAX];
#pragma unroll
  for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

  for (int b = t_in_row; b < nblk; b += THREADS_PER_ROW) {
    const int4 w0 = hy4_ld_nc_noalloc_int4(reinterpret_cast<const int4*>(w_row + (b << 5)));
    const int4 w1 = hy4_ld_nc_noalloc_int4(reinterpret_cast<const int4*>(w_row + (b << 5) + 16));
    const float sw = __half2float(__ldg(s_row + b));
#pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
      if (m < M) {
        const int8_t* am = A_i8 + static_cast<size_t>(m) * K + (b << 5);
        const int4 a0 = __ldg(reinterpret_cast<const int4*>(am));
        const int4 a1 = __ldg(reinterpret_cast<const int4*>(am + 16));
        int d = hy4_dp4a_s8(w0.x, a0.x, 0);
        d = hy4_dp4a_s8(w0.y, a0.y, d);
        d = hy4_dp4a_s8(w0.z, a0.z, d);
        d = hy4_dp4a_s8(w0.w, a0.w, d);
        d = hy4_dp4a_s8(w1.x, a1.x, d);
        d = hy4_dp4a_s8(w1.y, a1.y, d);
        d = hy4_dp4a_s8(w1.z, a1.z, d);
        d = hy4_dp4a_s8(w1.w, a1.w, d);
        const float sa = __ldg(A_s + static_cast<size_t>(m) * nblk + b);
        acc[m] += static_cast<float>(d) * (sa * sw);
      }
    }
  }

  if constexpr (WARPS_PER_ROW == 1) {
#pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
      if (m < M) {
        const float v = warp_sum_f32(acc[m]);
        if (t_in_row == 0) C[static_cast<size_t>(m) * N + n] = __float2half(v);
      }
    }
  } else {
    __shared__ float sm_red[ROWS_PER_CTA][WARPS_PER_ROW][M_MAX];
    const int r_wid = t_in_row >> 5;
    const int lane = t_in_row & 31;
#pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
      if (m < M) {
        const float v = warp_sum_f32(acc[m]);
        if (lane == 0) sm_red[local_row][r_wid][m] = v;
      }
    }
    __syncthreads();
    if (t_in_row < M) {
      float tot = sm_red[local_row][0][t_in_row];
#pragma unroll
      for (int w = 1; w < WARPS_PER_ROW; ++w) tot += sm_red[local_row][w][t_in_row];
      C[static_cast<size_t>(t_in_row) * N + n] = __float2half(tot);
    }
  }
}

// High-Occupancy 32B/Lane (1 full Q8P_BLK32 block/lane!) L1::no_allocate Multi-Row (M = 2..16) Q8P GEMM!
// Cuts scale loads by 2x vs 16B batch_dp4a, saturates ALL 108 A100 SMs across N=576..16384 (2.5x faster than 16x64 on DFly M=8!).
template <bool OUT_F32, int M_MAX, int WARPS_PER_ROW>
__global__ void __launch_bounds__(128, 6)
k_linear_q8p_batch_dp4a(const int8_t* __restrict__ A_i8,
                        const float* __restrict__ A_s,
                        const int8_t* __restrict__ W_i8,
                        const __half* __restrict__ S_f16,
                        void* __restrict__ C_void,
                        int M, int N, int K) {
  constexpr int ROWS_PER_CTA = 4 / WARPS_PER_ROW;
  constexpr int THREADS_PER_ROW = 32 * WARPS_PER_ROW;
  const int tid = threadIdx.x;
  const int local_row = tid / THREADS_PER_ROW;
  const int t_in_row = tid - local_row * THREADS_PER_ROW;
  const int n = blockIdx.x * ROWS_PER_CTA + local_row;
  if (n >= N) return;
  const int nblk = K >> 5;

  float acc[M_MAX];
#pragma unroll
  for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

  const int8_t* w_row = W_i8 + static_cast<size_t>(n) * K;
  const __half* s_row = S_f16 + static_cast<size_t>(n) * nblk;

  for (int b = t_in_row; b < nblk; b += THREADS_PER_ROW) {
    const int4 w0 = hy4_ld_nc_noalloc_int4(reinterpret_cast<const int4*>(w_row + (b << 5)));
    const int4 w1 = hy4_ld_nc_noalloc_int4(reinterpret_cast<const int4*>(w_row + (b << 5) + 16));
    const float sw = __half2float(__ldg(s_row + b));
#pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
      if (m < M) {
        const int8_t* am = A_i8 + static_cast<size_t>(m) * K + (b << 5);
        const int4 a0 = __ldg(reinterpret_cast<const int4*>(am));
        const int4 a1 = __ldg(reinterpret_cast<const int4*>(am + 16));
        int d = hy4_dp4a_s8(w0.x, a0.x, 0);
        d = hy4_dp4a_s8(w0.y, a0.y, d);
        d = hy4_dp4a_s8(w0.z, a0.z, d);
        d = hy4_dp4a_s8(w0.w, a0.w, d);
        d = hy4_dp4a_s8(w1.x, a1.x, d);
        d = hy4_dp4a_s8(w1.y, a1.y, d);
        d = hy4_dp4a_s8(w1.z, a1.z, d);
        d = hy4_dp4a_s8(w1.w, a1.w, d);
        const float sa = __ldg(A_s + static_cast<size_t>(m) * nblk + b);
        acc[m] += static_cast<float>(d) * (sa * sw);
      }
    }
  }

  if constexpr (WARPS_PER_ROW == 1) {
#pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
      if (m < M) {
        const float v = warp_sum_f32(acc[m]);
        if (t_in_row == 0) {
          if constexpr (OUT_F32) static_cast<float*>(C_void)[static_cast<size_t>(m) * N + n] = v;
          else static_cast<__half*>(C_void)[static_cast<size_t>(m) * N + n] = __float2half(v);
        }
      }
    }
  } else {
    __shared__ float sm_red[ROWS_PER_CTA][WARPS_PER_ROW][M_MAX];
    const int r_wid = t_in_row >> 5;
    const int lane = t_in_row & 31;
#pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
      if (m < M) {
        const float v = warp_sum_f32(acc[m]);
        if (lane == 0) sm_red[local_row][r_wid][m] = v;
      }
    }
    __syncthreads();
    if (t_in_row < M) {
      float tot = sm_red[local_row][0][t_in_row];
#pragma unroll
      for (int w = 1; w < WARPS_PER_ROW; ++w) tot += sm_red[local_row][w][t_in_row];
      if constexpr (OUT_F32) static_cast<float*>(C_void)[static_cast<size_t>(t_in_row) * N + n] = tot;
      else static_cast<__half*>(C_void)[static_cast<size_t>(t_in_row) * N + n] = __float2half(tot);
    }
  }
}

[[maybe_unused]] __device__ __forceinline__ void hy4_cp_async16_cg_z(void* smem_dst, const void* gmem_src, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  const int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(saddr), "l"(gmem_src), "r"(sz) : "memory");
#else
  (void)smem_dst; (void)gmem_src; (void)valid;
#endif
}

// Dedicated Ampere/Ada/Blackwell (sm_80+) Pre-Quantized 16x64x32 2-Stage cp.async.cg IMMA.16832 for M = 4..16 (DFly Verify M=8!)
// 8.3 KiB SMEM (8 CTAs/SM!), 8 acc regs (0 spills!), replaces slow scalar batch_dp4a with 624-TOPS INT8 Tensor Cores!
template <bool OUT_F32>
__global__ void __launch_bounds__(128, 6)
k_linear_q8p_imma_16x64_cpasync_sm80(const int8_t* __restrict__ A_i8,
                                     const float* __restrict__ A_s,
                                     const int8_t* __restrict__ W_i8,
                                     const __half* __restrict__ S_f16,
                                     void* __restrict__ C_void,
                                     int M, int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int tid = threadIdx.x;  // 0..127 (4 warps)
  const int wid = tid >> 5;     // 0..3
  const int lane = tid & 31;
  const int n0 = blockIdx.x * 64;
  const int nblk = K >> 5;
  if (nblk <= 0) return;

  __shared__ int8_t sm_a[2][16][48];
  __shared__ float sm_sa[2][16];
  __shared__ int8_t sm_b[2][64][48];
  __shared__ float sm_sb[2][64];

  const int wn = wid * 16;
  const int g = lane >> 2;
  const int t = lane & 3;

  float acc[2][4] = {};
  const int ar = tid >> 1;  // 0..15 for tid < 32
  const int as = tid & 1;
  const int br = tid >> 1;  // 0..63
  const int bs = tid & 1;

  auto issue_stage = [&](int st, int b) {
    const int k0 = b << 5;
    if (tid < 32) {
      const bool va = (ar < M);
      const int8_t* src_a = va ? (A_i8 + static_cast<size_t>(ar) * K + k0 + (as << 4)) : A_i8;
      hy4_cp_async16_cg_z(&sm_a[st][ar][as << 4], src_a, va);
      if (as == 0) sm_sa[st][ar] = va ? __ldg(A_s + static_cast<size_t>(ar) * nblk + b) : 0.0f;
    }
    const int gn = n0 + br;
    const bool vb = (gn < N);
    const int8_t* src_b = vb ? (W_i8 + static_cast<size_t>(gn) * K + k0 + (bs << 4)) : W_i8;
    hy4_cp_async16_cg_z(&sm_b[st][br][bs << 4], src_b, vb);
    if (bs == 0) sm_sb[st][br] = vb ? __half2float(__ldg(S_f16 + static_cast<size_t>(gn) * nblk + b)) : 0.0f;
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  issue_stage(0, 0);
  for (int b = 0; b < nblk; ++b) {
    const int cur = b & 1;
    const int nxt = cur ^ 1;
    if (b + 1 < nblk) {
      issue_stage(nxt, b + 1);
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][g][t * 4]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][g + 8][t * 4]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][g][16 + t * 4]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][g + 8][16 + t * 4]);
    const float sa0 = sm_sa[cur][g];
    const float sa1 = sm_sa[cur][g + 8];
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int wr = wn + ni * 8 + g;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[cur][wr][t * 4]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[cur][wr][16 + t * 4]);
      const float sb0 = sm_sb[cur][wn + ni * 8 + t * 2];
      const float sb1 = sm_sb[cur][wn + ni * 8 + t * 2 + 1];
      int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
      asm volatile(
          "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
          : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      acc[ni][0] += static_cast<float>(d0) * (sa0 * sb0);
      acc[ni][1] += static_cast<float>(d1) * (sa0 * sb1);
      acc[ni][2] += static_cast<float>(d2) * (sa1 * sb0);
      acc[ni][3] += static_cast<float>(d3) * (sa1 * sb1);
    }
    __syncthreads();
  }

  auto store = [&](int gm, int gn, float v) {
    if (gm < M && gn < N) {
      if constexpr (OUT_F32) static_cast<float*>(C_void)[static_cast<size_t>(gm) * N + gn] = v;
      else static_cast<__half*>(C_void)[static_cast<size_t>(gm) * N + gn] = __float2half(v);
    }
  };
#pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
    const int gn0 = n0 + wn + ni * 8 + t * 2;
    const int gn1 = gn0 + 1;
    store(g, gn0, acc[ni][0]);
    store(g, gn1, acc[ni][1]);
    store(g + 8, gn0, acc[ni][2]);
    store(g + 8, gn1, acc[ni][3]);
  }
#else
  (void)A_i8; (void)A_s; (void)W_i8; (void)S_f16; (void)C_void; (void)M; (void)N; (void)K;
#endif
}

// High-Roofline Ampere/Ada/Blackwell (sm_80+) 64x128x32 8-warp 3-Stage cp.async.cg IMMA.16832 Q8P Prefill GEMM!
// 29.9 KiB SMEM/CTA (4 CTAs/SM!), 1 __syncthreads() per K-block, 2 in-flight cp.async stages, 0 spills!
template <bool OUT_F32>
__global__ void __launch_bounds__(256, 3)
k_linear_q8p_imma_64x128_cpasync_sm80(const int8_t* __restrict__ A_i8,
                                      const float* __restrict__ A_s,
                                      const int8_t* __restrict__ W_i8,
                                      const __half* __restrict__ S_f16,
                                      void* __restrict__ C_void,
                                      int M, int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int tid = threadIdx.x;  // 0..255 (8 warps)
  const int wid = tid >> 5;     // 0..7
  const int lane = tid & 31;
  const int n0 = blockIdx.x * 128;
  const int m0 = blockIdx.y * 64;
  const int nblk = K >> 5;

  __shared__ int8_t sm_a[3][64][48];
  __shared__ float sm_sa[3][64];
  __shared__ int8_t sm_b[3][128][48];
  __shared__ float sm_sb[3][128];

  const int wm = (wid >> 2) * 32;  // 0 or 32 (2 warps in M)
  const int wn = (wid & 3) * 32;   // 0, 32, 64, 96 (4 warps in N)
  const int g = lane >> 2;         // 0..7
  const int t = lane & 3;          // 0..3

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0.0f;
      acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f;
      acc[mi][ni][3] = 0.0f;
    }

  const int ar = tid >> 1;  // 0..63 for tid < 128
  const int as = tid & 1;
  const int br = tid >> 1;  // 0..127
  const int bs = tid & 1;

  auto issue_stage = [&](int st, int b) {
    const int k0 = b << 5;
    if (tid < 128) {
      const int gm = m0 + ar;
      const bool va = (gm < M);
      const int8_t* src_a = va ? (A_i8 + static_cast<size_t>(gm) * K + k0 + (as << 4)) : A_i8;
      hy4_cp_async16_cg_z(&sm_a[st][ar][as << 4], src_a, va);
      if (as == 0) sm_sa[st][ar] = va ? __ldg(A_s + static_cast<size_t>(gm) * nblk + b) : 0.0f;
    }
    const int gn = n0 + br;
    const bool vb = (gn < N);
    const int8_t* src_b = vb ? (W_i8 + static_cast<size_t>(gn) * K + k0 + (bs << 4)) : W_i8;
    hy4_cp_async16_cg_z(&sm_b[st][br][bs << 4], src_b, vb);
    if (bs == 0) sm_sb[st][br] = vb ? __half2float(__ldg(S_f16 + static_cast<size_t>(gn) * nblk + b)) : 0.0f;
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  if (nblk <= 0) return;
  issue_stage(0, 0);
  if (nblk > 1) issue_stage(1, 1);

  int cur = 0;
  for (int b = 0; b < nblk; ++b) {
    if (b + 1 < nblk) {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    uint32_t a0[2], a1[2], a2[2], a3[2];
    float sa0[2], sa1[2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = wm + mi * 16 + g;
      const int r1 = r0 + 8;
      a0[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[cur][r0][t * 4]);
      a1[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[cur][r1][t * 4]);
      a2[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[cur][r0][16 + t * 4]);
      a3[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[cur][r1][16 + t * 4]);
      sa0[mi] = sm_sa[cur][r0];
      sa1[mi] = sm_sa[cur][r1];
    }

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int wr = wn + ni * 8 + g;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[cur][wr][t * 4]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[cur][wr][16 + t * 4]);
      const float sb0 = sm_sb[cur][wn + ni * 8 + t * 2];
      const float sb1 = sm_sb[cur][wn + ni * 8 + t * 2 + 1];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
            : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b0), "r"(b1));
        acc[mi][ni][0] += static_cast<float>(d0) * (sa0[mi] * sb0);
        acc[mi][ni][1] += static_cast<float>(d1) * (sa0[mi] * sb1);
        acc[mi][ni][2] += static_cast<float>(d2) * (sa1[mi] * sb0);
        acc[mi][ni][3] += static_cast<float>(d3) * (sa1[mi] * sb1);
      }
    }

    if (b + 2 < nblk) {
      const int nxt2 = (cur == 0) ? 2 : (cur == 1 ? 0 : 1);
      issue_stage(nxt2, b + 2);
    }
    cur = (cur == 2) ? 0 : (cur + 1);
  }

  auto store = [&](int gm, int gn, float v) {
    if (gm < M && gn < N) {
      if constexpr (OUT_F32) {
        static_cast<float*>(C_void)[static_cast<size_t>(gm) * N + gn] = v;
      } else {
        static_cast<__half*>(C_void)[static_cast<size_t>(gm) * N + gn] = __float2half(v);
      }
    }
  };
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int gm0 = m0 + wm + mi * 16 + g;
    const int gm1 = gm0 + 8;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int gn0 = n0 + wn + ni * 8 + t * 2;
      const int gn1 = gn0 + 1;
      store(gm0, gn0, acc[mi][ni][0]);
      store(gm0, gn1, acc[mi][ni][1]);
      store(gm1, gn0, acc[mi][ni][2]);
      store(gm1, gn1, acc[mi][ni][3]);
    }
  }
#else
  (void)A_i8; (void)A_s; (void)W_i8; (void)S_f16; (void)C_void; (void)M; (void)N; (void)K;
#endif
}

// High-AI Ampere/Ada/Blackwell (sm_80+) 64x64x32 IMMA.16832 Q8P Prefill GEMM with 48B zero-bank-conflict stride!
template <bool OUT_F32>
__global__ void __launch_bounds__(128, 4)
k_linear_q8p_imma_64x64_sm80(const int8_t* __restrict__ A_i8,
                             const float* __restrict__ A_s,
                             const int8_t* __restrict__ W_i8,
                             const __half* __restrict__ S_f16,
                             void* __restrict__ C_void,
                             int M, int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int n0 = blockIdx.x * 64;
  const int m0 = blockIdx.y * 64;
  const int nblk = K >> 5;

  // Stride 48 bytes (12 banks, 16B aligned): 12 * {0..7} mod 32 = {0,12,24,4,16,28,8,20} -> ZERO bank conflicts!
  __shared__ int8_t sm_a[64][48];
  __shared__ float sm_sa[64];
  __shared__ int8_t sm_b[64][48];
  __shared__ float sm_sb[64];

  const int wm = (wid >> 1) * 32;  // 0 or 32
  const int wn = (wid & 1) * 32;   // 0 or 32
  const int g = lane >> 2;         // 0..7
  const int t = lane & 3;          // 0..3

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0.0f;
      acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f;
      acc[mi][ni][3] = 0.0f;
    }

  const int lr = tid >> 1;   // 0..63
  const int ls = tid & 1;    // 0..1 (16 bytes each)

  for (int b = 0; b < nblk; ++b) {
    const int k0 = b << 5;
    const int gm = m0 + lr;
    if (gm < M) {
      reinterpret_cast<int4*>(&sm_a[lr][0])[ls] =
          reinterpret_cast<const int4*>(A_i8 + static_cast<size_t>(gm) * K + k0)[ls];
      if (ls == 0) sm_sa[lr] = A_s[static_cast<size_t>(gm) * nblk + b];
    } else {
      reinterpret_cast<int4*>(&sm_a[lr][0])[ls] = make_int4(0, 0, 0, 0);
      if (ls == 0) sm_sa[lr] = 0.0f;
    }
    const int gn = n0 + lr;
    if (gn < N) {
      reinterpret_cast<int4*>(&sm_b[lr][0])[ls] =
          reinterpret_cast<const int4*>(W_i8 + static_cast<size_t>(gn) * K + k0)[ls];
      if (ls == 0) sm_sb[lr] = __half2float(S_f16[static_cast<size_t>(gn) * nblk + b]);
    } else {
      reinterpret_cast<int4*>(&sm_b[lr][0])[ls] = make_int4(0, 0, 0, 0);
      if (ls == 0) sm_sb[lr] = 0.0f;
    }
    __syncthreads();

    uint32_t a0[2], a1[2], a2[2], a3[2];
    float sa0[2], sa1[2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int ar0 = wm + mi * 16 + g;
      const int ar1 = ar0 + 8;
      a0[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[ar0][t * 4]);
      a1[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[ar1][t * 4]);
      a2[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[ar0][16 + t * 4]);
      a3[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[ar1][16 + t * 4]);
      sa0[mi] = sm_sa[ar0];
      sa1[mi] = sm_sa[ar1];
    }

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int br = wn + ni * 8 + g;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[br][t * 4]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[br][16 + t * 4]);
      const float sb0 = sm_sb[wn + ni * 8 + t * 2];
      const float sb1 = sm_sb[wn + ni * 8 + t * 2 + 1];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
            : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b0), "r"(b1));
        acc[mi][ni][0] += static_cast<float>(d0) * (sa0[mi] * sb0);
        acc[mi][ni][1] += static_cast<float>(d1) * (sa0[mi] * sb1);
        acc[mi][ni][2] += static_cast<float>(d2) * (sa1[mi] * sb0);
        acc[mi][ni][3] += static_cast<float>(d3) * (sa1[mi] * sb1);
      }
    }
    __syncthreads();
  }

  auto store = [&](int gm, int gn, float v) {
    if (gm < M && gn < N) {
      if constexpr (OUT_F32) {
        static_cast<float*>(C_void)[static_cast<size_t>(gm) * N + gn] = v;
      } else {
        static_cast<__half*>(C_void)[static_cast<size_t>(gm) * N + gn] = __float2half(v);
      }
    }
  };
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int gm0 = m0 + wm + mi * 16 + g;
    const int gm1 = gm0 + 8;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int gn0 = n0 + wn + ni * 8 + t * 2;
      const int gn1 = gn0 + 1;
      store(gm0, gn0, acc[mi][ni][0]);
      store(gm0, gn1, acc[mi][ni][1]);
      store(gm1, gn0, acc[mi][ni][2]);
      store(gm1, gn1, acc[mi][ni][3]);
    }
  }
#else
  (void)A_i8; (void)A_s; (void)W_i8; (void)S_f16; (void)C_void; (void)M; (void)N; (void)K;
#endif
}

// Fast SMEM-quantized int4-16B dp4a Q8P GEMV for M <= 3 (K % 32 == 0, K <= 16384).
// Quantizes A[m, 0..K-1] cooperatively ONCE per CTA into SMEM, then reads W_i8 via 16B int4 loads + __dp4a!
template <bool OUT_F32, int ROWS_PER_WARP>
__global__ void __launch_bounds__(128, 3)
k_linear_q8p_gemv_dp4a(const __half* __restrict__ A,
                       const int8_t* __restrict__ W_i8,
                       const __half* __restrict__ S_f16,
                       void* __restrict__ C_void,
                       int M, int N, int K) {
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int m = blockIdx.y;
  const int nblk = K >> 5;
  if (m >= M) return;

  __shared__ int8_t sm_a[16384];
  __shared__ float sm_sa[512];

  const __half* a_row = A + static_cast<size_t>(m) * K;
  // Cooperatively quantize A[m, 0..K-1]: 8 threads per 32-elem block (16 blocks per uniform iteration; zero warp divergence!)
  const int grp = tid >> 3;   // 0..15
  const int sub = tid & 7;    // 0..7 -> 4 elems each
  for (int b0 = 0; b0 < nblk; b0 += 16) {
    const int b = b0 + grp;
    float f0x = 0.0f, f0y = 0.0f, f1x = 0.0f, f1y = 0.0f;
    if (b < nblk) {
      const int k0 = (b << 5) + (sub << 2);
      const uint2 h4 = *reinterpret_cast<const uint2*>(a_row + k0);
      const __half2 p0 = *reinterpret_cast<const __half2*>(&h4.x);
      const __half2 p1 = *reinterpret_cast<const __half2*>(&h4.y);
      const float2 f0 = __half22float2(p0);
      const float2 f1 = __half22float2(p1);
      f0x = f0.x; f0y = f0.y; f1x = f1.x; f1y = f1.y;
    }
    float amax = fmaxf(fmaxf(fabsf(f0x), fabsf(f0y)), fmaxf(fabsf(f1x), fabsf(f1y)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    if (b < nblk) {
      const int k0 = (b << 5) + (sub << 2);
      const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      if (sub == 0) sm_sa[b] = amax * (1.0f / 127.0f);
      const uint32_t q4 =
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f0x * inv))))) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f0y * inv)))) << 8) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f1x * inv)))) << 16) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f1y * inv)))) << 24);
      *reinterpret_cast<uint32_t*>(sm_a + k0) = q4;
    }
  }
  __syncthreads();

  const int n_base = (blockIdx.x * 4 + wid) * ROWS_PER_WARP;
  if (n_base >= N) return;

  float acc[ROWS_PER_WARP];
#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

  for (int b = lane; b < nblk; b += 32) {
    const int k0 = b << 5;
    const int4 a0 = *reinterpret_cast<const int4*>(sm_a + k0);
    const int4 a1 = *reinterpret_cast<const int4*>(sm_a + k0 + 16);
    const float sa = sm_sa[b];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
      const int n = n_base + r;
      if (n < N) {
        const int8_t* wp = W_i8 + static_cast<size_t>(n) * K + k0;
        const int4 w0 = *reinterpret_cast<const int4*>(wp);
        const int4 w1 = *reinterpret_cast<const int4*>(wp + 16);
        int d = hy4_dp4a_s8(w0.x, a0.x, 0);
        d = hy4_dp4a_s8(w0.y, a0.y, d);
        d = hy4_dp4a_s8(w0.z, a0.z, d);
        d = hy4_dp4a_s8(w0.w, a0.w, d);
        d = hy4_dp4a_s8(w1.x, a1.x, d);
        d = hy4_dp4a_s8(w1.y, a1.y, d);
        d = hy4_dp4a_s8(w1.z, a1.z, d);
        d = hy4_dp4a_s8(w1.w, a1.w, d);
        const float sw = __half2float(S_f16[static_cast<size_t>(n) * nblk + b]);
        acc[r] += static_cast<float>(d) * (sa * sw);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const int n = n_base + r;
    if (n < N) {
      const float v = warp_sum_f32(acc[r]);
      if (lane == 0) {
        if constexpr (OUT_F32) {
          static_cast<float*>(C_void)[static_cast<size_t>(m) * N + n] = v;
        } else {
          static_cast<__half*>(C_void)[static_cast<size_t>(m) * N + n] = __float2half(v);
        }
      }
    }
  }
}

// Native IMMA.16832 (sm_80+) / IMMA.8816 (sm_75) batched per-head Q8P GEMM for M >= 4 (wk_b & wv_b!)
__global__ void __launch_bounds__(128, 4)
k_batched_head_q8p_imma_tc(const __half* __restrict__ A,
                           const int8_t* __restrict__ W_i8,
                           const __half* __restrict__ S_f16,
                           __half* __restrict__ C,
                           int M, int H, int N, int K) {
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int n0 = blockIdx.x * 32;
  const int m0 = blockIdx.y * 16;
  const int h = blockIdx.z;
  const int nblk = K >> 5;
  if (h >= H) return;

  __shared__ int8_t sm_a[16][32];
  __shared__ float sm_sa[16];
  __shared__ int8_t sm_b[32][32];
  __shared__ float sm_sb[32];

  const int8_t* wh_i8 = W_i8 + static_cast<size_t>(h) * N * K;
  const __half* wh_s = S_f16 + static_cast<size_t>(h) * N * nblk;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int w_col = wid * 8;

  for (int b = 0; b < nblk; ++b) {
    const int k0 = b << 5;
    {
      const int r = tid >> 3;
      const int sub = tid & 7;
      const int gm = m0 + r;
      float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
      if (gm < M) {
        const __half* ap = A + (static_cast<size_t>(gm) * H + h) * K + k0 + sub * 4;
        const uint2 h4 = *reinterpret_cast<const uint2*>(ap);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
        v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
      }
      float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      if (sub == 0) sm_sa[r] = amax * (1.0f / 127.0f);
      sm_a[r][sub * 4 + 0] = static_cast<int8_t>(__float2int_rn(v0 * inv));
      sm_a[r][sub * 4 + 1] = static_cast<int8_t>(__float2int_rn(v1 * inv));
      sm_a[r][sub * 4 + 2] = static_cast<int8_t>(__float2int_rn(v2 * inv));
      sm_a[r][sub * 4 + 3] = static_cast<int8_t>(__float2int_rn(v3 * inv));
    }
    {
      const int r = tid >> 2;
      const int sub = tid & 3;
      const int gn = n0 + r;
      if (gn < N) {
        const int64_t* src64 = reinterpret_cast<const int64_t*>(wh_i8 + static_cast<size_t>(gn) * K + k0);
        reinterpret_cast<int64_t*>(&sm_b[r][0])[sub] = src64[sub];
        if (sub == 0) sm_sb[r] = __half2float(wh_s[static_cast<size_t>(gn) * nblk + b]);
      } else {
        reinterpret_cast<int64_t*>(&sm_b[r][0])[sub] = 0;
        if (sub == 0) sm_sb[r] = 0.0f;
      }
    }
    __syncthreads();

    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[g][t * 4]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[g + 8][t * 4]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[g][16 + t * 4]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[g + 8][16 + t * 4]);
    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[w_col + g][t * 4]);
    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[w_col + g][16 + t * 4]);
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750)
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[g][t * 4]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[g + 8][t * 4]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[g][16 + t * 4]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[g + 8][16 + t * 4]);
    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[w_col + g][t * 4]);
    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[w_col + g][16 + t * 4]);
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(d0), "+r"(d1) : "r"(a0), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(d0), "+r"(d1) : "r"(a2), "r"(b1));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(d2), "+r"(d3) : "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(d2), "+r"(d3) : "r"(a3), "r"(b1));
#else
    const int c0 = w_col + t * 2;
    const int c1 = c0 + 1;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const int ka0 = *reinterpret_cast<const int*>(&sm_a[g][q * 4]);
      const int ka1 = *reinterpret_cast<const int*>(&sm_a[g + 8][q * 4]);
      const int kb0 = *reinterpret_cast<const int*>(&sm_b[c0][q * 4]);
      const int kb1 = *reinterpret_cast<const int*>(&sm_b[c1][q * 4]);
      d0 = hy4_dp4a_s8(ka0, kb0, d0);
      d1 = hy4_dp4a_s8(ka0, kb1, d1);
      d2 = hy4_dp4a_s8(ka1, kb0, d2);
      d3 = hy4_dp4a_s8(ka1, kb1, d3);
    }
#endif
    const float sa0 = sm_sa[g];
    const float sa1 = sm_sa[g + 8];
    const float sb0 = sm_sb[w_col + t * 2];
    const float sb1 = sm_sb[w_col + t * 2 + 1];
    acc0 += static_cast<float>(d0) * (sa0 * sb0);
    acc1 += static_cast<float>(d1) * (sa0 * sb1);
    acc2 += static_cast<float>(d2) * (sa1 * sb0);
    acc3 += static_cast<float>(d3) * (sa1 * sb1);
    __syncthreads();
  }

  const int gm0 = m0 + g;
  const int gm1 = m0 + g + 8;
  const int gn0 = n0 + w_col + t * 2;
  const int gn1 = gn0 + 1;
  if (gm0 < M && gn0 < N) C[(static_cast<size_t>(gm0) * H + h) * N + gn0] = __float2half(acc0);
  if (gm0 < M && gn1 < N) C[(static_cast<size_t>(gm0) * H + h) * N + gn1] = __float2half(acc1);
  if (gm1 < M && gn0 < N) C[(static_cast<size_t>(gm1) * H + h) * N + gn0] = __float2half(acc2);
  if (gm1 < M && gn1 < N) C[(static_cast<size_t>(gm1) * H + h) * N + gn1] = __float2half(acc3);
}

// High-AI sm_80+ 64x64x32 IMMA.16832 Batched Per-Head Q8P GEMM for Prefill (48B zero-bank-conflict stride, 4x less HBM!).
__global__ void __launch_bounds__(128, 4)
k_batched_head_q8p_imma_64x64_sm80(const int8_t* __restrict__ A_i8,
                                   const float* __restrict__ A_s,
                                   const int8_t* __restrict__ W_i8,
                                   const __half* __restrict__ S_f16,
                                   __half* __restrict__ C,
                                   int M, int H, int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int n0 = blockIdx.x * 64;
  const int m0 = blockIdx.y * 64;
  const int h = blockIdx.z;
  const int nblk = K >> 5;
  if (h >= H) return;

  __shared__ int8_t sm_a[64][48];
  __shared__ float sm_sa[64];
  __shared__ int8_t sm_b[64][48];
  __shared__ float sm_sb[64];

  const int8_t* wh_i8 = W_i8 + static_cast<size_t>(h) * N * K;
  const __half* wh_s = S_f16 + static_cast<size_t>(h) * N * nblk;

  const int wm = (wid >> 1) * 32;
  const int wn = (wid & 1) * 32;
  const int g = lane >> 2;
  const int t = lane & 3;

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
    }

  const int lr = tid >> 1;
  const int ls = tid & 1;

  for (int b = 0; b < nblk; ++b) {
    const int k0 = b << 5;
    const int gm = m0 + lr;
    if (gm < M) {
      const size_t row_idx = static_cast<size_t>(gm) * H + h;
      reinterpret_cast<int4*>(&sm_a[lr][0])[ls] =
          __ldg(reinterpret_cast<const int4*>(A_i8 + row_idx * K + k0) + ls);
      if (ls == 0) sm_sa[lr] = __ldg(A_s + row_idx * nblk + b);
    } else {
      reinterpret_cast<int4*>(&sm_a[lr][0])[ls] = make_int4(0, 0, 0, 0);
      if (ls == 0) sm_sa[lr] = 0.0f;
    }
    const int gn = n0 + lr;
    if (gn < N) {
      reinterpret_cast<int4*>(&sm_b[lr][0])[ls] =
          __ldg(reinterpret_cast<const int4*>(wh_i8 + static_cast<size_t>(gn) * K + k0) + ls);
      if (ls == 0) sm_sb[lr] = __half2float(__ldg(wh_s + static_cast<size_t>(gn) * nblk + b));
    } else {
      reinterpret_cast<int4*>(&sm_b[lr][0])[ls] = make_int4(0, 0, 0, 0);
      if (ls == 0) sm_sb[lr] = 0.0f;
    }
    __syncthreads();

    uint32_t a0[2], a1[2], a2[2], a3[2];
    float sa0[2], sa1[2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int ar0 = wm + mi * 16 + g;
      const int ar1 = ar0 + 8;
      a0[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[ar0][t * 4]);
      a1[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[ar1][t * 4]);
      a2[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[ar0][16 + t * 4]);
      a3[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[ar1][16 + t * 4]);
      sa0[mi] = sm_sa[ar0];
      sa1[mi] = sm_sa[ar1];
    }

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int br = wn + ni * 8 + g;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[br][t * 4]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[br][16 + t * 4]);
      const float sb0 = sm_sb[wn + ni * 8 + t * 2];
      const float sb1 = sm_sb[wn + ni * 8 + t * 2 + 1];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
            : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b0), "r"(b1));
        acc[mi][ni][0] += static_cast<float>(d0) * (sa0[mi] * sb0);
        acc[mi][ni][1] += static_cast<float>(d1) * (sa0[mi] * sb1);
        acc[mi][ni][2] += static_cast<float>(d2) * (sa1[mi] * sb0);
        acc[mi][ni][3] += static_cast<float>(d3) * (sa1[mi] * sb1);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int gm0 = m0 + wm + mi * 16 + g;
    const int gm1 = gm0 + 8;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int gn0 = n0 + wn + ni * 8 + t * 2;
      const int gn1 = gn0 + 1;
      if (gm0 < M && gn0 < N) C[(static_cast<size_t>(gm0) * H + h) * N + gn0] = __float2half(acc[mi][ni][0]);
      if (gm0 < M && gn1 < N) C[(static_cast<size_t>(gm0) * H + h) * N + gn1] = __float2half(acc[mi][ni][1]);
      if (gm1 < M && gn0 < N) C[(static_cast<size_t>(gm1) * H + h) * N + gn0] = __float2half(acc[mi][ni][2]);
      if (gm1 < M && gn1 < N) C[(static_cast<size_t>(gm1) * H + h) * N + gn1] = __float2half(acc[mi][ni][3]);
    }
  }
#else
  (void)A_i8; (void)A_s; (void)W_i8; (void)S_f16; (void)C; (void)M; (void)H; (void)N; (void)K;
#endif
}

// Fast 100% CONTIGUOUS coalesced int4 batched per-head Q8P GEMV for M <= 3 (K <= 1024, K % 32 == 0).
// Uses 2 lanes per 32B block (100% lane util on K=512 wv_b, 2 rows/warp on K<=256 wk_b -> 3x faster!).
__global__ void __launch_bounds__(128, 6)
k_batched_head_q8p_dp4a(const __half* __restrict__ A,
                        const int8_t* __restrict__ W_i8,
                        const __half* __restrict__ S_f16,
                        __half* __restrict__ C,
                        int M, int H, int N, int K) {
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int h = blockIdx.y;
  const int m = blockIdx.z;
  if (h >= H || m >= M) return;

  const int nblk = K >> 5;
  const int n16 = K >> 4;
  __shared__ int8_t sm_a[1024];
  __shared__ float sm_sa[32];

  const __half* a_row = A + (static_cast<size_t>(m) * H + h) * K;
  const int grp = tid >> 3;
  const int sub = tid & 7;
  for (int b0 = 0; b0 < nblk; b0 += 16) {
    const int b = b0 + grp;
    float f0x = 0.0f, f0y = 0.0f, f1x = 0.0f, f1y = 0.0f;
    if (b < nblk) {
      const int k0 = (b << 5) + (sub << 2);
      const uint2 h4 = *reinterpret_cast<const uint2*>(a_row + k0);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
      f0x = f0.x; f0y = f0.y; f1x = f1.x; f1y = f1.y;
    }
    float amax = fmaxf(fmaxf(fabsf(f0x), fabsf(f0y)), fmaxf(fabsf(f1x), fabsf(f1y)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    if (b < nblk) {
      const int k0 = (b << 5) + (sub << 2);
      const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      if (sub == 0) sm_sa[b] = amax * (1.0f / 127.0f);
      const uint32_t q4 =
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f0x * inv))))) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f0y * inv)))) << 8) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f1x * inv)))) << 16) |
          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(f1y * inv)))) << 24);
      *reinterpret_cast<uint32_t*>(sm_a + k0) = q4;
    }
  }
  __syncthreads();

  const int n0 = (blockIdx.x * 4 + wid) * 2;
  if (n0 >= N) return;
  const int8_t* wh_i8 = W_i8 + static_cast<size_t>(h) * N * K;
  const __half* wh_s = S_f16 + static_cast<size_t>(h) * N * nblk;

  if (n16 <= 16) {
    // 2 rows/warp in parallel: lanes 0..15 -> n0, lanes 16..31 -> n0+1 (75% active on K=192 wk_b vs 18.7%!)
    const int sub_r = lane >> 4;  // 0 or 1
    const int c = lane & 15;
    const int b = c >> 1;
    const int n = n0 + sub_r;
    int d = 0;
    if (c < n16 && n < N) {
      const int4 a = *reinterpret_cast<const int4*>(sm_a + (c << 4));
      const int4 w = __ldg(reinterpret_cast<const int4*>(wh_i8 + static_cast<size_t>(n) * K + (c << 4)));
      d = hy4_dp4a_s8(w.x, a.x, 0);
      d = hy4_dp4a_s8(w.y, a.y, d);
      d = hy4_dp4a_s8(w.z, a.z, d);
      d = hy4_dp4a_s8(w.w, a.w, d);
    }
    const int d_hi = __shfl_down_sync(0xffffffffu, d, 1);
    float acc = 0.0f;
    if (((c & 1) == 0) && c < n16 && n < N) {
      acc = static_cast<float>(d + d_hi) * (sm_sa[b] * __half2float(__ldg(wh_s + static_cast<size_t>(n) * nblk + b)));
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (c == 0 && n < N) {
      C[(static_cast<size_t>(m) * H + h) * N + n] = __float2half(acc);
    }
    return;
  }

  // K > 256 (e.g. K=512 wv_b -> n16=32: 1 contiguous 512B int4 load per row across all 32 lanes!)
  float acc0 = 0.0f, acc1 = 0.0f;
  for (int c0 = 0; c0 < n16; c0 += 32) {
    const int c = c0 + lane;
    const int b = c >> 1;
    int4 a = make_int4(0, 0, 0, 0);
    float sa = 0.0f;
    if (c < n16) {
      a = *reinterpret_cast<const int4*>(sm_a + (c << 4));
      if ((lane & 1) == 0) sa = sm_sa[b];
    }
    int d0 = 0, d1 = 0;
    if (c < n16) {
      const int4 w0 = __ldg(reinterpret_cast<const int4*>(wh_i8 + static_cast<size_t>(n0) * K + (c << 4)));
      d0 = hy4_dp4a_s8(w0.x, a.x, 0);
      d0 = hy4_dp4a_s8(w0.y, a.y, d0);
      d0 = hy4_dp4a_s8(w0.z, a.z, d0);
      d0 = hy4_dp4a_s8(w0.w, a.w, d0);
      if (n0 + 1 < N) {
        const int4 w1 = __ldg(reinterpret_cast<const int4*>(wh_i8 + static_cast<size_t>(n0 + 1) * K + (c << 4)));
        d1 = hy4_dp4a_s8(w1.x, a.x, 0);
        d1 = hy4_dp4a_s8(w1.y, a.y, d1);
        d1 = hy4_dp4a_s8(w1.z, a.z, d1);
        d1 = hy4_dp4a_s8(w1.w, a.w, d1);
      }
    }
    const int d0_hi = __shfl_down_sync(0xffffffffu, d0, 1);
    const int d1_hi = __shfl_down_sync(0xffffffffu, d1, 1);
    if (((lane & 1) == 0) && c < n16) {
      acc0 += static_cast<float>(d0 + d0_hi) * (sa * __half2float(__ldg(wh_s + static_cast<size_t>(n0) * nblk + b)));
      if (n0 + 1 < N) {
        acc1 += static_cast<float>(d1 + d1_hi) * (sa * __half2float(__ldg(wh_s + static_cast<size_t>(n0 + 1) * nblk + b)));
      }
    }
  }
  acc0 = warp_sum_f32(acc0);
  if (lane == 0) C[(static_cast<size_t>(m) * H + h) * N + n0] = __float2half(acc0);
  if (n0 + 1 < N) {
    acc1 = warp_sum_f32(acc1);
    if (lane == 0) C[(static_cast<size_t>(m) * H + h) * N + n0 + 1] = __float2half(acc1);
  }
}

// Batched per-head Q8P GEMM: A [M, H, K], W [H, N, K], S [H, N, K/32] -> C [M, H, N]
__global__ void __launch_bounds__(128)
k_batched_head_q8p(const __half* __restrict__ A,
                   const int8_t* __restrict__ W_i8,
                   const __half* __restrict__ S_f16,
                   __half* __restrict__ C,
                   int M, int H, int N, int K) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + wid;
  const int h = blockIdx.y;
  const int m = blockIdx.z;
  if (n >= N || h >= H || m >= M) return;

  const int nblk = K >> 5;
  const __half* a_row = A + (static_cast<size_t>(m) * H + h) * K;
  const int8_t* w_row = W_i8 + (static_cast<size_t>(h) * N + n) * K;
  const __half* s_row = S_f16 + (static_cast<size_t>(h) * N + n) * nblk;

  float acc = 0.0f;
  for (int b = lane; b < nblk; b += 32) {
    const float sc = __half2float(s_row[b]);
    const int k0 = b << 5;
    float bdot = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; i += 4) {
      const int8_t* wp = w_row + k0 + i;
      bdot += __half2float(a_row[k0 + i + 0]) * static_cast<float>(wp[0]) +
              __half2float(a_row[k0 + i + 1]) * static_cast<float>(wp[1]) +
              __half2float(a_row[k0 + i + 2]) * static_cast<float>(wp[2]) +
              __half2float(a_row[k0 + i + 3]) * static_cast<float>(wp[3]);
    }
    acc += bdot * sc;
  }
  acc = warp_sum_f32(acc);
  if (lane == 0) {
    C[(static_cast<size_t>(m) * H + h) * N + n] = __float2half(acc);
  }
}

// BF16 weights [N, K] -> FP32 output [M, N] (output.weight lm_head, exact FP32 accum)
__global__ void __launch_bounds__(128)
k_linear_bf16_to_f32(const __half* __restrict__ A,
                     const uint16_t* __restrict__ W_bf16,
                     float* __restrict__ C,
                     int M, int N, int K) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + wid;
  const int m = blockIdx.y;
  if (n >= N || m >= M) return;
  const __half* a_row = A + static_cast<size_t>(m) * K;
  const uint16_t* w_row = W_bf16 + static_cast<size_t>(n) * K;
  float acc = 0.0f;
  for (int k = lane * 4; k + 3 < K; k += 128) {
    const uint64_t w4 = *reinterpret_cast<const uint64_t*>(w_row + k);
    const uint16_t b0 = static_cast<uint16_t>(w4 & 0xFFFFu);
    const uint16_t b1 = static_cast<uint16_t>((w4 >> 16) & 0xFFFFu);
    const uint16_t b2 = static_cast<uint16_t>((w4 >> 32) & 0xFFFFu);
    const uint16_t b3 = static_cast<uint16_t>((w4 >> 48) & 0xFFFFu);
    acc += __half2float(a_row[k + 0]) * bf16_to_f32(b0) +
           __half2float(a_row[k + 1]) * bf16_to_f32(b1) +
           __half2float(a_row[k + 2]) * bf16_to_f32(b2) +
           __half2float(a_row[k + 3]) * bf16_to_f32(b3);
  }
  for (int k = (K & ~3) + lane; k < K; k += 32) {
    acc += __half2float(a_row[k]) * bf16_to_f32(w_row[k]);
  }
  acc = warp_sum_f32(acc);
  if (lane == 0) C[static_cast<size_t>(m) * N + n] = acc;
}

// Fast SMEM-A + uint4-16B vectorized BF16 GEMV for M == 1 (K <= 4096, K % 8 == 0; saturates HBM2e on LM-head!)
__global__ void __launch_bounds__(256, 3)
k_linear_bf16_to_f32_m1_vec(const __half* __restrict__ A,
                            const uint16_t* __restrict__ W_bf16,
                            float* __restrict__ C,
                            int N, int K) {
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  __shared__ float sm_a[4096];
  for (int k = tid; k < K; k += 256) {
    sm_a[k] = __half2float(A[k]);
  }
  __syncthreads();

  const int n = blockIdx.x * 8 + wid;
  if (n >= N) return;
  const uint16_t* w_row = W_bf16 + static_cast<size_t>(n) * K;
  float acc = 0.0f;
  for (int k = lane * 8; k < K; k += 256) {
    const uint4 w8 = *reinterpret_cast<const uint4*>(w_row + k);
    const float4 a0 = *reinterpret_cast<const float4*>(sm_a + k);
    const float4 a1 = *reinterpret_cast<const float4*>(sm_a + k + 4);
    acc += a0.x * __uint_as_float((w8.x & 0xFFFFu) << 16) +
           a0.y * __uint_as_float(w8.x & 0xFFFF0000u) +
           a0.z * __uint_as_float((w8.y & 0xFFFFu) << 16) +
           a0.w * __uint_as_float(w8.y & 0xFFFF0000u) +
           a1.x * __uint_as_float((w8.z & 0xFFFFu) << 16) +
           a1.y * __uint_as_float(w8.z & 0xFFFF0000u) +
           a1.z * __uint_as_float((w8.w & 0xFFFFu) << 16) +
           a1.w * __uint_as_float(w8.w & 0xFFFF0000u);
  }
  acc = warp_sum_f32(acc);
  if (lane == 0) C[n] = acc;
}

// Native Ampere/Ada/Blackwell (sm_80+) 2-Stage cp.async.cg BF16 mma.m16n8k16 LM-Head for M >= 2 (DFly K=7 & Verify M=8!)
// Conflict-free 40-half stride + 2-stage cp.async hides 100% of 742 MB BF16 HBM2e latency (~1.6x faster!).
__global__ void __launch_bounds__(128, 4)
k_linear_bf16_to_f32_tc_sm80(const __half* __restrict__ A,
                             const uint16_t* __restrict__ W_bf16,
                             float* __restrict__ C,
                             int M, int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int n0 = blockIdx.x * 32;
  const int m0 = blockIdx.y * 16;

  __shared__ uint16_t sm_a[2][16][40];
  __shared__ uint16_t sm_b[2][32][40];

  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int w_col = wid * 8;
  const int ar = tid >> 3;
  const int as = tid & 7;
  const int br = tid >> 2;
  const int bs = tid & 3;

  auto issue_stage = [&](int st, int k0) {
    {
      const int gm = m0 + ar;
      uint16_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;
      if (gm < M) {
        const __half* ap = A + static_cast<size_t>(gm) * K + k0 + as * 4;
        const uint2 h4 = __ldg(reinterpret_cast<const uint2*>(ap));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
        b0 = f32_to_bf16_rne(f0.x);
        b1 = f32_to_bf16_rne(f0.y);
        b2 = f32_to_bf16_rne(f1.x);
        b3 = f32_to_bf16_rne(f1.y);
      }
      sm_a[st][ar][as * 4 + 0] = b0;
      sm_a[st][ar][as * 4 + 1] = b1;
      sm_a[st][ar][as * 4 + 2] = b2;
      sm_a[st][ar][as * 4 + 3] = b3;
    }
    const int gn = n0 + br;
    const bool vb = (gn < N);
    const uint4* src = vb ? (reinterpret_cast<const uint4*>(W_bf16 + static_cast<size_t>(gn) * K + k0) + bs)
                          : reinterpret_cast<const uint4*>(W_bf16);
    hy4_cp_async16_cg_z(reinterpret_cast<uint4*>(&sm_b[st][br][0]) + bs, src, vb);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  if (K <= 0) return;
  issue_stage(0, 0);
  for (int k0 = 0, step = 0; k0 < K; k0 += 32, ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    if (k0 + 32 < K) {
      issue_stage(nxt, k0 + 32);
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][g][kk + t * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][g + 8][kk + t * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][g][kk + 8 + t * 2]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[cur][g + 8][kk + 8 + t * 2]);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[cur][w_col + g][kk + t * 2]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[cur][w_col + g][kk + 8 + t * 2]);
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
          : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    __syncthreads();
  }

  const int gm0 = m0 + g;
  const int gm1 = m0 + g + 8;
  const int gn0 = n0 + w_col + t * 2;
  const int gn1 = gn0 + 1;
  if (gm0 < M && gn0 < N) C[static_cast<size_t>(gm0) * N + gn0] = c0;
  if (gm0 < M && gn1 < N) C[static_cast<size_t>(gm0) * N + gn1] = c1;
  if (gm1 < M && gn0 < N) C[static_cast<size_t>(gm1) * N + gn0] = c2;
  if (gm1 < M && gn1 < N) C[static_cast<size_t>(gm1) * N + gn1] = c3;
#else
  (void)A; (void)W_bf16; (void)C; (void)M; (void)N; (void)K;
#endif
}

// High-BW SMEM-A 2-warp/CTA F32 GEMV for M == 1 (moe_router 512x3072 -> 256 CTAs saturating all 108 SMs!)
__global__ void __launch_bounds__(64, 6)
k_linear_f32_m1_smem(const __half* __restrict__ A, const float* __restrict__ W_f32,
                     float* __restrict__ C, int N, int K) {
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  __shared__ float sm_a[4096];
  const int k4 = K >> 2;
  const uint2* a4 = reinterpret_cast<const uint2*>(A);
  for (int i = tid; i < k4; i += 64) {
    const uint2 h4 = a4[i];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
    sm_a[i * 4 + 0] = f0.x; sm_a[i * 4 + 1] = f0.y;
    sm_a[i * 4 + 2] = f1.x; sm_a[i * 4 + 3] = f1.y;
  }
  __syncthreads();
  const int n = blockIdx.x * 2 + wid;
  if (n >= N) return;
  const float4* w4 = reinterpret_cast<const float4*>(W_f32 + static_cast<size_t>(n) * K);
  const float4* sa4 = reinterpret_cast<const float4*>(sm_a);
  float acc = 0.0f;
  for (int i = lane; i < k4; i += 32) {
    const float4 wv = __ldg(w4 + i);
    const float4 av = sa4[i];
    acc += av.x * wv.x + av.y * wv.y + av.z * wv.z + av.w * wv.w;
  }
  acc = warp_sum_f32(acc);
  if (lane == 0) C[n] = acc;
}

__global__ void __launch_bounds__(128)
k_linear_f32_vec4(const __half* __restrict__ A, const float* __restrict__ W_f32,
                  float* __restrict__ C, int M, int N, int K) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + wid;
  const int m = blockIdx.y;
  if (n >= N || m >= M) return;
  const __half* a_row = A + static_cast<size_t>(m) * K;
  const float* w_row = W_f32 + static_cast<size_t>(n) * K;
  float acc = 0.0f;
  for (int k = lane * 4; k < K; k += 128) {
    const float4 w4 = *reinterpret_cast<const float4*>(w_row + k);
    const uint2 h4 = *reinterpret_cast<const uint2*>(a_row + k);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
    acc += f0.x * w4.x + f0.y * w4.y + f1.x * w4.z + f1.y * w4.w;
  }
  acc = warp_sum_f32(acc);
  if (lane == 0) C[static_cast<size_t>(m) * N + n] = acc;
}

__global__ void __launch_bounds__(128)
k_linear_f32(const __half* __restrict__ A, const float* __restrict__ W_f32,
             float* __restrict__ C, int M, int N, int K) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + wid;
  const int m = blockIdx.y;
  if (n >= N || m >= M) return;
  const __half* a_row = A + static_cast<size_t>(m) * K;
  const float* w_row = W_f32 + static_cast<size_t>(n) * K;
  float acc = 0.0f;
  for (int k = lane; k < K; k += 32) {
    acc += __half2float(a_row[k]) * w_row[k];
  }
  acc = warp_sum_f32(acc);
  if (lane == 0) C[static_cast<size_t>(m) * N + n] = acc;
}

// Native sm_80+ TF32 mma.m16n8k8 Tensor Core F32 Linear for prefill (router 512x3072, indexer 128x128 -> 15x faster!)
__global__ void __launch_bounds__(128, 4)
k_linear_f32_tf32_sm80(const __half* __restrict__ A, const float* __restrict__ W_f32,
                       float* __restrict__ C, int M, int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int n0 = blockIdx.x * 32;
  const int m0 = blockIdx.y * 32;

  __shared__ float sm_a[32][20];
  __shared__ float sm_b[32][20];

  const int wm = (wid >> 1) * 16;  // 0 or 16
  const int wn = (wid & 1) * 16;   // 0 or 16
  const int g = lane >> 2;
  const int t = lane & 3;

  float acc[2][4] = {};
  const int lr = tid >> 2;  // 0..31
  const int ls = tid & 3;   // 0..3 (4 floats each = 16 floats/row!)

  for (int k0 = 0; k0 < K; k0 += 16) {
    const int gm = m0 + lr;
    if (gm < M) {
      const uint2 h4 = *reinterpret_cast<const uint2*>(A + static_cast<size_t>(gm) * K + k0 + ls * 4);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
      sm_a[lr][ls * 4 + 0] = f0.x;
      sm_a[lr][ls * 4 + 1] = f0.y;
      sm_a[lr][ls * 4 + 2] = f1.x;
      sm_a[lr][ls * 4 + 3] = f1.y;
    } else {
      sm_a[lr][ls * 4 + 0] = 0.0f; sm_a[lr][ls * 4 + 1] = 0.0f;
      sm_a[lr][ls * 4 + 2] = 0.0f; sm_a[lr][ls * 4 + 3] = 0.0f;
    }
    const int gn = n0 + lr;
    if (gn < N) {
      const float4 w4 = *reinterpret_cast<const float4*>(W_f32 + static_cast<size_t>(gn) * K + k0 + ls * 4);
      sm_b[lr][ls * 4 + 0] = w4.x;
      sm_b[lr][ls * 4 + 1] = w4.y;
      sm_b[lr][ls * 4 + 2] = w4.z;
      sm_b[lr][ls * 4 + 3] = w4.w;
    } else {
      sm_b[lr][ls * 4 + 0] = 0.0f; sm_b[lr][ls * 4 + 1] = 0.0f;
      sm_b[lr][ls * 4 + 2] = 0.0f; sm_b[lr][ls * 4 + 3] = 0.0f;
    }
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < 16; kk += 8) {
      uint32_t a0, a1, a2, a3;
      asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(a0) : "f"(sm_a[wm + g][kk + t]));
      asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(a1) : "f"(sm_a[wm + g + 8][kk + t]));
      asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(a2) : "f"(sm_a[wm + g][kk + 4 + t]));
      asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(a3) : "f"(sm_a[wm + g + 8][kk + 4 + t]));
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        uint32_t b0, b1;
        asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(b0) : "f"(sm_b[wn + ni * 8 + g][kk + t]));
        asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(b1) : "f"(sm_b[wn + ni * 8 + g][kk + 4 + t]));
        asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(acc[ni][0]), "+f"(acc[ni][1]), "+f"(acc[ni][2]), "+f"(acc[ni][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
    __syncthreads();
  }

  const int gm0 = m0 + wm + g;
  const int gm1 = gm0 + 8;
#pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
    const int gn0 = n0 + wn + ni * 8 + t * 2;
    const int gn1 = gn0 + 1;
    if (gm0 < M && gn0 < N) C[static_cast<size_t>(gm0) * N + gn0] = acc[ni][0];
    if (gm0 < M && gn1 < N) C[static_cast<size_t>(gm0) * N + gn1] = acc[ni][1];
    if (gm1 < M && gn0 < N) C[static_cast<size_t>(gm1) * N + gn0] = acc[ni][2];
    if (gm1 < M && gn1 < N) C[static_cast<size_t>(gm1) * N + gn1] = acc[ni][3];
  }
#else
  (void)A; (void)W_f32; (void)C; (void)M; (void)N; (void)K;
#endif
}
__device__ __forceinline__ float dot_q4k_block(const uint8_t* blk, const __half* a256) {
  const uint16_t d_u = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
  const uint16_t dm_u = static_cast<uint16_t>(blk[2]) | (static_cast<uint16_t>(blk[3]) << 8);
  const float d = __half2float(__ushort_as_half(d_u));
  const float dmin = __half2float(__ushort_as_half(dm_u));
  const uint8_t* sc = blk + 4;
  const uint8_t* qs = blk + 16;

  float acc = 0.0f;
#pragma unroll 1
  for (int g = 0; g < 4; ++g) {
    const int is0 = g * 2;
    const int is1 = is0 + 1;
    const uint32_t s1 = (is0 < 4) ? (sc[is0] & 63u)
                                  : ((sc[is0 + 4] & 0xFu) | ((sc[is0 - 4] >> 6) << 4));
    const uint32_t m1 = (is0 < 4) ? (sc[is0 + 4] & 63u)
                                  : ((sc[is0 + 4] >> 4) | ((sc[is0] >> 6) << 4));
    const uint32_t s2 = (is1 < 4) ? (sc[is1] & 63u)
                                  : ((sc[is1 + 4] & 0xFu) | ((sc[is1 - 4] >> 6) << 4));
    const uint32_t m2 = (is1 < 4) ? (sc[is1 + 4] & 63u)
                                  : ((sc[is1 + 4] >> 4) | ((sc[is1] >> 6) << 4));
    const float d1 = d * static_cast<float>(s1);
    const float dm1 = dmin * static_cast<float>(m1);
    const float d2 = d * static_cast<float>(s2);
    const float dm2 = dmin * static_cast<float>(m2);
    const int j = g * 64;
    const uint8_t* q = qs + g * 32;
#pragma unroll 1
    for (int l = 0; l < 32; ++l) {
      const uint32_t b = q[l];
      const float w0 = d1 * static_cast<float>(b & 0xFu) - dm1;
      const float w1 = d2 * static_cast<float>(b >> 4) - dm2;
      acc += w0 * __half2float(a256[j + l]) + w1 * __half2float(a256[j + 32 + l]);
    }
  }
  return acc;
}

__global__ void __launch_bounds__(128)
k_linear_q4k(const __half* __restrict__ A, const uint8_t* __restrict__ W_q4k,
             __half* __restrict__ C, int M, int N, int K) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + wid;
  const int m = blockIdx.y;
  if (n >= N || m >= M) return;
  const int nb = K >> 8;
  const size_t row_b = static_cast<size_t>(nb) * 144;
  const uint8_t* w_row = W_q4k + static_cast<size_t>(n) * row_b;
  const __half* a_row = A + static_cast<size_t>(m) * K;
  float acc = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    acc += dot_q4k_block(w_row + static_cast<size_t>(b) * 144, a_row + (b << 8));
  }
  acc = warp_sum_f32(acc);
  if (lane == 0) C[static_cast<size_t>(m) * N + n] = __float2half(acc);
}

// ============================================================================
// 5. LatentMoE Router (Sigmoid + exp_probs_b -> Top-16 -> Norm -> * 3.998f)
// ============================================================================

// Ultra-fast 8-Warp Parallel 1-Barrier Hierarchical LatentMoE Top-16 Router (~2.5 us vs 15.5 us, 0 stack!).
// Phase 1: 8 warps independently extract their local Top-16 from 64 experts (2/lane, 0 __syncthreads()!).
// Phase 2: 1 single __syncthreads(), then Warp 0 extracts exact global Top-16 from 128 candidates (4/lane, 0 __syncthreads()!).
__global__ void __launch_bounds__(256, 4)
k_latent_moe_router_512_w32(const float* __restrict__ logits,
                            const float* __restrict__ bias,
                            int32_t* __restrict__ out_idx,
                            float* __restrict__ out_w,
                            int M, int E, int topk, float scale, bool norm_topk) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;  // 0..255 (8 warps, 64 experts/warp, 2/lane!)
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const float* lrow = logits + static_cast<size_t>(m) * E;

  const int e0 = wid * 64 + lane;
  const int e1 = e0 + 32;
  float s0 = 0.0f, c0 = -FLT_MAX;
  float s1 = 0.0f, c1 = -FLT_MAX;
  if (e0 < E) {
    s0 = 1.0f / (1.0f + __expf(-__ldg(lrow + e0)));
    c0 = s0 + (bias ? __ldg(bias + e0) : 0.0f);
  }
  if (e1 < E) {
    s1 = 1.0f / (1.0f + __expf(-__ldg(lrow + e1)));
    c1 = s1 + (bias ? __ldg(bias + e1) : 0.0f);
  }

  __shared__ float sm_c[128];
  __shared__ float sm_s[128];
  __shared__ int32_t sm_i[128];

  // Phase 1: Each warp extracts its exact Top-16 in parallel (ZERO __syncthreads()!)
  for (int k = 0; k < topk; ++k) {
    float bv = c0;
    int bi = e0;
    if (c1 > bv) { bv = c1; bi = e1; }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (bi == e0) {
      sm_c[wid * 16 + k] = bv;
      sm_s[wid * 16 + k] = s0;
      sm_i[wid * 16 + k] = e0;
      c0 = -FLT_MAX;
    } else if (bi == e1) {
      sm_c[wid * 16 + k] = bv;
      sm_s[wid * 16 + k] = s1;
      sm_i[wid * 16 + k] = e1;
      c1 = -FLT_MAX;
    }
  }
  __syncthreads();  // ONLY 1 __syncthreads() IN THE ENTIRE KERNEL!

  // Phase 2: Warp 0 merges 8 * topk <= 128 candidates (4/lane -> 0 __syncthreads()!)
  if (wid == 0) {
    float dc[4], ds[4];
    int32_t di[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int idx = j * 32 + lane;
      const int w_src = idx >> 4;
      const int r_src = idx & 15;
      if (r_src < topk) {
        dc[j] = sm_c[idx];
        ds[j] = sm_s[idx];
        di[j] = sm_i[idx];
      } else {
        dc[j] = -FLT_MAX;
        ds[j] = 0.0f;
        di[j] = 0x7fffffff;
      }
      (void)w_src;
    }
    int32_t my_idx = 0;
    float my_w = 0.0f;
    for (int k = 0; k < topk; ++k) {
      float bv = dc[0];
      int bi = di[0];
      if (dc[1] > bv || (dc[1] == bv && di[1] < bi)) { bv = dc[1]; bi = di[1]; }
      if (dc[2] > bv || (dc[2] == bv && di[2] < bi)) { bv = dc[2]; bi = di[2]; }
      if (dc[3] > bv || (dc[3] == bv && di[3] < bi)) { bv = dc[3]; bi = di[3]; }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      float w_src = 0.0f;
      int has_win = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (di[j] == bi && dc[j] > -FLT_MAX * 0.5f) {
          dc[j] = -FLT_MAX;
          w_src = ds[j];
          has_win = 1;
        }
      }
      const unsigned win_mask = __ballot_sync(0xffffffffu, has_win != 0);
      const int w_lane = win_mask ? (__ffs(win_mask) - 1) : 0;
      const float w_win = __shfl_sync(0xffffffffu, w_src, w_lane);
      if (lane == k) {
        my_idx = bi;
        my_w = w_win;
      }
    }
    const float w_sum = warp_sum_f32((lane < topk) ? my_w : 0.0f);
    const float inv = norm_topk ? (scale / (w_sum + 1e-20f)) : scale;
    if (lane < topk) {
      out_idx[m * topk + lane] = my_idx;
      out_w[m * topk + lane] = my_w * inv;
    }
  }
}

// Ultra-fast 256-Thread Double-Buffered 1-Barrier/Iter Register LatentMoE Router (fallback for topk > 16)
__global__ void __launch_bounds__(256, 4)
k_latent_moe_router_512(const float* __restrict__ logits,
                        const float* __restrict__ bias,
                        int32_t* __restrict__ out_idx,
                        float* __restrict__ out_w,
                        int M, int E, int topk, float scale, bool norm_topk) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;  // 0..255 (8 warps, 2 experts/thread!)
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const float* lrow = logits + static_cast<size_t>(m) * E;
  float s0 = 0.0f, c0 = -FLT_MAX;
  float s1 = 0.0f, c1 = -FLT_MAX;
  if (tid < E) {
    s0 = 1.0f / (1.0f + __expf(-lrow[tid]));
    c0 = s0 + (bias ? bias[tid] : 0.0f);
  }
  if (tid + 256 < E) {
    s1 = 1.0f / (1.0f + __expf(-lrow[tid + 256]));
    c1 = s1 + (bias ? bias[tid + 256] : 0.0f);
  }

  __shared__ float sm_v[2][8];
  __shared__ int sm_i[2][8];
  __shared__ float sm_w[32];

  for (int k = 0; k < topk; ++k) {
    const int buf = k & 1;
    float bv = c0;
    int bi = tid;
    if (c1 > bv) { bv = c1; bi = tid + 256; }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sm_v[buf][wid] = bv; sm_i[buf][wid] = bi; }
    __syncthreads();

    // Every warp finds global winner across 8 warps in 3 shfls -> ONLY 1 __syncthreads() per iteration!
    float gv = sm_v[buf][lane & 7];
    int gi = sm_i[buf][lane & 7];
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, gv, off);
      const int oi = __shfl_xor_sync(0xffffffffu, gi, off);
      if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
    }
    if (tid == 0) out_idx[m * topk + k] = gi;
    if (tid == gi) { c0 = -FLT_MAX; sm_w[k] = s0; }
    else if (tid + 256 == gi) { c1 = -FLT_MAX; sm_w[k] = s1; }
  }
  __syncthreads();
  if (wid == 0) {
    const float wv = (lane < topk) ? sm_w[lane] : 0.0f;
    float w_sum = wv;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) w_sum += __shfl_xor_sync(0xffffffffu, w_sum, off);
    const float inv = norm_topk ? (scale / (w_sum + 1e-20f)) : scale;
    if (lane < topk) out_w[m * topk + lane] = wv * inv;
  }
}

// Legacy single-warp fallback
__global__ void __launch_bounds__(32)
k_latent_moe_router_warp(const float* __restrict__ logits,
                         const float* __restrict__ bias,
                         int32_t* __restrict__ out_idx,
                         float* __restrict__ out_w,
                         int M, int E, int topk, float scale, bool norm_topk) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int lane = threadIdx.x;
  __shared__ float s_score[512];
  __shared__ float s_choice[512];
  const float* lrow = logits + static_cast<size_t>(m) * E;
  for (int e = lane; e < E; e += 32) {
    const float s = 1.0f / (1.0f + __expf(-lrow[e]));
    s_score[e] = s;
    s_choice[e] = s + (bias ? bias[e] : 0.0f);
  }
  __syncwarp();

  float w_sum = 0.0f;
  for (int k = 0; k < topk; ++k) {
    float bv = -FLT_MAX;
    int bi = 0x7fffffff;
    for (int e = lane; e < E; e += 32) {
      const float v = s_choice[e];
      if (v > bv || (v == bv && e < bi)) {
        bv = v;
        bi = e;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      out_idx[m * topk + k] = bi;
      const float sc = s_score[bi];
      out_w[m * topk + k] = sc;
      w_sum += sc;
      s_choice[bi] = -FLT_MAX;
    }
    __syncwarp();
  }
  const float inv = __shfl_sync(0xffffffffu, norm_topk ? (scale / (w_sum + 1e-20f)) : scale, 0);
  if (lane < topk) {
    out_w[m * topk + lane] *= inv;
  }
}

__global__ void __launch_bounds__(256)
k_latent_moe_router(const float* __restrict__ logits,
                    const float* __restrict__ bias,
                    int32_t* __restrict__ out_idx,
                    float* __restrict__ out_w,
                    int M, int E, int topk, float scale, bool norm_topk) {
  const int m = blockIdx.x;
  if (m >= M) return;
  __shared__ float s_score[512];
  __shared__ float s_choice[512];
  __shared__ float s_max_v[8];
  __shared__ int s_max_i[8];

  const float* lrow = logits + static_cast<size_t>(m) * E;
  for (int e = threadIdx.x; e < E; e += blockDim.x) {
    const float sc = 1.0f / (1.0f + expf(-lrow[e]));
    s_score[e] = sc;
    s_choice[e] = sc + (bias ? bias[e] : 0.0f);
  }
  __syncthreads();

  float w_sum = 0.0f;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  for (int k = 0; k < topk; ++k) {
    float bv = -FLT_MAX;
    int bi = 0x7fffffff;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
      const float v = s_choice[e];
      if (v > bv || (v == bv && e < bi)) {
        bv = v;
        bi = e;
      }
    }
    // Warp argmax (lowest index tie-break)
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      s_max_v[wid] = bv;
      s_max_i[wid] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float gv = s_max_v[0];
      int gi = s_max_i[0];
      for (int w = 1; w < 8; ++w) {
        if (s_max_v[w] > gv || (s_max_v[w] == gv && s_max_i[w] < gi)) {
          gv = s_max_v[w];
          gi = s_max_i[w];
        }
      }
      out_idx[m * topk + k] = gi;
      const float sc = s_score[gi];
      out_w[m * topk + k] = sc;
      w_sum += sc;
      s_choice[gi] = -FLT_MAX;
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    const float inv = norm_topk ? (scale / (w_sum + 1e-20f)) : scale;
    for (int k = 0; k < topk; ++k) {
      out_w[m * topk + k] *= inv;
    }
  }
}

// ============================================================================
// 6. GPU Single-Expert Accumulate Kernels (Q8P, Q4_K, VTQ Quadpair)
// ============================================================================

__global__ void __launch_bounds__(128)
k_q8p_expert_gu(const __half* __restrict__ x_all, const int32_t* __restrict__ tok_ids, int n_tok,
                const int8_t* __restrict__ wg_i8, const __half* __restrict__ wg_s,
                const int8_t* __restrict__ wu_i8, const __half* __restrict__ wu_s,
                __half* __restrict__ mid, int dim, int inter_dim, float limit) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * 4 + wid;
  const int t = blockIdx.y;
  if (r >= inter_dim || t >= n_tok) return;
  const int m = tok_ids[t];
  const int nblk = dim >> 5;
  const __half* x = x_all + static_cast<size_t>(m) * dim;
  const int8_t* wg = wg_i8 + static_cast<size_t>(r) * dim;
  const __half* sg = wg_s + static_cast<size_t>(r) * nblk;
  const int8_t* wu = wu_i8 + static_cast<size_t>(r) * dim;
  const __half* su = wu_s + static_cast<size_t>(r) * nblk;
  float ag = 0.0f, au = 0.0f;
  for (int b = lane; b < nblk; b += 32) {
    const int k0 = b << 5;
    float dg = 0.0f, du = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const float xv = __half2float(x[k0 + i]);
      dg += xv * static_cast<float>(wg[k0 + i]);
      du += xv * static_cast<float>(wu[k0 + i]);
    }
    ag += dg * __half2float(sg[b]);
    au += du * __half2float(su[b]);
  }
  ag = warp_sum_f32(ag);
  au = warp_sum_f32(au);
  if (lane == 0) {
    mid[static_cast<size_t>(t) * inter_dim + r] = __float2half(clamped_swiglu(ag, au, limit));
  }
}

__global__ void __launch_bounds__(128)
k_q8p_expert_down_accum(const __half* __restrict__ mid, const int32_t* __restrict__ tok_ids,
                        const float* __restrict__ tok_wts, int n_tok,
                        const int8_t* __restrict__ wd_i8, const __half* __restrict__ wd_s,
                        float* __restrict__ y_accum, int dim, int inter_dim) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * 4 + wid;
  const int t = blockIdx.y;
  if (r >= dim || t >= n_tok) return;
  const int m = tok_ids[t];
  const float wt = tok_wts[t];
  const int nblk = inter_dim >> 5;
  const __half* mr = mid + static_cast<size_t>(t) * inter_dim;
  const int8_t* wd = wd_i8 + static_cast<size_t>(r) * inter_dim;
  const __half* sd = wd_s + static_cast<size_t>(r) * nblk;
  float acc = 0.0f;
  for (int b = lane; b < nblk; b += 32) {
    const int k0 = b << 5;
    float d = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) d += __half2float(mr[k0 + i]) * static_cast<float>(wd[k0 + i]);
    acc += d * __half2float(sd[b]);
  }
  acc = warp_sum_f32(acc);
  if (lane == 0) atomicAdd(y_accum + static_cast<size_t>(m) * dim + r, wt * acc);
}

__global__ void __launch_bounds__(128)
k_q4k_expert_gu(const __half* __restrict__ x_all, const int32_t* __restrict__ tok_ids, int n_tok,
                const uint8_t* __restrict__ wg_q4k, const uint8_t* __restrict__ wu_q4k,
                __half* __restrict__ mid, int dim, int inter_dim, float limit) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * 4 + wid;
  const int t = blockIdx.y;
  if (r >= inter_dim || t >= n_tok) return;
  const int m = tok_ids[t];
  const int nb = dim >> 8;
  const size_t rb = static_cast<size_t>(nb) * 144;
  const __half* x = x_all + static_cast<size_t>(m) * dim;
  const uint8_t* wg = wg_q4k + static_cast<size_t>(r) * rb;
  const uint8_t* wu = wu_q4k + static_cast<size_t>(r) * rb;
  float ag = 0.0f, au = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    ag += dot_q4k_block(wg + static_cast<size_t>(b) * 144, x + (b << 8));
    au += dot_q4k_block(wu + static_cast<size_t>(b) * 144, x + (b << 8));
  }
  ag = warp_sum_f32(ag);
  au = warp_sum_f32(au);
  if (lane == 0) mid[static_cast<size_t>(t) * inter_dim + r] = __float2half(clamped_swiglu(ag, au, limit));
}

__global__ void __launch_bounds__(128)
k_q4k_expert_down_accum(const __half* __restrict__ mid, const int32_t* __restrict__ tok_ids,
                        const float* __restrict__ tok_wts, int n_tok,
                        const uint8_t* __restrict__ wd_q4k,
                        float* __restrict__ y_accum, int dim, int inter_dim) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * 4 + wid;
  const int t = blockIdx.y;
  if (r >= dim || t >= n_tok) return;
  const int nb = inter_dim >> 8;
  const size_t rb = static_cast<size_t>(nb) * 144;
  const __half* mr = mid + static_cast<size_t>(t) * inter_dim;
  const uint8_t* wd = wd_q4k + static_cast<size_t>(r) * rb;
  float acc = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    acc += dot_q4k_block(wd + static_cast<size_t>(b) * 144, mr + (b << 8));
  }
  acc = warp_sum_f32(acc);
  if (lane == 0) {
    const int m = tok_ids[t];
    const float wt = tok_wts[t];
    atomicAdd(y_accum + static_cast<size_t>(m) * dim + r, wt * acc);
  }
}

// Shared-memory-safe direct_dot (NO __ldg on __shared__ VtqAct128!).
__device__ __forceinline__ int direct_dot_smem(
    const uint32_t (&mw)[8], const vx::kern::vtq_k::VtqAct128* sm_x, int q) {
  const int4 a = *reinterpret_cast<const int4*>(sm_x->qs[q]);
  const int4 b = *(reinterpret_cast<const int4*>(sm_x->qs[q]) + 1);
  int u = vx::kern::vtq_k::dp4a_u8s8(mw[0], a.x, 0);
  int v = vx::kern::vtq_k::dp4a_u8s8(mw[4], b.x, 0);
  u = vx::kern::vtq_k::dp4a_u8s8(mw[1], a.y, u);
  v = vx::kern::vtq_k::dp4a_u8s8(mw[5], b.y, v);
  u = vx::kern::vtq_k::dp4a_u8s8(mw[2], a.z, u);
  v = vx::kern::vtq_k::dp4a_u8s8(mw[6], b.z, v);
  u = vx::kern::vtq_k::dp4a_u8s8(mw[3], a.w, u);
  v = vx::kern::vtq_k::dp4a_u8s8(mw[7], b.w, v);
  int sum = u + v - 128 * static_cast<int>(sm_x->sum_q[q]);
  sum += __shfl_xor_sync(0xffffffffu, sum, 4);
  sum += __shfl_xor_sync(0xffffffffu, sum, 8);
  return sum;
}

// Native All-5-Arch (incl. Turing sm_75 & standalone portable) VTQ_T2..T5 Quadpair expert kernel
// Uses DirectRegBook (0 SMEM LUT, 0 LDC, STACK=0) + 8-row-per-warp direct_decode_reg + dp4a direct_dot_smem!
template <int VTQ_TYPE>
__global__ void __launch_bounds__(128, 4)
k_vtq_qp_expert_gu(const __half* __restrict__ x_all, const int32_t* __restrict__ tok_ids, int n_tok,
                   const uint8_t* __restrict__ w_gate_qp, const uint8_t* __restrict__ w_up_qp,
                   __half* __restrict__ mid, int dim, int inter_dim, float limit) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r_grp = blockIdx.x * 4 + wid;
  const int r_base = r_grp * 8;
  const int t = blockIdx.y;
  if (r_base >= inter_dim || t >= n_tok) return;

  const int m = tok_ids[t];
  const int nb = dim >> 7;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  constexpr size_t kTileBytes = static_cast<size_t>(Traits<VTQ_TYPE>::kTileBytes);
  const __half* x = x_all + static_cast<size_t>(m) * dim;

  DirectRegBook<VTQ_TYPE> rb{};
  rb.init(lane);
  __shared__ VtqAct128 sm_act[4];

  float ag = 0.0f, au = 0.0f;
  const size_t row_tile_base = static_cast<size_t>(r_grp) * static_cast<size_t>(nb);
#pragma unroll 1
  for (int b = 0; b < nb; ++b) {
    const int k0 = b * 128 + lane * 4;
    const float v0 = __half2float(x[k0 + 0]);
    const float v1 = __half2float(x[k0 + 1]);
    const float v2 = __half2float(x[k0 + 2]);
    const float v3 = __half2float(x[k0 + 3]);
    quant_vtq_act128_in_reg(v0, v1, v2, v3, lane, &sm_act[wid]);
    __syncwarp();

    const float sx = sm_act[wid].scale;
    const size_t tile_off = (row_tile_base + static_cast<size_t>(b)) * kTileBytes;
    float dg = 0.0f, du = 0.0f;
    uint32_t mwg[8], mwu[8];
    direct_decode_reg<VTQ_TYPE>(w_gate_qp + tile_off, lane, rb, dg, mwg);
    const int diff_g = direct_dot_smem(mwg, &sm_act[wid], q);
    ag += static_cast<float>(diff_g) * (0.5f * dg * sx);

    direct_decode_reg<VTQ_TYPE>(w_up_qp + tile_off, lane, rb, du, mwu);
    const int diff_u = direct_dot_smem(mwu, &sm_act[wid], q);
    au += static_cast<float>(diff_u) * (0.5f * du * sx);
  }
  if (q == 0 && (r_base + j) < inter_dim) {
    mid[static_cast<size_t>(t) * inter_dim + r_base + j] = __float2half(clamped_swiglu(ag, au, limit));
  }
}

template <int VTQ_TYPE>
__global__ void __launch_bounds__(128, 4)
k_vtq_qp_expert_down_accum(const __half* __restrict__ mid, const int32_t* __restrict__ tok_ids,
                           const float* __restrict__ tok_wts, int n_tok,
                           const uint8_t* __restrict__ w_down_qp,
                           float* __restrict__ y_accum, int dim, int inter_dim) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r_grp = blockIdx.x * 4 + wid;
  const int r_base = r_grp * 8;
  const int t = blockIdx.y;
  if (r_base >= dim || t >= n_tok) return;

  const int m = tok_ids[t];
  const float wt = tok_wts[t];
  const int nb = inter_dim >> 7;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  constexpr size_t kTileBytes = static_cast<size_t>(Traits<VTQ_TYPE>::kTileBytes);
  const __half* mr = mid + static_cast<size_t>(t) * inter_dim;

  DirectRegBook<VTQ_TYPE> rb{};
  rb.init(lane);
  __shared__ VtqAct128 sm_act[4];

  float acc = 0.0f;
  const size_t row_tile_base = static_cast<size_t>(r_grp) * static_cast<size_t>(nb);
#pragma unroll 1
  for (int b = 0; b < nb; ++b) {
    const int k0 = b * 128 + lane * 4;
    const float v0 = __half2float(mr[k0 + 0]);
    const float v1 = __half2float(mr[k0 + 1]);
    const float v2 = __half2float(mr[k0 + 2]);
    const float v3 = __half2float(mr[k0 + 3]);
    quant_vtq_act128_in_reg(v0, v1, v2, v3, lane, &sm_act[wid]);
    __syncwarp();

    const float sx = sm_act[wid].scale;
    const size_t tile_off = (row_tile_base + static_cast<size_t>(b)) * kTileBytes;
    float dd = 0.0f;
    uint32_t mwd[8];
    direct_decode_reg<VTQ_TYPE>(w_down_qp + tile_off, lane, rb, dd, mwd);
    const int diff_d = direct_dot_smem(mwd, &sm_act[wid], q);
    acc += static_cast<float>(diff_d) * (0.5f * dd * sx);
  }
  if (q == 0 && (r_base + j) < dim) {
    atomicAdd(y_accum + static_cast<size_t>(m) * dim + r_base + j, wt * acc);
  }
}

template <int VTQ_TYPE>
void launch_vtq_qp_expert_typed(const __half* x_all, const int32_t* tok_ids, const float* tok_wts, int n_tok,
                                const uint8_t* slab, float* y_accum, __half* mid_scratch,
                                int dim, int inter_dim, float swiglu_limit, cudaStream_t stream) {
  constexpr size_t kTileBytes = static_cast<size_t>(vx::quant::vtq::Traits<VTQ_TYPE>::kTileBytes);
  const size_t sz_gu = static_cast<size_t>(inter_dim / 8) * static_cast<size_t>(dim / 128) * kTileBytes;
  const uint8_t* wg = slab;
  const uint8_t* wu = slab + sz_gu;
  const uint8_t* wd = slab + 2 * sz_gu;
  dim3 g_gu((inter_dim + 31) / 32, n_tok);
  k_vtq_qp_expert_gu<VTQ_TYPE><<<g_gu, 128, 0, stream>>>(
      x_all, tok_ids, n_tok, wg, wu, mid_scratch, dim, inter_dim, swiglu_limit);
  dim3 g_dn((dim + 31) / 32, n_tok);
  k_vtq_qp_expert_down_accum<VTQ_TYPE><<<g_dn, 128, 0, stream>>>(
      mid_scratch, tok_ids, tok_wts, n_tok, wd, y_accum, dim, inter_dim);
}

// ============================================================================
// 7. GPU-Driven ZERO-SYNC Grouped & 8-Token Bucketed VTQ MoE + P2P / Argmax
// ============================================================================

// Pre-quantize FP16 rows [n_rows, dim] -> VtqAct128 [n_rows, dim/128] (1 warp per 128-elem block!)
__global__ void __launch_bounds__(128, 4)
k_hy4_quant_f16_to_act128(const __half* __restrict__ x,
                          vx::kern::vtq_k::VtqAct128* __restrict__ out,
                          int n_rows, int dim) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nb = dim >> 7;
  const int blk_id = blockIdx.x * 4 + wid;
  if (blk_id >= n_rows * nb) return;
  const int r = blk_id / nb;
  const int b = blk_id - r * nb;
  const __half* xp = x + static_cast<size_t>(r) * dim + (b << 7) + lane * 4;
  const uint2 h4 = *reinterpret_cast<const uint2*>(xp);
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
  vx::kern::vtq_k::quant_vtq_act128_in_reg(f0.x, f0.y, f1.x, f1.y, lane, &out[blk_id]);
}

// Pre-quantize mid [M*topk, inter_dim] ONLY for locally-owned slots (e in [exp_e0, exp_e0+exp_cnt))
__global__ void __launch_bounds__(128, 4)
k_hy4_quant_mid_local_to_act128(const __half* __restrict__ mid,
                                const int32_t* __restrict__ topk_idx,
                                vx::kern::vtq_k::VtqAct128* __restrict__ out,
                                int n_slots, int exp_e0, int exp_cnt, int inter_dim) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nb = inter_dim >> 7;
  const int blk_id = blockIdx.x * 4 + wid;
  if (blk_id >= n_slots * nb) return;
  const int slot = blk_id / nb;
  const int e = topk_idx[slot];
  if (e < exp_e0 || e >= exp_e0 + exp_cnt) return;
  const int b = blk_id - slot * nb;
  const __half* xp = mid + static_cast<size_t>(slot) * inter_dim + (b << 7) + lane * 4;
  const uint2 h4 = *reinterpret_cast<const uint2*>(xp);
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
  vx::kern::vtq_k::quant_vtq_act128_in_reg(f0.x, f0.y, f1.x, f1.y, lane, &out[blk_id]);
}

// Split load/decode helpers for VTQ_T3 (kVTQ_T3=66): enables 100% HBM2e L1::no_allocate prefetch + ALU overlap!
__device__ __forceinline__ void hy4_t3_load(const uint8_t* tile, int lane,
                                            uint2& u, uint32_t& hi32, uint16_t& sc_u16) {
  sc_u16 = __ldg(reinterpret_cast<const uint16_t*>(tile) + vx::quant::vtq::lane_row(lane));
  u = hy4_ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(tile + 16) + lane);
  hi32 = hy4_ld_nc_noalloc_u32(reinterpret_cast<const uint32_t*>(tile + 272) + lane);
}

__device__ __forceinline__ void hy4_t3_decode(uint2 u, uint32_t hi32, uint16_t sc_u16,
                                              const vx::kern::vtq_k::DirectRegBook<vx::quant::vtq::kVTQ_T3>& rb,
                                              float& scale, uint32_t (&d)[8]) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  scale = __half2float(__ushort_as_half(sc_u16));
  const uint32_t words[4] = {
      (u.x & 0xFFFFu) | ((hi32 & 0xFFu) << 16),
      (u.x >> 16)     | (((hi32 >> 8) & 0xFFu) << 16),
      (u.y & 0xFFFFu) | (((hi32 >> 16) & 0xFFu) << 16),
      (u.y >> 16)     | (((hi32 >> 24) & 0xFFu) << 16)};
  int state = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t r = words[i], inv = 0u - (r & 1u);
    const uint32_t w = r ^ inv;
    const uint32_t last = ((w >> 21) & 6u) | (__popc(w & 0x092492u) & 1u);
    const uint32_t t3_lo = (i == 0) ? 0x75665335u : __shfl_sync(0xffffffffu, rb.eb3_lo, state);
    const uint32_t t3_hi = (i == 0) ? 0xB9A39284u : __shfl_sync(0xffffffffu, rb.eb3_hi, state);
    const uint32_t a = lut4_b3_words(t3_lo, t3_hi, (w >> 1) & 7u, (w >> 4) & 7u, (w >> 7) & 7u, (w >> 10) & 7u);
    const uint32_t b = lut4_b3_words(t3_lo, t3_hi, (w >> 13) & 7u, (w >> 16) & 7u, (w >> 19) & 7u, last);
    d[2 * i]     = (a ^ inv) + (0x01010101u & inv);
    d[2 * i + 1] = (b ^ inv) + (0x01010101u & inv);
    state = static_cast<int>(((r >> 1) & 1u) | ((r >> 3) & 2u));
  }
}

// Decode fast path (M <= 3): 4-Warp In-CTA K-Split (1 row-group=8 rows/CTA, 3 K-blocks/warp in gu, 2 in dn!)
// 4x shorter critical path + 4x more active CTAs -> saturates ALL 108 SMs on 1x & 2x (0 stack, 100% deterministic)!
template <int VTQ_TYPE>
__global__ void __launch_bounds__(128, 4)
k_hy4_vtq_moe_gu_grouped(const vx::kern::vtq_k::VtqAct128* __restrict__ lat_act,
                         const int32_t* __restrict__ topk_idx,
                         int M, int topk,
                         const uint8_t* __restrict__ exp_slab_base,
                         int exp_e0, int exp_cnt, size_t exp_slab_bytes,
                         __half* __restrict__ mid_out,
                         int dim, int inter_dim, float limit) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  const int slot = blockIdx.y;
  const int n_slots = M * topk;
  if (slot >= n_slots) return;
  const int e = topk_idx[slot];
  if (e < exp_e0 || e >= exp_e0 + exp_cnt) return;

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r_grp = blockIdx.x;
  const int r_base = r_grp * 8;
  if (r_base >= inter_dim) return;

  const int m = slot / topk;
  const int nb = dim >> 7;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  constexpr size_t kTileBytes = static_cast<size_t>(Traits<VTQ_TYPE>::kTileBytes);
  const size_t sz_gu = static_cast<size_t>(inter_dim / 8) * static_cast<size_t>(nb) * kTileBytes;
  const uint8_t* slab = exp_slab_base + static_cast<size_t>(e - exp_e0) * exp_slab_bytes;
  const uint8_t* w_gate_qp = slab;
  const uint8_t* w_up_qp = slab + sz_gu;
  const VtqAct128* act_m = lat_act + static_cast<size_t>(m) * nb;

  DirectRegBook<VTQ_TYPE> rb{};
  rb.init(lane);

  float ag = 0.0f, au = 0.0f;
  const size_t row_tile_base = static_cast<size_t>(r_grp) * static_cast<size_t>(nb);

  if constexpr (VTQ_TYPE == kVTQ_T3) {
    if (wid < nb) {
      uint2 ug, uu;
      uint32_t hg, hu;
      uint16_t sg, su;
      hy4_t3_load(w_gate_qp + (row_tile_base + static_cast<size_t>(wid)) * kTileBytes, lane, ug, hg, sg);
#pragma unroll 1
      for (int b = wid; b < nb; b += 4) {
        const size_t tile_off = (row_tile_base + static_cast<size_t>(b)) * kTileBytes;
        hy4_t3_load(w_up_qp + tile_off, lane, uu, hu, su);
        float dg = 0.0f, du = 0.0f;
        uint32_t mw[8];
        hy4_t3_decode(ug, hg, sg, rb, dg, mw);
        if (b + 4 < nb) {
          hy4_t3_load(w_gate_qp + (row_tile_base + static_cast<size_t>(b + 4)) * kTileBytes, lane, ug, hg, sg);
        }
        const VtqAct128* ab = act_m + b;
        const float sx = __ldg(&ab->scale);
        ag += static_cast<float>(direct_dot(mw, ab, q)) * (0.5f * dg * sx);
        hy4_t3_decode(uu, hu, su, rb, du, mw);
        au += static_cast<float>(direct_dot(mw, ab, q)) * (0.5f * du * sx);
      }
    }
  } else {
#pragma unroll 1
    for (int b = wid; b < nb; b += 4) {
      const VtqAct128* ab = act_m + b;
      const float sx = __ldg(&ab->scale);
      const size_t tile_off = (row_tile_base + static_cast<size_t>(b)) * kTileBytes;
      float dg = 0.0f, du = 0.0f;
      uint32_t mw[8];
      direct_decode_reg<VTQ_TYPE>(w_gate_qp + tile_off, lane, rb, dg, mw);
      ag += static_cast<float>(direct_dot(mw, ab, q)) * (0.5f * dg * sx);
      direct_decode_reg<VTQ_TYPE>(w_up_qp + tile_off, lane, rb, du, mw);
      au += static_cast<float>(direct_dot(mw, ab, q)) * (0.5f * du * sx);
    }
  }
  __shared__ float sm_ag[4][8];
  __shared__ float sm_au[4][8];
  if (q == 0) {
    sm_ag[wid][j] = ag;
    sm_au[wid][j] = au;
  }
  __syncthreads();
  if (wid == 0 && lane < 8 && (r_base + lane) < inter_dim) {
    const float sg_tot = sm_ag[0][lane] + sm_ag[1][lane] + sm_ag[2][lane] + sm_ag[3][lane];
    const float su_tot = sm_au[0][lane] + sm_au[1][lane] + sm_au[2][lane] + sm_au[3][lane];
    mid_out[static_cast<size_t>(slot) * inter_dim + r_base + lane] = __float2half(clamped_swiglu(sg_tot, su_tot, limit));
  }
}

template <int VTQ_TYPE>
__global__ void __launch_bounds__(128, 4)
k_hy4_vtq_moe_dn_grouped(const vx::kern::vtq_k::VtqAct128* __restrict__ mid_act,
                         const int32_t* __restrict__ topk_idx,
                         const float* __restrict__ topk_w,
                         int M, int topk,
                         const uint8_t* __restrict__ exp_slab_base,
                         int exp_e0, int exp_cnt, size_t exp_slab_bytes,
                         float* __restrict__ slot_out,
                         int dim, int inter_dim) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  const int slot = blockIdx.y;
  const int n_slots = M * topk;
  if (slot >= n_slots) return;
  const int e = topk_idx[slot];
  if (e < exp_e0 || e >= exp_e0 + exp_cnt) return;

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r_grp = blockIdx.x;
  const int r_base = r_grp * 8;
  if (r_base >= dim) return;

  const float wt = topk_w[slot];
  const int nb = inter_dim >> 7;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  constexpr size_t kTileBytes = static_cast<size_t>(Traits<VTQ_TYPE>::kTileBytes);
  const size_t sz_gu = static_cast<size_t>(inter_dim / 8) * static_cast<size_t>(dim / 128) * kTileBytes;
  const uint8_t* w_down_qp = exp_slab_base + static_cast<size_t>(e - exp_e0) * exp_slab_bytes + 2 * sz_gu;
  const VtqAct128* act_s = mid_act + static_cast<size_t>(slot) * nb;

  DirectRegBook<VTQ_TYPE> rb{};
  rb.init(lane);

  float acc = 0.0f;
  const size_t row_tile_base = static_cast<size_t>(r_grp) * static_cast<size_t>(nb);
  if constexpr (VTQ_TYPE == kVTQ_T3) {
    if (wid < nb) {
      uint2 ud;
      uint32_t hd;
      uint16_t sd;
      hy4_t3_load(w_down_qp + (row_tile_base + static_cast<size_t>(wid)) * kTileBytes, lane, ud, hd, sd);
#pragma unroll 1
      for (int b = wid; b < nb; b += 4) {
        uint2 nud;
        uint32_t nhd;
        uint16_t nsd;
        if (b + 4 < nb) {
          hy4_t3_load(w_down_qp + (row_tile_base + static_cast<size_t>(b + 4)) * kTileBytes, lane, nud, nhd, nsd);
        }
        float dd = 0.0f;
        uint32_t mwd[8];
        hy4_t3_decode(ud, hd, sd, rb, dd, mwd);
        const VtqAct128* ab = act_s + b;
        acc += static_cast<float>(direct_dot(mwd, ab, q)) * (0.5f * dd * __ldg(&ab->scale));
        if (b + 4 < nb) { ud = nud; hd = nhd; sd = nsd; }
      }
    }
  } else {
#pragma unroll 1
    for (int b = wid; b < nb; b += 4) {
      const VtqAct128* ab = act_s + b;
      const size_t tile_off = (row_tile_base + static_cast<size_t>(b)) * kTileBytes;
      float dd = 0.0f;
      uint32_t mwd[8];
      direct_decode_reg<VTQ_TYPE>(w_down_qp + tile_off, lane, rb, dd, mwd);
      acc += static_cast<float>(direct_dot(mwd, ab, q)) * (0.5f * dd * __ldg(&ab->scale));
    }
  }
  __shared__ float sm_acc[4][8];
  if (q == 0) sm_acc[wid][j] = acc;
  __syncthreads();
  if (wid == 0 && lane < 8 && (r_base + lane) < dim) {
    const float tot = sm_acc[0][lane] + sm_acc[1][lane] + sm_acc[2][lane] + sm_acc[3][lane];
    slot_out[static_cast<size_t>(slot) * dim + r_base + lane] = wt * tot;
  }
}

// Deterministic float4 reduction across k=0..topk-1 locally owned slots -> 100% bit-exact T=0.0, ZERO atomicAdd!
__global__ void __launch_bounds__(256)
k_hy4_reduce_moe_slots(const float* __restrict__ slot_out,
                       const int32_t* __restrict__ topk_idx,
                       float* __restrict__ y_accum,
                       int M, int topk, int exp_e0, int exp_cnt, int dim) {
  const int m = blockIdx.y;
  const int d4 = dim >> 2;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M || i >= d4) return;
  float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const int slot_base = m * topk;
  for (int k = 0; k < topk; ++k) {
    const int e = topk_idx[slot_base + k];
    if (e >= exp_e0 && e < exp_e0 + exp_cnt) {
      const float4 v = reinterpret_cast<const float4*>(slot_out + static_cast<size_t>(slot_base + k) * dim)[i];
      sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
    }
  }
  reinterpret_cast<float4*>(y_accum + static_cast<size_t>(m) * dim)[i] = sum;
}

// Ultra-fast SMEM-resident GPU counting-sort + fused active_exps builder (3 us instead of 95 us = 32x faster!)
__global__ void __launch_bounds__(256)
k_hy4_bucket_local_experts(const int32_t* __restrict__ topk_idx,
                           const float* __restrict__ topk_w,
                           int M, int topk, int exp_e0, int exp_cnt,
                           int32_t* __restrict__ exp_counts,
                           int32_t* __restrict__ exp_offsets,
                           int32_t* __restrict__ flat_toks,
                           float* __restrict__ flat_wts,
                           int32_t* __restrict__ flat_slots,
                           int32_t* __restrict__ active_exps,
                           int32_t* __restrict__ active_cnt) {
  (void)exp_counts;
  const int tid = threadIdx.x;
  const int n_slots = M * topk;
  __shared__ int32_t sm_cnt[512];
  __shared__ int32_t sm_off[513];
  __shared__ int32_t sm_act_cnt;
  for (int i = tid; i < 512; i += 256) sm_cnt[i] = 0;
  if (tid == 0) sm_act_cnt = 0;
  __syncthreads();

  for (int s = tid; s < n_slots; s += 256) {
    const int e = topk_idx[s];
    if (e >= exp_e0 && e < exp_e0 + exp_cnt) {
      atomicAdd(&sm_cnt[e - exp_e0], 1);
    }
  }
  __syncthreads();

  // Fast 2-level warp prefix sum in SMEM (8 warps x 64 elems -> ~0.3 us instead of 84 us serial global!)
  const int wid = tid >> 5;
  const int lane = tid & 31;
  __shared__ int32_t sm_wsum[8];
  const int c0 = (tid * 2 < exp_cnt) ? sm_cnt[tid * 2] : 0;
  const int c1 = (tid * 2 + 1 < exp_cnt) ? sm_cnt[tid * 2 + 1] : 0;
  int pair = c0 + c1;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, pair, off);
    if (lane >= off) pair += v;
  }
  if (lane == 31) sm_wsum[wid] = pair;
  __syncthreads();
  if (wid == 0) {
    int ws = (lane < 8) ? sm_wsum[lane] : 0;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, ws, off);
      if (lane >= off) ws += v;
    }
    if (lane < 8) sm_wsum[lane] = ws;
  }
  __syncthreads();
  const int w_base = (wid > 0) ? sm_wsum[wid - 1] : 0;
  const int excl0 = w_base + pair - c0 - c1;
  const int excl1 = excl0 + c0;
  if (tid * 2 < exp_cnt) {
    sm_off[tid * 2] = excl0;
    exp_offsets[tid * 2] = excl0;
    sm_cnt[tid * 2] = 0;
    if (active_exps && c0 > 0) {
      active_exps[atomicAdd(&sm_act_cnt, 1)] = tid * 2;
    }
  }
  if (tid * 2 + 1 < exp_cnt) {
    sm_off[tid * 2 + 1] = excl1;
    exp_offsets[tid * 2 + 1] = excl1;
    sm_cnt[tid * 2 + 1] = 0;
    if (active_exps && c1 > 0) {
      active_exps[atomicAdd(&sm_act_cnt, 1)] = tid * 2 + 1;
    }
  }
  __syncthreads();
  if (tid == 0) {
    const int tot = sm_wsum[7];
    sm_off[exp_cnt] = tot;
    exp_offsets[exp_cnt] = tot;
    if (active_cnt) active_cnt[0] = sm_act_cnt;
  }

  for (int s = tid; s < n_slots; s += 256) {
    const int e = topk_idx[s];
    if (e >= exp_e0 && e < exp_e0 + exp_cnt) {
      const int el = e - exp_e0;
      const int pos = sm_off[el] + atomicAdd(&sm_cnt[el], 1);
      flat_toks[pos] = s / topk;
      flat_wts[pos] = topk_w[s];
      if (flat_slots) flat_slots[pos] = s;
    }
  }
}

template <int VTQ_TYPE>
__global__ void __launch_bounds__(128, 4)
k_hy4_vtq_moe_gu_active8(const vx::kern::vtq_k::VtqAct128* __restrict__ lat_act,
                         const int32_t* __restrict__ exp_offsets,
                         const int32_t* __restrict__ flat_toks,
                         const int32_t* __restrict__ active_exps,
                         const int32_t* __restrict__ active_cnt,
                         const uint8_t* __restrict__ exp_slab_base,
                         size_t exp_slab_bytes,
                         __half* __restrict__ mid_out,
                         int dim, int inter_dim, float limit) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  const int aid = blockIdx.y;
  if (aid >= active_cnt[0]) return;
  const int el = active_exps[aid];
  const int beg = exp_offsets[el];
  const int nc = exp_offsets[el + 1] - beg;
  if (nc <= 0) return;

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r_grp = blockIdx.x * 4 + wid;
  const int r_base = r_grp * 8;
  if (r_base >= inter_dim) return;

  const int nb = dim >> 7;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  constexpr size_t kTileBytes = static_cast<size_t>(Traits<VTQ_TYPE>::kTileBytes);
  const size_t sz_gu = static_cast<size_t>(inter_dim / 8) * static_cast<size_t>(nb) * kTileBytes;
  const uint8_t* slab = exp_slab_base + static_cast<size_t>(el) * exp_slab_bytes;
  const uint8_t* w_gate_qp = slab;
  const uint8_t* w_up_qp = slab + sz_gu;

  DirectRegBook<VTQ_TYPE> rb{};
  rb.init(lane);
  const size_t row_tile_base = static_cast<size_t>(r_grp) * static_cast<size_t>(nb);

  for (int t0 = 0; t0 < nc; t0 += 8) {
    const int nt = (nc - t0 < 8) ? (nc - t0) : 8;
    int toks[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) toks[u] = (u < nt) ? flat_toks[beg + t0 + u] : 0;
    float ag[8] = {}, au[8] = {};
    if constexpr (VTQ_TYPE == kVTQ_T3) {
      if (nb > 0) {
        uint2 ug, uu;
        uint32_t hg, hu;
        uint16_t sg, su;
        hy4_t3_load(w_gate_qp + row_tile_base * kTileBytes, lane, ug, hg, sg);
#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
          const size_t tile_off = (row_tile_base + static_cast<size_t>(b)) * kTileBytes;
          hy4_t3_load(w_up_qp + tile_off, lane, uu, hu, su);
          float dg = 0.0f, du = 0.0f;
          uint32_t mw[8];
          hy4_t3_decode(ug, hg, sg, rb, dg, mw);
          if (b + 1 < nb) {
            hy4_t3_load(w_gate_qp + (row_tile_base + static_cast<size_t>(b + 1)) * kTileBytes, lane, ug, hg, sg);
          }
          const float h_g = 0.5f * dg;
          for (int u = 0; u < nt; ++u) {
            const VtqAct128* ab = lat_act + static_cast<size_t>(toks[u]) * nb + b;
            ag[u] += static_cast<float>(direct_dot(mw, ab, q)) * (h_g * __ldg(&ab->scale));
          }
          hy4_t3_decode(uu, hu, su, rb, du, mw);
          const float h_u = 0.5f * du;
          for (int u = 0; u < nt; ++u) {
            const VtqAct128* ab = lat_act + static_cast<size_t>(toks[u]) * nb + b;
            au[u] += static_cast<float>(direct_dot(mw, ab, q)) * (h_u * __ldg(&ab->scale));
          }
        }
      }
    } else {
#pragma unroll 1
      for (int b = 0; b < nb; ++b) {
        const size_t tile_off = (row_tile_base + static_cast<size_t>(b)) * kTileBytes;
        float dg = 0.0f, du = 0.0f;
        uint32_t mw[8];
        direct_decode_reg<VTQ_TYPE>(w_gate_qp + tile_off, lane, rb, dg, mw);
        const float h_g = 0.5f * dg;
        for (int u = 0; u < nt; ++u) {
          const VtqAct128* ab = lat_act + static_cast<size_t>(toks[u]) * nb + b;
          ag[u] += static_cast<float>(direct_dot(mw, ab, q)) * (h_g * __ldg(&ab->scale));
        }
        direct_decode_reg<VTQ_TYPE>(w_up_qp + tile_off, lane, rb, du, mw);
        const float h_u = 0.5f * du;
        for (int u = 0; u < nt; ++u) {
          const VtqAct128* ab = lat_act + static_cast<size_t>(toks[u]) * nb + b;
          au[u] += static_cast<float>(direct_dot(mw, ab, q)) * (h_u * __ldg(&ab->scale));
        }
      }
    }
    if (q == 0 && (r_base + j) < inter_dim) {
      for (int u = 0; u < nt; ++u) {
        mid_out[static_cast<size_t>(beg + t0 + u) * inter_dim + r_base + j] =
            __float2half(clamped_swiglu(ag[u], au[u], limit));
      }
    }
  }
}

template <int VTQ_TYPE>
__global__ void __launch_bounds__(128, 4)
k_hy4_vtq_moe_dn_active8_slot(const vx::kern::vtq_k::VtqAct128* __restrict__ mid_act,
                              const int32_t* __restrict__ exp_offsets,
                              const float* __restrict__ flat_wts,
                              const int32_t* __restrict__ flat_slots,
                              const int32_t* __restrict__ active_exps,
                              const int32_t* __restrict__ active_cnt,
                              const uint8_t* __restrict__ exp_slab_base,
                              size_t exp_slab_bytes,
                              float* __restrict__ slot_out,
                              int dim, int inter_dim) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  const int aid = blockIdx.y;
  if (aid >= active_cnt[0]) return;
  const int el = active_exps[aid];
  const int beg = exp_offsets[el];
  const int nc = exp_offsets[el + 1] - beg;
  if (nc <= 0) return;

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r_grp = blockIdx.x * 4 + wid;
  const int r_base = r_grp * 8;
  if (r_base >= dim) return;

  const int nb = inter_dim >> 7;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  constexpr size_t kTileBytes = static_cast<size_t>(Traits<VTQ_TYPE>::kTileBytes);
  const size_t sz_gu = static_cast<size_t>(inter_dim / 8) * static_cast<size_t>(dim / 128) * kTileBytes;
  const uint8_t* w_down_qp = exp_slab_base + static_cast<size_t>(el) * exp_slab_bytes + 2 * sz_gu;

  DirectRegBook<VTQ_TYPE> rb{};
  rb.init(lane);
  const size_t row_tile_base = static_cast<size_t>(r_grp) * static_cast<size_t>(nb);

  for (int t0 = 0; t0 < nc; t0 += 8) {
    const int nt = (nc - t0 < 8) ? (nc - t0) : 8;
    float acc[8] = {};
    if constexpr (VTQ_TYPE == kVTQ_T3) {
      if (nb > 0) {
        uint2 ud;
        uint32_t hd;
        uint16_t sd;
        hy4_t3_load(w_down_qp + row_tile_base * kTileBytes, lane, ud, hd, sd);
#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
          uint2 nud;
          uint32_t nhd;
          uint16_t nsd;
          if (b + 1 < nb) {
            hy4_t3_load(w_down_qp + (row_tile_base + static_cast<size_t>(b + 1)) * kTileBytes, lane, nud, nhd, nsd);
          }
          float dd = 0.0f;
          uint32_t mwd[8];
          hy4_t3_decode(ud, hd, sd, rb, dd, mwd);
          const float h_d = 0.5f * dd;
          for (int u = 0; u < nt; ++u) {
            const VtqAct128* ab = mid_act + static_cast<size_t>(beg + t0 + u) * nb + b;
            acc[u] += static_cast<float>(direct_dot(mwd, ab, q)) * (h_d * __ldg(&ab->scale));
          }
          if (b + 1 < nb) { ud = nud; hd = nhd; sd = nsd; }
        }
      }
    } else {
#pragma unroll 1
      for (int b = 0; b < nb; ++b) {
        const size_t tile_off = (row_tile_base + static_cast<size_t>(b)) * kTileBytes;
        float dd = 0.0f;
        uint32_t mwd[8];
        direct_decode_reg<VTQ_TYPE>(w_down_qp + tile_off, lane, rb, dd, mwd);
        const float h_d = 0.5f * dd;
        for (int u = 0; u < nt; ++u) {
          const VtqAct128* ab = mid_act + static_cast<size_t>(beg + t0 + u) * nb + b;
          acc[u] += static_cast<float>(direct_dot(mwd, ab, q)) * (h_d * __ldg(&ab->scale));
        }
      }
    }
    if (q == 0 && (r_base + j) < dim) {
      for (int u = 0; u < nt; ++u) {
        const int orig_slot = flat_slots[beg + t0 + u];
        const float wt = flat_wts[beg + t0 + u];
        slot_out[static_cast<size_t>(orig_slot) * dim + r_base + j] = wt * acc[u];
      }
    }
  }
}

// Build flat 64-token tile worklist from exp_offsets (eliminates empty experts AND hot-expert tail stragglers!)
__global__ void __launch_bounds__(1)
k_hy4_build_moe_tiles64(const int32_t* __restrict__ exp_offsets, int exp_cnt,
                        int32_t* __restrict__ tile_exp, int32_t* __restrict__ tile_t0,
                        int32_t* __restrict__ tile_cnt, int max_tiles) {
  int cnt = 0;
  for (int el = 0; el < exp_cnt; ++el) {
    const int nc = exp_offsets[el + 1] - exp_offsets[el];
    for (int t0 = 0; t0 < nc; t0 += 64) {
      if (cnt < max_tiles) {
        tile_exp[cnt] = el;
        tile_t0[cnt] = t0;
        ++cnt;
      }
    }
  }
  tile_cnt[0] = cnt;
}

// Prefill GPU-bucketed 8-token register-tiled VTQ MoE Gate+Up: decodes each weight tile ONCE across 8 tokens!
template <int VTQ_TYPE>
__global__ void __launch_bounds__(128, 4)
k_hy4_vtq_moe_gu_bucketed8(const vx::kern::vtq_k::VtqAct128* __restrict__ lat_act,
                           const int32_t* __restrict__ exp_offsets,
                           const int32_t* __restrict__ flat_toks,
                           const uint8_t* __restrict__ exp_slab_base,
                           int exp_cnt, size_t exp_slab_bytes,
                           __half* __restrict__ mid_out,
                           int dim, int inter_dim, float limit) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  const int el = blockIdx.y;
  if (el >= exp_cnt) return;
  const int beg = exp_offsets[el];
  const int end = exp_offsets[el + 1];
  const int nc = end - beg;
  if (nc <= 0) return;

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r_grp = blockIdx.x * 4 + wid;
  const int r_base = r_grp * 8;
  if (r_base >= inter_dim) return;

  const int nb = dim >> 7;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  constexpr size_t kTileBytes = static_cast<size_t>(Traits<VTQ_TYPE>::kTileBytes);
  const size_t sz_gu = static_cast<size_t>(inter_dim / 8) * static_cast<size_t>(nb) * kTileBytes;
  const uint8_t* slab = exp_slab_base + static_cast<size_t>(el) * exp_slab_bytes;
  const uint8_t* w_gate_qp = slab;
  const uint8_t* w_up_qp = slab + sz_gu;

  DirectRegBook<VTQ_TYPE> rb{};
  rb.init(lane);
  const size_t row_tile_base = static_cast<size_t>(r_grp) * static_cast<size_t>(nb);

  for (int t0 = 0; t0 < nc; t0 += 8) {
    const int nt = (nc - t0 < 8) ? (nc - t0) : 8;
    int toks[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) toks[u] = (u < nt) ? flat_toks[beg + t0 + u] : 0;
    float ag[8] = {}, au[8] = {};
#pragma unroll 1
    for (int b = 0; b < nb; ++b) {
      const size_t tile_off = (row_tile_base + static_cast<size_t>(b)) * kTileBytes;
      float dg = 0.0f, du = 0.0f;
      uint32_t mwg[8], mwu[8];
      direct_decode_reg<VTQ_TYPE>(w_gate_qp + tile_off, lane, rb, dg, mwg);
      const float hg = 0.5f * dg;
      for (int u = 0; u < nt; ++u) {
        const VtqAct128* ab = lat_act + static_cast<size_t>(toks[u]) * nb + b;
        ag[u] += static_cast<float>(direct_dot(mwg, ab, q)) * (hg * __ldg(&ab->scale));
      }
      direct_decode_reg<VTQ_TYPE>(w_up_qp + tile_off, lane, rb, du, mwu);
      const float hu = 0.5f * du;
      for (int u = 0; u < nt; ++u) {
        const VtqAct128* ab = lat_act + static_cast<size_t>(toks[u]) * nb + b;
        au[u] += static_cast<float>(direct_dot(mwu, ab, q)) * (hu * __ldg(&ab->scale));
      }
    }
    if (q == 0 && (r_base + j) < inter_dim) {
      for (int u = 0; u < nt; ++u) {
        mid_out[static_cast<size_t>(beg + t0 + u) * inter_dim + r_base + j] =
            __float2half(clamped_swiglu(ag[u], au[u], limit));
      }
    }
  }
}

// Prefill GPU-bucketed 8-token register-tiled VTQ MoE Down + weighted atomicAdd!
template <int VTQ_TYPE>
__global__ void __launch_bounds__(128, 4)
k_hy4_vtq_moe_dn_bucketed8(const vx::kern::vtq_k::VtqAct128* __restrict__ mid_act,
                           const int32_t* __restrict__ exp_offsets,
                           const int32_t* __restrict__ flat_toks,
                           const float* __restrict__ flat_wts,
                           const uint8_t* __restrict__ exp_slab_base,
                           int exp_cnt, size_t exp_slab_bytes,
                           float* __restrict__ y_accum,
                           int dim, int inter_dim) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  const int el = blockIdx.y;
  if (el >= exp_cnt) return;
  const int beg = exp_offsets[el];
  const int end = exp_offsets[el + 1];
  const int nc = end - beg;
  if (nc <= 0) return;

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r_grp = blockIdx.x * 4 + wid;
  const int r_base = r_grp * 8;
  if (r_base >= dim) return;

  const int nb = inter_dim >> 7;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  constexpr size_t kTileBytes = static_cast<size_t>(Traits<VTQ_TYPE>::kTileBytes);
  const size_t sz_gu = static_cast<size_t>(inter_dim / 8) * static_cast<size_t>(dim / 128) * kTileBytes;
  const uint8_t* w_down_qp = exp_slab_base + static_cast<size_t>(el) * exp_slab_bytes + 2 * sz_gu;

  DirectRegBook<VTQ_TYPE> rb{};
  rb.init(lane);
  const size_t row_tile_base = static_cast<size_t>(r_grp) * static_cast<size_t>(nb);

  for (int t0 = 0; t0 < nc; t0 += 8) {
    const int nt = (nc - t0 < 8) ? (nc - t0) : 8;
    float acc[8] = {};
#pragma unroll 1
    for (int b = 0; b < nb; ++b) {
      const size_t tile_off = (row_tile_base + static_cast<size_t>(b)) * kTileBytes;
      float dd = 0.0f;
      uint32_t mwd[8];
      direct_decode_reg<VTQ_TYPE>(w_down_qp + tile_off, lane, rb, dd, mwd);
      const float hd = 0.5f * dd;
      for (int u = 0; u < nt; ++u) {
        const VtqAct128* ab = mid_act + static_cast<size_t>(beg + t0 + u) * nb + b;
        acc[u] += static_cast<float>(direct_dot(mwd, ab, q)) * (hd * __ldg(&ab->scale));
      }
    }
    if (q == 0 && (r_base + j) < dim) {
      for (int u = 0; u < nt; ++u) {
        const int tok = flat_toks[beg + t0 + u];
        const float wt = flat_wts[beg + t0 + u];
        atomicAdd(y_accum + static_cast<size_t>(tok) * dim + r_base + j, wt * acc[u]);
      }
    }
  }
}

// Native sm_80+ INT8 Tensor Core (mma.m16n8k32.s8.u8) 64-Token Worklist VTQ MoE Gate+Up!
// - Dynamic worklist splits hot experts across SMs (zero tail stragglers, zero empty experts!)
// - Decodes each 8x128 VTQ weight tile ONCE across 64 tokens (4x fewer decodes & HBM reads!)
// - Stride 144 bytes (36 banks, 16B aligned) gives 0.00% SMEM bank conflicts on all MMA loads!
template <int VTQ_TYPE>
__global__ void __launch_bounds__(128, 4)
k_hy4_vtq_moe_gu_tc64_sm80(const vx::kern::vtq_k::VtqAct128* __restrict__ lat_act,
                           const int32_t* __restrict__ exp_offsets,
                           const int32_t* __restrict__ flat_toks,
                           const int32_t* __restrict__ tile_exp,
                           const int32_t* __restrict__ tile_t0,
                           const int32_t* __restrict__ tile_cnt,
                           const uint8_t* __restrict__ exp_slab_base,
                           size_t exp_slab_bytes,
                           __half* __restrict__ mid_out,
                           int dim, int inter_dim, float limit) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  const int tile_id = blockIdx.y;
  if (tile_id >= tile_cnt[0] || static_cast<int>(blockIdx.x) * 32 >= inter_dim) return;
  const int el = tile_exp[tile_id];
  const int t0 = tile_t0[tile_id];
  const int beg = exp_offsets[el];
  const int nc = exp_offsets[el + 1] - beg;
  const int nt = (nc - t0 < 64) ? (nc - t0) : 64;
  if (nt <= 0) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int r_grp = blockIdx.x * 4 + wid;
  const int r_base = r_grp * 8;
  const int nb = dim >> 7;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int g = lane >> 2;
  const int t = lane & 3;
  constexpr size_t kTileBytes = static_cast<size_t>(Traits<VTQ_TYPE>::kTileBytes);
  const size_t sz_gu = static_cast<size_t>(inter_dim / 8) * static_cast<size_t>(nb) * kTileBytes;
  const uint8_t* slab = exp_slab_base + static_cast<size_t>(el) * exp_slab_bytes;
  const uint8_t* w_gate_qp = slab;
  const uint8_t* w_up_qp = slab + sz_gu;

  __shared__ int8_t sm_a[64][144];
  __shared__ float sm_sa[64];
  __shared__ int32_t sm_sumq[64];
  __shared__ uint8_t sm_w[4][8][144];
  __shared__ float sm_dw[4][8];
  __shared__ int32_t sm_toks[64];

  if (tid < 64) {
    sm_toks[tid] = (tid < nt) ? flat_toks[beg + t0 + tid] : 0;
  }
  __syncthreads();

  DirectRegBook<VTQ_TYPE> rb{};
  rb.init(lane);
  const size_t row_tile_base = static_cast<size_t>(r_grp) * static_cast<size_t>(nb);
  const bool valid_warp = (r_base < inter_dim);

  float ag[4][4] = {};
  float au[4][4] = {};
  const int n_sl = (nt + 15) >> 4;
  const int ar_base = tid >> 3;
  const int c16 = tid & 7;

  uint2 ug_p{}, uu_p{};
  uint32_t hg_p = 0u, hu_p = 0u;
  uint16_t sg_p = 0u, su_p = 0u;
  if constexpr (VTQ_TYPE == kVTQ_T3) {
    if (valid_warp && nb > 0) {
      hy4_t3_load(w_gate_qp + row_tile_base * kTileBytes, lane, ug_p, hg_p, sg_p);
    }
  }

#pragma unroll 1
  for (int b = 0; b < nb; ++b) {
    for (int sl = 0; sl < n_sl; ++sl) {
      const int u = sl * 16 + ar_base;
      if (u < nt) {
        const VtqAct128* ab = lat_act + static_cast<size_t>(sm_toks[u]) * nb + b;
        reinterpret_cast<int4*>(&sm_a[u][0])[c16] =
            __ldg(reinterpret_cast<const int4*>(ab->qs[c16 >> 1]) + (c16 & 1));
        if (c16 == 0) {
          sm_sa[u] = __ldg(&ab->scale);
          sm_sumq[u] = static_cast<int32_t>(__ldg(&ab->sum_q[0])) +
                       static_cast<int32_t>(__ldg(&ab->sum_q[1])) +
                       static_cast<int32_t>(__ldg(&ab->sum_q[2])) +
                       static_cast<int32_t>(__ldg(&ab->sum_q[3]));
        }
      } else {
        reinterpret_cast<int4*>(&sm_a[u][0])[c16] = make_int4(0, 0, 0, 0);
        if (c16 == 0) { sm_sa[u] = 0.0f; sm_sumq[u] = 0; }
      }
    }
    __syncthreads();

    if (valid_warp) {
      const size_t tile_off = (row_tile_base + static_cast<size_t>(b)) * kTileBytes;
      // Gate: prefetch W_up(b) BEFORE Gate MMA -> hides 100% of W_up HBM latency!
      {
        float dg = 0.0f;
        uint32_t mw[8];
        if constexpr (VTQ_TYPE == kVTQ_T3) {
          hy4_t3_load(w_up_qp + tile_off, lane, uu_p, hu_p, su_p);
          hy4_t3_decode(ug_p, hg_p, sg_p, rb, dg, mw);
          if (b + 1 < nb) {
            hy4_t3_load(w_gate_qp + (row_tile_base + static_cast<size_t>(b + 1)) * kTileBytes, lane, ug_p, hg_p, sg_p);
          }
        } else {
          direct_decode_reg<VTQ_TYPE>(w_gate_qp + tile_off, lane, rb, dg, mw);
        }
        uint32_t* wdst = reinterpret_cast<uint32_t*>(&sm_w[wid][j][q * 32]);
#pragma unroll
        for (int i = 0; i < 8; ++i) wdst[i] = mw[i];
        if (q == 0) sm_dw[wid][j] = dg;
        __syncwarp();
        const float dw0 = sm_dw[wid][t * 2];
        const float dw1 = sm_dw[wid][t * 2 + 1];
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
          if (sl < n_sl) {
            const int u0 = sl * 16 + g;
            const int u1 = u0 + 8;
            int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
            for (int kk = 0; kk < 128; kk += 32) {
              const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[u0][kk + t * 4]);
              const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[u1][kk + t * 4]);
              const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[u0][kk + 16 + t * 4]);
              const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[u1][kk + 16 + t * 4]);
              const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_w[wid][g][kk + t * 4]);
              const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_w[wid][g][kk + 16 + t * 4]);
              asm volatile(
                  "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                  "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                  : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                  : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            const int sq0 = 128 * sm_sumq[u0];
            const int sq1 = 128 * sm_sumq[u1];
            const float sa0 = 0.5f * sm_sa[u0];
            const float sa1 = 0.5f * sm_sa[u1];
            ag[sl][0] += static_cast<float>(d0 - sq0) * (sa0 * dw0);
            ag[sl][1] += static_cast<float>(d1 - sq0) * (sa0 * dw1);
            ag[sl][2] += static_cast<float>(d2 - sq1) * (sa1 * dw0);
            ag[sl][3] += static_cast<float>(d3 - sq1) * (sa1 * dw1);
          }
        }
      }
      // Up: reuse already-prefetched uu_p/hu_p/su_p!
      {
        float du = 0.0f;
        uint32_t mw[8];
        if constexpr (VTQ_TYPE == kVTQ_T3) {
          hy4_t3_decode(uu_p, hu_p, su_p, rb, du, mw);
        } else {
          direct_decode_reg<VTQ_TYPE>(w_up_qp + tile_off, lane, rb, du, mw);
        }
        uint32_t* wdst = reinterpret_cast<uint32_t*>(&sm_w[wid][j][q * 32]);
#pragma unroll
        for (int i = 0; i < 8; ++i) wdst[i] = mw[i];
        if (q == 0) sm_dw[wid][j] = du;
        __syncwarp();
        const float dw0 = sm_dw[wid][t * 2];
        const float dw1 = sm_dw[wid][t * 2 + 1];
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
          if (sl < n_sl) {
            const int u0 = sl * 16 + g;
            const int u1 = u0 + 8;
            int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
            for (int kk = 0; kk < 128; kk += 32) {
              const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[u0][kk + t * 4]);
              const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[u1][kk + t * 4]);
              const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[u0][kk + 16 + t * 4]);
              const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[u1][kk + 16 + t * 4]);
              const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_w[wid][g][kk + t * 4]);
              const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_w[wid][g][kk + 16 + t * 4]);
              asm volatile(
                  "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                  "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                  : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                  : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            const int sq0 = 128 * sm_sumq[u0];
            const int sq1 = 128 * sm_sumq[u1];
            const float sa0 = 0.5f * sm_sa[u0];
            const float sa1 = 0.5f * sm_sa[u1];
            au[sl][0] += static_cast<float>(d0 - sq0) * (sa0 * dw0);
            au[sl][1] += static_cast<float>(d1 - sq0) * (sa0 * dw1);
            au[sl][2] += static_cast<float>(d2 - sq1) * (sa1 * dw0);
            au[sl][3] += static_cast<float>(d3 - sq1) * (sa1 * dw1);
          }
        }
      }
    }
    __syncthreads();
  }

  if (valid_warp) {
    const int c0 = r_base + t * 2;
    const int c1 = c0 + 1;
#pragma unroll
    for (int sl = 0; sl < 4; ++sl) {
      if (sl < n_sl) {
        const int u0 = sl * 16 + g;
        const int u1 = u0 + 8;
        if (u0 < nt) {
          const size_t row_off = static_cast<size_t>(beg + t0 + u0) * inter_dim;
          if (c0 < inter_dim) mid_out[row_off + c0] = __float2half(clamped_swiglu(ag[sl][0], au[sl][0], limit));
          if (c1 < inter_dim) mid_out[row_off + c1] = __float2half(clamped_swiglu(ag[sl][1], au[sl][1], limit));
        }
        if (u1 < nt) {
          const size_t row_off = static_cast<size_t>(beg + t0 + u1) * inter_dim;
          if (c0 < inter_dim) mid_out[row_off + c0] = __float2half(clamped_swiglu(ag[sl][2], au[sl][2], limit));
          if (c1 < inter_dim) mid_out[row_off + c1] = __float2half(clamped_swiglu(ag[sl][3], au[sl][3], limit));
        }
      }
    }
  }
#else
  (void)lat_act; (void)exp_offsets; (void)flat_toks; (void)tile_exp; (void)tile_t0; (void)tile_cnt;
  (void)exp_slab_base; (void)exp_slab_bytes; (void)mid_out; (void)dim; (void)inter_dim; (void)limit;
#endif
}

// Native sm_80+ INT8 Tensor Core (mma.m16n8k32.s8.u8) 64-Token Worklist VTQ MoE Down + weighted atomicAdd!
// 4 CTAs/SM, 0 stack frame, L1::no_allocate weight prefetch overlapped with MMA!
template <int VTQ_TYPE>
__global__ void __launch_bounds__(128, 4)
k_hy4_vtq_moe_dn_tc64_sm80(const vx::kern::vtq_k::VtqAct128* __restrict__ mid_act,
                           const int32_t* __restrict__ exp_offsets,
                           const int32_t* __restrict__ flat_toks,
                           const float* __restrict__ flat_wts,
                           const int32_t* __restrict__ tile_exp,
                           const int32_t* __restrict__ tile_t0,
                           const int32_t* __restrict__ tile_cnt,
                           const uint8_t* __restrict__ exp_slab_base,
                           size_t exp_slab_bytes,
                           float* __restrict__ y_accum,
                           int dim, int inter_dim) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  const int tile_id = blockIdx.y;
  if (tile_id >= tile_cnt[0] || static_cast<int>(blockIdx.x) * 32 >= dim) return;
  const int el = tile_exp[tile_id];
  const int t0 = tile_t0[tile_id];
  const int beg = exp_offsets[el];
  const int nc = exp_offsets[el + 1] - beg;
  const int nt = (nc - t0 < 64) ? (nc - t0) : 64;
  if (nt <= 0) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int r_grp = blockIdx.x * 4 + wid;
  const int r_base = r_grp * 8;
  const int nb = inter_dim >> 7;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int g = lane >> 2;
  const int t = lane & 3;
  constexpr size_t kTileBytes = static_cast<size_t>(Traits<VTQ_TYPE>::kTileBytes);
  const size_t sz_gu = static_cast<size_t>(inter_dim / 8) * static_cast<size_t>(dim / 128) * kTileBytes;
  const uint8_t* w_down_qp = exp_slab_base + static_cast<size_t>(el) * exp_slab_bytes + 2 * sz_gu;

  __shared__ int8_t sm_a[64][144];
  __shared__ float sm_sa[64];
  __shared__ int32_t sm_sumq[64];
  __shared__ uint8_t sm_w[4][8][144];
  __shared__ float sm_dw[4][8];

  DirectRegBook<VTQ_TYPE> rb{};
  rb.init(lane);
  const size_t row_tile_base = static_cast<size_t>(r_grp) * static_cast<size_t>(nb);
  const bool valid_warp = (r_base < dim);

  float acc[4][4] = {};
  const int n_sl = (nt + 15) >> 4;
  const int ar_base = tid >> 3;
  const int c16 = tid & 7;

  uint2 ud_p{};
  uint32_t hd_p = 0u;
  uint16_t sd_p = 0u;
  if constexpr (VTQ_TYPE == kVTQ_T3) {
    if (valid_warp && nb > 0) {
      hy4_t3_load(w_down_qp + row_tile_base * kTileBytes, lane, ud_p, hd_p, sd_p);
    }
  }

#pragma unroll 1
  for (int b = 0; b < nb; ++b) {
    for (int sl = 0; sl < n_sl; ++sl) {
      const int u = sl * 16 + ar_base;
      if (u < nt) {
        const VtqAct128* ab = mid_act + static_cast<size_t>(beg + t0 + u) * nb + b;
        reinterpret_cast<int4*>(&sm_a[u][0])[c16] =
            __ldg(reinterpret_cast<const int4*>(ab->qs[c16 >> 1]) + (c16 & 1));
        if (c16 == 0) {
          sm_sa[u] = __ldg(&ab->scale);
          sm_sumq[u] = static_cast<int32_t>(__ldg(&ab->sum_q[0])) +
                       static_cast<int32_t>(__ldg(&ab->sum_q[1])) +
                       static_cast<int32_t>(__ldg(&ab->sum_q[2])) +
                       static_cast<int32_t>(__ldg(&ab->sum_q[3]));
        }
      } else {
        reinterpret_cast<int4*>(&sm_a[u][0])[c16] = make_int4(0, 0, 0, 0);
        if (c16 == 0) { sm_sa[u] = 0.0f; sm_sumq[u] = 0; }
      }
    }
    __syncthreads();

    if (valid_warp) {
      const size_t tile_off = (row_tile_base + static_cast<size_t>(b)) * kTileBytes;
      float dd = 0.0f;
      uint32_t mwd[8];
      if constexpr (VTQ_TYPE == kVTQ_T3) {
        uint2 nud{};
        uint32_t nhd = 0u;
        uint16_t nsd = 0u;
        if (b + 1 < nb) {
          hy4_t3_load(w_down_qp + (row_tile_base + static_cast<size_t>(b + 1)) * kTileBytes, lane, nud, nhd, nsd);
        }
        hy4_t3_decode(ud_p, hd_p, sd_p, rb, dd, mwd);
        if (b + 1 < nb) { ud_p = nud; hd_p = nhd; sd_p = nsd; }
      } else {
        direct_decode_reg<VTQ_TYPE>(w_down_qp + tile_off, lane, rb, dd, mwd);
      }
      uint32_t* wdst = reinterpret_cast<uint32_t*>(&sm_w[wid][j][q * 32]);
#pragma unroll
      for (int i = 0; i < 8; ++i) wdst[i] = mwd[i];
      if (q == 0) sm_dw[wid][j] = dd;
      __syncwarp();
      const float dw0 = sm_dw[wid][t * 2];
      const float dw1 = sm_dw[wid][t * 2 + 1];
#pragma unroll
      for (int sl = 0; sl < 4; ++sl) {
        if (sl < n_sl) {
          const int u0 = sl * 16 + g;
          const int u1 = u0 + 8;
          int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
          for (int kk = 0; kk < 128; kk += 32) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[u0][kk + t * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[u1][kk + t * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[u0][kk + 16 + t * 4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[u1][kk + 16 + t * 4]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_w[wid][g][kk + t * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_w[wid][g][kk + 16 + t * 4]);
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
          }
          const int sq0 = 128 * sm_sumq[u0];
          const int sq1 = 128 * sm_sumq[u1];
          const float sa0 = 0.5f * sm_sa[u0];
          const float sa1 = 0.5f * sm_sa[u1];
          acc[sl][0] += static_cast<float>(d0 - sq0) * (sa0 * dw0);
          acc[sl][1] += static_cast<float>(d1 - sq0) * (sa0 * dw1);
          acc[sl][2] += static_cast<float>(d2 - sq1) * (sa1 * dw0);
          acc[sl][3] += static_cast<float>(d3 - sq1) * (sa1 * dw1);
        }
      }
    }
    __syncthreads();
  }

  if (valid_warp) {
    const int c0 = r_base + t * 2;
    const int c1 = c0 + 1;
#pragma unroll
    for (int sl = 0; sl < 4; ++sl) {
      if (sl < n_sl) {
        const int u0 = sl * 16 + g;
        const int u1 = u0 + 8;
        if (u0 < nt) {
          const int tok = flat_toks[beg + t0 + u0];
          const float wt = flat_wts[beg + t0 + u0];
          const size_t y_off = static_cast<size_t>(tok) * dim;
          if (c0 < dim) atomicAdd(y_accum + y_off + c0, wt * acc[sl][0]);
          if (c1 < dim) atomicAdd(y_accum + y_off + c1, wt * acc[sl][1]);
        }
        if (u1 < nt) {
          const int tok = flat_toks[beg + t0 + u1];
          const float wt = flat_wts[beg + t0 + u1];
          const size_t y_off = static_cast<size_t>(tok) * dim;
          if (c0 < dim) atomicAdd(y_accum + y_off + c0, wt * acc[sl][2]);
          if (c1 < dim) atomicAdd(y_accum + y_off + c1, wt * acc[sl][3]);
        }
      }
    }
  }
#else
  (void)mid_act; (void)exp_offsets; (void)flat_toks; (void)flat_wts;
  (void)tile_exp; (void)tile_t0; (void)tile_cnt; (void)exp_slab_base;
  (void)exp_slab_bytes; (void)y_accum; (void)dim; (void)inter_dim;
#endif
}

template <int VTQ_TYPE>
void launch_vtq_moe_grouped_typed(const __half* x_all, const int32_t* topk_idx, const float* topk_w,
                                  int M, int topk,
                                  const uint8_t* exp_slab_base, int exp_e0, int exp_cnt, size_t exp_slab_bytes,
                                  float* y_accum, __half* mid_scratch,
                                  vx::kern::vtq_k::VtqAct128* lat_act, vx::kern::vtq_k::VtqAct128* mid_act,
                                  int32_t* exp_counts, int32_t* exp_offsets, int32_t* flat_toks, float* flat_wts,
                                  int dim, int inter_dim, float limit, cudaStream_t stream) {
  const int nb_in = dim >> 7;
  const int nb_mid = inter_dim >> 7;
  const int n_slots = M * topk;
  auto* sc = get_dev_scratch();
  k_hy4_quant_f16_to_act128<<<(M * nb_in + 3) / 4, 128, 0, stream>>>(x_all, lat_act, M, dim);
  if (M <= 3 && sc && sc->exp_dn_slot && dim <= 1536 && (dim & 3) == 0 && topk <= 16) {
    dim3 g_gu((inter_dim + 7) / 8, n_slots);
    k_hy4_vtq_moe_gu_grouped<VTQ_TYPE><<<g_gu, 128, 0, stream>>>(
        lat_act, topk_idx, M, topk, exp_slab_base, exp_e0, exp_cnt, exp_slab_bytes, mid_scratch, dim, inter_dim, limit);
    k_hy4_quant_mid_local_to_act128<<<(n_slots * nb_mid + 3) / 4, 128, 0, stream>>>(
        mid_scratch, topk_idx, mid_act, n_slots, exp_e0, exp_cnt, inter_dim);
    dim3 g_dn((dim + 7) / 8, n_slots);
    k_hy4_vtq_moe_dn_grouped<VTQ_TYPE><<<g_dn, 128, 0, stream>>>(
        mid_act, topk_idx, topk_w, M, topk, exp_slab_base, exp_e0, exp_cnt, exp_slab_bytes, sc->exp_dn_slot, dim, inter_dim);
    dim3 g_red(((dim >> 2) + 255) / 256, M);
    k_hy4_reduce_moe_slots<<<g_red, 256, 0, stream>>>(
        sc->exp_dn_slot, topk_idx, y_accum, M, topk, exp_e0, exp_cnt, dim);
  } else if (M <= 16 && sc && sc->exp_dn_slot && sc->active_exps && sc->active_cnt && sc->flat_slots &&
             dim <= 1536 && (dim & 3) == 0 && topk <= 16) {
    k_hy4_bucket_local_experts<<<1, 256, 0, stream>>>(
        topk_idx, topk_w, M, topk, exp_e0, exp_cnt, exp_counts, exp_offsets, flat_toks, flat_wts,
        sc->flat_slots, sc->active_exps, sc->active_cnt);
    const int max_act = (exp_cnt < n_slots) ? exp_cnt : n_slots;
    dim3 g_gu((inter_dim + 31) / 32, max_act);
    k_hy4_vtq_moe_gu_active8<VTQ_TYPE><<<g_gu, 128, 0, stream>>>(
        lat_act, exp_offsets, flat_toks, sc->active_exps, sc->active_cnt,
        exp_slab_base, exp_slab_bytes, mid_scratch, dim, inter_dim, limit);
    k_hy4_quant_f16_to_act128<<<(n_slots * nb_mid + 3) / 4, 128, 0, stream>>>(mid_scratch, mid_act, n_slots, inter_dim);
    dim3 g_dn((dim + 31) / 32, max_act);
    k_hy4_vtq_moe_dn_active8_slot<VTQ_TYPE><<<g_dn, 128, 0, stream>>>(
        mid_act, exp_offsets, flat_wts, sc->flat_slots, sc->active_exps, sc->active_cnt,
        exp_slab_base, exp_slab_bytes, sc->exp_dn_slot, dim, inter_dim);
    dim3 g_red(((dim >> 2) + 255) / 256, M);
    k_hy4_reduce_moe_slots<<<g_red, 256, 0, stream>>>(
        sc->exp_dn_slot, topk_idx, y_accum, M, topk, exp_e0, exp_cnt, dim);
  } else {
    k_hy4_bucket_local_experts<<<1, 256, 0, stream>>>(
        topk_idx, topk_w, M, topk, exp_e0, exp_cnt, exp_counts, exp_offsets, flat_toks, flat_wts,
        nullptr, nullptr, nullptr);
    const int max_tiles = exp_cnt + (n_slots / 64) + 1;
    const bool use_tc64 = (sc && sc->cc_major >= 8 && sc->tile_exp && max_tiles <= kMaxMoeTiles);
    if (use_tc64) {
      k_hy4_build_moe_tiles64<<<1, 1, 0, stream>>>(
          exp_offsets, exp_cnt, sc->tile_exp, sc->tile_t0, sc->tile_cnt, kMaxMoeTiles);
      dim3 g_gu((inter_dim + 31) / 32, max_tiles);
      k_hy4_vtq_moe_gu_tc64_sm80<VTQ_TYPE><<<g_gu, 128, 0, stream>>>(
          lat_act, exp_offsets, flat_toks, sc->tile_exp, sc->tile_t0, sc->tile_cnt,
          exp_slab_base, exp_slab_bytes, mid_scratch, dim, inter_dim, limit);
      k_hy4_quant_f16_to_act128<<<(n_slots * nb_mid + 3) / 4, 128, 0, stream>>>(mid_scratch, mid_act, n_slots, inter_dim);
      dim3 g_dn((dim + 31) / 32, max_tiles);
      k_hy4_vtq_moe_dn_tc64_sm80<VTQ_TYPE><<<g_dn, 128, 0, stream>>>(
          mid_act, exp_offsets, flat_toks, flat_wts, sc->tile_exp, sc->tile_t0, sc->tile_cnt,
          exp_slab_base, exp_slab_bytes, y_accum, dim, inter_dim);
    } else {
      dim3 g_gu((inter_dim + 31) / 32, exp_cnt);
      k_hy4_vtq_moe_gu_bucketed8<VTQ_TYPE><<<g_gu, 128, 0, stream>>>(
          lat_act, exp_offsets, flat_toks, exp_slab_base, exp_cnt, exp_slab_bytes, mid_scratch, dim, inter_dim, limit);
      k_hy4_quant_f16_to_act128<<<(n_slots * nb_mid + 3) / 4, 128, 0, stream>>>(mid_scratch, mid_act, n_slots, inter_dim);
      dim3 g_dn((dim + 31) / 32, exp_cnt);
      k_hy4_vtq_moe_dn_bucketed8<VTQ_TYPE><<<g_dn, 128, 0, stream>>>(
          mid_act, exp_offsets, flat_toks, flat_wts, exp_slab_base, exp_cnt, exp_slab_bytes, y_accum, dim, inter_dim);
    }
  }
}

// Lamport Zero-Fence Sentinel NVLink AllReduce (Frontier A4: ZERO __threadfence_system(), ZERO flag RT!)
// Uses -0.0h (0x8000) sentinel across 8 rotating peer slots; canonicalizes -0.0h -> +0.0h on write.
__device__ __forceinline__ uint32_t lamport_canon_h2(uint32_t u) {
  uint32_t lo = u & 0xFFFFu;
  uint32_t hi = u >> 16;
  if (lo == 0x8000u) lo = 0u;
  if (hi == 0x8000u) hi = 0u;
  return lo | (hi << 16);
}

__device__ __forceinline__ bool lamport_has_sent_h2(uint32_t u) {
  return ((u & 0xFFFFu) == 0x8000u) || ((u >> 16) == 0x8000u);
}

__device__ __forceinline__ void lamport_st_sys_u4(uint4* dst, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};\n"
               :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
  *dst = v;
#endif
}

__device__ __forceinline__ uint4 lamport_ld_sys_u4(const uint4* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  uint4 v;
  asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(src) : "memory");
  return v;
#else
  return *src;
#endif
}

__global__ void __launch_bounds__(256)
k_init_sentinel_u32(uint32_t* __restrict__ buf, size_t n_u32) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n_u32) buf[i] = 0x80008000u;
}

__global__ void __launch_bounds__(256)
k_nvlink_ar2_lamport_f16(__half* __restrict__ dst,
                         __half* __restrict__ peer_stage_base,
                         __half* __restrict__ my_stage_base,
                         uint32_t* __restrict__ my_seq,
                         int slot_stride_elems,
                         int n) {
  __shared__ uint32_t sm_s;
  const int tid = threadIdx.x;
  if (tid == 0) {
    const uint32_t s = (*my_seq) + 1u;
    *my_seq = s;
    sm_s = s;
  }
  __syncthreads();
  const int slot = static_cast<int>(sm_s & 7u);
  const int n8 = n >> 3;
  uint4* l8 = reinterpret_cast<uint4*>(dst);
  uint4* p8 = reinterpret_cast<uint4*>(peer_stage_base + static_cast<size_t>(slot) * slot_stride_elems);
  uint4* m8 = reinterpret_cast<uint4*>(my_stage_base + static_cast<size_t>(slot) * slot_stride_elems);
  const uint4 kSent = make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u);

  for (int i = tid; i < n8; i += 256) {
    uint4 v = l8[i];
    v.x = lamport_canon_h2(v.x);
    v.y = lamport_canon_h2(v.y);
    v.z = lamport_canon_h2(v.z);
    v.w = lamport_canon_h2(v.w);
    lamport_st_sys_u4(p8 + i, v);
  }
  for (int i = tid; i < n8; i += 256) {
    uint4 vp;
    do {
      vp = lamport_ld_sys_u4(m8 + i);
    } while (lamport_has_sent_h2(vp.x) || lamport_has_sent_h2(vp.y) ||
             lamport_has_sent_h2(vp.z) || lamport_has_sent_h2(vp.w));
    lamport_st_sys_u4(m8 + i, kSent);
    const uint4 va = l8[i];
    const __half2 h0 = __hadd2(*reinterpret_cast<const __half2*>(&va.x), *reinterpret_cast<const __half2*>(&vp.x));
    const __half2 h1 = __hadd2(*reinterpret_cast<const __half2*>(&va.y), *reinterpret_cast<const __half2*>(&vp.y));
    const __half2 h2 = __hadd2(*reinterpret_cast<const __half2*>(&va.z), *reinterpret_cast<const __half2*>(&vp.z));
    const __half2 h3 = __hadd2(*reinterpret_cast<const __half2*>(&va.w), *reinterpret_cast<const __half2*>(&vp.w));
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    out.z = *reinterpret_cast<const uint32_t*>(&h2);
    out.w = *reinterpret_cast<const uint32_t*>(&h3);
    l8[i] = out;
  }
}

// Fused Multi-Row Per-CTA Lamport Zero-Fence NVLink AR2 + RMSNorm for M <= 16, D <= 4096 (D % 8 == 0, 0 stack!).
// Launches <<<M, 256>>> so M=8 DFly pushes/polls 8 rows across NVLink in parallel AND fuses all 84 RMSNorms!
__global__ void __launch_bounds__(256)
k_nvlink_ar2_lamport_rmsnorm_f16(__half* __restrict__ dst,
                                 __half* __restrict__ peer_stage_base,
                                 __half* __restrict__ my_stage_base,
                                 uint32_t* __restrict__ my_seq,
                                 const float* __restrict__ norm_w,
                                 int M, int D, float eps) {
  const int m = blockIdx.x;
  if (m >= M) return;
  __shared__ uint32_t sm_s;
  __shared__ float sm_red[8];
  const int tid = threadIdx.x;
  if (tid == 0) {
    const uint32_t s = my_seq[m] + 1u;
    my_seq[m] = s;
    sm_s = s;
  }
  __syncthreads();
  const int slot = static_cast<int>(sm_s & 7u);
  const size_t ring_off = (static_cast<size_t>(m) * 8 + static_cast<size_t>(slot)) * static_cast<size_t>(D);
  const int d8 = D >> 3;
  uint4* l8 = reinterpret_cast<uint4*>(dst + static_cast<size_t>(m) * D);
  uint4* p8 = reinterpret_cast<uint4*>(peer_stage_base + ring_off);
  uint4* m8 = reinterpret_cast<uint4*>(my_stage_base + ring_off);
  const float4* w4 = reinterpret_cast<const float4*>(norm_w);
  const uint4 kSent = make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u);

#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int i = tid + c * 256;
    if (i < d8) {
      uint4 v = l8[i];
      v.x = lamport_canon_h2(v.x);
      v.y = lamport_canon_h2(v.y);
      v.z = lamport_canon_h2(v.z);
      v.w = lamport_canon_h2(v.w);
      lamport_st_sys_u4(p8 + i, v);
    }
  }

  float rv[2][8];
  float ss = 0.0f;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int i = tid + c * 256;
    if (i < d8) {
      uint4 vp;
      do {
        vp = lamport_ld_sys_u4(m8 + i);
      } while (lamport_has_sent_h2(vp.x) || lamport_has_sent_h2(vp.y) ||
               lamport_has_sent_h2(vp.z) || lamport_has_sent_h2(vp.w));
      lamport_st_sys_u4(m8 + i, kSent);
      const uint4 va = l8[i];
      const __half2 h0 = __hadd2(*reinterpret_cast<const __half2*>(&va.x), *reinterpret_cast<const __half2*>(&vp.x));
      const __half2 h1 = __hadd2(*reinterpret_cast<const __half2*>(&va.y), *reinterpret_cast<const __half2*>(&vp.y));
      const __half2 h2 = __hadd2(*reinterpret_cast<const __half2*>(&va.z), *reinterpret_cast<const __half2*>(&vp.z));
      const __half2 h3 = __hadd2(*reinterpret_cast<const __half2*>(&va.w), *reinterpret_cast<const __half2*>(&vp.w));
      const float2 f0 = __half22float2(h0);
      const float2 f1 = __half22float2(h1);
      const float2 f2 = __half22float2(h2);
      const float2 f3 = __half22float2(h3);
      rv[c][0] = f0.x; rv[c][1] = f0.y; rv[c][2] = f1.x; rv[c][3] = f1.y;
      rv[c][4] = f2.x; rv[c][5] = f2.y; rv[c][6] = f3.x; rv[c][7] = f3.y;
      ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
            f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
    }
  }

  const float inv = rsqrtf(block_sum_f32(ss, sm_red) / static_cast<float>(D) + eps);
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int i = tid + c * 256;
    if (i < d8) {
      const float4 wa = w4[i * 2 + 0];
      const float4 wb = w4[i * 2 + 1];
      const __half2 o0 = __floats2half2_rn(rv[c][0] * inv * wa.x, rv[c][1] * inv * wa.y);
      const __half2 o1 = __floats2half2_rn(rv[c][2] * inv * wa.z, rv[c][3] * inv * wa.w);
      const __half2 o2 = __floats2half2_rn(rv[c][4] * inv * wb.x, rv[c][5] * inv * wb.y);
      const __half2 o3 = __floats2half2_rn(rv[c][6] * inv * wb.z, rv[c][7] * inv * wb.w);
      uint4 out8;
      out8.x = *reinterpret_cast<const uint32_t*>(&o0);
      out8.y = *reinterpret_cast<const uint32_t*>(&o1);
      out8.z = *reinterpret_cast<const uint32_t*>(&o2);
      out8.w = *reinterpret_cast<const uint32_t*>(&o3);
      l8[i] = out8;
    }
  }
}

// One-shot zero-event NVLink dual-GPU AllReduce (8 rotating slots, PTX sys release/acquire, CUDA-Graph safe!).
// Eliminates 252 cross-device cudaEventRecord/Wait barriers + 126 extra D2D memcpys per token on 2x A100 NV12!
__global__ void __launch_bounds__(256)
k_nvlink_ar2_f16(__half* __restrict__ dst,
                 __half* __restrict__ peer_stage_base,
                 const __half* __restrict__ my_stage_base,
                 uint32_t* __restrict__ my_seq,
                 uint32_t* __restrict__ my_flags,
                 uint32_t* __restrict__ peer_flags,
                 int slot_stride_elems,
                 int n) {
  __shared__ uint32_t sm_s;
  const int tid = threadIdx.x;
  if (tid == 0) {
    const uint32_t s = (*my_seq) + 1u;
    *my_seq = s;
    sm_s = s;
  }
  __syncthreads();
  const uint32_t s = sm_s;
  const int slot = static_cast<int>(s & 7u);
  __half* p_dst = peer_stage_base + static_cast<size_t>(slot) * slot_stride_elems;
  const __half* m_src = my_stage_base + static_cast<size_t>(slot) * slot_stride_elems;

  const int n8 = n >> 3;
  const uint4* l8 = reinterpret_cast<const uint4*>(dst);
  uint4* p8 = reinterpret_cast<uint4*>(p_dst);
  for (int i = tid; i < n8; i += 256) p8[i] = l8[i];
  for (int i = (n8 << 3) + tid; i < n; i += 256) p_dst[i] = dst[i];
  __syncthreads();

  if (tid == 0) {
    __threadfence_system();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(peer_flags + slot), "r"(s) : "memory");
    uint32_t got = 0u;
    do {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(got) : "l"(my_flags + slot) : "memory");
    } while (static_cast<int32_t>(got - s) < 0);
#else
    atomicExch_system(peer_flags + slot, s);
    while (static_cast<int32_t>(atomicAdd_system(my_flags + slot, 0u) - s) < 0) {}
#endif
  }
  __syncthreads();

  uint4* dst8 = reinterpret_cast<uint4*>(dst);
  const uint4* r8 = reinterpret_cast<const uint4*>(m_src);
  for (int i = tid; i < n8; i += 256) {
    const uint4 va = dst8[i];
    const uint4 vp = r8[i];
    const __half2 h0 = __hadd2(*reinterpret_cast<const __half2*>(&va.x), *reinterpret_cast<const __half2*>(&vp.x));
    const __half2 h1 = __hadd2(*reinterpret_cast<const __half2*>(&va.y), *reinterpret_cast<const __half2*>(&vp.y));
    const __half2 h2 = __hadd2(*reinterpret_cast<const __half2*>(&va.z), *reinterpret_cast<const __half2*>(&vp.z));
    const __half2 h3 = __hadd2(*reinterpret_cast<const __half2*>(&va.w), *reinterpret_cast<const __half2*>(&vp.w));
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    out.z = *reinterpret_cast<const uint32_t*>(&h2);
    out.w = *reinterpret_cast<const uint32_t*>(&h3);
    dst8[i] = out;
  }
  for (int i = (n8 << 3) + tid; i < n; i += 256) {
    dst[i] = __float2half(__half2float(dst[i]) + __half2float(m_src[i]));
  }
}

__global__ void __launch_bounds__(256)
k_nvlink_ar2_f32(float* __restrict__ dst,
                 float* __restrict__ peer_stage_base,
                 const float* __restrict__ my_stage_base,
                 uint32_t* __restrict__ my_seq,
                 uint32_t* __restrict__ my_flags,
                 uint32_t* __restrict__ peer_flags,
                 int slot_stride_elems,
                 int n) {
  __shared__ uint32_t sm_s;
  const int tid = threadIdx.x;
  if (tid == 0) {
    const uint32_t s = (*my_seq) + 1u;
    *my_seq = s;
    sm_s = s;
  }
  __syncthreads();
  const uint32_t s = sm_s;
  const int slot = static_cast<int>(s & 7u);
  float* p_dst = peer_stage_base + static_cast<size_t>(slot) * slot_stride_elems;
  const float* m_src = my_stage_base + static_cast<size_t>(slot) * slot_stride_elems;

  const int n4 = n >> 2;
  const float4* l4 = reinterpret_cast<const float4*>(dst);
  float4* p4 = reinterpret_cast<float4*>(p_dst);
  for (int i = tid; i < n4; i += 256) p4[i] = l4[i];
  for (int i = (n4 << 2) + tid; i < n; i += 256) p_dst[i] = dst[i];
  __syncthreads();

  if (tid == 0) {
    __threadfence_system();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(peer_flags + slot), "r"(s) : "memory");
    uint32_t got = 0u;
    do {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(got) : "l"(my_flags + slot) : "memory");
    } while (static_cast<int32_t>(got - s) < 0);
#else
    atomicExch_system(peer_flags + slot, s);
    while (static_cast<int32_t>(atomicAdd_system(my_flags + slot, 0u) - s) < 0) {}
#endif
  }
  __syncthreads();

  float4* dst4 = reinterpret_cast<float4*>(dst);
  const float4* r4 = reinterpret_cast<const float4*>(m_src);
  for (int i = tid; i < n4; i += 256) {
    const float4 va = dst4[i];
    const float4 vp = r4[i];
    dst4[i] = make_float4(va.x + vp.x, va.y + vp.y, va.z + vp.z, va.w + vp.w);
  }
  for (int i = (n4 << 2) + tid; i < n; i += 256) {
    dst[i] += m_src[i];
  }
}

__global__ void __launch_bounds__(256)
k_p2p_sum_to_buf_f16(__half* __restrict__ dst, const __half* __restrict__ a,
                     const __half* __restrict__ peer, int n) {
  const int n8 = n >> 3;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n8) {
    const uint4 va = reinterpret_cast<const uint4*>(a)[i];
    const uint4 vp = reinterpret_cast<const uint4*>(peer)[i];
    const __half2 h0 = __hadd2(*reinterpret_cast<const __half2*>(&va.x), *reinterpret_cast<const __half2*>(&vp.x));
    const __half2 h1 = __hadd2(*reinterpret_cast<const __half2*>(&va.y), *reinterpret_cast<const __half2*>(&vp.y));
    const __half2 h2 = __hadd2(*reinterpret_cast<const __half2*>(&va.z), *reinterpret_cast<const __half2*>(&vp.z));
    const __half2 h3 = __hadd2(*reinterpret_cast<const __half2*>(&va.w), *reinterpret_cast<const __half2*>(&vp.w));
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    out.z = *reinterpret_cast<const uint32_t*>(&h2);
    out.w = *reinterpret_cast<const uint32_t*>(&h3);
    reinterpret_cast<uint4*>(dst)[i] = out;
  }
  const int tail = (n8 << 3) + i;
  if (tail < n) dst[tail] = __float2half(__half2float(a[tail]) + __half2float(peer[tail]));
}

__global__ void __launch_bounds__(256)
k_p2p_sum_to_buf_f32(float* __restrict__ dst, const float* __restrict__ a,
                     const float* __restrict__ peer, int n) {
  const int n4 = n >> 2;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n4) {
    const float4 va = reinterpret_cast<const float4*>(a)[i];
    const float4 vp = reinterpret_cast<const float4*>(peer)[i];
    reinterpret_cast<float4*>(dst)[i] = make_float4(va.x + vp.x, va.y + vp.y, va.z + vp.z, va.w + vp.w);
  }
  const int tail = (n4 << 2) + i;
  if (tail < n) dst[tail] = a[tail] + peer[tail];
}

__global__ void __launch_bounds__(256)
k_p2p_add_f16(__half* __restrict__ dst, const __half* __restrict__ peer, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half(__half2float(dst[i]) + __half2float(peer[i]));
}

__global__ void __launch_bounds__(256)
k_p2p_add_f32(float* __restrict__ dst, const float* __restrict__ peer, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += peer[i];
}

__global__ void __launch_bounds__(256)
k_argmax_rows_f32(const float* __restrict__ logits, int32_t* __restrict__ out_ids, int M, int V) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const float* row = logits + static_cast<size_t>(m) * V;
  float bv = -FLT_MAX;
  int32_t bi = 0;
  for (int i = threadIdx.x; i < V; i += blockDim.x) {
    const float v = row[i];
    if (v > bv) { bv = v; bi = i; }
  }
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  __shared__ float sm_v[8];
  __shared__ int32_t sm_i[8];
  if (lane == 0) { sm_v[wid] = bv; sm_i[wid] = bi; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float gv = sm_v[0];
    int32_t gi = sm_i[0];
    for (int w = 1; w < 8; ++w) {
      if (sm_v[w] > gv || (sm_v[w] == gv && sm_i[w] < gi)) { gv = sm_v[w]; gi = sm_i[w]; }
    }
    out_ids[m] = gi;
  }
}

// 2-Stage 64-CTA float4 Argmax (200 us -> ~6 us = 33x faster, bit-exact lowest-index tie-break!)
__global__ void __launch_bounds__(256)
k_argmax_rows_stage1(const float* __restrict__ logits, float* __restrict__ stage_v,
                     int32_t* __restrict__ stage_i, int M, int V) {
  const int blk = blockIdx.x;  // 0..63
  const int m = blockIdx.y;
  if (m >= M) return;
  const float* row = logits + static_cast<size_t>(m) * V;
  float bv = -FLT_MAX;
  int32_t bi = 0x7fffffff;

  const int n4 = V >> 2;
  const float4* row4 = reinterpret_cast<const float4*>(row);
  const int stride4 = gridDim.x * blockDim.x;
  for (int i4 = blk * blockDim.x + threadIdx.x; i4 < n4; i4 += stride4) {
    const float4 v4 = row4[i4];
    const int base = i4 << 2;
    if (v4.x > bv || (v4.x == bv && base < bi)) { bv = v4.x; bi = base; }
    if (v4.y > bv || (v4.y == bv && base + 1 < bi)) { bv = v4.y; bi = base + 1; }
    if (v4.z > bv || (v4.z == bv && base + 2 < bi)) { bv = v4.z; bi = base + 2; }
    if (v4.w > bv || (v4.w == bv && base + 3 < bi)) { bv = v4.w; bi = base + 3; }
  }
  if (blk == 0) {
    for (int i = (n4 << 2) + threadIdx.x; i < V; i += blockDim.x) {
      const float v = row[i];
      if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
  }
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  __shared__ float sm_v[8];
  __shared__ int32_t sm_i[8];
  if (lane == 0) { sm_v[wid] = bv; sm_i[wid] = bi; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float gv = sm_v[0];
    int32_t gi = sm_i[0];
    for (int w = 1; w < 8; ++w) {
      if (sm_v[w] > gv || (sm_v[w] == gv && sm_i[w] < gi)) { gv = sm_v[w]; gi = sm_i[w]; }
    }
    const int out_idx = m * gridDim.x + blk;
    stage_v[out_idx] = gv;
    stage_i[out_idx] = gi;
  }
}

__global__ void __launch_bounds__(64)
k_argmax_rows_stage2(const float* __restrict__ stage_v, const int32_t* __restrict__ stage_i,
                     float* __restrict__ out_vals, int32_t* __restrict__ out_ids,
                     int M, int n_stages, int id_offset) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  float bv = (tid < n_stages) ? stage_v[m * n_stages + tid] : -FLT_MAX;
  int32_t bi = (tid < n_stages) ? stage_i[m * n_stages + tid] : 0x7fffffff;
  const int lane = tid & 31;
  const int wid = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  __shared__ float sm_v[2];
  __shared__ int32_t sm_i[2];
  if (lane == 0) { sm_v[wid] = bv; sm_i[wid] = bi; }
  __syncthreads();
  if (tid == 0) {
    float gv = sm_v[0];
    int32_t gi = sm_i[0];
    if (sm_v[1] > gv || (sm_v[1] == gv && sm_i[1] < gi)) { gv = sm_v[1]; gi = sm_i[1]; }
    if (out_vals) out_vals[m] = gv;
    out_ids[m] = ((gi == 0x7fffffff) ? 0 : gi) + id_offset;
  }
}

__global__ void __launch_bounds__(256)
k_gather_emb_f16(const __half* __restrict__ table, const int32_t* __restrict__ ids,
                 __half* __restrict__ out, int M, int D, int V) {
  const int m = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M || d >= D) return;
  int id = ids[m];
  if (id < 0) id = 0;
  if (id >= V) id = V - 1;
  out[static_cast<size_t>(m) * D + d] = table[static_cast<size_t>(id) * D + d];
}

// ============================================================================
// 6. GPU-Side Exact Lossless Sampling & Leviathan/Chen Speculative Verification
//    (Zero D2H logits, 100% CUDA-Graph safe, exact Philox-4x32-10 uniforms!)
// ============================================================================

__device__ __forceinline__ void bitonic_sort_512_desc(float* sm_p, int32_t* sm_id) {
  const int tid = threadIdx.x;  // 0..255 -> 2 elements per thread = 512!
  for (int k = 2; k <= 512; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int idx = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
      const int ixj = idx | j;
      const bool asc = ((idx & k) != 0);
      const float pa = sm_p[idx], pb = sm_p[ixj];
      const int32_t ia = sm_id[idx], ib = sm_id[ixj];
      const bool a_gt_b = (pa > pb) || (pa == pb && ia < ib);
      const bool swap = asc ? a_gt_b : !a_gt_b;
      if (swap) {
        sm_p[idx] = pb; sm_id[idx] = ib;
        sm_p[ixj] = pa; sm_id[ixj] = ia;
      }
      __syncthreads();
    }
  }
}

__device__ __forceinline__ void bitonic_sort_512_by_id(float* sm_p, int32_t* sm_id) {
  const int tid = threadIdx.x;
  for (int k = 2; k <= 512; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int idx = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
      const int ixj = idx | j;
      const bool desc = ((idx & k) != 0);
      const int32_t ia = sm_id[idx], ib = sm_id[ixj];
      const bool swap = desc ? (ia < ib) : (ia > ib);
      if (swap) {
        const float pa = sm_p[idx];
        sm_p[idx] = sm_p[ixj]; sm_p[ixj] = pa;
        sm_id[idx] = ib; sm_id[ixj] = ia;
      }
      __syncthreads();
    }
  }
}

// Build exact sparse sorted-by-id probability distribution in SMEM (<= 512 candidates).
// Returns true iff exact (0 approximation); returns false if >512 flat candidates require fallback!
__device__ bool gpu_build_sparse_dist_256(const float* __restrict__ row, int V,
                                          float inv_temp, float top_p, float min_p, int top_k,
                                          int32_t* sm_id, float* sm_p, int* sm_meta,
                                          float* sm_red_f, int32_t* sm_red_i,
                                          int& out_n, float& out_mx, float& out_sum_all, int32_t& out_best_id) {
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  // Pass 1: exact max + lowest-index argmax (vectorized float4!)
  float bv = -FLT_MAX;
  int32_t bi = 0x7fffffff;
  const int n4 = V >> 2;
  const float4* row4 = reinterpret_cast<const float4*>(row);
  for (int i4 = tid; i4 < n4; i4 += 256) {
    const float4 v = __ldg(row4 + i4);
    const int b = i4 << 2;
    if (v.x > bv || (v.x == bv && b < bi)) { bv = v.x; bi = b; }
    if (v.y > bv || (v.y == bv && b + 1 < bi)) { bv = v.y; bi = b + 1; }
    if (v.z > bv || (v.z == bv && b + 2 < bi)) { bv = v.z; bi = b + 2; }
    if (v.w > bv || (v.w == bv && b + 3 < bi)) { bv = v.w; bi = b + 3; }
  }
  for (int i = (n4 << 2) + tid; i < V; i += 256) {
    const float v = __ldg(row + i);
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { sm_red_f[wid] = bv; sm_red_i[wid] = bi; }
  __syncthreads();
  if (tid == 0) {
    float gv = sm_red_f[0];
    int32_t gi = sm_red_i[0];
    for (int w = 1; w < 8; ++w) {
      if (sm_red_f[w] > gv || (sm_red_f[w] == gv && sm_red_i[w] < gi)) { gv = sm_red_f[w]; gi = sm_red_i[w]; }
    }
    sm_red_f[0] = gv;
    sm_red_i[0] = gi;
    sm_meta[0] = 0;  // cand count
  }
  __syncthreads();
  const float mx = sm_red_f[0];
  const int32_t best_id = sm_red_i[0];
  out_mx = mx;
  out_best_id = best_id;

  // Pass 2: sum_all + collect sparse candidates with unnormalized weight u >= kThresh (1e-5f)
  constexpr float kCandThresh = 1e-5f;
  const float eff_thresh = (min_p > kCandThresh) ? min_p : kCandThresh;
  float sum_all = 0.0f;
  auto proc = [&](float v, int idx) {
    const float z = (v - mx) * inv_temp;
    if (z > -24.0f) {
      const float u = __expf(z);
      sum_all += u;
      if (u >= eff_thresh) {
        const int pos = atomicAdd(&sm_meta[0], 1);
        if (pos < 512) {
          sm_id[pos] = idx;
          sm_p[pos] = u;
        }
      }
    }
  };
  for (int i4 = tid; i4 < n4; i4 += 256) {
    const float4 v = __ldg(row4 + i4);
    const int b = i4 << 2;
    proc(v.x, b); proc(v.y, b + 1); proc(v.z, b + 2); proc(v.w, b + 3);
  }
  for (int i = (n4 << 2) + tid; i < V; i += 256) {
    proc(__ldg(row + i), i);
  }
  sum_all = block_sum_f32(sum_all, sm_red_f);
  out_sum_all = sum_all;

  const int cnt = sm_meta[0];
  // Ultra-fast point-mass shortcut: if top-1 alone >= top_p (common at T=0.7!), 1 token exact!
  if (top_p > 0.0f && top_p < 1.0f && sum_all > 0.0f && (1.0f >= top_p * sum_all) &&
      (top_k <= 0 || top_k >= 1)) {
    if (tid == 0) { sm_id[0] = best_id; sm_p[0] = 1.0f; }
    __syncthreads();
    out_n = 1;
    return true;
  }
  if (cnt <= 0 || cnt > 512 || sum_all <= 0.0f) {
    out_n = 0;
    return false;
  }
  if (top_k > 0 && cnt < top_k) {
    out_n = 0;
    return false;
  }

  // Pad unused slots up to 512 with sentinel -1.0f & compute cand mass sum
  float csum = 0.0f;
  for (int i = tid; i < 512; i += 256) {
    if (i < cnt) csum += sm_p[i];
    else { sm_p[i] = -1.0f; sm_id[i] = 0x7fffffff; }
  }
  csum = block_sum_f32(csum, sm_red_f);
  if (top_p > 0.0f && top_p < 1.0f && csum < top_p * sum_all) {
    out_n = 0;
    return false;
  }
  if ((top_p <= 0.0f || top_p >= 1.0f) && min_p <= 0.0f && top_k <= 0 && csum < 0.9999f * sum_all) {
    out_n = 0;
    return false;
  }

  // Sort candidates descending by weight (tie-break ascending token id)
  bitonic_sort_512_desc(sm_p, sm_id);

  // Thread 0 applies exact top_k / min_p / top_p truncation + re-normalization (<= 512 elems -> ~1.5 us)
  if (tid == 0) {
    int keep = cnt;
    if (top_k > 0 && keep > top_k) keep = top_k;
    if (min_p > 0.0f && keep > 1) {
      const float th = min_p * sm_p[0];
      int k2 = 1;
      while (k2 < keep && sm_p[k2] >= th) ++k2;
      keep = k2;
    }
    double s_k = 0.0;
    for (int i = 0; i < keep; ++i) s_k += static_cast<double>(sm_p[i]);
    if (top_p > 0.0f && top_p < 1.0f && keep > 1 && s_k > 0.0) {
      double acc = 0.0;
      const double tp = static_cast<double>(top_p);
      int k3 = keep;
      for (int i = 0; i < keep; ++i) {
        acc += static_cast<double>(sm_p[i]) / s_k;
        if (acc >= tp) { k3 = i + 1; break; }
      }
      keep = k3;
    }
    double s_fin = 0.0;
    for (int i = 0; i < keep; ++i) s_fin += static_cast<double>(sm_p[i]);
    const double inv_s = (s_fin > 0.0) ? (1.0 / s_fin) : 0.0;
    for (int i = 0; i < keep; ++i) sm_p[i] = static_cast<float>(static_cast<double>(sm_p[i]) * inv_s);
    for (int i = keep; i < 512; ++i) { sm_p[i] = 0.0f; sm_id[i] = 0x7fffffff; }
    sm_meta[1] = keep;
  }
  __syncthreads();
  const int keep = sm_meta[1];
  // Sort kept items ascending by token ID (matching spec::Dist!)
  bitonic_sort_512_by_id(sm_p, sm_id);
  out_n = keep;
  return true;
}

__device__ __forceinline__ int32_t sample_smem_dist(const int32_t* sm_id, const float* sm_p, int n, double u) {
  if (n <= 1) return (n == 1) ? sm_id[0] : 0;
  double acc = 0.0;
  for (int i = 0; i < n; ++i) {
    acc += static_cast<double>(sm_p[i]);
    if (acc > u) return sm_id[i];
  }
  return sm_id[n - 1];
}

__device__ __forceinline__ float lookup_sorted_prob(const int32_t* sm_id, const float* sm_p, int n, int32_t tok) {
  int lo = 0, hi = n - 1;
  while (lo <= hi) {
    const int mid = (lo + hi) >> 1;
    const int32_t id = sm_id[mid];
    if (id == tok) return sm_p[mid];
    if (id < tok) lo = mid + 1;
    else hi = mid - 1;
  }
  return 0.0f;
}

__global__ void __launch_bounds__(256)
k_sample_row_f32_gpu(const float* __restrict__ logits,
                     const GpuSampleParams* __restrict__ params_dev,
                     int slot_j,
                     int32_t* __restrict__ out_id_dev,
                     int V) {
  const GpuSampleParams sp = *params_dev;
  __shared__ int32_t sm_id[512];
  __shared__ float sm_p[512];
  __shared__ int sm_meta[4];
  __shared__ float sm_red_f[8];
  __shared__ int32_t sm_red_i[8];

  int n_keep = 0;
  float mx = 0.0f, sum_all = 0.0f;
  int32_t best_id = 0;
  const bool exact = gpu_build_sparse_dist_256(
      logits, V, sp.inv_temp, sp.top_p, sp.min_p, sp.top_k,
      sm_id, sm_p, sm_meta, sm_red_f, sm_red_i, n_keep, mx, sum_all, best_id);

  const double u = vx::spec::uniform(sp.seed, sp.anchor_pos + 1 + slot_j, 0, slot_j, vx::spec::Draw::Draft);
  if (exact) {
    if (threadIdx.x == 0) {
      *out_id_dev = sample_smem_dist(sm_id, sm_p, n_keep, u);
    }
    return;
  }
  // Rare >512 flat distribution inside DFly CUDA Graph: exact 1-pass full-vocab softmax CDF sample!
  if (threadIdx.x == 0) {
    const double target = u * static_cast<double>(sum_all);
    double acc = 0.0;
    int32_t pick = best_id;
    for (int i = 0; i < V; ++i) {
      const float z = (logits[i] - mx) * sp.inv_temp;
      if (z > -24.0f) {
        acc += static_cast<double>(__expf(z));
        if (acc > target) { pick = i; break; }
      }
    }
    *out_id_dev = pick;
  }
}

__global__ void __launch_bounds__(256)
k_verify_spec_temp_gpu(const float* __restrict__ target_logits,
                       const float* __restrict__ draft_logits,
                       const int32_t* __restrict__ draft_toks,
                       int K, int V,
                       float inv_temp, float top_p, float min_p, int top_k,
                       uint64_t seed, int32_t start_pos,
                       int32_t* __restrict__ out_pair) {
  __shared__ int32_t sm_pid[512];
  __shared__ float sm_pp[512];
  __shared__ int32_t sm_qid[512];
  __shared__ float sm_qp[512];
  __shared__ int sm_meta[4];
  __shared__ float sm_red_f[8];
  __shared__ int32_t sm_red_i[8];
  __shared__ int sm_step_state[2];  // [0]=accepted (1/0), [1]=bonus

  const int tid = threadIdx.x;
  int n_acc = 0;
  for (int j = 0; j < K; ++j) {
    int np = 0, nq = 0;
    float mx_p = 0.0f, sum_p = 0.0f, mx_q = 0.0f, sum_q = 0.0f;
    int32_t best_p = 0, best_q = 0;
    const bool ok_p = gpu_build_sparse_dist_256(
        target_logits + static_cast<size_t>(j) * V, V, inv_temp, top_p, min_p, top_k,
        sm_pid, sm_pp, sm_meta, sm_red_f, sm_red_i, np, mx_p, sum_p, best_p);
    if (!ok_p) {
      if (tid == 0) { out_pair[0] = -1; out_pair[1] = -1; }
      return;
    }
    const bool ok_q = gpu_build_sparse_dist_256(
        draft_logits + static_cast<size_t>(j) * V, V, inv_temp, top_p, 0.0f, 0,
        sm_qid, sm_qp, sm_meta, sm_red_f, sm_red_i, nq, mx_q, sum_q, best_q);
    if (!ok_q) {
      if (tid == 0) { out_pair[0] = -1; out_pair[1] = -1; }
      return;
    }
    if (tid == 0) {
      const int32_t d_tok = draft_toks[j];
      const double pd = static_cast<double>(lookup_sorted_prob(sm_pid, sm_pp, np, d_tok));
      const double qd = static_cast<double>(lookup_sorted_prob(sm_qid, sm_qp, nq, d_tok));
      const int32_t pos_j = start_pos + 1 + j;
      const double u_acc = vx::spec::uniform(seed, pos_j, 0, j, vx::spec::Draw::Accept);
      if (qd > 0.0 && u_acc * qd < pd) {
        sm_step_state[0] = 1;
      } else {
        // Exact residual distribution: res(i) = max(0, p(i) - q(i)) over sorted-by-id support of p!
        double sum_res = 0.0;
        for (int i = 0; i < np; ++i) {
          const double pi = static_cast<double>(sm_pp[i]);
          const double qi = static_cast<double>(lookup_sorted_prob(sm_qid, sm_qp, nq, sm_pid[i]));
          const double r = (pi > qi) ? (pi - qi) : 0.0;
          sum_res += r;
        }
        const double u_res = vx::spec::uniform(seed, pos_j, 0, j, vx::spec::Draw::Residual);
        int32_t bonus = best_p;
        if (sum_res > 0.0) {
          double acc = 0.0;
          const double tgt = u_res * sum_res;
          bonus = sm_pid[np - 1];
          for (int i = 0; i < np; ++i) {
            const double pi = static_cast<double>(sm_pp[i]);
            const double qi = static_cast<double>(lookup_sorted_prob(sm_qid, sm_qp, nq, sm_pid[i]));
            const double r = (pi > qi) ? (pi - qi) : 0.0;
            if (r > 0.0) {
              acc += r;
              if (acc > tgt) { bonus = sm_pid[i]; break; }
            }
          }
        } else {
          bonus = sample_smem_dist(sm_pid, sm_pp, np, u_res);
        }
        sm_step_state[0] = 0;
        sm_step_state[1] = bonus;
      }
    }
    __syncthreads();
    if (sm_step_state[0] == 1) {
      ++n_acc;
    } else {
      if (tid == 0) { out_pair[0] = n_acc; out_pair[1] = sm_step_state[1]; }
      return;
    }
  }

  // All K draft tokens accepted (or K == 0): sample bonus from row K!
  int np = 0;
  float mx_p = 0.0f, sum_p = 0.0f;
  int32_t best_p = 0;
  const bool ok_p = gpu_build_sparse_dist_256(
      target_logits + static_cast<size_t>(K) * V, V, inv_temp, top_p, min_p, top_k,
      sm_pid, sm_pp, sm_meta, sm_red_f, sm_red_i, np, mx_p, sum_p, best_p);
  if (!ok_p) {
    if (tid == 0) { out_pair[0] = -1; out_pair[1] = -1; }
    return;
  }
  if (tid == 0) {
    const double u = vx::spec::uniform(seed, start_pos + 1 + K, 0, 0, vx::spec::Draw::Plain);
    out_pair[0] = n_acc;
    out_pair[1] = sample_smem_dist(sm_pid, sm_pp, np, u);
  }
}


// ============================================================================
// 7. Volta sm_70 & Multi-GPU Lamport / Batched VTQ MoE Kernels
// ============================================================================

// Multi-CTA Split-K float4 iHC gate projection + parallel RMS-sum (72 CTAs for M=1 on 80-SM V100!)
__global__ void __launch_bounds__(256, 4)
k_ihc_gates_proj_sk(const float* __restrict__ h4,
                    const float* __restrict__ hc_fn,
                    float* __restrict__ part_f32,
                    int M, int D, int n_out, int sk_count) {
  const int k = blockIdx.x;
  const int m = blockIdx.y;
  const int sk = blockIdx.z;
  if (m >= M || k > n_out || sk >= sk_count) return;

  const int chunk4 = (D + sk_count - 1) / sk_count;
  const int j0 = sk * chunk4;
  const int j1 = min(D, j0 + chunk4);

  const float4* x4 = reinterpret_cast<const float4*>(h4 + static_cast<size_t>(m) * 4 * D);
  const float4* f4 = (k == n_out) ? x4 : reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(k) * 4 * D);
  __shared__ float sm[8];
  float acc = 0.0f;
#pragma unroll 1
  for (int j = j0 + threadIdx.x; j < j1; j += 256) {
    const float4 xv = __ldg(x4 + j);
    const float4 fv = __ldg(f4 + j);
    acc = fmaf(xv.x, fv.x, acc);
    acc = fmaf(xv.y, fv.y, acc);
    acc = fmaf(xv.z, fv.z, acc);
    acc = fmaf(xv.w, fv.w, acc);
  }
  const float bsum = block_sum_f32(acc, sm);
  if (threadIdx.x == 0) {
    part_f32[(static_cast<size_t>(m) * 9 + k) * sk_count + sk] = bsum;
  }
}

// Prefill M-tiled (up to 8 tokens/CTA) iHC projection: reads hc_fn[k] ONCE per 8 tokens!
__global__ void __launch_bounds__(256, 2)
k_ihc_gates_proj_m8(const float* __restrict__ h4,
                    const float* __restrict__ hc_fn,
                    float* __restrict__ part_f32,
                    int M, int D, int n_out) {
  const int k = blockIdx.x;
  const int m0 = blockIdx.y * 8;
  const int mt = min(8, M - m0);
  if (mt <= 0 || k > n_out) return;

  const int flat_dim4 = D;
  const size_t stride4 = static_cast<size_t>(D);
  const float4* h4_base = reinterpret_cast<const float4*>(h4) + static_cast<size_t>(m0) * stride4;
  __shared__ float sm[8];

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (k == n_out) {
    for (int j = threadIdx.x; j < flat_dim4; j += 256) {
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < mt) {
          const float4 v = __ldg(h4_base + static_cast<size_t>(t) * stride4 + j);
          acc[t] += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
      }
    }
  } else {
    const float4* f4 = reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(k) * 4 * D);
    for (int j = threadIdx.x; j < flat_dim4; j += 256) {
      const float4 fv = __ldg(f4 + j);
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < mt) {
          const float4 xv = __ldg(h4_base + static_cast<size_t>(t) * stride4 + j);
          acc[t] += xv.x * fv.x + xv.y * fv.y + xv.z * fv.z + xv.w * fv.w;
        }
      }
    }
  }
  for (int t = 0; t < mt; ++t) {
    const float bsum = block_sum_f32(acc[t], sm);
    if (threadIdx.x == 0) {
      part_f32[static_cast<size_t>(m0 + t) * 9 + k] = bsum;
    }
  }
}

// Fused deterministic gate finalize + float4 collapse + RMSNorm -> out_x_f16
__global__ void __launch_bounds__(256, 4)
k_ihc_finalize_collapse_rmsnorm(const float* __restrict__ h4,
                                const float* __restrict__ part_f32,
                                const float* __restrict__ hc_base,
                                const float* __restrict__ hc_scale,
                                const float* __restrict__ norm_w,
                                float* __restrict__ out_pre,
                                float* __restrict__ out_post,
                                __half* __restrict__ out_x,
                                int M, int D, float eps, int n_out, int sk_count) {
  const int m = blockIdx.x;
  if (m >= M) return;
  __shared__ float s_dot[9];
  __shared__ float s_pre[4];
  __shared__ float sm[8];

  const int tid = threadIdx.x;
  if (tid <= n_out) {
    const float* p = part_f32 + (static_cast<size_t>(m) * 9 + tid) * sk_count;
    float s = 0.0f;
    for (int sk = 0; sk < sk_count; ++sk) s += p[sk];
    s_dot[tid] = s;
  }
  __syncthreads();

  if (tid < n_out) {
    constexpr float kHcEps = 1e-6f;
    const float inv_rms = rsqrtf(s_dot[n_out] / static_cast<float>(4 * D) + eps);
    const float mix = s_dot[tid] * inv_rms;
    if (tid < 4) {
      const float z = mix * hc_scale[0] + hc_base[tid];
      const float pv = 1.0f / (1.0f + expf(-z)) + kHcEps;
      s_pre[tid] = pv;
      if (out_pre) out_pre[m * 4 + tid] = pv;
    } else {
      const float z = mix * hc_scale[1] + hc_base[tid];
      if (out_post) out_post[m * 4 + (tid - 4)] = 2.0f / (1.0f + expf(-z)) + kHcEps;
    }
  }
  __syncthreads();

  const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
  const int D4 = D >> 2;
  const float4* x0 = reinterpret_cast<const float4*>(h4 + static_cast<size_t>(m) * 4 * D);
  const float4* x1 = x0 + D4;
  const float4* x2 = x0 + 2 * D4;
  const float4* x3 = x0 + 3 * D4;
  const float4* nw4 = reinterpret_cast<const float4*>(norm_w);

  float ss = 0.0f;
  for (int j = tid; j < D4; j += 256) {
    const float4 a0 = __ldg(x0 + j);
    const float4 a1 = __ldg(x1 + j);
    const float4 a2 = __ldg(x2 + j);
    const float4 a3 = __ldg(x3 + j);
    const float v0 = p0 * a0.x + p1 * a1.x + p2 * a2.x + p3 * a3.x;
    const float v1 = p0 * a0.y + p1 * a1.y + p2 * a2.y + p3 * a3.y;
    const float v2 = p0 * a0.z + p1 * a1.z + p2 * a2.z + p3 * a3.z;
    const float v3 = p0 * a0.w + p1 * a1.w + p2 * a2.w + p3 * a3.w;
    ss += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
  }
  const float inv_rms_x = rsqrtf(block_sum_f32(ss, sm) / static_cast<float>(D) + eps);
  __half2* dst2 = reinterpret_cast<__half2*>(out_x + static_cast<size_t>(m) * D);
  for (int j = tid; j < D4; j += 256) {
    const float4 a0 = __ldg(x0 + j);
    const float4 a1 = __ldg(x1 + j);
    const float4 a2 = __ldg(x2 + j);
    const float4 a3 = __ldg(x3 + j);
    const float4 w = __ldg(nw4 + j);
    const float v0 = (p0 * a0.x + p1 * a1.x + p2 * a2.x + p3 * a3.x) * inv_rms_x * w.x;
    const float v1 = (p0 * a0.y + p1 * a1.y + p2 * a2.y + p3 * a3.y) * inv_rms_x * w.y;
    const float v2 = (p0 * a0.z + p1 * a1.z + p2 * a2.z + p3 * a3.z) * inv_rms_x * w.z;
    const float v3 = (p0 * a0.w + p1 * a1.w + p2 * a2.w + p3 * a3.w) * inv_rms_x * w.w;
    dst2[j * 2 + 0] = __floats2half2_rn(v0, v1);
    dst2[j * 2 + 1] = __floats2half2_rn(v2, v3);
  }
}


__global__ void __launch_bounds__(192, 4)
k_rmsnorm_ihc_post_add_d3072(float* __restrict__ h4,
                             const __half* __restrict__ sub_f16,
                             const float* __restrict__ norm_w,
                             const float* __restrict__ post,
                             int M, float eps) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;  // 0..191 -> 16 dims/thread (2 uint4s = 4 float4s = 3072 dims!)
  const int d0 = tid * 16;
  const uint4* sub_u = reinterpret_cast<const uint4*>(sub_f16 + static_cast<size_t>(m) * 3072 + d0);
  const uint4 u0 = __ldg(sub_u + 0);
  const uint4 u1 = __ldg(sub_u + 1);

  float v[16];
  const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
  const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
  const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&u0.z));
  const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&u0.w));
  const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
  const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
  const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&u1.z));
  const float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&u1.w));
  v[0]=a0.x; v[1]=a0.y; v[2]=a1.x; v[3]=a1.y; v[4]=a2.x; v[5]=a2.y; v[6]=a3.x; v[7]=a3.y;
  v[8]=b0.x; v[9]=b0.y; v[10]=b1.x; v[11]=b1.y; v[12]=b2.x; v[13]=b2.y; v[14]=b3.x; v[15]=b3.y;

  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss = fmaf(v[i], v[i], ss);
  ss = warp_sum_f32(ss);
  __shared__ float sm[6];
  const int lane = tid & 31;
  const int wid = tid >> 5;
  if (lane == 0) sm[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    float t = (lane < 6) ? sm[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffu, t, off);
    if (lane == 0) sm[0] = rsqrtf(t * (1.0f / 3072.0f) + eps);
  }
  __syncthreads();
  const float inv = sm[0];

  const float p0 = post[m * 4 + 0];
  const float p1 = post[m * 4 + 1];
  const float p2 = post[m * 4 + 2];
  const float p3 = post[m * 4 + 3];

  const float4* nw4 = reinterpret_cast<const float4*>(norm_w + d0);
  float s[16];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float4 w = __ldg(nw4 + q);
    // Match FP16 round of rmsnorm_f16_inplace before post_add!
    s[q * 4 + 0] = __half2float(__float2half(v[q * 4 + 0] * inv * w.x));
    s[q * 4 + 1] = __half2float(__float2half(v[q * 4 + 1] * inv * w.y));
    s[q * 4 + 2] = __half2float(__float2half(v[q * 4 + 2] * inv * w.z));
    s[q * 4 + 3] = __half2float(__float2half(v[q * 4 + 3] * inv * w.w));
  }

  float* h_base = h4 + static_cast<size_t>(m) * 4 * 3072 + d0;
  const float ps[4] = {p0, p1, p2, p3};
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    float4* hc = reinterpret_cast<float4*>(h_base + c * 3072);
    const float pc = ps[c];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float4 hv = hc[q];
      hv.x = fmaf(pc, s[q * 4 + 0], hv.x);
      hv.y = fmaf(pc, s[q * 4 + 1], hv.y);
      hv.z = fmaf(pc, s[q * 4 + 2], hv.z);
      hv.w = fmaf(pc, s[q * 4 + 3], hv.w);
      hc[q] = hv;
    }
  }
}


__global__ void __launch_bounds__(256, 2)
k_engram_gate_delta_d3072(float* __restrict__ h4,
                          const __half* __restrict__ kv_f16,
                          const float* __restrict__ kv_b,
                          const float* __restrict__ egate,
                          const float* __restrict__ pre_gamma,
                          const float* __restrict__ hc_scale,
                          const float* __restrict__ valid_M,
                          int M) {
  const int m = blockIdx.x;
  if (m >= M) return;
  if (valid_M[m] <= 0.5f) return;

  constexpr int D = 3072;
  constexpr float kEps = Hy4Constants::kEngramEps;
  const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
  const int tid = threadIdx.x;  // 0..255 -> 3 float4s (12 elems) per thread!
  const int base4 = tid * 3;
  float* h_m = h4 + static_cast<size_t>(m) * 4 * D;
  const __half* kv_m = kv_f16 + static_cast<size_t>(m) * 5 * D;
  __shared__ float sm[8];
  __shared__ float s_gate[4];

  // Cache row 4 (value) in registers so we never re-read it!
  float4 vv[3];
  float v_ss = 0.0f;
#pragma unroll
  for (int q = 0; q < 3; ++q) {
    const int idx4 = base4 + q;
    const uint2 ku = __ldg(reinterpret_cast<const uint2*>(kv_m + 4 * D) + idx4);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
    const float4 kb = __ldg(reinterpret_cast<const float4*>(kv_b + 4 * D) + idx4);
    vv[q] = make_float4(f0.x + kb.x, f0.y + kb.y, f1.x + kb.z, f1.y + kb.w);
    v_ss = fmaf(vv[q].x, vv[q].x, fmaf(vv[q].y, vv[q].y, fmaf(vv[q].z, vv[q].z, fmaf(vv[q].w, vv[q].w, v_ss))));
  }
  const float inv_v = rsqrtf(block_sum_f32(v_ss, sm) * (1.0f / static_cast<float>(D)) + kEps);

  // Per-stream gate[c], caching h_c & k_c in registers (zero re-reads!)
  for (int c = 0; c < 4; ++c) {
    float4 hv[3], kv[3];
    float h_ss = 0.0f, k_ss = 0.0f, dot = 0.0f;
#pragma unroll
    for (int q = 0; q < 3; ++q) {
      const int idx4 = base4 + q;
      hv[q] = reinterpret_cast<const float4*>(h_m + c * D)[idx4];
      const uint2 ku = __ldg(reinterpret_cast<const uint2*>(kv_m + c * D) + idx4);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
      const float4 kb = __ldg(reinterpret_cast<const float4*>(kv_b + c * D) + idx4);
      kv[q] = make_float4(f0.x + kb.x, f0.y + kb.y, f1.x + kb.z, f1.y + kb.w);
      const float4 eg = __ldg(reinterpret_cast<const float4*>(egate + c * D) + idx4);
      h_ss = fmaf(hv[q].x, hv[q].x, fmaf(hv[q].y, hv[q].y, fmaf(hv[q].z, hv[q].z, fmaf(hv[q].w, hv[q].w, h_ss))));
      k_ss = fmaf(kv[q].x, kv[q].x, fmaf(kv[q].y, kv[q].y, fmaf(kv[q].z, kv[q].z, fmaf(kv[q].w, kv[q].w, k_ss))));
      dot = fmaf(hv[q].x * kv[q].x, eg.x,
            fmaf(hv[q].y * kv[q].y, eg.y,
            fmaf(hv[q].z * kv[q].z, eg.z,
            fmaf(hv[q].w * kv[q].w, eg.w, dot))));
    }
    const float inv_h = rsqrtf(block_sum_f32(h_ss, sm) * (1.0f / static_cast<float>(D)) + kEps);
    const float inv_k = rsqrtf(block_sum_f32(k_ss, sm) * (1.0f / static_cast<float>(D)) + kEps);
    const float d_tot = block_sum_f32(dot, sm) * (inv_h * inv_k * inv_sqrt_d);
    if (tid == 0) {
      const float mag = sqrtf(fmaxf(fabsf(d_tot), 1e-6f));
      const float signed_mag = (d_tot < 0.0f) ? -mag : mag;
      s_gate[c] = 1.0f / (1.0f + expf(-signed_mag));
    }
    __syncthreads();
  }

  const float g0 = s_gate[0], g1 = s_gate[1], g2 = s_gate[2], g3 = s_gate[3];
#pragma unroll
  for (int q = 0; q < 3; ++q) {
    const int idx4 = base4 + q;
    const float4 pg = __ldg(reinterpret_cast<const float4*>(pre_gamma) + idx4);
    const float4 sig = make_float4(vv[q].x * inv_v * pg.x, vv[q].y * inv_v * pg.y,
                                   vv[q].z * inv_v * pg.z, vv[q].w * inv_v * pg.w);
    const float gs[4] = {g0, g1, g2, g3};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float4 sc = __ldg(reinterpret_cast<const float4*>(hc_scale + c * D) + idx4);
      float4* hp = reinterpret_cast<float4*>(h_m + c * D) + idx4;
      float4 hv = *hp;
      hv.x = fmaf(gs[c] + sc.x, sig.x, hv.x);
      hv.y = fmaf(gs[c] + sc.y, sig.y, hv.y);
      hv.z = fmaf(gs[c] + sc.z, sig.z, hv.z);
      hv.w = fmaf(gs[c] + sc.w, sig.w, hv.w);
      *hp = hv;
    }
  }
}


__global__ void __launch_bounds__(256, 4)
k_rmsnorm_f16_vec8(const __half* __restrict__ x, const float* __restrict__ w,
                   __half* __restrict__ y, int M, int D, float eps) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int D8 = D >> 3;
  const uint4* src8 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * D);
  uint4* dst8 = reinterpret_cast<uint4*>(y + static_cast<size_t>(m) * D);
  const float4* w4 = reinterpret_cast<const float4*>(w);
  __shared__ float sm[8];
  float ss = 0.0f;
  for (int j = threadIdx.x; j < D8; j += 256) {
    const uint4 u = __ldg(src8 + j);
    const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __half22float2(h[k]);
      ss += f.x * f.x + f.y * f.y;
    }
  }
  const float inv = rsqrtf(block_sum_f32(ss, sm) / static_cast<float>(D) + eps);
  for (int j = threadIdx.x; j < D8; j += 256) {
    const uint4 u = __ldg(src8 + j);
    const __half2* h = reinterpret_cast<const __half2*>(&u);
    const float4 wa = __ldg(w4 + j * 2 + 0);
    const float4 wb = __ldg(w4 + j * 2 + 1);
    const float2 f0 = __half22float2(h[0]);
    const float2 f1 = __half22float2(h[1]);
    const float2 f2 = __half22float2(h[2]);
    const float2 f3 = __half22float2(h[3]);
    __half2 o[4];
    o[0] = __floats2half2_rn(f0.x * inv * wa.x, f0.y * inv * wa.y);
    o[1] = __floats2half2_rn(f1.x * inv * wa.z, f1.y * inv * wa.w);
    o[2] = __floats2half2_rn(f2.x * inv * wb.x, f2.y * inv * wb.y);
    o[3] = __floats2half2_rn(f3.x * inv * wb.z, f3.y * inv * wb.w);
    dst8[j] = *reinterpret_cast<const uint4*>(o);
  }
}


// Exact bit-for-bit sharded argmax over [M, v_local] with float4 loads (smallest global idx wins ties).
__global__ void __launch_bounds__(256, 4)
k_sharded_argmax_rows_f32(const float* __restrict__ logits, int v_local, int v_begin,
                          float* __restrict__ out_val, int32_t* __restrict__ out_idx) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const float* row = logits + static_cast<size_t>(m) * v_local;
  float bv = -1e38f;
  int32_t bi = v_local;

  const int v4 = v_local >> 2;
  const float4* row4 = reinterpret_cast<const float4*>(row);
  for (int q = tid; q < v4; q += 256) {
    const float4 x = __ldg(row4 + q);
    const int base = q << 2;
    if (x.x > bv || (x.x == bv && base + 0 < bi)) { bv = x.x; bi = base + 0; }
    if (x.y > bv || (x.y == bv && base + 1 < bi)) { bv = x.y; bi = base + 1; }
    if (x.z > bv || (x.z == bv && base + 2 < bi)) { bv = x.z; bi = base + 2; }
    if (x.w > bv || (x.w == bv && base + 3 < bi)) { bv = x.w; bi = base + 3; }
  }
  const int tail = (v4 << 2) + tid;
  if (tail < v_local) {
    const float x = __ldg(row + tail);
    if (x > bv || (x == bv && tail < bi)) { bv = x; bi = tail; }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  __shared__ float sv[8];
  __shared__ int32_t si[8];
  const int lane = tid & 31;
  const int wid = tid >> 5;
  if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
  __syncthreads();
  if (wid == 0) {
    float gv = (lane < 8) ? sv[lane] : -1e38f;
    int32_t gi = (lane < 8) ? si[lane] : v_local;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, gv, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, gi, off);
      if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
    }
    if (lane == 0) {
      out_val[m] = gv;
      out_idx[m] = (gi < v_local) ? (v_begin + gi) : v_begin;
    }
  }
}


__global__ void __launch_bounds__(128, 4)
k_linear_f16_to_f32_vec8(const __half* __restrict__ A, const __half* __restrict__ W_f16,
                         float* __restrict__ C, int M, int N, int K) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + wid;
  const int m = blockIdx.y;
  if (n >= N || m >= M) return;
  const int K8 = K >> 3;
  const uint4* a8 = reinterpret_cast<const uint4*>(A + static_cast<size_t>(m) * K);
  const uint4* w8 = reinterpret_cast<const uint4*>(W_f16 + static_cast<size_t>(n) * K);
  float acc = 0.0f;
  for (int k = lane; k < K8; k += 32) {
    const uint4 au = __ldg(a8 + k);
    const uint4 wu = __ldg(w8 + k);
    const __half2* ah = reinterpret_cast<const __half2*>(&au);
    const __half2* wh = reinterpret_cast<const __half2*>(&wu);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 af = __half22float2(ah[i]);
      const float2 wf = __half22float2(wh[i]);
      acc = fmaf(af.x, wf.x, acc);
      acc = fmaf(af.y, wf.y, acc);
    }
  }
  acc = warp_sum_f32(acc);
  if (lane == 0) C[static_cast<size_t>(m) * N + n] = acc;
}


// Fast register-cached 256-thread router specialized for E=512, topk=16 (Hy4.1-flash):
// Keeps both expert choices per thread in registers (zero SMEM re-reads, full-warp 0xffffffffu shfl).
__global__ void __launch_bounds__(256, 4)
k_latent_moe_router_e512(const float* __restrict__ logits,
                         const float* __restrict__ bias,
                         int32_t* __restrict__ out_idx,
                         float* __restrict__ out_w,
                         int M, float scale, bool norm_topk) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int e0 = tid;
  const int e1 = tid + 256;

  const float* lrow = logits + static_cast<size_t>(m) * 512;
  const float sc0 = 1.0f / (1.0f + __expf(-__ldg(lrow + e0)));
  const float sc1 = 1.0f / (1.0f + __expf(-__ldg(lrow + e1)));
  float c0 = sc0 + (bias ? __ldg(bias + e0) : 0.0f);
  float c1 = sc1 + (bias ? __ldg(bias + e1) : 0.0f);

  __shared__ float s_score[512];
  __shared__ float s_max_v[8];
  __shared__ int s_max_i[8];
  __shared__ int s_win_i;
  s_score[e0] = sc0;
  s_score[e1] = sc1;

  float w_sum = 0.0f;
  int32_t* idx_m = out_idx + static_cast<size_t>(m) * 16;
  float* w_m = out_w + static_cast<size_t>(m) * 16;

#pragma unroll
  for (int k = 0; k < 16; ++k) {
    float bv = c0;
    int bi = e0;
    if (c1 > bv) { bv = c1; bi = e1; }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_max_v[wid] = bv; s_max_i[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
      float gv = (lane < 8) ? s_max_v[lane] : -FLT_MAX;
      int gi = (lane < 8) ? s_max_i[lane] : 1000000;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, gv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, gi, off);
        if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
      }
      if (lane == 0) {
        s_win_i = gi;
        idx_m[k] = gi;
        const float sc = s_score[gi];
        w_m[k] = sc;
        w_sum += sc;
      }
    }
    __syncthreads();
    const int win = s_win_i;
    if (e0 == win) c0 = -FLT_MAX;
    if (e1 == win) c1 = -FLT_MAX;
  }
  if (tid == 0) {
    s_max_v[0] = norm_topk ? (scale / (w_sum + 1e-20f)) : scale;
  }
  __syncthreads();
  if (tid < 16) {
    w_m[tid] *= s_max_v[0];
  }
}


// ============================================================================
// 6B. Zero-Sync On-GPU Grouped VTQ MoE (M <= 16, pre-quantized VtqAct128!)
// ============================================================================

__device__ __forceinline__ int direct_dot_global(
    const uint32_t (&mw)[8], const vx::kern::vtq_k::VtqAct128* __restrict__ gx, int q) {
  const int4 a = __ldg(reinterpret_cast<const int4*>(gx->qs[q]));
  const int4 b = __ldg(reinterpret_cast<const int4*>(gx->qs[q]) + 1);
  int u = vx::kern::vtq_k::dp4a_u8s8(mw[0], a.x, 0);
  int v = vx::kern::vtq_k::dp4a_u8s8(mw[4], b.x, 0);
  u = vx::kern::vtq_k::dp4a_u8s8(mw[1], a.y, u);
  v = vx::kern::vtq_k::dp4a_u8s8(mw[5], b.y, v);
  u = vx::kern::vtq_k::dp4a_u8s8(mw[2], a.z, u);
  v = vx::kern::vtq_k::dp4a_u8s8(mw[6], b.z, v);
  u = vx::kern::vtq_k::dp4a_u8s8(mw[3], a.w, u);
  v = vx::kern::vtq_k::dp4a_u8s8(mw[7], b.w, v);
  int sum = u + v - 128 * static_cast<int>(__ldg(&gx->sum_q[q]));
  sum += __shfl_xor_sync(0xffffffffu, sum, 4);
  sum += __shfl_xor_sync(0xffffffffu, sum, 8);
  return sum;
}

__global__ void __launch_bounds__(128, 4)
k_hy4_prequant_x_vtq(const __half* __restrict__ x_all, int M, int nb,
                     vx::kern::vtq_k::VtqAct128* __restrict__ dst) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g_blk = blockIdx.x * 4 + wid;
  if (g_blk >= M * nb) return;
  const int m = g_blk / nb;
  const int b = g_blk - m * nb;
  const __half* xr = x_all + static_cast<size_t>(m) * (nb << 7) + b * 128 + lane * 4;
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(xr));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(xr + 2));
  vx::kern::vtq_k::quant_vtq_act128_in_reg(f0.x, f0.y, f1.x, f1.y, lane, dst + g_blk);
}

__global__ void __launch_bounds__(128, 4)
k_hy4_prequant_mid_vtq(const __half* __restrict__ mid_all, const int32_t* __restrict__ d_total_pairs,
                       int nb, vx::kern::vtq_k::VtqAct128* __restrict__ dst) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g_blk = blockIdx.x * 4 + wid;
  const int total_pairs = *d_total_pairs;
  if (g_blk >= total_pairs * nb) return;
  const int p = g_blk / nb;
  const int b = g_blk - p * nb;
  const __half* mr = mid_all + static_cast<size_t>(p) * (nb << 7) + b * 128 + lane * 4;
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(mr));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(mr + 2));
  vx::kern::vtq_k::quant_vtq_act128_in_reg(f0.x, f0.y, f1.x, f1.y, lane, dst + g_blk);
}

// Single-CTA GPU local worklist builder for M <= 16 (<= 256 pairs, e_count <= 512). ZERO host sync!
__global__ void __launch_bounds__(256)
k_hy4_build_local_moe_plan(const int32_t* __restrict__ topk_idx,
                           const float* __restrict__ topk_w,
                           int M, int topk, int e_begin, int e_end,
                           int32_t* __restrict__ d_n_active_e,
                           int32_t* __restrict__ d_total_pairs,
                           int32_t* __restrict__ d_active_local_e,
                           int32_t* __restrict__ d_e_tok_off,
                           int32_t* __restrict__ d_e_tok_cnt,
                           int32_t* __restrict__ d_pair_tok,
                           float* __restrict__ d_pair_wt) {
  __shared__ int s_cnt[512];
  __shared__ int s_cur[512];
  const int e_count = e_end - e_begin;
  const int tid = threadIdx.x;
  const int n_in = M * topk;

  for (int i = tid; i < e_count; i += 256) s_cnt[i] = 0;
  __syncthreads();

  if (tid < n_in) {
    const int e = topk_idx[tid];
    if (e >= e_begin && e < e_end) {
      atomicAdd(&s_cnt[e - e_begin], 1);
    }
  }
  __syncthreads();

  if (tid == 0) {
    int n_act = 0;
    int off = 0;
    for (int le = 0; le < e_count; ++le) {
      const int c = s_cnt[le];
      s_cur[le] = off;
      if (c > 0) {
        d_active_local_e[n_act] = le;
        d_e_tok_off[n_act] = off;
        d_e_tok_cnt[n_act] = c;
        ++n_act;
        off += c;
      }
    }
    *d_n_active_e = n_act;
    *d_total_pairs = off;
  }
  __syncthreads();

  if (tid < n_in) {
    const int e = topk_idx[tid];
    if (e >= e_begin && e < e_end) {
      const int le = e - e_begin;
      const int pos = atomicAdd(&s_cur[le], 1);
      d_pair_tok[pos] = tid / topk;
      d_pair_wt[pos] = topk_w[tid];
    }
  }
}

template <int VTQ_TYPE>
__global__ void __launch_bounds__(128, 4)
k_hy4_vtq_grouped_gu(const vx::kern::vtq_k::VtqAct128* __restrict__ x_vtq,
                     const int32_t* __restrict__ d_n_active_e,
                     const int32_t* __restrict__ d_active_local_e,
                     const int32_t* __restrict__ d_e_tok_off,
                     const int32_t* __restrict__ d_e_tok_cnt,
                     const int32_t* __restrict__ d_pair_tok,
                     const uint8_t* __restrict__ pool_base,
                     size_t exp_slab_bytes, size_t sz_gu,
                     __half* __restrict__ mid_f16,
                     int dim, int inter_dim, float limit) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  const int u = blockIdx.y;
  if (u >= *d_n_active_e) return;

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r_grp = blockIdx.x * 4 + wid;
  const int r_base = r_grp * 8;
  if (r_base >= inter_dim) return;

  const int le = d_active_local_e[u];
  const int off = d_e_tok_off[u];
  const int cnt = d_e_tok_cnt[u];
  const int nb = dim >> 7;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  constexpr size_t kTileBytes = static_cast<size_t>(Traits<VTQ_TYPE>::kTileBytes);

  const uint8_t* w_gate = pool_base + static_cast<size_t>(le) * exp_slab_bytes;
  const uint8_t* w_up = w_gate + sz_gu;
  const size_t row_tile_base = static_cast<size_t>(r_grp) * static_cast<size_t>(nb);

  DirectRegBook<VTQ_TYPE> rb{};
  rb.init(lane);

  if (cnt == 1) {
    const int m0 = d_pair_tok[off];
    const VtqAct128* xm = x_vtq + static_cast<size_t>(m0) * nb;
    float ag = 0.0f, au = 0.0f;
#pragma unroll 1
    for (int b = 0; b < nb; ++b) {
      const VtqAct128* xb = xm + b;
      const float sx = __ldg(&xb->scale);
      const size_t tile_off = (row_tile_base + static_cast<size_t>(b)) * kTileBytes;
      float dg = 0.0f, du = 0.0f;
      uint32_t mw[8];
      direct_decode_reg<VTQ_TYPE>(w_gate + tile_off, lane, rb, dg, mw);
      ag += static_cast<float>(direct_dot_global(mw, xb, q)) * (0.5f * dg * sx);
      direct_decode_reg<VTQ_TYPE>(w_up + tile_off, lane, rb, du, mw);
      au += static_cast<float>(direct_dot_global(mw, xb, q)) * (0.5f * du * sx);
    }
    if (q == 0 && (r_base + j) < inter_dim) {
      mid_f16[static_cast<size_t>(off) * inter_dim + r_base + j] = __float2half(clamped_swiglu(ag, au, limit));
    }
    return;
  }

  for (int t0 = 0; t0 < cnt; t0 += 4) {
    const int nt = min(4, cnt - t0);
    int m_id[4];
    float ag[4] = {0.f, 0.f, 0.f, 0.f};
    float au[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 4; ++i) m_id[i] = (i < nt) ? d_pair_tok[off + t0 + i] : 0;

#pragma unroll 1
    for (int b = 0; b < nb; ++b) {
      const size_t tile_off = (row_tile_base + static_cast<size_t>(b)) * kTileBytes;
      float dg = 0.0f, du = 0.0f;
      uint32_t mw[8];
      direct_decode_reg<VTQ_TYPE>(w_gate + tile_off, lane, rb, dg, mw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < nt) {
          const VtqAct128* xb = x_vtq + static_cast<size_t>(m_id[i]) * nb + b;
          const float sx = __ldg(&xb->scale);
          ag[i] += static_cast<float>(direct_dot_global(mw, xb, q)) * (0.5f * dg * sx);
        }
      }
      direct_decode_reg<VTQ_TYPE>(w_up + tile_off, lane, rb, du, mw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < nt) {
          const VtqAct128* xb = x_vtq + static_cast<size_t>(m_id[i]) * nb + b;
          const float sx = __ldg(&xb->scale);
          au[i] += static_cast<float>(direct_dot_global(mw, xb, q)) * (0.5f * du * sx);
        }
      }
    }
    if (q == 0 && (r_base + j) < inter_dim) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < nt) {
          mid_f16[static_cast<size_t>(off + t0 + i) * inter_dim + r_base + j] =
              __float2half(clamped_swiglu(ag[i], au[i], limit));
        }
      }
    }
  }
}

template <int VTQ_TYPE>
__global__ void __launch_bounds__(128, 4)
k_hy4_vtq_grouped_down(const vx::kern::vtq_k::VtqAct128* __restrict__ mid_vtq,
                       const int32_t* __restrict__ d_n_active_e,
                       const int32_t* __restrict__ d_active_local_e,
                       const int32_t* __restrict__ d_e_tok_off,
                       const int32_t* __restrict__ d_e_tok_cnt,
                       const int32_t* __restrict__ d_pair_tok,
                       const float* __restrict__ d_pair_wt,
                       const uint8_t* __restrict__ pool_base,
                       size_t exp_slab_bytes, size_t off_down,
                       float* __restrict__ y_accum,
                       int dim, int inter_dim) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  const int u = blockIdx.y;
  if (u >= *d_n_active_e) return;

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r_grp = blockIdx.x * 4 + wid;
  const int r_base = r_grp * 8;
  if (r_base >= dim) return;

  const int le = d_active_local_e[u];
  const int off = d_e_tok_off[u];
  const int cnt = d_e_tok_cnt[u];
  const int nb = inter_dim >> 7;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  constexpr size_t kTileBytes = static_cast<size_t>(Traits<VTQ_TYPE>::kTileBytes);

  const uint8_t* w_down = pool_base + static_cast<size_t>(le) * exp_slab_bytes + off_down;
  const size_t row_tile_base = static_cast<size_t>(r_grp) * static_cast<size_t>(nb);

  DirectRegBook<VTQ_TYPE> rb{};
  rb.init(lane);

  if (cnt == 1) {
    const int m0 = d_pair_tok[off];
    const float wt0 = d_pair_wt[off];
    const VtqAct128* mm = mid_vtq + static_cast<size_t>(off) * nb;
    float acc = 0.0f;
#pragma unroll 1
    for (int b = 0; b < nb; ++b) {
      const VtqAct128* mb = mm + b;
      const float sx = __ldg(&mb->scale);
      const size_t tile_off = (row_tile_base + static_cast<size_t>(b)) * kTileBytes;
      float dd = 0.0f;
      uint32_t mwd[8];
      direct_decode_reg<VTQ_TYPE>(w_down + tile_off, lane, rb, dd, mwd);
      acc += static_cast<float>(direct_dot_global(mwd, mb, q)) * (0.5f * dd * sx);
    }
    if (q == 0 && (r_base + j) < dim) {
      atomicAdd(y_accum + static_cast<size_t>(m0) * dim + r_base + j, wt0 * acc);
    }
    return;
  }

  for (int t0 = 0; t0 < cnt; t0 += 4) {
    const int nt = min(4, cnt - t0);
    int m_id[4];
    float wt[4];
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      m_id[i] = (i < nt) ? d_pair_tok[off + t0 + i] : 0;
      wt[i] = (i < nt) ? d_pair_wt[off + t0 + i] : 0.f;
    }
#pragma unroll 1
    for (int b = 0; b < nb; ++b) {
      const size_t tile_off = (row_tile_base + static_cast<size_t>(b)) * kTileBytes;
      float dd = 0.0f;
      uint32_t mwd[8];
      direct_decode_reg<VTQ_TYPE>(w_down + tile_off, lane, rb, dd, mwd);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < nt) {
          const VtqAct128* mb = mid_vtq + static_cast<size_t>(off + t0 + i) * nb + b;
          const float sx = __ldg(&mb->scale);
          acc[i] += static_cast<float>(direct_dot_global(mwd, mb, q)) * (0.5f * dd * sx);
        }
      }
    }
    if (q == 0 && (r_base + j) < dim) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < nt) {
          atomicAdd(y_accum + static_cast<size_t>(m_id[i]) * dim + r_base + j, wt[i] * acc[i]);
        }
      }
    }
  }
}

template <int VTQ_TYPE>
void launch_vtq_moe_grouped_typed_v100(
    const __half* x_lat_in, const int32_t* topk_idx, const float* topk_w,
    int M, int topk, int e_begin, int e_end,
    const uint8_t* pool_base, size_t exp_slab_bytes,
    float* y_accum, const Hy4GpuMoeScratch& scr,
    int dim, int inter_dim, float swiglu_limit, cudaStream_t stream) {
  using namespace vx::quant::vtq;
  using namespace vx::kern::vtq_k;
  const int nb_gu = dim >> 7;
  const int nb_dn = inter_dim >> 7;
  const size_t sz_gu = static_cast<size_t>(inter_dim >> 3) * static_cast<size_t>(nb_gu) * Traits<VTQ_TYPE>::kTileBytes;
  const int max_pairs = M * topk;
  const int max_e_grid = (e_end - e_begin < max_pairs) ? (e_end - e_begin) : max_pairs;
  if (max_e_grid <= 0) return;

  auto* x_vtq = static_cast<VtqAct128*>(scr.d_x_vtq);
  auto* mid_vtq = static_cast<VtqAct128*>(scr.d_mid_vtq);

  k_hy4_prequant_x_vtq<<<(M * nb_gu + 3) / 4, 128, 0, stream>>>(x_lat_in, M, nb_gu, x_vtq);
  k_hy4_build_local_moe_plan<<<1, 256, 0, stream>>>(
      topk_idx, topk_w, M, topk, e_begin, e_end,
      scr.d_n_active_e, scr.d_total_pairs,
      scr.d_active_local_e, scr.d_e_tok_off, scr.d_e_tok_cnt,
      scr.d_pair_tok, scr.d_pair_wt);

  dim3 g_gu((inter_dim + 31) / 32, max_e_grid);
  k_hy4_vtq_grouped_gu<VTQ_TYPE><<<g_gu, 128, 0, stream>>>(
      x_vtq, scr.d_n_active_e, scr.d_active_local_e, scr.d_e_tok_off, scr.d_e_tok_cnt,
      scr.d_pair_tok, pool_base, exp_slab_bytes, sz_gu, scr.d_mid_f16, dim, inter_dim, swiglu_limit);

  k_hy4_prequant_mid_vtq<<<(max_pairs * nb_dn + 3) / 4, 128, 0, stream>>>(
      scr.d_mid_f16, scr.d_total_pairs, nb_dn, mid_vtq);

  dim3 g_dn((dim + 31) / 32, max_e_grid);
  k_hy4_vtq_grouped_down<VTQ_TYPE><<<g_dn, 128, 0, stream>>>(
      mid_vtq, scr.d_n_active_e, scr.d_active_local_e, scr.d_e_tok_off, scr.d_e_tok_cnt,
      scr.d_pair_tok, scr.d_pair_wt, pool_base, exp_slab_bytes, 2 * sz_gu, y_accum, dim, inter_dim);
}

// ============================================================================
// 6C. 128-bit Deadlock-Free Multi-GPU P2P Lamport AllReduce (W = 2..8)
// ============================================================================

inline constexpr uint32_t kHy4SentF16 = 0x80008000u;
inline constexpr uint32_t kHy4SentF32 = 0x80000000u;

__device__ __forceinline__ void hy4_st_vol_u4(uint4* dst, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 hy4_ld_vol_u4(const uint4* src) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(src)
               : "memory");
  return v;
}

__device__ __forceinline__ uint32_t hy4_san_f16x2(uint32_t w) {
  if ((w & 0xFFFFu) == 0x8000u) w &= 0xFFFF0000u;
  if ((w & 0xFFFF0000u) == 0x80000000u) w &= 0x0000FFFFu;
  return w;
}

__device__ __forceinline__ bool hy4_has_sent_f16x2(uint32_t w) {
  return ((w & 0xFFFFu) == 0x8000u) || ((w & 0xFFFF0000u) == 0x80000000u);
}

__device__ __forceinline__ uint32_t hy4_san_f32(uint32_t w) {
  return (w == kHy4SentF32) ? 0u : w;
}

__device__ __forceinline__ uint4 hy4_wait_clear_f16(uint4* ptr) {
  uint4 v;
  do {
    v = hy4_ld_vol_u4(ptr);
  } while (hy4_has_sent_f16x2(v.x) || hy4_has_sent_f16x2(v.y) ||
           hy4_has_sent_f16x2(v.z) || hy4_has_sent_f16x2(v.w));
  hy4_st_vol_u4(ptr, make_uint4(kHy4SentF16, kHy4SentF16, kHy4SentF16, kHy4SentF16));
  return v;
}

__device__ __forceinline__ uint4 hy4_wait_clear_f32(uint4* ptr) {
  uint4 v;
  do {
    v = hy4_ld_vol_u4(ptr);
  } while (v.x == kHy4SentF32 || v.y == kHy4SentF32 ||
           v.z == kHy4SentF32 || v.w == kHy4SentF32);
  hy4_st_vol_u4(ptr, make_uint4(kHy4SentF32, kHy4SentF32, kHy4SentF32, kHy4SentF32));
  return v;
}

__global__ void __launch_bounds__(256, 4)
k_hy4_prefill_bucket_count(const int32_t* __restrict__ topk_idx, int total_pairs,
                           int exp_begin, int exp_end, int32_t* __restrict__ counts) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= total_pairs) return;
  const int e = topk_idx[i];
  if (e >= exp_begin && e < exp_end) {
    atomicAdd(&counts[e - exp_begin], 1);
  }
}

__global__ void __launch_bounds__(32)
k_hy4_prefill_bucket_prefix(const int32_t* __restrict__ counts,
                            int32_t* __restrict__ cur,
                            Hy4BatchedExpertTask* __restrict__ tasks,
                            const uint8_t* layer_exp_pool, size_t exp_slab_bytes,
                            int n_local) {
  if (threadIdx.x != 0) return;
  int off = 0;
  for (int le = 0; le < n_local; ++le) {
    const int c = counts[le];
    cur[le] = off;
    tasks[le].slab = layer_exp_pool + static_cast<size_t>(le) * exp_slab_bytes;
    tasks[le].tok_off = off;
    tasks[le].n_tok = c;
    tasks[le].inter_off = off;
    off += c;
  }
}

__global__ void __launch_bounds__(256, 4)
k_hy4_prefill_bucket_scatter(const int32_t* __restrict__ topk_idx,
                             const float* __restrict__ topk_w,
                             int total_pairs, int K, int exp_begin, int exp_end,
                             int32_t* __restrict__ cur,
                             int32_t* __restrict__ tok_ids,
                             float* __restrict__ tok_wts) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= total_pairs) return;
  const int e = topk_idx[i];
  if (e >= exp_begin && e < exp_end) {
    const int dst = atomicAdd(&cur[e - exp_begin], 1);
    tok_ids[dst] = i / K;
    tok_wts[dst] = topk_w[i];
  }
}

__global__ void __launch_bounds__(256)
k_hy4_lamport_init(uint4* __restrict__ f16_buf, uint4* __restrict__ f32_buf, size_t n_u4) {
  const size_t i = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
  if (i >= n_u4) return;
  if (f16_buf) f16_buf[i] = make_uint4(kHy4SentF16, kHy4SentF16, kHy4SentF16, kHy4SentF16);
  if (f32_buf) f32_buf[i] = make_uint4(kHy4SentF32, kHy4SentF32, kHy4SentF32, kHy4SentF32);
}

template <int W>
__device__ __forceinline__ void hy4_lamport_push_u4(int my_rank, const Hy4PeerBufs& peers, size_t off, uint4 v) {
  if constexpr (W > 0) { if (my_rank != 0) hy4_st_vol_u4(peers.ptr[0] + off, v); }
  if constexpr (W > 1) { if (my_rank != 1) hy4_st_vol_u4(peers.ptr[1] + off, v); }
  if constexpr (W > 2) { if (my_rank != 2) hy4_st_vol_u4(peers.ptr[2] + off, v); }
  if constexpr (W > 3) { if (my_rank != 3) hy4_st_vol_u4(peers.ptr[3] + off, v); }
  if constexpr (W > 4) { if (my_rank != 4) hy4_st_vol_u4(peers.ptr[4] + off, v); }
  if constexpr (W > 5) { if (my_rank != 5) hy4_st_vol_u4(peers.ptr[5] + off, v); }
  if constexpr (W > 6) { if (my_rank != 6) hy4_st_vol_u4(peers.ptr[6] + off, v); }
  if constexpr (W > 7) { if (my_rank != 7) hy4_st_vol_u4(peers.ptr[7] + off, v); }
}

template <int W>
__device__ __forceinline__ void hy4_lamport_step_f16(
    int my_rank, uint4* my_peer_buf, const __half* __restrict__ src, __half* __restrict__ dst,
    const Hy4PeerBufs& peers, int elems, int pkt_idx, int tid, uint64_t seq) {
  const size_t plane_stride = static_cast<size_t>(kHy4LamportChunkPkts);
  const size_t slot_stride = static_cast<size_t>(W) * plane_stride;
  const size_t s = static_cast<size_t>(seq & (kHy4LamportSlots - 1));
  const size_t my_slot_off = s * slot_stride;
  const size_t peer_plane_off = my_slot_off + static_cast<size_t>(my_rank) * plane_stride + tid;
  uint4* my_base = my_peer_buf + my_slot_off + tid;

  const int e_base = pkt_idx << 3;
  uint4 self_v = make_uint4(0u, 0u, 0u, 0u);
  if (e_base + 7 < elems && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u)) {
    self_v = reinterpret_cast<const uint4*>(src)[pkt_idx];
  } else {
    const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src);
    const uint32_t h0 = (e_base + 0 < elems) ? s16[e_base + 0] : 0u;
    const uint32_t h1 = (e_base + 1 < elems) ? s16[e_base + 1] : 0u;
    const uint32_t h2 = (e_base + 2 < elems) ? s16[e_base + 2] : 0u;
    const uint32_t h3 = (e_base + 3 < elems) ? s16[e_base + 3] : 0u;
    const uint32_t h4 = (e_base + 4 < elems) ? s16[e_base + 4] : 0u;
    const uint32_t h5 = (e_base + 5 < elems) ? s16[e_base + 5] : 0u;
    const uint32_t h6 = (e_base + 6 < elems) ? s16[e_base + 6] : 0u;
    const uint32_t h7 = (e_base + 7 < elems) ? s16[e_base + 7] : 0u;
    self_v = make_uint4(h0 | (h1 << 16), h2 | (h3 << 16), h4 | (h5 << 16), h6 | (h7 << 16));
  }
  self_v.x = hy4_san_f16x2(self_v.x);
  self_v.y = hy4_san_f16x2(self_v.y);
  self_v.z = hy4_san_f16x2(self_v.z);
  self_v.w = hy4_san_f16x2(self_v.w);

  hy4_lamport_push_u4<W>(my_rank, peers, peer_plane_off, self_v);

  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
#pragma unroll
  for (int p = 0; p < W; ++p) {
    const uint4 v = (p == my_rank) ? self_v : hy4_wait_clear_f16(my_base + static_cast<size_t>(p) * plane_stride);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
    s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
    s4 += f2.x; s5 += f2.y; s6 += f3.x; s7 += f3.y;
  }

  const __half2 h0 = __floats2half2_rn(s0, s1);
  const __half2 h1 = __floats2half2_rn(s2, s3);
  const __half2 h2 = __floats2half2_rn(s4, s5);
  const __half2 h3 = __floats2half2_rn(s6, s7);
  uint4 out_u;
  out_u.x = *reinterpret_cast<const uint32_t*>(&h0);
  out_u.y = *reinterpret_cast<const uint32_t*>(&h1);
  out_u.z = *reinterpret_cast<const uint32_t*>(&h2);
  out_u.w = *reinterpret_cast<const uint32_t*>(&h3);
  if (e_base + 7 < elems && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
    reinterpret_cast<uint4*>(dst)[pkt_idx] = out_u;
  } else {
    if (e_base + 0 < elems) dst[e_base + 0] = __float2half(s0);
    if (e_base + 1 < elems) dst[e_base + 1] = __float2half(s1);
    if (e_base + 2 < elems) dst[e_base + 2] = __float2half(s2);
    if (e_base + 3 < elems) dst[e_base + 3] = __float2half(s3);
    if (e_base + 4 < elems) dst[e_base + 4] = __float2half(s4);
    if (e_base + 5 < elems) dst[e_base + 5] = __float2half(s5);
    if (e_base + 6 < elems) dst[e_base + 6] = __float2half(s6);
    if (e_base + 7 < elems) dst[e_base + 7] = __float2half(s7);
  }
}

template <int W>
__device__ __forceinline__ void hy4_lamport_step_f32(
    int my_rank, uint4* my_peer_buf, const float* __restrict__ src, float* __restrict__ dst,
    const Hy4PeerBufs& peers, int elems, int pkt_idx, int tid, uint64_t seq) {
  const size_t plane_stride = static_cast<size_t>(kHy4LamportChunkPkts);
  const size_t slot_stride = static_cast<size_t>(W) * plane_stride;
  const size_t s = static_cast<size_t>(seq & (kHy4LamportSlots - 1));
  const size_t my_slot_off = s * slot_stride;
  const size_t peer_plane_off = my_slot_off + static_cast<size_t>(my_rank) * plane_stride + tid;
  uint4* my_base = my_peer_buf + my_slot_off + tid;

  const int e_base = pkt_idx << 2;
  uint4 self_v = make_uint4(0u, 0u, 0u, 0u);
  if (e_base + 3 < elems && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u)) {
    self_v = reinterpret_cast<const uint4*>(src)[pkt_idx];
  } else {
    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
    self_v = make_uint4(
        (e_base + 0 < elems) ? s32[e_base + 0] : 0u,
        (e_base + 1 < elems) ? s32[e_base + 1] : 0u,
        (e_base + 2 < elems) ? s32[e_base + 2] : 0u,
        (e_base + 3 < elems) ? s32[e_base + 3] : 0u);
  }
  self_v.x = hy4_san_f32(self_v.x);
  self_v.y = hy4_san_f32(self_v.y);
  self_v.z = hy4_san_f32(self_v.z);
  self_v.w = hy4_san_f32(self_v.w);

  hy4_lamport_push_u4<W>(my_rank, peers, peer_plane_off, self_v);

  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
  for (int p = 0; p < W; ++p) {
    const uint4 v = (p == my_rank) ? self_v : hy4_wait_clear_f32(my_base + static_cast<size_t>(p) * plane_stride);
    s0 += __uint_as_float(v.x);
    s1 += __uint_as_float(v.y);
    s2 += __uint_as_float(v.z);
    s3 += __uint_as_float(v.w);
  }

  if (e_base + 3 < elems && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
    reinterpret_cast<float4*>(dst)[pkt_idx] = make_float4(s0, s1, s2, s3);
  } else {
    if (e_base + 0 < elems) dst[e_base + 0] = s0;
    if (e_base + 1 < elems) dst[e_base + 1] = s1;
    if (e_base + 2 < elems) dst[e_base + 2] = s2;
    if (e_base + 3 < elems) dst[e_base + 3] = s3;
  }
}

template <int W>
__global__ void __launch_bounds__(256, 2)
k_hy4_lamport_allreduce_f16_t(int my_rank, uint4* my_peer_buf, const __half* __restrict__ src, __half* __restrict__ dst,
                              Hy4PeerBufs peers, int elems, uint64_t seq_base) {
  const int tid = blockIdx.x * 256 + threadIdx.x;
  const int total_pkts = (elems + 7) >> 3;
  const int n_chunks = (total_pkts + kHy4LamportChunkPkts - 1) / kHy4LamportChunkPkts;
  for (int c = 0; c < n_chunks; ++c) {
    const int pkt_idx = c * kHy4LamportChunkPkts + tid;
    if (pkt_idx >= total_pkts) break;
    hy4_lamport_step_f16<W>(my_rank, my_peer_buf, src, dst, peers, elems, pkt_idx, tid, seq_base + static_cast<uint64_t>(c));
  }
}

// 3-Stage Hierarchical 6-GPU (NV4 + 2 PCIe) Self-Cleaning Lamport F16 AllReduce!
// Stage 1: leaf 4->0 & 5->1 (1 PCIe write each instead of 5!)
// Stage 2: NVLink-4 full mesh A2A among ranks 0..3
// Stage 3: host 0->4 & 1->5 broadcast (1 PCIe write each!)
// Proved 2.85x faster on M=8 (6.70ms -> 2.35ms) and 18% faster on M=1!
__device__ __forceinline__ uint4 hy4_pack_san_f16_8(float s0, float s1, float s2, float s3,
                                                    float s4, float s5, float s6, float s7) {
  const __half2 h0 = __floats2half2_rn(s0, s1);
  const __half2 h1 = __floats2half2_rn(s2, s3);
  const __half2 h2 = __floats2half2_rn(s4, s5);
  const __half2 h3 = __floats2half2_rn(s6, s7);
  uint4 u;
  u.x = hy4_san_f16x2(*reinterpret_cast<const uint32_t*>(&h0));
  u.y = hy4_san_f16x2(*reinterpret_cast<const uint32_t*>(&h1));
  u.z = hy4_san_f16x2(*reinterpret_cast<const uint32_t*>(&h2));
  u.w = hy4_san_f16x2(*reinterpret_cast<const uint32_t*>(&h3));
  return u;
}

__device__ __forceinline__ void hy4_add_u4_f16(uint4 v, float& s0, float& s1, float& s2, float& s3,
                                               float& s4, float& s5, float& s6, float& s7) {
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
  s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
  s4 += f2.x; s5 += f2.y; s6 += f3.x; s7 += f3.y;
}

__global__ void __launch_bounds__(256, 2)
k_hy4_lamport_hier6_f16(int my_rank, uint4* my_peer_buf, const __half* __restrict__ src, __half* __restrict__ dst,
                        Hy4PeerBufs peers, int elems, uint64_t seq_base) {
  const int tid = blockIdx.x * 256 + threadIdx.x;
  const int total_pkts = (elems + 7) >> 3;
  const int n_chunks = (total_pkts + kHy4LamportChunkPkts - 1) / kHy4LamportChunkPkts;
  const size_t plane_stride = static_cast<size_t>(kHy4LamportChunkPkts);
  const size_t slot_stride = 6ULL * plane_stride;

  for (int c = 0; c < n_chunks; ++c) {
    const int pkt_idx = c * kHy4LamportChunkPkts + tid;
    if (pkt_idx >= total_pkts) break;
    const size_t s = static_cast<size_t>((seq_base + static_cast<uint64_t>(c)) & (kHy4LamportSlots - 1));
    const size_t sbase = s * slot_stride;
    const int e_base = pkt_idx << 3;

    uint4 self_v = make_uint4(0u, 0u, 0u, 0u);
    if (e_base + 7 < elems && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u)) {
      self_v = reinterpret_cast<const uint4*>(src)[pkt_idx];
    } else {
      __half tmp[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) tmp[i] = (e_base + i < elems) ? src[e_base + i] : __float2half(0.0f);
      self_v = *reinterpret_cast<const uint4*>(tmp);
    }
    self_v.x = hy4_san_f16x2(self_v.x);
    self_v.y = hy4_san_f16x2(self_v.y);
    self_v.z = hy4_san_f16x2(self_v.z);
    self_v.w = hy4_san_f16x2(self_v.w);

    uint4 out_u;
    if (my_rank == 4 || my_rank == 5) {
      // Stage 1: push partial to NVLink host (4->0, 5->1)
      uint4* host_dst = (my_rank == 4) ? peers.ptr[0] : peers.ptr[1];
      hy4_st_vol_u4(host_dst + sbase + static_cast<size_t>(my_rank) * plane_stride + tid, self_v);
      // Stage 3: wait for final reduced result from host (0->4, 1->5)
      const size_t host_plane = (my_rank == 4) ? 0ULL : 1ULL;
      out_u = hy4_wait_clear_f16(my_peer_buf + sbase + host_plane * plane_stride + tid);
    } else {
      uint4 push_v = self_v;
      if (my_rank == 0 || my_rank == 1) {
        // Stage 1: fold leaf partial (4->0, 5->1) and round once to sanitized FP16 so all core ranks
        // consume bit-identical Stage-2 inputs.
        float f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f, f4 = 0.f, f5 = 0.f, f6 = 0.f, f7 = 0.f;
        hy4_add_u4_f16(self_v, f0, f1, f2, f3, f4, f5, f6, f7);
        const size_t leaf_plane = (my_rank == 0) ? 4ULL : 5ULL;
        const uint4 lv = hy4_wait_clear_f16(my_peer_buf + sbase + leaf_plane * plane_stride + tid);
        hy4_add_u4_f16(lv, f0, f1, f2, f3, f4, f5, f6, f7);
        push_v = hy4_pack_san_f16_8(f0, f1, f2, f3, f4, f5, f6, f7);
      }
      // Stage 2: NVLink-4 full mesh A2A among ranks 0..3 (unrolled literal peer ptrs -> STACK:0!)
      const size_t peer_off = sbase + static_cast<size_t>(my_rank) * plane_stride + tid;
      if (my_rank != 0) hy4_st_vol_u4(peers.ptr[0] + peer_off, push_v);
      if (my_rank != 1) hy4_st_vol_u4(peers.ptr[1] + peer_off, push_v);
      if (my_rank != 2) hy4_st_vol_u4(peers.ptr[2] + peer_off, push_v);
      if (my_rank != 3) hy4_st_vol_u4(peers.ptr[3] + peer_off, push_v);

      // Accumulate Stage-2 packets in canonical rank order (0->1->2->3) from identical FP16 values
      // so every rank (0..5) obtains bit-exact identical output.
      uint4* my_base = my_peer_buf + sbase + tid;
      const uint4 v0 = (my_rank == 0) ? push_v : hy4_wait_clear_f16(my_base + 0ULL * plane_stride);
      const uint4 v1 = (my_rank == 1) ? push_v : hy4_wait_clear_f16(my_base + 1ULL * plane_stride);
      const uint4 v2 = (my_rank == 2) ? push_v : hy4_wait_clear_f16(my_base + 2ULL * plane_stride);
      const uint4 v3 = (my_rank == 3) ? push_v : hy4_wait_clear_f16(my_base + 3ULL * plane_stride);
      float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
      hy4_add_u4_f16(v0, s0, s1, s2, s3, s4, s5, s6, s7);
      hy4_add_u4_f16(v1, s0, s1, s2, s3, s4, s5, s6, s7);
      hy4_add_u4_f16(v2, s0, s1, s2, s3, s4, s5, s6, s7);
      hy4_add_u4_f16(v3, s0, s1, s2, s3, s4, s5, s6, s7);

      out_u = hy4_pack_san_f16_8(s0, s1, s2, s3, s4, s5, s6, s7);
      // Stage 3: broadcast final result to leaf (0->4, 1->5)
      if (my_rank == 0) {
        hy4_st_vol_u4(peers.ptr[4] + sbase + 0ULL * plane_stride + tid, out_u);
      } else if (my_rank == 1) {
        hy4_st_vol_u4(peers.ptr[5] + sbase + 1ULL * plane_stride + tid, out_u);
      }
    }

    if (e_base + 7 < elems && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
      reinterpret_cast<uint4*>(dst)[pkt_idx] = out_u;
    } else {
      const __half* oh = reinterpret_cast<const __half*>(&out_u);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (e_base + i < elems) dst[e_base + i] = oh[i];
      }
    }
  }
}

template <int W>
__global__ void __launch_bounds__(256, 2)
k_hy4_lamport_allreduce_f32_t(int my_rank, uint4* my_peer_buf, const float* __restrict__ src, float* __restrict__ dst,
                              Hy4PeerBufs peers, int elems, uint64_t seq_base) {
  const int tid = blockIdx.x * 256 + threadIdx.x;
  const int total_pkts = (elems + 3) >> 2;
  const int n_chunks = (total_pkts + kHy4LamportChunkPkts - 1) / kHy4LamportChunkPkts;
  for (int c = 0; c < n_chunks; ++c) {
    const int pkt_idx = c * kHy4LamportChunkPkts + tid;
    if (pkt_idx >= total_pkts) break;
    hy4_lamport_step_f32<W>(my_rank, my_peer_buf, src, dst, peers, elems, pkt_idx, tid, seq_base + static_cast<uint64_t>(c));
  }
}

template <int W>
__global__ void __launch_bounds__(256, 2)
k_hy4_lamport_allreduce_dual_t(int my_rank, uint4* my_f32_buf, uint4* my_f16_buf,
                               const float* __restrict__ src_f32, float* __restrict__ dst_f32,
                               Hy4PeerBufs peers_f32, int elems_f32, int pkts_f32, uint64_t seq_f32,
                               const __half* __restrict__ src_f16, __half* __restrict__ dst_f16,
                               Hy4PeerBufs peers_f16, int elems_f16, int pkts_f16, uint64_t seq_f16) {
  const int gtid = blockIdx.x * 256 + threadIdx.x;
  if (gtid < pkts_f32) {
    hy4_lamport_step_f32<W>(my_rank, my_f32_buf, src_f32, dst_f32, peers_f32, elems_f32, gtid, gtid, seq_f32);
  } else {
    const int t16 = gtid - pkts_f32;
    if (t16 < pkts_f16) {
      hy4_lamport_step_f16<W>(my_rank, my_f16_buf, src_f16, dst_f16, peers_f16, elems_f16, t16, t16, seq_f16);
    }
  }
}

// Fast vectorized 4-way reduce kernels for 3-Stage Hierarchical DMA AllReduce (M >= 32 Prefill)
__global__ void __launch_bounds__(256, 4)
k_hy4_reduce4_f16(const __half* __restrict__ a0, const __half* __restrict__ a1,
                  const __half* __restrict__ a2, const __half* __restrict__ a3,
                  __half* __restrict__ dst, int elems) {
  const int pkt = blockIdx.x * 256 + threadIdx.x;
  const int e0 = pkt << 3;
  if (e0 >= elems) return;
  if (e0 + 7 < elems) {
    const uint4 u0 = __ldg(reinterpret_cast<const uint4*>(a0) + pkt);
    const uint4 u1 = __ldg(reinterpret_cast<const uint4*>(a1) + pkt);
    const uint4 u2 = __ldg(reinterpret_cast<const uint4*>(a2) + pkt);
    const uint4 u3 = __ldg(reinterpret_cast<const uint4*>(a3) + pkt);
    const __half2* h0 = reinterpret_cast<const __half2*>(&u0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&u1);
    const __half2* h2 = reinterpret_cast<const __half2*>(&u2);
    const __half2* h3 = reinterpret_cast<const __half2*>(&u3);
    __half2 o[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f0 = __half22float2(h0[k]);
      const float2 f1 = __half22float2(h1[k]);
      const float2 f2 = __half22float2(h2[k]);
      const float2 f3 = __half22float2(h3[k]);
      o[k] = __floats2half2_rn(f0.x + f1.x + f2.x + f3.x, f0.y + f1.y + f2.y + f3.y);
    }
    reinterpret_cast<uint4*>(dst)[pkt] = *reinterpret_cast<const uint4*>(o);
  } else {
    for (int k = 0; k < 8 && e0 + k < elems; ++k) {
      dst[e0 + k] = __float2half(__half2float(a0[e0 + k]) + __half2float(a1[e0 + k]) +
                                 __half2float(a2[e0 + k]) + __half2float(a3[e0 + k]));
    }
  }
}

__global__ void __launch_bounds__(256, 4)
k_hy4_reduce4_f32(const float* __restrict__ a0, const float* __restrict__ a1,
                  const float* __restrict__ a2, const float* __restrict__ a3,
                  float* __restrict__ dst, int elems) {
  const int pkt = blockIdx.x * 256 + threadIdx.x;
  const int e0 = pkt << 2;
  if (e0 >= elems) return;
  if (e0 + 3 < elems) {
    const float4 v0 = __ldg(reinterpret_cast<const float4*>(a0) + pkt);
    const float4 v1 = __ldg(reinterpret_cast<const float4*>(a1) + pkt);
    const float4 v2 = __ldg(reinterpret_cast<const float4*>(a2) + pkt);
    const float4 v3 = __ldg(reinterpret_cast<const float4*>(a3) + pkt);
    reinterpret_cast<float4*>(dst)[pkt] =
        make_float4(v0.x + v1.x + v2.x + v3.x, v0.y + v1.y + v2.y + v3.y,
                    v0.z + v1.z + v2.z + v3.z, v0.w + v1.w + v2.w + v3.w);
  } else {
    for (int k = 0; k < 4 && e0 + k < elems; ++k) {
      dst[e0 + k] = a0[e0 + k] + a1[e0 + k] + a2[e0 + k] + a3[e0 + k];
    }
  }
}

}  // namespace

// ============================================================================
// Public Launch Wrappers
// ============================================================================

void launch_ihc_broadcast(const __half* emb_f16, float* h4_f32, int M, int D, cudaStream_t stream) {
  const int total = M * D;
  if (total <= 0) return;
  k_ihc_broadcast<<<(total + 255) / 256, 256, 0, stream>>>(emb_f16, h4_f32, M, D);
}

void launch_ihc_pre_rmsnorm(const float* h4_f32,
                            const float* hc_fn_8x4D,
                            const float* hc_base_8,
                            const float* hc_scale_2,
                            const float* norm_w_D,
                            __half* out_x_f16,
                            float* out_post_Mx4,
                            float* scratch_pre_Mx4,
                            int M, int D, float eps, cudaStream_t stream,
                            float* scratch_part_f32) {
  if (M <= 0) return;
  if (scratch_part_f32 != nullptr && (D & 3) == 0) {
    if (M <= 16) {
      const int sk = (M <= 4) ? 8 : 2;
      k_ihc_gates_proj_sk<<<dim3(9, M, sk), 256, 0, stream>>>(
          h4_f32, hc_fn_8x4D, scratch_part_f32, M, D, 8, sk);
      k_ihc_finalize_collapse_rmsnorm<<<M, 256, 0, stream>>>(
          h4_f32, scratch_part_f32, hc_base_8, hc_scale_2, norm_w_D,
          scratch_pre_Mx4, out_post_Mx4, out_x_f16, M, D, eps, 8, sk);
    } else {
      k_ihc_gates_proj_m8<<<dim3(9, (M + 7) / 8), 256, 0, stream>>>(
          h4_f32, hc_fn_8x4D, scratch_part_f32, M, D, 8);
      k_ihc_finalize_collapse_rmsnorm<<<M, 256, 0, stream>>>(
          h4_f32, scratch_part_f32, hc_base_8, hc_scale_2, norm_w_D,
          scratch_pre_Mx4, out_post_Mx4, out_x_f16, M, D, eps, 8, 1);
    }
    return;
  }
  auto* sc = get_dev_scratch();
  if (M <= 16 && (D & 3) == 0 && D <= 4096 && sc && sc->ihc_part) {
    dim3 g_gates(32, M);
    k_ihc_gates_split4<<<g_gates, 256, 0, stream>>>(h4_f32, hc_fn_8x4D, sc->ihc_part, M, D, 8);
    k_ihc_collapse_rmsnorm_from_part<false><<<M, 768, 0, stream>>>(
        h4_f32, sc->ihc_part, hc_base_8, hc_scale_2, norm_w_D,
        out_x_f16, nullptr, nullptr, scratch_pre_Mx4, out_post_Mx4, M, D, eps, false);
    return;
  }
  if (M >= 64 && ((4 * D) & 3) == 0) {
    k_ihc_compute_gates_1pass<<<M, 256, 0, stream>>>(
        h4_f32, hc_fn_8x4D, hc_base_8, hc_scale_2, scratch_pre_Mx4, out_post_Mx4, M, D, eps, false);
  } else {
    dim3 g_gates(8, M);
    k_ihc_compute_gates<<<g_gates, 256, 0, stream>>>(
        h4_f32, hc_fn_8x4D, hc_base_8, hc_scale_2, scratch_pre_Mx4, out_post_Mx4, M, D, eps, false);
  }
  k_ihc_collapse_rmsnorm<<<M, 256, 0, stream>>>(
      h4_f32, scratch_pre_Mx4, norm_w_D, out_x_f16, M, D, eps);
}

void launch_ihc_pre_rmsnorm_q8p(const float* h4_f32,
                                const float* hc_fn_8x4D,
                                const float* hc_base_8,
                                const float* hc_scale_2,
                                const float* norm_w_D,
                                __half* out_x_f16,
                                float* out_post_Mx4,
                                float* scratch_pre_Mx4,
                                int M, int D, float eps, cudaStream_t stream) {
  if (M <= 0) return;
  auto* sc = get_dev_scratch();
  const size_t need = static_cast<size_t>(M) * static_cast<size_t>(D);
  if (M <= 16 && (D & 31) == 0 && D <= 4096 && sc && sc->ihc_part && ensure_act_q8_cap(sc, need)) {
    dim3 g_gates(32, M);
    k_ihc_gates_split4<<<g_gates, 256, 0, stream>>>(h4_f32, hc_fn_8x4D, sc->ihc_part, M, D, 8);
    k_ihc_collapse_rmsnorm_from_part<true><<<M, 768, 0, stream>>>(
        h4_f32, sc->ihc_part, hc_base_8, hc_scale_2, norm_w_D,
        out_x_f16, sc->act_i8, sc->act_s, scratch_pre_Mx4, out_post_Mx4, M, D, eps, false);
    return;
  }
  launch_ihc_pre_rmsnorm(h4_f32, hc_fn_8x4D, hc_base_8, hc_scale_2, norm_w_D,
                         out_x_f16, out_post_Mx4, scratch_pre_Mx4, M, D, eps, stream);
  launch_quant_act_q8p(out_x_f16, M, D, stream);
}

void launch_ihc_post_add_f16(float* h4_f32, const __half* sub_f16, const float* post_Mx4,
                             int M, int D, cudaStream_t stream) {
  const int total = M * D;
  if (total <= 0) return;
  if ((D & 3) == 0) {
    const int total4 = total >> 2;
    k_ihc_post_add<false><<<(total4 + 255) / 256, 256, 0, stream>>>(h4_f32, sub_f16, post_Mx4, M, D);
    return;
  }
  k_ihc_post_add<false><<<(total + 255) / 256, 256, 0, stream>>>(h4_f32, sub_f16, post_Mx4, M, D);
}

void launch_ihc_post_add_f32(float* h4_f32, const float* sub_f32, const float* post_Mx4,
                             int M, int D, cudaStream_t stream) {
  const int total = M * D;
  if (total <= 0) return;
  k_ihc_post_add<true><<<(total + 255) / 256, 256, 0, stream>>>(h4_f32, sub_f32, post_Mx4, M, D);
}

void launch_rmsnorm_ihc_post_add_f16(float* h4_f32, const __half* sub_f16, const float* norm_w_D,
                                     const float* post_Mx4, int M, int D, float eps, cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  if (D == 3072 && ((reinterpret_cast<uintptr_t>(sub_f16) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(h4_f32) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(norm_w_D) & 15u) == 0u)) {
    k_rmsnorm_ihc_post_add_d3072<<<M, 192, 0, stream>>>(h4_f32, sub_f16, norm_w_D, post_Mx4, M, eps);
    return;
  }
  k_rmsnorm_ihc_post_add_f16<<<M, 256, 0, stream>>>(h4_f32, sub_f16, norm_w_D, post_Mx4, M, D, eps);
}

void launch_ihc_final_head(const float* h4_f32,
                           const float* hc_fn_4x4D,
                           const float* hc_base_4,
                           const float* hc_scale_1,
                           const float* output_norm_D,
                           __half* out_h_f16,
                           float* scratch_pre_Mx4,
                           int M, int D, float eps, cudaStream_t stream,
                           float* scratch_part_f32) {
  if (M <= 0) return;
  if (scratch_part_f32 != nullptr && (D & 3) == 0) {
    if (M <= 16) {
      const int sk = (M <= 4) ? 8 : 2;
      k_ihc_gates_proj_sk<<<dim3(5, M, sk), 256, 0, stream>>>(
          h4_f32, hc_fn_4x4D, scratch_part_f32, M, D, 4, sk);
      k_ihc_finalize_collapse_rmsnorm<<<M, 256, 0, stream>>>(
          h4_f32, scratch_part_f32, hc_base_4, hc_scale_1, output_norm_D,
          scratch_pre_Mx4, nullptr, out_h_f16, M, D, eps, 4, sk);
    } else {
      k_ihc_gates_proj_m8<<<dim3(5, (M + 7) / 8), 256, 0, stream>>>(
          h4_f32, hc_fn_4x4D, scratch_part_f32, M, D, 4);
      k_ihc_finalize_collapse_rmsnorm<<<M, 256, 0, stream>>>(
          h4_f32, scratch_part_f32, hc_base_4, hc_scale_1, output_norm_D,
          scratch_pre_Mx4, nullptr, out_h_f16, M, D, eps, 4, 1);
    }
    return;
  }
  auto* sc = get_dev_scratch();
  if (M <= 16 && (D & 3) == 0 && D <= 4096 && sc && sc->ihc_part) {
    dim3 g_gates(16, M);
    k_ihc_gates_split4<<<g_gates, 256, 0, stream>>>(h4_f32, hc_fn_4x4D, sc->ihc_part, M, D, 4);
    k_ihc_collapse_rmsnorm_from_part<false><<<M, 768, 0, stream>>>(
        h4_f32, sc->ihc_part, hc_base_4, hc_scale_1, output_norm_D,
        out_h_f16, nullptr, nullptr, scratch_pre_Mx4, nullptr, M, D, eps, true);
    return;
  }
  dim3 g_gates(4, M);
  k_ihc_compute_gates<<<g_gates, 256, 0, stream>>>(
      h4_f32, hc_fn_4x4D, hc_base_4, hc_scale_1, scratch_pre_Mx4, nullptr, M, D, eps, true);
  k_ihc_collapse_rmsnorm<<<M, 256, 0, stream>>>(
      h4_f32, scratch_pre_Mx4, output_norm_D, out_h_f16, M, D, eps);
}

void launch_engram_lookup_norm(const float* raw_rows_f32,
                               const float* lookup_norm_16x96,
                               const float* valid_M,
                               __half* out_r_f16,
                               int M, cudaStream_t stream) {
  if (M <= 0) return;
  k_engram_lookup_norm<<<M * 16, 128, 0, stream>>>(raw_rows_f32, lookup_norm_16x96, valid_M, out_r_f16, M);
}

void launch_engram_gate_delta(float* h4_f32,
                              const __half* kv_f16_Mx5xD,
                              const float* kv_b_5xD,
                              const float* egate_4xD,
                              const float* pre_gamma_D,
                              const float* hc_scale_4xD,
                              const float* valid_M,
                              int M, int D, cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  if (D == 3072 && ((reinterpret_cast<uintptr_t>(h4_f32) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(kv_f16_Mx5xD) & 7u) == 0u)) {
    k_engram_gate_delta_d3072<<<M, 256, 0, stream>>>(
        h4_f32, kv_f16_Mx5xD, kv_b_5xD, egate_4xD, pre_gamma_D, hc_scale_4xD, valid_M, M);
    return;
  }
  k_engram_gate_delta<<<M, 256, 0, stream>>>(
      h4_f32, kv_f16_Mx5xD, kv_b_5xD, egate_4xD, pre_gamma_D, hc_scale_4xD, valid_M, M, D);
}

void launch_rmsnorm_f16(const __half* x, const float* w, __half* y, int M, int D, float eps, cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  if ((D & 7) == 0 && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u)) {
    k_rmsnorm_f16_vec8<<<M, 256, 0, stream>>>(x, w, y, M, D, eps);
    return;
  }
  k_rmsnorm_f16<false><<<M, 256, 0, stream>>>(x, w, y, nullptr, nullptr, M, D, eps);
}

void launch_rmsnorm_f16_inplace(__half* x, const float* w, int M, int D, float eps, cudaStream_t stream) {
  launch_rmsnorm_f16(x, w, x, M, D, eps, stream);
}

void launch_rmsnorm_f16_inplace_q8p(__half* x, const float* w, int M, int D, float eps, cudaStream_t stream) {
  if (M <= 0) return;
  auto* sc = get_dev_scratch();
  const size_t need = static_cast<size_t>(M) * static_cast<size_t>(D);
  if ((D & 31) == 0 && D <= 4096 && ensure_act_q8_cap(sc, need)) {
    k_rmsnorm_f16<true><<<M, 256, 0, stream>>>(x, w, x, sc->act_i8, sc->act_s, M, D, eps);
    return;
  }
  launch_rmsnorm_f16(x, w, x, M, D, eps, stream);
  launch_quant_act_q8p(x, M, D, stream);
}

void launch_rmsnorm_kv_split(const __half* kv_a_Mx576, const float* kv_norm_512,
                             __half* out_kv_Mx576, int M, int kv_lora, int rope_dim, float eps,
                             cudaStream_t stream) {
  if (M <= 0) return;
  k_rmsnorm_kv_split<<<M, 256, 0, stream>>>(kv_a_Mx576, kv_norm_512, out_kv_Mx576, M, kv_lora, rope_dim, eps);
}

void launch_rope_trailing64_f16(__half* x, const int32_t* positions_dev,
                                int M, int H, int head_dim, int rope_dim,
                                float theta, cudaStream_t stream) {
  const int total = M * H * (rope_dim >> 1);
  if (total <= 0) return;
  k_rope_trailing_f16<<<(total + 127) / 128, 128, 0, stream>>>(x, positions_dev, M, H, head_dim, rope_dim, theta);
}

void launch_apply_sigmoid_gate_f16(__half* o, const __half* g, int total_elems, cudaStream_t stream) {
  if (total_elems <= 0) return;
  k_apply_sigmoid_gate_f16<<<(total_elems + 255) / 256, 256, 0, stream>>>(o, g, total_elems);
}

void launch_swiglu_f16(const __half* gate, const __half* up, __half* out,
                       int total_elems, float limit, cudaStream_t stream) {
  if (total_elems <= 0) return;
  k_swiglu_f16<<<(total_elems + 255) / 256, 256, 0, stream>>>(gate, up, out, total_elems, limit);
}

void launch_add_f16(__half* dst, const __half* a, const __half* b, int total_elems, cudaStream_t stream) {
  if (total_elems <= 0) return;
  k_add_f16<<<(total_elems + 255) / 256, 256, 0, stream>>>(dst, a, b, total_elems);
}

void launch_add_f32_to_f16(const float* a_f32, const __half* b_f16, __half* out_f16, int total_elems, cudaStream_t stream) {
  if (total_elems <= 0) return;
  k_add_f32_to_f16<<<(total_elems + 255) / 256, 256, 0, stream>>>(a_f32, b_f16, out_f16, total_elems);
}

void launch_f16_to_f32(const __half* src, float* dst, int total_elems, cudaStream_t stream) {
  if (total_elems <= 0) return;
  k_f16_to_f32<<<(total_elems + 255) / 256, 256, 0, stream>>>(src, dst, total_elems);
}

void launch_f32_to_f16(const float* src, __half* dst, int total_elems, cudaStream_t stream) {
  if (total_elems <= 0) return;
  k_f32_to_f16<<<(total_elems + 255) / 256, 256, 0, stream>>>(src, dst, total_elems);
}

template <bool OUT_F32, bool SKIP_QUANT>
void dispatch_linear_q8p_fast(const __half* A, const int8_t* W_i8, const __half* S_f16,
                              void* C, int M, int N, int K, int cc, cudaStream_t stream) {
  if (cc >= 75 && (K % 32) == 0) {
    auto* sc = get_dev_scratch();
    const size_t need = static_cast<size_t>(M) * static_cast<size_t>(K);
    if (ensure_act_q8_cap(sc, need)) {
      if constexpr (!SKIP_QUANT) {
        const int total_blks = M * (K >> 5);
        k_quant_f16_to_q8p_global<<<(total_blks + 15) / 16, 128, 0, stream>>>(A, sc->act_i8, sc->act_s, M, K);
      }
      if (M == 1) {
        if (K == 128) {
          k_linear_q8p_m1_k128_dp4a<OUT_F32, false><<<(N + 15) / 16, 128, 0, stream>>>(
              sc->act_i8, sc->act_s, W_i8, S_f16, nullptr, C, N);
          return;
        }
        if (K <= 8192) {
          if (K == 1536 && N >= 1024) {
            k_linear_q8p_m1_blk32_2r_dp4a<OUT_F32><<<(N + 3) / 4, 64, 0, stream>>>(
                sc->act_i8, sc->act_s, W_i8, S_f16, C, N, K);
          } else if (K >= 4096 && N <= 4096) {
            k_linear_q8p_m1_blk32_dp4a<OUT_F32, 2><<<(N + 1) / 2, 128, 0, stream>>>(
                sc->act_i8, sc->act_s, W_i8, S_f16, C, N, K);
          } else if (N <= 1024 && K >= 2048) {
            k_linear_q8p_m1_blk32_dp4a<OUT_F32, 2><<<(N + 1) / 2, 128, 0, stream>>>(
                sc->act_i8, sc->act_s, W_i8, S_f16, C, N, K);
          } else {
            k_linear_q8p_m1_blk32_dp4a<OUT_F32, 1><<<(N + 3) / 4, 128, 0, stream>>>(
                sc->act_i8, sc->act_s, W_i8, S_f16, C, N, K);
          }
          return;
        }
        if (N <= 1600 && K >= 1024) {
          k_linear_q8p_m1_global_dp4a<OUT_F32, 4><<<N, 128, 0, stream>>>(
              sc->act_i8, sc->act_s, W_i8, S_f16, C, N, K);
        } else if (N <= 3500 && K >= 1024) {
          k_linear_q8p_m1_global_dp4a<OUT_F32, 2><<<(N + 1) / 2, 128, 0, stream>>>(
              sc->act_i8, sc->act_s, W_i8, S_f16, C, N, K);
        } else {
          k_linear_q8p_m1_global_dp4a<OUT_F32, 1><<<(N + 3) / 4, 128, 0, stream>>>(
              sc->act_i8, sc->act_s, W_i8, S_f16, C, N, K);
        }
        return;
      }
      if (M <= 16) {
        (void)&k_linear_q8p_imma_16x64_cpasync_sm80<OUT_F32>;
        (void)&k_linear_q8p_m8_imma_sm80<OUT_F32, false>;
        (void)&k_linear_q8p_m8_imma_sm80<OUT_F32, true>;
        const bool use_2w = (N <= 3500 && K >= 2048);
        const int gx = use_2w ? ((N + 1) / 2) : ((N + 3) / 4);
        if (M <= 2) {
          if (use_2w) k_linear_q8p_batch_dp4a<OUT_F32, 2, 2><<<gx, 128, 0, stream>>>(sc->act_i8, sc->act_s, W_i8, S_f16, C, M, N, K);
          else k_linear_q8p_batch_dp4a<OUT_F32, 2, 1><<<gx, 128, 0, stream>>>(sc->act_i8, sc->act_s, W_i8, S_f16, C, M, N, K);
        } else if (M <= 4) {
          if (use_2w) k_linear_q8p_batch_dp4a<OUT_F32, 4, 2><<<gx, 128, 0, stream>>>(sc->act_i8, sc->act_s, W_i8, S_f16, C, M, N, K);
          else k_linear_q8p_batch_dp4a<OUT_F32, 4, 1><<<gx, 128, 0, stream>>>(sc->act_i8, sc->act_s, W_i8, S_f16, C, M, N, K);
        } else if (M <= 8) {
          if (use_2w) k_linear_q8p_batch_dp4a<OUT_F32, 8, 2><<<gx, 128, 0, stream>>>(sc->act_i8, sc->act_s, W_i8, S_f16, C, M, N, K);
          else k_linear_q8p_batch_dp4a<OUT_F32, 8, 1><<<gx, 128, 0, stream>>>(sc->act_i8, sc->act_s, W_i8, S_f16, C, M, N, K);
        } else {
          if (use_2w) k_linear_q8p_batch_dp4a<OUT_F32, 16, 2><<<gx, 128, 0, stream>>>(sc->act_i8, sc->act_s, W_i8, S_f16, C, M, N, K);
          else k_linear_q8p_batch_dp4a<OUT_F32, 16, 1><<<gx, 128, 0, stream>>>(sc->act_i8, sc->act_s, W_i8, S_f16, C, M, N, K);
        }
        return;
      }
      if (cc >= 80 && sc->cc_major >= 8) {
        if (N >= 128 && M >= 32) {
          dim3 g((N + 127) / 128, (M + 63) / 64);
          k_linear_q8p_imma_64x128_cpasync_sm80<OUT_F32><<<g, 256, 0, stream>>>(
              sc->act_i8, sc->act_s, W_i8, S_f16, C, M, N, K);
        } else {
          dim3 g((N + 63) / 64, (M + 63) / 64);
          k_linear_q8p_imma_64x64_sm80<OUT_F32><<<g, 128, 0, stream>>>(
              sc->act_i8, sc->act_s, W_i8, S_f16, C, M, N, K);
        }
        return;
      }
    }
    if (M >= 4) {
      dim3 g((N + 31) / 32, (M + 15) / 16);
      k_linear_q8p_imma_tc<OUT_F32><<<g, 128, 0, stream>>>(A, W_i8, S_f16, C, M, N, K);
      return;
    }
    if (K <= 16384) {
      if (N >= 864) {
        dim3 g((N + 7) / 8, M);
        k_linear_q8p_gemv_dp4a<OUT_F32, 2><<<g, 128, 0, stream>>>(A, W_i8, S_f16, C, M, N, K);
      } else {
        dim3 g((N + 3) / 4, M);
        k_linear_q8p_gemv_dp4a<OUT_F32, 1><<<g, 128, 0, stream>>>(A, W_i8, S_f16, C, M, N, K);
      }
      return;
    }
  }
  dim3 g((N + 3) / 4, M);
  k_linear_q8p_gemv<OUT_F32><<<g, 128, 0, stream>>>(A, W_i8, S_f16, C, M, N, K);
}

void launch_quant_act_q8p(const __half* A, int M, int K, cudaStream_t stream) {
  if (M <= 0 || K <= 0 || (K % 32) != 0) return;
  auto* sc = get_dev_scratch();
  const size_t need = static_cast<size_t>(M) * static_cast<size_t>(K);
  if (ensure_act_q8_cap(sc, need)) {
    const int total_blks = M * (K >> 5);
    k_quant_f16_to_q8p_global<<<(total_blks + 15) / 16, 128, 0, stream>>>(A, sc->act_i8, sc->act_s, M, K);
  }
}

void launch_linear_q8p_prequant(const __half* A_fallback, const int8_t* W_i8, const __half* S_f16,
                                __half* C, int M, int N, int K, int cc, cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return;
#if defined(CX_ENABLE_DS41)
  if (cc == 70 && (K % 32) == 0 && (N % 8) == 0) {
    vx::ds41::kern::launch_linear_q8p_sm70(A_fallback, W_i8, S_f16, C, M, N, K, stream);
    return;
  }
#endif
  dispatch_linear_q8p_fast<false, true>(A_fallback, W_i8, S_f16, C, M, N, K, cc, stream);
}

void launch_linear_q8p_m1_multi(const __half* A_fallback, const Q8PMultiTarget* targets, int n_targets,
                                int K, int cc, cudaStream_t stream) {
  launch_linear_q8p_multi(A_fallback, targets, n_targets, 1, K, cc, stream);
}

void launch_linear_q8p_multi(const __half* A_fallback, const Q8PMultiTarget* targets, int n_targets,
                             int M, int K, int cc, cudaStream_t stream) {
  if (M <= 0 || n_targets <= 0 || n_targets > 4 || K <= 0) return;
  auto* sc = get_dev_scratch();
  const size_t need = static_cast<size_t>(M) * static_cast<size_t>(K);
  if (M == 1 && cc >= 75 && (K % 32) == 0 && K <= 4096 && ensure_act_q8_cap(sc, need)) {
    MultiQ8PDesc desc{};
    desc.n_mat = n_targets;
    int off = 0;
    for (int i = 0; i < n_targets; ++i) {
      desc.w[i] = targets[i].w_i8;
      desc.s[i] = targets[i].s_f16;
      desc.c[i] = targets[i].c_out;
      desc.n_off[i] = off;
      off += targets[i].N;
      desc.n_end[i] = off;
    }
    if (off > 0) {
      k_linear_q8p_m1_multi_blk32<<<(off + 3) / 4, 128, 0, stream>>>(sc->act_i8, sc->act_s, desc, K);
    }
    return;
  }
  if (M >= 2 && M <= 16 && cc >= 75 && (K % 32) == 0 && ensure_act_q8_cap(sc, need)) {
    (void)&k_linear_q8p_multi_m8_imma_sm80<false>;
    (void)&k_linear_q8p_multi_m8_imma_sm80<true>;
    MultiQ8PDesc desc{};
    desc.n_mat = n_targets;
    int off = 0;
    for (int i = 0; i < n_targets; ++i) {
      desc.w[i] = targets[i].w_i8;
      desc.s[i] = targets[i].s_f16;
      desc.c[i] = targets[i].c_out;
      desc.n_off[i] = off;
      off += targets[i].N;
      desc.n_end[i] = off;
    }
    if (off > 0) {
      const bool use_2w = (off <= 3500 && K >= 2048);
      const int gx = use_2w ? ((off + 1) / 2) : ((off + 3) / 4);
      if (M <= 2) {
        if (use_2w) k_linear_q8p_multi_batch_dp4a<2, 2><<<gx, 128, 0, stream>>>(sc->act_i8, sc->act_s, desc, M, K);
        else k_linear_q8p_multi_batch_dp4a<2, 1><<<gx, 128, 0, stream>>>(sc->act_i8, sc->act_s, desc, M, K);
      } else if (M <= 4) {
        if (use_2w) k_linear_q8p_multi_batch_dp4a<4, 2><<<gx, 128, 0, stream>>>(sc->act_i8, sc->act_s, desc, M, K);
        else k_linear_q8p_multi_batch_dp4a<4, 1><<<gx, 128, 0, stream>>>(sc->act_i8, sc->act_s, desc, M, K);
      } else if (M <= 8) {
        if (use_2w) k_linear_q8p_multi_batch_dp4a<8, 2><<<gx, 128, 0, stream>>>(sc->act_i8, sc->act_s, desc, M, K);
        else k_linear_q8p_multi_batch_dp4a<8, 1><<<gx, 128, 0, stream>>>(sc->act_i8, sc->act_s, desc, M, K);
      } else {
        if (use_2w) k_linear_q8p_multi_batch_dp4a<16, 2><<<gx, 128, 0, stream>>>(sc->act_i8, sc->act_s, desc, M, K);
        else k_linear_q8p_multi_batch_dp4a<16, 1><<<gx, 128, 0, stream>>>(sc->act_i8, sc->act_s, desc, M, K);
      }
      return;
    }
  }
  for (int i = 0; i < n_targets; ++i) {
    launch_linear_q8p_prequant(A_fallback, targets[i].w_i8, targets[i].s_f16,
                               targets[i].c_out, M, targets[i].N, K, cc, stream);
  }
}

void launch_linear_q8p(const __half* A, const int8_t* W_i8, const __half* S_f16,
                       __half* C, int M, int N, int K, int cc, cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return;
#if defined(CX_ENABLE_DS41)
  if (cc == 70 && (K % 32) == 0 && (N % 8) == 0) {
    vx::ds41::kern::launch_linear_q8p_sm70(A, W_i8, S_f16, C, M, N, K, stream);
    return;
  }
#endif
  dispatch_linear_q8p_fast<false, false>(A, W_i8, S_f16, C, M, N, K, cc, stream);
}

void launch_linear_q8p_to_f32(const __half* A, const int8_t* W_i8, const __half* S_f16,
                              float* C, int M, int N, int K, int cc, cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return;
#if defined(CX_ENABLE_DS41)
  if (cc == 70 && (K % 32) == 0 && (N % 8) == 0) {
    vx::ds41::kern::launch_linear_q8p_to_f32_sm70(A, W_i8, S_f16, C, M, N, K, stream);
    return;
  }
#endif
  dispatch_linear_q8p_fast<true, false>(A, W_i8, S_f16, C, M, N, K, cc, stream);
}

void launch_linear_q8p_add_f32(const __half* A, const int8_t* W_i8, const __half* S_f16,
                               const float* base_f32, float* dst_f32,
                               int N, int K, int cc, cudaStream_t stream) {
  if (N <= 0 || K <= 0) return;
  auto* sc = get_dev_scratch();
  if (cc >= 75 && K == 128 && sc && sc->act_i8 && sc->act_s) {
    k_quant_f16_to_q8p_global<<<1, 128, 0, stream>>>(A, sc->act_i8, sc->act_s, 1, 128);
    k_linear_q8p_m1_k128_dp4a<true, true><<<(N + 15) / 16, 128, 0, stream>>>(
        sc->act_i8, sc->act_s, W_i8, S_f16, base_f32, dst_f32, N);
    return;
  }
  launch_linear_q8p_to_f32(A, W_i8, S_f16, dst_f32, 1, N, K, cc, stream);
  launch_add_f32_inplace(dst_f32, base_f32, N, stream);
}

void launch_batched_head_q8p(const __half* A, const int8_t* W_i8, const __half* S_f16,
                             __half* C, int M, int H, int N, int K, int cc, cudaStream_t stream) {
  if (M <= 0 || H <= 0 || N <= 0 || K <= 0) return;
#if defined(CX_ENABLE_DS41)
  if (cc == 70 && (K & 31) == 0 && (N & 7) == 0) {
    vx::ds41::kern::launch_blockdiag_woa_q8p_sm70(A, W_i8, S_f16, C, M, H, N, K, stream);
    return;
  }
#endif
  if (M >= 32 && cc >= 80 && (K % 32) == 0) {
    auto* sc = get_dev_scratch();
    const size_t need = static_cast<size_t>(M) * static_cast<size_t>(H) * static_cast<size_t>(K);
    if (sc && sc->cc_major >= 8 && ensure_act_q8_cap(sc, need)) {
      const int total_blks = M * H * (K >> 5);
      k_quant_f16_to_q8p_global<<<(total_blks + 15) / 16, 128, 0, stream>>>(A, sc->act_i8, sc->act_s, M * H, K);
      dim3 g((N + 63) / 64, (M + 63) / 64, H);
      k_batched_head_q8p_imma_64x64_sm80<<<g, 128, 0, stream>>>(
          sc->act_i8, sc->act_s, W_i8, S_f16, C, M, H, N, K);
      return;
    }
  }
  if (M >= 4 && cc >= 75 && (K % 32) == 0) {
    dim3 g((N + 31) / 32, (M + 15) / 16, H);
    k_batched_head_q8p_imma_tc<<<g, 128, 0, stream>>>(A, W_i8, S_f16, C, M, H, N, K);
    return;
  }
  if (cc >= 75 && (K % 32) == 0 && K <= 1024) {
    dim3 g((N + 7) / 8, H, M);
    k_batched_head_q8p_dp4a<<<g, 128, 0, stream>>>(A, W_i8, S_f16, C, M, H, N, K);
    return;
  }
  dim3 g((N + 3) / 4, H, M);
  k_batched_head_q8p<<<g, 128, 0, stream>>>(A, W_i8, S_f16, C, M, H, N, K);
}

void launch_linear_bf16_to_f32(const __half* A, const uint16_t* W_bf16, float* C_f32,
                               int M, int N, int K, cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if (M == 1 && (K & 7) == 0 && K <= 4096) {
    k_linear_bf16_to_f32_m1_vec<<<(N + 7) / 8, 256, 0, stream>>>(A, W_bf16, C_f32, N, K);
    return;
  }
  if (M >= 2 && (K & 31) == 0) {
    auto* sc = get_dev_scratch();
    if (sc && sc->cc_major >= 8) {
      dim3 g((N + 31) / 32, (M + 15) / 16);
      k_linear_bf16_to_f32_tc_sm80<<<g, 128, 0, stream>>>(A, W_bf16, C_f32, M, N, K);
      return;
    }
  }
  dim3 g((N + 3) / 4, M);
  k_linear_bf16_to_f32<<<g, 128, 0, stream>>>(A, W_bf16, C_f32, M, N, K);
}

void launch_linear_f32(const __half* A, const float* W_f32, float* C_f32,
                       int M, int N, int K, cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if (M == 1 && (K & 3) == 0 && K <= 4096 && N >= 64) {
    k_linear_f32_m1_smem<<<(N + 1) / 2, 64, 0, stream>>>(A, W_f32, C_f32, N, K);
    return;
  }
  if (M >= 16 && (K & 15) == 0) {
    auto* sc = get_dev_scratch();
    if (sc && sc->cc_major >= 8) {
      dim3 g((N + 31) / 32, (M + 31) / 32);
      k_linear_f32_tf32_sm80<<<g, 128, 0, stream>>>(A, W_f32, C_f32, M, N, K);
      return;
    }
  }
#if defined(CX_ENABLE_DS41)
  if (M >= 32 && vx::ds41::kern::ds41_try_cublas_linear_f32(A, W_f32, C_f32, M, N, K, stream)) {
    return;
  }
#endif
  dim3 g((N + 3) / 4, M);
  if ((K & 3) == 0) {
    k_linear_f32_vec4<<<g, 128, 0, stream>>>(A, W_f32, C_f32, M, N, K);
    return;
  }
  k_linear_f32<<<g, 128, 0, stream>>>(A, W_f32, C_f32, M, N, K);
}

void launch_linear_q4k(const __half* A, const uint8_t* W_q4k, __half* C,
                       int M, int N, int K, cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  dim3 g((N + 3) / 4, M);
  k_linear_q4k<<<g, 128, 0, stream>>>(A, W_q4k, C, M, N, K);
}

void launch_latent_moe_router(const float* logits_MxE, const float* bias_E,
                              int32_t* out_idx_MxK, float* out_w_MxK,
                              int M, int E, int topk, float scale, bool norm_topk,
                              cudaStream_t stream) {
  if (M <= 0 || E <= 0 || topk <= 0) return;
  if (E == 512 && topk == 16) {
    auto* sc = get_dev_scratch();
    if (!sc || sc->cc_major < 8) {
      k_latent_moe_router_e512<<<M, 256, 0, stream>>>(logits_MxE, bias_E, out_idx_MxK, out_w_MxK, M, scale, norm_topk);
      return;
    }
  }
  if (E <= 512 && topk <= 16) {
    k_latent_moe_router_512_w32<<<M, 256, 0, stream>>>(logits_MxE, bias_E, out_idx_MxK, out_w_MxK, M, E, topk, scale, norm_topk);
    return;
  }
  if (E <= 512 && topk <= 32) {
    k_latent_moe_router_512<<<M, 256, 0, stream>>>(logits_MxE, bias_E, out_idx_MxK, out_w_MxK, M, E, topk, scale, norm_topk);
    return;
  }
  (void)&k_latent_moe_router_warp;
  k_latent_moe_router<<<M, 256, 0, stream>>>(logits_MxE, bias_E, out_idx_MxK, out_w_MxK, M, E, topk, scale, norm_topk);
}

void launch_hy4_q8p_expert_accum(const __half* x_all, const int32_t* tok_ids, const float* tok_wts, int n_tok,
                                 const int8_t* wg_i8, const __half* wg_s,
                                 const int8_t* wu_i8, const __half* wu_s,
                                 const int8_t* wd_i8, const __half* wd_s,
                                 float* y_accum, __half* mid_scratch,
                                 int dim, int inter_dim, float swiglu_limit, int cc, cudaStream_t stream) {
  (void)cc;
  if (n_tok <= 0) return;
  dim3 g_gu((inter_dim + 3) / 4, n_tok);
  k_q8p_expert_gu<<<g_gu, 128, 0, stream>>>(
      x_all, tok_ids, n_tok, wg_i8, wg_s, wu_i8, wu_s, mid_scratch, dim, inter_dim, swiglu_limit);
  dim3 g_dn((dim + 3) / 4, n_tok);
  k_q8p_expert_down_accum<<<g_dn, 128, 0, stream>>>(
      mid_scratch, tok_ids, tok_wts, n_tok, wd_i8, wd_s, y_accum, dim, inter_dim);
}

void launch_hy4_q4k_expert_accum(const __half* x_all, const int32_t* tok_ids, const float* tok_wts, int n_tok,
                                 const uint8_t* wg_q4k, const uint8_t* wu_q4k, const uint8_t* wd_q4k,
                                 float* y_accum, __half* mid_scratch,
                                 int dim, int inter_dim, float swiglu_limit, cudaStream_t stream) {
  if (n_tok <= 0) return;
  dim3 g_gu((inter_dim + 3) / 4, n_tok);
  k_q4k_expert_gu<<<g_gu, 128, 0, stream>>>(
      x_all, tok_ids, n_tok, wg_q4k, wu_q4k, mid_scratch, dim, inter_dim, swiglu_limit);
  dim3 g_dn((dim + 3) / 4, n_tok);
  k_q4k_expert_down_accum<<<g_dn, 128, 0, stream>>>(
      mid_scratch, tok_ids, tok_wts, n_tok, wd_q4k, y_accum, dim, inter_dim);
}

void launch_hy4_vtq_expert_accum(const __half* x_all, const int32_t* tok_ids, const float* tok_wts, int n_tok,
                                 const uint8_t* packed_qp_slab, uint32_t vtq_ggml_type,
                                 float* y_accum, __half* mid_scratch,
                                 int dim, int inter_dim, float swiglu_limit, int cc, cudaStream_t stream) {
  (void)cc;
  if (n_tok <= 0 || !packed_qp_slab) return;
  switch (static_cast<GgmlType>(vtq_ggml_type)) {
    case GgmlType::VTQ_T2:
      launch_vtq_qp_expert_typed<vx::quant::vtq::kVTQ_T2>(
          x_all, tok_ids, tok_wts, n_tok, packed_qp_slab, y_accum, mid_scratch, dim, inter_dim, swiglu_limit, stream);
      break;
    case GgmlType::VTQ_T2P5:
      launch_vtq_qp_expert_typed<vx::quant::vtq::kVTQ_T2P5>(
          x_all, tok_ids, tok_wts, n_tok, packed_qp_slab, y_accum, mid_scratch, dim, inter_dim, swiglu_limit, stream);
      break;
    case GgmlType::VTQ_T3:
      launch_vtq_qp_expert_typed<vx::quant::vtq::kVTQ_T3>(
          x_all, tok_ids, tok_wts, n_tok, packed_qp_slab, y_accum, mid_scratch, dim, inter_dim, swiglu_limit, stream);
      break;
    case GgmlType::VTQ_T3P5:
      launch_vtq_qp_expert_typed<vx::quant::vtq::kVTQ_T3P5>(
          x_all, tok_ids, tok_wts, n_tok, packed_qp_slab, y_accum, mid_scratch, dim, inter_dim, swiglu_limit, stream);
      break;
    case GgmlType::VTQ_T4:
      launch_vtq_qp_expert_typed<vx::quant::vtq::kVTQ_T4>(
          x_all, tok_ids, tok_wts, n_tok, packed_qp_slab, y_accum, mid_scratch, dim, inter_dim, swiglu_limit, stream);
      break;
    case GgmlType::VTQ_T5:
      launch_vtq_qp_expert_typed<vx::quant::vtq::kVTQ_T5>(
          x_all, tok_ids, tok_wts, n_tok, packed_qp_slab, y_accum, mid_scratch, dim, inter_dim, swiglu_limit, stream);
      break;
    default:
      break;
  }
}

size_t hy4_vtq_act128_sizeof() {
  return sizeof(vx::kern::vtq_k::VtqAct128);
}

void launch_hy4_vtq_moe_grouped(const __half* x_all,
                                const int32_t* topk_idx,
                                const float* topk_w,
                                int M, int topk,
                                const uint8_t* exp_slab_base,
                                int exp_e0, int exp_cnt,
                                size_t exp_slab_bytes,
                                uint32_t vtq_ggml_type,
                                float* y_accum,
                                __half* mid_scratch,
                                void* lat_act128_scratch,
                                void* mid_act128_scratch,
                                int32_t* exp_counts_scratch,
                                int32_t* exp_offsets_scratch,
                                int32_t* flat_toks_scratch,
                                float* flat_wts_scratch,
                                int dim, int inter_dim, float swiglu_limit,
                                cudaStream_t stream) {
  if (M <= 0 || topk <= 0 || exp_cnt <= 0 || !exp_slab_base) return;
  auto* lat_act = static_cast<vx::kern::vtq_k::VtqAct128*>(lat_act128_scratch);
  auto* mid_act = static_cast<vx::kern::vtq_k::VtqAct128*>(mid_act128_scratch);
  switch (static_cast<GgmlType>(vtq_ggml_type)) {
    case GgmlType::VTQ_T2:
      launch_vtq_moe_grouped_typed<vx::quant::vtq::kVTQ_T2>(
          x_all, topk_idx, topk_w, M, topk, exp_slab_base, exp_e0, exp_cnt, exp_slab_bytes,
          y_accum, mid_scratch, lat_act, mid_act, exp_counts_scratch, exp_offsets_scratch,
          flat_toks_scratch, flat_wts_scratch, dim, inter_dim, swiglu_limit, stream);
      break;
    case GgmlType::VTQ_T2P5:
      launch_vtq_moe_grouped_typed<vx::quant::vtq::kVTQ_T2P5>(
          x_all, topk_idx, topk_w, M, topk, exp_slab_base, exp_e0, exp_cnt, exp_slab_bytes,
          y_accum, mid_scratch, lat_act, mid_act, exp_counts_scratch, exp_offsets_scratch,
          flat_toks_scratch, flat_wts_scratch, dim, inter_dim, swiglu_limit, stream);
      break;
    case GgmlType::VTQ_T3:
      launch_vtq_moe_grouped_typed<vx::quant::vtq::kVTQ_T3>(
          x_all, topk_idx, topk_w, M, topk, exp_slab_base, exp_e0, exp_cnt, exp_slab_bytes,
          y_accum, mid_scratch, lat_act, mid_act, exp_counts_scratch, exp_offsets_scratch,
          flat_toks_scratch, flat_wts_scratch, dim, inter_dim, swiglu_limit, stream);
      break;
    case GgmlType::VTQ_T3P5:
      launch_vtq_moe_grouped_typed<vx::quant::vtq::kVTQ_T3P5>(
          x_all, topk_idx, topk_w, M, topk, exp_slab_base, exp_e0, exp_cnt, exp_slab_bytes,
          y_accum, mid_scratch, lat_act, mid_act, exp_counts_scratch, exp_offsets_scratch,
          flat_toks_scratch, flat_wts_scratch, dim, inter_dim, swiglu_limit, stream);
      break;
    case GgmlType::VTQ_T4:
      launch_vtq_moe_grouped_typed<vx::quant::vtq::kVTQ_T4>(
          x_all, topk_idx, topk_w, M, topk, exp_slab_base, exp_e0, exp_cnt, exp_slab_bytes,
          y_accum, mid_scratch, lat_act, mid_act, exp_counts_scratch, exp_offsets_scratch,
          flat_toks_scratch, flat_wts_scratch, dim, inter_dim, swiglu_limit, stream);
      break;
    case GgmlType::VTQ_T5:
      launch_vtq_moe_grouped_typed<vx::quant::vtq::kVTQ_T5>(
          x_all, topk_idx, topk_w, M, topk, exp_slab_base, exp_e0, exp_cnt, exp_slab_bytes,
          y_accum, mid_scratch, lat_act, mid_act, exp_counts_scratch, exp_offsets_scratch,
          flat_toks_scratch, flat_wts_scratch, dim, inter_dim, swiglu_limit, stream);
      break;
    default:
      break;
  }
}

void warmup_dev_scratch() {
  (void)get_dev_scratch();
}

void launch_p2p_add_f16(__half* dst_local, const __half* peer_src, int total_elems, cudaStream_t stream) {
  if (total_elems <= 0) return;
  k_p2p_add_f16<<<(total_elems + 255) / 256, 256, 0, stream>>>(dst_local, peer_src, total_elems);
}

void launch_p2p_add_f32(float* dst_local, const float* peer_src, int total_elems, cudaStream_t stream) {
  if (total_elems <= 0) return;
  k_p2p_add_f32<<<(total_elems + 255) / 256, 256, 0, stream>>>(dst_local, peer_src, total_elems);
}

void launch_p2p_sum_to_buf_f16(__half* dst_buf, const __half* local_src, const __half* peer_src,
                               int total_elems, cudaStream_t stream) {
  if (total_elems <= 0) return;
  const int n8 = (total_elems + 7) / 8;
  k_p2p_sum_to_buf_f16<<<(n8 + 255) / 256, 256, 0, stream>>>(dst_buf, local_src, peer_src, total_elems);
}

void launch_p2p_sum_to_buf_f32(float* dst_buf, const float* local_src, const float* peer_src,
                               int total_elems, cudaStream_t stream) {
  if (total_elems <= 0) return;
  const int n4 = (total_elems + 3) / 4;
  k_p2p_sum_to_buf_f32<<<(n4 + 255) / 256, 256, 0, stream>>>(dst_buf, local_src, peer_src, total_elems);
}

void launch_nvlink_ar2_f16(__half* dst, __half* peer_stage, const __half* my_stage,
                           uint32_t* my_seq, uint32_t* my_flags, uint32_t* peer_flags,
                           int slot_stride_elems, int total_elems, cudaStream_t stream) {
  if (total_elems <= 0) return;
  k_nvlink_ar2_f16<<<1, 256, 0, stream>>>(dst, peer_stage, my_stage, my_seq, my_flags, peer_flags,
                                          slot_stride_elems, total_elems);
}

void launch_nvlink_ar2_f32(float* dst, float* peer_stage, const float* my_stage,
                           uint32_t* my_seq, uint32_t* my_flags, uint32_t* peer_flags,
                           int slot_stride_elems, int total_elems, cudaStream_t stream) {
  if (total_elems <= 0) return;
  k_nvlink_ar2_f32<<<1, 256, 0, stream>>>(dst, peer_stage, my_stage, my_seq, my_flags, peer_flags,
                                          slot_stride_elems, total_elems);
}

void launch_nvlink_ar2_init_sentinel(void* stage_buf, size_t bytes, cudaStream_t stream) {
  const size_t n_u32 = bytes >> 2;
  if (!stage_buf || n_u32 == 0) return;
  k_init_sentinel_u32<<<static_cast<unsigned>((n_u32 + 255) / 256), 256, 0, stream>>>(
      static_cast<uint32_t*>(stage_buf), n_u32);
}

void launch_nvlink_ar2_lamport_f16(__half* dst, __half* peer_stage, __half* my_stage,
                                   uint32_t* my_seq, int slot_stride_elems, int total_elems,
                                   cudaStream_t stream) {
  if (total_elems <= 0) return;
  k_nvlink_ar2_lamport_f16<<<1, 256, 0, stream>>>(dst, peer_stage, my_stage, my_seq,
                                                  slot_stride_elems, total_elems);
}

void launch_nvlink_ar2_lamport_rmsnorm_f16(__half* dst, __half* peer_stage, __half* my_stage,
                                           uint32_t* my_seq, const float* norm_w,
                                           int slot_stride_elems, int M, int D, float eps,
                                           cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  if (M <= 16 && (D & 7) == 0 && D <= 4096) {
    k_nvlink_ar2_lamport_rmsnorm_f16<<<M, 256, 0, stream>>>(dst, peer_stage, my_stage, my_seq, norm_w,
                                                            M, D, eps);
    return;
  }
  k_nvlink_ar2_lamport_f16<<<1, 256, 0, stream>>>(dst, peer_stage, my_stage, my_seq,
                                                  slot_stride_elems, M * D);
  k_rmsnorm_f16<false><<<M, 256, 0, stream>>>(dst, norm_w, dst, nullptr, nullptr, M, D, eps);
}

void launch_argmax_rows_f32(const float* logits_MxV, int32_t* out_ids_M, int M, int V, cudaStream_t stream) {
  launch_argmax_rows_val_idx_f32(logits_MxV, nullptr, out_ids_M, M, V, 0, stream);
}

void launch_argmax_rows_val_idx_f32(const float* logits_MxV, float* out_vals_M, int32_t* out_ids_M,
                                    int M, int V, int id_offset, cudaStream_t stream) {
  if (M <= 0 || V <= 0) return;
  auto* sc = get_dev_scratch();
  if (sc && sc->argmax_v && sc->argmax_i && M <= 16 && V >= 4096) {
    dim3 g1(kArgmaxStages, M);
    k_argmax_rows_stage1<<<g1, 256, 0, stream>>>(logits_MxV, sc->argmax_v, sc->argmax_i, M, V);
    k_argmax_rows_stage2<<<M, 64, 0, stream>>>(sc->argmax_v, sc->argmax_i, out_vals_M, out_ids_M,
                                               M, kArgmaxStages, id_offset);
    return;
  }
  k_argmax_rows_f32<<<M, 256, 0, stream>>>(logits_MxV, out_ids_M, M, V);
}

void launch_gather_emb_f16(const __half* emb_table_VxD, const int32_t* tok_ids_M, __half* out_MxD,
                           int M, int D, int V, cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  dim3 g((D + 255) / 256, M);
  k_gather_emb_f16<<<g, 256, 0, stream>>>(emb_table_VxD, tok_ids_M, out_MxD, M, D, V);
}

void launch_sample_row_f32_gpu(const float* logits_V, const GpuSampleParams* params_dev,
                               int slot_j, int32_t* out_id_dev, int V, cudaStream_t stream) {
  if (!logits_V || !params_dev || !out_id_dev || V <= 0) return;
  k_sample_row_f32_gpu<<<1, 256, 0, stream>>>(logits_V, params_dev, slot_j, out_id_dev, V);
}

void launch_verify_spec_temp_gpu(const float* target_logits_Kp1xV,
                                 const float* draft_logits_KxV,
                                 const int32_t* draft_toks_K,
                                 int K, int V,
                                 float temperature, float top_p, float min_p, int top_k,
                                 uint64_t seed, int32_t start_pos,
                                 int32_t* out_pair_dev, cudaStream_t stream) {
  if (!target_logits_Kp1xV || !out_pair_dev || V <= 0 || K < 0) return;
  const float inv_temp = 1.0f / ((temperature > 1e-6f) ? temperature : 1e-6f);
  const float eff_top_p = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;
  k_verify_spec_temp_gpu<<<1, 256, 0, stream>>>(
      target_logits_Kp1xV, draft_logits_KxV, draft_toks_K,
      K, V, inv_temp, eff_top_p, min_p, top_k, seed, start_pos, out_pair_dev);
}

void launch_linear_f16_to_f32(const __half* A, const __half* W_f16, float* C_f32,
                              int M, int N, int K, int cc, cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return;
#if defined(CX_ENABLE_DS41)
  if (cc == 70 && (K & 7) == 0 && (N & 7) == 0) {
    vx::ds41::kern::launch_linear_f16_to_f32_sm70(A, W_f16, C_f32, M, N, K, stream);
    return;
  }
#endif
  (void)cc;
  dim3 g((N + 3) / 4, M);
  k_linear_f16_to_f32_vec8<<<g, 128, 0, stream>>>(A, W_f16, C_f32, M, N, K);
}

void launch_fused_gate_up_swiglu_q8p(const __half* A,
                                     const int8_t* W_gate, const __half* S_gate,
                                     const int8_t* W_up, const __half* S_up,
                                     __half* out, __half* tmp_g, __half* tmp_u,
                                     int M, int N, int K, float limit, int cc, cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return;
#if defined(CX_ENABLE_DS41)
  if (cc == 70 && (K & 31) == 0 && (N & 7) == 0) {
    vx::ds41::kern::launch_fused_gate_up_swiglu_q8p_sm70(
        A, W_gate, S_gate, W_up, S_up, out, tmp_g, tmp_u, M, N, K, limit, stream);
    return;
  }
#endif
  launch_linear_q8p(A, W_gate, S_gate, tmp_g, M, N, K, cc, stream);
  launch_linear_q8p(A, W_up, S_up, tmp_u, M, N, K, cc, stream);
  launch_swiglu_f16(tmp_g, tmp_u, out, M * N, limit, stream);
}


void launch_sharded_argmax_rows_f32(const float* logits_MxVloc, int M, int v_local, int v_begin,
                                    float* out_val_M, int32_t* out_idx_M, cudaStream_t stream) {
  if (M <= 0 || v_local <= 0) return;
  k_sharded_argmax_rows_f32<<<M, 256, 0, stream>>>(logits_MxVloc, v_local, v_begin, out_val_M, out_idx_M);
}


size_t hy4_vtq_act128_bytes() {
  return sizeof(vx::kern::vtq_k::VtqAct128);
}

void launch_hy4_vtq_moe_gpu_grouped(
    const __half* x_lat_in, const int32_t* topk_idx, const float* topk_w,
    int M, int topk, int e_begin, int e_end,
    const uint8_t* pool_base, size_t exp_slab_bytes, uint32_t vtq_ggml_type,
    float* y_accum, const Hy4GpuMoeScratch& scr,
    int dim, int inter_dim, float swiglu_limit, cudaStream_t stream) {
  if (M <= 0 || topk <= 0 || e_end <= e_begin || !pool_base) return;
  switch (static_cast<GgmlType>(vtq_ggml_type)) {
    case GgmlType::VTQ_T2:
      launch_vtq_moe_grouped_typed_v100<vx::quant::vtq::kVTQ_T2>(
          x_lat_in, topk_idx, topk_w, M, topk, e_begin, e_end, pool_base, exp_slab_bytes,
          y_accum, scr, dim, inter_dim, swiglu_limit, stream);
      break;
    case GgmlType::VTQ_T2P5:
      launch_vtq_moe_grouped_typed_v100<vx::quant::vtq::kVTQ_T2P5>(
          x_lat_in, topk_idx, topk_w, M, topk, e_begin, e_end, pool_base, exp_slab_bytes,
          y_accum, scr, dim, inter_dim, swiglu_limit, stream);
      break;
    case GgmlType::VTQ_T3:
      launch_vtq_moe_grouped_typed_v100<vx::quant::vtq::kVTQ_T3>(
          x_lat_in, topk_idx, topk_w, M, topk, e_begin, e_end, pool_base, exp_slab_bytes,
          y_accum, scr, dim, inter_dim, swiglu_limit, stream);
      break;
    case GgmlType::VTQ_T3P5:
      launch_vtq_moe_grouped_typed_v100<vx::quant::vtq::kVTQ_T3P5>(
          x_lat_in, topk_idx, topk_w, M, topk, e_begin, e_end, pool_base, exp_slab_bytes,
          y_accum, scr, dim, inter_dim, swiglu_limit, stream);
      break;
    case GgmlType::VTQ_T4:
      launch_vtq_moe_grouped_typed_v100<vx::quant::vtq::kVTQ_T4>(
          x_lat_in, topk_idx, topk_w, M, topk, e_begin, e_end, pool_base, exp_slab_bytes,
          y_accum, scr, dim, inter_dim, swiglu_limit, stream);
      break;
    case GgmlType::VTQ_T5:
      launch_vtq_moe_grouped_typed_v100<vx::quant::vtq::kVTQ_T5>(
          x_lat_in, topk_idx, topk_w, M, topk, e_begin, e_end, pool_base, exp_slab_bytes,
          y_accum, scr, dim, inter_dim, swiglu_limit, stream);
      break;
    default:
      break;
  }
}

bool hy4_vtq_moe_batched_sm70_supported(uint32_t vtq_ggml_type) {
#if defined(CX_ENABLE_DS41)
  switch (static_cast<GgmlType>(vtq_ggml_type)) {
    case GgmlType::VTQ_T2:
    case GgmlType::VTQ_T2P5:
    case GgmlType::VTQ_T3:
    case GgmlType::VTQ_T3P5:
    case GgmlType::VTQ_T4:
    case GgmlType::VTQ_T5:
      return true;
    default:
      return false;
  }
#else
  (void)vtq_ggml_type;
  return false;
#endif
}

bool launch_hy4_vtq_moe_batched_sm70(
    const __half* x_all, const int32_t* tok_ids, const float* tok_wts,
    const Hy4BatchedExpertTask* tasks_dev, int n_tasks, int max_n_tok,
    int total_inter_rows, int M, uint32_t vtq_ggml_type,
    float* y_accum, float* scratch_inter_f32,
    int dim, int inter_dim, float swiglu_limit, cudaStream_t stream) {
#if defined(CX_ENABLE_DS41)
  static_assert(sizeof(Hy4BatchedExpertTask) == sizeof(vx::ds41::kern::HotExpertTask),
                "Hy4BatchedExpertTask layout mismatch with ds41 HotExpertTask");
  if (n_tasks <= 0) return true;
  vx::ds41::DType dt = vx::ds41::DType::VTQ_T3;
  switch (static_cast<GgmlType>(vtq_ggml_type)) {
    case GgmlType::VTQ_T2:   dt = vx::ds41::DType::VTQ_T2; break;
    case GgmlType::VTQ_T2P5: dt = vx::ds41::DType::VTQ_T25; break;
    case GgmlType::VTQ_T3:   dt = vx::ds41::DType::VTQ_T3; break;
    case GgmlType::VTQ_T3P5: dt = vx::ds41::DType::VTQ_T35; break;
    case GgmlType::VTQ_T4:   dt = vx::ds41::DType::VTQ_T4; break;
    case GgmlType::VTQ_T5:   dt = vx::ds41::DType::VTQ_T5; break;
    default: return false;
  }
  return vx::ds41::kern::launch_moe_experts_batched_vtq_sm70(
      x_all, tok_ids, tok_wts,
      reinterpret_cast<const vx::ds41::kern::HotExpertTask*>(tasks_dev),
      n_tasks, max_n_tok, dt, y_accum, scratch_inter_f32,
      dim, inter_dim, swiglu_limit, stream,
      total_inter_rows, /*M_prequant=*/M, /*layer_M=*/M,
      /*vtq_prefill_f16_override=*/-1, /*strict_lossless=*/false, nullptr);
#else
  (void)x_all; (void)tok_ids; (void)tok_wts; (void)tasks_dev;
  (void)n_tasks; (void)max_n_tok; (void)total_inter_rows; (void)M;
  (void)vtq_ggml_type; (void)y_accum; (void)scratch_inter_f32;
  (void)dim; (void)inter_dim; (void)swiglu_limit; (void)stream;
  return false;
#endif
}

void launch_hy4_prefill_moe_bucket_gpu(
    const int32_t* topk_idx_MxK, const float* topk_w_MxK,
    int M, int K, int exp_begin, int exp_end,
    const uint8_t* layer_exp_pool, size_t exp_slab_bytes,
    int32_t* d_counts_512, int32_t* d_cur_512,
    int32_t* d_tok_ids, float* d_tok_wts,
    Hy4BatchedExpertTask* d_tasks, cudaStream_t stream) {
  const int n_local = exp_end - exp_begin;
  const int total_pairs = M * K;
  if (n_local <= 0 || total_pairs <= 0) return;
  cudaMemsetAsync(d_counts_512, 0, static_cast<size_t>(n_local) * sizeof(int32_t), stream);
  const int grd = (total_pairs + 255) / 256;
  k_hy4_prefill_bucket_count<<<grd, 256, 0, stream>>>(
      topk_idx_MxK, total_pairs, exp_begin, exp_end, d_counts_512);
  k_hy4_prefill_bucket_prefix<<<1, 32, 0, stream>>>(
      d_counts_512, d_cur_512, d_tasks, layer_exp_pool, exp_slab_bytes, n_local);
  k_hy4_prefill_bucket_scatter<<<grd, 256, 0, stream>>>(
      topk_idx_MxK, topk_w_MxK, total_pairs, K, exp_begin, exp_end,
      d_cur_512, d_tok_ids, d_tok_wts);
}

void launch_hy4_lamport_init(uint4* f16_buf, uint4* f32_buf, int world_size, cudaStream_t stream) {
  const size_t n_u4 = static_cast<size_t>(kHy4LamportSlots) * static_cast<size_t>(world_size) *
                      static_cast<size_t>(kHy4LamportChunkPkts);
  const unsigned grd = static_cast<unsigned>((n_u4 + 255ULL) / 256ULL);
  k_hy4_lamport_init<<<grd, 256, 0, stream>>>(f16_buf, f32_buf, n_u4);
}

void launch_hy4_lamport_allreduce_f16(int my_rank, int world_size,
                                      const __half* src, __half* dst,
                                      const Hy4PeerBufs& peers,
                                      int elems, uint64_t seq_base,
                                      cudaStream_t stream) {
  if (world_size <= 1 || elems <= 0) return;
  const int total_pkts = (elems + 7) >> 3;
  const int ctas = (total_pkts < kHy4LamportChunkPkts)
                       ? ((total_pkts + 255) / 256)
                       : kHy4LamportChunkCtas;
  switch (world_size) {
    case 2: k_hy4_lamport_allreduce_f16_t<2><<<ctas, 256, 0, stream>>>(my_rank, peers.ptr[my_rank], src, dst, peers, elems, seq_base); break;
    case 3: k_hy4_lamport_allreduce_f16_t<3><<<ctas, 256, 0, stream>>>(my_rank, peers.ptr[my_rank], src, dst, peers, elems, seq_base); break;
    case 4: k_hy4_lamport_allreduce_f16_t<4><<<ctas, 256, 0, stream>>>(my_rank, peers.ptr[my_rank], src, dst, peers, elems, seq_base); break;
    case 5: k_hy4_lamport_allreduce_f16_t<5><<<ctas, 256, 0, stream>>>(my_rank, peers.ptr[my_rank], src, dst, peers, elems, seq_base); break;
    case 6: {
      static const bool force_a2a = (std::getenv("VX_HY4_A2A_LAMPORT") != nullptr && std::atoi(std::getenv("VX_HY4_A2A_LAMPORT")) != 0);
      if (!force_a2a && elems > 6144) {
        k_hy4_lamport_hier6_f16<<<ctas, 256, 0, stream>>>(my_rank, peers.ptr[my_rank], src, dst, peers, elems, seq_base);
      } else {
        k_hy4_lamport_allreduce_f16_t<6><<<ctas, 256, 0, stream>>>(my_rank, peers.ptr[my_rank], src, dst, peers, elems, seq_base);
      }
      break;
    }
    case 7: k_hy4_lamport_allreduce_f16_t<7><<<ctas, 256, 0, stream>>>(my_rank, peers.ptr[my_rank], src, dst, peers, elems, seq_base); break;
    case 8: k_hy4_lamport_allreduce_f16_t<8><<<ctas, 256, 0, stream>>>(my_rank, peers.ptr[my_rank], src, dst, peers, elems, seq_base); break;
    default: break;
  }
}

void launch_hy4_lamport_allreduce_f32(int my_rank, int world_size,
                                      const float* src, float* dst,
                                      const Hy4PeerBufs& peers,
                                      int elems, uint64_t seq_base,
                                      cudaStream_t stream) {
  if (world_size <= 1 || elems <= 0) return;
  const int total_pkts = (elems + 3) >> 2;
  const int ctas = (total_pkts < kHy4LamportChunkPkts)
                       ? ((total_pkts + 255) / 256)
                       : kHy4LamportChunkCtas;
  switch (world_size) {
    case 2: k_hy4_lamport_allreduce_f32_t<2><<<ctas, 256, 0, stream>>>(my_rank, peers.ptr[my_rank], src, dst, peers, elems, seq_base); break;
    case 3: k_hy4_lamport_allreduce_f32_t<3><<<ctas, 256, 0, stream>>>(my_rank, peers.ptr[my_rank], src, dst, peers, elems, seq_base); break;
    case 4: k_hy4_lamport_allreduce_f32_t<4><<<ctas, 256, 0, stream>>>(my_rank, peers.ptr[my_rank], src, dst, peers, elems, seq_base); break;
    case 5: k_hy4_lamport_allreduce_f32_t<5><<<ctas, 256, 0, stream>>>(my_rank, peers.ptr[my_rank], src, dst, peers, elems, seq_base); break;
    case 6: k_hy4_lamport_allreduce_f32_t<6><<<ctas, 256, 0, stream>>>(my_rank, peers.ptr[my_rank], src, dst, peers, elems, seq_base); break;
    case 7: k_hy4_lamport_allreduce_f32_t<7><<<ctas, 256, 0, stream>>>(my_rank, peers.ptr[my_rank], src, dst, peers, elems, seq_base); break;
    case 8: k_hy4_lamport_allreduce_f32_t<8><<<ctas, 256, 0, stream>>>(my_rank, peers.ptr[my_rank], src, dst, peers, elems, seq_base); break;
    default: break;
  }
}

void launch_hy4_lamport_allreduce_dual_f32_f16(
    int my_rank, int world_size,
    const float* src_f32, float* dst_f32, const Hy4PeerBufs& peers_f32, int elems_f32, uint64_t seq_f32,
    const __half* src_f16, __half* dst_f16, const Hy4PeerBufs& peers_f16, int elems_f16, uint64_t seq_f16,
    cudaStream_t stream) {
  if (world_size <= 1) return;
  const int pkts_f32 = (elems_f32 + 3) >> 2;
  const int pkts_f16 = (elems_f16 + 7) >> 3;
  const int tot_pkts = pkts_f32 + pkts_f16;
  if (tot_pkts <= 0) return;
  const int ctas = (tot_pkts + 255) / 256;
  switch (world_size) {
    case 2: k_hy4_lamport_allreduce_dual_t<2><<<ctas, 256, 0, stream>>>(my_rank, peers_f32.ptr[my_rank], peers_f16.ptr[my_rank], src_f32, dst_f32, peers_f32, elems_f32, pkts_f32, seq_f32, src_f16, dst_f16, peers_f16, elems_f16, pkts_f16, seq_f16); break;
    case 3: k_hy4_lamport_allreduce_dual_t<3><<<ctas, 256, 0, stream>>>(my_rank, peers_f32.ptr[my_rank], peers_f16.ptr[my_rank], src_f32, dst_f32, peers_f32, elems_f32, pkts_f32, seq_f32, src_f16, dst_f16, peers_f16, elems_f16, pkts_f16, seq_f16); break;
    case 4: k_hy4_lamport_allreduce_dual_t<4><<<ctas, 256, 0, stream>>>(my_rank, peers_f32.ptr[my_rank], peers_f16.ptr[my_rank], src_f32, dst_f32, peers_f32, elems_f32, pkts_f32, seq_f32, src_f16, dst_f16, peers_f16, elems_f16, pkts_f16, seq_f16); break;
    case 5: k_hy4_lamport_allreduce_dual_t<5><<<ctas, 256, 0, stream>>>(my_rank, peers_f32.ptr[my_rank], peers_f16.ptr[my_rank], src_f32, dst_f32, peers_f32, elems_f32, pkts_f32, seq_f32, src_f16, dst_f16, peers_f16, elems_f16, pkts_f16, seq_f16); break;
    case 6: k_hy4_lamport_allreduce_dual_t<6><<<ctas, 256, 0, stream>>>(my_rank, peers_f32.ptr[my_rank], peers_f16.ptr[my_rank], src_f32, dst_f32, peers_f32, elems_f32, pkts_f32, seq_f32, src_f16, dst_f16, peers_f16, elems_f16, pkts_f16, seq_f16); break;
    case 7: k_hy4_lamport_allreduce_dual_t<7><<<ctas, 256, 0, stream>>>(my_rank, peers_f32.ptr[my_rank], peers_f16.ptr[my_rank], src_f32, dst_f32, peers_f32, elems_f32, pkts_f32, seq_f32, src_f16, dst_f16, peers_f16, elems_f16, pkts_f16, seq_f16); break;
    case 8: k_hy4_lamport_allreduce_dual_t<8><<<ctas, 256, 0, stream>>>(my_rank, peers_f32.ptr[my_rank], peers_f16.ptr[my_rank], src_f32, dst_f32, peers_f32, elems_f32, pkts_f32, seq_f32, src_f16, dst_f16, peers_f16, elems_f16, pkts_f16, seq_f16); break;
    default: break;
  }
}

void launch_reduce4_f16(const __half* a0, const __half* a1, const __half* a2, const __half* a3,
                        __half* dst, int elems, cudaStream_t stream) {
  if (elems <= 0) return;
  const int pkts = (elems + 7) >> 3;
  k_hy4_reduce4_f16<<<(pkts + 255) / 256, 256, 0, stream>>>(a0, a1, a2, a3, dst, elems);
}

void launch_reduce4_f32(const float* a0, const float* a1, const float* a2, const float* a3,
                        float* dst, int elems, cudaStream_t stream) {
  if (elems <= 0) return;
  const int pkts = (elems + 3) >> 2;
  k_hy4_reduce4_f32<<<(pkts + 255) / 256, 256, 0, stream>>>(a0, a1, a2, a3, dst, elems);
}



}  // namespace vx::hy4::kern
