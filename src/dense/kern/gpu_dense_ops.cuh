#pragma once
// Gemma 4 & Multi-Family Dense Transformer CUDA Operators for AmpereXceed-Dense (sm_86 / sm_80).
//
// Includes:
//   - Fused RMSNorm (standard `w`, Gemma `1 + w` unit offset, and weightless V-norm `w == nullptr`)
//   - Per-head QK-Norm + Standard / Proportional RoPE (p-RoPE, NeoX half-split & classic interleaved)
//   - Circular Ring-Buffer SWA KV Write + Global Unified `K == V` (`V = RMSNorm_noweight(K_raw)`) KV Write
//   - Parallel FlashDecoding Attention supporting:
//       * SWA Circular Ring-Buffer (`sliding_window > 0`, `head_dim <= 256`)
//       * Global Unified `K == V` or Standard GQA (`head_dim <= 512`)
//       * Attention logit softcapping (`cap * tanh(score / cap)`)
//       * Chunked Prefill causal masking AND Speculative Tree Ancestry Masking (`uint32_t tree_mask[M]`)!
//   - Fused GeGLU (`GELU_tanh(g) * u`) / SwiGLU (`SiLU(g) * u`)
//   - Fused 3-Way Hybrid Join (`y_gpu + y_cpu` -> optional Post-Norm -> optional `layer_scalar` -> `+ residual`)
//   - Final Logit Softcap + Fast Device Argmax
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <mutex>

#include "gpu/device_ctx.cuh"
#include "kern/arch_policy.cuh"
#include "model/dense_model.h"
#include "multi/dcp_policy.h"
#include "spec/paged_attn_policy.h"
#include "spec/topk_lse_policy.h"
#if defined(CX_ARCH_PACK_HOPPER)
#include "arch/hopper/hopper_kernels.h"
#include "arch/hopper/hopper_pdl.cuh"
#define AXD_PDL_RESTRICT CX_PDL_RESTRICT
namespace vx::arch::hopper {
void prealloc_hopper_fa3_splitkv_scratch(int dev, cudaStream_t stream);
void release_hopper_fa3_splitkv_scratch(int dev, cudaStream_t stream);
int hopper_compute_paged_decode_gqa_splits(
    int dev,
    bool is_batched,
    bool has_device_prefix_len,
    int n_seqs,
    int prefix_len,
    int n_head,
    int n_head_kv,
    bool is_sliding,
    int sliding_window);
}  // namespace vx::arch::hopper
#else
#define AXD_PDL_RESTRICT __restrict__
#endif

namespace axd::kern::gpu {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
  return v;
}

__device__ __forceinline__ float dev_silu(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float dev_gelu_tanh(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
  return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float dev_relu(float x) {
  return (x > 0.0f) ? x : 0.0f;
}

__device__ __forceinline__ float fast_tanhf(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#else
  return tanhf(x);
#endif
}

inline constexpr int kAxdMaxCudaDevices = 64;

struct AxdGpuDevInfo {
  int cc_major = 7;
  int cc_minor = 0;
  int sms = 28;
  int max_smem = 49152;
  size_t l2_bytes = 6ull << 20;
  bool acc_f32_halved = false;
};

inline AxdGpuDevInfo axd_current_gpu_info(int* out_dev = nullptr, cudaStream_t stream = nullptr) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) dev = 0;
  if (out_dev) *out_dev = dev;
  const auto d = vx::gpu::query_device_exec_info(dev, stream);
  AxdGpuDevInfo info{};
  info.cc_major = d.cc_major;
  info.cc_minor = d.cc_minor;
  info.sms = d.sm_count;
  info.max_smem = (d.optin_smem_bytes >= 49152) ? d.optin_smem_bytes : 49152;
  info.l2_bytes = (d.l2_bytes >= (2ull << 20)) ? d.l2_bytes : (6ull << 20);
  info.acc_f32_halved = d.acc_f32_halved;
  return info;
}

struct AxdSmemAttrCache {
  std::atomic<uint8_t> done[kAxdMaxCudaDevices]{};
};

template <typename KernelT>
inline bool axd_configure_smem_attr(KernelT fn, int dyn_smem_bytes, AxdSmemAttrCache& cache, cudaStream_t stream) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) dev = 0;
  if (dev < kAxdMaxCudaDevices && cache.done[dev].load(std::memory_order_acquire) != 0) return true;
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (stream != nullptr && cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
      cap_st != cudaStreamCaptureStatusNone) {
    return false;
  }
  (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  if (dyn_smem_bytes > 49152) {
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem_bytes) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  } else if (dyn_smem_bytes > 0) {
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem_bytes);
  }
  if (dev < kAxdMaxCudaDevices) cache.done[dev].store(1, std::memory_order_release);
  return true;
}

inline bool axd_hopper_pdl_active(cudaStream_t stream = nullptr) {
#if defined(CX_ARCH_PACK_HOPPER)
  const AxdGpuDevInfo ginfo = axd_current_gpu_info(nullptr, stream);
  return (ginfo.cc_major >= 9) && vx::arch::hopper::hopper_pdl_enabled();
#else
  (void)stream;
  return false;
#endif
}

inline bool axd_hopper_norm_v2_enabled() {
  static const bool kOn = []() {
    const char* e = std::getenv("VX_HOPPER_NORM_V2");
    if (!e || !*e) return true;
    return std::atoi(e) != 0;
  }();
  return kOn;
}

__device__ __forceinline__ void axd_pdl_wait() {
#if defined(CX_ARCH_PACK_HOPPER)
  vx::arch::hopper::pdl_wait();
#endif
}

__device__ __forceinline__ void axd_pdl_launch_dependents() {
#if defined(CX_ARCH_PACK_HOPPER)
  vx::arch::hopper::pdl_launch_dependents();
#endif
}

__device__ __forceinline__ void axd_prefetch_l1(const void* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("prefetch.global.L1 [%0];" :: "l"(p));
#else
  (void)p;
#endif
}

// ---- 1. RMSNorm (`M` rows x `D` cols, with optional zero-copy mapped host mirror `y_mapped` + Hopper PDL) ----
static __global__ void __launch_bounds__(256) k_rmsnorm_rows(
    const float* AXD_PDL_RESTRICT x, int ldx,
    const float* __restrict__ w, int D, float eps, bool add_unit_offset,
    float* AXD_PDL_RESTRICT y, int ldy,
    float* AXD_PDL_RESTRICT y_mapped = nullptr, int ldm = 0,
    __half* AXD_PDL_RESTRICT y_f16 = nullptr) {
  __shared__ float warp_sums[8];
  __shared__ float s_bcast;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* xm = x + static_cast<size_t>(m) * ldx;
  float* ym = y ? (y + static_cast<size_t>(m) * ldy) : nullptr;
  float* mm = y_mapped ? (y_mapped + static_cast<size_t>(m) * ldm) : nullptr;
  __half* hm = y_f16 ? (y_f16 + static_cast<size_t>(m) * D) : nullptr;

  const bool vec4 = ((D & 3) == 0) && ((ldx & 3) == 0) &&
                    (!ym || (ldy & 3) == 0) && (!mm || (ldm & 3) == 0);
  const int D4 = D >> 2;
  const bool reg_cache = vec4 && (D4 <= 2048);
  float4 x_reg[8];
  float sq = 0.0f;
  axd_pdl_wait();
  if (reg_cache) {
    const float4* x4 = reinterpret_cast<const float4*>(xm);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = tid + (k << 8);
      if (i < D4) {
        const float4 v = x4[i];
        x_reg[k] = v;
        sq = __fmaf_rn(v.x, v.x, sq);
        sq = __fmaf_rn(v.y, v.y, sq);
        sq = __fmaf_rn(v.z, v.z, sq);
        sq = __fmaf_rn(v.w, v.w, sq);
      }
    }
  } else if (vec4) {
    const float4* x4 = reinterpret_cast<const float4*>(xm);
    for (int i = tid; i < D4; i += 256) {
      const float4 v = x4[i];
      sq = __fmaf_rn(v.x, v.x, sq);
      sq = __fmaf_rn(v.y, v.y, sq);
      sq = __fmaf_rn(v.z, v.z, sq);
      sq = __fmaf_rn(v.w, v.w, sq);
    }
  } else {
    for (int i = tid; i < D; i += 256) {
      const float v = xm[i];
      sq = __fmaf_rn(v, v, sq);
    }
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) warp_sums[warp] = sq;
  __syncthreads();

  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float inv_rms = s_bcast;
  if (reg_cache) {
    const float4* w4 = w ? reinterpret_cast<const float4*>(w) : nullptr;
    float4* y4 = ym ? reinterpret_cast<float4*>(ym) : nullptr;
    float4* m4 = mm ? reinterpret_cast<float4*>(mm) : nullptr;
    uint2* h4 = hm ? reinterpret_cast<uint2*>(hm) : nullptr;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = tid + (k << 8);
      if (i < D4) {
        const float4 v = x_reg[k];
        float4 o;
        if (w4) {
          const float4 wv = __ldg(w4 + i);
          const float s0 = inv_rms * (add_unit_offset ? (1.0f + wv.x) : wv.x);
          const float s1 = inv_rms * (add_unit_offset ? (1.0f + wv.y) : wv.y);
          const float s2 = inv_rms * (add_unit_offset ? (1.0f + wv.z) : wv.z);
          const float s3 = inv_rms * (add_unit_offset ? (1.0f + wv.w) : wv.w);
          o = make_float4(v.x * s0, v.y * s1, v.z * s2, v.w * s3);
        } else {
          o = make_float4(v.x * inv_rms, v.y * inv_rms, v.z * inv_rms, v.w * inv_rms);
        }
        if (y4) y4[i] = o;
        if (m4) m4[i] = o;
        if (h4) {
          const __half2 h01 = __floats2half2_rn(o.x, o.y);
          const __half2 h23 = __floats2half2_rn(o.z, o.w);
          h4[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                             *reinterpret_cast<const uint32_t*>(&h23));
        }
      }
    }
  } else if (vec4) {
    const float4* x4 = reinterpret_cast<const float4*>(xm);
    const float4* w4 = w ? reinterpret_cast<const float4*>(w) : nullptr;
    float4* y4 = ym ? reinterpret_cast<float4*>(ym) : nullptr;
    float4* m4 = mm ? reinterpret_cast<float4*>(mm) : nullptr;
    uint2* h4 = hm ? reinterpret_cast<uint2*>(hm) : nullptr;
    for (int i = tid; i < D4; i += 256) {
      const float4 v = x4[i];
      float4 o;
      if (w4) {
        const float4 wv = __ldg(w4 + i);
        const float s0 = inv_rms * (add_unit_offset ? (1.0f + wv.x) : wv.x);
        const float s1 = inv_rms * (add_unit_offset ? (1.0f + wv.y) : wv.y);
        const float s2 = inv_rms * (add_unit_offset ? (1.0f + wv.z) : wv.z);
        const float s3 = inv_rms * (add_unit_offset ? (1.0f + wv.w) : wv.w);
        o = make_float4(v.x * s0, v.y * s1, v.z * s2, v.w * s3);
      } else {
        o = make_float4(v.x * inv_rms, v.y * inv_rms, v.z * inv_rms, v.w * inv_rms);
      }
      if (y4) y4[i] = o;
      if (m4) m4[i] = o;
      if (h4) {
        const __half2 h01 = __floats2half2_rn(o.x, o.y);
        const __half2 h23 = __floats2half2_rn(o.z, o.w);
        h4[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                           *reinterpret_cast<const uint32_t*>(&h23));
      }
    }
  } else {
    for (int i = tid; i < D; i += 256) {
      float scale = inv_rms;
      if (w) {
        const float wi = w[i];
        scale *= (add_unit_offset ? (1.0f + wi) : wi);
      }
      const float out_v = xm[i] * scale;
      if (ym) ym[i] = out_v;
      if (mm) mm[i] = out_v;
      if (hm) hm[i] = __float2half_rn(out_v);
    }
  }
  axd_pdl_launch_dependents();
}

inline void launch_rmsnorm_rows(cudaStream_t stream,
                                const float* x, int ldx,
                                const float* w, int D, int M,
                                float eps, bool add_unit_offset,
                                float* y, int ldy,
                                float* y_mapped = nullptr, int ldm = 0,
                                __half* y_f16 = nullptr) {
  if (M <= 0 || D <= 0) return;
#if defined(CX_ARCH_PACK_HOPPER)
  if (axd_hopper_pdl_active(stream)) {
    (void)vx::arch::hopper::launch_kernel_pdl(
        k_rmsnorm_rows, dim3(static_cast<unsigned>(M)), dim3(256u), 0u, stream, true,
        x, ldx, w, D, eps, add_unit_offset, y, ldy, y_mapped, ldm, y_f16);
    return;
  }
#endif
  k_rmsnorm_rows<<<M, 256, 0, stream>>>(
      x, ldx, w, D, eps, add_unit_offset, y, ldy, y_mapped, ldm, y_f16);
}

// ---- 1b. LayerNorm (`(x - mean) * rsqrt(var + eps) * w + b`, for GPT-2 / Falcon / OPT / Phi-2) ----
static __global__ void __launch_bounds__(256) k_layernorm_rows(
    const float* __restrict__ x, int ldx,
    const float* __restrict__ w, const float* __restrict__ b,
    int D, float eps,
    float* __restrict__ y, int ldy,
    float* __restrict__ y_mapped = nullptr, int ldm = 0) {
  __shared__ float warp_sums[8];
  __shared__ float s_mean;
  __shared__ float s_inv_std;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* xm = x + static_cast<size_t>(m) * ldx;
  float* ym = y + static_cast<size_t>(m) * ldy;
  float* mm = y_mapped ? (y_mapped + static_cast<size_t>(m) * ldm) : nullptr;

  float sum = 0.0f;
  for (int i = tid; i < D; i += 256) sum += xm[i];
  sum = warp_reduce_sum(sum);
  if (lane == 0) warp_sums[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) s_mean = tot / static_cast<float>(D);
  }
  __syncthreads();

  const float mean = s_mean;
  float var = 0.0f;
  for (int i = tid; i < D; i += 256) {
    const float d = xm[i] - mean;
    var += d * d;
  }
  var = warp_reduce_sum(var);
  if (lane == 0) warp_sums[warp] = var;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) s_inv_std = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float inv_std = s_inv_std;
  for (int i = tid; i < D; i += 256) {
    float out_v = (xm[i] - mean) * inv_std;
    if (w) out_v *= w[i];
    if (b) out_v += b[i];
    ym[i] = out_v;
    if (mm) mm[i] = out_v;
  }
}

// ---- 1c. Row-wise Bias Add (`y[m, c] += bias[c]`) & Fused QKV Split ----
static __global__ void __launch_bounds__(256) k_add_bias_rows(
    float* __restrict__ y, int ldy, const float* __restrict__ bias, int M, int cols) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int total = M * cols;
  if (idx < total) {
    const int m = idx / cols;
    const int c = idx - m * cols;
    y[static_cast<size_t>(m) * ldy + c] += bias[c];
  }
}

static __global__ void __launch_bounds__(256) k_split_qkv_rows(
    const float* __restrict__ qkv, int M, int q_dim, int kv_dim,
    float* __restrict__ q, float* __restrict__ k, float* __restrict__ v) {
  const int stride = q_dim + 2 * kv_dim;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int total = M * stride;
  if (idx < total) {
    const int m = idx / stride;
    const int c = idx - m * stride;
    const float val = qkv[idx];
    if (c < q_dim) {
      q[static_cast<size_t>(m) * q_dim + c] = val;
    } else if (c < q_dim + kv_dim) {
      k[static_cast<size_t>(m) * kv_dim + (c - q_dim)] = val;
    } else {
      v[static_cast<size_t>(m) * kv_dim + (c - q_dim - kv_dim)] = val;
    }
  }
}

// Exact HuggingFace Llama-3 smoothstep RoPE frequency scaling (`_compute_llama3_parameters`).
// Zero-overhead no-op when `factor <= 1.0f`.
static __device__ __forceinline__ float apply_llama3_rope_scaling(
    float inv_freq, float factor, float low_freq_factor, float high_freq_factor, int orig_ctx) {
  if (factor <= 1.0f || orig_ctx <= 0 || high_freq_factor <= low_freq_factor || inv_freq <= 0.0f) {
    return inv_freq;
  }
  constexpr float kTwoPi = 6.28318530717958647692f;
  const float f_orig = static_cast<float>(orig_ctx);
  const float wavelen = kTwoPi / inv_freq;
  const float low_freq_wavelen = f_orig / low_freq_factor;
  const float high_freq_wavelen = f_orig / high_freq_factor;
  if (wavelen > low_freq_wavelen) {
    return inv_freq / factor;
  }
  if (wavelen >= high_freq_wavelen) {
    const float smooth = (f_orig / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
    return (1.0f - smooth) * (inv_freq / factor) + smooth * inv_freq;
  }
  return inv_freq;
}

// ---- 2. Fused Bias + QK-Norm + V-Norm + RoPE / p-RoPE + SWA Ring / Unified K==V Cache Write ----
// Supports arbitrary head_dim <= 512 (1 warp per head!) and BOTH FP16 (`KV_INT8=false`) and
// symmetric per-head INT8 + FP16 scale (`KV_INT8=true`, cutting KV VRAM & KV GDDR bandwidth by ~2x!).
template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256) k_qkv_prep_and_cache_write(
    float* __restrict__ q,                  // [M, n_head * head_dim] (modified in-place)
    const float* __restrict__ k_raw,        // [M, n_head_kv * head_dim]
    const float* __restrict__ v_raw,        // [M, n_head_kv * head_dim] (nullptr if k_eq_v)
    const float* __restrict__ bq,
    const float* __restrict__ bk,
    const float* __restrict__ bv,
    const float* __restrict__ q_norm_w,     // [head_dim] or nullptr
    const float* __restrict__ k_norm_w,     // [head_dim] or nullptr
    int M, int n_head, int n_head_kv, int head_dim, int rope_dim,
    float rope_base, bool rope_neox, bool rope_proportional, float rms_eps, bool norm_add_unit,
    bool k_eq_v, bool has_v_norm, bool is_sliding, int kv_cap_tokens,
    const int32_t* __restrict__ positions,  // [M] logical sequence position per row
    const int32_t* __restrict__ kv_slots,   // [M] physical slot in cache per row
    void* __restrict__ k_cache_raw,         // `__half*` if !KV_INT8 else `int8_t*`
    void* __restrict__ v_cache_raw,         // `__half*` if !KV_INT8 else `int8_t*`
    __half* __restrict__ k_scale_cache = nullptr,  // [kv_cap_tokens, n_head_kv] when KV_INT8
    __half* __restrict__ v_scale_cache = nullptr,
    float rope_llama3_factor = 1.0f,
    float rope_llama3_low_freq = 1.0f,
    float rope_llama3_high_freq = 4.0f,
    int rope_llama3_orig_ctx = 8192,
    const float* __restrict__ d_rope_inv_freq = nullptr,
    float rope_mscale = 1.0f) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_heads = n_head + n_head_kv;
  const int work_items = M * total_heads;

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < work_items; item += static_cast<int>(gridDim.x) * 8) {
    const int m = item / total_heads;
    const int h_all = item - m * total_heads;
    const int pos = positions[m];
    const int slot = kv_slots ? kv_slots[m] : (is_sliding ? (pos % kv_cap_tokens) : pos);

    if (h_all < n_head) {
      const int h = h_all;
      float* qh = q + (static_cast<size_t>(m) * n_head + h) * head_dim;
      float vals[16];
      const int n_per_lane = (head_dim + 31) >> 5;
      float sq = 0.0f;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        if (d < head_dim) {
          float v = qh[d] + (bq ? bq[h * head_dim + d] : 0.0f);
          vals[u] = v;
          sq += v * v;
        } else {
          vals[u] = 0.0f;
        }
      }
      if (q_norm_w) {
        sq = warp_reduce_sum(sq);
        const float inv = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          if (d < head_dim) {
            const float nw = norm_add_unit ? (1.0f + q_norm_w[d]) : q_norm_w[d];
            vals[u] *= inv * nw;
          }
        }
      }
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        if (d < head_dim) qh[d] = vals[u];
      }
      __syncwarp();
      const int half_rope = rope_dim >> 1;
      const float rope_denom = static_cast<float>(max(1, rope_proportional ? head_dim : rope_dim));
      const int neox_stride = rope_proportional ? (head_dim >> 1) : half_rope;
      const float neg_log2_base = (half_rope > 0 && rope_base > 0.0f) ? (-log2f(rope_base) / rope_denom) : 0.0f;
      for (int pair = lane; pair < half_rope; pair += 32) {
        const float freq = d_rope_inv_freq
            ? d_rope_inv_freq[pair]
            : apply_llama3_rope_scaling(
                  exp2f(static_cast<float>(2 * pair) * neg_log2_base),
                  rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx);
        const float ang = static_cast<float>(pos) * freq;
        float s, c;
        __sincosf(ang, &s, &c);
        c *= rope_mscale;
        s *= rope_mscale;
        const int i0 = rope_neox ? pair : (2 * pair);
        const int i1 = rope_neox ? (pair + neox_stride) : (2 * pair + 1);
        const float x0 = qh[i0], x1 = qh[i1];
        qh[i0] = x0 * c - x1 * s;
        qh[i1] = x1 * c + x0 * s;
      }
    } else {
      const int hkv = h_all - n_head;
      const float* kh_in = k_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim;
      const float* vh_in = (!k_eq_v && v_raw) ? (v_raw + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim) : nullptr;
      const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
      const size_t elem_off = head_idx * head_dim;

      float kvals[16];
      float vvals[16];
      const int n_per_lane = (head_dim + 31) >> 5;
      float sq = 0.0f;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        if (d < head_dim) {
          const float kv = kh_in[d] + (bk ? bk[hkv * head_dim + d] : 0.0f);
          kvals[u] = kv;
          sq += kv * kv;
        } else {
          kvals[u] = 0.0f;
        }
      }
      sq = warp_reduce_sum(sq);
      const float inv_k_rms = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);

      // Compute V (with weightless `v_norm` on ALL Gemma 4 layers or Global K==V!).
      if (k_eq_v) {
        for (int u = 0; u < n_per_lane; ++u) vvals[u] = kvals[u] * inv_k_rms;
      } else if (vh_in) {
        float vsq = 0.0f;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          if (d < head_dim) {
            const float vv = vh_in[d] + (bv ? bv[hkv * head_dim + d] : 0.0f);
            vvals[u] = vv;
            vsq += vv * vv;
          } else {
            vvals[u] = 0.0f;
          }
        }
        if (has_v_norm) {
          vsq = warp_reduce_sum(vsq);
          const float inv_v_rms = rsqrtf(vsq / static_cast<float>(head_dim) + rms_eps);
          for (int u = 0; u < n_per_lane; ++u) vvals[u] *= inv_v_rms;
        }
      } else {
        for (int u = 0; u < n_per_lane; ++u) vvals[u] = 0.0f;
      }

      if constexpr (KV_INT8) {
        int8_t* vh_dst = static_cast<int8_t*>(v_cache_raw) + elem_off;
        float vamax = 0.0f;
        for (int u = 0; u < n_per_lane; ++u) vamax = fmaxf(vamax, fabsf(vvals[u]));
        vamax = warp_reduce_max(vamax);
        if (lane == 0) v_scale_cache[head_idx] = __float2half_rn(vamax / 127.0f);
        const float v_inv = (vamax > 1e-12f) ? (127.0f / vamax) : 0.0f;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          if (d < head_dim) {
            const int qv = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, vvals[u] * v_inv)));
            vh_dst[d] = static_cast<int8_t>(qv);
          }
        }
      } else {
        __half* vh_dst = static_cast<__half*>(v_cache_raw) + elem_off;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          if (d < head_dim) vh_dst[d] = __float2half_rn(vvals[u]);
        }
      }

      if (k_norm_w) {
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          if (d < head_dim) {
            const float nw = norm_add_unit ? (1.0f + k_norm_w[d]) : k_norm_w[d];
            kvals[u] *= inv_k_rms * nw;
          }
        }
      }
      __shared__ float k_smem[8][512];
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        if (d < head_dim) k_smem[warp][d] = kvals[u];
      }
      __syncwarp();
      const int half_rope = rope_dim >> 1;
      const float rope_denom = static_cast<float>(max(1, rope_proportional ? head_dim : rope_dim));
      const int neox_stride = rope_proportional ? (head_dim >> 1) : half_rope;
      const float neg_log2_base = (half_rope > 0 && rope_base > 0.0f) ? (-log2f(rope_base) / rope_denom) : 0.0f;
      for (int pair = lane; pair < half_rope; pair += 32) {
        const float freq = d_rope_inv_freq
            ? d_rope_inv_freq[pair]
            : apply_llama3_rope_scaling(
                  exp2f(static_cast<float>(2 * pair) * neg_log2_base),
                  rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx);
        const float ang = static_cast<float>(pos) * freq;
        float s, c;
        __sincosf(ang, &s, &c);
        c *= rope_mscale;
        s *= rope_mscale;
        const int i0 = rope_neox ? pair : (2 * pair);
        const int i1 = rope_neox ? (pair + neox_stride) : (2 * pair + 1);
        const float x0 = k_smem[warp][i0], x1 = k_smem[warp][i1];
        k_smem[warp][i0] = x0 * c - x1 * s;
        k_smem[warp][i1] = x1 * c + x0 * s;
      }
      __syncwarp();

      if constexpr (KV_INT8) {
        int8_t* kh_dst = static_cast<int8_t*>(k_cache_raw) + elem_off;
        float kamax = 0.0f;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          if (d < head_dim) kamax = fmaxf(kamax, fabsf(k_smem[warp][d]));
        }
        kamax = warp_reduce_max(kamax);
        if (lane == 0) k_scale_cache[head_idx] = __float2half_rn(kamax / 127.0f);
        const float k_inv = (kamax > 1e-12f) ? (127.0f / kamax) : 0.0f;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          if (d < head_dim) {
            const int qk = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, k_smem[warp][d] * k_inv)));
            kh_dst[d] = static_cast<int8_t>(qk);
          }
        }
      } else {
        __half* kh_dst = static_cast<__half*>(k_cache_raw) + elem_off;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          if (d < head_dim) kh_dst[d] = __float2half_rn(k_smem[warp][d]);
        }
      }
    }
  }
}

// Fast Zero-SMEM Register-Only `head_dim == 128` QK-Norm + NeoX RoPE + KV Cache Write (`30` regs, `1.7x` faster!)
// Optional `q_in != q_out` + `ld_q_in`/`ld_kv_in` supports reading directly from a single contiguous `[M, Q+K+V+Gate]`
// prefill GEMM output buffer while writing compact `[M, n_head*128]` prepped Q for FlashPrefill.
template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256) k_qkv_prep_d128_fast(
    const float* AXD_PDL_RESTRICT q_in,
    float* AXD_PDL_RESTRICT q_out,
    const float* AXD_PDL_RESTRICT k_raw,
    const float* AXD_PDL_RESTRICT v_raw,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    int M, int n_head, int n_head_kv, int rope_dim,
    float neg_log2_base_over_denom, float rms_eps, bool norm_add_unit,
    bool is_sliding, int kv_cap_tokens,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    void* AXD_PDL_RESTRICT k_cache_raw,
    void* AXD_PDL_RESTRICT v_cache_raw,
    __half* AXD_PDL_RESTRICT k_scale_cache = nullptr,
    __half* AXD_PDL_RESTRICT v_scale_cache = nullptr,
    int ld_q_in = 0,
    int ld_kv_in = 0,
    float rope_llama3_factor = 1.0f,
    float rope_llama3_low_freq = 1.0f,
    float rope_llama3_high_freq = 4.0f,
    int rope_llama3_orig_ctx = 8192) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_heads = n_head + n_head_kv;
  const int work_items = M * total_heads;
  const size_t q_stride_in = (ld_q_in > 0) ? static_cast<size_t>(ld_q_in) : static_cast<size_t>(n_head) * 128;
  const size_t kv_stride_in = (ld_kv_in > 0) ? static_cast<size_t>(ld_kv_in) : static_cast<size_t>(n_head_kv) * 128;

  // Pre-compute RoPE frequencies & prefetch constant Q/K norm weights BEFORE `pdl_wait()`!
  const float f0 = (rope_dim > 0)
      ? apply_llama3_rope_scaling(
            exp2f(static_cast<float>(2 * lane) * neg_log2_base_over_denom),
            rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx)
      : 0.0f;
  const float f1 = (rope_dim > 0)
      ? apply_llama3_rope_scaling(
            exp2f(static_cast<float>(2 * (lane + 32)) * neg_log2_base_over_denom),
            rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx)
      : 0.0f;
  if (q_norm_w && warp == 0) {
    axd_prefetch_l1(q_norm_w + lane);
    axd_prefetch_l1(q_norm_w + lane + 64);
  }
  if (k_norm_w && warp == 1) {
    axd_prefetch_l1(k_norm_w + lane);
    axd_prefetch_l1(k_norm_w + lane + 64);
  }
  axd_pdl_wait();

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < work_items; item += static_cast<int>(gridDim.x) * 8) {
    const int m = item / total_heads;
    const int h_all = item - m * total_heads;
    const int pos = positions[m];
    const int slot = kv_slots ? kv_slots[m] : (is_sliding ? (pos % kv_cap_tokens) : pos);

    if (h_all < n_head) {
      const float* qh_in = q_in + static_cast<size_t>(m) * q_stride_in + static_cast<size_t>(h_all) * 128;
      float* qh_out = q_out + (static_cast<size_t>(m) * n_head + h_all) * 128;
      float v0 = qh_in[lane], v1 = qh_in[lane + 32], v2 = qh_in[lane + 64], v3 = qh_in[lane + 96];
      if (q_norm_w) {
        float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        sq = warp_reduce_sum(sq);
        const float inv = rsqrtf(sq * (1.0f / 128.0f) + rms_eps);
        const float nw0 = norm_add_unit ? (1.0f + q_norm_w[lane])      : q_norm_w[lane];
        const float nw1 = norm_add_unit ? (1.0f + q_norm_w[lane + 32]) : q_norm_w[lane + 32];
        const float nw2 = norm_add_unit ? (1.0f + q_norm_w[lane + 64]) : q_norm_w[lane + 64];
        const float nw3 = norm_add_unit ? (1.0f + q_norm_w[lane + 96]) : q_norm_w[lane + 96];
        v0 *= inv * nw0; v1 *= inv * nw1; v2 *= inv * nw2; v3 *= inv * nw3;
      }
      if (rope_dim == 128) {
        float s0, c0, s1, c1;
        __sincosf(static_cast<float>(pos) * f0, &s0, &c0);
        __sincosf(static_cast<float>(pos) * f1, &s1, &c1);
        qh_out[lane]      = v0 * c0 - v2 * s0;
        qh_out[lane + 64] = v2 * c0 + v0 * s0;
        qh_out[lane + 32] = v1 * c1 - v3 * s1;
        qh_out[lane + 96] = v3 * c1 + v1 * s1;
      } else {
        qh_out[lane] = v0; qh_out[lane + 32] = v1; qh_out[lane + 64] = v2; qh_out[lane + 96] = v3;
      }
    } else {
      const int hkv = h_all - n_head;
      const float* kh_in = k_raw + static_cast<size_t>(m) * kv_stride_in + static_cast<size_t>(hkv) * 128;
      const float* vh_in = v_raw + static_cast<size_t>(m) * kv_stride_in + static_cast<size_t>(hkv) * 128;
      const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
      const size_t elem_off = head_idx * 128;

      float k0 = kh_in[lane], k1 = kh_in[lane + 32], k2 = kh_in[lane + 64], k3 = kh_in[lane + 96];
      const float v0 = vh_in[lane], v1 = vh_in[lane + 32], v2 = vh_in[lane + 64], v3 = vh_in[lane + 96];

      if constexpr (KV_INT8) {
        float vamax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        vamax = warp_reduce_max(vamax);
        if (lane == 0) v_scale_cache[head_idx] = __float2half_rn(vamax * (1.0f / 127.0f));
        const float v_inv = (vamax > 1e-12f) ? (127.0f / vamax) : 0.0f;
        int8_t* vd = static_cast<int8_t*>(v_cache_raw) + elem_off;
        vd[lane]      = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, v0 * v_inv))));
        vd[lane + 32] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, v1 * v_inv))));
        vd[lane + 64] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, v2 * v_inv))));
        vd[lane + 96] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, v3 * v_inv))));
      } else {
        __half* vd = static_cast<__half*>(v_cache_raw) + elem_off;
        vd[lane]      = __float2half_rn(v0);
        vd[lane + 32] = __float2half_rn(v1);
        vd[lane + 64] = __float2half_rn(v2);
        vd[lane + 96] = __float2half_rn(v3);
      }

      if (k_norm_w) {
        float sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
        sq = warp_reduce_sum(sq);
        const float inv = rsqrtf(sq * (1.0f / 128.0f) + rms_eps);
        const float nw0 = norm_add_unit ? (1.0f + k_norm_w[lane])      : k_norm_w[lane];
        const float nw1 = norm_add_unit ? (1.0f + k_norm_w[lane + 32]) : k_norm_w[lane + 32];
        const float nw2 = norm_add_unit ? (1.0f + k_norm_w[lane + 64]) : k_norm_w[lane + 64];
        const float nw3 = norm_add_unit ? (1.0f + k_norm_w[lane + 96]) : k_norm_w[lane + 96];
        k0 *= inv * nw0; k1 *= inv * nw1; k2 *= inv * nw2; k3 *= inv * nw3;
      }
      if (rope_dim == 128) {
        float s0, c0, s1, c1;
        __sincosf(static_cast<float>(pos) * f0, &s0, &c0);
        __sincosf(static_cast<float>(pos) * f1, &s1, &c1);
        const float rk0 = k0 * c0 - k2 * s0, rk2 = k2 * c0 + k0 * s0;
        const float rk1 = k1 * c1 - k3 * s1, rk3 = k3 * c1 + k1 * s1;
        k0 = rk0; k1 = rk1; k2 = rk2; k3 = rk3;
      }
      if constexpr (KV_INT8) {
        float kamax = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
        kamax = warp_reduce_max(kamax);
        if (lane == 0) k_scale_cache[head_idx] = __float2half_rn(kamax * (1.0f / 127.0f));
        const float k_inv = (kamax > 1e-12f) ? (127.0f / kamax) : 0.0f;
        int8_t* kd = static_cast<int8_t*>(k_cache_raw) + elem_off;
        kd[lane]      = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, k0 * k_inv))));
        kd[lane + 32] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, k1 * k_inv))));
        kd[lane + 64] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, k2 * k_inv))));
        kd[lane + 96] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, k3 * k_inv))));
      } else {
        __half* kd = static_cast<__half*>(k_cache_raw) + elem_off;
        kd[lane]      = __float2half_rn(k0);
        kd[lane + 32] = __float2half_rn(k1);
        kd[lane + 64] = __float2half_rn(k2);
        kd[lane + 96] = __float2half_rn(k3);
      }
    }
  }
  axd_pdl_launch_dependents();
}

// Fast Zero-SMEM Register-Only Gemma 4 Local `head_dim == 256` QK-Norm + V-Norm + NeoX RoPE + KV Write (0 B SMEM!)
template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256) k_qkv_prep_gemma4_d256_fast(
    const float* __restrict__ q_in,
    float* __restrict__ q_out,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    int M, int n_head, int n_head_kv,
    float neg_log2_base_over_256, float rms_eps, bool norm_add_unit,
    bool has_v_norm, bool is_sliding, int kv_cap_tokens,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    void* __restrict__ k_cache_raw,
    void* __restrict__ v_cache_raw,
    __half* __restrict__ k_scale_cache = nullptr,
    __half* __restrict__ v_scale_cache = nullptr,
    int ld_q_in = 0,
    int ld_kv_in = 0) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_heads = n_head + n_head_kv;
  const int work_items = M * total_heads;
  const size_t q_stride_in = (ld_q_in > 0) ? static_cast<size_t>(ld_q_in) : static_cast<size_t>(n_head) * 256;
  const size_t kv_stride_in = (ld_kv_in > 0) ? static_cast<size_t>(ld_kv_in) : static_cast<size_t>(n_head_kv) * 256;

  float freq[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    freq[u] = exp2f(static_cast<float>(2 * (lane + u * 32)) * neg_log2_base_over_256);
  }

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < work_items; item += static_cast<int>(gridDim.x) * 8) {
    const int m = item / total_heads;
    const int h_all = item - m * total_heads;
    const int pos = positions[m];
    const int slot = kv_slots ? kv_slots[m] : (is_sliding ? (pos % kv_cap_tokens) : pos);

    if (h_all < n_head) {
      const float* qh_in = q_in + static_cast<size_t>(m) * q_stride_in + static_cast<size_t>(h_all) * 256;
      float* qh_out = q_out + (static_cast<size_t>(m) * n_head + h_all) * 256;
      float v[8];
      float sq = 0.0f;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const float val = qh_in[lane + u * 32];
        v[u] = val;
        sq += val * val;
      }
      if (q_norm_w) {
        sq = warp_reduce_sum(sq);
        const float inv = rsqrtf(sq * (1.0f / 256.0f) + rms_eps);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const float nw = norm_add_unit ? (1.0f + q_norm_w[lane + u * 32]) : q_norm_w[lane + u * 32];
          v[u] *= inv * nw;
        }
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        float s, c;
        __sincosf(static_cast<float>(pos) * freq[u], &s, &c);
        const float x0 = v[u], x1 = v[u + 4];
        qh_out[lane + u * 32]       = x0 * c - x1 * s;
        qh_out[lane + (u + 4) * 32] = x1 * c + x0 * s;
      }
    } else {
      const int hkv = h_all - n_head;
      const float* kh_in = k_raw + static_cast<size_t>(m) * kv_stride_in + static_cast<size_t>(hkv) * 256;
      const float* vh_in = v_raw + static_cast<size_t>(m) * kv_stride_in + static_cast<size_t>(hkv) * 256;
      const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
      const size_t elem_off = head_idx * 256;

      float vv[8];
      float vsq = 0.0f;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const float val = vh_in[lane + u * 32];
        vv[u] = val;
        vsq += val * val;
      }
      if (has_v_norm) {
        vsq = warp_reduce_sum(vsq);
        const float inv_v = rsqrtf(vsq * (1.0f / 256.0f) + rms_eps);
#pragma unroll
        for (int u = 0; u < 8; ++u) vv[u] *= inv_v;
      }
      if constexpr (KV_INT8) {
        float vamax = 0.0f;
#pragma unroll
        for (int u = 0; u < 8; ++u) vamax = fmaxf(vamax, fabsf(vv[u]));
        vamax = warp_reduce_max(vamax);
        if (lane == 0) v_scale_cache[head_idx] = __float2half_rn(vamax * (1.0f / 127.0f));
        const float v_inv = (vamax > 1e-12f) ? (127.0f / vamax) : 0.0f;
        int8_t* vd = static_cast<int8_t*>(v_cache_raw) + elem_off;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          vd[lane + u * 32] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, vv[u] * v_inv))));
        }
      } else {
        __half* vd = static_cast<__half*>(v_cache_raw) + elem_off;
#pragma unroll
        for (int u = 0; u < 8; ++u) vd[lane + u * 32] = __float2half_rn(vv[u]);
      }

      float kv[8];
      float ksq = 0.0f;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const float val = kh_in[lane + u * 32];
        kv[u] = val;
        ksq += val * val;
      }
      if (k_norm_w) {
        ksq = warp_reduce_sum(ksq);
        const float inv_k = rsqrtf(ksq * (1.0f / 256.0f) + rms_eps);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const float nw = norm_add_unit ? (1.0f + k_norm_w[lane + u * 32]) : k_norm_w[lane + u * 32];
          kv[u] *= inv_k * nw;
        }
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        float s, c;
        __sincosf(static_cast<float>(pos) * freq[u], &s, &c);
        const float x0 = kv[u], x1 = kv[u + 4];
        kv[u]     = x0 * c - x1 * s;
        kv[u + 4] = x1 * c + x0 * s;
      }
      if constexpr (KV_INT8) {
        float kamax = 0.0f;
#pragma unroll
        for (int u = 0; u < 8; ++u) kamax = fmaxf(kamax, fabsf(kv[u]));
        kamax = warp_reduce_max(kamax);
        if (lane == 0) k_scale_cache[head_idx] = __float2half_rn(kamax * (1.0f / 127.0f));
        const float k_inv = (kamax > 1e-12f) ? (127.0f / kamax) : 0.0f;
        int8_t* kd = static_cast<int8_t*>(k_cache_raw) + elem_off;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          kd[lane + u * 32] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, kv[u] * k_inv))));
        }
      } else {
        __half* kd = static_cast<__half*>(k_cache_raw) + elem_off;
#pragma unroll
        for (int u = 0; u < 8; ++u) kd[lane + u * 32] = __float2half_rn(kv[u]);
      }
    }
  }
}

// Fast Zero-SMEM Register-Only Gemma 4 Global `head_dim == 512`, `K == V`, `p-RoPE (rope_dim=128)` Prep + KV Write (0 B SMEM!)
// Only dims [0..63] paired with [256..319] rotate (`2` __sincosf calls/head); V = weightless RMSNorm(K_raw) directly in registers!
template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256) k_qkv_prep_gemma4_d512_keqv_fast(
    const float* __restrict__ q_in,
    float* __restrict__ q_out,
    const float* __restrict__ k_raw,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    int M, int n_head, int n_head_kv,
    float neg_log2_base_over_512, float rms_eps, bool norm_add_unit,
    bool has_v_norm, bool is_sliding, int kv_cap_tokens,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    void* __restrict__ k_cache_raw,
    void* __restrict__ v_cache_raw,
    __half* __restrict__ k_scale_cache = nullptr,
    __half* __restrict__ v_scale_cache = nullptr,
    int ld_q_in = 0,
    int ld_kv_in = 0) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_heads = n_head + n_head_kv;
  const int work_items = M * total_heads;
  const size_t q_stride_in = (ld_q_in > 0) ? static_cast<size_t>(ld_q_in) : static_cast<size_t>(n_head) * 512;
  const size_t kv_stride_in = (ld_kv_in > 0) ? static_cast<size_t>(ld_kv_in) : static_cast<size_t>(n_head_kv) * 512;

  const float f0 = exp2f(static_cast<float>(2 * lane) * neg_log2_base_over_512);
  const float f1 = exp2f(static_cast<float>(2 * (lane + 32)) * neg_log2_base_over_512);

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < work_items; item += static_cast<int>(gridDim.x) * 8) {
    const int m = item / total_heads;
    const int h_all = item - m * total_heads;
    const int pos = positions[m];
    const int slot = kv_slots ? kv_slots[m] : (is_sliding ? (pos % kv_cap_tokens) : pos);

    if (h_all < n_head) {
      const float* qh_in = q_in + static_cast<size_t>(m) * q_stride_in + static_cast<size_t>(h_all) * 512;
      float* qh_out = q_out + (static_cast<size_t>(m) * n_head + h_all) * 512;
      float v[16];
      float sq = 0.0f;
#pragma unroll
      for (int u = 0; u < 16; ++u) {
        const float val = qh_in[lane + u * 32];
        v[u] = val;
        sq += val * val;
      }
      if (q_norm_w) {
        sq = warp_reduce_sum(sq);
        const float inv = rsqrtf(sq * (1.0f / 512.0f) + rms_eps);
#pragma unroll
        for (int u = 0; u < 16; ++u) {
          const float nw = norm_add_unit ? (1.0f + q_norm_w[lane + u * 32]) : q_norm_w[lane + u * 32];
          v[u] *= inv * nw;
        }
      }
      float s0, c0, s1, c1;
      __sincosf(static_cast<float>(pos) * f0, &s0, &c0);
      __sincosf(static_cast<float>(pos) * f1, &s1, &c1);
      const float r0 = v[0] * c0 - v[8] * s0, r8 = v[8] * c0 + v[0] * s0;
      const float r1 = v[1] * c1 - v[9] * s1, r9 = v[9] * c1 + v[1] * s1;
      v[0] = r0; v[8] = r8;
      v[1] = r1; v[9] = r9;
#pragma unroll
      for (int u = 0; u < 16; ++u) qh_out[lane + u * 32] = v[u];
    } else {
      const int hkv = h_all - n_head;
      const float* kh_in = k_raw + static_cast<size_t>(m) * kv_stride_in + static_cast<size_t>(hkv) * 512;
      const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
      const size_t elem_off = head_idx * 512;

      float kv[16];
      float ksq = 0.0f;
#pragma unroll
      for (int u = 0; u < 16; ++u) {
        const float val = kh_in[lane + u * 32];
        kv[u] = val;
        ksq += val * val;
      }
      ksq = warp_reduce_sum(ksq);
      const float inv_k = rsqrtf(ksq * (1.0f / 512.0f) + rms_eps);
      const float v_mult = has_v_norm ? inv_k : 1.0f;

      // Write V = (has_v_norm ? weightless RMSNorm(K_raw) : K_raw) directly from registers!
      if constexpr (KV_INT8) {
        float vamax = 0.0f;
#pragma unroll
        for (int u = 0; u < 16; ++u) vamax = fmaxf(vamax, fabsf(kv[u] * v_mult));
        vamax = warp_reduce_max(vamax);
        if (lane == 0) v_scale_cache[head_idx] = __float2half_rn(vamax * (1.0f / 127.0f));
        const float v_inv = (vamax > 1e-12f) ? (127.0f / vamax) : 0.0f;
        int8_t* vd = static_cast<int8_t*>(v_cache_raw) + elem_off;
#pragma unroll
        for (int u = 0; u < 16; ++u) {
          vd[lane + u * 32] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, (kv[u] * v_mult) * v_inv))));
        }
      } else {
        __half* vd = static_cast<__half*>(v_cache_raw) + elem_off;
#pragma unroll
        for (int u = 0; u < 16; ++u) vd[lane + u * 32] = __float2half_rn(kv[u] * v_mult);
      }

      if (k_norm_w) {
#pragma unroll
        for (int u = 0; u < 16; ++u) {
          const float nw = norm_add_unit ? (1.0f + k_norm_w[lane + u * 32]) : k_norm_w[lane + u * 32];
          kv[u] *= inv_k * nw;
        }
      }
      float s0, c0, s1, c1;
      __sincosf(static_cast<float>(pos) * f0, &s0, &c0);
      __sincosf(static_cast<float>(pos) * f1, &s1, &c1);
      const float r0 = kv[0] * c0 - kv[8] * s0, r8 = kv[8] * c0 + kv[0] * s0;
      const float r1 = kv[1] * c1 - kv[9] * s1, r9 = kv[9] * c1 + kv[1] * s1;
      kv[0] = r0; kv[8] = r8;
      kv[1] = r1; kv[9] = r9;

      if constexpr (KV_INT8) {
        float kamax = 0.0f;
#pragma unroll
        for (int u = 0; u < 16; ++u) kamax = fmaxf(kamax, fabsf(kv[u]));
        kamax = warp_reduce_max(kamax);
        if (lane == 0) k_scale_cache[head_idx] = __float2half_rn(kamax * (1.0f / 127.0f));
        const float k_inv = (kamax > 1e-12f) ? (127.0f / kamax) : 0.0f;
        int8_t* kd = static_cast<int8_t*>(k_cache_raw) + elem_off;
#pragma unroll
        for (int u = 0; u < 16; ++u) {
          kd[lane + u * 32] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, kv[u] * k_inv))));
        }
      } else {
        __half* kd = static_cast<__half*>(k_cache_raw) + elem_off;
#pragma unroll
        for (int u = 0; u < 16; ++u) kd[lane + u * 32] = __float2half_rn(kv[u]);
      }
    }
  }
}

template <bool KV_INT8 = false>
inline void launch_qkv_prep_and_cache_write(
    cudaStream_t stream, int prep_grid,
    float* q, const float* k_raw, const float* v_raw,
    const float* bq, const float* bk, const float* bv,
    const float* q_norm_w, const float* k_norm_w,
    int M, int n_head, int n_head_kv, int head_dim, int rope_dim,
    float rope_base, bool rope_neox, bool rope_proportional, float rms_eps, bool norm_add_unit,
    bool k_eq_v, bool has_v_norm, bool is_sliding, int kv_cap_tokens,
    const int32_t* positions, const int32_t* kv_slots,
    void* k_cache_raw, void* v_cache_raw,
    __half* k_scale_cache = nullptr, __half* v_scale_cache = nullptr,
    const float* q_in_override = nullptr, int ld_q_in = 0, int ld_kv_in = 0,
    float rope_llama3_factor = 1.0f, float rope_llama3_low_freq = 1.0f,
    float rope_llama3_high_freq = 4.0f, int rope_llama3_orig_ctx = 8192,
    const float* d_rope_inv_freq = nullptr, float rope_mscale = 1.0f) {
  if (head_dim == 128 && (rope_dim == 0 || rope_dim == 128) && rope_neox && !rope_proportional &&
      !bq && !bk && !bv && !k_eq_v && !has_v_norm && v_raw != nullptr &&
      d_rope_inv_freq == nullptr && rope_mscale == 1.0f) {
    const float neg_log2 = (rope_dim > 0 && rope_base > 0.0f) ? (-std::log2(rope_base) / 128.0f) : 0.0f;
#if defined(CX_ARCH_PACK_HOPPER)
    if (axd_hopper_pdl_active(stream)) {
      (void)vx::arch::hopper::launch_kernel_pdl(
          k_qkv_prep_d128_fast<KV_INT8>, dim3(static_cast<unsigned>(prep_grid)), dim3(256u), 0u, stream, true,
          q_in_override ? q_in_override : q, q, k_raw, v_raw, q_norm_w, k_norm_w, M, n_head, n_head_kv, rope_dim,
          neg_log2, rms_eps, norm_add_unit, is_sliding, kv_cap_tokens,
          positions, kv_slots, k_cache_raw, v_cache_raw, k_scale_cache, v_scale_cache,
          ld_q_in, ld_kv_in, rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx);
      return;
    }
#endif
    k_qkv_prep_d128_fast<KV_INT8><<<prep_grid, 256, 0, stream>>>(
        q_in_override ? q_in_override : q, q, k_raw, v_raw, q_norm_w, k_norm_w, M, n_head, n_head_kv, rope_dim,
        neg_log2, rms_eps, norm_add_unit, is_sliding, kv_cap_tokens,
        positions, kv_slots, k_cache_raw, v_cache_raw, k_scale_cache, v_scale_cache,
        ld_q_in, ld_kv_in, rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx);
    return;
  }
  const bool no_custom_rope = (d_rope_inv_freq == nullptr && rope_mscale == 1.0f && rope_llama3_factor == 1.0f);
  if (head_dim == 256 && rope_dim == 256 && rope_base > 0.0f && rope_neox && !rope_proportional &&
      no_custom_rope && !bq && !bk && !bv && !k_eq_v && v_raw != nullptr) {
    const float neg_log2 = -std::log2(rope_base) / 256.0f;
    k_qkv_prep_gemma4_d256_fast<KV_INT8><<<prep_grid, 256, 0, stream>>>(
        q_in_override ? q_in_override : q, q, k_raw, v_raw, q_norm_w, k_norm_w, M, n_head, n_head_kv,
        neg_log2, rms_eps, norm_add_unit, has_v_norm, is_sliding, kv_cap_tokens,
        positions, kv_slots, k_cache_raw, v_cache_raw, k_scale_cache, v_scale_cache,
        ld_q_in, ld_kv_in);
    return;
  }
  if (head_dim == 512 && rope_dim == 128 && rope_base > 0.0f && rope_neox && rope_proportional &&
      no_custom_rope && !bq && !bk && !bv && k_eq_v) {
    const float neg_log2 = -std::log2(rope_base) / 512.0f;
    k_qkv_prep_gemma4_d512_keqv_fast<KV_INT8><<<prep_grid, 256, 0, stream>>>(
        q_in_override ? q_in_override : q, q, k_raw, q_norm_w, k_norm_w, M, n_head, n_head_kv,
        neg_log2, rms_eps, norm_add_unit, has_v_norm, is_sliding, kv_cap_tokens,
        positions, kv_slots, k_cache_raw, v_cache_raw, k_scale_cache, v_scale_cache,
        ld_q_in, ld_kv_in);
    return;
  }
  k_qkv_prep_and_cache_write<KV_INT8><<<prep_grid, 256, 0, stream>>>(
      q, k_raw, v_raw, bq, bk, bv, q_norm_w, k_norm_w,
      M, n_head, n_head_kv, head_dim, rope_dim,
      rope_base, rope_neox, rope_proportional, rms_eps, norm_add_unit,
      k_eq_v, has_v_norm, is_sliding, kv_cap_tokens,
      positions, kv_slots, k_cache_raw, v_cache_raw, k_scale_cache, v_scale_cache,
      rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx,
      d_rope_inv_freq, rope_mscale);
}

// Multi-Sequence Batched FlashAttention descriptor (Continuous Batching: Pure AR + Batched SpecDecode + Batched Prefill)
struct BatchSeqDesc {
  int32_t tok_offset;   // Start row in flat batch [0 .. total_M)
  int32_t tok_count;    // Number of tokens for this sequence in this batch
  int32_t kv_base;      // Physical KV row base for this slot (slot_id * slot_stride)
  int32_t prefix_len;   // Committed logical length of this slot BEFORE this step
};

// Fast Specialized `head_dim == 128` Online-Softmax Multi-Warp FlashDecoding (`4.7 KiB` SMEM vs `18.5 KiB`,
// `o_acc[4]` vs `o_acc[16]`, `__expf` Volta SFU, ZERO integer `%` inside KV loop -> 2-3x faster Decode/Tree Attention!):
template <bool KV_INT8 = false, bool IS_BATCH = false, bool ORDERED_TREE = false, bool LINEAR_PREFIX = false>
static __global__ void __launch_bounds__(256) k_flash_tree_attention_d128(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ prefix_len_ptr = nullptr,
    const int32_t* __restrict__ block_table = nullptr,
    const int32_t* __restrict__ vision_block_id = nullptr,
    const BatchSeqDesc* __restrict__ seqs = nullptr,
    const int32_t* __restrict__ tok_seq_id = nullptr,
    int block_table_stride = 0) {
  constexpr int kWarps = 8;
  __shared__ alignas(16) float s_q[128];
  __shared__ alignas(16) int8_t s_q_i8[128];
  __shared__ float s_q_scale;
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ float s_out[kWarps][128];

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;

  const float* q_src = q + (static_cast<size_t>(m) * n_head + h) * 128;
  if (tid < 128) s_q[tid] = __ldg(q_src + tid);
  __syncthreads();

  if constexpr (KV_INT8) {
    if (warp == 0) {
      float qmax = 0.0f;
#pragma unroll
      for (int u = 0; u < 4; ++u) qmax = fmaxf(qmax, fabsf(s_q[u * 32 + lane]));
      qmax = warp_reduce_max(qmax);
      if (lane == 0) s_q_scale = (qmax > 1e-12f) ? (qmax * (1.0f / 127.0f)) : 0.0f;
      const float q_inv = (qmax > 1e-12f) ? (127.0f / qmax) : 0.0f;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int d = u * 32 + lane;
        const int qi = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, s_q[d] * q_inv)));
        s_q_i8[d] = static_cast<int8_t>(qi);
      }
    }
    __syncthreads();
  }

  const int eff_prefix_len = (!IS_BATCH && prefix_len_ptr) ? prefix_len_ptr[0] : prefix_len;
  const BatchSeqDesc sd = IS_BATCH ? seqs[tok_seq_id[m]] : BatchSeqDesc{0, M, 0, eff_prefix_len};
  const int m_local = IS_BATCH ? (m - sd.tok_offset) : m;
  const int pos_m = positions ? positions[m] : (sd.prefix_len + m_local);
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  // For linear prefill the entire slice is already in KV. Assign prior
  // positions to the same warps regardless of how much prefix was cached.
  const int hist_end = LINEAR_PREFIX ? pos_m : min(sd.prefix_len, pos_m + 1);

  int32_t qp = 0;
  float q_reg[4];
  float q_attn_scale = attn_scale;
  if constexpr (KV_INT8) {
    q_attn_scale = s_q_scale * attn_scale;
    qp = reinterpret_cast<const int32_t*>(s_q_i8)[lane];
  } else {
#pragma unroll
    for (int u = 0; u < 4; ++u) q_reg[u] = s_q[u * 32 + lane];
  }

  float o_acc[4] = {0.f, 0.f, 0.f, 0.f};
  float m_max = -1e30f;
  float l_sum = 0.0f;

  auto attend_slot = [&](int slot) {
    const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
    const size_t elem_off = head_idx * 128;
    float dot = 0.0f;
    if constexpr (KV_INT8) {
      const int8_t* kh = static_cast<const int8_t*>(k_cache_raw) + elem_off;
      const int8_t* vh = static_cast<const int8_t*>(v_cache_raw) + elem_off;
      const int32_t kw = __ldg(reinterpret_cast<const int32_t*>(kh) + lane);
      int32_t qk_i32 = __dp4a(qp, kw, 0);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) qk_i32 += __shfl_xor_sync(0xFFFFFFFFu, qk_i32, off);
      dot = static_cast<float>(qk_i32) * (__half2float(__ldg(&k_scale_cache[head_idx])) * q_attn_scale);
      if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);

      const float m_new = fmaxf(m_max, dot);
      const float alpha = __expf(m_max - m_new);
      const float beta = __expf(dot - m_new);
      const float beta_vs = beta * __half2float(__ldg(&v_scale_cache[head_idx]));
      l_sum = l_sum * alpha + beta;

      const int32_t vw = __ldg(reinterpret_cast<const int32_t*>(vh) + lane);
      const char4 vb = *reinterpret_cast<const char4*>(&vw);
      o_acc[0] = __fmaf_rn(beta_vs, static_cast<float>(vb.x), o_acc[0] * alpha);
      o_acc[1] = __fmaf_rn(beta_vs, static_cast<float>(vb.y), o_acc[1] * alpha);
      o_acc[2] = __fmaf_rn(beta_vs, static_cast<float>(vb.z), o_acc[2] * alpha);
      o_acc[3] = __fmaf_rn(beta_vs, static_cast<float>(vb.w), o_acc[3] * alpha);
      m_max = m_new;
    } else {
      const __half* kh = static_cast<const __half*>(k_cache_raw) + elem_off;
      const __half* vh = static_cast<const __half*>(v_cache_raw) + elem_off;
#pragma unroll
      for (int u = 0; u < 4; ++u) dot = __fmaf_rn(q_reg[u], __half2float(__ldg(kh + u * 32 + lane)), dot);
      dot = warp_reduce_sum(dot) * attn_scale;
      if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);

      const float m_new = fmaxf(m_max, dot);
      const float alpha = __expf(m_max - m_new);
      const float beta = __expf(dot - m_new);
      l_sum = l_sum * alpha + beta;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        o_acc[u] = __fmaf_rn(beta, __half2float(__ldg(vh + u * 32 + lane)), o_acc[u] * alpha);
      }
      m_max = m_new;
    }
  };

  const int ring_mod = kv_ring_cap;
  const bool use_bt = (block_table != nullptr) && (!IS_BATCH || block_table_stride > 0);
  const int32_t* bt_row = use_bt ? (IS_BATCH ? (block_table + sd.kv_base * block_table_stride) : block_table) : nullptr;
  if (bt_row != nullptr) {
    for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
      const int bid = bt_row[t >> 4];
      if (bid >= 0) attend_slot((bid << 4) + (t & 15));
    }
  } else if (hist_begin + warp < hist_end) {
    int rel = is_sliding ? ((hist_begin + warp) % ring_mod) : (hist_begin + warp);
    for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
      attend_slot(sd.kv_base + rel);
      rel += kWarps;
      if (is_sliding && rel >= ring_mod) rel -= ring_mod;
    }
  }

  if constexpr (LINEAR_PREFIX) {
    if (warp == 0) {
      if (kv_slots) {
        attend_slot(kv_slots[m]);
      } else if (bt_row) {
        const int bid = bt_row[pos_m >> 4];
        if (bid >= 0) attend_slot((bid << 4) + (pos_m & 15));
      } else {
        attend_slot(sd.kv_base + (is_sliding ? pos_m % ring_mod : pos_m));
      }
    }
  } else if constexpr (ORDERED_TREE) {
    // Match M=1 online softmax: ancestors continue the history stripes, then warp 0
    // handles self. Logical positions, not scratch slots, determine the SWA stripe.
    // One lane per local node. Parents precede children, so low bits come first.
    const int pos = lane < sd.tok_count ? positions[sd.tok_offset + lane] : -1;
    const int owner = lane == m_local ? 0 : ((pos - hist_begin) & (kWarps - 1));
    uint32_t pending = tree_mask[m] & __ballot_sync(0xffffffffu, pos >= min_pos && warp == owner);
    while (pending) {
      const int j = __ffs(pending) - 1;
      pending &= pending - 1u;
      attend_slot(kv_slots[sd.tok_offset + j]);
    }
  } else {
    const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
    for (int j = warp; j < sd.tok_count; j += kWarps) {
      const bool visible = tree_mask ? (((mask_m >> j) & 1u) != 0u) : (j <= m_local);
      const int pj = positions ? positions[sd.tok_offset + j] : (sd.prefix_len + j);
      if (visible && pj >= min_pos) {
        int slot;
        if (kv_slots) {
          slot = kv_slots[sd.tok_offset + j];
        } else if (bt_row) {
          const int bid = bt_row[pj >> 4];
          if (bid < 0) continue;
          slot = (bid << 4) + (pj & 15);
        } else {
          slot = IS_BATCH ? (sd.kv_base + (is_sliding ? (pj % ring_mod) : pj))
                          : (is_sliding ? ((eff_prefix_len + j) % ring_mod) : (eff_prefix_len + j));
        }
        attend_slot(slot);
      }
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
  if constexpr (KV_INT8) {
#pragma unroll
    for (int u = 0; u < 4; ++u) s_out[warp][lane * 4 + u] = o_acc[u];
  } else {
#pragma unroll
    for (int u = 0; u < 4; ++u) s_out[warp][u * 32 + lane] = o_acc[u];
  }
  __syncthreads();

  if (warp == 0) {
    float g_max = -1e30f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
    }
    float g_sum = 0.0f;
    float w_scale[kWarps];
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      w_scale[w] = (s_sum[w] > 0.0f) ? __expf(s_max[w] - g_max) : 0.0f;
      g_sum += s_sum[w] * w_scale[w];
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float* dst = attn_out + (static_cast<size_t>(m) * n_head + h) * 128;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int d = u * 32 + lane;
      float val = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) val = __fmaf_rn(s_out[w][d], w_scale[w], val);
      dst[d] = val * inv_sum;
    }
  }
}

// ---- 3. Online-Softmax Multi-Warp FlashDecoding with SWA Ring + Speculative Tree Ancestry Mask ----
template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256) k_flash_tree_attention(
    const float* __restrict__ q,            // [M, n_head * head_dim]
    const void* __restrict__ k_cache_raw,   // [kv_cap, n_head_kv, head_dim] (`__half` or `int8_t`)
    const void* __restrict__ v_cache_raw,   // [kv_cap, n_head_kv, head_dim] (`__half` or `int8_t`)
    int M, int prefix_len,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ prefix_len_ptr = nullptr,
    const int32_t* __restrict__ block_table = nullptr,
    const int32_t* __restrict__ vision_block_id = nullptr) {
  constexpr int kWarps = 8;
  __shared__ alignas(16) float s_q[512];
  __shared__ alignas(16) int8_t s_q_i8[512];
  __shared__ float s_q_scale;
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ float s_out[kWarps][512];

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;

  const float* q_src = q + (static_cast<size_t>(m) * n_head + h) * head_dim;
  for (int d = tid; d < head_dim; d += 256) s_q[d] = q_src[d];
  __syncthreads();

  if constexpr (KV_INT8) {
    if (warp == 0) {
      float qmax = 0.0f;
      for (int d = lane; d < head_dim; d += 32) qmax = fmaxf(qmax, fabsf(s_q[d]));
      qmax = warp_reduce_max(qmax);
      if (lane == 0) s_q_scale = (qmax > 1e-12f) ? (qmax / 127.0f) : 0.0f;
      const float q_inv = (qmax > 1e-12f) ? (127.0f / qmax) : 0.0f;
      for (int d = lane; d < head_dim; d += 32) {
        const int qi = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, s_q[d] * q_inv)));
        s_q_i8[d] = static_cast<int8_t>(qi);
      }
    }
    __syncthreads();
  }

  const int eff_prefix_len = prefix_len_ptr ? prefix_len_ptr[0] : prefix_len;
  const int pos_m = positions ? positions[m] : (eff_prefix_len + m);
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(eff_prefix_len, pos_m + 1);

  const int n_per_lane = (head_dim + 31) >> 5;
  const bool vec_dp4a = KV_INT8 && (head_dim == 128 || head_dim == 256 || head_dim == 512);
  int4 qp4 = make_int4(0, 0, 0, 0);
  float q_attn_scale = attn_scale;
  if constexpr (KV_INT8) {
    q_attn_scale = s_q_scale * attn_scale;
    if (head_dim == 512) {
      qp4 = reinterpret_cast<const int4*>(s_q_i8)[lane];
    } else if (head_dim == 256) {
      const int2 qp2 = reinterpret_cast<const int2*>(s_q_i8)[lane];
      qp4.x = qp2.x;
      qp4.y = qp2.y;
    } else if (head_dim == 128) {
      qp4.x = reinterpret_cast<const int32_t*>(s_q_i8)[lane];
    }
  }

  float o_acc[16] = {};
  float m_max = -1e30f;
  float l_sum = 0.0f;

  auto attend_slot = [&](int slot) {
    const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
    const size_t elem_off = head_idx * head_dim;
    float dot = 0.0f;
    if constexpr (KV_INT8) {
      const int8_t* kh = static_cast<const int8_t*>(k_cache_raw) + elem_off;
      const int8_t* vh = static_cast<const int8_t*>(v_cache_raw) + elem_off;
      if (vec_dp4a) {
        int32_t qk_i32 = 0;
        if (head_dim == 512) {
          const int4 kw = reinterpret_cast<const int4*>(kh)[lane];
          qk_i32 = __dp4a(qp4.x, kw.x, 0);
          qk_i32 = __dp4a(qp4.y, kw.y, qk_i32);
          qk_i32 = __dp4a(qp4.z, kw.z, qk_i32);
          qk_i32 = __dp4a(qp4.w, kw.w, qk_i32);
        } else if (head_dim == 256) {
          const int2 kw = reinterpret_cast<const int2*>(kh)[lane];
          qk_i32 = __dp4a(qp4.x, kw.x, 0);
          qk_i32 = __dp4a(qp4.y, kw.y, qk_i32);
        } else {
          const int32_t kw = reinterpret_cast<const int32_t*>(kh)[lane];
          qk_i32 = __dp4a(qp4.x, kw, 0);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          qk_i32 += __shfl_xor_sync(0xFFFFFFFFu, qk_i32, off);
        }
        dot = static_cast<float>(qk_i32) * (__half2float(k_scale_cache[head_idx]) * q_attn_scale);
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);

        const float m_new = fmaxf(m_max, dot);
        const float alpha = expf(m_max - m_new);
        const float beta = expf(dot - m_new);
        const float beta_vs = beta * __half2float(v_scale_cache[head_idx]);
        l_sum = l_sum * alpha + beta;

        auto acc_v32 = [&](int base, int32_t vw) {
          const char4 vb = *reinterpret_cast<const char4*>(&vw);
          o_acc[base + 0] = o_acc[base + 0] * alpha + beta_vs * static_cast<float>(vb.x);
          o_acc[base + 1] = o_acc[base + 1] * alpha + beta_vs * static_cast<float>(vb.y);
          o_acc[base + 2] = o_acc[base + 2] * alpha + beta_vs * static_cast<float>(vb.z);
          o_acc[base + 3] = o_acc[base + 3] * alpha + beta_vs * static_cast<float>(vb.w);
        };
        if (head_dim == 512) {
          const int4 vw = reinterpret_cast<const int4*>(vh)[lane];
          acc_v32(0, vw.x);
          acc_v32(4, vw.y);
          acc_v32(8, vw.z);
          acc_v32(12, vw.w);
        } else if (head_dim == 256) {
          const int2 vw = reinterpret_cast<const int2*>(vh)[lane];
          acc_v32(0, vw.x);
          acc_v32(4, vw.y);
        } else {
          const int32_t vw = reinterpret_cast<const int32_t*>(vh)[lane];
          acc_v32(0, vw);
        }
        m_max = m_new;
      } else {
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          if (d < head_dim) dot += s_q[d] * static_cast<float>(kh[d]);
        }
        dot = warp_reduce_sum(dot) * (__half2float(k_scale_cache[head_idx]) * attn_scale);
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);

        const float m_new = fmaxf(m_max, dot);
        const float alpha = expf(m_max - m_new);
        const float beta = expf(dot - m_new);
        const float beta_vs = beta * __half2float(v_scale_cache[head_idx]);
        l_sum = l_sum * alpha + beta;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          if (d < head_dim) o_acc[u] = o_acc[u] * alpha + beta_vs * static_cast<float>(vh[d]);
        }
        m_max = m_new;
      }
    } else {
      const __half* kh = static_cast<const __half*>(k_cache_raw) + elem_off;
      const __half* vh = static_cast<const __half*>(v_cache_raw) + elem_off;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        if (d < head_dim) dot += s_q[d] * __half2float(kh[d]);
      }
      dot = warp_reduce_sum(dot) * attn_scale;
      if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);

      const float m_new = fmaxf(m_max, dot);
      const float alpha = expf(m_max - m_new);
      const float beta = expf(dot - m_new);
      l_sum = l_sum * alpha + beta;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        if (d < head_dim) o_acc[u] = o_acc[u] * alpha + beta * __half2float(vh[d]);
      }
      m_max = m_new;
    }
  };

  // 1) Attend to committed prefix history `[hist_begin, hist_end)`.
  // Caution with SWA ring buffer: during speculative window M, slots for window rows are placed in dedicated
  // scratch slots `[sliding_window .. sliding_window + M)` when `is_sliding`, so committed history `[hist_begin, hist_end)`
  // at `t % sliding_window` is NEVER overwritten before commit!
  const int ring_mod = kv_ring_cap;
  for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
    int slot;
    if (block_table != nullptr) {
      const int bid = block_table[t >> 4];
      if (bid < 0) continue;
      slot = (bid << 4) + (t & 15);
    } else {
      slot = is_sliding ? (t % ring_mod) : t;
    }
    attend_slot(slot);
  }

  // 2) Attend to in-window tokens `j in [0, M)`.
  const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
  const int vb_m = (vision_block_id != nullptr && tree_mask == nullptr) ? vision_block_id[m] : -1;
  for (int j = warp; j < M; j += kWarps) {
    const int pj = positions ? positions[j] : (eff_prefix_len + j);
    bool visible = false;
    if (tree_mask) {
      visible = (((mask_m >> j) & 1u) != 0u) && (pj >= min_pos);
    } else if (vision_block_id != nullptr) {
      const int vb_j = vision_block_id[j];
      visible = model::gemma4_flash_prefill_mask_allows(
          pj, pos_m, min_pos, pj + 1, vb_m, vb_j, is_sliding, sliding_window);
    } else {
      visible = (j <= m) && (pj >= min_pos);
    }
    if (visible) {
      int slot;
      if (kv_slots) {
        slot = kv_slots[j];
      } else if (block_table) {
        const int bid = block_table[pj >> 4];
        if (bid < 0) continue;
        slot = (bid << 4) + (pj & 15);
      } else {
        slot = is_sliding ? ((eff_prefix_len + j) % ring_mod) : (eff_prefix_len + j);
      }
      attend_slot(slot);
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
  if (vec_dp4a) {
    for (int u = 0; u < n_per_lane; ++u) {
      s_out[warp][lane * n_per_lane + u] = o_acc[u];
    }
  } else {
    for (int u = 0; u < n_per_lane; ++u) {
      const int d = u * 32 + lane;
      if (d < head_dim) s_out[warp][d] = o_acc[u];
    }
  }
  __syncthreads();

  // Merge 8 warps on Warp 0 via exact LogSumExp.
  if (warp == 0) {
    float g_max = -1e30f;
    for (int w = 0; w < kWarps; ++w) {
      if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
    }
    float g_sum = 0.0f;
    float w_scale[kWarps];
    for (int w = 0; w < kWarps; ++w) {
      w_scale[w] = (s_sum[w] > 0.0f) ? expf(s_max[w] - g_max) : 0.0f;
      g_sum += s_sum[w] * w_scale[w];
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float* dst = attn_out + (static_cast<size_t>(m) * n_head + h) * head_dim;
    for (int u = 0; u < n_per_lane; ++u) {
      const int d = u * 32 + lane;
      if (d < head_dim) {
        float val = 0.0f;
        for (int w = 0; w < kWarps; ++w) val += s_out[w][d] * w_scale[w];
        dst[d] = val * inv_sum;
      }
    }
  }
}

// Exact 0x6400 PRMT + HADD2 + HMUL2 vector INT8 -> scaled FP16x8 conversion:
// Subtracting 1152.0 BEFORE scaling avoids the ~0.5 ULP(1152*sc) ~= 0.5*sc bias of pre-scaled FMA!
__device__ __forceinline__ uint4 int8x8_to_half8_scaled(uint2 raw8, __half2 sc_h2) {
  const uint32_t u0 = raw8.x ^ 0x80808080u;
  const uint32_t u1 = raw8.y ^ 0x80808080u;
  const uint32_t exp64 = 0x64006400u;  // FP16(+1024.0)
  const uint32_t nb_u = 0xE480E480u;   // FP16(-1152.0 = -(1024 + 128)), exact!
  const __half2 neg_bias = *reinterpret_cast<const __half2*>(&nb_u);
  const uint32_t p0 = __byte_perm(u0, exp64, 0x5150u);
  const uint32_t p1 = __byte_perm(u0, exp64, 0x5352u);
  const uint32_t p2 = __byte_perm(u1, exp64, 0x5150u);
  const uint32_t p3 = __byte_perm(u1, exp64, 0x5352u);
  union { uint4 u4; __half2 h2[4]; } out;
  out.h2[0] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p0), neg_bias), sc_h2);
  out.h2[1] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p1), neg_bias), sc_h2);
  out.h2[2] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p2), neg_bias), sc_h2);
  out.h2[3] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p3), neg_bias), sc_h2);
  return out.u4;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
__device__ __forceinline__ void fa_mma_m8n8k4_rc(
    float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void fa_mma_m8n8k4_rr(
    float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#endif

// ---- 3a. Volta sm_70 Zero-Spill (`STACK:0`) XOR-Swizzled `m8n8k4` FlashPrefill GQA (`head_dim == 128`, `kBQ=128, kBK=32`, 8 warps) ----
// 8 warps x 16 Q rows/warp = 128 Q rows/CTA (2x less HBM2 KV traffic, 16 warps/SM occupancy!),
// Reverse causal tile scheduling (longest tiles launch first -> zero tail-wave idling),
// XOR-swizzled exact 48.0 KiB SMEM (0-way bank conflicts on Q, K, V, and P -> 2 CTAs/SM on Volta 96 KiB SMEM).
__device__ __forceinline__ int fa_sw128(int r) {
  return (r & 1) | (((r >> 3) & 3) << 1) | (((r >> 1) & 1) << 3);
}
__device__ __forceinline__ int fa_a128(int r, int k) {
  return r * 128 + ((((k >> 2) ^ fa_sw128(r)) << 2) | (k & 3));
}
__device__ __forceinline__ int fa_a32(int r, int k) {
  return r * 32 + ((((k >> 2) ^ ((r >> 1) & 1)) << 2) | (k & 3));
}
__device__ __forceinline__ uint2 fa_l128(const __half* base, int r, int k) {
  return *reinterpret_cast<const uint2*>(base + fa_a128(r, k));
}
__device__ __forceinline__ uint2 fa_l32(const __half* base, int r, int k) {
  return *reinterpret_cast<const uint2*>(base + fa_a32(r, k));
}

struct alignas(16) FlashPrefillSm70D128Smem {
  __half q[128 * 128];   // 32,768 B (fa_a128)
  __half kv[32 * 128];   //  8,192 B (fa_a128)
  __half p[128 * 32];    //  8,192 B (fa_a32)
};
static_assert(sizeof(FlashPrefillSm70D128Smem) == 49152, "FlashPrefillSm70D128Smem must be exact 48 KiB for 2 CTAs/SM");

template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256, 2) k_flash_prefill_m8n8k4_d128_sm70(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ block_table = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  static constexpr int kBQ = 128;
  static constexpr int kBK = 32;
  static constexpr int kD = 128;

  __shared__ FlashPrefillSm70D128Smem sm;

  const int hkv = static_cast<int>(blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  // Reverse Y-block schedule: launch longest causal Q tiles first so short tiles fill the tail wave!
  const int rev_by = static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y);
  const int base_flat_q = rev_by * kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Stage Q[128][128] into XOR-swizzled sm.q (16 iterations/thread, 0 bank conflicts).
  for (int idx = tid; idx < kBQ * (kD / 4); idx += 256) {
    const int rq = idx >> 5;
    const int d4 = (idx & 31) << 2;
    const int flat_q = base_flat_q + rq;
    uint2 dst_u2 = make_uint2(0u, 0u);
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float4 qv = __ldg(reinterpret_cast<const float4*>(
          q + (static_cast<size_t>(q_m) * n_head + q_h) * kD + d4));
      __half2 h0 = __floats2half2_rn(qv.x, qv.y);
      __half2 h1 = __floats2half2_rn(qv.z, qv.w);
      dst_u2.x = *reinterpret_cast<const uint32_t*>(&h0);
      dst_u2.y = *reinterpret_cast<const uint32_t*>(&h1);
    }
    *reinterpret_cast<uint2*>(sm.q + fa_a128(rq, d4)) = dst_u2;
  }

  const int first_pos = prefix_len + (base_flat_q / gqa);
  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int last_pos = prefix_len + (last_flat_q / gqa);
  const int cta_t_start = is_sliding ? max(0, first_pos - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, last_pos + 1);
  const int cta_full_min_t = is_sliding ? max(0, last_pos - sliding_window + 1) : 0;
  const int warp_flat_base = base_flat_q + warp * 16;
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);

  float o_acc[2][4][8];
#pragma unroll
  for (int qh = 0; qh < 2; ++qh)
#pragma unroll
    for (int g = 0; g < 4; ++g)
#pragma unroll
      for (int i = 0; i < 8; ++i) o_acc[qh][g][i] = 0.0f;

  float row_ma[2] = {-1e30f, -1e30f};
  float row_la[2] = {0.0f, 0.0f};
  float row_mb[2] = {-1e30f, -1e30f};
  float row_lb[2] = {0.0f, 0.0f};

  const int t_begin = (cta_t_start / kBK) * kBK;
  const bool no_softcap = (softcap <= 0.0f);

  for (int t0 = t_begin; t0 < cta_t_end; t0 += kBK) {
    const int v_d8 = (tid & 15) << 3;
    // 1. Load K[32][128] into XOR-swizzled sm.kv (2 vectors/thread, 0 bank conflicts).
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int k = (tid >> 4) + u * 16;
      const int t = t0 + k;
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (t < cta_t_end) {
        int slot = is_sliding ? (t % kv_ring_cap) : t;
        if (block_table != nullptr) {
          const int bid = block_table[t >> 4];
          slot = (bid >= 0) ? ((bid << 4) + (t & 15)) : -1;
        }
        if (slot >= 0) {
          const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
          const size_t elem_off = head_idx * kD + v_d8;
          if constexpr (KV_INT8) {
            const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[head_idx]));
            const uint2 rk = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(k_cache_raw) + elem_off));
            kv4 = int8x8_to_half8_scaled(rk, ks2);
          } else {
            kv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache_raw) + elem_off));
          }
        }
      }
      *reinterpret_cast<uint2*>(sm.kv + fa_a128(k, v_d8))     = make_uint2(kv4.x, kv4.y);
      *reinterpret_cast<uint2*>(sm.kv + fa_a128(k, v_d8 + 4)) = make_uint2(kv4.z, kv4.w);
    }
    __syncthreads();

    // 2. Q * K^T (2x1 K-reuse across qh=0,1; 0 bank conflicts).
    const int qp = (lane >> 2) & 3;
    const int j_row = (lane & 3) + 4 * (lane >> 4);
    float s_acc[2][8] = {};
#pragma unroll 8
    for (int ks = 0; ks < kD / 4; ++ks) {
      const int kk = ks * 4;
      const uint2 kb  = fa_l128(sm.kv, qp * 8 + j_row, kk);
      const uint2 qa0 = fa_l128(sm.q, warp * 16 + j_row, kk);
      const uint2 qa1 = fa_l128(sm.q, warp * 16 + 8 + j_row, kk);
      fa_mma_m8n8k4_rc(s_acc[0], qa0.x, qa0.y, kb.x, kb.y);
      fa_mma_m8n8k4_rc(s_acc[1], qa1.x, qa1.y, kb.x, kb.y);
    }
    __syncthreads();

    // 3. Load V[32][128] into sm.kv right before softmax.
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int k = (tid >> 4) + u * 16;
      const int t = t0 + k;
      uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
      if (t < cta_t_end) {
        int slot = is_sliding ? (t % kv_ring_cap) : t;
        if (block_table != nullptr) {
          const int bid = block_table[t >> 4];
          slot = (bid >= 0) ? ((bid << 4) + (t & 15)) : -1;
        }
        if (slot >= 0) {
          const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
          const size_t elem_off = head_idx * kD + v_d8;
          if constexpr (KV_INT8) {
            const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[head_idx]));
            const uint2 rv = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(v_cache_raw) + elem_off));
            vv4 = int8x8_to_half8_scaled(rv, vs2);
          } else {
            vv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache_raw) + elem_off));
          }
        }
      }
      *reinterpret_cast<uint2*>(sm.kv + fa_a128(k, v_d8))     = make_uint2(vv4.x, vv4.y);
      *reinterpret_cast<uint2*>(sm.kv + fa_a128(k, v_d8 + 4)) = make_uint2(vv4.z, vv4.w);
    }

    // 4. Online Softmax + write XOR-swizzled sm.p[128][32].
    const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) && (t0 + kBK <= first_pos) && all_valid_warp;
    const int ra = (lane & 1) + 4 * (lane >> 4);
    const int p_c0 = qp * 8 + (lane & 2);
#pragma unroll
    for (int qh = 0; qh < 2; ++qh) {
      float sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3;
      float lma, lmb;
      if (all_in_win) {
        sa0 = s_acc[qh][0] * attn_scale; sa1 = s_acc[qh][1] * attn_scale;
        sa2 = s_acc[qh][4] * attn_scale; sa3 = s_acc[qh][5] * attn_scale;
        sb0 = s_acc[qh][2] * attn_scale; sb1 = s_acc[qh][3] * attn_scale;
        sb2 = s_acc[qh][6] * attn_scale; sb3 = s_acc[qh][7] * attn_scale;
        lma = fmaxf(fmaxf(sa0, sa1), fmaxf(sa2, sa3));
        lmb = fmaxf(fmaxf(sb0, sb1), fmaxf(sb2, sb3));
      } else {
        const int fqa = warp_flat_base + qh * 8 + ra;
        const int fqb = fqa + 2;
        const bool vqa = (fqa < total_q);
        const bool vqb = (fqb < total_q);
        const int pqa = vqa ? (prefix_len + (fqa / gqa)) : -1;
        const int pqb = vqb ? (prefix_len + (fqb / gqa)) : -1;
        const int mpa = is_sliding ? max(0, pqa - sliding_window + 1) : 0;
        const int mpb = is_sliding ? max(0, pqb - sliding_window + 1) : 0;
        const int c_base = t0 + p_c0;
        const int c_off[4] = {0, 1, 4, 5};
        float sa_t[4], sb_t[4];
        lma = -1e30f; lmb = -1e30f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int idx_a = (k < 2) ? k : (k + 2);
          const int t = c_base + c_off[k];
          if (vqa && t < cta_t_end && t >= mpa && t <= pqa) {
            float v = s_acc[qh][idx_a] * attn_scale;
            if (!no_softcap) v = softcap * tanhf(v / softcap);
            sa_t[k] = v; lma = fmaxf(lma, v);
          } else {
            sa_t[k] = -1e30f;
          }
          if (vqb && t < cta_t_end && t >= mpb && t <= pqb) {
            float v = s_acc[qh][idx_a + 2] * attn_scale;
            if (!no_softcap) v = softcap * tanhf(v / softcap);
            sb_t[k] = v; lmb = fmaxf(lmb, v);
          } else {
            sb_t[k] = -1e30f;
          }
        }
        sa0 = sa_t[0]; sa1 = sa_t[1]; sa2 = sa_t[2]; sa3 = sa_t[3];
        sb0 = sb_t[0]; sb1 = sb_t[1]; sb2 = sb_t[2]; sb3 = sb_t[3];
      }
      lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 2));
      lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 4));
      lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 8));
      lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 2));
      lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 4));
      lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 8));

      const float new_ma = fmaxf(row_ma[qh], lma);
      const float new_mb = fmaxf(row_mb[qh], lmb);
      const float alpha_a = (new_ma > row_ma[qh] && row_la[qh] > 0.0f) ? __expf(row_ma[qh] - new_ma) : 1.0f;
      const float alpha_b = (new_mb > row_mb[qh] && row_lb[qh] > 0.0f) ? __expf(row_mb[qh] - new_mb) : 1.0f;
      if (alpha_a != 1.0f || alpha_b != 1.0f) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          o_acc[qh][g][0] *= alpha_a; o_acc[qh][g][1] *= alpha_a; o_acc[qh][g][4] *= alpha_a; o_acc[qh][g][5] *= alpha_a;
          o_acc[qh][g][2] *= alpha_b; o_acc[qh][g][3] *= alpha_b; o_acc[qh][g][6] *= alpha_b; o_acc[qh][g][7] *= alpha_b;
        }
      }
      float pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3;
      if (all_in_win) {
        pa0 = __expf(sa0 - new_ma); pa1 = __expf(sa1 - new_ma);
        pa2 = __expf(sa2 - new_ma); pa3 = __expf(sa3 - new_ma);
        pb0 = __expf(sb0 - new_mb); pb1 = __expf(sb1 - new_mb);
        pb2 = __expf(sb2 - new_mb); pb3 = __expf(sb3 - new_mb);
      } else {
        pa0 = (sa0 > -1e29f && new_ma > -1e29f) ? __expf(sa0 - new_ma) : 0.0f;
        pa1 = (sa1 > -1e29f && new_ma > -1e29f) ? __expf(sa1 - new_ma) : 0.0f;
        pa2 = (sa2 > -1e29f && new_ma > -1e29f) ? __expf(sa2 - new_ma) : 0.0f;
        pa3 = (sa3 > -1e29f && new_ma > -1e29f) ? __expf(sa3 - new_ma) : 0.0f;
        pb0 = (sb0 > -1e29f && new_mb > -1e29f) ? __expf(sb0 - new_mb) : 0.0f;
        pb1 = (sb1 > -1e29f && new_mb > -1e29f) ? __expf(sb1 - new_mb) : 0.0f;
        pb2 = (sb2 > -1e29f && new_mb > -1e29f) ? __expf(sb2 - new_mb) : 0.0f;
        pb3 = (sb3 > -1e29f && new_mb > -1e29f) ? __expf(sb3 - new_mb) : 0.0f;
      }
      const int pr_a = warp * 16 + qh * 8 + ra;
      const int pr_b = pr_a + 2;
      *reinterpret_cast<__half2*>(sm.p + fa_a32(pr_a, p_c0))     = __floats2half2_rn(pa0, pa1);
      *reinterpret_cast<__half2*>(sm.p + fa_a32(pr_a, p_c0 + 4)) = __floats2half2_rn(pa2, pa3);
      *reinterpret_cast<__half2*>(sm.p + fa_a32(pr_b, p_c0))     = __floats2half2_rn(pb0, pb1);
      *reinterpret_cast<__half2*>(sm.p + fa_a32(pr_b, p_c0 + 4)) = __floats2half2_rn(pb2, pb3);

      float pa_sum = (pa0 + pa1) + (pa2 + pa3);
      float pb_sum = (pb0 + pb1) + (pb2 + pb3);
      pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 2);
      pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 4);
      pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 8);
      pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 2);
      pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 4);
      pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 8);
      row_ma[qh] = new_ma; row_la[qh] = row_la[qh] * alpha_a + pa_sum;
      row_mb[qh] = new_mb; row_lb[qh] = row_lb[qh] * alpha_b + pb_sum;
    }
    __syncthreads();

    // 5. P * V (2x4 V-reuse across qh=0,1; 0 bank conflicts on both sm.p and sm.kv!).
    const int bk_row = lane & 3;
    const int bn_off = 4 * (lane >> 4);
#pragma unroll
    for (int ks = 0; ks < kBK / 4; ++ks) {
      const int kk = ks * 4;
      const uint2 pa0 = fa_l32(sm.p, warp * 16 + j_row, kk);
      const uint2 pa1 = fa_l32(sm.p, warp * 16 + 8 + j_row, kk);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int d_col = g * 32 + qp * 8 + bn_off;
        const uint2 vb = fa_l128(sm.kv, kk + bk_row, d_col);
        fa_mma_m8n8k4_rr(o_acc[0][g], pa0.x, pa0.y, vb.x, vb.y);
        fa_mma_m8n8k4_rr(o_acc[1][g], pa1.x, pa1.y, vb.x, vb.y);
      }
    }
    __syncthreads();
  }

  // Epilogue: normalize and store both Q-halves.
  const int qp_e = (lane >> 2) & 3;
  const int ra_e = (lane & 1) + 4 * (lane >> 4);
  const int pc0_e = qp_e * 8 + (lane & 2);
#pragma unroll
  for (int qh = 0; qh < 2; ++qh) {
    const float inv_la = (row_la[qh] > 0.0f) ? (1.0f / row_la[qh]) : 0.0f;
    const float inv_lb = (row_lb[qh] > 0.0f) ? (1.0f / row_lb[qh]) : 0.0f;
    const int fqa = warp_flat_base + qh * 8 + ra_e;
    const int fqb = fqa + 2;
    const bool vqa = (fqa < total_q);
    const bool vqb = (fqb < total_q);
    const int qa_m = vqa ? (fqa / gqa) : 0;
    const int qa_h = vqa ? (hkv * gqa + (fqa - qa_m * gqa)) : 0;
    const int qb_m = vqb ? (fqb / gqa) : 0;
    const int qb_h = vqb ? (hkv * gqa + (fqb - qb_m * gqa)) : 0;
    float* out_a = attn_out + (static_cast<size_t>(qa_m) * n_head + qa_h) * kD;
    float* out_b = attn_out + (static_cast<size_t>(qb_m) * n_head + qb_h) * kD;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const int c0 = g * 32 + pc0_e;
      if (vqa) {
        out_a[c0 + 0] = o_acc[qh][g][0] * inv_la; out_a[c0 + 1] = o_acc[qh][g][1] * inv_la;
        out_a[c0 + 4] = o_acc[qh][g][4] * inv_la; out_a[c0 + 5] = o_acc[qh][g][5] * inv_la;
      }
      if (vqb) {
        out_b[c0 + 0] = o_acc[qh][g][2] * inv_lb; out_b[c0 + 1] = o_acc[qh][g][3] * inv_lb;
        out_b[c0 + 4] = o_acc[qh][g][6] * inv_lb; out_b[c0 + 5] = o_acc[qh][g][7] * inv_lb;
      }
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M; (void)prefix_len;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap; (void)attn_out;
  (void)k_scale_cache; (void)v_scale_cache; (void)block_table;
#endif
}

// ---- 3a-sm70-spec. Volta sm_70 Tensor-Core GQA SpecDecode/Tree FlashAttention (`kBQ=64, kBK=32, D=128`, 4 warps) ----
// Exact XOR-swizzled `m8n8k4.f32.f16.f16.f32` (FP32 accum!) with 16x..64x GQA+M KV reuse, Split-KV up to 64 splits,
// paged KV (`block_table`), SWA ring wrap, speculative tree mask, and dynamic `d_prefix_len_ptr` (CUDA-Graph safe).
struct alignas(16) FlashSpecSm70D128Smem {
  __half q[64 * 128];    // 16,384 B (fa_a128)
  __half kv[32 * 128];   //  8,192 B (fa_a128)
  __half p[64 * 32];     //  4,096 B (fa_a32)
  int32_t s_pos[32];     //    128 B
  int32_t s_slot[32];    //    128 B
  uint32_t s_mask[32];   //    128 B
};
static_assert(sizeof(FlashSpecSm70D128Smem) == 29056, "FlashSpecSm70D128Smem must fit 3 CTAs/SM on Volta 96 KiB SMEM");

template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(128, 3) k_flash_spec_m8n8k4_d128_sm70(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache,
    const __half* __restrict__ v_scale_cache,
    const int32_t* __restrict__ prefix_len_ptr,
    int n_splits,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ block_table = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  static constexpr int kBQ = 64;
  static constexpr int kBK = 32;
  static constexpr int kD = 128;
  static constexpr float kLog2e = 1.4426950408889634f;
  static constexpr float kLn2 = 0.6931471805599453f;

  __shared__ FlashSpecSm70D128Smem sm;

  const int hkv = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int sp = static_cast<int>(blockIdx.z);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  const int base_flat_q = by * kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int eff_prefix_len = prefix_len_ptr ? prefix_len_ptr[0] : prefix_len;
  const bool use_bt = (block_table != nullptr);

  if (tid < M) {
    const int pm = positions[tid];
    sm.s_pos[tid] = pm;
    if (kv_slots) {
      sm.s_slot[tid] = kv_slots[tid];
    } else if (use_bt) {
      const int bid = block_table[pm >> 4];
      sm.s_slot[tid] = (bid >= 0) ? ((bid << 4) + (pm & 15)) : -1;
    } else {
      sm.s_slot[tid] = is_sliding ? ((eff_prefix_len + tid) % kv_ring_cap) : (eff_prefix_len + tid);
    }
    sm.s_mask[tid] = tree_mask ? tree_mask[tid] : 0u;
  }
  __syncthreads();

  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int qm_first = base_flat_q / gqa;
  const int qm_last = last_flat_q / gqa;
  int min_pos_cta = sm.s_pos[qm_first];
  int max_pos_cta = min_pos_cta;
  for (int m = qm_first + 1; m <= qm_last; ++m) {
    const int pm = sm.s_pos[m];
    min_pos_cta = min(min_pos_cta, pm);
    max_pos_cta = max(max_pos_cta, pm);
  }
  const int cta_hist_begin = is_sliding ? max(0, min_pos_cta - sliding_window + 1) : 0;
  const int cta_hist_end = min(eff_prefix_len, max_pos_cta + 1);
  const int cta_full_min_t = is_sliding ? max(0, max_pos_cta - sliding_window + 1) : 0;
  const int n_hist_tiles = (cta_hist_end > cta_hist_begin) ? ((cta_hist_end - cta_hist_begin + kBK - 1) / kBK) : 0;
  const int tile_beg = (n_splits > 1) ? ((n_hist_tiles * sp) / n_splits) : 0;
  const int tile_end = (n_splits > 1) ? ((n_hist_tiles * (sp + 1)) / n_splits) : n_hist_tiles;

  if (n_splits > 1 && sp > 0 && tile_beg >= tile_end) {
    if (tid < kBQ) {
      const int fq = base_flat_q + tid;
      if (fq < total_q) {
        const int q_m = fq / gqa;
        const int q_h = hkv * gqa + (fq - q_m * gqa);
        const size_t ml_idx = static_cast<size_t>(q_m * n_head + q_h) * n_splits + sp;
        part_m[ml_idx] = -1e30f;
        part_l[ml_idx] = 0.0f;
      }
    }
    return;
  }

  const bool no_softcap = (softcap <= 0.0f);
  const float q_pre = no_softcap ? (attn_scale * kLog2e) : attn_scale;
  for (int idx = tid; idx < kBQ * (kD / 4); idx += 128) {
    const int rq = idx >> 5;
    const int d4 = (idx & 31) << 2;
    const int flat_q = base_flat_q + rq;
    uint2 dst_u2 = make_uint2(0u, 0u);
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float4 qv = __ldg(reinterpret_cast<const float4*>(
          q + (static_cast<size_t>(q_m) * n_head + q_h) * kD + d4));
      __half2 h0 = __floats2half2_rn(qv.x * q_pre, qv.y * q_pre);
      __half2 h1 = __floats2half2_rn(qv.z * q_pre, qv.w * q_pre);
      dst_u2.x = *reinterpret_cast<const uint32_t*>(&h0);
      dst_u2.y = *reinterpret_cast<const uint32_t*>(&h1);
    }
    *reinterpret_cast<uint2*>(sm.q + fa_a128(rq, d4)) = dst_u2;
  }

  const int warp_flat_base = base_flat_q + warp * 16;
  const bool warp_active = (warp_flat_base < total_q);
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);

  const int qp = (lane >> 2) & 3;
  const int j_row = (lane & 3) + 4 * (lane >> 4);
  const int ra = (lane & 1) + 4 * (lane >> 4);
  const int p_c0 = qp * 8 + (lane & 2);
  const int bk_row = lane & 3;
  const int bn_off = 4 * (lane >> 4);
  const int v_d8 = (tid & 15) << 3;

  // Precompute per-warp row metadata for QK mask & epilogue
  int fqa_arr[2], fqb_arr[2], qma_arr[2], qmb_arr[2], pqa_arr[2], pqb_arr[2], mpa_arr[2], mpb_arr[2];
  uint32_t mska_arr[2], mskb_arr[2];
  bool vqa_arr[2], vqb_arr[2];
#pragma unroll
  for (int qh = 0; qh < 2; ++qh) {
    const int fqa = warp_flat_base + qh * 8 + ra;
    const int fqb = fqa + 2;
    const bool vqa = (fqa < total_q);
    const bool vqb = (fqb < total_q);
    const int qma = vqa ? (fqa / gqa) : 0;
    const int qmb = vqb ? (fqb / gqa) : 0;
    const int pqa = vqa ? sm.s_pos[qma] : -1;
    const int pqb = vqb ? sm.s_pos[qmb] : -1;
    fqa_arr[qh] = fqa; fqb_arr[qh] = fqb;
    vqa_arr[qh] = vqa; vqb_arr[qh] = vqb;
    qma_arr[qh] = qma; qmb_arr[qh] = qmb;
    pqa_arr[qh] = pqa; pqb_arr[qh] = pqb;
    mpa_arr[qh] = is_sliding ? max(0, pqa - sliding_window + 1) : 0;
    mpb_arr[qh] = is_sliding ? max(0, pqb - sliding_window + 1) : 0;
    mska_arr[qh] = (tree_mask && vqa) ? sm.s_mask[qma] : 0u;
    mskb_arr[qh] = (tree_mask && vqb) ? sm.s_mask[qmb] : 0u;
  }

  float o_acc[2][4][8];
#pragma unroll
  for (int qh = 0; qh < 2; ++qh)
#pragma unroll
    for (int g = 0; g < 4; ++g)
#pragma unroll
      for (int i = 0; i < 8; ++i) o_acc[qh][g][i] = 0.0f;

  float row_ma[2] = {-1e30f, -1e30f};
  float row_la[2] = {0.0f, 0.0f};
  float row_mb[2] = {-1e30f, -1e30f};
  float row_lb[2] = {0.0f, 0.0f};

  __syncthreads();  // Wait for sm.q staging

  auto run_kv_tile = [&](auto&& slot_fn, auto&& vis_a_fn, auto&& vis_b_fn, bool all_in_win) {
    // 1. Load K[32][128] into XOR-swizzled sm.kv (4 uint4/thread for 128 threads).
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int k = (tid >> 4) + u * 8;
      const int slot = slot_fn(k);
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + v_d8;
        if constexpr (KV_INT8) {
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[head_idx]));
          const uint2 rk = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(k_cache_raw) + elem_off));
          kv4 = int8x8_to_half8_scaled(rk, ks2);
        } else {
          kv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint2*>(sm.kv + fa_a128(k, v_d8))     = make_uint2(kv4.x, kv4.y);
      *reinterpret_cast<uint2*>(sm.kv + fa_a128(k, v_d8 + 4)) = make_uint2(kv4.z, kv4.w);
    }
    __syncthreads();

    // 2. Q * K^T (2x1 K-reuse across qh=0,1; 0 bank conflicts).
    float s_acc[2][8] = {};
    if (warp_active) {
#pragma unroll 8
      for (int ks = 0; ks < kD / 4; ++ks) {
        const int kk = ks * 4;
        const uint2 kb  = fa_l128(sm.kv, qp * 8 + j_row, kk);
        const uint2 qa0 = fa_l128(sm.q, warp * 16 + j_row, kk);
        const uint2 qa1 = fa_l128(sm.q, warp * 16 + 8 + j_row, kk);
        fa_mma_m8n8k4_rc(s_acc[0], qa0.x, qa0.y, kb.x, kb.y);
        fa_mma_m8n8k4_rc(s_acc[1], qa1.x, qa1.y, kb.x, kb.y);
      }
    }
    __syncthreads();

    // 3. Load V[32][128] into sm.kv right before softmax to overlap HBM2 latency with SFU!
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int k = (tid >> 4) + u * 8;
      const int slot = slot_fn(k);
      uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + v_d8;
        if constexpr (KV_INT8) {
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[head_idx]));
          const uint2 rv = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(v_cache_raw) + elem_off));
          vv4 = int8x8_to_half8_scaled(rv, vs2);
        } else {
          vv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint2*>(sm.kv + fa_a128(k, v_d8))     = make_uint2(vv4.x, vv4.y);
      *reinterpret_cast<uint2*>(sm.kv + fa_a128(k, v_d8 + 4)) = make_uint2(vv4.z, vv4.w);
    }

    // 4. Online Softmax + write XOR-swizzled sm.p[64][32] using base-2 exp2f.
    if (warp_active) {
      const int c_off[4] = {0, 1, 4, 5};
#pragma unroll
      for (int qh = 0; qh < 2; ++qh) {
        float sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3;
        float lma, lmb;
        if (all_in_win) {
          sa0 = s_acc[qh][0]; sa1 = s_acc[qh][1]; sa2 = s_acc[qh][4]; sa3 = s_acc[qh][5];
          sb0 = s_acc[qh][2]; sb1 = s_acc[qh][3]; sb2 = s_acc[qh][6]; sb3 = s_acc[qh][7];
          lma = fmaxf(fmaxf(sa0, sa1), fmaxf(sa2, sa3));
          lmb = fmaxf(fmaxf(sb0, sb1), fmaxf(sb2, sb3));
        } else {
          float sa_t[4], sb_t[4];
          lma = -1e30f; lmb = -1e30f;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int idx_a = (k < 2) ? k : (k + 2);
            const int c = p_c0 + c_off[k];
            if (vis_a_fn(qh, c)) {
              float v = s_acc[qh][idx_a];
              if (!no_softcap) v = softcap * tanhf(v / softcap) * kLog2e;
              sa_t[k] = v; lma = fmaxf(lma, v);
            } else {
              sa_t[k] = -1e30f;
            }
            if (vis_b_fn(qh, c)) {
              float v = s_acc[qh][idx_a + 2];
              if (!no_softcap) v = softcap * tanhf(v / softcap) * kLog2e;
              sb_t[k] = v; lmb = fmaxf(lmb, v);
            } else {
              sb_t[k] = -1e30f;
            }
          }
          sa0 = sa_t[0]; sa1 = sa_t[1]; sa2 = sa_t[2]; sa3 = sa_t[3];
          sb0 = sb_t[0]; sb1 = sb_t[1]; sb2 = sb_t[2]; sb3 = sb_t[3];
        }
        lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 2));
        lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 4));
        lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 8));
        lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 2));
        lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 4));
        lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 8));

        const float new_ma = fmaxf(row_ma[qh], lma);
        const float new_mb = fmaxf(row_mb[qh], lmb);
        const float alpha_a = (new_ma > row_ma[qh] && row_la[qh] > 0.0f) ? exp2f(row_ma[qh] - new_ma) : 1.0f;
        const float alpha_b = (new_mb > row_mb[qh] && row_lb[qh] > 0.0f) ? exp2f(row_mb[qh] - new_mb) : 1.0f;
        if (alpha_a != 1.0f || alpha_b != 1.0f) {
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            o_acc[qh][g][0] *= alpha_a; o_acc[qh][g][1] *= alpha_a; o_acc[qh][g][4] *= alpha_a; o_acc[qh][g][5] *= alpha_a;
            o_acc[qh][g][2] *= alpha_b; o_acc[qh][g][3] *= alpha_b; o_acc[qh][g][6] *= alpha_b; o_acc[qh][g][7] *= alpha_b;
          }
        }
        float pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3;
        if (all_in_win) {
          pa0 = exp2f(sa0 - new_ma); pa1 = exp2f(sa1 - new_ma);
          pa2 = exp2f(sa2 - new_ma); pa3 = exp2f(sa3 - new_ma);
          pb0 = exp2f(sb0 - new_mb); pb1 = exp2f(sb1 - new_mb);
          pb2 = exp2f(sb2 - new_mb); pb3 = exp2f(sb3 - new_mb);
        } else {
          pa0 = (sa0 > -1e29f && new_ma > -1e29f) ? exp2f(sa0 - new_ma) : 0.0f;
          pa1 = (sa1 > -1e29f && new_ma > -1e29f) ? exp2f(sa1 - new_ma) : 0.0f;
          pa2 = (sa2 > -1e29f && new_ma > -1e29f) ? exp2f(sa2 - new_ma) : 0.0f;
          pa3 = (sa3 > -1e29f && new_ma > -1e29f) ? exp2f(sa3 - new_ma) : 0.0f;
          pb0 = (sb0 > -1e29f && new_mb > -1e29f) ? exp2f(sb0 - new_mb) : 0.0f;
          pb1 = (sb1 > -1e29f && new_mb > -1e29f) ? exp2f(sb1 - new_mb) : 0.0f;
          pb2 = (sb2 > -1e29f && new_mb > -1e29f) ? exp2f(sb2 - new_mb) : 0.0f;
          pb3 = (sb3 > -1e29f && new_mb > -1e29f) ? exp2f(sb3 - new_mb) : 0.0f;
        }
        const int pr_a = warp * 16 + qh * 8 + ra;
        const int pr_b = pr_a + 2;
        *reinterpret_cast<__half2*>(sm.p + fa_a32(pr_a, p_c0))     = __floats2half2_rn(pa0, pa1);
        *reinterpret_cast<__half2*>(sm.p + fa_a32(pr_a, p_c0 + 4)) = __floats2half2_rn(pa2, pa3);
        *reinterpret_cast<__half2*>(sm.p + fa_a32(pr_b, p_c0))     = __floats2half2_rn(pb0, pb1);
        *reinterpret_cast<__half2*>(sm.p + fa_a32(pr_b, p_c0 + 4)) = __floats2half2_rn(pb2, pb3);

        float pa_sum = (pa0 + pa1) + (pa2 + pa3);
        float pb_sum = (pb0 + pb1) + (pb2 + pb3);
        pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 2);
        pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 4);
        pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 8);
        pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 2);
        pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 4);
        pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 8);
        row_ma[qh] = new_ma; row_la[qh] = row_la[qh] * alpha_a + pa_sum;
        row_mb[qh] = new_mb; row_lb[qh] = row_lb[qh] * alpha_b + pb_sum;
      }
    }
    __syncthreads();

    // 5. P * V (2x4 V-reuse across qh=0,1; 0 bank conflicts).
    if (warp_active) {
#pragma unroll
      for (int ks = 0; ks < kBK / 4; ++ks) {
        const int kk = ks * 4;
        const uint2 pa0 = fa_l32(sm.p, warp * 16 + j_row, kk);
        const uint2 pa1 = fa_l32(sm.p, warp * 16 + 8 + j_row, kk);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          const int d_col = g * 32 + qp * 8 + bn_off;
          const uint2 vb = fa_l128(sm.kv, kk + bk_row, d_col);
          fa_mma_m8n8k4_rr(o_acc[0][g], pa0.x, pa0.y, vb.x, vb.y);
          fa_mma_m8n8k4_rr(o_acc[1][g], pa1.x, pa1.y, vb.x, vb.y);
        }
      }
    }
    __syncthreads();
  };

  // History KV tiles for this split [tile_beg .. tile_end).
  for (int ti = tile_beg; ti < tile_end; ++ti) {
    const int t0 = cta_hist_begin + ti * kBK;
    const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) && (t0 + kBK <= min_pos_cta) &&
                            (t0 + kBK <= cta_hist_end) && all_valid_warp;
    run_kv_tile(
        [&](int k) -> int {
          const int t = t0 + k;
          if (t >= cta_hist_end) return -1;
          if (use_bt) {
            const int bid = block_table[t >> 4];
            return (bid >= 0) ? ((bid << 4) + (t & 15)) : -1;
          }
          return is_sliding ? (t % kv_ring_cap) : t;
        },
        [&](int qh, int c) -> bool {
          const int t = t0 + c;
          return vqa_arr[qh] && (t < cta_hist_end) && (t >= mpa_arr[qh]) && (t <= pqa_arr[qh]);
        },
        [&](int qh, int c) -> bool {
          const int t = t0 + c;
          return vqb_arr[qh] && (t < cta_hist_end) && (t >= mpb_arr[qh]) && (t <= pqb_arr[qh]);
        },
        all_in_win);
  }

  // Split 0 attends current speculative / tree tokens j = 0 .. M-1 (M <= 32 -> 1 single tile!).
  if (sp == 0) {
    run_kv_tile(
        [&](int j) -> int { return (j < M) ? sm.s_slot[j] : -1; },
        [&](int qh, int j) -> bool {
          if (!vqa_arr[qh] || j >= M) return false;
          const bool vis = tree_mask ? (((mska_arr[qh] >> j) & 1u) != 0u) : (j <= qma_arr[qh]);
          return vis && (sm.s_pos[j] >= mpa_arr[qh]);
        },
        [&](int qh, int j) -> bool {
          if (!vqb_arr[qh] || j >= M) return false;
          const bool vis = tree_mask ? (((mskb_arr[qh] >> j) & 1u) != 0u) : (j <= qmb_arr[qh]);
          return vis && (sm.s_pos[j] >= mpb_arr[qh]);
        },
        false);
  }

  if (!warp_active) return;

  // Epilogue: write normalized output (n_splits==1) or partial accumulators (n_splits>1, compatible with k_flash_spec_combine_d128).
  const bool write_ml = ((lane & 14) == 0);
  if (n_splits == 1) {
#pragma unroll
    for (int qh = 0; qh < 2; ++qh) {
      const float inv_la = (row_la[qh] > 0.0f) ? (1.0f / row_la[qh]) : 0.0f;
      const float inv_lb = (row_lb[qh] > 0.0f) ? (1.0f / row_lb[qh]) : 0.0f;
      const bool vqa = vqa_arr[qh], vqb = vqb_arr[qh];
      const int qa_m = qma_arr[qh], qb_m = qmb_arr[qh];
      const int qa_h = vqa ? (hkv * gqa + (fqa_arr[qh] - qa_m * gqa)) : 0;
      const int qb_h = vqb ? (hkv * gqa + (fqb_arr[qh] - qb_m * gqa)) : 0;
      float* out_a = attn_out + (static_cast<size_t>(qa_m) * n_head + qa_h) * kD;
      float* out_b = attn_out + (static_cast<size_t>(qb_m) * n_head + qb_h) * kD;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int c0 = g * 32 + p_c0;
        if (vqa) {
          *reinterpret_cast<float2*>(out_a + c0)     = make_float2(o_acc[qh][g][0] * inv_la, o_acc[qh][g][1] * inv_la);
          *reinterpret_cast<float2*>(out_a + c0 + 4) = make_float2(o_acc[qh][g][4] * inv_la, o_acc[qh][g][5] * inv_la);
        }
        if (vqb) {
          *reinterpret_cast<float2*>(out_b + c0)     = make_float2(o_acc[qh][g][2] * inv_lb, o_acc[qh][g][3] * inv_lb);
          *reinterpret_cast<float2*>(out_b + c0 + 4) = make_float2(o_acc[qh][g][6] * inv_lb, o_acc[qh][g][7] * inv_lb);
        }
      }
    }
  } else {
#pragma unroll
    for (int qh = 0; qh < 2; ++qh) {
      const bool vqa = vqa_arr[qh], vqb = vqb_arr[qh];
      const int qa_m = qma_arr[qh], qb_m = qmb_arr[qh];
      const int qa_h = vqa ? (hkv * gqa + (fqa_arr[qh] - qa_m * gqa)) : 0;
      const int qb_h = vqb ? (hkv * gqa + (fqb_arr[qh] - qb_m * gqa)) : 0;
      const size_t ml_a = static_cast<size_t>(qa_m * n_head + qa_h) * n_splits + sp;
      const size_t ml_b = static_cast<size_t>(qb_m * n_head + qb_h) * n_splits + sp;
      float* out_a = part_o + ml_a * kD;
      float* out_b = part_o + ml_b * kD;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int c0 = g * 32 + p_c0;
        if (vqa) {
          *reinterpret_cast<float2*>(out_a + c0)     = make_float2(o_acc[qh][g][0], o_acc[qh][g][1]);
          *reinterpret_cast<float2*>(out_a + c0 + 4) = make_float2(o_acc[qh][g][4], o_acc[qh][g][5]);
        }
        if (vqb) {
          *reinterpret_cast<float2*>(out_b + c0)     = make_float2(o_acc[qh][g][2], o_acc[qh][g][3]);
          *reinterpret_cast<float2*>(out_b + c0 + 4) = make_float2(o_acc[qh][g][6], o_acc[qh][g][7]);
        }
      }
      if (write_ml) {
        if (vqa) { part_m[ml_a] = (row_ma[qh] > -1e29f) ? (row_ma[qh] * kLn2) : -1e30f; part_l[ml_a] = row_la[qh]; }
        if (vqb) { part_m[ml_b] = (row_mb[qh] > -1e29f) ? (row_mb[qh] * kLn2) : -1e30f; part_l[ml_b] = row_lb[qh]; }
      }
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M; (void)prefix_len;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap; (void)positions;
  (void)kv_slots; (void)tree_mask; (void)attn_out; (void)k_scale_cache;
  (void)v_scale_cache; (void)prefix_len_ptr; (void)n_splits;
  (void)part_o; (void)part_m; (void)part_l; (void)block_table;
#endif
}

// ---- 3a-sm86. Ampere sm_80 / sm_86+ Pipelined Double-Buffered `mma.m16n8k16` FlashPrefill GQA (`head_dim == 128`, `kBQ=128, kBK=32`) ----
// - `48.0 KiB` static SMEM (`32 KiB Q + 2x8 KiB double-buffered KV`, 0-way 16B XOR swizzle) -> 2 CTAs/SM (`96 KiB <= 100 KiB`)!
// - 2x fewer `__syncthreads()` (`4 -> 2`/tile) + true software-pipelined DRAM K/V prefetch overlapping all 64 Tensor Core MMAs!
// - Consumer `sm_86`/`sm_89`: full-rate `142 TFLOPS` `mma.m16n8k16.f16.f16` per 32-token tile + exact FP32 running `o_acc` + `exp2f`!
// - Datacenter `sm_80` (A100): full-rate `312 TFLOPS` `mma.m16n8k16.f32.f16` + double-buffered KV + `exp2f`!
__device__ __forceinline__ int fa86_a128_16B(int r, int c8) {
  return r * 128 + ((c8 ^ (r & 7)) << 3);
}

struct alignas(16) FlashPrefillSm86D128Smem {
  __half q[128 * 128];     // 32,768 B (16B XOR-swizzled via fa86_a128_16B)
  __half kv[2][32 * 128];  // 16,384 B (stage 0 = K, stage 1 = V -> 2 syncs/tile!)
};
static_assert(sizeof(FlashPrefillSm86D128Smem) == 49152, "FlashPrefillSm86D128Smem must be exact 48 KiB");

__device__ __forceinline__ uint4 fp4x8_to_half8_scaled(uint32_t packed8, __half2 sc2) {
  static constexpr uint16_t kFp4ToF16[16] = {
      0x0000u, 0x3800u, 0x3C00u, 0x3E00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u,
      0x8000u, 0xB800u, 0xBC00u, 0xBE00u, 0xC000u, 0xC200u, 0xC400u, 0xC600u};
  union { uint4 u4; __half2 h2[4]; } out;
  auto pair_h2 = [&](uint32_t b) -> __half2 {
    const uint32_t u = static_cast<uint32_t>(kFp4ToF16[b & 15u]) |
                       (static_cast<uint32_t>(kFp4ToF16[(b >> 4) & 15u]) << 16);
    __half2 h;
    *reinterpret_cast<uint32_t*>(&h) = u;
    return __hmul2(h, sc2);
  };
  out.h2[0] = pair_h2(packed8);
  out.h2[1] = pair_h2(packed8 >> 8);
  out.h2[2] = pair_h2(packed8 >> 16);
  out.h2[3] = pair_h2(packed8 >> 24);
  return out.u4;
}

template <bool KV_INT8 = false, bool HEAD_GROUPED = false, bool KV_FP4 = false, bool FAST_F16_ACC = false>
static __global__ void __launch_bounds__(256, 2) k_flash_prefill_m16n8k16_d128_sm86(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ block_table = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  static constexpr int kBQ = 128;
  static constexpr int kBK = 32;
  static constexpr int kD = 128;
  static constexpr float kLog2e = 1.4426950408889634f;
  static constexpr bool kFastF16Acc = FAST_F16_ACC;

  __shared__ FlashPrefillSm86D128Smem sm;

  const int hkv = static_cast<int>(HEAD_GROUPED ? blockIdx.y : blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  // Reverse Q-block schedule: launch longest causal Q tiles first so short tiles fill the tail wave!
  const int rev_by = HEAD_GROUPED ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x))
                                  : (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y));
  const int base_flat_q = rev_by * kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;  // 0..7
  const int t_id = lane & 3;   // 0..3
  const bool no_softcap = (softcap <= 0.0f);
  const float q_scale = kFastF16Acc ? (no_softcap ? (attn_scale * kLog2e) : attn_scale) : 1.0f;

  // Stage Q[128][128] into 16B XOR-swizzled sm.q (`8` iterations/thread, 0 bank conflicts).
  for (int idx = tid; idx < kBQ * (kD / 8); idx += 256) {
    const int rq = idx >> 4;
    const int c8 = idx & 15;
    const int d8 = c8 << 3;
    const int flat_q = base_flat_q + rq;
    uint4 dst_u4 = make_uint4(0u, 0u, 0u, 0u);
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float* qsrc = q + (static_cast<size_t>(q_m) * n_head + q_h) * kD + d8;
      const float4 qv0 = __ldg(reinterpret_cast<const float4*>(qsrc));
      const float4 qv1 = __ldg(reinterpret_cast<const float4*>(qsrc + 4));
      const __half2 h0 = __floats2half2_rn(qv0.x * q_scale, qv0.y * q_scale);
      const __half2 h1 = __floats2half2_rn(qv0.z * q_scale, qv0.w * q_scale);
      const __half2 h2 = __floats2half2_rn(qv1.x * q_scale, qv1.y * q_scale);
      const __half2 h3 = __floats2half2_rn(qv1.z * q_scale, qv1.w * q_scale);
      dst_u4.x = *reinterpret_cast<const uint32_t*>(&h0);
      dst_u4.y = *reinterpret_cast<const uint32_t*>(&h1);
      dst_u4.z = *reinterpret_cast<const uint32_t*>(&h2);
      dst_u4.w = *reinterpret_cast<const uint32_t*>(&h3);
    }
    *reinterpret_cast<uint4*>(sm.q + fa86_a128_16B(rq, c8)) = dst_u4;
  }

  const int first_pos = prefix_len + (base_flat_q / gqa);
  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int last_pos = prefix_len + (last_flat_q / gqa);
  const int cta_t_start = is_sliding ? max(0, first_pos - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, last_pos + 1);
  const int cta_full_min_t = is_sliding ? max(0, last_pos - sliding_window + 1) : 0;
  const int warp_flat_base = base_flat_q + warp * 16;
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);

  const int fq_lo = warp_flat_base + g_id;
  const int fq_hi = fq_lo + 8;
  const bool vq_lo = (fq_lo < total_q);
  const bool vq_hi = (fq_hi < total_q);

  float o_acc[16][4];
#pragma unroll
  for (int d8 = 0; d8 < 16; ++d8) {
    o_acc[d8][0] = 0.0f; o_acc[d8][1] = 0.0f; o_acc[d8][2] = 0.0f; o_acc[d8][3] = 0.0f;
  }
  float row_m_lo = -1e30f, row_l_lo = 0.0f;
  float row_m_hi = -1e30f, row_l_hi = 0.0f;

  const int t_begin = (cta_t_start / kBK) * kBK;
  const int kv_c8 = tid & 15;
  const int kv_d8 = kv_c8 << 3;
  const int qr_lane = warp * 16 + (lane & 15);
  const int q_hi_c8 = lane >> 4;
  const int kb_lane_r = ((lane >> 4) << 3) + (lane & 7);
  const int kb_hi_c8 = (lane >> 3) & 1;

  struct RawKvI8 { uint2 r[2]; __half s[2]; };
  auto issue_kv_i8 = [&](int t_tile, const void* raw_ptr, const __half* sc_ptr, RawKvI8& dst) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int t = t_tile + (tid >> 4) + u * 16;
      if (t < cta_t_end) {
        const int bid = block_table ? block_table[t >> 4] : 0;
        if (block_table && bid < 0) {
          dst.s[u] = __float2half_rn(0.0f);
          dst.r[u] = make_uint2(0u, 0u);
          continue;
        }
        const int slot = block_table ? ((bid << 4) + (t & 15)) : (is_sliding ? (t % kv_ring_cap) : t);
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        if constexpr (KV_FP4) {
          const size_t byte_off = head_idx * (kD >> 1) + (kv_d8 >> 1);
          const size_t sc_idx = head_idx * (kD >> 5) + (kv_d8 >> 5);
          dst.s[u] = __ldg(&sc_ptr[sc_idx]);
          dst.r[u] = make_uint2(__ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(raw_ptr) + byte_off)), 0u);
        } else {
          const size_t elem_off = head_idx * kD + kv_d8;
          dst.s[u] = __ldg(&sc_ptr[head_idx]);
          dst.r[u] = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(raw_ptr) + elem_off));
        }
      }
    }
  };
  auto store_kv_i8 = [&](int stage, int t_tile, const RawKvI8& src) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int k = (tid >> 4) + u * 16;
      const int t = t_tile + k;
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (t < cta_t_end) {
        if constexpr (KV_FP4) {
          kv4 = fp4x8_to_half8_scaled(src.r[u].x, __half2half2(src.s[u]));
        } else {
          kv4 = int8x8_to_half8_scaled(src.r[u], __half2half2(src.s[u]));
        }
      }
      *reinterpret_cast<uint4*>(sm.kv[stage] + fa86_a128_16B(k, kv_c8)) = kv4;
    }
  };
  auto issue_kv_f16_async = [&](int stage, int t_tile, const void* raw_ptr) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int k = (tid >> 4) + u * 16;
      const int t = t_tile + k;
      const int bid = (t < cta_t_end && block_table) ? block_table[t >> 4] : 0;
      const bool valid = (t < cta_t_end) && (!block_table || bid >= 0);
      const int slot = valid ? (block_table ? ((bid << 4) + (t & 15)) : (is_sliding ? (t % kv_ring_cap) : t)) : 0;
      const size_t elem_off = (static_cast<size_t>(slot) * n_head_kv + hkv) * kD + kv_d8;
      const uint4* src_ptr = reinterpret_cast<const uint4*>(static_cast<const __half*>(raw_ptr) + elem_off);
      vx::gpu::cp_async_ca_16B_pred(sm.kv[stage] + fa86_a128_16B(k, kv_c8), src_ptr, valid);
    }
    vx::gpu::cp_async_commit();
  };

  if (t_begin < cta_t_end) {
    if constexpr (KV_INT8 || KV_FP4) {
      RawKvI8 k0;
      issue_kv_i8(t_begin, k_cache_raw, k_scale_cache, k0);
      store_kv_i8(0, t_begin, k0);
    } else {
      issue_kv_f16_async(0, t_begin, k_cache_raw);
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();
  }

  for (int t0 = t_begin; t0 < cta_t_end; t0 += kBK) {
    // 1. Issue V[t0] DRAM loads BEFORE Q*K^T so V latency hides completely behind all 32 Q*K^T MMAs!
    RawKvI8 v_raw;
    if constexpr (KV_INT8 || KV_FP4) {
      issue_kv_i8(t0, v_cache_raw, v_scale_cache, v_raw);
    } else {
      issue_kv_f16_async(1, t0, v_cache_raw);
    }

    // 2. Q[16, 128] * K[32, 128]^T from sm.kv[0] -> s_acc[4][4]!
    float s_acc[4][4];
    if constexpr (kFastF16Acc) {
      uint32_t sh[4][2] = {};
#pragma unroll
      for (int k16 = 0; k16 < 8; ++k16) {
        uint32_t qa[4];
        const int c8_e = 2 * k16;
        vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa86_a128_16B(qr_lane, c8_e + q_hi_c8));
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
          uint32_t kb[4];
          const int kr = kp * 16 + kb_lane_r;
          vx::gpu::ldmatrix_m8n8_x4_b16(kb, sm.kv[0] + fa86_a128_16B(kr, c8_e + kb_hi_c8));
          const int n0 = kp * 2, n1 = n0 + 1;
          vx::gpu::mma_m16n8k16_f16_f16(sh[n0][0], sh[n0][1], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
          vx::gpu::mma_m16n8k16_f16_f16(sh[n1][0], sh[n1][1], qa[0], qa[1], qa[2], qa[3], kb[2], kb[3]);
        }
      }
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sh[n][0]));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&sh[n][1]));
        s_acc[n][0] = f01.x; s_acc[n][1] = f01.y; s_acc[n][2] = f23.x; s_acc[n][3] = f23.y;
      }
    } else {
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        s_acc[n][0] = 0.0f; s_acc[n][1] = 0.0f; s_acc[n][2] = 0.0f; s_acc[n][3] = 0.0f;
      }
#pragma unroll
      for (int k16 = 0; k16 < 8; ++k16) {
        uint32_t qa[4];
        const int c8_e = 2 * k16;
        vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa86_a128_16B(qr_lane, c8_e + q_hi_c8));
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
          uint32_t kb[4];
          const int kr = kp * 16 + kb_lane_r;
          vx::gpu::ldmatrix_m8n8_x4_b16(kb, sm.kv[0] + fa86_a128_16B(kr, c8_e + kb_hi_c8));
          const int n0 = kp * 2, n1 = n0 + 1;
          vx::gpu::mma_m16n8k16_f32_f16(s_acc[n0][0], s_acc[n0][1], s_acc[n0][2], s_acc[n0][3],
                                        qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
          vx::gpu::mma_m16n8k16_f32_f16(s_acc[n1][0], s_acc[n1][1], s_acc[n1][2], s_acc[n1][3],
                                        qa[0], qa[1], qa[2], qa[3], kb[2], kb[3]);
        }
      }
    }

    // 3. Unpack V[t0] into sm.kv[1] (disjoint from sm.kv[0] -> NO __syncthreads() needed yet!).
    if constexpr (KV_INT8 || KV_FP4) {
      store_kv_i8(1, t0, v_raw);
    }

    // 4. 100%-in-register Online Softmax using native `exp2f` (1 MUFU.EX2 per score!).
    const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) && (t0 + kBK <= first_pos) && all_valid_warp;
    const float sc_log2 = attn_scale * kLog2e;
    (void)sc_log2;
    float lma = -1e30f;
    float lmb = -1e30f;
    if (all_in_win) {
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        if constexpr (!kFastF16Acc) {
          s_acc[n][0] *= sc_log2; s_acc[n][1] *= sc_log2;
          s_acc[n][2] *= sc_log2; s_acc[n][3] *= sc_log2;
        }
        lma = fmaxf(lma, fmaxf(s_acc[n][0], s_acc[n][1]));
        lmb = fmaxf(lmb, fmaxf(s_acc[n][2], s_acc[n][3]));
      }
    } else {
      const int pos_lo = vq_lo ? (prefix_len + (fq_lo / gqa)) : -1;
      const int pos_hi = vq_hi ? (prefix_len + (fq_hi / gqa)) : -1;
      const int min_p_lo = is_sliding ? max(0, pos_lo - sliding_window + 1) : 0;
      const int min_p_hi = is_sliding ? max(0, pos_hi - sliding_window + 1) : 0;
      auto eval_s = [&](float raw_s) -> float {
        if constexpr (kFastF16Acc) {
          return no_softcap ? raw_s : (softcap * tanhf(raw_s / softcap) * kLog2e);
        } else {
          if (no_softcap) return raw_s * sc_log2;
          return softcap * tanhf((raw_s * attn_scale) / softcap) * kLog2e;
        }
      };
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int tc0 = t0 + n * 8 + 2 * t_id;
        const int tc1 = tc0 + 1;
        if (vq_lo && tc0 < cta_t_end && tc0 >= min_p_lo && tc0 <= pos_lo) {
          const float v = eval_s(s_acc[n][0]); s_acc[n][0] = v; lma = fmaxf(lma, v);
        } else { s_acc[n][0] = -1e30f; }
        if (vq_lo && tc1 < cta_t_end && tc1 >= min_p_lo && tc1 <= pos_lo) {
          const float v = eval_s(s_acc[n][1]); s_acc[n][1] = v; lma = fmaxf(lma, v);
        } else { s_acc[n][1] = -1e30f; }
        if (vq_hi && tc0 < cta_t_end && tc0 >= min_p_hi && tc0 <= pos_hi) {
          const float v = eval_s(s_acc[n][2]); s_acc[n][2] = v; lmb = fmaxf(lmb, v);
        } else { s_acc[n][2] = -1e30f; }
        if (vq_hi && tc1 < cta_t_end && tc1 >= min_p_hi && tc1 <= pos_hi) {
          const float v = eval_s(s_acc[n][3]); s_acc[n][3] = v; lmb = fmaxf(lmb, v);
        } else { s_acc[n][3] = -1e30f; }
      }
    }

    lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 1));
    lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 2));
    lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 1));
    lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 2));

    const float new_m_lo = fmaxf(row_m_lo, lma);
    const float new_m_hi = fmaxf(row_m_hi, lmb);
    const float alpha_lo = (new_m_lo > row_m_lo && row_l_lo > 0.0f) ? exp2f(row_m_lo - new_m_lo) : 1.0f;
    const float alpha_hi = (new_m_hi > row_m_hi && row_l_hi > 0.0f) ? exp2f(row_m_hi - new_m_hi) : 1.0f;
    if (alpha_lo != 1.0f || alpha_hi != 1.0f) {
#pragma unroll
      for (int d8 = 0; d8 < 16; ++d8) {
        o_acc[d8][0] *= alpha_lo; o_acc[d8][1] *= alpha_lo;
        o_acc[d8][2] *= alpha_hi; o_acc[d8][3] *= alpha_hi;
      }
    }

    float pa_sum = 0.0f;
    float pb_sum = 0.0f;
    uint32_t p_a[2][4];
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const int n0 = 2 * kh;
      const int n1 = n0 + 1;
      float p00, p01, p02, p03, p10, p11, p12, p13;
      if (all_in_win) {
        p00 = exp2f(s_acc[n0][0] - new_m_lo); p01 = exp2f(s_acc[n0][1] - new_m_lo);
        p02 = exp2f(s_acc[n0][2] - new_m_hi); p03 = exp2f(s_acc[n0][3] - new_m_hi);
        p10 = exp2f(s_acc[n1][0] - new_m_lo); p11 = exp2f(s_acc[n1][1] - new_m_lo);
        p12 = exp2f(s_acc[n1][2] - new_m_hi); p13 = exp2f(s_acc[n1][3] - new_m_hi);
      } else {
        p00 = (s_acc[n0][0] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n0][0] - new_m_lo) : 0.0f;
        p01 = (s_acc[n0][1] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n0][1] - new_m_lo) : 0.0f;
        p02 = (s_acc[n0][2] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n0][2] - new_m_hi) : 0.0f;
        p03 = (s_acc[n0][3] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n0][3] - new_m_hi) : 0.0f;
        p10 = (s_acc[n1][0] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n1][0] - new_m_lo) : 0.0f;
        p11 = (s_acc[n1][1] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n1][1] - new_m_lo) : 0.0f;
        p12 = (s_acc[n1][2] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n1][2] - new_m_hi) : 0.0f;
        p13 = (s_acc[n1][3] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n1][3] - new_m_hi) : 0.0f;
      }
      pa_sum += (p00 + p01) + (p10 + p11);
      pb_sum += (p02 + p03) + (p12 + p13);
      const __half2 h0 = __floats2half2_rn(p00, p01);
      const __half2 h1 = __floats2half2_rn(p02, p03);
      const __half2 h2 = __floats2half2_rn(p10, p11);
      const __half2 h3 = __floats2half2_rn(p12, p13);
      p_a[kh][0] = *reinterpret_cast<const uint32_t*>(&h0);
      p_a[kh][1] = *reinterpret_cast<const uint32_t*>(&h1);
      p_a[kh][2] = *reinterpret_cast<const uint32_t*>(&h2);
      p_a[kh][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }
    pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 1);
    pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 2);
    pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 1);
    pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 2);
    row_m_lo = new_m_lo; row_l_lo = row_l_lo * alpha_lo + pa_sum;
    row_m_hi = new_m_hi; row_l_hi = row_l_hi * alpha_hi + pb_sum;

    if constexpr (!KV_INT8 && !KV_FP4) {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();  // Barrier #1: V[t0] ready in sm.kv[1], and all warps done reading sm.kv[0]!

    // 5. Issue K[t0+kBK] DRAM loads BEFORE P*V so K latency hides completely behind all 32 P*V MMAs!
    const bool has_next = (t0 + kBK < cta_t_end);
    RawKvI8 k_raw;
    if (has_next) {
      if constexpr (KV_INT8 || KV_FP4) {
        issue_kv_i8(t0 + kBK, k_cache_raw, k_scale_cache, k_raw);
      } else {
        issue_kv_f16_async(0, t0 + kBK, k_cache_raw);
      }
    }

    // 6. P[16, 32] * V[32, 128] from sm.kv[1] -> o_acc[16][4]!
    if constexpr (kFastF16Acc) {
#pragma unroll
      for (int d16 = 0; d16 < 8; ++d16) {
        const int vc = 2 * d16 + q_hi_c8;
        uint32_t vb[4];
        uint32_t t0_0 = 0u, t0_1 = 0u, t1_0 = 0u, t1_1 = 0u;
        vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv[1] + fa86_a128_16B(lane & 15, vc));
        vx::gpu::mma_m16n8k16_f16_f16(t0_0, t0_1, p_a[0][0], p_a[0][1], p_a[0][2], p_a[0][3], vb[0], vb[1]);
        vx::gpu::mma_m16n8k16_f16_f16(t1_0, t1_1, p_a[0][0], p_a[0][1], p_a[0][2], p_a[0][3], vb[2], vb[3]);
        vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv[1] + fa86_a128_16B(16 + (lane & 15), vc));
        vx::gpu::mma_m16n8k16_f16_f16(t0_0, t0_1, p_a[1][0], p_a[1][1], p_a[1][2], p_a[1][3], vb[0], vb[1]);
        vx::gpu::mma_m16n8k16_f16_f16(t1_0, t1_1, p_a[1][0], p_a[1][1], p_a[1][2], p_a[1][3], vb[2], vb[3]);
        const int d8_0 = 2 * d16, d8_1 = d8_0 + 1;
        const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&t0_0));
        const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&t0_1));
        const float2 b01 = __half22float2(*reinterpret_cast<const __half2*>(&t1_0));
        const float2 b23 = __half22float2(*reinterpret_cast<const __half2*>(&t1_1));
        o_acc[d8_0][0] += a01.x; o_acc[d8_0][1] += a01.y; o_acc[d8_0][2] += a23.x; o_acc[d8_0][3] += a23.y;
        o_acc[d8_1][0] += b01.x; o_acc[d8_1][1] += b01.y; o_acc[d8_1][2] += b23.x; o_acc[d8_1][3] += b23.y;
      }
    } else {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const int vr = kh * 16 + (lane & 15);
#pragma unroll
        for (int d16 = 0; d16 < 8; ++d16) {
          uint32_t vb[4];
          const int vc = 2 * d16 + q_hi_c8;
          vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv[1] + fa86_a128_16B(vr, vc));
          const int d8_0 = 2 * d16, d8_1 = d8_0 + 1;
          vx::gpu::mma_m16n8k16_f32_f16(o_acc[d8_0][0], o_acc[d8_0][1], o_acc[d8_0][2], o_acc[d8_0][3],
                                        p_a[kh][0], p_a[kh][1], p_a[kh][2], p_a[kh][3], vb[0], vb[1]);
          vx::gpu::mma_m16n8k16_f32_f16(o_acc[d8_1][0], o_acc[d8_1][1], o_acc[d8_1][2], o_acc[d8_1][3],
                                        p_a[kh][0], p_a[kh][1], p_a[kh][2], p_a[kh][3], vb[2], vb[3]);
        }
      }
    }

    if (has_next) {
      if constexpr (KV_INT8 || KV_FP4) {
        store_kv_i8(0, t0 + kBK, k_raw);
      } else {
        vx::gpu::cp_async_wait<0>();
      }
      __syncthreads();  // Barrier #2: K[t0+kBK] ready in sm.kv[0], and all warps done reading sm.kv[1]!
    }
  }

  // Epilogue: normalize & write directly from registers via coalesced float2 stores!
  const float inv_l_lo = (row_l_lo > 0.0f) ? (1.0f / row_l_lo) : 0.0f;
  const float inv_l_hi = (row_l_hi > 0.0f) ? (1.0f / row_l_hi) : 0.0f;
  if (vq_lo) {
    const int q_m = fq_lo / gqa;
    const int q_h = hkv * gqa + (fq_lo - q_m * gqa);
    float* out_lo = attn_out + (static_cast<size_t>(q_m) * n_head + q_h) * kD;
#pragma unroll
    for (int d8 = 0; d8 < 16; ++d8) {
      *reinterpret_cast<float2*>(out_lo + d8 * 8 + 2 * t_id) =
          make_float2(o_acc[d8][0] * inv_l_lo, o_acc[d8][1] * inv_l_lo);
    }
  }
  if (vq_hi) {
    const int q_m = fq_hi / gqa;
    const int q_h = hkv * gqa + (fq_hi - q_m * gqa);
    float* out_hi = attn_out + (static_cast<size_t>(q_m) * n_head + q_h) * kD;
#pragma unroll
    for (int d8 = 0; d8 < 16; ++d8) {
      *reinterpret_cast<float2*>(out_hi + d8 * 8 + 2 * t_id) =
          make_float2(o_acc[d8][2] * inv_l_hi, o_acc[d8][3] * inv_l_hi);
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M; (void)prefix_len;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap; (void)attn_out;
  (void)k_scale_cache; (void)v_scale_cache; (void)block_table;
#endif
}

// ---- 3a2. Ampere sm_80/sm_86 2x Full-Rate `m16n8k16` FlashPrefill for Gemma 4 `head_dim == 256` & `head_dim == 512` ----
// Supports Single-Seq Causal Prefill, Multi-Seq Batched Causal Prefill (`IS_BATCH=true`), Paged KV (`block_table`),
// L2-Adaptive `HEAD_GROUPED` scheduling, and Gemma 4 Bidirectional Vision Blocks (`vision_block_id`)!
__device__ __forceinline__ int fa80_off256(int row, int col_h) {
  return row * 256 + ((col_h & 128) | ((((col_h & 127) >> 3) ^ (row & 7)) << 3) | (col_h & 7));
}

__device__ __forceinline__ int fa80_off512(int row, int col_h) {
  return row * 512 + ((col_h & 384) | ((((col_h & 127) >> 3) ^ (row & 7)) << 3) | (col_h & 7));
}

struct alignas(16) FlashPrefillSm86D256Smem {
  __half q[64 * 256];    // 32,768 B (fa80_off256)
  __half kv[32 * 256];   // 16,384 B (fa80_off256)
};
static_assert(sizeof(FlashPrefillSm86D256Smem) == 49152, "FlashPrefillSm86D256Smem must be exact 48 KiB (2 CTAs/SM on sm_86)");

template <bool KV_INT8 = false, bool HEAD_GROUPED = false, bool IS_BATCH = false, bool KV_FP4 = false, bool FAST_F16_ACC = false>
static __global__ void __launch_bounds__(128, 2) k_flash_prefill_m16n8k16_d256_sm86(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M_or_nseqs, int prefix_or_tps,
    const BatchSeqDesc* __restrict__ seqs,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ block_tables = nullptr,
    int block_table_stride = 0,
    const int32_t* __restrict__ vision_block_id = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  static constexpr int kBQ = 64;
  static constexpr int kBK = 32;
  static constexpr int kD = 256;
  static constexpr float kLog2e = 1.4426950408889634f;
  static constexpr bool kFastF16Acc = FAST_F16_ACC;

  extern __shared__ __align__(16) uint8_t raw_d256_smem[];
  auto& sm = *reinterpret_cast<FlashPrefillSm86D256Smem*>(raw_d256_smem);

  const int hkv = static_cast<int>(HEAD_GROUPED ? blockIdx.y : blockIdx.x);
  const int gqa = n_head / n_head_kv;
  int m0 = 0, M = M_or_nseqs, prefix_len = prefix_or_tps, kv_base = 0;
  int rev_q = 0;
  const int32_t* bt_ptr = block_tables;
  if constexpr (IS_BATCH) {
    const int tiles_per_seq = prefix_or_tps;
    const int by = static_cast<int>(blockIdx.y);
    const int seq = by / tiles_per_seq;
    const int q_tile = by - seq * tiles_per_seq;
    if (seq >= M_or_nseqs) return;
    const BatchSeqDesc sd = seqs[seq];
    m0 = sd.tok_offset;
    M = sd.tok_count;
    prefix_len = sd.prefix_len;
    kv_base = sd.kv_base;
    rev_q = tiles_per_seq - 1 - q_tile;
    bt_ptr = (block_table_stride > 0 && block_tables != nullptr)
                 ? (block_tables + static_cast<size_t>(kv_base) * block_table_stride)
                 : nullptr;
  } else {
    rev_q = HEAD_GROUPED ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x))
                         : (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y));
  }
  const int total_q = M * gqa;
  const int base_flat_q = rev_q * kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;

  const float q_pre_sc = kFastF16Acc ? (0.5f * attn_scale) : 1.0f;
  const float kPostScale = kFastF16Acc ? 2.0f : attn_scale;
  const float kPostLog2 = kPostScale * kLog2e;

  for (int idx = tid; idx < kBQ * (kD / 8); idx += 128) {
    const int rq = idx >> 5;
    const int d8 = (idx & 31) << 3;
    const int flat_q = base_flat_q + rq;
    union { uint4 u4; __half2 h2[4]; } dst;
    dst.u4 = make_uint4(0u, 0u, 0u, 0u);
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float* qp = q + (static_cast<size_t>(m0 + q_m) * n_head + q_h) * kD + d8;
      const float4 q0 = __ldg(reinterpret_cast<const float4*>(qp));
      const float4 q1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
      dst.h2[0] = __floats2half2_rn(q0.x * q_pre_sc, q0.y * q_pre_sc);
      dst.h2[1] = __floats2half2_rn(q0.z * q_pre_sc, q0.w * q_pre_sc);
      dst.h2[2] = __floats2half2_rn(q1.x * q_pre_sc, q1.y * q_pre_sc);
      dst.h2[3] = __floats2half2_rn(q1.z * q_pre_sc, q1.w * q_pre_sc);
    }
    *reinterpret_cast<uint4*>(sm.q + fa80_off256(rq, d8)) = dst.u4;
  }

  const int first_pos = prefix_len + (base_flat_q / gqa);
  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int last_pos = prefix_len + (last_flat_q / gqa);
  const int cta_t_start = is_sliding ? max(0, first_pos - sliding_window + 1) : 0;
  int cta_t_end = min(prefix_len + M, last_pos + 1);
  if (!IS_BATCH && vision_block_id != nullptr && last_pos >= prefix_len) {
    const int lb = vision_block_id[last_pos - prefix_len];
    if (lb >= 0) {
      const int win_end = is_sliding ? min(prefix_len + M, last_pos + sliding_window) : (prefix_len + M);
      while (cta_t_end < win_end && vision_block_id[cta_t_end - prefix_len] == lb) ++cta_t_end;
    }
  }
  const int cta_full_min_t = is_sliding ? max(0, last_pos - sliding_window + 1) : 0;
  const int warp_flat_base = base_flat_q + warp * 16;
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);
  const bool no_softcap = (softcap <= 0.0f);

  const int fq0 = warp_flat_base + g;
  const int fq1 = warp_flat_base + 8 + g;
  const bool vq0 = (fq0 < total_q);
  const bool vq1 = (fq1 < total_q);
  const int pq0 = vq0 ? (prefix_len + (fq0 / gqa)) : -1;
  const int pq1 = vq1 ? (prefix_len + (fq1 / gqa)) : -1;
  const int mp0 = is_sliding ? max(0, pq0 - sliding_window + 1) : 0;
  const int mp1 = is_sliding ? max(0, pq1 - sliding_window + 1) : 0;
  const int vb0 = (!IS_BATCH && vision_block_id != nullptr && vq0 && pq0 >= prefix_len) ? vision_block_id[pq0 - prefix_len] : -1;
  const int vb1 = (!IS_BATCH && vision_block_id != nullptr && vq1 && pq1 >= prefix_len) ? vision_block_id[pq1 - prefix_len] : -1;

  const int a_mat = lane >> 3;
  const int a_row_off = (lane & 7) + ((a_mat & 1) << 3);
  const int a_col_h = (a_mat >> 1) * 8;
  const int b_row_off = lane & 7;
  const int b_col_h = ((lane >> 3) & 1) * 8;

  float o_acc[32][4];
#pragma unroll
  for (int n = 0; n < 32; ++n) {
    o_acc[n][0] = 0.0f; o_acc[n][1] = 0.0f; o_acc[n][2] = 0.0f; o_acc[n][3] = 0.0f;
  }
  float row_m0 = -1e30f, row_l0 = 0.0f;
  float row_m1 = -1e30f, row_l1 = 0.0f;

  const int t_begin = (cta_t_start / kBK) * kBK;
  const int v_d8 = (tid & 31) << 3;
  const int k_base_tid = tid >> 5;

  auto resolve_slot = [&](int t) -> int {
    if (t < cta_t_start || t >= cta_t_end) return -1;
    if (bt_ptr != nullptr) {
      const int bid = bt_ptr[t >> 4];
      return (bid >= 0) ? ((bid << 4) + (t & 15)) : -1;
    }
    return kv_base + (is_sliding ? (t % kv_ring_cap) : t);
  };

  for (int t0 = t_begin; t0 < cta_t_end; t0 += kBK) {
#pragma unroll 2
    for (int u = 0; u < 8; ++u) {
      const int k = k_base_tid + u * 4;
      const int slot = resolve_slot(t0 + k);
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        if constexpr (KV_FP4) {
          const size_t byte_off = head_idx * (kD >> 1) + (v_d8 >> 1);
          const size_t sc_idx = head_idx * (kD >> 5) + (v_d8 >> 5);
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[sc_idx]));
          const uint32_t rk = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_cache_raw) + byte_off));
          kv4 = fp4x8_to_half8_scaled(rk, ks2);
        } else if constexpr (KV_INT8) {
          const size_t elem_off = head_idx * kD + v_d8;
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[head_idx]));
          const uint2 rk = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(k_cache_raw) + elem_off));
          kv4 = int8x8_to_half8_scaled(rk, ks2);
        } else {
          const size_t elem_off = head_idx * kD + v_d8;
          kv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.kv + fa80_off256(k, v_d8)) = kv4;
    }
    __syncthreads();

    float s_acc[4][4];
    if constexpr (kFastF16Acc) {
      uint32_t s_h2[4][2] = {};
#pragma unroll 2
      for (int ks = 0; ks < kD / 16; ++ks) {
        const int kd = ks * 16;
        uint32_t qa[4];
        vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa80_off256(warp * 16 + a_row_off, kd + a_col_h));
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          uint32_t kb[2];
          vx::gpu::ldmatrix_m8n8_x2_b16(kb, sm.kv + fa80_off256(nt * 8 + b_row_off, kd + b_col_h));
          vx::gpu::mma_m16n8k16_f16_f16(s_h2[nt][0], s_h2[nt][1], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
        }
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[nt][0]));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[nt][1]));
        s_acc[nt][0] = f0.x; s_acc[nt][1] = f0.y;
        s_acc[nt][2] = f1.x; s_acc[nt][3] = f1.y;
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
      }
#pragma unroll 2
      for (int ks = 0; ks < kD / 16; ++ks) {
        const int kd = ks * 16;
        uint32_t qa[4];
        vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa80_off256(warp * 16 + a_row_off, kd + a_col_h));
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          uint32_t kb[2];
          vx::gpu::ldmatrix_m8n8_x2_b16(kb, sm.kv + fa80_off256(nt * 8 + b_row_off, kd + b_col_h));
          vx::gpu::mma_m16n8k16_f32_f16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                        qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
        }
      }
    }
    __syncthreads();

#pragma unroll 2
    for (int u = 0; u < 8; ++u) {
      const int k = k_base_tid + u * 4;
      const int slot = resolve_slot(t0 + k);
      uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        if constexpr (KV_FP4) {
          const size_t byte_off = head_idx * (kD >> 1) + (v_d8 >> 1);
          const size_t sc_idx = head_idx * (kD >> 5) + (v_d8 >> 5);
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[sc_idx]));
          const uint32_t rv = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_cache_raw) + byte_off));
          vv4 = fp4x8_to_half8_scaled(rv, vs2);
        } else if constexpr (KV_INT8) {
          const size_t elem_off = head_idx * kD + v_d8;
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[head_idx]));
          const uint2 rv = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(v_cache_raw) + elem_off));
          vv4 = int8x8_to_half8_scaled(rv, vs2);
        } else {
          const size_t elem_off = head_idx * kD + v_d8;
          vv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.kv + fa80_off256(k, v_d8)) = vv4;
    }

    const bool all_in_win = (IS_BATCH || vision_block_id == nullptr) && no_softcap &&
                            (t0 >= cta_full_min_t) && (t0 + kBK <= first_pos) && all_valid_warp;
    float lm0 = -1e30f, lm1 = -1e30f;
    if (all_in_win) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        s_acc[nt][0] *= kPostLog2; s_acc[nt][1] *= kPostLog2;
        s_acc[nt][2] *= kPostLog2; s_acc[nt][3] *= kPostLog2;
        lm0 = fmaxf(lm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
        lm1 = fmaxf(lm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = t0 + nt * 8 + 2 * t4 + e;
          const int tb = (!IS_BATCH && vision_block_id != nullptr && t >= prefix_len && t < prefix_len + M)
                             ? vision_block_id[t - prefix_len]
                             : -1;
          const bool ok0 = vq0 && model::gemma4_flash_prefill_mask_allows(
                                      t, pq0, mp0, cta_t_end, vb0, tb, is_sliding, sliding_window);
          if (ok0) {
            float v = s_acc[nt][e] * kPostScale;
            if (!no_softcap) v = softcap * fast_tanhf(v / softcap);
            v *= kLog2e;
            s_acc[nt][e] = v;
            lm0 = fmaxf(lm0, v);
          } else {
            s_acc[nt][e] = -1e30f;
          }
          const bool ok1 = vq1 && model::gemma4_flash_prefill_mask_allows(
                                      t, pq1, mp1, cta_t_end, vb1, tb, is_sliding, sliding_window);
          if (ok1) {
            float v = s_acc[nt][2 + e] * kPostScale;
            if (!no_softcap) v = softcap * fast_tanhf(v / softcap);
            v *= kLog2e;
            s_acc[nt][2 + e] = v;
            lm1 = fmaxf(lm1, v);
          } else {
            s_acc[nt][2 + e] = -1e30f;
          }
        }
      }
    }
    lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 1));
    lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 2));
    lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 1));
    lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 2));

    const float new_m0 = fmaxf(row_m0, lm0);
    const float new_m1 = fmaxf(row_m1, lm1);
    const float alpha0 = (new_m0 > row_m0 && row_l0 > 0.0f) ? exp2f(row_m0 - new_m0) : 1.0f;
    const float alpha1 = (new_m1 > row_m1 && row_l1 > 0.0f) ? exp2f(row_m1 - new_m1) : 1.0f;
    if (alpha0 != 1.0f || alpha1 != 1.0f) {
#pragma unroll
      for (int n = 0; n < 32; ++n) {
        o_acc[n][0] *= alpha0; o_acc[n][1] *= alpha0;
        o_acc[n][2] *= alpha1; o_acc[n][3] *= alpha1;
      }
    }

    float p_sum0 = 0.0f, p_sum1 = 0.0f;
    uint32_t pa[2][4];
#pragma unroll
    for (int k16 = 0; k16 < 2; ++k16) {
      float pv[2][4];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int nt = k16 * 2 + j;
        if (all_in_win) {
          pv[j][0] = exp2f(s_acc[nt][0] - new_m0); pv[j][1] = exp2f(s_acc[nt][1] - new_m0);
          pv[j][2] = exp2f(s_acc[nt][2] - new_m1); pv[j][3] = exp2f(s_acc[nt][3] - new_m1);
        } else {
          pv[j][0] = (s_acc[nt][0] > -1e29f && new_m0 > -1e29f) ? exp2f(s_acc[nt][0] - new_m0) : 0.0f;
          pv[j][1] = (s_acc[nt][1] > -1e29f && new_m0 > -1e29f) ? exp2f(s_acc[nt][1] - new_m0) : 0.0f;
          pv[j][2] = (s_acc[nt][2] > -1e29f && new_m1 > -1e29f) ? exp2f(s_acc[nt][2] - new_m1) : 0.0f;
          pv[j][3] = (s_acc[nt][3] > -1e29f && new_m1 > -1e29f) ? exp2f(s_acc[nt][3] - new_m1) : 0.0f;
        }
        p_sum0 += pv[j][0] + pv[j][1];
        p_sum1 += pv[j][2] + pv[j][3];
      }
      const __half2 h0 = __floats2half2_rn(pv[0][0], pv[0][1]);
      const __half2 h1 = __floats2half2_rn(pv[0][2], pv[0][3]);
      const __half2 h2 = __floats2half2_rn(pv[1][0], pv[1][1]);
      const __half2 h3 = __floats2half2_rn(pv[1][2], pv[1][3]);
      pa[k16][0] = *reinterpret_cast<const uint32_t*>(&h0);
      pa[k16][1] = *reinterpret_cast<const uint32_t*>(&h1);
      pa[k16][2] = *reinterpret_cast<const uint32_t*>(&h2);
      pa[k16][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }
    p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 1);
    p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 2);
    p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 1);
    p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 2);
    row_m0 = new_m0; row_l0 = row_l0 * alpha0 + p_sum0;
    row_m1 = new_m1; row_l1 = row_l1 * alpha1 + p_sum1;

    __syncthreads();

    if constexpr (kFastF16Acc) {
#pragma unroll
      for (int dg = 0; dg < 16; ++dg) {
        uint32_t ot0_0 = 0u, ot0_1 = 0u, ot1_0 = 0u, ot1_1 = 0u;
#pragma unroll
        for (int k16 = 0; k16 < 2; ++k16) {
          uint32_t vb[4];
          vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa80_off256(k16 * 16 + a_row_off, dg * 16 + a_col_h));
          vx::gpu::mma_m16n8k16_f16_f16(ot0_0, ot0_1, pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[0], vb[1]);
          vx::gpu::mma_m16n8k16_f16_f16(ot1_0, ot1_1, pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[2], vb[3]);
        }
        const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&ot0_0));
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&ot0_1));
        const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&ot1_0));
        const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&ot1_1));
        o_acc[dg * 2 + 0][0] += f00.x; o_acc[dg * 2 + 0][1] += f00.y;
        o_acc[dg * 2 + 0][2] += f01.x; o_acc[dg * 2 + 0][3] += f01.y;
        o_acc[dg * 2 + 1][0] += f10.x; o_acc[dg * 2 + 1][1] += f10.y;
        o_acc[dg * 2 + 1][2] += f11.x; o_acc[dg * 2 + 1][3] += f11.y;
      }
    } else {
#pragma unroll
      for (int k16 = 0; k16 < 2; ++k16) {
#pragma unroll
        for (int dg = 0; dg < 16; ++dg) {
          uint32_t vb[4];
          vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa80_off256(k16 * 16 + a_row_off, dg * 16 + a_col_h));
          vx::gpu::mma_m16n8k16_f32_f16(
              o_acc[dg * 2 + 0][0], o_acc[dg * 2 + 0][1], o_acc[dg * 2 + 0][2], o_acc[dg * 2 + 0][3],
              pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[0], vb[1]);
          vx::gpu::mma_m16n8k16_f32_f16(
              o_acc[dg * 2 + 1][0], o_acc[dg * 2 + 1][1], o_acc[dg * 2 + 1][2], o_acc[dg * 2 + 1][3],
              pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[2], vb[3]);
        }
      }
    }
    __syncthreads();
  }

  const float inv_l0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
  const float inv_l1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
  if (vq0) {
    const int q_m0 = fq0 / gqa;
    const int q_h0 = hkv * gqa + (fq0 - q_m0 * gqa);
    float* out0 = attn_out + (static_cast<size_t>(m0 + q_m0) * n_head + q_h0) * kD;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
      *reinterpret_cast<float2*>(out0 + n * 8 + 2 * t4) =
          make_float2(o_acc[n][0] * inv_l0, o_acc[n][1] * inv_l0);
    }
  }
  if (vq1) {
    const int q_m1 = fq1 / gqa;
    const int q_h1 = hkv * gqa + (fq1 - q_m1 * gqa);
    float* out1 = attn_out + (static_cast<size_t>(m0 + q_m1) * n_head + q_h1) * kD;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
      *reinterpret_cast<float2*>(out1 + n * 8 + 2 * t4) =
          make_float2(o_acc[n][2] * inv_l1, o_acc[n][3] * inv_l1);
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M_or_nseqs; (void)prefix_or_tps; (void)seqs;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap; (void)attn_out;
  (void)k_scale_cache; (void)v_scale_cache; (void)block_tables; (void)block_table_stride; (void)vision_block_id;
#endif
}

struct alignas(16) FlashPrefillSm86D512Smem {
  __half q[64 * 512];              // 65,536 B (fa80_off512)
  union {
    __half kv[32 * 512];           // 32,768 B (fa80_off512; K or V tile)
    float qk_half[4][2][32][16];   // 16,384 B (Split-D QK partial sum exchange)
  } u;
};
static_assert(sizeof(FlashPrefillSm86D512Smem) == 98304, "FlashPrefillSm86D512Smem must be exact 96 KiB (<= 99 KiB sm_86 opt-in)");

template <bool KV_INT8 = false, bool HEAD_GROUPED = false, bool IS_BATCH = false, bool KV_FP4 = false, bool FAST_F16_ACC = false>
static __global__ void __launch_bounds__(256, 1) k_flash_prefill_m16n8k16_d512_sm86(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M_or_nseqs, int prefix_or_tps,
    const BatchSeqDesc* __restrict__ seqs,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ block_tables = nullptr,
    int block_table_stride = 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  static constexpr int kBQ = 64;
  static constexpr int kBK = 32;
  static constexpr int kD = 512;
  static constexpr float kLog2e = 1.4426950408889634f;
  static constexpr bool kFastF16Acc = FAST_F16_ACC;

  extern __shared__ __align__(16) uint8_t raw_d512_smem[];
  auto& sm = *reinterpret_cast<FlashPrefillSm86D512Smem*>(raw_d512_smem);

  const int hkv = static_cast<int>(HEAD_GROUPED ? blockIdx.y : blockIdx.x);
  const int gqa = n_head / n_head_kv;
  int m0 = 0, M = M_or_nseqs, prefix_len = prefix_or_tps, kv_base = 0;
  int rev_q = 0;
  const int32_t* bt_ptr = block_tables;
  if constexpr (IS_BATCH) {
    const int tiles_per_seq = prefix_or_tps;
    const int by = static_cast<int>(blockIdx.y);
    const int seq = by / tiles_per_seq;
    const int q_tile = by - seq * tiles_per_seq;
    if (seq >= M_or_nseqs) return;
    const BatchSeqDesc sd = seqs[seq];
    m0 = sd.tok_offset;
    M = sd.tok_count;
    prefix_len = sd.prefix_len;
    kv_base = sd.kv_base;
    rev_q = tiles_per_seq - 1 - q_tile;
    bt_ptr = (block_table_stride > 0 && block_tables != nullptr)
                 ? (block_tables + static_cast<size_t>(kv_base) * block_table_stride)
                 : nullptr;
  } else {
    rev_q = HEAD_GROUPED ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x))
                         : (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y));
  }
  const int total_q = M * gqa;
  const int base_flat_q = rev_q * kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int q_warp = warp >> 1;    // 0..3 (16 Q rows each)
  const int d_half = warp & 1;     // 0: [0..255], 1: [256..511]
  const int d_base = d_half * 256;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;

  const float q_pre_sc = kFastF16Acc ? (0.25f * attn_scale) : 1.0f;
  const float kPostScale = kFastF16Acc ? 4.0f : attn_scale;
  const float kPostLog2 = kPostScale * kLog2e;

  for (int idx = tid; idx < kBQ * (kD / 8); idx += 256) {
    const int rq = idx >> 6;
    const int d8 = (idx & 63) << 3;
    const int flat_q = base_flat_q + rq;
    union { uint4 u4; __half2 h2[4]; } dst;
    dst.u4 = make_uint4(0u, 0u, 0u, 0u);
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float* qp = q + (static_cast<size_t>(m0 + q_m) * n_head + q_h) * kD + d8;
      const float4 q0 = __ldg(reinterpret_cast<const float4*>(qp));
      const float4 q1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
      dst.h2[0] = __floats2half2_rn(q0.x * q_pre_sc, q0.y * q_pre_sc);
      dst.h2[1] = __floats2half2_rn(q0.z * q_pre_sc, q0.w * q_pre_sc);
      dst.h2[2] = __floats2half2_rn(q1.x * q_pre_sc, q1.y * q_pre_sc);
      dst.h2[3] = __floats2half2_rn(q1.z * q_pre_sc, q1.w * q_pre_sc);
    }
    *reinterpret_cast<uint4*>(sm.q + fa80_off512(rq, d8)) = dst.u4;
  }

  const int first_pos = prefix_len + (base_flat_q / gqa);
  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int last_pos = prefix_len + (last_flat_q / gqa);
  const int cta_t_start = is_sliding ? max(0, first_pos - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, last_pos + 1);
  const int cta_full_min_t = is_sliding ? max(0, last_pos - sliding_window + 1) : 0;
  const int warp_flat_base = base_flat_q + q_warp * 16;
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);
  const bool no_softcap = (softcap <= 0.0f);

  const int fq0 = warp_flat_base + g;
  const int fq1 = warp_flat_base + 8 + g;
  const bool vq0 = (fq0 < total_q);
  const bool vq1 = (fq1 < total_q);
  const int pq0 = vq0 ? (prefix_len + (fq0 / gqa)) : -1;
  const int pq1 = vq1 ? (prefix_len + (fq1 / gqa)) : -1;
  const int mp0 = is_sliding ? max(0, pq0 - sliding_window + 1) : 0;
  const int mp1 = is_sliding ? max(0, pq1 - sliding_window + 1) : 0;

  const int a_mat = lane >> 3;
  const int a_row_off = (lane & 7) + ((a_mat & 1) << 3);
  const int a_col_h = (a_mat >> 1) * 8;
  const int b_row_off = lane & 7;
  const int b_col_h = ((lane >> 3) & 1) * 8;

  float o_acc[32][4];
#pragma unroll
  for (int n = 0; n < 32; ++n) {
    o_acc[n][0] = 0.0f; o_acc[n][1] = 0.0f; o_acc[n][2] = 0.0f; o_acc[n][3] = 0.0f;
  }
  float row_m0 = -1e30f, row_l0 = 0.0f;
  float row_m1 = -1e30f, row_l1 = 0.0f;

  const int t_begin = (cta_t_start / kBK) * kBK;
  const int v_d8 = (tid & 63) << 3;
  const int k_base_tid = tid >> 6;

  auto resolve_slot = [&](int t) -> int {
    if (t < cta_t_start || t >= cta_t_end) return -1;
    if (bt_ptr != nullptr) {
      const int bid = bt_ptr[t >> 4];
      return (bid >= 0) ? ((bid << 4) + (t & 15)) : -1;
    }
    return kv_base + (is_sliding ? (t % kv_ring_cap) : t);
  };

  for (int t0 = t_begin; t0 < cta_t_end; t0 += kBK) {
#pragma unroll 2
    for (int u = 0; u < 8; ++u) {
      const int k = k_base_tid + u * 4;
      const int slot = resolve_slot(t0 + k);
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        if constexpr (KV_FP4) {
          const size_t byte_off = head_idx * (kD >> 1) + (v_d8 >> 1);
          const size_t sc_idx = head_idx * (kD >> 5) + (v_d8 >> 5);
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[sc_idx]));
          const uint32_t rk = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_cache_raw) + byte_off));
          kv4 = fp4x8_to_half8_scaled(rk, ks2);
        } else if constexpr (KV_INT8) {
          const size_t elem_off = head_idx * kD + v_d8;
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[head_idx]));
          const uint2 rk = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(k_cache_raw) + elem_off));
          kv4 = int8x8_to_half8_scaled(rk, ks2);
        } else {
          const size_t elem_off = head_idx * kD + v_d8;
          kv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.u.kv + fa80_off512(k, v_d8)) = kv4;
    }
    __syncthreads();

    float s_acc[4][4];
    if constexpr (kFastF16Acc) {
      uint32_t s_h2[4][2] = {};
#pragma unroll 2
      for (int ks = 0; ks < 16; ++ks) {
        const int kd = d_base + ks * 16;
        uint32_t qa[4];
        vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa80_off512(q_warp * 16 + a_row_off, kd + a_col_h));
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          uint32_t kb[2];
          vx::gpu::ldmatrix_m8n8_x2_b16(kb, sm.u.kv + fa80_off512(nt * 8 + b_row_off, kd + b_col_h));
          vx::gpu::mma_m16n8k16_f16_f16(s_h2[nt][0], s_h2[nt][1], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
        }
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[nt][0]));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[nt][1]));
        s_acc[nt][0] = f0.x; s_acc[nt][1] = f0.y;
        s_acc[nt][2] = f1.x; s_acc[nt][3] = f1.y;
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
      }
#pragma unroll 2
      for (int ks = 0; ks < 16; ++ks) {
        const int kd = d_base + ks * 16;
        uint32_t qa[4];
        vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa80_off512(q_warp * 16 + a_row_off, kd + a_col_h));
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          uint32_t kb[2];
          vx::gpu::ldmatrix_m8n8_x2_b16(kb, sm.u.kv + fa80_off512(nt * 8 + b_row_off, kd + b_col_h));
          vx::gpu::mma_m16n8k16_f32_f16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                        qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      *reinterpret_cast<float4*>(&sm.u.qk_half[q_warp][d_half][lane][nt * 4]) =
          make_float4(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
    }
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float4 p = *reinterpret_cast<const float4*>(&sm.u.qk_half[q_warp][1 - d_half][lane][nt * 4]);
      s_acc[nt][0] += p.x; s_acc[nt][1] += p.y; s_acc[nt][2] += p.z; s_acc[nt][3] += p.w;
    }
    __syncthreads();

#pragma unroll 2
    for (int u = 0; u < 8; ++u) {
      const int k = k_base_tid + u * 4;
      const int slot = resolve_slot(t0 + k);
      uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        if constexpr (KV_FP4) {
          const size_t byte_off = head_idx * (kD >> 1) + (v_d8 >> 1);
          const size_t sc_idx = head_idx * (kD >> 5) + (v_d8 >> 5);
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[sc_idx]));
          const uint32_t rv = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_cache_raw) + byte_off));
          vv4 = fp4x8_to_half8_scaled(rv, vs2);
        } else if constexpr (KV_INT8) {
          const size_t elem_off = head_idx * kD + v_d8;
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[head_idx]));
          const uint2 rv = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(v_cache_raw) + elem_off));
          vv4 = int8x8_to_half8_scaled(rv, vs2);
        } else {
          const size_t elem_off = head_idx * kD + v_d8;
          vv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.u.kv + fa80_off512(k, v_d8)) = vv4;
    }

    const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) && (t0 + kBK <= first_pos) && all_valid_warp;
    float lm0 = -1e30f, lm1 = -1e30f;
    if (all_in_win) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        s_acc[nt][0] *= kPostLog2; s_acc[nt][1] *= kPostLog2;
        s_acc[nt][2] *= kPostLog2; s_acc[nt][3] *= kPostLog2;
        lm0 = fmaxf(lm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
        lm1 = fmaxf(lm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = t0 + nt * 8 + 2 * t4 + e;
          if (vq0 && t < cta_t_end && t >= mp0 && t <= pq0) {
            float v = s_acc[nt][e] * kPostScale;
            if (!no_softcap) v = softcap * fast_tanhf(v / softcap);
            v *= kLog2e;
            s_acc[nt][e] = v;
            lm0 = fmaxf(lm0, v);
          } else {
            s_acc[nt][e] = -1e30f;
          }
          if (vq1 && t < cta_t_end && t >= mp1 && t <= pq1) {
            float v = s_acc[nt][2 + e] * kPostScale;
            if (!no_softcap) v = softcap * fast_tanhf(v / softcap);
            v *= kLog2e;
            s_acc[nt][2 + e] = v;
            lm1 = fmaxf(lm1, v);
          } else {
            s_acc[nt][2 + e] = -1e30f;
          }
        }
      }
    }
    lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 1));
    lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 2));
    lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 1));
    lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 2));

    const float new_m0 = fmaxf(row_m0, lm0);
    const float new_m1 = fmaxf(row_m1, lm1);
    const float alpha0 = (new_m0 > row_m0 && row_l0 > 0.0f) ? exp2f(row_m0 - new_m0) : 1.0f;
    const float alpha1 = (new_m1 > row_m1 && row_l1 > 0.0f) ? exp2f(row_m1 - new_m1) : 1.0f;
    if (alpha0 != 1.0f || alpha1 != 1.0f) {
#pragma unroll
      for (int n = 0; n < 32; ++n) {
        o_acc[n][0] *= alpha0; o_acc[n][1] *= alpha0;
        o_acc[n][2] *= alpha1; o_acc[n][3] *= alpha1;
      }
    }

    float p_sum0 = 0.0f, p_sum1 = 0.0f;
    uint32_t pa[2][4];
#pragma unroll
    for (int k16 = 0; k16 < 2; ++k16) {
      float pv[2][4];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int nt = k16 * 2 + j;
        if (all_in_win) {
          pv[j][0] = exp2f(s_acc[nt][0] - new_m0); pv[j][1] = exp2f(s_acc[nt][1] - new_m0);
          pv[j][2] = exp2f(s_acc[nt][2] - new_m1); pv[j][3] = exp2f(s_acc[nt][3] - new_m1);
        } else {
          pv[j][0] = (s_acc[nt][0] > -1e29f && new_m0 > -1e29f) ? exp2f(s_acc[nt][0] - new_m0) : 0.0f;
          pv[j][1] = (s_acc[nt][1] > -1e29f && new_m0 > -1e29f) ? exp2f(s_acc[nt][1] - new_m0) : 0.0f;
          pv[j][2] = (s_acc[nt][2] > -1e29f && new_m1 > -1e29f) ? exp2f(s_acc[nt][2] - new_m1) : 0.0f;
          pv[j][3] = (s_acc[nt][3] > -1e29f && new_m1 > -1e29f) ? exp2f(s_acc[nt][3] - new_m1) : 0.0f;
        }
        p_sum0 += pv[j][0] + pv[j][1];
        p_sum1 += pv[j][2] + pv[j][3];
      }
      const __half2 h0 = __floats2half2_rn(pv[0][0], pv[0][1]);
      const __half2 h1 = __floats2half2_rn(pv[0][2], pv[0][3]);
      const __half2 h2 = __floats2half2_rn(pv[1][0], pv[1][1]);
      const __half2 h3 = __floats2half2_rn(pv[1][2], pv[1][3]);
      pa[k16][0] = *reinterpret_cast<const uint32_t*>(&h0);
      pa[k16][1] = *reinterpret_cast<const uint32_t*>(&h1);
      pa[k16][2] = *reinterpret_cast<const uint32_t*>(&h2);
      pa[k16][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }
    p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 1);
    p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 2);
    p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 1);
    p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 2);
    row_m0 = new_m0; row_l0 = row_l0 * alpha0 + p_sum0;
    row_m1 = new_m1; row_l1 = row_l1 * alpha1 + p_sum1;

    __syncthreads();

    if constexpr (kFastF16Acc) {
#pragma unroll
      for (int dg = 0; dg < 16; ++dg) {
        uint32_t ot0_0 = 0u, ot0_1 = 0u, ot1_0 = 0u, ot1_1 = 0u;
#pragma unroll
        for (int k16 = 0; k16 < 2; ++k16) {
          uint32_t vb[4];
          vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.u.kv + fa80_off512(k16 * 16 + a_row_off, d_base + dg * 16 + a_col_h));
          vx::gpu::mma_m16n8k16_f16_f16(ot0_0, ot0_1, pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[0], vb[1]);
          vx::gpu::mma_m16n8k16_f16_f16(ot1_0, ot1_1, pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[2], vb[3]);
        }
        const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&ot0_0));
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&ot0_1));
        const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&ot1_0));
        const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&ot1_1));
        o_acc[dg * 2 + 0][0] += f00.x; o_acc[dg * 2 + 0][1] += f00.y;
        o_acc[dg * 2 + 0][2] += f01.x; o_acc[dg * 2 + 0][3] += f01.y;
        o_acc[dg * 2 + 1][0] += f10.x; o_acc[dg * 2 + 1][1] += f10.y;
        o_acc[dg * 2 + 1][2] += f11.x; o_acc[dg * 2 + 1][3] += f11.y;
      }
    } else {
#pragma unroll
      for (int k16 = 0; k16 < 2; ++k16) {
#pragma unroll
        for (int dg = 0; dg < 16; ++dg) {
          uint32_t vb[4];
          vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.u.kv + fa80_off512(k16 * 16 + a_row_off, d_base + dg * 16 + a_col_h));
          vx::gpu::mma_m16n8k16_f32_f16(
              o_acc[dg * 2 + 0][0], o_acc[dg * 2 + 0][1], o_acc[dg * 2 + 0][2], o_acc[dg * 2 + 0][3],
              pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[0], vb[1]);
          vx::gpu::mma_m16n8k16_f32_f16(
              o_acc[dg * 2 + 1][0], o_acc[dg * 2 + 1][1], o_acc[dg * 2 + 1][2], o_acc[dg * 2 + 1][3],
              pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[2], vb[3]);
        }
      }
    }
    __syncthreads();
  }

  const float inv_l0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
  const float inv_l1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
  if (vq0) {
    const int q_m0 = fq0 / gqa;
    const int q_h0 = hkv * gqa + (fq0 - q_m0 * gqa);
    float* out0 = attn_out + (static_cast<size_t>(m0 + q_m0) * n_head + q_h0) * kD + d_base;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
      *reinterpret_cast<float2*>(out0 + n * 8 + 2 * t4) =
          make_float2(o_acc[n][0] * inv_l0, o_acc[n][1] * inv_l0);
    }
  }
  if (vq1) {
    const int q_m1 = fq1 / gqa;
    const int q_h1 = hkv * gqa + (fq1 - q_m1 * gqa);
    float* out1 = attn_out + (static_cast<size_t>(m0 + q_m1) * n_head + q_h1) * kD + d_base;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
      *reinterpret_cast<float2*>(out1 + n * 8 + 2 * t4) =
          make_float2(o_acc[n][2] * inv_l1, o_acc[n][3] * inv_l1);
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M_or_nseqs; (void)prefix_or_tps; (void)seqs;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap; (void)attn_out;
  (void)k_scale_cache; (void)v_scale_cache; (void)block_tables; (void)block_table_stride;
#endif
}


// Turing sm_75 48 KiB (<= 50 KiB) Split-D `m16n8k16` FlashPrefill for Gemma 4 Global `D=512` (128T, kBQ=32, kBK=16)
struct alignas(16) FlashPrefillSm75D512Smem {
  __half q[32 * 512];              // 32,768 B (fa80_off512)
  union {
    __half kv[16 * 512];           // 16,384 B (fa80_off512; K or V tile)
    float qk_half[2][2][32][8];    //  4,096 B (Split-D QK partial sum exchange)
  } u;
};
static_assert(sizeof(FlashPrefillSm75D512Smem) == 49152, "FlashPrefillSm75D512Smem must be exact 48 KiB (<= 50 KiB sm_75)");

template <bool KV_INT8 = false, bool HEAD_GROUPED = false, bool IS_BATCH = false, bool KV_FP4 = false, bool FAST_F16_ACC = false>
static __global__ void __launch_bounds__(128, 1) k_flash_prefill_m16n8k16_d512_sm75(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M_or_nseqs, int prefix_or_tps,
    const BatchSeqDesc* __restrict__ seqs,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ block_tables = nullptr,
    int block_table_stride = 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  static constexpr int kBQ = 32;
  static constexpr int kBK = 16;
  static constexpr int kD = 512;
  static constexpr float kLog2e = 1.4426950408889634f;
  static constexpr bool kFastF16Acc = FAST_F16_ACC;

  extern __shared__ __align__(16) uint8_t raw_d512_smem[];
  auto& sm = *reinterpret_cast<FlashPrefillSm75D512Smem*>(raw_d512_smem);

  const int hkv = static_cast<int>(HEAD_GROUPED ? blockIdx.y : blockIdx.x);
  const int gqa = n_head / n_head_kv;
  int m0 = 0, M = M_or_nseqs, prefix_len = prefix_or_tps, kv_base = 0;
  int rev_q = 0;
  const int32_t* bt_ptr = block_tables;
  if constexpr (IS_BATCH) {
    const int tiles_per_seq = prefix_or_tps;
    const int by = static_cast<int>(blockIdx.y);
    const int seq = by / tiles_per_seq;
    const int q_tile = by - seq * tiles_per_seq;
    if (seq >= M_or_nseqs) return;
    const BatchSeqDesc sd = seqs[seq];
    m0 = sd.tok_offset;
    M = sd.tok_count;
    prefix_len = sd.prefix_len;
    kv_base = sd.kv_base;
    rev_q = tiles_per_seq - 1 - q_tile;
    bt_ptr = (block_table_stride > 0 && block_tables != nullptr)
                 ? (block_tables + static_cast<size_t>(kv_base) * block_table_stride)
                 : nullptr;
  } else {
    rev_q = HEAD_GROUPED ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x))
                         : (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y));
  }
  const int total_q = M * gqa;
  const int base_flat_q = rev_q * kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int q_warp = warp >> 1;    // 0..1 (16 Q rows each)
  const int d_half = warp & 1;     // 0: [0..255], 1: [256..511]
  const int d_base = d_half * 256;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;

  const float q_pre_sc = kFastF16Acc ? (0.25f * attn_scale) : 1.0f;
  const float kPostScale = kFastF16Acc ? 4.0f : attn_scale;
  const float kPostLog2 = kPostScale * kLog2e;

  for (int idx = tid; idx < kBQ * (kD / 8); idx += 128) {
    const int rq = idx >> 6;
    const int d8 = (idx & 63) << 3;
    const int flat_q = base_flat_q + rq;
    union { uint4 u4; __half2 h2[4]; } dst;
    dst.u4 = make_uint4(0u, 0u, 0u, 0u);
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float* qp = q + (static_cast<size_t>(m0 + q_m) * n_head + q_h) * kD + d8;
      const float4 q0 = __ldg(reinterpret_cast<const float4*>(qp));
      const float4 q1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
      dst.h2[0] = __floats2half2_rn(q0.x * q_pre_sc, q0.y * q_pre_sc);
      dst.h2[1] = __floats2half2_rn(q0.z * q_pre_sc, q0.w * q_pre_sc);
      dst.h2[2] = __floats2half2_rn(q1.x * q_pre_sc, q1.y * q_pre_sc);
      dst.h2[3] = __floats2half2_rn(q1.z * q_pre_sc, q1.w * q_pre_sc);
    }
    *reinterpret_cast<uint4*>(sm.q + fa80_off512(rq, d8)) = dst.u4;
  }

  const int first_pos = prefix_len + (base_flat_q / gqa);
  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int last_pos = prefix_len + (last_flat_q / gqa);
  const int cta_t_start = is_sliding ? max(0, first_pos - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, last_pos + 1);
  const int cta_full_min_t = is_sliding ? max(0, last_pos - sliding_window + 1) : 0;
  const int warp_flat_base = base_flat_q + q_warp * 16;
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);
  const bool no_softcap = (softcap <= 0.0f);

  const int fq0 = warp_flat_base + g;
  const int fq1 = warp_flat_base + 8 + g;
  const bool vq0 = (fq0 < total_q);
  const bool vq1 = (fq1 < total_q);
  const int pq0 = vq0 ? (prefix_len + (fq0 / gqa)) : -1;
  const int pq1 = vq1 ? (prefix_len + (fq1 / gqa)) : -1;
  const int mp0 = is_sliding ? max(0, pq0 - sliding_window + 1) : 0;
  const int mp1 = is_sliding ? max(0, pq1 - sliding_window + 1) : 0;

  const int a_mat = lane >> 3;
  const int a_row_off = (lane & 7) + ((a_mat & 1) << 3);
  const int a_col_h = (a_mat >> 1) * 8;
  const int b_row_off = lane & 7;
  const int b_col_h = ((lane >> 3) & 1) * 8;

  float o_acc[32][4];
#pragma unroll
  for (int n = 0; n < 32; ++n) {
    o_acc[n][0] = 0.0f; o_acc[n][1] = 0.0f; o_acc[n][2] = 0.0f; o_acc[n][3] = 0.0f;
  }
  float row_m0 = -1e30f, row_l0 = 0.0f;
  float row_m1 = -1e30f, row_l1 = 0.0f;

  const int t_begin = (cta_t_start / kBK) * kBK;
  const int v_d8 = (tid & 63) << 3;
  const int k_base_tid = tid >> 6;

  auto resolve_slot = [&](int t) -> int {
    if (t < cta_t_start || t >= cta_t_end) return -1;
    if (bt_ptr != nullptr) {
      const int bid = bt_ptr[t >> 4];
      return (bid >= 0) ? ((bid << 4) + (t & 15)) : -1;
    }
    return kv_base + (is_sliding ? (t % kv_ring_cap) : t);
  };

  for (int t0 = t_begin; t0 < cta_t_end; t0 += kBK) {
#pragma unroll 2
    for (int u = 0; u < 8; ++u) {
      const int k = k_base_tid + u * 2;
      const int slot = resolve_slot(t0 + k);
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        if constexpr (KV_FP4) {
          const size_t byte_off = head_idx * (kD >> 1) + (v_d8 >> 1);
          const size_t sc_idx = head_idx * (kD >> 5) + (v_d8 >> 5);
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[sc_idx]));
          const uint32_t rk = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_cache_raw) + byte_off));
          kv4 = fp4x8_to_half8_scaled(rk, ks2);
        } else if constexpr (KV_INT8) {
          const size_t elem_off = head_idx * kD + v_d8;
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[head_idx]));
          const uint2 rk = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(k_cache_raw) + elem_off));
          kv4 = int8x8_to_half8_scaled(rk, ks2);
        } else {
          const size_t elem_off = head_idx * kD + v_d8;
          kv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.u.kv + fa80_off512(k, v_d8)) = kv4;
    }
    __syncthreads();

    float s_acc[2][4];
    if constexpr (kFastF16Acc) {
      uint32_t s_h2[2][2] = {};
#pragma unroll 2
      for (int ks = 0; ks < 16; ++ks) {
        const int kd = d_base + ks * 16;
        uint32_t qa[4];
        vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa80_off512(q_warp * 16 + a_row_off, kd + a_col_h));
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          uint32_t kb[2];
          vx::gpu::ldmatrix_m8n8_x2_b16(kb, sm.u.kv + fa80_off512(nt * 8 + b_row_off, kd + b_col_h));
          vx::gpu::mma_m16n8k16_f16_f16(s_h2[nt][0], s_h2[nt][1], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
        }
      }
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[nt][0]));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[nt][1]));
        s_acc[nt][0] = f0.x; s_acc[nt][1] = f0.y;
        s_acc[nt][2] = f1.x; s_acc[nt][3] = f1.y;
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
      }
#pragma unroll 2
      for (int ks = 0; ks < 16; ++ks) {
        const int kd = d_base + ks * 16;
        uint32_t qa[4];
        vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa80_off512(q_warp * 16 + a_row_off, kd + a_col_h));
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          uint32_t kb[2];
          vx::gpu::ldmatrix_m8n8_x2_b16(kb, sm.u.kv + fa80_off512(nt * 8 + b_row_off, kd + b_col_h));
          vx::gpu::mma_m16n8k16_f32_f16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                        qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      *reinterpret_cast<float4*>(&sm.u.qk_half[q_warp][d_half][lane][nt * 4]) =
          make_float4(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
    }
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const float4 p = *reinterpret_cast<const float4*>(&sm.u.qk_half[q_warp][1 - d_half][lane][nt * 4]);
      s_acc[nt][0] += p.x; s_acc[nt][1] += p.y; s_acc[nt][2] += p.z; s_acc[nt][3] += p.w;
    }
    __syncthreads();

#pragma unroll 2
    for (int u = 0; u < 8; ++u) {
      const int k = k_base_tid + u * 2;
      const int slot = resolve_slot(t0 + k);
      uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        if constexpr (KV_FP4) {
          const size_t byte_off = head_idx * (kD >> 1) + (v_d8 >> 1);
          const size_t sc_idx = head_idx * (kD >> 5) + (v_d8 >> 5);
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[sc_idx]));
          const uint32_t rv = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_cache_raw) + byte_off));
          vv4 = fp4x8_to_half8_scaled(rv, vs2);
        } else if constexpr (KV_INT8) {
          const size_t elem_off = head_idx * kD + v_d8;
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[head_idx]));
          const uint2 rv = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(v_cache_raw) + elem_off));
          vv4 = int8x8_to_half8_scaled(rv, vs2);
        } else {
          const size_t elem_off = head_idx * kD + v_d8;
          vv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.u.kv + fa80_off512(k, v_d8)) = vv4;
    }

    const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) && (t0 + kBK <= first_pos) && all_valid_warp;
    float lm0 = -1e30f, lm1 = -1e30f;
    if (all_in_win) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        s_acc[nt][0] *= kPostLog2; s_acc[nt][1] *= kPostLog2;
        s_acc[nt][2] *= kPostLog2; s_acc[nt][3] *= kPostLog2;
        lm0 = fmaxf(lm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
        lm1 = fmaxf(lm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int t = t0 + nt * 8 + 2 * t4 + e;
          if (vq0 && t < cta_t_end && t >= mp0 && t <= pq0) {
            float v = s_acc[nt][e] * kPostScale;
            if (!no_softcap) v = softcap * fast_tanhf(v / softcap);
            v *= kLog2e;
            s_acc[nt][e] = v;
            lm0 = fmaxf(lm0, v);
          } else {
            s_acc[nt][e] = -1e30f;
          }
          if (vq1 && t < cta_t_end && t >= mp1 && t <= pq1) {
            float v = s_acc[nt][2 + e] * kPostScale;
            if (!no_softcap) v = softcap * fast_tanhf(v / softcap);
            v *= kLog2e;
            s_acc[nt][2 + e] = v;
            lm1 = fmaxf(lm1, v);
          } else {
            s_acc[nt][2 + e] = -1e30f;
          }
        }
      }
    }
    lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 1));
    lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 2));
    lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 1));
    lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 2));

    const float new_m0 = fmaxf(row_m0, lm0);
    const float new_m1 = fmaxf(row_m1, lm1);
    const float alpha0 = (new_m0 > row_m0 && row_l0 > 0.0f) ? exp2f(row_m0 - new_m0) : 1.0f;
    const float alpha1 = (new_m1 > row_m1 && row_l1 > 0.0f) ? exp2f(row_m1 - new_m1) : 1.0f;
    if (alpha0 != 1.0f || alpha1 != 1.0f) {
#pragma unroll
      for (int n = 0; n < 32; ++n) {
        o_acc[n][0] *= alpha0; o_acc[n][1] *= alpha0;
        o_acc[n][2] *= alpha1; o_acc[n][3] *= alpha1;
      }
    }

    float p_sum0 = 0.0f, p_sum1 = 0.0f;
    uint32_t pa[1][4];
#pragma unroll
    for (int k16 = 0; k16 < 1; ++k16) {
      float pv[2][4];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int nt = k16 * 2 + j;
        if (all_in_win) {
          pv[j][0] = exp2f(s_acc[nt][0] - new_m0); pv[j][1] = exp2f(s_acc[nt][1] - new_m0);
          pv[j][2] = exp2f(s_acc[nt][2] - new_m1); pv[j][3] = exp2f(s_acc[nt][3] - new_m1);
        } else {
          pv[j][0] = (s_acc[nt][0] > -1e29f && new_m0 > -1e29f) ? exp2f(s_acc[nt][0] - new_m0) : 0.0f;
          pv[j][1] = (s_acc[nt][1] > -1e29f && new_m0 > -1e29f) ? exp2f(s_acc[nt][1] - new_m0) : 0.0f;
          pv[j][2] = (s_acc[nt][2] > -1e29f && new_m1 > -1e29f) ? exp2f(s_acc[nt][2] - new_m1) : 0.0f;
          pv[j][3] = (s_acc[nt][3] > -1e29f && new_m1 > -1e29f) ? exp2f(s_acc[nt][3] - new_m1) : 0.0f;
        }
        p_sum0 += pv[j][0] + pv[j][1];
        p_sum1 += pv[j][2] + pv[j][3];
      }
      const __half2 h0 = __floats2half2_rn(pv[0][0], pv[0][1]);
      const __half2 h1 = __floats2half2_rn(pv[0][2], pv[0][3]);
      const __half2 h2 = __floats2half2_rn(pv[1][0], pv[1][1]);
      const __half2 h3 = __floats2half2_rn(pv[1][2], pv[1][3]);
      pa[k16][0] = *reinterpret_cast<const uint32_t*>(&h0);
      pa[k16][1] = *reinterpret_cast<const uint32_t*>(&h1);
      pa[k16][2] = *reinterpret_cast<const uint32_t*>(&h2);
      pa[k16][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }
    p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 1);
    p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 2);
    p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 1);
    p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 2);
    row_m0 = new_m0; row_l0 = row_l0 * alpha0 + p_sum0;
    row_m1 = new_m1; row_l1 = row_l1 * alpha1 + p_sum1;

    __syncthreads();

    if constexpr (kFastF16Acc) {
#pragma unroll
      for (int dg = 0; dg < 16; ++dg) {
        uint32_t ot0_0 = 0u, ot0_1 = 0u, ot1_0 = 0u, ot1_1 = 0u;
#pragma unroll
        for (int k16 = 0; k16 < 1; ++k16) {
          uint32_t vb[4];
          vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.u.kv + fa80_off512(k16 * 16 + a_row_off, d_base + dg * 16 + a_col_h));
          vx::gpu::mma_m16n8k16_f16_f16(ot0_0, ot0_1, pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[0], vb[1]);
          vx::gpu::mma_m16n8k16_f16_f16(ot1_0, ot1_1, pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[2], vb[3]);
        }
        const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&ot0_0));
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&ot0_1));
        const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&ot1_0));
        const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&ot1_1));
        o_acc[dg * 2 + 0][0] += f00.x; o_acc[dg * 2 + 0][1] += f00.y;
        o_acc[dg * 2 + 0][2] += f01.x; o_acc[dg * 2 + 0][3] += f01.y;
        o_acc[dg * 2 + 1][0] += f10.x; o_acc[dg * 2 + 1][1] += f10.y;
        o_acc[dg * 2 + 1][2] += f11.x; o_acc[dg * 2 + 1][3] += f11.y;
      }
    } else {
#pragma unroll
      for (int k16 = 0; k16 < 1; ++k16) {
#pragma unroll
        for (int dg = 0; dg < 16; ++dg) {
          uint32_t vb[4];
          vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.u.kv + fa80_off512(k16 * 16 + a_row_off, d_base + dg * 16 + a_col_h));
          vx::gpu::mma_m16n8k16_f32_f16(
              o_acc[dg * 2 + 0][0], o_acc[dg * 2 + 0][1], o_acc[dg * 2 + 0][2], o_acc[dg * 2 + 0][3],
              pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[0], vb[1]);
          vx::gpu::mma_m16n8k16_f32_f16(
              o_acc[dg * 2 + 1][0], o_acc[dg * 2 + 1][1], o_acc[dg * 2 + 1][2], o_acc[dg * 2 + 1][3],
              pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[2], vb[3]);
        }
      }
    }
    __syncthreads();
  }

  const float inv_l0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
  const float inv_l1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
  if (vq0) {
    const int q_m0 = fq0 / gqa;
    const int q_h0 = hkv * gqa + (fq0 - q_m0 * gqa);
    float* out0 = attn_out + (static_cast<size_t>(m0 + q_m0) * n_head + q_h0) * kD + d_base;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
      *reinterpret_cast<float2*>(out0 + n * 8 + 2 * t4) =
          make_float2(o_acc[n][0] * inv_l0, o_acc[n][1] * inv_l0);
    }
  }
  if (vq1) {
    const int q_m1 = fq1 / gqa;
    const int q_h1 = hkv * gqa + (fq1 - q_m1 * gqa);
    float* out1 = attn_out + (static_cast<size_t>(m0 + q_m1) * n_head + q_h1) * kD + d_base;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
      *reinterpret_cast<float2*>(out1 + n * 8 + 2 * t4) =
          make_float2(o_acc[n][2] * inv_l1, o_acc[n][3] * inv_l1);
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M_or_nseqs; (void)prefix_or_tps; (void)seqs;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap; (void)attn_out;
  (void)k_scale_cache; (void)v_scale_cache; (void)block_tables; (void)block_table_stride;
#endif
}

// ---- 3a-spec. Ampere sm_80/sm_86 Tensor-Core GQA SpecDecode/Tree FlashAttention + GQA-Shared M=1 FlashDecoding ----
// 100% CUDA-Graph safe (`d_prefix_len_ptr`, `d_positions`, `d_kv_slots`, `d_tree_mask`, SWA ring wrap, INT8 & FP16 KV)!
struct FlashSpecScratch {
  static constexpr int kMaxQ = 1024;
  static constexpr int kMaxSplits = 64;
  size_t max_elems = 0;                  // Total float capacity in d_part_o
  size_t max_ml = 0;                     // Total (q_row * split) entries in d_part_m / d_part_l
  float* d_part_o = nullptr;             // [total_q_rows * n_splits * head_dim]
  float* d_part_m = nullptr;             // [total_q_rows * n_splits]
  float* d_part_l = nullptr;             // [total_q_rows * n_splits]
};

inline void get_flash_spec_caps(size_t& out_elems, size_t& out_ml) {
  static int cached_big[16]{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) dev = 0;
  if (cached_big[dev] == 0) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
      if (prop.totalGlobalMem >= (70ull << 30)) {
        cached_big[dev] = 16;
      } else if (prop.totalGlobalMem >= (40ull << 30)) {
        cached_big[dev] = 4;
      } else if (prop.totalGlobalMem >= (20ull << 30)) {
        cached_big[dev] = 2;
      } else {
        cached_big[dev] = 1;
      }
    } else {
      (void)cudaGetLastError();
      cached_big[dev] = 1;
    }
  }
  const size_t mult = static_cast<size_t>(cached_big[dev]);
  out_ml = static_cast<size_t>(FlashSpecScratch::kMaxQ) * 16ull * mult;
  out_elems = out_ml * 128ull;
}

inline int flash_spec_cap_splits(int total_q_rows, int head_dim, size_t max_elems, size_t max_ml) {
  if (total_q_rows <= 0 || head_dim <= 0) return 1;
  const size_t by_ml = max_ml / static_cast<size_t>(total_q_rows);
  const size_t by_el = max_elems / (static_cast<size_t>(total_q_rows) * static_cast<size_t>(head_dim));
  const size_t dev_cap = (max_ml >= static_cast<size_t>(FlashSpecScratch::kMaxQ) * 64ull)
                             ? static_cast<size_t>(FlashSpecScratch::kMaxSplits)
                             : 16ull;
  const size_t cap = std::min<size_t>({dev_cap, by_ml, by_el});
  return static_cast<int>(std::max<size_t>(1ull, cap));
}

inline FlashSpecScratch get_flash_spec_scratch(cudaStream_t stream) {
  static FlashSpecScratch per_dev[16]{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return {};
  auto& sc = per_dev[dev];
  if (sc.d_part_o && sc.d_part_m && sc.d_part_l) return sc;
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (stream != nullptr && cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
      cap_st != cudaStreamCaptureStatusNone) {
    return {};
  }
  size_t elems = 0, ml = 0;
  get_flash_spec_caps(elems, ml);
  if (cudaMalloc(&sc.d_part_o, elems * sizeof(float)) == cudaSuccess &&
      cudaMalloc(&sc.d_part_m, ml * sizeof(float)) == cudaSuccess &&
      cudaMalloc(&sc.d_part_l, ml * sizeof(float)) == cudaSuccess) {
    sc.max_elems = elems;
    sc.max_ml = ml;
    return sc;
  }
  if (sc.d_part_o) { (void)cudaFree(sc.d_part_o); sc.d_part_o = nullptr; }
  if (sc.d_part_m) { (void)cudaFree(sc.d_part_m); sc.d_part_m = nullptr; }
  if (sc.d_part_l) { (void)cudaFree(sc.d_part_l); sc.d_part_l = nullptr; }
  sc.max_elems = 0;
  sc.max_ml = 0;
  (void)cudaGetLastError();
  return {};
}

static __global__ void __launch_bounds__(256) k_flash_spec_combine_d128(
    const float* AXD_PDL_RESTRICT part_o,
    const float* AXD_PDL_RESTRICT part_m,
    const float* AXD_PDL_RESTRICT part_l,
    int total_q_rows, int n_splits,
    float* AXD_PDL_RESTRICT attn_out) {
  __shared__ float sm_w[8][64];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q_idx = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + warp;
  if (q_idx >= total_q_rows) {
    axd_pdl_launch_dependents();
    return;
  }

  axd_pdl_wait();

  const size_t ml_base = static_cast<size_t>(q_idx) * n_splits;
  const float4* po_base = reinterpret_cast<const float4*>(part_o + ml_base * 128u);

  if (n_splits <= 64) {
    // Warp-parallel split-softmax + 64-bit active-split bitmask (skips all empty `ls == 0` splits!).
    float pm0 = -1e30f, pl0 = 0.0f;
    float pm1 = -1e30f, pl1 = 0.0f;
    if (lane < n_splits) {
      pm0 = __ldg(part_m + ml_base + lane);
      pl0 = __ldg(part_l + ml_base + lane);
    }
    if (lane + 32 < n_splits) {
      pm1 = __ldg(part_m + ml_base + lane + 32);
      pl1 = __ldg(part_l + ml_base + lane + 32);
    }
    float g_max = -1e30f;
    if (pl0 > 0.0f) g_max = fmaxf(g_max, pm0);
    if (pl1 > 0.0f) g_max = fmaxf(g_max, pm1);
    g_max = warp_reduce_max(g_max);

    const float w0 = (pl0 > 0.0f) ? __expf(pm0 - g_max) : 0.0f;
    const float w1 = (pl1 > 0.0f) ? __expf(pm1 - g_max) : 0.0f;
    const float g_sum = warp_reduce_sum(pl0 * w0 + pl1 * w1);
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    const float nw0 = w0 * inv_sum;
    const float nw1 = w1 * inv_sum;
    if (lane < n_splits) sm_w[warp][lane] = nw0;
    if (lane + 32 < n_splits) sm_w[warp][lane + 32] = nw1;
    const uint32_t m_lo = __ballot_sync(0xFFFFFFFFu, nw0 > 0.0f);
    const uint32_t m_hi = __ballot_sync(0xFFFFFFFFu, nw1 > 0.0f);
    uint64_t act = static_cast<uint64_t>(m_lo) | (static_cast<uint64_t>(m_hi) << 32);
    __syncwarp();

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    while (act != 0ull) {
      const int sp = __ffsll(static_cast<long long>(act)) - 1;
      act &= (act - 1ull);
      const float w = sm_w[warp][sp];
      const float4 v = __ldg(po_base + static_cast<size_t>(sp) * 32u + lane);
      acc.x = __fmaf_rn(v.x, w, acc.x);
      acc.y = __fmaf_rn(v.y, w, acc.y);
      acc.z = __fmaf_rn(v.z, w, acc.z);
      acc.w = __fmaf_rn(v.w, w, acc.w);
    }
    axd_pdl_launch_dependents();
    reinterpret_cast<float4*>(attn_out + static_cast<size_t>(q_idx) * 128u)[lane] = acc;
    return;
  }

  float g_max = -1e30f;
  for (int s = 0; s < n_splits; ++s) {
    const float ls = __ldg(part_l + ml_base + s);
    if (ls > 0.0f) g_max = fmaxf(g_max, __ldg(part_m + ml_base + s));
  }
  float g_sum = 0.0f;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int s = 0; s < n_splits; ++s) {
    const float ls = __ldg(part_l + ml_base + s);
    if (ls > 0.0f) {
      const float w = __expf(__ldg(part_m + ml_base + s) - g_max);
      g_sum += ls * w;
      if (w > 0.0f) {
        const float4 v = __ldg(po_base + static_cast<size_t>(s) * 32u + lane);
        acc.x = __fmaf_rn(v.x, w, acc.x);
        acc.y = __fmaf_rn(v.y, w, acc.y);
        acc.z = __fmaf_rn(v.z, w, acc.z);
        acc.w = __fmaf_rn(v.w, w, acc.w);
      }
    }
  }
  const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
  axd_pdl_launch_dependents();
  reinterpret_cast<float4*>(attn_out + static_cast<size_t>(q_idx) * 128u)[lane] =
      make_float4(acc.x * inv_sum, acc.y * inv_sum, acc.z * inv_sum, acc.w * inv_sum);
}

inline void launch_flash_spec_combine_d128(
    cudaStream_t stream,
    const float* part_o, const float* part_m, const float* part_l,
    int total_q_rows, int n_splits, float* attn_out) {
  if (total_q_rows <= 0) return;
  // Spread heads across SMs on Hopper/large GPUs (`blk=32` -> 32 SMs at M=1 instead of 4 SMs!).
  const int blk = (total_q_rows <= 132) ? 32 : ((total_q_rows <= 264) ? 64 : ((total_q_rows <= 528) ? 128 : 256));
  const int warps_per_cta = blk >> 5;
  const unsigned grid = static_cast<unsigned>((total_q_rows + warps_per_cta - 1) / warps_per_cta);
#if defined(CX_ARCH_PACK_HOPPER)
  if (axd_hopper_pdl_active(stream)) {
    (void)vx::arch::hopper::launch_kernel_pdl(
        k_flash_spec_combine_d128, dim3(grid), dim3(static_cast<unsigned>(blk)), 0u, stream, true,
        part_o, part_m, part_l, total_q_rows, n_splits, attn_out);
    return;
  }
#endif
  k_flash_spec_combine_d128<<<grid, static_cast<unsigned>(blk), 0, stream>>>(
      part_o, part_m, part_l, total_q_rows, n_splits, attn_out);
}

template <int HEAD_DIM>
static __global__ void __launch_bounds__(256) k_flash_spec_combine_wide(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    int total_q_rows, int n_splits,
    float* __restrict__ attn_out) {
  static_assert(HEAD_DIM == 256 || HEAD_DIM == 512, "k_flash_spec_combine_wide requires HEAD_DIM 256 or 512");
  constexpr int kN4 = HEAD_DIM / 128;  // 2 for d256, 4 for d512
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q_idx = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + warp;
  if (q_idx >= total_q_rows) return;

  const size_t ml_base = static_cast<size_t>(q_idx) * n_splits;
  float g_max = -1e30f;
  for (int s = 0; s < n_splits; ++s) {
    const float ls = __ldg(part_l + ml_base + s);
    if (ls > 0.0f) g_max = fmaxf(g_max, __ldg(part_m + ml_base + s));
  }
  float g_sum = 0.0f;
  float4 acc[kN4];
#pragma unroll
  for (int u = 0; u < kN4; ++u) acc[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float4* po_base = reinterpret_cast<const float4*>(part_o + ml_base * static_cast<size_t>(HEAD_DIM));
  constexpr size_t kStride4 = static_cast<size_t>(HEAD_DIM) >> 2;
  for (int s = 0; s < n_splits; ++s) {
    const float ls = __ldg(part_l + ml_base + s);
    if (ls > 0.0f) {
      const float w = __expf(__ldg(part_m + ml_base + s) - g_max);
      g_sum += ls * w;
      if (w > 0.0f) {
        const float4* sp_ptr = po_base + static_cast<size_t>(s) * kStride4;
#pragma unroll
        for (int u = 0; u < kN4; ++u) {
          const float4 v = __ldg(sp_ptr + lane * kN4 + u);
          acc[u].x = __fmaf_rn(v.x, w, acc[u].x);
          acc[u].y = __fmaf_rn(v.y, w, acc[u].y);
          acc[u].z = __fmaf_rn(v.z, w, acc[u].z);
          acc[u].w = __fmaf_rn(v.w, w, acc[u].w);
        }
      }
    }
  }
  const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
  float4* dst4 = reinterpret_cast<float4*>(attn_out + static_cast<size_t>(q_idx) * static_cast<size_t>(HEAD_DIM));
#pragma unroll
  for (int u = 0; u < kN4; ++u) {
    dst4[lane * kN4 + u] = make_float4(acc[u].x * inv_sum, acc[u].y * inv_sum, acc[u].z * inv_sum, acc[u].w * inv_sum);
  }
}

// Unified Ampere sm_80/sm_86 2x Full-Rate `m16n8k16` GQA-Shared Split-KV Decode/SpecDecode (`IS_BATCH=false`)
// AND Continuous Batching (`IS_BATCH=true`, C=1..32) for Gemma 4 Local `head_dim == 256` (`48.4 KiB` dyn SMEM, 2 CTAs/SM!)
struct alignas(16) FlashSpecSm86D256Smem {
  __half q[64 * 256];    // 32,768 B (fa80_off256)
  __half kv[32 * 256];   // 16,384 B (fa80_off256)
  int32_t s_pos[32];     //    128 B
  int32_t s_slot[32];    //    128 B
  uint32_t s_mask[32];   //    128 B
};
static_assert(sizeof(FlashSpecSm86D256Smem) == 49536, "FlashSpecSm86D256Smem must be 49,536 B (2 CTAs/SM on sm_86)");

template <bool KV_INT8 = false, bool IS_BATCH = false, bool KV_FP4 = false, bool FAST_F16_ACC = false>
static __global__ void __launch_bounds__(128, 2) k_flash_tc_spec_batch_d256_sm86(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M_or_nseqs, int prefix_or_tps,
    const BatchSeqDesc* __restrict__ seqs,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache,
    const __half* __restrict__ v_scale_cache,
    const int32_t* __restrict__ prefix_len_ptr,
    int n_splits,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ block_tables = nullptr,
    int block_table_stride = 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  static constexpr int kBQ = 64;
  static constexpr int kBK = 32;
  static constexpr int kD = 256;
  static constexpr float kLog2e = 1.4426950408889634f;
  static constexpr float kLn2 = 0.6931471805599453f;
  static constexpr bool kFastF16Acc = FAST_F16_ACC;

  extern __shared__ __align__(16) uint8_t raw_sd256_smem[];
  auto& sm = *reinterpret_cast<FlashSpecSm86D256Smem*>(raw_sd256_smem);

  const int hkv = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int sp = static_cast<int>(blockIdx.z);
  const int gqa = n_head / n_head_kv;

  int m0 = 0, m_cnt = M_or_nseqs, kv_base = 0, eff_prefix_len = 0, q_tile = by;
  const int32_t* bt_ptr = block_tables;
  if constexpr (IS_BATCH) {
    const int tiles_per_seq = prefix_or_tps;
    const int seq = by / tiles_per_seq;
    q_tile = by - seq * tiles_per_seq;
    if (seq >= M_or_nseqs) return;
    const BatchSeqDesc sd = seqs[seq];
    m0 = sd.tok_offset;
    m_cnt = sd.tok_count;
    kv_base = sd.kv_base;
    eff_prefix_len = sd.prefix_len;
    bt_ptr = (block_table_stride > 0 && block_tables != nullptr)
                 ? (block_tables + static_cast<size_t>(kv_base) * block_table_stride)
                 : nullptr;
  } else {
    eff_prefix_len = prefix_len_ptr ? prefix_len_ptr[0] : prefix_or_tps;
  }

  const int total_q = m_cnt * gqa;
  const int base_flat_q = q_tile * kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;

  if (tid < m_cnt) {
    const int p = positions ? positions[m0 + tid] : (eff_prefix_len + tid);
    sm.s_pos[tid] = p;
    if (kv_slots) {
      sm.s_slot[tid] = kv_slots[m0 + tid];
    } else if (bt_ptr) {
      const int bid = bt_ptr[p >> 4];
      sm.s_slot[tid] = (bid >= 0) ? ((bid << 4) + (p & 15)) : -1;
    } else {
      sm.s_slot[tid] = kv_base + (is_sliding ? ((eff_prefix_len + tid) % kv_ring_cap) : (eff_prefix_len + tid));
    }
    sm.s_mask[tid] = tree_mask ? tree_mask[m0 + tid] : 0u;
  }
  __syncthreads();

  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int qm_first = base_flat_q / gqa;
  const int qm_last = last_flat_q / gqa;
  int min_pos_cta = sm.s_pos[qm_first];
  int max_pos_cta = min_pos_cta;
  for (int m = qm_first + 1; m <= qm_last; ++m) {
    const int pm = sm.s_pos[m];
    min_pos_cta = min(min_pos_cta, pm);
    max_pos_cta = max(max_pos_cta, pm);
  }
  const int cta_hist_begin = is_sliding ? max(0, min_pos_cta - sliding_window + 1) : 0;
  const int cta_hist_end = min(eff_prefix_len, max_pos_cta + 1);
  const int cta_full_min_t = is_sliding ? max(0, max_pos_cta - sliding_window + 1) : 0;
  const int n_hist_tiles = (cta_hist_end > cta_hist_begin) ? ((cta_hist_end - cta_hist_begin + kBK - 1) / kBK) : 0;
  const int tile_beg = (n_splits > 1) ? ((n_hist_tiles * sp) / n_splits) : 0;
  const int tile_end = (n_splits > 1) ? ((n_hist_tiles * (sp + 1)) / n_splits) : n_hist_tiles;

  if (n_splits > 1 && sp > 0 && tile_beg >= tile_end) {
    if (tid < kBQ) {
      const int fq = base_flat_q + tid;
      if (fq < total_q) {
        const int q_m = fq / gqa;
        const int q_h = hkv * gqa + (fq - q_m * gqa);
        const size_t ml_idx = static_cast<size_t>((m0 + q_m) * n_head + q_h) * n_splits + sp;
        part_m[ml_idx] = -1e30f;
        part_l[ml_idx] = 0.0f;
      }
    }
    return;
  }

  const float q_pre = kFastF16Acc ? (0.5f * attn_scale) : 1.0f;
  const float kPostScale = kFastF16Acc ? 2.0f : attn_scale;
  const float kPostLog2 = kPostScale * kLog2e;
  const bool no_softcap = (softcap <= 0.0f);

  for (int idx = tid; idx < kBQ * (kD / 8); idx += 128) {
    const int rq = idx >> 5;
    const int d8 = (idx & 31) << 3;
    const int flat_q = base_flat_q + rq;
    union { uint4 u4; __half2 h2[4]; } dst;
    dst.u4 = make_uint4(0u, 0u, 0u, 0u);
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float* qp = q + (static_cast<size_t>(m0 + q_m) * n_head + q_h) * kD + d8;
      const float4 q0 = __ldg(reinterpret_cast<const float4*>(qp));
      const float4 q1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
      dst.h2[0] = __floats2half2_rn(q0.x * q_pre, q0.y * q_pre);
      dst.h2[1] = __floats2half2_rn(q0.z * q_pre, q0.w * q_pre);
      dst.h2[2] = __floats2half2_rn(q1.x * q_pre, q1.y * q_pre);
      dst.h2[3] = __floats2half2_rn(q1.z * q_pre, q1.w * q_pre);
    }
    *reinterpret_cast<uint4*>(sm.q + fa80_off256(rq, d8)) = dst.u4;
  }

  const int warp_flat_base = base_flat_q + warp * 16;
  const bool warp_active = (warp_flat_base < total_q);
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);
  const int fq0 = warp_flat_base + g;
  const int fq1 = warp_flat_base + 8 + g;
  const bool vq0 = (fq0 < total_q);
  const bool vq1 = (fq1 < total_q);
  const int qm0 = vq0 ? (fq0 / gqa) : 0;
  const int qm1 = vq1 ? (fq1 / gqa) : 0;
  const int pq0 = vq0 ? sm.s_pos[qm0] : -1;
  const int pq1 = vq1 ? sm.s_pos[qm1] : -1;
  const int mp0 = is_sliding ? max(0, pq0 - sliding_window + 1) : 0;
  const int mp1 = is_sliding ? max(0, pq1 - sliding_window + 1) : 0;
  const uint32_t mask0 = (tree_mask && vq0) ? sm.s_mask[qm0] : 0u;
  const uint32_t mask1 = (tree_mask && vq1) ? sm.s_mask[qm1] : 0u;

  const int a_mat = lane >> 3;
  const int a_row_off = (lane & 7) + ((a_mat & 1) << 3);
  const int a_col_h = (a_mat >> 1) * 8;
  const int b_row_off = lane & 7;
  const int b_col_h = ((lane >> 3) & 1) * 8;
  const int v_d8 = (tid & 31) << 3;
  const int k_base_tid = tid >> 5;

  float o_acc[32][4];
#pragma unroll
  for (int n = 0; n < 32; ++n) {
    o_acc[n][0] = 0.0f; o_acc[n][1] = 0.0f; o_acc[n][2] = 0.0f; o_acc[n][3] = 0.0f;
  }
  float row_m0 = -1e30f, row_l0 = 0.0f;
  float row_m1 = -1e30f, row_l1 = 0.0f;

  auto run_kv_tile = [&](auto&& slot_fn, auto&& vis0_fn, auto&& vis1_fn, bool fast_all_in_win) {
#pragma unroll 2
    for (int u = 0; u < 8; ++u) {
      const int k = k_base_tid + u * 4;
      const int slot = slot_fn(k);
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        if constexpr (KV_FP4) {
          const size_t byte_off = head_idx * (kD >> 1) + (v_d8 >> 1);
          const size_t sc_idx = head_idx * (kD >> 5) + (v_d8 >> 5);
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[sc_idx]));
          const uint32_t rk = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_cache_raw) + byte_off));
          kv4 = fp4x8_to_half8_scaled(rk, ks2);
        } else if constexpr (KV_INT8) {
          const size_t elem_off = head_idx * kD + v_d8;
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[head_idx]));
          const uint2 rk = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(k_cache_raw) + elem_off));
          kv4 = int8x8_to_half8_scaled(rk, ks2);
        } else {
          const size_t elem_off = head_idx * kD + v_d8;
          kv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.kv + fa80_off256(k, v_d8)) = kv4;
    }
    __syncthreads();

    float s_acc[4][4];
    if (warp_active) {
      if constexpr (kFastF16Acc) {
        uint32_t s_h2[4][2] = {};
#pragma unroll 2
        for (int ks = 0; ks < 16; ++ks) {
          const int kd = ks * 16;
          uint32_t qa[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa80_off256(warp * 16 + a_row_off, kd + a_col_h));
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            uint32_t kb[2];
            vx::gpu::ldmatrix_m8n8_x2_b16(kb, sm.kv + fa80_off256(nt * 8 + b_row_off, kd + b_col_h));
            vx::gpu::mma_m16n8k16_f16_f16(s_h2[nt][0], s_h2[nt][1], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
          }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[nt][0]));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[nt][1]));
          s_acc[nt][0] = f0.x; s_acc[nt][1] = f0.y;
          s_acc[nt][2] = f1.x; s_acc[nt][3] = f1.y;
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
#pragma unroll 2
        for (int ks = 0; ks < 16; ++ks) {
          const int kd = ks * 16;
          uint32_t qa[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa80_off256(warp * 16 + a_row_off, kd + a_col_h));
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            uint32_t kb[2];
            vx::gpu::ldmatrix_m8n8_x2_b16(kb, sm.kv + fa80_off256(nt * 8 + b_row_off, kd + b_col_h));
            vx::gpu::mma_m16n8k16_f32_f16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                          qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
          }
        }
      }
    }
    __syncthreads();

#pragma unroll 2
    for (int u = 0; u < 8; ++u) {
      const int k = k_base_tid + u * 4;
      const int slot = slot_fn(k);
      uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        if constexpr (KV_FP4) {
          const size_t byte_off = head_idx * (kD >> 1) + (v_d8 >> 1);
          const size_t sc_idx = head_idx * (kD >> 5) + (v_d8 >> 5);
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[sc_idx]));
          const uint32_t rv = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_cache_raw) + byte_off));
          vv4 = fp4x8_to_half8_scaled(rv, vs2);
        } else if constexpr (KV_INT8) {
          const size_t elem_off = head_idx * kD + v_d8;
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[head_idx]));
          const uint2 rv = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(v_cache_raw) + elem_off));
          vv4 = int8x8_to_half8_scaled(rv, vs2);
        } else {
          const size_t elem_off = head_idx * kD + v_d8;
          vv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.kv + fa80_off256(k, v_d8)) = vv4;
    }

    uint32_t pa[2][4] = {};
    if (warp_active) {
      float lm0 = -1e30f, lm1 = -1e30f;
      if (fast_all_in_win) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          s_acc[nt][0] *= kPostLog2; s_acc[nt][1] *= kPostLog2;
          s_acc[nt][2] *= kPostLog2; s_acc[nt][3] *= kPostLog2;
          lm0 = fmaxf(lm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
          lm1 = fmaxf(lm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int c = nt * 8 + 2 * t4 + e;
            if (vis0_fn(c)) {
              float v = s_acc[nt][e] * kPostScale;
              if (!no_softcap) v = softcap * fast_tanhf(v / softcap);
              v *= kLog2e;
              s_acc[nt][e] = v;
              lm0 = fmaxf(lm0, v);
            } else {
              s_acc[nt][e] = -1e30f;
            }
            if (vis1_fn(c)) {
              float v = s_acc[nt][2 + e] * kPostScale;
              if (!no_softcap) v = softcap * fast_tanhf(v / softcap);
              v *= kLog2e;
              s_acc[nt][2 + e] = v;
              lm1 = fmaxf(lm1, v);
            } else {
              s_acc[nt][2 + e] = -1e30f;
            }
          }
        }
      }
      lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 1));
      lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 2));
      lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 1));
      lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 2));

      const float new_m0 = fmaxf(row_m0, lm0);
      const float new_m1 = fmaxf(row_m1, lm1);
      const float alpha0 = (new_m0 > row_m0 && row_l0 > 0.0f) ? exp2f(row_m0 - new_m0) : 1.0f;
      const float alpha1 = (new_m1 > row_m1 && row_l1 > 0.0f) ? exp2f(row_m1 - new_m1) : 1.0f;
      if (alpha0 != 1.0f || alpha1 != 1.0f) {
#pragma unroll
        for (int n = 0; n < 32; ++n) {
          o_acc[n][0] *= alpha0; o_acc[n][1] *= alpha0;
          o_acc[n][2] *= alpha1; o_acc[n][3] *= alpha1;
        }
      }

      float p_sum0 = 0.0f, p_sum1 = 0.0f;
#pragma unroll
      for (int k16 = 0; k16 < 2; ++k16) {
        float pv[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int nt = k16 * 2 + j;
          if (fast_all_in_win) {
            pv[j][0] = exp2f(s_acc[nt][0] - new_m0); pv[j][1] = exp2f(s_acc[nt][1] - new_m0);
            pv[j][2] = exp2f(s_acc[nt][2] - new_m1); pv[j][3] = exp2f(s_acc[nt][3] - new_m1);
          } else {
            pv[j][0] = (s_acc[nt][0] > -1e29f && new_m0 > -1e29f) ? exp2f(s_acc[nt][0] - new_m0) : 0.0f;
            pv[j][1] = (s_acc[nt][1] > -1e29f && new_m0 > -1e29f) ? exp2f(s_acc[nt][1] - new_m0) : 0.0f;
            pv[j][2] = (s_acc[nt][2] > -1e29f && new_m1 > -1e29f) ? exp2f(s_acc[nt][2] - new_m1) : 0.0f;
            pv[j][3] = (s_acc[nt][3] > -1e29f && new_m1 > -1e29f) ? exp2f(s_acc[nt][3] - new_m1) : 0.0f;
          }
          p_sum0 += pv[j][0] + pv[j][1];
          p_sum1 += pv[j][2] + pv[j][3];
        }
        const __half2 h0 = __floats2half2_rn(pv[0][0], pv[0][1]);
        const __half2 h1 = __floats2half2_rn(pv[0][2], pv[0][3]);
        const __half2 h2 = __floats2half2_rn(pv[1][0], pv[1][1]);
        const __half2 h3 = __floats2half2_rn(pv[1][2], pv[1][3]);
        pa[k16][0] = *reinterpret_cast<const uint32_t*>(&h0);
        pa[k16][1] = *reinterpret_cast<const uint32_t*>(&h1);
        pa[k16][2] = *reinterpret_cast<const uint32_t*>(&h2);
        pa[k16][3] = *reinterpret_cast<const uint32_t*>(&h3);
      }
      p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 1);
      p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 2);
      p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 1);
      p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 2);
      row_m0 = new_m0; row_l0 = row_l0 * alpha0 + p_sum0;
      row_m1 = new_m1; row_l1 = row_l1 * alpha1 + p_sum1;
    }

    __syncthreads();

    if (warp_active) {
      if constexpr (kFastF16Acc) {
#pragma unroll
        for (int dg = 0; dg < 16; ++dg) {
          uint32_t ot0_0 = 0u, ot0_1 = 0u, ot1_0 = 0u, ot1_1 = 0u;
#pragma unroll
          for (int k16 = 0; k16 < 2; ++k16) {
            uint32_t vb[4];
            vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa80_off256(k16 * 16 + a_row_off, dg * 16 + a_col_h));
            vx::gpu::mma_m16n8k16_f16_f16(ot0_0, ot0_1, pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[0], vb[1]);
            vx::gpu::mma_m16n8k16_f16_f16(ot1_0, ot1_1, pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[2], vb[3]);
          }
          const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&ot0_0));
          const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&ot0_1));
          const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&ot1_0));
          const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&ot1_1));
          o_acc[dg * 2 + 0][0] += f00.x; o_acc[dg * 2 + 0][1] += f00.y;
          o_acc[dg * 2 + 0][2] += f01.x; o_acc[dg * 2 + 0][3] += f01.y;
          o_acc[dg * 2 + 1][0] += f10.x; o_acc[dg * 2 + 1][1] += f10.y;
          o_acc[dg * 2 + 1][2] += f11.x; o_acc[dg * 2 + 1][3] += f11.y;
        }
      } else {
#pragma unroll
        for (int k16 = 0; k16 < 2; ++k16) {
#pragma unroll
          for (int dg = 0; dg < 16; ++dg) {
            uint32_t vb[4];
            vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa80_off256(k16 * 16 + a_row_off, dg * 16 + a_col_h));
            vx::gpu::mma_m16n8k16_f32_f16(
                o_acc[dg * 2 + 0][0], o_acc[dg * 2 + 0][1], o_acc[dg * 2 + 0][2], o_acc[dg * 2 + 0][3],
                pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[0], vb[1]);
            vx::gpu::mma_m16n8k16_f32_f16(
                o_acc[dg * 2 + 1][0], o_acc[dg * 2 + 1][1], o_acc[dg * 2 + 1][2], o_acc[dg * 2 + 1][3],
                pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[2], vb[3]);
          }
        }
      }
    }
    __syncthreads();
  };

  for (int ti = tile_beg; ti < tile_end; ++ti) {
    const int t0 = cta_hist_begin + ti * kBK;
    const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) && (t0 + kBK <= min_pos_cta) &&
                            (t0 + kBK <= cta_hist_end) && all_valid_warp;
    run_kv_tile(
        [&](int k) -> int {
          const int t = t0 + k;
          if (t >= cta_hist_end) return -1;
          if (bt_ptr) {
            const int bid = bt_ptr[t >> 4];
            return (bid >= 0) ? ((bid << 4) + (t & 15)) : -1;
          }
          return kv_base + (is_sliding ? (t % kv_ring_cap) : t);
        },
        [&](int c) -> bool { const int t = t0 + c; return vq0 && (t < cta_hist_end) && (t >= mp0) && (t <= pq0); },
        [&](int c) -> bool { const int t = t0 + c; return vq1 && (t < cta_hist_end) && (t >= mp1) && (t <= pq1); },
        all_in_win);
  }

  if (sp == 0) {
    run_kv_tile(
        [&](int j) -> int { return (j < m_cnt) ? sm.s_slot[j] : -1; },
        [&](int j) -> bool {
          if (!vq0 || j >= m_cnt) return false;
          const bool vis = tree_mask ? (((mask0 >> j) & 1u) != 0u) : (j <= qm0);
          return vis && (sm.s_pos[j] >= mp0);
        },
        [&](int j) -> bool {
          if (!vq1 || j >= m_cnt) return false;
          const bool vis = tree_mask ? (((mask1 >> j) & 1u) != 0u) : (j <= qm1);
          return vis && (sm.s_pos[j] >= mp1);
        },
        false);
  }

  if (n_splits == 1) {
    const float inv_l0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
    const float inv_l1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
    if (vq0) {
      const int q_h = hkv * gqa + (fq0 - qm0 * gqa);
      float* out0 = attn_out + (static_cast<size_t>(m0 + qm0) * n_head + q_h) * kD;
#pragma unroll
      for (int n = 0; n < 32; ++n) {
        *reinterpret_cast<float2*>(out0 + n * 8 + 2 * t4) =
            make_float2(o_acc[n][0] * inv_l0, o_acc[n][1] * inv_l0);
      }
    }
    if (vq1) {
      const int q_h = hkv * gqa + (fq1 - qm1 * gqa);
      float* out1 = attn_out + (static_cast<size_t>(m0 + qm1) * n_head + q_h) * kD;
#pragma unroll
      for (int n = 0; n < 32; ++n) {
        *reinterpret_cast<float2*>(out1 + n * 8 + 2 * t4) =
            make_float2(o_acc[n][2] * inv_l1, o_acc[n][3] * inv_l1);
      }
    }
  } else {
    if (vq0) {
      const int q_h = hkv * gqa + (fq0 - qm0 * gqa);
      const size_t ml_idx = static_cast<size_t>((m0 + qm0) * n_head + q_h) * n_splits + sp;
      float* out0 = part_o + ml_idx * kD;
#pragma unroll
      for (int n = 0; n < 32; ++n) {
        *reinterpret_cast<float2*>(out0 + n * 8 + 2 * t4) = make_float2(o_acc[n][0], o_acc[n][1]);
      }
      if (t4 == 0) { part_m[ml_idx] = (row_m0 > -1e29f) ? (row_m0 * kLn2) : -1e30f; part_l[ml_idx] = row_l0; }
    }
    if (vq1) {
      const int q_h = hkv * gqa + (fq1 - qm1 * gqa);
      const size_t ml_idx = static_cast<size_t>((m0 + qm1) * n_head + q_h) * n_splits + sp;
      float* out1 = part_o + ml_idx * kD;
#pragma unroll
      for (int n = 0; n < 32; ++n) {
        *reinterpret_cast<float2*>(out1 + n * 8 + 2 * t4) = make_float2(o_acc[n][2], o_acc[n][3]);
      }
      if (t4 == 0) { part_m[ml_idx] = (row_m1 > -1e29f) ? (row_m1 * kLn2) : -1e30f; part_l[ml_idx] = row_l1; }
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M_or_nseqs; (void)prefix_or_tps; (void)seqs;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap; (void)positions;
  (void)kv_slots; (void)tree_mask; (void)attn_out; (void)k_scale_cache; (void)v_scale_cache;
  (void)prefix_len_ptr; (void)n_splits; (void)part_o; (void)part_m; (void)part_l;
  (void)block_tables; (void)block_table_stride;
#endif
}

// Unified Ampere sm_80/sm_86 Split-D 2x Full-Rate `m16n8k16` GQA-Shared Split-KV Decode/SpecDecode (`IS_BATCH=false`)
// AND Continuous Batching (`IS_BATCH=true`, C=1..32) for Gemma 4 Global `head_dim == 512` (`64.4 KiB` dyn SMEM, ZERO spills!)
// 4 warps = 2 Q-warpgroups x 2 D-halves (`d=[0..255]` and `d=[256..511]`) -> `kBQ=32` Q rows/CTA, 8x-32x KV reuse!
template <int BK = 32>
struct alignas(16) FlashSpecSm86D512SmemT {
  static_assert(BK == 16 || BK == 32, "FlashSpecSm86D512SmemT requires BK == 16 or 32");
  __half q[32 * 512];                   // 32,768 B (fa80_off512)
  union {
    __half kv[BK * 512];                // 16,384 B (BK=16) or 32,768 B (BK=32)
    float qk_half[2][2][32][(BK/8)*4];  //  4,096 B (BK=16) or  8,192 B (BK=32)
  } u;
  int32_t s_pos[32];                    //    128 B
  int32_t s_slot[32];                   //    128 B
  uint32_t s_mask[32];                  //    128 B
};
using FlashSpecSm86D512Smem = FlashSpecSm86D512SmemT<32>;
using FlashSpecSm75D512Smem = FlashSpecSm86D512SmemT<16>;
static_assert(sizeof(FlashSpecSm86D512Smem) == 65920, "FlashSpecSm86D512Smem must be 65,920 B (<= 99 KiB sm_86 opt-in)");
static_assert(sizeof(FlashSpecSm75D512Smem) == 49536, "FlashSpecSm75D512Smem must be 49,536 B (<= 64 KiB sm_75 opt-in)");

template <bool KV_INT8 = false, bool IS_BATCH = false, bool KV_FP4 = false, int kBK = 32, bool FAST_F16_ACC = false>
static __global__ void __launch_bounds__(128, 1) k_flash_tc_spec_batch_d512_sm86(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M_or_nseqs, int prefix_or_tps,
    const BatchSeqDesc* __restrict__ seqs,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache,
    const __half* __restrict__ v_scale_cache,
    const int32_t* __restrict__ prefix_len_ptr,
    int n_splits,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ block_tables = nullptr,
    int block_table_stride = 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
#if (__CUDA_ARCH__ < 800)
  if constexpr (kBK > 16) return;
#endif
  static constexpr int kBQ = 32;
  static constexpr int kNT = kBK / 8;
  static constexpr int kK16 = kBK / 16;
  static constexpr int kU = kBK / 2;
  static constexpr int kD = 512;
  static constexpr float kLog2e = 1.4426950408889634f;
  static constexpr float kLn2 = 0.6931471805599453f;
  static constexpr bool kFastF16Acc = FAST_F16_ACC;

  extern __shared__ __align__(16) uint8_t raw_sd512_smem[];
  auto& sm = *reinterpret_cast<FlashSpecSm86D512SmemT<kBK>*>(raw_sd512_smem);

  const int hkv = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int sp = static_cast<int>(blockIdx.z);
  const int gqa = n_head / n_head_kv;

  int m0 = 0, m_cnt = M_or_nseqs, kv_base = 0, eff_prefix_len = 0, q_tile = by;
  const int32_t* bt_ptr = block_tables;
  if constexpr (IS_BATCH) {
    const int tiles_per_seq = prefix_or_tps;
    const int seq = by / tiles_per_seq;
    q_tile = by - seq * tiles_per_seq;
    if (seq >= M_or_nseqs) return;
    const BatchSeqDesc sd = seqs[seq];
    m0 = sd.tok_offset;
    m_cnt = sd.tok_count;
    kv_base = sd.kv_base;
    eff_prefix_len = sd.prefix_len;
    bt_ptr = (block_table_stride > 0 && block_tables != nullptr)
                 ? (block_tables + static_cast<size_t>(kv_base) * block_table_stride)
                 : nullptr;
  } else {
    eff_prefix_len = prefix_len_ptr ? prefix_len_ptr[0] : prefix_or_tps;
  }

  const int total_q = m_cnt * gqa;
  const int base_flat_q = q_tile * kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;       // 0..3
  const int q_warp = warp >> 1;    // 0..1 (16 Q rows each -> 32 Q rows/CTA)
  const int d_half = warp & 1;     // 0: [0..255], 1: [256..511]
  const int d_base = d_half * 256;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;

  if (tid < m_cnt) {
    const int p = positions ? positions[m0 + tid] : (eff_prefix_len + tid);
    sm.s_pos[tid] = p;
    if (kv_slots) {
      sm.s_slot[tid] = kv_slots[m0 + tid];
    } else if (bt_ptr) {
      const int bid = bt_ptr[p >> 4];
      sm.s_slot[tid] = (bid >= 0) ? ((bid << 4) + (p & 15)) : -1;
    } else {
      sm.s_slot[tid] = kv_base + (is_sliding ? ((eff_prefix_len + tid) % kv_ring_cap) : (eff_prefix_len + tid));
    }
    sm.s_mask[tid] = tree_mask ? tree_mask[m0 + tid] : 0u;
  }
  __syncthreads();

  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int qm_first = base_flat_q / gqa;
  const int qm_last = last_flat_q / gqa;
  int min_pos_cta = sm.s_pos[qm_first];
  int max_pos_cta = min_pos_cta;
  for (int m = qm_first + 1; m <= qm_last; ++m) {
    const int pm = sm.s_pos[m];
    min_pos_cta = min(min_pos_cta, pm);
    max_pos_cta = max(max_pos_cta, pm);
  }
  const int cta_hist_begin = is_sliding ? max(0, min_pos_cta - sliding_window + 1) : 0;
  const int cta_hist_end = min(eff_prefix_len, max_pos_cta + 1);
  const int cta_full_min_t = is_sliding ? max(0, max_pos_cta - sliding_window + 1) : 0;
  const int n_hist_tiles = (cta_hist_end > cta_hist_begin) ? ((cta_hist_end - cta_hist_begin + kBK - 1) / kBK) : 0;
  const int tile_beg = (n_splits > 1) ? ((n_hist_tiles * sp) / n_splits) : 0;
  const int tile_end = (n_splits > 1) ? ((n_hist_tiles * (sp + 1)) / n_splits) : n_hist_tiles;

  if (n_splits > 1 && sp > 0 && tile_beg >= tile_end) {
    if (tid < kBQ) {
      const int fq = base_flat_q + tid;
      if (fq < total_q) {
        const int q_m = fq / gqa;
        const int q_h = hkv * gqa + (fq - q_m * gqa);
        const size_t ml_idx = static_cast<size_t>((m0 + q_m) * n_head + q_h) * n_splits + sp;
        part_m[ml_idx] = -1e30f;
        part_l[ml_idx] = 0.0f;
      }
    }
    return;
  }

  const float q_pre = kFastF16Acc ? (0.25f * attn_scale) : 1.0f;
  const float kPostScale = kFastF16Acc ? 4.0f : attn_scale;
  const float kPostLog2 = kPostScale * kLog2e;
  const bool no_softcap = (softcap <= 0.0f);

  for (int idx = tid; idx < kBQ * (kD / 8); idx += 128) {
    const int rq = idx >> 6;
    const int d8 = (idx & 63) << 3;
    const int flat_q = base_flat_q + rq;
    union { uint4 u4; __half2 h2[4]; } dst;
    dst.u4 = make_uint4(0u, 0u, 0u, 0u);
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float* qp = q + (static_cast<size_t>(m0 + q_m) * n_head + q_h) * kD + d8;
      const float4 q0 = __ldg(reinterpret_cast<const float4*>(qp));
      const float4 q1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
      dst.h2[0] = __floats2half2_rn(q0.x * q_pre, q0.y * q_pre);
      dst.h2[1] = __floats2half2_rn(q0.z * q_pre, q0.w * q_pre);
      dst.h2[2] = __floats2half2_rn(q1.x * q_pre, q1.y * q_pre);
      dst.h2[3] = __floats2half2_rn(q1.z * q_pre, q1.w * q_pre);
    }
    *reinterpret_cast<uint4*>(sm.q + fa80_off512(rq, d8)) = dst.u4;
  }

  const int warp_flat_base = base_flat_q + q_warp * 16;
  const bool warp_active = (warp_flat_base < total_q);
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);
  const int fq0 = warp_flat_base + g;
  const int fq1 = warp_flat_base + 8 + g;
  const bool vq0 = (fq0 < total_q);
  const bool vq1 = (fq1 < total_q);
  const int qm0 = vq0 ? (fq0 / gqa) : 0;
  const int qm1 = vq1 ? (fq1 / gqa) : 0;
  const int pq0 = vq0 ? sm.s_pos[qm0] : -1;
  const int pq1 = vq1 ? sm.s_pos[qm1] : -1;
  const int mp0 = is_sliding ? max(0, pq0 - sliding_window + 1) : 0;
  const int mp1 = is_sliding ? max(0, pq1 - sliding_window + 1) : 0;
  const uint32_t mask0 = (tree_mask && vq0) ? sm.s_mask[qm0] : 0u;
  const uint32_t mask1 = (tree_mask && vq1) ? sm.s_mask[qm1] : 0u;

  const int a_mat = lane >> 3;
  const int a_row_off = (lane & 7) + ((a_mat & 1) << 3);
  const int a_col_h = (a_mat >> 1) * 8;
  const int b_row_off = lane & 7;
  const int b_col_h = ((lane >> 3) & 1) * 8;
  const int v_d8 = (tid & 63) << 3;
  const int k_base_tid = tid >> 6;  // 0 or 1 (2 rows per step x 16 = 32 KV rows)

  float o_acc[32][4];
#pragma unroll
  for (int n = 0; n < 32; ++n) {
    o_acc[n][0] = 0.0f; o_acc[n][1] = 0.0f; o_acc[n][2] = 0.0f; o_acc[n][3] = 0.0f;
  }
  float row_m0 = -1e30f, row_l0 = 0.0f;
  float row_m1 = -1e30f, row_l1 = 0.0f;

  auto run_kv_tile = [&](auto&& slot_fn, auto&& vis0_fn, auto&& vis1_fn, bool fast_all_in_win) {
#pragma unroll 2
    for (int u = 0; u < kU; ++u) {
      const int k = k_base_tid + u * 2;
      const int slot = slot_fn(k);
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        if constexpr (KV_FP4) {
          const size_t byte_off = head_idx * (kD >> 1) + (v_d8 >> 1);
          const size_t sc_idx = head_idx * (kD >> 5) + (v_d8 >> 5);
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[sc_idx]));
          const uint32_t rk = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_cache_raw) + byte_off));
          kv4 = fp4x8_to_half8_scaled(rk, ks2);
        } else if constexpr (KV_INT8) {
          const size_t elem_off = head_idx * kD + v_d8;
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[head_idx]));
          const uint2 rk = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(k_cache_raw) + elem_off));
          kv4 = int8x8_to_half8_scaled(rk, ks2);
        } else {
          const size_t elem_off = head_idx * kD + v_d8;
          kv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.u.kv + fa80_off512(k, v_d8)) = kv4;
    }
    __syncthreads();

    float s_acc[kNT][4] = {};
    if (warp_active) {
      if constexpr (kFastF16Acc) {
        uint32_t s_h2[kNT][2] = {};
#pragma unroll 2
        for (int ks = 0; ks < 16; ++ks) {
          const int kd = d_base + ks * 16;
          uint32_t qa[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa80_off512(q_warp * 16 + a_row_off, kd + a_col_h));
#pragma unroll
          for (int nt = 0; nt < kNT; ++nt) {
            uint32_t kb[2];
            vx::gpu::ldmatrix_m8n8_x2_b16(kb, sm.u.kv + fa80_off512(nt * 8 + b_row_off, kd + b_col_h));
            vx::gpu::mma_m16n8k16_f16_f16(s_h2[nt][0], s_h2[nt][1], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
          }
        }
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[nt][0]));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[nt][1]));
          s_acc[nt][0] = f0.x; s_acc[nt][1] = f0.y;
          s_acc[nt][2] = f1.x; s_acc[nt][3] = f1.y;
        }
      } else {
#pragma unroll 2
        for (int ks = 0; ks < 16; ++ks) {
          const int kd = d_base + ks * 16;
          uint32_t qa[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa80_off512(q_warp * 16 + a_row_off, kd + a_col_h));
#pragma unroll
          for (int nt = 0; nt < kNT; ++nt) {
            uint32_t kb[2];
            vx::gpu::ldmatrix_m8n8_x2_b16(kb, sm.u.kv + fa80_off512(nt * 8 + b_row_off, kd + b_col_h));
            vx::gpu::mma_m16n8k16_f32_f16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                          qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
          }
        }
      }
    }
    __syncthreads();
    if (warp_active) {
#pragma unroll
      for (int nt = 0; nt < kNT; ++nt) {
        *reinterpret_cast<float4*>(&sm.u.qk_half[q_warp][d_half][lane][nt * 4]) =
            make_float4(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
      }
    }
    __syncthreads();
    if (warp_active) {
#pragma unroll
      for (int nt = 0; nt < kNT; ++nt) {
        const float4 p = *reinterpret_cast<const float4*>(&sm.u.qk_half[q_warp][1 - d_half][lane][nt * 4]);
        s_acc[nt][0] += p.x; s_acc[nt][1] += p.y; s_acc[nt][2] += p.z; s_acc[nt][3] += p.w;
      }
    }
    __syncthreads();

#pragma unroll 2
    for (int u = 0; u < kU; ++u) {
      const int k = k_base_tid + u * 2;
      const int slot = slot_fn(k);
      uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        if constexpr (KV_FP4) {
          const size_t byte_off = head_idx * (kD >> 1) + (v_d8 >> 1);
          const size_t sc_idx = head_idx * (kD >> 5) + (v_d8 >> 5);
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[sc_idx]));
          const uint32_t rv = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_cache_raw) + byte_off));
          vv4 = fp4x8_to_half8_scaled(rv, vs2);
        } else if constexpr (KV_INT8) {
          const size_t elem_off = head_idx * kD + v_d8;
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[head_idx]));
          const uint2 rv = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(v_cache_raw) + elem_off));
          vv4 = int8x8_to_half8_scaled(rv, vs2);
        } else {
          const size_t elem_off = head_idx * kD + v_d8;
          vv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.u.kv + fa80_off512(k, v_d8)) = vv4;
    }

    uint32_t pa[kK16][4] = {};
    if (warp_active) {
      float lm0 = -1e30f, lm1 = -1e30f;
      if (fast_all_in_win) {
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
          s_acc[nt][0] *= kPostLog2; s_acc[nt][1] *= kPostLog2;
          s_acc[nt][2] *= kPostLog2; s_acc[nt][3] *= kPostLog2;
          lm0 = fmaxf(lm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
          lm1 = fmaxf(lm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int c = nt * 8 + 2 * t4 + e;
            if (vis0_fn(c)) {
              float v = s_acc[nt][e] * kPostScale;
              if (!no_softcap) v = softcap * fast_tanhf(v / softcap);
              v *= kLog2e;
              s_acc[nt][e] = v;
              lm0 = fmaxf(lm0, v);
            } else {
              s_acc[nt][e] = -1e30f;
            }
            if (vis1_fn(c)) {
              float v = s_acc[nt][2 + e] * kPostScale;
              if (!no_softcap) v = softcap * fast_tanhf(v / softcap);
              v *= kLog2e;
              s_acc[nt][2 + e] = v;
              lm1 = fmaxf(lm1, v);
            } else {
              s_acc[nt][2 + e] = -1e30f;
            }
          }
        }
      }
      lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 1));
      lm0 = fmaxf(lm0, __shfl_xor_sync(0xFFFFFFFFu, lm0, 2));
      lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 1));
      lm1 = fmaxf(lm1, __shfl_xor_sync(0xFFFFFFFFu, lm1, 2));

      const float new_m0 = fmaxf(row_m0, lm0);
      const float new_m1 = fmaxf(row_m1, lm1);
      const float alpha0 = (new_m0 > row_m0 && row_l0 > 0.0f) ? exp2f(row_m0 - new_m0) : 1.0f;
      const float alpha1 = (new_m1 > row_m1 && row_l1 > 0.0f) ? exp2f(row_m1 - new_m1) : 1.0f;
      if (alpha0 != 1.0f || alpha1 != 1.0f) {
#pragma unroll
        for (int n = 0; n < 32; ++n) {
          o_acc[n][0] *= alpha0; o_acc[n][1] *= alpha0;
          o_acc[n][2] *= alpha1; o_acc[n][3] *= alpha1;
        }
      }

      float p_sum0 = 0.0f, p_sum1 = 0.0f;
#pragma unroll
      for (int k16 = 0; k16 < kK16; ++k16) {
        float pv[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int nt = k16 * 2 + j;
          if (fast_all_in_win) {
            pv[j][0] = exp2f(s_acc[nt][0] - new_m0); pv[j][1] = exp2f(s_acc[nt][1] - new_m0);
            pv[j][2] = exp2f(s_acc[nt][2] - new_m1); pv[j][3] = exp2f(s_acc[nt][3] - new_m1);
          } else {
            pv[j][0] = (s_acc[nt][0] > -1e29f && new_m0 > -1e29f) ? exp2f(s_acc[nt][0] - new_m0) : 0.0f;
            pv[j][1] = (s_acc[nt][1] > -1e29f && new_m0 > -1e29f) ? exp2f(s_acc[nt][1] - new_m0) : 0.0f;
            pv[j][2] = (s_acc[nt][2] > -1e29f && new_m1 > -1e29f) ? exp2f(s_acc[nt][2] - new_m1) : 0.0f;
            pv[j][3] = (s_acc[nt][3] > -1e29f && new_m1 > -1e29f) ? exp2f(s_acc[nt][3] - new_m1) : 0.0f;
          }
          p_sum0 += pv[j][0] + pv[j][1];
          p_sum1 += pv[j][2] + pv[j][3];
        }
        const __half2 h0 = __floats2half2_rn(pv[0][0], pv[0][1]);
        const __half2 h1 = __floats2half2_rn(pv[0][2], pv[0][3]);
        const __half2 h2 = __floats2half2_rn(pv[1][0], pv[1][1]);
        const __half2 h3 = __floats2half2_rn(pv[1][2], pv[1][3]);
        pa[k16][0] = *reinterpret_cast<const uint32_t*>(&h0);
        pa[k16][1] = *reinterpret_cast<const uint32_t*>(&h1);
        pa[k16][2] = *reinterpret_cast<const uint32_t*>(&h2);
        pa[k16][3] = *reinterpret_cast<const uint32_t*>(&h3);
      }
      p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 1);
      p_sum0 += __shfl_xor_sync(0xFFFFFFFFu, p_sum0, 2);
      p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 1);
      p_sum1 += __shfl_xor_sync(0xFFFFFFFFu, p_sum1, 2);
      row_m0 = new_m0; row_l0 = row_l0 * alpha0 + p_sum0;
      row_m1 = new_m1; row_l1 = row_l1 * alpha1 + p_sum1;
    }

    __syncthreads();

    if (warp_active) {
      if constexpr (kFastF16Acc) {
#pragma unroll
        for (int dg = 0; dg < 16; ++dg) {
          uint32_t ot0_0 = 0u, ot0_1 = 0u, ot1_0 = 0u, ot1_1 = 0u;
#pragma unroll
          for (int k16 = 0; k16 < kK16; ++k16) {
            uint32_t vb[4];
            vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.u.kv + fa80_off512(k16 * 16 + a_row_off, d_base + dg * 16 + a_col_h));
            vx::gpu::mma_m16n8k16_f16_f16(ot0_0, ot0_1, pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[0], vb[1]);
            vx::gpu::mma_m16n8k16_f16_f16(ot1_0, ot1_1, pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[2], vb[3]);
          }
          const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&ot0_0));
          const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&ot0_1));
          const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&ot1_0));
          const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&ot1_1));
          o_acc[dg * 2 + 0][0] += f00.x; o_acc[dg * 2 + 0][1] += f00.y;
          o_acc[dg * 2 + 0][2] += f01.x; o_acc[dg * 2 + 0][3] += f01.y;
          o_acc[dg * 2 + 1][0] += f10.x; o_acc[dg * 2 + 1][1] += f10.y;
          o_acc[dg * 2 + 1][2] += f11.x; o_acc[dg * 2 + 1][3] += f11.y;
        }
      } else {
#pragma unroll
        for (int k16 = 0; k16 < kK16; ++k16) {
#pragma unroll
          for (int dg = 0; dg < 16; ++dg) {
            uint32_t vb[4];
            vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.u.kv + fa80_off512(k16 * 16 + a_row_off, d_base + dg * 16 + a_col_h));
            vx::gpu::mma_m16n8k16_f32_f16(
                o_acc[dg * 2 + 0][0], o_acc[dg * 2 + 0][1], o_acc[dg * 2 + 0][2], o_acc[dg * 2 + 0][3],
                pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[0], vb[1]);
            vx::gpu::mma_m16n8k16_f32_f16(
                o_acc[dg * 2 + 1][0], o_acc[dg * 2 + 1][1], o_acc[dg * 2 + 1][2], o_acc[dg * 2 + 1][3],
                pa[k16][0], pa[k16][1], pa[k16][2], pa[k16][3], vb[2], vb[3]);
          }
        }
      }
    }
    __syncthreads();
  };

  for (int ti = tile_beg; ti < tile_end; ++ti) {
    const int t0 = cta_hist_begin + ti * kBK;
    const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) && (t0 + kBK <= min_pos_cta) &&
                            (t0 + kBK <= cta_hist_end) && all_valid_warp;
    run_kv_tile(
        [&](int k) -> int {
          const int t = t0 + k;
          if (t >= cta_hist_end) return -1;
          if (bt_ptr) {
            const int bid = bt_ptr[t >> 4];
            return (bid >= 0) ? ((bid << 4) + (t & 15)) : -1;
          }
          return kv_base + (is_sliding ? (t % kv_ring_cap) : t);
        },
        [&](int c) -> bool { const int t = t0 + c; return vq0 && (t < cta_hist_end) && (t >= mp0) && (t <= pq0); },
        [&](int c) -> bool { const int t = t0 + c; return vq1 && (t < cta_hist_end) && (t >= mp1) && (t <= pq1); },
        all_in_win);
  }

  if (sp == 0) {
    for (int j0 = 0; j0 < m_cnt; j0 += kBK) {
      run_kv_tile(
          [&](int j) -> int { const int jj = j0 + j; return (jj < m_cnt) ? sm.s_slot[jj] : -1; },
          [&](int j) -> bool {
            const int jj = j0 + j;
            if (!vq0 || jj >= m_cnt) return false;
            const bool vis = tree_mask ? (((mask0 >> jj) & 1u) != 0u) : (jj <= qm0);
            return vis && (sm.s_pos[jj] >= mp0);
          },
          [&](int j) -> bool {
            const int jj = j0 + j;
            if (!vq1 || jj >= m_cnt) return false;
            const bool vis = tree_mask ? (((mask1 >> jj) & 1u) != 0u) : (jj <= qm1);
            return vis && (sm.s_pos[jj] >= mp1);
          },
          false);
    }
  }

  if (n_splits == 1) {
    const float inv_l0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
    const float inv_l1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
    if (vq0) {
      const int q_h = hkv * gqa + (fq0 - qm0 * gqa);
      float* out0 = attn_out + (static_cast<size_t>(m0 + qm0) * n_head + q_h) * kD + d_base;
#pragma unroll
      for (int n = 0; n < 32; ++n) {
        *reinterpret_cast<float2*>(out0 + n * 8 + 2 * t4) =
            make_float2(o_acc[n][0] * inv_l0, o_acc[n][1] * inv_l0);
      }
    }
    if (vq1) {
      const int q_h = hkv * gqa + (fq1 - qm1 * gqa);
      float* out1 = attn_out + (static_cast<size_t>(m0 + qm1) * n_head + q_h) * kD + d_base;
#pragma unroll
      for (int n = 0; n < 32; ++n) {
        *reinterpret_cast<float2*>(out1 + n * 8 + 2 * t4) =
            make_float2(o_acc[n][2] * inv_l1, o_acc[n][3] * inv_l1);
      }
    }
  } else {
    if (vq0) {
      const int q_h = hkv * gqa + (fq0 - qm0 * gqa);
      const size_t ml_idx = static_cast<size_t>((m0 + qm0) * n_head + q_h) * n_splits + sp;
      float* out0 = part_o + ml_idx * kD + d_base;
#pragma unroll
      for (int n = 0; n < 32; ++n) {
        *reinterpret_cast<float2*>(out0 + n * 8 + 2 * t4) = make_float2(o_acc[n][0], o_acc[n][1]);
      }
      if (d_half == 0 && t4 == 0) { part_m[ml_idx] = (row_m0 > -1e29f) ? (row_m0 * kLn2) : -1e30f; part_l[ml_idx] = row_l0; }
    }
    if (vq1) {
      const int q_h = hkv * gqa + (fq1 - qm1 * gqa);
      const size_t ml_idx = static_cast<size_t>((m0 + qm1) * n_head + q_h) * n_splits + sp;
      float* out1 = part_o + ml_idx * kD + d_base;
#pragma unroll
      for (int n = 0; n < 32; ++n) {
        *reinterpret_cast<float2*>(out1 + n * 8 + 2 * t4) = make_float2(o_acc[n][2], o_acc[n][3]);
      }
      if (d_half == 0 && t4 == 0) { part_m[ml_idx] = (row_m1 > -1e29f) ? (row_m1 * kLn2) : -1e30f; part_l[ml_idx] = row_l1; }
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M_or_nseqs; (void)prefix_or_tps; (void)seqs;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap; (void)positions;
  (void)kv_slots; (void)tree_mask; (void)attn_out; (void)k_scale_cache; (void)v_scale_cache;
  (void)prefix_len_ptr; (void)n_splits; (void)part_o; (void)part_m; (void)part_l;
  (void)block_tables; (void)block_table_stride;
#endif
}

// Fast Volta (sm_70) / Fallback Register-Pipelined Wide FlashDecoding for `HEAD_DIM == 256` & `HEAD_DIM == 512`
template <bool KV_INT8, int HEAD_DIM, int WARPS = (HEAD_DIM == 512 ? 4 : 8), bool IS_BATCH = false>
static __global__ void __launch_bounds__(WARPS * 32) k_flash_tree_attention_wide(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ prefix_len_ptr = nullptr,
    const int32_t* __restrict__ block_table = nullptr,
    const int32_t* __restrict__ vision_block_id = nullptr,
    const BatchSeqDesc* __restrict__ seqs = nullptr,
    const int32_t* __restrict__ tok_seq_id = nullptr,
    int block_table_stride = 0) {
  static_assert(HEAD_DIM == 256 || HEAD_DIM == 512, "k_flash_tree_attention_wide requires HEAD_DIM 256 or 512");
  constexpr int kWarps = WARPS;
  constexpr int kN4 = HEAD_DIM / 128;
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ __align__(16) float s_out[kWarps][HEAD_DIM];

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;

  const float4* q_src4 = reinterpret_cast<const float4*>(q + (static_cast<size_t>(m) * n_head + h) * HEAD_DIM);
  float4 qv[kN4];
#pragma unroll
  for (int u = 0; u < kN4; ++u) qv[u] = __ldg(q_src4 + lane * kN4 + u);

  int32_t qp[kN4];
  float q_attn_scale = attn_scale;
  if constexpr (KV_INT8) {
    float qmax = 0.0f;
#pragma unroll
    for (int u = 0; u < kN4; ++u) {
      qmax = fmaxf(qmax, fmaxf(fmaxf(fabsf(qv[u].x), fabsf(qv[u].y)), fmaxf(fabsf(qv[u].z), fabsf(qv[u].w))));
    }
    qmax = warp_reduce_max(qmax);
    const float q_sc = (qmax > 1e-12f) ? (qmax * (1.0f / 127.0f)) : 0.0f;
    const float q_inv = (qmax > 1e-12f) ? (127.0f / qmax) : 0.0f;
    q_attn_scale = q_sc * attn_scale;
#pragma unroll
    for (int u = 0; u < kN4; ++u) {
      const int q0 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, qv[u].x * q_inv)));
      const int q1 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, qv[u].y * q_inv)));
      const int q2 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, qv[u].z * q_inv)));
      const int q3 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, qv[u].w * q_inv)));
      const uint32_t pk = (static_cast<uint32_t>(q0) & 0xFFu) |
                          ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                          ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                          ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
      qp[u] = static_cast<int32_t>(pk);
    }
  }

  const int eff_prefix_len = (!IS_BATCH && prefix_len_ptr) ? prefix_len_ptr[0] : prefix_len;
  const BatchSeqDesc sd = IS_BATCH ? seqs[tok_seq_id[m]] : BatchSeqDesc{0, M, 0, eff_prefix_len};
  const int m_local = IS_BATCH ? (m - sd.tok_offset) : m;
  const int pos_m = positions ? positions[m] : (sd.prefix_len + m_local);
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(sd.prefix_len, pos_m + 1);
  const bool has_softcap = (softcap > 0.0f);

  float o_acc[kN4 * 4];
#pragma unroll
  for (int i = 0; i < kN4 * 4; ++i) o_acc[i] = 0.0f;
  float m_max = -1e30f;
  float l_sum = 0.0f;

  auto attend_slot = [&](int slot) {
    const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
    const size_t elem_off = head_idx * HEAD_DIM;
    if constexpr (KV_INT8) {
      const int8_t* kh = static_cast<const int8_t*>(k_cache_raw) + elem_off;
      const int8_t* vh = static_cast<const int8_t*>(v_cache_raw) + elem_off;
      int32_t kw[kN4], vw[kN4];
      const __half ks_h = __ldg(&k_scale_cache[head_idx]);
      const __half vs_h = __ldg(&v_scale_cache[head_idx]);
      if constexpr (HEAD_DIM == 512) {
        const int4 k4 = __ldg(reinterpret_cast<const int4*>(kh) + lane);
        const int4 v4 = __ldg(reinterpret_cast<const int4*>(vh) + lane);
        kw[0] = k4.x; kw[1] = k4.y; kw[2] = k4.z; kw[3] = k4.w;
        vw[0] = v4.x; vw[1] = v4.y; vw[2] = v4.z; vw[3] = v4.w;
      } else {
        const int2 k2 = __ldg(reinterpret_cast<const int2*>(kh) + lane);
        const int2 v2 = __ldg(reinterpret_cast<const int2*>(vh) + lane);
        kw[0] = k2.x; kw[1] = k2.y;
        vw[0] = v2.x; vw[1] = v2.y;
      }
      int32_t qk_i32 = 0;
#pragma unroll
      for (int u = 0; u < kN4; ++u) qk_i32 = __dp4a(qp[u], kw[u], qk_i32);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) qk_i32 += __shfl_xor_sync(0xFFFFFFFFu, qk_i32, off);
      float dot = static_cast<float>(qk_i32) * (__half2float(ks_h) * q_attn_scale);
      if (has_softcap) dot = softcap * fast_tanhf(dot / softcap);
      const float m_new = fmaxf(m_max, dot);
      const float alpha = __expf(m_max - m_new);
      const float beta = __expf(dot - m_new);
      const float beta_vs = beta * __half2float(vs_h);
      l_sum = l_sum * alpha + beta;
#pragma unroll
      for (int u = 0; u < kN4; ++u) {
        const char4 vb = *reinterpret_cast<const char4*>(&vw[u]);
        o_acc[u * 4 + 0] = __fmaf_rn(beta_vs, static_cast<float>(vb.x), o_acc[u * 4 + 0] * alpha);
        o_acc[u * 4 + 1] = __fmaf_rn(beta_vs, static_cast<float>(vb.y), o_acc[u * 4 + 1] * alpha);
        o_acc[u * 4 + 2] = __fmaf_rn(beta_vs, static_cast<float>(vb.z), o_acc[u * 4 + 2] * alpha);
        o_acc[u * 4 + 3] = __fmaf_rn(beta_vs, static_cast<float>(vb.w), o_acc[u * 4 + 3] * alpha);
      }
      m_max = m_new;
    } else {
      const __half* kh = static_cast<const __half*>(k_cache_raw) + elem_off;
      const __half* vh = static_cast<const __half*>(v_cache_raw) + elem_off;
      uint4 kr[kN4 / 2], vr[kN4 / 2];
#pragma unroll
      for (int g = 0; g < kN4 / 2; ++g) {
        kr[g] = __ldg(reinterpret_cast<const uint4*>(kh) + lane * (kN4 / 2) + g);
        vr[g] = __ldg(reinterpret_cast<const uint4*>(vh) + lane * (kN4 / 2) + g);
      }
      float dot = 0.0f;
#pragma unroll
      for (int g = 0; g < kN4 / 2; ++g) {
        const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kr[g].x));
        const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kr[g].y));
        const float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&kr[g].z));
        const float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&kr[g].w));
        const float4 qa = qv[g * 2 + 0];
        const float4 qb = qv[g * 2 + 1];
        dot = __fmaf_rn(qa.x, k0.x, __fmaf_rn(qa.y, k0.y, __fmaf_rn(qa.z, k1.x, __fmaf_rn(qa.w, k1.y, dot))));
        dot = __fmaf_rn(qb.x, k2.x, __fmaf_rn(qb.y, k2.y, __fmaf_rn(qb.z, k3.x, __fmaf_rn(qb.w, k3.y, dot))));
      }
      dot = warp_reduce_sum(dot) * attn_scale;
      if (has_softcap) dot = softcap * fast_tanhf(dot / softcap);
      const float m_new = fmaxf(m_max, dot);
      const float alpha = __expf(m_max - m_new);
      const float beta = __expf(dot - m_new);
      l_sum = l_sum * alpha + beta;
#pragma unroll
      for (int g = 0; g < kN4 / 2; ++g) {
        const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vr[g].x));
        const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vr[g].y));
        const float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&vr[g].z));
        const float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&vr[g].w));
        const int b = g * 8;
        o_acc[b + 0] = __fmaf_rn(beta, v0.x, o_acc[b + 0] * alpha);
        o_acc[b + 1] = __fmaf_rn(beta, v0.y, o_acc[b + 1] * alpha);
        o_acc[b + 2] = __fmaf_rn(beta, v1.x, o_acc[b + 2] * alpha);
        o_acc[b + 3] = __fmaf_rn(beta, v1.y, o_acc[b + 3] * alpha);
        o_acc[b + 4] = __fmaf_rn(beta, v2.x, o_acc[b + 4] * alpha);
        o_acc[b + 5] = __fmaf_rn(beta, v2.y, o_acc[b + 5] * alpha);
        o_acc[b + 6] = __fmaf_rn(beta, v3.x, o_acc[b + 6] * alpha);
        o_acc[b + 7] = __fmaf_rn(beta, v3.y, o_acc[b + 7] * alpha);
      }
      m_max = m_new;
    }
  };

  const bool use_bt = (block_table != nullptr) && (!IS_BATCH || block_table_stride > 0);
  const int32_t* bt_row = use_bt ? (IS_BATCH ? (block_table + sd.kv_base * block_table_stride) : block_table) : nullptr;
  if (hist_begin + warp < hist_end) {
    if (bt_row) {
      for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
        const int bid = bt_row[t >> 4];
        if (bid >= 0) attend_slot((bid << 4) + (t & 15));
      }
    } else {
      int rel = is_sliding ? ((hist_begin + warp) % kv_ring_cap) : (hist_begin + warp);
      for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
        attend_slot(sd.kv_base + rel);
        rel += kWarps;
        if (is_sliding && rel >= kv_ring_cap) rel -= kv_ring_cap;
      }
    }
  }
  const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
  for (int j = warp; j < sd.tok_count; j += kWarps) {
    const bool visible = tree_mask ? (((mask_m >> j) & 1u) != 0u) : (j <= m_local);
    const int pj = positions ? positions[sd.tok_offset + j] : (sd.prefix_len + j);
    if (visible && pj >= min_pos) {
      int slot;
      if (kv_slots) {
        slot = kv_slots[sd.tok_offset + j];
      } else if (bt_row) {
        const int bid = bt_row[pj >> 4];
        if (bid < 0) continue;
        slot = (bid << 4) + (pj & 15);
      } else {
        slot = IS_BATCH ? (sd.kv_base + (is_sliding ? (pj % kv_ring_cap) : pj))
                        : (is_sliding ? ((eff_prefix_len + j) % kv_ring_cap) : (eff_prefix_len + j));
      }
      attend_slot(slot);
    }
  }

  if (lane == 0) { s_max[warp] = m_max; s_sum[warp] = l_sum; }
  float4* sout4 = reinterpret_cast<float4*>(s_out[warp]);
#pragma unroll
  for (int u = 0; u < kN4; ++u) {
    sout4[lane * kN4 + u] = make_float4(o_acc[u * 4 + 0], o_acc[u * 4 + 1], o_acc[u * 4 + 2], o_acc[u * 4 + 3]);
  }
  __syncthreads();

  if (warp == 0) {
    float g_max = -1e30f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
    float g_sum = 0.0f;
    float w_scale[kWarps];
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      w_scale[w] = (s_sum[w] > 0.0f) ? __expf(s_max[w] - g_max) : 0.0f;
      g_sum += s_sum[w] * w_scale[w];
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float4* dst4 = reinterpret_cast<float4*>(attn_out + (static_cast<size_t>(m) * n_head + h) * HEAD_DIM);
#pragma unroll
    for (int u = 0; u < kN4; ++u) {
      float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        const float4 sv = reinterpret_cast<const float4*>(s_out[w])[lane * kN4 + u];
        const float ws = w_scale[w];
        val.x = __fmaf_rn(sv.x, ws, val.x); val.y = __fmaf_rn(sv.y, ws, val.y);
        val.z = __fmaf_rn(sv.z, ws, val.z); val.w = __fmaf_rn(sv.w, ws, val.w);
      }
      dst4[lane * kN4 + u] = make_float4(val.x * inv_sum, val.y * inv_sum, val.z * inv_sum, val.w * inv_sum);
    }
  }
}


// ---- 3a-d512. Ampere / Ada (`sm_80+`) Tensor-Core `mma.m16n8k16` FlashPrefill GQA for `head_dim == 512` ----
// Eliminates scalar `k_flash_decode_attn` fallback on Gemma-4 Global layers (`head_dim == 512`) across 4K..32K prefill!
// Layout: `kBQ = 32`, `kBK = 32`, `256 threads` (8 warps = 2 Q-halves x 4 D-quads of 128 cols each):
//   - Each warp owns 16x128 of O (`64` floats/lane, 0 register spills, identical `fa86_a128_16B` 0-conflict XOR swizzle).
//   - `80.5 KiB` dynamic SMEM (`32 KiB Q + 32 KiB KV + 16.5 KiB padded s_part`) -> fits 100 KiB opt-in SMEM on sm_80/86/89/90/120.
//   - Consumer `sm_86`/`sm_89`: 2x full-rate `mma.m16n8k16.f16.f16` per 128-col quad + FP32 quad reduction & running `o_acc`.
struct alignas(16) FlashPrefillSm80D512Smem {
  __half q[4][32 * 128];       // 32,768 B (4 D-quads x 32 Q-rows x 128 cols, fa86_a128_16B swizzled)
  __half kv[4][32 * 128];      // 32,768 B (4 D-quads x 32 K/V-rows x 128 cols, fa86_a128_16B swizzled)
  float s_part[2][4][16][33];  // 16,896 B (2 Q-halves x 4 D-quads x 16 rows x 33 padded cols -> 0 bank conflicts!)
};
static_assert(sizeof(FlashPrefillSm80D512Smem) == 82432, "FlashPrefillSm80D512Smem must be exact 82,432 B");

template <bool KV_INT8 = false, bool FAST_F16_ACC = false>
__global__ void __launch_bounds__(256, 1) k_flash_prefill_m16n8k16_d512_sm80(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ block_table = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  static constexpr int kBQ = 32;
  static constexpr int kBK = 32;
  static constexpr int kD = 512;
  static constexpr float kLog2e = 1.4426950408889634f;
  static constexpr bool kFastF16Acc = FAST_F16_ACC;

  extern __shared__ __align__(16) uint8_t raw_d512_smem[];
  auto& sm = *reinterpret_cast<FlashPrefillSm80D512Smem*>(raw_d512_smem);

  const int hkv = static_cast<int>(blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  // Reverse Y-block schedule: launch longest causal Q tiles first so short tiles fill the tail wave!
  const int rev_by = static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y);
  const int base_flat_q = rev_by * kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q_half = warp >> 2;  // 0 or 1 (Q rows 0..15 or 16..31)
  const int d_quad = warp & 3;   // 0..3   (D cols 0..127, 128..255, 256..383, 384..511)
  const int g_id = lane >> 2;    // 0..7
  const int t_id = lane & 3;     // 0..3
  const bool no_softcap = (softcap <= 0.0f);
  const float q_scale = kFastF16Acc ? (no_softcap ? (attn_scale * kLog2e) : attn_scale) : 1.0f;

  // Stage Q[32][512] into 4 x 16B XOR-swizzled sm.q[dq] (`8` iterations/thread).
  for (int idx = tid; idx < kBQ * (kD / 8); idx += 256) {
    const int rq = idx >> 6;
    const int c8_all = idx & 63;
    const int dq = c8_all >> 4;
    const int c8 = c8_all & 15;
    const int d8 = c8_all << 3;
    const int flat_q = base_flat_q + rq;
    uint4 dst_u4 = make_uint4(0u, 0u, 0u, 0u);
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float* qsrc = q + (static_cast<size_t>(q_m) * n_head + q_h) * kD + d8;
      const float4 qv0 = __ldg(reinterpret_cast<const float4*>(qsrc));
      const float4 qv1 = __ldg(reinterpret_cast<const float4*>(qsrc + 4));
      const __half2 h0 = __floats2half2_rn(qv0.x * q_scale, qv0.y * q_scale);
      const __half2 h1 = __floats2half2_rn(qv0.z * q_scale, qv0.w * q_scale);
      const __half2 h2 = __floats2half2_rn(qv1.x * q_scale, qv1.y * q_scale);
      const __half2 h3 = __floats2half2_rn(qv1.z * q_scale, qv1.w * q_scale);
      dst_u4.x = *reinterpret_cast<const uint32_t*>(&h0);
      dst_u4.y = *reinterpret_cast<const uint32_t*>(&h1);
      dst_u4.z = *reinterpret_cast<const uint32_t*>(&h2);
      dst_u4.w = *reinterpret_cast<const uint32_t*>(&h3);
    }
    *reinterpret_cast<uint4*>(sm.q[dq] + fa86_a128_16B(rq, c8)) = dst_u4;
  }

  const int first_pos = prefix_len + (base_flat_q / gqa);
  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int last_pos = prefix_len + (last_flat_q / gqa);
  const int cta_t_start = is_sliding ? max(0, first_pos - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, last_pos + 1);
  const int cta_full_min_t = is_sliding ? max(0, last_pos - sliding_window + 1) : 0;
  const int warp_flat_base = base_flat_q + q_half * 16;
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);

  const int fq_lo = warp_flat_base + g_id;
  const int fq_hi = fq_lo + 8;
  const bool vq_lo = (fq_lo < total_q);
  const bool vq_hi = (fq_hi < total_q);

  float o_acc[16][4];
#pragma unroll
  for (int d8 = 0; d8 < 16; ++d8) {
    o_acc[d8][0] = 0.0f; o_acc[d8][1] = 0.0f; o_acc[d8][2] = 0.0f; o_acc[d8][3] = 0.0f;
  }
  float row_m_lo = -1e30f, row_l_lo = 0.0f;
  float row_m_hi = -1e30f, row_l_hi = 0.0f;

  const int t_begin = (cta_t_start / kBK) * kBK;
  const int kv_r = tid >> 3;      // 0..31 (1 row per 8 threads -> loads scale ONCE per row!)
  const int kv_lane8 = tid & 7;   // 0..7
  const int qr_lane = q_half * 16 + (lane & 15);
  const int q_hi_c8 = lane >> 4;
  const int kb_lane_r = ((lane >> 4) << 3) + (lane & 7);
  const int kb_hi_c8 = (lane >> 3) & 1;

  struct RawKv512 { uint2 r[8]; __half s; bool valid; };
  auto issue_kv_i8 = [&](int t_tile, const void* raw_ptr, const __half* sc_ptr, RawKv512& dst) {
    const int t = t_tile + kv_r;
    const int bid = (t < cta_t_end && block_table) ? block_table[t >> 4] : 0;
    dst.valid = (t < cta_t_end) && (!block_table || bid >= 0);
    if (dst.valid) {
      const int slot = block_table ? ((bid << 4) + (t & 15)) : (is_sliding ? (t % kv_ring_cap) : t);
      const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
      dst.s = __ldg(&sc_ptr[head_idx]);
      const int8_t* base_i8 = static_cast<const int8_t*>(raw_ptr) + head_idx * kD;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int c8_all = u * 8 + kv_lane8;
        dst.r[u] = __ldg(reinterpret_cast<const uint2*>(base_i8 + (c8_all << 3)));
      }
    } else {
      dst.s = __float2half_rn(0.0f);
    }
  };
  auto store_kv_i8 = [&](const RawKv512& src) {
    const __half2 sc2 = __half2half2(src.s);
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int c8_all = u * 8 + kv_lane8;
      const int dq = c8_all >> 4;
      const int c8 = c8_all & 15;
      const uint4 kv4 = src.valid ? int8x8_to_half8_scaled(src.r[u], sc2) : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(sm.kv[dq] + fa86_a128_16B(kv_r, c8)) = kv4;
    }
  };
  auto issue_kv_f16_async = [&](int t_tile, const void* raw_ptr) {
    const int t = t_tile + kv_r;
    const int bid = (t < cta_t_end && block_table) ? block_table[t >> 4] : 0;
    const bool valid = (t < cta_t_end) && (!block_table || bid >= 0);
    const int slot = valid ? (block_table ? ((bid << 4) + (t & 15)) : (is_sliding ? (t % kv_ring_cap) : t)) : 0;
    const __half* base_f16 = static_cast<const __half*>(raw_ptr) + (static_cast<size_t>(slot) * n_head_kv + hkv) * kD;
    const int cbytes = valid ? 16 : 0;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int c8_all = u * 8 + kv_lane8;
      const int dq = c8_all >> 4;
      const int c8 = c8_all & 15;
      const uint32_t dst_sm = static_cast<uint32_t>(__cvta_generic_to_shared(
          sm.kv[dq] + fa86_a128_16B(kv_r, c8)));
      const uint4* src_ptr = reinterpret_cast<const uint4*>(base_f16 + (c8_all << 3));
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                   :: "r"(dst_sm), "l"(src_ptr), "r"(cbytes) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  if (t_begin < cta_t_end) {
    if constexpr (KV_INT8) {
      RawKv512 k0{};
      issue_kv_i8(t_begin, k_cache_raw, k_scale_cache, k0);
      store_kv_i8(k0);
    } else {
      issue_kv_f16_async(t_begin, k_cache_raw);
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
  }
  __syncthreads();

  for (int t0 = t_begin; t0 < cta_t_end; t0 += kBK) {
    // 1. Partial Q[16, 128] * K[32, 128]^T for this warp's D-quad -> sm.s_part[q_half][d_quad][16][32]!
    float s_loc[4][4];
    if constexpr (kFastF16Acc) {
      uint32_t sh[4][2] = {};
#pragma unroll
      for (int k16 = 0; k16 < 8; ++k16) {
        uint32_t qa[4];
        const int c8_e = 2 * k16;
        vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q[d_quad] + fa86_a128_16B(qr_lane, c8_e + q_hi_c8));
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
          uint32_t kb[4];
          const int kr = kp * 16 + kb_lane_r;
          vx::gpu::ldmatrix_m8n8_x4_b16(kb, sm.kv[d_quad] + fa86_a128_16B(kr, c8_e + kb_hi_c8));
          const int n0 = kp * 2, n1 = n0 + 1;
          vx::gpu::mma_m16n8k16_f16_f16(sh[n0][0], sh[n0][1], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
          vx::gpu::mma_m16n8k16_f16_f16(sh[n1][0], sh[n1][1], qa[0], qa[1], qa[2], qa[3], kb[2], kb[3]);
        }
      }
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sh[n][0]));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&sh[n][1]));
        s_loc[n][0] = f01.x; s_loc[n][1] = f01.y; s_loc[n][2] = f23.x; s_loc[n][3] = f23.y;
      }
    } else {
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        s_loc[n][0] = 0.0f; s_loc[n][1] = 0.0f; s_loc[n][2] = 0.0f; s_loc[n][3] = 0.0f;
      }
#pragma unroll
      for (int k16 = 0; k16 < 8; ++k16) {
        uint32_t qa[4];
        const int c8_e = 2 * k16;
        vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q[d_quad] + fa86_a128_16B(qr_lane, c8_e + q_hi_c8));
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
          uint32_t kb[4];
          const int kr = kp * 16 + kb_lane_r;
          vx::gpu::ldmatrix_m8n8_x4_b16(kb, sm.kv[d_quad] + fa86_a128_16B(kr, c8_e + kb_hi_c8));
          const int n0 = kp * 2, n1 = n0 + 1;
          vx::gpu::mma_m16n8k16_f32_f16(s_loc[n0][0], s_loc[n0][1], s_loc[n0][2], s_loc[n0][3],
                                        qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
          vx::gpu::mma_m16n8k16_f32_f16(s_loc[n1][0], s_loc[n1][1], s_loc[n1][2], s_loc[n1][3],
                                        qa[0], qa[1], qa[2], qa[3], kb[2], kb[3]);
        }
      }
    }

#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int c0 = n * 8 + 2 * t_id;
      sm.s_part[q_half][d_quad][g_id][c0 + 0]     = s_loc[n][0];
      sm.s_part[q_half][d_quad][g_id][c0 + 1]     = s_loc[n][1];
      sm.s_part[q_half][d_quad][g_id + 8][c0 + 0] = s_loc[n][2];
      sm.s_part[q_half][d_quad][g_id + 8][c0 + 1] = s_loc[n][3];
    }
    __syncthreads();  // Barrier #1: all 4 D-quads finished reading K from sm.kv and wrote s_part!

    // 2. Issue V[t0] DRAM loads BEFORE softmax so V latency hides behind D-quad sum + exp2f + o_acc rescale!
    RawKv512 v_raw{};
    if constexpr (KV_INT8) {
      issue_kv_i8(t0, v_cache_raw, v_scale_cache, v_raw);
    } else {
      (void)v_raw;
      issue_kv_f16_async(t0, v_cache_raw);
    }

    // 3. Reduce 4 D-quads in FP32 and run exact online softmax in registers.
    float s_acc[4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int c0 = n * 8 + 2 * t_id;
      s_acc[n][0] = (sm.s_part[q_half][0][g_id][c0 + 0] + sm.s_part[q_half][1][g_id][c0 + 0]) +
                    (sm.s_part[q_half][2][g_id][c0 + 0] + sm.s_part[q_half][3][g_id][c0 + 0]);
      s_acc[n][1] = (sm.s_part[q_half][0][g_id][c0 + 1] + sm.s_part[q_half][1][g_id][c0 + 1]) +
                    (sm.s_part[q_half][2][g_id][c0 + 1] + sm.s_part[q_half][3][g_id][c0 + 1]);
      s_acc[n][2] = (sm.s_part[q_half][0][g_id + 8][c0 + 0] + sm.s_part[q_half][1][g_id + 8][c0 + 0]) +
                    (sm.s_part[q_half][2][g_id + 8][c0 + 0] + sm.s_part[q_half][3][g_id + 8][c0 + 0]);
      s_acc[n][3] = (sm.s_part[q_half][0][g_id + 8][c0 + 1] + sm.s_part[q_half][1][g_id + 8][c0 + 1]) +
                    (sm.s_part[q_half][2][g_id + 8][c0 + 1] + sm.s_part[q_half][3][g_id + 8][c0 + 1]);
    }

    const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) && (t0 + kBK <= first_pos) && all_valid_warp;
    const float sc_log2 = attn_scale * kLog2e;
    (void)sc_log2;
    float lma = -1e30f;
    float lmb = -1e30f;
    if (all_in_win) {
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        if constexpr (!kFastF16Acc) {
          s_acc[n][0] *= sc_log2; s_acc[n][1] *= sc_log2;
          s_acc[n][2] *= sc_log2; s_acc[n][3] *= sc_log2;
        }
        lma = fmaxf(lma, fmaxf(s_acc[n][0], s_acc[n][1]));
        lmb = fmaxf(lmb, fmaxf(s_acc[n][2], s_acc[n][3]));
      }
    } else {
      const int pos_lo = vq_lo ? (prefix_len + (fq_lo / gqa)) : -1;
      const int pos_hi = vq_hi ? (prefix_len + (fq_hi / gqa)) : -1;
      const int min_p_lo = is_sliding ? max(0, pos_lo - sliding_window + 1) : 0;
      const int min_p_hi = is_sliding ? max(0, pos_hi - sliding_window + 1) : 0;
      auto eval_s = [&](float raw_s) -> float {
        if constexpr (kFastF16Acc) {
          return no_softcap ? raw_s : (softcap * tanhf(raw_s / softcap) * kLog2e);
        } else {
          if (no_softcap) return raw_s * sc_log2;
          return softcap * tanhf((raw_s * attn_scale) / softcap) * kLog2e;
        }
      };
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int tc0 = t0 + n * 8 + 2 * t_id;
        const int tc1 = tc0 + 1;
        if (vq_lo && tc0 < cta_t_end && tc0 >= min_p_lo && tc0 <= pos_lo) {
          const float v = eval_s(s_acc[n][0]); s_acc[n][0] = v; lma = fmaxf(lma, v);
        } else { s_acc[n][0] = -1e30f; }
        if (vq_lo && tc1 < cta_t_end && tc1 >= min_p_lo && tc1 <= pos_lo) {
          const float v = eval_s(s_acc[n][1]); s_acc[n][1] = v; lma = fmaxf(lma, v);
        } else { s_acc[n][1] = -1e30f; }
        if (vq_hi && tc0 < cta_t_end && tc0 >= min_p_hi && tc0 <= pos_hi) {
          const float v = eval_s(s_acc[n][2]); s_acc[n][2] = v; lmb = fmaxf(lmb, v);
        } else { s_acc[n][2] = -1e30f; }
        if (vq_hi && tc1 < cta_t_end && tc1 >= min_p_hi && tc1 <= pos_hi) {
          const float v = eval_s(s_acc[n][3]); s_acc[n][3] = v; lmb = fmaxf(lmb, v);
        } else { s_acc[n][3] = -1e30f; }
      }
    }

    lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 1));
    lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 2));
    lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 1));
    lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 2));

    const float new_m_lo = fmaxf(row_m_lo, lma);
    const float new_m_hi = fmaxf(row_m_hi, lmb);
    const float alpha_lo = (new_m_lo > row_m_lo && row_l_lo > 0.0f) ? exp2f(row_m_lo - new_m_lo) : 1.0f;
    const float alpha_hi = (new_m_hi > row_m_hi && row_l_hi > 0.0f) ? exp2f(row_m_hi - new_m_hi) : 1.0f;
    if (alpha_lo != 1.0f || alpha_hi != 1.0f) {
#pragma unroll
      for (int d8 = 0; d8 < 16; ++d8) {
        o_acc[d8][0] *= alpha_lo; o_acc[d8][1] *= alpha_lo;
        o_acc[d8][2] *= alpha_hi; o_acc[d8][3] *= alpha_hi;
      }
    }

    float pa_sum = 0.0f;
    float pb_sum = 0.0f;
    uint32_t p_a[2][4];
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const int n0 = 2 * kh;
      const int n1 = n0 + 1;
      float p00, p01, p02, p03, p10, p11, p12, p13;
      if (all_in_win) {
        p00 = exp2f(s_acc[n0][0] - new_m_lo); p01 = exp2f(s_acc[n0][1] - new_m_lo);
        p02 = exp2f(s_acc[n0][2] - new_m_hi); p03 = exp2f(s_acc[n0][3] - new_m_hi);
        p10 = exp2f(s_acc[n1][0] - new_m_lo); p11 = exp2f(s_acc[n1][1] - new_m_lo);
        p12 = exp2f(s_acc[n1][2] - new_m_hi); p13 = exp2f(s_acc[n1][3] - new_m_hi);
      } else {
        p00 = (s_acc[n0][0] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n0][0] - new_m_lo) : 0.0f;
        p01 = (s_acc[n0][1] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n0][1] - new_m_lo) : 0.0f;
        p02 = (s_acc[n0][2] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n0][2] - new_m_hi) : 0.0f;
        p03 = (s_acc[n0][3] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n0][3] - new_m_hi) : 0.0f;
        p10 = (s_acc[n1][0] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n1][0] - new_m_lo) : 0.0f;
        p11 = (s_acc[n1][1] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n1][1] - new_m_lo) : 0.0f;
        p12 = (s_acc[n1][2] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n1][2] - new_m_hi) : 0.0f;
        p13 = (s_acc[n1][3] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n1][3] - new_m_hi) : 0.0f;
      }
      pa_sum += (p00 + p01) + (p10 + p11);
      pb_sum += (p02 + p03) + (p12 + p13);
      const __half2 h0 = __floats2half2_rn(p00, p01);
      const __half2 h1 = __floats2half2_rn(p02, p03);
      const __half2 h2 = __floats2half2_rn(p10, p11);
      const __half2 h3 = __floats2half2_rn(p12, p13);
      p_a[kh][0] = *reinterpret_cast<const uint32_t*>(&h0);
      p_a[kh][1] = *reinterpret_cast<const uint32_t*>(&h1);
      p_a[kh][2] = *reinterpret_cast<const uint32_t*>(&h2);
      p_a[kh][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }
    pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 1);
    pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 2);
    pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 1);
    pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 2);
    row_m_lo = new_m_lo; row_l_lo = row_l_lo * alpha_lo + pa_sum;
    row_m_hi = new_m_hi; row_l_hi = row_l_hi * alpha_hi + pb_sum;

    if constexpr (KV_INT8) {
      store_kv_i8(v_raw);
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();  // Barrier #2: V[t0] ready in sm.kv!

    // 4. For KV_INT8, overlap next K[t0+kBK] DRAM loads into registers behind all 32 P*V MMAs!
    const bool has_next = (t0 + kBK < cta_t_end);
    RawKv512 k_raw{};
    if constexpr (KV_INT8) {
      if (has_next) issue_kv_i8(t0 + kBK, k_cache_raw, k_scale_cache, k_raw);
    } else {
      (void)k_raw;
    }

    // 5. P[16, 32] * V[32, d_quad*128..+127] from sm.kv[d_quad] -> o_acc[16][4]!
    if constexpr (kFastF16Acc) {
#pragma unroll
      for (int d16 = 0; d16 < 8; ++d16) {
        const int vc = 2 * d16 + q_hi_c8;
        uint32_t vb[4];
        uint32_t t0_0 = 0u, t0_1 = 0u, t1_0 = 0u, t1_1 = 0u;
        vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv[d_quad] + fa86_a128_16B(lane & 15, vc));
        vx::gpu::mma_m16n8k16_f16_f16(t0_0, t0_1, p_a[0][0], p_a[0][1], p_a[0][2], p_a[0][3], vb[0], vb[1]);
        vx::gpu::mma_m16n8k16_f16_f16(t1_0, t1_1, p_a[0][0], p_a[0][1], p_a[0][2], p_a[0][3], vb[2], vb[3]);
        vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv[d_quad] + fa86_a128_16B(16 + (lane & 15), vc));
        vx::gpu::mma_m16n8k16_f16_f16(t0_0, t0_1, p_a[1][0], p_a[1][1], p_a[1][2], p_a[1][3], vb[0], vb[1]);
        vx::gpu::mma_m16n8k16_f16_f16(t1_0, t1_1, p_a[1][0], p_a[1][1], p_a[1][2], p_a[1][3], vb[2], vb[3]);
        const int d8_0 = 2 * d16, d8_1 = d8_0 + 1;
        const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&t0_0));
        const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&t0_1));
        const float2 b01 = __half22float2(*reinterpret_cast<const __half2*>(&t1_0));
        const float2 b23 = __half22float2(*reinterpret_cast<const __half2*>(&t1_1));
        o_acc[d8_0][0] += a01.x; o_acc[d8_0][1] += a01.y; o_acc[d8_0][2] += a23.x; o_acc[d8_0][3] += a23.y;
        o_acc[d8_1][0] += b01.x; o_acc[d8_1][1] += b01.y; o_acc[d8_1][2] += b23.x; o_acc[d8_1][3] += b23.y;
      }
    } else {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const int vr = kh * 16 + (lane & 15);
#pragma unroll
        for (int d16 = 0; d16 < 8; ++d16) {
          uint32_t vb[4];
          const int vc = 2 * d16 + q_hi_c8;
          vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv[d_quad] + fa86_a128_16B(vr, vc));
          const int d8_0 = 2 * d16, d8_1 = d8_0 + 1;
          vx::gpu::mma_m16n8k16_f32_f16(o_acc[d8_0][0], o_acc[d8_0][1], o_acc[d8_0][2], o_acc[d8_0][3],
                                        p_a[kh][0], p_a[kh][1], p_a[kh][2], p_a[kh][3], vb[0], vb[1]);
          vx::gpu::mma_m16n8k16_f32_f16(o_acc[d8_1][0], o_acc[d8_1][1], o_acc[d8_1][2], o_acc[d8_1][3],
                                        p_a[kh][0], p_a[kh][1], p_a[kh][2], p_a[kh][3], vb[2], vb[3]);
        }
      }
    }

    if (has_next) {
      __syncthreads();  // Barrier #3: all warps finished reading V[t0], safe to write K[t0+kBK] into sm.kv!
      if constexpr (KV_INT8) {
        store_kv_i8(k_raw);
      } else {
        issue_kv_f16_async(t0 + kBK, k_cache_raw);
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      }
      __syncthreads();  // Barrier #4: K[t0+kBK] ready in sm.kv!
    }
  }

  // Epilogue: each D-quad writes its disjoint 128-float slice via coalesced float2 stores!
  const float inv_l_lo = (row_l_lo > 0.0f) ? (1.0f / row_l_lo) : 0.0f;
  const float inv_l_hi = (row_l_hi > 0.0f) ? (1.0f / row_l_hi) : 0.0f;
  const int d_off = d_quad * 128;
  if (vq_lo) {
    const int q_m = fq_lo / gqa;
    const int q_h = hkv * gqa + (fq_lo - q_m * gqa);
    float* out_lo = attn_out + (static_cast<size_t>(q_m) * n_head + q_h) * kD + d_off;
#pragma unroll
    for (int d8 = 0; d8 < 16; ++d8) {
      *reinterpret_cast<float2*>(out_lo + d8 * 8 + 2 * t_id) =
          make_float2(o_acc[d8][0] * inv_l_lo, o_acc[d8][1] * inv_l_lo);
    }
  }
  if (vq_hi) {
    const int q_m = fq_hi / gqa;
    const int q_h = hkv * gqa + (fq_hi - q_m * gqa);
    float* out_hi = attn_out + (static_cast<size_t>(q_m) * n_head + q_h) * kD + d_off;
#pragma unroll
    for (int d8 = 0; d8 < 16; ++d8) {
      *reinterpret_cast<float2*>(out_hi + d8 * 8 + 2 * t_id) =
          make_float2(o_acc[d8][2] * inv_l_hi, o_acc[d8][3] * inv_l_hi);
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M; (void)prefix_len;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap; (void)attn_out;
  (void)k_scale_cache; (void)v_scale_cache; (void)block_table;
#endif
}

// ---- 3b. Ampere sm_80/sm_86 Tensor-Core GQA SpecDecode/Tree FlashAttention ----

struct alignas(16) FlashSpecSm86D128Smem {
  __half q[64 * 128];   // 16,384 B (16B XOR-swizzled via fa86_a128_16B)
  __half kv[32 * 128];  //  8,192 B (16B XOR-swizzled via fa86_a128_16B)
  int32_t s_pos[32];    //    128 B
  int32_t s_slot[32];   //    128 B
  uint32_t s_mask[32];  //    128 B
};

template <bool KV_INT8 = false, bool FAST_F16_ACC = false>
static __global__ void __launch_bounds__(128, 3) k_flash_spec_m16n8k16_d128_sm86(
    const float* AXD_PDL_RESTRICT q,
    const void* AXD_PDL_RESTRICT k_cache_raw,
    const void* AXD_PDL_RESTRICT v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const __half* AXD_PDL_RESTRICT k_scale_cache,
    const __half* AXD_PDL_RESTRICT v_scale_cache,
    const int32_t* __restrict__ prefix_len_ptr,
    int n_splits,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ block_table = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  static constexpr int kBQ = 64;
  static constexpr int kBK = 32;
  static constexpr int kD = 128;

  __shared__ FlashSpecSm86D128Smem sm;

  const int hkv = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int sp = static_cast<int>(blockIdx.z);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  const int base_flat_q = by * kBQ;
  if (base_flat_q >= total_q) {
    if constexpr (!FAST_F16_ACC) axd_pdl_launch_dependents();
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int eff_prefix_len = prefix_len_ptr ? prefix_len_ptr[0] : prefix_len;

  if (tid < M) {
    sm.s_pos[tid] = positions[tid];
    if (kv_slots) {
      sm.s_slot[tid] = kv_slots[tid];
    } else if (block_table) {
      const int p = positions[tid];
      const int bid = block_table[p >> 4];
      sm.s_slot[tid] = (bid >= 0) ? ((bid << 4) + (p & 15)) : -1;
    } else {
      sm.s_slot[tid] = is_sliding ? ((eff_prefix_len + tid) % kv_ring_cap) : (eff_prefix_len + tid);
    }
    sm.s_mask[tid] = tree_mask ? tree_mask[tid] : 0u;
  }
  __syncthreads();

  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int qm_first = base_flat_q / gqa;
  const int qm_last = last_flat_q / gqa;
  int min_pos_cta = sm.s_pos[qm_first];
  int max_pos_cta = min_pos_cta;
  for (int m = qm_first + 1; m <= qm_last; ++m) {
    const int pm = sm.s_pos[m];
    min_pos_cta = min(min_pos_cta, pm);
    max_pos_cta = max(max_pos_cta, pm);
  }
  const int cta_hist_begin = is_sliding ? max(0, min_pos_cta - sliding_window + 1) : 0;
  const int cta_hist_end = min(eff_prefix_len, max_pos_cta + 1);
  const int cta_full_min_t = is_sliding ? max(0, max_pos_cta - sliding_window + 1) : 0;
  const int n_hist_tiles = (cta_hist_end > cta_hist_begin) ? ((cta_hist_end - cta_hist_begin + kBK - 1) / kBK) : 0;
  const int tile_beg = (n_splits > 1) ? ((n_hist_tiles * sp) / n_splits) : 0;
  const int tile_end = (n_splits > 1) ? ((n_hist_tiles * (sp + 1)) / n_splits) : n_hist_tiles;

  // Fast exit for idle splits when history is short!
  if (n_splits > 1 && sp > 0 && tile_beg >= tile_end) {
    if (tid < kBQ) {
      const int fq = base_flat_q + tid;
      if (fq < total_q) {
        const int q_m = fq / gqa;
        const int q_h = hkv * gqa + (fq - q_m * gqa);
        const size_t ml_idx = static_cast<size_t>(q_m * n_head + q_h) * n_splits + sp;
        part_m[ml_idx] = -1e30f;
        part_l[ml_idx] = 0.0f;
      }
    }
    if constexpr (!FAST_F16_ACC) axd_pdl_launch_dependents();
    return;
  }

  // Wait for preceding `k_qkv_prep_d128_fast` to finish writing Q and KV cache!
  if constexpr (!FAST_F16_ACC) axd_pdl_wait();

  // Stage Q[64][128] into 16B XOR-swizzled sm.q (8 uint4/thread).
  static constexpr float kLog2e = 1.4426950408889634f;
  static constexpr float kLn2 = 0.6931471805599453f;
  static constexpr bool kFastF16Acc = FAST_F16_ACC;
  const bool no_softcap = (softcap <= 0.0f);
  const float q_pre = kFastF16Acc ? (no_softcap ? (attn_scale * kLog2e) : attn_scale) : 1.0f;
  for (int idx = tid; idx < kBQ * (kD / 8); idx += 128) {
    const int rq = idx >> 4;
    const int c8 = idx & 15;
    const int d8 = c8 << 3;
    const int flat_q = base_flat_q + rq;
    uint4 dst_u4 = make_uint4(0u, 0u, 0u, 0u);
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float* qsrc = q + (static_cast<size_t>(q_m) * n_head + q_h) * kD + d8;
      const float4 qv0 = __ldg(reinterpret_cast<const float4*>(qsrc));
      const float4 qv1 = __ldg(reinterpret_cast<const float4*>(qsrc + 4));
      const __half2 h0 = __floats2half2_rn(qv0.x * q_pre, qv0.y * q_pre);
      const __half2 h1 = __floats2half2_rn(qv0.z * q_pre, qv0.w * q_pre);
      const __half2 h2 = __floats2half2_rn(qv1.x * q_pre, qv1.y * q_pre);
      const __half2 h3 = __floats2half2_rn(qv1.z * q_pre, qv1.w * q_pre);
      dst_u4.x = *reinterpret_cast<const uint32_t*>(&h0);
      dst_u4.y = *reinterpret_cast<const uint32_t*>(&h1);
      dst_u4.z = *reinterpret_cast<const uint32_t*>(&h2);
      dst_u4.w = *reinterpret_cast<const uint32_t*>(&h3);
    }
    *reinterpret_cast<uint4*>(sm.q + fa86_a128_16B(rq, c8)) = dst_u4;
  }

  const int warp_flat_base = base_flat_q + warp * 16;
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);
  const int fq_lo = warp_flat_base + g_id;
  const int fq_hi = fq_lo + 8;
  const bool vq_lo = (fq_lo < total_q);
  const bool vq_hi = (fq_hi < total_q);
  const int qm_lo = vq_lo ? (fq_lo / gqa) : 0;
  const int qm_hi = vq_hi ? (fq_hi / gqa) : 0;
  const int pos_lo = vq_lo ? sm.s_pos[qm_lo] : -1;
  const int pos_hi = vq_hi ? sm.s_pos[qm_hi] : -1;
  const int min_p_lo = is_sliding ? max(0, pos_lo - sliding_window + 1) : 0;
  const int min_p_hi = is_sliding ? max(0, pos_hi - sliding_window + 1) : 0;
  const uint32_t mask_lo = (tree_mask && vq_lo) ? sm.s_mask[qm_lo] : 0u;
  const uint32_t mask_hi = (tree_mask && vq_hi) ? sm.s_mask[qm_hi] : 0u;

  float o_acc[16][4];
#pragma unroll
  for (int d8 = 0; d8 < 16; ++d8) {
    o_acc[d8][0] = 0.0f; o_acc[d8][1] = 0.0f; o_acc[d8][2] = 0.0f; o_acc[d8][3] = 0.0f;
  }
  float row_m_lo = -1e30f, row_l_lo = 0.0f;
  float row_m_hi = -1e30f, row_l_hi = 0.0f;

  const float sc_log2 = attn_scale * kLog2e;
  (void)sc_log2;
  const int kv_c8 = tid & 15;
  const int kv_d8 = kv_c8 << 3;
  const int qr_lane = warp * 16 + (lane & 15);
  const int q_hi_c8 = lane >> 4;
  const int kb_lane_r = ((lane >> 4) << 3) + (lane & 7);
  const int kb_hi_c8 = (lane >> 3) & 1;

  const bool warp_active = (warp_flat_base < total_q);

  auto run_kv_tile = [&](auto&& slot_fn, auto&& vis_lo_fn, auto&& vis_hi_fn, bool fast_all_in_win) {
    // 1. Load K[32][128] into sm.kv (4 uint4/thread for 128 threads).
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int k = (tid >> 4) + u * 8;
      const int slot = slot_fn(k);
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + kv_d8;
        if constexpr (KV_INT8) {
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[head_idx]));
          const uint2 rk = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(k_cache_raw) + elem_off));
          kv4 = int8x8_to_half8_scaled(rk, ks2);
        } else {
          kv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.kv + fa86_a128_16B(k, kv_c8)) = kv4;
    }
    __syncthreads();

    // 2. Q[16, 128] * K[32, 128]^T -> s_acc[4][4] via ldmatrix.x4 + full-rate mma.m16n8k16 (skip inactive warps for M=1!).
    float s_acc[4][4];
    if (warp_active) {
      if constexpr (kFastF16Acc) {
        uint32_t sh[4][2] = {};
#pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
          uint32_t qa[4];
          const int c8_e = 2 * k16;
          vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa86_a128_16B(qr_lane, c8_e + q_hi_c8));
#pragma unroll
          for (int kp = 0; kp < 2; ++kp) {
            uint32_t kb[4];
            const int kr = kp * 16 + kb_lane_r;
            vx::gpu::ldmatrix_m8n8_x4_b16(kb, sm.kv + fa86_a128_16B(kr, c8_e + kb_hi_c8));
            const int n0 = kp * 2, n1 = n0 + 1;
            vx::gpu::mma_m16n8k16_f16_f16(sh[n0][0], sh[n0][1], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
            vx::gpu::mma_m16n8k16_f16_f16(sh[n1][0], sh[n1][1], qa[0], qa[1], qa[2], qa[3], kb[2], kb[3]);
          }
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sh[n][0]));
          const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&sh[n][1]));
          s_acc[n][0] = f01.x; s_acc[n][1] = f01.y; s_acc[n][2] = f23.x; s_acc[n][3] = f23.y;
        }
      } else {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          s_acc[n][0] = 0.0f; s_acc[n][1] = 0.0f; s_acc[n][2] = 0.0f; s_acc[n][3] = 0.0f;
        }
#pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
          uint32_t qa[4];
          const int c8_e = 2 * k16;
          vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa86_a128_16B(qr_lane, c8_e + q_hi_c8));
#pragma unroll
          for (int kp = 0; kp < 2; ++kp) {
            uint32_t kb[4];
            const int kr = kp * 16 + kb_lane_r;
            vx::gpu::ldmatrix_m8n8_x4_b16(kb, sm.kv + fa86_a128_16B(kr, c8_e + kb_hi_c8));
            const int n0 = kp * 2, n1 = n0 + 1;
            vx::gpu::mma_m16n8k16_f32_f16(s_acc[n0][0], s_acc[n0][1], s_acc[n0][2], s_acc[n0][3],
                                          qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
            vx::gpu::mma_m16n8k16_f32_f16(s_acc[n1][0], s_acc[n1][1], s_acc[n1][2], s_acc[n1][3],
                                          qa[0], qa[1], qa[2], qa[3], kb[2], kb[3]);
          }
        }
      }
    }
    __syncthreads();

    // 3. Load V[32][128] into sm.kv right before register softmax to overlap global V loads with softmax ALU.
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int k = (tid >> 4) + u * 8;
      const int slot = slot_fn(k);
      uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + kv_d8;
        if constexpr (KV_INT8) {
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[head_idx]));
          const uint2 rv = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(v_cache_raw) + elem_off));
          vv4 = int8x8_to_half8_scaled(rv, vs2);
        } else {
          vv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.kv + fa86_a128_16B(k, kv_c8)) = vv4;
    }

    // 4. In-register Online Softmax using native `exp2f` (1 MUFU.EX2/score!) + P[16, 32] fragment packing.
    uint32_t p_a[2][4] = {};
    if (warp_active) {
      float lma = -1e30f, lmb = -1e30f;
      if (fast_all_in_win) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          if constexpr (!kFastF16Acc) {
            s_acc[n][0] *= sc_log2; s_acc[n][1] *= sc_log2;
            s_acc[n][2] *= sc_log2; s_acc[n][3] *= sc_log2;
          }
          lma = fmaxf(lma, fmaxf(s_acc[n][0], s_acc[n][1]));
          lmb = fmaxf(lmb, fmaxf(s_acc[n][2], s_acc[n][3]));
        }
      } else {
        auto eval_s = [&](float raw_s) -> float {
          if constexpr (kFastF16Acc) {
            return no_softcap ? raw_s : (softcap * tanhf(raw_s / softcap) * kLog2e);
          } else {
            if (no_softcap) return raw_s * sc_log2;
            return softcap * tanhf((raw_s * attn_scale) / softcap) * kLog2e;
          }
        };
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const int c0 = n * 8 + 2 * t_id;
          const int c1 = c0 + 1;
          if (vis_lo_fn(c0)) {
            const float v = eval_s(s_acc[n][0]); s_acc[n][0] = v; lma = fmaxf(lma, v);
          } else { s_acc[n][0] = -1e30f; }
          if (vis_lo_fn(c1)) {
            const float v = eval_s(s_acc[n][1]); s_acc[n][1] = v; lma = fmaxf(lma, v);
          } else { s_acc[n][1] = -1e30f; }
          if (vis_hi_fn(c0)) {
            const float v = eval_s(s_acc[n][2]); s_acc[n][2] = v; lmb = fmaxf(lmb, v);
          } else { s_acc[n][2] = -1e30f; }
          if (vis_hi_fn(c1)) {
            const float v = eval_s(s_acc[n][3]); s_acc[n][3] = v; lmb = fmaxf(lmb, v);
          } else { s_acc[n][3] = -1e30f; }
        }
      }
      lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 1));
      lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 2));
      lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 1));
      lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 2));

      const float new_m_lo = fmaxf(row_m_lo, lma);
      const float new_m_hi = fmaxf(row_m_hi, lmb);
      const float alpha_lo = (new_m_lo > row_m_lo && row_l_lo > 0.0f) ? exp2f(row_m_lo - new_m_lo) : 1.0f;
      const float alpha_hi = (new_m_hi > row_m_hi && row_l_hi > 0.0f) ? exp2f(row_m_hi - new_m_hi) : 1.0f;
      if (alpha_lo != 1.0f || alpha_hi != 1.0f) {
#pragma unroll
        for (int d8 = 0; d8 < 16; ++d8) {
          o_acc[d8][0] *= alpha_lo; o_acc[d8][1] *= alpha_lo;
          o_acc[d8][2] *= alpha_hi; o_acc[d8][3] *= alpha_hi;
        }
      }

      float pa_sum = 0.0f, pb_sum = 0.0f;
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const int n0 = 2 * kh, n1 = n0 + 1;
        float p00, p01, p02, p03, p10, p11, p12, p13;
        if (fast_all_in_win) {
          p00 = exp2f(s_acc[n0][0] - new_m_lo); p01 = exp2f(s_acc[n0][1] - new_m_lo);
          p02 = exp2f(s_acc[n0][2] - new_m_hi); p03 = exp2f(s_acc[n0][3] - new_m_hi);
          p10 = exp2f(s_acc[n1][0] - new_m_lo); p11 = exp2f(s_acc[n1][1] - new_m_lo);
          p12 = exp2f(s_acc[n1][2] - new_m_hi); p13 = exp2f(s_acc[n1][3] - new_m_hi);
        } else {
          p00 = (s_acc[n0][0] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n0][0] - new_m_lo) : 0.0f;
          p01 = (s_acc[n0][1] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n0][1] - new_m_lo) : 0.0f;
          p02 = (s_acc[n0][2] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n0][2] - new_m_hi) : 0.0f;
          p03 = (s_acc[n0][3] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n0][3] - new_m_hi) : 0.0f;
          p10 = (s_acc[n1][0] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n1][0] - new_m_lo) : 0.0f;
          p11 = (s_acc[n1][1] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n1][1] - new_m_lo) : 0.0f;
          p12 = (s_acc[n1][2] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n1][2] - new_m_hi) : 0.0f;
          p13 = (s_acc[n1][3] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n1][3] - new_m_hi) : 0.0f;
        }
        pa_sum += (p00 + p01) + (p10 + p11);
        pb_sum += (p02 + p03) + (p12 + p13);
        const __half2 h0 = __floats2half2_rn(p00, p01);
        const __half2 h1 = __floats2half2_rn(p02, p03);
        const __half2 h2 = __floats2half2_rn(p10, p11);
        const __half2 h3 = __floats2half2_rn(p12, p13);
        p_a[kh][0] = *reinterpret_cast<const uint32_t*>(&h0);
        p_a[kh][1] = *reinterpret_cast<const uint32_t*>(&h1);
        p_a[kh][2] = *reinterpret_cast<const uint32_t*>(&h2);
        p_a[kh][3] = *reinterpret_cast<const uint32_t*>(&h3);
      }
      pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 1);
      pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 2);
      pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 1);
      pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 2);
      row_m_lo = new_m_lo; row_l_lo = row_l_lo * alpha_lo + pa_sum;
      row_m_hi = new_m_hi; row_l_hi = row_l_hi * alpha_hi + pb_sum;
    }

    __syncthreads();

    // 5. P[16, 32] * V[32, 128] -> o_acc[16][4] via ldmatrix.x4.trans + full-rate mma.m16n8k16!
    if (warp_active) {
      if constexpr (kFastF16Acc) {
#pragma unroll
        for (int d16 = 0; d16 < 8; ++d16) {
          const int vc = 2 * d16 + q_hi_c8;
          uint32_t vb[4];
          uint32_t t0_0 = 0u, t0_1 = 0u, t1_0 = 0u, t1_1 = 0u;
          vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa86_a128_16B(lane & 15, vc));
          vx::gpu::mma_m16n8k16_f16_f16(t0_0, t0_1, p_a[0][0], p_a[0][1], p_a[0][2], p_a[0][3], vb[0], vb[1]);
          vx::gpu::mma_m16n8k16_f16_f16(t1_0, t1_1, p_a[0][0], p_a[0][1], p_a[0][2], p_a[0][3], vb[2], vb[3]);
          vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa86_a128_16B(16 + (lane & 15), vc));
          vx::gpu::mma_m16n8k16_f16_f16(t0_0, t0_1, p_a[1][0], p_a[1][1], p_a[1][2], p_a[1][3], vb[0], vb[1]);
          vx::gpu::mma_m16n8k16_f16_f16(t1_0, t1_1, p_a[1][0], p_a[1][1], p_a[1][2], p_a[1][3], vb[2], vb[3]);
          const int d8_0 = 2 * d16, d8_1 = d8_0 + 1;
          const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&t0_0));
          const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&t0_1));
          const float2 b01 = __half22float2(*reinterpret_cast<const __half2*>(&t1_0));
          const float2 b23 = __half22float2(*reinterpret_cast<const __half2*>(&t1_1));
          o_acc[d8_0][0] += a01.x; o_acc[d8_0][1] += a01.y; o_acc[d8_0][2] += a23.x; o_acc[d8_0][3] += a23.y;
          o_acc[d8_1][0] += b01.x; o_acc[d8_1][1] += b01.y; o_acc[d8_1][2] += b23.x; o_acc[d8_1][3] += b23.y;
        }
      } else {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
          const int vr = kh * 16 + (lane & 15);
#pragma unroll
          for (int d16 = 0; d16 < 8; ++d16) {
            uint32_t vb[4];
            const int vc = 2 * d16 + q_hi_c8;
            vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa86_a128_16B(vr, vc));
            const int d8_0 = 2 * d16, d8_1 = d8_0 + 1;
            vx::gpu::mma_m16n8k16_f32_f16(o_acc[d8_0][0], o_acc[d8_0][1], o_acc[d8_0][2], o_acc[d8_0][3],
                                          p_a[kh][0], p_a[kh][1], p_a[kh][2], p_a[kh][3], vb[0], vb[1]);
            vx::gpu::mma_m16n8k16_f32_f16(o_acc[d8_1][0], o_acc[d8_1][1], o_acc[d8_1][2], o_acc[d8_1][3],
                                          p_a[kh][0], p_a[kh][1], p_a[kh][2], p_a[kh][3], vb[2], vb[3]);
          }
        }
      }
    }
    __syncthreads();
  };

  // History KV tiles for this split [tile_beg .. tile_end)
  for (int ti = tile_beg; ti < tile_end; ++ti) {
    const int t0 = cta_hist_begin + ti * kBK;
    const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) && (t0 + kBK <= min_pos_cta) &&
                            (t0 + kBK <= cta_hist_end) && all_valid_warp;
    run_kv_tile(
        [&](int k) -> int {
          const int t = t0 + k;
          if (t >= cta_hist_end) return -1;
          if (block_table) {
            const int bid = block_table[t >> 4];
            return (bid >= 0) ? ((bid << 4) + (t & 15)) : -1;
          }
          return is_sliding ? (t % kv_ring_cap) : t;
        },
        [&](int c) -> bool {
          const int t = t0 + c;
          return vq_lo && (t < cta_hist_end) && (t >= min_p_lo) && (t <= pos_lo);
        },
        [&](int c) -> bool {
          const int t = t0 + c;
          return vq_hi && (t < cta_hist_end) && (t >= min_p_hi) && (t <= pos_hi);
        },
        all_in_win);
  }

  // Split 0 also attends the current speculative / tree tokens j = 0 .. M-1 (M <= 32 -> 1 single tile!).
  if (sp == 0) {
    run_kv_tile(
        [&](int j) -> int { return (j < M) ? sm.s_slot[j] : -1; },
        [&](int j) -> bool {
          if (!vq_lo || j >= M) return false;
          const bool vis = tree_mask ? (((mask_lo >> j) & 1u) != 0u) : (j <= qm_lo);
          return vis && (sm.s_pos[j] >= min_p_lo);
        },
        [&](int j) -> bool {
          if (!vq_hi || j >= M) return false;
          const bool vis = tree_mask ? (((mask_hi >> j) & 1u) != 0u) : (j <= qm_hi);
          return vis && (sm.s_pos[j] >= min_p_hi);
        },
        false);
  }

  if constexpr (!FAST_F16_ACC) axd_pdl_launch_dependents();

  if (n_splits == 1) {
    const float inv_l_lo = (row_l_lo > 0.0f) ? (1.0f / row_l_lo) : 0.0f;
    const float inv_l_hi = (row_l_hi > 0.0f) ? (1.0f / row_l_hi) : 0.0f;
    if (vq_lo) {
      const int q_h = hkv * gqa + (fq_lo - qm_lo * gqa);
      float* out_lo = attn_out + (static_cast<size_t>(qm_lo) * n_head + q_h) * kD;
#pragma unroll
      for (int d8 = 0; d8 < 16; ++d8) {
        *reinterpret_cast<float2*>(out_lo + d8 * 8 + 2 * t_id) =
            make_float2(o_acc[d8][0] * inv_l_lo, o_acc[d8][1] * inv_l_lo);
      }
    }
    if (vq_hi) {
      const int q_h = hkv * gqa + (fq_hi - qm_hi * gqa);
      float* out_hi = attn_out + (static_cast<size_t>(qm_hi) * n_head + q_h) * kD;
#pragma unroll
      for (int d8 = 0; d8 < 16; ++d8) {
        *reinterpret_cast<float2*>(out_hi + d8 * 8 + 2 * t_id) =
            make_float2(o_acc[d8][2] * inv_l_hi, o_acc[d8][3] * inv_l_hi);
      }
    }
  } else {
    if (vq_lo) {
      const int q_h = hkv * gqa + (fq_lo - qm_lo * gqa);
      const size_t ml_idx = static_cast<size_t>(qm_lo * n_head + q_h) * n_splits + sp;
      float* out_lo = part_o + ml_idx * kD;
#pragma unroll
      for (int d8 = 0; d8 < 16; ++d8) {
        *reinterpret_cast<float2*>(out_lo + d8 * 8 + 2 * t_id) = make_float2(o_acc[d8][0], o_acc[d8][1]);
      }
      if (t_id == 0) { part_m[ml_idx] = (row_m_lo > -1e29f) ? (row_m_lo * kLn2) : -1e30f; part_l[ml_idx] = row_l_lo; }
    }
    if (vq_hi) {
      const int q_h = hkv * gqa + (fq_hi - qm_hi * gqa);
      const size_t ml_idx = static_cast<size_t>(qm_hi * n_head + q_h) * n_splits + sp;
      float* out_hi = part_o + ml_idx * kD;
#pragma unroll
      for (int d8 = 0; d8 < 16; ++d8) {
        *reinterpret_cast<float2*>(out_hi + d8 * 8 + 2 * t_id) = make_float2(o_acc[d8][2], o_acc[d8][3]);
      }
      if (t_id == 0) { part_m[ml_idx] = (row_m_hi > -1e29f) ? (row_m_hi * kLn2) : -1e30f; part_l[ml_idx] = row_l_hi; }
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M; (void)prefix_len;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap; (void)positions;
  (void)kv_slots; (void)tree_mask; (void)attn_out; (void)k_scale_cache;
  (void)v_scale_cache; (void)prefix_len_ptr; (void)n_splits;
  (void)part_o; (void)part_m; (void)part_l; (void)block_table;
#endif
}

// ---- 3b. Volta sm_70 / Ampere sm_86 Tensor-Core GQA FlashAttention-2 Prefill (`16x16x16` FP16->FP32 WMMA, 64x KV Reuse!) ----
struct alignas(16) FlashPrefillWmmaSmem {
  static constexpr int kBQ = 64;
  static constexpr int kBK = 16;
  static constexpr int kMaxD = 256;
  static constexpr int kPadD = kMaxD + 8;  // 264 `__half` (16B aligned, bank-conflict-free)

  __half q[kBQ][kPadD];
  __half kv[kBK][kPadD];
  float scores[4][16][16];
  __half p[4][16][16];
  float row_m[4][16];
  float row_l[4][16];
  float row_alpha[4][16];
};

template <bool KV_INT8 = false, int FIXED_CHUNKS = 0>
static __global__ void __launch_bounds__(128, (FIXED_CHUNKS == 16) ? 1 : 2) k_flash_prefill_wmma_gqa(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ block_table = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  namespace wmma = nvcuda::wmma;
  extern __shared__ __align__(16) uint8_t raw_fp_smem[];
  auto& sm = *reinterpret_cast<FlashPrefillWmmaSmem*>(raw_fp_smem);

  const int hkv = static_cast<int>(blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  const int base_flat_q = static_cast<int>(blockIdx.y) * FlashPrefillWmmaSmem::kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_chunks = (FIXED_CHUNKS > 0) ? FIXED_CHUNKS : (head_dim >> 4);  // <= 16

  // Cooperatively stage 64 `(query_token, gqa_head)` query vectors into `sm.q` in FP16 via 128-bit `float4` loads.
  const int q_vecs4 = head_dim >> 2;
  const int total_q_vecs4 = FlashPrefillWmmaSmem::kBQ * q_vecs4;
  for (int v_idx = tid; v_idx < total_q_vecs4; v_idx += 128) {
    const int rq = v_idx / q_vecs4;
    const int d4 = (v_idx - rq * q_vecs4) << 2;
    const int flat_q = base_flat_q + rq;
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float4 qf = __ldg(reinterpret_cast<const float4*>(
          q + (static_cast<size_t>(q_m) * n_head + q_h) * head_dim + d4));
      __half2* qdst = reinterpret_cast<__half2*>(&sm.q[rq][d4]);
      qdst[0] = __floats2half2_rn(qf.x, qf.y);
      qdst[1] = __floats2half2_rn(qf.z, qf.w);
    } else {
      *reinterpret_cast<uint2*>(&sm.q[rq][d4]) = make_uint2(0u, 0u);
    }
  }
  if (lane < 16) {
    sm.row_m[warp][lane] = -1e30f;
    sm.row_l[warp][lane] = 0.0f;
    sm.row_alpha[warp][lane] = 1.0f;
  }
  __syncthreads();

  const int first_qm = base_flat_q / gqa;
  const int last_qm = min(total_q - 1, base_flat_q + FlashPrefillWmmaSmem::kBQ - 1) / gqa;
  const int cta_pos_min = prefix_len + first_qm;
  const int cta_pos_max = prefix_len + last_qm;
  const int cta_t_begin = is_sliding ? max(0, cta_pos_min - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, cta_pos_max + 1);

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[(FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16];
#pragma unroll
  for (int c = 0; c < ((FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16); ++c) {
    if (FIXED_CHUNKS > 0 || c < n_chunks) wmma::fill_fragment(o_frag[c], 0.0f);
  }

  const int kv_vecs8 = head_dim >> 3;  // `head_dim % 16 == 0` -> multiple of 8 elements (`uint2` INT8 / `uint4` FP16)
  const int total_kv_vecs8 = FlashPrefillWmmaSmem::kBK * kv_vecs8;
  for (int t0 = cta_t_begin; t0 < cta_t_end; t0 += FlashPrefillWmmaSmem::kBK) {
    __syncthreads();
    for (int v_idx = tid; v_idx < total_kv_vecs8; v_idx += 128) {
      const int k = v_idx / kv_vecs8;
      const int d8 = (v_idx - k * kv_vecs8) << 3;
      const int t = t0 + k;
      uint4* kv_dst = reinterpret_cast<uint4*>(&sm.kv[k][d8]);
      if (t < cta_t_end) {
        const int bid = block_table ? block_table[t >> 4] : 0;
        if (block_table && bid < 0) {
          *kv_dst = make_uint4(0u, 0u, 0u, 0u);
          continue;
        }
        const int slot = block_table ? ((bid << 4) + (t & 15)) : (is_sliding ? (t % kv_ring_cap) : t);
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * head_dim + d8;
        if constexpr (KV_INT8) {
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[head_idx]));
          const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(k_cache_raw) + elem_off));
          *kv_dst = int8x8_to_half8_scaled(raw8, ks2);
        } else {
          *kv_dst = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache_raw) + elem_off));
        }
      } else {
        *kv_dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
    wmma::fill_fragment(s_frag, 0.0f);
#pragma unroll
    for (int c = 0; c < ((FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16); ++c) {
      if (FIXED_CHUNKS > 0 || c < n_chunks) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
        wmma::load_matrix_sync(qa, &sm.q[warp * 16][c * 16], FlashPrefillWmmaSmem::kPadD);
        wmma::load_matrix_sync(kb, &sm.kv[0][c * 16], FlashPrefillWmmaSmem::kPadD);
        wmma::mma_sync(s_frag, qa, kb, s_frag);
      }
    }
    wmma::store_matrix_sync(&sm.scores[warp][0][0], s_frag, 16, wmma::mem_row_major);
    __syncwarp();

    bool need_row_rescale = false;
    if (lane < 16) {
      const int rq = warp * 16 + lane;
      const int flat_q = base_flat_q + rq;
      const bool valid_q = (flat_q < total_q);
      const int pos_q = valid_q ? (prefix_len + (flat_q / gqa)) : -1;
      const int min_p = is_sliding ? max(0, pos_q - sliding_window + 1) : 0;

      const float old_m = sm.row_m[warp][lane];
      const float old_l = sm.row_l[warp][lane];
      float new_m = old_m;
      float sc[16];
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const int t = t0 + k;
        if (valid_q && t < cta_t_end && t >= min_p && t <= pos_q) {
          float v = sm.scores[warp][lane][k] * attn_scale;
          if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
          sc[k] = v;
          new_m = fmaxf(new_m, v);
        } else {
          sc[k] = -1e30f;
        }
      }

      float alpha = 1.0f;
      if (new_m > old_m) {
        if (old_l > 0.0f) {
          alpha = expf(old_m - new_m);
          need_row_rescale = true;
        }
        sm.row_m[warp][lane] = new_m;
      }

      float p_sum = 0.0f;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const float pv = (sc[k] > -1e29f && new_m > -1e29f) ? expf(sc[k] - new_m) : 0.0f;
        p_sum += pv;
        sm.p[warp][lane][k] = __float2half_rn(pv);
      }
      sm.row_l[warp][lane] = old_l * alpha + p_sum;
      sm.row_alpha[warp][lane] = alpha;
    }
    const bool any_rescale = (__ballot_sync(0xFFFFFFFFu, need_row_rescale) != 0u);
    __syncwarp();

    if (any_rescale) {
#pragma unroll
      for (int c = 0; c < ((FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16); ++c) {
        if (FIXED_CHUNKS > 0 || c < n_chunks) {
          wmma::store_matrix_sync(&sm.scores[warp][0][0], o_frag[c], 16, wmma::mem_row_major);
          __syncwarp();
          for (int idx = lane; idx < 256; idx += 32) {
            const int r = idx >> 4;
            const int col = idx & 15;
            sm.scores[warp][r][col] *= sm.row_alpha[warp][r];
          }
          __syncwarp();
          wmma::load_matrix_sync(o_frag[c], &sm.scores[warp][0][0], 16, wmma::mem_row_major);
          __syncwarp();
        }
      }
    }

    __syncthreads();
    for (int v_idx = tid; v_idx < total_kv_vecs8; v_idx += 128) {
      const int k = v_idx / kv_vecs8;
      const int d8 = (v_idx - k * kv_vecs8) << 3;
      const int t = t0 + k;
      uint4* kv_dst = reinterpret_cast<uint4*>(&sm.kv[k][d8]);
      if (t < cta_t_end) {
        const int bid = block_table ? block_table[t >> 4] : 0;
        if (block_table && bid < 0) {
          *kv_dst = make_uint4(0u, 0u, 0u, 0u);
          continue;
        }
        const int slot = block_table ? ((bid << 4) + (t & 15)) : (is_sliding ? (t % kv_ring_cap) : t);
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * head_dim + d8;
        if constexpr (KV_INT8) {
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[head_idx]));
          const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(v_cache_raw) + elem_off));
          *kv_dst = int8x8_to_half8_scaled(raw8, vs2);
        } else {
          *kv_dst = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache_raw) + elem_off));
        }
      } else {
        *kv_dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
    wmma::load_matrix_sync(pa, &sm.p[warp][0][0], 16);
#pragma unroll
    for (int c = 0; c < ((FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16); ++c) {
      if (FIXED_CHUNKS > 0 || c < n_chunks) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
        wmma::load_matrix_sync(vb, &sm.kv[0][c * 16], FlashPrefillWmmaSmem::kPadD);
        wmma::mma_sync(o_frag[c], pa, vb, o_frag[c]);
      }
    }
  }

#pragma unroll
  for (int c = 0; c < ((FIXED_CHUNKS > 0) ? FIXED_CHUNKS : 16); ++c) {
    if (FIXED_CHUNKS > 0 || c < n_chunks) {
      wmma::store_matrix_sync(&sm.scores[warp][0][0], o_frag[c], 16, wmma::mem_row_major);
      __syncwarp();
      for (int idx = lane; idx < 256; idx += 32) {
        const int r = idx >> 4;
        const int col = idx & 15;
        const int rq = warp * 16 + r;
        const int flat_q = base_flat_q + rq;
        if (flat_q < total_q) {
          const int q_m = flat_q / gqa;
          const int q_h = hkv * gqa + (flat_q - q_m * gqa);
          const float l_val = sm.row_l[warp][r];
          const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
          attn_out[(static_cast<size_t>(q_m) * n_head + q_h) * head_dim + c * 16 + col] =
              sm.scores[warp][r][col] * inv_l;
        }
      }
      __syncwarp();
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M; (void)prefix_len;
  (void)n_head; (void)n_head_kv; (void)head_dim; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap; (void)attn_out;
  (void)k_scale_cache; (void)v_scale_cache; (void)block_table;
#endif
}

struct FlashSpecDeferCombine {
  const float* part_o = nullptr;
  const float* part_m = nullptr;
  const float* part_l = nullptr;
  int n_splits = 0;
};

template <bool KV_INT8 = false>
inline void launch_flash_attention(
    cudaStream_t stream,
    const float* d_q,
    const void* d_k_cache,
    const void* d_v_cache,
    int M, int prefix_len,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* d_positions,
    const int32_t* d_kv_slots,
    const uint32_t* d_tree_mask,
    float* d_attn_out,
    const __half* d_k_scale = nullptr,
    const __half* d_v_scale = nullptr,
    const int32_t* d_prefix_len_ptr = nullptr,
    FlashSpecDeferCombine* defer_combine = nullptr,
    const int32_t* d_block_table = nullptr,
    const int32_t* d_vision_block_id = nullptr) {
  const AxdGpuDevInfo ginfo = axd_current_gpu_info(nullptr, stream);
  const int cached_cc = ginfo.cc_major;
  const int cached_cc_min = ginfo.cc_minor;
  const int cached_cc_full = cached_cc * 10 + cached_cc_min;
  const int cached_sms = ginfo.sms;
  const int cached_max_smem = ginfo.max_smem;
  const size_t cached_l2_bytes = ginfo.l2_bytes;
  const bool fast_f16 = ginfo.acc_f32_halved;
  const bool prefill_eligible =
      ((M >= 16) || (M >= 1 && d_vision_block_id != nullptr)) &&
      d_tree_mask == nullptr && d_kv_slots == nullptr && d_prefix_len_ptr == nullptr &&
      (head_dim % 16 == 0) && n_head_kv > 0 && (n_head % n_head_kv == 0) && cached_cc >= 7;
  const int eff_kv_span = is_sliding ? std::min(prefix_len + M, sliding_window + M) : (prefix_len + M);
  const size_t layer_kv_bytes = static_cast<size_t>(eff_kv_span) * static_cast<size_t>(n_head_kv) *
                                static_cast<size_t>(head_dim) * 2ull * (KV_INT8 ? 1ull : 2ull);
  const bool use_head_grouped = (!is_sliding) && (n_head_kv > 1) && (layer_kv_bytes > cached_l2_bytes);

  // 0) Ada sm_89 9.74x Gemma-4 Global D=512 Tensor-Core FlashPrefill (80.5 KiB SMEM, 0 spills):
  if (prefill_eligible && cached_cc == 8 && cached_cc_min == 9 && head_dim == 512 && d_vision_block_id == nullptr) {
    constexpr size_t d512_smem = sizeof(FlashPrefillSm80D512Smem);
    auto run_ada_d512 = [&]<bool FAST_F16>() -> bool {
      static AxdSmemAttrCache ada_d512_attr{};
      if (cached_max_smem >= static_cast<int>(d512_smem) &&
          axd_configure_smem_attr(k_flash_prefill_m16n8k16_d512_sm80<KV_INT8, FAST_F16>,
                                  static_cast<int>(d512_smem), ada_d512_attr, stream)) {
        const int gqa = n_head / n_head_kv;
        const int total_q = M * gqa;
        const dim3 d512_grid(static_cast<unsigned>(n_head_kv),
                             static_cast<unsigned>((total_q + 31) / 32));
        k_flash_prefill_m16n8k16_d512_sm80<KV_INT8, FAST_F16><<<d512_grid, 256, d512_smem, stream>>>(
            d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
            attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_attn_out, d_k_scale, d_v_scale, d_block_table);
        return true;
      }
      return false;
    };
    if (fast_f16 ? run_ada_d512.template operator()<true>() : run_ada_d512.template operator()<false>()) return;
  }
  // 1) Ampere/Ada/Blackwell 2x Full-Rate `m16n8k16` FlashPrefill for Gemma 4 Global `D=512` (96 KiB XOR SMEM, Split-D)
  if (prefill_eligible && cached_cc >= 8 && head_dim == 512 && d_vision_block_id == nullptr &&
      cached_max_smem >= static_cast<int>(sizeof(FlashPrefillSm86D512Smem))) {
    const int gqa = n_head / n_head_kv;
    const unsigned n_qt = static_cast<unsigned>((M * gqa + 63) / 64);
    auto run_d512_sm86 = [&]<bool FAST_F16>() -> bool {
      static AxdSmemAttrCache pf_d512_ng{}, pf_d512_hg{};
      if (use_head_grouped &&
          axd_configure_smem_attr(k_flash_prefill_m16n8k16_d512_sm86<KV_INT8, true, false, false, FAST_F16>,
                                  static_cast<int>(sizeof(FlashPrefillSm86D512Smem)), pf_d512_hg, stream)) {
        const dim3 sm86_grid(n_qt, static_cast<unsigned>(n_head_kv));
        k_flash_prefill_m16n8k16_d512_sm86<KV_INT8, true, false, false, FAST_F16><<<sm86_grid, 256, sizeof(FlashPrefillSm86D512Smem), stream>>>(
            d_q, d_k_cache, d_v_cache, M, prefix_len, nullptr, n_head, n_head_kv,
            attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_attn_out, d_k_scale, d_v_scale, d_block_table, 0);
        return true;
      }
      if (axd_configure_smem_attr(k_flash_prefill_m16n8k16_d512_sm86<KV_INT8, false, false, false, FAST_F16>,
                                  static_cast<int>(sizeof(FlashPrefillSm86D512Smem)), pf_d512_ng, stream)) {
        const dim3 sm86_grid(static_cast<unsigned>(n_head_kv), n_qt);
        k_flash_prefill_m16n8k16_d512_sm86<KV_INT8, false, false, false, FAST_F16><<<sm86_grid, 256, sizeof(FlashPrefillSm86D512Smem), stream>>>(
            d_q, d_k_cache, d_v_cache, M, prefix_len, nullptr, n_head, n_head_kv,
            attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_attn_out, d_k_scale, d_v_scale, d_block_table, 0);
        return true;
      }
      return false;
    };
    if (fast_f16 ? run_d512_sm86.template operator()<true>() : run_d512_sm86.template operator()<false>()) return;
  }
  // 1b) Turing sm_75 (<= 64 KiB SMEM) `m16n8k16` FlashPrefill for Gemma 4 Global `D=512` (48 KiB XOR SMEM, Split-D)
  if (prefill_eligible && cached_cc_full >= 75 && head_dim == 512 && d_vision_block_id == nullptr &&
      cached_max_smem >= static_cast<int>(sizeof(FlashPrefillSm75D512Smem))) {
    const int gqa = n_head / n_head_kv;
    const unsigned n_qt = static_cast<unsigned>((M * gqa + 31) / 32);
    auto run_d512_sm75 = [&]<bool FAST_F16>() -> bool {
      static AxdSmemAttrCache pf_d512_sm75_ng{}, pf_d512_sm75_hg{};
      if (use_head_grouped &&
          axd_configure_smem_attr(k_flash_prefill_m16n8k16_d512_sm75<KV_INT8, true, false, false, FAST_F16>,
                                  static_cast<int>(sizeof(FlashPrefillSm75D512Smem)), pf_d512_sm75_hg, stream)) {
        const dim3 sm75_grid(n_qt, static_cast<unsigned>(n_head_kv));
        k_flash_prefill_m16n8k16_d512_sm75<KV_INT8, true, false, false, FAST_F16><<<sm75_grid, 128, sizeof(FlashPrefillSm75D512Smem), stream>>>(
            d_q, d_k_cache, d_v_cache, M, prefix_len, nullptr, n_head, n_head_kv,
            attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_attn_out, d_k_scale, d_v_scale, d_block_table, 0);
        return true;
      }
      if (axd_configure_smem_attr(k_flash_prefill_m16n8k16_d512_sm75<KV_INT8, false, false, false, FAST_F16>,
                                  static_cast<int>(sizeof(FlashPrefillSm75D512Smem)), pf_d512_sm75_ng, stream)) {
        const dim3 sm75_grid(static_cast<unsigned>(n_head_kv), n_qt);
        k_flash_prefill_m16n8k16_d512_sm75<KV_INT8, false, false, false, FAST_F16><<<sm75_grid, 128, sizeof(FlashPrefillSm75D512Smem), stream>>>(
            d_q, d_k_cache, d_v_cache, M, prefix_len, nullptr, n_head, n_head_kv,
            attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_attn_out, d_k_scale, d_v_scale, d_block_table, 0);
        return true;
      }
      return false;
    };
    if (fast_f16 ? run_d512_sm75.template operator()<true>() : run_d512_sm75.template operator()<false>()) return;
  }
  // 2) Turing/Ampere/Ada/Blackwell 2x Full-Rate `m16n8k16` FlashPrefill for Gemma 4 Local `D=256` (+ Bidirectional Vision Blocks!)
  if (prefill_eligible && cached_cc_full >= 75 && head_dim == 256 &&
      cached_max_smem >= static_cast<int>(sizeof(FlashPrefillSm86D256Smem))) {
    const int gqa = n_head / n_head_kv;
    const unsigned n_qt = static_cast<unsigned>((M * gqa + 63) / 64);
    auto run_d256_sm86 = [&]<bool FAST_F16>() -> bool {
      static AxdSmemAttrCache pf_d256_ng{}, pf_d256_hg{};
      if (use_head_grouped && d_vision_block_id == nullptr &&
          axd_configure_smem_attr(k_flash_prefill_m16n8k16_d256_sm86<KV_INT8, true, false, false, FAST_F16>,
                                  static_cast<int>(sizeof(FlashPrefillSm86D256Smem)), pf_d256_hg, stream)) {
        const dim3 sm86_grid(n_qt, static_cast<unsigned>(n_head_kv));
        k_flash_prefill_m16n8k16_d256_sm86<KV_INT8, true, false, false, FAST_F16><<<sm86_grid, 128, sizeof(FlashPrefillSm86D256Smem), stream>>>(
            d_q, d_k_cache, d_v_cache, M, prefix_len, nullptr, n_head, n_head_kv,
            attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_attn_out, d_k_scale, d_v_scale, d_block_table, 0, nullptr);
        return true;
      }
      if (axd_configure_smem_attr(k_flash_prefill_m16n8k16_d256_sm86<KV_INT8, false, false, false, FAST_F16>,
                                  static_cast<int>(sizeof(FlashPrefillSm86D256Smem)), pf_d256_ng, stream)) {
        const dim3 sm86_grid(static_cast<unsigned>(n_head_kv), n_qt);
        k_flash_prefill_m16n8k16_d256_sm86<KV_INT8, false, false, false, FAST_F16><<<sm86_grid, 128, sizeof(FlashPrefillSm86D256Smem), stream>>>(
            d_q, d_k_cache, d_v_cache, M, prefix_len, nullptr, n_head, n_head_kv,
            attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_attn_out, d_k_scale, d_v_scale, d_block_table, 0, d_vision_block_id);
        return true;
      }
      return false;
    };
    if (fast_f16 ? run_d256_sm86.template operator()<true>() : run_d256_sm86.template operator()<false>()) return;
  }
  // 3) Standard `head_dim <= 256` Tensor-Core Prefill (`D=128` 2x Full-Rate Double-Buffered + L2-Adaptive HEAD_GROUPED)
  if (prefill_eligible && head_dim <= FlashPrefillWmmaSmem::kMaxD && d_vision_block_id == nullptr) {
    const int gqa = n_head / n_head_kv;
    const int total_q = M * gqa;
    const dim3 grid(static_cast<unsigned>(n_head_kv),
                    static_cast<unsigned>((total_q + FlashPrefillWmmaSmem::kBQ - 1) / FlashPrefillWmmaSmem::kBQ));
#if defined(CX_ARCH_PACK_HOPPER)
    // Native Hopper sm_90a 3-WG Ping-Pong + Split-KV FlashAttention-3 (`D=128`, 923 TFLOPS RS WGMMA).
    // Controlled A/B override: set `VX_HOPPER_FA3=0` to force Ampere `sm_86` `m16n8k16` fallback,
    // or `VX_HOPPER_FA3_SPLITKV=1..16` to pin Split-KV factor.
    if (cached_cc_full == 90 && head_dim == 128) {
      if (vx::arch::hopper::hopper_launch_fa3_d128_prefill(
              KV_INT8, d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
              attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
              d_attn_out, d_k_scale, d_v_scale, d_block_table, stream)) {
        return;
      }
    }
#endif
    if (cached_cc_full >= 75 && head_dim == 128) {
      const unsigned n_qt = static_cast<unsigned>((total_q + 127) / 128);
      auto run_d128_sm86 = [&]<bool FAST_F16>() {
        static AxdSmemAttrCache sm86_attr_ng{}, sm86_attr_hg{};
        if (use_head_grouped) {
          (void)axd_configure_smem_attr(k_flash_prefill_m16n8k16_d128_sm86<KV_INT8, true, false, FAST_F16>, 0, sm86_attr_hg, stream);
          const dim3 sm86_grid(n_qt, static_cast<unsigned>(n_head_kv));
          k_flash_prefill_m16n8k16_d128_sm86<KV_INT8, true, false, FAST_F16><<<sm86_grid, 256, 0, stream>>>(
              d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
              attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
              d_attn_out, d_k_scale, d_v_scale, d_block_table);
        } else {
          (void)axd_configure_smem_attr(k_flash_prefill_m16n8k16_d128_sm86<KV_INT8, false, false, FAST_F16>, 0, sm86_attr_ng, stream);
          const dim3 sm86_grid(static_cast<unsigned>(n_head_kv), n_qt);
          k_flash_prefill_m16n8k16_d128_sm86<KV_INT8, false, false, FAST_F16><<<sm86_grid, 256, 0, stream>>>(
              d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
              attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
              d_attn_out, d_k_scale, d_v_scale, d_block_table);
        }
      };
      if (fast_f16) run_d128_sm86.template operator()<true>();
      else          run_d128_sm86.template operator()<false>();
      return;
    }
    if (cached_cc == 7 && cached_cc_min == 0 && head_dim == 128) {
      static AxdSmemAttrCache sm70_attr_set{};
      (void)axd_configure_smem_attr(k_flash_prefill_m8n8k4_d128_sm70<KV_INT8>, 0, sm70_attr_set, stream);
      const dim3 sm70_grid(static_cast<unsigned>(n_head_kv),
                           static_cast<unsigned>((total_q + 127) / 128));
      k_flash_prefill_m8n8k4_d128_sm70<KV_INT8><<<sm70_grid, 256, 0, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale, d_block_table);
      return;
    }
    constexpr size_t smem_bytes = sizeof(FlashPrefillWmmaSmem);
    static AxdSmemAttrCache wmma_attr0{}, wmma_attr8{}, wmma_attr16{};
    if (head_dim == 128) {
      (void)axd_configure_smem_attr(k_flash_prefill_wmma_gqa<KV_INT8, 8>, static_cast<int>(smem_bytes), wmma_attr8, stream);
      k_flash_prefill_wmma_gqa<KV_INT8, 8><<<grid, 128, smem_bytes, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale, d_block_table);
    } else if (head_dim == 256) {
      (void)axd_configure_smem_attr(k_flash_prefill_wmma_gqa<KV_INT8, 16>, static_cast<int>(smem_bytes), wmma_attr16, stream);
      k_flash_prefill_wmma_gqa<KV_INT8, 16><<<grid, 128, smem_bytes, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale, d_block_table);
    } else {
      (void)axd_configure_smem_attr(k_flash_prefill_wmma_gqa<KV_INT8, 0>, static_cast<int>(smem_bytes), wmma_attr0, stream);
      k_flash_prefill_wmma_gqa<KV_INT8, 0><<<grid, 128, smem_bytes, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_attn_out, d_k_scale, d_v_scale, d_block_table);
    }
    return;
  }
  // 4-sm70) Unified Volta sm_70 Tensor-Core GQA Decode/SpecDecode/Tree FlashAttention (`1 <= M <= 32`, `D=128`):
  // 16x-64x GQA+M KV reuse + FP32 Tensor Core accum + Split-KV (up to 64 splits within FlashSpecScratch) + Paged KV!
  static const int sm70_m1_tree = []() {
    const char* s = std::getenv("VXD_SM70_M1_TREE");
    return (s && s[0]) ? std::atoi(s) : 2;
  }();
  const bool sm70_m1_bypass =
      ((sm70_m1_tree == 1 && !KV_INT8) || sm70_m1_tree >= 2) &&
      !is_sliding && softcap == 0.0f && M == 1 && (n_head / n_head_kv) <= 8 &&
      d_tree_mask == nullptr && d_prefix_len_ptr == nullptr && prefix_len < 256;
  if (d_vision_block_id == nullptr && cached_cc_full == 70 && head_dim == 128 &&
      M >= 1 && M <= 32 && d_positions != nullptr && n_head_kv > 0 && (n_head % n_head_kv == 0) &&
      !sm70_m1_bypass) {
    const int gqa = n_head / n_head_kv;
    const int total_q = M * gqa;
    constexpr int kBQ = 64;
    const int n_q_tiles = (total_q + kBQ - 1) / kBQ;
    const int base_ctas = n_head_kv * n_q_tiles;
    int n_splits = 1;
    FlashSpecScratch sc{};
    if (d_prefix_len_ptr != nullptr || prefix_len >= 128) {
      sc = get_flash_spec_scratch(stream);
      if (sc.d_part_o && sc.d_part_m && sc.d_part_l) {
        const size_t q_rows = static_cast<size_t>(M) * static_cast<size_t>(n_head);
        const size_t by_ml = sc.max_ml / q_rows;
        const size_t by_el = sc.max_elems / (q_rows * static_cast<size_t>(head_dim));
        const int cap_s = static_cast<int>(std::max<size_t>(1ull, std::min<size_t>({64ull, by_ml, by_el})));
        if (cap_s > 1) {
          static const int env_splits = []() {
            const char* s = std::getenv("VXD_SM70_SPEC_SPLITS");
            return (s && s[0]) ? std::max(0, std::atoi(s)) : 0;
          }();
          int want_s = 1;
          if (env_splits > 0) {
            want_s = env_splits;
          } else {
            // Target ~3 CTAs/SM wave saturation on Volta (`base_ctas * n_splits ~= 3 * SMs`), capped by tile count.
            want_s = (3 * cached_sms + base_ctas - 1) / std::max(1, base_ctas);
            if (is_sliding && sliding_window > 0) {
              static const int swa_max_splits = []() {
                const char* s = std::getenv("VXD_SM70_SWA_MAX_SPLITS");
                return (s && s[0]) ? std::max(0, std::atoi(s)) : 0;
              }();
              want_s = std::min(want_s, std::max(1, (sliding_window + 31) / 32));
              if (swa_max_splits > 0) want_s = std::min(want_s, swa_max_splits);
            }
          }
          if (d_prefix_len_ptr == nullptr) {
            want_s = std::min(want_s, std::max(1, (prefix_len + 31) / 32));
          }
          n_splits = std::clamp(want_s, 1, cap_s);
        }
      }
    }
    const dim3 spec_grid(static_cast<unsigned>(n_head_kv),
                         static_cast<unsigned>(n_q_tiles),
                         static_cast<unsigned>(n_splits));
    static AxdSmemAttrCache spec_sm70_set{};
    (void)axd_configure_smem_attr(k_flash_spec_m8n8k4_d128_sm70<KV_INT8>, 0, spec_sm70_set, stream);
    k_flash_spec_m8n8k4_d128_sm70<KV_INT8><<<spec_grid, 128, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out,
        d_k_scale, d_v_scale, d_prefix_len_ptr,
        n_splits, sc.d_part_o, sc.d_part_m, sc.d_part_l, d_block_table);
    if (n_splits > 1) {
      if (defer_combine != nullptr) {
        defer_combine->part_o = sc.d_part_o;
        defer_combine->part_m = sc.d_part_m;
        defer_combine->part_l = sc.d_part_l;
        defer_combine->n_splits = n_splits;
      } else {
        launch_flash_spec_combine_d128(
            stream, sc.d_part_o, sc.d_part_m, sc.d_part_l, M * n_head, n_splits, d_attn_out);
      }
    }
    return;
  }

  // 4) Native Hopper sm_90a Warp-Cooperative GQA-Shared Paged Decode Attention (`M == 1`, `D == 128`, `GQA in {1,2,4,8}`):
#if defined(CX_ARCH_PACK_HOPPER)
  if (d_vision_block_id == nullptr && d_tree_mask == nullptr && defer_combine == nullptr &&
      cached_cc_full == 90 && head_dim == 128 && M == 1 && n_head_kv > 0 && (n_head % n_head_kv == 0)) {
    if (vx::arch::hopper::hopper_launch_paged_decode_gqa_d128(
            KV_INT8, d_q, d_k_cache, d_v_cache,
            /*d_seqs_raw=*/nullptr, /*n_seqs=*/1, /*total_M=*/1, prefix_len, d_prefix_len_ptr,
            n_head, n_head_kv, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_positions, d_kv_slots, d_attn_out, d_k_scale, d_v_scale, d_block_table, 0, stream)) {
      return;
    }
  }
#endif

  // 4b) Unified Ampere sm_80/sm_86 Tensor-Core GQA Decode/SpecDecode/Tree FlashAttention (`1 <= M <= 32`, `D=128/256/512`):
  // Exact M=1 vs M=16 parity + 4x-32x GQA KV reuse + Split-KV (up to 16 splits) + Paged KV + 100% CUDA-Graph safe!
  if (d_vision_block_id == nullptr && cached_cc_full >= 75 && (head_dim == 128 || head_dim == 256 || head_dim == 512) &&
      M >= 1 && M <= 32 && d_positions != nullptr && n_head_kv > 0 && (n_head % n_head_kv == 0)) {
    const int gqa = n_head / n_head_kv;
    const int total_q = M * gqa;
    const int kBQ = (head_dim == 512) ? 32 : 64;
    const int n_q_tiles = (total_q + kBQ - 1) / kBQ;
    const int base_ctas = n_head_kv * n_q_tiles;
    int n_splits = 1;
    FlashSpecScratch sc{};
    if (d_prefix_len_ptr != nullptr || prefix_len >= 256) {
      sc = get_flash_spec_scratch(stream);
      if (sc.d_part_o && sc.d_part_m && sc.d_part_l) {
        const int cap_s = flash_spec_cap_splits(M * n_head, head_dim, sc.max_elems, sc.max_ml);
        if (cap_s > 1) {
          const int eff_ctx = (d_prefix_len_ptr == nullptr) ? prefix_len : std::max(prefix_len, 2048);
        int want_s = axd::spec::compute_paged_attn_splits(
            cached_sms, M, n_head_kv, is_sliding && sliding_window > 0 ? std::min(eff_ctx, sliding_window) : eff_ctx);
        want_s = std::max(want_s, (2 * cached_sms) / std::max(1, base_ctas));
          if (is_sliding && sliding_window > 0) {
            const int swa_cap = (M >= 8) ? std::max(1, (sliding_window + 127) / 128)
                                         : std::max(1, (sliding_window + 63) / 64);
            want_s = std::min(want_s, swa_cap);
          }
          if (d_prefix_len_ptr == nullptr) {
            want_s = std::min(want_s, std::max(1, (prefix_len + 31) / 32));
          }
          n_splits = std::clamp(want_s, 1, cap_s);
        }
      }
    }
    const dim3 spec_grid(static_cast<unsigned>(n_head_kv),
                         static_cast<unsigned>(n_q_tiles),
                         static_cast<unsigned>(n_splits));
    if (head_dim == 128) {
      auto run_spec_d128 = [&]<bool FAST_F16>() {
        static AxdSmemAttrCache spec_c100_set{};
        (void)axd_configure_smem_attr(k_flash_spec_m16n8k16_d128_sm86<KV_INT8, FAST_F16>, 0, spec_c100_set, stream);
#if defined(CX_ARCH_PACK_HOPPER)
        if (axd_hopper_pdl_active(stream)) {
          (void)vx::arch::hopper::launch_kernel_pdl(
              k_flash_spec_m16n8k16_d128_sm86<KV_INT8, FAST_F16>, spec_grid, dim3(128u), 0u, stream, true,
              d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
              attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
              d_positions, d_kv_slots, d_tree_mask, d_attn_out,
              d_k_scale, d_v_scale, d_prefix_len_ptr,
              n_splits, sc.d_part_o, sc.d_part_m, sc.d_part_l, d_block_table);
          return;
        }
#endif
        k_flash_spec_m16n8k16_d128_sm86<KV_INT8, FAST_F16><<<spec_grid, 128, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
            attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_positions, d_kv_slots, d_tree_mask, d_attn_out,
            d_k_scale, d_v_scale, d_prefix_len_ptr,
            n_splits, sc.d_part_o, sc.d_part_m, sc.d_part_l, d_block_table);
      };
      if (fast_f16) run_spec_d128.template operator()<true>();
      else          run_spec_d128.template operator()<false>();
      if (n_splits > 1) {
        if (defer_combine != nullptr) {
          defer_combine->part_o = sc.d_part_o;
          defer_combine->part_m = sc.d_part_m;
          defer_combine->part_l = sc.d_part_l;
          defer_combine->n_splits = n_splits;
        } else {
          launch_flash_spec_combine_d128(
              stream, sc.d_part_o, sc.d_part_m, sc.d_part_l, M * n_head, n_splits, d_attn_out);
        }
      }
      return;
    }
    if (head_dim == 256 && cached_max_smem >= static_cast<int>(sizeof(FlashSpecSm86D256Smem))) {
      auto run_spec_d256 = [&]<bool FAST_F16>() -> bool {
        static AxdSmemAttrCache spec_d256_attr{};
        if (axd_configure_smem_attr(k_flash_tc_spec_batch_d256_sm86<KV_INT8, false, false, FAST_F16>,
                                    static_cast<int>(sizeof(FlashSpecSm86D256Smem)), spec_d256_attr, stream)) {
          k_flash_tc_spec_batch_d256_sm86<KV_INT8, false, false, FAST_F16><<<spec_grid, 128, sizeof(FlashSpecSm86D256Smem), stream>>>(
              d_q, d_k_cache, d_v_cache, M, prefix_len, nullptr, n_head, n_head_kv,
              attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
              d_positions, d_kv_slots, d_tree_mask, d_attn_out,
              d_k_scale, d_v_scale, d_prefix_len_ptr,
              n_splits, sc.d_part_o, sc.d_part_m, sc.d_part_l, d_block_table, 0);
          return true;
        }
        return false;
      };
      if (fast_f16 ? run_spec_d256.template operator()<true>() : run_spec_d256.template operator()<false>()) {
        if (n_splits > 1) {
          if (defer_combine != nullptr) {
            defer_combine->part_o = sc.d_part_o;
            defer_combine->part_m = sc.d_part_m;
            defer_combine->part_l = sc.d_part_l;
            defer_combine->n_splits = n_splits;
          } else {
            k_flash_spec_combine_wide<256><<<static_cast<unsigned>((M * n_head + 7) / 8), 256, 0, stream>>>(
                sc.d_part_o, sc.d_part_m, sc.d_part_l, M * n_head, n_splits, d_attn_out);
          }
        }
        return;
      }
    }
    if (head_dim == 512 && cached_cc >= 8 && cached_max_smem >= static_cast<int>(sizeof(FlashSpecSm86D512Smem))) {
      auto run_spec_d512 = [&]<bool FAST_F16>() -> bool {
        static AxdSmemAttrCache spec_d512_attr{};
        if (axd_configure_smem_attr(k_flash_tc_spec_batch_d512_sm86<KV_INT8, false, false, 32, FAST_F16>,
                                    static_cast<int>(sizeof(FlashSpecSm86D512Smem)), spec_d512_attr, stream)) {
          k_flash_tc_spec_batch_d512_sm86<KV_INT8, false, false, 32, FAST_F16><<<spec_grid, 128, sizeof(FlashSpecSm86D512Smem), stream>>>(
              d_q, d_k_cache, d_v_cache, M, prefix_len, nullptr, n_head, n_head_kv,
              attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
              d_positions, d_kv_slots, d_tree_mask, d_attn_out,
              d_k_scale, d_v_scale, d_prefix_len_ptr,
              n_splits, sc.d_part_o, sc.d_part_m, sc.d_part_l, d_block_table, 0);
          return true;
        }
        return false;
      };
      if (fast_f16 ? run_spec_d512.template operator()<true>() : run_spec_d512.template operator()<false>()) {
        if (n_splits > 1) {
          if (defer_combine != nullptr) {
            defer_combine->part_o = sc.d_part_o;
            defer_combine->part_m = sc.d_part_m;
            defer_combine->part_l = sc.d_part_l;
            defer_combine->n_splits = n_splits;
          } else {
            k_flash_spec_combine_wide<512><<<static_cast<unsigned>((M * n_head + 7) / 8), 256, 0, stream>>>(
                sc.d_part_o, sc.d_part_m, sc.d_part_l, M * n_head, n_splits, d_attn_out);
          }
        }
        return;
      }
    }
    if (head_dim == 512 && cached_max_smem >= static_cast<int>(sizeof(FlashSpecSm75D512Smem))) {
      auto run_spec_d512_sm75 = [&]<bool FAST_F16>() -> bool {
        static AxdSmemAttrCache spec_d512_sm75_attr{};
        if (axd_configure_smem_attr(k_flash_tc_spec_batch_d512_sm86<KV_INT8, false, false, 16, FAST_F16>,
                                    static_cast<int>(sizeof(FlashSpecSm75D512Smem)), spec_d512_sm75_attr, stream)) {
          k_flash_tc_spec_batch_d512_sm86<KV_INT8, false, false, 16, FAST_F16><<<spec_grid, 128, sizeof(FlashSpecSm75D512Smem), stream>>>(
              d_q, d_k_cache, d_v_cache, M, prefix_len, nullptr, n_head, n_head_kv,
              attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
              d_positions, d_kv_slots, d_tree_mask, d_attn_out,
              d_k_scale, d_v_scale, d_prefix_len_ptr,
              n_splits, sc.d_part_o, sc.d_part_m, sc.d_part_l, d_block_table, 0);
          return true;
        }
        return false;
      };
      if (fast_f16 ? run_spec_d512_sm75.template operator()<true>() : run_spec_d512_sm75.template operator()<false>()) {
        if (n_splits > 1) {
          if (defer_combine != nullptr) {
            defer_combine->part_o = sc.d_part_o;
            defer_combine->part_m = sc.d_part_m;
            defer_combine->part_l = sc.d_part_l;
            defer_combine->n_splits = n_splits;
          } else {
            k_flash_spec_combine_wide<512><<<static_cast<unsigned>((M * n_head + 7) / 8), 256, 0, stream>>>(
                sc.d_part_o, sc.d_part_m, sc.d_part_l, M * n_head, n_splits, d_attn_out);
          }
        }
        return;
      }
    }
  }

  const dim3 attn_grid(static_cast<unsigned>(n_head), static_cast<unsigned>(M));
  if (d_vision_block_id == nullptr && head_dim == 128) {
    if (KV_INT8 && M > 1 && M <= 32 && d_tree_mask && d_positions && d_kv_slots) {
      k_flash_tree_attention_d128<true, false, true><<<attn_grid, 256, 0, stream>>>(
          d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, d_prefix_len_ptr, d_block_table);
      return;
    }
    k_flash_tree_attention_d128<KV_INT8><<<attn_grid, 256, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, d_prefix_len_ptr, d_block_table);
    return;
  }
  if (d_vision_block_id == nullptr && head_dim == 256) {
    k_flash_tree_attention_wide<KV_INT8, 256, 8><<<attn_grid, 256, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, d_prefix_len_ptr, d_block_table);
    return;
  }
  if (d_vision_block_id == nullptr && head_dim == 512) {
    k_flash_tree_attention_wide<KV_INT8, 512, 4><<<attn_grid, 128, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, d_prefix_len_ptr, d_block_table);
    return;
  }
  k_flash_tree_attention<KV_INT8><<<attn_grid, 256, 0, stream>>>(
      d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv, head_dim,
      attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
      d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, d_prefix_len_ptr, d_block_table,
      d_vision_block_id);
}

// ---- 3c. Multi-Sequence Batched FlashAttention (Continuous Batching: Pure AR + Batched SpecDecode + Batched DFlash-2) ----

template <bool KV_INT8 = false, bool FAST_F16_ACC = false>
static __global__ void __launch_bounds__(128, 3) k_flash_batch_m16n8k16_d128_sm86(
    const float* AXD_PDL_RESTRICT q,
    const void* AXD_PDL_RESTRICT k_cache_raw,
    const void* AXD_PDL_RESTRICT v_cache_raw,
    const BatchSeqDesc* __restrict__ seqs,
    int n_seqs, int tiles_per_seq,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const __half* AXD_PDL_RESTRICT k_scale_cache,
    const __half* AXD_PDL_RESTRICT v_scale_cache,
    int n_splits,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ block_tables = nullptr,
    int block_table_stride = 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  static constexpr int kBQ = 64;
  static constexpr int kBK = 32;
  static constexpr int kD = 128;

  __shared__ FlashSpecSm86D128Smem sm;

  const int hkv = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int sp = static_cast<int>(blockIdx.z);
  const int seq = by / tiles_per_seq;
  const int q_tile = by - seq * tiles_per_seq;
  if (seq >= n_seqs) {
    if constexpr (!FAST_F16_ACC) axd_pdl_launch_dependents();
    return;
  }

  const BatchSeqDesc sd = seqs[seq];
  const int m0 = sd.tok_offset;
  const int m_cnt = sd.tok_count;
  const int kv_base = sd.kv_base;
  const int eff_prefix_len = sd.prefix_len;
  const int gqa = n_head / n_head_kv;
  const int total_q = m_cnt * gqa;
  const int base_flat_q = q_tile * kBQ;
  if (base_flat_q >= total_q) {
    if constexpr (!FAST_F16_ACC) axd_pdl_launch_dependents();
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;

  if (tid < m_cnt) {
    const int p = positions ? positions[m0 + tid] : (eff_prefix_len + tid);
    sm.s_pos[tid] = p;
    if (kv_slots != nullptr) {
      sm.s_slot[tid] = kv_slots[m0 + tid];
    } else if (block_table_stride > 0 && block_tables != nullptr) {
      const int bid = block_tables[kv_base * block_table_stride + (p >> 4)];
      sm.s_slot[tid] = (bid >= 0) ? ((bid << 4) + (p & 15)) : -1;
    } else {
      sm.s_slot[tid] = kv_base + (is_sliding ? (p % kv_ring_cap) : p);
    }
    sm.s_mask[tid] = tree_mask ? tree_mask[m0 + tid] : 0u;
  }
  __syncthreads();

  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int qm_first = base_flat_q / gqa;
  const int qm_last = last_flat_q / gqa;
  int min_pos_cta = sm.s_pos[qm_first];
  int max_pos_cta = min_pos_cta;
  for (int m = qm_first + 1; m <= qm_last; ++m) {
    const int pm = sm.s_pos[m];
    min_pos_cta = min(min_pos_cta, pm);
    max_pos_cta = max(max_pos_cta, pm);
  }
  const int cta_hist_begin = is_sliding ? max(0, min_pos_cta - sliding_window + 1) : 0;
  const int cta_hist_end = min(eff_prefix_len, max_pos_cta + 1);
  const int cta_full_min_t = is_sliding ? max(0, max_pos_cta - sliding_window + 1) : 0;
  const int n_hist_tiles = (cta_hist_end > cta_hist_begin) ? ((cta_hist_end - cta_hist_begin + kBK - 1) / kBK) : 0;
  const int tile_beg = (n_splits > 1) ? ((n_hist_tiles * sp) / n_splits) : 0;
  const int tile_end = (n_splits > 1) ? ((n_hist_tiles * (sp + 1)) / n_splits) : n_hist_tiles;

  if (n_splits > 1 && sp > 0 && tile_beg >= tile_end) {
    if (tid < kBQ) {
      const int fq = base_flat_q + tid;
      if (fq < total_q) {
        const int q_m = fq / gqa;
        const int q_h = hkv * gqa + (fq - q_m * gqa);
        const size_t ml_idx = static_cast<size_t>((m0 + q_m) * n_head + q_h) * n_splits + sp;
        part_m[ml_idx] = -1e30f;
        part_l[ml_idx] = 0.0f;
      }
    }
    if constexpr (!FAST_F16_ACC) axd_pdl_launch_dependents();
    return;
  }

  if constexpr (!FAST_F16_ACC) axd_pdl_wait();

  static constexpr float kLog2e = 1.4426950408889634f;
  static constexpr float kLn2 = 0.6931471805599453f;
  static constexpr bool kFastF16Acc = FAST_F16_ACC;
  const bool no_softcap = (softcap <= 0.0f);
  const float q_pre = kFastF16Acc ? (no_softcap ? (attn_scale * kLog2e) : attn_scale) : 1.0f;
  for (int idx = tid; idx < kBQ * (kD / 8); idx += 128) {
    const int rq = idx >> 4;
    const int c8 = idx & 15;
    const int d8 = c8 << 3;
    const int flat_q = base_flat_q + rq;
    uint4 dst_u4 = make_uint4(0u, 0u, 0u, 0u);
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float* qsrc = q + (static_cast<size_t>(m0 + q_m) * n_head + q_h) * kD + d8;
      const float4 qv0 = __ldg(reinterpret_cast<const float4*>(qsrc));
      const float4 qv1 = __ldg(reinterpret_cast<const float4*>(qsrc + 4));
      const __half2 h0 = __floats2half2_rn(qv0.x * q_pre, qv0.y * q_pre);
      const __half2 h1 = __floats2half2_rn(qv0.z * q_pre, qv0.w * q_pre);
      const __half2 h2 = __floats2half2_rn(qv1.x * q_pre, qv1.y * q_pre);
      const __half2 h3 = __floats2half2_rn(qv1.z * q_pre, qv1.w * q_pre);
      dst_u4.x = *reinterpret_cast<const uint32_t*>(&h0);
      dst_u4.y = *reinterpret_cast<const uint32_t*>(&h1);
      dst_u4.z = *reinterpret_cast<const uint32_t*>(&h2);
      dst_u4.w = *reinterpret_cast<const uint32_t*>(&h3);
    }
    *reinterpret_cast<uint4*>(sm.q + fa86_a128_16B(rq, c8)) = dst_u4;
  }

  const int warp_flat_base = base_flat_q + warp * 16;
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);
  const int fq_lo = warp_flat_base + g_id;
  const int fq_hi = fq_lo + 8;
  const bool vq_lo = (fq_lo < total_q);
  const bool vq_hi = (fq_hi < total_q);
  const int qm_lo = vq_lo ? (fq_lo / gqa) : 0;
  const int qm_hi = vq_hi ? (fq_hi / gqa) : 0;
  const int pos_lo = vq_lo ? sm.s_pos[qm_lo] : -1;
  const int pos_hi = vq_hi ? sm.s_pos[qm_hi] : -1;
  const int min_p_lo = is_sliding ? max(0, pos_lo - sliding_window + 1) : 0;
  const int min_p_hi = is_sliding ? max(0, pos_hi - sliding_window + 1) : 0;
  const uint32_t mask_lo = (tree_mask && vq_lo) ? sm.s_mask[qm_lo] : 0u;
  const uint32_t mask_hi = (tree_mask && vq_hi) ? sm.s_mask[qm_hi] : 0u;

  float o_acc[16][4];
#pragma unroll
  for (int d8 = 0; d8 < 16; ++d8) {
    o_acc[d8][0] = 0.0f; o_acc[d8][1] = 0.0f; o_acc[d8][2] = 0.0f; o_acc[d8][3] = 0.0f;
  }
  float row_m_lo = -1e30f, row_l_lo = 0.0f;
  float row_m_hi = -1e30f, row_l_hi = 0.0f;

  const float sc_log2 = attn_scale * kLog2e;
  (void)sc_log2;
  const int kv_c8 = tid & 15;
  const int kv_d8 = kv_c8 << 3;
  const int qr_lane = warp * 16 + (lane & 15);
  const int q_hi_c8 = lane >> 4;
  const int kb_lane_r = ((lane >> 4) << 3) + (lane & 7);
  const int kb_hi_c8 = (lane >> 3) & 1;
  const bool warp_active = (warp_flat_base < total_q);

  auto run_kv_tile = [&](auto&& slot_fn, auto&& vis_lo_fn, auto&& vis_hi_fn, bool fast_all_in_win) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int k = (tid >> 4) + u * 8;
      const int slot = slot_fn(k);
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + kv_d8;
        if constexpr (KV_INT8) {
          const __half2 ks2 = __half2half2(__ldg(&k_scale_cache[head_idx]));
          const uint2 rk = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(k_cache_raw) + elem_off));
          kv4 = int8x8_to_half8_scaled(rk, ks2);
        } else {
          kv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(k_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.kv + fa86_a128_16B(k, kv_c8)) = kv4;
    }
    __syncthreads();

    float s_acc[4][4];
    if (warp_active) {
      if constexpr (kFastF16Acc) {
        uint32_t sh[4][2] = {};
#pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
          uint32_t qa[4];
          const int c8_e = 2 * k16;
          vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa86_a128_16B(qr_lane, c8_e + q_hi_c8));
#pragma unroll
          for (int kp = 0; kp < 2; ++kp) {
            uint32_t kb[4];
            const int kr = kp * 16 + kb_lane_r;
            vx::gpu::ldmatrix_m8n8_x4_b16(kb, sm.kv + fa86_a128_16B(kr, c8_e + kb_hi_c8));
            const int n0 = kp * 2, n1 = n0 + 1;
            vx::gpu::mma_m16n8k16_f16_f16(sh[n0][0], sh[n0][1], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
            vx::gpu::mma_m16n8k16_f16_f16(sh[n1][0], sh[n1][1], qa[0], qa[1], qa[2], qa[3], kb[2], kb[3]);
          }
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sh[n][0]));
          const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&sh[n][1]));
          s_acc[n][0] = f01.x; s_acc[n][1] = f01.y; s_acc[n][2] = f23.x; s_acc[n][3] = f23.y;
        }
      } else {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          s_acc[n][0] = 0.0f; s_acc[n][1] = 0.0f; s_acc[n][2] = 0.0f; s_acc[n][3] = 0.0f;
        }
#pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
          uint32_t qa[4];
          const int c8_e = 2 * k16;
          vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa86_a128_16B(qr_lane, c8_e + q_hi_c8));
#pragma unroll
          for (int kp = 0; kp < 2; ++kp) {
            uint32_t kb[4];
            const int kr = kp * 16 + kb_lane_r;
            vx::gpu::ldmatrix_m8n8_x4_b16(kb, sm.kv + fa86_a128_16B(kr, c8_e + kb_hi_c8));
            const int n0 = kp * 2, n1 = n0 + 1;
            vx::gpu::mma_m16n8k16_f32_f16(s_acc[n0][0], s_acc[n0][1], s_acc[n0][2], s_acc[n0][3],
                                          qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
            vx::gpu::mma_m16n8k16_f32_f16(s_acc[n1][0], s_acc[n1][1], s_acc[n1][2], s_acc[n1][3],
                                          qa[0], qa[1], qa[2], qa[3], kb[2], kb[3]);
          }
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int k = (tid >> 4) + u * 8;
      const int slot = slot_fn(k);
      uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + kv_d8;
        if constexpr (KV_INT8) {
          const __half2 vs2 = __half2half2(__ldg(&v_scale_cache[head_idx]));
          const uint2 rv = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(v_cache_raw) + elem_off));
          vv4 = int8x8_to_half8_scaled(rv, vs2);
        } else {
          vv4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(v_cache_raw) + elem_off));
        }
      }
      *reinterpret_cast<uint4*>(sm.kv + fa86_a128_16B(k, kv_c8)) = vv4;
    }

    uint32_t p_a[2][4] = {};
    if (warp_active) {
      float lma = -1e30f, lmb = -1e30f;
      if (fast_all_in_win) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          if constexpr (!kFastF16Acc) {
            s_acc[n][0] *= sc_log2; s_acc[n][1] *= sc_log2;
            s_acc[n][2] *= sc_log2; s_acc[n][3] *= sc_log2;
          }
          lma = fmaxf(lma, fmaxf(s_acc[n][0], s_acc[n][1]));
          lmb = fmaxf(lmb, fmaxf(s_acc[n][2], s_acc[n][3]));
        }
      } else {
        auto eval_s = [&](float raw_s) -> float {
          if constexpr (kFastF16Acc) {
            return no_softcap ? raw_s : (softcap * tanhf(raw_s / softcap) * kLog2e);
          } else {
            if (no_softcap) return raw_s * sc_log2;
            return softcap * tanhf((raw_s * attn_scale) / softcap) * kLog2e;
          }
        };
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const int c0 = n * 8 + 2 * t_id;
          const int c1 = c0 + 1;
          if (vis_lo_fn(c0)) {
            const float v = eval_s(s_acc[n][0]); s_acc[n][0] = v; lma = fmaxf(lma, v);
          } else { s_acc[n][0] = -1e30f; }
          if (vis_lo_fn(c1)) {
            const float v = eval_s(s_acc[n][1]); s_acc[n][1] = v; lma = fmaxf(lma, v);
          } else { s_acc[n][1] = -1e30f; }
          if (vis_hi_fn(c0)) {
            const float v = eval_s(s_acc[n][2]); s_acc[n][2] = v; lmb = fmaxf(lmb, v);
          } else { s_acc[n][2] = -1e30f; }
          if (vis_hi_fn(c1)) {
            const float v = eval_s(s_acc[n][3]); s_acc[n][3] = v; lmb = fmaxf(lmb, v);
          } else { s_acc[n][3] = -1e30f; }
        }
      }
      lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 1));
      lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 2));
      lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 1));
      lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 2));

      const float new_m_lo = fmaxf(row_m_lo, lma);
      const float new_m_hi = fmaxf(row_m_hi, lmb);
      const float alpha_lo = (new_m_lo > row_m_lo && row_l_lo > 0.0f) ? exp2f(row_m_lo - new_m_lo) : 1.0f;
      const float alpha_hi = (new_m_hi > row_m_hi && row_l_hi > 0.0f) ? exp2f(row_m_hi - new_m_hi) : 1.0f;
      if (alpha_lo != 1.0f || alpha_hi != 1.0f) {
#pragma unroll
        for (int d8 = 0; d8 < 16; ++d8) {
          o_acc[d8][0] *= alpha_lo; o_acc[d8][1] *= alpha_lo;
          o_acc[d8][2] *= alpha_hi; o_acc[d8][3] *= alpha_hi;
        }
      }

      float pa_sum = 0.0f, pb_sum = 0.0f;
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const int n0 = 2 * kh, n1 = n0 + 1;
        float p00, p01, p02, p03, p10, p11, p12, p13;
        if (fast_all_in_win) {
          p00 = exp2f(s_acc[n0][0] - new_m_lo); p01 = exp2f(s_acc[n0][1] - new_m_lo);
          p02 = exp2f(s_acc[n0][2] - new_m_hi); p03 = exp2f(s_acc[n0][3] - new_m_hi);
          p10 = exp2f(s_acc[n1][0] - new_m_lo); p11 = exp2f(s_acc[n1][1] - new_m_lo);
          p12 = exp2f(s_acc[n1][2] - new_m_hi); p13 = exp2f(s_acc[n1][3] - new_m_hi);
        } else {
          p00 = (s_acc[n0][0] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n0][0] - new_m_lo) : 0.0f;
          p01 = (s_acc[n0][1] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n0][1] - new_m_lo) : 0.0f;
          p02 = (s_acc[n0][2] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n0][2] - new_m_hi) : 0.0f;
          p03 = (s_acc[n0][3] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n0][3] - new_m_hi) : 0.0f;
          p10 = (s_acc[n1][0] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n1][0] - new_m_lo) : 0.0f;
          p11 = (s_acc[n1][1] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n1][1] - new_m_lo) : 0.0f;
          p12 = (s_acc[n1][2] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n1][2] - new_m_hi) : 0.0f;
          p13 = (s_acc[n1][3] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n1][3] - new_m_hi) : 0.0f;
        }
        pa_sum += (p00 + p01) + (p10 + p11);
        pb_sum += (p02 + p03) + (p12 + p13);
        const __half2 h0 = __floats2half2_rn(p00, p01);
        const __half2 h1 = __floats2half2_rn(p02, p03);
        const __half2 h2 = __floats2half2_rn(p10, p11);
        const __half2 h3 = __floats2half2_rn(p12, p13);
        p_a[kh][0] = *reinterpret_cast<const uint32_t*>(&h0);
        p_a[kh][1] = *reinterpret_cast<const uint32_t*>(&h1);
        p_a[kh][2] = *reinterpret_cast<const uint32_t*>(&h2);
        p_a[kh][3] = *reinterpret_cast<const uint32_t*>(&h3);
      }
      pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 1);
      pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 2);
      pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 1);
      pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 2);
      row_m_lo = new_m_lo; row_l_lo = row_l_lo * alpha_lo + pa_sum;
      row_m_hi = new_m_hi; row_l_hi = row_l_hi * alpha_hi + pb_sum;
    }

    __syncthreads();

    if (warp_active) {
      if constexpr (kFastF16Acc) {
#pragma unroll
        for (int d16 = 0; d16 < 8; ++d16) {
          const int vc = 2 * d16 + q_hi_c8;
          uint32_t vb[4];
          uint32_t t0_0 = 0u, t0_1 = 0u, t1_0 = 0u, t1_1 = 0u;
          vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa86_a128_16B(lane & 15, vc));
          vx::gpu::mma_m16n8k16_f16_f16(t0_0, t0_1, p_a[0][0], p_a[0][1], p_a[0][2], p_a[0][3], vb[0], vb[1]);
          vx::gpu::mma_m16n8k16_f16_f16(t1_0, t1_1, p_a[0][0], p_a[0][1], p_a[0][2], p_a[0][3], vb[2], vb[3]);
          vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa86_a128_16B(16 + (lane & 15), vc));
          vx::gpu::mma_m16n8k16_f16_f16(t0_0, t0_1, p_a[1][0], p_a[1][1], p_a[1][2], p_a[1][3], vb[0], vb[1]);
          vx::gpu::mma_m16n8k16_f16_f16(t1_0, t1_1, p_a[1][0], p_a[1][1], p_a[1][2], p_a[1][3], vb[2], vb[3]);
          const int d8_0 = 2 * d16, d8_1 = d8_0 + 1;
          const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&t0_0));
          const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&t0_1));
          const float2 b01 = __half22float2(*reinterpret_cast<const __half2*>(&t1_0));
          const float2 b23 = __half22float2(*reinterpret_cast<const __half2*>(&t1_1));
          o_acc[d8_0][0] += a01.x; o_acc[d8_0][1] += a01.y; o_acc[d8_0][2] += a23.x; o_acc[d8_0][3] += a23.y;
          o_acc[d8_1][0] += b01.x; o_acc[d8_1][1] += b01.y; o_acc[d8_1][2] += b23.x; o_acc[d8_1][3] += b23.y;
        }
      } else {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
          const int vr = kh * 16 + (lane & 15);
#pragma unroll
          for (int d16 = 0; d16 < 8; ++d16) {
            uint32_t vb[4];
            const int vc = 2 * d16 + q_hi_c8;
            vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv + fa86_a128_16B(vr, vc));
            const int d8_0 = 2 * d16, d8_1 = d8_0 + 1;
            vx::gpu::mma_m16n8k16_f32_f16(o_acc[d8_0][0], o_acc[d8_0][1], o_acc[d8_0][2], o_acc[d8_0][3],
                                          p_a[kh][0], p_a[kh][1], p_a[kh][2], p_a[kh][3], vb[0], vb[1]);
            vx::gpu::mma_m16n8k16_f32_f16(o_acc[d8_1][0], o_acc[d8_1][1], o_acc[d8_1][2], o_acc[d8_1][3],
                                          p_a[kh][0], p_a[kh][1], p_a[kh][2], p_a[kh][3], vb[2], vb[3]);
          }
        }
      }
    }
    __syncthreads();
  };

  for (int ti = tile_beg; ti < tile_end; ++ti) {
    const int t0 = cta_hist_begin + ti * kBK;
    const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) && (t0 + kBK <= min_pos_cta) &&
                            (t0 + kBK <= cta_hist_end) && all_valid_warp;
    run_kv_tile(
        [&](int k) -> int {
          const int t = t0 + k;
          if (t >= cta_hist_end) return -1;
          if (block_table_stride > 0 && block_tables != nullptr) {
            const int bid = block_tables[kv_base * block_table_stride + (t >> 4)];
            return (bid >= 0) ? ((bid << 4) + (t & 15)) : -1;
          }
          return kv_base + (is_sliding ? (t % kv_ring_cap) : t);
        },
        [&](int c) -> bool {
          const int t = t0 + c;
          return vq_lo && (t < cta_hist_end) && (t >= min_p_lo) && (t <= pos_lo);
        },
        [&](int c) -> bool {
          const int t = t0 + c;
          return vq_hi && (t < cta_hist_end) && (t >= min_p_hi) && (t <= pos_hi);
        },
        all_in_win);
  }

  if (sp == 0) {
    run_kv_tile(
        [&](int j) -> int { return (j < m_cnt) ? sm.s_slot[j] : -1; },
        [&](int j) -> bool {
          if (!vq_lo || j >= m_cnt) return false;
          const bool vis = tree_mask ? (((mask_lo >> j) & 1u) != 0u) : (j <= qm_lo);
          return vis && (sm.s_pos[j] >= min_p_lo);
        },
        [&](int j) -> bool {
          if (!vq_hi || j >= m_cnt) return false;
          const bool vis = tree_mask ? (((mask_hi >> j) & 1u) != 0u) : (j <= qm_hi);
          return vis && (sm.s_pos[j] >= min_p_hi);
        },
        false);
  }

  if constexpr (!FAST_F16_ACC) axd_pdl_launch_dependents();

  if (n_splits == 1) {
    const float inv_l_lo = (row_l_lo > 0.0f) ? (1.0f / row_l_lo) : 0.0f;
    const float inv_l_hi = (row_l_hi > 0.0f) ? (1.0f / row_l_hi) : 0.0f;
    if (vq_lo) {
      const int q_h = hkv * gqa + (fq_lo - qm_lo * gqa);
      float* out_lo = attn_out + (static_cast<size_t>(m0 + qm_lo) * n_head + q_h) * kD;
#pragma unroll
      for (int d8 = 0; d8 < 16; ++d8) {
        *reinterpret_cast<float2*>(out_lo + d8 * 8 + 2 * t_id) =
            make_float2(o_acc[d8][0] * inv_l_lo, o_acc[d8][1] * inv_l_lo);
      }
    }
    if (vq_hi) {
      const int q_h = hkv * gqa + (fq_hi - qm_hi * gqa);
      float* out_hi = attn_out + (static_cast<size_t>(m0 + qm_hi) * n_head + q_h) * kD;
#pragma unroll
      for (int d8 = 0; d8 < 16; ++d8) {
        *reinterpret_cast<float2*>(out_hi + d8 * 8 + 2 * t_id) =
            make_float2(o_acc[d8][2] * inv_l_hi, o_acc[d8][3] * inv_l_hi);
      }
    }
  } else {
    if (vq_lo) {
      const int q_h = hkv * gqa + (fq_lo - qm_lo * gqa);
      const size_t ml_idx = static_cast<size_t>((m0 + qm_lo) * n_head + q_h) * n_splits + sp;
      float* out_lo = part_o + ml_idx * kD;
#pragma unroll
      for (int d8 = 0; d8 < 16; ++d8) {
        *reinterpret_cast<float2*>(out_lo + d8 * 8 + 2 * t_id) = make_float2(o_acc[d8][0], o_acc[d8][1]);
      }
      if (t_id == 0) { part_m[ml_idx] = (row_m_lo > -1e29f) ? (row_m_lo * kLn2) : -1e30f; part_l[ml_idx] = row_l_lo; }
    }
    if (vq_hi) {
      const int q_h = hkv * gqa + (fq_hi - qm_hi * gqa);
      const size_t ml_idx = static_cast<size_t>((m0 + qm_hi) * n_head + q_h) * n_splits + sp;
      float* out_hi = part_o + ml_idx * kD;
#pragma unroll
      for (int d8 = 0; d8 < 16; ++d8) {
        *reinterpret_cast<float2*>(out_hi + d8 * 8 + 2 * t_id) = make_float2(o_acc[d8][2], o_acc[d8][3]);
      }
      if (t_id == 0) { part_m[ml_idx] = (row_m_hi > -1e29f) ? (row_m_hi * kLn2) : -1e30f; part_l[ml_idx] = row_l_hi; }
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)seqs; (void)n_seqs; (void)tiles_per_seq;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap; (void)is_sliding;
  (void)sliding_window; (void)kv_ring_cap; (void)positions; (void)kv_slots; (void)tree_mask;
  (void)attn_out; (void)k_scale_cache; (void)v_scale_cache; (void)n_splits;
  (void)part_o; (void)part_m; (void)part_l;
#endif
}

template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256) k_flash_batch_generic(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    const BatchSeqDesc* __restrict__ seqs,
    const int32_t* __restrict__ tok_seq_id,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ block_tables = nullptr,
    int block_table_stride = 0) {
  constexpr int kWarps = 8;
  __shared__ float s_q[512];
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ float s_out[kWarps][512];

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;

  const BatchSeqDesc sd = seqs[tok_seq_id[m]];
  const int m_local = m - sd.tok_offset;
  const float* q_src = q + (static_cast<size_t>(m) * n_head + h) * head_dim;
  for (int d = tid; d < head_dim; d += 256) s_q[d] = q_src[d];
  __syncthreads();

  const int pos_m = positions ? positions[m] : (sd.prefix_len + m_local);
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(sd.prefix_len, pos_m + 1);
  const int n_per_lane = (head_dim + 31) >> 5;

  float o_acc[16] = {};
  float m_max = -1e30f;
  float l_sum = 0.0f;

  auto attend_slot = [&](int slot) {
    const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
    const size_t elem_off = head_idx * head_dim;
    float dot = 0.0f;
    if constexpr (KV_INT8) {
      const int8_t* kh = static_cast<const int8_t*>(k_cache_raw) + elem_off;
      const int8_t* vh = static_cast<const int8_t*>(v_cache_raw) + elem_off;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        if (d < head_dim) dot += s_q[d] * static_cast<float>(kh[d]);
      }
      dot = warp_reduce_sum(dot) * (__half2float(k_scale_cache[head_idx]) * attn_scale);
      if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
      const float m_new = fmaxf(m_max, dot);
      const float alpha = expf(m_max - m_new);
      const float beta = expf(dot - m_new);
      const float beta_vs = beta * __half2float(v_scale_cache[head_idx]);
      l_sum = l_sum * alpha + beta;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        if (d < head_dim) o_acc[u] = o_acc[u] * alpha + beta_vs * static_cast<float>(vh[d]);
      }
      m_max = m_new;
    } else {
      const __half* kh = static_cast<const __half*>(k_cache_raw) + elem_off;
      const __half* vh = static_cast<const __half*>(v_cache_raw) + elem_off;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        if (d < head_dim) dot += s_q[d] * __half2float(kh[d]);
      }
      dot = warp_reduce_sum(dot) * attn_scale;
      if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
      const float m_new = fmaxf(m_max, dot);
      const float alpha = expf(m_max - m_new);
      const float beta = expf(dot - m_new);
      l_sum = l_sum * alpha + beta;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        if (d < head_dim) o_acc[u] = o_acc[u] * alpha + beta * __half2float(vh[d]);
      }
      m_max = m_new;
    }
  };

  for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
    int slot = sd.kv_base + (is_sliding ? (t % kv_ring_cap) : t);
    if (block_table_stride > 0 && block_tables != nullptr) {
      const int bid = block_tables[sd.kv_base * block_table_stride + (t >> 4)];
      if (bid < 0) continue;
      slot = (bid << 4) + (t & 15);
    }
    attend_slot(slot);
  }
  const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
  for (int j = warp; j < sd.tok_count; j += kWarps) {
    const bool visible = tree_mask ? (((mask_m >> j) & 1u) != 0u) : (j <= m_local);
    const int pos_j = positions ? positions[sd.tok_offset + j] : (sd.prefix_len + j);
    if (visible && pos_j >= min_pos) {
      int slot;
      if (kv_slots != nullptr) {
        slot = kv_slots[sd.tok_offset + j];
      } else if (block_table_stride > 0 && block_tables != nullptr) {
        const int bid = block_tables[sd.kv_base * block_table_stride + (pos_j >> 4)];
        if (bid < 0) continue;
        slot = (bid << 4) + (pos_j & 15);
      } else {
        slot = sd.kv_base + (is_sliding ? (pos_j % kv_ring_cap) : pos_j);
      }
      attend_slot(slot);
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
  for (int u = 0; u < n_per_lane; ++u) {
    const int d = u * 32 + lane;
    if (d < head_dim) s_out[warp][d] = o_acc[u];
  }
  __syncthreads();

  if (warp == 0) {
    float g_max = -1e30f;
    for (int w = 0; w < kWarps; ++w) {
      if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
    }
    float g_sum = 0.0f;
    float w_scale[kWarps];
    for (int w = 0; w < kWarps; ++w) {
      w_scale[w] = (s_sum[w] > 0.0f) ? expf(s_max[w] - g_max) : 0.0f;
      g_sum += s_sum[w] * w_scale[w];
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float* dst = attn_out + (static_cast<size_t>(m) * n_head + h) * head_dim;
    for (int u = 0; u < n_per_lane; ++u) {
      const int d = u * 32 + lane;
      if (d < head_dim) {
        float val = 0.0f;
        for (int w = 0; w < kWarps; ++w) val += s_out[w][d] * w_scale[w];
        dst[d] = val * inv_sum;
      }
    }
  }
}

// ---- 3f. Ampere sm_80/sm_86 Tensor-Core Batched Multi-Sequence Causal Prefill (`head_dim == 128`, ANY `max_seq_toks`!) ----
// Packs multiple concurrent prefilling sequences into ONE single `mma.m16n8k16` FlashAttention launch with
// 2-stage double-buffered K/V prefetch, full-rate `mma.f16` on `sm_86`, and Contiguous OR Dynamic Paged KV!
template <bool KV_INT8 = false, bool FAST_F16_ACC = false>
static __global__ void __launch_bounds__(256, 2) k_flash_batch_prefill_m16n8k16_d128_sm86(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    const BatchSeqDesc* __restrict__ seqs,
    int n_seqs, int tiles_per_seq,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ block_tables = nullptr,
    int block_table_stride = 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  static constexpr int kBQ = 128;
  static constexpr int kBK = 32;
  static constexpr int kD = 128;
  static constexpr float kLog2e = 1.4426950408889634f;
  static constexpr bool kFastF16Acc = FAST_F16_ACC;

  __shared__ FlashPrefillSm86D128Smem sm;

  const int hkv = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  const int seq_id = by / tiles_per_seq;
  const int tile_in_seq = by - seq_id * tiles_per_seq;
  if (seq_id >= n_seqs) return;

  const BatchSeqDesc sd = seqs[seq_id];
  const int m0 = sd.tok_offset;
  const int m_cnt = sd.tok_count;
  const int kv_base = sd.kv_base;
  const int prefix_len = sd.prefix_len;
  const int gqa = n_head / n_head_kv;
  const int total_q = m_cnt * gqa;
  const int base_flat_q = tile_in_seq * kBQ;
  if (m_cnt <= 0 || base_flat_q >= total_q) return;

  const int32_t* seq_bt = (block_table_stride > 0 && block_tables != nullptr)
                              ? (block_tables + static_cast<size_t>(kv_base) * block_table_stride)
                              : nullptr;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const bool no_softcap = (softcap <= 0.0f);
  const float q_scale = kFastF16Acc ? (no_softcap ? (attn_scale * kLog2e) : attn_scale) : 1.0f;

  for (int idx = tid; idx < kBQ * (kD / 8); idx += 256) {
    const int rq = idx >> 4;
    const int c8 = idx & 15;
    const int d8 = c8 << 3;
    const int flat_q = base_flat_q + rq;
    uint4 dst_u4 = make_uint4(0u, 0u, 0u, 0u);
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float* qsrc = q + (static_cast<size_t>(m0 + q_m) * n_head + q_h) * kD + d8;
      const float4 qv0 = __ldg(reinterpret_cast<const float4*>(qsrc));
      const float4 qv1 = __ldg(reinterpret_cast<const float4*>(qsrc + 4));
      const __half2 h0 = __floats2half2_rn(qv0.x * q_scale, qv0.y * q_scale);
      const __half2 h1 = __floats2half2_rn(qv0.z * q_scale, qv0.w * q_scale);
      const __half2 h2 = __floats2half2_rn(qv1.x * q_scale, qv1.y * q_scale);
      const __half2 h3 = __floats2half2_rn(qv1.z * q_scale, qv1.w * q_scale);
      dst_u4.x = *reinterpret_cast<const uint32_t*>(&h0);
      dst_u4.y = *reinterpret_cast<const uint32_t*>(&h1);
      dst_u4.z = *reinterpret_cast<const uint32_t*>(&h2);
      dst_u4.w = *reinterpret_cast<const uint32_t*>(&h3);
    }
    *reinterpret_cast<uint4*>(sm.q + fa86_a128_16B(rq, c8)) = dst_u4;
  }

  const int first_pos = prefix_len + (base_flat_q / gqa);
  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int last_pos = prefix_len + (last_flat_q / gqa);
  const int cta_t_start = is_sliding ? max(0, first_pos - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + m_cnt, last_pos + 1);
  const int cta_full_min_t = is_sliding ? max(0, last_pos - sliding_window + 1) : 0;
  const int warp_flat_base = base_flat_q + warp * 16;
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);

  const int fq_lo = warp_flat_base + g_id;
  const int fq_hi = fq_lo + 8;
  const bool vq_lo = (fq_lo < total_q);
  const bool vq_hi = (fq_hi < total_q);

  float o_acc[16][4];
#pragma unroll
  for (int d8 = 0; d8 < 16; ++d8) {
    o_acc[d8][0] = 0.0f; o_acc[d8][1] = 0.0f; o_acc[d8][2] = 0.0f; o_acc[d8][3] = 0.0f;
  }
  float row_m_lo = -1e30f, row_l_lo = 0.0f;
  float row_m_hi = -1e30f, row_l_hi = 0.0f;

  const int t_begin = (cta_t_start / kBK) * kBK;
  const int kv_c8 = tid & 15;
  const int kv_d8 = kv_c8 << 3;
  const int qr_lane = warp * 16 + (lane & 15);
  const int q_hi_c8 = lane >> 4;
  const int kb_lane_r = ((lane >> 4) << 3) + (lane & 7);
  const int kb_hi_c8 = (lane >> 3) & 1;

  struct RawKvI8 { uint2 r[2]; __half s[2]; };
  auto issue_kv_i8 = [&](int t_tile, const void* raw_ptr, const __half* sc_ptr, RawKvI8& dst) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int t = t_tile + (tid >> 4) + u * 16;
      if (t < cta_t_end) {
        int slot = 0;
        if (seq_bt) {
          const int bid = seq_bt[t >> 4];
          if (bid < 0) {
            dst.s[u] = __float2half_rn(0.0f);
            dst.r[u] = make_uint2(0u, 0u);
            continue;
          }
          slot = (bid << 4) + (t & 15);
        } else {
          slot = kv_base + (is_sliding ? (t % kv_ring_cap) : t);
        }
        const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
        const size_t elem_off = head_idx * kD + kv_d8;
        dst.s[u] = __ldg(&sc_ptr[head_idx]);
        dst.r[u] = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(raw_ptr) + elem_off));
      }
    }
  };
  auto store_kv_i8 = [&](int stage, int t_tile, const RawKvI8& src) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int k = (tid >> 4) + u * 16;
      const int t = t_tile + k;
      const uint4 kv4 = (t < cta_t_end) ? int8x8_to_half8_scaled(src.r[u], __half2half2(src.s[u]))
                                        : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(sm.kv[stage] + fa86_a128_16B(k, kv_c8)) = kv4;
    }
  };
  auto issue_kv_f16_async = [&](int stage, int t_tile, const void* raw_ptr) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int k = (tid >> 4) + u * 16;
      const int t = t_tile + k;
      const int bid = (t < cta_t_end && seq_bt) ? seq_bt[t >> 4] : 0;
      const bool valid = (t < cta_t_end) && (!seq_bt || bid >= 0);
      const int slot = valid ? (seq_bt ? ((bid << 4) + (t & 15)) : (kv_base + (is_sliding ? (t % kv_ring_cap) : t))) : 0;
      const size_t elem_off = (static_cast<size_t>(slot) * n_head_kv + hkv) * kD + kv_d8;
      const uint4* src_ptr = reinterpret_cast<const uint4*>(static_cast<const __half*>(raw_ptr) + elem_off);
      vx::gpu::cp_async_ca_16B_pred(sm.kv[stage] + fa86_a128_16B(k, kv_c8), src_ptr, valid);
    }
    vx::gpu::cp_async_commit();
  };

  if (t_begin < cta_t_end) {
    if constexpr (KV_INT8) {
      RawKvI8 k0;
      issue_kv_i8(t_begin, k_cache_raw, k_scale_cache, k0);
      store_kv_i8(0, t_begin, k0);
    } else {
      issue_kv_f16_async(0, t_begin, k_cache_raw);
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();
  }

  for (int t0 = t_begin; t0 < cta_t_end; t0 += kBK) {
    RawKvI8 v_raw;
    if constexpr (KV_INT8) {
      issue_kv_i8(t0, v_cache_raw, v_scale_cache, v_raw);
    } else {
      issue_kv_f16_async(1, t0, v_cache_raw);
    }

    float s_acc[4][4];
    if constexpr (kFastF16Acc) {
      uint32_t sh[4][2] = {};
#pragma unroll
      for (int k16 = 0; k16 < 8; ++k16) {
        uint32_t qa[4];
        const int c8_e = 2 * k16;
        vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa86_a128_16B(qr_lane, c8_e + q_hi_c8));
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
          uint32_t kb[4];
          const int kr = kp * 16 + kb_lane_r;
          vx::gpu::ldmatrix_m8n8_x4_b16(kb, sm.kv[0] + fa86_a128_16B(kr, c8_e + kb_hi_c8));
          const int n0 = kp * 2, n1 = n0 + 1;
          vx::gpu::mma_m16n8k16_f16_f16(sh[n0][0], sh[n0][1], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
          vx::gpu::mma_m16n8k16_f16_f16(sh[n1][0], sh[n1][1], qa[0], qa[1], qa[2], qa[3], kb[2], kb[3]);
        }
      }
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sh[n][0]));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&sh[n][1]));
        s_acc[n][0] = f01.x; s_acc[n][1] = f01.y; s_acc[n][2] = f23.x; s_acc[n][3] = f23.y;
      }
    } else {
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        s_acc[n][0] = 0.0f; s_acc[n][1] = 0.0f; s_acc[n][2] = 0.0f; s_acc[n][3] = 0.0f;
      }
#pragma unroll
      for (int k16 = 0; k16 < 8; ++k16) {
        uint32_t qa[4];
        const int c8_e = 2 * k16;
        vx::gpu::ldmatrix_m8n8_x4_b16(qa, sm.q + fa86_a128_16B(qr_lane, c8_e + q_hi_c8));
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
          uint32_t kb[4];
          const int kr = kp * 16 + kb_lane_r;
          vx::gpu::ldmatrix_m8n8_x4_b16(kb, sm.kv[0] + fa86_a128_16B(kr, c8_e + kb_hi_c8));
          const int n0 = kp * 2, n1 = n0 + 1;
          vx::gpu::mma_m16n8k16_f32_f16(s_acc[n0][0], s_acc[n0][1], s_acc[n0][2], s_acc[n0][3],
                                        qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
          vx::gpu::mma_m16n8k16_f32_f16(s_acc[n1][0], s_acc[n1][1], s_acc[n1][2], s_acc[n1][3],
                                        qa[0], qa[1], qa[2], qa[3], kb[2], kb[3]);
        }
      }
    }

    if constexpr (KV_INT8) {
      store_kv_i8(1, t0, v_raw);
    }

    const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) && (t0 + kBK <= first_pos) && all_valid_warp;
    const float sc_log2 = attn_scale * kLog2e;
    (void)sc_log2;
    float lma = -1e30f;
    float lmb = -1e30f;
    if (all_in_win) {
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        if constexpr (!kFastF16Acc) {
          s_acc[n][0] *= sc_log2; s_acc[n][1] *= sc_log2;
          s_acc[n][2] *= sc_log2; s_acc[n][3] *= sc_log2;
        }
        lma = fmaxf(lma, fmaxf(s_acc[n][0], s_acc[n][1]));
        lmb = fmaxf(lmb, fmaxf(s_acc[n][2], s_acc[n][3]));
      }
    } else {
      const int pos_lo = vq_lo ? (prefix_len + (fq_lo / gqa)) : -1;
      const int pos_hi = vq_hi ? (prefix_len + (fq_hi / gqa)) : -1;
      const int min_p_lo = is_sliding ? max(0, pos_lo - sliding_window + 1) : 0;
      const int min_p_hi = is_sliding ? max(0, pos_hi - sliding_window + 1) : 0;
      auto eval_s = [&](float raw_s) -> float {
        if constexpr (kFastF16Acc) {
          return no_softcap ? raw_s : (softcap * tanhf(raw_s / softcap) * kLog2e);
        } else {
          if (no_softcap) return raw_s * sc_log2;
          return softcap * tanhf((raw_s * attn_scale) / softcap) * kLog2e;
        }
      };
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int tc0 = t0 + n * 8 + 2 * t_id;
        const int tc1 = tc0 + 1;
        if (vq_lo && tc0 < cta_t_end && tc0 >= min_p_lo && tc0 <= pos_lo) {
          const float v = eval_s(s_acc[n][0]); s_acc[n][0] = v; lma = fmaxf(lma, v);
        } else { s_acc[n][0] = -1e30f; }
        if (vq_lo && tc1 < cta_t_end && tc1 >= min_p_lo && tc1 <= pos_lo) {
          const float v = eval_s(s_acc[n][1]); s_acc[n][1] = v; lma = fmaxf(lma, v);
        } else { s_acc[n][1] = -1e30f; }
        if (vq_hi && tc0 < cta_t_end && tc0 >= min_p_hi && tc0 <= pos_hi) {
          const float v = eval_s(s_acc[n][2]); s_acc[n][2] = v; lmb = fmaxf(lmb, v);
        } else { s_acc[n][2] = -1e30f; }
        if (vq_hi && tc1 < cta_t_end && tc1 >= min_p_hi && tc1 <= pos_hi) {
          const float v = eval_s(s_acc[n][3]); s_acc[n][3] = v; lmb = fmaxf(lmb, v);
        } else { s_acc[n][3] = -1e30f; }
      }
    }

    lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 1));
    lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 2));
    lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 1));
    lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 2));

    const float new_m_lo = fmaxf(row_m_lo, lma);
    const float new_m_hi = fmaxf(row_m_hi, lmb);
    const float alpha_lo = (new_m_lo > row_m_lo && row_l_lo > 0.0f) ? exp2f(row_m_lo - new_m_lo) : 1.0f;
    const float alpha_hi = (new_m_hi > row_m_hi && row_l_hi > 0.0f) ? exp2f(row_m_hi - new_m_hi) : 1.0f;
    if (alpha_lo != 1.0f || alpha_hi != 1.0f) {
#pragma unroll
      for (int d8 = 0; d8 < 16; ++d8) {
        o_acc[d8][0] *= alpha_lo; o_acc[d8][1] *= alpha_lo;
        o_acc[d8][2] *= alpha_hi; o_acc[d8][3] *= alpha_hi;
      }
    }

    float pa_sum = 0.0f, pb_sum = 0.0f;
    uint32_t p_a[2][4];
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const int n0 = 2 * kh, n1 = n0 + 1;
      float p00, p01, p02, p03, p10, p11, p12, p13;
      if (all_in_win) {
        p00 = exp2f(s_acc[n0][0] - new_m_lo); p01 = exp2f(s_acc[n0][1] - new_m_lo);
        p02 = exp2f(s_acc[n0][2] - new_m_hi); p03 = exp2f(s_acc[n0][3] - new_m_hi);
        p10 = exp2f(s_acc[n1][0] - new_m_lo); p11 = exp2f(s_acc[n1][1] - new_m_lo);
        p12 = exp2f(s_acc[n1][2] - new_m_hi); p13 = exp2f(s_acc[n1][3] - new_m_hi);
      } else {
        p00 = (s_acc[n0][0] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n0][0] - new_m_lo) : 0.0f;
        p01 = (s_acc[n0][1] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n0][1] - new_m_lo) : 0.0f;
        p02 = (s_acc[n0][2] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n0][2] - new_m_hi) : 0.0f;
        p03 = (s_acc[n0][3] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n0][3] - new_m_hi) : 0.0f;
        p10 = (s_acc[n1][0] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n1][0] - new_m_lo) : 0.0f;
        p11 = (s_acc[n1][1] > -1e29f && new_m_lo > -1e29f) ? exp2f(s_acc[n1][1] - new_m_lo) : 0.0f;
        p12 = (s_acc[n1][2] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n1][2] - new_m_hi) : 0.0f;
        p13 = (s_acc[n1][3] > -1e29f && new_m_hi > -1e29f) ? exp2f(s_acc[n1][3] - new_m_hi) : 0.0f;
      }
      pa_sum += (p00 + p01) + (p10 + p11);
      pb_sum += (p02 + p03) + (p12 + p13);
      const __half2 h0 = __floats2half2_rn(p00, p01);
      const __half2 h1 = __floats2half2_rn(p02, p03);
      const __half2 h2 = __floats2half2_rn(p10, p11);
      const __half2 h3 = __floats2half2_rn(p12, p13);
      p_a[kh][0] = *reinterpret_cast<const uint32_t*>(&h0);
      p_a[kh][1] = *reinterpret_cast<const uint32_t*>(&h1);
      p_a[kh][2] = *reinterpret_cast<const uint32_t*>(&h2);
      p_a[kh][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }
    pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 1);
    pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 2);
    pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 1);
    pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 2);
    row_m_lo = new_m_lo; row_l_lo = row_l_lo * alpha_lo + pa_sum;
    row_m_hi = new_m_hi; row_l_hi = row_l_hi * alpha_hi + pb_sum;

    if constexpr (!KV_INT8) {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();

    const bool has_next = (t0 + kBK < cta_t_end);
    RawKvI8 k_raw;
    if (has_next) {
      if constexpr (KV_INT8) {
        issue_kv_i8(t0 + kBK, k_cache_raw, k_scale_cache, k_raw);
      } else {
        issue_kv_f16_async(0, t0 + kBK, k_cache_raw);
      }
    }

    if constexpr (kFastF16Acc) {
#pragma unroll
      for (int d16 = 0; d16 < 8; ++d16) {
        const int vc = 2 * d16 + q_hi_c8;
        uint32_t vb[4];
        uint32_t t0_0 = 0u, t0_1 = 0u, t1_0 = 0u, t1_1 = 0u;
        vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv[1] + fa86_a128_16B(lane & 15, vc));
        vx::gpu::mma_m16n8k16_f16_f16(t0_0, t0_1, p_a[0][0], p_a[0][1], p_a[0][2], p_a[0][3], vb[0], vb[1]);
        vx::gpu::mma_m16n8k16_f16_f16(t1_0, t1_1, p_a[0][0], p_a[0][1], p_a[0][2], p_a[0][3], vb[2], vb[3]);
        vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv[1] + fa86_a128_16B(16 + (lane & 15), vc));
        vx::gpu::mma_m16n8k16_f16_f16(t0_0, t0_1, p_a[1][0], p_a[1][1], p_a[1][2], p_a[1][3], vb[0], vb[1]);
        vx::gpu::mma_m16n8k16_f16_f16(t1_0, t1_1, p_a[1][0], p_a[1][1], p_a[1][2], p_a[1][3], vb[2], vb[3]);
        const int d8_0 = 2 * d16, d8_1 = d8_0 + 1;
        const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&t0_0));
        const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&t0_1));
        const float2 b01 = __half22float2(*reinterpret_cast<const __half2*>(&t1_0));
        const float2 b23 = __half22float2(*reinterpret_cast<const __half2*>(&t1_1));
        o_acc[d8_0][0] += a01.x; o_acc[d8_0][1] += a01.y; o_acc[d8_0][2] += a23.x; o_acc[d8_0][3] += a23.y;
        o_acc[d8_1][0] += b01.x; o_acc[d8_1][1] += b01.y; o_acc[d8_1][2] += b23.x; o_acc[d8_1][3] += b23.y;
      }
    } else {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const int vr = kh * 16 + (lane & 15);
#pragma unroll
        for (int d16 = 0; d16 < 8; ++d16) {
          uint32_t vb[4];
          const int vc = 2 * d16 + q_hi_c8;
          vx::gpu::ldmatrix_m8n8_x4_trans_b16(vb, sm.kv[1] + fa86_a128_16B(vr, vc));
          const int d8_0 = 2 * d16, d8_1 = d8_0 + 1;
          vx::gpu::mma_m16n8k16_f32_f16(o_acc[d8_0][0], o_acc[d8_0][1], o_acc[d8_0][2], o_acc[d8_0][3],
                                        p_a[kh][0], p_a[kh][1], p_a[kh][2], p_a[kh][3], vb[0], vb[1]);
          vx::gpu::mma_m16n8k16_f32_f16(o_acc[d8_1][0], o_acc[d8_1][1], o_acc[d8_1][2], o_acc[d8_1][3],
                                        p_a[kh][0], p_a[kh][1], p_a[kh][2], p_a[kh][3], vb[2], vb[3]);
        }
      }
    }

    if (has_next) {
      if constexpr (KV_INT8) {
        store_kv_i8(0, t0 + kBK, k_raw);
      } else {
        vx::gpu::cp_async_wait<0>();
      }
      __syncthreads();
    }
  }

  const float inv_l_lo = (row_l_lo > 0.0f) ? (1.0f / row_l_lo) : 0.0f;
  const float inv_l_hi = (row_l_hi > 0.0f) ? (1.0f / row_l_hi) : 0.0f;
  if (vq_lo) {
    const int q_m = fq_lo / gqa;
    const int q_h = hkv * gqa + (fq_lo - q_m * gqa);
    float* out_lo = attn_out + (static_cast<size_t>(m0 + q_m) * n_head + q_h) * kD;
#pragma unroll
    for (int d8 = 0; d8 < 16; ++d8) {
      *reinterpret_cast<float2*>(out_lo + d8 * 8 + 2 * t_id) =
          make_float2(o_acc[d8][0] * inv_l_lo, o_acc[d8][1] * inv_l_lo);
    }
  }
  if (vq_hi) {
    const int q_m = fq_hi / gqa;
    const int q_h = hkv * gqa + (fq_hi - q_m * gqa);
    float* out_hi = attn_out + (static_cast<size_t>(m0 + q_m) * n_head + q_h) * kD;
#pragma unroll
    for (int d8 = 0; d8 < 16; ++d8) {
      *reinterpret_cast<float2*>(out_hi + d8 * 8 + 2 * t_id) =
          make_float2(o_acc[d8][2] * inv_l_hi, o_acc[d8][3] * inv_l_hi);
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)seqs; (void)n_seqs; (void)tiles_per_seq;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap; (void)is_sliding;
  (void)sliding_window; (void)kv_ring_cap; (void)attn_out; (void)k_scale_cache; (void)v_scale_cache;
  (void)block_tables; (void)block_table_stride;
#endif
}

inline int compute_flash_batch_splits(int total_M, int n_seqs, int max_seq_toks, int max_prefix_len,
                                      int n_head, int n_head_kv, int head_dim,
                                      bool is_sliding, int sliding_window,
                                      bool has_tree_mask = false) {
  const AxdGpuDevInfo ginfo = axd_current_gpu_info();
  const int cached_cc_full = ginfo.cc_major * 10 + ginfo.cc_minor;
  const int cached_sms = ginfo.sms;
  const int cached_max_smem = ginfo.max_smem;
#if defined(CX_ARCH_PACK_HOPPER)
  if (!has_tree_mask && cached_cc_full == 90 && head_dim == 128 &&
      n_seqs >= 1 && max_seq_toks == 1 && n_head_kv > 0 && (n_head % n_head_kv == 0)) {
    const int dev = vx::gpu::current_device_ordinal();
    const int hs = vx::arch::hopper::hopper_compute_paged_decode_gqa_splits(
        dev, /*is_batched=*/true, /*has_device_prefix_len=*/false,
        n_seqs, max_prefix_len, n_head, n_head_kv, is_sliding, sliding_window);
    if (hs > 0) return hs;
  }
#else
  (void)has_tree_mask;
#endif
  const bool d_ok = (head_dim == 128) ||
                    (head_dim == 256 && cached_max_smem >= static_cast<int>(sizeof(FlashSpecSm86D256Smem))) ||
                    (head_dim == 512 && cached_max_smem >= static_cast<int>(sizeof(FlashSpecSm75D512Smem)));
  if (!(cached_cc_full >= 75 && d_ok && n_seqs >= 1 && max_seq_toks >= 1 && max_seq_toks <= 32 &&
        n_head_kv > 0 && (n_head % n_head_kv == 0))) {
    return 1;
  }
  const int gqa = n_head / n_head_kv;
  const int kBQ = (head_dim == 512) ? 32 : 64;
  const int tiles_per_seq = (max_seq_toks * gqa + kBQ - 1) / kBQ;
  const int base_ctas = n_head_kv * n_seqs * tiles_per_seq;
  size_t max_elems = 0, max_ml = 0;
  get_flash_spec_caps(max_elems, max_ml);
  const int cap_s = flash_spec_cap_splits(total_M * n_head, head_dim, max_elems, max_ml);
  if (cap_s > 1 && base_ctas < 2 * cached_sms &&
      (max_prefix_len >= 256 || (cached_sms >= 64 && max_prefix_len >= 64 && base_ctas < cached_sms))) {
    const int bucket_ctx = (max_prefix_len < 128)  ? 64
                         : (max_prefix_len < 256)  ? 128
                         : (max_prefix_len < 512)  ? 256
                         : (max_prefix_len < 1024) ? 512
                         : (max_prefix_len < 2048) ? 1024
                         : (max_prefix_len < 4096) ? 2048
                                                   : 4096;
    int want_s = axd::spec::compute_paged_attn_splits(
        cached_sms, total_M, n_head_kv, is_sliding && sliding_window > 0 ? std::min(bucket_ctx, sliding_window) : bucket_ctx);
    want_s = std::max(want_s, (2 * cached_sms) / std::max(1, base_ctas));
    if (is_sliding && sliding_window > 0) {
      want_s = std::min(want_s, std::max(1, (sliding_window + 127) / 128));
    }
    want_s = std::min(want_s, std::max(1, bucket_ctx / 32));
    return std::clamp(want_s, 1, cap_s);
  }
  return 1;
}

template <bool KV_INT8 = false>
inline void launch_flash_attention_batch(
    cudaStream_t stream,
    const float* d_q,
    const void* d_k_cache,
    const void* d_v_cache,
    int total_M,
    const BatchSeqDesc* d_seqs,
    const int32_t* d_tok_seq_id,
    int n_seqs,
    int max_seq_toks,
    int max_prefix_len,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* d_positions,
    const int32_t* d_kv_slots,
    const uint32_t* d_tree_mask,
    float* d_attn_out,
    const __half* d_k_scale = nullptr,
    const __half* d_v_scale = nullptr,
    FlashSpecDeferCombine* defer_combine = nullptr,
    const int32_t* d_block_tables = nullptr,
    int block_table_stride = 0,
    const BatchSeqDesc* h_seqs = nullptr) {
  if (defer_combine) *defer_combine = FlashSpecDeferCombine{};
  const AxdGpuDevInfo ginfo = axd_current_gpu_info(nullptr, stream);
  const int cached_cc = ginfo.cc_major;
  const int cached_cc_full = ginfo.cc_major * 10 + ginfo.cc_minor;
  const int cached_max_smem = ginfo.max_smem;
  const bool fast_f16 = ginfo.acc_f32_halved;
  // 0-sm70) Volta sm_70 Batched Multi-Sequence Causal Prefill (`max_seq_toks >= 16`, `tree_mask == nullptr`):
  // Dispatch each sequence in `h_seqs` through Volta native `HMMA.884` `k_flash_prefill_m8n8k4_d128_sm70` /
  // `k_flash_prefill_wmma_gqa` instead of falling through to 1-token-per-block scalar `k_flash_tree_attention`.
  if (cached_cc_full == 70 && d_tree_mask == nullptr && n_seqs >= 1 && max_seq_toks >= 16 &&
      h_seqs != nullptr && n_head_kv > 0 && (n_head % n_head_kv == 0) && (head_dim % 16 == 0)) {
    bool all_ok = true;
    for (int s = 0; s < n_seqs; ++s) {
      const BatchSeqDesc& sd = h_seqs[s];
      if (sd.tok_count <= 0 || sd.tok_offset < 0 || sd.tok_offset + sd.tok_count > total_M ||
          sd.prefix_len < 0 || sd.kv_base < 0) {
        all_ok = false;
        break;
      }
    }
    if (all_ok) {
      const bool paged_kv = (d_block_tables != nullptr && block_table_stride > 0);
      for (int s = 0; s < n_seqs; ++s) {
        const BatchSeqDesc& sd = h_seqs[s];
        const size_t q_off = static_cast<size_t>(sd.tok_offset) * static_cast<size_t>(n_head) *
                             static_cast<size_t>(head_dim);
        const void* seq_k = d_k_cache;
        const void* seq_v = d_v_cache;
        const __half* seq_ks = KV_INT8 ? d_k_scale : nullptr;
        const __half* seq_vs = KV_INT8 ? d_v_scale : nullptr;
        const int32_t* seq_bt = nullptr;
        if (paged_kv) {
          seq_bt = d_block_tables + static_cast<size_t>(sd.kv_base) * static_cast<size_t>(block_table_stride);
        } else {
          const size_t kv_head_off = static_cast<size_t>(sd.kv_base) * static_cast<size_t>(n_head_kv);
          if constexpr (KV_INT8) {
            seq_k = static_cast<const int8_t*>(d_k_cache) + kv_head_off * static_cast<size_t>(head_dim);
            seq_v = static_cast<const int8_t*>(d_v_cache) + kv_head_off * static_cast<size_t>(head_dim);
            seq_ks = d_k_scale + kv_head_off;
            seq_vs = d_v_scale + kv_head_off;
          } else {
            seq_k = static_cast<const __half*>(d_k_cache) + kv_head_off * static_cast<size_t>(head_dim);
            seq_v = static_cast<const __half*>(d_v_cache) + kv_head_off * static_cast<size_t>(head_dim);
          }
        }
        launch_flash_attention<KV_INT8>(
            stream, d_q + q_off, seq_k, seq_v,
            sd.tok_count, sd.prefix_len, n_head, n_head_kv, head_dim,
            attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_positions ? (d_positions + sd.tok_offset) : nullptr,
            /*d_kv_slots=*/nullptr, /*d_tree_mask=*/nullptr,
            d_attn_out + q_off, seq_ks, seq_vs, /*d_prefix_len_ptr=*/nullptr,
            /*defer_combine=*/nullptr, seq_bt, /*d_vision_block_id=*/nullptr);
      }
      return;
    }
  }
  // 1) Batched Multi-Sequence Causal Prefill fast paths (`max_seq_toks > 32`, `tree_mask == nullptr`, D=128/256/512)!
  if (cached_cc_full >= 75 && d_tree_mask == nullptr && n_seqs >= 1 && max_seq_toks > 32 &&
      n_head_kv > 0 && (n_head % n_head_kv == 0)) {
    const int gqa = n_head / n_head_kv;
    if (head_dim == 128) {
#if defined(CX_ARCH_PACK_HOPPER)
      if (cached_cc_full == 90 && !is_sliding && max_seq_toks >= 256 && h_seqs != nullptr) {
        bool all_eligible = true;
        for (int s = 0; s < n_seqs; ++s) {
          const BatchSeqDesc& sd = h_seqs[s];
          if (sd.tok_count < 64 || sd.tok_offset < 0 || sd.tok_offset + sd.tok_count > total_M ||
              sd.prefix_len < 0 || sd.kv_base < 0) {
            all_eligible = false;
            break;
          }
        }
        if (all_eligible) {
          const bool paged_kv = (d_block_tables != nullptr && block_table_stride > 0);
          bool fa3_ok = true;
          for (int s = 0; s < n_seqs; ++s) {
            const BatchSeqDesc& sd = h_seqs[s];
            const size_t q_off = static_cast<size_t>(sd.tok_offset) * static_cast<size_t>(n_head) * 128u;
            const void* seq_k = d_k_cache;
            const void* seq_v = d_v_cache;
            const void* seq_ks = KV_INT8 ? static_cast<const void*>(d_k_scale) : nullptr;
            const void* seq_vs = KV_INT8 ? static_cast<const void*>(d_v_scale) : nullptr;
            const int32_t* seq_bt = nullptr;
            if (paged_kv) {
              seq_bt = d_block_tables + static_cast<size_t>(sd.kv_base) * static_cast<size_t>(block_table_stride);
            } else {
              const size_t kv_head_off = static_cast<size_t>(sd.kv_base) * static_cast<size_t>(n_head_kv);
              if constexpr (KV_INT8) {
                seq_k = static_cast<const int8_t*>(d_k_cache) + kv_head_off * 128u;
                seq_v = static_cast<const int8_t*>(d_v_cache) + kv_head_off * 128u;
                seq_ks = d_k_scale + kv_head_off;
                seq_vs = d_v_scale + kv_head_off;
              } else {
                seq_k = static_cast<const __half*>(d_k_cache) + kv_head_off * 128u;
                seq_v = static_cast<const __half*>(d_v_cache) + kv_head_off * 128u;
              }
            }
            if (!vx::arch::hopper::hopper_launch_fa3_d128_prefill(
                    KV_INT8, d_q + q_off, seq_k, seq_v,
                    sd.tok_count, sd.prefix_len, n_head, n_head_kv,
                    attn_scale, softcap, false, sliding_window, kv_ring_cap,
                    d_attn_out + q_off, seq_ks, seq_vs, seq_bt, stream)) {
              fa3_ok = false;
              break;
            }
          }
          if (fa3_ok) return;
        }
      }
#endif
      const int tiles_per_seq = (max_seq_toks * gqa + 127) / 128;
      const dim3 grid(static_cast<unsigned>(n_head_kv), static_cast<unsigned>(n_seqs * tiles_per_seq));
      auto run_bpf_d128 = [&]<bool FAST_F16>() {
        static AxdSmemAttrCache batch_pf_c100_set{};
        (void)axd_configure_smem_attr(k_flash_batch_prefill_m16n8k16_d128_sm86<KV_INT8, FAST_F16>, 0, batch_pf_c100_set, stream);
        k_flash_batch_prefill_m16n8k16_d128_sm86<KV_INT8, FAST_F16><<<grid, 256, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, d_seqs, n_seqs, tiles_per_seq,
            n_head, n_head_kv, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_attn_out, d_k_scale, d_v_scale, d_block_tables, block_table_stride);
      };
      if (fast_f16) run_bpf_d128.template operator()<true>();
      else          run_bpf_d128.template operator()<false>();
      return;
    }
    if (head_dim == 256 && cached_max_smem >= static_cast<int>(sizeof(FlashPrefillSm86D256Smem))) {
      auto run_bpf_d256 = [&]<bool FAST_F16>() -> bool {
        static AxdSmemAttrCache batch_pf_d256_attr{};
        if (axd_configure_smem_attr(k_flash_prefill_m16n8k16_d256_sm86<KV_INT8, false, true, false, FAST_F16>,
                                    static_cast<int>(sizeof(FlashPrefillSm86D256Smem)), batch_pf_d256_attr, stream)) {
          const int tiles_per_seq = (max_seq_toks * gqa + 63) / 64;
          const dim3 grid(static_cast<unsigned>(n_head_kv), static_cast<unsigned>(n_seqs * tiles_per_seq));
          k_flash_prefill_m16n8k16_d256_sm86<KV_INT8, false, true, false, FAST_F16><<<grid, 128, sizeof(FlashPrefillSm86D256Smem), stream>>>(
              d_q, d_k_cache, d_v_cache, n_seqs, tiles_per_seq, d_seqs,
              n_head, n_head_kv, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
              d_attn_out, d_k_scale, d_v_scale, d_block_tables, block_table_stride, nullptr);
          return true;
        }
        return false;
      };
      if (fast_f16 ? run_bpf_d256.template operator()<true>() : run_bpf_d256.template operator()<false>()) return;
    }
    if (head_dim == 512 && cached_cc >= 8 && cached_max_smem >= static_cast<int>(sizeof(FlashPrefillSm86D512Smem))) {
      auto run_bpf_d512 = [&]<bool FAST_F16>() -> bool {
        static AxdSmemAttrCache batch_pf_d512_attr{};
        if (axd_configure_smem_attr(k_flash_prefill_m16n8k16_d512_sm86<KV_INT8, false, true, false, FAST_F16>,
                                    static_cast<int>(sizeof(FlashPrefillSm86D512Smem)), batch_pf_d512_attr, stream)) {
          const int tiles_per_seq = (max_seq_toks * gqa + 63) / 64;
          const dim3 grid(static_cast<unsigned>(n_head_kv), static_cast<unsigned>(n_seqs * tiles_per_seq));
          k_flash_prefill_m16n8k16_d512_sm86<KV_INT8, false, true, false, FAST_F16><<<grid, 256, sizeof(FlashPrefillSm86D512Smem), stream>>>(
              d_q, d_k_cache, d_v_cache, n_seqs, tiles_per_seq, d_seqs,
              n_head, n_head_kv, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
              d_attn_out, d_k_scale, d_v_scale, d_block_tables, block_table_stride);
          return true;
        }
        return false;
      };
      if (fast_f16 ? run_bpf_d512.template operator()<true>() : run_bpf_d512.template operator()<false>()) return;
    }
    if (head_dim == 512 && cached_max_smem >= static_cast<int>(sizeof(FlashPrefillSm75D512Smem))) {
      auto run_bpf_d512_sm75 = [&]<bool FAST_F16>() -> bool {
        static AxdSmemAttrCache batch_pf_d512_sm75_attr{};
        if (axd_configure_smem_attr(k_flash_prefill_m16n8k16_d512_sm75<KV_INT8, false, true, false, FAST_F16>,
                                    static_cast<int>(sizeof(FlashPrefillSm75D512Smem)), batch_pf_d512_sm75_attr, stream)) {
          const int tiles_per_seq = (max_seq_toks * gqa + 31) / 32;
          const dim3 grid(static_cast<unsigned>(n_head_kv), static_cast<unsigned>(n_seqs * tiles_per_seq));
          k_flash_prefill_m16n8k16_d512_sm75<KV_INT8, false, true, false, FAST_F16><<<grid, 128, sizeof(FlashPrefillSm75D512Smem), stream>>>(
              d_q, d_k_cache, d_v_cache, n_seqs, tiles_per_seq, d_seqs,
              n_head, n_head_kv, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
              d_attn_out, d_k_scale, d_v_scale, d_block_tables, block_table_stride);
          return true;
        }
        return false;
      };
      if (fast_f16 ? run_bpf_d512_sm75.template operator()<true>() : run_bpf_d512_sm75.template operator()<false>()) return;
    }
  }
  // 2) Native Hopper sm_90a Batched Multi-Sequence Pure-AR Paged Decode Attention (`max_seq_toks == 1`, `D == 128`):
#if defined(CX_ARCH_PACK_HOPPER)
  if (d_tree_mask == nullptr && defer_combine == nullptr && cached_cc_full == 90 &&
      head_dim == 128 && n_seqs >= 1 && max_seq_toks == 1 && n_head_kv > 0 && (n_head % n_head_kv == 0)) {
    static_assert(sizeof(BatchSeqDesc) == 16, "BatchSeqDesc must match HopperDecodeSeqDesc");
    if (vx::arch::hopper::hopper_launch_paged_decode_gqa_d128(
            KV_INT8, d_q, d_k_cache, d_v_cache,
            d_seqs, n_seqs, total_M, max_prefix_len, /*d_prefix_len_ptr=*/nullptr,
            n_head, n_head_kv, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_positions, d_kv_slots, d_attn_out, d_k_scale, d_v_scale, d_block_tables, block_table_stride, stream)) {
      return;
    }
  }
#endif

  // 2b) Batched Multi-Sequence Tensor-Core Decode & SpecDecode (`1 <= max_seq_toks <= 32`, D=128/256/512)!
  if (cached_cc_full >= 75 && (head_dim == 128 || head_dim == 256 || head_dim == 512) &&
      n_seqs >= 1 && max_seq_toks >= 1 && max_seq_toks <= 32 && n_head_kv > 0 && (n_head % n_head_kv == 0)) {
    const int gqa = n_head / n_head_kv;
    const int kBQ = (head_dim == 512) ? 32 : 64;
    const int tiles_per_seq = (max_seq_toks * gqa + kBQ - 1) / kBQ;
    const int want_splits = compute_flash_batch_splits(
        total_M, n_seqs, max_seq_toks, max_prefix_len, n_head, n_head_kv, head_dim, is_sliding, sliding_window,
        /*has_tree_mask=*/(d_tree_mask != nullptr || defer_combine != nullptr));
    int n_splits = 1;
    FlashSpecScratch sc{};
    if (want_splits > 1) {
      sc = get_flash_spec_scratch(stream);
      if (sc.d_part_o && sc.d_part_m && sc.d_part_l) {
        n_splits = std::min(want_splits, flash_spec_cap_splits(total_M * n_head, head_dim, sc.max_elems, sc.max_ml));
      }
    }
    const dim3 grid(static_cast<unsigned>(n_head_kv),
                    static_cast<unsigned>(n_seqs * tiles_per_seq),
                    static_cast<unsigned>(n_splits));
    if (head_dim == 128) {
      auto run_batch_d128 = [&]<bool FAST_F16>() {
        static AxdSmemAttrCache batch_c100_set{};
        (void)axd_configure_smem_attr(k_flash_batch_m16n8k16_d128_sm86<KV_INT8, FAST_F16>, 0, batch_c100_set, stream);
#if defined(CX_ARCH_PACK_HOPPER)
        if (axd_hopper_pdl_active(stream)) {
          (void)vx::arch::hopper::launch_kernel_pdl(
              k_flash_batch_m16n8k16_d128_sm86<KV_INT8, FAST_F16>, grid, dim3(128u), 0u, stream, true,
              d_q, d_k_cache, d_v_cache, d_seqs, n_seqs, tiles_per_seq,
              n_head, n_head_kv, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
              d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale,
              n_splits, sc.d_part_o, sc.d_part_m, sc.d_part_l,
              d_block_tables, block_table_stride);
          return;
        }
#endif
        k_flash_batch_m16n8k16_d128_sm86<KV_INT8, FAST_F16><<<grid, 128, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, d_seqs, n_seqs, tiles_per_seq,
            n_head, n_head_kv, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale,
            n_splits, sc.d_part_o, sc.d_part_m, sc.d_part_l,
            d_block_tables, block_table_stride);
      };
      if (fast_f16) run_batch_d128.template operator()<true>();
      else          run_batch_d128.template operator()<false>();
      if (n_splits > 1) {
        if (defer_combine != nullptr) {
          defer_combine->part_o = sc.d_part_o;
          defer_combine->part_m = sc.d_part_m;
          defer_combine->part_l = sc.d_part_l;
          defer_combine->n_splits = n_splits;
        } else {
          launch_flash_spec_combine_d128(
              stream, sc.d_part_o, sc.d_part_m, sc.d_part_l, total_M * n_head, n_splits, d_attn_out);
        }
      }
      return;
    }
    if (head_dim == 256 && cached_max_smem >= static_cast<int>(sizeof(FlashSpecSm86D256Smem))) {
      auto run_batch_d256 = [&]<bool FAST_F16>() -> bool {
        static AxdSmemAttrCache batch_d256_attr{};
        if (axd_configure_smem_attr(k_flash_tc_spec_batch_d256_sm86<KV_INT8, true, false, FAST_F16>,
                                    static_cast<int>(sizeof(FlashSpecSm86D256Smem)), batch_d256_attr, stream)) {
          k_flash_tc_spec_batch_d256_sm86<KV_INT8, true, false, FAST_F16><<<grid, 128, sizeof(FlashSpecSm86D256Smem), stream>>>(
              d_q, d_k_cache, d_v_cache, n_seqs, tiles_per_seq, d_seqs,
              n_head, n_head_kv, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
              d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, nullptr,
              n_splits, sc.d_part_o, sc.d_part_m, sc.d_part_l,
              d_block_tables, block_table_stride);
          return true;
        }
        return false;
      };
      if (fast_f16 ? run_batch_d256.template operator()<true>() : run_batch_d256.template operator()<false>()) {
        if (n_splits > 1) {
          if (defer_combine != nullptr) {
            defer_combine->part_o = sc.d_part_o;
            defer_combine->part_m = sc.d_part_m;
            defer_combine->part_l = sc.d_part_l;
            defer_combine->n_splits = n_splits;
          } else {
            k_flash_spec_combine_wide<256><<<static_cast<unsigned>((total_M * n_head + 7) / 8), 256, 0, stream>>>(
                sc.d_part_o, sc.d_part_m, sc.d_part_l, total_M * n_head, n_splits, d_attn_out);
          }
        }
        return;
      }
    }
    if (head_dim == 512 && cached_cc >= 8 && cached_max_smem >= static_cast<int>(sizeof(FlashSpecSm86D512Smem))) {
      auto run_batch_d512 = [&]<bool FAST_F16>() -> bool {
        static AxdSmemAttrCache batch_d512_attr{};
        if (axd_configure_smem_attr(k_flash_tc_spec_batch_d512_sm86<KV_INT8, true, false, 32, FAST_F16>,
                                    static_cast<int>(sizeof(FlashSpecSm86D512Smem)), batch_d512_attr, stream)) {
          k_flash_tc_spec_batch_d512_sm86<KV_INT8, true, false, 32, FAST_F16><<<grid, 128, sizeof(FlashSpecSm86D512Smem), stream>>>(
              d_q, d_k_cache, d_v_cache, n_seqs, tiles_per_seq, d_seqs,
              n_head, n_head_kv, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
              d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, nullptr,
              n_splits, sc.d_part_o, sc.d_part_m, sc.d_part_l,
              d_block_tables, block_table_stride);
          return true;
        }
        return false;
      };
      if (fast_f16 ? run_batch_d512.template operator()<true>() : run_batch_d512.template operator()<false>()) {
        if (n_splits > 1) {
          if (defer_combine != nullptr) {
            defer_combine->part_o = sc.d_part_o;
            defer_combine->part_m = sc.d_part_m;
            defer_combine->part_l = sc.d_part_l;
            defer_combine->n_splits = n_splits;
          } else {
            k_flash_spec_combine_wide<512><<<static_cast<unsigned>((total_M * n_head + 7) / 8), 256, 0, stream>>>(
                sc.d_part_o, sc.d_part_m, sc.d_part_l, total_M * n_head, n_splits, d_attn_out);
          }
        }
        return;
      }
    }
    if (head_dim == 512 && cached_max_smem >= static_cast<int>(sizeof(FlashSpecSm75D512Smem))) {
      auto run_batch_d512_sm75 = [&]<bool FAST_F16>() -> bool {
        static AxdSmemAttrCache batch_d512_sm75_attr{};
        if (axd_configure_smem_attr(k_flash_tc_spec_batch_d512_sm86<KV_INT8, true, false, 16, FAST_F16>,
                                    static_cast<int>(sizeof(FlashSpecSm75D512Smem)), batch_d512_sm75_attr, stream)) {
          k_flash_tc_spec_batch_d512_sm86<KV_INT8, true, false, 16, FAST_F16><<<grid, 128, sizeof(FlashSpecSm75D512Smem), stream>>>(
              d_q, d_k_cache, d_v_cache, n_seqs, tiles_per_seq, d_seqs,
              n_head, n_head_kv, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
              d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, nullptr,
              n_splits, sc.d_part_o, sc.d_part_m, sc.d_part_l,
              d_block_tables, block_table_stride);
          return true;
        }
        return false;
      };
      if (fast_f16 ? run_batch_d512_sm75.template operator()<true>() : run_batch_d512_sm75.template operator()<false>()) {
        if (n_splits > 1) {
          if (defer_combine != nullptr) {
            defer_combine->part_o = sc.d_part_o;
            defer_combine->part_m = sc.d_part_m;
            defer_combine->part_l = sc.d_part_l;
            defer_combine->n_splits = n_splits;
          } else {
            k_flash_spec_combine_wide<512><<<static_cast<unsigned>((total_M * n_head + 7) / 8), 256, 0, stream>>>(
                sc.d_part_o, sc.d_part_m, sc.d_part_l, total_M * n_head, n_splits, d_attn_out);
          }
        }
        return;
      }
    }
  }
  const dim3 attn_grid(static_cast<unsigned>(n_head), static_cast<unsigned>(total_M));
  if (head_dim == 128) {
    if (KV_INT8 && max_seq_toks > 1 && max_seq_toks <= 32 && d_tree_mask && d_positions && d_kv_slots) {
      k_flash_tree_attention_d128<true, true, true><<<attn_grid, 256, 0, stream>>>(
          d_q, d_k_cache, d_v_cache, total_M, max_prefix_len, n_head, n_head_kv,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, nullptr,
          d_block_tables, nullptr, d_seqs, d_tok_seq_id, block_table_stride);
      return;
    }
    k_flash_tree_attention_d128<KV_INT8, true><<<attn_grid, 256, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, total_M, max_prefix_len, n_head, n_head_kv,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, nullptr,
        d_block_tables, nullptr, d_seqs, d_tok_seq_id, block_table_stride);
    return;
  }
  if (head_dim == 256) {
    k_flash_tree_attention_wide<KV_INT8, 256, 8, true><<<attn_grid, 256, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, total_M, max_prefix_len, n_head, n_head_kv,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, nullptr,
        d_block_tables, nullptr, d_seqs, d_tok_seq_id, block_table_stride);
    return;
  }
  if (head_dim == 512) {
    k_flash_tree_attention_wide<KV_INT8, 512, 4, true><<<attn_grid, 128, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, total_M, max_prefix_len, n_head, n_head_kv,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale, nullptr,
        d_block_tables, nullptr, d_seqs, d_tok_seq_id, block_table_stride);
    return;
  }
  k_flash_batch_generic<KV_INT8><<<attn_grid, 256, 0, stream>>>(
      d_q, d_k_cache, d_v_cache, d_seqs, d_tok_seq_id,
      n_head, n_head_kv, head_dim, attn_scale, softcap,
      is_sliding, sliding_window, kv_ring_cap,
      d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_k_scale, d_v_scale,
      d_block_tables, block_table_stride);
}

// ---- 4. Commit Accepted Speculative KV Slots into Canonical Ring / Global Positions ----
template <bool KV_INT8 = false>
static __global__ void __launch_bounds__(256) k_commit_kv_slot(
    void* __restrict__ k_cache_raw,
    void* __restrict__ v_cache_raw,
    int kv_dim, int n_head_kv, int src_slot, int dst_slot,
    __half* __restrict__ k_scale_cache = nullptr,
    __half* __restrict__ v_scale_cache = nullptr) {
  if (src_slot == dst_slot) return;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if constexpr (KV_INT8) {
    int8_t* kc = static_cast<int8_t*>(k_cache_raw);
    int8_t* vc = static_cast<int8_t*>(v_cache_raw);
    if (idx < kv_dim) {
      kc[static_cast<size_t>(dst_slot) * kv_dim + idx] = kc[static_cast<size_t>(src_slot) * kv_dim + idx];
      vc[static_cast<size_t>(dst_slot) * kv_dim + idx] = vc[static_cast<size_t>(src_slot) * kv_dim + idx];
    }
    if (idx < n_head_kv) {
      k_scale_cache[static_cast<size_t>(dst_slot) * n_head_kv + idx] =
          k_scale_cache[static_cast<size_t>(src_slot) * n_head_kv + idx];
      v_scale_cache[static_cast<size_t>(dst_slot) * n_head_kv + idx] =
          v_scale_cache[static_cast<size_t>(src_slot) * n_head_kv + idx];
    }
  } else {
    __half* kc = static_cast<__half*>(k_cache_raw);
    __half* vc = static_cast<__half*>(v_cache_raw);
    if (idx < kv_dim) {
      kc[static_cast<size_t>(dst_slot) * kv_dim + idx] = kc[static_cast<size_t>(src_slot) * kv_dim + idx];
      vc[static_cast<size_t>(dst_slot) * kv_dim + idx] = vc[static_cast<size_t>(src_slot) * kv_dim + idx];
    }
  }
}

// ---- 5. Fused GeGLU / SwiGLU (`h[M, N_ff] = act(gate) * up`) + optional fused FP16 output + Gate-Only Router ----
static __global__ void __launch_bounds__(256) k_glu_activate(
    const float* gate,
    const float* __restrict__ up,
    int total_elems, bool is_geglu,
    float* out,
    __half* __restrict__ out_f16 = nullptr) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total_elems) {
    const float g = gate[idx];
    const float u = up[idx];
    const float h = (is_geglu ? dev_gelu_tanh(g) : dev_silu(g)) * u;
    if (out) out[idx] = h;
    if (out_f16) out_f16[idx] = __float2half_rn(h);
  }
}

static __global__ void __launch_bounds__(256) k_glu_activate_vec4(
    const float* AXD_PDL_RESTRICT gate,
    const float* AXD_PDL_RESTRICT up,
    int n_vec4, bool is_geglu,
    float* AXD_PDL_RESTRICT out,
    __half* AXD_PDL_RESTRICT out_f16 = nullptr) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  axd_pdl_wait();
  if (idx < n_vec4) {
    const float4 g = reinterpret_cast<const float4*>(gate)[idx];
    const float4 u = reinterpret_cast<const float4*>(up)[idx];
    float4 h;
    if (is_geglu) {
      h.x = dev_gelu_tanh(g.x) * u.x;
      h.y = dev_gelu_tanh(g.y) * u.y;
      h.z = dev_gelu_tanh(g.z) * u.z;
      h.w = dev_gelu_tanh(g.w) * u.w;
    } else {
      h.x = dev_silu(g.x) * u.x;
      h.y = dev_silu(g.y) * u.y;
      h.z = dev_silu(g.z) * u.z;
      h.w = dev_silu(g.w) * u.w;
    }
    axd_pdl_launch_dependents();
    if (out) reinterpret_cast<float4*>(out)[idx] = h;
    if (out_f16) {
      const __half2 h01 = __floats2half2_rn(h.x, h.y);
      const __half2 h23 = __floats2half2_rn(h.z, h.w);
      reinterpret_cast<uint2*>(out_f16)[idx] = make_uint2(
          *reinterpret_cast<const uint32_t*>(&h01),
          *reinterpret_cast<const uint32_t*>(&h23));
    }
  } else {
    axd_pdl_launch_dependents();
  }
}

inline void launch_glu_activate(cudaStream_t stream,
                                const float* gate, const float* up,
                                int total_elems, bool is_geglu,
                                float* out, __half* out_f16 = nullptr) {
  if (total_elems <= 0) return;
  const bool aligned4 = ((total_elems & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(up) & 15u) == 0u) &&
                        (!out || (reinterpret_cast<uintptr_t>(out) & 15u) == 0u) &&
                        (!out_f16 || (reinterpret_cast<uintptr_t>(out_f16) & 7u) == 0u);
  if (aligned4) {
    const int n4 = total_elems >> 2;
    const unsigned grid = static_cast<unsigned>((n4 + 255) / 256);
#if defined(CX_ARCH_PACK_HOPPER)
    if (axd_hopper_pdl_active(stream)) {
      (void)vx::arch::hopper::launch_kernel_pdl(
          k_glu_activate_vec4, dim3(grid), dim3(256u), 0u, stream, true,
          gate, up, n4, is_geglu, out, out_f16);
      return;
    }
#endif
    k_glu_activate_vec4<<<grid, 256, 0, stream>>>(gate, up, n4, is_geglu, out, out_f16);
  } else {
    k_glu_activate<<<(total_elems + 255) / 256, 256, 0, stream>>>(gate, up, total_elems, is_geglu, out, out_f16);
  }
}

// Non-gated 2-layer MLP elementwise activation (`act_mode`: 0=GELU, 1=SiLU, 2=ReLU).
static __global__ void __launch_bounds__(256) k_mlp_activate_nongated(
    const float* in, int total_elems, int act_mode, float* out) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total_elems) {
    const float v = in[idx];
    out[idx] = (act_mode == 0) ? dev_gelu_tanh(v) : ((act_mode == 2) ? dev_relu(v) : dev_silu(v));
  }
}

static __global__ void __launch_bounds__(256) k_gate_only_activate(
    const float* __restrict__ gate,
    int total_elems, bool is_geglu,
    float* __restrict__ out_gate_act) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total_elems) {
    const float g = gate[idx];
    out_gate_act[idx] = is_geglu ? dev_gelu_tanh(g) : dev_silu(g);
  }
}

// Multiplicative Sigmoid Attention Output Gate (`attn_out *= sigmoid(gate_proj(x_norm))`, Muse Glimmer 1.5!)
static __global__ void __launch_bounds__(256) k_sigmoid_gate_mul_inplace(
    float* __restrict__ attn_out,
    const float* __restrict__ gate,
    int total_elems,
    __half* __restrict__ out_f16 = nullptr) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total_elems) {
    const float g = gate[idx];
    const float v = attn_out[idx] * (1.0f / (1.0f + expf(-g)));
    attn_out[idx] = v;
    if (out_f16) out_f16[idx] = __float2half_rn(v);
  }
}

static __global__ void __launch_bounds__(256) k_sigmoid_gate_mul_inplace_vec4(
    float* AXD_PDL_RESTRICT attn_out,
    const float* AXD_PDL_RESTRICT gate,
    int n_vec4,
    __half* AXD_PDL_RESTRICT out_f16 = nullptr) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  axd_pdl_wait();
  if (idx < n_vec4) {
    float4 a = reinterpret_cast<const float4*>(attn_out)[idx];
    const float4 g = reinterpret_cast<const float4*>(gate)[idx];
    a.x *= 1.0f / (1.0f + expf(-g.x));
    a.y *= 1.0f / (1.0f + expf(-g.y));
    a.z *= 1.0f / (1.0f + expf(-g.z));
    a.w *= 1.0f / (1.0f + expf(-g.w));
    axd_pdl_launch_dependents();
    reinterpret_cast<float4*>(attn_out)[idx] = a;
    if (out_f16) {
      const __half2 h01 = __floats2half2_rn(a.x, a.y);
      const __half2 h23 = __floats2half2_rn(a.z, a.w);
      reinterpret_cast<uint2*>(out_f16)[idx] = make_uint2(
          *reinterpret_cast<const uint32_t*>(&h01),
          *reinterpret_cast<const uint32_t*>(&h23));
    }
  } else {
    axd_pdl_launch_dependents();
  }
}

inline void launch_sigmoid_gate_mul_inplace(cudaStream_t stream,
                                            float* attn_out, const float* gate,
                                            int total_elems, __half* out_f16 = nullptr) {
  if (total_elems <= 0) return;
  const bool aligned4 = ((total_elems & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(attn_out) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u) &&
                        (!out_f16 || (reinterpret_cast<uintptr_t>(out_f16) & 7u) == 0u);
  if (aligned4) {
    const int n4 = total_elems >> 2;
    const unsigned grid = static_cast<unsigned>((n4 + 255) / 256);
#if defined(CX_ARCH_PACK_HOPPER)
    if (axd_hopper_pdl_active(stream)) {
      (void)vx::arch::hopper::launch_kernel_pdl(
          k_sigmoid_gate_mul_inplace_vec4, dim3(grid), dim3(256u), 0u, stream, true,
          attn_out, gate, n4, out_f16);
      return;
    }
#endif
    k_sigmoid_gate_mul_inplace_vec4<<<grid, 256, 0, stream>>>(attn_out, gate, n4, out_f16);
  } else {
    k_sigmoid_gate_mul_inplace<<<(total_elems + 255) / 256, 256, 0, stream>>>(attn_out, gate, total_elems, out_f16);
  }
}

// ---- 6. Fused Sub-Layer Residual Join (`residual = (residual + OptionalPostNorm(sub + opt_cpu_add)) * opt_block_scalar`) ----
// Matches HuggingFace `Gemma4TextDecoderLayer`:
//   - Attention join passes `block_exit_scalar_ptr = nullptr` -> `h = h + post_attn_norm(attn_out)`
//   - FFN join passes `block_exit_scalar_ptr = d_layer_scalar` -> `h = (h + post_ffn_norm(ffn_gpu + ffn_cpu)) * layer_scalar`!
static __global__ void __launch_bounds__(256) k_sublayer_postnorm_residual(
    float* __restrict__ residual, int ldr,
    const float* __restrict__ sub_gpu, int lds,
    const float* __restrict__ sub_cpu, int ldc,  // Zero-copy mapped host pointer (or nullptr)
    const float* __restrict__ post_norm_w,       // [D] or nullptr (2-norm models like Llama/Qwen pass nullptr)
    const float* __restrict__ block_exit_scalar_ptr,  // [1] device pointer at FFN block exit, or nullptr
    int D, float eps, bool norm_add_unit) {
  __shared__ float warp_sums[8];
  __shared__ float s_bcast;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* res_m = residual + static_cast<size_t>(m) * ldr;
  const float* gpu_m = sub_gpu + static_cast<size_t>(m) * lds;
  const float* cpu_m = sub_cpu ? (sub_cpu + static_cast<size_t>(m) * ldc) : nullptr;
  const float l_scale = block_exit_scalar_ptr ? block_exit_scalar_ptr[0] : 1.0f;

  if (!post_norm_w) {
    if (!cpu_m && ((D & 3) == 0) && ((ldr & 3) == 0) && ((lds & 3) == 0)) {
      const int D4 = D >> 2;
      float4* r4 = reinterpret_cast<float4*>(res_m);
      const float4* g4 = reinterpret_cast<const float4*>(gpu_m);
      for (int i = tid; i < D4; i += 256) {
        const float4 rv = r4[i];
        const float4 gv = __ldg(g4 + i);
        r4[i] = make_float4((rv.x + gv.x) * l_scale, (rv.y + gv.y) * l_scale,
                            (rv.z + gv.z) * l_scale, (rv.w + gv.w) * l_scale);
      }
    } else {
      for (int i = tid; i < D; i += 256) {
        const float v = gpu_m[i] + (cpu_m ? cpu_m[i] : 0.0f);
        res_m[i] = (res_m[i] + v) * l_scale;
      }
    }
    return;
  }

  float sq = 0.0f;
  const bool vec4 = (!cpu_m && ((D & 3) == 0) && ((ldr & 3) == 0) && ((lds & 3) == 0));
  if (vec4) {
    const int D4 = D >> 2;
    const float4* g4 = reinterpret_cast<const float4*>(gpu_m);
    for (int i = tid; i < D4; i += 256) {
      const float4 gv = __ldg(g4 + i);
      sq += gv.x * gv.x + gv.y * gv.y + gv.z * gv.z + gv.w * gv.w;
    }
  } else {
    for (int i = tid; i < D; i += 256) {
      const float v = gpu_m[i] + (cpu_m ? cpu_m[i] : 0.0f);
      sq += v * v;
    }
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) warp_sums[warp] = sq;
  __syncthreads();

  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float inv_rms = s_bcast;
  if (vec4) {
    const int D4 = D >> 2;
    float4* r4 = reinterpret_cast<float4*>(res_m);
    const float4* g4 = reinterpret_cast<const float4*>(gpu_m);
    const float4* w4 = reinterpret_cast<const float4*>(post_norm_w);
    for (int i = tid; i < D4; i += 256) {
      const float4 rv = r4[i];
      const float4 gv = __ldg(g4 + i);
      const float4 wv = __ldg(w4 + i);
      const float nx = norm_add_unit ? (1.0f + wv.x) : wv.x;
      const float ny = norm_add_unit ? (1.0f + wv.y) : wv.y;
      const float nz = norm_add_unit ? (1.0f + wv.z) : wv.z;
      const float nw = norm_add_unit ? (1.0f + wv.w) : wv.w;
      r4[i] = make_float4((rv.x + gv.x * (inv_rms * nx)) * l_scale,
                          (rv.y + gv.y * (inv_rms * ny)) * l_scale,
                          (rv.z + gv.z * (inv_rms * nz)) * l_scale,
                          (rv.w + gv.w * (inv_rms * nw)) * l_scale);
    }
  } else {
    for (int i = tid; i < D; i += 256) {
      const float v = gpu_m[i] + (cpu_m ? cpu_m[i] : 0.0f);
      const float nw = norm_add_unit ? (1.0f + post_norm_w[i]) : post_norm_w[i];
      res_m[i] = (res_m[i] + v * (inv_rms * nw)) * l_scale;
    }
  }
}

// ---- 6b. Fused PostNorm+Residual + Next RMSNorm + Optional FP16 Activation Cast (bit-exact 3-in-1 for NVFP4!) ----
// Eliminates 2 dependent kernel launches + 2 full DRAM passes per sub-layer on 4-norm models (Gemma-4-12B/31B)!
static __global__ void __launch_bounds__(256) k_postnorm_res_rmsnorm_f16(
    float* AXD_PDL_RESTRICT residual, int ldr,
    const float* AXD_PDL_RESTRICT sub_gpu, int lds,
    const float* AXD_PDL_RESTRICT sub_cpu, int ldc,
    const float* __restrict__ post_norm_w,
    const float* __restrict__ block_exit_scalar_ptr,
    const float* __restrict__ next_norm_w,
    int D, float post_eps, float next_eps, bool norm_add_unit,
    float* AXD_PDL_RESTRICT y_f32, int ldy,
    __half* AXD_PDL_RESTRICT y_f16) {
  __shared__ float warp_sums[8];
  __shared__ float s_bcast;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* res_m = residual + static_cast<size_t>(m) * ldr;
  const float* gpu_m = sub_gpu + static_cast<size_t>(m) * lds;
  const float* cpu_m = sub_cpu ? (sub_cpu + static_cast<size_t>(m) * ldc) : nullptr;
  float* ym = y_f32 ? (y_f32 + static_cast<size_t>(m) * ldy) : nullptr;
  __half* hm = y_f16 ? (y_f16 + static_cast<size_t>(m) * D) : nullptr;
  const float l_scale = block_exit_scalar_ptr ? block_exit_scalar_ptr[0] : 1.0f;

#if defined(CX_ARCH_PACK_HOPPER)
  vx::arch::hopper::pdl_wait();
#endif

  const bool vec4 = ((D & 3) == 0) && ((ldr & 3) == 0) && ((lds & 3) == 0) &&
                    (!cpu_m || (ldc & 3) == 0) && (!ym || (ldy & 3) == 0);
  const int D4 = D >> 2;
  const bool reg_cache = vec4 && (D4 <= 2048);
  float4 reg[8];

  // Pass 1 (only when post_norm_w != nullptr): compute post-norm inv_rms of (sub_gpu + sub_cpu).
  float post_inv_rms = 1.0f;
  if (post_norm_w) {
    float sq_post = 0.0f;
    if (reg_cache) {
      const float4* g4 = reinterpret_cast<const float4*>(gpu_m);
      const float4* c4 = cpu_m ? reinterpret_cast<const float4*>(cpu_m) : nullptr;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int i = tid + (k << 8);
        if (i < D4) {
          float4 v = g4[i];
          if (c4) {
            const float4 cv = c4[i];
            v.x += cv.x; v.y += cv.y; v.z += cv.z; v.w += cv.w;
          }
          reg[k] = v;
          sq_post = __fmaf_rn(v.x, v.x, sq_post);
          sq_post = __fmaf_rn(v.y, v.y, sq_post);
          sq_post = __fmaf_rn(v.z, v.z, sq_post);
          sq_post = __fmaf_rn(v.w, v.w, sq_post);
        }
      }
    } else if (vec4) {
      const float4* g4 = reinterpret_cast<const float4*>(gpu_m);
      const float4* c4 = cpu_m ? reinterpret_cast<const float4*>(cpu_m) : nullptr;
      for (int i = tid; i < D4; i += 256) {
        float4 v = g4[i];
        if (c4) {
          const float4 cv = c4[i];
          v.x += cv.x; v.y += cv.y; v.z += cv.z; v.w += cv.w;
        }
        sq_post = __fmaf_rn(v.x, v.x, sq_post);
        sq_post = __fmaf_rn(v.y, v.y, sq_post);
        sq_post = __fmaf_rn(v.z, v.z, sq_post);
        sq_post = __fmaf_rn(v.w, v.w, sq_post);
      }
    } else {
      for (int i = tid; i < D; i += 256) {
        const float v = gpu_m[i] + (cpu_m ? cpu_m[i] : 0.0f);
        sq_post += v * v;
      }
    }
    sq_post = warp_reduce_sum(sq_post);
    if (lane == 0) warp_sums[warp] = sq_post;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
      tot = warp_reduce_sum(tot);
      if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + post_eps);
    }
    __syncthreads();
    post_inv_rms = s_bcast;
  }

  // Pass 2: update residual in-place AND accumulate sq_next for next RMSNorm in the same pass!
  float sq_next = 0.0f;
  if (reg_cache) {
    float4* r4 = reinterpret_cast<float4*>(res_m);
    const float4* g4 = reinterpret_cast<const float4*>(gpu_m);
    const float4* c4 = cpu_m ? reinterpret_cast<const float4*>(cpu_m) : nullptr;
    if (post_norm_w) {
      const float4* pw4 = reinterpret_cast<const float4*>(post_norm_w);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int i = tid + (k << 8);
        if (i < D4) {
          const float4 v = reg[k];
          const float4 pw = __ldg(pw4 + i);
          const float4 rv = r4[i];
          const float nw0 = norm_add_unit ? (1.0f + pw.x) : pw.x;
          const float nw1 = norm_add_unit ? (1.0f + pw.y) : pw.y;
          const float nw2 = norm_add_unit ? (1.0f + pw.z) : pw.z;
          const float nw3 = norm_add_unit ? (1.0f + pw.w) : pw.w;
          float4 rn;
          rn.x = (rv.x + v.x * (post_inv_rms * nw0)) * l_scale;
          rn.y = (rv.y + v.y * (post_inv_rms * nw1)) * l_scale;
          rn.z = (rv.z + v.z * (post_inv_rms * nw2)) * l_scale;
          rn.w = (rv.w + v.w * (post_inv_rms * nw3)) * l_scale;
          r4[i] = rn;
          reg[k] = rn;
          sq_next = __fmaf_rn(rn.x, rn.x, sq_next);
          sq_next = __fmaf_rn(rn.y, rn.y, sq_next);
          sq_next = __fmaf_rn(rn.z, rn.z, sq_next);
          sq_next = __fmaf_rn(rn.w, rn.w, sq_next);
        }
      }
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int i = tid + (k << 8);
        if (i < D4) {
          float4 v = g4[i];
          if (c4) {
            const float4 cv = c4[i];
            v.x += cv.x; v.y += cv.y; v.z += cv.z; v.w += cv.w;
          }
          const float4 rv = r4[i];
          float4 rn;
          rn.x = (rv.x + v.x) * l_scale;
          rn.y = (rv.y + v.y) * l_scale;
          rn.z = (rv.z + v.z) * l_scale;
          rn.w = (rv.w + v.w) * l_scale;
          r4[i] = rn;
          reg[k] = rn;
          sq_next = __fmaf_rn(rn.x, rn.x, sq_next);
          sq_next = __fmaf_rn(rn.y, rn.y, sq_next);
          sq_next = __fmaf_rn(rn.z, rn.z, sq_next);
          sq_next = __fmaf_rn(rn.w, rn.w, sq_next);
        }
      }
    }
  } else if (vec4) {
    float4* r4 = reinterpret_cast<float4*>(res_m);
    const float4* g4 = reinterpret_cast<const float4*>(gpu_m);
    const float4* c4 = cpu_m ? reinterpret_cast<const float4*>(cpu_m) : nullptr;
    if (post_norm_w) {
      const float4* pw4 = reinterpret_cast<const float4*>(post_norm_w);
      for (int i = tid; i < D4; i += 256) {
        float4 v = g4[i];
        if (c4) {
          const float4 cv = c4[i];
          v.x += cv.x; v.y += cv.y; v.z += cv.z; v.w += cv.w;
        }
        const float4 pw = __ldg(pw4 + i);
        const float4 rv = r4[i];
        const float nw0 = norm_add_unit ? (1.0f + pw.x) : pw.x;
        const float nw1 = norm_add_unit ? (1.0f + pw.y) : pw.y;
        const float nw2 = norm_add_unit ? (1.0f + pw.z) : pw.z;
        const float nw3 = norm_add_unit ? (1.0f + pw.w) : pw.w;
        float4 rn;
        rn.x = (rv.x + v.x * (post_inv_rms * nw0)) * l_scale;
        rn.y = (rv.y + v.y * (post_inv_rms * nw1)) * l_scale;
        rn.z = (rv.z + v.z * (post_inv_rms * nw2)) * l_scale;
        rn.w = (rv.w + v.w * (post_inv_rms * nw3)) * l_scale;
        r4[i] = rn;
        sq_next = __fmaf_rn(rn.x, rn.x, sq_next);
        sq_next = __fmaf_rn(rn.y, rn.y, sq_next);
        sq_next = __fmaf_rn(rn.z, rn.z, sq_next);
        sq_next = __fmaf_rn(rn.w, rn.w, sq_next);
      }
    } else {
      for (int i = tid; i < D4; i += 256) {
        float4 v = g4[i];
        if (c4) {
          const float4 cv = c4[i];
          v.x += cv.x; v.y += cv.y; v.z += cv.z; v.w += cv.w;
        }
        const float4 rv = r4[i];
        float4 rn;
        rn.x = (rv.x + v.x) * l_scale;
        rn.y = (rv.y + v.y) * l_scale;
        rn.z = (rv.z + v.z) * l_scale;
        rn.w = (rv.w + v.w) * l_scale;
        r4[i] = rn;
        sq_next = __fmaf_rn(rn.x, rn.x, sq_next);
        sq_next = __fmaf_rn(rn.y, rn.y, sq_next);
        sq_next = __fmaf_rn(rn.z, rn.z, sq_next);
        sq_next = __fmaf_rn(rn.w, rn.w, sq_next);
      }
    }
  } else if (post_norm_w) {
    for (int i = tid; i < D; i += 256) {
      const float v = gpu_m[i] + (cpu_m ? cpu_m[i] : 0.0f);
      const float nw = norm_add_unit ? (1.0f + post_norm_w[i]) : post_norm_w[i];
      const float r_new = (res_m[i] + v * (post_inv_rms * nw)) * l_scale;
      res_m[i] = r_new;
      sq_next += r_new * r_new;
    }
  } else {
    for (int i = tid; i < D; i += 256) {
      const float v = gpu_m[i] + (cpu_m ? cpu_m[i] : 0.0f);
      const float r_new = (res_m[i] + v) * l_scale;
      res_m[i] = r_new;
      sq_next += r_new * r_new;
    }
  }
  sq_next = warp_reduce_sum(sq_next);
  if (lane == 0) warp_sums[warp] = sq_next;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + next_eps);
  }
  __syncthreads();

  // Pass 3: apply next RMSNorm from register cache (zero global re-read!) and emit FP32 + fused FP16!
  const float next_inv_rms = s_bcast;
#if defined(CX_ARCH_PACK_HOPPER)
  vx::arch::hopper::pdl_launch_dependents();
#endif
  if (reg_cache) {
    const float4* nw4 = next_norm_w ? reinterpret_cast<const float4*>(next_norm_w) : nullptr;
    float4* y4 = ym ? reinterpret_cast<float4*>(ym) : nullptr;
    uint2* h4 = hm ? reinterpret_cast<uint2*>(hm) : nullptr;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = tid + (k << 8);
      if (i < D4) {
        const float4 rv = reg[k];
        float4 ov;
        if (nw4) {
          const float4 nw = __ldg(nw4 + i);
          ov.x = rv.x * (next_inv_rms * (norm_add_unit ? (1.0f + nw.x) : nw.x));
          ov.y = rv.y * (next_inv_rms * (norm_add_unit ? (1.0f + nw.y) : nw.y));
          ov.z = rv.z * (next_inv_rms * (norm_add_unit ? (1.0f + nw.z) : nw.z));
          ov.w = rv.w * (next_inv_rms * (norm_add_unit ? (1.0f + nw.w) : nw.w));
        } else {
          ov.x = rv.x * next_inv_rms;
          ov.y = rv.y * next_inv_rms;
          ov.z = rv.z * next_inv_rms;
          ov.w = rv.w * next_inv_rms;
        }
        if (y4) y4[i] = ov;
        if (h4) {
          const __half2 h01 = __floats2half2_rn(ov.x, ov.y);
          const __half2 h23 = __floats2half2_rn(ov.z, ov.w);
          uint2 u;
          u.x = *reinterpret_cast<const uint32_t*>(&h01);
          u.y = *reinterpret_cast<const uint32_t*>(&h23);
          h4[i] = u;
        }
      }
    }
  } else if (vec4) {
    const float4* r4 = reinterpret_cast<const float4*>(res_m);
    const float4* nw4 = next_norm_w ? reinterpret_cast<const float4*>(next_norm_w) : nullptr;
    float4* y4 = ym ? reinterpret_cast<float4*>(ym) : nullptr;
    uint2* h4 = hm ? reinterpret_cast<uint2*>(hm) : nullptr;
    for (int i = tid; i < D4; i += 256) {
      const float4 rv = r4[i];
      float4 ov;
      if (nw4) {
        const float4 nw = __ldg(nw4 + i);
        ov.x = rv.x * (next_inv_rms * (norm_add_unit ? (1.0f + nw.x) : nw.x));
        ov.y = rv.y * (next_inv_rms * (norm_add_unit ? (1.0f + nw.y) : nw.y));
        ov.z = rv.z * (next_inv_rms * (norm_add_unit ? (1.0f + nw.z) : nw.z));
        ov.w = rv.w * (next_inv_rms * (norm_add_unit ? (1.0f + nw.w) : nw.w));
      } else {
        ov.x = rv.x * next_inv_rms;
        ov.y = rv.y * next_inv_rms;
        ov.z = rv.z * next_inv_rms;
        ov.w = rv.w * next_inv_rms;
      }
      if (y4) y4[i] = ov;
      if (h4) {
        const __half2 h01 = __floats2half2_rn(ov.x, ov.y);
        const __half2 h23 = __floats2half2_rn(ov.z, ov.w);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h01);
        u.y = *reinterpret_cast<const uint32_t*>(&h23);
        h4[i] = u;
      }
    }
  } else {
    for (int i = tid; i < D; i += 256) {
      float scale = next_inv_rms;
      if (next_norm_w) {
        const float wi = next_norm_w[i];
        scale *= (norm_add_unit ? (1.0f + wi) : wi);
      }
      const float out_v = res_m[i] * scale;
      if (ym) ym[i] = out_v;
      if (hm) hm[i] = __float2half_rn(out_v);
    }
  }
}

// High-MLP Register-Resident Hopper PDL PostNorm+Residual+NextRMSNorm+FP16 (`D <= 8192`, ALL `M`):
//   - Small `M <= 132` (`NTHREADS=1024, MAX_K=1..2, PRELOAD_W=true, MIN_BLOCKS=1`):
//       4x more warps/SM (32 warps) collapses `k=0..7` -> `1..2`, pre-loads cold norm weights BEFORE
//       `pdl_wait()`, overlaps `sub_gpu` + `residual` L2 loads in Pass 1 (`0` global reads in Pass 2/3).
//   - Large `M > 132` (`PRELOAD_W=false`: `<256, 4, false, 4>` for `D<=4096` / `<512, 4, false, 2>` for `D<=8192`):
//       Norm weights (`<= 64 KB`) stay L1/L2-hot across all `M` CTAs (0 weight-cache regs -> `<= 50` regs,
//       `0 B` spills, 2-4 CTAs/SM = 32 warps/SM, 2-4x lighter `__syncthreads()`, overlapped `sub_gpu` + `residual`
//       loads in Pass 1 -> `0` DRAM reads in Pass 2/3, vectorized `float4`/`uint2` stores!).
template <int NTHREADS, int MAX_K, bool PRELOAD_W = true, int MIN_BLOCKS = 1>
static __global__ void __launch_bounds__(NTHREADS, MIN_BLOCKS) k_postnorm_res_rmsnorm_f16_opt(
    float* AXD_PDL_RESTRICT residual, int ldr,
    const float* AXD_PDL_RESTRICT sub_gpu, int lds,
    const float* AXD_PDL_RESTRICT sub_cpu, int ldc,
    const float* __restrict__ post_norm_w,
    const float* __restrict__ block_exit_scalar_ptr,
    const float* __restrict__ next_norm_w,
    int D, float post_eps, float next_eps, bool norm_add_unit,
    float* AXD_PDL_RESTRICT y_f32, int ldy,
    __half* AXD_PDL_RESTRICT y_f16) {
  static constexpr int kW = NTHREADS >> 5;
  __shared__ float warp_sums[kW];
  __shared__ float s_bcast;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int D4 = D >> 2;

  float* res_m = residual + static_cast<size_t>(m) * ldr;
  const float* gpu_m = sub_gpu + static_cast<size_t>(m) * lds;
  const float* cpu_m = sub_cpu ? (sub_cpu + static_cast<size_t>(m) * ldc) : nullptr;
  float* ym = y_f32 ? (y_f32 + static_cast<size_t>(m) * ldy) : nullptr;
  __half* hm = y_f16 ? (y_f16 + static_cast<size_t>(m) * D) : nullptr;
  const float l_scale = block_exit_scalar_ptr ? __ldg(block_exit_scalar_ptr) : 1.0f;

  // Pre-load read-only norm weights BEFORE `pdl_wait()` on small-M decode (`PRELOAD_W == true`).
  // For large-M prefill (`PRELOAD_W == false`), weights are L1/L2-resident across all M CTAs.
  float4 pw_reg[PRELOAD_W ? MAX_K : 1];
  float4 nw_reg[PRELOAD_W ? MAX_K : 1];
  const float4* pw4 = post_norm_w ? reinterpret_cast<const float4*>(post_norm_w) : nullptr;
  const float4* nw4 = next_norm_w ? reinterpret_cast<const float4*>(next_norm_w) : nullptr;
  if constexpr (PRELOAD_W) {
#pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
      const int i = tid + k * NTHREADS;
      if (i < D4) {
        if (pw4) pw_reg[k] = __ldg(pw4 + i);
        if (nw4) nw_reg[k] = __ldg(nw4 + i);
      }
    }
  } else {
    (void)pw_reg;
    (void)nw_reg;
  }

  axd_pdl_wait();

  float4* r4 = reinterpret_cast<float4*>(res_m);
  const float4* g4 = reinterpret_cast<const float4*>(gpu_m);
  const float4* c4 = cpu_m ? reinterpret_cast<const float4*>(cpu_m) : nullptr;
  float4 sub_reg[MAX_K];
  float4 res_reg[MAX_K];

  if (pw4) {
    // Pass 1: overlap `sub_gpu` (+ `sub_cpu`) AND `residual` loads simultaneously while summing `sq_post`!
    float sq_post = 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
      const int i = tid + k * NTHREADS;
      if (i < D4) {
        float4 v = g4[i];
        if (c4) {
          const float4 cv = c4[i];
          v.x += cv.x; v.y += cv.y; v.z += cv.z; v.w += cv.w;
        }
        sub_reg[k] = v;
        res_reg[k] = r4[i];
        sq_post = __fmaf_rn(v.x, v.x, sq_post);
        sq_post = __fmaf_rn(v.y, v.y, sq_post);
        sq_post = __fmaf_rn(v.z, v.z, sq_post);
        sq_post = __fmaf_rn(v.w, v.w, sq_post);
      }
    }
    sq_post = warp_reduce_sum(sq_post);
    if (lane == 0) warp_sums[warp] = sq_post;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < kW) ? warp_sums[lane] : 0.0f;
      tot = warp_reduce_sum(tot);
      if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + post_eps);
    }
    __syncthreads();
    const float post_inv_rms = s_bcast;

    // Pass 2: pure register ALU (0 DRAM reads!) -> update `residual` & accumulate `sq_next`.
    float sq_next = 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
      const int i = tid + k * NTHREADS;
      if (i < D4) {
        const float4 v = sub_reg[k];
        float4 pw;
        if constexpr (PRELOAD_W) {
          pw = pw_reg[k];
        } else {
          pw = __ldg(pw4 + i);
        }
        const float4 rv = res_reg[k];
        const float nw0 = norm_add_unit ? (1.0f + pw.x) : pw.x;
        const float nw1 = norm_add_unit ? (1.0f + pw.y) : pw.y;
        const float nw2 = norm_add_unit ? (1.0f + pw.z) : pw.z;
        const float nw3 = norm_add_unit ? (1.0f + pw.w) : pw.w;
        float4 rn;
        rn.x = (rv.x + v.x * (post_inv_rms * nw0)) * l_scale;
        rn.y = (rv.y + v.y * (post_inv_rms * nw1)) * l_scale;
        rn.z = (rv.z + v.z * (post_inv_rms * nw2)) * l_scale;
        rn.w = (rv.w + v.w * (post_inv_rms * nw3)) * l_scale;
        r4[i] = rn;
        res_reg[k] = rn;
        sq_next = __fmaf_rn(rn.x, rn.x, sq_next);
        sq_next = __fmaf_rn(rn.y, rn.y, sq_next);
        sq_next = __fmaf_rn(rn.z, rn.z, sq_next);
        sq_next = __fmaf_rn(rn.w, rn.w, sq_next);
      }
    }
    sq_next = warp_reduce_sum(sq_next);
    if (lane == 0) warp_sums[warp] = sq_next;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < kW) ? warp_sums[lane] : 0.0f;
      tot = warp_reduce_sum(tot);
      if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + next_eps);
    }
    __syncthreads();
  } else {
    // 2-norm model fast path (`post_norm_w == nullptr`): single pass residual update + `sq_next`!
    float sq_next = 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
      const int i = tid + k * NTHREADS;
      if (i < D4) {
        float4 v = g4[i];
        if (c4) {
          const float4 cv = c4[i];
          v.x += cv.x; v.y += cv.y; v.z += cv.z; v.w += cv.w;
        }
        const float4 rv = r4[i];
        float4 rn;
        rn.x = (rv.x + v.x) * l_scale;
        rn.y = (rv.y + v.y) * l_scale;
        rn.z = (rv.z + v.z) * l_scale;
        rn.w = (rv.w + v.w) * l_scale;
        r4[i] = rn;
        res_reg[k] = rn;
        sq_next = __fmaf_rn(rn.x, rn.x, sq_next);
        sq_next = __fmaf_rn(rn.y, rn.y, sq_next);
        sq_next = __fmaf_rn(rn.z, rn.z, sq_next);
        sq_next = __fmaf_rn(rn.w, rn.w, sq_next);
      }
    }
    sq_next = warp_reduce_sum(sq_next);
    if (lane == 0) warp_sums[warp] = sq_next;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < kW) ? warp_sums[lane] : 0.0f;
      tot = warp_reduce_sum(tot);
      if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + next_eps);
    }
    __syncthreads();
  }

  // Signal dependent consumer early so it launches + fetches cold weights while we emit `y_f32` / `y_f16`!
  const float next_inv_rms = s_bcast;
  axd_pdl_launch_dependents();

  float4* y4 = ym ? reinterpret_cast<float4*>(ym) : nullptr;
  uint2* h4 = hm ? reinterpret_cast<uint2*>(hm) : nullptr;
#pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    const int i = tid + k * NTHREADS;
    if (i < D4) {
      const float4 rv = res_reg[k];
      float4 ov;
      if (nw4) {
        float4 nw;
        if constexpr (PRELOAD_W) {
          nw = nw_reg[k];
        } else {
          nw = __ldg(nw4 + i);
        }
        ov.x = rv.x * (next_inv_rms * (norm_add_unit ? (1.0f + nw.x) : nw.x));
        ov.y = rv.y * (next_inv_rms * (norm_add_unit ? (1.0f + nw.y) : nw.y));
        ov.z = rv.z * (next_inv_rms * (norm_add_unit ? (1.0f + nw.z) : nw.z));
        ov.w = rv.w * (next_inv_rms * (norm_add_unit ? (1.0f + nw.w) : nw.w));
      } else {
        ov.x = rv.x * next_inv_rms;
        ov.y = rv.y * next_inv_rms;
        ov.z = rv.z * next_inv_rms;
        ov.w = rv.w * next_inv_rms;
      }
      if (y4) y4[i] = ov;
      if (h4) {
        const __half2 h01 = __floats2half2_rn(ov.x, ov.y);
        const __half2 h23 = __floats2half2_rn(ov.z, ov.w);
        h4[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                           *reinterpret_cast<const uint32_t*>(&h23));
      }
    }
  }
}

inline void launch_postnorm_res_rmsnorm_f16(
    cudaStream_t stream, int M,
    float* residual, int ldr,
    const float* sub_gpu, int lds,
    const float* sub_cpu, int ldc,
    const float* post_norm_w,
    const float* block_exit_scalar_ptr,
    const float* next_norm_w,
    int D, float post_eps, float next_eps, bool norm_add_unit,
    float* y_f32, int ldy, __half* y_f16) {
  if (M <= 0) return;
  const bool vec4 = ((D & 3) == 0) && ((ldr & 3) == 0) && ((lds & 3) == 0) &&
                    (!sub_cpu || (ldc & 3) == 0) && (!y_f32 || (ldy & 3) == 0);
  const int D4 = D >> 2;
  const bool use_opt_base = vec4 && (D4 > 0) && (D4 <= 2048) && axd_hopper_norm_v2_enabled();
  const bool use_opt_1024 = use_opt_base && (M <= 132);
  const bool use_opt_large = use_opt_base && (M > 132);
#if defined(CX_ARCH_PACK_HOPPER)
  const bool use_pdl = axd_hopper_pdl_active(stream);
  if (use_opt_1024) {
    if (D4 <= 1024) {
      if (use_pdl) {
        (void)vx::arch::hopper::launch_kernel_pdl(
            k_postnorm_res_rmsnorm_f16_opt<1024, 1, true, 1>, dim3(static_cast<unsigned>(M)), dim3(1024u), 0u, stream, true,
            residual, ldr, sub_gpu, lds, sub_cpu, ldc, post_norm_w, block_exit_scalar_ptr,
            next_norm_w, D, post_eps, next_eps, norm_add_unit, y_f32, ldy, y_f16);
      } else {
        k_postnorm_res_rmsnorm_f16_opt<1024, 1, true, 1><<<static_cast<unsigned>(M), 1024, 0, stream>>>(
            residual, ldr, sub_gpu, lds, sub_cpu, ldc, post_norm_w, block_exit_scalar_ptr,
            next_norm_w, D, post_eps, next_eps, norm_add_unit, y_f32, ldy, y_f16);
      }
      return;
    }
    if (use_pdl) {
      (void)vx::arch::hopper::launch_kernel_pdl(
          k_postnorm_res_rmsnorm_f16_opt<1024, 2, true, 1>, dim3(static_cast<unsigned>(M)), dim3(1024u), 0u, stream, true,
          residual, ldr, sub_gpu, lds, sub_cpu, ldc, post_norm_w, block_exit_scalar_ptr,
          next_norm_w, D, post_eps, next_eps, norm_add_unit, y_f32, ldy, y_f16);
    } else {
      k_postnorm_res_rmsnorm_f16_opt<1024, 2, true, 1><<<static_cast<unsigned>(M), 1024, 0, stream>>>(
          residual, ldr, sub_gpu, lds, sub_cpu, ldc, post_norm_w, block_exit_scalar_ptr,
          next_norm_w, D, post_eps, next_eps, norm_add_unit, y_f32, ldy, y_f16);
    }
    return;
  }
  if (use_opt_large) {
    if (D4 <= 1024) {
      if (use_pdl) {
        (void)vx::arch::hopper::launch_kernel_pdl(
            k_postnorm_res_rmsnorm_f16_opt<256, 4, false, 4>, dim3(static_cast<unsigned>(M)), dim3(256u), 0u, stream, true,
            residual, ldr, sub_gpu, lds, sub_cpu, ldc, post_norm_w, block_exit_scalar_ptr,
            next_norm_w, D, post_eps, next_eps, norm_add_unit, y_f32, ldy, y_f16);
      } else {
        k_postnorm_res_rmsnorm_f16_opt<256, 4, false, 4><<<static_cast<unsigned>(M), 256, 0, stream>>>(
            residual, ldr, sub_gpu, lds, sub_cpu, ldc, post_norm_w, block_exit_scalar_ptr,
            next_norm_w, D, post_eps, next_eps, norm_add_unit, y_f32, ldy, y_f16);
      }
      return;
    }
    if (use_pdl) {
      (void)vx::arch::hopper::launch_kernel_pdl(
          k_postnorm_res_rmsnorm_f16_opt<512, 4, false, 2>, dim3(static_cast<unsigned>(M)), dim3(512u), 0u, stream, true,
          residual, ldr, sub_gpu, lds, sub_cpu, ldc, post_norm_w, block_exit_scalar_ptr,
          next_norm_w, D, post_eps, next_eps, norm_add_unit, y_f32, ldy, y_f16);
    } else {
      k_postnorm_res_rmsnorm_f16_opt<512, 4, false, 2><<<static_cast<unsigned>(M), 512, 0, stream>>>(
          residual, ldr, sub_gpu, lds, sub_cpu, ldc, post_norm_w, block_exit_scalar_ptr,
          next_norm_w, D, post_eps, next_eps, norm_add_unit, y_f32, ldy, y_f16);
    }
    return;
  }
  if (use_pdl) {
    (void)vx::arch::hopper::launch_kernel_pdl(
        k_postnorm_res_rmsnorm_f16, dim3(static_cast<unsigned>(M)), dim3(256u), 0u, stream, true,
        residual, ldr, sub_gpu, lds, sub_cpu, ldc, post_norm_w, block_exit_scalar_ptr,
        next_norm_w, D, post_eps, next_eps, norm_add_unit, y_f32, ldy, y_f16);
    return;
  }
#else
  if (use_opt_1024) {
    if (D4 <= 1024) {
      k_postnorm_res_rmsnorm_f16_opt<1024, 1, true, 1><<<static_cast<unsigned>(M), 1024, 0, stream>>>(
          residual, ldr, sub_gpu, lds, sub_cpu, ldc, post_norm_w, block_exit_scalar_ptr,
          next_norm_w, D, post_eps, next_eps, norm_add_unit, y_f32, ldy, y_f16);
    } else {
      k_postnorm_res_rmsnorm_f16_opt<1024, 2, true, 1><<<static_cast<unsigned>(M), 1024, 0, stream>>>(
          residual, ldr, sub_gpu, lds, sub_cpu, ldc, post_norm_w, block_exit_scalar_ptr,
          next_norm_w, D, post_eps, next_eps, norm_add_unit, y_f32, ldy, y_f16);
    }
    return;
  }
  if (use_opt_large) {
    if (D4 <= 1024) {
      k_postnorm_res_rmsnorm_f16_opt<256, 4, false, 4><<<static_cast<unsigned>(M), 256, 0, stream>>>(
          residual, ldr, sub_gpu, lds, sub_cpu, ldc, post_norm_w, block_exit_scalar_ptr,
          next_norm_w, D, post_eps, next_eps, norm_add_unit, y_f32, ldy, y_f16);
    } else {
      k_postnorm_res_rmsnorm_f16_opt<512, 4, false, 2><<<static_cast<unsigned>(M), 512, 0, stream>>>(
          residual, ldr, sub_gpu, lds, sub_cpu, ldc, post_norm_w, block_exit_scalar_ptr,
          next_norm_w, D, post_eps, next_eps, norm_add_unit, y_f32, ldy, y_f16);
    }
    return;
  }
#endif
  k_postnorm_res_rmsnorm_f16<<<static_cast<unsigned>(M), 256, 0, stream>>>(
      residual, ldr, sub_gpu, lds, sub_cpu, ldc, post_norm_w, block_exit_scalar_ptr,
      next_norm_w, D, post_eps, next_eps, norm_add_unit, y_f32, ldy, y_f16);
}

// ---- 7. Final Logit Multiplier + Softcap + Fast Multi-CTA Device Argmax per Row ----
inline constexpr int kFastArgmaxChunks = 64;

static __global__ void __launch_bounds__(256) k_fast_argmax_stage1(
    float* __restrict__ logits, int n_vocab, float softcap, float output_multiplier,
    bool write_scaled_logits,
    float* __restrict__ part_val, int32_t* __restrict__ part_idx) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int chunk_id = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* row = logits + static_cast<size_t>(m) * n_vocab;
  float best_v = -1e38f;
  int32_t best_i = 0x7FFFFFFF;
  const bool modify_inplace = write_scaled_logits && ((output_multiplier != 1.0f) || (softcap > 0.0f));
  const int stride = kFastArgmaxChunks * 256;

  if (!modify_inplace && (n_vocab & 3) == 0) {
    // Pure read-only argmax fast path (softcap * tanh(v * mult / softcap) is strictly monotonic for mult > 0!):
    // Zero `tanhf()` calls, zero HBM2 stores, 128-bit coalesced `float4` loads across 64 CTAs/row!
    const int n4 = n_vocab >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i4 = chunk_id * 256 + tid; i4 < n4; i4 += stride) {
      const float4 v4 = __ldg(row4 + i4);
      const int base = i4 << 2;
      if (v4.x > best_v || (v4.x == best_v && base + 0 < best_i)) { best_v = v4.x; best_i = base + 0; }
      if (v4.y > best_v || (v4.y == best_v && base + 1 < best_i)) { best_v = v4.y; best_i = base + 1; }
      if (v4.z > best_v || (v4.z == best_v && base + 2 < best_i)) { best_v = v4.z; best_i = base + 2; }
      if (v4.w > best_v || (v4.w == best_v && base + 3 < best_i)) { best_v = v4.w; best_i = base + 3; }
    }
  } else {
    for (int i = chunk_id * 256 + tid; i < n_vocab; i += stride) {
      float v = row[i] * output_multiplier;
      if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
      if (modify_inplace) row[i] = v;
      if (v > best_v || (v == best_v && i < best_i)) {
        best_v = v;
        best_i = i;
      }
    }
  }

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 8) ? s_val[lane] : -1e38f;
    int32_t idx = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, mask);
      if (ov > v || (ov == v && oi < idx)) {
        v = ov;
        idx = oi;
      }
    }
    if (lane == 0) {
      const size_t out_off = static_cast<size_t>(m) * kFastArgmaxChunks + chunk_id;
      part_val[out_off] = v;
      part_idx[out_off] = (idx == 0x7FFFFFFF) ? 0 : idx;
    }
  }
}

static __global__ void __launch_bounds__(64) k_fast_argmax_stage2(
    const float* __restrict__ part_val, const int32_t* __restrict__ part_idx,
    int32_t* __restrict__ argmax_out,
    float* __restrict__ argmax_val_out = nullptr) {
  __shared__ float s_val[2];
  __shared__ int32_t s_idx[2];
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float v = part_val[static_cast<size_t>(m) * kFastArgmaxChunks + tid];
  int32_t idx = part_idx[static_cast<size_t>(m) * kFastArgmaxChunks + tid];
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, mask);
    if (ov > v || (ov == v && oi < idx)) {
      v = ov;
      idx = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = v;
    s_idx[warp] = idx;
  }
  __syncthreads();
  if (tid == 0) {
    const float v0 = s_val[0], v1 = s_val[1];
    const int32_t i0 = s_idx[0], i1 = s_idx[1];
    const bool take1 = (v1 > v0 || (v1 == v0 && i1 < i0));
    if (argmax_out) argmax_out[m] = take1 ? i1 : i0;
    if (argmax_val_out) argmax_val_out[m] = take1 ? v1 : v0;
  }
}

static __global__ void __launch_bounds__(256) k_logit_softcap_and_argmax(
    float* __restrict__ logits, int n_vocab, float softcap,
    int32_t* __restrict__ argmax_out,
    float output_multiplier = 1.0f,
    bool write_scaled_logits = true,
    float* __restrict__ argmax_val_out = nullptr) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* row = logits + static_cast<size_t>(m) * n_vocab;
  float best_v = -1e38f;
  int32_t best_i = 0;
  const bool modify_inplace = write_scaled_logits && ((output_multiplier != 1.0f) || (softcap > 0.0f));

  for (int i = tid; i < n_vocab; i += 256) {
    float v = row[i] * output_multiplier;
    if (softcap > 0.0f) {
      v = softcap * tanhf(v / softcap);
    }
    if (modify_inplace) row[i] = v;
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 8) ? s_val[lane] : -1e38f;
    int32_t idx = (lane < 8) ? s_idx[lane] : 0;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, mask);
      if (ov > v || (ov == v && oi < idx)) {
        v = ov;
        idx = oi;
      }
    }
    if (lane == 0) {
      if (argmax_out) argmax_out[m] = idx;
      if (argmax_val_out) argmax_val_out[m] = v;
    }
  }
}

inline void launch_logit_softcap_and_argmax(cudaStream_t stream,
                                            float* d_logits, int logit_rows, int n_vocab,
                                            float softcap, int32_t* d_argmax,
                                            float output_multiplier,
                                            bool need_scaled_logits,
                                            float* d_part_val = nullptr,
                                            int32_t* d_part_idx = nullptr,
                                            float* d_argmax_val = nullptr) {
  if (logit_rows <= 0) return;
  if (d_part_val != nullptr && d_part_idx != nullptr && n_vocab >= 4096 && output_multiplier > 0.0f) {
    const dim3 g1(static_cast<unsigned>(kFastArgmaxChunks), static_cast<unsigned>(logit_rows));
    k_fast_argmax_stage1<<<g1, 256, 0, stream>>>(
        d_logits, n_vocab, softcap, output_multiplier, need_scaled_logits, d_part_val, d_part_idx);
    if (d_argmax != nullptr || d_argmax_val != nullptr) {
      k_fast_argmax_stage2<<<static_cast<unsigned>(logit_rows), 64, 0, stream>>>(
          d_part_val, d_part_idx, d_argmax, d_argmax_val);
    }
    return;
  }
  k_logit_softcap_and_argmax<<<static_cast<unsigned>(logit_rows), 256, 0, stream>>>(
      d_logits, n_vocab, softcap, d_argmax, output_multiplier, need_scaled_logits, d_argmax_val);
}

// ============================================================================================================
// GPU Zero-Full-Vocab-D2H Top-20 Extraction (Bit-Exact for VoltaXceed Adaptive Relaxed Acceptance `verify_relaxed`)
// ============================================================================================================
inline constexpr int kTopK20 = 20;
inline constexpr int kTopK20Chunks = 128;  // 128 * 256 * 16 = supports up to 524,288 vocab in registers

static __global__ void __launch_bounds__(256) k_logit_softcap_topk20_stage1(
    float* __restrict__ logits, int n_vocab, float softcap, float output_multiplier,
    bool need_scaled_logits,
    float* __restrict__ s1_val, int32_t* __restrict__ s1_idx) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  __shared__ int32_t s_win_idx;

  const int chunk_id = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float* row = logits + static_cast<size_t>(m) * n_vocab;
  const bool modify = (output_multiplier != 1.0f) || (softcap > 0.0f);
  const int stride = kTopK20Chunks * 256;

  float my_v[16];
  int32_t my_i[16];
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const int i = chunk_id * 256 + tid + s * stride;
    if (i < n_vocab) {
      float v = row[i] * output_multiplier;
      if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
      if (need_scaled_logits && modify) row[i] = v;
      const bool fin = isfinite(v);
      my_v[s] = fin ? v : -1e38f;
      my_i[s] = fin ? i : 0x7FFFFFFF;
    } else {
      my_v[s] = -1e38f;
      my_i[s] = 0x7FFFFFFF;
    }
  }

  const size_t out_base = (static_cast<size_t>(m) * kTopK20Chunks + chunk_id) * kTopK20;
  for (int pick = 0; pick < kTopK20; ++pick) {
    float best_v = -1e38f;
    int32_t best_i = 0x7FFFFFFF;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const int32_t idx = my_i[s];
      if (idx != 0x7FFFFFFF) {
        const float v = my_v[s];
        if (best_i == 0x7FFFFFFF || v > best_v || (v == best_v && idx < best_i)) {
          best_v = v;
          best_i = idx;
        }
      }
    }

    float wv = best_v;
    int32_t wi = best_i;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, mask);
      if (oi != 0x7FFFFFFF && (wi == 0x7FFFFFFF || ov > wv || (ov == wv && oi < wi))) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      s_val[warp] = wv;
      s_idx[warp] = wi;
    }
    __syncthreads();

    if (warp == 0) {
      float gv = (lane < 8) ? s_val[lane] : -1e38f;
      int32_t gi = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
#pragma unroll
      for (int mask = 4; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, mask);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, mask);
        if (oi != 0x7FFFFFFF && (gi == 0x7FFFFFFF || ov > gv || (ov == gv && oi < gi))) {
          gv = ov;
          gi = oi;
        }
      }
      if (lane == 0) {
        s_win_idx = gi;
        s1_val[out_base + pick] = gv;
        s1_idx[out_base + pick] = gi;
      }
    }
    __syncthreads();

    const int32_t win_i = s_win_idx;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      if (my_i[s] == win_i) {
        my_v[s] = -1e38f;
        my_i[s] = 0x7FFFFFFF;
      }
    }
    __syncthreads();
  }
}

static __global__ void __launch_bounds__(256) k_logit_softcap_topk20_stage2(
    const float* __restrict__ s1_val, const int32_t* __restrict__ s1_idx,
    float* __restrict__ out_val, int32_t* __restrict__ out_idx,
    int32_t* __restrict__ argmax_out) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  __shared__ int32_t s_win_idx;

  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  constexpr int kTotalCands = kTopK20Chunks * kTopK20;  // 2560 = 10 per thread
  const size_t in_base = static_cast<size_t>(m) * kTotalCands;
  float my_v[10];
  int32_t my_i[10];
#pragma unroll
  for (int s = 0; s < 10; ++s) {
    const int c = s * 256 + tid;
    my_v[s] = s1_val[in_base + c];
    my_i[s] = s1_idx[in_base + c];
  }

  const size_t out_base = static_cast<size_t>(m) * kTopK20;
  for (int pick = 0; pick < kTopK20; ++pick) {
    float best_v = -1e38f;
    int32_t best_i = 0x7FFFFFFF;
    int best_slot = -1;
#pragma unroll
    for (int s = 0; s < 10; ++s) {
      const int32_t idx = my_i[s];
      if (idx == 0x7FFFFFFF) continue;
      const float v = my_v[s];
      if (best_i == 0x7FFFFFFF || v > best_v || (v == best_v && idx < best_i)) {
        best_v = v;
        best_i = idx;
        best_slot = s;
      }
    }

    float wv = best_v;
    int32_t wi = best_i;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, mask);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, mask);
      if (oi != 0x7FFFFFFF && (wi == 0x7FFFFFFF || ov > wv || (ov == wv && oi < wi))) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      s_val[warp] = wv;
      s_idx[warp] = wi;
    }
    __syncthreads();

    if (warp == 0) {
      float gv = (lane < 8) ? s_val[lane] : -1e38f;
      int32_t gi = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
#pragma unroll
      for (int mask = 4; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, gv, mask);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, gi, mask);
        if (oi != 0x7FFFFFFF && (gi == 0x7FFFFFFF || ov > gv || (ov == gv && oi < gi))) {
          gv = ov;
          gi = oi;
        }
      }
      if (lane == 0) {
        s_win_idx = gi;
        out_val[out_base + pick] = gv;
        out_idx[out_base + pick] = (gi == 0x7FFFFFFF) ? -1 : gi;
        if (pick == 0 && argmax_out) argmax_out[m] = (gi == 0x7FFFFFFF) ? 0 : gi;
      }
    }
    __syncthreads();

    if (best_slot >= 0 && best_i == s_win_idx) {
      my_v[best_slot] = -1e38f;
      my_i[best_slot] = 0x7FFFFFFF;
    }
    __syncthreads();
  }
}

inline void launch_logit_softcap_and_topk20(cudaStream_t stream,
                                            float* d_logits, int logit_rows, int n_vocab,
                                            float softcap, float output_multiplier,
                                            bool need_scaled_logits,
                                            float* d_s1_val, int32_t* d_s1_idx,
                                            float* d_out_val, int32_t* d_out_idx,
                                            int32_t* d_argmax) {
  if (logit_rows <= 0) return;
  const dim3 g1(static_cast<unsigned>(kTopK20Chunks), static_cast<unsigned>(logit_rows));
  k_logit_softcap_topk20_stage1<<<g1, 256, 0, stream>>>(
      d_logits, n_vocab, softcap, output_multiplier, need_scaled_logits, d_s1_val, d_s1_idx);
  k_logit_softcap_topk20_stage2<<<static_cast<unsigned>(logit_rows), 256, 0, stream>>>(
      d_s1_val, d_s1_idx, d_out_val, d_out_idx, d_argmax);
}

// ============================================================================================================
// GPU Zero-Full-Vocab-D2H Exact Lossless SpecInfer Softmax Query + Residual Categorical Sampler (`T > 0`)
// ============================================================================================================
inline constexpr int kSpecProbChunks = 64;
inline constexpr int kSpecMaxRows = 32;
inline constexpr int kSpecMaxQueryEdges = 64;
inline constexpr int kSpecMaxSparseSub = 64;

struct DevEdgeQuery64 {
  int count;
  int32_t row[kSpecMaxQueryEdges];
  int32_t tok[kSpecMaxQueryEdges];
};

struct DevTokList64 {
  int count;
  int32_t ids[kSpecMaxQueryEdges];
};

struct DevSparseSub64 {
  int count;
  int32_t ids[kSpecMaxSparseSub];
  float probs[kSpecMaxSparseSub];
};

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
  }
  return v;
}

__device__ __forceinline__ float spec_apply_logit(float raw, float mult, float softcap) {
  float v = raw * mult;
  if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
  return v;
}

__device__ __forceinline__ bool spec_mask_allowed(const uint64_t* row_mask, int mask_words, int tok) {
  if (!row_mask) return true;
  const int w = tok >> 6;
  if (w >= mask_words) return false;
  return ((__ldg(row_mask + w) >> (tok & 63)) & 1ull) != 0ull;
}

// Single-pass online safe softmax (`min_p <= 0`): computes `(chunk_max, chunk_sum_f64)` in 1 coalesced HBM read!
static __global__ void __launch_bounds__(256) k_spec_softmax_online_s1(
    const float* __restrict__ logits, int n_vocab,
    float mult, float softcap, float inv_t,
    const uint64_t* __restrict__ allowed_masks, int mask_words,
    float* __restrict__ part_max, double* __restrict__ part_sum) {
  __shared__ float s_max[8];
  __shared__ double s_sum[8];
  const int chunk_id = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* row = logits + static_cast<size_t>(m) * n_vocab;
  const uint64_t* row_mask = allowed_masks ? (allowed_masks + static_cast<size_t>(m) * mask_words) : nullptr;
  const int stride = kSpecProbChunks * 256;

  float l_max = -1e38f;
  double l_sum = 0.0;
  auto push_val = [&](float raw, int idx) {
    if (!spec_mask_allowed(row_mask, mask_words, idx)) return;
    const float v = spec_apply_logit(raw, mult, softcap);
    if (v <= -1e30f || !isfinite(v)) return;
    const float s = v * inv_t;
    if (l_sum == 0.0) {
      l_max = s;
      l_sum = 1.0;
    } else if (s > l_max) {
      l_sum = l_sum * exp(static_cast<double>(l_max - s)) + 1.0;
      l_max = s;
    } else {
      l_sum += static_cast<double>(expf(s - l_max));
    }
  };

  if (!row_mask && (n_vocab & 3) == 0) {
    const int n4 = n_vocab >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i4 = chunk_id * 256 + tid; i4 < n4; i4 += stride) {
      const float4 v4 = __ldg(row4 + i4);
      const int b = i4 << 2;
      push_val(v4.x, b + 0);
      push_val(v4.y, b + 1);
      push_val(v4.z, b + 2);
      push_val(v4.w, b + 3);
    }
  } else {
    for (int i = chunk_id * 256 + tid; i < n_vocab; i += stride) {
      push_val(__ldg(row + i), i);
    }
  }

  float w_max = warp_reduce_max(l_max);
  double adj = (l_sum > 0.0) ? (l_sum * exp(static_cast<double>(l_max - w_max))) : 0.0;
  double w_sum = warp_reduce_sum_f64(adj);
  if (lane == 0) {
    s_max[warp] = w_max;
    s_sum[warp] = w_sum;
  }
  __syncthreads();

  if (warp == 0) {
    float bm = (lane < 8) ? s_max[lane] : -1e38f;
    double bs = (lane < 8) ? s_sum[lane] : 0.0;
    float c_max = bm;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) c_max = fmaxf(c_max, __shfl_xor_sync(0xFFFFFFFFu, c_max, mask));
    double cs = (bs > 0.0) ? (bs * exp(static_cast<double>(bm - c_max))) : 0.0;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) cs += __shfl_xor_sync(0xFFFFFFFFu, cs, mask);
    if (lane == 0) {
      const size_t off = static_cast<size_t>(m) * kSpecProbChunks + chunk_id;
      part_max[off] = c_max;
      part_sum[off] = cs;
    }
  }
}

// Pass 1 for `min_p > 0`: find exact per-chunk max of scaled logits (`v * inv_t`).
static __global__ void __launch_bounds__(256) k_spec_softmax_max_s1(
    const float* __restrict__ logits, int n_vocab,
    float mult, float softcap, float inv_t,
    const uint64_t* __restrict__ allowed_masks, int mask_words,
    float* __restrict__ part_max) {
  __shared__ float s_max[8];
  const int chunk_id = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* row = logits + static_cast<size_t>(m) * n_vocab;
  const uint64_t* row_mask = allowed_masks ? (allowed_masks + static_cast<size_t>(m) * mask_words) : nullptr;
  const int stride = kSpecProbChunks * 256;

  float l_max = -1e38f;
  for (int i = chunk_id * 256 + tid; i < n_vocab; i += stride) {
    if (!spec_mask_allowed(row_mask, mask_words, i)) continue;
    const float v = spec_apply_logit(__ldg(row + i), mult, softcap);
    if (v > -1e30f && isfinite(v)) l_max = fmaxf(l_max, v * inv_t);
  }
  l_max = warp_reduce_max(l_max);
  if (lane == 0) s_max[warp] = l_max;
  __syncthreads();
  if (warp == 0) {
    float cm = (lane < 8) ? s_max[lane] : -1e38f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) cm = fmaxf(cm, __shfl_xor_sync(0xFFFFFFFFu, cm, mask));
    if (lane == 0) part_max[static_cast<size_t>(m) * kSpecProbChunks + chunk_id] = cm;
  }
}

static __global__ void __launch_bounds__(64) k_spec_softmax_reduce_max(
    const float* __restrict__ part_max, float* __restrict__ row_max) {
  __shared__ float s_max[2];
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float v = warp_reduce_max(part_max[static_cast<size_t>(m) * kSpecProbChunks + tid]);
  if (lane == 0) s_max[warp] = v;
  __syncthreads();
  if (tid == 0) {
    const float gm = fmaxf(s_max[0], s_max[1]);
    row_max[m] = (gm <= -1e30f) ? 0.0f : gm;
  }
}

// Pass 2 for `min_p > 0`: accumulate `exp(v * inv_t - row_max)` keeping only elements with `e >= min_p`.
static __global__ void __launch_bounds__(256) k_spec_softmax_minp_sum_s1(
    const float* __restrict__ logits, int n_vocab,
    float mult, float softcap, float inv_t, float min_p,
    const uint64_t* __restrict__ allowed_masks, int mask_words,
    const float* __restrict__ row_max, double* __restrict__ part_sum) {
  __shared__ double s_sum[8];
  const int chunk_id = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* row = logits + static_cast<size_t>(m) * n_vocab;
  const uint64_t* row_mask = allowed_masks ? (allowed_masks + static_cast<size_t>(m) * mask_words) : nullptr;
  const float mx = row_max[m];
  const int stride = kSpecProbChunks * 256;

  double l_sum = 0.0;
  for (int i = chunk_id * 256 + tid; i < n_vocab; i += stride) {
    if (!spec_mask_allowed(row_mask, mask_words, i)) continue;
    const float v = spec_apply_logit(__ldg(row + i), mult, softcap);
    if (v <= -1e30f || !isfinite(v)) continue;
    const float e = expf(v * inv_t - mx);
    if (e >= min_p) l_sum += static_cast<double>(e);
  }
  l_sum = warp_reduce_sum_f64(l_sum);
  if (lane == 0) s_sum[warp] = l_sum;
  __syncthreads();
  if (warp == 0) {
    double cs = (lane < 8) ? s_sum[lane] : 0.0;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) cs += __shfl_xor_sync(0xFFFFFFFFu, cs, mask);
    if (lane == 0) part_sum[static_cast<size_t>(m) * kSpecProbChunks + chunk_id] = cs;
  }
}

// Stage 2: reduce 64 chunks per row into `(row_max[m], row_Z[m])` (supports both online & min_p modes).
static __global__ void __launch_bounds__(64) k_spec_softmax_reduce_s2(
    const float* __restrict__ part_max, const double* __restrict__ part_sum,
    bool online_mode,
    float* __restrict__ row_max, double* __restrict__ row_Z) {
  __shared__ float s_max[2];
  __shared__ double s_sum[2];
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t off = static_cast<size_t>(m) * kSpecProbChunks + tid;

  if (online_mode) {
    const float lm = part_max[off];
    const double ls = part_sum[off];
    const float wm = warp_reduce_max(lm);
    const double ws = warp_reduce_sum_f64((ls > 0.0) ? (ls * exp(static_cast<double>(lm - wm))) : 0.0);
    if (lane == 0) {
      s_max[warp] = wm;
      s_sum[warp] = ws;
    }
    __syncthreads();
    if (tid == 0) {
      const float gm = fmaxf(s_max[0], s_max[1]);
      double gz = 0.0;
      if (s_sum[0] > 0.0) gz += s_sum[0] * exp(static_cast<double>(s_max[0] - gm));
      if (s_sum[1] > 0.0) gz += s_sum[1] * exp(static_cast<double>(s_max[1] - gm));
      row_max[m] = (gz > 0.0 && gm > -1e30f) ? gm : 0.0f;
      row_Z[m] = gz;
    }
  } else {
    const double ws = warp_reduce_sum_f64(part_sum[off]);
    if (lane == 0) s_sum[warp] = ws;
    __syncthreads();
    if (tid == 0) {
      row_Z[m] = s_sum[0] + s_sum[1];
    }
  }
}

// Gather exact probabilities for up to 64 `(row[i], tok[i])` tree edges in 1 CTA (`~3 us`).
static __global__ void __launch_bounds__(64) k_spec_gather_edge_probs(
    const float* __restrict__ logits, int n_vocab,
    float mult, float softcap, float inv_t, float min_p,
    const uint64_t* __restrict__ allowed_masks, int mask_words,
    const float* __restrict__ row_max, const double* __restrict__ row_Z,
    DevEdgeQuery64 q, float* __restrict__ edge_probs_out) {
  const int i = static_cast<int>(threadIdx.x);
  if (i >= q.count) return;
  const int r = q.row[i];
  const int tk = q.tok[i];
  if (tk < 0 || tk >= n_vocab) {
    edge_probs_out[i] = 0.0f;
    return;
  }
  const double Z = row_Z[r];
  if (Z <= 1e-30) {
    edge_probs_out[i] = 0.0f;
    return;
  }
  const uint64_t* rmask = allowed_masks ? (allowed_masks + static_cast<size_t>(r) * mask_words) : nullptr;
  if (!spec_mask_allowed(rmask, mask_words, tk)) {
    edge_probs_out[i] = 0.0f;
    return;
  }
  const float v = spec_apply_logit(logits[static_cast<size_t>(r) * n_vocab + tk], mult, softcap);
  if (v <= -1e30f || !isfinite(v)) {
    edge_probs_out[i] = 0.0f;
    return;
  }
  const float e = expf(v * inv_t - row_max[r]);
  if (min_p > 0.0f && min_p < 1.0f && e < min_p) {
    edge_probs_out[i] = 0.0f;
    return;
  }
  edge_probs_out[i] = static_cast<float>(static_cast<double>(e) / Z);
}

// Gather exact probabilities for up to 64 token IDs on one row (for multi-branch SpecInfer residual Z).
static __global__ void __launch_bounds__(64) k_spec_gather_row_tok_probs(
    const float* __restrict__ logits_row, int n_vocab,
    float mult, float softcap, float inv_t, float min_p,
    const uint64_t* __restrict__ row_mask, int mask_words,
    float row_max, double row_Z,
    DevTokList64 toks, float* __restrict__ probs_out) {
  const int i = static_cast<int>(threadIdx.x);
  if (i >= toks.count) return;
  const int tk = toks.ids[i];
  if (tk < 0 || tk >= n_vocab || row_Z <= 1e-30 || !spec_mask_allowed(row_mask, mask_words, tk)) {
    probs_out[i] = 0.0f;
    return;
  }
  const float v = spec_apply_logit(logits_row[tk], mult, softcap);
  if (v <= -1e30f || !isfinite(v)) {
    probs_out[i] = 0.0f;
    return;
  }
  const float e = expf(v * inv_t - row_max);
  if (min_p > 0.0f && min_p < 1.0f && e < min_p) {
    probs_out[i] = 0.0f;
    return;
  }
  probs_out[i] = static_cast<float>(static_cast<double>(e) / row_Z);
}

// Single-row non-destructive multiplier + softcap copy helper for `copy_logit_row`.
static __global__ void __launch_bounds__(256) k_spec_scale_softcap_copy_row(
    const float* __restrict__ src, int n_vocab, float mult, float softcap,
    float* __restrict__ dst) {
  const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (i < n_vocab) {
    dst[i] = spec_apply_logit(__ldg(src + i), mult, softcap);
  }
}

// Residual Sampler Stage 1 (`<<<64, 256>>>`): contiguous chunks `[c*cs, min(V, (c+1)*cs))` -> FP64 `(rem_sum, orig_sum)`.
static __global__ void __launch_bounds__(256) k_spec_residual_chunk_sums(
    const float* __restrict__ logits_row, int n_vocab,
    float mult, float softcap, float inv_t, float min_p,
    float row_max, double inv_Z,
    const uint64_t* __restrict__ row_mask, int mask_words,
    DevSparseSub64 sub,
    double* __restrict__ chunk_rem, double* __restrict__ chunk_orig) {
  __shared__ int32_t s_sub_id[kSpecMaxSparseSub];
  __shared__ float s_sub_p[kSpecMaxSparseSub];
  __shared__ int s_sub_cnt;
  __shared__ double s_rem[8];
  __shared__ double s_orig[8];

  const int c = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int chunk_sz = (n_vocab + kSpecProbChunks - 1) / kSpecProbChunks;
  const int lo = c * chunk_sz;
  const int hi = min(n_vocab, lo + chunk_sz);

  if (tid == 0) {
    int cnt = 0;
    for (int k = 0; k < sub.count; ++k) {
      const int32_t id = sub.ids[k];
      if (id >= lo && id < hi) {
        s_sub_id[cnt] = id;
        s_sub_p[cnt] = sub.probs[k];
        ++cnt;
      }
    }
    s_sub_cnt = cnt;
  }
  __syncthreads();

  const int nsub = s_sub_cnt;
  const bool use_min_p = (min_p > 0.0f && min_p < 1.0f);
  double r_sum = 0.0;
  double o_sum = 0.0;

  for (int i = lo + tid; i < hi; i += 256) {
    if (!spec_mask_allowed(row_mask, mask_words, i)) continue;
    const float v = spec_apply_logit(__ldg(logits_row + i), mult, softcap);
    if (v <= -1e30f || !isfinite(v)) continue;
    const float e = expf(v * inv_t - row_max);
    if (use_min_p && e < min_p) continue;
    const float p0 = static_cast<float>(static_cast<double>(e) * inv_Z);
    o_sum += static_cast<double>(p0);
    float rem = p0;
    if (nsub > 0) {
      for (int k = 0; k < nsub; ++k) {
        if (s_sub_id[k] == i) {
          rem = fmaxf(0.0f, p0 - s_sub_p[k]);
          break;
        }
      }
    }
    r_sum += static_cast<double>(rem);
  }

  r_sum = warp_reduce_sum_f64(r_sum);
  o_sum = warp_reduce_sum_f64(o_sum);
  if (lane == 0) {
    s_rem[warp] = r_sum;
    s_orig[warp] = o_sum;
  }
  __syncthreads();

  if (warp == 0) {
    double br = (lane < 8) ? s_rem[lane] : 0.0;
    double bo = (lane < 8) ? s_orig[lane] : 0.0;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      br += __shfl_xor_sync(0xFFFFFFFFu, br, mask);
      bo += __shfl_xor_sync(0xFFFFFFFFu, bo, mask);
    }
    if (lane == 0) {
      chunk_rem[c] = br;
      chunk_orig[c] = bo;
    }
  }
}

// Residual Sampler Stage 2 (`<<<1, 256>>>`): exact cumulative CDF pick in token-index order `0 .. V-1` (`4 B` output!).
static __global__ void __launch_bounds__(256) k_spec_residual_pick_token(
    const float* __restrict__ logits_row, int n_vocab,
    float mult, float softcap, float inv_t, float min_p,
    float row_max, double inv_Z,
    const uint64_t* __restrict__ row_mask, int mask_words,
    DevSparseSub64 sub,
    const double* __restrict__ chunk_rem, const double* __restrict__ chunk_orig,
    double u_rand, int32_t* __restrict__ out_tok) {
  __shared__ int s_win_chunk;
  __shared__ int s_use_rem;
  __shared__ double s_rem_target;
  __shared__ int32_t s_sub_id[kSpecMaxSparseSub];
  __shared__ float s_sub_p[kSpecMaxSparseSub];
  __shared__ int s_sub_cnt;
  __shared__ double s_warp_tot[8];
  __shared__ int s_win_tid;
  __shared__ int s_last_nz;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int chunk_sz = (n_vocab + kSpecProbChunks - 1) / kSpecProbChunks;

  if (tid == 0) {
    double tot_rem = 0.0;
    double tot_orig = 0.0;
    for (int c = 0; c < kSpecProbChunks; ++c) {
      tot_rem += chunk_rem[c];
      tot_orig += chunk_orig[c];
    }
    const bool use_rem = (tot_rem > 1e-12);
    const double tot = use_rem ? tot_rem : tot_orig;
    const double* arr = use_rem ? chunk_rem : chunk_orig;
    const double target = u_rand * tot;

    int win_c = -1;
    int last_c = 0;
    double cum = 0.0;
    double pref_before = 0.0;
    for (int c = 0; c < kSpecProbChunks; ++c) {
      const double w = arr[c];
      if (w > 0.0) last_c = c;
      if (win_c < 0 && w > 0.0 && (cum + w) >= target) {
        win_c = c;
        pref_before = cum;
      }
      cum += w;
    }
    if (win_c < 0) {
      win_c = last_c;
      pref_before = 0.0;
      for (int c = 0; c < win_c; ++c) pref_before += arr[c];
    }
    s_win_chunk = win_c;
    s_use_rem = use_rem ? 1 : 0;
    s_rem_target = target - pref_before;

    const int lo = win_c * chunk_sz;
    const int hi = min(n_vocab, lo + chunk_sz);
    int cnt = 0;
    if (use_rem) {
      for (int k = 0; k < sub.count; ++k) {
        const int32_t id = sub.ids[k];
        if (id >= lo && id < hi) {
          s_sub_id[cnt] = id;
          s_sub_p[cnt] = sub.probs[k];
          ++cnt;
        }
      }
    }
    s_sub_cnt = cnt;
    s_last_nz = 0;
  }
  __syncthreads();

  const int win_c = s_win_chunk;
  const bool use_rem = (s_use_rem != 0);
  const int nsub = s_sub_cnt;
  const int lo = win_c * chunk_sz;
  const int hi = min(n_vocab, lo + chunk_sz);
  const bool use_min_p = (min_p > 0.0f && min_p < 1.0f);
  double rem_target = s_rem_target;
  int32_t last_nz = 0;

  for (int base = lo; base < hi; base += 256) {
    const int idx = base + tid;
    double w = 0.0;
    if (idx < hi && spec_mask_allowed(row_mask, mask_words, idx)) {
      const float v = spec_apply_logit(__ldg(logits_row + idx), mult, softcap);
      if (v > -1e30f && isfinite(v)) {
        const float e = expf(v * inv_t - row_max);
        if (!use_min_p || e >= min_p) {
          const float p0 = static_cast<float>(static_cast<double>(e) * inv_Z);
          float pv = p0;
          if (use_rem && nsub > 0) {
            for (int k = 0; k < nsub; ++k) {
              if (s_sub_id[k] == idx) {
                pv = fmaxf(0.0f, p0 - s_sub_p[k]);
                break;
              }
            }
          }
          w = static_cast<double>(pv);
        }
      }
    }

    // Exact warp-level inclusive prefix sum in FP64
    double scan = w;
#pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
      const double prev = __shfl_up_sync(0xFFFFFFFFu, scan, off);
      if (lane >= off) scan += prev;
    }
    if (lane == 31) s_warp_tot[warp] = scan;
    __syncthreads();

    // Prefix sum across 8 warp totals on Warp 0
    if (warp == 0) {
      double wt = (lane < 8) ? s_warp_tot[lane] : 0.0;
#pragma unroll
      for (int off = 1; off <= 4; off <<= 1) {
        const double prev = __shfl_up_sync(0xFFFFFFFFu, wt, off);
        if (lane >= off) wt += prev;
      }
      if (lane < 8) s_warp_tot[lane] = wt;
    }
    __syncthreads();

    const double warp_base = (warp > 0) ? s_warp_tot[warp - 1] : 0.0;
    const double inc = warp_base + scan;
    const double slice_tot = s_warp_tot[7];

    // Track last non-zero index and first winning thread in this 256-element slice (0 races!)
    const bool is_nz = (w > 0.0);
    const bool is_win = is_nz && (inc >= rem_target);
    const unsigned nz_mask = __ballot_sync(0xFFFFFFFFu, is_nz);
    const unsigned win_mask = __ballot_sync(0xFFFFFFFFu, is_win);
    if (tid == 0) {
      s_win_tid = 256;
      s_last_nz = -1;
    }
    __syncthreads();
    if (lane == 0) {
      if (win_mask != 0u) {
        atomicMin(&s_win_tid, warp * 32 + (__ffs(static_cast<int>(win_mask)) - 1));
      }
      if (nz_mask != 0u) {
        atomicMax(&s_last_nz, warp * 32 + (31 - __clz(nz_mask)));
      }
    }
    __syncthreads();

    if (s_win_tid < 256) {
      if (tid == 0) *out_tok = base + s_win_tid;
      return;
    }
    if (s_last_nz >= 0) last_nz = base + s_last_nz;
    rem_target -= slice_tot;
  }

  if (tid == 0) *out_tok = last_nz;
}

// Multi-row exact GPU categorical sampler reusing `part_max`/`part_sum` already computed by `k_spec_softmax_online_s1`.
// Samples all `M` rows in ONE launch (`<<<M, 256>>>`) reading only `1/64`th of each row, emitting `(out_tok[m], out_prob[m])`.
static __global__ void __launch_bounds__(256) k_spec_sample_multi_pick(
    const float* __restrict__ logits, int n_vocab,
    float mult, float softcap, float inv_t,
    const uint64_t* __restrict__ allowed_masks, int mask_words,
    const float* __restrict__ part_max, const double* __restrict__ part_sum,
    const float* __restrict__ row_max, const double* __restrict__ row_Z,
    const double* __restrict__ u_rands,
    int32_t* __restrict__ out_toks, float* __restrict__ out_probs) {
  __shared__ int s_win_chunk;
  __shared__ double s_rem_target;
  __shared__ double s_warp_tot[8];
  __shared__ int s_win_tid;
  __shared__ int s_last_nz;
  __shared__ int32_t s_fb_tok;
  __shared__ float s_fb_prob;

  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float rmax = row_max[m];
  const double rZ = row_Z[m];
  const double inv_Z = (rZ > 1e-30) ? (1.0 / rZ) : 0.0;

  if (tid == 0) {
    s_fb_tok = 0;
    s_fb_prob = 0.0f;
    double cw[kSpecProbChunks];
    double tot = 0.0;
    const size_t base_off = static_cast<size_t>(m) * kSpecProbChunks;
    for (int c = 0; c < kSpecProbChunks; ++c) {
      const double ps = part_sum[base_off + c];
      const double w = (ps > 0.0) ? (ps * exp(static_cast<double>(part_max[base_off + c] - rmax))) : 0.0;
      cw[c] = w;
      tot += w;
    }
    const double target = u_rands[m] * tot;
    int win_c = -1;
    int last_c = 0;
    double cum = 0.0;
    double pref = 0.0;
    for (int c = 0; c < kSpecProbChunks; ++c) {
      const double w = cw[c];
      if (w > 0.0) last_c = c;
      if (win_c < 0 && w > 0.0 && (cum + w) >= target) {
        win_c = c;
        pref = cum;
      }
      cum += w;
    }
    if (win_c < 0) {
      win_c = last_c;
      pref = 0.0;
      for (int c = 0; c < win_c; ++c) pref += cw[c];
    }
    s_win_chunk = win_c;
    s_rem_target = target - pref;
  }
  __syncthreads();

  const int win_c = s_win_chunk;
  const float* row = logits + static_cast<size_t>(m) * n_vocab;
  const uint64_t* row_mask = allowed_masks ? (allowed_masks + static_cast<size_t>(m) * mask_words) : nullptr;
  const int stride = kSpecProbChunks * 256;
  double rem_target = s_rem_target;

  auto scan_slice = [&](double w_tid, int& out_win_tid, int& out_last_nz, double& out_inc, double& out_slice_tot) {
    double scan = w_tid;
#pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
      const double prev = __shfl_up_sync(0xFFFFFFFFu, scan, off);
      if (lane >= off) scan += prev;
    }
    if (lane == 31) s_warp_tot[warp] = scan;
    __syncthreads();
    if (warp == 0) {
      double wt = (lane < 8) ? s_warp_tot[lane] : 0.0;
#pragma unroll
      for (int off = 1; off <= 4; off <<= 1) {
        const double prev = __shfl_up_sync(0xFFFFFFFFu, wt, off);
        if (lane >= off) wt += prev;
      }
      if (lane < 8) s_warp_tot[lane] = wt;
    }
    __syncthreads();
    const double warp_base = (warp > 0) ? s_warp_tot[warp - 1] : 0.0;
    out_inc = warp_base + scan;
    out_slice_tot = s_warp_tot[7];

    const bool is_nz = (w_tid > 0.0);
    const bool is_win = is_nz && (out_inc >= rem_target);
    const unsigned nz_mask = __ballot_sync(0xFFFFFFFFu, is_nz);
    const unsigned win_mask = __ballot_sync(0xFFFFFFFFu, is_win);
    if (tid == 0) {
      s_win_tid = 256;
      s_last_nz = -1;
    }
    __syncthreads();
    if (lane == 0) {
      if (win_mask != 0u) atomicMin(&s_win_tid, warp * 32 + (__ffs(static_cast<int>(win_mask)) - 1));
      if (nz_mask != 0u) atomicMax(&s_last_nz, warp * 32 + (31 - __clz(nz_mask)));
    }
    __syncthreads();
    out_win_tid = s_win_tid;
    out_last_nz = s_last_nz;
  };

  if (!row_mask && (n_vocab & 3) == 0) {
    const int n4 = n_vocab >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int base4 = win_c * 256; base4 < n4; base4 += stride) {
      const int i4 = base4 + tid;
      double w0 = 0.0, w1 = 0.0, w2 = 0.0, w3 = 0.0;
      if (i4 < n4) {
        const float4 v4 = __ldg(row4 + i4);
        auto eval_w = [&](float raw) -> double {
          const float v = spec_apply_logit(raw, mult, softcap);
          return (v > -1e30f && isfinite(v)) ? static_cast<double>(expf(v * inv_t - rmax)) : 0.0;
        };
        w0 = eval_w(v4.x);
        w1 = eval_w(v4.y);
        w2 = eval_w(v4.z);
        w3 = eval_w(v4.w);
      }
      const double w_tot = (w0 + w1) + (w2 + w3);
      int wt = 256, ln = -1;
      double inc = 0.0, sl_tot = 0.0;
      scan_slice(w_tot, wt, ln, inc, sl_tot);
      if (wt < 256) {
        if (tid == wt) {
          const double before = inc - w_tot;
          const int b = (base4 + tid) << 2;
          double sub_r = rem_target - before;
          int pick = 0;
          double pw = w0;
          if (w0 > 0.0 && w0 >= sub_r) { pick = 0; pw = w0; }
          else if ((sub_r -= w0, w1 > 0.0 && w1 >= sub_r)) { pick = 1; pw = w1; }
          else if ((sub_r -= w1, w2 > 0.0 && w2 >= sub_r)) { pick = 2; pw = w2; }
          else if (w3 > 0.0) { pick = 3; pw = w3; }
          else if (w2 > 0.0) { pick = 2; pw = w2; }
          else if (w1 > 0.0) { pick = 1; pw = w1; }
          out_toks[m] = b + pick;
          out_probs[m] = static_cast<float>(pw * inv_Z);
        }
        return;
      }
      if (ln >= 0 && tid == ln) {
        const int b = (base4 + tid) << 2;
        if (w3 > 0.0) { s_fb_tok = b + 3; s_fb_prob = static_cast<float>(w3 * inv_Z); }
        else if (w2 > 0.0) { s_fb_tok = b + 2; s_fb_prob = static_cast<float>(w2 * inv_Z); }
        else if (w1 > 0.0) { s_fb_tok = b + 1; s_fb_prob = static_cast<float>(w1 * inv_Z); }
        else { s_fb_tok = b + 0; s_fb_prob = static_cast<float>(w0 * inv_Z); }
      }
      rem_target -= sl_tot;
    }
  } else {
    for (int base = win_c * 256; base < n_vocab; base += stride) {
      const int idx = base + tid;
      double w = 0.0;
      if (idx < n_vocab && spec_mask_allowed(row_mask, mask_words, idx)) {
        const float v = spec_apply_logit(__ldg(row + idx), mult, softcap);
        if (v > -1e30f && isfinite(v)) w = static_cast<double>(expf(v * inv_t - rmax));
      }
      int wt = 256, ln = -1;
      double inc = 0.0, sl_tot = 0.0;
      scan_slice(w, wt, ln, inc, sl_tot);
      if (wt < 256) {
        if (tid == wt) {
          out_toks[m] = base + wt;
          out_probs[m] = static_cast<float>(w * inv_Z);
        }
        return;
      }
      if (ln >= 0 && tid == ln) {
        s_fb_tok = base + ln;
        s_fb_prob = static_cast<float>(w * inv_Z);
      }
      rem_target -= sl_tot;
    }
  }

  __syncthreads();
  // Fallback to last non-zero token if rounding left rem_target slightly > 0.
  if (tid == 0) {
    out_toks[m] = s_fb_tok;
    out_probs[m] = s_fb_prob;
  }
}

// Dense-Residual Sampler Stage 1 (`<<<64, 256>>>`): exact `max(0, p_target(i) - q_draft(i))` chunk sums on GPU!
static __global__ void __launch_bounds__(256) k_spec_dense_residual_chunk_sums(
    const float* __restrict__ target_row, const float* __restrict__ draft_row, int n_vocab,
    float t_mult, float t_softcap, float d_mult, float d_softcap,
    float inv_t, float min_p,
    float t_max, double inv_tZ, float d_max, double inv_dZ,
    const uint64_t* __restrict__ row_mask, int mask_words,
    double* __restrict__ chunk_rem, double* __restrict__ chunk_orig) {
  __shared__ double s_rem[8];
  __shared__ double s_orig[8];

  const int c = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int chunk_sz = (n_vocab + kSpecProbChunks - 1) / kSpecProbChunks;
  const int lo = c * chunk_sz;
  const int hi = min(n_vocab, lo + chunk_sz);
  const bool use_min_p = (min_p > 0.0f && min_p < 1.0f);

  double r_sum = 0.0;
  double o_sum = 0.0;
  for (int i = lo + tid; i < hi; i += 256) {
    if (!spec_mask_allowed(row_mask, mask_words, i)) continue;
    const float vt = spec_apply_logit(__ldg(target_row + i), t_mult, t_softcap);
    if (vt <= -1e30f || !isfinite(vt)) continue;
    const float et = expf(vt * inv_t - t_max);
    if (use_min_p && et < min_p) continue;
    const float p0 = static_cast<float>(static_cast<double>(et) * inv_tZ);
    o_sum += static_cast<double>(p0);
    float q0 = 0.0f;
    if (draft_row != nullptr) {
      const float vd = spec_apply_logit(__ldg(draft_row + i), d_mult, d_softcap);
      if (vd > -1e30f && isfinite(vd)) {
        q0 = static_cast<float>(static_cast<double>(expf(vd * inv_t - d_max)) * inv_dZ);
      }
    }
    r_sum += static_cast<double>(fmaxf(0.0f, p0 - q0));
  }

  r_sum = warp_reduce_sum_f64(r_sum);
  o_sum = warp_reduce_sum_f64(o_sum);
  if (lane == 0) {
    s_rem[warp] = r_sum;
    s_orig[warp] = o_sum;
  }
  __syncthreads();
  if (warp == 0) {
    double br = (lane < 8) ? s_rem[lane] : 0.0;
    double bo = (lane < 8) ? s_orig[lane] : 0.0;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      br += __shfl_xor_sync(0xFFFFFFFFu, br, mask);
      bo += __shfl_xor_sync(0xFFFFFFFFu, bo, mask);
    }
    if (lane == 0) {
      chunk_rem[c] = br;
      chunk_orig[c] = bo;
    }
  }
}

// Dense-Residual Sampler Stage 2 (`<<<1, 256>>>`): exact cumulative CDF pick in token-index order `0 .. V-1` (`4 B` D2H!).
static __global__ void __launch_bounds__(256) k_spec_dense_residual_pick_token(
    const float* __restrict__ target_row, const float* __restrict__ draft_row, int n_vocab,
    float t_mult, float t_softcap, float d_mult, float d_softcap,
    float inv_t, float min_p,
    float t_max, double inv_tZ, float d_max, double inv_dZ,
    const uint64_t* __restrict__ row_mask, int mask_words,
    const double* __restrict__ chunk_rem, const double* __restrict__ chunk_orig,
    double u_rand, int32_t* __restrict__ out_tok) {
  __shared__ int s_win_chunk;
  __shared__ int s_use_rem;
  __shared__ double s_rem_target;
  __shared__ double s_warp_tot[8];
  __shared__ int s_win_tid;
  __shared__ int s_last_nz;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int chunk_sz = (n_vocab + kSpecProbChunks - 1) / kSpecProbChunks;

  if (tid == 0) {
    double tot_rem = 0.0;
    double tot_orig = 0.0;
    for (int c = 0; c < kSpecProbChunks; ++c) {
      tot_rem += chunk_rem[c];
      tot_orig += chunk_orig[c];
    }
    const bool use_rem = (tot_rem > 1e-12);
    const double tot = use_rem ? tot_rem : tot_orig;
    const double* arr = use_rem ? chunk_rem : chunk_orig;
    const double target = u_rand * tot;

    int win_c = -1;
    int last_c = 0;
    double cum = 0.0;
    double pref_before = 0.0;
    for (int c = 0; c < kSpecProbChunks; ++c) {
      const double w = arr[c];
      if (w > 0.0) last_c = c;
      if (win_c < 0 && w > 0.0 && (cum + w) >= target) {
        win_c = c;
        pref_before = cum;
      }
      cum += w;
    }
    if (win_c < 0) {
      win_c = last_c;
      pref_before = 0.0;
      for (int c = 0; c < win_c; ++c) pref_before += arr[c];
    }
    s_win_chunk = win_c;
    s_use_rem = use_rem ? 1 : 0;
    s_rem_target = target - pref_before;
    s_last_nz = 0;
  }
  __syncthreads();

  const int win_c = s_win_chunk;
  const bool use_rem = (s_use_rem != 0);
  const int lo = win_c * chunk_sz;
  const int hi = min(n_vocab, lo + chunk_sz);
  const bool use_min_p = (min_p > 0.0f && min_p < 1.0f);
  double rem_target = s_rem_target;
  int32_t last_nz = 0;

  for (int base = lo; base < hi; base += 256) {
    const int idx = base + tid;
    double w = 0.0;
    if (idx < hi && spec_mask_allowed(row_mask, mask_words, idx)) {
      const float vt = spec_apply_logit(__ldg(target_row + idx), t_mult, t_softcap);
      if (vt > -1e30f && isfinite(vt)) {
        const float et = expf(vt * inv_t - t_max);
        if (!use_min_p || et >= min_p) {
          const float p0 = static_cast<float>(static_cast<double>(et) * inv_tZ);
          float pv = p0;
          if (use_rem && draft_row != nullptr) {
            const float vd = spec_apply_logit(__ldg(draft_row + idx), d_mult, d_softcap);
            if (vd > -1e30f && isfinite(vd)) {
              const float q0 = static_cast<float>(static_cast<double>(expf(vd * inv_t - d_max)) * inv_dZ);
              pv = fmaxf(0.0f, p0 - q0);
            }
          }
          w = static_cast<double>(pv);
        }
      }
    }

    double scan = w;
#pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
      const double prev = __shfl_up_sync(0xFFFFFFFFu, scan, off);
      if (lane >= off) scan += prev;
    }
    if (lane == 31) s_warp_tot[warp] = scan;
    __syncthreads();
    if (warp == 0) {
      double wt = (lane < 8) ? s_warp_tot[lane] : 0.0;
#pragma unroll
      for (int off = 1; off <= 4; off <<= 1) {
        const double prev = __shfl_up_sync(0xFFFFFFFFu, wt, off);
        if (lane >= off) wt += prev;
      }
      if (lane < 8) s_warp_tot[lane] = wt;
    }
    __syncthreads();

    const double warp_base = (warp > 0) ? s_warp_tot[warp - 1] : 0.0;
    const double inc = warp_base + scan;
    const double slice_tot = s_warp_tot[7];

    const bool is_nz = (w > 0.0);
    const bool is_win = is_nz && (inc >= rem_target);
    const unsigned nz_mask = __ballot_sync(0xFFFFFFFFu, is_nz);
    const unsigned win_mask = __ballot_sync(0xFFFFFFFFu, is_win);
    if (tid == 0) {
      s_win_tid = 256;
      s_last_nz = -1;
    }
    __syncthreads();
    if (lane == 0) {
      if (win_mask != 0u) atomicMin(&s_win_tid, warp * 32 + (__ffs(static_cast<int>(win_mask)) - 1));
      if (nz_mask != 0u) atomicMax(&s_last_nz, warp * 32 + (31 - __clz(nz_mask)));
    }
    __syncthreads();

    if (s_win_tid < 256) {
      if (tid == 0) *out_tok = base + s_win_tid;
      return;
    }
    if (s_last_nz >= 0) last_nz = base + s_last_nz;
    rem_target -= slice_tot;
  }

  if (tid == 0) *out_tok = last_nz;
}

// Reusable device + pinned-host scratch state for exact GPU SpecInfer verification (`~26 KiB` static VRAM).
struct GpuSpecSamplerState {
  float* d_row_max = nullptr;
  double* d_row_Z = nullptr;
  float* d_part_max = nullptr;
  double* d_part_sum = nullptr;
  float* d_edge_probs = nullptr;
  double* d_chunk_rem = nullptr;
  double* d_chunk_orig = nullptr;
  int32_t* d_sampled_tok = nullptr;
  double* d_multi_u = nullptr;
  int32_t* d_multi_tok = nullptr;

  uint64_t* d_masks = nullptr;
  uint64_t* h_masks_pin = nullptr;
  size_t mask_words_cap = 0;

  float* d_logit_row_tmp = nullptr;
  float* h_logit_row_pin = nullptr;
  size_t logit_row_cap = 0;

  float* d_lp_s1_val = nullptr;
  int32_t* d_lp_s1_idx = nullptr;
  float* d_lp_out_val = nullptr;
  int32_t* d_lp_out_idx = nullptr;
  float* h_lp_out_val = nullptr;
  int32_t* h_lp_out_idx = nullptr;

  float* h_row_max_pin = nullptr;
  double* h_row_Z_pin = nullptr;
  float* h_edge_probs_pin = nullptr;
  int32_t* h_sampled_tok_pin = nullptr;
  double* h_multi_u_pin = nullptr;
  int32_t* h_multi_tok_pin = nullptr;

  cudaError_t init() {
    cudaError_t st = cudaSuccess;
    auto ck = [&](cudaError_t e) { if (st == cudaSuccess && e != cudaSuccess) st = e; };
    ck(cudaMalloc(&d_row_max, static_cast<size_t>(kSpecMaxRows) * sizeof(float)));
    ck(cudaMalloc(&d_row_Z, static_cast<size_t>(kSpecMaxRows) * sizeof(double)));
    ck(cudaMalloc(&d_part_max, static_cast<size_t>(kSpecMaxRows * kSpecProbChunks) * sizeof(float)));
    ck(cudaMalloc(&d_part_sum, static_cast<size_t>(kSpecMaxRows * kSpecProbChunks) * sizeof(double)));
    ck(cudaMalloc(&d_edge_probs, static_cast<size_t>(kSpecMaxQueryEdges) * sizeof(float)));
    ck(cudaMalloc(&d_chunk_rem, static_cast<size_t>(kSpecProbChunks) * sizeof(double)));
    ck(cudaMalloc(&d_chunk_orig, static_cast<size_t>(kSpecProbChunks) * sizeof(double)));
    ck(cudaMalloc(&d_sampled_tok, sizeof(int32_t)));
    ck(cudaMalloc(&d_multi_u, static_cast<size_t>(kSpecMaxRows) * sizeof(double)));
    ck(cudaMalloc(&d_multi_tok, static_cast<size_t>(kSpecMaxRows) * sizeof(int32_t)));
    ck(cudaMallocHost(&h_row_max_pin, static_cast<size_t>(kSpecMaxRows) * sizeof(float)));
    ck(cudaMallocHost(&h_row_Z_pin, static_cast<size_t>(kSpecMaxRows) * sizeof(double)));
    ck(cudaMallocHost(&h_edge_probs_pin, static_cast<size_t>(kSpecMaxQueryEdges) * sizeof(float)));
    ck(cudaMallocHost(&h_sampled_tok_pin, sizeof(int32_t)));
    ck(cudaMallocHost(&h_multi_u_pin, static_cast<size_t>(kSpecMaxRows) * sizeof(double)));
    ck(cudaMallocHost(&h_multi_tok_pin, static_cast<size_t>(kSpecMaxRows) * sizeof(int32_t)));
    if (st != cudaSuccess) free_all();
    return st;
  }

  cudaError_t ensure_masks(size_t total_words) {
    if (total_words <= mask_words_cap) return cudaSuccess;
    if (d_masks) { (void)cudaFree(d_masks); d_masks = nullptr; }
    if (h_masks_pin) { (void)cudaFreeHost(h_masks_pin); h_masks_pin = nullptr; }
    mask_words_cap = 0;
    const size_t alloc_words = std::max<size_t>(total_words, 1);
    cudaError_t st = cudaMalloc(&d_masks, alloc_words * sizeof(uint64_t));
    if (st != cudaSuccess) return st;
    st = cudaMallocHost(&h_masks_pin, alloc_words * sizeof(uint64_t));
    if (st != cudaSuccess) {
      (void)cudaFree(d_masks);
      d_masks = nullptr;
      return st;
    }
    mask_words_cap = alloc_words;
    return cudaSuccess;
  }

  cudaError_t ensure_logit_row(size_t n_vocab, bool need_dev_tmp) {
    if (n_vocab > logit_row_cap) {
      if (h_logit_row_pin) { (void)cudaFreeHost(h_logit_row_pin); h_logit_row_pin = nullptr; }
      if (d_logit_row_tmp) { (void)cudaFree(d_logit_row_tmp); d_logit_row_tmp = nullptr; }
      logit_row_cap = 0;
      cudaError_t st = cudaMallocHost(&h_logit_row_pin, n_vocab * sizeof(float));
      if (st != cudaSuccess) return st;
      logit_row_cap = n_vocab;
    }
    if (need_dev_tmp && !d_logit_row_tmp) {
      cudaError_t st = cudaMalloc(&d_logit_row_tmp, logit_row_cap * sizeof(float));
      if (st != cudaSuccess) return st;
    }
    return cudaSuccess;
  }

  void free_all() noexcept {
    auto cf = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
    auto chf = [](auto*& p) { if (p) { (void)cudaFreeHost(p); p = nullptr; } };
    cf(d_row_max); cf(d_row_Z); cf(d_part_max); cf(d_part_sum);
    cf(d_edge_probs); cf(d_chunk_rem); cf(d_chunk_orig); cf(d_sampled_tok);
    cf(d_multi_u); cf(d_multi_tok);
    cf(d_masks); chf(h_masks_pin); mask_words_cap = 0;
    cf(d_logit_row_tmp); chf(h_logit_row_pin); logit_row_cap = 0;
    cf(d_lp_s1_val); cf(d_lp_s1_idx); cf(d_lp_out_val); cf(d_lp_out_idx);
    chf(h_lp_out_val); chf(h_lp_out_idx);
    chf(h_row_max_pin); chf(h_row_Z_pin); chf(h_edge_probs_pin); chf(h_sampled_tok_pin);
    chf(h_multi_u_pin); chf(h_multi_tok_pin);
  }
};

inline cudaError_t gpu_copy_logit_row(
    cudaStream_t stream, GpuSpecSamplerState& st,
    const float* d_logits, int row, int n_vocab,
    float eff_mult, float eff_softcap, float* dst_host) {
  const bool need_xform = (eff_mult != 1.0f) || (eff_softcap > 0.0f);
  cudaError_t err = st.ensure_logit_row(static_cast<size_t>(n_vocab), need_xform);
  if (err != cudaSuccess) return err;
  const float* src = d_logits + static_cast<size_t>(row) * n_vocab;
  const float* copy_src = src;
  if (need_xform) {
    k_spec_scale_softcap_copy_row<<<static_cast<unsigned>((n_vocab + 255) / 256), 256, 0, stream>>>(
        src, n_vocab, eff_mult, eff_softcap, st.d_logit_row_tmp);
    copy_src = st.d_logit_row_tmp;
  }
  err = cudaMemcpyAsync(st.h_logit_row_pin, copy_src, static_cast<size_t>(n_vocab) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return err;
  err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) return err;
  std::memcpy(dst_host, st.h_logit_row_pin, static_cast<size_t>(n_vocab) * sizeof(float));
  return cudaSuccess;
}

inline cudaError_t gpu_query_tree_probs(
    cudaStream_t stream, GpuSpecSamplerState& st,
    const float* d_logits, int M, int n_vocab,
    float eff_mult, float eff_softcap, float temperature, float min_p,
    const DevEdgeQuery64& q,
    float* out_row_max, double* out_row_Z, float* out_edge_prob,
    const uint64_t* const* row_masks = nullptr, int mask_words = 0) {
  const uint64_t* d_mask_ptr = nullptr;
  if (row_masks && mask_words > 0) {
    const size_t total_w = static_cast<size_t>(M) * static_cast<size_t>(mask_words);
    cudaError_t err = st.ensure_masks(total_w);
    if (err != cudaSuccess) return err;
    for (int m = 0; m < M; ++m) {
      uint64_t* dst = st.h_masks_pin + static_cast<size_t>(m) * mask_words;
      if (row_masks[m]) {
        std::memcpy(dst, row_masks[m], static_cast<size_t>(mask_words) * sizeof(uint64_t));
      } else {
        std::memset(dst, 0xFF, static_cast<size_t>(mask_words) * sizeof(uint64_t));
      }
    }
    err = cudaMemcpyAsync(st.d_masks, st.h_masks_pin, total_w * sizeof(uint64_t),
                          cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return err;
    d_mask_ptr = st.d_masks;
  }

  const float inv_t = 1.0f / std::max(1e-5f, temperature);
  const bool use_min_p = (min_p > 0.0f && min_p < 1.0f);
  const dim3 g1(static_cast<unsigned>(kSpecProbChunks), static_cast<unsigned>(M));

  if (!use_min_p) {
    k_spec_softmax_online_s1<<<g1, 256, 0, stream>>>(
        d_logits, n_vocab, eff_mult, eff_softcap, inv_t,
        d_mask_ptr, mask_words, st.d_part_max, st.d_part_sum);
    k_spec_softmax_reduce_s2<<<static_cast<unsigned>(M), 64, 0, stream>>>(
        st.d_part_max, st.d_part_sum, /*online_mode=*/true, st.d_row_max, st.d_row_Z);
  } else {
    k_spec_softmax_max_s1<<<g1, 256, 0, stream>>>(
        d_logits, n_vocab, eff_mult, eff_softcap, inv_t,
        d_mask_ptr, mask_words, st.d_part_max);
    k_spec_softmax_reduce_max<<<static_cast<unsigned>(M), 64, 0, stream>>>(
        st.d_part_max, st.d_row_max);
    k_spec_softmax_minp_sum_s1<<<g1, 256, 0, stream>>>(
        d_logits, n_vocab, eff_mult, eff_softcap, inv_t, min_p,
        d_mask_ptr, mask_words, st.d_row_max, st.d_part_sum);
    k_spec_softmax_reduce_s2<<<static_cast<unsigned>(M), 64, 0, stream>>>(
        st.d_part_max, st.d_part_sum, /*online_mode=*/false, st.d_row_max, st.d_row_Z);
  }

  if (q.count > 0) {
    k_spec_gather_edge_probs<<<1, 64, 0, stream>>>(
        d_logits, n_vocab, eff_mult, eff_softcap, inv_t, min_p,
        d_mask_ptr, mask_words, st.d_row_max, st.d_row_Z, q, st.d_edge_probs);
  }

  cudaError_t err = cudaMemcpyAsync(st.h_row_max_pin, st.d_row_max,
                                    static_cast<size_t>(M) * sizeof(float), cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return err;
  err = cudaMemcpyAsync(st.h_row_Z_pin, st.d_row_Z,
                        static_cast<size_t>(M) * sizeof(double), cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return err;
  if (q.count > 0) {
    err = cudaMemcpyAsync(st.h_edge_probs_pin, st.d_edge_probs,
                          static_cast<size_t>(q.count) * sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return err;
  }
  err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) return err;
  std::memcpy(out_row_max, st.h_row_max_pin, static_cast<size_t>(M) * sizeof(float));
  std::memcpy(out_row_Z, st.h_row_Z_pin, static_cast<size_t>(M) * sizeof(double));
  if (q.count > 0 && out_edge_prob) {
    std::memcpy(out_edge_prob, st.h_edge_probs_pin, static_cast<size_t>(q.count) * sizeof(float));
  }
  return cudaSuccess;
}

inline cudaError_t gpu_query_row_tok_probs(
    cudaStream_t stream, GpuSpecSamplerState& st,
    const float* d_logits, int row, int n_vocab,
    float eff_mult, float eff_softcap, float temperature, float min_p,
    float row_max, double row_Z,
    const DevTokList64& toks, float* probs_out,
    const uint64_t* row_mask = nullptr, int mask_words = 0) {
  if (toks.count <= 0) return cudaSuccess;
  const uint64_t* d_mask_ptr = nullptr;
  if (row_mask && mask_words > 0) {
    cudaError_t err = st.ensure_masks(static_cast<size_t>(mask_words));
    if (err != cudaSuccess) return err;
    std::memcpy(st.h_masks_pin, row_mask, static_cast<size_t>(mask_words) * sizeof(uint64_t));
    err = cudaMemcpyAsync(st.d_masks, st.h_masks_pin, static_cast<size_t>(mask_words) * sizeof(uint64_t),
                          cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return err;
    d_mask_ptr = st.d_masks;
  }
  const float inv_t = 1.0f / std::max(1e-5f, temperature);
  k_spec_gather_row_tok_probs<<<1, 64, 0, stream>>>(
      d_logits + static_cast<size_t>(row) * n_vocab, n_vocab,
      eff_mult, eff_softcap, inv_t, min_p, d_mask_ptr, mask_words,
      row_max, row_Z, toks, st.d_edge_probs);
  cudaError_t err = cudaMemcpyAsync(st.h_edge_probs_pin, st.d_edge_probs,
                                    static_cast<size_t>(toks.count) * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return err;
  err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) return err;
  std::memcpy(probs_out, st.h_edge_probs_pin, static_cast<size_t>(toks.count) * sizeof(float));
  return cudaSuccess;
}

inline cudaError_t gpu_sample_residual_row(
    cudaStream_t stream, GpuSpecSamplerState& st,
    const float* d_logits, int row, int n_vocab,
    float eff_mult, float eff_softcap, float temperature, float min_p,
    float row_max, double row_Z,
    const DevSparseSub64& sub, double u_rand, int32_t& out_tok,
    const uint64_t* row_mask = nullptr, int mask_words = 0) {
  const uint64_t* d_mask_ptr = nullptr;
  if (row_mask && mask_words > 0) {
    cudaError_t err = st.ensure_masks(static_cast<size_t>(mask_words));
    if (err != cudaSuccess) return err;
    std::memcpy(st.h_masks_pin, row_mask, static_cast<size_t>(mask_words) * sizeof(uint64_t));
    err = cudaMemcpyAsync(st.d_masks, st.h_masks_pin, static_cast<size_t>(mask_words) * sizeof(uint64_t),
                          cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return err;
    d_mask_ptr = st.d_masks;
  }
  const float inv_t = 1.0f / std::max(1e-5f, temperature);
  const double inv_Z = (row_Z > 1e-30) ? (1.0 / row_Z) : 0.0;
  const float* logits_row = d_logits + static_cast<size_t>(row) * n_vocab;

  k_spec_residual_chunk_sums<<<kSpecProbChunks, 256, 0, stream>>>(
      logits_row, n_vocab, eff_mult, eff_softcap, inv_t, min_p,
      row_max, inv_Z, d_mask_ptr, mask_words, sub,
      st.d_chunk_rem, st.d_chunk_orig);
  k_spec_residual_pick_token<<<1, 256, 0, stream>>>(
      logits_row, n_vocab, eff_mult, eff_softcap, inv_t, min_p,
      row_max, inv_Z, d_mask_ptr, mask_words, sub,
      st.d_chunk_rem, st.d_chunk_orig, u_rand, st.d_sampled_tok);

  cudaError_t err = cudaMemcpyAsync(st.h_sampled_tok_pin, st.d_sampled_tok,
                                    sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return err;
  err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) return err;
  out_tok = st.h_sampled_tok_pin[0];
  return cudaSuccess;
}

// Exact GPU masked greedy argmax over `M` rows (`temperature <= 0.0f`), matching `JsonSchemaGrammar::mask_logits`
// tie-breaking (`v > best_val || (v == best_val && idx < best_idx)`) with 0 D2H logits transfer!
static __global__ void __launch_bounds__(256) k_spec_masked_argmax_rows(
    const float* __restrict__ logits, int n_vocab,
    float mult, float softcap,
    const uint64_t* __restrict__ allowed_masks, int mask_words,
    int32_t* __restrict__ out_toks, float* __restrict__ out_probs,
    float* __restrict__ out_row_max, double* __restrict__ out_row_Z) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* row = logits + static_cast<size_t>(m) * n_vocab;
  const uint64_t* row_mask = allowed_masks ? (allowed_masks + static_cast<size_t>(m) * mask_words) : nullptr;
  float best_v = -1e38f;
  int32_t best_i = -1;
  for (int idx = tid; idx < n_vocab; idx += 256) {
    if (row_mask && !spec_mask_allowed(row_mask, mask_words, idx)) continue;
    const float v = spec_apply_logit(__ldg(row + idx), mult, softcap);
    if (isfinite(v) && (best_i < 0 || v > best_v || (v == best_v && idx < best_i))) {
      best_v = v;
      best_i = idx;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
    if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();
  if (warp == 0) {
    float bv = (lane < 8) ? s_val[lane] : -1e38f;
    int32_t bi = (lane < 8) ? s_idx[lane] : -1;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
      if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      out_toks[m] = (bi >= 0) ? bi : 0;
      out_probs[m] = (bi >= 0) ? 1.0f : 0.0f;
      out_row_max[m] = bv;
      out_row_Z[m] = (bi >= 0) ? 1.0 : 0.0;
    }
  }
}

inline cudaError_t gpu_sample_multi_rows(
    cudaStream_t stream, GpuSpecSamplerState& st,
    const float* d_logits, int M, int n_vocab,
    float eff_mult, float eff_softcap, float temperature,
    const double* u_rands,
    int32_t* out_toks, float* out_probs, float* out_row_max, double* out_row_Z,
    const uint64_t* const* row_masks = nullptr, int mask_words = 0) {
  if (M <= 0 || M > kSpecMaxRows || !d_logits || !out_toks || n_vocab <= 0) return cudaErrorInvalidValue;
  if (temperature > 0.0f && !u_rands) return cudaErrorInvalidValue;
  const uint64_t* d_mask_ptr = nullptr;
  if (row_masks && mask_words > 0) {
    const size_t total_w = static_cast<size_t>(M) * static_cast<size_t>(mask_words);
    cudaError_t err = st.ensure_masks(total_w);
    if (err != cudaSuccess) return err;
    for (int m = 0; m < M; ++m) {
      uint64_t* dst = st.h_masks_pin + static_cast<size_t>(m) * mask_words;
      if (row_masks[m]) {
        std::memcpy(dst, row_masks[m], static_cast<size_t>(mask_words) * sizeof(uint64_t));
      } else {
        std::memset(dst, 0xFF, static_cast<size_t>(mask_words) * sizeof(uint64_t));
      }
    }
    err = cudaMemcpyAsync(st.d_masks, st.h_masks_pin, total_w * sizeof(uint64_t),
                          cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return err;
    d_mask_ptr = st.d_masks;
  }

  cudaError_t err = cudaSuccess;
  if (temperature <= 0.0f) {
    k_spec_masked_argmax_rows<<<static_cast<unsigned>(M), 256, 0, stream>>>(
        d_logits, n_vocab, eff_mult, eff_softcap, d_mask_ptr, mask_words,
        st.d_multi_tok, st.d_edge_probs, st.d_row_max, st.d_row_Z);
  } else {
    std::memcpy(st.h_multi_u_pin, u_rands, static_cast<size_t>(M) * sizeof(double));
    err = cudaMemcpyAsync(st.d_multi_u, st.h_multi_u_pin,
                          static_cast<size_t>(M) * sizeof(double),
                          cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return err;

    const float inv_t = 1.0f / std::max(1e-5f, temperature);
    const dim3 g1(static_cast<unsigned>(kSpecProbChunks), static_cast<unsigned>(M));
    k_spec_softmax_online_s1<<<g1, 256, 0, stream>>>(
        d_logits, n_vocab, eff_mult, eff_softcap, inv_t,
        d_mask_ptr, mask_words, st.d_part_max, st.d_part_sum);
    k_spec_softmax_reduce_s2<<<static_cast<unsigned>(M), 64, 0, stream>>>(
        st.d_part_max, st.d_part_sum, /*online_mode=*/true, st.d_row_max, st.d_row_Z);
    k_spec_sample_multi_pick<<<static_cast<unsigned>(M), 256, 0, stream>>>(
        d_logits, n_vocab, eff_mult, eff_softcap, inv_t,
        d_mask_ptr, mask_words, st.d_part_max, st.d_part_sum,
        st.d_row_max, st.d_row_Z, st.d_multi_u, st.d_multi_tok, st.d_edge_probs);
  }

  err = cudaMemcpyAsync(st.h_multi_tok_pin, st.d_multi_tok, static_cast<size_t>(M) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return err;
  err = cudaMemcpyAsync(st.h_edge_probs_pin, st.d_edge_probs, static_cast<size_t>(M) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return err;
  err = cudaMemcpyAsync(st.h_row_max_pin, st.d_row_max, static_cast<size_t>(M) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return err;
  err = cudaMemcpyAsync(st.h_row_Z_pin, st.d_row_Z, static_cast<size_t>(M) * sizeof(double),
                        cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return err;
  err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) return err;
  std::memcpy(out_toks, st.h_multi_tok_pin, static_cast<size_t>(M) * sizeof(int32_t));
  if (out_probs) std::memcpy(out_probs, st.h_edge_probs_pin, static_cast<size_t>(M) * sizeof(float));
  if (out_row_max) std::memcpy(out_row_max, st.h_row_max_pin, static_cast<size_t>(M) * sizeof(float));
  if (out_row_Z) std::memcpy(out_row_Z, st.h_row_Z_pin, static_cast<size_t>(M) * sizeof(double));
  return cudaSuccess;
}

inline cudaError_t gpu_sample_dense_residual_row(
    cudaStream_t stream, GpuSpecSamplerState& st,
    const float* d_target_logits, int row, int n_vocab,
    float t_mult, float t_softcap,
    const float* d_draft_row, float d_mult, float d_softcap,
    float temperature, float min_p,
    float t_max, double t_Z, float d_max, double d_Z,
    double u_rand, int32_t& out_tok,
    const uint64_t* row_mask = nullptr, int mask_words = 0) {
  if (!d_target_logits || !d_draft_row || row < 0 || n_vocab <= 0) return cudaErrorInvalidValue;
  const uint64_t* d_mask_ptr = nullptr;
  if (row_mask && mask_words > 0) {
    cudaError_t err = st.ensure_masks(static_cast<size_t>(mask_words));
    if (err != cudaSuccess) return err;
    std::memcpy(st.h_masks_pin, row_mask, static_cast<size_t>(mask_words) * sizeof(uint64_t));
    err = cudaMemcpyAsync(st.d_masks, st.h_masks_pin, static_cast<size_t>(mask_words) * sizeof(uint64_t),
                          cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return err;
    d_mask_ptr = st.d_masks;
  }
  const float inv_t = 1.0f / std::max(1e-5f, temperature);
  const double inv_tZ = (t_Z > 1e-30) ? (1.0 / t_Z) : 0.0;
  const double inv_dZ = (d_Z > 1e-30) ? (1.0 / d_Z) : 0.0;
  const float* target_row = d_target_logits + static_cast<size_t>(row) * n_vocab;

  k_spec_dense_residual_chunk_sums<<<kSpecProbChunks, 256, 0, stream>>>(
      target_row, d_draft_row, n_vocab, t_mult, t_softcap, d_mult, d_softcap,
      inv_t, min_p, t_max, inv_tZ, d_max, inv_dZ,
      d_mask_ptr, mask_words, st.d_chunk_rem, st.d_chunk_orig);
  k_spec_dense_residual_pick_token<<<1, 256, 0, stream>>>(
      target_row, d_draft_row, n_vocab, t_mult, t_softcap, d_mult, d_softcap,
      inv_t, min_p, t_max, inv_tZ, d_max, inv_dZ,
      d_mask_ptr, mask_words, st.d_chunk_rem, st.d_chunk_orig, u_rand, st.d_sampled_tok);

  cudaError_t err = cudaMemcpyAsync(st.h_sampled_tok_pin, st.d_sampled_tok,
                                    sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return err;
  err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) return err;
  out_tok = st.h_sampled_tok_pin[0];
  return cudaSuccess;
}

inline cudaError_t gpu_query_row_top_logprobs(
    cudaStream_t stream, GpuSpecSamplerState& st,
    float* d_logits, int row, int n_vocab,
    float eff_mult, float eff_softcap,
    int32_t chosen_tok, int top_k,
    float& out_chosen_logprob,
    int32_t* out_top_ids, float* out_top_logprobs, int& out_top_count) {
  out_chosen_logprob = -100.0f;
  out_top_count = 0;
  DevEdgeQuery64 dq{};
  dq.count = (chosen_tok >= 0 && chosen_tok < n_vocab) ? 1 : 0;
  dq.row[0] = 0;
  dq.tok[0] = chosen_tok;
  float rmax = 0.0f;
  double rZ = 1.0;
  float eprob = 0.0f;
  float* d_row = d_logits + static_cast<size_t>(row) * n_vocab;
  cudaError_t err = gpu_query_tree_probs(
      stream, st, d_row, 1, n_vocab, eff_mult, eff_softcap, 1.0f, 0.0f, dq, &rmax, &rZ, &eprob);
  if (err != cudaSuccess) return err;
  const double log_Z = static_cast<double>(rmax) + std::log(std::max(1e-300, rZ));
  out_chosen_logprob = static_cast<float>(std::log(std::max(1e-45, static_cast<double>(eprob))));
  const int k = std::clamp(top_k, 0, kTopK20);
  if (k <= 0 || !out_top_ids || !out_top_logprobs) return cudaSuccess;
  if (!st.d_lp_s1_val) {
    cudaError_t a = cudaSuccess;
    auto ck = [&](cudaError_t e) { if (a == cudaSuccess && e != cudaSuccess) a = e; };
    ck(cudaMalloc(&st.d_lp_s1_val, static_cast<size_t>(kTopK20Chunks * kTopK20) * sizeof(float)));
    ck(cudaMalloc(&st.d_lp_s1_idx, static_cast<size_t>(kTopK20Chunks * kTopK20) * sizeof(int32_t)));
    ck(cudaMalloc(&st.d_lp_out_val, static_cast<size_t>(kTopK20) * sizeof(float)));
    ck(cudaMalloc(&st.d_lp_out_idx, static_cast<size_t>(kTopK20) * sizeof(int32_t)));
    ck(cudaMallocHost(&st.h_lp_out_val, static_cast<size_t>(kTopK20) * sizeof(float)));
    ck(cudaMallocHost(&st.h_lp_out_idx, static_cast<size_t>(kTopK20) * sizeof(int32_t)));
    if (a != cudaSuccess) return a;
  }
  launch_logit_softcap_and_topk20(
      stream, d_row, 1, n_vocab, eff_softcap, eff_mult, /*need_scaled_logits=*/false,
      st.d_lp_s1_val, st.d_lp_s1_idx, st.d_lp_out_val, st.d_lp_out_idx, nullptr);
  err = cudaMemcpyAsync(st.h_lp_out_val, st.d_lp_out_val, static_cast<size_t>(k) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return err;
  err = cudaMemcpyAsync(st.h_lp_out_idx, st.d_lp_out_idx, static_cast<size_t>(k) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return err;
  err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) return err;
  out_top_count = k;
  for (int i = 0; i < k; ++i) {
    out_top_ids[i] = st.h_lp_out_idx[i];
    out_top_logprobs[i] = static_cast<float>(static_cast<double>(st.h_lp_out_val[i]) - log_Z);
    if (st.h_lp_out_idx[i] == chosen_tok) {
      out_chosen_logprob = out_top_logprobs[i];
    }
  }
  return cudaSuccess;
}

// ---- 8. NVFP4-E2M1 + FWHT-32 4-bit KV Cache (`--kv-mode fp4`: -44.6% VRAM vs INT8, -71.9% vs FP16!) ----
__device__ __forceinline__ float fwht32_lane(float v, int lane) {
#pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
    const float o = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    v = ((lane & mask) == 0) ? (v + o) : (o - v);
  }
  return v * 0.17677669529663688f;
}

__device__ __forceinline__ uint8_t fp4_e2m1_quant_val(float x_norm) {
  const uint8_t sign = (x_norm < 0.0f) ? 8u : 0u;
  const float a = fabsf(x_norm);
  uint8_t mag = 0u;
  if (a >= 5.0f) mag = 7u;       // 6.0
  else if (a >= 3.5f) mag = 6u;  // 4.0
  else if (a >= 2.5f) mag = 5u;  // 3.0
  else if (a >= 1.75f) mag = 4u; // 2.0
  else if (a >= 1.25f) mag = 3u; // 1.5
  else if (a >= 0.75f) mag = 2u; // 1.0
  else if (a >= 0.25f) mag = 1u; // 0.5
  return static_cast<uint8_t>(sign | mag);
}

__device__ __forceinline__ float fp4_e2m1_dequant_nibble(uint8_t nib) {
  static constexpr float kLut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
     -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return kLut[nib & 15u];
}

// Applies orthogonal FWHT-32 in-place to every 32-dim group of `[M, n_head, head_dim]` (`head_dim % 32 == 0`).
static __global__ void __launch_bounds__(256) k_fwht32_heads_inplace(
    float* __restrict__ data, int total_heads, int head_dim) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h_idx = static_cast<int>(blockIdx.x) * 8 + warp;
  if (h_idx >= total_heads) return;
  float* row = data + static_cast<size_t>(h_idx) * head_dim;
  const int n_g = head_dim >> 5;
  for (int g = 0; g < n_g; ++g) {
    float v = row[(g << 5) + lane];
    v = fwht32_lane(v, lane);
    row[(g << 5) + lane] = v;
  }
}

// Packs FP16 KV rows written by `launch_qkv_prep_and_cache_write<false>` into
// `NVFP4-E2M1 + FWHT-32` (`d_k_fp4`: `[rows, kv_dim/2]` bytes, `d_k_sc`: `[rows, n_head_kv*(head_dim/32)]` fp16 scales)
// and rotates `d_q` (`[M, n_head, head_dim]`) by `FWHT-32` so `Q_rot . K_rot == Q . K`!
static __global__ void __launch_bounds__(256) k_quantize_kv_fp4_fwht32_and_rot_q(
    float* __restrict__ d_q,
    const __half* __restrict__ d_k_f16_tmp,
    const __half* __restrict__ d_v_f16_tmp,
    int M, int n_head, int n_head_kv, int head_dim,
    bool is_sliding, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    uint8_t* __restrict__ d_k_fp4,
    uint8_t* __restrict__ d_v_fp4,
    __half* __restrict__ d_k_sc,
    __half* __restrict__ d_v_sc) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_g = head_dim >> 5;
  const int q_heads = M * n_head;
  const int kv_heads = M * n_head_kv;
  const int total_items = q_heads + kv_heads;
  const int kv_dim = n_head_kv * head_dim;
  const int kv_groups_per_row = n_head_kv * n_g;

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < total_items; item += static_cast<int>(gridDim.x) * 8) {
    if (item < q_heads) {
      float* qh = d_q + static_cast<size_t>(item) * head_dim;
      for (int g = 0; g < n_g; ++g) {
        const float vr = fwht32_lane(qh[(g << 5) + lane], lane);
        qh[(g << 5) + lane] = vr;
      }
    } else {
      const int kvi = item - q_heads;
      const int m = kvi / n_head_kv;
      const int hkv = kvi - m * n_head_kv;
      const int pos = positions[m];
      const int dst_slot = kv_slots ? kv_slots[m] : (is_sliding ? (pos % kv_ring_cap) : pos);
      const __half* kh_in = d_k_f16_tmp + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim;
      const __half* vh_in = d_v_f16_tmp + (static_cast<size_t>(m) * n_head_kv + hkv) * head_dim;
      uint8_t* kh_dst = d_k_fp4 + static_cast<size_t>(dst_slot) * (kv_dim >> 1) + static_cast<size_t>(hkv) * (head_dim >> 1);
      uint8_t* vh_dst = d_v_fp4 + static_cast<size_t>(dst_slot) * (kv_dim >> 1) + static_cast<size_t>(hkv) * (head_dim >> 1);
      __half* ks_dst = d_k_sc + static_cast<size_t>(dst_slot) * kv_groups_per_row + static_cast<size_t>(hkv) * n_g;
      __half* vs_dst = d_v_sc + static_cast<size_t>(dst_slot) * kv_groups_per_row + static_cast<size_t>(hkv) * n_g;

      for (int g = 0; g < n_g; ++g) {
        const float kr = fwht32_lane(__half2float(kh_in[(g << 5) + lane]), lane);
        float kamax = fabsf(kr);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) kamax = fmaxf(kamax, __shfl_xor_sync(0xFFFFFFFFu, kamax, mask));
        const float ksc = (kamax > 1e-12f) ? (kamax / 6.0f) : 0.0f;
        const float kinv = (ksc > 0.0f) ? (1.0f / ksc) : 0.0f;
        const uint8_t kq = fp4_e2m1_quant_val(kr * kinv);
        const uint8_t kq_hi = static_cast<uint8_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<int>(kq), 1));
        if ((lane & 1) == 0) kh_dst[(g << 4) + (lane >> 1)] = static_cast<uint8_t>(kq | (kq_hi << 4));
        if (lane == 0) ks_dst[g] = __float2half_rn(ksc);

        const float vr = fwht32_lane(__half2float(vh_in[(g << 5) + lane]), lane);
        float vamax = fabsf(vr);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) vamax = fmaxf(vamax, __shfl_xor_sync(0xFFFFFFFFu, vamax, mask));
        const float vsc = (vamax > 1e-12f) ? (vamax / 6.0f) : 0.0f;
        const float vinv = (vsc > 0.0f) ? (1.0f / vsc) : 0.0f;
        const uint8_t vq = fp4_e2m1_quant_val(vr * vinv);
        const uint8_t vq_hi = static_cast<uint8_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<int>(vq), 1));
        if ((lane & 1) == 0) vh_dst[(g << 4) + (lane >> 1)] = static_cast<uint8_t>(vq | (vq_hi << 4));
        if (lane == 0) vs_dst[g] = __float2half_rn(vsc);
      }
    }
  }
}

// Universal NVFP4-E2M1 + FWHT-32 FlashAttention (supports single-seq prefill/decode/tree AND multi-seq batched/paged!).
static __global__ void __launch_bounds__(256) k_flash_attention_fp4(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_fp4,
    const uint8_t* __restrict__ v_fp4,
    const __half* __restrict__ k_sc,
    const __half* __restrict__ v_sc,
    const BatchSeqDesc* __restrict__ seqs,
    const int32_t* __restrict__ tok_seq_id,
    int M, int prefix_len,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const int32_t* __restrict__ block_tables = nullptr,
    int block_table_stride = 0,
    const int32_t* __restrict__ prefix_len_ptr = nullptr,
    const int32_t* __restrict__ vision_block_id = nullptr) {
  constexpr int kWarps = 8;
  __shared__ float s_q[512];
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ float s_out[kWarps][512];

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;
  const int n_g = head_dim >> 5;
  const int kv_dim_bytes = (n_head_kv * head_dim) >> 1;
  const int kv_groups_row = n_head_kv * n_g;

  const int eff_pref = (seqs == nullptr && prefix_len_ptr != nullptr) ? prefix_len_ptr[0] : prefix_len;
  const BatchSeqDesc sd = seqs ? seqs[tok_seq_id[m]] : BatchSeqDesc{0, M, 0, eff_pref};
  const int m_local = m - sd.tok_offset;
  const float* q_src = q + (static_cast<size_t>(m) * n_head + h) * head_dim;
  for (int d = tid; d < head_dim; d += 256) s_q[d] = q_src[d];
  __syncthreads();

  const int pos_m = positions ? positions[m] : (sd.prefix_len + m_local);
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(sd.prefix_len, pos_m + 1);

  float m_max = -1e30f;
  float l_sum = 0.0f;

  if (head_dim == 128 || head_dim == 256 || head_dim == 512) {
    // Register-pinned fast paths for head_dim == 128 (4 groups), 256 (8 groups), and 512 (16 groups):
    // Eliminates inner-loop s_q SMEM reads, switches to __expf + fast_tanhf, and avoids local-memory spills!
    auto run_pinned = [&]<int N_G>() {
      constexpr int kD = N_G * 32;
      float qr[N_G];
      float or_acc[N_G];
#pragma unroll
      for (int g = 0; g < N_G; ++g) {
        qr[g] = s_q[(g << 5) + lane];
        or_acc[g] = 0.0f;
      }
      const int half_lane = lane >> 1;
      const int odd_lane = lane & 1;

      auto attend_slot_pinned = [&](int slot) {
        const uint8_t* kh = k_fp4 + static_cast<size_t>(slot) * kv_dim_bytes + static_cast<size_t>(hkv) * (kD >> 1);
        const uint8_t* vh = v_fp4 + static_cast<size_t>(slot) * kv_dim_bytes + static_cast<size_t>(hkv) * (kD >> 1);
        const __half* ks = k_sc + static_cast<size_t>(slot) * kv_groups_row + static_cast<size_t>(hkv) * N_G;
        const __half* vs = v_sc + static_cast<size_t>(slot) * kv_groups_row + static_cast<size_t>(hkv) * N_G;

        float dot = 0.0f;
#pragma unroll
        for (int g = 0; g < N_G; ++g) {
          const uint8_t pk = __ldg(&kh[(g << 4) + half_lane]);
          const float ksc = __half2float(__ldg(&ks[g]));
          dot = __fmaf_rn(qr[g], fp4_e2m1_dequant_nibble(odd_lane ? (pk >> 4) : (pk & 15u)) * ksc, dot);
        }
        dot = warp_reduce_sum(dot) * attn_scale;
        if (softcap > 0.0f) dot = softcap * fast_tanhf(dot / softcap);
        const float m_new = fmaxf(m_max, dot);
        const float alpha = __expf(m_max - m_new);
        const float beta = __expf(dot - m_new);
        l_sum = l_sum * alpha + beta;

#pragma unroll
        for (int g = 0; g < N_G; ++g) {
          const uint8_t pv = __ldg(&vh[(g << 4) + half_lane]);
          const float vsc = __half2float(__ldg(&vs[g]));
          or_acc[g] = __fmaf_rn(beta, fp4_e2m1_dequant_nibble(odd_lane ? (pv >> 4) : (pv & 15u)) * vsc, or_acc[g] * alpha);
        }
        m_max = m_new;
      };

      for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
        int slot = sd.kv_base + (is_sliding ? (t % kv_ring_cap) : t);
        if (block_table_stride > 0 && block_tables != nullptr) {
          const int bid = block_tables[sd.kv_base * block_table_stride + (t >> 4)];
          if (bid < 0) continue;
          slot = (bid << 4) + (t & 15);
        }
        attend_slot_pinned(slot);
      }
      const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
      const int vb_m = (vision_block_id != nullptr && tree_mask == nullptr && seqs == nullptr) ? vision_block_id[m] : -1;
      for (int j = warp; j < sd.tok_count; j += kWarps) {
        const int pos_j = positions ? positions[sd.tok_offset + j] : (sd.prefix_len + j);
        bool visible = false;
        if (tree_mask) {
          visible = (((mask_m >> j) & 1u) != 0u) && (pos_j >= min_pos);
        } else if (vision_block_id != nullptr && seqs == nullptr) {
          const int vb_j = vision_block_id[j];
          visible = model::gemma4_flash_prefill_mask_allows(
              pos_j, pos_m, min_pos, pos_j + 1, vb_m, vb_j, is_sliding, sliding_window);
        } else {
          visible = (j <= m_local) && (pos_j >= min_pos);
        }
        if (visible) {
          int slot;
          if (kv_slots) {
            slot = kv_slots[sd.tok_offset + j];
          } else if (block_table_stride > 0 && block_tables != nullptr) {
            const int bid = block_tables[sd.kv_base * block_table_stride + (pos_j >> 4)];
            if (bid < 0) continue;
            slot = (bid << 4) + (pos_j & 15);
          } else {
            slot = sd.kv_base + (is_sliding ? (pos_j % kv_ring_cap) : pos_j);
          }
          attend_slot_pinned(slot);
        }
      }

      if (lane == 0) {
        s_max[warp] = m_max;
        s_sum[warp] = l_sum;
      }
#pragma unroll
      for (int g = 0; g < N_G; ++g) s_out[warp][(g << 5) + lane] = or_acc[g];
      __syncthreads();

      if (warp == 0) {
        float g_max = -1e30f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
        float g_sum = 0.0f;
        float w_scale[kWarps];
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          w_scale[w] = (s_sum[w] > 0.0f) ? __expf(s_max[w] - g_max) : 0.0f;
          g_sum += s_sum[w] * w_scale[w];
        }
        const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        float* dst = attn_out + (static_cast<size_t>(m) * n_head + h) * kD;
#pragma unroll
        for (int g = 0; g < N_G; ++g) {
          float val = 0.0f;
#pragma unroll
          for (int w = 0; w < kWarps; ++w) val = __fmaf_rn(s_out[w][(g << 5) + lane], w_scale[w], val);
          dst[(g << 5) + lane] = fwht32_lane(val * inv_sum, lane);
        }
      }
    };
    if (head_dim == 128) run_pinned.template operator()<4>();
    else if (head_dim == 256) run_pinned.template operator()<8>();
    else run_pinned.template operator()<16>();
    return;
  }

  float o_acc[16] = {};

  auto attend_slot = [&](int slot) {
    const uint8_t* kh = k_fp4 + static_cast<size_t>(slot) * kv_dim_bytes + static_cast<size_t>(hkv) * (head_dim >> 1);
    const uint8_t* vh = v_fp4 + static_cast<size_t>(slot) * kv_dim_bytes + static_cast<size_t>(hkv) * (head_dim >> 1);
    const __half* ks = k_sc + static_cast<size_t>(slot) * kv_groups_row + static_cast<size_t>(hkv) * n_g;
    const __half* vs = v_sc + static_cast<size_t>(slot) * kv_groups_row + static_cast<size_t>(hkv) * n_g;

    float dot = 0.0f;
    for (int g = 0; g < n_g; ++g) {
      const float kscale = __half2float(__ldg(&ks[g]));
      const uint8_t pk = __ldg(&kh[(g << 4) + (lane >> 1)]);
      const uint8_t knib = (lane & 1) ? (pk >> 4) : (pk & 15u);
      const float kval = fp4_e2m1_dequant_nibble(knib) * kscale;
      dot += s_q[(g << 5) + lane] * kval;
    }
    dot = warp_reduce_sum(dot) * attn_scale;
    if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
    const float m_new = fmaxf(m_max, dot);
    const float alpha = expf(m_max - m_new);
    const float beta = expf(dot - m_new);
    l_sum = l_sum * alpha + beta;
    for (int g = 0; g < n_g; ++g) {
      const float vscale = __half2float(__ldg(&vs[g]));
      const uint8_t pv = __ldg(&vh[(g << 4) + (lane >> 1)]);
      const uint8_t vnib = (lane & 1) ? (pv >> 4) : (pv & 15u);
      const float vval = fp4_e2m1_dequant_nibble(vnib) * vscale;
      o_acc[g] = o_acc[g] * alpha + beta * vval;
    }
    m_max = m_new;
  };

  for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
    int slot = sd.kv_base + (is_sliding ? (t % kv_ring_cap) : t);
    if (block_table_stride > 0 && block_tables != nullptr) {
      const int bid = block_tables[sd.kv_base * block_table_stride + (t >> 4)];
      if (bid < 0) continue;
      slot = (bid << 4) + (t & 15);
    }
    attend_slot(slot);
  }
  const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
  const int vb_m = (vision_block_id != nullptr && tree_mask == nullptr && seqs == nullptr) ? vision_block_id[m] : -1;
  for (int j = warp; j < sd.tok_count; j += kWarps) {
    const int pos_j = positions ? positions[sd.tok_offset + j] : (sd.prefix_len + j);
    bool visible = false;
    if (tree_mask) {
      visible = (((mask_m >> j) & 1u) != 0u) && (pos_j >= min_pos);
    } else if (vision_block_id != nullptr && seqs == nullptr) {
      const int vb_j = vision_block_id[j];
      visible = model::gemma4_flash_prefill_mask_allows(
          pos_j, pos_m, min_pos, pos_j + 1, vb_m, vb_j, is_sliding, sliding_window);
    } else {
      visible = (j <= m_local) && (pos_j >= min_pos);
    }
    if (visible) {
      int slot;
      if (kv_slots) {
        slot = kv_slots[sd.tok_offset + j];
      } else if (block_table_stride > 0 && block_tables != nullptr) {
        const int bid = block_tables[sd.kv_base * block_table_stride + (pos_j >> 4)];
        if (bid < 0) continue;
        slot = (bid << 4) + (pos_j & 15);
      } else {
        slot = sd.kv_base + (is_sliding ? (pos_j % kv_ring_cap) : pos_j);
      }
      attend_slot(slot);
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
  for (int g = 0; g < n_g; ++g) s_out[warp][(g << 5) + lane] = o_acc[g];
  __syncthreads();

  if (warp == 0) {
    float g_max = -1e30f;
    for (int w = 0; w < kWarps; ++w) if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
    float g_sum = 0.0f;
    float w_scale[kWarps];
    for (int w = 0; w < kWarps; ++w) {
      w_scale[w] = (s_sum[w] > 0.0f) ? expf(s_max[w] - g_max) : 0.0f;
      g_sum += s_sum[w] * w_scale[w];
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float* dst = attn_out + (static_cast<size_t>(m) * n_head + h) * head_dim;
    for (int g = 0; g < n_g; ++g) {
      float val = 0.0f;
      for (int w = 0; w < kWarps; ++w) val += s_out[w][(g << 5) + lane] * w_scale[w];
      dst[(g << 5) + lane] = fwht32_lane(val * inv_sum, lane);
    }
  }
}

// Unified Ampere Tensor-Core FP4-KV FlashPrefill (`D=128/256/512`, single & batched) + Register-Pinned Decode Fallback:
// Unlocks 5x-6x faster 4K/16K/32K prefill under `--kv-mode fp4` (128K Gemma 4 31B in 24GB VRAM)!
inline void launch_flash_attention_fp4(
    cudaStream_t stream,
    const float* d_q,
    const uint8_t* d_k_fp4, const uint8_t* d_v_fp4,
    const __half* d_k_sc, const __half* d_v_sc,
    const BatchSeqDesc* d_seqs, const int32_t* d_tok_seq_id,
    int n_seqs, int max_seq_toks,
    int M, int prefix_len,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* d_positions, const int32_t* d_kv_slots,
    const uint32_t* d_tree_mask, float* d_attn_out,
    const int32_t* d_block_tables = nullptr, int block_table_stride = 0,
    const int32_t* d_prefix_len_ptr = nullptr,
    const int32_t* d_vision_block_id = nullptr) {
  const AxdGpuDevInfo ginfo = axd_current_gpu_info(nullptr, stream);
  const int cached_cc = ginfo.cc_major;
  const int cached_cc_full = ginfo.cc_major * 10 + ginfo.cc_minor;
  const int cached_max_smem = ginfo.max_smem;
  const size_t cached_l2_bytes = ginfo.l2_bytes;
  const bool fast_f16 = ginfo.acc_f32_halved;
  auto finish_fwht32 = [&]() {
    const int total_heads = M * n_head;
    if (total_heads > 0) {
      k_fwht32_heads_inplace<<<static_cast<unsigned>((total_heads + 7) / 8), 256, 0, stream>>>(
          d_attn_out, total_heads, head_dim);
    }
  };

  if (d_seqs != nullptr) {
    // Batched multi-sequence FP4-KV Tensor-Core Prefill (`D=256/512`):
    if (cached_cc_full >= 75 && d_tree_mask == nullptr && n_seqs >= 1 && max_seq_toks > 32 &&
        n_head_kv > 0 && (n_head % n_head_kv == 0)) {
      const int gqa = n_head / n_head_kv;
      if (head_dim == 256 && cached_max_smem >= static_cast<int>(sizeof(FlashPrefillSm86D256Smem))) {
        auto run_fp4_bpf_d256 = [&]<bool FAST_F16>() -> bool {
          static AxdSmemAttrCache fp4_bpf_d256{};
          if (axd_configure_smem_attr(k_flash_prefill_m16n8k16_d256_sm86<false, false, true, true, FAST_F16>,
                                      static_cast<int>(sizeof(FlashPrefillSm86D256Smem)), fp4_bpf_d256, stream)) {
            const int tiles_per_seq = (max_seq_toks * gqa + 63) / 64;
            const dim3 grid(static_cast<unsigned>(n_head_kv), static_cast<unsigned>(n_seqs * tiles_per_seq));
            k_flash_prefill_m16n8k16_d256_sm86<false, false, true, true, FAST_F16><<<grid, 128, sizeof(FlashPrefillSm86D256Smem), stream>>>(
                d_q, d_k_fp4, d_v_fp4, n_seqs, tiles_per_seq, d_seqs,
                n_head, n_head_kv, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
                d_attn_out, d_k_sc, d_v_sc, d_block_tables, block_table_stride, nullptr);
            return true;
          }
          return false;
        };
        if (fast_f16 ? run_fp4_bpf_d256.template operator()<true>() : run_fp4_bpf_d256.template operator()<false>()) {
          finish_fwht32();
          return;
        }
      }
      if (head_dim == 512 && cached_cc >= 8 && cached_max_smem >= static_cast<int>(sizeof(FlashPrefillSm86D512Smem))) {
        auto run_fp4_bpf_d512 = [&]<bool FAST_F16>() -> bool {
          static AxdSmemAttrCache fp4_bpf_d512{};
          if (axd_configure_smem_attr(k_flash_prefill_m16n8k16_d512_sm86<false, false, true, true, FAST_F16>,
                                      static_cast<int>(sizeof(FlashPrefillSm86D512Smem)), fp4_bpf_d512, stream)) {
            const int tiles_per_seq = (max_seq_toks * gqa + 63) / 64;
            const dim3 grid(static_cast<unsigned>(n_head_kv), static_cast<unsigned>(n_seqs * tiles_per_seq));
            k_flash_prefill_m16n8k16_d512_sm86<false, false, true, true, FAST_F16><<<grid, 256, sizeof(FlashPrefillSm86D512Smem), stream>>>(
                d_q, d_k_fp4, d_v_fp4, n_seqs, tiles_per_seq, d_seqs,
                n_head, n_head_kv, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
                d_attn_out, d_k_sc, d_v_sc, d_block_tables, block_table_stride);
            return true;
          }
          return false;
        };
        if (fast_f16 ? run_fp4_bpf_d512.template operator()<true>() : run_fp4_bpf_d512.template operator()<false>()) {
          finish_fwht32();
          return;
        }
      }
      if (head_dim == 512 && cached_max_smem >= static_cast<int>(sizeof(FlashPrefillSm75D512Smem))) {
        auto run_fp4_bpf_d512_sm75 = [&]<bool FAST_F16>() -> bool {
          static AxdSmemAttrCache fp4_bpf_d512_sm75{};
          if (axd_configure_smem_attr(k_flash_prefill_m16n8k16_d512_sm75<false, false, true, true, FAST_F16>,
                                      static_cast<int>(sizeof(FlashPrefillSm75D512Smem)), fp4_bpf_d512_sm75, stream)) {
            const int tiles_per_seq = (max_seq_toks * gqa + 31) / 32;
            const dim3 grid(static_cast<unsigned>(n_head_kv), static_cast<unsigned>(n_seqs * tiles_per_seq));
            k_flash_prefill_m16n8k16_d512_sm75<false, false, true, true, FAST_F16><<<grid, 128, sizeof(FlashPrefillSm75D512Smem), stream>>>(
                d_q, d_k_fp4, d_v_fp4, n_seqs, tiles_per_seq, d_seqs,
                n_head, n_head_kv, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
                d_attn_out, d_k_sc, d_v_sc, d_block_tables, block_table_stride);
            return true;
          }
          return false;
        };
        if (fast_f16 ? run_fp4_bpf_d512_sm75.template operator()<true>() : run_fp4_bpf_d512_sm75.template operator()<false>()) {
          finish_fwht32();
          return;
        }
      }
    }
  } else {
    // Single-sequence FP4-KV Tensor-Core Prefill (`D=128/256/512`):
    const bool prefill_eligible =
        ((M >= 16) || (M >= 1 && d_vision_block_id != nullptr)) &&
        d_tree_mask == nullptr && d_kv_slots == nullptr && d_prefix_len_ptr == nullptr &&
        n_head_kv > 0 && (n_head % n_head_kv == 0) && cached_cc_full >= 75;
    if (prefill_eligible) {
      const int gqa = n_head / n_head_kv;
      const int eff_kv_span = is_sliding ? std::min(prefix_len + M, sliding_window + M) : (prefix_len + M);
      const size_t layer_kv_bytes = static_cast<size_t>(eff_kv_span) * static_cast<size_t>(n_head_kv) *
                                    static_cast<size_t>(head_dim);  // ~0.5B K + 0.5B V
      const bool use_head_grouped = (!is_sliding) && (n_head_kv > 1) && (layer_kv_bytes > cached_l2_bytes);
      if (head_dim == 512 && d_vision_block_id == nullptr && cached_cc >= 8 &&
          cached_max_smem >= static_cast<int>(sizeof(FlashPrefillSm86D512Smem))) {
        const unsigned n_qt = static_cast<unsigned>((M * gqa + 63) / 64);
        auto run_fp4_pf_d512 = [&]<bool FAST_F16>() -> bool {
          static AxdSmemAttrCache fp4_pf_d512_ng{}, fp4_pf_d512_hg{};
          if (use_head_grouped &&
              axd_configure_smem_attr(k_flash_prefill_m16n8k16_d512_sm86<false, true, false, true, FAST_F16>,
                                      static_cast<int>(sizeof(FlashPrefillSm86D512Smem)), fp4_pf_d512_hg, stream)) {
            const dim3 grid(n_qt, static_cast<unsigned>(n_head_kv));
            k_flash_prefill_m16n8k16_d512_sm86<false, true, false, true, FAST_F16><<<grid, 256, sizeof(FlashPrefillSm86D512Smem), stream>>>(
                d_q, d_k_fp4, d_v_fp4, M, prefix_len, nullptr, n_head, n_head_kv,
                attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
                d_attn_out, d_k_sc, d_v_sc, d_block_tables, 0);
            return true;
          }
          if (axd_configure_smem_attr(k_flash_prefill_m16n8k16_d512_sm86<false, false, false, true, FAST_F16>,
                                      static_cast<int>(sizeof(FlashPrefillSm86D512Smem)), fp4_pf_d512_ng, stream)) {
            const dim3 grid(static_cast<unsigned>(n_head_kv), n_qt);
            k_flash_prefill_m16n8k16_d512_sm86<false, false, false, true, FAST_F16><<<grid, 256, sizeof(FlashPrefillSm86D512Smem), stream>>>(
                d_q, d_k_fp4, d_v_fp4, M, prefix_len, nullptr, n_head, n_head_kv,
                attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
                d_attn_out, d_k_sc, d_v_sc, d_block_tables, 0);
            return true;
          }
          return false;
        };
        if (fast_f16 ? run_fp4_pf_d512.template operator()<true>() : run_fp4_pf_d512.template operator()<false>()) {
          finish_fwht32();
          return;
        }
      }
      if (head_dim == 512 && d_vision_block_id == nullptr &&
          cached_max_smem >= static_cast<int>(sizeof(FlashPrefillSm75D512Smem))) {
        const unsigned n_qt = static_cast<unsigned>((M * gqa + 31) / 32);
        auto run_fp4_pf_d512_sm75 = [&]<bool FAST_F16>() -> bool {
          static AxdSmemAttrCache fp4_pf_d512_sm75_ng{}, fp4_pf_d512_sm75_hg{};
          if (use_head_grouped &&
              axd_configure_smem_attr(k_flash_prefill_m16n8k16_d512_sm75<false, true, false, true, FAST_F16>,
                                      static_cast<int>(sizeof(FlashPrefillSm75D512Smem)), fp4_pf_d512_sm75_hg, stream)) {
            const dim3 grid(n_qt, static_cast<unsigned>(n_head_kv));
            k_flash_prefill_m16n8k16_d512_sm75<false, true, false, true, FAST_F16><<<grid, 128, sizeof(FlashPrefillSm75D512Smem), stream>>>(
                d_q, d_k_fp4, d_v_fp4, M, prefix_len, nullptr, n_head, n_head_kv,
                attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
                d_attn_out, d_k_sc, d_v_sc, d_block_tables, 0);
            return true;
          }
          if (axd_configure_smem_attr(k_flash_prefill_m16n8k16_d512_sm75<false, false, false, true, FAST_F16>,
                                      static_cast<int>(sizeof(FlashPrefillSm75D512Smem)), fp4_pf_d512_sm75_ng, stream)) {
            const dim3 grid(static_cast<unsigned>(n_head_kv), n_qt);
            k_flash_prefill_m16n8k16_d512_sm75<false, false, false, true, FAST_F16><<<grid, 128, sizeof(FlashPrefillSm75D512Smem), stream>>>(
                d_q, d_k_fp4, d_v_fp4, M, prefix_len, nullptr, n_head, n_head_kv,
                attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
                d_attn_out, d_k_sc, d_v_sc, d_block_tables, 0);
            return true;
          }
          return false;
        };
        if (fast_f16 ? run_fp4_pf_d512_sm75.template operator()<true>() : run_fp4_pf_d512_sm75.template operator()<false>()) {
          finish_fwht32();
          return;
        }
      }
      if (head_dim == 256 && cached_max_smem >= static_cast<int>(sizeof(FlashPrefillSm86D256Smem))) {
        const unsigned n_qt = static_cast<unsigned>((M * gqa + 63) / 64);
        auto run_fp4_pf_d256 = [&]<bool FAST_F16>() -> bool {
          static AxdSmemAttrCache fp4_pf_d256_ng{}, fp4_pf_d256_hg{};
          if (use_head_grouped && d_vision_block_id == nullptr &&
              axd_configure_smem_attr(k_flash_prefill_m16n8k16_d256_sm86<false, true, false, true, FAST_F16>,
                                      static_cast<int>(sizeof(FlashPrefillSm86D256Smem)), fp4_pf_d256_hg, stream)) {
            const dim3 grid(n_qt, static_cast<unsigned>(n_head_kv));
            k_flash_prefill_m16n8k16_d256_sm86<false, true, false, true, FAST_F16><<<grid, 128, sizeof(FlashPrefillSm86D256Smem), stream>>>(
                d_q, d_k_fp4, d_v_fp4, M, prefix_len, nullptr, n_head, n_head_kv,
                attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
                d_attn_out, d_k_sc, d_v_sc, d_block_tables, 0, nullptr);
            return true;
          }
          if (axd_configure_smem_attr(k_flash_prefill_m16n8k16_d256_sm86<false, false, false, true, FAST_F16>,
                                      static_cast<int>(sizeof(FlashPrefillSm86D256Smem)), fp4_pf_d256_ng, stream)) {
            const dim3 grid(static_cast<unsigned>(n_head_kv), n_qt);
            k_flash_prefill_m16n8k16_d256_sm86<false, false, false, true, FAST_F16><<<grid, 128, sizeof(FlashPrefillSm86D256Smem), stream>>>(
                d_q, d_k_fp4, d_v_fp4, M, prefix_len, nullptr, n_head, n_head_kv,
                attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
                d_attn_out, d_k_sc, d_v_sc, d_block_tables, 0, d_vision_block_id);
            return true;
          }
          return false;
        };
        if (fast_f16 ? run_fp4_pf_d256.template operator()<true>() : run_fp4_pf_d256.template operator()<false>()) {
          finish_fwht32();
          return;
        }
      }
      if (head_dim == 128 && d_vision_block_id == nullptr) {
        const unsigned n_qt = static_cast<unsigned>((M * gqa + 127) / 128);
        auto run_fp4_pf_d128 = [&]<bool FAST_F16>() {
          static AxdSmemAttrCache fp4_pf_d128_ng{}, fp4_pf_d128_hg{};
          if (use_head_grouped) {
            (void)axd_configure_smem_attr(k_flash_prefill_m16n8k16_d128_sm86<false, true, true, FAST_F16>, 0, fp4_pf_d128_hg, stream);
            const dim3 grid(n_qt, static_cast<unsigned>(n_head_kv));
            k_flash_prefill_m16n8k16_d128_sm86<false, true, true, FAST_F16><<<grid, 256, 0, stream>>>(
                d_q, d_k_fp4, d_v_fp4, M, prefix_len, n_head, n_head_kv,
                attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
                d_attn_out, d_k_sc, d_v_sc, d_block_tables);
          } else {
            (void)axd_configure_smem_attr(k_flash_prefill_m16n8k16_d128_sm86<false, false, true, FAST_F16>, 0, fp4_pf_d128_ng, stream);
            const dim3 grid(static_cast<unsigned>(n_head_kv), n_qt);
            k_flash_prefill_m16n8k16_d128_sm86<false, false, true, FAST_F16><<<grid, 256, 0, stream>>>(
                d_q, d_k_fp4, d_v_fp4, M, prefix_len, n_head, n_head_kv,
                attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
                d_attn_out, d_k_sc, d_v_sc, d_block_tables);
          }
        };
        if (fast_f16) run_fp4_pf_d128.template operator()<true>();
        else          run_fp4_pf_d128.template operator()<false>();
        finish_fwht32();
        return;
      }
    }
  }

  const dim3 fp4_attn_grid(static_cast<unsigned>(n_head), static_cast<unsigned>(M));
  k_flash_attention_fp4<<<fp4_attn_grid, 256, 0, stream>>>(
      d_q, d_k_fp4, d_v_fp4, d_k_sc, d_v_sc, d_seqs, d_tok_seq_id,
      M, prefix_len, n_head, n_head_kv, head_dim,
      attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
      d_positions, d_kv_slots, d_tree_mask, d_attn_out,
      d_block_tables, block_table_stride, d_prefix_len_ptr, d_vision_block_id);
}

// ---- 9. Runtime LoRA Adapter Kernels (`y += scale * (x @ A^T) @ B^T`) ----
static __global__ void __launch_bounds__(256) k_lora_proj_a(
    const float* __restrict__ x, int ldx,
    const float* __restrict__ A,
    int M, int rank, int in_dim, float scale,
    float* __restrict__ tmp,
    int lda = 0) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r = static_cast<int>(blockIdx.x) * 8 + warp;
  const int m = static_cast<int>(blockIdx.y);
  if (m >= M || r >= rank) return;
  const int eff_lda = (lda > 0) ? lda : in_dim;
  const float* xm = x + static_cast<size_t>(m) * ldx;
  const float* ar = A + static_cast<size_t>(r) * eff_lda;
  float acc = 0.0f;
  for (int k = lane; k < in_dim; k += 32) {
    acc = __fmaf_rn(xm[k], ar[k], acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) tmp[static_cast<size_t>(m) * rank + r] = acc * scale;
}

static __global__ void __launch_bounds__(256) k_lora_proj_b_add(
    const float* __restrict__ tmp,
    const float* __restrict__ B,
    int M, int rank, int out_dim,
    float* __restrict__ y, int ldy) {
  const int n = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  if (m >= M || n >= out_dim) return;
  const float* tm = tmp + static_cast<size_t>(m) * rank;
  const float* bn = B + static_cast<size_t>(n) * rank;
  float acc = 0.0f;
  for (int r = 0; r < rank; ++r) {
    acc = __fmaf_rn(tm[r], bn[r], acc);
  }
  y[static_cast<size_t>(m) * ldy + n] += acc;
}

inline void launch_lora_add(
    cudaStream_t stream,
    const float* d_x, int ldx,
    const float* d_A, const float* d_B,
    float* d_tmp,
    int M, int rank, int in_dim, int out_dim, float scale,
    float* d_y, int ldy,
    int lda = 0) {
  if (M <= 0 || rank <= 0 || scale == 0.0f) return;
  const dim3 ga(static_cast<unsigned>((rank + 7) / 8), static_cast<unsigned>(M));
  k_lora_proj_a<<<ga, 256, 0, stream>>>(d_x, ldx, d_A, M, rank, in_dim, scale, d_tmp, lda);
  const dim3 gb(static_cast<unsigned>((out_dim + 255) / 256), static_cast<unsigned>(M));
  k_lora_proj_b_add<<<gb, 256, 0, stream>>>(d_tmp, d_B, M, rank, out_dim, d_y, ldy);
}

// ---- 10. Gemma 4 E2B/E4B Per-Layer Embeddings (PLE) Kernels ----
static __global__ void __launch_bounds__(256) k_ple_combine_layers(
    const float* __restrict__ ple_proj,
    const float* __restrict__ ple_tok,
    const float* __restrict__ proj_norm_w,
    int M, int n_layer, int ple_dim,
    float proj_scale, float tok_scale, float rms_eps, bool add_unit,
    float* __restrict__ ple_out) {
  const int tid = static_cast<int>(threadIdx.x);
  const int ml = static_cast<int>(blockIdx.x);
  if (ml >= M * n_layer) return;
  const int m = ml / n_layer;
  const int l = ml - m * n_layer;
  const size_t off = (static_cast<size_t>(m) * n_layer + l) * ple_dim;
  const float* p_in = ple_proj + off;
  const float* t_in = ple_tok + off;
  float* o_dst = ple_out + off;

  __shared__ float s_sq[8];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float sq = 0.0f;
  for (int d = tid; d < ple_dim; d += 256) {
    const float v = p_in[d] * proj_scale;
    sq += v * v;
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? s_sq[lane] : 0.0f;
    tot = warp_reduce_sum(tot);
    if (lane == 0) s_sq[0] = rsqrtf(tot / static_cast<float>(ple_dim) + rms_eps);
  }
  __syncthreads();
  const float inv_rms = proj_norm_w ? s_sq[0] : 1.0f;
  constexpr float kInvSqrt2 = 0.7071067811865475f;
  for (int d = tid; d < ple_dim; d += 256) {
    float pv = p_in[d] * proj_scale;
    if (proj_norm_w) {
      const float w = add_unit ? (1.0f + proj_norm_w[d]) : proj_norm_w[d];
      pv = pv * inv_rms * w;
    }
    o_dst[d] = (pv + t_in[d] * tok_scale) * kInvSqrt2;
  }
}

static __global__ void __launch_bounds__(256) k_ple_gelu_mul_slice(
    float* __restrict__ gate,
    const float* __restrict__ ple_all,
    int M, int n_layer, int l, int ple_dim) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx >= M * ple_dim) return;
  const int m = idx / ple_dim;
  const int d = idx - m * ple_dim;
  const float x = gate[idx];
  const float g = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
  gate[idx] = g * ple_all[(static_cast<size_t>(m) * n_layer + l) * ple_dim + d];
}

// ---- 11. Embedding Pooling + Optional L2 Normalization (`POST /v1/embeddings`) ----
static __global__ void __launch_bounds__(256) k_pool_embedding_rows(
    const float* __restrict__ x, int M, int D, bool mean_pool,
    float* __restrict__ out_accum) {
  const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (d >= D) return;
  if (!mean_pool) {
    out_accum[d] = x[static_cast<size_t>(M - 1) * D + d];
  } else {
    float s = 0.0f;
    for (int m = 0; m < M; ++m) s += x[static_cast<size_t>(m) * D + d];
    out_accum[d] += s;
  }
}


// ============================================================================================================
// Wave 3B (Pillar 3C): Zero-Spill Bounded Top-64 + Online Exact FP64 LSE LM-Head
// ============================================================================================================
inline constexpr int kTopK64 = axd::spec::ds::kTopK64MaxK;
inline constexpr int kTopK64Chunks = 64;

__device__ __forceinline__ bool gpu_topk64_better(float sa, int32_t ia, float sb, int32_t ib) {
  if (ia == 0x7FFFFFFF) return false;
  if (ib == 0x7FFFFFFF) return true;
  return (sa > sb) || (sa == sb && ia < ib);
}

__device__ __forceinline__ void gpu_bitonic_sort_512_desc(float* s_v, int32_t* s_i, int tid) {
  for (int size = 2; size <= 512; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const int mask = stride - 1;
      const int lo = ((tid & ~mask) << 1) | (tid & mask);
      const int hi = lo | stride;
      const bool desc = ((lo & size) == 0);
      const float va = s_v[lo];
      const int32_t ia = s_i[lo];
      const float vb = s_v[hi];
      const int32_t ib = s_i[hi];
      const bool a_better = gpu_topk64_better(va, ia, vb, ib);
      if (desc ? (!a_better) : a_better) {
        s_v[lo] = vb; s_i[lo] = ib;
        s_v[hi] = va; s_i[hi] = ia;
      }
      __syncthreads();
    }
  }
}

static __global__ void __launch_bounds__(256) k_logit_softcap_topk64_lse_stage1(
    float* __restrict__ logits, int n_vocab, float softcap, float output_multiplier,
    bool need_scaled_logits,
    float* __restrict__ s1_val, int32_t* __restrict__ s1_idx,
    float* __restrict__ s1_max, double* __restrict__ s1_sum_exp) {
  __shared__ float s_v[512];
  __shared__ int32_t s_i[512];
  __shared__ double s_wmax[8];
  __shared__ double s_wsum[8];

  const int chunk_id = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid < kTopK64) {
    s_v[tid] = -1e38f;
    s_i[tid] = 0x7FFFFFFF;
  }
  __syncthreads();

  float* row = logits + static_cast<size_t>(m) * n_vocab;
  const bool modify = (output_multiplier != 1.0f) || (softcap > 0.0f);
  const int chunk_sz = (n_vocab + kTopK64Chunks - 1) / kTopK64Chunks;
  const int beg = chunk_id * chunk_sz;
  const int end = (beg + chunk_sz < n_vocab) ? (beg + chunk_sz) : n_vocab;

  double t_max = -1e300;
  double t_sum = 0.0;

  for (int base = beg; base < end; base += 256) {
    const int idx = base + tid;
    float v = -1e38f;
    bool valid = false;
    if (idx < end) {
      float raw = row[idx] * output_multiplier;
      if (softcap > 0.0f) raw = softcap * tanhf(raw / softcap);
      if (need_scaled_logits && modify) row[idx] = raw;
      if (isfinite(raw)) {
        v = raw;
        valid = true;
        const double dv = static_cast<double>(raw);
        if (t_sum == 0.0) {
          t_max = dv;
          t_sum = 1.0;
        } else if (dv > t_max) {
          t_sum = t_sum * exp(t_max - dv) + 1.0;
          t_max = dv;
        } else {
          t_sum += exp(dv - t_max);
        }
      }
    }
    const float cut_v = s_v[kTopK64 - 1];
    const int32_t cut_i = s_i[kTopK64 - 1];
    const bool take = valid && gpu_topk64_better(v, idx, cut_v, cut_i);
    if (__syncthreads_or(take)) {
      s_v[kTopK64 + tid] = take ? v : -1e38f;
      s_i[kTopK64 + tid] = take ? idx : 0x7FFFFFFF;
      if (tid < 192) {
        s_v[320 + tid] = -1e38f;
        s_i[320 + tid] = 0x7FFFFFFF;
      }
      __syncthreads();
      gpu_bitonic_sort_512_desc(s_v, s_i, tid);
    }
  }

  double wm = t_max;
  double ws = t_sum;
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const double om = __shfl_xor_sync(0xFFFFFFFFu, wm, mask);
    const double os = __shfl_xor_sync(0xFFFFFFFFu, ws, mask);
    if (os > 0.0) {
      if (ws == 0.0) {
        wm = om; ws = os;
      } else if (om > wm) {
        ws = ws * exp(wm - om) + os;
        wm = om;
      } else {
        ws += os * exp(om - wm);
      }
    }
  }
  if (lane == 0) {
    s_wmax[warp] = wm;
    s_wsum[warp] = ws;
  }
  __syncthreads();

  const size_t out_base = (static_cast<size_t>(m) * kTopK64Chunks + chunk_id) * kTopK64;
  if (tid < kTopK64) {
    s1_val[out_base + tid] = s_v[tid];
    s1_idx[out_base + tid] = s_i[tid];
  }
  if (tid == 0) {
    double gm = -1e300;
    double gs = 0.0;
    for (int w = 0; w < 8; ++w) {
      const double m_w = s_wmax[w];
      const double s_w = s_wsum[w];
      if (s_w > 0.0) {
        if (gs == 0.0) {
          gm = m_w; gs = s_w;
        } else if (m_w > gm) {
          gs = gs * exp(gm - m_w) + s_w;
          gm = m_w;
        } else {
          gs += s_w * exp(m_w - gm);
        }
      }
    }
    const size_t c_idx = static_cast<size_t>(m) * kTopK64Chunks + chunk_id;
    s1_max[c_idx] = (gs > 0.0) ? static_cast<float>(gm) : -1e38f;
    s1_sum_exp[c_idx] = gs;
  }
}

static __global__ void __launch_bounds__(256) k_logit_softcap_topk64_lse_stage2(
    const float* __restrict__ s1_val, const int32_t* __restrict__ s1_idx,
    const float* __restrict__ s1_max, const double* __restrict__ s1_sum_exp,
    float* __restrict__ out_val, int32_t* __restrict__ out_idx,
    float* __restrict__ out_max, double* __restrict__ out_sum_exp,
    double* __restrict__ out_lse, int32_t* __restrict__ argmax_out) {
  __shared__ float s_v[512];
  __shared__ int32_t s_i[512];

  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);

  if (tid < kTopK64) {
    s_v[tid] = -1e38f;
    s_i[tid] = 0x7FFFFFFF;
  }
  __syncthreads();

  constexpr int kTotal = kTopK64Chunks * kTopK64;
  const size_t in_base = static_cast<size_t>(m) * kTotal;
  for (int base = 0; base < kTotal; base += 256) {
    const float v = s1_val[in_base + base + tid];
    const int32_t idx = s1_idx[in_base + base + tid];
    const bool take = (idx != 0x7FFFFFFF) && gpu_topk64_better(v, idx, s_v[kTopK64 - 1], s_i[kTopK64 - 1]);
    if (__syncthreads_or(take)) {
      s_v[kTopK64 + tid] = take ? v : -1e38f;
      s_i[kTopK64 + tid] = take ? idx : 0x7FFFFFFF;
      if (tid < 192) {
        s_v[320 + tid] = -1e38f;
        s_i[320 + tid] = 0x7FFFFFFF;
      }
      __syncthreads();
      gpu_bitonic_sort_512_desc(s_v, s_i, tid);
    }
  }

  if (tid < kTopK64) {
    const size_t out_base = static_cast<size_t>(m) * kTopK64;
    out_val[out_base + tid] = s_v[tid];
    out_idx[out_base + tid] = (s_i[tid] == 0x7FFFFFFF) ? -1 : s_i[tid];
  }
  if (tid == 0) {
    const size_t c_base = static_cast<size_t>(m) * kTopK64Chunks;
    double gm = -1e300;
    double gs = 0.0;
    for (int c = 0; c < kTopK64Chunks; ++c) {
      const double sc = s1_sum_exp[c_base + c];
      if (sc <= 0.0) continue;
      const double mc = static_cast<double>(s1_max[c_base + c]);
      if (gs == 0.0) {
        gm = mc; gs = sc;
      } else if (mc > gm) {
        gs = gs * exp(gm - mc) + sc;
        gm = mc;
      } else {
        gs += sc * exp(mc - gm);
      }
    }
    if (out_max) out_max[m] = (gs > 0.0) ? static_cast<float>(gm) : -1e38f;
    if (out_sum_exp) out_sum_exp[m] = gs;
    if (out_lse) out_lse[m] = (gs > 0.0) ? (gm + log(gs)) : gm;
    if (argmax_out) argmax_out[m] = (s_i[0] == 0x7FFFFFFF) ? 0 : s_i[0];
  }
}

inline void launch_logit_softcap_and_topk64_lse(
    cudaStream_t stream,
    float* d_logits, int logit_rows, int n_vocab,
    float softcap, float output_multiplier, bool need_scaled_logits,
    float* d_s1_val, int32_t* d_s1_idx, float* d_s1_max, double* d_s1_sum_exp,
    float* d_out_val, int32_t* d_out_idx,
    float* d_out_max, double* d_out_sum_exp, double* d_out_lse, int32_t* d_argmax) {
  if (logit_rows <= 0 || n_vocab <= 0) return;
  const dim3 g1(static_cast<unsigned>(kTopK64Chunks), static_cast<unsigned>(logit_rows));
  k_logit_softcap_topk64_lse_stage1<<<g1, 256, 0, stream>>>(
      d_logits, n_vocab, softcap, output_multiplier, need_scaled_logits,
      d_s1_val, d_s1_idx, d_s1_max, d_s1_sum_exp);
  k_logit_softcap_topk64_lse_stage2<<<static_cast<unsigned>(logit_rows), 256, 0, stream>>>(
      d_s1_val, d_s1_idx, d_s1_max, d_s1_sum_exp,
      d_out_val, d_out_idx, d_out_max, d_out_sum_exp, d_out_lse, d_argmax);
}

// ============================================================================================================
// Wave 3B (Pillar 5B): Zero-Spill SM-Adaptive Split-K PagedAttn (`S = min(R, 4)`) + Decode Context Parallelism
// ============================================================================================================
template <int ROW_GROUP>
static __global__ void __launch_bounds__(128, 4) k_flash_paged_splitk_d128_s1(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    int M, int prefix_len, int n_head, int n_head_kv,
    int n_splits, float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ d_positions,
    const int32_t* __restrict__ d_block_table,
    int page_size, int dcp_rank, int dcp_world,
    const int32_t* __restrict__ d_cur_kv_slots,
    const uint32_t* __restrict__ d_tree_mask,
    float* __restrict__ d_part_o,
    float* __restrict__ d_part_m,
    float* __restrict__ d_part_l,
    float* __restrict__ d_attn_out_direct,
    float* __restrict__ d_lse_out_direct) {
  static_assert(ROW_GROUP >= 1 && ROW_GROUP <= 4, "ROW_GROUP in [1, 4]");
  constexpr int kWarps = 4;
  __shared__ float s_q[ROW_GROUP][128];
  __shared__ float s_m[ROW_GROUP][kWarps];
  __shared__ float s_l[ROW_GROUP][kWarps];
  __shared__ float s_o[ROW_GROUP][kWarps][128];
  __shared__ int s_pos_r[ROW_GROUP];
  __shared__ int s_min_p_r[ROW_GROUP];
  __shared__ int s_hist_bounds[2];

  const int h = static_cast<int>(blockIdx.x);
  const int m0 = static_cast<int>(blockIdx.y) * ROW_GROUP;
  const int sp = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;
  const int active_r = ((M - m0) < ROW_GROUP) ? (M - m0) : ROW_GROUP;
  if (active_r <= 0) return;

#pragma unroll
  for (int r = 0; r < ROW_GROUP; ++r) {
    if (r < active_r) {
      const float* qs = q + (static_cast<size_t>(m0 + r) * n_head + h) * 128;
      s_q[r][tid] = __ldg(qs + tid);
    } else {
      s_q[r][tid] = 0.0f;
    }
  }
  if (tid == 0) {
    int h_lo = prefix_len;
    int h_hi = 0;
#pragma unroll
    for (int r = 0; r < ROW_GROUP; ++r) {
      const int p = (r < active_r) ? (d_positions ? d_positions[m0 + r] : (prefix_len + m0 + r)) : 0;
      const int mp = is_sliding ? max(0, p - sliding_window + 1) : 0;
      s_pos_r[r] = p;
      s_min_p_r[r] = mp;
      if (r < active_r) {
        if (mp < h_lo) h_lo = mp;
        const int hi_r = min(prefix_len, p + 1);
        if (hi_r > h_hi) h_hi = hi_r;
      }
    }
    if (h_lo > h_hi) h_lo = h_hi;
    s_hist_bounds[0] = h_lo;
    s_hist_bounds[1] = h_hi;
  }
  __syncthreads();

  const int hist_lo = s_hist_bounds[0];
  const int hist_hi = s_hist_bounds[1];

  const int span = hist_hi - hist_lo;
  const int sp_beg = hist_lo + (span * sp) / n_splits;
  const int sp_end = hist_lo + (span * (sp + 1)) / n_splits;

  float o_acc[ROW_GROUP][4];
  float m_max[ROW_GROUP];
  float l_sum[ROW_GROUP];
#pragma unroll
  for (int r = 0; r < ROW_GROUP; ++r) {
    m_max[r] = -1e30f;
    l_sum[r] = 0.0f;
#pragma unroll
    for (int u = 0; u < 4; ++u) o_acc[r][u] = 0.0f;
  }

  const bool pow2_ring = (kv_ring_cap > 0) && ((kv_ring_cap & (kv_ring_cap - 1)) == 0);
  const int eff_ps = (page_size > 0) ? page_size : 16;

  for (int t = sp_beg + warp; t < sp_end; t += kWarps) {
    const int log_page = t / eff_ps;
    if (dcp_world > 1 && (log_page % dcp_world) != dcp_rank) continue;

    int phys_tok = t;
    if (d_block_table != nullptr) {
      const int pb = d_block_table[log_page];
      if (pb < 0) continue;
      phys_tok = pb * eff_ps + (t - log_page * eff_ps);
    } else if (is_sliding && kv_ring_cap > 0) {
      phys_tok = pow2_ring ? (t & (kv_ring_cap - 1)) : (t % kv_ring_cap);
    }

    const size_t elem_off = (static_cast<size_t>(phys_tok) * n_head_kv + hkv) * 128;
    const __half* kh = k_cache + elem_off;
    const __half* vh = v_cache + elem_off;
    const float k0 = __half2float(__ldg(kh + lane));
    const float k1 = __half2float(__ldg(kh + 32 + lane));
    const float k2 = __half2float(__ldg(kh + 64 + lane));
    const float k3 = __half2float(__ldg(kh + 96 + lane));
    const float v0 = __half2float(__ldg(vh + lane));
    const float v1 = __half2float(__ldg(vh + 32 + lane));
    const float v2 = __half2float(__ldg(vh + 64 + lane));
    const float v3 = __half2float(__ldg(vh + 96 + lane));

#pragma unroll
    for (int r = 0; r < ROW_GROUP; ++r) {
      if (r < active_r && t >= s_min_p_r[r] && t <= s_pos_r[r]) {
        float dot = __fmaf_rn(s_q[r][lane], k0,
                    __fmaf_rn(s_q[r][32 + lane], k1,
                    __fmaf_rn(s_q[r][64 + lane], k2, s_q[r][96 + lane] * k3)));
        dot = warp_reduce_sum(dot) * attn_scale;
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
        const float mn = fmaxf(m_max[r], dot);
        const float a = __expf(m_max[r] - mn);
        const float b = __expf(dot - mn);
        l_sum[r] = l_sum[r] * a + b;
        o_acc[r][0] = __fmaf_rn(b, v0, o_acc[r][0] * a);
        o_acc[r][1] = __fmaf_rn(b, v1, o_acc[r][1] * a);
        o_acc[r][2] = __fmaf_rn(b, v2, o_acc[r][2] * a);
        o_acc[r][3] = __fmaf_rn(b, v3, o_acc[r][3] * a);
        m_max[r] = mn;
      }
    }
  }

  // Current speculative/verify block tokens j = 0 .. M-1 (included exactly once across splits & DCP ranks!).
  if (sp == 0) {
    for (int j = warp; j < M; j += kWarps) {
      const int pos_j = d_positions ? d_positions[j] : (prefix_len + j);
      if (pos_j < prefix_len) continue;  // Already covered by history loop `[0, prefix_len)`.
      // Tree mode (`d_tree_mask != nullptr`) stores sibling nodes at distinct sequential KV addresses
      // `prefix_len + j` even when siblings share the same RoPE position `pos_j` (P1-5).
      const int store_tok_j = (d_tree_mask != nullptr) ? (prefix_len + j) : pos_j;
      const int log_p = store_tok_j / eff_ps;
      // Uniform DCP logical-page ownership across history, block_table, and explicit `d_cur_kv_slots` (P1-3).
      if (dcp_world > 1 && (log_p % dcp_world) != dcp_rank) continue;

      int phys_j = store_tok_j;
      if (d_cur_kv_slots != nullptr) {
        phys_j = d_cur_kv_slots[j];
        if (phys_j < 0) continue;
      } else if (d_block_table != nullptr) {
        const int pb = d_block_table[log_p];
        if (pb < 0) continue;
        phys_j = pb * eff_ps + (store_tok_j - log_p * eff_ps);
      } else if (is_sliding && kv_ring_cap > 0) {
        phys_j = pow2_ring ? (store_tok_j & (kv_ring_cap - 1)) : (store_tok_j % kv_ring_cap);
      }

      const size_t elem_off = (static_cast<size_t>(phys_j) * n_head_kv + hkv) * 128;
      const __half* kh = k_cache + elem_off;
      const __half* vh = v_cache + elem_off;
      const float k0 = __half2float(__ldg(kh + lane));
      const float k1 = __half2float(__ldg(kh + 32 + lane));
      const float k2 = __half2float(__ldg(kh + 64 + lane));
      const float k3 = __half2float(__ldg(kh + 96 + lane));
      const float v0 = __half2float(__ldg(vh + lane));
      const float v1 = __half2float(__ldg(vh + 32 + lane));
      const float v2 = __half2float(__ldg(vh + 64 + lane));
      const float v3 = __half2float(__ldg(vh + 96 + lane));

#pragma unroll
      for (int r = 0; r < ROW_GROUP; ++r) {
        if (r < active_r && pos_j >= s_min_p_r[r]) {
          const int row_id = m0 + r;
          const bool vis = d_tree_mask ? ((j < 32) && (((d_tree_mask[row_id] >> j) & 1u) != 0u)) : (j <= row_id);
          if (vis) {
            float dot = __fmaf_rn(s_q[r][lane], k0,
                        __fmaf_rn(s_q[r][32 + lane], k1,
                        __fmaf_rn(s_q[r][64 + lane], k2, s_q[r][96 + lane] * k3)));
            dot = warp_reduce_sum(dot) * attn_scale;
            if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
            const float mn = fmaxf(m_max[r], dot);
            const float a = __expf(m_max[r] - mn);
            const float b = __expf(dot - mn);
            l_sum[r] = l_sum[r] * a + b;
            o_acc[r][0] = __fmaf_rn(b, v0, o_acc[r][0] * a);
            o_acc[r][1] = __fmaf_rn(b, v1, o_acc[r][1] * a);
            o_acc[r][2] = __fmaf_rn(b, v2, o_acc[r][2] * a);
            o_acc[r][3] = __fmaf_rn(b, v3, o_acc[r][3] * a);
            m_max[r] = mn;
          }
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < ROW_GROUP; ++r) {
    if (r < active_r) {
      if (lane == 0) {
        s_m[r][warp] = m_max[r];
        s_l[r][warp] = l_sum[r];
      }
      s_o[r][warp][lane] = o_acc[r][0];
      s_o[r][warp][32 + lane] = o_acc[r][1];
      s_o[r][warp][64 + lane] = o_acc[r][2];
      s_o[r][warp][96 + lane] = o_acc[r][3];
    }
  }
  __syncthreads();

#pragma unroll
  for (int r = 0; r < ROW_GROUP; ++r) {
    if (r < active_r) {
      float gm = -1e30f;
      for (int w = 0; w < kWarps; ++w) {
        if (s_l[r][w] > 0.0f) gm = fmaxf(gm, s_m[r][w]);
      }
      float gl = 0.0f;
      float acc = 0.0f;
      for (int w = 0; w < kWarps; ++w) {
        if (s_l[r][w] > 0.0f) {
          const float sc = __expf(s_m[r][w] - gm);
          gl += s_l[r][w] * sc;
          acc += s_o[r][w][tid] * sc;
        }
      }
      const int row_id = m0 + r;
      if (n_splits == 1 && d_attn_out_direct != nullptr) {
        const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        d_attn_out_direct[(static_cast<size_t>(row_id) * n_head + h) * 128 + tid] = acc * inv;
        if (tid == 0 && d_lse_out_direct != nullptr) {
          d_lse_out_direct[static_cast<size_t>(row_id) * n_head + h] =
              (gl > 0.0f) ? (gm + logf(gl)) : -1e30f;
        }
      } else {
        const size_t slot_idx = (static_cast<size_t>(sp) * M + row_id) * n_head + h;
        d_part_o[slot_idx * 128 + tid] = acc;
        if (tid == 0) {
          d_part_m[slot_idx] = gm;
          d_part_l[slot_idx] = gl;
        }
      }
    }
  }
}

static __global__ void __launch_bounds__(128) k_flash_paged_splitk_reduce_d128(
    const float* __restrict__ d_part_o,
    const float* __restrict__ d_part_m,
    const float* __restrict__ d_part_l,
    int M, int n_head, int n_splits,
    float* __restrict__ d_attn_out,
    float* __restrict__ d_lse_out) {
  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);

  float gm = -1e30f;
  for (int sp = 0; sp < n_splits; ++sp) {
    const size_t idx = (static_cast<size_t>(sp) * M + m) * n_head + h;
    if (d_part_l[idx] > 0.0f) gm = fmaxf(gm, d_part_m[idx]);
  }
  float gl = 0.0f;
  float acc = 0.0f;
  for (int sp = 0; sp < n_splits; ++sp) {
    const size_t idx = (static_cast<size_t>(sp) * M + m) * n_head + h;
    const float lp = d_part_l[idx];
    if (lp > 0.0f) {
      const float sc = __expf(d_part_m[idx] - gm);
      gl += lp * sc;
      acc += d_part_o[idx * 128 + d] * sc;
    }
  }
  const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  d_attn_out[(static_cast<size_t>(m) * n_head + h) * 128 + d] = acc * inv;
  if (d == 0 && d_lse_out != nullptr) {
    d_lse_out[static_cast<size_t>(m) * n_head + h] = (gl > 0.0f) ? (gm + logf(gl)) : -1e30f;
  }
}

static __global__ void __launch_bounds__(128) k_dcp_merge_lse_shards(
    const float* __restrict__ d_shard_o,
    const float* __restrict__ d_shard_lse,
    int dcp_world, int M, int n_head, int head_dim,
    float* __restrict__ d_out) {
  __shared__ double sh_w[4];
  __shared__ double sh_inv_w;
  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const size_t mh = static_cast<size_t>(m) * n_head + h;
  const size_t stride_mh = static_cast<size_t>(M) * n_head;

  if (tid == 0) {
    double max_lse = -1e300;
    for (int r = 0; r < dcp_world; ++r) {
      const double lse = static_cast<double>(d_shard_lse[static_cast<size_t>(r) * stride_mh + mh]);
      if (lse > -1e20 && lse > max_lse) max_lse = lse;
    }
    double sum_w = 0.0;
    for (int r = 0; r < 4; ++r) {
      double w = 0.0;
      if (r < dcp_world) {
        const double lse = static_cast<double>(d_shard_lse[static_cast<size_t>(r) * stride_mh + mh]);
        if (lse > -1e20) {
          w = exp(lse - max_lse);
          sum_w += w;
        }
      }
      sh_w[r] = w;
    }
    sh_inv_w = (sum_w > 0.0) ? (1.0 / sum_w) : 0.0;
  }
  __syncthreads();

  const double inv_w = sh_inv_w;
  for (int d = tid; d < head_dim; d += 128) {
    double acc = 0.0;
    for (int r = 0; r < dcp_world; ++r) {
      const double wr = sh_w[r];
      if (wr > 0.0) {
        const size_t off = (static_cast<size_t>(r) * stride_mh + mh) * head_dim + d;
        acc += (wr * inv_w) * static_cast<double>(d_shard_o[off]);
      }
    }
    d_out[mh * head_dim + d] = static_cast<float>(acc);
  }
}

inline void launch_flash_paged_splitk_d128(
    cudaStream_t stream, int sm_count,
    const float* d_q, const __half* d_k_cache, const __half* d_v_cache,
    int M, int prefix_len, int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* d_positions, const int32_t* d_block_table, int page_size,
    int dcp_rank, int dcp_world,
    float* d_part_o, float* d_part_m, float* d_part_l,
    float* d_attn_out, float* d_lse_out_opt = nullptr,
    bool exact_repro = false,
    const int32_t* d_cur_kv_slots = nullptr,
    const uint32_t* d_tree_mask = nullptr) {
  if (M <= 0 || n_head <= 0 || n_head_kv <= 0 || !d_q || !d_k_cache || !d_v_cache || !d_attn_out) return;
  if (!axd::spec::paged_attn_swa_tree_ring_safe(
          d_tree_mask != nullptr, d_cur_kv_slots != nullptr, d_block_table != nullptr,
          is_sliding, sliding_window, kv_ring_cap, M, prefix_len)) {
    throw std::invalid_argument(
        "launch_flash_paged_splitk_d128: direct SWA ring verify (M>1) without d_cur_kv_slots requires "
        "kv_ring_cap >= min(prefix_len, sliding_window - 1) + M to avoid overwriting live history");
  }
  const int eff_ctx = is_sliding && sliding_window > 0 ? std::min(prefix_len, sliding_window) : prefix_len;
  axd::multi::ExecTopologyDesc topo{};
  topo.sm_count = sm_count;
  const auto plan = axd::spec::plan_paged_attn_splitk(
      topo, M, n_head_kv, eff_ctx, /*max_chunks=*/16, /*default_mode=*/true,
      /*lossless_preset=*/true, /*require_batch_invariance=*/exact_repro, /*verify=*/false, /*env_fused_on=*/true);
  const bool have_partials = (d_part_o != nullptr && d_part_m != nullptr && d_part_l != nullptr);
  const int n_splits = have_partials ? std::max(1, plan.n_splits) : 1;
  const int row_group = (plan.row_group >= 4 && M >= 4) ? 4 : ((plan.row_group >= 2 && M >= 2) ? 2 : 1);
  const int n_rg = (M + row_group - 1) / row_group;
  const dim3 g1(static_cast<unsigned>(n_head), static_cast<unsigned>(n_rg), static_cast<unsigned>(n_splits));
  if (row_group == 4) {
    k_flash_paged_splitk_d128_s1<4><<<g1, 128, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
        n_splits, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_block_table, page_size, dcp_rank, dcp_world,
        d_cur_kv_slots, d_tree_mask,
        d_part_o, d_part_m, d_part_l, d_attn_out, d_lse_out_opt);
  } else if (row_group == 2) {
    k_flash_paged_splitk_d128_s1<2><<<g1, 128, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
        n_splits, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_block_table, page_size, dcp_rank, dcp_world,
        d_cur_kv_slots, d_tree_mask,
        d_part_o, d_part_m, d_part_l, d_attn_out, d_lse_out_opt);
  } else {
    k_flash_paged_splitk_d128_s1<1><<<g1, 128, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, M, prefix_len, n_head, n_head_kv,
        n_splits, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_block_table, page_size, dcp_rank, dcp_world,
        d_cur_kv_slots, d_tree_mask,
        d_part_o, d_part_m, d_part_l, d_attn_out, d_lse_out_opt);
  }
  if (n_splits > 1) {
    const dim3 g2(static_cast<unsigned>(n_head), static_cast<unsigned>(M));
    k_flash_paged_splitk_reduce_d128<<<g2, 128, 0, stream>>>(
        d_part_o, d_part_m, d_part_l, M, n_head, n_splits, d_attn_out, d_lse_out_opt);
  }
}

inline void launch_dcp_merge_lse_shards(
    cudaStream_t stream,
    const float* d_shard_o, const float* d_shard_lse,
    int dcp_world, int M, int n_head, int head_dim, float* d_out) {
  if (dcp_world < 2 || dcp_world > 4 || M <= 0 || n_head <= 0 || head_dim <= 0) return;
  const dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(M));
  k_dcp_merge_lse_shards<<<grid, 128, 0, stream>>>(
      d_shard_o, d_shard_lse, dcp_world, M, n_head, head_dim, d_out);
}

// ============================================================================================================
// Volta PR #8: Split-K Flash-Decoding (`CX_DECODE_SPLIT` / `VXD_DECODE_SPLIT`, CUDA-Graph safe fixed grids)
// ============================================================================================================
static __global__ void __launch_bounds__(256) k_flash_decode_split_d128(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    const __half* __restrict__ k_scale_cache,
    const __half* __restrict__ v_scale_cache,
    const int32_t* __restrict__ d_prefix_len_ptr,
    const int32_t* __restrict__ page_tables,
    int page_table_stride,
    int kv_slot_id,
    int split_S,
    float* __restrict__ split_val,
    float* __restrict__ split_meta) {
  constexpr int kWarps = 8;
  constexpr int kHeadDim = 128;
  constexpr int kN = kHeadDim / 32;  // 4
  __shared__ alignas(16) float s_q[kHeadDim];
  __shared__ alignas(16) int8_t s_q_i8[kHeadDim];
  __shared__ float s_q_scale;
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ float s_out[kWarps][kHeadDim];

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int s_split = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;

  const float* q_src =
      q + (static_cast<size_t>(m) * static_cast<size_t>(n_head) + static_cast<size_t>(h)) * kHeadDim;
  if (tid < kHeadDim) s_q[tid] = __ldg(q_src + tid);
  __syncthreads();

  if (warp == 0) {
    float qmax = 0.0f;
#pragma unroll
    for (int u = 0; u < kN; ++u) qmax = fmaxf(qmax, fabsf(s_q[u * 32 + lane]));
    qmax = warp_reduce_max(qmax);
    if (lane == 0) s_q_scale = (qmax > 1e-12f) ? (qmax * (1.0f / 127.0f)) : 0.0f;
    const float q_inv = (qmax > 1e-12f) ? (127.0f / qmax) : 0.0f;
#pragma unroll
    for (int u = 0; u < kN; ++u) {
      const int d = u * 32 + lane;
      const int qi = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, s_q[d] * q_inv)));
      s_q_i8[d] = static_cast<int8_t>(qi);
    }
  }
  __syncthreads();

  const int eff_prefix_len = d_prefix_len_ptr ? (*d_prefix_len_ptr) : prefix_len;
  const int cur_pos = positions ? positions[m] : (eff_prefix_len + m);
  const int min_pos = (is_sliding && sliding_window > 0) ? max(0, cur_pos - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(eff_prefix_len, cur_pos + 1);
  const int hist_len = max(0, hist_end - hist_begin);
  const int ring_mod = (kv_ring_cap > 0) ? kv_ring_cap : 1;

  const float q_attn_scale = s_q_scale * attn_scale;
  const int32_t qp = reinterpret_cast<const int32_t*>(s_q_i8)[lane];

  float o_acc[kN] = {0.0f, 0.0f, 0.0f, 0.0f};
  float m_max = -1e30f;
  float l_sum = 0.0f;

  auto attend_slot = [&](size_t slot) {
    const size_t head_idx = slot * static_cast<size_t>(n_head_kv) + static_cast<size_t>(hkv);
    const size_t elem_off = head_idx * static_cast<size_t>(kHeadDim);
    const int8_t* kh = k_cache + elem_off;
    const int8_t* vh = v_cache + elem_off;
    const int32_t kw = __ldg(reinterpret_cast<const int32_t*>(kh) + lane);
    int32_t qk_i32 = __dp4a(qp, kw, 0);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      qk_i32 += __shfl_xor_sync(0xFFFFFFFFu, qk_i32, off);
    }
    float dot = static_cast<float>(qk_i32) * (__half2float(__ldg(&k_scale_cache[head_idx])) * q_attn_scale);
    if (softcap > 0.0f) {
      dot = softcap * tanhf(dot / softcap);
    }
    const float m_new = fmaxf(m_max, dot);
    const float alpha = (l_sum > 0.0f) ? __expf(m_max - m_new) : 0.0f;
    const float beta = __expf(dot - m_new);
    const float beta_vs = beta * __half2float(__ldg(&v_scale_cache[head_idx]));
    l_sum = l_sum * alpha + beta;

    const int32_t vw = __ldg(reinterpret_cast<const int32_t*>(vh) + lane);
    const char4 vb = *reinterpret_cast<const char4*>(&vw);
    o_acc[0] = __fmaf_rn(beta_vs, static_cast<float>(vb.x), o_acc[0] * alpha);
    o_acc[1] = __fmaf_rn(beta_vs, static_cast<float>(vb.y), o_acc[1] * alpha);
    o_acc[2] = __fmaf_rn(beta_vs, static_cast<float>(vb.z), o_acc[2] * alpha);
    o_acc[3] = __fmaf_rn(beta_vs, static_cast<float>(vb.w), o_acc[3] * alpha);
    m_max = m_new;
  };

  // Split-K flash-decoding: blockIdx.z selects a 1/split_S slice of the KV history.
  const int split_chunk = (hist_len + split_S - 1) / split_S;
  const int range_begin = hist_begin + s_split * split_chunk;
  const int range_end = min(range_begin + split_chunk, hist_end);
  if (range_begin + warp < range_end) {
    if (!is_sliding && page_tables != nullptr && page_table_stride > 0) {
      const int32_t* slot_pt =
          page_tables + static_cast<size_t>(kv_slot_id) * static_cast<size_t>(page_table_stride);
      for (int t = range_begin + warp; t < range_end; t += kWarps) {
        const int pb = slot_pt[t >> 4];
        if (pb >= 0) {
          attend_slot((static_cast<size_t>(pb) << 4) | static_cast<size_t>(t & 15));
        }
      }
    } else {
      const size_t slot_base = static_cast<size_t>(kv_slot_id) * static_cast<size_t>(ring_mod);
      int slot = is_sliding ? ((range_begin + warp) % ring_mod) : (range_begin + warp);
      for (int t = range_begin + warp; t < range_end; t += kWarps) {
        attend_slot(slot_base + static_cast<size_t>(slot));
        slot += kWarps;
        while (is_sliding && slot >= ring_mod) slot -= ring_mod;
      }
    }
  }

  // The diagonal / speculative-tree tokens are attended exactly once, by split 0 only.
  if (s_split == 0) {
    const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
    for (int j = warp; j < M; j += kWarps) {
      const bool visible = tree_mask ? (((mask_m >> j) & 1u) != 0u) : (j <= m);
      const int pos_j = positions ? positions[j] : (eff_prefix_len + j);
      if (visible && pos_j >= min_pos) {
        if (kv_slots != nullptr) {
          attend_slot(static_cast<size_t>(kv_slots[j]));
        } else if (!is_sliding && page_tables != nullptr && page_table_stride > 0) {
          const int pb = page_tables[static_cast<size_t>(kv_slot_id) * static_cast<size_t>(page_table_stride) +
                                     static_cast<size_t>(pos_j >> 4)];
          if (pb >= 0) {
            attend_slot((static_cast<size_t>(pb) << 4) | static_cast<size_t>(pos_j & 15));
          }
        } else {
          const int slot = is_sliding ? ((eff_prefix_len + j) % ring_mod) : (eff_prefix_len + j);
          attend_slot(static_cast<size_t>(kv_slot_id) * static_cast<size_t>(ring_mod) +
                      static_cast<size_t>(slot));
        }
      }
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
#pragma unroll
  for (int u = 0; u < kN; ++u) {
    s_out[warp][lane * 4 + u] = o_acc[u];
  }
  __syncthreads();

  if (warp == 0) {
    float g_max = -1e30f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
    }
    float g_sum = 0.0f;
    float w_scale[kWarps];
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      w_scale[w] = (s_sum[w] > 0.0f) ? __expf(s_max[w] - g_max) : 0.0f;
      g_sum += s_sum[w] * w_scale[w];
    }
    const size_t slot_idx =
        (static_cast<size_t>(s_split) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
            static_cast<size_t>(n_head) +
        static_cast<size_t>(h);
    const size_t vm_base = slot_idx * static_cast<size_t>(kHeadDim);
    const size_t meta_base = slot_idx * 2u;
    if (lane == 0) {
      split_meta[meta_base] = g_max;
      split_meta[meta_base + 1] = g_sum;
    }
#pragma unroll
    for (int u = 0; u < kN; ++u) {
      const int d = u * 32 + lane;
      float val = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) val = __fmaf_rn(s_out[w][d], w_scale[w], val);
      split_val[vm_base + static_cast<size_t>(d)] = val;
    }
  }
}

template <int HEAD_DIM = 128>
static __global__ void __launch_bounds__(128) k_flash_decode_reduce(
    int M, int n_head, int split_S,
    const float* __restrict__ split_val,
    const float* __restrict__ split_meta,
    float* __restrict__ attn_out) {
  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  float g_max = -1e30f;
  for (int s = 0; s < split_S; ++s) {
    const size_t meta_base =
        ((static_cast<size_t>(s) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
             static_cast<size_t>(n_head) +
         static_cast<size_t>(h)) *
        2u;
    if (split_meta[meta_base + 1] > 0.0f) g_max = fmaxf(g_max, split_meta[meta_base]);
  }
  float g_sum = 0.0f;
  float acc = 0.0f;
  for (int s = 0; s < split_S; ++s) {
    const size_t slot_idx =
        (static_cast<size_t>(s) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
            static_cast<size_t>(n_head) +
        static_cast<size_t>(h);
    const size_t meta_base = slot_idx * 2u;
    const float gs = split_meta[meta_base + 1];
    if (gs > 0.0f) {
      const float scale = __expf(split_meta[meta_base] - g_max);
      g_sum += gs * scale;
      const size_t vm_base = slot_idx * static_cast<size_t>(HEAD_DIM);
      acc = __fmaf_rn(split_val[vm_base + static_cast<size_t>(d)], scale, acc);
    }
  }
  const size_t out_base =
      (static_cast<size_t>(m) * static_cast<size_t>(n_head) + static_cast<size_t>(h)) *
      static_cast<size_t>(HEAD_DIM);
  attn_out[out_base + static_cast<size_t>(d)] = (g_sum > 0.0f) ? (acc / g_sum) : 0.0f;
}

inline bool launch_flash_decode_split(
    cudaStream_t stream,
    const float* d_q,
    const void* d_k_cache,
    const void* d_v_cache,
    int M, int prefix_len,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* d_positions,
    const int32_t* d_kv_slots,
    const uint32_t* d_tree_mask,
    const int32_t* d_prefix_len_ptr,
    const int32_t* d_page_tables,
    int page_table_stride,
    int kv_slot_id,
    const __half* d_k_scale,
    const __half* d_v_scale,
    int split_S,
    float* d_split_val,
    float* d_split_meta,
    float* d_attn_out) {
  if (head_dim != 128 || split_S <= 1 || M <= 0 || n_head <= 0 || n_head_kv <= 0 ||
      !d_split_val || !d_split_meta || !d_k_scale || !d_v_scale) {
    return false;
  }
  const dim3 split_grid(static_cast<unsigned>(n_head), static_cast<unsigned>(M), static_cast<unsigned>(split_S));
  k_flash_decode_split_d128<<<split_grid, 256, 0, stream>>>(
      d_q, static_cast<const int8_t*>(d_k_cache), static_cast<const int8_t*>(d_v_cache),
      M, prefix_len, n_head, n_head_kv,
      attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
      d_positions, d_kv_slots, d_tree_mask, d_k_scale, d_v_scale, d_prefix_len_ptr,
      d_page_tables, page_table_stride, kv_slot_id, split_S, d_split_val, d_split_meta);
  const dim3 reduce_grid(static_cast<unsigned>(n_head), static_cast<unsigned>(M));
  k_flash_decode_reduce<128><<<reduce_grid, 128, 0, stream>>>(
      M, n_head, split_S, d_split_val, d_split_meta, d_attn_out);
  return true;
}

// ---- Post-Hoc Conditional Memory Engram Adapter Kernels (`arXiv:2608.29327`) ----
// Fused Stage A: `mem[m, d] = sum_{k=0}^{C-1} c[m, k] * W_proj_f16[d, k]` for active tokens (4-token CTA tile).
// Tokens with `active[m] == 0` (OOD English/Code) take an instant CTA early-exit with zero HBM traffic.
static __global__ void __launch_bounds__(256) k_engram_proj_f16_f32(
    const float* __restrict__ c,
    const uint8_t* __restrict__ active,
    const __half* __restrict__ w_proj,
    int M, int D, int C,
    float* __restrict__ mem) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d = static_cast<int>(blockIdx.x) * 8 + warp;
  const int m_base = static_cast<int>(blockIdx.y) * 4;
  if (d >= D || m_base >= M) return;

  const int tm_cnt = (M - m_base < 4) ? (M - m_base) : 4;
  uint32_t act_mask = 0u;
  for (int tm = 0; tm < tm_cnt; ++tm) {
    if (!active || active[m_base + tm] != 0u) act_mask |= (1u << tm);
  }
  if (act_mask == 0u) return;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const __half* wd = w_proj + static_cast<size_t>(d) * C;
  if ((C & 1) == 0) {
    const int c2_len = C >> 1;
    const __half2* wd2 = reinterpret_cast<const __half2*>(wd);
    const float2* c2_0 = (act_mask & 1u) ? reinterpret_cast<const float2*>(c + static_cast<size_t>(m_base + 0) * C) : nullptr;
    const float2* c2_1 = (act_mask & 2u) ? reinterpret_cast<const float2*>(c + static_cast<size_t>(m_base + 1) * C) : nullptr;
    const float2* c2_2 = (act_mask & 4u) ? reinterpret_cast<const float2*>(c + static_cast<size_t>(m_base + 2) * C) : nullptr;
    const float2* c2_3 = (act_mask & 8u) ? reinterpret_cast<const float2*>(c + static_cast<size_t>(m_base + 3) * C) : nullptr;
    for (int k2 = lane; k2 < c2_len; k2 += 32) {
      const float2 wv = __half22float2(__ldg(&wd2[k2]));
      if (c2_0) {
        const float2 cv = c2_0[k2];
        acc[0] = __fmaf_rn(cv.x, wv.x, acc[0]);
        acc[0] = __fmaf_rn(cv.y, wv.y, acc[0]);
      }
      if (c2_1) {
        const float2 cv = c2_1[k2];
        acc[1] = __fmaf_rn(cv.x, wv.x, acc[1]);
        acc[1] = __fmaf_rn(cv.y, wv.y, acc[1]);
      }
      if (c2_2) {
        const float2 cv = c2_2[k2];
        acc[2] = __fmaf_rn(cv.x, wv.x, acc[2]);
        acc[2] = __fmaf_rn(cv.y, wv.y, acc[2]);
      }
      if (c2_3) {
        const float2 cv = c2_3[k2];
        acc[3] = __fmaf_rn(cv.x, wv.x, acc[3]);
        acc[3] = __fmaf_rn(cv.y, wv.y, acc[3]);
      }
    }
  } else {
    for (int k = lane; k < C; k += 32) {
      const float wv = __half2float(__ldg(&wd[k]));
      for (int tm = 0; tm < tm_cnt; ++tm) {
        if (act_mask & (1u << tm)) {
          acc[tm] = __fmaf_rn(c[static_cast<size_t>(m_base + tm) * C + k], wv, acc[tm]);
        }
      }
    }
  }

  for (int tm = 0; tm < tm_cnt; ++tm) {
    if (act_mask & (1u << tm)) {
      const float sum = warp_reduce_sum(acc[tm]);
      if (lane == 0) mem[static_cast<size_t>(m_base + tm) * D + d] = sum;
    }
  }
}

// Fused Stage B: Per-token scalar gate + in-place residual injection:
//   g = sigmoid( <c, w_m> + <(u * w_u), mem> / sqrt(D) )
//   u += (alpha * g) * mem
static __global__ void __launch_bounds__(256) k_engram_gate_res_add(
    float* __restrict__ u, int ldu,
    const float* __restrict__ c,
    const uint8_t* __restrict__ active,
    const float* __restrict__ mem,
    const float* __restrict__ w_m,
    const float* __restrict__ w_u,
    int M, int D, int C, float alpha) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M || (active && active[m] == 0u)) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* cm = c + static_cast<size_t>(m) * C;
  const float* mm = mem + static_cast<size_t>(m) * D;
  float* um = u + static_cast<size_t>(m) * ldu;

  float s_cm = 0.0f;
  for (int k = tid; k < C; k += 256) {
    s_cm = __fmaf_rn(cm[k], w_m[k], s_cm);
  }
  float s_dot = 0.0f;
  for (int d = tid; d < D; d += 256) {
    s_dot = __fmaf_rn(um[d] * w_u[d], mm[d], s_dot);
  }

  s_cm = warp_reduce_sum(s_cm);
  s_dot = warp_reduce_sum(s_dot);
  __shared__ float sh_cm[8];
  __shared__ float sh_dot[8];
  if (lane == 0) {
    sh_cm[warp] = s_cm;
    sh_dot[warp] = s_dot;
  }
  __syncthreads();

  if (warp == 0) {
    float t_cm = (lane < 8) ? sh_cm[lane] : 0.0f;
    float t_dot = (lane < 8) ? sh_dot[lane] : 0.0f;
    t_cm = warp_reduce_sum(t_cm);
    t_dot = warp_reduce_sum(t_dot);
    if (lane == 0) {
      const float z = t_cm + t_dot * rsqrtf(static_cast<float>(D));
      const float g = (z >= 0.0f) ? (1.0f / (1.0f + expf(-z))) : (expf(z) / (1.0f + expf(z)));
      sh_cm[0] = alpha * g;
    }
  }
  __syncthreads();

  const float scale = sh_cm[0];
  for (int d = tid; d < D; d += 256) {
    um[d] = __fmaf_rn(scale, mm[d], um[d]);
  }
}

inline void launch_engram_adapter_inject(
    cudaStream_t stream,
    float* d_u, int ldu,
    const float* d_c,
    const uint8_t* d_active,
    const __half* d_w_proj_f16,
    const float* d_w_m,
    const float* d_w_u,
    float* d_mem_tmp,
    int M, int D, int C, float alpha) {
  if (M <= 0 || D <= 0 || C <= 0 || alpha == 0.0f) return;
  const dim3 gp(static_cast<unsigned>((D + 7) / 8), static_cast<unsigned>((M + 3) / 4));
  k_engram_proj_f16_f32<<<gp, 256, 0, stream>>>(d_c, d_active, d_w_proj_f16, M, D, C, d_mem_tmp);
  k_engram_gate_res_add<<<static_cast<unsigned>(M), 256, 0, stream>>>(
      d_u, ldu, d_c, d_active, d_mem_tmp, d_w_m, d_w_u, M, D, C, alpha);
}

}  // namespace axd::kern::gpu
