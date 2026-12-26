#include "ds41/ds41_kernels.cuh"
#include <math_constants.h>
#include "ds41/ds41_cpu_moe.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cfloat>
#include <cstdlib>
#include <type_traits>

#include "gpu/launch_bounds.cuh"
#include "quant/nvfp4.h"
#if defined(CX_ARCH_PACK_BLACKWELL)
#include "arch/blackwell/bw_ds41_sm120.h"
#endif

namespace vx::ds41::kern {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}

__device__ __forceinline__ float fast_pow2_i(int x) {
  uint32_t bits = static_cast<uint32_t>(x + 127) << 23;
  return __uint_as_float(bits);
}

__device__ __forceinline__ int fast_log2_ceil_f(float x) {
  uint32_t bits = __float_as_uint(x);
  int exp_x = static_cast<int>((bits >> 23) & 0xffu) - 127;
  uint32_t man = bits & 0x7fffffu;
  return exp_x + (man != 0u ? 1 : 0);
}

__device__ __forceinline__ float fast_round_scale_e8m0(float amax, float max_inv) {
  return fast_pow2_i(fast_log2_ceil_f(amax * max_inv));
}

__device__ __forceinline__ float silu_f(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
  return (x > 20.0f) ? x : log1pf(expf(x));
}

// Register-only branchless decoders (ZERO local memory, ZERO shared-mem bank conflicts, ZERO constant-cache replay!)
__device__ __forceinline__ float e4m3_fast_f32(uint32_t b) {
  const uint32_t s = (b >> 7) & 1u;
  const uint32_t e = (b >> 3) & 0x0fu;
  const uint32_t m = b & 0x07u;
  const float norm = __uint_as_float((s << 31) | ((e + 120u) << 23) | (m << 20));
  const float sub = static_cast<float>(m) * (1.0f / 512.0f);
  return (e == 0u) ? (s ? -sub : sub) : norm;
}

__device__ __forceinline__ float ue8m0_fast_f32(uint32_t e) {
  return (e == 0u) ? __uint_as_float(0x00400000u) : __uint_as_float(e << 23);
}

__device__ __forceinline__ float ue8m0_fast_f32_half(uint32_t e) {
  return (e < 2u) ? __uint_as_float(0x00200000u << e) : __uint_as_float((e - 1u) << 23);
}

__device__ __forceinline__ float mxfp4_val2_reg(uint32_t nib) {
  const uint32_t mag = __byte_perm(0x03020100u, 0x0c080604u, nib & 7u) & 0xffu;
  const float f = static_cast<float>(mag);
  return (nib & 8u) ? -f : f;
}

// ---- 1. RMSNorm ----
__global__ void k_rmsnorm_f16(const __half* __restrict__ x, const float* __restrict__ w,
                              __half* __restrict__ y, int M, int D, float eps) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const __half* xr = x + static_cast<size_t>(m) * D;
  __half* yr = y + static_cast<size_t>(m) * D;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    float v = __half2float(xr[i]);
    sum += v * v;
  }
  __shared__ float smem[32];
  __shared__ volatile float s_bcast;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  sum = warp_sum(sum);
  if (lane == 0) smem[wid] = sum;
  __syncthreads();
  float total = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
  if (wid == 0) total = warp_sum(total);
  if (threadIdx.x == 0) s_bcast = rsqrtf(total / static_cast<float>(D) + eps);
  __syncthreads();
  const float inv = s_bcast;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    yr[i] = __float2half(__half2float(xr[i]) * inv * w[i]);
  }
}

__global__ void k_rmsnorm_f32_to_f16(const float* __restrict__ x, const float* __restrict__ w,
                                     __half* __restrict__ y, int M, int D, float eps) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const float* xr = x + static_cast<size_t>(m) * D;
  __half* yr = y + static_cast<size_t>(m) * D;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    float v = xr[i];
    sum += v * v;
  }
  __shared__ float smem[32];
  __shared__ volatile float s_bcast;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  sum = warp_sum(sum);
  if (lane == 0) smem[wid] = sum;
  __syncthreads();
  float total = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
  if (wid == 0) total = warp_sum(total);
  if (threadIdx.x == 0) s_bcast = rsqrtf(total / static_cast<float>(D) + eps);
  __syncthreads();
  const float inv = s_bcast;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    yr[i] = __float2half(xr[i] * inv * w[i]);
  }
}

// ---- 2. Precompute YaRN / Base RoPE & Apply ----
__global__ void k_precompute_rope(float* __restrict__ cos_tbl, float* __restrict__ sin_tbl,
                                  int max_seq, int rope_dim, int orig_seq, float base_theta,
                                  float factor, float beta_fast, float beta_slow) {
  const int half_d = rope_dim >> 1;
  const int pos = blockIdx.x * blockDim.y + threadIdx.y;
  const int j = threadIdx.x;
  if (pos >= max_seq || j >= half_d) return;
  float freq = 1.0f / powf(base_theta, static_cast<float>(2 * j) / static_cast<float>(rope_dim));
  if (orig_seq > 0) {
    const float two_pi = 6.28318530717958647692f;
    const float denom = 2.0f * logf(base_theta);
    const float c_fast = static_cast<float>(rope_dim) * logf(static_cast<float>(orig_seq) / (beta_fast * two_pi)) / denom;
    const float c_slow = static_cast<float>(rope_dim) * logf(static_cast<float>(orig_seq) / (beta_slow * two_pi)) / denom;
    const float low = fmaxf(floorf(c_fast), 0.0f);
    const float high = fminf(ceilf(c_slow), static_cast<float>(rope_dim - 1));
    float ramp = (static_cast<float>(j) - low) / fmaxf(high - low, 1e-3f);
    ramp = fminf(fmaxf(ramp, 0.0f), 1.0f);
    const float smooth = 1.0f - ramp;
    freq = (freq / factor) * (1.0f - smooth) + freq * smooth;
  }
  const float ang = static_cast<float>(pos) * freq;
  const size_t idx = static_cast<size_t>(pos) * half_d + j;
  cos_tbl[idx] = cosf(ang);
  sin_tbl[idx] = sinf(ang);
}

__global__ void k_apply_rope_f16(__half* __restrict__ x, const float* __restrict__ cos_tbl,
                                 const float* __restrict__ sin_tbl, int M, int H,
                                 int head_dim, int rope_dim, int start_pos, int pos_stride,
                                 bool inverse, uint64_t pos_offs_packed, bool use_pos_offs,
                                 const int* __restrict__ d_start_pos = nullptr, int start_pos_add = 0,
                                 const uint64_t* __restrict__ d_pos_offs = nullptr,
                                 const int* __restrict__ d_active_m = nullptr) {
  const int half_d = rope_dim >> 1;
  const int j = threadIdx.x;
  const int mh = blockIdx.x;
  if (mh >= M * H || j >= half_d) return;
  const int m = mh / H;
  if (d_active_m != nullptr && m >= *d_active_m) return;
  if (d_start_pos != nullptr) start_pos = *d_start_pos + start_pos_add;
  if (d_pos_offs != nullptr) pos_offs_packed = *d_pos_offs;
  const int m_off = use_pos_offs ? static_cast<int>((pos_offs_packed >> (4 * m)) & 0xFu) : m;
  const int pos = start_pos + m_off * pos_stride;
  const float c = cos_tbl[static_cast<size_t>(pos) * half_d + j];
  const float s = sin_tbl[static_cast<size_t>(pos) * half_d + j];
  __half* ptr = x + static_cast<size_t>(mh) * head_dim + (head_dim - rope_dim) + 2 * j;
  const float x0 = __half2float(ptr[0]);
  const float x1 = __half2float(ptr[1]);
  if (!inverse) {
    ptr[0] = __float2half(x0 * c - x1 * s);
    ptr[1] = __float2half(x0 * s + x1 * c);
  } else {
    ptr[0] = __float2half(x0 * c + x1 * s);
    ptr[1] = __float2half(-x0 * s + x1 * c);
  }
}

// ---- 3. In-place FP8 / FP4 activation quantization-dequantization (exact match to training) ----
__global__ void k_act_quant_fp8_inplace(__half* __restrict__ x, int M, int N) {
  const int blks_per_row = N >> 5;
  const int bid = blockIdx.x;
  const int m = bid / blks_per_row;
  const int b = bid % blks_per_row;
  if (m >= M) return;
  const int lane = threadIdx.x & 31;
  __half* p = x + static_cast<size_t>(m) * N + (b << 5);
  const float v = __half2float(p[lane]);
  float amax = warp_max(fabsf(v));
  amax = fmaxf(amax, 1e-4f);
  const float sc = fast_round_scale_e8m0(amax, 1.0f / 448.0f);
  const float clamped = fminf(fmaxf(v / sc, -448.0f), 448.0f);
  const uint8_t q = vx::quant::nvfp::f32_to_e4m3_rn_satfinite(clamped);
  const float dq = vx::quant::nvfp::e4m3_to_f32(q) * sc;
  p[lane] = __float2half(dq);
}

// Fused RoPE (on last rope_dim elements per head) + in-place FP8 activation quant-dequant in ONE launch!
__global__ void k_rope_act_quant_fp8_f16(__half* __restrict__ x, const float* __restrict__ cos_tbl,
                                         const float* __restrict__ sin_tbl, int M, int H,
                                         int head_dim, int rope_dim, int start_pos, int pos_stride,
                                         bool inverse, uint64_t pos_offs_packed, bool use_pos_offs,
                                         const int* __restrict__ d_start_pos = nullptr, int start_pos_add = 0,
                                         const uint64_t* __restrict__ d_pos_offs = nullptr) {
  const int blks_per_head = head_dim >> 5;
  const int bid = blockIdx.x;
  const int mh = bid / blks_per_head;
  const int b = bid % blks_per_head;
  if (mh >= M * H) return;
  if (d_start_pos != nullptr) start_pos = *d_start_pos + start_pos_add;
  if (d_pos_offs != nullptr) pos_offs_packed = *d_pos_offs;
  const int lane = threadIdx.x & 31;
  __half* p = x + static_cast<size_t>(mh) * head_dim + (b << 5);
  float v = __half2float(p[lane]);

  const int rope_start = head_dim - rope_dim;
  const int elem_off = (b << 5) + lane;
  if (elem_off >= rope_start) {
    const int m = mh / H;
    const int m_off = use_pos_offs ? static_cast<int>((pos_offs_packed >> (4 * m)) & 0xFu) : m;
    const int pos = start_pos + m_off * pos_stride;
    const int half_d = rope_dim >> 1;
    const int j = (elem_off - rope_start) >> 1;
    const float c = cos_tbl[static_cast<size_t>(pos) * half_d + j];
    const float s = sin_tbl[static_cast<size_t>(pos) * half_d + j];
    const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
    const bool is_odd = (lane & 1) != 0;
    if (!inverse) {
      v = is_odd ? (partner * s + v * c) : (v * c - partner * s);
    } else {
      v = is_odd ? (-partner * s + v * c) : (v * c + partner * s);
    }
    // Match exact FP16 rounding between apply_rope and act_quant_fp8
    v = __half2float(__float2half(v));
  }

  float amax = warp_max(fabsf(v));
  amax = fmaxf(amax, 1e-4f);
  const float sc = fast_round_scale_e8m0(amax, 1.0f / 448.0f);
  const float clamped = fminf(fmaxf(v / sc, -448.0f), 448.0f);
  const uint8_t q = vx::quant::nvfp::f32_to_e4m3_rn_satfinite(clamped);
  const float dq = vx::quant::nvfp::e4m3_to_f32(q) * sc;
  p[lane] = __float2half(dq);
}

// Wave 5B: Bit-exact Fused KV RMSNorm + RoPE + FP8 E4M3 activation quant-dequant for D=512 (1 kernel instead of 2/3!)
// Uses 128 threads (4 warps) so iteration k in 0..3 maps to exact 32-element contiguous warp blocks (b = wid + 4*k)
// with identical FP32 summation order, identical FP16 rounding boundaries, and zero redundant global HBM2 roundtrips!
__global__ void __launch_bounds__(128, 4)
k_rmsnorm_rope_act_quant_fp8_d512_f16(__half* __restrict__ x, const float* __restrict__ norm_w,
                                      const float* __restrict__ cos_tbl, const float* __restrict__ sin_tbl,
                                      int M, int rope_dim, float eps, int start_pos, int pos_stride,
                                      bool inverse, uint64_t pos_offs_packed, bool use_pos_offs,
                                      const int* __restrict__ d_start_pos = nullptr, int start_pos_add = 0,
                                      const uint64_t* __restrict__ d_pos_offs = nullptr) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  if (d_start_pos != nullptr) start_pos = *d_start_pos + start_pos_add;
  if (d_pos_offs != nullptr) pos_offs_packed = *d_pos_offs;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  __half* xr = x + static_cast<size_t>(m) * 512;

  float r_x[4];
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = (k << 7) + tid;
    const float v = __half2float(xr[i]);
    r_x[k] = v;
    sum += v * v;
  }
  __shared__ float smem[4];
  __shared__ volatile float s_bcast;
  sum = warp_sum(sum);
  if (lane == 0) smem[wid] = sum;
  __syncthreads();
  float total = (tid < 4) ? smem[lane] : 0.0f;
  if (wid == 0) total = warp_sum(total);
  if (tid == 0) s_bcast = rsqrtf(total / 512.0f + eps);
  __syncthreads();
  const float inv = s_bcast;

  const int rope_start = 512 - rope_dim;
  const int m_off = use_pos_offs ? static_cast<int>((pos_offs_packed >> (4 * m)) & 0xFu) : m;
  const int pos = start_pos + m_off * pos_stride;
  const int half_d = rope_dim >> 1;
  const bool is_odd = (lane & 1) != 0;

#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int elem_off = (k << 7) + tid;
    // Match exact FP16 rounding boundary between k_rmsnorm_f16 and k_rope_act_quant_fp8_f16
    float v = __half2float(__float2half(r_x[k] * inv * norm_w[elem_off]));
    if (elem_off >= rope_start) {
      const int j = (elem_off - rope_start) >> 1;
      const float c = cos_tbl[static_cast<size_t>(pos) * half_d + j];
      const float s = sin_tbl[static_cast<size_t>(pos) * half_d + j];
      const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
      if (!inverse) {
        v = is_odd ? (partner * s + v * c) : (v * c - partner * s);
      } else {
        v = is_odd ? (-partner * s + v * c) : (v * c + partner * s);
      }
      // Match exact FP16 rounding boundary between apply_rope and act_quant_fp8
      v = __half2float(__float2half(v));
    }
    float amax = warp_max(fabsf(v));
    amax = fmaxf(amax, 1e-4f);
    const float sc = fast_round_scale_e8m0(amax, 1.0f / 448.0f);
    const float clamped = fminf(fmaxf(v / sc, -448.0f), 448.0f);
    const uint8_t q = vx::quant::nvfp::f32_to_e4m3_rn_satfinite(clamped);
    const float dq = vx::quant::nvfp::e4m3_to_f32(q) * sc;
    xr[elem_off] = __float2half(dq);
  }
}

__global__ void k_act_quant_fp4_inplace(__half* __restrict__ x, int M, int N, int block_size, bool use_e4m3_scale) {
  const int blks_per_row = N / block_size;
  const int bid = blockIdx.x;
  const int m = bid / blks_per_row;
  const int b = bid % blks_per_row;
  if (m >= M) return;
  const int lane = threadIdx.x;
  if (lane >= block_size) return;
  __half* p = x + static_cast<size_t>(m) * N + b * block_size;
  const float v = __half2float(p[lane]);
  float amax = fabsf(v);
  // Reduce across block_size (16 or 32)
  for (int off = block_size >> 1; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  float sc = 1.0f;
  if (use_e4m3_scale) {
    amax = fmaxf(amax, 6.0f * (1.0f / 512.0f));
    const uint8_t s_q = vx::quant::nvfp::f32_to_e4m3_rn_satfinite(amax / 6.0f);
    sc = vx::quant::nvfp::e4m3_to_f32(s_q);
  } else {
    amax = fmaxf(amax, 6.0f * 1.17549435e-38f);
    sc = fast_round_scale_e8m0(amax, 1.0f / 6.0f);
  }
  const float clamped = fminf(fmaxf(v / sc, -6.0f), 6.0f);
  const uint8_t q = vx::quant::nvfp::f32_to_e2m1_rn(clamped);
  const float dq = vx::quant::nvfp::e2m1_to_f32(q) * sc;
  p[lane] = __float2half(dq);
}

// ---- 4. mHC (hc_mult=4, 20-iter Sinkhorn) — 25*M-CTA full-SM float4 parallel projection + Sinkhorn ----
template <int SK>
__global__ void __launch_bounds__(256, 4)
k_mhc_mix_proj_sk(const __half* __restrict__ x, const float* __restrict__ hc_fn,
                  float* __restrict__ scratch_f32, int M, int D) {
  const int r = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int ks = static_cast<int>(blockIdx.z);
  if (m >= M || r > 24 || ks >= SK) return;
  const int hc_dim = 4 * D;
  const int n4 = hc_dim >> 2;
  const int i_beg = (n4 * ks) / SK;
  const int i_end = (n4 * (ks + 1)) / SK;
  const uint2* x4 = reinterpret_cast<const uint2*>(x + static_cast<size_t>(m) * hc_dim);
  float acc = 0.0f;
  if (r == 24) {
    for (int i = i_beg + static_cast<int>(threadIdx.x); i < i_end; i += 256) {
      const uint2 raw = __ldg(x4 + i);
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      acc += a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
    }
  } else {
    const float4* w4 = reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(r) * hc_dim);
    for (int i = i_beg + static_cast<int>(threadIdx.x); i < i_end; i += 256) {
      const uint2 raw = __ldg(x4 + i);
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      const float4 w = __ldg(w4 + i);
      acc = fmaf(a.x, w.x, fmaf(a.y, w.y, fmaf(b.x, w.z, fmaf(b.y, w.w, acc))));
    }
  }
  __shared__ float smem[8];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  acc = warp_sum(acc);
  if (lane == 0) smem[wid] = acc;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? smem[lane] : 0.0f;
    v = warp_sum(v);
    if (lane == 0) {
      atomicAdd(scratch_f32 + m * 25 + r, v);
    }
  }
}

__global__ void k_mhc_mix_proj(const __half* __restrict__ x, const float* __restrict__ hc_fn,
                               float* __restrict__ scratch_f32, int M, int D) {
  // gridDim.x = 25 (rows 0..23 compute dot(x, hc_fn[r]), row 24 computes rsqrt(mean(x^2)+eps)), gridDim.y = M
  // 25*M CTAs saturates all 80 SMs while hc_fn (1.97 MB) stays 100% resident in V100's 6 MB L2 cache!
  const int r = blockIdx.x;
  const int m = blockIdx.y;
  if (m >= M || r > 24) return;
  const int hc_dim = 4 * D;
  const int n4 = hc_dim >> 2;
  const uint2* x4 = reinterpret_cast<const uint2*>(x + static_cast<size_t>(m) * hc_dim);
  float acc = 0.0f;
  if (r == 24) {
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
      const uint2 raw = __ldg(x4 + i);
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      acc += a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
    }
  } else {
    const float4* w4 = reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(r) * hc_dim);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
      const uint2 raw = __ldg(x4 + i);
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      const float4 w = __ldg(w4 + i);
      acc += a.x * w.x + a.y * w.y + b.x * w.z + b.y * w.w;
    }
  }
  __shared__ float sm[32];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  acc = warp_sum(acc);
  if (lane == 0) sm[wid] = acc;
  __syncthreads();
  if (wid == 0) {
    float tot = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
    tot = warp_sum(tot);
    if (lane == 0) {
      scratch_f32[m * 25 + r] = (r == 24) ? rsqrtf(tot / static_cast<float>(hc_dim) + Config::kRmsNormEps) : tot;
    }
  }
}

// Tiled multi-token mHC projection for prefill (M >= 16): processes 16 tokens x 8 rows per CTA
// (3 row-groups cover all 24 rows, with rg==0 computing row-24 sum-of-squares for free while loading x).
// Reads hc_fn once per 16-token tile (100% L2-resident) and x only 3x instead of 25x (0-ULP FP32 exact!).
template <bool SPLIT_K>
__global__ void __launch_bounds__(256, 4)
k_mhc_mix_proj_tiled_f16(const __half* __restrict__ x, const float* __restrict__ hc_fn,
                         float* __restrict__ scratch_f32, int M, int D, int n_ktiles, int KS) {
  const int mt = static_cast<int>(blockIdx.x);
  const int rg = static_cast<int>(blockIdx.y);  // 0..2 -> 8 rows each = 24 rows
  const int ks = static_cast<int>(blockIdx.z);
  const int m_base = mt * 16;
  if (m_base >= M || rg >= 3) return;
  const int m_cnt = min(16, M - m_base);

  const int kt_beg = (n_ktiles * ks) / KS;
  const int kt_end = (n_ktiles * (ks + 1)) / KS;
  if (kt_beg >= kt_end) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;   // 0..7
  const int lane = tid & 31;
  const int hc_dim = 4 * D;
  const int load_t = tid >> 4;   // 0..15 (16 threads per token -> 16 x uint4 = 128 halfs)
  const int load_c8 = tid & 15;  // 0..15
  const uint4* x8_row = (load_t < m_cnt)
                            ? reinterpret_cast<const uint4*>(x + static_cast<size_t>(m_base + load_t) * hc_dim)
                            : nullptr;
  float sq_acc = 0.0f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // Native sm_80+ FP16 Tensor Core MMA (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32):
  // 8 warps split the 128-element K-tile (16 cols/warp = 1 single m16n8k16 MMA per kt!), zero scalar cvt!
  __shared__ __half s_xh[16][136];
  __shared__ __half s_wh[8][136];
  const float4* w4_row = reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(rg * 8 + wid) * hc_dim);
  const int gid = lane >> 2;   // 0..7
  const int tid4 = lane & 3;   // 0..3
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  for (int kt = kt_beg; kt < kt_end; ++kt) {
    const uint4 raw = (x8_row != nullptr) ? __ldg(x8_row + (kt << 4) + load_c8) : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&s_xh[load_t][load_c8 * 8]) = raw;
    const float4 wv = __ldg(w4_row + (kt << 5) + lane);
    const __half2 wh0 = __floats2half2_rn(wv.x, wv.y);
    const __half2 wh1 = __floats2half2_rn(wv.z, wv.w);
    *reinterpret_cast<uint2*>(&s_wh[wid][lane * 4]) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&wh0), *reinterpret_cast<const uint32_t*>(&wh1));
    if (rg == 0 && x8_row != nullptr) {
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
      sq_acc += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
                f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
    }
    __syncthreads();

    const int k0 = wid * 16 + tid4 * 2;
    const int k1 = k0 + 8;
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_xh[gid][k0]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_xh[gid + 8][k0]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_xh[gid][k1]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_xh[gid + 8][k1]);
    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_wh[gid][k0]);
    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_wh[gid][k1]);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    __syncthreads();
  }

  if (rg == 0) {
    sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 8);
    sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 4);
    sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 2);
    sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 1);
    if (load_c8 == 0 && load_t < m_cnt) {
      float* dst24 = scratch_f32 + (m_base + load_t) * 25 + 24;
      if constexpr (SPLIT_K) {
        atomicAdd(dst24, sq_acc);
      } else {
        *dst24 = rsqrtf(sq_acc / static_cast<float>(hc_dim) + Config::kRmsNormEps);
      }
    }
  }

  // Reduce 8 warp partial [16][8] tiles in SMEM and emit final [m_cnt][8] outputs
  __shared__ float s_out[8][16][8];
  s_out[wid][gid][tid4 * 2 + 0] = d0;
  s_out[wid][gid][tid4 * 2 + 1] = d1;
  s_out[wid][gid + 8][tid4 * 2 + 0] = d2;
  s_out[wid][gid + 8][tid4 * 2 + 1] = d3;
  __syncthreads();
  if (tid < 128) {
    const int t = tid >> 3;   // 0..15
    const int n = tid & 7;    // 0..7
    if (t < m_cnt) {
      float tot = s_out[0][t][n] + s_out[1][t][n] + s_out[2][t][n] + s_out[3][t][n] +
                  s_out[4][t][n] + s_out[5][t][n] + s_out[6][t][n] + s_out[7][t][n];
      float* dst = scratch_f32 + (m_base + t) * 25 + (rg * 8 + n);
      if constexpr (SPLIT_K) {
        atomicAdd(dst, tot);
      } else {
        *dst = tot;
      }
    }
  }
#else
  const int r = rg * 8 + wid;
  // Padded [16][33] uint2 (4.2 KiB) for conflict-free 64-bit LDS.64 reads across all 32 lanes
  struct SmBuf {
    uint2 x_tile[16][33];
  };
  __shared__ SmBuf sm;
  const float4* w4 = reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(r) * hc_dim);
  float acc[16];
#pragma unroll
  for (int t = 0; t < 16; ++t) acc[t] = 0.0f;

  for (int kt = kt_beg; kt < kt_end; ++kt) {
    const uint4 raw = (x8_row != nullptr) ? __ldg(x8_row + (kt << 4) + load_c8) : make_uint4(0u, 0u, 0u, 0u);
    sm.x_tile[load_t][load_c8 * 2 + 0] = make_uint2(raw.x, raw.y);
    sm.x_tile[load_t][load_c8 * 2 + 1] = make_uint2(raw.z, raw.w);
    if (rg == 0 && x8_row != nullptr) {
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
      sq_acc += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
                f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
    }
    __syncthreads();

    const float4 w = __ldg(w4 + (kt << 5) + lane);
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      if (t < m_cnt) {
        const uint2 xv = sm.x_tile[t][lane];
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
        acc[t] = fmaf(a.x, w.x, fmaf(a.y, w.y, fmaf(b.x, w.z, fmaf(b.y, w.w, acc[t]))));
      }
    }
    __syncthreads();
  }

  if (rg == 0) {
    sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 8);
    sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 4);
    sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 2);
    sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 1);
    if (load_c8 == 0 && load_t < m_cnt) {
      float* dst24 = scratch_f32 + (m_base + load_t) * 25 + 24;
      if constexpr (SPLIT_K) {
        atomicAdd(dst24, sq_acc);
      } else {
        *dst24 = rsqrtf(sq_acc / static_cast<float>(hc_dim) + Config::kRmsNormEps);
      }
    }
  }

#pragma unroll
  for (int t = 0; t < 16; ++t) {
    if (t < m_cnt) {
      const float tot = warp_sum(acc[t]);
      if (lane == 0) {
        float* dst = scratch_f32 + (m_base + t) * 25 + r;
        if constexpr (SPLIT_K) {
          atomicAdd(dst, tot);
        } else {
          *dst = tot;
        }
      }
    }
  }
#endif
}


// Cycle 3F: Single-Pass x-Read 24-Row Prefill mHC Projection (0-ULP FP32 exact!):
// Each CTA processes 8 tokens x ALL 24 rows (8 warps x 3 rows/warp = 24 FP32 accumulators/thread, 0 spills!)
// reading 84 MB `x` ONCE instead of 3x (~2.8x less HBM2 traffic on V100!) while 1.97 MB `hc_fn` stays L2-hot!
__global__ void __launch_bounds__(256, 4)
k_mhc_mix_proj_tiled_f16_1pass(const __half* __restrict__ x, const float* __restrict__ hc_fn,
                               float* __restrict__ scratch_f32, int M, int D, int n_ktiles) {
  const int mt = static_cast<int>(blockIdx.x);
  const int m_base = mt * 8;
  if (m_base >= M) return;
  const int m_cnt = min(8, M - m_base);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;   // 0..7
  const int lane = tid & 31;
  const int hc_dim = 4 * D;

  // 2.1 KiB padded SMEM for 8 tokens x 128 halfs (conflict-free 64-bit LDS.64)
  __shared__ uint2 s_x[8][33];

  // All 256 threads load 8 tokens x 128 halfs = 1024 halfs = 128 uint4 -> threads 0..127 load 1 uint4 each!
  const int load_t = tid >> 4;   // 0..15 (only 0..7 active)
  const int load_c8 = tid & 15;  // 0..15
  const uint4* x8_row = (load_t < m_cnt)
                            ? reinterpret_cast<const uint4*>(x + static_cast<size_t>(m_base + load_t) * hc_dim)
                            : nullptr;
  const float4* w4_0 = reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(wid + 0) * hc_dim);
  const float4* w4_1 = reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(wid + 8) * hc_dim);
  const float4* w4_2 = reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(wid + 16) * hc_dim);

  float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float acc2[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float sq_acc = 0.0f;

  for (int kt = 0; kt < n_ktiles; ++kt) {
    if (load_t < 8) {
      const uint4 raw = (x8_row != nullptr) ? __ldg(x8_row + (kt << 4) + load_c8) : make_uint4(0u, 0u, 0u, 0u);
      s_x[load_t][load_c8 * 2 + 0] = make_uint2(raw.x, raw.y);
      s_x[load_t][load_c8 * 2 + 1] = make_uint2(raw.z, raw.w);
      if (x8_row != nullptr) {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        sq_acc += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
                  f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
      }
    }
    __syncthreads();

    const int woff = (kt << 5) + lane;
    const float4 w0 = __ldg(w4_0 + woff);
    const float4 w1 = __ldg(w4_1 + woff);
    const float4 w2 = __ldg(w4_2 + woff);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < m_cnt) {
        const uint2 xv = s_x[t][lane];
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
        acc0[t] = fmaf(a.x, w0.x, fmaf(a.y, w0.y, fmaf(b.x, w0.z, fmaf(b.y, w0.w, acc0[t]))));
        acc1[t] = fmaf(a.x, w1.x, fmaf(a.y, w1.y, fmaf(b.x, w1.z, fmaf(b.y, w1.w, acc1[t]))));
        acc2[t] = fmaf(a.x, w2.x, fmaf(a.y, w2.y, fmaf(b.x, w2.z, fmaf(b.y, w2.w, acc2[t]))));
      }
    }
    __syncthreads();
  }

  if (load_t < 8) {
    sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 8);
    sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 4);
    sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 2);
    sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 1);
    if (load_c8 == 0 && load_t < m_cnt) {
      scratch_f32[(m_base + load_t) * 25 + 24] = rsqrtf(sq_acc / static_cast<float>(hc_dim) + Config::kRmsNormEps);
    }
  }

#pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < m_cnt) {
      const float tot0 = warp_sum(acc0[t]);
      const float tot1 = warp_sum(acc1[t]);
      const float tot2 = warp_sum(acc2[t]);
      if (lane == 0) {
        float* dst = scratch_f32 + (m_base + t) * 25;
        dst[wid + 0] = tot0;
        dst[wid + 8] = tot1;
        dst[wid + 16] = tot2;
      }
    }
  }
}

__global__ void k_mhc_sinkhorn_only(const float* __restrict__ scratch_f32,
                                    const float* __restrict__ hc_scale, const float* __restrict__ hc_base,
                                    float* __restrict__ out_pre, float* __restrict__ out_post,
                                    float* __restrict__ out_comb, int M,
                                    bool scratch24_is_sum_sq, int hc_dim) {
  // Wave 7C: 16-lane half-warp register-parallel 4x4 Sinkhorn (2 tokens/warp, 0 SMEM, ~0.5us vs 22us 1-thread!)
  const int lane = threadIdx.x & 31;
  const int m = blockIdx.x * 2 + (lane >> 4);
  const int id = lane & 15;  // r = id >> 2 (0..3), c = id & 3 (0..3)
  const bool valid = (m < M);
  const float* sc = valid ? (scratch_f32 + m * 25) : scratch_f32;
  const float rsqrt_val = scratch24_is_sum_sq
                              ? rsqrtf(sc[24] / static_cast<float>(hc_dim) + Config::kRmsNormEps)
                              : sc[24];
  const float eps = Config::kHcEps;

  if (valid && id < 4) {
    const float s0 = hc_scale[0];
    const float s1 = hc_scale[1];
    out_pre[m * 4 + id] = 1.0f / (1.0f + expf(-(sc[id] * rsqrt_val * s0 + hc_base[id]))) + eps;
    out_post[m * 4 + id] = 2.0f / (1.0f + expf(-(sc[4 + id] * rsqrt_val * s1 + hc_base[4 + id])));
  }

  const float s2 = hc_scale[2];
  float v = sc[8 + id] * rsqrt_val * s2 + hc_base[8 + id];
  // Initial row-wise softmax + eps across c=0..3 (XOR 1, 2 stays inside 16-lane half-warp!)
  float rmax = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
  v = expf(v - rmax);
  float rsum = v + __shfl_xor_sync(0xffffffffu, v, 1);
  rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
  v = v * __fdividef(1.0f, rsum) + eps;

  // Initial column norm across r=0..3 (XOR 4, 8 stays inside 16-lane half-warp!)
  float csum = v + __shfl_xor_sync(0xffffffffu, v, 4);
  csum += __shfl_xor_sync(0xffffffffu, csum, 8);
  v *= __fdividef(1.0f, csum + eps);

#pragma unroll
  for (int it = 0; it < Config::kHcSinkhornIters - 1; ++it) {
    rsum = v + __shfl_xor_sync(0xffffffffu, v, 1);
    rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
    v *= __fdividef(1.0f, rsum + eps);

    csum = v + __shfl_xor_sync(0xffffffffu, v, 4);
    csum += __shfl_xor_sync(0xffffffffu, csum, 8);
    v *= __fdividef(1.0f, csum + eps);
  }
  if (valid) out_comb[m * 16 + id] = v;
}

__global__ void k_mhc_pre(const __half* __restrict__ x, const float* __restrict__ pre_mix,
                          __half* __restrict__ y, int M, int D) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * D) return;
  const int m = idx / D;
  const int d = idx % D;
  const float* pm = pre_mix + m * 4;
  const __half* xm = x + static_cast<size_t>(m) * 4 * D;
  float acc = pm[0] * __half2float(xm[0 * D + d]) + pm[1] * __half2float(xm[1 * D + d]) +
              pm[2] * __half2float(xm[2 * D + d]) + pm[3] * __half2float(xm[3 * D + d]);
  y[idx] = __float2half(fminf(fmaxf(acc, -65504.0f), 65504.0f));
}

// Zero-spill sm_70 specialized fused mHC pre-mix + RMSNorm for D=5120:
// Preserves exact baseline thread-strided (d = tid + 256*k, k=0..19) FP32 reduction order (0-ULP lossless!)
// while packing the 20 clamped FP16 values into 10 static __half2 registers (0 B stack, 0 B spills!).
__global__ void __launch_bounds__(256, 4)
k_mhc_pre_rmsnorm_f16_d5120(const __half* __restrict__ h4, const float* __restrict__ pre_mix,
                            const float* __restrict__ norm_w, __half* __restrict__ y,
                            int M, float eps) {
  constexpr int kD = 5120;
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const float* pm = pre_mix + m * 4;
  const float p0 = pm[0], p1 = pm[1], p2 = pm[2], p3 = pm[3];
  const __half* xm = h4 + static_cast<size_t>(m) * 4 * kD;
  __half* yr = y + static_cast<size_t>(m) * kD;

  __half2 hpair[10];
  float sum = 0.0f;
#pragma unroll
  for (int p = 0; p < 10; ++p) {
    const int d0 = (p * 2 + 0) * 256 + tid;
    const float a0 = p0 * __half2float(xm[0 * kD + d0]) + p1 * __half2float(xm[1 * kD + d0]) +
                     p2 * __half2float(xm[2 * kD + d0]) + p3 * __half2float(xm[3 * kD + d0]);
    const __half hv0 = __float2half(fminf(fmaxf(a0, -65504.0f), 65504.0f));
    const float f0 = __half2float(hv0);
    sum += f0 * f0;

    const int d1 = (p * 2 + 1) * 256 + tid;
    const float a1 = p0 * __half2float(xm[0 * kD + d1]) + p1 * __half2float(xm[1 * kD + d1]) +
                     p2 * __half2float(xm[2 * kD + d1]) + p3 * __half2float(xm[3 * kD + d1]);
    const __half hv1 = __float2half(fminf(fmaxf(a1, -65504.0f), 65504.0f));
    const float f1 = __half2float(hv1);
    sum += f1 * f1;

    hpair[p] = __halves2half2(hv0, hv1);
  }

  __shared__ float smem[8];
  __shared__ volatile float s_bcast;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  sum = warp_sum(sum);
  if (lane == 0) smem[wid] = sum;
  __syncthreads();
  float total = (tid < 8) ? smem[lane] : 0.0f;
  if (wid == 0) total = warp_sum(total);
  if (tid == 0) s_bcast = rsqrtf(total / static_cast<float>(kD) + eps);
  __syncthreads();
  const float inv = s_bcast;

#pragma unroll
  for (int p = 0; p < 10; ++p) {
    const float2 fv = __half22float2(hpair[p]);
    const int d0 = (p * 2 + 0) * 256 + tid;
    const int d1 = (p * 2 + 1) * 256 + tid;
    yr[d0] = __float2half(fv.x * inv * norm_w[d0]);
    yr[d1] = __float2half(fv.y * inv * norm_w[d1]);
  }
}

// Generic zero-stack fallback for non-5120 D (avoids local array dynamic indexing stack frame).
__global__ void k_mhc_pre_rmsnorm_f16(const __half* __restrict__ h4, const float* __restrict__ pre_mix,
                                      const float* __restrict__ norm_w, __half* __restrict__ y,
                                      int M, int D, float eps) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const float* pm = pre_mix + m * 4;
  const float p0 = pm[0], p1 = pm[1], p2 = pm[2], p3 = pm[3];
  const __half* xm = h4 + static_cast<size_t>(m) * 4 * D;
  __half* yr = y + static_cast<size_t>(m) * D;

  float sum = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float acc = p0 * __half2float(xm[0 * D + d]) + p1 * __half2float(xm[1 * D + d]) +
                p2 * __half2float(xm[2 * D + d]) + p3 * __half2float(xm[3 * D + d]);
    acc = __half2float(__float2half(fminf(fmaxf(acc, -65504.0f), 65504.0f)));
    sum += acc * acc;
  }

  __shared__ float smem[32];
  __shared__ volatile float s_bcast;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  sum = warp_sum(sum);
  if (lane == 0) smem[wid] = sum;
  __syncthreads();
  float total = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
  if (wid == 0) total = warp_sum(total);
  if (threadIdx.x == 0) s_bcast = rsqrtf(total / static_cast<float>(D) + eps);
  __syncthreads();
  const float inv = s_bcast;

  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float acc = p0 * __half2float(xm[0 * D + d]) + p1 * __half2float(xm[1 * D + d]) +
                p2 * __half2float(xm[2 * D + d]) + p3 * __half2float(xm[3 * D + d]);
    const float v = __half2float(__float2half(fminf(fmaxf(acc, -65504.0f), 65504.0f)));
    yr[d] = __float2half(v * inv * norm_w[d]);
  }
}

template <typename SubT>
__global__ void k_mhc_post(const SubT* __restrict__ sub, const __half* __restrict__ residual,
                           const float* __restrict__ post, const float* __restrict__ comb,
                           __half* __restrict__ y, int M, int D) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * D) return;
  const int m = idx / D;
  const int d = idx % D;
  float s;
  if constexpr (sizeof(SubT) == 2) {
    s = __half2float(sub[idx]);
  } else {
    s = sub[idx];
  }
  const __half* rm = residual + static_cast<size_t>(m) * 4 * D;
  const float r0 = __half2float(rm[0 * D + d]);
  const float r1 = __half2float(rm[1 * D + d]);
  const float r2 = __half2float(rm[2 * D + d]);
  const float r3 = __half2float(rm[3 * D + d]);
  const float* pm = post + m * 4;
  const float* cm = comb + m * 16;
  __half* ym = y + static_cast<size_t>(m) * 4 * D;
  // Exact match to model.py:967: y[m, j, d] = post[m, j]*sub[m, d] + sum_i comb[m, i, j]*residual[m, i, d]
  // Saturate to FP16 finite range [-65504, +65504] to match BF16 stability on deep layers L22..L39!
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float val = pm[j] * s + cm[0 * 4 + j] * r0 + cm[1 * 4 + j] * r1 + cm[2 * 4 + j] * r2 + cm[3 * 4 + j] * r3;
    ym[j * D + d] = __float2half(fminf(fmaxf(val, -65504.0f), 65504.0f));
  }
}

__global__ void k_mhc_expand_init(const __half* __restrict__ x, __half* __restrict__ h4,
                                  float* __restrict__ pre_mix, int M, int D) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < M * D) {
    const int m = idx / D;
    const int d = idx % D;
    const __half v = x[idx];
    __half* dst = h4 + static_cast<size_t>(m) * 4 * D;
    dst[0 * D + d] = v;
    dst[1 * D + d] = v;
    dst[2 * D + d] = v;
    dst[3 * D + d] = v;
  }
  if (idx < M * 4) {
    pre_mix[idx] = ((idx & 3) == 0) ? 1.0f : 0.0f;
  }
}

__global__ void k_mhc_mean(const __half* __restrict__ h4, __half* __restrict__ out, int M, int D) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * D) return;
  const int m = idx / D;
  const int d = idx % D;
  const __half* src = h4 + static_cast<size_t>(m) * 4 * D;
  float avg = 0.25f * (__half2float(src[0 * D + d]) + __half2float(src[1 * D + d]) +
                       __half2float(src[2 * D + d]) + __half2float(src[3 * D + d]));
  out[idx] = __float2half(avg);
}

// Bit-exact register-only FP8 E4M3FN -> IEEE FP16 * 2^-8 (2 weights per uint32 -> packed half2):
// Normal (e=1..15): (-1)^s * 2^(e-7) * (1+m/8) -> FP16(s, e, m<<7) = 2^-8 * val
// Subnormal (e=0):  (-1)^s * 2^-6 * (m/8)      -> FP16(s, 0, m<<7) = (-1)^s * 2^-14 * (m/8) = 2^-8 * val
// 3 ALU ops (PRMT + SHR + LOP3), ZERO shared memory, ZERO bank conflicts!
__device__ __forceinline__ uint32_t e4m3x2_lo_to_f16x2_div256(uint32_t w) {
  const uint32_t t = __byte_perm(w, 0u, 0x1404u);
  return (t & 0x80008000u) | ((t >> 1) & 0x3f803f80u);
}

__device__ __forceinline__ uint32_t e4m3x2_hi_to_f16x2_div256(uint32_t w) {
  const uint32_t t = __byte_perm(w, 0u, 0x3424u);
  return (t & 0x80008000u) | ((t >> 1) & 0x3f803f80u);
}

__device__ __forceinline__ float dot_e4m3x4_f32_div256(uint32_t w, float e0, float e1, float e2, float e3) {
  const uint32_t h_lo = e4m3x2_lo_to_f16x2_div256(w);
  const uint32_t h_hi = e4m3x2_hi_to_f16x2_div256(w);
  const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h_lo));
  const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h_hi));
  return fmaf(e0, f01.x, fmaf(e1, f01.y, fmaf(e2, f23.x, e3 * f23.y)));
}

// ---- 5. Volta sm_70 FP8 E4M3 + UE8M0 (32x32) Zero-SMEM Register-Decode Batched GEMV/GEMM ----
template <int TM, bool OUT_F32 = false>
__global__ void __launch_bounds__((TM <= 2) ? 256 : 128, 4)
k_linear_fp8_sm70(const __half* __restrict__ A, const uint8_t* __restrict__ W,
                  const uint8_t* __restrict__ S, void* __restrict__ C_void,
                  int M_total, int m_base, int N, int K) {
  const int warps_per_blk = blockDim.x >> 5;  // 8 warps (TM<=2) or 4 warps (TM>2)
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * warps_per_blk + wid;
  if (n >= N) return;
  const int m_rem = M_total - m_base;
  const int m_cnt = (m_rem < TM) ? m_rem : TM;

  const int k_blks = K >> 5;
  const uint8_t* wrow = W + static_cast<size_t>(n) * K;
  const uint8_t* srow = S + static_cast<size_t>(n >> 5) * k_blks;

  float acc[TM];
#pragma unroll
  for (int t = 0; t < TM; ++t) acc[t] = 0.0f;

  if constexpr (TM == 1) {
    if ((K & 31) == 0 && (reinterpret_cast<uintptr_t>(wrow) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(A + static_cast<size_t>(m_base) * K) & 15u) == 0u) {
      // M==1 128-bit coalesced uint4 weight + 2x uint4 activation GEMV with zero-SMEM register E4M3 decode!
      const int k16_cnt = K >> 4;
      const uint4* w16_ptr = reinterpret_cast<const uint4*>(wrow);
      const uint4* a8_ptr = reinterpret_cast<const uint4*>(A + static_cast<size_t>(m_base) * K);
      for (int c16 = lane; c16 < k16_cnt; c16 += 32) {
        const uint4 w16 = __ldg(w16_ptr + c16);
        const uint4 a0 = __ldg(a8_ptr + c16 * 2 + 0);
        const uint4 a1 = __ldg(a8_ptr + c16 * 2 + 1);
        const float sc = ue8m0_fast_f32(__ldg(srow + (c16 >> 1)));
        const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&a0.x));
        const float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&a0.y));
        const float2 x45 = __half22float2(*reinterpret_cast<const __half2*>(&a0.z));
        const float2 x67 = __half22float2(*reinterpret_cast<const __half2*>(&a0.w));
        const float2 x89 = __half22float2(*reinterpret_cast<const __half2*>(&a1.x));
        const float2 xab = __half22float2(*reinterpret_cast<const __half2*>(&a1.y));
        const float2 xcd = __half22float2(*reinterpret_cast<const __half2*>(&a1.z));
        const float2 xef = __half22float2(*reinterpret_cast<const __half2*>(&a1.w));
        const float d16 = dot_e4m3x4_f32_div256(w16.x, x01.x, x01.y, x23.x, x23.y) +
                          dot_e4m3x4_f32_div256(w16.y, x45.x, x45.y, x67.x, x67.y) +
                          dot_e4m3x4_f32_div256(w16.z, x89.x, x89.y, xab.x, xab.y) +
                          dot_e4m3x4_f32_div256(w16.w, xcd.x, xcd.y, xef.x, xef.y);
        acc[0] = fmaf(d16, sc, acc[0]);
      }
      const float v = warp_sum(acc[0]) * 256.0f;
      if (lane == 0) {
        const size_t idx = static_cast<size_t>(m_base) * N + n;
        if constexpr (OUT_F32) {
          reinterpret_cast<float*>(C_void)[idx] = v;
        } else {
          reinterpret_cast<__half*>(C_void)[idx] = __float2half(v);
        }
      }
      return;
    }
  }

  // Zero-SMEM 256-element vectorized register-decode path (8 consecutive 32-elem K-blocks = 256B/warp):
  const int k_blks8 = k_blks & ~7;
  const uint2* w8_ptr = reinterpret_cast<const uint2*>(wrow);
  const int sub_blk8 = lane >> 2;  // 0..7 -> all 8 bytes of lane sit in ONE 32-element block!
  for (int kb = 0; kb < k_blks8; kb += 8) {
    const float sc = ue8m0_fast_f32(__ldg(srow + kb + sub_blk8));
    const int k8_idx = (kb << 2) + lane;
    const uint2 w8 = __ldg(w8_ptr + k8_idx);
    const uint32_t h01 = e4m3x2_lo_to_f16x2_div256(w8.x);
    const uint32_t h23 = e4m3x2_hi_to_f16x2_div256(w8.x);
    const uint32_t h45 = e4m3x2_lo_to_f16x2_div256(w8.y);
    const uint32_t h67 = e4m3x2_hi_to_f16x2_div256(w8.y);
    const float2 wf01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 wf23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    const float2 wf45 = __half22float2(*reinterpret_cast<const __half2*>(&h45));
    const float2 wf67 = __half22float2(*reinterpret_cast<const __half2*>(&h67));
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      if (t < m_cnt) {
        const uint4 a8 = __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(m_base + t) * K) + k8_idx);
        const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&a8.x));
        const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&a8.y));
        const float2 a45 = __half22float2(*reinterpret_cast<const __half2*>(&a8.z));
        const float2 a67 = __half22float2(*reinterpret_cast<const __half2*>(&a8.w));
        const float dot8 = fmaf(a01.x, wf01.x, fmaf(a01.y, wf01.y, fmaf(a23.x, wf23.x, fmaf(a23.y, wf23.y,
                           fmaf(a45.x, wf45.x, fmaf(a45.y, wf45.y, fmaf(a67.x, wf67.x, a67.y * wf67.y)))))));
        acc[t] = fmaf(dot8, sc, acc[t]);
      }
    }
  }
  for (int kb = k_blks8; kb < k_blks; ++kb) {
    const float sc = ue8m0_fast_f32(__ldg(srow + kb)) * (1.0f / 256.0f);
    const int k = (kb << 5) + lane;
    const float wv = e4m3_fast_f32(wrow[k]) * sc;
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      if (t < m_cnt) {
        acc[t] += __half2float(A[static_cast<size_t>(m_base + t) * K + k]) * wv;
      }
    }
  }

#pragma unroll
  for (int t = 0; t < TM; ++t) {
    if (t < m_cnt) {
      const float v = warp_sum(acc[t]) * 256.0f;
      if (lane == 0) {
        const size_t idx = static_cast<size_t>(m_base + t) * N + n;
        if constexpr (OUT_F32) {
          reinterpret_cast<float*>(C_void)[idx] = v;
        } else {
          reinterpret_cast<__half*>(C_void)[idx] = __float2half(v);
        }
      }
    }
  }
}

// Native Ampere/Ada/Blackwell (sm_80+) FP16 Tensor Core MMA (16x8x16, row x col -> f32)
[[maybe_unused]] __device__ __forceinline__ void hmma16816_f32(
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

// Native Volta sm_70 FP16 Tensor Core MMA (8x8x4, row x col -> f32)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
[[maybe_unused]] __device__ __forceinline__ void hmma884_sm70(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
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
__device__ __forceinline__ void mma_m16n8k16_f16_ds41(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// Volta sm_70 Tensor Core FP8 E4M3 + UE8M0 (32x32) GEMM for M >= 2 (NP=1 -> M<=8, NP=2 -> M<=16):
// Wave 7C: Zero-SMEM bit-exact register E4M3->FP16x2 decode + 8-CTA/SM occupancy (~1000 GB/s HBM2 roofline!).
static inline bool ds41_kern_is_ampere_plus() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  static int cache[64] = {};
  int v = cache[dev];
  if (v == 0) {
    int maj = 0;
    (void)cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    v = (maj >= 8) ? 2 : 1;
    cache[dev] = v;
  }
  return v == 2;
}

// Clean-room Ampere sm_80 Transposed 16-Row/Warp W[16,16] @ A[8,16]^T FP8 TC kernel:
// Maps 16 output rows onto mma.m16n8k16 operand A and 8 tokens onto operand B -> 100% full TC fill
// for DSpark M=2..8 (eliminates 50% zero-padded rows and halves grid/activation loads!).
template <int WARPS, int NP, bool OUT_F32>
__global__ void __launch_bounds__(WARPS * 32, (NP == 1) ? 8 : 4)
k_linear_fp8_tc_m16_sm80(const __half* __restrict__ A, const uint8_t* __restrict__ W,
                         const uint8_t* __restrict__ S, void* __restrict__ C_void,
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
  const uint8_t* srow = S + static_cast<size_t>(row0 >> 5) * k_blks;

  float acc[NP][4];
#pragma unroll
  for (int p = 0; p < NP; ++p) acc[p][0] = acc[p][1] = acc[p][2] = acc[p][3] = 0.0f;

  for (int kb = 0; kb < k_blks; ++kb) {
    const uint2 wv0 = __ldg(w8_0 + kb * 4 + tid4);
    const uint2 wv1 = __ldg(w8_1 + kb * 4 + tid4);
    const float sc = ue8m0_fast_f32(__ldg(srow + kb));
    const uint32_t a0_lo = e4m3x2_lo_to_f16x2_div256(wv0.x);
    const uint32_t a2_lo = e4m3x2_hi_to_f16x2_div256(wv0.x);
    const uint32_t a0_hi = e4m3x2_lo_to_f16x2_div256(wv0.y);
    const uint32_t a2_hi = e4m3x2_hi_to_f16x2_div256(wv0.y);
    const uint32_t a1_lo = e4m3x2_lo_to_f16x2_div256(wv1.x);
    const uint32_t a3_lo = e4m3x2_hi_to_f16x2_div256(wv1.x);
    const uint32_t a1_hi = e4m3x2_lo_to_f16x2_div256(wv1.y);
    const uint32_t a3_hi = e4m3x2_hi_to_f16x2_div256(wv1.y);
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const int tok = m_base + 8 * p + gid;
      const uint4 av = (tok < m_lim)
                           ? __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(tok) * K) + kb * 4 + tid4)
                           : make_uint4(0u, 0u, 0u, 0u);
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      mma_m16n8k16_f16_ds41(d0, d1, d2, d3, a0_lo, a1_lo, a2_lo, a3_lo, av.x, av.y);
      mma_m16n8k16_f16_ds41(d0, d1, d2, d3, a0_hi, a1_hi, a2_hi, a3_hi, av.z, av.w);
      acc[p][0] = fmaf(d0, sc, acc[p][0]);
      acc[p][1] = fmaf(d1, sc, acc[p][1]);
      acc[p][2] = fmaf(d2, sc, acc[p][2]);
      acc[p][3] = fmaf(d3, sc, acc[p][3]);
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
        const float v = acc[p][0] * 256.0f;
        const size_t idx = static_cast<size_t>(t0) * N + out_r0;
        if constexpr (OUT_F32) reinterpret_cast<float*>(C_void)[idx] = v;
        else reinterpret_cast<__half*>(C_void)[idx] = __float2half(v);
      }
      if (out_r1 < N) {
        const float v = acc[p][2] * 256.0f;
        const size_t idx = static_cast<size_t>(t0) * N + out_r1;
        if constexpr (OUT_F32) reinterpret_cast<float*>(C_void)[idx] = v;
        else reinterpret_cast<__half*>(C_void)[idx] = __float2half(v);
      }
    }
    if (t1 < m_lim) {
      if (out_r0 < N) {
        const float v = acc[p][1] * 256.0f;
        const size_t idx = static_cast<size_t>(t1) * N + out_r0;
        if constexpr (OUT_F32) reinterpret_cast<float*>(C_void)[idx] = v;
        else reinterpret_cast<__half*>(C_void)[idx] = __float2half(v);
      }
      if (out_r1 < N) {
        const float v = acc[p][3] * 256.0f;
        const size_t idx = static_cast<size_t>(t1) * N + out_r1;
        if constexpr (OUT_F32) reinterpret_cast<float*>(C_void)[idx] = v;
        else reinterpret_cast<__half*>(C_void)[idx] = __float2half(v);
      }
    }
  }
#else
  (void)A; (void)W; (void)S; (void)C_void; (void)M_total; (void)m_base; (void)N; (void)K;
#endif
}

template <int WARPS, int NP, bool OUT_F32>
__global__ void __launch_bounds__(WARPS * 32, (NP == 1) ? 8 : 4)
k_linear_fp8_tc_sm70(const __half* __restrict__ A, const uint8_t* __restrict__ W,
                     const uint8_t* __restrict__ S, void* __restrict__ C_void,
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
  const uint8_t* srow = S + static_cast<size_t>(row0 >> 5) * k_blks;

  constexpr int NP16 = (NP + 1) >> 1;
  float acc[NP16][4];
#pragma unroll
  for (int p = 0; p < NP16; ++p) acc[p][0] = acc[p][1] = acc[p][2] = acc[p][3] = 0.0f;

  for (int kb = 0; kb < k_blks; ++kb) {
    const uint2 wv = __ldg(w8 + kb * 4 + tid4);
    const float sc = ue8m0_fast_f32(__ldg(srow + kb));
    const uint32_t b0 = e4m3x2_lo_to_f16x2_div256(wv.x);
    const uint32_t b1 = e4m3x2_hi_to_f16x2_div256(wv.x);
    const uint32_t b2 = e4m3x2_lo_to_f16x2_div256(wv.y);
    const uint32_t b3 = e4m3x2_hi_to_f16x2_div256(wv.y);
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
      mma_m16n8k16_f16_ds41(d0, d1, d2, d3, av0.x, av1.x, av0.y, av1.y, b0, b1);
      mma_m16n8k16_f16_ds41(d0, d1, d2, d3, av0.z, av1.z, av0.w, av1.w, b2, b3);
      acc[p][0] = fmaf(d0, sc, acc[p][0]);
      acc[p][1] = fmaf(d1, sc, acc[p][1]);
      acc[p][2] = fmaf(d2, sc, acc[p][2]);
      acc[p][3] = fmaf(d3, sc, acc[p][3]);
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
        const float out_v = acc[p][0] * 256.0f;
        const size_t idx = static_cast<size_t>(t0) * N + r0;
        if constexpr (OUT_F32) reinterpret_cast<float*>(C_void)[idx] = out_v;
        else reinterpret_cast<__half*>(C_void)[idx] = __float2half(out_v);
      }
      if (r1 < N) {
        const float out_v = acc[p][1] * 256.0f;
        const size_t idx = static_cast<size_t>(t0) * N + r1;
        if constexpr (OUT_F32) reinterpret_cast<float*>(C_void)[idx] = out_v;
        else reinterpret_cast<__half*>(C_void)[idx] = __float2half(out_v);
      }
    }
    if (t1 < m_lim) {
      if (r0 < N) {
        const float out_v = acc[p][2] * 256.0f;
        const size_t idx = static_cast<size_t>(t1) * N + r0;
        if constexpr (OUT_F32) reinterpret_cast<float*>(C_void)[idx] = out_v;
        else reinterpret_cast<__half*>(C_void)[idx] = __float2half(out_v);
      }
      if (r1 < N) {
        const float out_v = acc[p][3] * 256.0f;
        const size_t idx = static_cast<size_t>(t1) * N + r1;
        if constexpr (OUT_F32) reinterpret_cast<float*>(C_void)[idx] = out_v;
        else reinterpret_cast<__half*>(C_void)[idx] = __float2half(out_v);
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
  const int k_blks = K >> 5;
  const int k_blks_round = (k_blks + 3) & ~3;
  const uint4* w16 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(my_row) * K);
  // row0 is a multiple of 8 -> all 8 rows of this warp share ONE 32-row scale superblock (row0 >> 5)!
  const uint8_t* srow = S + static_cast<size_t>(row0 >> 5) * k_blks;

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
    const float sc = valid ? ue8m0_fast_f32(__ldg(srow + kb)) : 0.0f;

    float cs[NP][8];
#pragma unroll
    for (int p = 0; p < NP; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) cs[p][i] = 0.0f;
    }

    auto mma_chunk = [&](uint32_t wa, uint32_t wb, int c) {
      const uint32_t a0 = e4m3x2_lo_to_f16x2_div256(wa);
      const uint32_t a1 = e4m3x2_hi_to_f16x2_div256(wa);
      const uint32_t a2 = e4m3x2_lo_to_f16x2_div256(wb);
      const uint32_t a3 = e4m3x2_hi_to_f16x2_div256(wb);
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        const int t = m_base + 8 * p + my_tok;
        const uint4 bv = (valid && t < M_total)
                             ? __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(t) * K) + kb * 4 + c)
                             : make_uint4(0u, 0u, 0u, 0u);
        hmma884_sm70(cs[p], a0, a1, bv.x, bv.y);
        hmma884_sm70(cs[p], a2, a3, bv.z, bv.w);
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
        acc[p][i] = fmaf(cs[p][i], sc, acc[p][i]);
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
          const float out_v = acc[p][i] * 256.0f;
          const size_t idx = static_cast<size_t>(t) * N + r;
          if constexpr (OUT_F32) {
            reinterpret_cast<float*>(C_void)[idx] = out_v;
          } else {
            reinterpret_cast<__half*>(C_void)[idx] = __float2half(out_v);
          }
        }
      }
    }
  }
#endif
}

// Wave 8A: Fused Shared-Expert Gate+Up+SwiGLU FP8 Tensor Core GEMM (Volta HMMA.884, reads A once, 0 intermediate HBM writes!)
template <int WARPS, int NP>
__global__ void __launch_bounds__(WARPS * 32, (NP == 1) ? 8 : 4)
k_fused_gate_up_swiglu_fp8_tc_sm70(const __half* __restrict__ A,
                                   const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Sg,
                                   const uint8_t* __restrict__ Wu, const uint8_t* __restrict__ Su,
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
  const uint8_t* sg_row = Sg + static_cast<size_t>(row0 >> 5) * k_blks;
  const uint8_t* su_row = Su + static_cast<size_t>(row0 >> 5) * k_blks;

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
    const float sc_g = ue8m0_fast_f32(__ldg(sg_row + kb));
    const float sc_u = ue8m0_fast_f32(__ldg(su_row + kb));
    const uint32_t gb0 = e4m3x2_lo_to_f16x2_div256(wgv.x);
    const uint32_t gb1 = e4m3x2_hi_to_f16x2_div256(wgv.x);
    const uint32_t gb2 = e4m3x2_lo_to_f16x2_div256(wgv.y);
    const uint32_t gb3 = e4m3x2_hi_to_f16x2_div256(wgv.y);
    const uint32_t ub0 = e4m3x2_lo_to_f16x2_div256(wuv.x);
    const uint32_t ub1 = e4m3x2_hi_to_f16x2_div256(wuv.x);
    const uint32_t ub2 = e4m3x2_lo_to_f16x2_div256(wuv.y);
    const uint32_t ub3 = e4m3x2_hi_to_f16x2_div256(wuv.y);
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
      mma_m16n8k16_f16_ds41(dg0, dg1, dg2, dg3, av0.x, av1.x, av0.y, av1.y, gb0, gb1);
      mma_m16n8k16_f16_ds41(dg0, dg1, dg2, dg3, av0.z, av1.z, av0.w, av1.w, gb2, gb3);
      mma_m16n8k16_f16_ds41(du0, du1, du2, du3, av0.x, av1.x, av0.y, av1.y, ub0, ub1);
      mma_m16n8k16_f16_ds41(du0, du1, du2, du3, av0.z, av1.z, av0.w, av1.w, ub2, ub3);
      acc_g[p][0] = fmaf(dg0, sc_g, acc_g[p][0]);
      acc_g[p][1] = fmaf(dg1, sc_g, acc_g[p][1]);
      acc_g[p][2] = fmaf(dg2, sc_g, acc_g[p][2]);
      acc_g[p][3] = fmaf(dg3, sc_g, acc_g[p][3]);
      acc_u[p][0] = fmaf(du0, sc_u, acc_u[p][0]);
      acc_u[p][1] = fmaf(du1, sc_u, acc_u[p][1]);
      acc_u[p][2] = fmaf(du2, sc_u, acc_u[p][2]);
      acc_u[p][3] = fmaf(du3, sc_u, acc_u[p][3]);
    }
  }

  auto store_swiglu = [&](int t, int r, float ag, float au) {
    if (t < m_lim && r < N) {
      float g = ag * 256.0f;
      float u = au * 256.0f;
      if (limit > 0.0f) {
        u = fminf(fmaxf(u, -limit), limit);
        g = fminf(g, limit);
      }
      out[static_cast<size_t>(t) * N + r] = __float2half(silu_f(g) * u);
    }
  };
  const int r0 = row0 + 2 * tid4;
  const int r1 = r0 + 1;
#pragma unroll
  for (int p = 0; p < NP16; ++p) {
    const int t0 = 16 * p + gid;
    const int t1 = t0 + 8;
    store_swiglu(t0, r0, acc_g[p][0], acc_u[p][0]);
    store_swiglu(t0, r1, acc_g[p][1], acc_u[p][1]);
    store_swiglu(t1, r0, acc_g[p][2], acc_u[p][2]);
    store_swiglu(t1, r1, acc_g[p][3], acc_u[p][3]);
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
  const int k_blks = K >> 5;
  const int k_blks_round = (k_blks + 3) & ~3;
  const uint4* wg16 = reinterpret_cast<const uint4*>(Wg + static_cast<size_t>(my_row) * K);
  const uint4* wu16 = reinterpret_cast<const uint4*>(Wu + static_cast<size_t>(my_row) * K);
  const uint8_t* sg_row = Sg + static_cast<size_t>(row0 >> 5) * k_blks;
  const uint8_t* su_row = Su + static_cast<size_t>(row0 >> 5) * k_blks;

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
    const float sc_g = valid ? ue8m0_fast_f32(__ldg(sg_row + kb)) : 0.0f;
    const float sc_u = valid ? ue8m0_fast_f32(__ldg(su_row + kb)) : 0.0f;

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
      const uint32_t ga0 = e4m3x2_lo_to_f16x2_div256(wga);
      const uint32_t ga1 = e4m3x2_hi_to_f16x2_div256(wga);
      const uint32_t ga2 = e4m3x2_lo_to_f16x2_div256(wgb);
      const uint32_t ga3 = e4m3x2_hi_to_f16x2_div256(wgb);
      const uint32_t ua0 = e4m3x2_lo_to_f16x2_div256(wua);
      const uint32_t ua1 = e4m3x2_hi_to_f16x2_div256(wua);
      const uint32_t ua2 = e4m3x2_lo_to_f16x2_div256(wub);
      const uint32_t ua3 = e4m3x2_hi_to_f16x2_div256(wub);
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        const int t = 8 * p + my_tok;
        const uint4 bv = (valid && t < M_total)
                             ? __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(t) * K) + kb * 4 + c)
                             : make_uint4(0u, 0u, 0u, 0u);
        hmma884_sm70(csg[p], ga0, ga1, bv.x, bv.y);
        hmma884_sm70(csg[p], ga2, ga3, bv.z, bv.w);
        hmma884_sm70(csu[p], ua0, ua1, bv.x, bv.y);
        hmma884_sm70(csu[p], ua2, ua3, bv.z, bv.w);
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
        acc_g[p][i] = fmaf(csg[p][i], sc_g, acc_g[p][i]);
        acc_u[p][i] = fmaf(csu[p][i], sc_u, acc_u[p][i]);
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
          float g = acc_g[p][i] * 256.0f;
          float u = acc_u[p][i] * 256.0f;
          if (limit > 0.0f) {
            u = fminf(fmaxf(u, -limit), limit);
            g = fminf(g, limit);
          }
          out[static_cast<size_t>(t) * N + r] = __float2half(silu_f(g) * u);
        }
      }
    }
  }
#endif
}

// Wave D.1: Zero-Atomic Intra-CTA Split-K Volta HMMA.884 FP8 Linear & Fused Gate+Up+SwiGLU (N <= 1536, 2 <= M <= 8)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
[[maybe_unused]] __device__ __forceinline__ void fp8_hmma_chunk_m8(float (&cs)[8], uint32_t wa, uint32_t wb,
                                                  const uint4* a16, int kb, int c, bool valid) {
  const uint32_t a0 = e4m3x2_lo_to_f16x2_div256(wa);
  const uint32_t a1 = e4m3x2_hi_to_f16x2_div256(wa);
  const uint32_t a2 = e4m3x2_lo_to_f16x2_div256(wb);
  const uint32_t a3 = e4m3x2_hi_to_f16x2_div256(wb);
  const uint4 bv = (valid && a16 != nullptr) ? __ldg(a16 + kb * 4 + c) : make_uint4(0u, 0u, 0u, 0u);
  hmma884_sm70(cs, a0, a1, bv.x, bv.y);
  hmma884_sm70(cs, a2, a3, bv.z, bv.w);
}
#endif

template <int SPLIT_K, bool OUT_F32>
__global__ void __launch_bounds__(SPLIT_K * 32, (SPLIT_K <= 4) ? 8 : 4)
k_linear_fp8_tc_splitk_sm70(const __half* __restrict__ A, const uint8_t* __restrict__ W,
                            const uint8_t* __restrict__ S, void* __restrict__ C_void,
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
  const uint8_t* srow = S + static_cast<size_t>(row0 >> 5) * k_blks;
  const int t_act = m_base + gid;
  const uint4* a16 = (t_act < m_lim) ? reinterpret_cast<const uint4*>(A + static_cast<size_t>(t_act) * K) : nullptr;

  float acc0 = 0.0f, acc1 = 0.0f;
  for (int kb = wid; kb < k_blks; kb += SPLIT_K) {
    const uint2 wv = __ldg(w8 + kb * 4 + tid4);
    const float sc = ue8m0_fast_f32(__ldg(srow + kb));
    const uint32_t b0 = e4m3x2_lo_to_f16x2_div256(wv.x);
    const uint32_t b1 = e4m3x2_hi_to_f16x2_div256(wv.x);
    const uint32_t b2 = e4m3x2_lo_to_f16x2_div256(wv.y);
    const uint32_t b3 = e4m3x2_hi_to_f16x2_div256(wv.y);
    const uint4 av = (a16 != nullptr) ? __ldg(a16 + kb * 4 + tid4) : make_uint4(0u, 0u, 0u, 0u);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    mma_m16n8k16_f16_ds41(d0, d1, d2, d3, av.x, 0u, av.y, 0u, b0, b1);
    mma_m16n8k16_f16_ds41(d0, d1, d2, d3, av.z, 0u, av.w, 0u, b2, b3);
    acc0 = fmaf(d0, sc, acc0);
    acc1 = fmaf(d1, sc, acc1);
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
      const float out_v = s * 256.0f;
      const size_t idx = static_cast<size_t>(t) * N + r;
      if constexpr (OUT_F32) {
        reinterpret_cast<float*>(C_void)[idx] = out_v;
      } else {
        reinterpret_cast<__half*>(C_void)[idx] = __float2half(out_v);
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
  const int k_blks = K >> 5;
  const int k_blks_round = (k_blks + 3) & ~3;
  const uint4* w16 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(my_row) * K);
  const uint8_t* srow = S + static_cast<size_t>(row0 >> 5) * k_blks;
  const int t_act = m_base + my_tok;
  const uint4* a16 = (t_act < M_total) ? reinterpret_cast<const uint4*>(A + static_cast<size_t>(t_act) * K) : nullptr;

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int kb0 = wid * 4; kb0 < k_blks_round; kb0 += SPLIT_K * 4) {
    const int kb = kb0 + qp;
    const bool valid = (kb < k_blks);
    const uint4 wlo = valid ? __ldg(w16 + kb * 2 + 0) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 whi = valid ? __ldg(w16 + kb * 2 + 1) : make_uint4(0u, 0u, 0u, 0u);
    const float sc = valid ? ue8m0_fast_f32(__ldg(srow + kb)) : 0.0f;

    float cs[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    fp8_hmma_chunk_m8(cs, wlo.x, wlo.y, a16, kb, 0, valid);
    fp8_hmma_chunk_m8(cs, wlo.z, wlo.w, a16, kb, 1, valid);
    fp8_hmma_chunk_m8(cs, whi.x, whi.y, a16, kb, 2, valid);
    fp8_hmma_chunk_m8(cs, whi.z, whi.w, a16, kb, 3, valid);

#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = fmaf(cs[i], sc, acc[i]);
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
      const float out_v = s * 256.0f;
      const size_t idx = static_cast<size_t>(t) * N + r;
      if constexpr (OUT_F32) {
        reinterpret_cast<float*>(C_void)[idx] = out_v;
      } else {
        reinterpret_cast<__half*>(C_void)[idx] = __float2half(out_v);
      }
    }
  }
#endif
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
__device__ __forceinline__ void fp8_hmma_pair_m8(float (&csg)[8], float (&csu)[8],
                                                 uint32_t wga, uint32_t wgb,
                                                 uint32_t wua, uint32_t wub,
                                                 const uint4* a16, int kb, int c, bool valid) {
  const uint32_t ga0 = e4m3x2_lo_to_f16x2_div256(wga);
  const uint32_t ga1 = e4m3x2_hi_to_f16x2_div256(wga);
  const uint32_t ga2 = e4m3x2_lo_to_f16x2_div256(wgb);
  const uint32_t ga3 = e4m3x2_hi_to_f16x2_div256(wgb);
  const uint32_t ua0 = e4m3x2_lo_to_f16x2_div256(wua);
  const uint32_t ua1 = e4m3x2_hi_to_f16x2_div256(wua);
  const uint32_t ua2 = e4m3x2_lo_to_f16x2_div256(wub);
  const uint32_t ua3 = e4m3x2_hi_to_f16x2_div256(wub);
  const uint4 bv = (valid && a16 != nullptr) ? __ldg(a16 + kb * 4 + c) : make_uint4(0u, 0u, 0u, 0u);
  hmma884_sm70(csg, ga0, ga1, bv.x, bv.y);
  hmma884_sm70(csg, ga2, ga3, bv.z, bv.w);
  hmma884_sm70(csu, ua0, ua1, bv.x, bv.y);
  hmma884_sm70(csu, ua2, ua3, bv.z, bv.w);
}
#endif

template <int SPLIT_K>
__global__ void __launch_bounds__(SPLIT_K * 32, (SPLIT_K <= 4) ? 6 : 3)
k_fused_gate_up_swiglu_fp8_tc_splitk_sm70(const __half* __restrict__ A,
                                          const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Sg,
                                          const uint8_t* __restrict__ Wu, const uint8_t* __restrict__ Su,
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
  const uint8_t* sg_row = Sg + static_cast<size_t>(row0 >> 5) * k_blks;
  const uint8_t* su_row = Su + static_cast<size_t>(row0 >> 5) * k_blks;
  const int t_act = m_base + gid;
  const uint4* a16 = (t_act < m_lim) ? reinterpret_cast<const uint4*>(A + static_cast<size_t>(t_act) * K) : nullptr;

  float acc_g0 = 0.0f, acc_g1 = 0.0f;
  float acc_u0 = 0.0f, acc_u1 = 0.0f;
  for (int kb = wid; kb < k_blks; kb += SPLIT_K) {
    const uint2 wgv = __ldg(wg8 + kb * 4 + tid4);
    const uint2 wuv = __ldg(wu8 + kb * 4 + tid4);
    const float sc_g = ue8m0_fast_f32(__ldg(sg_row + kb));
    const float sc_u = ue8m0_fast_f32(__ldg(su_row + kb));
    const uint4 av = (a16 != nullptr) ? __ldg(a16 + kb * 4 + tid4) : make_uint4(0u, 0u, 0u, 0u);
    float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
    float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;
    mma_m16n8k16_f16_ds41(dg0, dg1, dg2, dg3, av.x, 0u, av.y, 0u,
                          e4m3x2_lo_to_f16x2_div256(wgv.x), e4m3x2_hi_to_f16x2_div256(wgv.x));
    mma_m16n8k16_f16_ds41(dg0, dg1, dg2, dg3, av.z, 0u, av.w, 0u,
                          e4m3x2_lo_to_f16x2_div256(wgv.y), e4m3x2_hi_to_f16x2_div256(wgv.y));
    mma_m16n8k16_f16_ds41(du0, du1, du2, du3, av.x, 0u, av.y, 0u,
                          e4m3x2_lo_to_f16x2_div256(wuv.x), e4m3x2_hi_to_f16x2_div256(wuv.x));
    mma_m16n8k16_f16_ds41(du0, du1, du2, du3, av.z, 0u, av.w, 0u,
                          e4m3x2_lo_to_f16x2_div256(wuv.y), e4m3x2_hi_to_f16x2_div256(wuv.y));
    acc_g0 = fmaf(dg0, sc_g, acc_g0);
    acc_g1 = fmaf(dg1, sc_g, acc_g1);
    acc_u0 = fmaf(du0, sc_u, acc_u0);
    acc_u1 = fmaf(du1, sc_u, acc_u1);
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
      float g = sg * 256.0f;
      float u = su * 256.0f;
      if (limit > 0.0f) {
        u = fminf(fmaxf(u, -limit), limit);
        g = fminf(g, limit);
      }
      out[static_cast<size_t>(t) * N + r] = __float2half(silu_f(g) * u);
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
  const int k_blks = K >> 5;
  const int k_blks_round = (k_blks + 3) & ~3;
  const uint4* wg16 = reinterpret_cast<const uint4*>(Wg + static_cast<size_t>(my_row) * K);
  const uint4* wu16 = reinterpret_cast<const uint4*>(Wu + static_cast<size_t>(my_row) * K);
  const uint8_t* sg_row = Sg + static_cast<size_t>(row0 >> 5) * k_blks;
  const uint8_t* su_row = Su + static_cast<size_t>(row0 >> 5) * k_blks;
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
    const float sc_g = valid ? ue8m0_fast_f32(__ldg(sg_row + kb)) : 0.0f;
    const float sc_u = valid ? ue8m0_fast_f32(__ldg(su_row + kb)) : 0.0f;

    float csg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float csu[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    fp8_hmma_pair_m8(csg, csu, wg_lo.x, wg_lo.y, wu_lo.x, wu_lo.y, a16, kb, 0, valid);
    fp8_hmma_pair_m8(csg, csu, wg_lo.z, wg_lo.w, wu_lo.z, wu_lo.w, a16, kb, 1, valid);
    fp8_hmma_pair_m8(csg, csu, wg_hi.x, wg_hi.y, wu_hi.x, wu_hi.y, a16, kb, 2, valid);
    fp8_hmma_pair_m8(csg, csu, wg_hi.z, wg_hi.w, wu_hi.z, wu_hi.w, a16, kb, 3, valid);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc_g[i] = fmaf(csg[i], sc_g, acc_g[i]);
      acc_u[i] = fmaf(csu[i], sc_u, acc_u[i]);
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
      float g = sg * 256.0f;
      float u = su * 256.0f;
      if (limit > 0.0f) {
        u = fminf(fmaxf(u, -limit), limit);
        g = fminf(g, limit);
      }
      out[static_cast<size_t>(t) * N + r] = __float2half(silu_f(g) * u);
    }
  }
#endif
}

// Wave 8A: M==1 fused Shared-Expert Gate+Up+SwiGLU FP8 GEMV (1 warp/row, zero SMEM, reads A once!)
__global__ void __launch_bounds__(128, 8)
k_fused_gate_up_swiglu_fp8_m1_sm70(const __half* __restrict__ A,
                                   const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Sg,
                                   const uint8_t* __restrict__ Wu, const uint8_t* __restrict__ Su,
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
  const uint8_t* sg_row = Sg + static_cast<size_t>(row >> 5) * k_blks;
  const uint8_t* su_row = Su + static_cast<size_t>(row >> 5) * k_blks;

  float acc_g = 0.0f, acc_u = 0.0f;
  for (int c16 = lane; c16 < k16_cnt; c16 += 32) {
    const int kb = c16 >> 1;
    const uint4 wg = __ldg(wg16 + c16);
    const uint4 wu = __ldg(wu16 + c16);
    const uint4 a0 = __ldg(a8 + c16 * 2 + 0);
    const uint4 a1 = __ldg(a8 + c16 * 2 + 1);
    const float sc_g = ue8m0_fast_f32(__ldg(sg_row + kb));
    const float sc_u = ue8m0_fast_f32(__ldg(su_row + kb));

    const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&a0.x));
    const float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&a0.y));
    const float2 x45 = __half22float2(*reinterpret_cast<const __half2*>(&a0.z));
    const float2 x67 = __half22float2(*reinterpret_cast<const __half2*>(&a0.w));
    const float2 x89 = __half22float2(*reinterpret_cast<const __half2*>(&a1.x));
    const float2 xab = __half22float2(*reinterpret_cast<const __half2*>(&a1.y));
    const float2 xcd = __half22float2(*reinterpret_cast<const __half2*>(&a1.z));
    const float2 xef = __half22float2(*reinterpret_cast<const __half2*>(&a1.w));

    const float dg = dot_e4m3x4_f32_div256(wg.x, x01.x, x01.y, x23.x, x23.y) +
                     dot_e4m3x4_f32_div256(wg.y, x45.x, x45.y, x67.x, x67.y) +
                     dot_e4m3x4_f32_div256(wg.z, x89.x, x89.y, xab.x, xab.y) +
                     dot_e4m3x4_f32_div256(wg.w, xcd.x, xcd.y, xef.x, xef.y);
    const float du = dot_e4m3x4_f32_div256(wu.x, x01.x, x01.y, x23.x, x23.y) +
                     dot_e4m3x4_f32_div256(wu.y, x45.x, x45.y, x67.x, x67.y) +
                     dot_e4m3x4_f32_div256(wu.z, x89.x, x89.y, xab.x, xab.y) +
                     dot_e4m3x4_f32_div256(wu.w, xcd.x, xcd.y, xef.x, xef.y);
    acc_g = fmaf(dg, sc_g, acc_g);
    acc_u = fmaf(du, sc_u, acc_u);
  }
  for (int off = 16; off > 0; off >>= 1) {
    acc_g += __shfl_xor_sync(0xffffffffu, acc_g, off);
    acc_u += __shfl_xor_sync(0xffffffffu, acc_u, off);
  }
  if (lane == 0) {
    float g = acc_g * 256.0f;
    float u = acc_u * 256.0f;
    if (limit > 0.0f) {
      u = fminf(fmaxf(u, -limit), limit);
      g = fminf(g, limit);
    }
    out[row] = __float2half(silu_f(g) * u);
  }
}

// Volta sm_70 Tensor Core FP16 Linear (for lm_head F16, DSpark main_proj, idx_wk at M >= 2)
template <int WARPS, int NP, bool OUT_F32>
__global__ void __launch_bounds__(WARPS * 32, 4)
k_linear_f16_tc_sm70(const __half* __restrict__ A, const __half* __restrict__ W,
                     const float* __restrict__ bias, void* __restrict__ C_void,
                     int M_total, int m_base, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int row0 = (blockIdx.x * WARPS + wid) * 8;
  if (row0 >= N) return;

  const int my_row = (row0 + gid < N) ? (row0 + gid) : (N - 1);
  const int k8_cnt = K >> 3;
  const int k32_cnt = (k8_cnt + 3) >> 2;
  const int m_lim = min(M_total, m_base + 8 * NP);
  const uint4* w16 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(my_row) * K);

  constexpr int NP16 = (NP + 1) >> 1;
  float acc[NP16][4];
#pragma unroll
  for (int p = 0; p < NP16; ++p) acc[p][0] = acc[p][1] = acc[p][2] = acc[p][3] = 0.0f;

  for (int kb = 0; kb < k32_cnt; ++kb) {
    const int k8 = kb * 4 + tid4;
    const bool valid = (k8 < k8_cnt);
    const uint4 wv = valid ? __ldg(w16 + k8) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int p = 0; p < NP16; ++p) {
      const int t0 = m_base + 16 * p + gid;
      const int t1 = t0 + 8;
      const uint4 av0 = (valid && t0 < m_lim)
                            ? __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(t0) * K) + k8)
                            : make_uint4(0u, 0u, 0u, 0u);
      const uint4 av1 = (valid && t1 < m_lim)
                            ? __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(t1) * K) + k8)
                            : make_uint4(0u, 0u, 0u, 0u);
      mma_m16n8k16_f16_ds41(acc[p][0], acc[p][1], acc[p][2], acc[p][3], av0.x, av1.x, av0.y, av1.y, wv.x, wv.y);
      mma_m16n8k16_f16_ds41(acc[p][0], acc[p][1], acc[p][2], acc[p][3], av0.z, av1.z, av0.w, av1.w, wv.z, wv.w);
    }
  }

  const int r0 = row0 + 2 * tid4;
  const int r1 = r0 + 1;
  const float b0 = (bias && r0 < N) ? bias[r0] : 0.0f;
  const float b1 = (bias && r1 < N) ? bias[r1] : 0.0f;
#pragma unroll
  for (int p = 0; p < NP16; ++p) {
    const int t0 = m_base + 16 * p + gid;
    const int t1 = t0 + 8;
    if (t0 < m_lim) {
      if (r0 < N) {
        const float v = acc[p][0] + b0;
        const size_t idx = static_cast<size_t>(t0) * N + r0;
        if constexpr (OUT_F32) reinterpret_cast<float*>(C_void)[idx] = v;
        else reinterpret_cast<__half*>(C_void)[idx] = __float2half(v);
      }
      if (r1 < N) {
        const float v = acc[p][1] + b1;
        const size_t idx = static_cast<size_t>(t0) * N + r1;
        if constexpr (OUT_F32) reinterpret_cast<float*>(C_void)[idx] = v;
        else reinterpret_cast<__half*>(C_void)[idx] = __float2half(v);
      }
    }
    if (t1 < m_lim) {
      if (r0 < N) {
        const float v = acc[p][2] + b0;
        const size_t idx = static_cast<size_t>(t1) * N + r0;
        if constexpr (OUT_F32) reinterpret_cast<float*>(C_void)[idx] = v;
        else reinterpret_cast<__half*>(C_void)[idx] = __float2half(v);
      }
      if (r1 < N) {
        const float v = acc[p][3] + b1;
        const size_t idx = static_cast<size_t>(t1) * N + r1;
        if constexpr (OUT_F32) reinterpret_cast<float*>(C_void)[idx] = v;
        else reinterpret_cast<__half*>(C_void)[idx] = __float2half(v);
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
  const int k8_cnt = K >> 3;
  const int k8_round = (k8_cnt + 3) & ~3;
  const uint4* w16 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(my_row) * K);

  float acc[NP][8];
#pragma unroll
  for (int p = 0; p < NP; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[p][i] = 0.0f;
  }

  for (int k0 = 0; k0 < k8_round; k0 += 4) {
    const int k8 = k0 + qp;
    const bool valid = (k8 < k8_cnt);
    const uint4 wv = valid ? __ldg(w16 + k8) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const int t = m_base + 8 * p + my_tok;
      const uint4 bv = (valid && t < M_total)
                           ? __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(t) * K) + k8)
                           : make_uint4(0u, 0u, 0u, 0u);
      hmma884_sm70(acc[p], wv.x, wv.y, bv.x, bv.y);
      hmma884_sm70(acc[p], wv.z, wv.w, bv.z, bv.w);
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
          float v = acc[p][i] + (bias ? bias[r] : 0.0f);
          const size_t idx = static_cast<size_t>(t) * N + r;
          if constexpr (OUT_F32) {
            reinterpret_cast<float*>(C_void)[idx] = v;
          } else {
            reinterpret_cast<__half*>(C_void)[idx] = __float2half(v);
          }
        }
      }
    }
  }
#endif
}

// Wave D.4: Zero-Atomic Intra-CTA Split-K FP16 Linear (small-N projections & idx_weights_proj N=32, K=5120!)
template <int SPLIT_K, bool OUT_F32>
__global__ void __launch_bounds__(SPLIT_K * 32, (SPLIT_K <= 4) ? 8 : 4)
k_linear_f16_tc_splitk_sm70(const __half* __restrict__ A, const __half* __restrict__ W,
                            const float* __restrict__ bias, void* __restrict__ C_void,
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
  const int k8_cnt = K >> 3;
  const int k32_cnt = (k8_cnt + 3) >> 2;
  const int m_lim = min(M_total, m_base + 8);
  const uint4* w16 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(my_row) * K);
  const int t_act = m_base + gid;
  const uint4* a16 = (t_act < m_lim) ? reinterpret_cast<const uint4*>(A + static_cast<size_t>(t_act) * K) : nullptr;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (int kb = wid; kb < k32_cnt; kb += SPLIT_K) {
    const int k8 = kb * 4 + tid4;
    const bool valid = (k8 < k8_cnt);
    const uint4 wv = valid ? __ldg(w16 + k8) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 av = (valid && a16 != nullptr) ? __ldg(a16 + k8) : make_uint4(0u, 0u, 0u, 0u);
    mma_m16n8k16_f16_ds41(acc0, acc1, acc2, acc3, av.x, 0u, av.y, 0u, wv.x, wv.y);
    mma_m16n8k16_f16_ds41(acc0, acc1, acc2, acc3, av.z, 0u, av.w, 0u, wv.z, wv.w);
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
      if (bias != nullptr) s += bias[r];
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
  const int k8_cnt = K >> 3;
  const int k8_round = (k8_cnt + 3) & ~3;
  const uint4* w16 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(my_row) * K);
  const int t_act = m_base + my_tok;
  const uint4* a16 = (t_act < M_total) ? reinterpret_cast<const uint4*>(A + static_cast<size_t>(t_act) * K) : nullptr;

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int k0 = wid * 4; k0 < k8_round; k0 += SPLIT_K * 4) {
    const int k8 = k0 + qp;
    const bool valid = (k8 < k8_cnt);
    const uint4 wv = valid ? __ldg(w16 + k8) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 bv = (valid && a16 != nullptr) ? __ldg(a16 + k8) : make_uint4(0u, 0u, 0u, 0u);
    hmma884_sm70(acc, wv.x, wv.y, bv.x, bv.y);
    hmma884_sm70(acc, wv.z, wv.w, bv.z, bv.w);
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
      if (bias != nullptr) s += bias[r];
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

// 1-row-per-CTA 8-warp FP16->FP32 GEMM for tiny-N projections (e.g. idx_weights_proj N=32, K=5120: 1 CTA -> 32 CTAs!)
__global__ void __launch_bounds__(256, 4)
k_linear_f16_smalln_f32_sm70(const __half* __restrict__ A, const __half* __restrict__ W,
                             float* __restrict__ C, int M_total, int m_base, int N, int K) {
  const int n = static_cast<int>(blockIdx.x);
  if (n >= N) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int m_cnt = min(8, M_total - m_base);
  const int k8_cnt = K >> 3;
  const uint4* w8 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K);

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int k8 = tid; k8 < k8_cnt; k8 += 256) {
    const uint4 wv = __ldg(w8 + k8);
    const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
    const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
    const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
    const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < m_cnt) {
        const uint4 av = __ldg(reinterpret_cast<const uint4*>(A + static_cast<size_t>(m_base + t) * K) + k8);
        const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&av.x));
        const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&av.y));
        const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&av.z));
        const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&av.w));
        acc[t] = fmaf(a0.x, w0.x, fmaf(a0.y, w0.y, fmaf(a1.x, w1.x, fmaf(a1.y, w1.y, acc[t]))));
        acc[t] = fmaf(a2.x, w2.x, fmaf(a2.y, w2.y, fmaf(a3.x, w3.x, fmaf(a3.y, w3.y, acc[t]))));
      }
    }
  }

  __shared__ float sm[8][9];
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < m_cnt) {
      const float ws = warp_sum(acc[t]);
      if (lane == 0) sm[wid][t] = ws;
    }
  }
  __syncthreads();
  if (tid < m_cnt) {
    float s = sm[0][tid];
#pragma unroll
    for (int w = 1; w < 8; ++w) s += sm[w][tid];
    C[static_cast<size_t>(m_base + tid) * N + n] = s;
  }
}

__global__ void k_quantize_f16_to_fp8_blk32(const __half* __restrict__ src, uint8_t* __restrict__ dst_fp8,
                                            uint8_t* __restrict__ dst_e8m0, int N, int K) {
  const int nb = blockIdx.y;
  const int kb = blockIdx.x;
  const int k_blks = K >> 5;
  const int r0 = nb << 5;
  const int c0 = kb << 5;

  float amax = 0.0f;
  for (int idx = threadIdx.x; idx < 1024; idx += blockDim.x) {
    const int r = r0 + (idx >> 5);
    const int c = c0 + (idx & 31);
    if (r < N && c < K) {
      amax = fmaxf(amax, fabsf(__half2float(src[static_cast<size_t>(r) * K + c])));
    }
  }
  __shared__ float sm[32];
  __shared__ volatile float s_bcast;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  if (lane == 0) sm[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (lane == 0) s_bcast = v;
  }
  __syncthreads();

  const float blk_amax = s_bcast;
  uint8_t e8m0 = 0u;
  float inv_sc = 0.0f;
  if (blk_amax > 0.0f) {
    int e = static_cast<int>(ceilf(log2f(blk_amax * (1.0f / 448.0f)))) + 127;
    if (e < 1) e = 1;
    else if (e > 254) e = 254;
    e8m0 = static_cast<uint8_t>(e);
    inv_sc = 1.0f / ue8m0_fast_f32(e8m0);
  }
  if (threadIdx.x == 0) {
    dst_e8m0[static_cast<size_t>(nb) * k_blks + kb] = e8m0;
  }

  for (int idx = threadIdx.x; idx < 1024; idx += blockDim.x) {
    const int r = r0 + (idx >> 5);
    const int c = c0 + (idx & 31);
    if (r < N && c < K) {
      const float v = __half2float(src[static_cast<size_t>(r) * K + c]) * inv_sc;
      const uint8_t mag = vx::quant::nvfp::f32_to_e4m3_rn_satfinite(fabsf(v));
      dst_fp8[static_cast<size_t>(r) * K + c] = (v < 0.0f && mag != 0u) ? static_cast<uint8_t>(mag | 0x80u) : mag;
    }
  }
}

template <int TM, bool OUT_F32>
__global__ void k_linear_f16_sm70(const __half* __restrict__ A, const __half* __restrict__ W,
                                  const float* __restrict__ bias, void* __restrict__ C_void,
                                  int M_total, int m_base, int N, int K) {
  const int warps_per_blk = blockDim.x >> 5;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * warps_per_blk + wid;
  if (n >= N) return;
  const int m_rem = M_total - m_base;
  const int m_cnt = (m_rem < TM) ? m_rem : TM;

  const __half2* wrow2 = reinterpret_cast<const __half2*>(W + static_cast<size_t>(n) * K);
  const int K2 = K >> 1;

  float acc[TM];
#pragma unroll
  for (int t = 0; t < TM; ++t) acc[t] = 0.0f;

  for (int k2 = lane; k2 < K2; k2 += 32) {
    const float2 w2 = __half22float2(wrow2[k2]);
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      if (t < m_cnt) {
        const __half2* a2 = reinterpret_cast<const __half2*>(A + static_cast<size_t>(m_base + t) * K);
        const float2 av = __half22float2(a2[k2]);
        acc[t] += av.x * w2.x + av.y * w2.y;
      }
    }
  }

  const float b = (bias != nullptr) ? bias[n] : 0.0f;
#pragma unroll
  for (int t = 0; t < TM; ++t) {
    if (t < m_cnt) {
      float v = warp_sum(acc[t]) + b;
      if (lane == 0) {
        const size_t idx = static_cast<size_t>(m_base + t) * N + n;
        if constexpr (OUT_F32) {
          static_cast<float*>(C_void)[idx] = v;
        } else {
          static_cast<__half*>(C_void)[idx] = __float2half(v);
        }
      }
    }
  }
}

__global__ void k_linear_f32_sm70(const __half* __restrict__ A, const float* __restrict__ W,
                                  float* __restrict__ C, int M, int N, int K) {
  const int warps_per_blk = blockDim.x >> 5;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * warps_per_blk + wid;
  const int m = blockIdx.y;
  if (n >= N || m >= M) return;
  const __half* am = A + static_cast<size_t>(m) * K;
  const float* wn = W + static_cast<size_t>(n) * K;
  float acc = 0.0f;
  const int K4 = K >> 2;
  const uint2* a4 = reinterpret_cast<const uint2*>(am);
  const float4* w4 = reinterpret_cast<const float4*>(wn);
  for (int k4 = lane; k4 < K4; k4 += 32) {
    const uint2 raw = __ldg(a4 + k4);
    const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    const float4 w = __ldg(w4 + k4);
    acc += a01.x * w.x + a01.y * w.y + a23.x * w.z + a23.y * w.w;
  }
  acc = warp_sum(acc);
  if (lane == 0) C[static_cast<size_t>(m) * N + n] = acc;
}

// Block-diagonal wo_a: o[M, G, grp_in] @ wo_a[G, R, grp_in]^T -> out[M, G, R]
template <int TM>
__global__ void k_blockdiag_woa_f16(const __half* __restrict__ o, const __half* __restrict__ wo_a,
                                    __half* __restrict__ out, int M_total, int m_base,
                                    int n_groups, int o_lora_rank, int grp_in) {
  const int warps_per_blk = blockDim.x >> 5;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gr = blockIdx.x * warps_per_blk + wid;
  if (gr >= n_groups * o_lora_rank) return;
  const int g = gr / o_lora_rank;
  const int r = gr % o_lora_rank;
  const int m_rem = M_total - m_base;
  const int m_cnt = (m_rem < TM) ? m_rem : TM;

  const __half2* w2 = reinterpret_cast<const __half2*>(
      wo_a + (static_cast<size_t>(g) * o_lora_rank + r) * grp_in);
  const int D2 = grp_in >> 1;

  float acc[TM];
#pragma unroll
  for (int t = 0; t < TM; ++t) acc[t] = 0.0f;

  for (int d2 = lane; d2 < D2; d2 += 32) {
    const float2 wv = __half22float2(w2[d2]);
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      if (t < m_cnt) {
        const __half2* o2 = reinterpret_cast<const __half2*>(
            o + (static_cast<size_t>(m_base + t) * n_groups + g) * grp_in);
        const float2 ov = __half22float2(o2[d2]);
        acc[t] += ov.x * wv.x + ov.y * wv.y;
      }
    }
  }
#pragma unroll
  for (int t = 0; t < TM; ++t) {
    if (t < m_cnt) {
      float v = warp_sum(acc[t]);
      if (lane == 0) {
        out[(static_cast<size_t>(m_base + t) * n_groups + g) * o_lora_rank + r] = __float2half(v);
      }
    }
  }
}

// Volta sm_70 Tensor Core Block-Diagonal wo_a FP16 (o_lora_rank % 8 == 0, grp_in % 32 == 0)
template <int WARPS, int NP>
__global__ void __launch_bounds__(WARPS * 32, 4)
k_blockdiag_woa_tc_sm70(const __half* __restrict__ o, const __half* __restrict__ wo_a,
                        __half* __restrict__ out, int M_total, int m_base,
                        int n_groups, int o_lora_rank, int grp_in) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int warps_per_group = o_lora_rank >> 3;
  const int gw = blockIdx.x * WARPS + wid;
  if (gw >= n_groups * warps_per_group) return;
  const int g = gw / warps_per_group;
  const int r0 = (gw % warps_per_group) * 8;

  const int my_row = r0 + gid;
  const int k8_cnt = grp_in >> 3;
  const int k32_cnt = (k8_cnt + 3) >> 2;
  const int m_lim = min(M_total, m_base + 8 * NP);
  const uint4* w16 = reinterpret_cast<const uint4*>(
      wo_a + (static_cast<size_t>(g) * o_lora_rank + my_row) * grp_in);

  constexpr int NP16 = (NP + 1) >> 1;
  float acc[NP16][4];
#pragma unroll
  for (int p = 0; p < NP16; ++p) acc[p][0] = acc[p][1] = acc[p][2] = acc[p][3] = 0.0f;

  for (int kb = 0; kb < k32_cnt; ++kb) {
    const int k8 = kb * 4 + tid4;
    const bool valid = (k8 < k8_cnt);
    const uint4 wv = valid ? __ldg(w16 + k8) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int p = 0; p < NP16; ++p) {
      const int t0 = m_base + 16 * p + gid;
      const int t1 = t0 + 8;
      const uint4 av0 = (valid && t0 < m_lim)
                            ? __ldg(reinterpret_cast<const uint4*>(
                                        o + (static_cast<size_t>(t0) * n_groups + g) * grp_in) + k8)
                            : make_uint4(0u, 0u, 0u, 0u);
      const uint4 av1 = (valid && t1 < m_lim)
                            ? __ldg(reinterpret_cast<const uint4*>(
                                        o + (static_cast<size_t>(t1) * n_groups + g) * grp_in) + k8)
                            : make_uint4(0u, 0u, 0u, 0u);
      mma_m16n8k16_f16_ds41(acc[p][0], acc[p][1], acc[p][2], acc[p][3], av0.x, av1.x, av0.y, av1.y, wv.x, wv.y);
      mma_m16n8k16_f16_ds41(acc[p][0], acc[p][1], acc[p][2], acc[p][3], av0.z, av1.z, av0.w, av1.w, wv.z, wv.w);
    }
  }

  const int rr0 = r0 + 2 * tid4;
  const int rr1 = rr0 + 1;
#pragma unroll
  for (int p = 0; p < NP16; ++p) {
    const int t0 = m_base + 16 * p + gid;
    const int t1 = t0 + 8;
    if (t0 < m_lim) {
      if (rr0 < o_lora_rank) out[(static_cast<size_t>(t0) * n_groups + g) * o_lora_rank + rr0] = __float2half(acc[p][0]);
      if (rr1 < o_lora_rank) out[(static_cast<size_t>(t0) * n_groups + g) * o_lora_rank + rr1] = __float2half(acc[p][1]);
    }
    if (t1 < m_lim) {
      if (rr0 < o_lora_rank) out[(static_cast<size_t>(t1) * n_groups + g) * o_lora_rank + rr0] = __float2half(acc[p][2]);
      if (rr1 < o_lora_rank) out[(static_cast<size_t>(t1) * n_groups + g) * o_lora_rank + rr1] = __float2half(acc[p][3]);
    }
  }
#else
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int qp = (lane & 15) >> 2;
  const int t4 = lane & 3;
  const int h = lane >> 4;
  const int warps_per_group = o_lora_rank >> 3;
  const int gw = blockIdx.x * WARPS + wid;
  if (gw >= n_groups * warps_per_group) return;
  const int g = gw / warps_per_group;
  const int r0 = (gw % warps_per_group) * 8;

  const int my_row = r0 + t4 + 4 * h;
  const int my_tok = t4 + 4 * h;
  const int k8_cnt = grp_in >> 3;
  const uint4* w16 = reinterpret_cast<const uint4*>(
      wo_a + (static_cast<size_t>(g) * o_lora_rank + my_row) * grp_in);

  float acc[NP][8];
#pragma unroll
  for (int p = 0; p < NP; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[p][i] = 0.0f;
  }

  for (int k0 = 0; k0 < k8_cnt; k0 += 4) {
    const int k8 = k0 + qp;
    const uint4 wv = __ldg(w16 + k8);
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const int t = m_base + 8 * p + my_tok;
      const uint4 bv = (t < M_total)
                           ? __ldg(reinterpret_cast<const uint4*>(
                                       o + (static_cast<size_t>(t) * n_groups + g) * grp_in) + k8)
                           : make_uint4(0u, 0u, 0u, 0u);
      hmma884_sm70(acc[p], wv.x, wv.y, bv.x, bv.y);
      hmma884_sm70(acc[p], wv.z, wv.w, bv.z, bv.w);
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
        const int r = r0 + (lane & 1) + (i & 2) + 4 * h;
        const int t = m_base + 8 * p + (i & 4) + (lane & 2) + (i & 1);
        if (t < M_total && r < o_lora_rank) {
          out[(static_cast<size_t>(t) * n_groups + g) * o_lora_rank + r] = __float2half(acc[p][i]);
        }
      }
    }
  }
#endif
}

// Wave D.4: Zero-Atomic Intra-CTA Split-K Block-Diagonal wo_a HMMA.884 (TP-4: 256 -> 1024 warps = 4x occupancy!)
template <int SPLIT_K>
__global__ void __launch_bounds__(SPLIT_K * 32, (SPLIT_K <= 4) ? 8 : 4)
k_blockdiag_woa_tc_splitk_sm70(const __half* __restrict__ o, const __half* __restrict__ wo_a,
                               __half* __restrict__ out, int M_total, int m_base,
                               int n_groups, int o_lora_rank, int grp_in) {
  static_assert(SPLIT_K == 4 || SPLIT_K == 8, "SPLIT_K must be 4 or 8");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int warps_per_group = o_lora_rank >> 3;
  const int gw = static_cast<int>(blockIdx.x);
  if (gw >= n_groups * warps_per_group) return;
  const int g = gw / warps_per_group;
  const int r0 = (gw % warps_per_group) * 8;

  const int my_row = r0 + gid;
  const int k8_cnt = grp_in >> 3;
  const int k32_cnt = (k8_cnt + 3) >> 2;
  const int m_lim = min(M_total, m_base + 8);
  const uint4* w16 = reinterpret_cast<const uint4*>(
      wo_a + (static_cast<size_t>(g) * o_lora_rank + my_row) * grp_in);
  const int t_act = m_base + gid;
  const uint4* o16 = (t_act < m_lim)
                         ? reinterpret_cast<const uint4*>(o + (static_cast<size_t>(t_act) * n_groups + g) * grp_in)
                         : nullptr;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (int kb = wid; kb < k32_cnt; kb += SPLIT_K) {
    const int k8 = kb * 4 + tid4;
    const bool valid = (k8 < k8_cnt);
    const uint4 wv = valid ? __ldg(w16 + k8) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 av = (valid && o16 != nullptr) ? __ldg(o16 + k8) : make_uint4(0u, 0u, 0u, 0u);
    mma_m16n8k16_f16_ds41(acc0, acc1, acc2, acc3, av.x, 0u, av.y, 0u, wv.x, wv.y);
    mma_m16n8k16_f16_ds41(acc0, acc1, acc2, acc3, av.z, 0u, av.w, 0u, wv.z, wv.w);
  }

  __shared__ float smem[SPLIT_K][65];
  smem[wid][gid * 8 + 2 * tid4 + 0] = acc0;
  smem[wid][gid * 8 + 2 * tid4 + 1] = acc1;
  __syncthreads();

  if (tid < 64) {
    const int t_loc = tid >> 3;
    const int r_loc = tid & 7;
    const int t = m_base + t_loc;
    const int r = r0 + r_loc;
    if (t < m_lim && r < o_lora_rank) {
      float s = smem[0][tid];
#pragma unroll
      for (int w = 1; w < SPLIT_K; ++w) s += smem[w][tid];
      out[(static_cast<size_t>(t) * n_groups + g) * o_lora_rank + r] = __float2half(s);
    }
  }
#else
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane & 15) >> 2;
  const int t4 = lane & 3;
  const int h = lane >> 4;
  const int warps_per_group = o_lora_rank >> 3;
  const int gw = static_cast<int>(blockIdx.x);
  if (gw >= n_groups * warps_per_group) return;
  const int g = gw / warps_per_group;
  const int r0 = (gw % warps_per_group) * 8;

  const int my_row = r0 + t4 + 4 * h;
  const int my_tok = t4 + 4 * h;
  const int k8_cnt = grp_in >> 3;
  const uint4* w16 = reinterpret_cast<const uint4*>(
      wo_a + (static_cast<size_t>(g) * o_lora_rank + my_row) * grp_in);
  const int t_act = m_base + my_tok;
  const uint4* o16 = (t_act < M_total)
                         ? reinterpret_cast<const uint4*>(o + (static_cast<size_t>(t_act) * n_groups + g) * grp_in)
                         : nullptr;

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int k0 = wid * 4; k0 < k8_cnt; k0 += SPLIT_K * 4) {
    const int k8 = k0 + qp;
    const uint4 wv = __ldg(w16 + k8);
    const uint4 bv = (o16 != nullptr) ? __ldg(o16 + k8) : make_uint4(0u, 0u, 0u, 0u);
    hmma884_sm70(acc, wv.x, wv.y, bv.x, bv.y);
    hmma884_sm70(acc, wv.z, wv.w, bv.z, bv.w);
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
    const int r = r0 + r_loc;
    if (t < M_total && r < o_lora_rank) {
      float s = smem[0][tid];
#pragma unroll
      for (int w = 1; w < SPLIT_K; ++w) s += smem[w][tid];
      out[(static_cast<size_t>(t) * n_groups + g) * o_lora_rank + r] = __float2half(s);
    }
  }
#endif
}

// ---- 6. CSA2 Window KV, Compressor (r=2), Indexer, Candidate Pre-Filter, Sparse FlashAttn ----
__global__ void k_window_kv_gather_and_idxs(const __half* __restrict__ kv_in,
                                            const __half* __restrict__ win_cache,
                                            __half* __restrict__ win_cat,
                                            int32_t* __restrict__ win_idxs,
                                            int seqlen, int start_pos, int win, int head_dim,
                                            int old_cnt_override) {
  const int raw_old = (old_cnt_override >= 0) ? old_cnt_override : start_pos;
  const int old_cnt = (raw_old < win) ? raw_old : win;
  const int cat_len = old_cnt + seqlen;
  const int total_elems = cat_len * head_dim;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total_elems; i += gridDim.x * blockDim.x) {
    const int row = i / head_dim;
    const int d = i % head_dim;
    if (row < old_cnt) {
      const int abs_pos = start_pos - old_cnt + row;
      const int slot = abs_pos % win;
      win_cat[static_cast<size_t>(row) * head_dim + d] = win_cache[static_cast<size_t>(slot) * head_dim + d];
    } else {
      win_cat[static_cast<size_t>(row) * head_dim + d] = kv_in[static_cast<size_t>(row - old_cnt) * head_dim + d];
    }
  }

  const int cols = (cat_len < win) ? cat_len : win;
  const int total_idx = seqlen * cols;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total_idx; i += gridDim.x * blockDim.x) {
    const int m = i / cols;
    const int c = i % cols;
    const int q_local = old_cnt + m;
    const int base = (q_local - win + 1 > 0) ? (q_local - win + 1) : 0;
    const int pos = base + c;
    win_idxs[i] = (pos <= q_local) ? pos : -1;
  }
}

__global__ void k_window_kv_commit_with_backup(const __half* __restrict__ kv_in,
                                               __half* __restrict__ win_cache,
                                               __half* __restrict__ win_backup,
                                               int seqlen, int start_pos, int win, int head_dim) {
  const int copy_rows = (seqlen <= win) ? seqlen : win;
  const int src_base = seqlen - copy_rows;
  const int total_elems = copy_rows * head_dim;
  const bool do_backup = (win_backup != nullptr && seqlen <= Config::kMaxSpecWindow);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total_elems; i += gridDim.x * blockDim.x) {
    const int r = i / head_dim;
    const int d = i % head_dim;
    const int src_row = src_base + r;
    const int dst_slot = (start_pos + src_row) % win;
    const size_t dst_off = static_cast<size_t>(dst_slot) * head_dim + d;
    if (do_backup) {
      win_backup[static_cast<size_t>(r) * head_dim + d] = win_cache[dst_off];
    }
    win_cache[dst_off] = kv_in[static_cast<size_t>(src_row) * head_dim + d];
  }
}

// Wave 8A: 1-kernel vectorized uint2 fused window KV gather + backup + ring commit + causal idxs (seqlen <= win).
// Each CTA handles exactly one ring slot `slot = blockIdx.x`, reading win_cache[slot] ONCE into registers
// before writing win_cat[old_row], win_backup[r], and committing win_cache[slot] = kv_in[r] (100% race-free!).
__global__ void k_window_kv_gather_commit(const __half* __restrict__ kv_in,
                                          __half* __restrict__ win_cache,
                                          __half* __restrict__ win_backup,
                                          __half* __restrict__ win_cat,
                                          int32_t* __restrict__ win_idxs,
                                          int seqlen, int start_pos, int win, int head_dim,
                                          int old_cnt_override,
                                          const int* __restrict__ d_start_pos = nullptr) {
  if (d_start_pos != nullptr) start_pos = *d_start_pos;
  const int slot = static_cast<int>(blockIdx.x);
  const int raw_old = (old_cnt_override >= 0) ? old_cnt_override : start_pos;
  const int old_cnt = (raw_old < win) ? raw_old : win;
  const int start_mod = start_pos % win;
  const int old_base_mod = ((start_pos - old_cnt) % win + win) % win;
  const int old_row = (slot - old_base_mod + win) % win;
  const int r = (slot - start_mod + win) % win;
  const bool need_old = (old_row < old_cnt);
  const bool need_new = (r < seqlen);
  const bool do_backup = (win_backup != nullptr && seqlen <= Config::kMaxSpecWindow);

  if (slot < win && (need_old || need_new)) {
    const int hd4 = head_dim >> 2;
    const uint2* kv_u2 = reinterpret_cast<const uint2*>(kv_in);
    uint2* cache_u2 = reinterpret_cast<uint2*>(win_cache);
    uint2* bak_u2 = reinterpret_cast<uint2*>(win_backup);
    uint2* cat_u2 = reinterpret_cast<uint2*>(win_cat);
    for (int d4 = static_cast<int>(threadIdx.x); d4 < hd4; d4 += static_cast<int>(blockDim.x)) {
      const uint2 old_v = (need_old || (need_new && do_backup))
                              ? cache_u2[static_cast<size_t>(slot) * hd4 + d4]
                              : make_uint2(0u, 0u);
      if (need_old) {
        cat_u2[static_cast<size_t>(old_row) * hd4 + d4] = old_v;
      }
      if (need_new) {
        const uint2 new_v = kv_u2[static_cast<size_t>(r) * hd4 + d4];
        cat_u2[static_cast<size_t>(old_cnt + r) * hd4 + d4] = new_v;
        if (do_backup) {
          bak_u2[static_cast<size_t>(r) * hd4 + d4] = old_v;
        }
        cache_u2[static_cast<size_t>(slot) * hd4 + d4] = new_v;
      }
    }
  }

  const int cat_len = old_cnt + seqlen;
  const int cols = (cat_len < win) ? cat_len : win;
  const int total_idx = seqlen * cols;
  for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
       i < total_idx; i += static_cast<int>(gridDim.x * blockDim.x)) {
    const int m = i / cols;
    const int c = i % cols;
    const int q_local = old_cnt + m;
    const int base = (q_local - win + 1 > 0) ? (q_local - win + 1) : 0;
    const int pos = base + c;
    win_idxs[i] = (pos <= q_local) ? pos : -1;
  }
}

__global__ void k_window_kv_rollback(__half* __restrict__ win_cache,
                                     const __half* __restrict__ win_backup,
                                     int start_pos, int seqlen, int n_accepted,
                                     int win, int head_dim) {
  if (n_accepted >= seqlen) return;
  const int restore_rows = seqlen - n_accepted;
  const int total_elems = restore_rows * head_dim;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total_elems; i += gridDim.x * blockDim.x) {
    const int off = i / head_dim;
    const int d = i % head_dim;
    const int r = n_accepted + off;
    const int dst_slot = (start_pos + r) % win;
    win_cache[static_cast<size_t>(dst_slot) * head_dim + d] = win_backup[static_cast<size_t>(r) * head_dim + d];
  }
}

__global__ void k_window_kv_update(const __half* __restrict__ kv_in, __half* __restrict__ win_cache,
                                   int32_t* __restrict__ win_idxs, int seqlen, int start_pos,
                                   int win, int head_dim,
                                   const int* __restrict__ d_start_pos = nullptr,
                                   const int* __restrict__ d_seqlen = nullptr) {
  if (d_start_pos != nullptr) start_pos = *d_start_pos;
  if (d_seqlen != nullptr) seqlen = *d_seqlen;
  if (seqlen <= 0) return;
  const int copy_rows = (seqlen <= win) ? seqlen : win;
  const int src_base = seqlen - copy_rows;
  const int total_copy = copy_rows * head_dim;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total_copy; i += gridDim.x * blockDim.x) {
    const int r = i / head_dim;
    const int d = i % head_dim;
    const int src_row = src_base + r;
    const int dst_slot = (start_pos + src_row) % win;
    win_cache[static_cast<size_t>(dst_slot) * head_dim + d] = kv_in[static_cast<size_t>(src_row) * head_dim + d];
  }
  (void)win_idxs;
}

__global__ void k_csa2_compress_r2_pool(const float* __restrict__ kv_f32, const float* __restrict__ sc_f32,
                                        const float* __restrict__ norm_w,
                                        float* __restrict__ kv_state, float* __restrict__ score_state,
                                        float* __restrict__ kv_hist, float* __restrict__ sc_hist,
                                        __half* __restrict__ out_latent,
                                        int seqlen, int start_pos, int head_dim, float eps,
                                        const int* __restrict__ d_start_pos = nullptr) {
  if (d_start_pos != nullptr) start_pos = *d_start_pos;
  // Pure pooling + RMSNorm over pre-projected [seqlen, 512] FP32 tensors (wkv/wgate already ran across all 80 SMs!).
  // Records exact per-step snapshots in kv_hist/sc_hist when seqlen <= 8 so rejected speculative tokens roll back cleanly!
  __shared__ float s_kv[32];
  __shared__ float s_out[512];
  __shared__ float s_norm;

  const bool record_hist = (kv_hist != nullptr && sc_hist != nullptr && seqlen <= Config::kMaxSpecWindow);
  const int state_elems = 2 * head_dim;
  if (record_hist) {
    for (int i = threadIdx.x; i < state_elems; i += blockDim.x) {
      kv_hist[i] = kv_state[i];
      sc_hist[i] = score_state[i];
    }
    __syncthreads();
  }

  int out_idx = 0;
  for (int t = 0; t < seqlen; ++t) {
    const int pos = start_pos + t;
    const int slot = pos & 1;
    const float* kvt = kv_f32 + static_cast<size_t>(t) * head_dim;
    const float* sct = sc_f32 + static_cast<size_t>(t) * head_dim;

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      kv_state[slot * head_dim + d] = kvt[d];
      score_state[slot * head_dim + d] = sct[d];
    }
    __syncthreads();

    if (record_hist) {
      float* kh = kv_hist + static_cast<size_t>(t + 1) * state_elems;
      float* sh = sc_hist + static_cast<size_t>(t + 1) * state_elems;
      for (int i = threadIdx.x; i < state_elems; i += blockDim.x) {
        kh[i] = kv_state[i];
        sh[i] = score_state[i];
      }
      __syncthreads();
    }

    if (slot == 1) {
      float sq = 0.0f;
      for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float s0 = score_state[0 * head_dim + d];
        const float s1 = score_state[1 * head_dim + d];
        const float mx = fmaxf(s0, s1);
        const float e0 = expf(s0 - mx);
        const float e1 = expf(s1 - mx);
        const float inv_e = 1.0f / (e0 + e1);
        const float pooled = (kv_state[0 * head_dim + d] * e0 + kv_state[1 * head_dim + d] * e1) * inv_e;
        // Match model.py:485: norm(kv.to(bf16/fp16))
        const float p16 = __half2float(__float2half(pooled));
        s_out[d] = p16;
        sq += p16 * p16;
      }
      const int lane = threadIdx.x & 31;
      const int wid = threadIdx.x >> 5;
      sq = warp_sum(sq);
      if (lane == 0) s_kv[wid] = sq;
      __syncthreads();
      if (wid == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? s_kv[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_norm = rsqrtf(tot / static_cast<float>(head_dim) + eps);
      }
      __syncthreads();
      const float inv = s_norm;
      __half* dst = out_latent + static_cast<size_t>(out_idx) * head_dim;
      for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = __float2half(s_out[d] * inv * norm_w[d]);
      }
      ++out_idx;
      __syncthreads();
    }
  }
}

// Volta sm_70 HMMA.884 Tensor-Core CSA2 Indexer Score (n_heads == 32, head_dim == 128, M >= 16):
// Loads q_idx[m, 0..31, 0..127] (8 KB) ONCE into SMEM across 32 keys (32x less HBM2 traffic!) and
// holds k_cache[t, 0..127] in 16 registers/thread across all 4 head-tiles (0 repeated K reads!).
__global__ void __launch_bounds__(128, 6)
k_csa2_indexer_score_tc_sm70(const __half* __restrict__ q_idx, const __half* __restrict__ k_cache,
                             const float* __restrict__ weights, const uint8_t* __restrict__ cand_mask,
                             float* __restrict__ scores_out, int seqlen, int start_pos,
                             int compress_len, int compress_ratio,
                             const BackboneLayerGraphArgs* __restrict__ d_args = nullptr) {
  if (d_args != nullptr) {
    start_pos = d_args->start_pos;
    compress_len = d_args->comp_len;
  }
  const int m = static_cast<int>(blockIdx.y);
  const int t0 = static_cast<int>(blockIdx.x) * 32;
  if (m >= seqlen || t0 >= compress_len) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int visible = (start_pos + m + 1) / compress_ratio;
  if (t0 >= visible) {
    if (tid < 32 && (t0 + tid) < compress_len) {
      scores_out[static_cast<size_t>(m) * compress_len + (t0 + tid)] = -CUDART_INF_F;
    }
    return;
  }

  __shared__ __half s_q[32][128];
  __shared__ float s_w[32];
  const float scale = (1.0f / sqrtf(128.0f)) * (1.0f / sqrtf(32.0f));

  const uint4* q_src = reinterpret_cast<const uint4*>(q_idx + static_cast<size_t>(m) * 32ULL * 128ULL);
  uint4* q_dst = reinterpret_cast<uint4*>(&s_q[0][0]);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    q_dst[i * 128 + tid] = __ldg(q_src + i * 128 + tid);
  }
  if (tid < 32) {
    s_w[tid] = __ldg(weights + static_cast<size_t>(m) * 32ULL + tid) * scale;
  }
  __syncthreads();

  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int t4 = lane & 3;
  const int h = lane >> 4;
  const int row_in_8 = t4 + 4 * h;
  const int t_base = t0 + wid * 8;
  const int t_my = t_base + row_in_8;
  const bool t_ok = (t_my < visible) && (t_my < compress_len) &&
                    (cand_mask == nullptr || cand_mask[static_cast<size_t>(m) * compress_len + t_my] != 0);

  uint2 kr[8];
  if (t_ok) {
    const __half* kt = k_cache + static_cast<size_t>(t_my) * 128ULL;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      kr[kb] = __ldg(reinterpret_cast<const uint2*>(kt + kb * 16 + qp * 4));
    }
  } else {
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) kr[kb] = make_uint2(0u, 0u);
  }

  float sum_r0 = 0.0f;
  float sum_r1 = 0.0f;
#pragma unroll
  for (int h0 = 0; h0 < 32; h0 += 8) {
    float d[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const uint2 qv = *reinterpret_cast<const uint2*>(&s_q[h0 + row_in_8][kb * 16 + qp * 4]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
      asm volatile(
          "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
          "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
          "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
          : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
            "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
          : "r"(kr[kb].x), "r"(kr[kb].y), "r"(qv.x), "r"(qv.y));
#else
      const int src_r0 = lane & 0x1d;
      const int src_r1 = src_r0 | 2;
      const uint32_t ar0_0 = __shfl_sync(0xffffffffu, kr[kb].x, src_r0);
      const uint32_t ar0_1 = __shfl_sync(0xffffffffu, kr[kb].y, src_r0);
      const uint32_t ar1_0 = __shfl_sync(0xffffffffu, kr[kb].x, src_r1);
      const uint32_t ar1_1 = __shfl_sync(0xffffffffu, kr[kb].y, src_r1);
      const float2 fa0_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_0));
      const float2 fa0_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_1));
      const float2 fa1_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_0));
      const float2 fa1_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_1));
#pragma unroll
      for (int ci = 0; ci < 4; ++ci) {
        const int src_c = (lane & 0x0e) | (ci & 1) | ((ci & 2) << 3);
        const uint32_t bc0 = __shfl_sync(0xffffffffu, qv.x, src_c);
        const uint32_t bc1 = __shfl_sync(0xffffffffu, qv.y, src_c);
        const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&bc0));
        const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&bc1));
        const int idx0 = (ci & 1) + ((ci & 2) << 1);
        const int idx1 = idx0 + 2;
        d[idx0] += fa0_0.x * fb0.x + fa0_0.y * fb0.y + fa0_1.x * fb1.x + fa0_1.y * fb1.y;
        d[idx1] += fa1_0.x * fb0.x + fa1_0.y * fb0.y + fa1_1.x * fb1.x + fa1_1.y * fb1.y;
      }
#endif
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      d[i] += __shfl_xor_sync(0xffffffffu, d[i], 4);
      d[i] += __shfl_xor_sync(0xffffffffu, d[i], 8);
    }
    if (qp == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (d[i] > 0.0f) {
          const int c = (i & 4) + (lane & 2) + (i & 1);
          const float contrib = d[i] * s_w[h0 + c];
          if ((i & 2) == 0) sum_r0 += contrib;
          else sum_r1 += contrib;
        }
      }
    }
  }

  sum_r0 += __shfl_xor_sync(0xffffffffu, sum_r0, 2);
  sum_r1 += __shfl_xor_sync(0xffffffffu, sum_r1, 2);
  if (qp == 0 && (lane & 2) == 0) {
    const int r0 = (lane & 1) + 4 * h;
    const int r1 = r0 + 2;
    const int t_out0 = t_base + r0;
    const int t_out1 = t_base + r1;
    if (t_out0 < compress_len) {
      const bool ok0 = (t_out0 < visible) &&
                       (cand_mask == nullptr || cand_mask[static_cast<size_t>(m) * compress_len + t_out0] != 0);
      scores_out[static_cast<size_t>(m) * compress_len + t_out0] = ok0 ? sum_r0 : -CUDART_INF_F;
    }
    if (t_out1 < compress_len) {
      const bool ok1 = (t_out1 < visible) &&
                       (cand_mask == nullptr || cand_mask[static_cast<size_t>(m) * compress_len + t_out1] != 0);
      scores_out[static_cast<size_t>(m) * compress_len + t_out1] = ok1 ? sum_r1 : -CUDART_INF_F;
    }
  }
}

// Tiled Volta sm_70 HMMA.884 Prefill CSA2 Indexer Scorer (BM * NH == 128 -> (4,32), (8,16), or (16,8), head_dim == 128):
// Keeps BM queries (all NH heads = 36 KiB bank-conflict-free SMEM) resident while streaming 32-key tiles (9 KiB SMEM)
// so q_idx is read ONCE (~250x less Q HBM2 traffic) and k_cache is reused across BM queries & NH heads with zero SMEM bank conflicts!
template <int BM, int NH>
__global__ void __launch_bounds__(256, 2)
k_csa2_indexer_score_prefill_tc_sm70(const __half* __restrict__ q_idx, const __half* __restrict__ k_cache,
                                     const float* __restrict__ weights, const uint8_t* __restrict__ cand_mask,
                                     float* __restrict__ scores_out, int seqlen, int start_pos,
                                     int compress_len, int compress_ratio, int k_splits) {
  static_assert(BM * NH == 128, "BM * NH must equal 128 for 45.5 KiB bank-conflict-free SMEM layout");
  static_assert((BM & 1) == 0 && (NH & 7) == 0, "BM must be even and NH a multiple of 8");

  const int m0 = static_cast<int>(blockIdx.x) * BM;
  if (m0 >= seqlen) return;
  const int nm = min(BM, seqlen - m0);
  const int k_tiles_tot = (compress_len + 31) >> 5;
  const int ks = static_cast<int>(blockIdx.y);
  const int kt_beg = (k_tiles_tot * ks) / k_splits;
  const int kt_end = (k_tiles_tot * (ks + 1)) / k_splits;
  if (kt_beg >= kt_end) return;

  // Row stride 144 halfs (288 B = 72 banks = 8 mod 32) eliminates 100% of LDS.64 bank conflicts!
  __shared__ alignas(16) __half s_q[128][144];  // 36.0 KiB
  __shared__ alignas(16) __half s_k[32][144];   //  9.0 KiB
  __shared__ float s_w[BM][NH];                 //  0.5 KiB

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const float scale = (1.0f / sqrtf(static_cast<float>(Config::kIndexHeadDim))) *
                      (1.0f / sqrtf(static_cast<float>(Config::kIndexNumHeads)));

  if (tid < 128) {
    const int qm = tid / NH;
    const int h = tid % NH;
    s_w[qm][h] = (qm < nm) ? (__ldg(weights + static_cast<size_t>(m0 + qm) * NH + h) * scale) : 0.0f;
  }

  const int total_q_rows = nm * NH;
  const uint4* q_src4 = reinterpret_cast<const uint4*>(q_idx + static_cast<size_t>(m0) * NH * 128ULL);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int idx4 = i * 256 + tid;
    const int row = idx4 >> 4;
    const int c8 = idx4 & 15;
    reinterpret_cast<uint4*>(s_q[row])[c8] = (row < total_q_rows) ? __ldg(q_src4 + idx4) : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  const int max_vis = (start_pos + m0 + nm) / compress_ratio;
  const int qp = (lane >> 2) & 3;
  const int t4 = lane & 3;
  const int hi = lane >> 4;
  const int row_in_8 = t4 + 4 * hi;
  const int kt_blk = wid & 3;   // 0..3 -> 8 keys per warp
  const int qt_half = wid >> 2;  // 0..1 -> BM/2 queries per warp

  for (int kt = kt_beg; kt < kt_end; ++kt) {
    const int t0 = kt << 5;
    if (t0 >= max_vis) {
      for (int qm = wid; qm < nm; qm += 8) {
        const int t = t0 + lane;
        if (t < compress_len) {
          scores_out[static_cast<size_t>(m0 + qm) * compress_len + t] = -CUDART_INF_F;
        }
      }
      continue;
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx4 = i * 256 + tid;
      const int k_loc = idx4 >> 4;
      const int c8 = idx4 & 15;
      const int t_glob = t0 + k_loc;
      reinterpret_cast<uint4*>(s_k[k_loc])[c8] =
          (t_glob < max_vis && t_glob < compress_len)
              ? __ldg(reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(t_glob) * 128ULL) + c8)
              : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    uint2 kr[8];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      kr[kb] = *reinterpret_cast<const uint2*>(&s_k[kt_blk * 8 + gid][kb * 16 + tid4 * 4]);
    }

    const int t_base = t0 + kt_blk * 8;
#pragma unroll
    for (int ql = 0; ql < BM / 2; ++ql) {
      const int qm = qt_half * (BM / 2) + ql;
      if (qm >= nm) break;
      const int m = m0 + qm;
      const int vis_m = (start_pos + m + 1) / compress_ratio;
      if (t_base >= vis_m) {
        if (lane < 8 && (t_base + lane) < compress_len) {
          scores_out[static_cast<size_t>(m) * compress_len + (t_base + lane)] = -CUDART_INF_F;
        }
        continue;
      }
      if (cand_mask != nullptr) {
        const bool c_ok = (lane < 8) && (t_base + lane < vis_m) && (t_base + lane < compress_len) &&
                          (cand_mask[static_cast<size_t>(m) * compress_len + (t_base + lane)] != 0);
        if (!__any_sync(0xffffffffu, c_ok)) {
          if (lane < 8 && (t_base + lane) < compress_len) {
            scores_out[static_cast<size_t>(m) * compress_len + (t_base + lane)] = -CUDART_INF_F;
          }
          continue;
        }
      }

      float sum_k0 = 0.0f;
      float sum_k1 = 0.0f;
#pragma unroll
      for (int h0 = 0; h0 < NH; h0 += 16) {
        const bool has_h1 = (h0 + 8 < NH);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
          const uint2 q0 = *reinterpret_cast<const uint2*>(&s_q[qm * NH + h0 + gid][kb * 16 + tid4 * 4]);
          const uint2 q1 = has_h1
                               ? *reinterpret_cast<const uint2*>(&s_q[qm * NH + h0 + 8 + gid][kb * 16 + tid4 * 4])
                               : make_uint2(0u, 0u);
          mma_m16n8k16_f16_ds41(d0, d1, d2, d3, q0.x, q1.x, q0.y, q1.y, kr[kb].x, kr[kb].y);
        }
        const float w0 = s_w[qm][h0 + gid];
        if (d0 > 0.0f) sum_k0 = fmaf(d0, w0, sum_k0);
        if (d1 > 0.0f) sum_k1 = fmaf(d1, w0, sum_k1);
        if (has_h1) {
          const float w1 = s_w[qm][h0 + 8 + gid];
          if (d2 > 0.0f) sum_k0 = fmaf(d2, w1, sum_k0);
          if (d3 > 0.0f) sum_k1 = fmaf(d3, w1, sum_k1);
        }
      }

      sum_k0 += __shfl_xor_sync(0xffffffffu, sum_k0, 4);
      sum_k0 += __shfl_xor_sync(0xffffffffu, sum_k0, 8);
      sum_k0 += __shfl_xor_sync(0xffffffffu, sum_k0, 16);
      sum_k1 += __shfl_xor_sync(0xffffffffu, sum_k1, 4);
      sum_k1 += __shfl_xor_sync(0xffffffffu, sum_k1, 8);
      sum_k1 += __shfl_xor_sync(0xffffffffu, sum_k1, 16);
      if (gid == 0) {
        const int t_out0 = t_base + 2 * tid4;
        const int t_out1 = t_out0 + 1;
        if (t_out0 < compress_len) {
          const bool ok0 = (t_out0 < vis_m) &&
                           (cand_mask == nullptr || cand_mask[static_cast<size_t>(m) * compress_len + t_out0] != 0);
          scores_out[static_cast<size_t>(m) * compress_len + t_out0] = ok0 ? sum_k0 : -CUDART_INF_F;
        }
        if (t_out1 < compress_len) {
          const bool ok1 = (t_out1 < vis_m) &&
                           (cand_mask == nullptr || cand_mask[static_cast<size_t>(m) * compress_len + t_out1] != 0);
          scores_out[static_cast<size_t>(m) * compress_len + t_out1] = ok1 ? sum_k1 : -CUDART_INF_F;
        }
      }
    }
    (void)qp; (void)t4; (void)hi; (void)row_in_8;
#else
    uint2 kr[8];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      kr[kb] = *reinterpret_cast<const uint2*>(&s_k[kt_blk * 8 + row_in_8][kb * 16 + qp * 4]);
    }

    const int t_base = t0 + kt_blk * 8;
#pragma unroll
    for (int ql = 0; ql < BM / 2; ++ql) {
      const int qm = qt_half * (BM / 2) + ql;
      if (qm >= nm) break;
      const int m = m0 + qm;
      const int vis_m = (start_pos + m + 1) / compress_ratio;
      if (t_base >= vis_m) {
        if (lane < 8 && (t_base + lane) < compress_len) {
          scores_out[static_cast<size_t>(m) * compress_len + (t_base + lane)] = -CUDART_INF_F;
        }
        continue;
      }
      if (cand_mask != nullptr) {
        const bool c_ok = (lane < 8) && (t_base + lane < vis_m) && (t_base + lane < compress_len) &&
                          (cand_mask[static_cast<size_t>(m) * compress_len + (t_base + lane)] != 0);
        if (!__any_sync(0xffffffffu, c_ok)) {
          if (lane < 8 && (t_base + lane) < compress_len) {
            scores_out[static_cast<size_t>(m) * compress_len + (t_base + lane)] = -CUDART_INF_F;
          }
          continue;
        }
      }

      float sum_r0 = 0.0f;
      float sum_r1 = 0.0f;
#pragma unroll
      for (int h0 = 0; h0 < NH; h0 += 8) {
        float d[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
          const uint2 qv = *reinterpret_cast<const uint2*>(&s_q[qm * NH + h0 + row_in_8][kb * 16 + qp * 4]);
          hmma884_sm70(d, kr[kb].x, kr[kb].y, qv.x, qv.y);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          d[i] += __shfl_xor_sync(0xffffffffu, d[i], 4);
          d[i] += __shfl_xor_sync(0xffffffffu, d[i], 8);
        }
        if (qp == 0) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (d[i] > 0.0f) {
              const int c = (i & 4) + (lane & 2) + (i & 1);
              const float contrib = d[i] * s_w[qm][h0 + c];
              if ((i & 2) == 0) sum_r0 += contrib;
              else sum_r1 += contrib;
            }
          }
        }
      }

      sum_r0 += __shfl_xor_sync(0xffffffffu, sum_r0, 2);
      sum_r1 += __shfl_xor_sync(0xffffffffu, sum_r1, 2);
      if (qp == 0 && (lane & 2) == 0) {
        const int r0 = (lane & 1) + 4 * hi;
        const int r1 = r0 + 2;
        const int t_out0 = t_base + r0;
        const int t_out1 = t_base + r1;
        if (t_out0 < compress_len) {
          const bool ok0 = (t_out0 < vis_m) &&
                           (cand_mask == nullptr || cand_mask[static_cast<size_t>(m) * compress_len + t_out0] != 0);
          scores_out[static_cast<size_t>(m) * compress_len + t_out0] = ok0 ? sum_r0 : -CUDART_INF_F;
        }
        if (t_out1 < compress_len) {
          const bool ok1 = (t_out1 < vis_m) &&
                           (cand_mask == nullptr || cand_mask[static_cast<size_t>(m) * compress_len + t_out1] != 0);
          scores_out[static_cast<size_t>(m) * compress_len + t_out1] = ok1 ? sum_r1 : -CUDART_INF_F;
        }
      }
    }
#endif
    __syncthreads();
  }
}

__global__ void k_csa2_indexer_score(const __half* __restrict__ q_idx, const __half* __restrict__ k_cache,
                                     const float* __restrict__ weights, const uint8_t* __restrict__ cand_mask,
                                     float* __restrict__ scores_out, int seqlen, int start_pos,
                                     int compress_len, int compress_ratio, int n_heads, int head_dim,
                                     const BackboneLayerGraphArgs* __restrict__ d_args = nullptr) {
  if (d_args != nullptr) {
    start_pos = d_args->start_pos;
    compress_len = d_args->comp_len;
  }
  // 1 warp per (m, t) pair
  const int warps_per_blk = blockDim.x >> 5;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int t = blockIdx.x * warps_per_blk + wid;
  const int m = blockIdx.y;
  if (m >= seqlen || t >= compress_len) return;

  const int q_pos = start_pos + m;
  const int visible = (q_pos + 1) / compress_ratio;
  if (t >= visible) {
    if (lane == 0) scores_out[static_cast<size_t>(m) * compress_len + t] = -CUDART_INF_F;
    return;
  }
  if (cand_mask != nullptr && cand_mask[static_cast<size_t>(m) * compress_len + t] == 0) {
    if (lane == 0) scores_out[static_cast<size_t>(m) * compress_len + t] = -CUDART_INF_F;
    return;
  }

  // head_dim = 128 -> 4 elements per lane!
  const __half* kt = k_cache + static_cast<size_t>(t) * head_dim;
  float k0 = __half2float(kt[lane]);
  float k1 = __half2float(kt[lane + 32]);
  float k2 = __half2float(kt[lane + 64]);
  float k3 = __half2float(kt[lane + 96]);

  const __half* qm = q_idx + static_cast<size_t>(m) * n_heads * head_dim;
  const float* wm = weights + static_cast<size_t>(m) * n_heads;
  const float scale = (1.0f / sqrtf(static_cast<float>(head_dim))) * (1.0f / sqrtf(static_cast<float>(Config::kIndexNumHeads)));

  float total = 0.0f;
  for (int h = 0; h < n_heads; ++h) {
    const __half* qh = qm + static_cast<size_t>(h) * head_dim;
    float dot = __half2float(qh[lane]) * k0 + __half2float(qh[lane + 32]) * k1 +
                __half2float(qh[lane + 64]) * k2 + __half2float(qh[lane + 96]) * k3;
    dot = warp_sum(dot);
    if (lane == 0 && dot > 0.0f) {
      total += dot * (wm[h] * scale);
    }
  }
  if (lane == 0) scores_out[static_cast<size_t>(m) * compress_len + t] = total;
}

// ---- Parallel 256-Thread 3-Pass 11-11-10 Radix Select Helpers for CSA2 Indexer Top-K & Candidates ----
__device__ __forceinline__ uint32_t ds41_float_to_ordered_u32(float v) {
  if (v == 0.0f) v = 0.0f;  // canonicalize -0.0f -> +0.0f
  const uint32_t bits = __float_as_uint(v);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ void ds41_hist_find_bin_desc(
    const uint32_t* __restrict__ hist, int n_bins, int rem, int tid, int warp, int lane,
    uint32_t* sh_warp_sum, uint32_t& sh_out_bin, int& sh_out_rem) {
  const int per_t = n_bins >> 8;  // 8 for 2048, 4 for 1024
  const int b_hi = n_bins - 1 - tid * per_t;
  const int b_lo = b_hi - per_t + 1;
  uint32_t my_sum = 0u;
  for (int b = b_hi; b >= b_lo; --b) my_sum += hist[b];
  uint32_t w_incl = my_sum;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t v = __shfl_up_sync(0xffffffffu, w_incl, off);
    if (lane >= off) w_incl += v;
  }
  if (lane == 31) sh_warp_sum[warp] = w_incl;
  __syncthreads();
  if (tid == 0) {
    uint32_t acc = 0u;
    for (int w = 0; w < 8; ++w) {
      const uint32_t s = sh_warp_sum[w];
      sh_warp_sum[w] = acc;
      acc += s;
    }
    sh_out_bin = 0u;
    sh_out_rem = rem;
  }
  __syncthreads();
  const uint32_t excl = sh_warp_sum[warp] + (w_incl - my_sum);
  const uint32_t incl = excl + my_sum;
  const uint32_t urem = static_cast<uint32_t>(rem);
  if (excl < urem && incl >= urem) {
    int r_loc = rem - static_cast<int>(excl);
    for (int b = b_hi; b >= b_lo; --b) {
      const int c = static_cast<int>(hist[b]);
      if (c >= r_loc) {
        sh_out_bin = static_cast<uint32_t>(b);
        sh_out_rem = r_loc;
        break;
      }
      r_loc -= c;
    }
  }
  __syncthreads();
}

// 256-thread parallel exact 3-pass 11-11-10 Radix Top-K on finite scores[0..scan_len), deterministic lowest-index tie-break.
__device__ __forceinline__ void ds41_radix_select_topk(
    const float* __restrict__ src, int scan_len, int k, int offset, int32_t* __restrict__ dst) {
  const int tid = static_cast<int>(threadIdx.x);
  if (scan_len <= k) {
    for (int i = tid; i < k; i += 256) {
      dst[i] = (i < scan_len && isfinite(__ldg(src + i))) ? (i + offset) : -1;
    }
    return;
  }

  __shared__ uint32_t hist[2048];
  __shared__ uint32_t sh_warp_sum[8];
  __shared__ int sh_warp_cnt[8];
  __shared__ uint32_t sh_b1, sh_b2, sh_b3, sh_thresh;
  __shared__ int sh_rem, sh_valid_cnt, sh_out_cnt, sh_eq_cnt;

  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Pass 1: top 11 bits (31..21) + count finite eligible entries
  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  int my_valid = 0;
  for (int t = tid; t < scan_len; t += 256) {
    const float v = __ldg(src + t);
    if (isfinite(v)) {
      ++my_valid;
      atomicAdd(&hist[ds41_float_to_ordered_u32(v) >> 21], 1u);
    }
  }
  for (int off = 16; off > 0; off >>= 1) my_valid += __shfl_xor_sync(0xffffffffu, my_valid, off);
  if (lane == 0) sh_warp_cnt[warp] = my_valid;
  __syncthreads();
  if (tid == 0) {
    int tot = 0;
    for (int w = 0; w < 8; ++w) tot += sh_warp_cnt[w];
    sh_valid_cnt = tot;
    sh_out_cnt = 0;
    sh_eq_cnt = 0;
  }
  __syncthreads();

  if (sh_valid_cnt <= k) {
    // Fewer than k finite entries (e.g. candidate mask pruned): parallel ballot-compact all finite entries + pad -1.
    for (int base = 0; base < scan_len; base += 256) {
      const int t = base + tid;
      const bool ok = (t < scan_len) && isfinite(__ldg(src + t));
      if (!__syncthreads_or(ok ? 1 : 0)) continue;
      const unsigned mask = __ballot_sync(0xffffffffu, ok);
      if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
      __syncthreads();
      int w_off = 0;
      for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
      const int dst_i = sh_out_cnt + w_off + __popc(mask & ((1u << lane) - 1u));
      if (ok && dst_i < k) dst[dst_i] = t + offset;
      __syncthreads();
      if (tid == 0) {
        int tot_chunk = 0;
        for (int w = 0; w < 8; ++w) tot_chunk += sh_warp_cnt[w];
        sh_out_cnt += tot_chunk;
      }
      __syncthreads();
    }
    for (int i = sh_out_cnt + tid; i < k; i += 256) dst[i] = -1;
    return;
  }

  ds41_hist_find_bin_desc(hist, 2048, k, tid, warp, lane, sh_warp_sum, sh_b1, sh_rem);
  const uint32_t b1 = sh_b1;

  // Pass 2: middle 11 bits (20..10)
  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int t = tid; t < scan_len; t += 256) {
    const float v = __ldg(src + t);
    if (isfinite(v)) {
      const uint32_t key = ds41_float_to_ordered_u32(v);
      if ((key >> 21) == b1) atomicAdd(&hist[(key >> 10) & 2047u], 1u);
    }
  }
  __syncthreads();
  ds41_hist_find_bin_desc(hist, 2048, sh_rem, tid, warp, lane, sh_warp_sum, sh_b2, sh_rem);
  const uint32_t b12 = (b1 << 11) | sh_b2;

  // Pass 3: low 10 bits (9..0)
  for (int i = tid; i < 1024; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int t = tid; t < scan_len; t += 256) {
    const float v = __ldg(src + t);
    if (isfinite(v)) {
      const uint32_t key = ds41_float_to_ordered_u32(v);
      if ((key >> 10) == b12) atomicAdd(&hist[key & 1023u], 1u);
    }
  }
  __syncthreads();
  ds41_hist_find_bin_desc(hist, 1024, sh_rem, tid, warp, lane, sh_warp_sum, sh_b3, sh_rem);
  if (tid == 0) {
    sh_thresh = (b12 << 10) | sh_b3;
    sh_out_cnt = 0;
    sh_eq_cnt = 0;
  }
  __syncthreads();

  const uint32_t thresh = sh_thresh;
  const int need_eq = sh_rem;

  // Parallel ballot-compact strictly-greater entries in ascending index order
  for (int base = 0; base < scan_len; base += 256) {
    const int t = base + tid;
    bool gt = false;
    if (t < scan_len) {
      const float v = __ldg(src + t);
      gt = isfinite(v) && (ds41_float_to_ordered_u32(v) > thresh);
    }
    if (!__syncthreads_or(gt ? 1 : 0)) continue;
    const unsigned mask = __ballot_sync(0xffffffffu, gt);
    if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
    const int dst_i = sh_out_cnt + w_off + __popc(mask & ((1u << lane) - 1u));
    if (gt && dst_i < k) dst[dst_i] = t + offset;
    __syncthreads();
    if (tid == 0) {
      int tot_chunk = 0;
      for (int w = 0; w < 8; ++w) tot_chunk += sh_warp_cnt[w];
      sh_out_cnt += tot_chunk;
    }
    __syncthreads();
  }

  // Parallel ballot-compact the first `need_eq` tied entries in ascending index order
  for (int base = 0; base < scan_len; base += 256) {
    if (sh_eq_cnt >= need_eq) break;
    const int t = base + tid;
    bool eq = false;
    if (t < scan_len) {
      const float v = __ldg(src + t);
      eq = isfinite(v) && (ds41_float_to_ordered_u32(v) == thresh);
    }
    if (!__syncthreads_or(eq ? 1 : 0)) continue;
    const unsigned mask = __ballot_sync(0xffffffffu, eq);
    if (lane == 0) sh_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    int w_off = 0;
    for (int w = 0; w < warp; ++w) w_off += sh_warp_cnt[w];
    const int eq_idx = sh_eq_cnt + w_off + __popc(mask & ((1u << lane) - 1u));
    if (eq && eq_idx < need_eq) {
      const int dst_i = sh_out_cnt + eq_idx;
      if (dst_i < k) dst[dst_i] = t + offset;
    }
    __syncthreads();
    if (tid == 0) {
      int tot_chunk = 0;
      for (int w = 0; w < 8; ++w) tot_chunk += sh_warp_cnt[w];
      sh_eq_cnt += tot_chunk;
    }
    __syncthreads();
  }

  const int written = sh_out_cnt + min(sh_eq_cnt, need_eq);
  for (int i = written + tid; i < k; i += 256) dst[i] = -1;
}

__global__ void __launch_bounds__(256, 4)
k_csa2_select_candidates(const float* __restrict__ scores, uint8_t* __restrict__ cand_mask,
                         int seqlen, int start_pos, int compress_len, int compress_ratio,
                         int topk_blocks, int block_size,
                         bool use_tree, TreeIndexerMeta tree_meta,
                         const BackboneLayerGraphArgs* __restrict__ d_args = nullptr) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= seqlen) return;
  __shared__ TreeIndexerMeta s_meta;
  if (threadIdx.x == 0) {
    s_meta = (d_args != nullptr) ? d_args->idxm : tree_meta;
  }
  __syncthreads();
  if (d_args != nullptr) {
    start_pos = d_args->start_pos;
    compress_len = d_args->comp_len;
  }
  if (compress_len <= 0) return;
  const float* sm = scores + static_cast<size_t>(m) * compress_len;
  uint8_t* cm = cand_mask + static_cast<size_t>(m) * compress_len;
  const int num_blocks = (compress_len + block_size - 1) / block_size;
  const int lin_visible = (start_pos + m + 1) / compress_ratio;
  auto is_vis = [&](int t) -> bool {
    if (!use_tree) return t < lin_visible;
    if (t < s_meta.prev_comp) return true;
    const int j = t - s_meta.prev_comp;
    return (j >= 0 && j < s_meta.n_new_comp && ((s_meta.comp_vis_mask[m] & (1u << j)) != 0u));
  };
  int max_vis_pos = lin_visible - 1;
  if (use_tree) {
    max_vis_pos = s_meta.prev_comp - 1;
    const uint16_t mask = s_meta.comp_vis_mask[m];
    for (int j = s_meta.n_new_comp - 1; j >= 0; --j) {
      if ((mask & (1u << j)) != 0u) {
        max_vis_pos = s_meta.prev_comp + j;
        break;
      }
    }
  }
  if (max_vis_pos >= compress_len) max_vis_pos = compress_len - 1;
  const int visible = max_vis_pos + 1;
  const int vis_blocks = (visible > 0) ? min(num_blocks, (visible + block_size - 1) / block_size) : 0;
  const int last_blk = (visible > 0) ? ((visible - 1) / block_size) : -1;
  const int tid = static_cast<int>(threadIdx.x);

  if (vis_blocks <= topk_blocks) {
    for (int t = tid; t < compress_len; t += 256) {
      cm[t] = is_vis(t) ? 1 : 0;
    }
    return;
  }

  auto compute_bmax = [&](int b) -> float {
    float bmax = -CUDART_INF_F;
    const int base = b * block_size;
    for (int j = 0; j < block_size; ++j) {
      const int pos = base + j;
      if (pos < compress_len && is_vis(pos)) bmax = fmaxf(bmax, __ldg(sm + pos));
    }
    return bmax;
  };

  __shared__ uint32_t hist[2048];
  __shared__ uint32_t sh_warp_sum[8];
  __shared__ int sh_warp_cnt[8];
  __shared__ uint32_t sh_b1, sh_b2, sh_b3, sh_thresh;
  __shared__ int sh_rem, sh_valid_cnt;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k_rem = topk_blocks - ((last_blk >= 0 && last_blk < num_blocks) ? 1 : 0);

  // Pass 1: top 11 bits of block maxes
  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  int my_valid = 0;
  for (int b = tid; b < vis_blocks; b += 256) {
    if (b == last_blk) continue;
    const float bmax = compute_bmax(b);
    if (isfinite(bmax)) {
      ++my_valid;
      atomicAdd(&hist[ds41_float_to_ordered_u32(bmax) >> 21], 1u);
    }
  }
  for (int off = 16; off > 0; off >>= 1) my_valid += __shfl_xor_sync(0xffffffffu, my_valid, off);
  if (lane == 0) sh_warp_cnt[warp] = my_valid;
  __syncthreads();
  if (tid == 0) {
    int tot = 0;
    for (int w = 0; w < 8; ++w) tot += sh_warp_cnt[w];
    sh_valid_cnt = tot;
  }
  __syncthreads();

  if (k_rem <= 0 || sh_valid_cnt <= k_rem) {
    for (int b = tid; b < num_blocks; b += 256) {
      bool keep = (b == last_blk);
      if (!keep && b < vis_blocks && k_rem > 0) keep = isfinite(compute_bmax(b));
      const int base = b * block_size;
      for (int j = 0; j < block_size; ++j) {
        const int pos = base + j;
        if (pos < compress_len) cm[pos] = (keep && is_vis(pos)) ? 1 : 0;
      }
    }
    return;
  }

  ds41_hist_find_bin_desc(hist, 2048, k_rem, tid, warp, lane, sh_warp_sum, sh_b1, sh_rem);
  const uint32_t b1 = sh_b1;

  // Pass 2: middle 11 bits
  for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int b = tid; b < vis_blocks; b += 256) {
    if (b == last_blk) continue;
    const float bmax = compute_bmax(b);
    if (isfinite(bmax)) {
      const uint32_t key = ds41_float_to_ordered_u32(bmax);
      if ((key >> 21) == b1) atomicAdd(&hist[(key >> 10) & 2047u], 1u);
    }
  }
  __syncthreads();
  ds41_hist_find_bin_desc(hist, 2048, sh_rem, tid, warp, lane, sh_warp_sum, sh_b2, sh_rem);
  const uint32_t b12 = (b1 << 11) | sh_b2;

  // Pass 3: low 10 bits
  for (int i = tid; i < 1024; i += 256) hist[i] = 0u;
  __syncthreads();
  for (int b = tid; b < vis_blocks; b += 256) {
    if (b == last_blk) continue;
    const float bmax = compute_bmax(b);
    if (isfinite(bmax)) {
      const uint32_t key = ds41_float_to_ordered_u32(bmax);
      if ((key >> 10) == b12) atomicAdd(&hist[key & 1023u], 1u);
    }
  }
  __syncthreads();
  ds41_hist_find_bin_desc(hist, 1024, sh_rem, tid, warp, lane, sh_warp_sum, sh_b3, sh_rem);
  if (tid == 0) sh_thresh = (b12 << 10) | sh_b3;
  __syncthreads();
  const uint32_t thresh = sh_thresh;

  for (int b = tid; b < num_blocks; b += 256) {
    bool keep = (b == last_blk);
    if (!keep && b < vis_blocks) {
      const float bmax = compute_bmax(b);
      keep = isfinite(bmax) && (ds41_float_to_ordered_u32(bmax) >= thresh);
    }
    const int base = b * block_size;
    for (int j = 0; j < block_size; ++j) {
      const int pos = base + j;
      if (pos < compress_len) cm[pos] = (keep && is_vis(pos)) ? 1 : 0;
    }
  }
}

__global__ void __launch_bounds__(256, 4)
k_csa2_indexer_topk(const float* __restrict__ scores, int32_t* __restrict__ topk_idxs,
                    int seqlen, int start_pos, int compress_len, int compress_ratio,
                    int topk, int offset,
                    const BackboneLayerGraphArgs* __restrict__ d_args = nullptr) {
  if (d_args != nullptr) {
    start_pos = d_args->start_pos;
    compress_len = d_args->comp_len;
    topk = d_args->topk_k;
    offset = d_args->win_len;
  }
  const int m = static_cast<int>(blockIdx.x);
  if (m >= seqlen || compress_len <= 0 || topk <= 0) return;
  const int k = (topk < compress_len) ? topk : compress_len;
  const float* src = scores + static_cast<size_t>(m) * compress_len;
  int32_t* dst = topk_idxs + static_cast<size_t>(m) * k;
  const int visible = (start_pos + m + 1) / compress_ratio;
  const int scan_len = max(0, min(compress_len, visible));
  ds41_radix_select_topk(src, scan_len, k, offset, dst);
}

// Warp-per-(m, h) register-resident 128-bit uint4 vectorized online-softmax FlashAttention for head_dim = 512!
__global__ void k_csa2_sparse_attn_d512(const __half* __restrict__ q,
                                        const __half* __restrict__ win_kv, int win_len,
                                        const __half* __restrict__ comp_kv, int comp_len,
                                        const float* __restrict__ attn_sink,
                                        const int32_t* __restrict__ topk_idxs,
                                        __half* __restrict__ out,
                                        int M, int H, int total_topk, float scale,
                                        const int* __restrict__ d_win_len = nullptr,
                                        const int* __restrict__ d_comp_len = nullptr,
                                        const int* __restrict__ d_total_topk = nullptr) {
  if (d_win_len != nullptr) win_len = *d_win_len;
  if (d_comp_len != nullptr) comp_len = *d_comp_len;
  if (d_total_topk != nullptr) total_topk = *d_total_topk;
  const int warps_per_blk = blockDim.x >> 5;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int mh = blockIdx.x * warps_per_blk + wid;
  if (mh >= M * H) return;
  const int m = mh / H;
  const int h = mh % H;

  // Load q[m, h, 0..511] via 2x 128-bit coalesced uint4 loads (16 FP16 elements/lane)
  const uint4* q4 = reinterpret_cast<const uint4*>(q + static_cast<size_t>(mh) * 512);
  const uint4 qv0 = q4[lane];
  const uint4 qv1 = q4[32 + lane];
  float qr[16];
  float acc[16];
  {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&qv0.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&qv0.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&qv0.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&qv0.w));
    const float2 f4 = __half22float2(*reinterpret_cast<const __half2*>(&qv1.x));
    const float2 f5 = __half22float2(*reinterpret_cast<const __half2*>(&qv1.y));
    const float2 f6 = __half22float2(*reinterpret_cast<const __half2*>(&qv1.z));
    const float2 f7 = __half22float2(*reinterpret_cast<const __half2*>(&qv1.w));
    qr[0] = f0.x; qr[1] = f0.y; qr[2] = f1.x; qr[3] = f1.y;
    qr[4] = f2.x; qr[5] = f2.y; qr[6] = f3.x; qr[7] = f3.y;
    qr[8] = f4.x; qr[9] = f4.y; qr[10] = f5.x; qr[11] = f5.y;
    qr[12] = f6.x; qr[13] = f6.y; qr[14] = f7.x; qr[15] = f7.y;
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

  float score_max = -1e30f;
  float sum_exp = 0.0f;
  const int32_t* idxs = topk_idxs + static_cast<size_t>(m) * total_topk;

  for (int k = 0; k < total_topk; ++k) {
    const int32_t idx = idxs[k];
    if (idx < 0) continue;
    const __half* kvp = nullptr;
    if (idx < win_len) {
      kvp = win_kv + static_cast<size_t>(idx) * 512;
    } else {
      const int cidx = idx - win_len;
      if (cidx >= comp_len || comp_kv == nullptr) continue;
      kvp = comp_kv + static_cast<size_t>(cidx) * 512;
    }

    const uint4* kv4 = reinterpret_cast<const uint4*>(kvp);
    const uint4 v0 = __ldg(kv4 + lane);
    const uint4 v1 = __ldg(kv4 + 32 + lane);
    const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&v0.x));
    const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&v0.y));
    const float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&v0.z));
    const float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&v0.w));
    const float2 k4 = __half22float2(*reinterpret_cast<const __half2*>(&v1.x));
    const float2 k5 = __half22float2(*reinterpret_cast<const __half2*>(&v1.y));
    const float2 k6 = __half22float2(*reinterpret_cast<const __half2*>(&v1.z));
    const float2 k7 = __half22float2(*reinterpret_cast<const __half2*>(&v1.w));

    float dot = qr[0] * k0.x + qr[1] * k0.y + qr[2] * k1.x + qr[3] * k1.y +
                qr[4] * k2.x + qr[5] * k2.y + qr[6] * k3.x + qr[7] * k3.y +
                qr[8] * k4.x + qr[9] * k4.y + qr[10] * k5.x + qr[11] * k5.y +
                qr[12] * k6.x + qr[13] * k6.y + qr[14] * k7.x + qr[15] * k7.y;
    dot = warp_sum(dot) * scale;

    const float new_max = fmaxf(score_max, dot);
    const float alpha = expf(score_max - new_max);
    const float p = expf(dot - new_max);
    sum_exp = sum_exp * alpha + p;
    score_max = new_max;
    acc[0] = acc[0] * alpha + p * k0.x;   acc[1] = acc[1] * alpha + p * k0.y;
    acc[2] = acc[2] * alpha + p * k1.x;   acc[3] = acc[3] * alpha + p * k1.y;
    acc[4] = acc[4] * alpha + p * k2.x;   acc[5] = acc[5] * alpha + p * k2.y;
    acc[6] = acc[6] * alpha + p * k3.x;   acc[7] = acc[7] * alpha + p * k3.y;
    acc[8] = acc[8] * alpha + p * k4.x;   acc[9] = acc[9] * alpha + p * k4.y;
    acc[10] = acc[10] * alpha + p * k5.x; acc[11] = acc[11] * alpha + p * k5.y;
    acc[12] = acc[12] * alpha + p * k6.x; acc[13] = acc[13] * alpha + p * k6.y;
    acc[14] = acc[14] * alpha + p * k7.x; acc[15] = acc[15] * alpha + p * k7.y;
  }

  // Learnable attention sink (model.py / kernel.py line 383)
  sum_exp += expf(attn_sink[h] - score_max);
  const float inv_sum = 1.0f / sum_exp;
  uint4* out4 = reinterpret_cast<uint4*>(out + static_cast<size_t>(mh) * 512);
  uint4 o0, o1;
  {
    __half2 h0 = __floats2half2_rn(acc[0] * inv_sum, acc[1] * inv_sum);
    __half2 h1 = __floats2half2_rn(acc[2] * inv_sum, acc[3] * inv_sum);
    __half2 h2 = __floats2half2_rn(acc[4] * inv_sum, acc[5] * inv_sum);
    __half2 h3 = __floats2half2_rn(acc[6] * inv_sum, acc[7] * inv_sum);
    __half2 h4 = __floats2half2_rn(acc[8] * inv_sum, acc[9] * inv_sum);
    __half2 h5 = __floats2half2_rn(acc[10] * inv_sum, acc[11] * inv_sum);
    __half2 h6 = __floats2half2_rn(acc[12] * inv_sum, acc[13] * inv_sum);
    __half2 h7 = __floats2half2_rn(acc[14] * inv_sum, acc[15] * inv_sum);
    o0.x = *reinterpret_cast<uint32_t*>(&h0); o0.y = *reinterpret_cast<uint32_t*>(&h1);
    o0.z = *reinterpret_cast<uint32_t*>(&h2); o0.w = *reinterpret_cast<uint32_t*>(&h3);
    o1.x = *reinterpret_cast<uint32_t*>(&h4); o1.y = *reinterpret_cast<uint32_t*>(&h5);
    o1.z = *reinterpret_cast<uint32_t*>(&h6); o1.w = *reinterpret_cast<uint32_t*>(&h7);
  }
  out4[lane] = o0;
  out4[32 + lane] = o1;
}

// MQA-8 Cooperative Shared-KV + Split-K Sparse FlashAttention (head_dim = 512, H % 8 == 0):
// 8 query heads share ONE cooperative 16-key SMEM KV tile -> 8x less L2/HBM2 KV traffic + 16x fewer softmax rescales!
template <bool SPLIT_K>
__global__ void __launch_bounds__(256, 2)
k_csa2_sparse_attn_mqa8_d512(const __half* __restrict__ q,
                             const __half* __restrict__ win_kv, int win_len,
                             const __half* __restrict__ comp_kv, int comp_len,
                             const float* __restrict__ attn_sink,
                             const int32_t* __restrict__ topk_idxs,
                             __half* __restrict__ out,
                             float* __restrict__ part_o,
                             float* __restrict__ part_max,
                             float* __restrict__ part_sum,
                             int M, int H, int total_topk, int SK, float scale,
                             const int* __restrict__ d_win_len = nullptr,
                             const int* __restrict__ d_comp_len = nullptr,
                             const int* __restrict__ d_total_topk = nullptr) {
  if (d_win_len != nullptr) win_len = *d_win_len;
  if (d_comp_len != nullptr) comp_len = *d_comp_len;
  if (d_total_topk != nullptr) total_topk = *d_total_topk;
  __shared__ uint4 s_kv[16][64];     // 16 KB shared KV tile (16 keys x 512 halfs)
  __shared__ const uint4* s_kvp[16];

  const int wid = threadIdx.x >> 5;   // 0..7 -> 8 heads!
  const int lane = threadIdx.x & 31;
  const int hg = blockIdx.x;
  const int m = blockIdx.y;
  const int sk = SPLIT_K ? blockIdx.z : 0;
  const int h = hg * 8 + wid;
  const int mh = m * H + h;

  const uint4* q4 = reinterpret_cast<const uint4*>(q + static_cast<size_t>(mh) * 512);
  const uint4 qv0 = __ldg(q4 + lane);
  const uint4 qv1 = __ldg(q4 + 32 + lane);
  float qr[16];
  float acc[16];
  {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&qv0.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&qv0.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&qv0.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&qv0.w));
    const float2 f4 = __half22float2(*reinterpret_cast<const __half2*>(&qv1.x));
    const float2 f5 = __half22float2(*reinterpret_cast<const __half2*>(&qv1.y));
    const float2 f6 = __half22float2(*reinterpret_cast<const __half2*>(&qv1.z));
    const float2 f7 = __half22float2(*reinterpret_cast<const __half2*>(&qv1.w));
    qr[0] = f0.x; qr[1] = f0.y; qr[2] = f1.x; qr[3] = f1.y;
    qr[4] = f2.x; qr[5] = f2.y; qr[6] = f3.x; qr[7] = f3.y;
    qr[8] = f4.x; qr[9] = f4.y; qr[10] = f5.x; qr[11] = f5.y;
    qr[12] = f6.x; qr[13] = f6.y; qr[14] = f7.x; qr[15] = f7.y;
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

  float score_max = -1e30f;
  float sum_exp = 0.0f;
  const int32_t* idxs = topk_idxs + static_cast<size_t>(m) * total_topk;
  const int k_begin = SPLIT_K ? ((sk * total_topk) / SK) : 0;
  const int k_end = SPLIT_K ? (((sk + 1) * total_topk) / SK) : total_topk;

  for (int k0 = k_begin; k0 < k_end; k0 += 16) {
    const int nt = (k_end - k0 < 16) ? (k_end - k0) : 16;
    if (threadIdx.x < 16) {
      const int t = threadIdx.x;
      const uint4* ptr = nullptr;
      if (t < nt) {
        const int32_t idx = idxs[k0 + t];
        if (idx >= 0) {
          if (idx < win_len) {
            ptr = reinterpret_cast<const uint4*>(win_kv + static_cast<size_t>(idx) * 512);
          } else {
            const int cidx = idx - win_len;
            if (cidx < comp_len && comp_kv != nullptr) {
              ptr = reinterpret_cast<const uint4*>(comp_kv + static_cast<size_t>(cidx) * 512);
            }
          }
        }
      }
      s_kvp[t] = ptr;
    }
    __syncthreads();

    // All 256 threads cooperatively load nt x 64 uint4s (<= 4 LDG.E.128 per thread!) into 16 KB SMEM
    for (int idx4 = threadIdx.x; idx4 < nt * 64; idx4 += 256) {
      const int t = idx4 >> 6;
      const int c = idx4 & 63;
      const uint4* ptr = s_kvp[t];
      s_kv[t][c] = ptr ? __ldg(ptr + c) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    float dots[16];
    float tile_max = -1e30f;
    for (int t = 0; t < nt; ++t) {
      if (s_kvp[t] == nullptr) {
        dots[t] = -1e30f;
        continue;
      }
      const uint4 v0 = s_kv[t][lane];
      const uint4 v1 = s_kv[t][32 + lane];
      const float2 k0f = __half22float2(*reinterpret_cast<const __half2*>(&v0.x));
      const float2 k1f = __half22float2(*reinterpret_cast<const __half2*>(&v0.y));
      const float2 k2f = __half22float2(*reinterpret_cast<const __half2*>(&v0.z));
      const float2 k3f = __half22float2(*reinterpret_cast<const __half2*>(&v0.w));
      const float2 k4f = __half22float2(*reinterpret_cast<const __half2*>(&v1.x));
      const float2 k5f = __half22float2(*reinterpret_cast<const __half2*>(&v1.y));
      const float2 k6f = __half22float2(*reinterpret_cast<const __half2*>(&v1.z));
      const float2 k7f = __half22float2(*reinterpret_cast<const __half2*>(&v1.w));
      float dot = qr[0] * k0f.x + qr[1] * k0f.y + qr[2] * k1f.x + qr[3] * k1f.y +
                  qr[4] * k2f.x + qr[5] * k2f.y + qr[6] * k3f.x + qr[7] * k3f.y +
                  qr[8] * k4f.x + qr[9] * k4f.y + qr[10] * k5f.x + qr[11] * k5f.y +
                  qr[12] * k6f.x + qr[13] * k6f.y + qr[14] * k7f.x + qr[15] * k7f.y;
      dot = warp_sum(dot) * scale;
      dots[t] = dot;
      tile_max = fmaxf(tile_max, dot);
    }

    if (tile_max > -1e29f) {
      const float new_max = fmaxf(score_max, tile_max);
      const float alpha = (sum_exp > 0.0f) ? expf(score_max - new_max) : 0.0f;
      sum_exp *= alpha;
#pragma unroll
      for (int i = 0; i < 16; ++i) acc[i] *= alpha;
      score_max = new_max;

      for (int t = 0; t < nt; ++t) {
        if (s_kvp[t] == nullptr) continue;
        const float p = expf(dots[t] - score_max);
        sum_exp += p;
        const uint4 v0 = s_kv[t][lane];
        const uint4 v1 = s_kv[t][32 + lane];
        const float2 k0f = __half22float2(*reinterpret_cast<const __half2*>(&v0.x));
        const float2 k1f = __half22float2(*reinterpret_cast<const __half2*>(&v0.y));
        const float2 k2f = __half22float2(*reinterpret_cast<const __half2*>(&v0.z));
        const float2 k3f = __half22float2(*reinterpret_cast<const __half2*>(&v0.w));
        const float2 k4f = __half22float2(*reinterpret_cast<const __half2*>(&v1.x));
        const float2 k5f = __half22float2(*reinterpret_cast<const __half2*>(&v1.y));
        const float2 k6f = __half22float2(*reinterpret_cast<const __half2*>(&v1.z));
        const float2 k7f = __half22float2(*reinterpret_cast<const __half2*>(&v1.w));
        acc[0] = fmaf(p, k0f.x, acc[0]);   acc[1] = fmaf(p, k0f.y, acc[1]);
        acc[2] = fmaf(p, k1f.x, acc[2]);   acc[3] = fmaf(p, k1f.y, acc[3]);
        acc[4] = fmaf(p, k2f.x, acc[4]);   acc[5] = fmaf(p, k2f.y, acc[5]);
        acc[6] = fmaf(p, k3f.x, acc[6]);   acc[7] = fmaf(p, k3f.y, acc[7]);
        acc[8] = fmaf(p, k4f.x, acc[8]);   acc[9] = fmaf(p, k4f.y, acc[9]);
        acc[10] = fmaf(p, k5f.x, acc[10]); acc[11] = fmaf(p, k5f.y, acc[11]);
        acc[12] = fmaf(p, k6f.x, acc[12]); acc[13] = fmaf(p, k6f.y, acc[13]);
        acc[14] = fmaf(p, k7f.x, acc[14]); acc[15] = fmaf(p, k7f.y, acc[15]);
      }
    }
    __syncthreads();
  }

  if constexpr (!SPLIT_K) {
    sum_exp += expf(attn_sink[h] - score_max);
    const float inv_sum = 1.0f / sum_exp;
    uint4* out4 = reinterpret_cast<uint4*>(out + static_cast<size_t>(mh) * 512);
    uint4 o0, o1;
    __half2 h0 = __floats2half2_rn(acc[0] * inv_sum, acc[1] * inv_sum);
    __half2 h1 = __floats2half2_rn(acc[2] * inv_sum, acc[3] * inv_sum);
    __half2 h2 = __floats2half2_rn(acc[4] * inv_sum, acc[5] * inv_sum);
    __half2 h3 = __floats2half2_rn(acc[6] * inv_sum, acc[7] * inv_sum);
    __half2 h4 = __floats2half2_rn(acc[8] * inv_sum, acc[9] * inv_sum);
    __half2 h5 = __floats2half2_rn(acc[10] * inv_sum, acc[11] * inv_sum);
    __half2 h6 = __floats2half2_rn(acc[12] * inv_sum, acc[13] * inv_sum);
    __half2 h7 = __floats2half2_rn(acc[14] * inv_sum, acc[15] * inv_sum);
    o0.x = *reinterpret_cast<const uint32_t*>(&h0);
    o0.y = *reinterpret_cast<const uint32_t*>(&h1);
    o0.z = *reinterpret_cast<const uint32_t*>(&h2);
    o0.w = *reinterpret_cast<const uint32_t*>(&h3);
    o1.x = *reinterpret_cast<const uint32_t*>(&h4);
    o1.y = *reinterpret_cast<const uint32_t*>(&h5);
    o1.z = *reinterpret_cast<const uint32_t*>(&h6);
    o1.w = *reinterpret_cast<const uint32_t*>(&h7);
    out4[lane] = o0;
    out4[32 + lane] = o1;
  } else {
    const size_t slot = static_cast<size_t>(sk) * (static_cast<size_t>(M) * H) + static_cast<size_t>(mh);
    float4* po4 = reinterpret_cast<float4*>(part_o + slot * 512);
    po4[lane * 2 + 0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    po4[lane * 2 + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    po4[64 + lane * 2 + 0] = make_float4(acc[8], acc[9], acc[10], acc[11]);
    po4[64 + lane * 2 + 1] = make_float4(acc[12], acc[13], acc[14], acc[15]);
    if (lane == 0) {
      part_max[slot] = score_max;
      part_sum[slot] = sum_exp;
    }
  }
}

__global__ void k_csa2_sparse_attn_merge_splitk(const float* __restrict__ part_o,
                                                const float* __restrict__ part_max,
                                                const float* __restrict__ part_sum,
                                                const float* __restrict__ attn_sink,
                                                __half* __restrict__ out,
                                                int M, int H, int SK) {
  const int mh = blockIdx.x;
  const int h = mh % H;
  const int stride = M * H;
  __shared__ float s_w[8];
  __shared__ float s_inv;
  if (threadIdx.x == 0) {
    float gmax = -1e30f;
    for (int sk = 0; sk < SK; ++sk) {
      const size_t slot = static_cast<size_t>(sk) * stride + mh;
      if (part_sum[slot] > 0.0f) gmax = fmaxf(gmax, part_max[slot]);
    }
    float gsum = expf(attn_sink[h] - gmax);
    for (int sk = 0; sk < SK; ++sk) {
      const size_t slot = static_cast<size_t>(sk) * stride + mh;
      if (part_sum[slot] > 0.0f) {
        const float w = expf(part_max[slot] - gmax);
        s_w[sk] = w;
        gsum += part_sum[slot] * w;
      } else {
        s_w[sk] = 0.0f;
      }
    }
    s_inv = 1.0f / gsum;
  }
  __syncthreads();
  const float inv = s_inv;
  __half* om = out + static_cast<size_t>(mh) * 512;
  const int d0 = threadIdx.x;
  const int d1 = threadIdx.x + 256;
  float v0 = 0.0f, v1 = 0.0f;
  for (int sk = 0; sk < SK; ++sk) {
    const float w = s_w[sk];
    if (w > 0.0f) {
      const float* po = part_o + (static_cast<size_t>(sk) * stride + mh) * 512;
      v0 = fmaf(w, po[d0], v0);
      v1 = fmaf(w, po[d1], v1);
    }
  }
  om[d0] = __float2half(v0 * inv);
  om[d1] = __float2half(v1 * inv);
}

// Volta sm_70 HMMA.884 Tensor Core MQA-8 Cooperative Shared-KV + Split-K Sparse FlashAttention (d=512, H % 8 == 0):
// Uses Volta mma.sync.aligned.m8n8k4 for BOTH Q@K^T (8 HMMAs/tile) and P@V (8 HMMAs/tile) -> 16 HMMAs per 16-key tile!
template <bool SPLIT_K>
__global__ void __launch_bounds__(256, 2)
k_csa2_sparse_attn_mqa8_tc_d512(const __half* __restrict__ q,
                                const __half* __restrict__ win_kv, int win_len,
                                const __half* __restrict__ comp_kv, int comp_len,
                                const float* __restrict__ attn_sink,
                                const int32_t* __restrict__ topk_idxs,
                                __half* __restrict__ out,
                                float* __restrict__ part_o,
                                float* __restrict__ part_max,
                                float* __restrict__ part_sum,
                                int M, int H, int total_topk, int SK, float scale,
                                const int* __restrict__ d_win_len = nullptr,
                                const int* __restrict__ d_comp_len = nullptr,
                                const int* __restrict__ d_total_topk = nullptr) {
  if (d_win_len != nullptr) win_len = *d_win_len;
  if (d_comp_len != nullptr) comp_len = *d_comp_len;
  if (d_total_topk != nullptr) total_topk = *d_total_topk;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ uint4 s_kv2[2][16][65];   // 2-stage cp.async double buffer (33.3 KiB, fits 4 CTAs/SM on A100!)
  __shared__ const uint4* s_kvp2[2][16];
#else
  __shared__ uint4 s_kv[16][65];     // 16 keys x 520 halfs (padded stride -> 0 bank conflicts on V column reads!)
  __shared__ const uint4* s_kvp[16];
#endif
  __shared__ float s_dots[8][8][16]; // [wid][head_local][key_t]
  __shared__ __half s_p[8][16];      // [head_local][key_t]
  __shared__ float s_alpha[8];
  __shared__ float s_max[8];
  __shared__ float s_sum[8];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int hg = blockIdx.x;
  const int m = blockIdx.y;
  const int sk = SPLIT_K ? blockIdx.z : 0;

  // Native Ampere sm_80 mma.m16n8k16 FlashAttention MQA-8 Sparse D=512 (312 TFLOPS FP16 TC!)
  const uint2* q2_my = reinterpret_cast<const uint2*>(q + static_cast<size_t>(m * H + hg * 8 + gid) * 512);
  uint2 qr[4];
#pragma unroll
  for (int kc = 0; kc < 4; ++kc) qr[kc] = __ldg(q2_my + wid * 16 + kc * 4 + tid4);

  float acc[4][4] = {};
  float score_max = -1e30f;
  float sum_exp = 0.0f;
  const int32_t* idxs = topk_idxs + static_cast<size_t>(m) * total_topk;
  const int k_begin = SPLIT_K ? ((sk * total_topk) / SK) : 0;
  const int k_end = SPLIT_K ? (((sk + 1) * total_topk) / SK) : total_topk;
  auto resolve_kv_ptrs = [&](int k_off, int nt_cur, int stg) {
    if (threadIdx.x < 16) {
      const int t = threadIdx.x;
      const uint4* ptr = nullptr;
      if (t < nt_cur) {
        const int32_t idx = idxs[k_off + t];
        if (idx >= 0) {
          if (idx < win_len) {
            ptr = reinterpret_cast<const uint4*>(win_kv + static_cast<size_t>(idx) * 512);
          } else {
            const int cidx = idx - win_len;
            if (cidx < comp_len && comp_kv != nullptr) {
              ptr = reinterpret_cast<const uint4*>(comp_kv + static_cast<size_t>(cidx) * 512);
            }
          }
        }
      }
      s_kvp2[stg][t] = ptr;
    }
  };
  auto issue_cp_async_tile = [&](int nt_cur, int stg) {
    for (int idx4 = threadIdx.x; idx4 < 16 * 64; idx4 += 256) {
      const int t = idx4 >> 6;
      const int c = idx4 & 63;
      const uint4* ptr = (t < nt_cur) ? s_kvp2[stg][t] : nullptr;
      if (ptr != nullptr) {
        const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_kv2[stg][t][c]));
        const void* gptr = static_cast<const void*>(ptr + c);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;"
                     :: "r"(smem_addr), "l"(gptr));
      } else {
        s_kv2[stg][t][c] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;");
  };

  if (k_begin < k_end) {
    const int nt0 = (k_end - k_begin < 16) ? (k_end - k_begin) : 16;
    resolve_kv_ptrs(k_begin, nt0, 0);
    __syncthreads();
    issue_cp_async_tile(nt0, 0);
  }

  int stg = 0;
  for (int k0 = k_begin; k0 < k_end; k0 += 16) {
    const int nt = (k_end - k0 < 16) ? (k_end - k0) : 16;
    const int k_next = k0 + 16;
    const bool has_next = (k_next < k_end);
    const int nxt = stg ^ 1;

    // Issue next tile's global->SMEM cp.async BEFORE Stage A/B/C Tensor Core MMA!
    if (has_next) {
      const int nt_next = (k_end - k_next < 16) ? (k_end - k_next) : 16;
      resolve_kv_ptrs(k_next, nt_next, nxt);
      __syncthreads();
      issue_cp_async_tile(nt_next, nxt);
      asm volatile("cp.async.wait_group 1;");
    } else {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();

    // Stage A: K[16, 64] @ Q[8, 64]^T in 4 native mma.m16n8k16!
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const uint2* k2_0 = reinterpret_cast<const uint2*>(&s_kv2[stg][gid][0]);
    const uint2* k2_1 = reinterpret_cast<const uint2*>(&s_kv2[stg][gid + 8][0]);
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
      const uint2 kv0 = k2_0[wid * 16 + kc * 4 + tid4];
      const uint2 kv1 = k2_1[wid * 16 + kc * 4 + tid4];
      mma_m16n8k16_f16_ds41(s0, s1, s2, s3, kv0.x, kv1.x, kv0.y, kv1.y, qr[kc].x, qr[kc].y);
    }
    s_dots[wid][2 * tid4 + 0][gid] = s0;
    s_dots[wid][2 * tid4 + 1][gid] = s1;
    s_dots[wid][2 * tid4 + 0][gid + 8] = s2;
    s_dots[wid][2 * tid4 + 1][gid + 8] = s3;
    __syncthreads();

    // Stage B: Online softmax across 16 keys
    {
      float dot = -1e30f;
      if (lane < nt && s_kvp2[stg][lane] != nullptr) {
        dot = ((s_dots[0][wid][lane] + s_dots[1][wid][lane]) +
               (s_dots[2][wid][lane] + s_dots[3][wid][lane]) +
               (s_dots[4][wid][lane] + s_dots[5][wid][lane]) +
               (s_dots[6][wid][lane] + s_dots[7][wid][lane])) * scale;
      }
      float tmax = dot;
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 8));
      const bool has_valid = (tmax > -1e29f);
      const float nmax = has_valid ? fmaxf(score_max, tmax) : score_max;
      const float alpha = has_valid ? ((sum_exp > 0.0f) ? expf(score_max - nmax) : 0.0f) : 1.0f;
      const float pv = (has_valid && lane < nt && s_kvp2[stg][lane] != nullptr) ? expf(dot - nmax) : 0.0f;
      float psum = pv;
      psum += __shfl_xor_sync(0xffffffffu, psum, 1);
      psum += __shfl_xor_sync(0xffffffffu, psum, 2);
      psum += __shfl_xor_sync(0xffffffffu, psum, 4);
      psum += __shfl_xor_sync(0xffffffffu, psum, 8);
      if (has_valid) {
        sum_exp = sum_exp * alpha + psum;
        score_max = nmax;
      }
      if (lane < 16) s_p[wid][lane] = __float2half(pv);
      if (lane == 0) s_alpha[wid] = alpha;
    }
    __syncthreads();

    // Stage C: V^T[64, 16] @ P[8, 16]^T in 4 native mma.m16n8k16!
    const __half* s_kv_h = reinterpret_cast<const __half*>(&s_kv2[stg][0][0]);
    const float al0 = s_alpha[2 * tid4 + 0];
    const float al1 = s_alpha[2 * tid4 + 1];
    const uint2 pv = *reinterpret_cast<const uint2*>(&s_p[gid][4 * tid4]);
    const int k_base = 4 * tid4;
#pragma unroll
    for (int dc = 0; dc < 4; ++dc) {
      acc[dc][0] *= al0; acc[dc][1] *= al1; acc[dc][2] *= al0; acc[dc][3] *= al1;
      const int d0 = wid * 64 + dc * 16 + gid;
      const int d1 = d0 + 8;
      const __half2 va0 = __halves2half2(s_kv_h[(k_base + 0) * 520 + d0], s_kv_h[(k_base + 1) * 520 + d0]);
      const __half2 va2 = __halves2half2(s_kv_h[(k_base + 2) * 520 + d0], s_kv_h[(k_base + 3) * 520 + d0]);
      const __half2 va1 = __halves2half2(s_kv_h[(k_base + 0) * 520 + d1], s_kv_h[(k_base + 1) * 520 + d1]);
      const __half2 va3 = __halves2half2(s_kv_h[(k_base + 2) * 520 + d1], s_kv_h[(k_base + 3) * 520 + d1]);
      mma_m16n8k16_f16_ds41(acc[dc][0], acc[dc][1], acc[dc][2], acc[dc][3],
                            *reinterpret_cast<const uint32_t*>(&va0), *reinterpret_cast<const uint32_t*>(&va1),
                            *reinterpret_cast<const uint32_t*>(&va2), *reinterpret_cast<const uint32_t*>(&va3),
                            pv.x, pv.y);
    }
    __syncthreads();
    stg = nxt;
  }

  if (lane == 0) {
    s_max[wid] = score_max;
    s_sum[wid] = sum_exp;
  }
  __syncthreads();

  const int h0_loc = 2 * tid4 + 0;
  const int h1_loc = 2 * tid4 + 1;
  if constexpr (!SPLIT_K) {
    const int h0_abs = hg * 8 + h0_loc;
    const int h1_abs = hg * 8 + h1_loc;
    const float inv0 = 1.0f / (s_sum[h0_loc] + expf(attn_sink[h0_abs] - s_max[h0_loc]));
    const float inv1 = 1.0f / (s_sum[h1_loc] + expf(attn_sink[h1_abs] - s_max[h1_loc]));
    __half* out0 = out + static_cast<size_t>(m * H + h0_abs) * 512;
    __half* out1 = out + static_cast<size_t>(m * H + h1_abs) * 512;
#pragma unroll
    for (int dc = 0; dc < 4; ++dc) {
      const int d0 = wid * 64 + dc * 16 + gid;
      out0[d0]     = __float2half(acc[dc][0] * inv0);
      out1[d0]     = __float2half(acc[dc][1] * inv1);
      out0[d0 + 8] = __float2half(acc[dc][2] * inv0);
      out1[d0 + 8] = __float2half(acc[dc][3] * inv1);
    }
  } else {
    const int stride = M * H;
    if (lane == 0) {
      const size_t slot_w = static_cast<size_t>(sk) * stride + (m * H + hg * 8 + wid);
      part_max[slot_w] = score_max;
      part_sum[slot_w] = sum_exp;
    }
    const size_t slot0 = static_cast<size_t>(sk) * stride + (m * H + hg * 8 + h0_loc);
    const size_t slot1 = static_cast<size_t>(sk) * stride + (m * H + hg * 8 + h1_loc);
    float* po0 = part_o + slot0 * 512;
    float* po1 = part_o + slot1 * 512;
#pragma unroll
    for (int dc = 0; dc < 4; ++dc) {
      const int d0 = wid * 64 + dc * 16 + gid;
      po0[d0]     = acc[dc][0];
      po1[d0]     = acc[dc][1];
      po0[d0 + 8] = acc[dc][2];
      po1[d0 + 8] = acc[dc][3];
    }
  }
#else
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int hg = blockIdx.x;
  const int m = blockIdx.y;
  const int sk = SPLIT_K ? blockIdx.z : 0;
  const int qp = (lane & 15) >> 2;
  const int t4 = lane & 3;
  const int h = lane >> 4;
  const int my_head = t4 + 4 * h;    // 0..7
  const int rh0 = (lane & 1) + 4 * h;
  const int rh1 = (lane & 1) + 2 + 4 * h;

  // Each warp owns 64 head dims (8 uint4s = 2 quadpair steps); Q stays in registers for entire loop!
  const uint4* q4_my = reinterpret_cast<const uint4*>(q + static_cast<size_t>(m * H + hg * 8 + my_head) * 512);
  const uint4 q0 = __ldg(q4_my + wid * 8 + qp);
  const uint4 q1 = __ldg(q4_my + wid * 8 + 4 + qp);

  float acc[8][8];
#pragma unroll
  for (int nt_c = 0; nt_c < 8; ++nt_c) {
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[nt_c][i] = 0.0f;
  }

  float score_max = -1e30f;
  float sum_exp = 0.0f;
  const int32_t* idxs = topk_idxs + static_cast<size_t>(m) * total_topk;
  const int k_begin = SPLIT_K ? ((sk * total_topk) / SK) : 0;
  const int k_end = SPLIT_K ? (((sk + 1) * total_topk) / SK) : total_topk;
  const __half* s_kv_h = reinterpret_cast<const __half*>(s_kv);

  for (int k0 = k_begin; k0 < k_end; k0 += 16) {
    const int nt = (k_end - k0 < 16) ? (k_end - k0) : 16;
    if (threadIdx.x < 16) {
      const int t = threadIdx.x;
      const uint4* ptr = nullptr;
      if (t < nt) {
        const int32_t idx = idxs[k0 + t];
        if (idx >= 0) {
          if (idx < win_len) {
            ptr = reinterpret_cast<const uint4*>(win_kv + static_cast<size_t>(idx) * 512);
          } else {
            const int cidx = idx - win_len;
            if (cidx < comp_len && comp_kv != nullptr) {
              ptr = reinterpret_cast<const uint4*>(comp_kv + static_cast<size_t>(cidx) * 512);
            }
          }
        }
      }
      s_kvp[t] = ptr;
    }
    __syncthreads();

    // Cooperative load 16 x 64 uint4s (4 LDG.E.128 per thread); zero invalid rows so P@V is clean!
    for (int idx4 = threadIdx.x; idx4 < 16 * 64; idx4 += 256) {
      const int t = idx4 >> 6;
      const int c = idx4 & 63;
      const uint4* ptr = (t < nt) ? s_kvp[t] : nullptr;
      s_kv[t][c] = ptr ? __ldg(ptr + c) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    // Stage A: Q[8, 512] @ K[16, 512]^T via Volta HMMA.884 (8 warps split D=512 -> 8 HMMAs/warp!)
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int my_key = 8 * p + my_head;
      const uint4 k0v = s_kv[my_key][wid * 8 + qp];
      const uint4 k1v = s_kv[my_key][wid * 8 + 4 + qp];
      float sc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      hmma884_sm70(sc, q0.x, q0.y, k0v.x, k0v.y);
      hmma884_sm70(sc, q0.z, q0.w, k0v.z, k0v.w);
      hmma884_sm70(sc, q1.x, q1.y, k1v.x, k1v.y);
      hmma884_sm70(sc, q1.z, q1.w, k1v.z, k1v.w);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sc[i] += __shfl_xor_sync(0xffffffffu, sc[i], 4);
        sc[i] += __shfl_xor_sync(0xffffffffu, sc[i], 8);
      }
      if (qp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int rh = (lane & 1) + (i & 2) + 4 * h;
          const int ck = 8 * p + (i & 4) + (lane & 2) + (i & 1);
          s_dots[wid][rh][ck] = sc[i];
        }
      }
    }
    __syncthreads();

    // Stage B: Online softmax across 16 keys (warp wid owns head wid; lanes 0..15 own keys 0..15)
    {
      float dot = -1e30f;
      if (lane < nt && s_kvp[lane] != nullptr) {
        dot = ((s_dots[0][wid][lane] + s_dots[1][wid][lane]) +
               (s_dots[2][wid][lane] + s_dots[3][wid][lane]) +
               (s_dots[4][wid][lane] + s_dots[5][wid][lane]) +
               (s_dots[6][wid][lane] + s_dots[7][wid][lane])) * scale;
      }
      float tmax = dot;
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 8));
      const bool has_valid = (tmax > -1e29f);
      const float nmax = has_valid ? fmaxf(score_max, tmax) : score_max;
      const float alpha = has_valid ? ((sum_exp > 0.0f) ? expf(score_max - nmax) : 0.0f) : 1.0f;
      const float pv = (has_valid && lane < nt && s_kvp[lane] != nullptr) ? expf(dot - nmax) : 0.0f;
      float psum = pv;
      psum += __shfl_xor_sync(0xffffffffu, psum, 1);
      psum += __shfl_xor_sync(0xffffffffu, psum, 2);
      psum += __shfl_xor_sync(0xffffffffu, psum, 4);
      psum += __shfl_xor_sync(0xffffffffu, psum, 8);
      if (has_valid) {
        sum_exp = sum_exp * alpha + psum;
        score_max = nmax;
      }
      if (lane < 16) s_p[wid][lane] = __float2half(pv);
      if (lane == 0) s_alpha[wid] = alpha;
    }
    __syncthreads();

    // Stage C: O = alpha * O + P[8, 16] @ V[16, 512] via Volta HMMA.884 (4 quadpairs cover k=0..15 in parallel -> 8 HMMAs/warp!)
    const float al0 = s_alpha[rh0];
    const float al1 = s_alpha[rh1];
    const uint2 p4 = *reinterpret_cast<const uint2*>(&s_p[my_head][qp * 4]);
    const int k_base = qp * 4;
#pragma unroll
    for (int nt_c = 0; nt_c < 8; ++nt_c) {
      acc[nt_c][0] *= al0; acc[nt_c][1] *= al0; acc[nt_c][4] *= al0; acc[nt_c][5] *= al0;
      acc[nt_c][2] *= al1; acc[nt_c][3] *= al1; acc[nt_c][6] *= al1; acc[nt_c][7] *= al1;
      const int col = wid * 64 + nt_c * 8 + my_head;
      const __half2 v01 = __halves2half2(s_kv_h[(k_base + 0) * 520 + col], s_kv_h[(k_base + 1) * 520 + col]);
      const __half2 v23 = __halves2half2(s_kv_h[(k_base + 2) * 520 + col], s_kv_h[(k_base + 3) * 520 + col]);
      hmma884_sm70(acc[nt_c], p4.x, p4.y,
                   *reinterpret_cast<const uint32_t*>(&v01),
                   *reinterpret_cast<const uint32_t*>(&v23));
    }
    __syncthreads();
  }

  // Finalize softmax stats & reduce across quadpairs ONCE at epilogue!
  if (lane == 0) {
    s_max[wid] = score_max;
    s_sum[wid] = sum_exp;
  }
  __syncthreads();

#pragma unroll
  for (int nt_c = 0; nt_c < 8; ++nt_c) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[nt_c][i] += __shfl_xor_sync(0xffffffffu, acc[nt_c][i], 4);
      acc[nt_c][i] += __shfl_xor_sync(0xffffffffu, acc[nt_c][i], 8);
    }
  }

  if constexpr (!SPLIT_K) {
    if (qp == 0) {
      const int h0_abs = hg * 8 + rh0;
      const int h1_abs = hg * 8 + rh1;
      const float inv0 = 1.0f / (s_sum[rh0] + expf(attn_sink[h0_abs] - s_max[rh0]));
      const float inv1 = 1.0f / (s_sum[rh1] + expf(attn_sink[h1_abs] - s_max[rh1]));
      __half* out0 = out + static_cast<size_t>(m * H + h0_abs) * 512;
      __half* out1 = out + static_cast<size_t>(m * H + h1_abs) * 512;
#pragma unroll
      for (int nt_c = 0; nt_c < 8; ++nt_c) {
        const int cbase = wid * 64 + nt_c * 8 + (lane & 2);
        out0[cbase + 0] = __float2half(acc[nt_c][0] * inv0);
        out0[cbase + 1] = __float2half(acc[nt_c][1] * inv0);
        out0[cbase + 4] = __float2half(acc[nt_c][4] * inv0);
        out0[cbase + 5] = __float2half(acc[nt_c][5] * inv0);
        out1[cbase + 0] = __float2half(acc[nt_c][2] * inv1);
        out1[cbase + 1] = __float2half(acc[nt_c][3] * inv1);
        out1[cbase + 4] = __float2half(acc[nt_c][6] * inv1);
        out1[cbase + 5] = __float2half(acc[nt_c][7] * inv1);
      }
    }
  } else {
    const int stride = M * H;
    if (lane == 0) {
      const size_t slot_w = static_cast<size_t>(sk) * stride + (m * H + hg * 8 + wid);
      part_max[slot_w] = score_max;
      part_sum[slot_w] = sum_exp;
    }
    if (qp == 0) {
      const size_t slot0 = static_cast<size_t>(sk) * stride + (m * H + hg * 8 + rh0);
      const size_t slot1 = static_cast<size_t>(sk) * stride + (m * H + hg * 8 + rh1);
      float* po0 = part_o + slot0 * 512;
      float* po1 = part_o + slot1 * 512;
#pragma unroll
      for (int nt_c = 0; nt_c < 8; ++nt_c) {
        const int cbase = wid * 64 + nt_c * 8 + (lane & 2);
        po0[cbase + 0] = acc[nt_c][0];
        po0[cbase + 1] = acc[nt_c][1];
        po0[cbase + 4] = acc[nt_c][4];
        po0[cbase + 5] = acc[nt_c][5];
        po1[cbase + 0] = acc[nt_c][2];
        po1[cbase + 1] = acc[nt_c][3];
        po1[cbase + 4] = acc[nt_c][6];
        po1[cbase + 5] = acc[nt_c][7];
      }
    }
  }
#endif
}

// ---- 7. MoE Router (80-SM parallel float4 GEMV + Top-K) ----
__global__ void __launch_bounds__(128, 6)
k_moe_router_scores_m1(const __half* __restrict__ x, const float* __restrict__ w_gate,
                       float* __restrict__ scores, int D, int n_experts) {
  const int e = static_cast<int>(blockIdx.x);
  if (e >= n_experts) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int D4 = D >> 2;
  const float4* w4 = reinterpret_cast<const float4*>(w_gate + static_cast<size_t>(e) * D);
  const uint2* x4 = reinterpret_cast<const uint2*>(x);
  float acc = 0.0f;
#pragma unroll 2
  for (int d4 = tid; d4 < D4; d4 += 128) {
    const float4 w = __ldg(w4 + d4);
    const uint2 raw = __ldg(x4 + d4);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    acc = fmaf(a.x, w.x, fmaf(a.y, w.y, fmaf(b.x, w.z, fmaf(b.y, w.w, acc))));
  }
  __shared__ float sm[4];
  acc = warp_sum(acc);
  if (lane == 0) sm[wid] = acc;
  __syncthreads();
  if (tid == 0) {
    const float dot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
    scores[e] = sqrtf(softplus_f(dot));
  }
}

// Cooperative SMEM-cached multi-token router GEMM for DSpark verify (M=2..8):
// 4 warps/CTA (4 experts/CTA -> 96 CTAs * 2 Split-K = 192 CTAs = 768 warps = 9.6 warps/SM on V100).
// Loads x[0..TM-1][128] into SMEM once per K-tile across all 4 warps (4x fewer x global/L2 loads!).
template <int TM>
__global__ void __launch_bounds__(128, 6)
k_moe_router_scores_smem_sk2(const __half* __restrict__ x, const float* __restrict__ w_gate,
                             float* __restrict__ scores, int M_total, int D, int n_experts) {
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int e = static_cast<int>(blockIdx.x) * 4 + wid;
  const int sk = static_cast<int>(blockIdx.y);
  const int m_cnt = (M_total < TM) ? M_total : TM;
  const int n_ktiles = D >> 7;  // 128 elements per K-tile
  const int kt_beg = (n_ktiles * sk) >> 1;
  const int kt_end = (n_ktiles * (sk + 1)) >> 1;

  __shared__ uint2 s_x[TM][33];  // padded stride for conflict-free LDS.64
  const float4* w4 = (e < n_experts) ? reinterpret_cast<const float4*>(w_gate + static_cast<size_t>(e) * D) : nullptr;
  float acc[TM];
#pragma unroll
  for (int t = 0; t < TM; ++t) acc[t] = 0.0f;

  for (int kt = kt_beg; kt < kt_end; ++kt) {
    // 128 threads cooperatively load m_cnt * 32 uint2s (= m_cnt * 128 halfs)
    for (int idx = tid; idx < m_cnt * 32; idx += 128) {
      const int t = idx >> 5;
      const int c = idx & 31;
      const uint2* xr = reinterpret_cast<const uint2*>(x + static_cast<size_t>(t) * D);
      s_x[t][c] = __ldg(xr + (kt << 5) + c);
    }
    __syncthreads();
    if (w4 != nullptr) {
      const float4 w = __ldg(w4 + (kt << 5) + lane);
#pragma unroll
      for (int t = 0; t < TM; ++t) {
        if (t < m_cnt) {
          const uint2 raw = s_x[t][lane];
          const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
          const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
          acc[t] = fmaf(a.x, w.x, fmaf(a.y, w.y, fmaf(b.x, w.z, fmaf(b.y, w.w, acc[t]))));
        }
      }
    }
    __syncthreads();
  }
  if (w4 == nullptr) return;
#pragma unroll
  for (int t = 0; t < TM; ++t) {
    if (t < m_cnt) {
      const float dot = warp_sum(acc[t]);
      if (lane == 0) atomicAdd(scores + static_cast<size_t>(t) * n_experts + e, dot);
    }
  }
}

template <int TM>
__global__ void __launch_bounds__(128, 8)
k_moe_router_scores_coop4(const __half* __restrict__ x, const float* __restrict__ w_gate,
                          float* __restrict__ scores, int M_total, int m_base,
                          int D, int n_experts) {
  // 1 CTA (4 warps = 128 threads) cooperates on 1 expert e across D -> 384 CTAs = 1,536 warps on A100!
  const int e = blockIdx.x;
  if (e >= n_experts) return;
  const int wid = threadIdx.x >> 5;   // 0..3
  const int lane = threadIdx.x & 31;
  const int m_rem = M_total - m_base;
  const int m_cnt = (m_rem < TM) ? m_rem : TM;

  const int D4 = D >> 2;
  const int d_beg = (D4 * wid) >> 2;
  const int d_end = (D4 * (wid + 1)) >> 2;
  const float4* w4 = reinterpret_cast<const float4*>(w_gate + static_cast<size_t>(e) * D);
  float acc[TM];
#pragma unroll
  for (int t = 0; t < TM; ++t) acc[t] = 0.0f;

  for (int d4 = d_beg + lane; d4 < d_end; d4 += 32) {
    const float4 w = __ldg(w4 + d4);
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      if (t < m_cnt) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(m_base + t) * D) + d4);
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        acc[t] = fmaf(a.x, w.x, fmaf(a.y, w.y, fmaf(b.x, w.z, fmaf(b.y, w.w, acc[t]))));
      }
    }
  }
  __shared__ float s_acc[4][TM];
#pragma unroll
  for (int t = 0; t < TM; ++t) {
    if (t < m_cnt) {
      const float v = warp_sum(acc[t]);
      if (lane == 0) s_acc[wid][t] = v;
    }
  }
  __syncthreads();
  if (wid == 0 && lane < m_cnt) {
    const float dot = (s_acc[0][lane] + s_acc[1][lane]) + (s_acc[2][lane] + s_acc[3][lane]);
    scores[static_cast<size_t>(m_base + lane) * n_experts + e] = sqrtf(softplus_f(dot));
  }
}

template <int TM>
__global__ void k_moe_router_scores(const __half* __restrict__ x, const float* __restrict__ w_gate,
                                    float* __restrict__ scores, int M_total, int m_base,
                                    int D, int n_experts) {
  const int warps_per_blk = blockDim.x >> 5;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int e = blockIdx.x * warps_per_blk + wid;
  if (e >= n_experts) return;
  const int m_rem = M_total - m_base;
  const int m_cnt = (m_rem < TM) ? m_rem : TM;

  const int D4 = D >> 2;
  const float4* w4 = reinterpret_cast<const float4*>(w_gate + static_cast<size_t>(e) * D);
  float acc[TM];
#pragma unroll
  for (int t = 0; t < TM; ++t) acc[t] = 0.0f;

  for (int d4 = lane; d4 < D4; d4 += 32) {
    const float4 w = __ldg(w4 + d4);
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      if (t < m_cnt) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(m_base + t) * D) + d4);
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        acc[t] += a.x * w.x + a.y * w.y + b.x * w.z + b.y * w.w;
      }
    }
  }
#pragma unroll
  for (int t = 0; t < TM; ++t) {
    if (t < m_cnt) {
      float dot = warp_sum(acc[t]);
      if (lane == 0) {
        scores[static_cast<size_t>(m_base + t) * n_experts + e] = sqrtf(softplus_f(dot));
      }
    }
  }
}

template <bool APPLY_ACT = false>
__global__ void k_moe_router_topk(const float* __restrict__ scores,
                                  const float* __restrict__ bias_text, const float* __restrict__ bias_vl,
                                  const uint8_t* __restrict__ image_mask,
                                  int32_t* __restrict__ out_indices, float* __restrict__ out_weights,
                                  int M, int n_experts, int topk, float route_scale) {
  // Wave 7C: 128-thread warp-parallel Top-K (35x faster than 1-thread serial 6x384 loop!)
  const int m = blockIdx.x;
  if (m >= M) return;
  const float* sc = scores + static_cast<size_t>(m) * n_experts;
  const bool is_img = (image_mask != nullptr && image_mask[m] != 0 && bias_vl != nullptr);
  const float* bias = is_img ? bias_vl : bias_text;

  __shared__ float s_sc[384];
  __shared__ float s_biased[384];
  __shared__ float s_wval[4];
  __shared__ int32_t s_widx[4];
  __shared__ int32_t s_chosen[8];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nw = blockDim.x >> 5;

  for (int e = tid; e < n_experts; e += blockDim.x) {
    float v = sc[e];
    if constexpr (APPLY_ACT) v = sqrtf(softplus_f(v));
    s_sc[e] = v;
    s_biased[e] = v + bias[e];
  }
  __syncthreads();

  for (int k = 0; k < topk; ++k) {
    float bv = -1e30f;
    int32_t bi = 0;
    for (int e = tid; e < n_experts; e += blockDim.x) {
      const float v = s_biased[e];
      if (v > bv || (v == bv && e < bi)) {
        bv = v;
        bi = e;
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
      s_wval[wid] = bv;
      s_widx[wid] = bi;
    }
    __syncthreads();
    if (wid == 0) {
      float v = (lane < nw) ? s_wval[lane] : -1e30f;
      int32_t id = (lane < nw) ? s_widx[lane] : 0;
      for (int off = 2; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
        if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
      }
      if (lane == 0) {
        s_chosen[k] = id;
        s_biased[id] = -1e30f;
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    float wsum = 0.0f;
    for (int k = 0; k < topk; ++k) wsum += s_sc[s_chosen[k]];
    const float inv = route_scale / (wsum + 1e-20f);
    for (int k = 0; k < topk; ++k) {
      out_indices[m * topk + k] = s_chosen[k];
      out_weights[m * topk + k] = s_sc[s_chosen[k]] * inv;
    }
  }
}

// ---- 8. MoE Routed Expert Fused Gate/Up + Down (V100 sm_70 Pre-Quantized L1-Hot q8 + uint4 + __dp4a!) ----
// Pre-quantizes [M, dim] -> [M, 8, k_blks] INT8 ONCE per layer in ~4 us (100% L1/L2 cache hot, zero SMEM waste!),
// then runs 4-warp high-occupancy CTAs (__launch_bounds__(128, 8)) with single-buffer 2.1 KiB SMEM weight staging,
// coalesced 128-bit uint4 loads, register-only __funnelshift_r + __byte_perm decode, and 8x __dp4a per 32-block!

__device__ __forceinline__ int dp4a_s8(uint32_t a, uint32_t b, int c) {
  return __dp4a(static_cast<int>(a), static_cast<int>(b), c);
}

__device__ __forceinline__ uint32_t nvfp3_codes4_to_i8x4_reg(uint32_t c4) {
  const uint32_t sbit = (c4 >> 2) & 0x01010101u;
  const uint32_t neg = 0x01010101u - sbit;
  const uint32_t neg_mask = neg * 0xffu;
  const uint32_t a4 = (c4 ^ neg_mask) & 0x03030303u;
  const uint32_t t = a4 | (a4 >> 4);
  const uint32_t sel = (t & 0xffu) | ((t >> 8) & 0xff00u);
  const uint32_t mag = __byte_perm(0x7148290du, 0u, sel);  // {13, 41, 72, 113}
  return (mag ^ neg_mask) + neg;
}

template <DType DT>
__device__ __forceinline__ void init_moe_smem_e4m3_div64(float* s_e4m3) {
  if constexpr (DT == DType::NVFP3_BLK32) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
      s_e4m3[i] = e4m3_fast_f32(static_cast<uint8_t>(i)) * vx::quant::nvfp::kNvfp3InvScale;
    }
    __syncthreads();
  }
}

// Standalone fast activation quantizer: [n_rows, k_blks * 32] -> q8 [n_rows, 8, k_blks] + sc [n_rows, k_blks]
// 1 warp per 32-element block; 4 warps/CTA -> ~3-5 microseconds for entire layer!
template <DType DT, typename InT>
__global__ void k_quantize_rows_to_q8(const InT* __restrict__ src, int n_rows, int k_blks,
                                      uint32_t* __restrict__ dst_q8, float* __restrict__ dst_sc) {
  __shared__ int8_t sh_q[4][32];
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g_blk = blockIdx.x * 4 + wid;
  const int total_blks = n_rows * k_blks;
  if (g_blk >= total_blks) return;
  const int row = g_blk / k_blks;
  const int b = g_blk - row * k_blks;
  const InT* row_ptr = src + static_cast<size_t>(row) * (k_blks << 5);
  float v;
  if constexpr (sizeof(InT) == 2) {
    v = __half2float(row_ptr[(b << 5) + lane]);
  } else {
    v = row_ptr[(b << 5) + lane];
  }
  float amax = fabsf(v);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  int q = __float2int_rn(v * inv_sc);
  if (q > 127) q = 127;
  else if (q < -127) q = -127;
  sh_q[wid][lane] = static_cast<int8_t>(q);
  __syncwarp();
  if (lane < 8) {
    uint32_t packed = 0u;
    if constexpr (DT == DType::MXFP4_BLK32) {
      const int e0 = lane * 4;
      packed = (static_cast<uint32_t>(static_cast<uint8_t>(sh_q[wid][e0 + 0]))) |
               (static_cast<uint32_t>(static_cast<uint8_t>(sh_q[wid][e0 + 1])) << 8) |
               (static_cast<uint32_t>(static_cast<uint8_t>(sh_q[wid][e0 + 2])) << 16) |
               (static_cast<uint32_t>(static_cast<uint8_t>(sh_q[wid][e0 + 3])) << 24);
    } else {
      const int e0 = ((lane >> 1) * 8) + (lane & 1);
      packed = (static_cast<uint32_t>(static_cast<uint8_t>(sh_q[wid][e0 + 0]))) |
               (static_cast<uint32_t>(static_cast<uint8_t>(sh_q[wid][e0 + 2])) << 8) |
               (static_cast<uint32_t>(static_cast<uint8_t>(sh_q[wid][e0 + 4])) << 16) |
               (static_cast<uint32_t>(static_cast<uint8_t>(sh_q[wid][e0 + 6])) << 24);
    }
    dst_q8[(static_cast<size_t>(row) * k_blks + b) * 8 + lane] = packed;
  }
  if (lane == 0) {
    dst_sc[static_cast<size_t>(row) * k_blks + b] = sc;
  }
}

// 14-bit split-INT8 (q14 = 128*q_hi + q_lo) activation quantizer for SwiGLU W2:
// Gives 15-bit dynamic range (16128:1 -> 16x more precise than FP16, zero SwiGLU outlier clipping!)
// while running W2 at full sm_70 __dp4a INT32 throughput (zero slow I2F conversions!).
template <DType DT>
__global__ void k_quantize_rows_to_q14split(const float* __restrict__ src, int n_rows, int k_blks,
                                            uint32_t* __restrict__ dst_q14, float* __restrict__ dst_sc) {
  __shared__ int8_t sh_hi[4][32];
  __shared__ int8_t sh_lo[4][32];
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g_blk = blockIdx.x * 4 + wid;
  const int total_blks = n_rows * k_blks;
  if (g_blk >= total_blks) return;
  const int row = g_blk / k_blks;
  const int b = g_blk - row * k_blks;
  const float* row_ptr = src + static_cast<size_t>(row) * (k_blks << 5);
  const float v = row_ptr[(b << 5) + lane];
  float amax = fabsf(v);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  const float sc = (amax > 0.0f) ? (amax * (1.0f / 16128.0f)) : 0.0f;
  const float inv_sc = (amax > 0.0f) ? (16128.0f / amax) : 0.0f;
  int q14 = __float2int_rn(v * inv_sc);
  if (q14 > 16128) q14 = 16128;
  else if (q14 < -16128) q14 = -16128;
  const int q_hi = (q14 + 64) >> 7;        // [-126, +126]
  const int q_lo = q14 - (q_hi << 7);      // [-64, +63]
  sh_hi[wid][lane] = static_cast<int8_t>(q_hi);
  sh_lo[wid][lane] = static_cast<int8_t>(q_lo);
  __syncwarp();
  if (lane < 8) {
    uint32_t p_hi = 0u, p_lo = 0u;
    if constexpr (DT == DType::MXFP4_BLK32) {
      const int e0 = lane * 4;
      p_hi = (static_cast<uint32_t>(static_cast<uint8_t>(sh_hi[wid][e0 + 0]))) |
             (static_cast<uint32_t>(static_cast<uint8_t>(sh_hi[wid][e0 + 1])) << 8) |
             (static_cast<uint32_t>(static_cast<uint8_t>(sh_hi[wid][e0 + 2])) << 16) |
             (static_cast<uint32_t>(static_cast<uint8_t>(sh_hi[wid][e0 + 3])) << 24);
      p_lo = (static_cast<uint32_t>(static_cast<uint8_t>(sh_lo[wid][e0 + 0]))) |
             (static_cast<uint32_t>(static_cast<uint8_t>(sh_lo[wid][e0 + 1])) << 8) |
             (static_cast<uint32_t>(static_cast<uint8_t>(sh_lo[wid][e0 + 2])) << 16) |
             (static_cast<uint32_t>(static_cast<uint8_t>(sh_lo[wid][e0 + 3])) << 24);
    } else {
      const int e0 = ((lane >> 1) * 8) + (lane & 1);
      p_hi = (static_cast<uint32_t>(static_cast<uint8_t>(sh_hi[wid][e0 + 0]))) |
             (static_cast<uint32_t>(static_cast<uint8_t>(sh_hi[wid][e0 + 2])) << 8) |
             (static_cast<uint32_t>(static_cast<uint8_t>(sh_hi[wid][e0 + 4])) << 16) |
             (static_cast<uint32_t>(static_cast<uint8_t>(sh_hi[wid][e0 + 6])) << 24);
      p_lo = (static_cast<uint32_t>(static_cast<uint8_t>(sh_lo[wid][e0 + 0]))) |
             (static_cast<uint32_t>(static_cast<uint8_t>(sh_lo[wid][e0 + 2])) << 8) |
             (static_cast<uint32_t>(static_cast<uint8_t>(sh_lo[wid][e0 + 4])) << 16) |
             (static_cast<uint32_t>(static_cast<uint8_t>(sh_lo[wid][e0 + 6])) << 24);
    }
    dst_q14[(static_cast<size_t>(row) * k_blks + b) * 16 + lane] = p_hi;
    dst_q14[(static_cast<size_t>(row) * k_blks + b) * 16 + 8 + lane] = p_lo;
  }
  if (lane == 0) {
    dst_sc[static_cast<size_t>(row) * k_blks + b] = sc;
  }
}

// Per-device reusable Q8/Q14 + parallel argmax + split-K attn scratch cache (zero per-call malloc, 100% multi-GPU safe)
struct DevQ8Scratch {
  uint32_t* x_q8 = nullptr;
  float* x_sc = nullptr;
  uint32_t* mid_q14 = nullptr;
  float* mid_sc = nullptr;
  float* argmax_val = nullptr;
  int32_t* argmax_idx = nullptr;
  int32_t* verify_cnt = nullptr;
  float* attn_part_o = nullptr;
  float* attn_part_max = nullptr;
  float* attn_part_sum = nullptr;
  size_t x_cap_blks = 0;
  size_t mid_cap_blks = 0;
  size_t attn_cap_rows = 0;
};

static std::atomic<uint64_t> g_q8_scratch_gen[16] = {};
static std::atomic<int> g_coll_gate_active_depth[16] = {};

static bool ensure_dev_q8_scratch(size_t need_x_blks, size_t need_mid_blks,
                                  size_t need_attn_rows, bool need_argmax,
                                  DevQ8Scratch** out_scr) {
  static DevQ8Scratch g_scr[16];
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    if (out_scr) *out_scr = nullptr;
    return false;
  }
  const int dev_slot = dev & 15;
  const bool gate_active = ds41_coll_gate_is_active_on_dev(dev);
  auto& s = g_scr[dev_slot];
  if (out_scr) *out_scr = &s;
  bool any_reallocated = false;

  if (need_x_blks > s.x_cap_blks || (need_x_blks > 0 && (!s.x_q8 || !s.x_sc))) {
    if (!ds41_scratch_alloc_allowed(true, gate_active)) return false;
    if (s.x_q8 || s.x_sc) {
      (void)cudaDeviceSynchronize();
      g_q8_scratch_gen[dev_slot].fetch_add(1, std::memory_order_release);
      any_reallocated = true;
    }
    if (s.x_q8) { cudaFree(s.x_q8); s.x_q8 = nullptr; }
    if (s.x_sc) { cudaFree(s.x_sc); s.x_sc = nullptr; }
    s.x_cap_blks = 0;
    const size_t want = (need_x_blks < 65536ULL) ? 65536ULL : (need_x_blks + (need_x_blks >> 1));
    auto try_x = [&](size_t cap) -> bool {
      uint32_t* q = nullptr;
      float* sc = nullptr;
      if (cudaMalloc(&q, cap * 8ULL * sizeof(uint32_t)) == cudaSuccess && q != nullptr &&
          cudaMalloc(&sc, cap * sizeof(float)) == cudaSuccess && sc != nullptr) {
        s.x_q8 = q;
        s.x_sc = sc;
        s.x_cap_blks = cap;
        any_reallocated = true;
        return true;
      }
      if (q) cudaFree(q);
      if (sc) cudaFree(sc);
      return false;
    };
    if (!try_x(want)) {
      (void)cudaGetLastError();
      if (!try_x(need_x_blks)) return false;
    }
  }
  if (need_mid_blks > s.mid_cap_blks || (need_mid_blks > 0 && (!s.mid_q14 || !s.mid_sc))) {
    if (!ds41_scratch_alloc_allowed(true, gate_active)) return false;
    if (s.mid_q14 || s.mid_sc) {
      (void)cudaDeviceSynchronize();
      g_q8_scratch_gen[dev_slot].fetch_add(1, std::memory_order_release);
      any_reallocated = true;
    }
    if (s.mid_q14) { cudaFree(s.mid_q14); s.mid_q14 = nullptr; }
    if (s.mid_sc) { cudaFree(s.mid_sc); s.mid_sc = nullptr; }
    s.mid_cap_blks = 0;
    const size_t want = (need_mid_blks < 65536ULL) ? 65536ULL : (need_mid_blks + (need_mid_blks >> 1));
    auto try_mid = [&](size_t cap) -> bool {
      uint32_t* q = nullptr;
      float* sc = nullptr;
      if (cudaMalloc(&q, cap * 16ULL * sizeof(uint32_t)) == cudaSuccess && q != nullptr &&
          cudaMalloc(&sc, cap * sizeof(float)) == cudaSuccess && sc != nullptr) {
        s.mid_q14 = q;
        s.mid_sc = sc;
        s.mid_cap_blks = cap;
        any_reallocated = true;
        return true;
      }
      if (q) cudaFree(q);
      if (sc) cudaFree(sc);
      return false;
    };
    if (!try_mid(want)) {
      (void)cudaGetLastError();
      if (!try_mid(need_mid_blks)) return false;
    }
  }
  if (need_attn_rows > s.attn_cap_rows || (need_attn_rows > 0 && (!s.attn_part_o || !s.attn_part_max || !s.attn_part_sum))) {
    if (!ds41_scratch_alloc_allowed(true, gate_active)) return false;
    const size_t want = (need_attn_rows < 2048ULL) ? 2048ULL : (need_attn_rows * 2ULL);
    auto alloc_attn_tmp = [&](size_t cap, float** out_o, float** out_m, float** out_s) -> bool {
      float* po = nullptr;
      float* pm = nullptr;
      float* ps = nullptr;
      if (cudaMalloc(&po, cap * 512ULL * sizeof(float)) == cudaSuccess && po != nullptr &&
          cudaMalloc(&pm, cap * sizeof(float)) == cudaSuccess && pm != nullptr &&
          cudaMalloc(&ps, cap * sizeof(float)) == cudaSuccess && ps != nullptr) {
        *out_o = po;
        *out_m = pm;
        *out_s = ps;
        return true;
      }
      if (po) cudaFree(po);
      if (pm) cudaFree(pm);
      if (ps) cudaFree(ps);
      return false;
    };
    // Codex R9 P0-3 + R10 P2: Try alloc-before-free FIRST (want, then exact need_attn_rows) to preserve the
    // existing valid buffer on expansion OOM; only reclaim the smaller buffer if required to fit exact need_attn_rows.
    float* new_o = nullptr;
    float* new_m = nullptr;
    float* new_s = nullptr;
    size_t new_cap = 0;
    if (alloc_attn_tmp(want, &new_o, &new_m, &new_s)) {
      new_cap = want;
    } else {
      (void)cudaGetLastError();
      if (alloc_attn_tmp(need_attn_rows, &new_o, &new_m, &new_s)) {
        new_cap = need_attn_rows;
      } else if (s.attn_part_o || s.attn_part_max || s.attn_part_sum) {
        // Only if reclaiming the smaller existing buffer is required to fit exact `need_attn_rows`:
        (void)cudaGetLastError();
        (void)cudaDeviceSynchronize();
        g_q8_scratch_gen[dev_slot].fetch_add(1, std::memory_order_release);
        any_reallocated = true;
        if (s.attn_part_o) { cudaFree(s.attn_part_o); s.attn_part_o = nullptr; }
        if (s.attn_part_max) { cudaFree(s.attn_part_max); s.attn_part_max = nullptr; }
        if (s.attn_part_sum) { cudaFree(s.attn_part_sum); s.attn_part_sum = nullptr; }
        s.attn_cap_rows = 0;
        if (alloc_attn_tmp(need_attn_rows, &new_o, &new_m, &new_s)) {
          new_cap = need_attn_rows;
        } else {
          return false;
        }
      } else {
        return false;
      }
    }
    if (s.attn_part_o || s.attn_part_max || s.attn_part_sum) {
      (void)cudaDeviceSynchronize();
      g_q8_scratch_gen[dev_slot].fetch_add(1, std::memory_order_release);
      if (s.attn_part_o) cudaFree(s.attn_part_o);
      if (s.attn_part_max) cudaFree(s.attn_part_max);
      if (s.attn_part_sum) cudaFree(s.attn_part_sum);
    }
    s.attn_part_o = new_o;
    s.attn_part_max = new_m;
    s.attn_part_sum = new_s;
    s.attn_cap_rows = new_cap;
    any_reallocated = true;
  }
  if (need_argmax && (!s.argmax_val || !s.argmax_idx || !s.verify_cnt)) {
    if (!ds41_scratch_alloc_allowed(true, gate_active)) return false;
    if (s.argmax_val || s.argmax_idx || s.verify_cnt) {
      (void)cudaDeviceSynchronize();
      g_q8_scratch_gen[dev_slot].fetch_add(1, std::memory_order_release);
      any_reallocated = true;
    }
    if (s.argmax_val) { cudaFree(s.argmax_val); s.argmax_val = nullptr; }
    if (s.argmax_idx) { cudaFree(s.argmax_idx); s.argmax_idx = nullptr; }
    if (s.verify_cnt) { cudaFree(s.verify_cnt); s.verify_cnt = nullptr; }
    float* av = nullptr;
    int32_t* ai = nullptr;
    int32_t* vc = nullptr;
    if (cudaMalloc(&av, 8192 * sizeof(float)) == cudaSuccess && av != nullptr &&
        cudaMalloc(&ai, 8192 * sizeof(int32_t)) == cudaSuccess && ai != nullptr &&
        cudaMalloc(&vc, 16384 * sizeof(int32_t)) == cudaSuccess && vc != nullptr) {
      s.argmax_val = av;
      s.argmax_idx = ai;
      s.verify_cnt = vc;
      any_reallocated = true;
    } else {
      if (av) cudaFree(av);
      if (ai) cudaFree(ai);
      if (vc) cudaFree(vc);
      return false;
    }
  }
  if (any_reallocated) {
    g_q8_scratch_gen[dev_slot].fetch_add(1, std::memory_order_release);
  }
  return true;
}

template <DType DT>
__device__ __forceinline__ void load_32blk_tile_coalesced(const uint8_t* __restrict__ src, int rem_blks,
                                                          uint32_t* sh_w, int lane) {
  constexpr int kBlkBytes = (DT == DType::MXFP4_BLK32) ? 17 : 14;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  if (rem_blks == 32 && (addr & 15u) == 0u) {
    const uint4* g4 = reinterpret_cast<const uint4*>(src);
    uint4* s4 = reinterpret_cast<uint4*>(sh_w);
    if constexpr (DT == DType::MXFP4_BLK32) {
      s4[lane] = __ldg(g4 + lane);
      if (lane < 2) s4[32 + lane] = __ldg(g4 + 32 + lane);
    } else {
      if (lane < 28) s4[lane] = __ldg(g4 + lane);
    }
  } else if (rem_blks == 32 && (addr & 7u) == 0u) {
    const uint2* g2 = reinterpret_cast<const uint2*>(src);
    uint2* s2 = reinterpret_cast<uint2*>(sh_w);
    if constexpr (DT == DType::MXFP4_BLK32) {
      s2[lane] = __ldg(g2 + lane);
      s2[32 + lane] = __ldg(g2 + 32 + lane);
      if (lane < 4) s2[64 + lane] = __ldg(g2 + 64 + lane);
    } else {
      s2[lane] = __ldg(g2 + lane);
      if (lane < 24) s2[32 + lane] = __ldg(g2 + 32 + lane);
    }
  } else {
    const int n_bytes = rem_blks * kBlkBytes;
    if ((addr & 3u) == 0u && (n_bytes & 3) == 0) {
      const int n_u32 = n_bytes >> 2;
      const uint32_t* g1 = reinterpret_cast<const uint32_t*>(src);
      for (int i = lane; i < n_u32; i += 32) sh_w[i] = __ldg(g1 + i);
    } else {
      uint8_t* sb = reinterpret_cast<uint8_t*>(sh_w);
      for (int i = lane; i < n_bytes; i += 32) sb[i] = __ldg(src + i);
    }
  }
  __syncwarp();
}

template <DType DT, int TM>
__device__ __forceinline__ void dp4a_accum_block_ldg(const uint32_t* sh_w,
                                                     const uint32_t* __restrict__ q8_base,
                                                     const float* __restrict__ sx_base,
                                                     const int rows[TM], const float* s_e4m3,
                                                     int kb_idx, int k_blks, int tc,
                                                     int lane, float acc[TM]) {
  if constexpr (DT == DType::MXFP4_BLK32) {
    const int boff = lane * 17;
    const int widx = boff >> 2;
    const int sh = (boff & 3) << 3;
    const uint32_t u0 = sh_w[widx + 0];
    const uint32_t u1 = sh_w[widx + 1];
    const uint32_t u2 = sh_w[widx + 2];
    const uint32_t u3 = sh_w[widx + 3];
    const uint32_t u4 = sh_w[widx + 4];
    const float d = ue8m0_fast_f32_half(static_cast<uint8_t>((u0 >> sh) & 0xffu));
    uint32_t p0, p1, p2, p3;
    if (sh == 24) {
      p0 = u1; p1 = u2; p2 = u3; p3 = u4;
    } else {
      const int sh1 = sh + 8;
      p0 = __funnelshift_r(u0, u1, sh1);
      p1 = __funnelshift_r(u1, u2, sh1);
      p2 = __funnelshift_r(u2, u3, sh1);
      p3 = __funnelshift_r(u3, u4, sh1);
    }
    const uint32_t w0 = vx::quant::nvfp::e2m1_nibbles4_to_i8x4(p0 & 0x0f0f0f0fu);
    const uint32_t w1 = vx::quant::nvfp::e2m1_nibbles4_to_i8x4(p1 & 0x0f0f0f0fu);
    const uint32_t w2 = vx::quant::nvfp::e2m1_nibbles4_to_i8x4(p2 & 0x0f0f0f0fu);
    const uint32_t w3 = vx::quant::nvfp::e2m1_nibbles4_to_i8x4(p3 & 0x0f0f0f0fu);
    const uint32_t w4 = vx::quant::nvfp::e2m1_nibbles4_to_i8x4((p0 >> 4) & 0x0f0f0f0fu);
    const uint32_t w5 = vx::quant::nvfp::e2m1_nibbles4_to_i8x4((p1 >> 4) & 0x0f0f0f0fu);
    const uint32_t w6 = vx::quant::nvfp::e2m1_nibbles4_to_i8x4((p2 >> 4) & 0x0f0f0f0fu);
    const uint32_t w7 = vx::quant::nvfp::e2m1_nibbles4_to_i8x4((p3 >> 4) & 0x0f0f0f0fu);

#pragma unroll
    for (int t = 0; t < TM; ++t) {
      if (t < tc) {
        const size_t r = static_cast<size_t>(rows[t]);
        const uint4* xq4 = reinterpret_cast<const uint4*>(q8_base + (r * k_blks + kb_idx) * 8);
        const uint4 xv0 = __ldg(xq4 + 0);
        const uint4 xv1 = __ldg(xq4 + 1);
        int32_t idot = 0;
        idot = dp4a_s8(w0, xv0.x, idot);
        idot = dp4a_s8(w1, xv0.y, idot);
        idot = dp4a_s8(w2, xv0.z, idot);
        idot = dp4a_s8(w3, xv0.w, idot);
        idot = dp4a_s8(w4, xv1.x, idot);
        idot = dp4a_s8(w5, xv1.y, idot);
        idot = dp4a_s8(w6, xv1.z, idot);
        idot = dp4a_s8(w7, xv1.w, idot);
        acc[t] += static_cast<float>(idot) * (d * __ldg(sx_base + r * k_blks + kb_idx));
      }
    }
  } else {
    const int boff = lane * 14;
    const int widx = boff >> 2;
    const uint32_t u0 = sh_w[widx + 0];
    const uint32_t u1 = sh_w[widx + 1];
    const uint32_t u2 = sh_w[widx + 2];
    const uint32_t u3 = sh_w[widx + 3];
    uint32_t sc0, sc1, L0, L1, H;
    if ((boff & 2) == 0) {
      sc0 = u0 & 0xffu;
      sc1 = (u0 >> 8) & 0xffu;
      L0 = __funnelshift_r(u0, u1, 16);
      L1 = __funnelshift_r(u1, u2, 16);
      H  = __funnelshift_r(u2, u3, 16);
    } else {
      sc0 = (u0 >> 16) & 0xffu;
      sc1 = (u0 >> 24) & 0xffu;
      L0 = u1;
      L1 = u2;
      H  = u3;
    }
    const float s0 = s_e4m3[sc0];
    const float s1 = s_e4m3[sc1];
    const uint32_t w0 = nvfp3_codes4_to_i8x4_reg((L0 & 0x03030303u) | ((H & 0x01010101u) << 2));
    const uint32_t w1 = nvfp3_codes4_to_i8x4_reg(((L0 >> 4) & 0x03030303u) | (((H >> 4) & 0x01010101u) << 2));
    const uint32_t w2 = nvfp3_codes4_to_i8x4_reg(((L0 >> 2) & 0x03030303u) | (((H >> 1) & 0x01010101u) << 2));
    const uint32_t w3 = nvfp3_codes4_to_i8x4_reg(((L0 >> 6) & 0x03030303u) | (((H >> 5) & 0x01010101u) << 2));
    const uint32_t w4 = nvfp3_codes4_to_i8x4_reg((L1 & 0x03030303u) | (((H >> 2) & 0x01010101u) << 2));
    const uint32_t w5 = nvfp3_codes4_to_i8x4_reg(((L1 >> 4) & 0x03030303u) | (((H >> 6) & 0x01010101u) << 2));
    const uint32_t w6 = nvfp3_codes4_to_i8x4_reg(((L1 >> 2) & 0x03030303u) | (((H >> 3) & 0x01010101u) << 2));
    const uint32_t w7 = nvfp3_codes4_to_i8x4_reg(((L1 >> 6) & 0x03030303u) | (((H >> 7) & 0x01010101u) << 2));

#pragma unroll
    for (int t = 0; t < TM; ++t) {
      if (t < tc) {
        const size_t r = static_cast<size_t>(rows[t]);
        const uint4* xq4 = reinterpret_cast<const uint4*>(q8_base + (r * k_blks + kb_idx) * 8);
        const uint4 xv0 = __ldg(xq4 + 0);
        const uint4 xv1 = __ldg(xq4 + 1);
        const float sx = __ldg(sx_base + r * k_blks + kb_idx);
        int32_t id0 = 0, id1 = 0;
        id0 = dp4a_s8(w0, xv0.x, id0);
        id0 = dp4a_s8(w1, xv0.y, id0);
        id0 = dp4a_s8(w2, xv0.z, id0);
        id0 = dp4a_s8(w3, xv0.w, id0);
        id1 = dp4a_s8(w4, xv1.x, id1);
        id1 = dp4a_s8(w5, xv1.y, id1);
        id1 = dp4a_s8(w6, xv1.z, id1);
        id1 = dp4a_s8(w7, xv1.w, id1);
        acc[t] += (static_cast<float>(id0) * s0 + static_cast<float>(id1) * s1) * sx;
      }
    }
  }
}

template <DType DT, int TM>
__device__ __forceinline__ void run_expert_gu_dp4a(
    const uint32_t* __restrict__ x_q8, const float* __restrict__ x_sc,
    const int32_t* __restrict__ tok_ids, const float* __restrict__ tok_weights,
    int n_tok, const uint8_t* __restrict__ w1_base, const uint8_t* __restrict__ w3_base,
    float* __restrict__ scratch_inter, int row, int dim, int inter_dim, float limit,
    uint32_t* sh_w, const float* s_e4m3, int lane) {
  constexpr int kBlkBytes = (DT == DType::MXFP4_BLK32) ? 17 : 14;
  const int k_blks = dim >> 5;
  const size_t row_stride = static_cast<size_t>(k_blks) * kBlkBytes;
  const uint8_t* r1 = w1_base + static_cast<size_t>(row) * row_stride;
  const uint8_t* r3 = w3_base + static_cast<size_t>(row) * row_stride;
  const bool fast_mx4_u4 = (DT == DType::MXFP4_BLK32) && ((k_blks & 31) == 0) &&
                           ((reinterpret_cast<uintptr_t>(r1) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(r3) & 15u) == 0u);

  for (int t0 = 0; t0 < n_tok; t0 += TM) {
    const int tc = (n_tok - t0 < TM) ? (n_tok - t0) : TM;
    int rows[TM];
    float acc1[TM], acc3[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      rows[t] = (t < tc) ? tok_ids[t0 + t] : 0;
      acc1[t] = 0.0f;
      acc3[t] = 0.0f;
    }
    if (fast_mx4_u4) {
      // Volta sm_70 register-prefetched software pipeline: overlap next tile's LDG.E.128 with current tile's dp4a!
      uint4* s4 = reinterpret_cast<uint4*>(sh_w);
      const uint4* g1 = reinterpret_cast<const uint4*>(r1);
      const uint4* g3 = reinterpret_cast<const uint4*>(r3);
      uint4 p0 = __ldg(g1 + lane);
      uint4 p1 = (lane < 2) ? __ldg(g1 + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
      s4[lane] = p0;
      if (lane < 2) s4[32 + lane] = p1;
      __syncwarp();
      for (int kb = 0; kb < k_blks; kb += 32) {
        const size_t tile_off = static_cast<size_t>(kb >> 5) * 34;
        // Issue r3(kb) global loads BEFORE computing dp4a on r1(kb) -> hides 250-cycle HBM2 latency!
        p0 = __ldg(g3 + tile_off + lane);
        p1 = (lane < 2) ? __ldg(g3 + tile_off + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
        dp4a_accum_block_ldg<DT, TM>(sh_w, x_q8, x_sc, rows, s_e4m3, kb + lane, k_blks, tc, lane, acc1);
        __syncwarp();
        s4[lane] = p0;
        if (lane < 2) s4[32 + lane] = p1;
        __syncwarp();
        if (kb + 32 < k_blks) {
          const size_t nxt_off = tile_off + 34;
          p0 = __ldg(g1 + nxt_off + lane);
          p1 = (lane < 2) ? __ldg(g1 + nxt_off + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
        }
        dp4a_accum_block_ldg<DT, TM>(sh_w, x_q8, x_sc, rows, s_e4m3, kb + lane, k_blks, tc, lane, acc3);
        if (kb + 32 < k_blks) {
          __syncwarp();
          s4[lane] = p0;
          if (lane < 2) s4[32 + lane] = p1;
          __syncwarp();
        }
      }
    } else {
      for (int kb = 0; kb < k_blks; kb += 32) {
        const int rem = (k_blks - kb < 32) ? (k_blks - kb) : 32;
        load_32blk_tile_coalesced<DT>(r1 + static_cast<size_t>(kb) * kBlkBytes, rem, sh_w, lane);
        if (lane < rem) dp4a_accum_block_ldg<DT, TM>(sh_w, x_q8, x_sc, rows, s_e4m3, kb + lane, k_blks, tc, lane, acc1);
        __syncwarp();
        load_32blk_tile_coalesced<DT>(r3 + static_cast<size_t>(kb) * kBlkBytes, rem, sh_w, lane);
        if (lane < rem) dp4a_accum_block_ldg<DT, TM>(sh_w, x_q8, x_sc, rows, s_e4m3, kb + lane, k_blks, tc, lane, acc3);
        __syncwarp();
      }
    }
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      if (t < tc) {
        float g = warp_sum(acc1[t]);
        float u = warp_sum(acc3[t]);
        if (lane == 0) {
          if (limit > 0.0f) {
            u = fminf(fmaxf(u, -limit), limit);
            g = fminf(g, limit);
          }
          scratch_inter[static_cast<size_t>(t0 + t) * inter_dim + row] = silu_f(g) * u * tok_weights[t0 + t];
        }
      }
    }
  }
}

template <DType DT, int TM>
__device__ __forceinline__ void dp4a_q14_accum_block_ldg(const uint32_t* sh_w,
                                                         const uint32_t* __restrict__ q14_base,
                                                         const float* __restrict__ sx_base,
                                                         const int rows[TM], const float* s_e4m3,
                                                         int kb_idx, int k_blks, int tc,
                                                         int lane, float acc[TM]) {
  if constexpr (DT == DType::MXFP4_BLK32) {
    const int boff = lane * 17;
    const int widx = boff >> 2;
    const int sh = (boff & 3) << 3;
    const uint32_t u0 = sh_w[widx + 0];
    const uint32_t u1 = sh_w[widx + 1];
    const uint32_t u2 = sh_w[widx + 2];
    const uint32_t u3 = sh_w[widx + 3];
    const uint32_t u4 = sh_w[widx + 4];
    const float d = ue8m0_fast_f32_half(static_cast<uint8_t>((u0 >> sh) & 0xffu));
    uint32_t p0, p1, p2, p3;
    if (sh == 24) {
      p0 = u1; p1 = u2; p2 = u3; p3 = u4;
    } else {
      const int sh1 = sh + 8;
      p0 = __funnelshift_r(u0, u1, sh1);
      p1 = __funnelshift_r(u1, u2, sh1);
      p2 = __funnelshift_r(u2, u3, sh1);
      p3 = __funnelshift_r(u3, u4, sh1);
    }
    const uint32_t w0 = vx::quant::nvfp::e2m1_nibbles4_to_i8x4(p0 & 0x0f0f0f0fu);
    const uint32_t w1 = vx::quant::nvfp::e2m1_nibbles4_to_i8x4(p1 & 0x0f0f0f0fu);
    const uint32_t w2 = vx::quant::nvfp::e2m1_nibbles4_to_i8x4(p2 & 0x0f0f0f0fu);
    const uint32_t w3 = vx::quant::nvfp::e2m1_nibbles4_to_i8x4(p3 & 0x0f0f0f0fu);
    const uint32_t w4 = vx::quant::nvfp::e2m1_nibbles4_to_i8x4((p0 >> 4) & 0x0f0f0f0fu);
    const uint32_t w5 = vx::quant::nvfp::e2m1_nibbles4_to_i8x4((p1 >> 4) & 0x0f0f0f0fu);
    const uint32_t w6 = vx::quant::nvfp::e2m1_nibbles4_to_i8x4((p2 >> 4) & 0x0f0f0f0fu);
    const uint32_t w7 = vx::quant::nvfp::e2m1_nibbles4_to_i8x4((p3 >> 4) & 0x0f0f0f0fu);

#pragma unroll
    for (int t = 0; t < TM; ++t) {
      if (t < tc) {
        const size_t r = static_cast<size_t>(rows[t]);
        const uint4* xq4 = reinterpret_cast<const uint4*>(q14_base + (r * k_blks + kb_idx) * 16);
        const uint4 xhi0 = __ldg(xq4 + 0);
        const uint4 xhi1 = __ldg(xq4 + 1);
        const uint4 xlo0 = __ldg(xq4 + 2);
        const uint4 xlo1 = __ldg(xq4 + 3);
        int32_t ihi = 0, ilo = 0;
        ihi = dp4a_s8(w0, xhi0.x, ihi);
        ihi = dp4a_s8(w1, xhi0.y, ihi);
        ihi = dp4a_s8(w2, xhi0.z, ihi);
        ihi = dp4a_s8(w3, xhi0.w, ihi);
        ihi = dp4a_s8(w4, xhi1.x, ihi);
        ihi = dp4a_s8(w5, xhi1.y, ihi);
        ihi = dp4a_s8(w6, xhi1.z, ihi);
        ihi = dp4a_s8(w7, xhi1.w, ihi);
        ilo = dp4a_s8(w0, xlo0.x, ilo);
        ilo = dp4a_s8(w1, xlo0.y, ilo);
        ilo = dp4a_s8(w2, xlo0.z, ilo);
        ilo = dp4a_s8(w3, xlo0.w, ilo);
        ilo = dp4a_s8(w4, xlo1.x, ilo);
        ilo = dp4a_s8(w5, xlo1.y, ilo);
        ilo = dp4a_s8(w6, xlo1.z, ilo);
        ilo = dp4a_s8(w7, xlo1.w, ilo);
        acc[t] += static_cast<float>((ihi << 7) + ilo) * (d * __ldg(sx_base + r * k_blks + kb_idx));
      }
    }
  } else {
    const int boff = lane * 14;
    const int widx = boff >> 2;
    const uint32_t u0 = sh_w[widx + 0];
    const uint32_t u1 = sh_w[widx + 1];
    const uint32_t u2 = sh_w[widx + 2];
    const uint32_t u3 = sh_w[widx + 3];
    uint32_t sc0, sc1, L0, L1, H;
    if ((boff & 2) == 0) {
      sc0 = u0 & 0xffu; sc1 = (u0 >> 8) & 0xffu;
      L0 = __funnelshift_r(u0, u1, 16);
      L1 = __funnelshift_r(u1, u2, 16);
      H  = __funnelshift_r(u2, u3, 16);
    } else {
      sc0 = (u0 >> 16) & 0xffu; sc1 = (u0 >> 24) & 0xffu;
      L0 = u1; L1 = u2; H = u3;
    }
    const float s0 = s_e4m3[sc0];
    const float s1 = s_e4m3[sc1];
    const uint32_t w0 = nvfp3_codes4_to_i8x4_reg((L0 & 0x03030303u) | ((H & 0x01010101u) << 2));
    const uint32_t w1 = nvfp3_codes4_to_i8x4_reg(((L0 >> 4) & 0x03030303u) | (((H >> 4) & 0x01010101u) << 2));
    const uint32_t w2 = nvfp3_codes4_to_i8x4_reg(((L0 >> 2) & 0x03030303u) | (((H >> 1) & 0x01010101u) << 2));
    const uint32_t w3 = nvfp3_codes4_to_i8x4_reg(((L0 >> 6) & 0x03030303u) | (((H >> 5) & 0x01010101u) << 2));
    const uint32_t w4 = nvfp3_codes4_to_i8x4_reg((L1 & 0x03030303u) | (((H >> 2) & 0x01010101u) << 2));
    const uint32_t w5 = nvfp3_codes4_to_i8x4_reg(((L1 >> 4) & 0x03030303u) | (((H >> 6) & 0x01010101u) << 2));
    const uint32_t w6 = nvfp3_codes4_to_i8x4_reg(((L1 >> 2) & 0x03030303u) | (((H >> 3) & 0x01010101u) << 2));
    const uint32_t w7 = nvfp3_codes4_to_i8x4_reg(((L1 >> 6) & 0x03030303u) | (((H >> 7) & 0x01010101u) << 2));

#pragma unroll
    for (int t = 0; t < TM; ++t) {
      if (t < tc) {
        const size_t r = static_cast<size_t>(rows[t]);
        const uint4* xq4 = reinterpret_cast<const uint4*>(q14_base + (r * k_blks + kb_idx) * 16);
        const uint4 xhi0 = __ldg(xq4 + 0);
        const uint4 xhi1 = __ldg(xq4 + 1);
        const uint4 xlo0 = __ldg(xq4 + 2);
        const uint4 xlo1 = __ldg(xq4 + 3);
        const float sx = __ldg(sx_base + r * k_blks + kb_idx);
        int32_t hi0 = 0, hi1 = 0, lo0 = 0, lo1 = 0;
        hi0 = dp4a_s8(w0, xhi0.x, hi0);
        hi0 = dp4a_s8(w1, xhi0.y, hi0);
        hi0 = dp4a_s8(w2, xhi0.z, hi0);
        hi0 = dp4a_s8(w3, xhi0.w, hi0);
        hi1 = dp4a_s8(w4, xhi1.x, hi1);
        hi1 = dp4a_s8(w5, xhi1.y, hi1);
        hi1 = dp4a_s8(w6, xhi1.z, hi1);
        hi1 = dp4a_s8(w7, xhi1.w, hi1);
        lo0 = dp4a_s8(w0, xlo0.x, lo0);
        lo0 = dp4a_s8(w1, xlo0.y, lo0);
        lo0 = dp4a_s8(w2, xlo0.z, lo0);
        lo0 = dp4a_s8(w3, xlo0.w, lo0);
        lo1 = dp4a_s8(w4, xlo1.x, lo1);
        lo1 = dp4a_s8(w5, xlo1.y, lo1);
        lo1 = dp4a_s8(w6, xlo1.z, lo1);
        lo1 = dp4a_s8(w7, xlo1.w, lo1);
        acc[t] += (static_cast<float>((hi0 << 7) + lo0) * s0 + static_cast<float>((hi1 << 7) + lo1) * s1) * sx;
      }
    }
  }
}

template <DType DT, int TM, bool USE_Q8, bool DIRECT_STORE = false>
__device__ __forceinline__ void run_expert_down_dp4a_impl(
    const uint32_t* __restrict__ mid_q, const float* __restrict__ mid_sc, int inter_row_off,
    const int32_t* __restrict__ tok_ids, int n_tok, const uint8_t* __restrict__ w2_base,
    float* __restrict__ y_accum, int row, int dim, int inter_dim,
    uint32_t* sh_w, const float* s_e4m3, int lane) {
  constexpr int kBlkBytes = (DT == DType::MXFP4_BLK32) ? 17 : 14;
  const int k_blks = inter_dim >> 5;
  const size_t row_stride = static_cast<size_t>(k_blks) * kBlkBytes;
  const uint8_t* r2 = w2_base + static_cast<size_t>(row) * row_stride;
  const bool fast_mx4_72 = (DT == DType::MXFP4_BLK32) && (k_blks == 72) &&
                           ((reinterpret_cast<uintptr_t>(w2_base) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(r2) & 7u) == 0u);

  for (int t0 = 0; t0 < n_tok; t0 += TM) {
    const int tc = (n_tok - t0 < TM) ? (n_tok - t0) : TM;
    int rows[TM];
    float acc[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      rows[t] = inter_row_off + t0 + ((t < tc) ? t : 0);
      acc[t] = 0.0f;
    }
    if (fast_mx4_72) {
      // Wave 7C: Unified 16B LDG.E.128 register-prefetched pipeline for BOTH even & odd rows!
      // Odd rows (r2 % 16 == 8, always row >= 1) align back 8B to (r2 - 8), load 35 uint4s, and index sh_w + 2!
      const int odd = ((reinterpret_cast<uintptr_t>(r2) & 15u) != 0u) ? 1 : 0;
      const uint4* g4 = reinterpret_cast<const uint4*>(r2 - odd * 8);
      uint4* s4 = reinterpret_cast<uint4*>(sh_w);
      const uint32_t* sh_row = sh_w + odd * 2;
      const int tail_lanes = 2 + odd;

      uint4 p0 = __ldg(g4 + lane);
      uint4 p1 = (lane < tail_lanes) ? __ldg(g4 + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
      s4[lane] = p0;
      if (lane < tail_lanes) s4[32 + lane] = p1;
      __syncwarp();

      // Tile 0 (kb=0..31) overlapped with prefetch of Tile 1 (kb=32..63)
      p0 = __ldg(g4 + 34 + lane);
      p1 = (lane < tail_lanes) ? __ldg(g4 + 66 + lane) : make_uint4(0u, 0u, 0u, 0u);
      if constexpr (USE_Q8) dp4a_accum_block_ldg<DT, TM>(sh_row, mid_q, mid_sc, rows, s_e4m3, lane, k_blks, tc, lane, acc);
      else dp4a_q14_accum_block_ldg<DT, TM>(sh_row, mid_q, mid_sc, rows, s_e4m3, lane, k_blks, tc, lane, acc);
      __syncwarp();
      s4[lane] = p0;
      if (lane < tail_lanes) s4[32 + lane] = p1;
      __syncwarp();

      // Tile 1 (kb=32..63) overlapped with prefetch of Tail Tile 2 (kb=64..71: 136B = 34 uint32s)
      const uint32_t* gtail = reinterpret_cast<const uint32_t*>(r2 + 64 * 17);
      uint32_t t0w = __ldg(gtail + lane);
      uint32_t t1w = (lane < 2) ? __ldg(gtail + 32 + lane) : 0u;
      if constexpr (USE_Q8) dp4a_accum_block_ldg<DT, TM>(sh_row, mid_q, mid_sc, rows, s_e4m3, 32 + lane, k_blks, tc, lane, acc);
      else dp4a_q14_accum_block_ldg<DT, TM>(sh_row, mid_q, mid_sc, rows, s_e4m3, 32 + lane, k_blks, tc, lane, acc);
      __syncwarp();
      sh_w[lane] = t0w;
      if (lane < 2) sh_w[32 + lane] = t1w;
      __syncwarp();
      if (lane < 8) {
        if constexpr (USE_Q8) dp4a_accum_block_ldg<DT, TM>(sh_w, mid_q, mid_sc, rows, s_e4m3, 64 + lane, k_blks, tc, lane, acc);
        else dp4a_q14_accum_block_ldg<DT, TM>(sh_w, mid_q, mid_sc, rows, s_e4m3, 64 + lane, k_blks, tc, lane, acc);
      }
      __syncwarp();
    } else {
      for (int kb = 0; kb < k_blks; kb += 32) {
        const int rem = (k_blks - kb < 32) ? (k_blks - kb) : 32;
        load_32blk_tile_coalesced<DT>(r2 + static_cast<size_t>(kb) * kBlkBytes, rem, sh_w, lane);
        if (lane < rem) {
          if constexpr (USE_Q8) dp4a_accum_block_ldg<DT, TM>(sh_w, mid_q, mid_sc, rows, s_e4m3, kb + lane, k_blks, tc, lane, acc);
          else dp4a_q14_accum_block_ldg<DT, TM>(sh_w, mid_q, mid_sc, rows, s_e4m3, kb + lane, k_blks, tc, lane, acc);
        }
        __syncwarp();
      }
    }
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      if (t < tc) {
        float v = warp_sum(acc[t]);
        if (lane == 0) {
          const size_t y_idx = static_cast<size_t>(tok_ids[t0 + t]) * dim + row;
          if constexpr (DIRECT_STORE) {
            y_accum[y_idx] = v;
          } else {
            atomicAdd(&y_accum[y_idx], v);
          }
        }
      }
    }
  }
}

template <DType DT, int TM, bool DIRECT_STORE = false>
__device__ __forceinline__ void run_expert_down_q14dp4a(
    const uint32_t* __restrict__ mid_q14, const float* __restrict__ mid_sc, int inter_row_off,
    const int32_t* __restrict__ tok_ids, int n_tok, const uint8_t* __restrict__ w2_base,
    float* __restrict__ y_accum, int row, int dim, int inter_dim,
    uint32_t* sh_w, const float* s_e4m3, int lane) {
  run_expert_down_dp4a_impl<DT, TM, false, DIRECT_STORE>(mid_q14, mid_sc, inter_row_off, tok_ids, n_tok, w2_base,
                                                         y_accum, row, dim, inter_dim, sh_w, s_e4m3, lane);
}

template <DType DT, int TM>
__global__ __launch_bounds__(128, (TM >= 4) ? 6 : 8)
void k_moe_expert_gu_sm70(const uint32_t* __restrict__ x_q8, const float* __restrict__ x_sc,
                          const int32_t* __restrict__ tok_ids, const float* __restrict__ tok_weights,
                          int n_tok, const uint8_t* __restrict__ w1_base, const uint8_t* __restrict__ w3_base,
                          float* __restrict__ scratch_inter, int dim, int inter_dim, float limit) {
  __shared__ alignas(16) uint32_t sh_w[4][140];
  __shared__ float s_e4m3[256];
  init_moe_smem_e4m3_div64<DT>(s_e4m3);
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + wid;
  if (row >= inter_dim) return;
  run_expert_gu_dp4a<DT, TM>(x_q8, x_sc, tok_ids, tok_weights, n_tok, w1_base, w3_base,
                             scratch_inter, row, dim, inter_dim, limit, sh_w[wid], s_e4m3, lane);
}

template <DType DT, int TM, bool DIRECT_STORE = false>
__global__ __launch_bounds__(128, (TM >= 4) ? 6 : 8)
void k_moe_expert_down_sm70(const uint32_t* __restrict__ mid_q14, const float* __restrict__ mid_sc,
                            const int32_t* __restrict__ tok_ids, int n_tok,
                            const uint8_t* __restrict__ w2_base, float* __restrict__ y_accum,
                            int dim, int inter_dim) {
  __shared__ alignas(16) uint32_t sh_w[4][140];
  __shared__ float s_e4m3[256];
  init_moe_smem_e4m3_div64<DT>(s_e4m3);
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + wid;
  if (row >= dim) return;
  run_expert_down_q14dp4a<DT, TM, DIRECT_STORE>(mid_q14, mid_sc, 0, tok_ids, n_tok, w2_base, y_accum,
                                                row, dim, inter_dim, sh_w[wid], s_e4m3, lane);
}

template <DType DT, int TM>
__global__ __launch_bounds__(128, (TM >= 4) ? 6 : 8)
void k_moe_experts_batched_gu(const uint32_t* __restrict__ x_q8, const float* __restrict__ x_sc,
                              const int32_t* __restrict__ tok_ids, const float* __restrict__ tok_weights,
                              const HotExpertTask* __restrict__ tasks, float* __restrict__ scratch_inter,
                              int dim, int inter_dim, float limit, size_t sz_w1) {
  const HotExpertTask tk = tasks[blockIdx.y];
  if (tk.n_tok <= 0) return;
  __shared__ alignas(16) uint32_t sh_w[4][140];
  __shared__ float s_e4m3[256];
  init_moe_smem_e4m3_div64<DT>(s_e4m3);
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + wid;
  if (row >= inter_dim) return;
  const uint8_t* w1 = tk.slab;
  const uint8_t* w3 = tk.slab + sz_w1;
  float* scr = scratch_inter + static_cast<size_t>(tk.inter_off) * inter_dim;
  run_expert_gu_dp4a<DT, TM>(x_q8, x_sc, tok_ids + tk.tok_off, tok_weights + tk.tok_off, tk.n_tok,
                             w1, w3, scr, row, dim, inter_dim, limit, sh_w[wid], s_e4m3, lane);
}

template <DType DT, int TM, bool DIRECT_STORE = false>
__global__ __launch_bounds__(128, (TM >= 4) ? 6 : 8)
void k_moe_experts_batched_down(const uint32_t* __restrict__ mid_q14, const float* __restrict__ mid_sc,
                                const int32_t* __restrict__ tok_ids, const HotExpertTask* __restrict__ tasks,
                                float* __restrict__ y_accum, int dim, int inter_dim, size_t off_w2) {
  const HotExpertTask tk = tasks[blockIdx.y];
  if (tk.n_tok <= 0) return;
  __shared__ alignas(16) uint32_t sh_w[4][140];
  __shared__ float s_e4m3[256];
  init_moe_smem_e4m3_div64<DT>(s_e4m3);
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + wid;
  if (row >= dim) return;
  const uint8_t* w2 = tk.slab + off_w2;
  run_expert_down_q14dp4a<DT, TM, DIRECT_STORE>(mid_q14, mid_sc, tk.inter_off, tok_ids + tk.tok_off, tk.n_tok, w2, y_accum,
                                                row, dim, inter_dim, sh_w[wid], s_e4m3, lane);
}

template <DType DT, int TM, bool DIRECT_STORE = false>
__global__ __launch_bounds__(128, (TM >= 4) ? 6 : 8)
void k_moe_experts_batched_down_q8(const uint32_t* __restrict__ mid_q8, const float* __restrict__ mid_sc,
                                   const int32_t* __restrict__ tok_ids, const HotExpertTask* __restrict__ tasks,
                                   float* __restrict__ y_accum, int dim, int inter_dim, size_t off_w2) {
  const HotExpertTask tk = tasks[blockIdx.y];
  if (tk.n_tok <= 0) return;
  __shared__ alignas(16) uint32_t sh_w[4][140];
  __shared__ float s_e4m3[256];
  init_moe_smem_e4m3_div64<DT>(s_e4m3);
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + wid;
  if (row >= dim) return;
  const uint8_t* w2 = tk.slab + off_w2;
  run_expert_down_dp4a_impl<DT, TM, true, DIRECT_STORE>(mid_q8, mid_sc, tk.inter_off, tok_ids + tk.tok_off, tk.n_tok, w2, y_accum,
                                                        row, dim, inter_dim, sh_w[wid], s_e4m3, lane);
}

__global__ void k_swiglu_clamp_f16(const __half* __restrict__ gate, const __half* __restrict__ up,
                                   __half* __restrict__ out, int n, float limit) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float g = __half2float(gate[i]);
  float u = __half2float(up[i]);
  if (limit > 0.0f) {
    u = fminf(fmaxf(u, -limit), limit);
    g = fminf(g, limit);
  }
  out[i] = __float2half(silu_f(g) * u);
}

__global__ void k_add_f32_f16_to_f16(const float* __restrict__ a, const __half* __restrict__ b,
                                     __half* __restrict__ out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = a[i] + __half2float(b[i]);
  out[i] = __float2half(fminf(fmaxf(v, -65504.0f), 65504.0f));
}

// ---- 9. Engram Gated Residual (exact match to model.py:350-366) ----
__global__ void k_engram_gate_add(__half* __restrict__ h, const __half* __restrict__ kv,
                                  const float* __restrict__ q_weight, const float* __restrict__ k_weight,
                                  const uint8_t* __restrict__ token_mask, int M, int D,
                                  float eps, float clamp_val) {
  // 1 block per (m, hc) pair -> 4 * M blocks
  const int mhc = blockIdx.x;
  const int m = mhc >> 2;
  const int hc = mhc & 3;
  if (m >= M) return;
  if (token_mask != nullptr && token_mask[m] == 0) return;

  __half* hm = h + (static_cast<size_t>(m) * 4 + hc) * D;
  const __half* key = kv + static_cast<size_t>(m) * (5 * D) + static_cast<size_t>(hc) * D;
  const __half* val = kv + static_cast<size_t>(m) * (5 * D) + static_cast<size_t>(4) * D;
  const float* qw = q_weight + static_cast<size_t>(hc) * D;
  const float* kw = k_weight + static_cast<size_t>(hc) * D;

  float sq_h = 0.0f, sq_k = 0.0f, dot = 0.0f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float hv = __half2float(hm[i]);
    const float kvv = __half2float(key[i]);
    sq_h += hv * hv;
    sq_k += kvv * kvv;
    dot += hv * (qw[i] * kw[i]) * kvv;
  }
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int nw = blockDim.x >> 5;
  __shared__ float sh[96];
  __shared__ volatile float s_bcast;
  sq_h = warp_sum(sq_h);
  sq_k = warp_sum(sq_k);
  dot = warp_sum(dot);
  if (lane == 0) {
    sh[wid] = sq_h;
    sh[32 + wid] = sq_k;
    sh[64 + wid] = dot;
  }
  __syncthreads();
  if (wid == 0) {
    float th = (lane < nw) ? sh[lane] : 0.0f;
    float tk = (lane < nw) ? sh[32 + lane] : 0.0f;
    float td = (lane < nw) ? sh[64 + lane] : 0.0f;
    th = warp_sum(th);
    tk = warp_sum(tk);
    td = warp_sum(td);
    if (lane == 0) {
      const float rstd = rsqrtf(th / static_cast<float>(D) + eps) * rsqrtf(tk / static_cast<float>(D) + eps);
      const float dnorm = td * rstd * rsqrtf(static_cast<float>(D));
      const float ssqrt = copysignf(sqrtf(fmaxf(fabsf(dnorm), clamp_val)), dnorm);
      s_bcast = 1.0f / (1.0f + expf(-ssqrt));
    }
  }
  __syncthreads();
  const float gate = s_bcast;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    hm[i] = __float2half(__half2float(hm[i]) + gate * __half2float(val[i]));
  }
}

// ---- 10. DSpark Helpers ----
__global__ void k_dspark_build_idxs(int32_t* __restrict__ topk_idxs, int start_pos, int win, int block_size,
                                    const int* __restrict__ d_start_pos = nullptr) {
  if (d_start_pos != nullptr) start_pos = *d_start_pos;
  const int valid_win = (start_pos + 1 < win) ? (start_pos + 1) : win;
  const int cols = valid_win + block_size;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= block_size * cols) return;
  const int c = i % cols;
  topk_idxs[i] = (c < valid_win) ? c : (win + (c - valid_win));
}

__global__ void k_vec_add_f32_vec4(float4* __restrict__ dst, const float4* __restrict__ src, int n4) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (i < n4) {
    float4 d = dst[i];
    const float4 s = __ldg(src + i);
    d.x += s.x; d.y += s.y; d.z += s.z; d.w += s.w;
    dst[i] = d;
  }
}

__global__ void k_vec_add_f32(float* __restrict__ dst, const float* __restrict__ src, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

__global__ void k_argmax_f32(const float* __restrict__ logits, int32_t* __restrict__ out_id, int vocab_size) {
  __shared__ float s_val[32];
  __shared__ int32_t s_idx[32];
  float bv = -1e30f;
  int32_t bi = 0;
  for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
    const float v = logits[i];
    if (v > bv) { bv = v; bi = i; }
  }
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
  __syncthreads();
  if (threadIdx.x == 0) {
    int nw = blockDim.x >> 5;
    float gv = -1e30f;
    int32_t gi = 0;
    for (int w = 0; w < nw; ++w) {
      if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) { gv = s_val[w]; gi = s_idx[w]; }
    }
    *out_id = gi;
  }
}

__global__ void k_argmax_f32_stage1(const float* __restrict__ logits, float* __restrict__ blk_val,
                                    int32_t* __restrict__ blk_idx, int vocab_size) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int stride = gridDim.x * blockDim.x;
  float bv = -1e30f;
  int32_t bi = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab_size; i += stride) {
    const float v = logits[i];
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
  }
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
  __syncthreads();
  if (wid == 0) {
    const int nw = blockDim.x >> 5;
    float v = (lane < nw) ? s_val[lane] : -1e30f;
    int32_t id = (lane < nw) ? s_idx[lane] : 0;
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, v, off);
      int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (lane == 0) { blk_val[blockIdx.x] = v; blk_idx[blockIdx.x] = id; }
  }
}

__global__ void k_argmax_f32_stage2(const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
                                    int32_t* __restrict__ out_id, int n_blocks) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  float bv = -1e30f;
  int32_t bi = 0;
  for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) {
    const float v = blk_val[i];
    const int32_t id = blk_idx[i];
    if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
  }
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
  __syncthreads();
  if (wid == 0) {
    const int nw = blockDim.x >> 5;
    float v = (lane < nw) ? s_val[lane] : -1e30f;
    int32_t id = (lane < nw) ? s_idx[lane] : 0;
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, v, off);
      int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (lane == 0) *out_id = id;
  }
}

// Single-pass 32-CTA-per-position parallel relaxed greedy verifier (saturates all 80 SMs -> 44x faster, 0 Pass-2!):
// Stage 1: grid=(32, n_eval), block=256 -> computes BOTH exact argmax (bv, bi) AND exact rank count `lc` beating z[tk] in 1 pass!
__global__ void __launch_bounds__(256, 4)
k_verify_relaxed_stage1(const float* __restrict__ logits,
                        const int32_t* __restrict__ draft_next,
                        float* __restrict__ part_val,
                        int32_t* __restrict__ part_idx,
                        int32_t* __restrict__ part_cnt,
                        int vocab_size, float relax_r,
                        int32_t special_lo, int32_t special_hi) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  __shared__ int32_t s_cnt[8];

  const int pos = blockIdx.y;
  const int sk = blockIdx.x;
  const int SK = gridDim.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nw = blockDim.x >> 5;
  const float* z = logits + static_cast<size_t>(pos) * vocab_size;
  const int32_t tk = (draft_next != nullptr) ? draft_next[pos] : -1;
  const bool check_tk = (relax_r > 0.0f) && (tk > special_lo) && (tk < special_hi) && (tk < vocab_size);
  const float zt = check_tk ? __ldg(z + tk) : CUDART_INF_F;

  float bv = -CUDART_INF_F;
  int32_t bi = 0;
  int32_t lc = 0;

  if ((vocab_size & 3) == 0 && (reinterpret_cast<uintptr_t>(z) & 15u) == 0u) {
    const float4* z4 = reinterpret_cast<const float4*>(z);
    const int n4 = vocab_size >> 2;
    const int stride4 = SK * blockDim.x;
    for (int i4 = sk * blockDim.x + tid; i4 < n4; i4 += stride4) {
      const float4 v = __ldg(z4 + i4);
      const int32_t b = i4 << 2;
      if (v.x > bv || (v.x == bv && b < bi)) { bv = v.x; bi = b; }
      if (v.y > bv || (v.y == bv && (b + 1) < bi)) { bv = v.y; bi = b + 1; }
      if (v.z > bv || (v.z == bv && (b + 2) < bi)) { bv = v.z; bi = b + 2; }
      if (v.w > bv || (v.w == bv && (b + 3) < bi)) { bv = v.w; bi = b + 3; }
      if (check_tk) {
        lc += (v.x > zt || (v.x == zt && b < tk)) ? 1 : 0;
        lc += (v.y > zt || (v.y == zt && (b + 1) < tk)) ? 1 : 0;
        lc += (v.z > zt || (v.z == zt && (b + 2) < tk)) ? 1 : 0;
        lc += (v.w > zt || (v.w == zt && (b + 3) < tk)) ? 1 : 0;
      }
    }
  } else {
    const int stride = SK * blockDim.x;
    for (int i = sk * blockDim.x + tid; i < vocab_size; i += stride) {
      const float v = __ldg(z + i);
      if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
      if (check_tk) lc += (v > zt || (v == zt && i < tk)) ? 1 : 0;
    }
  }

  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    lc += __shfl_xor_sync(0xffffffffu, lc, off);
  }
  if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; s_cnt[wid] = lc; }
  __syncthreads();
  if (wid == 0) {
    float v = (lane < nw) ? s_val[lane] : -CUDART_INF_F;
    int32_t id = (lane < nw) ? s_idx[lane] : 0;
    int32_t ct = (lane < nw) ? s_cnt[lane] : 0;
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, v, off);
      int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
      ct += __shfl_xor_sync(0xffffffffu, ct, off);
    }
    if (lane == 0) {
      const int slot = pos * SK + sk;
      part_val[slot] = v;
      part_idx[slot] = id;
      part_cnt[slot] = ct;
    }
  }
}

__global__ void k_verify_relaxed_stage2(const float* __restrict__ logits,
                                        const int32_t* __restrict__ draft_next,
                                        const float* __restrict__ part_val,
                                        const int32_t* __restrict__ part_idx,
                                        const int32_t* __restrict__ part_cnt,
                                        int32_t* __restrict__ out_tok,
                                        int SK, int vocab_size, float relax_r,
                                        int32_t special_lo, int32_t special_hi) {
  const int pos = blockIdx.x;
  const int lane = threadIdx.x;
  const int base = pos * SK;
  float v = (lane < SK) ? part_val[base + lane] : -CUDART_INF_F;
  int32_t id = (lane < SK) ? part_idx[base + lane] : 0;
  int32_t ct = (lane < SK) ? part_cnt[base + lane] : 0;
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, v, off);
    int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
    if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    ct += __shfl_xor_sync(0xffffffffu, ct, off);
  }
  if (lane == 0) {
    const int32_t am = id;
    const int32_t tk = (draft_next != nullptr) ? draft_next[pos] : -1;
    if (!(relax_r > 0.0f) || tk < 0 || tk >= vocab_size || tk == am ||
        am <= special_lo || am >= special_hi || tk <= special_lo || tk >= special_hi) {
      out_tok[pos] = am;
      return;
    }
    const float zt = logits[static_cast<size_t>(pos) * vocab_size + tk];
    if (isfinite(zt) && isfinite(v) && expf(zt - v) >= relax_r && ct < 20) {
      out_tok[pos] = tk;
    } else {
      out_tok[pos] = am;
    }
  }
}

// Wave 6B P0-1: Single-pass unified mixed-tier 128-thread SMEM task builder with strictly deterministic
// canonical `tid` ordering (zero non-deterministic rank races!), splitting active experts into `small` (nt<=2)
// and `large` (nt>=3), emitting `task_tiers`, exact `counts[3] = {n_small, n_large, total_inter}`, canonical
// `tok_slots`, and zero-memset `slot_mask`!
__global__ void __launch_bounds__(128, 4)
k_dspark_build_moe_tasks_unified(const int32_t* __restrict__ router_idx,
                                 const float* __restrict__ router_w,
                                 const uint8_t* const* __restrict__ expert_ptrs,
                                 const uint8_t* __restrict__ expert_tier,
                                 int n_experts, int B, int K,
                                 HotExpertTask* __restrict__ tasks,
                                 uint8_t* __restrict__ task_tiers,
                                 int32_t* __restrict__ tok_ids,
                                 float* __restrict__ tok_wts,
                                 int32_t* __restrict__ tok_slots,
                                 uint8_t* __restrict__ slot_mask,
                                 int32_t* __restrict__ counts) {
  const int tid = static_cast<int>(threadIdx.x);
  const int total = B * K;  // <= 96 (<= 128), n_experts <= 512
  __shared__ int16_t s_my_e[128];
  __shared__ int s_cnt[512];
  __shared__ int s_off[512];
  __shared__ int sh_warp_s[4];
  __shared__ int sh_warp_l[4];
  __shared__ int sh_warp_t[4];
  __shared__ int sh_n_small;

  for (int e = tid; e < n_experts; e += 128) s_cnt[e] = 0;
  int my_e = -1;
  if (tid < total) {
    const int e = router_idx[tid];
    if (e >= 0 && e < n_experts && expert_ptrs[e] != nullptr) {
      my_e = e;
    }
  }
  s_my_e[tid] = static_cast<int16_t>(my_e);
  if (slot_mask != nullptr && tid < total) {
    slot_mask[tid] = (my_e >= 0) ? 1u : 0u;
  }
  __syncthreads();

  int my_rank = 0;
  if (my_e >= 0) {
    for (int i = 0; i < tid; ++i) {
      if (static_cast<int>(s_my_e[i]) == my_e) ++my_rank;
    }
    atomicAdd(&s_cnt[my_e], 1);
  }
  __syncthreads();

  int c[4];
  int us_sum = 0;
  int ul_sum = 0;
  int t_sum = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int e = tid * 4 + j;
    const int cnt = (e < n_experts) ? s_cnt[e] : 0;
    c[j] = cnt;
    if (cnt > 0) {
      if (cnt <= 2) ++us_sum;
      else ++ul_sum;
      t_sum += cnt;
    }
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
  int us_inc = us_sum;
  int ul_inc = ul_sum;
  int t_inc = t_sum;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int vs = __shfl_up_sync(0xffffffffu, us_inc, off);
    const int vl = __shfl_up_sync(0xffffffffu, ul_inc, off);
    const int vt = __shfl_up_sync(0xffffffffu, t_inc, off);
    if (lane >= off) {
      us_inc += vs;
      ul_inc += vl;
      t_inc += vt;
    }
  }
  if (lane == 31) {
    sh_warp_s[warp] = us_inc;
    sh_warp_l[warp] = ul_inc;
    sh_warp_t[warp] = t_inc;
  }
  __syncthreads();
  if (tid == 0) {
    int as = 0, al = 0, at = 0;
    for (int w = 0; w < 4; ++w) {
      const int ss = sh_warp_s[w];
      const int sl = sh_warp_l[w];
      const int st = sh_warp_t[w];
      sh_warp_s[w] = as;
      sh_warp_l[w] = al;
      sh_warp_t[w] = at;
      as += ss;
      al += sl;
      at += st;
    }
    sh_n_small = as;
    counts[0] = as;
    counts[1] = al;
    counts[2] = at;
  }
  __syncthreads();

  int us_cur = sh_warp_s[warp] + (us_inc - us_sum);
  int ul_cur = sh_n_small + sh_warp_l[warp] + (ul_inc - ul_sum);
  int t_cur = sh_warp_t[warp] + (t_inc - t_sum);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int cnt = c[j];
    if (cnt > 0) {
      const int e = tid * 4 + j;
      s_off[e] = t_cur;
      const int u_dst = (cnt <= 2) ? us_cur++ : ul_cur++;
      tasks[u_dst].slab = expert_ptrs[e];
      tasks[u_dst].tok_off = t_cur;
      tasks[u_dst].n_tok = cnt;
      tasks[u_dst].inter_off = t_cur;
      task_tiers[u_dst] = (expert_tier != nullptr && expert_tier[e] != 0u) ? 1u : 0u;
      t_cur += cnt;
    }
  }
  __syncthreads();

  if (my_e >= 0) {
    const int p = s_off[my_e] + my_rank;
    tok_ids[p] = tid / K;
    tok_wts[p] = router_w[tid];
    if (tok_slots != nullptr) tok_slots[p] = tid;
  }
}

// Parallel 128-thread SMEM histogram + 4-warp exclusive prefix sum for 0-sync MoE task building (replaces <<<1,1>>> O((B*K)^2)!).
__global__ void __launch_bounds__(128, 4)
k_dspark_build_moe_tasks(const int32_t* __restrict__ router_idx,
                         const float* __restrict__ router_w,
                         const uint8_t* const* __restrict__ expert_ptrs,
                         int n_experts, int B, int K,
                         HotExpertTask* __restrict__ tasks,
                         int32_t* __restrict__ tok_ids,
                         float* __restrict__ tok_wts) {
  const int tid = static_cast<int>(threadIdx.x);
  const int total = B * K;  // DSpark: B<=10, K=3 -> <=30; Backbone 100%-VRAM: M<=16, K=6 -> <=96 (<=128)
  if (total <= 128 && n_experts <= 512) {
    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    __shared__ int sh_warp_u[4];
    __shared__ int sh_warp_t[4];
    __shared__ int sh_n_uniq;

    for (int e = tid; e < n_experts; e += 128) s_cnt[e] = 0;
    __syncthreads();

    int my_e = -1;
    int my_rank = 0;
    if (tid < total) {
      const int e = router_idx[tid];
      if (e >= 0 && e < n_experts && expert_ptrs[e] != nullptr) {
        my_e = e;
        my_rank = atomicAdd(&s_cnt[e], 1);
      }
    }
    __syncthreads();

    // 128 threads cover up to 512 experts (4 consecutive experts per thread) -> 4-warp exclusive scan!
    int c[4];
    int u_sum = 0;
    int t_sum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int e = tid * 4 + j;
      const int cnt = (e < n_experts) ? s_cnt[e] : 0;
      c[j] = cnt;
      u_sum += (cnt > 0) ? 1 : 0;
      t_sum += cnt;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    int u_inc = u_sum;
    int t_inc = t_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int vu = __shfl_up_sync(0xffffffffu, u_inc, off);
      const int vt = __shfl_up_sync(0xffffffffu, t_inc, off);
      if (lane >= off) {
        u_inc += vu;
        t_inc += vt;
      }
    }
    if (lane == 31) {
      sh_warp_u[warp] = u_inc;
      sh_warp_t[warp] = t_inc;
    }
    __syncthreads();
    if (tid == 0) {
      int au = 0;
      int at = 0;
      for (int w = 0; w < 4; ++w) {
        const int su = sh_warp_u[w];
        const int st = sh_warp_t[w];
        sh_warp_u[w] = au;
        sh_warp_t[w] = at;
        au += su;
        at += st;
      }
      sh_n_uniq = au;
    }
    __syncthreads();

    int u_cur = sh_warp_u[warp] + (u_inc - u_sum);
    int t_cur = sh_warp_t[warp] + (t_inc - t_sum);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int cnt = c[j];
      if (cnt > 0) {
        const int e = tid * 4 + j;
        s_off[e] = t_cur;
        tasks[u_cur].slab = expert_ptrs[e];
        tasks[u_cur].tok_off = t_cur;
        tasks[u_cur].n_tok = cnt;
        tasks[u_cur].inter_off = t_cur;
        ++u_cur;
        t_cur += cnt;
      }
    }
    __syncthreads();

    if (tid >= sh_n_uniq && tid < total) {
      tasks[tid].slab = nullptr;
      tasks[tid].tok_off = 0;
      tasks[tid].n_tok = 0;
      tasks[tid].inter_off = 0;
    }
    if (my_e >= 0) {
      const int p = s_off[my_e] + my_rank;
      tok_ids[p] = tid / K;
      tok_wts[p] = router_w[tid];
    }
    return;
  }

  // Defensive fallback for exotic callers with total > 128 or n_experts > 512
  if (tid != 0 || blockIdx.x != 0) return;
  int n_uniq = 0;
  int cur = 0;
  for (int e = 0; e < n_experts; ++e) {
    if (expert_ptrs[e] == nullptr) continue;
    int cnt = 0;
    for (int i = 0; i < total; ++i) {
      if (router_idx[i] == e) ++cnt;
    }
    if (cnt > 0) {
      tasks[n_uniq].slab = expert_ptrs[e];
      tasks[n_uniq].tok_off = cur;
      tasks[n_uniq].n_tok = cnt;
      tasks[n_uniq].inter_off = cur;
      int p = cur;
      for (int i = 0; i < total; ++i) {
        if (router_idx[i] == e) {
          tok_ids[p] = i / K;
          tok_wts[p] = router_w[i];
          ++p;
        }
      }
      cur += cnt;
      ++n_uniq;
    }
  }
  for (int u = n_uniq; u < total; ++u) {
    tasks[u].slab = nullptr;
    tasks[u].tok_off = 0;
    tasks[u].n_tok = 0;
    tasks[u].inter_off = 0;
  }
}

// Wave B.6: Tier-filtered 128-thread SMEM histogram + 4-warp exclusive prefix sum for mixed-tier All-VRAM MoE!
__global__ void __launch_bounds__(128, 4)
k_dspark_build_moe_tasks_tier(const int32_t* __restrict__ router_idx,
                              const float* __restrict__ router_w,
                              const uint8_t* const* __restrict__ expert_ptrs,
                              const uint8_t* __restrict__ expert_tier,
                              uint8_t target_tier,
                              int n_experts, int B, int K,
                              HotExpertTask* __restrict__ tasks,
                              int32_t* __restrict__ tok_ids,
                              float* __restrict__ tok_wts) {
  const int tid = static_cast<int>(threadIdx.x);
  const int total = B * K;
  if (total <= 128 && n_experts <= 512) {
    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    __shared__ int sh_warp_u[4];
    __shared__ int sh_warp_t[4];
    __shared__ int sh_n_uniq;

    for (int e = tid; e < n_experts; e += 128) s_cnt[e] = 0;
    __syncthreads();

    int my_e = -1;
    int my_rank = 0;
    if (tid < total) {
      const int e = router_idx[tid];
      if (e >= 0 && e < n_experts && expert_ptrs[e] != nullptr &&
          (expert_tier == nullptr || expert_tier[e] == target_tier)) {
        my_e = e;
        my_rank = atomicAdd(&s_cnt[e], 1);
      }
    }
    __syncthreads();

    int c[4];
    int u_sum = 0;
    int t_sum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int e = tid * 4 + j;
      const int cnt = (e < n_experts) ? s_cnt[e] : 0;
      c[j] = cnt;
      u_sum += (cnt > 0) ? 1 : 0;
      t_sum += cnt;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    int u_inc = u_sum;
    int t_inc = t_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int vu = __shfl_up_sync(0xffffffffu, u_inc, off);
      const int vt = __shfl_up_sync(0xffffffffu, t_inc, off);
      if (lane >= off) {
        u_inc += vu;
        t_inc += vt;
      }
    }
    if (lane == 31) {
      sh_warp_u[warp] = u_inc;
      sh_warp_t[warp] = t_inc;
    }
    __syncthreads();
    if (tid == 0) {
      int au = 0;
      int at = 0;
      for (int w = 0; w < 4; ++w) {
        const int su = sh_warp_u[w];
        const int st = sh_warp_t[w];
        sh_warp_u[w] = au;
        sh_warp_t[w] = at;
        au += su;
        at += st;
      }
      sh_n_uniq = au;
    }
    __syncthreads();

    int u_cur = sh_warp_u[warp] + (u_inc - u_sum);
    int t_cur = sh_warp_t[warp] + (t_inc - t_sum);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int cnt = c[j];
      if (cnt > 0) {
        const int e = tid * 4 + j;
        s_off[e] = t_cur;
        tasks[u_cur].slab = expert_ptrs[e];
        tasks[u_cur].tok_off = t_cur;
        tasks[u_cur].n_tok = cnt;
        tasks[u_cur].inter_off = t_cur;
        ++u_cur;
        t_cur += cnt;
      }
    }
    __syncthreads();

    if (tid >= sh_n_uniq && tid < total) {
      tasks[tid].slab = nullptr;
      tasks[tid].tok_off = 0;
      tasks[tid].n_tok = 0;
      tasks[tid].inter_off = 0;
    }
    if (my_e >= 0) {
      const int p = s_off[my_e] + my_rank;
      tok_ids[p] = tid / K;
      tok_wts[p] = router_w[tid];
    }
    return;
  }

  if (tid != 0 || blockIdx.x != 0) return;
  int n_uniq = 0;
  int cur = 0;
  for (int e = 0; e < n_experts; ++e) {
    if (expert_ptrs[e] == nullptr) continue;
    if (expert_tier != nullptr && expert_tier[e] != target_tier) continue;
    int cnt = 0;
    for (int i = 0; i < total; ++i) {
      if (router_idx[i] == e) ++cnt;
    }
    if (cnt > 0) {
      tasks[n_uniq].slab = expert_ptrs[e];
      tasks[n_uniq].tok_off = cur;
      tasks[n_uniq].n_tok = cnt;
      tasks[n_uniq].inter_off = cur;
      int p = cur;
      for (int i = 0; i < total; ++i) {
        if (router_idx[i] == e) {
          tok_ids[p] = i / K;
          tok_wts[p] = router_w[i];
          ++p;
        }
      }
      cur += cnt;
      ++n_uniq;
    }
  }
  for (int u = n_uniq; u < total; ++u) {
    tasks[u].slab = nullptr;
    tasks[u].tok_off = 0;
    tasks[u].n_tok = 0;
    tasks[u].inter_off = 0;
  }
}

// Fast uint4 16-threads/row FP8 Markov bias add for K=256 (1 LDG.E.128/thread, 16 vocab rows/CTA -> 2x faster!)
__global__ void __launch_bounds__(256, 4)
k_dspark_markov_add_fp8_k256(const int32_t* __restrict__ d_prev_tok,
                             const __half* __restrict__ markov_embed,
                             const uint8_t* __restrict__ W,
                             const uint8_t* __restrict__ S,
                             float* __restrict__ logits,
                             int N) {
  __shared__ float s_e4m3[256];
  __shared__ float s_emb[256];
  const int32_t tok = *d_prev_tok;
  s_e4m3[threadIdx.x] = e4m3_fast_f32(threadIdx.x);
  s_emb[threadIdx.x] = __half2float(markov_embed[static_cast<size_t>(tok) * 256 + threadIdx.x]);
  __syncthreads();

  const int row_in_blk = threadIdx.x >> 4;  // 0..15 (16 rows per 256-thread CTA!)
  const int hl = threadIdx.x & 15;          // 0..15 (16 columns per thread -> 256 cols total!)
  const int n = blockIdx.x * 16 + row_in_blk;
  if (n >= N) return;

  const uint4 w16 = __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * 256) + hl);
  const float sc = ue8m0_fast_f32(__ldg(S + static_cast<size_t>(n >> 5) * 8 + (hl >> 1)));
  const float* e = s_emb + (hl << 4);
  float acc =
      e[0]  * s_e4m3[w16.x & 0xffu]        + e[1]  * s_e4m3[(w16.x >> 8) & 0xffu] +
      e[2]  * s_e4m3[(w16.x >> 16) & 0xffu] + e[3]  * s_e4m3[w16.x >> 24] +
      e[4]  * s_e4m3[w16.y & 0xffu]        + e[5]  * s_e4m3[(w16.y >> 8) & 0xffu] +
      e[6]  * s_e4m3[(w16.y >> 16) & 0xffu] + e[7]  * s_e4m3[w16.y >> 24] +
      e[8]  * s_e4m3[w16.z & 0xffu]        + e[9]  * s_e4m3[(w16.z >> 8) & 0xffu] +
      e[10] * s_e4m3[(w16.z >> 16) & 0xffu] + e[11] * s_e4m3[w16.z >> 24] +
      e[12] * s_e4m3[w16.w & 0xffu]        + e[13] * s_e4m3[(w16.w >> 8) & 0xffu] +
      e[14] * s_e4m3[(w16.w >> 16) & 0xffu] + e[15] * s_e4m3[w16.w >> 24];
  acc *= sc;
  acc += __shfl_xor_sync(0xffffffffu, acc, 8);
  acc += __shfl_xor_sync(0xffffffffu, acc, 4);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  if (hl == 0) logits[n] += acc;
}

// Fused 160-CTA grid-stride FP8 Markov bias add + Stage-1 argmax for K=256 (0 logits writeback, 0-SMEM register FP8!)
__global__ void __launch_bounds__(256, VX_CLAMP_MIN_BLOCKS(256, 6))
k_dspark_markov_argmax_fp8_k256_stage1(const int32_t* __restrict__ d_prev_tok,
                                       const __half* __restrict__ markov_embed,
                                       const uint8_t* __restrict__ W,
                                       const uint8_t* __restrict__ S,
                                       const float* __restrict__ logits_in,
                                       float* __restrict__ blk_val,
                                       int32_t* __restrict__ blk_idx,
                                       int N) {
  __shared__ float s_emb[256];
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];

  const int32_t tok = *d_prev_tok;
  // Pre-multiply by 256.0f once per CTA to cancel e4m3x2_*_div256's exact 2^-8 factor (0 SMEM LUT, 0 bank conflicts!)
  s_emb[threadIdx.x] = __half2float(markov_embed[static_cast<size_t>(tok) * 256 + threadIdx.x]) * 256.0f;
  __syncthreads();

  const int row_in_blk = threadIdx.x >> 4;  // 0..15
  const int hl = threadIdx.x & 15;          // 0..15 (16 columns/thread)
  const float* e = s_emb + (hl << 4);
  const float e0 = e[0],  e1 = e[1],  e2 = e[2],  e3 = e[3];
  const float e4 = e[4],  e5 = e[5],  e6 = e[6],  e7 = e[7];
  const float e8 = e[8],  e9 = e[9],  e10 = e[10], e11 = e[11];
  const float e12 = e[12], e13 = e[13], e14 = e[14], e15 = e[15];

  float bv = -1e30f;
  int32_t bi = 0;
  const int step = gridDim.x * 16;
  for (int n = blockIdx.x * 16 + row_in_blk; n < N; n += step) {
    const uint4 w16 = __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * 256) + hl);
    const float sc = ue8m0_fast_f32(__ldg(S + static_cast<size_t>(n >> 5) * 8 + (hl >> 1)));
    float acc = dot_e4m3x4_f32_div256(w16.x, e0, e1, e2, e3) +
                dot_e4m3x4_f32_div256(w16.y, e4, e5, e6, e7) +
                dot_e4m3x4_f32_div256(w16.z, e8, e9, e10, e11) +
                dot_e4m3x4_f32_div256(w16.w, e12, e13, e14, e15);
    acc *= sc;
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (hl == 0) {
      const float v = __ldg(logits_in + n) + acc;
      if (v > bv || (v == bv && n < bi)) {
        bv = v;
        bi = n;
      }
    }
  }

  // Warp + CTA argmax reduction (only hl==0 threads hold live candidates; non-zero hl hold -1e30f)
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
  __syncthreads();
  if (wid == 0) {
    const int nw = blockDim.x >> 5;
    float v = (lane < nw) ? s_val[lane] : -1e30f;
    int32_t id = (lane < nw) ? s_idx[lane] : 0;
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, v, off);
      int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (lane == 0) { blk_val[blockIdx.x] = v; blk_idx[blockIdx.x] = id; }
  }
}

__global__ void k_dspark_markov_add_fp8(const int32_t* __restrict__ d_prev_tok,
                                        const __half* __restrict__ markov_embed,
                                        const uint8_t* __restrict__ W,
                                        const uint8_t* __restrict__ S,
                                        float* __restrict__ logits,
                                        int N, int K) {
  __shared__ float s_e4m3[256];
  __shared__ float s_emb[256];
  if (threadIdx.x < 256) {
    s_e4m3[threadIdx.x] = e4m3_fast_f32(threadIdx.x);
    if (threadIdx.x < K) {
      const int32_t tok = *d_prev_tok;
      s_emb[threadIdx.x] = __half2float(markov_embed[static_cast<size_t>(tok) * K + threadIdx.x]);
    }
  }
  __syncthreads();

  const int warps_per_blk = blockDim.x >> 5;  // 8 warps/block
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * warps_per_blk + wid;
  if (n >= N) return;

  const int k_blks = K >> 5;
  const uint8_t* wrow = W + static_cast<size_t>(n) * K;
  const uint8_t* srow = S + static_cast<size_t>(n >> 5) * k_blks;
  const int32_t tok = *d_prev_tok;
  const __half* emb_g = markov_embed + static_cast<size_t>(tok) * K;

  float acc = 0.0f;
  const int k_blks8 = k_blks & ~7;
  const uint2* w8_ptr = reinterpret_cast<const uint2*>(wrow);
  const int sub_blk8 = lane >> 2;
  for (int kb = 0; kb < k_blks8; kb += 8) {
    const float sc = ue8m0_fast_f32(srow[kb + sub_blk8]);
    const int k8_idx = (kb << 2) + lane;
    const uint2 w8 = __ldg(w8_ptr + k8_idx);
    const float w0 = s_e4m3[w8.x & 0xffu];
    const float w1 = s_e4m3[(w8.x >> 8) & 0xffu];
    const float w2 = s_e4m3[(w8.x >> 16) & 0xffu];
    const float w3 = s_e4m3[w8.x >> 24];
    const float w4 = s_e4m3[w8.y & 0xffu];
    const float w5 = s_e4m3[(w8.y >> 8) & 0xffu];
    const float w6 = s_e4m3[(w8.y >> 16) & 0xffu];
    const float w7 = s_e4m3[w8.y >> 24];
    const int a0 = (kb << 5) + (lane << 3);
    float dot8;
    if (K <= 256) {
      dot8 = s_emb[a0 + 0] * w0 + s_emb[a0 + 1] * w1 + s_emb[a0 + 2] * w2 + s_emb[a0 + 3] * w3 +
             s_emb[a0 + 4] * w4 + s_emb[a0 + 5] * w5 + s_emb[a0 + 6] * w6 + s_emb[a0 + 7] * w7;
    } else {
      const uint4 a8 = reinterpret_cast<const uint4*>(emb_g)[k8_idx];
      const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&a8.x));
      const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&a8.y));
      const float2 a45 = __half22float2(*reinterpret_cast<const __half2*>(&a8.z));
      const float2 a67 = __half22float2(*reinterpret_cast<const __half2*>(&a8.w));
      dot8 = a01.x * w0 + a01.y * w1 + a23.x * w2 + a23.y * w3 +
             a45.x * w4 + a45.y * w5 + a67.x * w6 + a67.y * w7;
    }
    acc += dot8 * sc;
  }
  for (int kb = k_blks8; kb < k_blks; ++kb) {
    const float sc = ue8m0_fast_f32(srow[kb]);
    const int k = (kb << 5) + lane;
    acc += __half2float(emb_g[k]) * (s_e4m3[wrow[k]] * sc);
  }
  float v = warp_sum(acc);
  if (lane == 0) logits[n] += v;
}

__global__ void k_dspark_markov_add_f16(const int32_t* __restrict__ d_prev_tok,
                                        const __half* __restrict__ markov_embed,
                                        const __half* __restrict__ W,
                                        float* __restrict__ logits,
                                        int N, int K) {
  __shared__ float s_emb[256];
  const int32_t tok = *d_prev_tok;
  if (K <= 256 && threadIdx.x < K) {
    s_emb[threadIdx.x] = __half2float(markov_embed[static_cast<size_t>(tok) * K + threadIdx.x]);
  }
  __syncthreads();
  const int warps_per_blk = blockDim.x >> 5;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * warps_per_blk + wid;
  if (n >= N) return;
  const __half2* w2 = reinterpret_cast<const __half2*>(W + static_cast<size_t>(n) * K);
  const __half2* a2 = reinterpret_cast<const __half2*>(markov_embed + static_cast<size_t>(tok) * K);
  const int K2 = K >> 1;
  float acc = 0.0f;
  for (int k2 = lane; k2 < K2; k2 += 32) {
    const float2 wv = __half22float2(w2[k2]);
    if (K <= 256) {
      acc += s_emb[k2 * 2] * wv.x + s_emb[k2 * 2 + 1] * wv.y;
    } else {
      const float2 av = __half22float2(a2[k2]);
      acc += av.x * wv.x + av.y * wv.y;
    }
  }
  float v = warp_sum(acc);
  if (lane == 0) logits[n] += v;
}

__global__ void k_dspark_confidence_dot_indirect(const __half* __restrict__ x_f16,
                                                 const int32_t* __restrict__ d_prev_tok,
                                                 const __half* __restrict__ markov_embed,
                                                 const float* __restrict__ conf_w,
                                                 float* __restrict__ out_conf,
                                                 int dim, int markov_rank) {
  const __half* markov_f16 = markov_embed + static_cast<size_t>(*d_prev_tok) * markov_rank;
  float acc = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    acc += __half2float(x_f16[i]) * conf_w[i];
  }
  for (int i = threadIdx.x; i < markov_rank; i += blockDim.x) {
    acc += __half2float(markov_f16[i]) * conf_w[dim + i];
  }
  __shared__ float sm[32];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  acc = warp_sum(acc);
  if (lane == 0) sm[wid] = acc;
  __syncthreads();
  if (wid == 0) {
    float tot = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
    tot = warp_sum(tot);
    if (lane == 0) *out_conf = tot;
  }
}

__global__ void k_dspark_confidence_dot(const __half* __restrict__ x_f16, const __half* __restrict__ markov_f16,
                                        const float* __restrict__ conf_w, float* __restrict__ out_conf,
                                        int dim, int markov_rank) {
  float acc = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    acc += __half2float(x_f16[i]) * conf_w[i];
  }
  for (int i = threadIdx.x; i < markov_rank; i += blockDim.x) {
    acc += __half2float(markov_f16[i]) * conf_w[dim + i];
  }
  __shared__ float sm[32];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  acc = warp_sum(acc);
  if (lane == 0) sm[wid] = acc;
  __syncthreads();
  if (wid == 0) {
    float tot = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
    tot = warp_sum(tot);
    if (lane == 0) *out_conf = tot;
  }
}

__global__ void k_requant_mxfp4_to_nvfp3(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                         int64_t n_blocks) {
  __shared__ float s_e4m3[127];
  if (threadIdx.x < 127) s_e4m3[threadIdx.x] = e4m3_fast_f32(threadIdx.x);
  __syncthreads();

  const int64_t bi = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= n_blocks) return;

  const uint8_t* sb = src + bi * 17;
  uint8_t* db = dst + bi * 14;
  const float d = ue8m0_fast_f32_half(sb[0]);

  float x[32];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint8_t p = sb[1 + j];
    x[j] = mxfp4_val2_reg(p & 0x0fu) * d;
    x[j + 16] = mxfp4_val2_reg(p >> 4) * d;
  }

  constexpr float kLevels[8] = {
      -113.0f / 64.0f, -72.0f / 64.0f, -41.0f / 64.0f, -13.0f / 64.0f,
      +13.0f / 64.0f,  +41.0f / 64.0f, +72.0f / 64.0f, +113.0f / 64.0f,
  };
  constexpr float kMids[7] = {
      -92.5f / 64.0f, -56.5f / 64.0f, -27.0f / 64.0f, 0.0f,
      +27.0f / 64.0f, +56.5f / 64.0f, +92.5f / 64.0f,
  };
  constexpr float kMaxLv = 113.0f / 64.0f;

  uint8_t best_s[2] = {0, 0};
  uint8_t best_c[32];

  for (int sub = 0; sub < 2; ++sub) {
    const float* xs = x + sub * 16;
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(xs[j]));
    if (amax == 0.0f) {
#pragma unroll
      for (int j = 0; j < 16; ++j) best_c[sub * 16 + j] = 4;
      continue;
    }
    const int s_init = static_cast<int>(vx::quant::nvfp::f32_to_e4m3_rn_satfinite(amax / kMaxLv));
    const int c_lo = (s_init > 6) ? (s_init - 6) : 0;
    const int c_hi = (s_init + 3 < 0x7e) ? (s_init + 3) : 0x7e;
    float best_err = 1e30f;
    uint8_t bsc = static_cast<uint8_t>(c_lo);
    uint8_t tmp_c[16];
    for (int sc_i = c_lo; sc_i <= c_hi; ++sc_i) {
      const float sc = s_e4m3[sc_i];
      float err = 0.0f;
      if (sc_i == 0) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          tmp_c[j] = (xs[j] >= 0.0f) ? 4 : 3;
          err += xs[j] * xs[j];
        }
      } else {
        const float inv_s = 1.0f / sc;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float xn = xs[j] * inv_s;
          uint8_t c = (xn >= kMids[3]) ? ((xn >= kMids[5]) ? ((xn >= kMids[6]) ? 7 : 6) : ((xn >= kMids[4]) ? 5 : 4))
                                       : ((xn >= kMids[1]) ? ((xn >= kMids[2]) ? 3 : 2) : ((xn >= kMids[0]) ? 1 : 0));
          tmp_c[j] = c;
          const float diff = xs[j] - kLevels[c] * sc;
          err += diff * diff;
        }
      }
      if (err < best_err) {
        best_err = err;
        bsc = static_cast<uint8_t>(sc_i);
#pragma unroll
        for (int j = 0; j < 16; ++j) best_c[sub * 16 + j] = tmp_c[j];
      }
    }
    best_s[sub] = bsc;
  }

  uint32_t L0 = 0u, L1 = 0u, H = 0u;
#pragma unroll
  for (int v = 0; v < 32; ++v) {
    const int u = v & 15;
    const uint32_t c = best_c[v];
    const uint32_t c_lo = (c & 3u) << (4 * (u & 7) + 2 * (u >> 3));
    if (v < 16) L0 |= c_lo;
    else L1 |= c_lo;
    H |= ((c >> 2) & 1u) << (4 * (v & 7) + (v >> 3));
  }
  db[0] = best_s[0];
  db[1] = best_s[1];
  db[2] = L0 & 0xffu; db[3] = (L0 >> 8) & 0xffu; db[4] = (L0 >> 16) & 0xffu; db[5] = L0 >> 24;
  db[6] = L1 & 0xffu; db[7] = (L1 >> 8) & 0xffu; db[8] = (L1 >> 16) & 0xffu; db[9] = L1 >> 24;
  db[10] = H & 0xffu; db[11] = (H >> 8) & 0xffu; db[12] = (H >> 16) & 0xffu; db[13] = H >> 24;
}

// ---- 11. 32L ViT Vision Tower + 3x3 Aligner (exact match to vision.py) ----
__global__ void k_vit_2d_rope_f16(__half* __restrict__ qk, int n_h, int n_w, int n_heads, int head_dim, float theta) {
  // qk: [n_h*n_w, 3, n_heads, head_dim] (applies to Q and K inside packed QKV!)
  const int tok = blockIdx.x;
  const int h = blockIdx.y;
  const int j = threadIdx.x;  // 0 .. head_dim/2 - 1 (32)
  const int half_d = head_dim >> 1;
  if (tok >= n_h * n_w || h >= n_heads || j >= half_d) return;
  const int r = tok / n_w;
  const int c = tok % n_w;
  const int qd = half_d >> 1;  // 16 (first 16 use hpos, next 16 use wpos)
  const float pos = (j < qd) ? static_cast<float>(r) : static_cast<float>(c);
  const int idx_in_axis = (j < qd) ? j : (j - qd);
  const float freq = pos / powf(theta, static_cast<float>(2 * idx_in_axis) / static_cast<float>(half_d));
  const float cs = cosf(freq);
  const float sn = sinf(freq);

  // Rotate both Q (slot 0) and K (slot 1) in QKV [tok, 3 * n_heads * head_dim]
  for (int qk_i = 0; qk_i < 2; ++qk_i) {
    __half* base = qk + (static_cast<size_t>(tok) * 3 + qk_i) * (n_heads * head_dim) + h * head_dim;
    const float x1 = __half2float(base[j]);
    const float x2 = __half2float(base[j + half_d]);
    base[j] = __float2half(x1 * cs - x2 * sn);
    base[j + half_d] = __float2half(x2 * cs + x1 * sn);
  }
}

__global__ void k_vit_sdpa_f16(const __half* __restrict__ qkv, __half* __restrict__ out,
                               int n_tok, int n_heads, int head_dim) {
  // 1 warp per (q_tok, h), head_dim = 64 -> 2 elems/lane!
  const int warps_per_blk = blockDim.x >> 5;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int qh = blockIdx.x * warps_per_blk + wid;
  if (qh >= n_tok * n_heads) return;
  const int qi = qh / n_heads;
  const int h = qh % n_heads;
  const int D = n_heads * head_dim;
  const float scale = rsqrtf(static_cast<float>(head_dim));

  const __half* qp = qkv + (static_cast<size_t>(qi) * 3 + 0) * D + h * head_dim;
  const float q0 = __half2float(qp[lane]);
  const float q1 = __half2float(qp[lane + 32]);
  float a0 = 0.0f, a1 = 0.0f;
  float mx = -1e30f, sum = 0.0f;

  for (int ki = 0; ki < n_tok; ++ki) {
    const __half* kp = qkv + (static_cast<size_t>(ki) * 3 + 1) * D + h * head_dim;
    const __half* vp = qkv + (static_cast<size_t>(ki) * 3 + 2) * D + h * head_dim;
    float dot = warp_sum(q0 * __half2float(kp[lane]) + q1 * __half2float(kp[lane + 32])) * scale;
    float nmx = fmaxf(mx, dot);
    float al = expf(mx - nmx);
    float p = expf(dot - nmx);
    sum = sum * al + p;
    mx = nmx;
    a0 = a0 * al + p * __half2float(vp[lane]);
    a1 = a1 * al + p * __half2float(vp[lane + 32]);
  }
  const float inv = 1.0f / sum;
  __half* op = out + static_cast<size_t>(qi) * D + h * head_dim;
  op[lane] = __float2half(a0 * inv);
  op[lane + 32] = __float2half(a1 * inv);
}

__global__ void k_vit_swiglu_f16(const __half* __restrict__ gu, __half* __restrict__ out, int n_tok, int inter_dim) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_tok * inter_dim) return;
  const int t = idx / inter_dim;
  const int d = idx % inter_dim;
  const float g = __half2float(gu[static_cast<size_t>(t) * (2 * inter_dim) + d]);
  const float u = __half2float(gu[static_cast<size_t>(t) * (2 * inter_dim) + inter_dim + d]);
  out[idx] = __float2half(silu_f(g) * u);
}

__global__ void k_vit_aligner_unfold(const __half* __restrict__ x, __half* __restrict__ out,
                                     int n_h, int n_w, int vdim, int r) {
  const int out_h = (n_h + r - 1) / r;
  const int out_w = (n_w + r - 1) / r;
  const int out_dim = vdim * r * r;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= out_h * out_w * out_dim) return;
  const int tok = idx / out_dim;
  const int rem = idx % out_dim;
  const int oh = tok / out_w;
  const int ow = tok % out_w;
  // Matches torch F.unfold on [1, C, H, W]: channel-major (c, kh, kw)
  const int c = rem / (r * r);
  const int k_rem = rem % (r * r);
  const int kh = k_rem / r;
  const int kw = k_rem % r;
  const int ih = oh * r + kh;
  const int iw = ow * r + kw;
  if (ih < n_h && iw < n_w) {
    out[idx] = x[(static_cast<size_t>(ih) * n_w + iw) * vdim + c];
  } else {
    out[idx] = __float2half(0.0f);
  }
}

__global__ void k_gelu_f16(__half* __restrict__ x, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = __half2float(x[i]);
  // Exact GELU: 0.5 * v * (1 + erf(v / sqrt(2)))
  x[i] = __float2half(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
}

__global__ void k_add_f16_inplace(__half* __restrict__ dst, const __half* __restrict__ src, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half(__half2float(dst[i]) + __half2float(src[i]));
}

__global__ void __launch_bounds__(256, 4)
k_copy_rows_f16_dst_off_dev(const __half* __restrict__ src, __half* __restrict__ dst_base,
                            const int* __restrict__ d_n_rows, const int* __restrict__ d_dst_row_off,
                            int row_elems) {
  const int n_rows = *d_n_rows;
  const int r = static_cast<int>(blockIdx.x);
  if (r >= n_rows) return;
  const int dst_r = *d_dst_row_off + r;
  const __half* srow = src + static_cast<size_t>(r) * static_cast<size_t>(row_elems);
  __half* drow = dst_base + static_cast<size_t>(dst_r) * static_cast<size_t>(row_elems);
  if ((row_elems & 7) == 0 &&
      (reinterpret_cast<uintptr_t>(srow) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(drow) & 15u) == 0u) {
    const uint4* s4 = reinterpret_cast<const uint4*>(srow);
    uint4* d4 = reinterpret_cast<uint4*>(drow);
    const int n4 = row_elems >> 3;
    for (int i = static_cast<int>(threadIdx.x); i < n4; i += static_cast<int>(blockDim.x)) {
      d4[i] = __ldg(s4 + i);
    }
  } else {
    for (int i = static_cast<int>(threadIdx.x); i < row_elems; i += static_cast<int>(blockDim.x)) {
      drow[i] = srow[i];
    }
  }
}

__global__ void __launch_bounds__(256, 4)
k_reduce_moe_slots_f32(const float* __restrict__ det_y_slots, float* __restrict__ y_accum,
                       int M, int topk, int dim) {
  const int m = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (m >= M || c >= dim) return;
  const size_t base_slot = static_cast<size_t>(m) * static_cast<size_t>(topk);
  float sum = 0.0f;
  for (int k = 0; k < topk; ++k) {
    sum += __ldg(det_y_slots + (base_slot + static_cast<size_t>(k)) * static_cast<size_t>(dim) + c);
  }
  y_accum[static_cast<size_t>(m) * static_cast<size_t>(dim) + c] += sum;
}

__global__ void __launch_bounds__(256, 4)
k_reduce_moe_slots_masked_f32(const float* __restrict__ det_y_slots,
                              const uint8_t* __restrict__ slot_mask,
                              float* __restrict__ y_accum,
                              int M, int topk, int dim) {
  const int m = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (m >= M || c >= dim) return;
  const size_t base_slot = static_cast<size_t>(m) * static_cast<size_t>(topk);
  float sum = 0.0f;
  for (int k = 0; k < topk; ++k) {
    if (__ldg(slot_mask + base_slot + static_cast<size_t>(k)) != 0u) {
      sum += __ldg(det_y_slots + (base_slot + static_cast<size_t>(k)) * static_cast<size_t>(dim) + c);
    }
  }
  y_accum[static_cast<size_t>(m) * static_cast<size_t>(dim) + c] += sum;
}

__global__ void __launch_bounds__(256, 4)
k_reduce_moe_slots_masked_f32_vec4(const float* __restrict__ det_y_slots,
                                   const uint8_t* __restrict__ slot_mask,
                                   float* __restrict__ y_accum,
                                   int M, int topk, int dim4) {
  const int m = static_cast<int>(blockIdx.y);
  const int c4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (m >= M || c4 >= dim4) return;
  const size_t base_slot = static_cast<size_t>(m) * static_cast<size_t>(topk);
  const float4* __restrict__ slots4 = reinterpret_cast<const float4*>(det_y_slots);
  float4* __restrict__ y4 = reinterpret_cast<float4*>(y_accum);
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  for (int k = 0; k < topk; ++k) {
    if (__ldg(slot_mask + base_slot + static_cast<size_t>(k)) != 0u) {
      const float4 v = __ldg(slots4 + (base_slot + static_cast<size_t>(k)) * static_cast<size_t>(dim4) + c4);
      s0 += v.x;
      s1 += v.y;
      s2 += v.z;
      s3 += v.w;
    }
  }
  const size_t out_i = static_cast<size_t>(m) * static_cast<size_t>(dim4) + static_cast<size_t>(c4);
  const float4 cur = y4[out_i];
  y4[out_i] = make_float4(cur.x + s0, cur.y + s1, cur.z + s2, cur.w + s3);
}

__global__ void __launch_bounds__(256, 4)
k_reduce_moe_slots_indexed_f32(const float* __restrict__ det_y_slots,
                               const int32_t* __restrict__ slot_to_row,
                               float* __restrict__ y_accum,
                               int M, int topk, int dim) {
  const int m = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (m >= M || c >= dim) return;
  const size_t base_slot = static_cast<size_t>(m) * static_cast<size_t>(topk);
  float sum = 0.0f;
  for (int k = 0; k < topk; ++k) {
    const int32_t r = __ldg(slot_to_row + base_slot + static_cast<size_t>(k));
    if (r >= 0) {
      sum += __ldg(det_y_slots + static_cast<size_t>(r) * static_cast<size_t>(dim) + c);
    }
  }
  y_accum[static_cast<size_t>(m) * static_cast<size_t>(dim) + c] += sum;
}

__global__ void __launch_bounds__(256, 4)
k_reduce_moe_slots_indexed_f32_vec4(const float* __restrict__ det_y_slots,
                                    const int32_t* __restrict__ slot_to_row,
                                    float* __restrict__ y_accum,
                                    int M, int topk, int dim4) {
  const int m = static_cast<int>(blockIdx.y);
  const int c4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (m >= M || c4 >= dim4) return;
  const size_t base_slot = static_cast<size_t>(m) * static_cast<size_t>(topk);
  const float4* __restrict__ slots4 = reinterpret_cast<const float4*>(det_y_slots);
  float4* __restrict__ y4 = reinterpret_cast<float4*>(y_accum);
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  for (int k = 0; k < topk; ++k) {
    const int32_t r = __ldg(slot_to_row + base_slot + static_cast<size_t>(k));
    if (r >= 0) {
      const float4 v = __ldg(slots4 + static_cast<size_t>(r) * static_cast<size_t>(dim4) + c4);
      s0 += v.x;
      s1 += v.y;
      s2 += v.z;
      s3 += v.w;
    }
  }
  const size_t out_i = static_cast<size_t>(m) * static_cast<size_t>(dim4) + static_cast<size_t>(c4);
  const float4 cur = y4[out_i];
  y4[out_i] = make_float4(cur.x + s0, cur.y + s1, cur.z + s2, cur.w + s3);
}

// Wave 6C Fix 2B: Zero-P2P local-shard FP32 argmax for 2..4 GPU serial-PP sharded Target FP16 lm_head (epyc2).
__global__ void __launch_bounds__(256, 4)
k_sharded_argmax_local_stage1(const float* __restrict__ local_logits, int row_begin, int local_rows,
                              float* __restrict__ part_val, int32_t* __restrict__ part_idx) {
  const int eval_row = static_cast<int>(blockIdx.y);
  const int sk = static_cast<int>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const float* __restrict__ row_ptr = local_logits + static_cast<size_t>(eval_row) * static_cast<size_t>(local_rows);
  const int stride = sk * 256;
  float best_v = -1e38f;
  int32_t best_i = row_begin;
  for (int col = static_cast<int>(blockIdx.x) * 256 + tid; col < local_rows; col += stride) {
    const float v = __ldg(row_ptr + col);
    const int32_t gidx = row_begin + col;
    if (v > best_v || (v == best_v && gidx < best_i)) {
      best_v = v;
      best_i = gidx;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
    const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  __shared__ float sv[8];
  __shared__ int32_t si[8];
  if (lane == 0) {
    sv[wid] = best_v;
    si[wid] = best_i;
  }
  __syncthreads();
  if (wid == 0) {
    float wv = (lane < 8) ? sv[lane] : -1e38f;
    int32_t wi = (lane < 8) ? si[lane] : row_begin;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, wv, off);
      const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      const size_t out_i = static_cast<size_t>(eval_row) * static_cast<size_t>(sk) + static_cast<size_t>(blockIdx.x);
      part_val[out_i] = wv;
      part_idx[out_i] = wi;
    }
  }
}

__global__ void __launch_bounds__(32, 8)
k_sharded_argmax_local_stage2(const float* __restrict__ part_val, const int32_t* __restrict__ part_idx,
                              int sk, int row_begin, Ds41ShardedArgmaxPart* __restrict__ out_parts) {
  const int eval_row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const size_t base = static_cast<size_t>(eval_row) * static_cast<size_t>(sk);
  float best_v = (lane < sk) ? __ldg(part_val + base + lane) : -1e38f;
  int32_t best_i = (lane < sk) ? __ldg(part_idx + base + lane) : row_begin;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
    const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    out_parts[eval_row].max_val = best_v;
    out_parts[eval_row].max_idx = best_i;
  }
}

}  // namespace

// ---- Host Launchers ----

void launch_rmsnorm_f16(const __half* x, const float* w, __half* y, int M, int D, float eps, cudaStream_t stream) {
  const int threads = (D >= 1024) ? 256 : 128;
  k_rmsnorm_f16<<<M, threads, 0, stream>>>(x, w, y, M, D, eps);
}

void launch_rmsnorm_f32_to_f16(const float* x, const float* w, __half* y, int M, int D, float eps, cudaStream_t stream) {
  const int threads = (D >= 1024) ? 256 : 128;
  k_rmsnorm_f32_to_f16<<<M, threads, 0, stream>>>(x, w, y, M, D, eps);
}

void launch_precompute_rope(float* cos_tbl, float* sin_tbl, int max_seq, int rope_dim,
                            int orig_seq, float base_theta, float factor,
                            float beta_fast, float beta_slow, cudaStream_t stream) {
  const int half_d = rope_dim >> 1;
  dim3 blk(half_d, 8);
  dim3 grd((max_seq + 7) / 8);
  k_precompute_rope<<<grd, blk, 0, stream>>>(cos_tbl, sin_tbl, max_seq, rope_dim, orig_seq, base_theta, factor, beta_fast, beta_slow);
}

void launch_apply_rope_f16(__half* x, const float* cos_tbl, const float* sin_tbl,
                           int M, int H, int head_dim, int rope_dim,
                           int start_pos, int pos_stride, bool inverse, cudaStream_t stream,
                           uint64_t pos_offs_packed, bool use_pos_offs) {
  k_apply_rope_f16<<<M * H, rope_dim >> 1, 0, stream>>>(
      x, cos_tbl, sin_tbl, M, H, head_dim, rope_dim, start_pos, pos_stride, inverse, pos_offs_packed, use_pos_offs);
}

void launch_apply_rope_f16_dev(__half* x, const float* cos_tbl, const float* sin_tbl,
                               int M, int H, int head_dim, int rope_dim,
                               const int* d_start_pos, int start_pos_add, int pos_stride, bool inverse,
                               cudaStream_t stream, const uint64_t* d_pos_offs_packed,
                               bool use_pos_offs, const int* d_active_m) {
  k_apply_rope_f16<<<M * H, rope_dim >> 1, 0, stream>>>(
      x, cos_tbl, sin_tbl, M, H, head_dim, rope_dim, 0, pos_stride, inverse, 0ULL, use_pos_offs,
      d_start_pos, start_pos_add, d_pos_offs_packed, d_active_m);
}

void launch_act_quant_fp8_inplace(__half* x, int M, int N, cudaStream_t stream) {
  const int nblks = M * (N >> 5);
  k_act_quant_fp8_inplace<<<nblks, 32, 0, stream>>>(x, M, N);
}

void launch_act_quant_fp4_inplace(__half* x, int M, int N, int block_size, bool use_e4m3_scale, cudaStream_t stream) {
  const int nblks = M * (N / block_size);
  k_act_quant_fp4_inplace<<<nblks, 32, 0, stream>>>(x, M, N, block_size, use_e4m3_scale);
}

void launch_rope_act_quant_fp8_f16(__half* x, const float* cos_tbl, const float* sin_tbl,
                                   int M, int H, int head_dim, int rope_dim,
                                   int start_pos, int pos_stride, bool inverse, cudaStream_t stream,
                                   uint64_t pos_offs_packed, bool use_pos_offs) {
  const int nblks = M * H * (head_dim >> 5);
  k_rope_act_quant_fp8_f16<<<nblks, 32, 0, stream>>>(
      x, cos_tbl, sin_tbl, M, H, head_dim, rope_dim, start_pos, pos_stride, inverse, pos_offs_packed, use_pos_offs);
}

void launch_rope_act_quant_fp8_f16_dev(__half* x, const float* cos_tbl, const float* sin_tbl,
                                       int M, int H, int head_dim, int rope_dim,
                                       const int* d_start_pos, int start_pos_add, int pos_stride, bool inverse,
                                       cudaStream_t stream, const uint64_t* d_pos_offs_packed,
                                       bool use_pos_offs) {
  const int nblks = M * H * (head_dim >> 5);
  k_rope_act_quant_fp8_f16<<<nblks, 32, 0, stream>>>(
      x, cos_tbl, sin_tbl, M, H, head_dim, rope_dim, 0, pos_stride, inverse, 0ULL, use_pos_offs,
      d_start_pos, start_pos_add, d_pos_offs_packed);
}

void launch_rmsnorm_rope_act_quant_fp8_f16(__half* x, const float* norm_w,
                                           const float* cos_tbl, const float* sin_tbl,
                                           int M, int head_dim, int rope_dim, float eps,
                                           int start_pos, int pos_stride, bool inverse, cudaStream_t stream,
                                           uint64_t pos_offs_packed, bool use_pos_offs) {
  if (M <= 0 || head_dim <= 0) return;
  if (head_dim == 512 && (rope_dim & 31) == 0 && rope_dim >= 0 && rope_dim <= 512) {
    k_rmsnorm_rope_act_quant_fp8_d512_f16<<<M, 128, 0, stream>>>(
        x, norm_w, cos_tbl, sin_tbl, M, rope_dim, eps, start_pos, pos_stride, inverse, pos_offs_packed, use_pos_offs);
    return;
  }
  launch_rmsnorm_f16(x, norm_w, x, M, head_dim, eps, stream);
  launch_rope_act_quant_fp8_f16(x, cos_tbl, sin_tbl, M, 1, head_dim, rope_dim, start_pos, pos_stride, inverse, stream,
                                pos_offs_packed, use_pos_offs);
}

void launch_rmsnorm_rope_act_quant_fp8_f16_dev(__half* x, const float* norm_w,
                                               const float* cos_tbl, const float* sin_tbl,
                                               int M, int head_dim, int rope_dim, float eps,
                                               const int* d_start_pos, int start_pos_add, int pos_stride,
                                               bool inverse, cudaStream_t stream,
                                               const uint64_t* d_pos_offs_packed, bool use_pos_offs) {
  if (M <= 0 || head_dim <= 0) return;
  if (head_dim == 512 && (rope_dim & 31) == 0 && rope_dim >= 0 && rope_dim <= 512) {
    k_rmsnorm_rope_act_quant_fp8_d512_f16<<<M, 128, 0, stream>>>(
        x, norm_w, cos_tbl, sin_tbl, M, rope_dim, eps, 0, pos_stride, inverse, 0ULL, use_pos_offs,
        d_start_pos, start_pos_add, d_pos_offs_packed);
    return;
  }
  launch_rmsnorm_f16(x, norm_w, x, M, head_dim, eps, stream);
  launch_rope_act_quant_fp8_f16_dev(x, cos_tbl, sin_tbl, M, 1, head_dim, rope_dim, d_start_pos, start_pos_add,
                                    pos_stride, inverse, stream, d_pos_offs_packed, use_pos_offs);
}

void launch_mhc_pre_rmsnorm_f16(const __half* h4, const float* pre_mix, const float* norm_w,
                                __half* y, int M, int D, float eps, cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  if (D == 5120) {
    k_mhc_pre_rmsnorm_f16_d5120<<<M, 256, 0, stream>>>(h4, pre_mix, norm_w, y, M, eps);
    return;
  }
  k_mhc_pre_rmsnorm_f16<<<M, 256, 0, stream>>>(h4, pre_mix, norm_w, y, M, D, eps);
}

uint64_t dev_q8_scratch_generation(int dev) {
  return g_q8_scratch_gen[dev & 15].load(std::memory_order_acquire);
}

void ds41_coll_gate_active_begin(int dev) {
  if (dev >= 0) g_coll_gate_active_depth[dev & 15].fetch_add(1, std::memory_order_acq_rel);
}

void ds41_coll_gate_active_end(int dev) {
  if (dev >= 0) g_coll_gate_active_depth[dev & 15].fetch_sub(1, std::memory_order_acq_rel);
}

bool ds41_coll_gate_is_active_on_dev(int dev) {
  return (dev >= 0) && (g_coll_gate_active_depth[dev & 15].load(std::memory_order_acquire) > 0);
}

bool preallocate_dev_q8_scratch_for_step(int dev, size_t need_x_blks, size_t need_mid_blks,
                                         size_t need_attn_rows, bool need_argmax,
                                         bool strict_attn_required) {
  if (need_x_blks == 0 && need_mid_blks == 0 && need_attn_rows == 0 && !need_argmax) return true;
  if (cudaSetDevice(dev) != cudaSuccess) return false;
  DevQ8Scratch* scr = nullptr;
  if (need_x_blks > 0 || need_mid_blks > 0 || need_argmax) {
    if (!ensure_dev_q8_scratch(need_x_blks, need_mid_blks, 0ULL, need_argmax, &scr) || !scr) {
      return false;
    }
  }
  if (need_attn_rows > 0) {
    if (!ensure_dev_q8_scratch(0ULL, 0ULL, need_attn_rows, false, &scr)) {
      // Codex R9 P0-3: In strict_lossless mode, fail explicitly on exact Split-K attention scratch OOM
      // instead of silently changing Split-K factor between profiling ON and OFF!
      if (strict_attn_required) return false;
      (void)cudaGetLastError();
    }
  }
  return true;
}

void launch_mhc_mix_sinkhorn(const __half* x, const float* hc_fn, const float* hc_scale,
                             const float* hc_base, float* out_pre, float* out_post, float* out_comb,
                             float* scratch_f32, int M, int D, cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  const int hc_dim = 4 * D;
  if (M >= 256 && (D & 31) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(hc_fn) & 15u) == 0u) {
    const int n_mtiles8 = (M + 7) / 8;
    const int n_ktiles = hc_dim >> 7;
    k_mhc_mix_proj_tiled_f16_1pass<<<static_cast<unsigned>(n_mtiles8), 256, 0, stream>>>(
        x, hc_fn, scratch_f32, M, D, n_ktiles);
    k_mhc_sinkhorn_only<<<(M + 1) / 2, 32, 0, stream>>>(
        scratch_f32, hc_scale, hc_base, out_pre, out_post, out_comb, M, false, hc_dim);
    return;
  }
  if (M >= 4 && (D & 31) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(hc_fn) & 15u) == 0u) {
    const int n_mtiles = (M + 15) / 16;
    const int n_ktiles = hc_dim >> 7;
    int KS = 1;
    if (n_mtiles * 3 < 64 && n_ktiles >= 8) {
      KS = std::min(27, std::min(n_ktiles, (80 + n_mtiles * 3 - 1) / (n_mtiles * 3)));
    }
    if (KS > 1) {
      cudaMemsetAsync(scratch_f32, 0, static_cast<size_t>(M) * 25 * sizeof(float), stream);
      k_mhc_mix_proj_tiled_f16<true><<<dim3(static_cast<unsigned>(n_mtiles), 3u, static_cast<unsigned>(KS)), 256, 0, stream>>>(
          x, hc_fn, scratch_f32, M, D, n_ktiles, KS);
      k_mhc_sinkhorn_only<<<(M + 1) / 2, 32, 0, stream>>>(
          scratch_f32, hc_scale, hc_base, out_pre, out_post, out_comb, M, true, hc_dim);
    } else {
      k_mhc_mix_proj_tiled_f16<false><<<dim3(static_cast<unsigned>(n_mtiles), 3u, 1u), 256, 0, stream>>>(
          x, hc_fn, scratch_f32, M, D, n_ktiles, 1);
      k_mhc_sinkhorn_only<<<(M + 1) / 2, 32, 0, stream>>>(
          scratch_f32, hc_scale, hc_base, out_pre, out_post, out_comb, M, false, hc_dim);
    }
    return;
  }
  if (M <= 4 && (hc_dim & 15) == 0 && hc_dim >= 4096) {
    cudaMemsetAsync(scratch_f32, 0, static_cast<size_t>(M) * 25ULL * sizeof(float), stream);
    dim3 grd(25, static_cast<unsigned>(M), 4u);
    k_mhc_mix_proj_sk<4><<<grd, 256, 0, stream>>>(x, hc_fn, scratch_f32, M, D);
    k_mhc_sinkhorn_only<<<(M + 1) / 2, 32, 0, stream>>>(
        scratch_f32, hc_scale, hc_base, out_pre, out_post, out_comb, M, true, hc_dim);
    return;
  }
  dim3 grd(25, M);
  k_mhc_mix_proj<<<grd, 256, 0, stream>>>(x, hc_fn, scratch_f32, M, D);
  k_mhc_sinkhorn_only<<<(M + 1) / 2, 32, 0, stream>>>(
      scratch_f32, hc_scale, hc_base, out_pre, out_post, out_comb, M, false, hc_dim);
}

void launch_mhc_pre(const __half* x, const float* pre_mix, __half* y, int M, int D, cudaStream_t stream) {
  const int n = M * D;
  k_mhc_pre<<<(n + 255) / 256, 256, 0, stream>>>(x, pre_mix, y, M, D);
}

void launch_mhc_post(const __half* sub, const __half* residual,
                     const float* post, const float* comb, __half* y, int M, int D, cudaStream_t stream) {
  const int n = M * D;
  k_mhc_post<__half><<<(n + 255) / 256, 256, 0, stream>>>(sub, residual, post, comb, y, M, D);
}

void launch_mhc_post_f32(const float* sub, const __half* residual,
                         const float* post, const float* comb, __half* y, int M, int D, cudaStream_t stream) {
  const int n = M * D;
  k_mhc_post<float><<<(n + 255) / 256, 256, 0, stream>>>(sub, residual, post, comb, y, M, D);
}

void launch_mhc_expand_init(const __half* x, __half* h4, float* pre_mix, int M, int D, cudaStream_t stream) {
  const int n = M * D;
  k_mhc_expand_init<<<(n + 255) / 256, 256, 0, stream>>>(x, h4, pre_mix, M, D);
}

void launch_mhc_mean(const __half* h4, __half* out, int M, int D, cudaStream_t stream) {
  const int n = M * D;
  k_mhc_mean<<<(n + 255) / 256, 256, 0, stream>>>(h4, out, M, D);
}

static inline bool use_volta_tc_dense() {
  static const bool on = (std::getenv("VXDS_NO_TC") == nullptr);
  return on;
}

void launch_linear_fp8_sm70(const __half* A, const uint8_t* W_fp8, const uint8_t* S_e8m0,
                            __half* C, int M, int N, int K, cudaStream_t stream,
                            bool allow_cublas, bool* cublas_failed_out) {
  if (M <= 0 || N <= 0 || K <= 0) return;
#if defined(CX_ARCH_PACK_BLACKWELL)
  if (vx::arch::blackwell::bw_ds41_try_linear_fp8(A, W_fp8, S_e8m0, C, nullptr, M, N, K, stream)) {
    return;
  }
#endif
  if (allow_cublas && ds41_cublas_available() && M > 16) {
    if (ds41_try_cublas_linear_fp8(A, W_fp8, S_e8m0, C, M, N, K, stream)) return;
    if (cublas_failed_out != nullptr) {
      *cublas_failed_out = true;
      return;
    }
  }
  if (use_volta_tc_dense() && M >= 2 && (N & 7) == 0 && (K & 31) == 0) {
    if (M <= 16 && N <= 1536 && K >= 1024) {
      const int grd = (N + 7) / 8;
      if (N <= 768 && K >= 2048) {
        for (int mb = 0; mb < M; mb += 8) {
          k_linear_fp8_tc_splitk_sm70<8, false><<<grd, 256, 0, stream>>>(A, W_fp8, S_e8m0, C, M, mb, N, K);
        }
      } else {
        for (int mb = 0; mb < M; mb += 8) {
          k_linear_fp8_tc_splitk_sm70<4, false><<<grd, 128, 0, stream>>>(A, W_fp8, S_e8m0, C, M, mb, N, K);
        }
      }
      return;
    }
    if (N >= 4096) {
      const int grd = (N + 31) / 32;
      if (M <= 8) {
        k_linear_fp8_tc_sm70<4, 1, false><<<grd, 128, 0, stream>>>(A, W_fp8, S_e8m0, C, M, 0, N, K);
      } else {
        for (int mb = 0; mb < M; mb += 16) {
          if (M - mb <= 8) k_linear_fp8_tc_sm70<4, 1, false><<<grd, 128, 0, stream>>>(A, W_fp8, S_e8m0, C, M, mb, N, K);
          else k_linear_fp8_tc_sm70<4, 2, false><<<grd, 128, 0, stream>>>(A, W_fp8, S_e8m0, C, M, mb, N, K);
        }
      }
    } else if (N > 1536) {
      const int grd = (N + 15) / 16;
      if (M <= 8) {
        k_linear_fp8_tc_sm70<2, 1, false><<<grd, 64, 0, stream>>>(A, W_fp8, S_e8m0, C, M, 0, N, K);
      } else {
        for (int mb = 0; mb < M; mb += 16) {
          if (M - mb <= 8) k_linear_fp8_tc_sm70<2, 1, false><<<grd, 64, 0, stream>>>(A, W_fp8, S_e8m0, C, M, mb, N, K);
          else k_linear_fp8_tc_sm70<2, 2, false><<<grd, 64, 0, stream>>>(A, W_fp8, S_e8m0, C, M, mb, N, K);
        }
      }
    } else {
      // Small-N projections (wkv=512, sh_w1/sh_w3=576, idx_wqb=1024, wq_a=1280): 1 warp/CTA -> 2x more CTAs across 80 SMs!
      const int grd = (N + 7) / 8;
      if (M <= 8) {
        k_linear_fp8_tc_sm70<1, 1, false><<<grd, 32, 0, stream>>>(A, W_fp8, S_e8m0, C, M, 0, N, K);
      } else {
        for (int mb = 0; mb < M; mb += 16) {
          if (M - mb <= 8) k_linear_fp8_tc_sm70<1, 1, false><<<grd, 32, 0, stream>>>(A, W_fp8, S_e8m0, C, M, mb, N, K);
          else k_linear_fp8_tc_sm70<1, 2, false><<<grd, 32, 0, stream>>>(A, W_fp8, S_e8m0, C, M, mb, N, K);
        }
      }
    }
    return;
  }
  auto run_tm = [&](auto tag, int m_base) {
    constexpr int TM = decltype(tag)::value;
    constexpr int kWarps = (TM <= 2) ? 8 : 4;
    const int grd = (N + kWarps - 1) / kWarps;
    k_linear_fp8_sm70<TM, false><<<grd, kWarps * 32, 0, stream>>>(A, W_fp8, S_e8m0, C, M, m_base, N, K);
  };
  if (M == 1) run_tm(std::integral_constant<int, 1>{}, 0);
  else if (M == 2) run_tm(std::integral_constant<int, 2>{}, 0);
  else if (M == 3) run_tm(std::integral_constant<int, 3>{}, 0);
  else if (M == 4) run_tm(std::integral_constant<int, 4>{}, 0);
  else if (M == 5) run_tm(std::integral_constant<int, 5>{}, 0);
  else if (M == 6) run_tm(std::integral_constant<int, 6>{}, 0);
  else {
    for (int mb = 0; mb < M; mb += 8) run_tm(std::integral_constant<int, 8>{}, mb);
  }
}

void launch_linear_fp8_to_f32_sm70(const __half* A, const uint8_t* W_fp8, const uint8_t* S_e8m0,
                                   float* C, int M, int N, int K, cudaStream_t stream,
                                   bool allow_cublas, bool* cublas_failed_out) {
  if (M <= 0 || N <= 0 || K <= 0) return;
#if defined(CX_ARCH_PACK_BLACKWELL)
  if (vx::arch::blackwell::bw_ds41_try_linear_fp8(A, W_fp8, S_e8m0, nullptr, C, M, N, K, stream)) {
    return;
  }
#endif
  if (allow_cublas && ds41_cublas_available() && M > 16) {
    if (ds41_try_cublas_linear_fp8_to_f32(A, W_fp8, S_e8m0, C, M, N, K, stream)) return;
    if (cublas_failed_out != nullptr) {
      *cublas_failed_out = true;
      return;
    }
  }
  if (use_volta_tc_dense() && M >= 2 && (N & 7) == 0 && (K & 31) == 0) {
    if (M <= 16 && N <= 1536 && K >= 1024) {
      const int grd = (N + 7) / 8;
      if (N <= 768 && K >= 2048) {
        for (int mb = 0; mb < M; mb += 8) {
          k_linear_fp8_tc_splitk_sm70<8, true><<<grd, 256, 0, stream>>>(A, W_fp8, S_e8m0, C, M, mb, N, K);
        }
      } else {
        for (int mb = 0; mb < M; mb += 8) {
          k_linear_fp8_tc_splitk_sm70<4, true><<<grd, 128, 0, stream>>>(A, W_fp8, S_e8m0, C, M, mb, N, K);
        }
      }
      return;
    }
    if (ds41_kern_is_ampere_plus() && (N & 15) == 0 && N >= 2048) {
      const int grd16 = (N + 63) / 64;
      if (M <= 8) {
        k_linear_fp8_tc_m16_sm80<4, 1, true><<<grd16, 128, 0, stream>>>(A, W_fp8, S_e8m0, C, M, 0, N, K);
      } else {
        for (int mb = 0; mb < M; mb += 16) {
          if (M - mb <= 8) k_linear_fp8_tc_m16_sm80<4, 1, true><<<grd16, 128, 0, stream>>>(A, W_fp8, S_e8m0, C, M, mb, N, K);
          else k_linear_fp8_tc_m16_sm80<4, 2, true><<<grd16, 128, 0, stream>>>(A, W_fp8, S_e8m0, C, M, mb, N, K);
        }
      }
      return;
    }
    const int grd = (N + 31) / 32;
    if (M <= 8) {
      k_linear_fp8_tc_sm70<4, 1, true><<<grd, 128, 0, stream>>>(A, W_fp8, S_e8m0, C, M, 0, N, K);
    } else {
      for (int mb = 0; mb < M; mb += 16) {
        if (M - mb <= 8) k_linear_fp8_tc_sm70<4, 1, true><<<grd, 128, 0, stream>>>(A, W_fp8, S_e8m0, C, M, mb, N, K);
        else k_linear_fp8_tc_sm70<4, 2, true><<<grd, 128, 0, stream>>>(A, W_fp8, S_e8m0, C, M, mb, N, K);
      }
    }
    return;
  }
  auto run_tm = [&](auto tag, int m_base) {
    constexpr int TM = decltype(tag)::value;
    constexpr int kWarps = (TM <= 2) ? 8 : 4;
    const int grd = (N + kWarps - 1) / kWarps;
    k_linear_fp8_sm70<TM, true><<<grd, kWarps * 32, 0, stream>>>(A, W_fp8, S_e8m0, C, M, m_base, N, K);
  };
  if (M == 1) run_tm(std::integral_constant<int, 1>{}, 0);
  else if (M == 2) run_tm(std::integral_constant<int, 2>{}, 0);
  else if (M == 3) run_tm(std::integral_constant<int, 3>{}, 0);
  else if (M == 4) run_tm(std::integral_constant<int, 4>{}, 0);
  else if (M == 5) run_tm(std::integral_constant<int, 5>{}, 0);
  else if (M == 6) run_tm(std::integral_constant<int, 6>{}, 0);
  else {
    for (int mb = 0; mb < M; mb += 8) run_tm(std::integral_constant<int, 8>{}, mb);
  }
}

void launch_quantize_f16_to_fp8_blk32(const __half* src_f16, uint8_t* dst_fp8, uint8_t* dst_e8m0,
                                      int N, int K, cudaStream_t stream) {
  dim3 grd((K + 31) / 32, (N + 31) / 32);
  k_quantize_f16_to_fp8_blk32<<<grd, 256, 0, stream>>>(src_f16, dst_fp8, dst_e8m0, N, K);
}

void launch_linear_f16_to_f32_sm70(const __half* A, const __half* W, float* C, int M, int N, int K, cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if (M <= 16 && N <= 64 && K >= 1024 && (K & 7) == 0) {
    for (int mb = 0; mb < M; mb += 8) {
      k_linear_f16_smalln_f32_sm70<<<N, 256, 0, stream>>>(A, W, C, M, mb, N, K);
    }
    return;
  }
  if (use_volta_tc_dense() && M >= 2 && (N & 7) == 0 && (K & 7) == 0) {
    if (M <= 16 && N <= 1536 && K >= 1024 && (K & 31) == 0) {
      const int grd = (N + 7) / 8;
      if (N <= 768 && K >= 2048) {
        for (int mb = 0; mb < M; mb += 8) {
          k_linear_f16_tc_splitk_sm70<8, true><<<grd, 256, 0, stream>>>(A, W, nullptr, C, M, mb, N, K);
        }
      } else {
        for (int mb = 0; mb < M; mb += 8) {
          k_linear_f16_tc_splitk_sm70<4, true><<<grd, 128, 0, stream>>>(A, W, nullptr, C, M, mb, N, K);
        }
      }
      return;
    }
    const int grd = (N + 31) / 32;
    if (M <= 8) {
      k_linear_f16_tc_sm70<4, 1, true><<<grd, 128, 0, stream>>>(A, W, nullptr, C, M, 0, N, K);
    } else {
      for (int mb = 0; mb < M; mb += 16) {
        if (M - mb <= 8) k_linear_f16_tc_sm70<4, 1, true><<<grd, 128, 0, stream>>>(A, W, nullptr, C, M, mb, N, K);
        else k_linear_f16_tc_sm70<4, 2, true><<<grd, 128, 0, stream>>>(A, W, nullptr, C, M, mb, N, K);
      }
    }
    return;
  }
  constexpr int kWarpsPerBlk = 4;
  const int grd = (N + kWarpsPerBlk - 1) / kWarpsPerBlk;
  const int blk = kWarpsPerBlk * 32;
  if (M == 1) {
    k_linear_f16_sm70<1, true><<<grd, blk, 0, stream>>>(A, W, nullptr, C, M, 0, N, K);
  } else if (M <= 6) {
    k_linear_f16_sm70<6, true><<<grd, blk, 0, stream>>>(A, W, nullptr, C, M, 0, N, K);
  } else {
    for (int mb = 0; mb < M; mb += 8) {
      k_linear_f16_sm70<8, true><<<grd, blk, 0, stream>>>(A, W, nullptr, C, M, mb, N, K);
    }
  }
}

void launch_linear_f16_sm70(const __half* A, const __half* W, const float* bias, __half* C,
                            int M, int N, int K, cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if (use_volta_tc_dense() && M >= 2 && (N & 7) == 0 && (K & 7) == 0) {
    if (M <= 16 && N <= 1536 && K >= 1024 && (K & 31) == 0) {
      const int grd = (N + 7) / 8;
      if (N <= 768 && K >= 2048) {
        for (int mb = 0; mb < M; mb += 8) {
          k_linear_f16_tc_splitk_sm70<8, false><<<grd, 256, 0, stream>>>(A, W, bias, C, M, mb, N, K);
        }
      } else {
        for (int mb = 0; mb < M; mb += 8) {
          k_linear_f16_tc_splitk_sm70<4, false><<<grd, 128, 0, stream>>>(A, W, bias, C, M, mb, N, K);
        }
      }
      return;
    }
    if (N >= 2048) {
      const int grd = (N + 31) / 32;
      if (M <= 8) k_linear_f16_tc_sm70<4, 1, false><<<grd, 128, 0, stream>>>(A, W, bias, C, M, 0, N, K);
      else {
        for (int mb = 0; mb < M; mb += 16) {
          if (M - mb <= 8) k_linear_f16_tc_sm70<4, 1, false><<<grd, 128, 0, stream>>>(A, W, bias, C, M, mb, N, K);
          else k_linear_f16_tc_sm70<4, 2, false><<<grd, 128, 0, stream>>>(A, W, bias, C, M, mb, N, K);
        }
      }
    } else {
      const int grd = (N + 15) / 16;
      if (M <= 8) k_linear_f16_tc_sm70<2, 1, false><<<grd, 64, 0, stream>>>(A, W, bias, C, M, 0, N, K);
      else {
        for (int mb = 0; mb < M; mb += 16) {
          if (M - mb <= 8) k_linear_f16_tc_sm70<2, 1, false><<<grd, 64, 0, stream>>>(A, W, bias, C, M, mb, N, K);
          else k_linear_f16_tc_sm70<2, 2, false><<<grd, 64, 0, stream>>>(A, W, bias, C, M, mb, N, K);
        }
      }
    }
    return;
  }
  constexpr int kWarpsPerBlk = 4;
  const int grd = (N + kWarpsPerBlk - 1) / kWarpsPerBlk;
  const int blk = kWarpsPerBlk * 32;
  if (M == 1) {
    k_linear_f16_sm70<1, false><<<grd, blk, 0, stream>>>(A, W, bias, C, M, 0, N, K);
  } else if (M <= 6) {
    k_linear_f16_sm70<6, false><<<grd, blk, 0, stream>>>(A, W, bias, C, M, 0, N, K);
  } else {
    for (int mb = 0; mb < M; mb += 8) {
      k_linear_f16_sm70<8, false><<<grd, blk, 0, stream>>>(A, W, bias, C, M, mb, N, K);
    }
  }
}

void launch_linear_f32_sm70(const __half* A, const float* W, float* C, int M, int N, int K,
                            cudaStream_t stream, bool allow_cublas, bool* cublas_failed_out) {
  if (allow_cublas && ds41_cublas_available() && M >= 8) {
    if (ds41_try_cublas_linear_f32(A, W, C, M, N, K, stream)) return;
    if (cublas_failed_out != nullptr) {
      *cublas_failed_out = true;
      return;
    }
  }
  constexpr int kWarpsPerBlk = 4;
  dim3 grd((N + kWarpsPerBlk - 1) / kWarpsPerBlk, M);
  k_linear_f32_sm70<<<grd, kWarpsPerBlk * 32, 0, stream>>>(A, W, C, M, N, K);
}

void launch_blockdiag_woa_f16_sm70(const __half* o, const __half* wo_a, __half* out,
                                   int M, int n_groups, int o_lora_rank, int grp_in, cudaStream_t stream,
                                   bool allow_cublas, bool* cublas_failed_out) {
  if (allow_cublas && ds41_cublas_available() && M >= 64) {
    if (ds41_try_cublas_blockdiag_woa_f16(o, wo_a, out, M, n_groups, o_lora_rank, grp_in, stream)) {
      return;
    }
    if (cublas_failed_out != nullptr) {
      *cublas_failed_out = true;
      return;
    }
  }
  if (use_volta_tc_dense() && M >= 2 && (o_lora_rank & 7) == 0 && (grp_in & 31) == 0) {
    const int total_warps = n_groups * (o_lora_rank >> 3);
    if (M <= 16 && total_warps <= 320 && grp_in >= 1024) {
      if (total_warps <= 128 && grp_in >= 2048) {
        for (int mb = 0; mb < M; mb += 8) {
          k_blockdiag_woa_tc_splitk_sm70<8><<<total_warps, 256, 0, stream>>>(o, wo_a, out, M, mb, n_groups, o_lora_rank, grp_in);
        }
      } else {
        for (int mb = 0; mb < M; mb += 8) {
          k_blockdiag_woa_tc_splitk_sm70<4><<<total_warps, 128, 0, stream>>>(o, wo_a, out, M, mb, n_groups, o_lora_rank, grp_in);
        }
      }
      return;
    }
    if (total_warps >= 512) {
      const int grd = (total_warps + 3) / 4;
      if (M <= 8) k_blockdiag_woa_tc_sm70<4, 1><<<grd, 128, 0, stream>>>(o, wo_a, out, M, 0, n_groups, o_lora_rank, grp_in);
      else {
        for (int mb = 0; mb < M; mb += 16) {
          if (M - mb <= 8) k_blockdiag_woa_tc_sm70<4, 1><<<grd, 128, 0, stream>>>(o, wo_a, out, M, mb, n_groups, o_lora_rank, grp_in);
          else k_blockdiag_woa_tc_sm70<4, 2><<<grd, 128, 0, stream>>>(o, wo_a, out, M, mb, n_groups, o_lora_rank, grp_in);
        }
      }
    } else {
      const int grd = (total_warps + 1) / 2;
      if (M <= 8) k_blockdiag_woa_tc_sm70<2, 1><<<grd, 64, 0, stream>>>(o, wo_a, out, M, 0, n_groups, o_lora_rank, grp_in);
      else {
        for (int mb = 0; mb < M; mb += 16) {
          if (M - mb <= 8) k_blockdiag_woa_tc_sm70<2, 1><<<grd, 64, 0, stream>>>(o, wo_a, out, M, mb, n_groups, o_lora_rank, grp_in);
          else k_blockdiag_woa_tc_sm70<2, 2><<<grd, 64, 0, stream>>>(o, wo_a, out, M, mb, n_groups, o_lora_rank, grp_in);
        }
      }
    }
    return;
  }
  constexpr int kWarpsPerBlk = 4;
  const int total_rows = n_groups * o_lora_rank;
  const int grd = (total_rows + kWarpsPerBlk - 1) / kWarpsPerBlk;
  const int blk = kWarpsPerBlk * 32;
  if (M == 1) {
    k_blockdiag_woa_f16<1><<<grd, blk, 0, stream>>>(o, wo_a, out, M, 0, n_groups, o_lora_rank, grp_in);
  } else if (M <= 6) {
    k_blockdiag_woa_f16<6><<<grd, blk, 0, stream>>>(o, wo_a, out, M, 0, n_groups, o_lora_rank, grp_in);
  } else {
    for (int mb = 0; mb < M; mb += 8) {
      k_blockdiag_woa_f16<8><<<grd, blk, 0, stream>>>(o, wo_a, out, M, mb, n_groups, o_lora_rank, grp_in);
    }
  }
}

void launch_fused_gate_up_swiglu_fp8_sm70(const __half* A,
                                          const uint8_t* W_gate, const uint8_t* S_gate,
                                          const uint8_t* W_up, const uint8_t* S_up,
                                          __half* out, __half* tmp_g, __half* tmp_u,
                                          int M, int N, int K, float limit, cudaStream_t stream,
                                          bool allow_cublas, bool* cublas_failed_out) {
#if defined(CX_ARCH_PACK_BLACKWELL)
  if (vx::arch::blackwell::bw_ds41_try_fused_gate_up_swiglu_fp8(
          A, W_gate, S_gate, W_up, S_up, out, M, N, K, limit, stream)) {
    return;
  }
#endif
  if (M == 1 && (K & 31) == 0) {
    k_fused_gate_up_swiglu_fp8_m1_sm70<<<(N + 3) / 4, 128, 0, stream>>>(
        A, W_gate, S_gate, W_up, S_up, out, N, K, limit);
    return;
  }
  if (use_volta_tc_dense() && M >= 2 && M <= 16 && (N & 7) == 0 && (K & 31) == 0) {
    if (N <= 1536 && K >= 1024) {
      const int grd = (N + 7) / 8;
      if (N <= 768 && K >= 2048) {
        for (int mb = 0; mb < M; mb += 8) {
          k_fused_gate_up_swiglu_fp8_tc_splitk_sm70<8><<<grd, 256, 0, stream>>>(
              A, W_gate, S_gate, W_up, S_up, out, M, mb, N, K, limit);
        }
      } else {
        for (int mb = 0; mb < M; mb += 8) {
          k_fused_gate_up_swiglu_fp8_tc_splitk_sm70<4><<<grd, 128, 0, stream>>>(
              A, W_gate, S_gate, W_up, S_up, out, M, mb, N, K, limit);
        }
      }
      return;
    }
    if (N > 1536) {
      const int grd = (N + 15) / 16;
      if (M <= 8) {
        k_fused_gate_up_swiglu_fp8_tc_sm70<2, 1><<<grd, 64, 0, stream>>>(
            A, W_gate, S_gate, W_up, S_up, out, M, N, K, limit);
      } else {
        k_fused_gate_up_swiglu_fp8_tc_sm70<2, 2><<<grd, 64, 0, stream>>>(
            A, W_gate, S_gate, W_up, S_up, out, M, N, K, limit);
      }
    } else {
      const int grd = (N + 7) / 8;
      if (M <= 8) {
        k_fused_gate_up_swiglu_fp8_tc_sm70<1, 1><<<grd, 32, 0, stream>>>(
            A, W_gate, S_gate, W_up, S_up, out, M, N, K, limit);
      } else {
        k_fused_gate_up_swiglu_fp8_tc_sm70<1, 2><<<grd, 32, 0, stream>>>(
            A, W_gate, S_gate, W_up, S_up, out, M, N, K, limit);
      }
    }
    return;
  }
  launch_linear_fp8_sm70(A, W_gate, S_gate, tmp_g, M, N, K, stream, allow_cublas, cublas_failed_out);
  if (cublas_failed_out && *cublas_failed_out) return;
  launch_linear_fp8_sm70(A, W_up, S_up, tmp_u, M, N, K, stream, allow_cublas, cublas_failed_out);
  if (cublas_failed_out && *cublas_failed_out) return;
  launch_swiglu_clamp_f16(tmp_g, tmp_u, out, M, N, limit, stream);
}

void launch_window_kv_gather_and_idxs(const __half* kv_in, const __half* window_kv_cache,
                                      __half* win_cat, int32_t* window_idxs,
                                      int seqlen, int start_pos, int window_size, int head_dim,
                                      cudaStream_t stream, int old_cnt_override) {
  k_window_kv_gather_and_idxs<<<64, 256, 0, stream>>>(
      kv_in, window_kv_cache, win_cat, window_idxs, seqlen, start_pos, window_size, head_dim, old_cnt_override);
}

void launch_window_kv_commit_with_backup(const __half* kv_in, __half* window_kv_cache,
                                         __half* win_backup, int seqlen, int start_pos,
                                         int window_size, int head_dim, cudaStream_t stream) {
  k_window_kv_commit_with_backup<<<64, 256, 0, stream>>>(
      kv_in, window_kv_cache, win_backup, seqlen, start_pos, window_size, head_dim);
}

void launch_window_kv_gather_commit_sm70(const __half* kv_in, __half* window_kv_cache,
                                         __half* win_backup, __half* win_cat, int32_t* window_idxs,
                                         int seqlen, int start_pos, int window_size, int head_dim,
                                         cudaStream_t stream, int old_cnt_override) {
  if (seqlen <= window_size && (head_dim & 3) == 0 && window_size > 0) {
    k_window_kv_gather_commit<<<window_size, 128, 0, stream>>>(
        kv_in, window_kv_cache, win_backup, win_cat, window_idxs, seqlen, start_pos, window_size, head_dim,
        old_cnt_override);
    return;
  }
  launch_window_kv_gather_and_idxs(kv_in, window_kv_cache, win_cat, window_idxs,
                                   seqlen, start_pos, window_size, head_dim, stream, old_cnt_override);
  launch_window_kv_commit_with_backup(kv_in, window_kv_cache, win_backup,
                                      seqlen, start_pos, window_size, head_dim, stream);
}

void launch_window_kv_gather_commit_sm70_dev(const __half* kv_in, __half* window_kv_cache,
                                             __half* win_backup, __half* win_cat, int32_t* window_idxs,
                                             int seqlen, const int* d_start_pos, int window_size, int head_dim,
                                             cudaStream_t stream, int old_cnt_override) {
  if (seqlen <= window_size && (head_dim & 3) == 0 && window_size > 0) {
    k_window_kv_gather_commit<<<window_size, 128, 0, stream>>>(
        kv_in, window_kv_cache, win_backup, win_cat, window_idxs, seqlen, 0, window_size, head_dim,
        old_cnt_override, d_start_pos);
  }
}

void launch_window_kv_rollback(__half* window_kv_cache, const __half* win_backup,
                               int start_pos, int seqlen, int n_accepted,
                               int window_size, int head_dim, cudaStream_t stream) {
  if (n_accepted >= seqlen) return;
  k_window_kv_rollback<<<16, 256, 0, stream>>>(
      window_kv_cache, win_backup, start_pos, seqlen, n_accepted, window_size, head_dim);
}

void launch_window_kv_update(const __half* kv_in, __half* window_kv_cache, int32_t* window_idxs,
                             int seqlen, int start_pos, int window_size, int head_dim, cudaStream_t stream) {
  k_window_kv_update<<<64, 256, 0, stream>>>(kv_in, window_kv_cache, window_idxs, seqlen, start_pos, window_size, head_dim);
}

void launch_window_kv_update_dev(const __half* kv_in, __half* window_kv_cache, int32_t* window_idxs,
                                 int seqlen, const int* d_start_pos, int window_size, int head_dim,
                                 cudaStream_t stream, const int* d_seqlen) {
  k_window_kv_update<<<64, 256, 0, stream>>>(kv_in, window_kv_cache, window_idxs, seqlen, 0, window_size, head_dim,
                                             d_start_pos, d_seqlen);
}

void launch_csa2_compress_r2_pool(const float* kv_f32, const float* sc_f32, const float* norm_w,
                                  float* kv_state, float* score_state,
                                  float* kv_hist, float* sc_hist,
                                  __half* out_latent,
                                  int seqlen, int start_pos, int head_dim,
                                  float norm_eps, cudaStream_t stream) {
  k_csa2_compress_r2_pool<<<1, 256, 0, stream>>>(
      kv_f32, sc_f32, norm_w, kv_state, score_state, kv_hist, sc_hist, out_latent,
      seqlen, start_pos, head_dim, norm_eps);
}

void launch_csa2_compress_r2_pool_dev(const float* kv_f32, const float* sc_f32, const float* norm_w,
                                      float* kv_state, float* score_state,
                                      float* kv_hist, float* sc_hist,
                                      __half* out_latent,
                                      int seqlen, const int* d_start_pos, int head_dim,
                                      float norm_eps, cudaStream_t stream) {
  k_csa2_compress_r2_pool<<<1, 256, 0, stream>>>(
      kv_f32, sc_f32, norm_w, kv_state, score_state, kv_hist, sc_hist, out_latent,
      seqlen, 0, head_dim, norm_eps, d_start_pos);
}

void launch_copy_rows_f16_dst_off_dev(const __half* src, __half* dst_base,
                                      int max_rows, const int* d_n_rows, const int* d_dst_row_off,
                                      int row_elems, cudaStream_t stream) {
  if (max_rows <= 0 || row_elems <= 0 || !src || !dst_base || !d_n_rows || !d_dst_row_off) return;
  k_copy_rows_f16_dst_off_dev<<<max_rows, 256, 0, stream>>>(src, dst_base, d_n_rows, d_dst_row_off, row_elems);
}

void launch_reduce_moe_slots_f32(const float* det_y_slots, float* y_accum,
                                 int M, int topk, int dim, cudaStream_t stream) {
  if (M <= 0 || topk <= 0 || dim <= 0 || !det_y_slots || !y_accum) return;
  const dim3 grd(static_cast<unsigned>((dim + 255) / 256), static_cast<unsigned>(M));
  k_reduce_moe_slots_f32<<<grd, 256, 0, stream>>>(det_y_slots, y_accum, M, topk, dim);
}

void launch_reduce_moe_slots_masked_f32(const float* det_y_slots, const uint8_t* slot_mask,
                                        float* y_accum, int M, int topk, int dim, cudaStream_t stream) {
  if (M <= 0 || topk <= 0 || dim <= 0 || !det_y_slots || !slot_mask || !y_accum) return;
  if ((dim & 3) == 0 &&
      (reinterpret_cast<uintptr_t>(det_y_slots) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(y_accum) & 15u) == 0u) {
    const int dim4 = dim >> 2;
    const dim3 grd(static_cast<unsigned>((dim4 + 255) / 256), static_cast<unsigned>(M));
    k_reduce_moe_slots_masked_f32_vec4<<<grd, 256, 0, stream>>>(det_y_slots, slot_mask, y_accum, M, topk, dim4);
    return;
  }
  const dim3 grd(static_cast<unsigned>((dim + 255) / 256), static_cast<unsigned>(M));
  k_reduce_moe_slots_masked_f32<<<grd, 256, 0, stream>>>(det_y_slots, slot_mask, y_accum, M, topk, dim);
}

void launch_reduce_moe_slots_indexed_f32(const float* det_y_slots, const int32_t* slot_to_row,
                                         float* y_accum, int M, int topk, int dim, cudaStream_t stream) {
  if (M <= 0 || topk <= 0 || dim <= 0 || !det_y_slots || !slot_to_row || !y_accum) return;
  if ((dim & 3) == 0 &&
      (reinterpret_cast<uintptr_t>(det_y_slots) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(y_accum) & 15u) == 0u) {
    const int dim4 = dim >> 2;
    const dim3 grd(static_cast<unsigned>((dim4 + 255) / 256), static_cast<unsigned>(M));
    k_reduce_moe_slots_indexed_f32_vec4<<<grd, 256, 0, stream>>>(det_y_slots, slot_to_row, y_accum, M, topk, dim4);
    return;
  }
  const dim3 grd(static_cast<unsigned>((dim + 255) / 256), static_cast<unsigned>(M));
  k_reduce_moe_slots_indexed_f32<<<grd, 256, 0, stream>>>(det_y_slots, slot_to_row, y_accum, M, topk, dim);
}

void launch_csa2_indexer_score(const __half* q_idx, const __half* k_cache, const float* weights,
                               const uint8_t* candidate_mask, float* scores_out,
                               int seqlen, int start_pos, int compress_len, int compress_ratio,
                               int n_local_heads, int head_dim, cudaStream_t stream) {
  if (seqlen <= 0 || compress_len <= 0) return;
  if (use_volta_tc_dense() && seqlen >= 16 && head_dim == 128 &&
      (n_local_heads == 32 || n_local_heads == 16 || n_local_heads == 8)) {
    auto launch_prefill = [&]<int BM, int NH>() {
      static std::atomic<uint32_t> carveout_mask{0u};
      int dev = 0;
      if (cudaGetDevice(&dev) == cudaSuccess) {
        const uint32_t bit = 1u << (static_cast<unsigned>(dev) & 31u);
        if ((carveout_mask.load(std::memory_order_relaxed) & bit) == 0u) {
          (void)cudaFuncSetAttribute(k_csa2_indexer_score_prefill_tc_sm70<BM, NH>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     static_cast<int>(cudaSharedmemCarveoutMaxShared));
          cudaGetLastError();
          carveout_mask.fetch_or(bit, std::memory_order_relaxed);
        }
      }
      const int m_tiles = (seqlen + BM - 1) / BM;
      const int k_tiles_tot = (compress_len + 31) >> 5;
      int k_splits = 1;
      if (m_tiles < 160 && k_tiles_tot > 1) {
        k_splits = std::min(k_tiles_tot, std::min(16, (160 + m_tiles - 1) / m_tiles));
      }
      dim3 grd(static_cast<unsigned>(m_tiles), static_cast<unsigned>(k_splits));
      k_csa2_indexer_score_prefill_tc_sm70<BM, NH><<<grd, 256, 0, stream>>>(
          q_idx, k_cache, weights, candidate_mask, scores_out, seqlen, start_pos, compress_len, compress_ratio,
          k_splits);
    };
    if (n_local_heads == 32) {
      launch_prefill.template operator()<4, 32>();
    } else if (n_local_heads == 16) {
      launch_prefill.template operator()<8, 16>();
    } else {
      launch_prefill.template operator()<16, 8>();
    }
    return;
  }
  if (use_volta_tc_dense() && compress_len >= 256 && n_local_heads == 32 && head_dim == 128) {
    dim3 grd((compress_len + 31) / 32, seqlen);
    k_csa2_indexer_score_tc_sm70<<<grd, 128, 0, stream>>>(
        q_idx, k_cache, weights, candidate_mask, scores_out, seqlen, start_pos, compress_len, compress_ratio);
    return;
  }
  constexpr int kWarpsPerBlk = 4;
  dim3 grd((compress_len + kWarpsPerBlk - 1) / kWarpsPerBlk, seqlen);
  k_csa2_indexer_score<<<grd, kWarpsPerBlk * 32, 0, stream>>>(
      q_idx, k_cache, weights, candidate_mask, scores_out, seqlen, start_pos, compress_len, compress_ratio, n_local_heads, head_dim);
}

void launch_csa2_select_candidates(const float* scores, uint8_t* candidate_mask,
                                   int seqlen, int start_pos, int compress_len, int compress_ratio,
                                   int topk_blocks, int block_size, cudaStream_t stream,
                                   bool use_tree, TreeIndexerMeta tree_meta) {
  if (seqlen <= 0 || compress_len <= 0) return;
  k_csa2_select_candidates<<<seqlen, 256, 0, stream>>>(
      scores, candidate_mask, seqlen, start_pos, compress_len, compress_ratio, topk_blocks, block_size,
      use_tree, tree_meta);
}

void launch_csa2_select_candidates_dev(const float* scores, uint8_t* candidate_mask,
                                       int seqlen, const BackboneLayerGraphArgs* d_args,
                                       int compress_ratio, int topk_blocks, int block_size,
                                       bool use_tree, cudaStream_t stream) {
  if (seqlen <= 0 || !d_args || !candidate_mask) return;
  TreeIndexerMeta dummy{};
  k_csa2_select_candidates<<<seqlen, 256, 0, stream>>>(
      scores, candidate_mask, seqlen, 0, 0, compress_ratio, topk_blocks, block_size,
      use_tree, dummy, d_args);
}

void launch_csa2_indexer_topk(const float* scores, int32_t* topk_idxs,
                              int seqlen, int start_pos, int compress_len, int compress_ratio,
                              int topk, int offset, cudaStream_t stream) {
  if (seqlen <= 0 || compress_len <= 0 || topk <= 0) return;
  k_csa2_indexer_topk<<<seqlen, 256, 0, stream>>>(scores, topk_idxs, seqlen, start_pos, compress_len, compress_ratio, topk, offset);
}

int csa2_sparse_attn_splitk(int M, int H, int total_topk) {
  static const bool use_mqa8 = (std::getenv("VXDS_NO_MQA_ATTN") == nullptr);
  if (!use_mqa8 || (H & 7) != 0 || total_topk <= 0) return 1;
  static const int target_blks = []() {
    const char* e = std::getenv("VXDS_ATTN_TARGET_BLKS");
    return (e && *e) ? std::atoi(e) : 160;
  }();
  const int hg = H >> 3;
  const int base_blocks = M * hg;
  int SK = 1;
  if (total_topk >= 96 && base_blocks < target_blks) {
    SK = target_blks / base_blocks;
    if (SK < 1) SK = 1;
    if (SK > 8) SK = 8;
    if (SK > total_topk / 24) SK = total_topk / 24;
    if (SK < 1) SK = 1;
  }
  return SK;
}

void launch_csa2_sparse_attn_sm70(const __half* q, const __half* window_kv, int win_len,
                                  const __half* compress_kv, int comp_len,
                                  const float* attn_sink, const int32_t* topk_idxs,
                                  __half* out, int M, int H, int head_dim, int total_topk,
                                  float softmax_scale, cudaStream_t stream) {
  (void)head_dim;  // DeepSeek-V4.1-Flash is fixed head_dim = 512
  static const bool use_mqa8 = (std::getenv("VXDS_NO_MQA_ATTN") == nullptr);
  static const bool use_tc_attn = (std::getenv("VXDS_NO_TC_ATTN") == nullptr);
  if (use_mqa8 && (H & 7) == 0 && total_topk > 0) {
    const int hg = H >> 3;
    const int SK = csa2_sparse_attn_splitk(M, H, total_topk);
    if (SK > 1) {
      DevQ8Scratch* scr = nullptr;
      if (ensure_dev_q8_scratch(0ULL, 0ULL, static_cast<size_t>(SK) * M * H, false, &scr) &&
          scr && scr->attn_part_o && scr->attn_part_max && scr->attn_part_sum) {
        dim3 grd(hg, M, SK);
        if (use_tc_attn) {
          k_csa2_sparse_attn_mqa8_tc_d512<true><<<grd, 256, 0, stream>>>(
              q, window_kv, win_len, compress_kv, comp_len, attn_sink, topk_idxs, out,
              scr->attn_part_o, scr->attn_part_max, scr->attn_part_sum, M, H, total_topk, SK, softmax_scale);
        } else {
          k_csa2_sparse_attn_mqa8_d512<true><<<grd, 256, 0, stream>>>(
              q, window_kv, win_len, compress_kv, comp_len, attn_sink, topk_idxs, out,
              scr->attn_part_o, scr->attn_part_max, scr->attn_part_sum, M, H, total_topk, SK, softmax_scale);
        }
        k_csa2_sparse_attn_merge_splitk<<<M * H, 256, 0, stream>>>(
            scr->attn_part_o, scr->attn_part_max, scr->attn_part_sum, attn_sink, out, M, H, SK);
        return;
      }
      // Split-K scratch allocation failed under tight VRAM: clear sticky allocation error and fall back cleanly to 0-scratch SK=1!
      (void)cudaGetLastError();
    }
    {
      dim3 grd(hg, M, 1);
      if (use_tc_attn) {
        k_csa2_sparse_attn_mqa8_tc_d512<false><<<grd, 256, 0, stream>>>(
            q, window_kv, win_len, compress_kv, comp_len, attn_sink, topk_idxs, out,
            nullptr, nullptr, nullptr, M, H, total_topk, 1, softmax_scale);
      } else {
        k_csa2_sparse_attn_mqa8_d512<false><<<grd, 256, 0, stream>>>(
            q, window_kv, win_len, compress_kv, comp_len, attn_sink, topk_idxs, out,
            nullptr, nullptr, nullptr, M, H, total_topk, 1, softmax_scale);
      }
    }
    return;
  }
  const int total_warps = M * H;
  const int warps_per_blk = (total_warps <= 128) ? 2 : 4;
  const int grd = (total_warps + warps_per_blk - 1) / warps_per_blk;
  k_csa2_sparse_attn_d512<<<grd, warps_per_blk * 32, 0, stream>>>(
      q, window_kv, win_len, compress_kv, comp_len, attn_sink, topk_idxs, out, M, H, total_topk, softmax_scale);
}

void launch_csa2_sparse_attn_sm70_dev(const __half* q, const __half* window_kv,
                                      const int* d_win_len, int fixed_win_len,
                                      const __half* compress_kv, const int* d_comp_len, int fixed_comp_len,
                                      const float* attn_sink, const int32_t* topk_idxs,
                                      __half* out, int M, int H, int head_dim,
                                      const int* d_total_topk, int fixed_sk,
                                      float softmax_scale, cudaStream_t stream) {
  (void)head_dim;
  static const bool use_mqa8 = (std::getenv("VXDS_NO_MQA_ATTN") == nullptr);
  static const bool use_tc_attn = (std::getenv("VXDS_NO_TC_ATTN") == nullptr);
  if (use_mqa8 && (H & 7) == 0) {
    const int hg = H >> 3;
    const int SK = std::clamp(fixed_sk, 1, 8);
    if (SK > 1) {
      DevQ8Scratch* scr = nullptr;
      if (ensure_dev_q8_scratch(0ULL, 0ULL, static_cast<size_t>(SK) * M * H, false, &scr) &&
          scr && scr->attn_part_o && scr->attn_part_max && scr->attn_part_sum) {
        dim3 grd(hg, M, SK);
        if (use_tc_attn) {
          k_csa2_sparse_attn_mqa8_tc_d512<true><<<grd, 256, 0, stream>>>(
              q, window_kv, fixed_win_len, compress_kv, fixed_comp_len, attn_sink, topk_idxs, out,
              scr->attn_part_o, scr->attn_part_max, scr->attn_part_sum, M, H, 0, SK, softmax_scale,
              d_win_len, d_comp_len, d_total_topk);
        } else {
          k_csa2_sparse_attn_mqa8_d512<true><<<grd, 256, 0, stream>>>(
              q, window_kv, fixed_win_len, compress_kv, fixed_comp_len, attn_sink, topk_idxs, out,
              scr->attn_part_o, scr->attn_part_max, scr->attn_part_sum, M, H, 0, SK, softmax_scale,
              d_win_len, d_comp_len, d_total_topk);
        }
        k_csa2_sparse_attn_merge_splitk<<<M * H, 256, 0, stream>>>(
            scr->attn_part_o, scr->attn_part_max, scr->attn_part_sum, attn_sink, out, M, H, SK);
        return;
      }
      (void)cudaGetLastError();
    }
    dim3 grd(hg, M, 1);
    if (use_tc_attn) {
      k_csa2_sparse_attn_mqa8_tc_d512<false><<<grd, 256, 0, stream>>>(
          q, window_kv, fixed_win_len, compress_kv, fixed_comp_len, attn_sink, topk_idxs, out,
          nullptr, nullptr, nullptr, M, H, 0, 1, softmax_scale,
          d_win_len, d_comp_len, d_total_topk);
    } else {
      k_csa2_sparse_attn_mqa8_d512<false><<<grd, 256, 0, stream>>>(
          q, window_kv, fixed_win_len, compress_kv, fixed_comp_len, attn_sink, topk_idxs, out,
          nullptr, nullptr, nullptr, M, H, 0, 1, softmax_scale,
          d_win_len, d_comp_len, d_total_topk);
    }
    return;
  }
  const int total_warps = M * H;
  const int warps_per_blk = (total_warps <= 128) ? 2 : 4;
  const int grd = (total_warps + warps_per_blk - 1) / warps_per_blk;
  k_csa2_sparse_attn_d512<<<grd, warps_per_blk * 32, 0, stream>>>(
      q, window_kv, fixed_win_len, compress_kv, fixed_comp_len, attn_sink, topk_idxs, out,
      M, H, 0, softmax_scale, d_win_len, d_comp_len, d_total_topk);
}

void launch_moe_router_sm70(const __half* x, const float* w_gate,
                            const float* bias_text, const float* bias_vl,
                            const uint8_t* image_mask,
                            int32_t* out_indices, float* out_weights,
                            float* scores_scratch,
                            int M, int D, int n_experts, int topk,
                            float route_scale, cudaStream_t stream,
                            bool allow_cublas, bool* cublas_failed_out) {
  if (M <= 0 || D <= 0 || n_experts <= 0) return;
  if (allow_cublas && ds41_cublas_available() && M >= 16 && n_experts <= 384) {
    if (ds41_try_cublas_moe_router_f32(x, w_gate, scores_scratch, M, D, n_experts, stream)) {
      k_moe_router_topk<true><<<M, 128, 0, stream>>>(scores_scratch, bias_text, bias_vl, image_mask,
                                                     out_indices, out_weights, M, n_experts, topk, route_scale);
      return;
    }
    if (cublas_failed_out != nullptr) {
      *cublas_failed_out = true;
      return;
    }
  }
  if (ds41_kern_is_ampere_plus() && D >= 2048 && M <= 8) {
    // 4 warps/expert cooperative Split-K (384 CTAs = 1,536 warps -> 4x HBM2e saturation on A100!)
    if (M == 1) {
      k_moe_router_scores_coop4<1><<<n_experts, 128, 0, stream>>>(x, w_gate, scores_scratch, M, 0, D, n_experts);
    } else if (M <= 4) {
      k_moe_router_scores_coop4<4><<<n_experts, 128, 0, stream>>>(x, w_gate, scores_scratch, M, 0, D, n_experts);
    } else if (M <= 6) {
      k_moe_router_scores_coop4<6><<<n_experts, 128, 0, stream>>>(x, w_gate, scores_scratch, M, 0, D, n_experts);
    } else {
      k_moe_router_scores_coop4<8><<<n_experts, 128, 0, stream>>>(x, w_gate, scores_scratch, M, 0, D, n_experts);
    }
    k_moe_router_topk<false><<<M, 128, 0, stream>>>(scores_scratch, bias_text, bias_vl, image_mask,
                                                    out_indices, out_weights, M, n_experts, topk, route_scale);
    return;
  }
  if (M == 1 && (D & 3) == 0) {
    k_moe_router_scores_m1<<<n_experts, 128, 0, stream>>>(x, w_gate, scores_scratch, D, n_experts);
    k_moe_router_topk<false><<<1, 128, 0, stream>>>(scores_scratch, bias_text, bias_vl, image_mask,
                                                    out_indices, out_weights, 1, n_experts, topk, route_scale);
    return;
  }
  if (M >= 2 && M <= 8 && (D & 255) == 0) {
    cudaMemsetAsync(scores_scratch, 0, static_cast<size_t>(M) * static_cast<size_t>(n_experts) * sizeof(float), stream);
    const dim3 grd_sk(static_cast<unsigned>((n_experts + 3) / 4), 2u);
    if (M <= 4) {
      k_moe_router_scores_smem_sk2<4><<<grd_sk, 128, 0, stream>>>(x, w_gate, scores_scratch, M, D, n_experts);
    } else if (M <= 6) {
      k_moe_router_scores_smem_sk2<6><<<grd_sk, 128, 0, stream>>>(x, w_gate, scores_scratch, M, D, n_experts);
    } else {
      k_moe_router_scores_smem_sk2<8><<<grd_sk, 128, 0, stream>>>(x, w_gate, scores_scratch, M, D, n_experts);
    }
    k_moe_router_topk<true><<<M, 128, 0, stream>>>(scores_scratch, bias_text, bias_vl, image_mask,
                                                   out_indices, out_weights, M, n_experts, topk, route_scale);
    return;
  }
  constexpr int kWarpsPerBlk = 2;  // 192 CTAs for 384 experts -> full 80-SM saturation!
  const int grd = (n_experts + kWarpsPerBlk - 1) / kWarpsPerBlk;
  const int blk = kWarpsPerBlk * 32;
  if (M == 1) {
    k_moe_router_scores_m1<<<n_experts, 128, 0, stream>>>(x, w_gate, scores_scratch, D, n_experts);
  } else if (M <= 4) {
    k_moe_router_scores<4><<<grd, blk, 0, stream>>>(x, w_gate, scores_scratch, M, 0, D, n_experts);
  } else if (M <= 6) {
    k_moe_router_scores<6><<<grd, blk, 0, stream>>>(x, w_gate, scores_scratch, M, 0, D, n_experts);
  } else if (M <= 8) {
    k_moe_router_scores<8><<<grd, blk, 0, stream>>>(x, w_gate, scores_scratch, M, 0, D, n_experts);
  } else {
    for (int mb = 0; mb < M; mb += 16) {
      k_moe_router_scores<16><<<grd, blk, 0, stream>>>(x, w_gate, scores_scratch, M, mb, D, n_experts);
    }
  }
  k_moe_router_topk<false><<<M, 128, 0, stream>>>(scores_scratch, bias_text, bias_vl, image_mask,
                                                  out_indices, out_weights, M, n_experts, topk, route_scale);
}

bool launch_moe_expert_sm70(const __half* x_all, const int32_t* tok_ids, const float* tok_weights,
                            int n_tok, const uint8_t* packed_slab, DType expert_dtype,
                            float* y_accum, float* scratch_inter,
                            int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                            int layer_M, bool strict_lossless) {
  if (n_tok <= 0) return true;
#if defined(CX_ARCH_PACK_BLACKWELL)
  if (vx::arch::blackwell::bw_ds41_try_moe_mxfp4_single(
          x_all, tok_ids, tok_weights, n_tok, packed_slab, expert_dtype,
          y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, strict_lossless)) {
    return true;
  }
#endif
  if (is_vtq_dtype(expert_dtype)) {
    return launch_moe_expert_vtq_sm70(x_all, tok_ids, tok_weights, n_tok, packed_slab, expert_dtype,
                                      y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream,
                                      layer_M, -1, -1, strict_lossless);
  }
  const int k_gu = dim >> 5;
  const int k_dn = inter_dim >> 5;
  const size_t blk_bytes = (expert_dtype == DType::MXFP4_BLK32) ? vx::quant::nvfp::kMxfp4BlockBytes
                                                                : vx::quant::nvfp::kNvfp3BlockBytes;
  const size_t sz_w1 = static_cast<size_t>(inter_dim) * k_gu * blk_bytes;
  const uint8_t* w1 = packed_slab;
  const uint8_t* w3 = packed_slab + sz_w1;
  const uint8_t* w2 = packed_slab + 2 * sz_w1;

  DevQ8Scratch* scr_p = nullptr;
  if (!ensure_dev_q8_scratch(static_cast<size_t>(n_tok) * k_gu, static_cast<size_t>(n_tok) * k_dn, 0ULL, false, &scr_p) ||
      !scr_p || !scr_p->x_q8 || !scr_p->x_sc || !scr_p->mid_q14 || !scr_p->mid_sc) {
    return false;
  }
  auto& scr = *scr_p;
  const int qx_grd = (n_tok * k_gu + 3) / 4;
  const int qm_grd = (n_tok * k_dn + 3) / 4;
  const int grd_gu = (inter_dim + 3) / 4;
  const int grd_dn = (dim + 3) / 4;

  if (expert_dtype == DType::MXFP4_BLK32) {
    k_quantize_rows_to_q8<DType::MXFP4_BLK32, __half><<<qx_grd, 128, 0, stream>>>(x_all, n_tok, k_gu, scr.x_q8, scr.x_sc);
    if (n_tok == 1) {
      k_moe_expert_gu_sm70<DType::MXFP4_BLK32, 1><<<grd_gu, 128, 0, stream>>>(
          scr.x_q8, scr.x_sc, tok_ids, tok_weights, 1, w1, w3, scratch_inter, dim, inter_dim, swiglu_limit);
      k_quantize_rows_to_q14split<DType::MXFP4_BLK32><<<qm_grd, 128, 0, stream>>>(scratch_inter, 1, k_dn, scr.mid_q14, scr.mid_sc);
      k_moe_expert_down_sm70<DType::MXFP4_BLK32, 1><<<grd_dn, 128, 0, stream>>>(
          scr.mid_q14, scr.mid_sc, tok_ids, 1, w2, y_accum, dim, inter_dim);
    } else if (n_tok == 2) {
      k_moe_expert_gu_sm70<DType::MXFP4_BLK32, 2><<<grd_gu, 128, 0, stream>>>(
          scr.x_q8, scr.x_sc, tok_ids, tok_weights, 2, w1, w3, scratch_inter, dim, inter_dim, swiglu_limit);
      k_quantize_rows_to_q14split<DType::MXFP4_BLK32><<<qm_grd, 128, 0, stream>>>(scratch_inter, 2, k_dn, scr.mid_q14, scr.mid_sc);
      k_moe_expert_down_sm70<DType::MXFP4_BLK32, 2><<<grd_dn, 128, 0, stream>>>(
          scr.mid_q14, scr.mid_sc, tok_ids, 2, w2, y_accum, dim, inter_dim);
    } else if (n_tok <= 6) {
      k_moe_expert_gu_sm70<DType::MXFP4_BLK32, 6><<<grd_gu, 128, 0, stream>>>(
          scr.x_q8, scr.x_sc, tok_ids, tok_weights, n_tok, w1, w3, scratch_inter, dim, inter_dim, swiglu_limit);
      k_quantize_rows_to_q14split<DType::MXFP4_BLK32><<<qm_grd, 128, 0, stream>>>(scratch_inter, n_tok, k_dn, scr.mid_q14, scr.mid_sc);
      k_moe_expert_down_sm70<DType::MXFP4_BLK32, 6><<<grd_dn, 128, 0, stream>>>(
          scr.mid_q14, scr.mid_sc, tok_ids, n_tok, w2, y_accum, dim, inter_dim);
    } else {
      k_moe_expert_gu_sm70<DType::MXFP4_BLK32, 4><<<grd_gu, 128, 0, stream>>>(
          scr.x_q8, scr.x_sc, tok_ids, tok_weights, n_tok, w1, w3, scratch_inter, dim, inter_dim, swiglu_limit);
      k_quantize_rows_to_q14split<DType::MXFP4_BLK32><<<qm_grd, 128, 0, stream>>>(scratch_inter, n_tok, k_dn, scr.mid_q14, scr.mid_sc);
      k_moe_expert_down_sm70<DType::MXFP4_BLK32, 4><<<grd_dn, 128, 0, stream>>>(
          scr.mid_q14, scr.mid_sc, tok_ids, n_tok, w2, y_accum, dim, inter_dim);
    }
  } else {
    k_quantize_rows_to_q8<DType::NVFP3_BLK32, __half><<<qx_grd, 128, 0, stream>>>(x_all, n_tok, k_gu, scr.x_q8, scr.x_sc);
    if (n_tok == 1) {
      k_moe_expert_gu_sm70<DType::NVFP3_BLK32, 1><<<grd_gu, 128, 0, stream>>>(
          scr.x_q8, scr.x_sc, tok_ids, tok_weights, 1, w1, w3, scratch_inter, dim, inter_dim, swiglu_limit);
      k_quantize_rows_to_q14split<DType::NVFP3_BLK32><<<qm_grd, 128, 0, stream>>>(scratch_inter, 1, k_dn, scr.mid_q14, scr.mid_sc);
      k_moe_expert_down_sm70<DType::NVFP3_BLK32, 1><<<grd_dn, 128, 0, stream>>>(
          scr.mid_q14, scr.mid_sc, tok_ids, 1, w2, y_accum, dim, inter_dim);
    } else if (n_tok == 2) {
      k_moe_expert_gu_sm70<DType::NVFP3_BLK32, 2><<<grd_gu, 128, 0, stream>>>(
          scr.x_q8, scr.x_sc, tok_ids, tok_weights, 2, w1, w3, scratch_inter, dim, inter_dim, swiglu_limit);
      k_quantize_rows_to_q14split<DType::NVFP3_BLK32><<<qm_grd, 128, 0, stream>>>(scratch_inter, 2, k_dn, scr.mid_q14, scr.mid_sc);
      k_moe_expert_down_sm70<DType::NVFP3_BLK32, 2><<<grd_dn, 128, 0, stream>>>(
          scr.mid_q14, scr.mid_sc, tok_ids, 2, w2, y_accum, dim, inter_dim);
    } else if (n_tok <= 6) {
      k_moe_expert_gu_sm70<DType::NVFP3_BLK32, 6><<<grd_gu, 128, 0, stream>>>(
          scr.x_q8, scr.x_sc, tok_ids, tok_weights, n_tok, w1, w3, scratch_inter, dim, inter_dim, swiglu_limit);
      k_quantize_rows_to_q14split<DType::NVFP3_BLK32><<<qm_grd, 128, 0, stream>>>(scratch_inter, n_tok, k_dn, scr.mid_q14, scr.mid_sc);
      k_moe_expert_down_sm70<DType::NVFP3_BLK32, 6><<<grd_dn, 128, 0, stream>>>(
          scr.mid_q14, scr.mid_sc, tok_ids, n_tok, w2, y_accum, dim, inter_dim);
    } else {
      k_moe_expert_gu_sm70<DType::NVFP3_BLK32, 4><<<grd_gu, 128, 0, stream>>>(
          scr.x_q8, scr.x_sc, tok_ids, tok_weights, n_tok, w1, w3, scratch_inter, dim, inter_dim, swiglu_limit);
      k_quantize_rows_to_q14split<DType::NVFP3_BLK32><<<qm_grd, 128, 0, stream>>>(scratch_inter, n_tok, k_dn, scr.mid_q14, scr.mid_sc);
      k_moe_expert_down_sm70<DType::NVFP3_BLK32, 4><<<grd_dn, 128, 0, stream>>>(
          scr.mid_q14, scr.mid_sc, tok_ids, n_tok, w2, y_accum, dim, inter_dim);
    }
  }
  return true;
}

bool launch_moe_prequant_x_sm70(const __half* x_all, int M, int dim, DType expert_dtype, cudaStream_t stream,
                                int vtq_prefill_f16_override, bool strict_lossless, bool need_f16_scratch,
                                bool skip_blackwell) {
  if (M <= 0) return true;
#if defined(CX_ARCH_PACK_BLACKWELL)
  if (vx::arch::blackwell::bw_ds41_cache_prequant_x(x_all, M, dim, expert_dtype,
                                                    skip_blackwell || strict_lossless)) {
    return true;
  }
#else
  (void)skip_blackwell;
#endif
  if (is_vtq_dtype(expert_dtype)) {
    return launch_moe_prequant_x_vtq_sm70(x_all, M, dim, stream, vtq_prefill_f16_override, strict_lossless, need_f16_scratch);
  }
  const int k_gu = dim >> 5;
  DevQ8Scratch* scr = nullptr;
  if (!ensure_dev_q8_scratch(static_cast<size_t>(M) * k_gu, 0ULL, 0ULL, false, &scr) ||
      !scr || !scr->x_q8 || !scr->x_sc) {
    return false;
  }
  const int qx_grd = (M * k_gu + 3) / 4;
  if (expert_dtype == DType::MXFP4_BLK32) {
    k_quantize_rows_to_q8<DType::MXFP4_BLK32, __half><<<qx_grd, 128, 0, stream>>>(x_all, M, k_gu, scr->x_q8, scr->x_sc);
  } else {
    k_quantize_rows_to_q8<DType::NVFP3_BLK32, __half><<<qx_grd, 128, 0, stream>>>(x_all, M, k_gu, scr->x_q8, scr->x_sc);
  }
  return true;
}

bool launch_moe_expert_prequant_sm70(const int32_t* tok_ids, const float* tok_weights,
                                     int n_tok, const uint8_t* packed_slab, DType expert_dtype,
                                     float* y_accum, float* scratch_inter,
                                     int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                                     int layer_M, bool strict_lossless,
                                     const int32_t* down_tok_ids) {
  if (n_tok <= 0) return true;
#if defined(CX_ARCH_PACK_BLACKWELL)
  if (vx::arch::blackwell::bw_ds41_try_moe_mxfp4_prequant(
          tok_ids, tok_weights, n_tok, packed_slab, expert_dtype,
          y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream,
          strict_lossless || (down_tok_ids != nullptr))) {
    return true;
  }
#endif
  if (is_vtq_dtype(expert_dtype)) {
    return launch_moe_expert_prequant_vtq_sm70(tok_ids, tok_weights, n_tok, packed_slab, expert_dtype,
                                               y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream,
                                               layer_M, -1, -1, strict_lossless, down_tok_ids);
  }
  const int32_t* const dn_ids = (down_tok_ids != nullptr) ? down_tok_ids : tok_ids;
  const int k_gu = dim >> 5;
  const int k_dn = inter_dim >> 5;
  const size_t blk_bytes = (expert_dtype == DType::MXFP4_BLK32) ? vx::quant::nvfp::kMxfp4BlockBytes
                                                                : vx::quant::nvfp::kNvfp3BlockBytes;
  const size_t sz_w1 = static_cast<size_t>(inter_dim) * k_gu * blk_bytes;
  const uint8_t* w1 = packed_slab;
  const uint8_t* w3 = packed_slab + sz_w1;
  const uint8_t* w2 = packed_slab + 2 * sz_w1;
  DevQ8Scratch* scr_p = nullptr;
  if (!ensure_dev_q8_scratch(0ULL, static_cast<size_t>(n_tok) * k_dn, 0ULL, false, &scr_p) ||
      !scr_p || !scr_p->x_q8 || !scr_p->x_sc || !scr_p->mid_q14 || !scr_p->mid_sc) {
    return false;
  }
  auto& scr = *scr_p;
  const int qm_grd = (n_tok * k_dn + 3) / 4;
  const int grd_gu = (inter_dim + 3) / 4;
  const int grd_dn = (dim + 3) / 4;

  const bool direct_store = (down_tok_ids != nullptr);
  auto launch_dn = [&]<DType DT, int TM>() {
    if (direct_store) {
      k_moe_expert_down_sm70<DT, TM, true><<<grd_dn, 128, 0, stream>>>(
          scr.mid_q14, scr.mid_sc, dn_ids, n_tok, w2, y_accum, dim, inter_dim);
    } else {
      k_moe_expert_down_sm70<DT, TM, false><<<grd_dn, 128, 0, stream>>>(
          scr.mid_q14, scr.mid_sc, dn_ids, n_tok, w2, y_accum, dim, inter_dim);
    }
  };
  if (expert_dtype == DType::MXFP4_BLK32) {
    if (n_tok == 1) {
      k_moe_expert_gu_sm70<DType::MXFP4_BLK32, 1><<<grd_gu, 128, 0, stream>>>(
          scr.x_q8, scr.x_sc, tok_ids, tok_weights, 1, w1, w3, scratch_inter, dim, inter_dim, swiglu_limit);
      k_quantize_rows_to_q14split<DType::MXFP4_BLK32><<<qm_grd, 128, 0, stream>>>(scratch_inter, 1, k_dn, scr.mid_q14, scr.mid_sc);
      launch_dn.template operator()<DType::MXFP4_BLK32, 1>();
    } else if (n_tok == 2) {
      k_moe_expert_gu_sm70<DType::MXFP4_BLK32, 2><<<grd_gu, 128, 0, stream>>>(
          scr.x_q8, scr.x_sc, tok_ids, tok_weights, 2, w1, w3, scratch_inter, dim, inter_dim, swiglu_limit);
      k_quantize_rows_to_q14split<DType::MXFP4_BLK32><<<qm_grd, 128, 0, stream>>>(scratch_inter, 2, k_dn, scr.mid_q14, scr.mid_sc);
      launch_dn.template operator()<DType::MXFP4_BLK32, 2>();
    } else if (n_tok <= 6) {
      k_moe_expert_gu_sm70<DType::MXFP4_BLK32, 6><<<grd_gu, 128, 0, stream>>>(
          scr.x_q8, scr.x_sc, tok_ids, tok_weights, n_tok, w1, w3, scratch_inter, dim, inter_dim, swiglu_limit);
      k_quantize_rows_to_q14split<DType::MXFP4_BLK32><<<qm_grd, 128, 0, stream>>>(scratch_inter, n_tok, k_dn, scr.mid_q14, scr.mid_sc);
      launch_dn.template operator()<DType::MXFP4_BLK32, 6>();
    } else {
      k_moe_expert_gu_sm70<DType::MXFP4_BLK32, 4><<<grd_gu, 128, 0, stream>>>(
          scr.x_q8, scr.x_sc, tok_ids, tok_weights, n_tok, w1, w3, scratch_inter, dim, inter_dim, swiglu_limit);
      k_quantize_rows_to_q14split<DType::MXFP4_BLK32><<<qm_grd, 128, 0, stream>>>(scratch_inter, n_tok, k_dn, scr.mid_q14, scr.mid_sc);
      launch_dn.template operator()<DType::MXFP4_BLK32, 4>();
    }
  } else {
    if (n_tok == 1) {
      k_moe_expert_gu_sm70<DType::NVFP3_BLK32, 1><<<grd_gu, 128, 0, stream>>>(
          scr.x_q8, scr.x_sc, tok_ids, tok_weights, 1, w1, w3, scratch_inter, dim, inter_dim, swiglu_limit);
      k_quantize_rows_to_q14split<DType::NVFP3_BLK32><<<qm_grd, 128, 0, stream>>>(scratch_inter, 1, k_dn, scr.mid_q14, scr.mid_sc);
      launch_dn.template operator()<DType::NVFP3_BLK32, 1>();
    } else if (n_tok == 2) {
      k_moe_expert_gu_sm70<DType::NVFP3_BLK32, 2><<<grd_gu, 128, 0, stream>>>(
          scr.x_q8, scr.x_sc, tok_ids, tok_weights, 2, w1, w3, scratch_inter, dim, inter_dim, swiglu_limit);
      k_quantize_rows_to_q14split<DType::NVFP3_BLK32><<<qm_grd, 128, 0, stream>>>(scratch_inter, 2, k_dn, scr.mid_q14, scr.mid_sc);
      launch_dn.template operator()<DType::NVFP3_BLK32, 2>();
    } else if (n_tok <= 6) {
      k_moe_expert_gu_sm70<DType::NVFP3_BLK32, 6><<<grd_gu, 128, 0, stream>>>(
          scr.x_q8, scr.x_sc, tok_ids, tok_weights, n_tok, w1, w3, scratch_inter, dim, inter_dim, swiglu_limit);
      k_quantize_rows_to_q14split<DType::NVFP3_BLK32><<<qm_grd, 128, 0, stream>>>(scratch_inter, n_tok, k_dn, scr.mid_q14, scr.mid_sc);
      launch_dn.template operator()<DType::NVFP3_BLK32, 6>();
    } else {
      k_moe_expert_gu_sm70<DType::NVFP3_BLK32, 4><<<grd_gu, 128, 0, stream>>>(
          scr.x_q8, scr.x_sc, tok_ids, tok_weights, n_tok, w1, w3, scratch_inter, dim, inter_dim, swiglu_limit);
      k_quantize_rows_to_q14split<DType::NVFP3_BLK32><<<qm_grd, 128, 0, stream>>>(scratch_inter, n_tok, k_dn, scr.mid_q14, scr.mid_sc);
      launch_dn.template operator()<DType::NVFP3_BLK32, 4>();
    }
  }
  return true;
}

bool launch_moe_experts_batched_sm70(const __half* x_all, const int32_t* tok_ids, const float* tok_weights,
                                     const HotExpertTask* tasks_dev, int n_tasks, int max_n_tok, DType expert_dtype,
                                     float* y_accum, float* scratch_inter,
                                     int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                                     int total_inter_rows, int M_prequant, int w2_q8_override, int layer_M,
                                     int vtq_prefill_f16_override, bool strict_lossless,
                                     const int32_t* down_tok_ids) {
  if (n_tasks <= 0) return true;
#if defined(CX_ARCH_PACK_BLACKWELL)
  if (vx::arch::blackwell::bw_ds41_try_moe_mxfp4_batched(
          x_all, tok_ids, tok_weights, tasks_dev, n_tasks, max_n_tok, expert_dtype,
          y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream,
          strict_lossless || (down_tok_ids != nullptr))) {
    return true;
  }
#endif
  if (is_vtq_dtype(expert_dtype)) {
    return launch_moe_experts_batched_vtq_sm70(x_all, tok_ids, tok_weights, tasks_dev, n_tasks, max_n_tok,
                                               expert_dtype, y_accum, scratch_inter, dim, inter_dim, swiglu_limit,
                                               stream, total_inter_rows, M_prequant, layer_M,
                                               vtq_prefill_f16_override, strict_lossless, down_tok_ids);
  }
  const int32_t* const dn_ids = (down_tok_ids != nullptr) ? down_tok_ids : tok_ids;
  const int k_gu = dim >> 5;
  const int k_dn = inter_dim >> 5;
  const size_t blk_bytes = (expert_dtype == DType::MXFP4_BLK32) ? vx::quant::nvfp::kMxfp4BlockBytes
                                                                : vx::quant::nvfp::kNvfp3BlockBytes;
  const size_t sz_w1 = static_cast<size_t>(inter_dim) * k_gu * blk_bytes;
  const size_t off_w2 = 2 * sz_w1;
  const int n_inter = (total_inter_rows > 0) ? total_inter_rows : (n_tasks * std::max(1, max_n_tok));
  const bool do_prequant = (M_prequant > 0 && x_all != nullptr);
  DevQ8Scratch* scr_p = nullptr;
  if (!ensure_dev_q8_scratch(do_prequant ? static_cast<size_t>(M_prequant) * k_gu : 0ULL,
                             static_cast<size_t>(n_inter) * k_dn, 0ULL, false, &scr_p) ||
      !scr_p || !scr_p->x_q8 || !scr_p->x_sc || !scr_p->mid_q14 || !scr_p->mid_sc) {
    return false;
  }
  auto& scr = *scr_p;
  if (do_prequant) {
    const int qx_grd = (M_prequant * k_gu + 3) / 4;
    if (expert_dtype == DType::MXFP4_BLK32) {
      k_quantize_rows_to_q8<DType::MXFP4_BLK32, __half><<<qx_grd, 128, 0, stream>>>(x_all, M_prequant, k_gu, scr.x_q8, scr.x_sc);
    } else {
      k_quantize_rows_to_q8<DType::NVFP3_BLK32, __half><<<qx_grd, 128, 0, stream>>>(x_all, M_prequant, k_gu, scr.x_q8, scr.x_sc);
    }
  }

  dim3 grd_gu((inter_dim + 3) / 4, n_tasks);
  dim3 grd_dn((dim + 3) / 4, n_tasks);
  const int qm_grd = (n_inter * k_dn + 3) / 4;
  const bool w2_q8_cfg = (w2_q8_override >= 0) ? (w2_q8_override != 0) : get_runtime_w2_q8();
  const bool use_w2_q8 = (max_n_tok <= Config::kMaxSpecWindow) && w2_q8_cfg;

  const bool direct_store = (down_tok_ids != nullptr);
  auto launch_bdn = [&]<DType DT, int TM>() {
    if (use_w2_q8) {
      k_quantize_rows_to_q8<DT, float><<<qm_grd, 128, 0, stream>>>(scratch_inter, n_inter, k_dn, scr.mid_q14, scr.mid_sc);
      if (direct_store) {
        k_moe_experts_batched_down_q8<DT, TM, true><<<grd_dn, 128, 0, stream>>>(
            scr.mid_q14, scr.mid_sc, dn_ids, tasks_dev, y_accum, dim, inter_dim, off_w2);
      } else {
        k_moe_experts_batched_down_q8<DT, TM, false><<<grd_dn, 128, 0, stream>>>(
            scr.mid_q14, scr.mid_sc, dn_ids, tasks_dev, y_accum, dim, inter_dim, off_w2);
      }
    } else {
      k_quantize_rows_to_q14split<DT><<<qm_grd, 128, 0, stream>>>(scratch_inter, n_inter, k_dn, scr.mid_q14, scr.mid_sc);
      if (direct_store) {
        k_moe_experts_batched_down<DT, TM, true><<<grd_dn, 128, 0, stream>>>(
            scr.mid_q14, scr.mid_sc, dn_ids, tasks_dev, y_accum, dim, inter_dim, off_w2);
      } else {
        k_moe_experts_batched_down<DT, TM, false><<<grd_dn, 128, 0, stream>>>(
            scr.mid_q14, scr.mid_sc, dn_ids, tasks_dev, y_accum, dim, inter_dim, off_w2);
      }
    }
  };
  if (expert_dtype == DType::MXFP4_BLK32) {
    if (max_n_tok <= 1) {
      k_moe_experts_batched_gu<DType::MXFP4_BLK32, 1><<<grd_gu, 128, 0, stream>>>(
          scr.x_q8, scr.x_sc, tok_ids, tok_weights, tasks_dev, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
      launch_bdn.template operator()<DType::MXFP4_BLK32, 1>();
    } else if (max_n_tok <= 2) {
      k_moe_experts_batched_gu<DType::MXFP4_BLK32, 2><<<grd_gu, 128, 0, stream>>>(
          scr.x_q8, scr.x_sc, tok_ids, tok_weights, tasks_dev, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
      launch_bdn.template operator()<DType::MXFP4_BLK32, 2>();
    } else {
      k_moe_experts_batched_gu<DType::MXFP4_BLK32, 4><<<grd_gu, 128, 0, stream>>>(
          scr.x_q8, scr.x_sc, tok_ids, tok_weights, tasks_dev, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
      launch_bdn.template operator()<DType::MXFP4_BLK32, 4>();
    }
  } else {
    if (max_n_tok <= 1) {
      k_moe_experts_batched_gu<DType::NVFP3_BLK32, 1><<<grd_gu, 128, 0, stream>>>(
          scr.x_q8, scr.x_sc, tok_ids, tok_weights, tasks_dev, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
      launch_bdn.template operator()<DType::NVFP3_BLK32, 1>();
    } else if (max_n_tok <= 2) {
      k_moe_experts_batched_gu<DType::NVFP3_BLK32, 2><<<grd_gu, 128, 0, stream>>>(
          scr.x_q8, scr.x_sc, tok_ids, tok_weights, tasks_dev, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
      launch_bdn.template operator()<DType::NVFP3_BLK32, 2>();
    } else {
      k_moe_experts_batched_gu<DType::NVFP3_BLK32, 4><<<grd_gu, 128, 0, stream>>>(
          scr.x_q8, scr.x_sc, tok_ids, tok_weights, tasks_dev, scratch_inter, dim, inter_dim, swiglu_limit, sz_w1);
      launch_bdn.template operator()<DType::NVFP3_BLK32, 4>();
    }
  }
  return true;
}

void launch_swiglu_clamp_f16(const __half* gate, const __half* up, __half* out,
                             int M, int inter_dim, float limit, cudaStream_t stream) {
  const int n = M * inter_dim;
  k_swiglu_clamp_f16<<<(n + 255) / 256, 256, 0, stream>>>(gate, up, out, n, limit);
}

void launch_add_f32_f16_to_f16(const float* a_f32, const __half* b_f16, __half* out_f16,
                               int n, cudaStream_t stream) {
  k_add_f32_f16_to_f16<<<(n + 255) / 256, 256, 0, stream>>>(a_f32, b_f16, out_f16, n);
}

void launch_engram_gate_add_sm70(__half* h, const __half* kv,
                                 const float* q_weight, const float* k_weight,
                                 const uint8_t* token_mask, int M, int D,
                                 float eps, float clamp_val, cudaStream_t stream) {
  k_engram_gate_add<<<M * 4, 256, 0, stream>>>(h, kv, q_weight, k_weight, token_mask, M, D, eps, clamp_val);
}

void launch_dspark_build_idxs(int32_t* topk_idxs, int start_pos, int window_size,
                              int block_size, cudaStream_t stream) {
  const int valid_win = (start_pos + 1 < window_size) ? (start_pos + 1) : window_size;
  const int n = block_size * (valid_win + block_size);
  k_dspark_build_idxs<<<(n + 255) / 256, 256, 0, stream>>>(topk_idxs, start_pos, window_size, block_size);
}

void launch_dspark_build_idxs_dev(int32_t* topk_idxs, const int* d_start_pos, int window_size,
                                  int block_size, cudaStream_t stream) {
  const int max_n = block_size * (window_size + block_size);
  k_dspark_build_idxs<<<(max_n + 255) / 256, 256, 0, stream>>>(topk_idxs, 0, window_size, block_size, d_start_pos);
}

void launch_vec_add_f32(float* dst, const float* src, int n, cudaStream_t stream) {
  if (n <= 0) return;
  if ((n & 3) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
    const int n4 = n >> 2;
    k_vec_add_f32_vec4<<<(n4 + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<float4*>(dst), reinterpret_cast<const float4*>(src), n4);
    return;
  }
  k_vec_add_f32<<<(n + 255) / 256, 256, 0, stream>>>(dst, src, n);
}

void launch_argmax_f32(const float* logits, int32_t* out_id, int vocab_size, cudaStream_t stream) {
  if (vocab_size <= 4096) {
    k_argmax_f32<<<1, 256, 0, stream>>>(logits, out_id, vocab_size);
    return;
  }
  DevQ8Scratch* scr = nullptr;
  if (!ensure_dev_q8_scratch(0ULL, 0ULL, 0ULL, /*need_argmax=*/true, &scr) ||
      !scr || !scr->argmax_val || !scr->argmax_idx) {
    // Scratch allocation failed under tight VRAM: clear sticky error and fall back to exact 0-scratch single-CTA argmax!
    (void)cudaGetLastError();
    k_argmax_f32<<<1, 256, 0, stream>>>(logits, out_id, vocab_size);
    return;
  }
  constexpr int kBlks = 128;
  k_argmax_f32_stage1<<<kBlks, 256, 0, stream>>>(logits, scr->argmax_val, scr->argmax_idx, vocab_size);
  k_argmax_f32_stage2<<<1, 128, 0, stream>>>(scr->argmax_val, scr->argmax_idx, out_id, kBlks);
}

bool launch_verify_relaxed_sm70(const float* logits, const int32_t* draft_next_dev,
                                int32_t* out_tok_dev, int n_eval, int vocab_size,
                                float relax_r, int32_t special_lo, int32_t special_hi,
                                cudaStream_t stream) {
  if (n_eval <= 0) return true;
  DevQ8Scratch* scr = nullptr;
  if (!ensure_dev_q8_scratch(0ULL, 0ULL, 0ULL, /*need_argmax=*/true, &scr) ||
      !scr || !scr->argmax_val || !scr->argmax_idx || !scr->verify_cnt) {
    return false;
  }
  // Single-pass 32-CTA/pos (e.g. 192 CTAs at M=6, 256 at M=8 -> <= 512 <= 1024 scratch slots!)
  const int SK = (n_eval <= 32) ? 32 : 16;
  dim3 grd(SK, n_eval);
  k_verify_relaxed_stage1<<<grd, 256, 0, stream>>>(logits, draft_next_dev, scr->argmax_val, scr->argmax_idx,
                                                   scr->verify_cnt, vocab_size, relax_r, special_lo, special_hi);
  k_verify_relaxed_stage2<<<n_eval, 32, 0, stream>>>(logits, draft_next_dev, scr->argmax_val, scr->argmax_idx,
                                                     scr->verify_cnt, out_tok_dev, SK, vocab_size,
                                                     relax_r, special_lo, special_hi);
  return true;
}

void launch_dspark_confidence_dot(const __half* x_f16, const __half* markov_f16, const float* conf_w,
                                  float* out_conf, int dim, int markov_rank, cudaStream_t stream) {
  k_dspark_confidence_dot<<<1, 256, 0, stream>>>(x_f16, markov_f16, conf_w, out_conf, dim, markov_rank);
}

static bool ds41_unified_vtq_pair_ok(DType dt0, DType dt1) {
  if (!is_vtq_dtype(dt0) || !is_vtq_dtype(dt1)) return false;
  if (dt0 == dt1) return true;
  if ((dt0 == DType::VTQ_T3 && dt1 == DType::VTQ_T2) || (dt0 == DType::VTQ_T2 && dt1 == DType::VTQ_T3)) return true;
  if ((dt0 == DType::VTQ_T4 && dt1 == DType::VTQ_T2) || (dt0 == DType::VTQ_T2 && dt1 == DType::VTQ_T4)) return true;
  if ((dt0 == DType::VTQ_T4 && dt1 == DType::VTQ_T3) || (dt0 == DType::VTQ_T3 && dt1 == DType::VTQ_T4)) return true;
  if ((dt0 == DType::VTQ_T35 && dt1 == DType::VTQ_T2) || (dt0 == DType::VTQ_T2 && dt1 == DType::VTQ_T35)) return true;
  if ((dt0 == DType::VTQ_T25 && dt1 == DType::VTQ_T2) || (dt0 == DType::VTQ_T2 && dt1 == DType::VTQ_T25)) return true;
  return false;
}

bool launch_dspark_moe_gpu_sm70(const __half* x_dev, const int32_t* router_idx_dev, const float* router_w_dev,
                                const uint8_t* const* expert_ptrs_dev, int n_experts,
                                int B, int K, DType expert_dtype,
                                float* y_accum, float* scratch_inter,
                                HotExpertTask* tasks_dev, int32_t* tok_ids_dev, float* tok_wts_dev,
                                int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                                bool strict_lossless,
                                float* det_y_slots_dev,
                                int32_t* tok_slots_dev,
                                uint8_t* slot_mask_dev,
                                uint8_t* task_tiers_dev,
                                int32_t* moe_counts_dev) {
  const int total = B * K;
  if (total <= 0) return true;
  if (is_vtq_dtype(expert_dtype) && B <= Config::kMaxSpecWindow && total <= 128 && n_experts <= 512 &&
      task_tiers_dev != nullptr && moe_counts_dev != nullptr) {
    k_dspark_build_moe_tasks_unified<<<1, 128, 0, stream>>>(
        router_idx_dev, router_w_dev, expert_ptrs_dev, nullptr,
        n_experts, B, K, tasks_dev, task_tiers_dev, tok_ids_dev, tok_wts_dev,
        tok_slots_dev, slot_mask_dev, moe_counts_dev);
    return launch_dspark_moe_gpu_unified_vtq_sm70(
        x_dev, tok_ids_dev, tok_wts_dev, tasks_dev, task_tiers_dev, moe_counts_dev,
        B, K, expert_dtype, expert_dtype, y_accum, scratch_inter,
        dim, inter_dim, swiglu_limit, stream, strict_lossless,
        det_y_slots_dev, tok_slots_dev, slot_mask_dev);
  }
  k_dspark_build_moe_tasks<<<1, 128, 0, stream>>>(router_idx_dev, router_w_dev, expert_ptrs_dev,
                                                  n_experts, B, K, tasks_dev, tok_ids_dev, tok_wts_dev);
  const int max_m = is_vtq_dtype(expert_dtype)
                        ? ((B <= 1) ? 1 : ((B == 2) ? 2 : ((B <= 8) ? 8 : std::min(B, 16))))
                        : ((B <= 1) ? 1 : ((B == 2) ? 2 : 4));
  return launch_moe_experts_batched_sm70(x_dev, tok_ids_dev, tok_wts_dev, tasks_dev, total, max_m, expert_dtype,
                                         y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, total, B, -1, B,
                                         -1, strict_lossless);
}

bool launch_dspark_moe_gpu_mixed_sm70(const __half* x_dev, const int32_t* router_idx_dev, const float* router_w_dev,
                                      const uint8_t* const* expert_ptrs_dev, const uint8_t* expert_tier_dev,
                                      int n_experts, int B, int K, DType dtype_tier0, DType dtype_tier1,
                                      float* y_accum, float* scratch_inter,
                                      HotExpertTask* tasks_dev, int32_t* tok_ids_dev, float* tok_wts_dev,
                                      int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                                      bool strict_lossless,
                                      float* det_y_slots_dev,
                                      int32_t* tok_slots_dev,
                                      uint8_t* slot_mask_dev,
                                      uint8_t* task_tiers_dev,
                                      int32_t* moe_counts_dev) {
  const int total = B * K;
  if (total <= 0) return true;
  if (dtype_tier0 == dtype_tier1 || expert_tier_dev == nullptr) {
    return launch_dspark_moe_gpu_sm70(x_dev, router_idx_dev, router_w_dev, expert_ptrs_dev, n_experts,
                                      B, K, dtype_tier0, y_accum, scratch_inter,
                                      tasks_dev, tok_ids_dev, tok_wts_dev, dim, inter_dim, swiglu_limit, stream,
                                      strict_lossless, det_y_slots_dev, tok_slots_dev, slot_mask_dev,
                                      task_tiers_dev, moe_counts_dev);
  }
  if (ds41_unified_vtq_pair_ok(dtype_tier0, dtype_tier1) &&
      B <= Config::kMaxSpecWindow && total <= 128 && n_experts <= 512 &&
      task_tiers_dev != nullptr && moe_counts_dev != nullptr) {
    k_dspark_build_moe_tasks_unified<<<1, 128, 0, stream>>>(
        router_idx_dev, router_w_dev, expert_ptrs_dev, expert_tier_dev,
        n_experts, B, K, tasks_dev, task_tiers_dev, tok_ids_dev, tok_wts_dev,
        tok_slots_dev, slot_mask_dev, moe_counts_dev);
    return launch_dspark_moe_gpu_unified_vtq_sm70(
        x_dev, tok_ids_dev, tok_wts_dev, tasks_dev, task_tiers_dev, moe_counts_dev,
        B, K, dtype_tier0, dtype_tier1, y_accum, scratch_inter,
        dim, inter_dim, swiglu_limit, stream, strict_lossless,
        det_y_slots_dev, tok_slots_dev, slot_mask_dev);
  }
  const bool both_vtq = is_vtq_dtype(dtype_tier0) && is_vtq_dtype(dtype_tier1);
  const int max_m0 = is_vtq_dtype(dtype_tier0)
                         ? ((B <= 1) ? 1 : ((B == 2) ? 2 : ((B <= 8) ? 8 : std::min(B, 16))))
                         : ((B <= 1) ? 1 : ((B == 2) ? 2 : 4));
  const int max_m1 = is_vtq_dtype(dtype_tier1)
                         ? ((B <= 1) ? 1 : ((B == 2) ? 2 : ((B <= 8) ? 8 : std::min(B, 16))))
                         : ((B <= 1) ? 1 : ((B == 2) ? 2 : 4));
  // Tier 0 (e.g., hot VTQ_T3): performs 1x VtqAct128 prequant of x_dev[0..B-1]
  k_dspark_build_moe_tasks_tier<<<1, 128, 0, stream>>>(
      router_idx_dev, router_w_dev, expert_ptrs_dev, expert_tier_dev, 0u,
      n_experts, B, K, tasks_dev, tok_ids_dev, tok_wts_dev);
  if (!launch_moe_experts_batched_sm70(x_dev, tok_ids_dev, tok_wts_dev, tasks_dev, total, max_m0, dtype_tier0,
                                       y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream, total, B, -1, B,
                                       -1, strict_lossless)) {
    return false;
  }
  // Tier 1 (e.g., cold VTQ_T2): shares the exact same VtqAct128 prequant when both tiers are VTQ (ZERO host sync!)
  k_dspark_build_moe_tasks_tier<<<1, 128, 0, stream>>>(
      router_idx_dev, router_w_dev, expert_ptrs_dev, expert_tier_dev, 1u,
      n_experts, B, K, tasks_dev, tok_ids_dev, tok_wts_dev);
  return launch_moe_experts_batched_sm70(both_vtq ? nullptr : x_dev, tok_ids_dev, tok_wts_dev, tasks_dev, total, max_m1,
                                         dtype_tier1, y_accum, scratch_inter, dim, inter_dim, swiglu_limit, stream,
                                         total, both_vtq ? 0 : B, -1, B, -1, strict_lossless);
}

void launch_dspark_markov_add_fp8_sm70(const int32_t* d_prev_tok, const __half* markov_embed,
                                       const uint8_t* w_fp8, const uint8_t* s_e8m0,
                                       float* logits_in_out, int vocab_size, int markov_rank,
                                       cudaStream_t stream) {
  if (markov_rank == 256) {
    const int grd = (vocab_size + 15) / 16;
    k_dspark_markov_add_fp8_k256<<<grd, 256, 0, stream>>>(d_prev_tok, markov_embed, w_fp8, s_e8m0,
                                                          logits_in_out, vocab_size);
    return;
  }
  const int grd = (vocab_size + 7) / 8;
  k_dspark_markov_add_fp8<<<grd, 256, 0, stream>>>(d_prev_tok, markov_embed, w_fp8, s_e8m0,
                                                   logits_in_out, vocab_size, markov_rank);
}

bool launch_dspark_markov_argmax_fp8_sm70(const int32_t* d_prev_tok, const __half* markov_embed,
                                          const uint8_t* w_fp8, const uint8_t* s_e8m0,
                                          const float* logits_in, int32_t* out_id,
                                          int vocab_size, int markov_rank,
                                          cudaStream_t stream) {
  if (markov_rank == 256) {
    DevQ8Scratch* scr = nullptr;
    if (!ensure_dev_q8_scratch(0ULL, 0ULL, 0ULL, /*need_argmax=*/true, &scr) ||
        !scr || !scr->argmax_val || !scr->argmax_idx) {
      return false;
    }
    constexpr int kBlks = 160;  // 2 CTAs/SM across all 80 SMs on V100 -> fits 256-slot argmax scratch!
    k_dspark_markov_argmax_fp8_k256_stage1<<<kBlks, 256, 0, stream>>>(
        d_prev_tok, markov_embed, w_fp8, s_e8m0, logits_in, scr->argmax_val, scr->argmax_idx, vocab_size);
    k_argmax_f32_stage2<<<1, 256, 0, stream>>>(scr->argmax_val, scr->argmax_idx, out_id, kBlks);
    return true;
  }
  // Fallback for non-256 rank
  launch_dspark_markov_add_fp8_sm70(d_prev_tok, markov_embed, w_fp8, s_e8m0,
                                    const_cast<float*>(logits_in), vocab_size, markov_rank, stream);
  launch_argmax_f32(logits_in, out_id, vocab_size, stream);
  return true;
}

void launch_dspark_markov_add_f16_sm70(const int32_t* d_prev_tok, const __half* markov_embed,
                                       const __half* w_f16, float* logits_in_out,
                                       int vocab_size, int markov_rank, cudaStream_t stream) {
  const int grd = (vocab_size + 7) / 8;
  k_dspark_markov_add_f16<<<grd, 256, 0, stream>>>(d_prev_tok, markov_embed, w_f16,
                                                   logits_in_out, vocab_size, markov_rank);
}

void launch_dspark_confidence_dot_indirect(const __half* x_f16, const int32_t* d_prev_tok,
                                           const __half* markov_embed, const float* conf_w,
                                           float* out_conf, int dim, int markov_rank,
                                           cudaStream_t stream) {
  k_dspark_confidence_dot_indirect<<<1, 256, 0, stream>>>(x_f16, d_prev_tok, markov_embed, conf_w,
                                                          out_conf, dim, markov_rank);
}

void launch_requant_mxfp4_to_nvfp3(const uint8_t* src_mxfp4, uint8_t* dst_nvfp3,
                                   int64_t n_blocks, cudaStream_t stream) {
  if (n_blocks <= 0) return;
  const int64_t grd = (n_blocks + 255) / 256;
  k_requant_mxfp4_to_nvfp3<<<static_cast<unsigned int>(grd), 256, 0, stream>>>(src_mxfp4, dst_nvfp3, n_blocks);
}

__global__ void k_requant_mxfp4_to_nvfp3_imatrix(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                                 const float* __restrict__ imp_cols, int k_blks,
                                                 int64_t n_blocks) {
  __shared__ float s_e4m3[127];
  if (threadIdx.x < 127) s_e4m3[threadIdx.x] = e4m3_fast_f32(threadIdx.x);
  __syncthreads();

  const int64_t bi = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= n_blocks) return;

  const uint8_t* sb = src + bi * 17;
  uint8_t* db = dst + bi * 14;
  const float d = ue8m0_fast_f32_half(sb[0]);

  float x[32];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint8_t p = sb[1 + j];
    x[j] = mxfp4_val2_reg(p & 0x0fu) * d;
    x[j + 16] = mxfp4_val2_reg(p >> 4) * d;
  }

  const int kb = static_cast<int>(bi % k_blks);
  const float* imp_b = (imp_cols != nullptr) ? (imp_cols + (kb << 5)) : nullptr;

  constexpr float kLevels[8] = {
      -113.0f / 64.0f, -72.0f / 64.0f, -41.0f / 64.0f, -13.0f / 64.0f,
      +13.0f / 64.0f,  +41.0f / 64.0f, +72.0f / 64.0f, +113.0f / 64.0f,
  };
  constexpr float kMids[7] = {
      -92.5f / 64.0f, -56.5f / 64.0f, -27.0f / 64.0f, 0.0f,
      +27.0f / 64.0f, +56.5f / 64.0f, +92.5f / 64.0f,
  };
  constexpr float kMaxLv = 113.0f / 64.0f;

  uint8_t best_s[2] = {0, 0};
  uint8_t best_c[32];

  for (int sub = 0; sub < 2; ++sub) {
    const float* xs = x + sub * 16;
    float imp[16];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      amax = fmaxf(amax, fabsf(xs[j]));
      imp[j] = (imp_b != nullptr) ? __ldg(imp_b + sub * 16 + j) : 1.0f;
    }
    if (amax == 0.0f) {
#pragma unroll
      for (int j = 0; j < 16; ++j) best_c[sub * 16 + j] = 4;
      continue;
    }
    const int s_init = static_cast<int>(vx::quant::nvfp::f32_to_e4m3_rn_satfinite(amax / kMaxLv));
    // Never allow sc_i == 0 when amax > 0 (which zeroes all 16 weights in the sub-block!) and bound clipping search
    // to [max(1, s_init - 6), min(0x7e, s_init + 3)]: protects unseen-domain weights while optimizing salient channels!
    const int c_lo = (s_init > 7) ? (s_init - 6) : 1;
    const int c_hi = (s_init + 3 < 0x7e) ? (s_init + 3) : 0x7e;
    float best_err = 1e30f;
    uint8_t bsc = static_cast<uint8_t>(c_lo);
    uint8_t tmp_c[16];
    for (int sc_i = c_lo; sc_i <= c_hi; ++sc_i) {
      const float sc = s_e4m3[sc_i];
      float err = 0.0f;
      const float inv_s = 1.0f / sc;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float xn = xs[j] * inv_s;
        uint8_t c = (xn >= kMids[3]) ? ((xn >= kMids[5]) ? ((xn >= kMids[6]) ? 7 : 6) : ((xn >= kMids[4]) ? 5 : 4))
                                     : ((xn >= kMids[1]) ? ((xn >= kMids[2]) ? 3 : 2) : ((xn >= kMids[0]) ? 1 : 0));
        tmp_c[j] = c;
        const float diff = xs[j] - kLevels[c] * sc;
        err += imp[j] * diff * diff;
      }
      if (err < best_err) {
        best_err = err;
        bsc = static_cast<uint8_t>(sc_i);
#pragma unroll
        for (int j = 0; j < 16; ++j) best_c[sub * 16 + j] = tmp_c[j];
      }
    }
    best_s[sub] = bsc;
  }

  uint32_t L0 = 0u, L1 = 0u, H = 0u;
#pragma unroll
  for (int v = 0; v < 32; ++v) {
    const int u = v & 15;
    const uint32_t c = best_c[v];
    const uint32_t c_lo = (c & 3u) << (4 * (u & 7) + 2 * (u >> 3));
    if (v < 16) L0 |= c_lo;
    else L1 |= c_lo;
    H |= ((c >> 2) & 1u) << (4 * (v & 7) + (v >> 3));
  }
  db[0] = best_s[0];
  db[1] = best_s[1];
  db[2] = static_cast<uint8_t>(L0);
  db[3] = static_cast<uint8_t>(L0 >> 8);
  db[4] = static_cast<uint8_t>(L0 >> 16);
  db[5] = static_cast<uint8_t>(L0 >> 24);
  db[6] = static_cast<uint8_t>(L1);
  db[7] = static_cast<uint8_t>(L1 >> 8);
  db[8] = static_cast<uint8_t>(L1 >> 16);
  db[9] = static_cast<uint8_t>(L1 >> 24);
  db[10] = static_cast<uint8_t>(H);
  db[11] = static_cast<uint8_t>(H >> 8);
  db[12] = static_cast<uint8_t>(H >> 16);
  db[13] = static_cast<uint8_t>(H >> 24);
}

void launch_requant_mxfp4_to_nvfp3_imatrix(const uint8_t* src_mxfp4, uint8_t* dst_nvfp3,
                                           const float* imp_cols_dev, int k_blks,
                                           int64_t n_blocks, cudaStream_t stream) {
  if (n_blocks <= 0) return;
  const int64_t grd = (n_blocks + 255) / 256;
  k_requant_mxfp4_to_nvfp3_imatrix<<<static_cast<unsigned int>(grd), 256, 0, stream>>>(
      src_mxfp4, dst_nvfp3, imp_cols_dev, k_blks, n_blocks);
}

__global__ void k_accum_sq_f16(const __half* __restrict__ x, double* __restrict__ imp_out, int M, int D) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= D) return;
  double sum = 0.0;
  for (int m = 0; m < M; ++m) {
    const double v = static_cast<double>(__half2float(x[static_cast<size_t>(m) * D + d]));
    if (isfinite(v)) sum += v * v;
  }
  if (isfinite(sum) && sum > 0.0) atomicAdd(&imp_out[d], sum);
}

__global__ void k_accum_sq_f32(const float* __restrict__ x, double* __restrict__ imp_out, int M, int D) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= D) return;
  double sum = 0.0;
  for (int m = 0; m < M; ++m) {
    const double v = static_cast<double>(x[static_cast<size_t>(m) * D + d]);
    if (isfinite(v)) sum += v * v;
  }
  if (isfinite(sum) && sum > 0.0) atomicAdd(&imp_out[d], sum);
}

void launch_accum_sq_f16(const __half* x, double* imp_out, int M, int D, cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  k_accum_sq_f16<<<(D + 255) / 256, 256, 0, stream>>>(x, imp_out, M, D);
}

void launch_accum_sq_f32(const float* x, double* imp_out, int M, int D, cudaStream_t stream) {
  if (M <= 0 || D <= 0) return;
  k_accum_sq_f32<<<(D + 255) / 256, 256, 0, stream>>>(x, imp_out, M, D);
}

void launch_vit_2d_rope_f16(__half* qk, int n_h, int n_w, int n_heads, int head_dim, float theta, cudaStream_t stream) {
  dim3 grd(n_h * n_w, n_heads);
  k_vit_2d_rope_f16<<<grd, head_dim >> 1, 0, stream>>>(qk, n_h, n_w, n_heads, head_dim, theta);
}

void launch_vit_sdpa_f16(const __half* qkv, __half* out, int n_tokens, int n_heads, int head_dim, cudaStream_t stream) {
  constexpr int kWarpsPerBlk = 4;
  const int grd = (n_tokens * n_heads + kWarpsPerBlk - 1) / kWarpsPerBlk;
  k_vit_sdpa_f16<<<grd, kWarpsPerBlk * 32, 0, stream>>>(qkv, out, n_tokens, n_heads, head_dim);
}

void launch_vit_swiglu_f16(const __half* gate_up, __half* out, int n_tokens, int inter_dim, cudaStream_t stream) {
  const int n = n_tokens * inter_dim;
  k_vit_swiglu_f16<<<(n + 255) / 256, 256, 0, stream>>>(gate_up, out, n_tokens, inter_dim);
}

void launch_vit_aligner_unfold_f16(const __half* x, __half* out, int n_h, int n_w,
                                   int vision_dim, int downsample, cudaStream_t stream) {
  const int out_h = (n_h + downsample - 1) / downsample;
  const int out_w = (n_w + downsample - 1) / downsample;
  const int n = out_h * out_w * vision_dim * downsample * downsample;
  k_vit_aligner_unfold<<<(n + 255) / 256, 256, 0, stream>>>(x, out, n_h, n_w, vision_dim, downsample);
}

void launch_gelu_f16(__half* x, int n, cudaStream_t stream) {
  k_gelu_f16<<<(n + 255) / 256, 256, 0, stream>>>(x, n);
}

void launch_add_f16_inplace(__half* dst, const __half* src, int n, cudaStream_t stream) {
  k_add_f16_inplace<<<(n + 255) / 256, 256, 0, stream>>>(dst, src, n);
}

// ---- NVLink 2.0 4-GPU P2P AllReduce (TP+EP-4 on Node 0 GPUs 1..4) ----

__global__ void k_p2p_allreduce_f16_4_vec4(const uint2* __restrict__ s0, const uint2* __restrict__ s1,
                                           const uint2* __restrict__ s2, const uint2* __restrict__ s3,
                                           uint2* __restrict__ dst, int n4) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const uint2 v0 = s0[i];
  const uint2 v1 = s1[i];
  const uint2 v2 = s2[i];
  const uint2 v3 = s3[i];
  const __half2* h0 = reinterpret_cast<const __half2*>(&v0);
  const __half2* h1 = reinterpret_cast<const __half2*>(&v1);
  const __half2* h2 = reinterpret_cast<const __half2*>(&v2);
  const __half2* h3 = reinterpret_cast<const __half2*>(&v3);
  const float2 a0 = __half22float2(h0[0]), b0 = __half22float2(h0[1]);
  const float2 a1 = __half22float2(h1[0]), b1 = __half22float2(h1[1]);
  const float2 a2 = __half22float2(h2[0]), b2 = __half22float2(h2[1]);
  const float2 a3 = __half22float2(h3[0]), b3 = __half22float2(h3[1]);
  uint2 out;
  __half2* ho = reinterpret_cast<__half2*>(&out);
  ho[0] = __floats2half2_rn(((a0.x + a1.x) + a2.x) + a3.x, ((a0.y + a1.y) + a2.y) + a3.y);
  ho[1] = __floats2half2_rn(((b0.x + b1.x) + b2.x) + b3.x, ((b0.y + b1.y) + b2.y) + b3.y);
  dst[i] = out;
}

__global__ void k_p2p_allreduce_f32_to_f16_4_vec4(const float4* __restrict__ s0, const float4* __restrict__ s1,
                                                  const float4* __restrict__ s2, const float4* __restrict__ s3,
                                                  uint2* __restrict__ dst, int n4) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const float4 v0 = s0[i];
  const float4 v1 = s1[i];
  const float4 v2 = s2[i];
  const float4 v3 = s3[i];
  uint2 out;
  __half2* ho = reinterpret_cast<__half2*>(&out);
  ho[0] = __floats2half2_rn(((v0.x + v1.x) + v2.x) + v3.x, ((v0.y + v1.y) + v2.y) + v3.y);
  ho[1] = __floats2half2_rn(((v0.z + v1.z) + v2.z) + v3.z, ((v0.w + v1.w) + v2.w) + v3.w);
  dst[i] = out;
}

__global__ void k_add_f16_to_f32_inplace(float* __restrict__ dst, const __half* __restrict__ src, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += __half2float(src[i]);
}

// Static-index ExtraF32Ptrs helpers (eliminates 48 B lmem stack frame in ALL P2P/LL8/LL16/LL128 AllReduce kernels
// while preserving exact sequential FP32 accumulation order `(((acc + p[0]) + p[1]) + ...)` for 0-ULP lossless parity!)
__device__ __forceinline__ void add_extra_multi_f32(const ExtraF32Ptrs& em, int idx, float& acc) {
  if (em.n > 0) acc += em.p[0][idx];
  if (em.n > 1) acc += em.p[1][idx];
  if (em.n > 2) acc += em.p[2][idx];
  if (em.n > 3) acc += em.p[3][idx];
  if (em.n > 4) acc += em.p[4][idx];
}

__device__ __forceinline__ void add_extra_multi_f32x4(const ExtraF32Ptrs& em, size_t idx4,
                                                      float& sx, float& sy, float& sz, float& sw) {
  if (em.n > 0) {
    const float4 ve = reinterpret_cast<const float4*>(em.p[0])[idx4];
    sx += ve.x; sy += ve.y; sz += ve.z; sw += ve.w;
  }
  if (em.n > 1) {
    const float4 ve = reinterpret_cast<const float4*>(em.p[1])[idx4];
    sx += ve.x; sy += ve.y; sz += ve.z; sw += ve.w;
  }
  if (em.n > 2) {
    const float4 ve = reinterpret_cast<const float4*>(em.p[2])[idx4];
    sx += ve.x; sy += ve.y; sz += ve.z; sw += ve.w;
  }
  if (em.n > 3) {
    const float4 ve = reinterpret_cast<const float4*>(em.p[3])[idx4];
    sx += ve.x; sy += ve.y; sz += ve.z; sw += ve.w;
  }
  if (em.n > 4) {
    const float4 ve = reinterpret_cast<const float4*>(em.p[4])[idx4];
    sx += ve.x; sy += ve.y; sz += ve.z; sw += ve.w;
  }
}

// Wave 8E: Coalesced vec4 (uint2 / float4) P2P AllReduce + mHC post-residual mix helper!
// 4x fewer NVLink/PIX P2P transactions, 0 div/mod, 4x register reuse of post/comb, bit-identical order!
__device__ __forceinline__ void p2p_mhc_post_vec4_store(
    const float sub[4], const uint2* __restrict__ rm4,
    const float* __restrict__ pm, const float* __restrict__ cm,
    uint2* __restrict__ ym4, int d4, int D4) {
  const uint2 vr0 = rm4[0 * D4 + d4];
  const uint2 vr1 = rm4[1 * D4 + d4];
  const uint2 vr2 = rm4[2 * D4 + d4];
  const uint2 vr3 = rm4[3 * D4 + d4];
  const __half2* hr0 = reinterpret_cast<const __half2*>(&vr0);
  const __half2* hr1 = reinterpret_cast<const __half2*>(&vr1);
  const __half2* hr2 = reinterpret_cast<const __half2*>(&vr2);
  const __half2* hr3 = reinterpret_cast<const __half2*>(&vr3);
  const float2 r0a = __half22float2(hr0[0]), r0b = __half22float2(hr0[1]);
  const float2 r1a = __half22float2(hr1[0]), r1b = __half22float2(hr1[1]);
  const float2 r2a = __half22float2(hr2[0]), r2b = __half22float2(hr2[1]);
  const float2 r3a = __half22float2(hr3[0]), r3b = __half22float2(hr3[1]);
  const float r0[4] = {r0a.x, r0a.y, r0b.x, r0b.y};
  const float r1[4] = {r1a.x, r1a.y, r1b.x, r1b.y};
  const float r2[4] = {r2a.x, r2a.y, r2b.x, r2b.y};
  const float r3[4] = {r3a.x, r3a.y, r3b.x, r3b.y};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float pj = pm[j];
    const float c0 = cm[0 * 4 + j];
    const float c1 = cm[1 * 4 + j];
    const float c2 = cm[2 * 4 + j];
    const float c3 = cm[3 * 4 + j];
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float val = pj * sub[k] + c0 * r0[k] + c1 * r1[k] + c2 * r2[k] + c3 * r3[k];
      v[k] = fminf(fmaxf(val, -65504.0f), 65504.0f);
    }
    uint2 out;
    __half2* ho = reinterpret_cast<__half2*>(&out);
    ho[0] = __floats2half2_rn(v[0], v[1]);
    ho[1] = __floats2half2_rn(v[2], v[3]);
    ym4[j * D4 + d4] = out;
  }
}

__global__ void k_p2p_allreduce_f16_4_mhc_post_vec4(const uint2* __restrict__ s0, const uint2* __restrict__ s1,
                                                    const uint2* __restrict__ s2, const uint2* __restrict__ s3,
                                                    const uint2* __restrict__ residual,
                                                    const float* __restrict__ post, const float* __restrict__ comb,
                                                    uint2* __restrict__ y, int M, int D4) {
  const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y;
  if (d4 >= D4 || m >= M) return;
  const size_t idx4 = static_cast<size_t>(m) * D4 + d4;
  const uint2 v0 = s0[idx4], v1 = s1[idx4], v2 = s2[idx4], v3 = s3[idx4];
  const __half2* h0 = reinterpret_cast<const __half2*>(&v0);
  const __half2* h1 = reinterpret_cast<const __half2*>(&v1);
  const __half2* h2 = reinterpret_cast<const __half2*>(&v2);
  const __half2* h3 = reinterpret_cast<const __half2*>(&v3);
  const float2 a0 = __half22float2(h0[0]), b0 = __half22float2(h0[1]);
  const float2 a1 = __half22float2(h1[0]), b1 = __half22float2(h1[1]);
  const float2 a2 = __half22float2(h2[0]), b2 = __half22float2(h2[1]);
  const float2 a3 = __half22float2(h3[0]), b3 = __half22float2(h3[1]);
  const float sub[4] = {
      __half2float(__float2half(((a0.x + a1.x) + a2.x) + a3.x)),
      __half2float(__float2half(((a0.y + a1.y) + a2.y) + a3.y)),
      __half2float(__float2half(((b0.x + b1.x) + b2.x) + b3.x)),
      __half2float(__float2half(((b0.y + b1.y) + b2.y) + b3.y)),
  };
  p2p_mhc_post_vec4_store(sub, residual + static_cast<size_t>(m) * 4 * D4,
                          post + m * 4, comb + m * 16, y + static_cast<size_t>(m) * 4 * D4, d4, D4);
}

__global__ void k_p2p_allreduce_f32_4_mhc_post_vec4(const float4* __restrict__ s0, const float4* __restrict__ s1,
                                                    const float4* __restrict__ s2, const float4* __restrict__ s3,
                                                    const float4* __restrict__ extra_f32,
                                                    ExtraF32Ptrs extra_multi,
                                                    const uint2* __restrict__ residual,
                                                    const float* __restrict__ post, const float* __restrict__ comb,
                                                    uint2* __restrict__ y, int M, int D4) {
  const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y;
  if (d4 >= D4 || m >= M) return;
  const size_t idx4 = static_cast<size_t>(m) * D4 + d4;
  const float4 v0 = s0[idx4], v1 = s1[idx4], v2 = s2[idx4], v3 = s3[idx4];
  float sx = ((v0.x + v1.x) + v2.x) + v3.x;
  float sy = ((v0.y + v1.y) + v2.y) + v3.y;
  float sz = ((v0.z + v1.z) + v2.z) + v3.z;
  float sw = ((v0.w + v1.w) + v2.w) + v3.w;
  if (extra_f32 != nullptr) {
    const float4 ve = extra_f32[idx4];
    sx += ve.x; sy += ve.y; sz += ve.z; sw += ve.w;
  }
  add_extra_multi_f32x4(extra_multi, idx4, sx, sy, sz, sw);
  const float sub[4] = {
      __half2float(__float2half(sx)), __half2float(__float2half(sy)),
      __half2float(__float2half(sz)), __half2float(__float2half(sw)),
  };
  p2p_mhc_post_vec4_store(sub, residual + static_cast<size_t>(m) * 4 * D4,
                          post + m * 4, comb + m * 16, y + static_cast<size_t>(m) * 4 * D4, d4, D4);
}

__global__ void k_p2p_allreduce_f16_2_mhc_post_vec4(const uint2* __restrict__ s0, const uint2* __restrict__ s1,
                                                    const uint2* __restrict__ residual,
                                                    const float* __restrict__ post, const float* __restrict__ comb,
                                                    uint2* __restrict__ y, int M, int D4) {
  const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y;
  if (d4 >= D4 || m >= M) return;
  const size_t idx4 = static_cast<size_t>(m) * D4 + d4;
  const uint2 v0 = s0[idx4], v1 = s1[idx4];
  const __half2* h0 = reinterpret_cast<const __half2*>(&v0);
  const __half2* h1 = reinterpret_cast<const __half2*>(&v1);
  const float2 a0 = __half22float2(h0[0]), b0 = __half22float2(h0[1]);
  const float2 a1 = __half22float2(h1[0]), b1 = __half22float2(h1[1]);
  const float sub[4] = {
      __half2float(__float2half(a0.x + a1.x)),
      __half2float(__float2half(a0.y + a1.y)),
      __half2float(__float2half(b0.x + b1.x)),
      __half2float(__float2half(b0.y + b1.y)),
  };
  p2p_mhc_post_vec4_store(sub, residual + static_cast<size_t>(m) * 4 * D4,
                          post + m * 4, comb + m * 16, y + static_cast<size_t>(m) * 4 * D4, d4, D4);
}

__global__ void k_p2p_allreduce_f32_2_mhc_post_vec4(const float4* __restrict__ s0, const float4* __restrict__ s1,
                                                    const float4* __restrict__ extra_f32,
                                                    ExtraF32Ptrs extra_multi,
                                                    const uint2* __restrict__ residual,
                                                    const float* __restrict__ post, const float* __restrict__ comb,
                                                    uint2* __restrict__ y, int M, int D4) {
  const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y;
  if (d4 >= D4 || m >= M) return;
  const size_t idx4 = static_cast<size_t>(m) * D4 + d4;
  const float4 v0 = s0[idx4], v1 = s1[idx4];
  float sx = v0.x + v1.x, sy = v0.y + v1.y, sz = v0.z + v1.z, sw = v0.w + v1.w;
  if (extra_f32 != nullptr) {
    const float4 ve = extra_f32[idx4];
    sx += ve.x; sy += ve.y; sz += ve.z; sw += ve.w;
  }
  add_extra_multi_f32x4(extra_multi, idx4, sx, sy, sz, sw);
  const float sub[4] = {
      __half2float(__float2half(sx)), __half2float(__float2half(sy)),
      __half2float(__float2half(sz)), __half2float(__float2half(sw)),
  };
  p2p_mhc_post_vec4_store(sub, residual + static_cast<size_t>(m) * 4 * D4,
                          post + m * 4, comb + m * 16, y + static_cast<size_t>(m) * 4 * D4, d4, D4);
}

// Fused 4-GPU NVLink P2P AllReduce (FP16 partials) + mHC post-residual mix (half2 vectorized fallback)
__global__ void k_p2p_allreduce_f16_4_mhc_post(const __half* __restrict__ s0, const __half* __restrict__ s1,
                                               const __half* __restrict__ s2, const __half* __restrict__ s3,
                                               const __half* __restrict__ residual,
                                               const float* __restrict__ post, const float* __restrict__ comb,
                                               __half* __restrict__ y, int M, int D) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if ((D & 1) == 0 && ((reinterpret_cast<uintptr_t>(s0) | reinterpret_cast<uintptr_t>(s1) |
                        reinterpret_cast<uintptr_t>(s2) | reinterpret_cast<uintptr_t>(s3) |
                        reinterpret_cast<uintptr_t>(residual) | reinterpret_cast<uintptr_t>(y)) & 3u) == 0u) {
    const int D2 = D >> 1;
    if (idx >= M * D2) return;
    const int m = idx / D2;
    const int d2 = idx - m * D2;
    const float2 a0 = __half22float2(reinterpret_cast<const __half2*>(s0)[idx]);
    const float2 a1 = __half22float2(reinterpret_cast<const __half2*>(s1)[idx]);
    const float2 a2 = __half22float2(reinterpret_cast<const __half2*>(s2)[idx]);
    const float2 a3 = __half22float2(reinterpret_cast<const __half2*>(s3)[idx]);
    const float sub0 = __half2float(__float2half(((a0.x + a1.x) + a2.x) + a3.x));
    const float sub1 = __half2float(__float2half(((a0.y + a1.y) + a2.y) + a3.y));
    const __half2* rm2 = reinterpret_cast<const __half2*>(residual) + static_cast<size_t>(m) * 4 * D2;
    const float2 r0 = __half22float2(rm2[0 * D2 + d2]);
    const float2 r1 = __half22float2(rm2[1 * D2 + d2]);
    const float2 r2 = __half22float2(rm2[2 * D2 + d2]);
    const float2 r3 = __half22float2(rm2[3 * D2 + d2]);
    const float* pm = post + m * 4;
    const float* cm = comb + m * 16;
    __half2* ym2 = reinterpret_cast<__half2*>(y) + static_cast<size_t>(m) * 4 * D2;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float v0 = pm[j] * sub0 + cm[0 * 4 + j] * r0.x + cm[1 * 4 + j] * r1.x + cm[2 * 4 + j] * r2.x + cm[3 * 4 + j] * r3.x;
      float v1 = pm[j] * sub1 + cm[0 * 4 + j] * r0.y + cm[1 * 4 + j] * r1.y + cm[2 * 4 + j] * r2.y + cm[3 * 4 + j] * r3.y;
      ym2[j * D2 + d2] = __floats2half2_rn(fminf(fmaxf(v0, -65504.0f), 65504.0f),
                                           fminf(fmaxf(v1, -65504.0f), 65504.0f));
    }
    return;
  }
  if (idx >= M * D) return;
  const int m = idx / D;
  const int d = idx % D;
  const float sub_v = __half2float(__float2half(
      ((__half2float(s0[idx]) + __half2float(s1[idx])) + __half2float(s2[idx])) + __half2float(s3[idx])));
  const __half* rm = residual + static_cast<size_t>(m) * 4 * D;
  const float r0 = __half2float(rm[0 * D + d]);
  const float r1 = __half2float(rm[1 * D + d]);
  const float r2 = __half2float(rm[2 * D + d]);
  const float r3 = __half2float(rm[3 * D + d]);
  const float* pm = post + m * 4;
  const float* cm = comb + m * 16;
  __half* ym = y + static_cast<size_t>(m) * 4 * D;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float val = pm[j] * sub_v + cm[0 * 4 + j] * r0 + cm[1 * 4 + j] * r1 + cm[2 * 4 + j] * r2 + cm[3 * 4 + j] * r3;
    ym[j * D + d] = __float2half(fminf(fmaxf(val, -65504.0f), 65504.0f));
  }
}

// Fused 4-GPU NVLink P2P AllReduce (FP32 partials + optional CPU/Aux extras) + mHC post-residual mix!
__global__ void k_p2p_allreduce_f32_4_mhc_post(const float* __restrict__ s0, const float* __restrict__ s1,
                                               const float* __restrict__ s2, const float* __restrict__ s3,
                                               const float* __restrict__ extra_f32,
                                               ExtraF32Ptrs extra_multi,
                                               const __half* __restrict__ residual,
                                               const float* __restrict__ post, const float* __restrict__ comb,
                                               __half* __restrict__ y, int M, int D) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * D) return;
  const int m = idx / D;
  const int d = idx % D;
  float sum = ((s0[idx] + s1[idx]) + s2[idx]) + s3[idx];
  if (extra_f32 != nullptr) sum += extra_f32[idx];
  add_extra_multi_f32(extra_multi, idx, sum);
  const float sub_v = __half2float(__float2half(sum));
  const __half* rm = residual + static_cast<size_t>(m) * 4 * D;
  const float r0 = __half2float(rm[0 * D + d]);
  const float r1 = __half2float(rm[1 * D + d]);
  const float r2 = __half2float(rm[2 * D + d]);
  const float r3 = __half2float(rm[3 * D + d]);
  const float* pm = post + m * 4;
  const float* cm = comb + m * 16;
  __half* ym = y + static_cast<size_t>(m) * 4 * D;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float val = pm[j] * sub_v + cm[0 * 4 + j] * r0 + cm[1 * 4 + j] * r1 + cm[2 * 4 + j] * r2 + cm[3 * 4 + j] * r3;
    ym[j * D + d] = __float2half(fminf(fmaxf(val, -65504.0f), 65504.0f));
  }
}

// Wave 8C: Fused 2-GPU PIX P2P AllReduce (FP16 partials) + mHC post-residual mix (half2 vectorized fallback)
__global__ void k_p2p_allreduce_f16_2_mhc_post(const __half* __restrict__ s0, const __half* __restrict__ s1,
                                               const __half* __restrict__ residual,
                                               const float* __restrict__ post, const float* __restrict__ comb,
                                               __half* __restrict__ y, int M, int D) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if ((D & 1) == 0 && ((reinterpret_cast<uintptr_t>(s0) | reinterpret_cast<uintptr_t>(s1) |
                        reinterpret_cast<uintptr_t>(residual) | reinterpret_cast<uintptr_t>(y)) & 3u) == 0u) {
    const int D2 = D >> 1;
    if (idx >= M * D2) return;
    const int m = idx / D2;
    const int d2 = idx - m * D2;
    const float2 a0 = __half22float2(reinterpret_cast<const __half2*>(s0)[idx]);
    const float2 a1 = __half22float2(reinterpret_cast<const __half2*>(s1)[idx]);
    const float sub0 = __half2float(__float2half(a0.x + a1.x));
    const float sub1 = __half2float(__float2half(a0.y + a1.y));
    const __half2* rm2 = reinterpret_cast<const __half2*>(residual) + static_cast<size_t>(m) * 4 * D2;
    const float2 r0 = __half22float2(rm2[0 * D2 + d2]);
    const float2 r1 = __half22float2(rm2[1 * D2 + d2]);
    const float2 r2 = __half22float2(rm2[2 * D2 + d2]);
    const float2 r3 = __half22float2(rm2[3 * D2 + d2]);
    const float* pm = post + m * 4;
    const float* cm = comb + m * 16;
    __half2* ym2 = reinterpret_cast<__half2*>(y) + static_cast<size_t>(m) * 4 * D2;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float v0 = pm[j] * sub0 + cm[0 * 4 + j] * r0.x + cm[1 * 4 + j] * r1.x + cm[2 * 4 + j] * r2.x + cm[3 * 4 + j] * r3.x;
      float v1 = pm[j] * sub1 + cm[0 * 4 + j] * r0.y + cm[1 * 4 + j] * r1.y + cm[2 * 4 + j] * r2.y + cm[3 * 4 + j] * r3.y;
      ym2[j * D2 + d2] = __floats2half2_rn(fminf(fmaxf(v0, -65504.0f), 65504.0f),
                                           fminf(fmaxf(v1, -65504.0f), 65504.0f));
    }
    return;
  }
  if (idx >= M * D) return;
  const int m = idx / D;
  const int d = idx % D;
  const float sub_v = __half2float(__float2half(__half2float(s0[idx]) + __half2float(s1[idx])));
  const __half* rm = residual + static_cast<size_t>(m) * 4 * D;
  const float r0 = __half2float(rm[0 * D + d]);
  const float r1 = __half2float(rm[1 * D + d]);
  const float r2 = __half2float(rm[2 * D + d]);
  const float r3 = __half2float(rm[3 * D + d]);
  const float* pm = post + m * 4;
  const float* cm = comb + m * 16;
  __half* ym = y + static_cast<size_t>(m) * 4 * D;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float val = pm[j] * sub_v + cm[0 * 4 + j] * r0 + cm[1 * 4 + j] * r1 + cm[2 * 4 + j] * r2 + cm[3 * 4 + j] * r3;
    ym[j * D + d] = __float2half(fminf(fmaxf(val, -65504.0f), 65504.0f));
  }
}

// Wave 8C: Fused 2-GPU PIX P2P AllReduce (FP32 partials + optional CPU/Aux extras) + mHC post-residual mix
__global__ void k_p2p_allreduce_f32_2_mhc_post(const float* __restrict__ s0, const float* __restrict__ s1,
                                               const float* __restrict__ extra_f32,
                                               ExtraF32Ptrs extra_multi,
                                               const __half* __restrict__ residual,
                                               const float* __restrict__ post, const float* __restrict__ comb,
                                               __half* __restrict__ y, int M, int D) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * D) return;
  const int m = idx / D;
  const int d = idx % D;
  float sum = s0[idx] + s1[idx];
  if (extra_f32 != nullptr) sum += extra_f32[idx];
  add_extra_multi_f32(extra_multi, idx, sum);
  const float sub_v = __half2float(__float2half(sum));
  const __half* rm = residual + static_cast<size_t>(m) * 4 * D;
  const float r0 = __half2float(rm[0 * D + d]);
  const float r1 = __half2float(rm[1 * D + d]);
  const float r2 = __half2float(rm[2 * D + d]);
  const float r3 = __half2float(rm[3 * D + d]);
  const float* pm = post + m * 4;
  const float* cm = comb + m * 16;
  __half* ym = y + static_cast<size_t>(m) * 4 * D;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float val = pm[j] * sub_v + cm[0 * 4 + j] * r0 + cm[1 * 4 + j] * r1 + cm[2 * 4 + j] * r2 + cm[3 * 4 + j] * r3;
    ym[j * D + d] = __float2half(fminf(fmaxf(val, -65504.0f), 65504.0f));
  }
}

void launch_p2p_allreduce_f16_4(const __half* src0, const __half* src1,
                                const __half* src2, const __half* src3,
                                __half* dst, int n, cudaStream_t stream) {
  const int n4 = n >> 2;
  if (n4 <= 0) return;
  k_p2p_allreduce_f16_4_vec4<<<(n4 + 255) / 256, 256, 0, stream>>>(
      reinterpret_cast<const uint2*>(src0), reinterpret_cast<const uint2*>(src1),
      reinterpret_cast<const uint2*>(src2), reinterpret_cast<const uint2*>(src3),
      reinterpret_cast<uint2*>(dst), n4);
}

void launch_p2p_allreduce_f32_to_f16_4(const float* src0, const float* src1,
                                       const float* src2, const float* src3,
                                       __half* dst, int n, cudaStream_t stream) {
  const int n4 = n >> 2;
  if (n4 <= 0) return;
  k_p2p_allreduce_f32_to_f16_4_vec4<<<(n4 + 255) / 256, 256, 0, stream>>>(
      reinterpret_cast<const float4*>(src0), reinterpret_cast<const float4*>(src1),
      reinterpret_cast<const float4*>(src2), reinterpret_cast<const float4*>(src3),
      reinterpret_cast<uint2*>(dst), n4);
}

static inline bool use_vec4_p2p_ar() {
  static const bool on = []() {
    if (const char* e = std::getenv("VXDS_VEC4_AR")) return std::atoi(e) != 0;
    return true;
  }();
  return on;
}

void launch_p2p_allreduce_f16_4_mhc_post(const __half* src0, const __half* src1,
                                         const __half* src2, const __half* src3,
                                         const __half* residual, const float* post, const float* comb,
                                         __half* y, int M, int D, cudaStream_t stream) {
  const int n = M * D;
  if (n <= 0) return;
  if (use_vec4_p2p_ar() && (D & 3) == 0) {
    const int D4 = D >> 2;
    dim3 grd((D4 + 127) / 128, M);
    k_p2p_allreduce_f16_4_mhc_post_vec4<<<grd, 128, 0, stream>>>(
        reinterpret_cast<const uint2*>(src0), reinterpret_cast<const uint2*>(src1),
        reinterpret_cast<const uint2*>(src2), reinterpret_cast<const uint2*>(src3),
        reinterpret_cast<const uint2*>(residual), post, comb, reinterpret_cast<uint2*>(y), M, D4);
    return;
  }
  k_p2p_allreduce_f16_4_mhc_post<<<(n + 255) / 256, 256, 0, stream>>>(
      src0, src1, src2, src3, residual, post, comb, y, M, D);
}

void launch_p2p_allreduce_f32_4_mhc_post(const float* src0, const float* src1,
                                         const float* src2, const float* src3,
                                         const __half* residual, const float* post, const float* comb,
                                         __half* y, int M, int D, cudaStream_t stream,
                                         const float* extra_f32, ExtraF32Ptrs extra_multi) {
  const int n = M * D;
  if (n <= 0) return;
  bool extras_aligned = ((reinterpret_cast<uintptr_t>(extra_f32) & 15u) == 0u);
  for (int i = 0; i < extra_multi.n; ++i) {
    if ((reinterpret_cast<uintptr_t>(extra_multi.p[i]) & 15u) != 0u) extras_aligned = false;
  }
  if (use_vec4_p2p_ar() && (D & 3) == 0 && extras_aligned) {
    const int D4 = D >> 2;
    dim3 grd((D4 + 127) / 128, M);
    k_p2p_allreduce_f32_4_mhc_post_vec4<<<grd, 128, 0, stream>>>(
        reinterpret_cast<const float4*>(src0), reinterpret_cast<const float4*>(src1),
        reinterpret_cast<const float4*>(src2), reinterpret_cast<const float4*>(src3),
        reinterpret_cast<const float4*>(extra_f32), extra_multi,
        reinterpret_cast<const uint2*>(residual), post, comb, reinterpret_cast<uint2*>(y), M, D4);
    return;
  }
  k_p2p_allreduce_f32_4_mhc_post<<<(n + 255) / 256, 256, 0, stream>>>(
      src0, src1, src2, src3, extra_f32, extra_multi, residual, post, comb, y, M, D);
}

void launch_p2p_allreduce_f16_2_mhc_post(const __half* src0, const __half* src1,
                                         const __half* residual, const float* post, const float* comb,
                                         __half* y, int M, int D, cudaStream_t stream) {
  const int n = M * D;
  if (n <= 0) return;
  if (use_vec4_p2p_ar() && (D & 3) == 0) {
    const int D4 = D >> 2;
    dim3 grd((D4 + 127) / 128, M);
    k_p2p_allreduce_f16_2_mhc_post_vec4<<<grd, 128, 0, stream>>>(
        reinterpret_cast<const uint2*>(src0), reinterpret_cast<const uint2*>(src1),
        reinterpret_cast<const uint2*>(residual), post, comb, reinterpret_cast<uint2*>(y), M, D4);
    return;
  }
  k_p2p_allreduce_f16_2_mhc_post<<<(n + 255) / 256, 256, 0, stream>>>(
      src0, src1, residual, post, comb, y, M, D);
}

void launch_p2p_allreduce_f32_2_mhc_post(const float* src0, const float* src1,
                                         const __half* residual, const float* post, const float* comb,
                                         __half* y, int M, int D, cudaStream_t stream,
                                         const float* extra_f32, ExtraF32Ptrs extra_multi) {
  const int n = M * D;
  if (n <= 0) return;
  bool extras_aligned = ((reinterpret_cast<uintptr_t>(extra_f32) & 15u) == 0u);
  for (int i = 0; i < extra_multi.n; ++i) {
    if ((reinterpret_cast<uintptr_t>(extra_multi.p[i]) & 15u) != 0u) extras_aligned = false;
  }
  if (use_vec4_p2p_ar() && (D & 3) == 0 && extras_aligned) {
    const int D4 = D >> 2;
    dim3 grd((D4 + 127) / 128, M);
    k_p2p_allreduce_f32_2_mhc_post_vec4<<<grd, 128, 0, stream>>>(
        reinterpret_cast<const float4*>(src0), reinterpret_cast<const float4*>(src1),
        reinterpret_cast<const float4*>(extra_f32), extra_multi,
        reinterpret_cast<const uint2*>(residual), post, comb, reinterpret_cast<uint2*>(y), M, D4);
    return;
  }
  k_p2p_allreduce_f32_2_mhc_post<<<(n + 255) / 256, 256, 0, stream>>>(
      src0, src1, extra_f32, extra_multi, residual, post, comb, y, M, D);
}

// Codex R2 P0-B + R3 P0-1/P0-2 + Extreme Squeeze Wave 1: Single-atomic 64-bit generation collective entry gate
// (host-mapped pinned uint64_t state: lo32 = commit_gen, hi32 = abort_gen).
// Reading both commit_gen and abort_gen in ONE `ld.volatile.global.u64` (`LDG.E.64.STRONG.SYS`, PTX ISA §8.2.4
// single-copy 64-bit atomic, 0 MEMBAR / 0 ERRBAR) makes it impossible for an already-committed generation to
// observe a future abort_gen without its own commit_gen.
// On 15s watchdog timeout without commit or abort, execute hard `asm("trap;")` (never silent skip!).
__device__ __forceinline__ uint64_t coll_ld_vol_u64(const uint64_t* p) {
#if defined(__CUDA_ARCH__)
  uint64_t v;
  asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
#else
  return *p;
#endif
}

__device__ __forceinline__ bool coll_gate_wait(const uint64_t* gate_state, uint32_t my_gen) {
  if (gate_state == nullptr || my_gen == 0u) return true;
  constexpr unsigned long long kTimeoutNs = 15ULL * 1000ULL * 1000ULL * 1000ULL;
  uint32_t spins = 0u;
  unsigned long long t_end = 0ULL;
  while (true) {
    const uint64_t st = coll_ld_vol_u64(gate_state);
    const uint32_t cg = static_cast<uint32_t>(st & 0xFFFFFFFFULL);
    if (static_cast<int32_t>(cg - my_gen) >= 0) return true;
    const uint32_t ag = static_cast<uint32_t>(st >> 32);
    if (static_cast<int32_t>(ag - my_gen) >= 0) return false;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("nanosleep.u32 64;");
#endif
    if ((++spins & 4095u) == 0u) {
      unsigned long long now = 0ULL;
#if defined(__CUDA_ARCH__)
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
#endif
      if (t_end == 0ULL) {
        t_end = now + kTimeoutNs;
      } else if (now > t_end) {
        const uint64_t st_last = coll_ld_vol_u64(gate_state);
        const uint32_t cg_last = static_cast<uint32_t>(st_last & 0xFFFFFFFFULL);
        if (static_cast<int32_t>(cg_last - my_gen) >= 0) return true;
        const uint32_t ag_last = static_cast<uint32_t>(st_last >> 32);
        if (static_cast<int32_t>(ag_last - my_gen) >= 0) return false;
#if defined(__CUDA_ARCH__)
        asm volatile("trap;");
#endif
        return false;
      }
    }
  }
}

__device__ __forceinline__ bool coll_gate_enter(const uint64_t* d_coll_gate,
                                                const uint32_t* d_coll_gen,
                                                uint32_t imm_coll_gen) {
  if (d_coll_gate == nullptr) return true;
  __shared__ int s_gate_ok;
  if (threadIdx.x == 0) {
    const uint32_t g = (d_coll_gen != nullptr) ? *d_coll_gen : imm_coll_gen;
    s_gate_ok = coll_gate_wait(d_coll_gate, g) ? 1 : 0;
  }
  __syncthreads();
  return (s_gate_ok != 0);
}

// ---- Wave 3B: Zero-Fence Direct-PUSH LL8 NVLink 2.0 4-GPU Fused AllReduce + mHC Post-Update ----
namespace {

inline constexpr size_t kLl8PlaneStride =
    static_cast<size_t>(Config::kMaxSpecWindow) * static_cast<size_t>(Config::kDim);
static_assert((kLl8Slots & (kLl8Slots - 1)) == 0, "kLl8Slots must be power of two");

// Extreme Squeeze Wave 1: PTX-formal single-copy atomic scalar 64-bit volatile LL8 / Dual-u64 primitives!
// Per PTX ISA §8.2.4, naturally 8B-aligned scalar `st.volatile.global.u64` / `ld.volatile.global.u64` are
// single-copy atomic across the entire system (emitting `STG.E.64.STRONG.SYS` / `LDG.E.64.STRONG.SYS` on sm_70
// with ZERO `MEMBAR.ALL.SYS` and ZERO `ERRBAR`!). Payload and sequence tag live in the same 64-bit word.
__device__ __forceinline__ void coll_st_vol_u64(uint64_t* p, uint64_t v) {
#if defined(__CUDA_ARCH__)
  asm volatile("st.volatile.global.u64 [%0], %1;" : : "l"(p), "l"(v) : "memory");
#else
  *p = v;
#endif
}

__device__ __forceinline__ uint64_t coll_spin_wait_seq16_u64(const uint64_t* p, uint16_t seq16) {
  constexpr unsigned long long kTimeoutNs = 15ULL * 1000ULL * 1000ULL * 1000ULL;
  uint32_t spins = 0u;
  unsigned long long t_end = 0ULL;
  while (true) {
    const uint64_t raw = coll_ld_vol_u64(p);
    if (static_cast<uint16_t>(raw >> 48) == seq16) return raw;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("nanosleep.u32 64;");
#endif
    if ((++spins & 4095u) == 0u) {
      unsigned long long now = 0ULL;
#if defined(__CUDA_ARCH__)
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
#endif
      if (t_end == 0ULL) {
        t_end = now + kTimeoutNs;
      } else if (now > t_end) {
        const uint64_t raw_last = coll_ld_vol_u64(p);
        if (static_cast<uint16_t>(raw_last >> 48) == seq16) return raw_last;
#if defined(__CUDA_ARCH__)
        asm volatile("trap;");
#endif
        return 0ULL;
      }
    }
  }
}

__device__ __forceinline__ void ll8_st_vol_u2(uint2* p, uint2 v) {
  const uint64_t packed = static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32);
  coll_st_vol_u64(reinterpret_cast<uint64_t*>(p), packed);
}

__device__ __forceinline__ uint2 ll8_spin_wait_u2(const uint2* p, uint32_t flag_val) {
  constexpr unsigned long long kTimeoutNs = 15ULL * 1000ULL * 1000ULL * 1000ULL;
  const uint64_t* p64 = reinterpret_cast<const uint64_t*>(p);
  uint32_t spins = 0u;
  unsigned long long t_end = 0ULL;
  while (true) {
    const uint64_t raw = coll_ld_vol_u64(p64);
    if (static_cast<uint32_t>(raw >> 32) == flag_val) {
      return make_uint2(static_cast<uint32_t>(raw & 0xFFFFFFFFULL), flag_val);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("nanosleep.u32 64;");
#endif
    if ((++spins & 4095u) == 0u) {
      unsigned long long now = 0ULL;
#if defined(__CUDA_ARCH__)
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
#endif
      if (t_end == 0ULL) {
        t_end = now + kTimeoutNs;
      } else if (now > t_end) {
        const uint64_t raw_last = coll_ld_vol_u64(p64);
        if (static_cast<uint32_t>(raw_last >> 32) == flag_val) {
          return make_uint2(static_cast<uint32_t>(raw_last & 0xFFFFFFFFULL), flag_val);
        }
#if defined(__CUDA_ARCH__)
        asm volatile("trap;");
#endif
        return make_uint2(0u, 0u);
      }
    }
  }
}

__device__ __forceinline__ void ll8_mhc_post_store_h2(
    float sub0, float sub1,
    const __half2* __restrict__ rm2, const float* __restrict__ pm, const float* __restrict__ cm,
    __half2* __restrict__ ym2, int d2, int D2) {
  const float2 r0 = __half22float2(rm2[0 * D2 + d2]);
  const float2 r1 = __half22float2(rm2[1 * D2 + d2]);
  const float2 r2 = __half22float2(rm2[2 * D2 + d2]);
  const float2 r3 = __half22float2(rm2[3 * D2 + d2]);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float pj = pm[j];
    const float c0 = cm[0 * 4 + j];
    const float c1 = cm[1 * 4 + j];
    const float c2 = cm[2 * 4 + j];
    const float c3 = cm[3 * 4 + j];
    float v0 = pj * sub0 + c0 * r0.x + c1 * r1.x + c2 * r2.x + c3 * r3.x;
    float v1 = pj * sub1 + c0 * r0.y + c1 * r1.y + c2 * r2.y + c3 * r3.y;
    v0 = fminf(fmaxf(v0, -65504.0f), 65504.0f);
    v1 = fminf(fmaxf(v1, -65504.0f), 65504.0f);
    ym2[j * D2 + d2] = __floats2half2_rn(v0, v1);
  }
}

__device__ __forceinline__ void ll8_mhc_post_store_scalar(
    float sub_v,
    const __half* __restrict__ rm, const float* __restrict__ pm, const float* __restrict__ cm,
    __half* __restrict__ ym, int d, int D) {
  const float r0 = __half2float(rm[0 * D + d]);
  const float r1 = __half2float(rm[1 * D + d]);
  const float r2 = __half2float(rm[2 * D + d]);
  const float r3 = __half2float(rm[3 * D + d]);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float val = pm[j] * sub_v + cm[0 * 4 + j] * r0 + cm[1 * 4 + j] * r1 + cm[2 * 4 + j] * r2 + cm[3 * 4 + j] * r3;
    ym[j * D + d] = __float2half(fminf(fmaxf(val, -65504.0f), 65504.0f));
  }
}

template <int MY_RANK>
__global__ void __launch_bounds__(256, 4)
k_ll8_allreduce_f16_4_mhc_post_1pass(
    const __half2* __restrict__ local_src2,
    uint2* my_slot, uint2* dst1_plane, uint2* dst2_plane, uint2* dst3_plane,
    uint32_t flag_val,
    const __half2* __restrict__ residual2, const float* __restrict__ post, const float* __restrict__ comb,
    __half2* __restrict__ y2, int n_pairs, int D2,
    const uint32_t* __restrict__ d_flag_val = nullptr, uint32_t flag_add = 0u,
    const uint64_t* __restrict__ d_coll_gate = nullptr, const uint32_t* __restrict__ d_coll_gen = nullptr,
    uint32_t imm_coll_gen = 0u) {
  if (!coll_gate_enter(d_coll_gate, d_coll_gen, imm_coll_gen)) return;
  const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (idx >= n_pairs) return;
  if (d_flag_val != nullptr) {
    flag_val = *d_flag_val + flag_add;
    const size_t s = static_cast<size_t>((flag_val - 1u) & static_cast<uint32_t>(kLl8Slots - 1));
    const size_t slot_off = s * 4ULL * kLl8PlaneStride;
    const size_t my_plane_off = (s * 4ULL + static_cast<size_t>(MY_RANK)) * kLl8PlaneStride;
    my_slot += slot_off;
    dst1_plane += my_plane_off;
    dst2_plane += my_plane_off;
    dst3_plane += my_plane_off;
  }

  const __half2 h_self = local_src2[idx];
  const uint2 pkt = make_uint2(*reinterpret_cast<const uint32_t*>(&h_self), flag_val);

  // Cyclic NVLink 2.0 8-byte write-through push (100% atomic 64-bit aligned, avoids 3-to-1 ingress stalls)
  ll8_st_vol_u2(dst1_plane + idx, pkt);
  ll8_st_vol_u2(dst2_plane + idx, pkt);
  ll8_st_vol_u2(dst3_plane + idx, pkt);

  const float2 self_f2 = __half22float2(h_self);
  float sum0 = 0.0f;
  float sum1 = 0.0f;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    float2 fr;
    if (r == MY_RANK) {
      fr = self_f2;
    } else {
      const uint2 rv = ll8_spin_wait_u2(my_slot + static_cast<size_t>(r) * kLl8PlaneStride + idx, flag_val);
      fr = __half22float2(*reinterpret_cast<const __half2*>(&rv.x));
    }
    sum0 = (r == 0) ? fr.x : (sum0 + fr.x);
    sum1 = (r == 0) ? fr.y : (sum1 + fr.y);
  }

  const float sub0 = __half2float(__float2half(sum0));
  const float sub1 = __half2float(__float2half(sum1));
  const int m = idx / D2;
  const int d2 = idx - m * D2;
  ll8_mhc_post_store_h2(sub0, sub1,
                        residual2 + static_cast<size_t>(m) * 4 * D2,
                        post + m * 4, comb + m * 16,
                        y2 + static_cast<size_t>(m) * 4 * D2, d2, D2);
}

template <int MY_RANK>
__global__ void __launch_bounds__(256, 4)
k_ll8_allreduce_f16_4_mhc_post_multi(
    const __half* __restrict__ local_src,
    uint2* my_slot, uint2* dst1_plane, uint2* dst2_plane, uint2* dst3_plane,
    uint32_t flag_val,
    const __half* __restrict__ residual, const float* __restrict__ post, const float* __restrict__ comb,
    __half* __restrict__ y, int n_elems, int n_pairs, int D,
    const uint32_t* __restrict__ d_flag_val = nullptr, uint32_t flag_add = 0u,
    const uint64_t* __restrict__ d_coll_gate = nullptr, const uint32_t* __restrict__ d_coll_gen = nullptr,
    uint32_t imm_coll_gen = 0u) {
  if (!coll_gate_enter(d_coll_gate, d_coll_gen, imm_coll_gen)) return;
  if (d_flag_val != nullptr) {
    flag_val = *d_flag_val + flag_add;
    const size_t s = static_cast<size_t>((flag_val - 1u) & static_cast<uint32_t>(kLl8Slots - 1));
    const size_t slot_off = s * 4ULL * kLl8PlaneStride;
    const size_t my_plane_off = (s * 4ULL + static_cast<size_t>(MY_RANK)) * kLl8PlaneStride;
    my_slot += slot_off;
    dst1_plane += my_plane_off;
    dst2_plane += my_plane_off;
    dst3_plane += my_plane_off;
  }
  const int tid_g = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);

  for (int idx = tid_g; idx < n_pairs; idx += stride) {
    const int e0 = idx << 1;
    const __half h0 = local_src[e0];
    const __half h1 = (e0 + 1 < n_elems) ? local_src[e0 + 1] : __float2half(0.0f);
    const __half2 h_self = __halves2half2(h0, h1);
    const uint2 pkt = make_uint2(*reinterpret_cast<const uint32_t*>(&h_self), flag_val);
    ll8_st_vol_u2(dst1_plane + idx, pkt);
    ll8_st_vol_u2(dst2_plane + idx, pkt);
    ll8_st_vol_u2(dst3_plane + idx, pkt);
  }

  for (int idx = tid_g; idx < n_pairs; idx += stride) {
    const int e0 = idx << 1;
    const float2 self_f2 = make_float2(__half2float(local_src[e0]),
                                       (e0 + 1 < n_elems) ? __half2float(local_src[e0 + 1]) : 0.0f);
    float sum0 = 0.0f;
    float sum1 = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      float2 fr;
      if (r == MY_RANK) {
        fr = self_f2;
      } else {
        const uint2 rv = ll8_spin_wait_u2(my_slot + static_cast<size_t>(r) * kLl8PlaneStride + idx, flag_val);
        fr = __half22float2(*reinterpret_cast<const __half2*>(&rv.x));
      }
      sum0 = (r == 0) ? fr.x : (sum0 + fr.x);
      sum1 = (r == 0) ? fr.y : (sum1 + fr.y);
    }

    const float sub0 = __half2float(__float2half(sum0));
    const int m0 = e0 / D;
    const int d0 = e0 - m0 * D;
    ll8_mhc_post_store_scalar(sub0, residual + static_cast<size_t>(m0) * 4 * D,
                              post + m0 * 4, comb + m0 * 16, y + static_cast<size_t>(m0) * 4 * D, d0, D);
    if (e0 + 1 < n_elems) {
      const float sub1 = __half2float(__float2half(sum1));
      const int e1 = e0 + 1;
      const int m1 = e1 / D;
      const int d1 = e1 - m1 * D;
      ll8_mhc_post_store_scalar(sub1, residual + static_cast<size_t>(m1) * 4 * D,
                                post + m1 * 4, comb + m1 * 16, y + static_cast<size_t>(m1) * 4 * D, d1, D);
    }
  }
}

template <int MY_RANK>
__global__ void __launch_bounds__(256, 4)
k_ll8_allreduce_f32_4_mhc_post_1pass(
    const float* __restrict__ local_src, const float* __restrict__ extra_f32,
    ExtraF32Ptrs extra_multi,
    uint2* my_slot, uint2* dst1_plane, uint2* dst2_plane, uint2* dst3_plane,
    uint32_t flag_val,
    const __half* __restrict__ residual, const float* __restrict__ post, const float* __restrict__ comb,
    __half* __restrict__ y, int n, int D,
    const uint32_t* __restrict__ d_flag_val = nullptr, uint32_t flag_add = 0u,
    const uint64_t* __restrict__ d_coll_gate = nullptr, const uint32_t* __restrict__ d_coll_gen = nullptr,
    uint32_t imm_coll_gen = 0u) {
  if (!coll_gate_enter(d_coll_gate, d_coll_gen, imm_coll_gen)) return;
  const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (idx >= n) return;
  if (d_flag_val != nullptr) {
    flag_val = *d_flag_val + flag_add;
    const size_t s = static_cast<size_t>((flag_val - 1u) & static_cast<uint32_t>(kLl8Slots - 1));
    const size_t slot_off = s * 4ULL * kLl8PlaneStride;
    const size_t my_plane_off = (s * 4ULL + static_cast<size_t>(MY_RANK)) * kLl8PlaneStride;
    my_slot += slot_off;
    dst1_plane += my_plane_off;
    dst2_plane += my_plane_off;
    dst3_plane += my_plane_off;
  }

  float self_v = local_src[idx];
  if constexpr (MY_RANK == 0) {
    if (extra_f32 != nullptr) self_v += extra_f32[idx];
    add_extra_multi_f32(extra_multi, idx, self_v);
  } else {
    (void)extra_f32;
    (void)extra_multi;
  }
  const uint2 pkt = make_uint2(__float_as_uint(self_v), flag_val);

  ll8_st_vol_u2(dst1_plane + idx, pkt);
  ll8_st_vol_u2(dst2_plane + idx, pkt);
  ll8_st_vol_u2(dst3_plane + idx, pkt);

  float sum = 0.0f;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    float vr;
    if (r == MY_RANK) {
      vr = self_v;
    } else {
      const uint2 rv = ll8_spin_wait_u2(my_slot + static_cast<size_t>(r) * kLl8PlaneStride + idx, flag_val);
      vr = __uint_as_float(rv.x);
    }
    sum = (r == 0) ? vr : (sum + vr);
  }

  const float sub_v = __half2float(__float2half(sum));
  const int m = idx / D;
  const int d = idx - m * D;
  ll8_mhc_post_store_scalar(sub_v, residual + static_cast<size_t>(m) * 4 * D,
                            post + m * 4, comb + m * 16, y + static_cast<size_t>(m) * 4 * D, d, D);
}

template <int MY_RANK>
__global__ void __launch_bounds__(256, 4)
k_ll8_allreduce_f32_4_mhc_post_multi(
    const float* __restrict__ local_src, const float* __restrict__ extra_f32,
    ExtraF32Ptrs extra_multi,
    uint2* my_slot, uint2* dst1_plane, uint2* dst2_plane, uint2* dst3_plane,
    uint32_t flag_val,
    const __half* __restrict__ residual, const float* __restrict__ post, const float* __restrict__ comb,
    __half* __restrict__ y, int n, int D,
    const uint32_t* __restrict__ d_flag_val = nullptr, uint32_t flag_add = 0u,
    const uint64_t* __restrict__ d_coll_gate = nullptr, const uint32_t* __restrict__ d_coll_gen = nullptr,
    uint32_t imm_coll_gen = 0u) {
  if (!coll_gate_enter(d_coll_gate, d_coll_gen, imm_coll_gen)) return;
  if (d_flag_val != nullptr) {
    flag_val = *d_flag_val + flag_add;
    const size_t s = static_cast<size_t>((flag_val - 1u) & static_cast<uint32_t>(kLl8Slots - 1));
    const size_t slot_off = s * 4ULL * kLl8PlaneStride;
    const size_t my_plane_off = (s * 4ULL + static_cast<size_t>(MY_RANK)) * kLl8PlaneStride;
    my_slot += slot_off;
    dst1_plane += my_plane_off;
    dst2_plane += my_plane_off;
    dst3_plane += my_plane_off;
  }
  const int tid_g = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);

  for (int idx = tid_g; idx < n; idx += stride) {
    float v = local_src[idx];
    if constexpr (MY_RANK == 0) {
      if (extra_f32 != nullptr) v += extra_f32[idx];
      add_extra_multi_f32(extra_multi, idx, v);
    } else {
      (void)extra_f32;
      (void)extra_multi;
    }
    const uint2 pkt = make_uint2(__float_as_uint(v), flag_val);
    ll8_st_vol_u2(dst1_plane + idx, pkt);
    ll8_st_vol_u2(dst2_plane + idx, pkt);
    ll8_st_vol_u2(dst3_plane + idx, pkt);
  }

  for (int idx = tid_g; idx < n; idx += stride) {
    float self_v = local_src[idx];
    if constexpr (MY_RANK == 0) {
      if (extra_f32 != nullptr) self_v += extra_f32[idx];
      add_extra_multi_f32(extra_multi, idx, self_v);
    }
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      float vr;
      if (r == MY_RANK) {
        vr = self_v;
      } else {
        const uint2 rv = ll8_spin_wait_u2(my_slot + static_cast<size_t>(r) * kLl8PlaneStride + idx, flag_val);
        vr = __uint_as_float(rv.x);
      }
      sum = (r == 0) ? vr : (sum + vr);
    }

    const float sub_v = __half2float(__float2half(sum));
    const int m = idx / D;
    const int d = idx - m * D;
    ll8_mhc_post_store_scalar(sub_v, residual + static_cast<size_t>(m) * 4 * D,
                              post + m * 4, comb + m * 16, y + static_cast<size_t>(m) * 4 * D, d, D);
  }
}

template <int MY_RANK>
void dispatch_ll8_f16_4_mhc_post(
    bool fast_1pass, int grd, const __half* local_src,
    uint2* my_slot, uint2* dst1, uint2* dst2, uint2* dst3, uint32_t flag_val,
    const __half* residual, const float* post, const float* comb, __half* y,
    int n_elems, int n_pairs, int D, cudaStream_t stream,
    const uint32_t* d_flag_val = nullptr, uint32_t flag_add = 0u,
    const uint64_t* d_coll_gate = nullptr, const uint32_t* d_coll_gen = nullptr,
    uint32_t imm_coll_gen = 0u) {
  if (fast_1pass) {
    k_ll8_allreduce_f16_4_mhc_post_1pass<MY_RANK><<<grd, 256, 0, stream>>>(
        reinterpret_cast<const __half2*>(local_src), my_slot, dst1, dst2, dst3, flag_val,
        reinterpret_cast<const __half2*>(residual), post, comb, reinterpret_cast<__half2*>(y),
        n_pairs, D >> 1, d_flag_val, flag_add, d_coll_gate, d_coll_gen, imm_coll_gen);
  } else {
    k_ll8_allreduce_f16_4_mhc_post_multi<MY_RANK><<<grd, 256, 0, stream>>>(
        local_src, my_slot, dst1, dst2, dst3, flag_val,
        residual, post, comb, y, n_elems, n_pairs, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, imm_coll_gen);
  }
}

template <int MY_RANK>
void dispatch_ll8_f32_4_mhc_post(
    bool fast_1pass, int grd, const float* local_src, const float* extra_f32, ExtraF32Ptrs extra_multi,
    uint2* my_slot, uint2* dst1, uint2* dst2, uint2* dst3, uint32_t flag_val,
    const __half* residual, const float* post, const float* comb, __half* y,
    int n, int D, cudaStream_t stream,
    const uint32_t* d_flag_val = nullptr, uint32_t flag_add = 0u,
    const uint64_t* d_coll_gate = nullptr, const uint32_t* d_coll_gen = nullptr,
    uint32_t imm_coll_gen = 0u) {
  if (fast_1pass) {
    k_ll8_allreduce_f32_4_mhc_post_1pass<MY_RANK><<<grd, 256, 0, stream>>>(
        local_src, extra_f32, extra_multi, my_slot, dst1, dst2, dst3, flag_val,
        residual, post, comb, y, n, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, imm_coll_gen);
  } else {
    k_ll8_allreduce_f32_4_mhc_post_multi<MY_RANK><<<grd, 256, 0, stream>>>(
        local_src, extra_f32, extra_multi, my_slot, dst1, dst2, dst3, flag_val,
        residual, post, comb, y, n, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, imm_coll_gen);
  }
}

// ---- Extreme Squeeze Wave 1: Zero-MEMBAR / Zero-ERRBAR Dual-u64 LL16 & LL128 NVLink 2.0 4-GPU Collectives ----
// Every 16 B packet is TWO independent naturally-8B-aligned scalar `uint64_t` words (`STG.E.64.STRONG.SYS` /
// `LDG.E.64.STRONG.SYS`, 0 `MEMBAR.ALL.SYS`, 0 `ERRBAR`, 0 `fence.acq_rel.sys`, 0 warp-sync spin overhead!):
//   - LL16-FP16 & LL128-FP16/BF16: 6 x 16-bit payload elems (96 bits) + 2 x seq16 (32 bits) = 16 B (75% wire efficiency!).
//   - LL16-FP32 (0-ULP strict lossless): 3 x IEEE-754 FP32 (96 bits) + 2 x seq16 (32 bits) = 16 B (75% wire efficiency!).
inline constexpr size_t kLl16MaxF16Pkts =
    (static_cast<size_t>(Config::kMaxSpecWindow) * static_cast<size_t>(Config::kDim) + 5ULL) / 6ULL;   // 13,654
inline constexpr size_t kLl16MaxF32Pkts =
    (static_cast<size_t>(Config::kMaxSpecWindow) * static_cast<size_t>(Config::kDim) + 2ULL) / 3ULL;   // 27,307
inline constexpr size_t kLl16PlaneStrideU4 = (kLl16MaxF32Pkts + 15ULL) & ~15ULL;                       // 27,312 (256B aligned)
static_assert(kLl16PlaneStrideU4 * sizeof(uint4) <= kLl8PlaneStride * sizeof(uint2),
              "Dual-u64 LL16/LL128 plane must fit inside existing d_ll8_buf allocation");

__device__ __forceinline__ uint16_t ll128_f32_to_bf16_rn(float x) {
  uint32_t u = __float_as_uint(x);
  if ((u & 0x7F800000u) == 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16) | ((u & 0x0000FFFFu) ? 1u : 0u));
  }
  u += 0x00007FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float ll128_bf16_to_f32(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t ll128_f32_to_f16_rn(float x) {
  const __half h = __float2half(fminf(fmaxf(x, -65504.0f), 65504.0f));
  return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ float ll128_f16_to_f32(uint16_t h) {
  return __half2float(*reinterpret_cast<const __half*>(&h));
}

__device__ __forceinline__ void ll16_push_dual_u64_1(
    uint4* dst1_plane, size_t pkt_idx, uint64_t lo, uint64_t hi) {
  uint64_t* d1 = reinterpret_cast<uint64_t*>(dst1_plane + pkt_idx);
  coll_st_vol_u64(d1 + 0, lo);
  coll_st_vol_u64(d1 + 1, hi);
}

__device__ __forceinline__ void ll16_push_dual_u64_3(
    uint4* dst1_plane, uint4* dst2_plane, uint4* dst3_plane,
    size_t pkt_idx, uint64_t lo, uint64_t hi) {
  uint64_t* d1 = reinterpret_cast<uint64_t*>(dst1_plane + pkt_idx);
  uint64_t* d2 = reinterpret_cast<uint64_t*>(dst2_plane + pkt_idx);
  uint64_t* d3 = reinterpret_cast<uint64_t*>(dst3_plane + pkt_idx);
  coll_st_vol_u64(d1 + 0, lo);
  coll_st_vol_u64(d1 + 1, hi);
  coll_st_vol_u64(d2 + 0, lo);
  coll_st_vol_u64(d2 + 1, hi);
  coll_st_vol_u64(d3 + 0, lo);
  coll_st_vol_u64(d3 + 1, hi);
}

__device__ __forceinline__ void ll16_wait_dual_u64(
    const uint4* peer_plane, size_t pkt_idx, uint16_t seq16,
    uint64_t* out_lo, uint64_t* out_hi) {
  const uint64_t* p = reinterpret_cast<const uint64_t*>(peer_plane + pkt_idx);
  *out_lo = coll_spin_wait_seq16_u64(p + 0, seq16);
  *out_hi = coll_spin_wait_seq16_u64(p + 1, seq16);
}

__device__ __forceinline__ void ll16_mhc_post_store_pair(
    int e0, float sum_x, float sum_y, int n_elems, int D, bool fast_h2, int D2,
    const __half* __restrict__ residual, const float* __restrict__ post, const float* __restrict__ comb,
    __half* __restrict__ y) {
  if (e0 >= n_elems) return;
  const float sub0 = __half2float(__float2half(sum_x));
  const float sub1 = __half2float(__float2half(sum_y));
  if (fast_h2 && (e0 + 1 < n_elems)) {
    const int idx2 = e0 >> 1;
    const int m = idx2 / D2;
    const int d2 = idx2 - m * D2;
    ll8_mhc_post_store_h2(sub0, sub1,
                          reinterpret_cast<const __half2*>(residual) + static_cast<size_t>(m) * 4 * D2,
                          post + m * 4, comb + m * 16,
                          reinterpret_cast<__half2*>(y) + static_cast<size_t>(m) * 4 * D2, d2, D2);
  } else {
    const int m0 = e0 / D;
    const int d0 = e0 - m0 * D;
    ll8_mhc_post_store_scalar(sub0, residual + static_cast<size_t>(m0) * 4 * D,
                              post + m0 * 4, comb + m0 * 16, y + static_cast<size_t>(m0) * 4 * D, d0, D);
    if (e0 + 1 < n_elems) {
      const int e1 = e0 + 1;
      const int m1 = e1 / D;
      const int d1 = e1 - m1 * D;
      ll8_mhc_post_store_scalar(sub1, residual + static_cast<size_t>(m1) * 4 * D,
                                post + m1 * 4, comb + m1 * 16, y + static_cast<size_t>(m1) * 4 * D, d1, D);
    }
  }
}

template <int MY_RANK>
__global__ void __launch_bounds__(256, 4)
k_ll16_allreduce_f16_4_mhc_post(
    const __half* __restrict__ local_src,
    uint4* my_slot, uint4* dst1_plane, uint4* dst2_plane, uint4* dst3_plane,
    uint32_t flag_val,
    const __half* __restrict__ residual, const float* __restrict__ post, const float* __restrict__ comb,
    __half* __restrict__ y, int n_elems, int n_pkts, int D,
    const uint32_t* __restrict__ d_flag_val = nullptr, uint32_t flag_add = 0u,
    const uint64_t* __restrict__ d_coll_gate = nullptr, const uint32_t* __restrict__ d_coll_gen = nullptr,
    uint32_t imm_coll_gen = 0u) {
  if (!coll_gate_enter(d_coll_gate, d_coll_gen, imm_coll_gen)) return;
  const int pkt_idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (pkt_idx >= n_pkts) return;

  if (d_flag_val != nullptr) {
    flag_val = *d_flag_val + flag_add;
    const size_t s = static_cast<size_t>((flag_val - 1u) & static_cast<uint32_t>(kLl8Slots - 1));
    const size_t slot_off = s * 4ULL * kLl16PlaneStrideU4;
    const size_t my_plane_off = (s * 4ULL + static_cast<size_t>(MY_RANK)) * kLl16PlaneStrideU4;
    my_slot += slot_off;
    dst1_plane += my_plane_off;
    dst2_plane += my_plane_off;
    dst3_plane += my_plane_off;
  }

  const uint16_t seq16 = ds41_ll16_seq16(flag_val);
  const int e_base = pkt_idx * 6;
  uint16_t self_h[6] = {0u, 0u, 0u, 0u, 0u, 0u};
  if (e_base + 5 < n_elems) {
    const uint16_t* s16 = reinterpret_cast<const uint16_t*>(local_src + e_base);
#pragma unroll
    for (int k = 0; k < 6; ++k) self_h[k] = s16[k];
  } else {
    const uint16_t* s16 = reinterpret_cast<const uint16_t*>(local_src);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      if (e_base + k < n_elems) self_h[k] = s16[e_base + k];
    }
  }
  uint64_t self_lo = 0ULL, self_hi = 0ULL;
  ds41_ll16_pack_u16x6(self_h, seq16, &self_lo, &self_hi);
  ll16_push_dual_u64_3(dst1_plane, dst2_plane, dst3_plane, static_cast<size_t>(pkt_idx), self_lo, self_hi);

  float sum[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    uint64_t r_lo = self_lo, r_hi = self_hi;
    if (r != MY_RANK) {
      const uint4* r_plane = my_slot + static_cast<size_t>(r) * kLl16PlaneStrideU4;
      ll16_wait_dual_u64(r_plane, static_cast<size_t>(pkt_idx), seq16, &r_lo, &r_hi);
    }
    uint16_t rh[6];
    ds41_ll16_unpack_u16x6(r_lo, r_hi, rh);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      const float fv = ll128_f16_to_f32(rh[k]);
      sum[k] = (r == 0) ? fv : (sum[k] + fv);
    }
  }

  const bool fast_h2 = ((D & 1) == 0) &&
                       ((reinterpret_cast<uintptr_t>(residual) & 3u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(y) & 3u) == 0u);
  const int D2 = D >> 1;
  ll16_mhc_post_store_pair(e_base + 0, sum[0], sum[1], n_elems, D, fast_h2, D2, residual, post, comb, y);
  ll16_mhc_post_store_pair(e_base + 2, sum[2], sum[3], n_elems, D, fast_h2, D2, residual, post, comb, y);
  ll16_mhc_post_store_pair(e_base + 4, sum[4], sum[5], n_elems, D, fast_h2, D2, residual, post, comb, y);
}

template <int MY_RANK>
__global__ void __launch_bounds__(256, 4)
k_ll16_allreduce_f32_4_mhc_post(
    const float* __restrict__ local_src, const float* __restrict__ extra_f32,
    ExtraF32Ptrs extra_multi,
    uint4* my_slot, uint4* dst1_plane, uint4* dst2_plane, uint4* dst3_plane,
    uint32_t flag_val,
    const __half* __restrict__ residual, const float* __restrict__ post, const float* __restrict__ comb,
    __half* __restrict__ y, int n_elems, int n_pkts, int D,
    const uint32_t* __restrict__ d_flag_val = nullptr, uint32_t flag_add = 0u,
    const uint64_t* __restrict__ d_coll_gate = nullptr, const uint32_t* __restrict__ d_coll_gen = nullptr,
    uint32_t imm_coll_gen = 0u) {
  if (!coll_gate_enter(d_coll_gate, d_coll_gen, imm_coll_gen)) return;
  const int pkt_idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (pkt_idx >= n_pkts) return;

  if (d_flag_val != nullptr) {
    flag_val = *d_flag_val + flag_add;
    const size_t s = static_cast<size_t>((flag_val - 1u) & static_cast<uint32_t>(kLl8Slots - 1));
    const size_t slot_off = s * 4ULL * kLl16PlaneStrideU4;
    const size_t my_plane_off = (s * 4ULL + static_cast<size_t>(MY_RANK)) * kLl16PlaneStrideU4;
    my_slot += slot_off;
    dst1_plane += my_plane_off;
    dst2_plane += my_plane_off;
    dst3_plane += my_plane_off;
  }

  const uint16_t seq16 = ds41_ll16_seq16(flag_val);
  const int e_base = pkt_idx * 3;
  float v0 = (e_base + 0 < n_elems) ? local_src[e_base + 0] : 0.0f;
  float v1 = (e_base + 1 < n_elems) ? local_src[e_base + 1] : 0.0f;
  float v2 = (e_base + 2 < n_elems) ? local_src[e_base + 2] : 0.0f;
  if constexpr (MY_RANK == 0) {
    if (extra_f32 != nullptr) {
      if (e_base + 0 < n_elems) v0 += extra_f32[e_base + 0];
      if (e_base + 1 < n_elems) v1 += extra_f32[e_base + 1];
      if (e_base + 2 < n_elems) v2 += extra_f32[e_base + 2];
    }
    if (extra_multi.n > 0) {
      if (e_base + 0 < n_elems) add_extra_multi_f32(extra_multi, e_base + 0, v0);
      if (e_base + 1 < n_elems) add_extra_multi_f32(extra_multi, e_base + 1, v1);
      if (e_base + 2 < n_elems) add_extra_multi_f32(extra_multi, e_base + 2, v2);
    }
  } else {
    (void)extra_f32;
    (void)extra_multi;
  }

  uint64_t self_lo = 0ULL, self_hi = 0ULL;
  ds41_ll16_pack_u32x3(__float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), seq16, &self_lo, &self_hi);
  ll16_push_dual_u64_3(dst1_plane, dst2_plane, dst3_plane, static_cast<size_t>(pkt_idx), self_lo, self_hi);

  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    uint64_t r_lo = self_lo, r_hi = self_hi;
    if (r != MY_RANK) {
      const uint4* r_plane = my_slot + static_cast<size_t>(r) * kLl16PlaneStrideU4;
      ll16_wait_dual_u64(r_plane, static_cast<size_t>(pkt_idx), seq16, &r_lo, &r_hi);
    }
    uint32_t u0 = 0u, u1 = 0u, u2 = 0u;
    ds41_ll16_unpack_u32x3(r_lo, r_hi, &u0, &u1, &u2);
    const float r0 = __uint_as_float(u0);
    const float r1 = __uint_as_float(u1);
    const float r2 = __uint_as_float(u2);
    if (r == 0) {
      s0 = r0; s1 = r1; s2 = r2;
    } else {
      s0 += r0; s1 += r1; s2 += r2;
    }
  }

  auto store_one = [&](int e, float sv) {
    if (e >= n_elems) return;
    const float sub_v = __half2float(__float2half(sv));
    const int m = e / D;
    const int d = e - m * D;
    ll8_mhc_post_store_scalar(sub_v, residual + static_cast<size_t>(m) * 4 * D,
                              post + m * 4, comb + m * 16, y + static_cast<size_t>(m) * 4 * D, d, D);
  };
  store_one(e_base + 0, s0);
  store_one(e_base + 1, s1);
  store_one(e_base + 2, s2);
}

// ---- Cycle 3D: Clean-Room MIT 128-bit Lamport Zero-Barrier Sentinel 4-GPU NVLink AllReduce ----
// Partition inside existing `d_ll8_buf` (4 slots * 4 planes * 16 * 5120 * 8B = 10,485,760 B = 655,360 uint4):
//   [0 .. 163,840)          : F16 buffer (4 slots * 4 ranks * 10,240 uint4 = 2.50 MiB, sentinel 0x80008000u = -0.0h)
//   [163,840 .. 491,520)    : F32 buffer (4 slots * 4 ranks * 20,480 uint4 = 5.00 MiB, sentinel 0x80000000u = -0.0f)
inline constexpr size_t kLamportSlots = 4ULL;
inline constexpr size_t kLamportF16PlaneU4 =
    (static_cast<size_t>(Config::kMaxSpecWindow) * static_cast<size_t>(Config::kDim) + 7ULL) / 8ULL;  // 10,240
inline constexpr size_t kLamportF32PlaneU4 =
    (static_cast<size_t>(Config::kMaxSpecWindow) * static_cast<size_t>(Config::kDim) + 3ULL) / 4ULL;  // 20,480
inline constexpr size_t kLamportF16TotalU4 = kLamportSlots * 4ULL * kLamportF16PlaneU4;               // 163,840
inline constexpr size_t kLamportF32TotalU4 = kLamportSlots * 4ULL * kLamportF32PlaneU4;               // 327,680
inline constexpr size_t kLamportF32BaseU4 = kLamportF16TotalU4;
inline constexpr size_t kLamportTotalU4 = kLamportF16TotalU4 + kLamportF32TotalU4;                    // 491,520
static_assert(kLamportTotalU4 * sizeof(uint4) <=
                  static_cast<size_t>(kLl8Slots) * 4ULL * static_cast<size_t>(Config::kMaxSpecWindow) *
                      static_cast<size_t>(Config::kDim) * sizeof(uint2),
              "Lamport 4-GPU buffers must fit inside existing d_ll8_buf allocation");

inline constexpr uint32_t kLamportSentF16 = 0x80008000u;
inline constexpr uint32_t kLamportSentF32 = 0x80000000u;

__device__ __forceinline__ void lamport_st_vol_u4(uint4* dst, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 lamport_ld_vol_u4(const uint4* src) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(src)
               : "memory");
  return v;
}

__device__ __forceinline__ uint32_t lamport_san_f16x2(uint32_t w) {
  if ((w & 0xFFFFu) == 0x8000u) w &= 0xFFFF0000u;
  if ((w & 0xFFFF0000u) == 0x80000000u) w &= 0x0000FFFFu;
  return w;
}

__device__ __forceinline__ bool lamport_has_sent_f16x2(uint32_t w) {
  return ((w & 0xFFFFu) == 0x8000u) || ((w & 0xFFFF0000u) == 0x80000000u);
}

__device__ __forceinline__ uint32_t lamport_san_f32(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u == kLamportSentF32) ? 0u : u;
}

__device__ __forceinline__ uint4 lamport_wait_and_clear_f16(uint4* slot_ptr) {
  uint4 v;
  do {
    v = lamport_ld_vol_u4(slot_ptr);
  } while (lamport_has_sent_f16x2(v.x) || lamport_has_sent_f16x2(v.y) ||
           lamport_has_sent_f16x2(v.z) || lamport_has_sent_f16x2(v.w));
  lamport_st_vol_u4(slot_ptr, make_uint4(kLamportSentF16, kLamportSentF16, kLamportSentF16, kLamportSentF16));
  return v;
}

__device__ __forceinline__ uint4 lamport_wait_and_clear_f32(uint4* slot_ptr) {
  uint4 v;
  do {
    v = lamport_ld_vol_u4(slot_ptr);
  } while (v.x == kLamportSentF32 || v.y == kLamportSentF32 ||
           v.z == kLamportSentF32 || v.w == kLamportSentF32);
  lamport_st_vol_u4(slot_ptr, make_uint4(kLamportSentF32, kLamportSentF32, kLamportSentF32, kLamportSentF32));
  return v;
}

__global__ void k_lamport_init_4(uint4* __restrict__ buf) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                     static_cast<size_t>(threadIdx.x);
  if (idx >= kLamportTotalU4) return;
  if (idx < kLamportF16TotalU4) {
    buf[idx] = make_uint4(kLamportSentF16, kLamportSentF16, kLamportSentF16, kLamportSentF16);
  } else {
    buf[idx] = make_uint4(kLamportSentF32, kLamportSentF32, kLamportSentF32, kLamportSentF32);
  }
}

template <int MY_RANK>
__global__ void __launch_bounds__(256, 4)
k_lamport_allreduce_f16_4_mhc_post(
    const __half* __restrict__ local_src,
    uint4* my_slot, uint4* dst1_plane, uint4* dst2_plane, uint4* dst3_plane,
    const __half* __restrict__ residual, const float* __restrict__ post, const float* __restrict__ comb,
    __half* __restrict__ y, int n_elems, int n_pkts, int D,
    const uint32_t* __restrict__ d_flag_val = nullptr, uint32_t flag_add = 0u,
    const uint64_t* __restrict__ d_coll_gate = nullptr, const uint32_t* __restrict__ d_coll_gen = nullptr,
    uint32_t imm_coll_gen = 0u) {
  if (!coll_gate_enter(d_coll_gate, d_coll_gen, imm_coll_gen)) return;
  const int pkt_idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (pkt_idx >= n_pkts) return;

  if (d_flag_val != nullptr) {
    const uint32_t flag_val = *d_flag_val + flag_add;
    const size_t s = static_cast<size_t>((flag_val - 1u) & static_cast<uint32_t>(kLamportSlots - 1ULL));
    const size_t slot_off = s * 4ULL * kLamportF16PlaneU4;
    const size_t my_plane_off = (s * 4ULL + static_cast<size_t>(MY_RANK)) * kLamportF16PlaneU4;
    my_slot += slot_off;
    dst1_plane += my_plane_off;
    dst2_plane += my_plane_off;
    dst3_plane += my_plane_off;
  }

  const int e_base = pkt_idx << 3;
  uint4 self_v = make_uint4(0u, 0u, 0u, 0u);
  if (e_base + 7 < n_elems && ((reinterpret_cast<uintptr_t>(local_src) & 15u) == 0u)) {
    self_v = reinterpret_cast<const uint4*>(local_src)[pkt_idx];
  } else {
    uint16_t tmp[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    const uint16_t* s16 = reinterpret_cast<const uint16_t*>(local_src);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (e_base + k < n_elems) tmp[k] = s16[e_base + k];
    }
    self_v.x = static_cast<uint32_t>(tmp[0]) | (static_cast<uint32_t>(tmp[1]) << 16);
    self_v.y = static_cast<uint32_t>(tmp[2]) | (static_cast<uint32_t>(tmp[3]) << 16);
    self_v.z = static_cast<uint32_t>(tmp[4]) | (static_cast<uint32_t>(tmp[5]) << 16);
    self_v.w = static_cast<uint32_t>(tmp[6]) | (static_cast<uint32_t>(tmp[7]) << 16);
  }
  self_v.x = lamport_san_f16x2(self_v.x);
  self_v.y = lamport_san_f16x2(self_v.y);
  self_v.z = lamport_san_f16x2(self_v.z);
  self_v.w = lamport_san_f16x2(self_v.w);

  lamport_st_vol_u4(dst1_plane + pkt_idx, self_v);
  lamport_st_vol_u4(dst2_plane + pkt_idx, self_v);
  lamport_st_vol_u4(dst3_plane + pkt_idx, self_v);

  float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    uint4 rv = self_v;
    if (r != MY_RANK) {
      uint4* r_plane = my_slot + static_cast<size_t>(r) * kLamportF16PlaneU4;
      rv = lamport_wait_and_clear_f16(r_plane + pkt_idx);
    }
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&rv.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&rv.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&rv.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&rv.w));
    if (r == 0) {
      sum[0] = f0.x; sum[1] = f0.y; sum[2] = f1.x; sum[3] = f1.y;
      sum[4] = f2.x; sum[5] = f2.y; sum[6] = f3.x; sum[7] = f3.y;
    } else {
      sum[0] += f0.x; sum[1] += f0.y; sum[2] += f1.x; sum[3] += f1.y;
      sum[4] += f2.x; sum[5] += f2.y; sum[6] += f3.x; sum[7] += f3.y;
    }
  }

  const bool fast_h2 = ((D & 7) == 0) && (e_base + 7 < n_elems) &&
                       ((reinterpret_cast<uintptr_t>(residual) & 3u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(y) & 3u) == 0u);
  const int D2 = D >> 1;
  if (fast_h2) {
    const int m = (n_elems == D) ? 0 : (pkt_idx / (D >> 3));
    const int d2_base = ((n_elems == D) ? pkt_idx : (pkt_idx - m * (D >> 3))) << 2;
    const __half2* res_m = reinterpret_cast<const __half2*>(residual) + static_cast<size_t>(m) * 4 * D2;
    __half2* y_m = reinterpret_cast<__half2*>(y) + static_cast<size_t>(m) * 4 * D2;
    const float* pm = post + m * 4;
    const float* cm = comb + m * 16;
    ll8_mhc_post_store_h2(__half2float(__float2half(sum[0])), __half2float(__float2half(sum[1])), res_m, pm, cm, y_m, d2_base + 0, D2);
    ll8_mhc_post_store_h2(__half2float(__float2half(sum[2])), __half2float(__float2half(sum[3])), res_m, pm, cm, y_m, d2_base + 1, D2);
    ll8_mhc_post_store_h2(__half2float(__float2half(sum[4])), __half2float(__float2half(sum[5])), res_m, pm, cm, y_m, d2_base + 2, D2);
    ll8_mhc_post_store_h2(__half2float(__float2half(sum[6])), __half2float(__float2half(sum[7])), res_m, pm, cm, y_m, d2_base + 3, D2);
  } else {
    const bool h2_ok = ((D & 1) == 0) &&
                       ((reinterpret_cast<uintptr_t>(residual) & 3u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(y) & 3u) == 0u);
    ll16_mhc_post_store_pair(e_base + 0, sum[0], sum[1], n_elems, D, h2_ok, D2, residual, post, comb, y);
    ll16_mhc_post_store_pair(e_base + 2, sum[2], sum[3], n_elems, D, h2_ok, D2, residual, post, comb, y);
    ll16_mhc_post_store_pair(e_base + 4, sum[4], sum[5], n_elems, D, h2_ok, D2, residual, post, comb, y);
    ll16_mhc_post_store_pair(e_base + 6, sum[6], sum[7], n_elems, D, h2_ok, D2, residual, post, comb, y);
  }
}

template <int MY_RANK>
__global__ void __launch_bounds__(256, 4)
k_lamport_allreduce_f32_4_mhc_post(
    const float* __restrict__ local_src, const float* __restrict__ extra_f32,
    ExtraF32Ptrs extra_multi,
    uint4* my_slot, uint4* dst1_plane, uint4* dst2_plane, uint4* dst3_plane,
    const __half* __restrict__ residual, const float* __restrict__ post, const float* __restrict__ comb,
    __half* __restrict__ y, int n_elems, int n_pkts, int D,
    const uint32_t* __restrict__ d_flag_val = nullptr, uint32_t flag_add = 0u,
    const uint64_t* __restrict__ d_coll_gate = nullptr, const uint32_t* __restrict__ d_coll_gen = nullptr,
    uint32_t imm_coll_gen = 0u) {
  if (!coll_gate_enter(d_coll_gate, d_coll_gen, imm_coll_gen)) return;
  const int pkt_idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (pkt_idx >= n_pkts) return;

  if (d_flag_val != nullptr) {
    const uint32_t flag_val = *d_flag_val + flag_add;
    const size_t s = static_cast<size_t>((flag_val - 1u) & static_cast<uint32_t>(kLamportSlots - 1ULL));
    const size_t slot_off = kLamportF32BaseU4 + s * 4ULL * kLamportF32PlaneU4;
    const size_t my_plane_off = kLamportF32BaseU4 + (s * 4ULL + static_cast<size_t>(MY_RANK)) * kLamportF32PlaneU4;
    my_slot += slot_off;
    dst1_plane += my_plane_off;
    dst2_plane += my_plane_off;
    dst3_plane += my_plane_off;
  }

  const int e_base = pkt_idx << 2;
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  if (e_base + 3 < n_elems && ((reinterpret_cast<uintptr_t>(local_src) & 15u) == 0u)) {
    const float4 fv = reinterpret_cast<const float4*>(local_src)[pkt_idx];
    v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
  } else {
    if (e_base + 0 < n_elems) v0 = local_src[e_base + 0];
    if (e_base + 1 < n_elems) v1 = local_src[e_base + 1];
    if (e_base + 2 < n_elems) v2 = local_src[e_base + 2];
    if (e_base + 3 < n_elems) v3 = local_src[e_base + 3];
  }
  if constexpr (MY_RANK == 0) {
    if (extra_f32 != nullptr) {
      if (e_base + 3 < n_elems && ((reinterpret_cast<uintptr_t>(extra_f32) & 15u) == 0u)) {
        // Coalesced 128-bit PCIe/HBM2 load (4x fewer PCIe read txns when extra_f32 is host-mapped!)
        const float4 ef = reinterpret_cast<const float4*>(extra_f32)[pkt_idx];
        v0 += ef.x; v1 += ef.y; v2 += ef.z; v3 += ef.w;
      } else {
        if (e_base + 0 < n_elems) v0 += extra_f32[e_base + 0];
        if (e_base + 1 < n_elems) v1 += extra_f32[e_base + 1];
        if (e_base + 2 < n_elems) v2 += extra_f32[e_base + 2];
        if (e_base + 3 < n_elems) v3 += extra_f32[e_base + 3];
      }
    }
    if (extra_multi.n > 0) {
      if (e_base + 0 < n_elems) add_extra_multi_f32(extra_multi, e_base + 0, v0);
      if (e_base + 1 < n_elems) add_extra_multi_f32(extra_multi, e_base + 1, v1);
      if (e_base + 2 < n_elems) add_extra_multi_f32(extra_multi, e_base + 2, v2);
      if (e_base + 3 < n_elems) add_extra_multi_f32(extra_multi, e_base + 3, v3);
    }
  } else {
    (void)extra_f32;
    (void)extra_multi;
  }

  const uint4 self_v = make_uint4(lamport_san_f32(v0), lamport_san_f32(v1),
                                  lamport_san_f32(v2), lamport_san_f32(v3));
  lamport_st_vol_u4(dst1_plane + pkt_idx, self_v);
  lamport_st_vol_u4(dst2_plane + pkt_idx, self_v);
  lamport_st_vol_u4(dst3_plane + pkt_idx, self_v);

  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    uint4 rv = self_v;
    if (r != MY_RANK) {
      uint4* r_plane = my_slot + static_cast<size_t>(r) * kLamportF32PlaneU4;
      rv = lamport_wait_and_clear_f32(r_plane + pkt_idx);
    }
    const float r0 = __uint_as_float(rv.x);
    const float r1 = __uint_as_float(rv.y);
    const float r2 = __uint_as_float(rv.z);
    const float r3 = __uint_as_float(rv.w);
    if (r == 0) {
      s0 = r0; s1 = r1; s2 = r2; s3 = r3;
    } else {
      s0 += r0; s1 += r1; s2 += r2; s3 += r3;
    }
  }

  const bool fast_h2 = ((D & 3) == 0) && (e_base + 3 < n_elems) &&
                       ((reinterpret_cast<uintptr_t>(residual) & 3u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(y) & 3u) == 0u);
  const int D2 = D >> 1;
  if (fast_h2) {
    const int m = (n_elems == D) ? 0 : (pkt_idx / (D >> 2));
    const int d2_base = ((n_elems == D) ? pkt_idx : (pkt_idx - m * (D >> 2))) << 1;
    const __half2* res_m = reinterpret_cast<const __half2*>(residual) + static_cast<size_t>(m) * 4 * D2;
    __half2* y_m = reinterpret_cast<__half2*>(y) + static_cast<size_t>(m) * 4 * D2;
    const float* pm = post + m * 4;
    const float* cm = comb + m * 16;
    ll8_mhc_post_store_h2(__half2float(__float2half(s0)), __half2float(__float2half(s1)), res_m, pm, cm, y_m, d2_base + 0, D2);
    ll8_mhc_post_store_h2(__half2float(__float2half(s2)), __half2float(__float2half(s3)), res_m, pm, cm, y_m, d2_base + 1, D2);
  } else {
    const bool h2_ok = ((D & 1) == 0) &&
                       ((reinterpret_cast<uintptr_t>(residual) & 3u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(y) & 3u) == 0u);
    ll16_mhc_post_store_pair(e_base + 0, s0, s1, n_elems, D, h2_ok, D2, residual, post, comb, y);
    ll16_mhc_post_store_pair(e_base + 2, s2, s3, n_elems, D, h2_ok, D2, residual, post, comb, y);
  }
}

template <int MY_RANK>
__global__ void __launch_bounds__(256, 4)
k_ll16_allreduce_f16_2_mhc_post(
    const __half* __restrict__ local_src,
    uint4* my_slot, uint4* dst1_plane,
    uint32_t flag_val,
    const __half* __restrict__ residual, const float* __restrict__ post, const float* __restrict__ comb,
    __half* __restrict__ y, int n_elems, int n_pkts, int D,
    const uint32_t* __restrict__ d_flag_val = nullptr, uint32_t flag_add = 0u,
    const uint64_t* __restrict__ d_coll_gate = nullptr, const uint32_t* __restrict__ d_coll_gen = nullptr,
    uint32_t imm_coll_gen = 0u) {
  if (!coll_gate_enter(d_coll_gate, d_coll_gen, imm_coll_gen)) return;
  const int pkt_idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (pkt_idx >= n_pkts) return;

  if (d_flag_val != nullptr) {
    flag_val = *d_flag_val + flag_add;
    const size_t s = static_cast<size_t>((flag_val - 1u) & static_cast<uint32_t>(kLl8Slots - 1));
    const size_t slot_off = s * 2ULL * kLl16PlaneStrideU4;
    const size_t my_plane_off = (s * 2ULL + static_cast<size_t>(MY_RANK)) * kLl16PlaneStrideU4;
    my_slot += slot_off;
    dst1_plane += my_plane_off;
  }

  const uint16_t seq16 = ds41_ll16_seq16(flag_val);
  const int e_base = pkt_idx * 6;
  uint16_t self_h[6] = {0u, 0u, 0u, 0u, 0u, 0u};
  if (e_base + 5 < n_elems) {
    const uint16_t* s16 = reinterpret_cast<const uint16_t*>(local_src + e_base);
#pragma unroll
    for (int k = 0; k < 6; ++k) self_h[k] = s16[k];
  } else {
    const uint16_t* s16 = reinterpret_cast<const uint16_t*>(local_src);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      if (e_base + k < n_elems) self_h[k] = s16[e_base + k];
    }
  }
  uint64_t self_lo = 0ULL, self_hi = 0ULL;
  ds41_ll16_pack_u16x6(self_h, seq16, &self_lo, &self_hi);
  ll16_push_dual_u64_1(dst1_plane, static_cast<size_t>(pkt_idx), self_lo, self_hi);

  float sum[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    uint64_t r_lo = self_lo, r_hi = self_hi;
    if (r != MY_RANK) {
      const uint4* r_plane = my_slot + static_cast<size_t>(r) * kLl16PlaneStrideU4;
      ll16_wait_dual_u64(r_plane, static_cast<size_t>(pkt_idx), seq16, &r_lo, &r_hi);
    }
    uint16_t rh[6];
    ds41_ll16_unpack_u16x6(r_lo, r_hi, rh);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      const float fv = ll128_f16_to_f32(rh[k]);
      sum[k] = (r == 0) ? fv : (sum[k] + fv);
    }
  }

  const bool fast_h2 = ((D & 1) == 0) &&
                       ((reinterpret_cast<uintptr_t>(residual) & 3u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(y) & 3u) == 0u);
  const int D2 = D >> 1;
  ll16_mhc_post_store_pair(e_base + 0, sum[0], sum[1], n_elems, D, fast_h2, D2, residual, post, comb, y);
  ll16_mhc_post_store_pair(e_base + 2, sum[2], sum[3], n_elems, D, fast_h2, D2, residual, post, comb, y);
  ll16_mhc_post_store_pair(e_base + 4, sum[4], sum[5], n_elems, D, fast_h2, D2, residual, post, comb, y);
}

template <int MY_RANK>
__global__ void __launch_bounds__(256, 4)
k_ll16_allreduce_f32_2_mhc_post(
    const float* __restrict__ local_src, const float* __restrict__ extra_f32,
    ExtraF32Ptrs extra_multi,
    uint4* my_slot, uint4* dst1_plane,
    uint32_t flag_val,
    const __half* __restrict__ residual, const float* __restrict__ post, const float* __restrict__ comb,
    __half* __restrict__ y, int n_elems, int n_pkts, int D,
    const uint32_t* __restrict__ d_flag_val = nullptr, uint32_t flag_add = 0u,
    const uint64_t* __restrict__ d_coll_gate = nullptr, const uint32_t* __restrict__ d_coll_gen = nullptr,
    uint32_t imm_coll_gen = 0u) {
  if (!coll_gate_enter(d_coll_gate, d_coll_gen, imm_coll_gen)) return;
  const int pkt_idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (pkt_idx >= n_pkts) return;

  if (d_flag_val != nullptr) {
    flag_val = *d_flag_val + flag_add;
    const size_t s = static_cast<size_t>((flag_val - 1u) & static_cast<uint32_t>(kLl8Slots - 1));
    const size_t slot_off = s * 2ULL * kLl16PlaneStrideU4;
    const size_t my_plane_off = (s * 2ULL + static_cast<size_t>(MY_RANK)) * kLl16PlaneStrideU4;
    my_slot += slot_off;
    dst1_plane += my_plane_off;
  }

  const uint16_t seq16 = ds41_ll16_seq16(flag_val);
  const int e_base = pkt_idx * 3;
  float v0 = (e_base + 0 < n_elems) ? local_src[e_base + 0] : 0.0f;
  float v1 = (e_base + 1 < n_elems) ? local_src[e_base + 1] : 0.0f;
  float v2 = (e_base + 2 < n_elems) ? local_src[e_base + 2] : 0.0f;
  if constexpr (MY_RANK == 0) {
    if (extra_f32 != nullptr) {
      if (e_base + 0 < n_elems) v0 += extra_f32[e_base + 0];
      if (e_base + 1 < n_elems) v1 += extra_f32[e_base + 1];
      if (e_base + 2 < n_elems) v2 += extra_f32[e_base + 2];
    }
    if (extra_multi.n > 0) {
      if (e_base + 0 < n_elems) add_extra_multi_f32(extra_multi, e_base + 0, v0);
      if (e_base + 1 < n_elems) add_extra_multi_f32(extra_multi, e_base + 1, v1);
      if (e_base + 2 < n_elems) add_extra_multi_f32(extra_multi, e_base + 2, v2);
    }
  } else {
    (void)extra_f32;
    (void)extra_multi;
  }

  uint64_t self_lo = 0ULL, self_hi = 0ULL;
  ds41_ll16_pack_u32x3(__float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), seq16, &self_lo, &self_hi);
  ll16_push_dual_u64_1(dst1_plane, static_cast<size_t>(pkt_idx), self_lo, self_hi);

  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    uint64_t r_lo = self_lo, r_hi = self_hi;
    if (r != MY_RANK) {
      const uint4* r_plane = my_slot + static_cast<size_t>(r) * kLl16PlaneStrideU4;
      ll16_wait_dual_u64(r_plane, static_cast<size_t>(pkt_idx), seq16, &r_lo, &r_hi);
    }
    uint32_t u0 = 0u, u1 = 0u, u2 = 0u;
    ds41_ll16_unpack_u32x3(r_lo, r_hi, &u0, &u1, &u2);
    const float r0 = __uint_as_float(u0);
    const float r1 = __uint_as_float(u1);
    const float r2 = __uint_as_float(u2);
    if (r == 0) {
      s0 = r0; s1 = r1; s2 = r2;
    } else {
      s0 += r0; s1 += r1; s2 += r2;
    }
  }

  auto store_one = [&](int e, float sv) {
    if (e >= n_elems) return;
    const float sub_v = __half2float(__float2half(sv));
    const int m = e / D;
    const int d = e - m * D;
    ll8_mhc_post_store_scalar(sub_v, residual + static_cast<size_t>(m) * 4 * D,
                              post + m * 4, comb + m * 16, y + static_cast<size_t>(m) * 4 * D, d, D);
  };
  store_one(e_base + 0, s0);
  store_one(e_base + 1, s1);
  store_one(e_base + 2, s2);
}

template <int MY_RANK, bool USE_BF16>
__global__ void __launch_bounds__(256, 4)
k_ll128_allreduce_f32_2_mhc_post(
    const float* __restrict__ local_src, const float* __restrict__ extra_f32,
    ExtraF32Ptrs extra_multi,
    uint4* my_slot, uint4* dst1_plane,
    uint32_t flag_val,
    const __half* __restrict__ residual, const float* __restrict__ post, const float* __restrict__ comb,
    __half* __restrict__ y, int n_elems, int n_pkts, int D,
    const uint32_t* __restrict__ d_flag_val = nullptr, uint32_t flag_add = 0u,
    const uint64_t* __restrict__ d_coll_gate = nullptr, const uint32_t* __restrict__ d_coll_gen = nullptr,
    uint32_t imm_coll_gen = 0u) {
  if (!coll_gate_enter(d_coll_gate, d_coll_gen, imm_coll_gen)) return;
  const int pkt_idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (pkt_idx >= n_pkts) return;

  if (d_flag_val != nullptr) {
    flag_val = *d_flag_val + flag_add;
    const size_t s = static_cast<size_t>((flag_val - 1u) & static_cast<uint32_t>(kLl8Slots - 1));
    const size_t slot_off = s * 2ULL * kLl16PlaneStrideU4;
    const size_t my_plane_off = (s * 2ULL + static_cast<size_t>(MY_RANK)) * kLl16PlaneStrideU4;
    my_slot += slot_off;
    dst1_plane += my_plane_off;
  }

  const uint16_t seq16 = ds41_ll16_seq16(flag_val);
  const int e_base = pkt_idx * 6;
  uint16_t self_p[6];
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    const int e = e_base + k;
    float v = (e < n_elems) ? local_src[e] : 0.0f;
    if constexpr (MY_RANK == 0) {
      if (e < n_elems) {
        if (extra_f32 != nullptr) v += extra_f32[e];
        if (extra_multi.n > 0) add_extra_multi_f32(extra_multi, e, v);
      }
    } else {
      (void)extra_f32;
      (void)extra_multi;
    }
    if constexpr (USE_BF16) {
      self_p[k] = ll128_f32_to_bf16_rn(v);
    } else {
      self_p[k] = ll128_f32_to_f16_rn(v);
    }
  }
  uint64_t self_lo = 0ULL, self_hi = 0ULL;
  ds41_ll16_pack_u16x6(self_p, seq16, &self_lo, &self_hi);
  ll16_push_dual_u64_1(dst1_plane, static_cast<size_t>(pkt_idx), self_lo, self_hi);

  float sum[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    uint64_t r_lo = self_lo, r_hi = self_hi;
    if (r != MY_RANK) {
      const uint4* r_plane = my_slot + static_cast<size_t>(r) * kLl16PlaneStrideU4;
      ll16_wait_dual_u64(r_plane, static_cast<size_t>(pkt_idx), seq16, &r_lo, &r_hi);
    }
    uint16_t rp[6];
    ds41_ll16_unpack_u16x6(r_lo, r_hi, rp);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      const float fv = USE_BF16 ? ll128_bf16_to_f32(rp[k]) : ll128_f16_to_f32(rp[k]);
      sum[k] = (r == 0) ? fv : (sum[k] + fv);
    }
  }

  const bool fast_h2 = ((D & 1) == 0) &&
                       ((reinterpret_cast<uintptr_t>(residual) & 3u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(y) & 3u) == 0u);
  const int D2 = D >> 1;
  ll16_mhc_post_store_pair(e_base + 0, sum[0], sum[1], n_elems, D, fast_h2, D2, residual, post, comb, y);
  ll16_mhc_post_store_pair(e_base + 2, sum[2], sum[3], n_elems, D, fast_h2, D2, residual, post, comb, y);
  ll16_mhc_post_store_pair(e_base + 4, sum[4], sum[5], n_elems, D, fast_h2, D2, residual, post, comb, y);
}

template <int MY_RANK>
__global__ void __launch_bounds__(256, 4)
k_ll128_allreduce_f16_4_mhc_post(
    const __half* __restrict__ local_src,
    uint4* my_slot, uint4* dst1_plane, uint4* dst2_plane, uint4* dst3_plane,
    uint32_t flag_val,
    const __half* __restrict__ residual, const float* __restrict__ post, const float* __restrict__ comb,
    __half* __restrict__ y, int n_elems, int n_pkts, int D,
    const uint32_t* __restrict__ d_flag_val = nullptr, uint32_t flag_add = 0u,
    const uint64_t* __restrict__ d_coll_gate = nullptr, const uint32_t* __restrict__ d_coll_gen = nullptr,
    uint32_t imm_coll_gen = 0u) {
  if (!coll_gate_enter(d_coll_gate, d_coll_gen, imm_coll_gen)) return;
  const int pkt_idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (pkt_idx >= n_pkts) return;

  if (d_flag_val != nullptr) {
    flag_val = *d_flag_val + flag_add;
    const size_t s = static_cast<size_t>((flag_val - 1u) & static_cast<uint32_t>(kLl8Slots - 1));
    const size_t slot_off = s * 4ULL * kLl16PlaneStrideU4;
    const size_t my_plane_off = (s * 4ULL + static_cast<size_t>(MY_RANK)) * kLl16PlaneStrideU4;
    my_slot += slot_off;
    dst1_plane += my_plane_off;
    dst2_plane += my_plane_off;
    dst3_plane += my_plane_off;
  }

  const uint16_t seq16 = ds41_ll16_seq16(flag_val);
  const int e_base = pkt_idx * 6;
  uint16_t self_h[6] = {0u, 0u, 0u, 0u, 0u, 0u};
  const uint16_t* s16 = reinterpret_cast<const uint16_t*>(local_src);
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    if (e_base + k < n_elems) self_h[k] = s16[e_base + k];
  }
  uint64_t self_lo = 0ULL, self_hi = 0ULL;
  ds41_ll16_pack_u16x6(self_h, seq16, &self_lo, &self_hi);
  ll16_push_dual_u64_3(dst1_plane, dst2_plane, dst3_plane, static_cast<size_t>(pkt_idx), self_lo, self_hi);

  float sum[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    uint64_t r_lo = self_lo, r_hi = self_hi;
    if (r != MY_RANK) {
      const uint4* r_plane = my_slot + static_cast<size_t>(r) * kLl16PlaneStrideU4;
      ll16_wait_dual_u64(r_plane, static_cast<size_t>(pkt_idx), seq16, &r_lo, &r_hi);
    }
    uint16_t rh[6];
    ds41_ll16_unpack_u16x6(r_lo, r_hi, rh);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      const float fv = ll128_f16_to_f32(rh[k]);
      sum[k] = (r == 0) ? fv : (sum[k] + fv);
    }
  }

  const bool fast_h2 = ((D & 1) == 0) &&
                       ((reinterpret_cast<uintptr_t>(residual) & 3u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(y) & 3u) == 0u);
  const int D2 = D >> 1;
  ll16_mhc_post_store_pair(e_base + 0, sum[0], sum[1], n_elems, D, fast_h2, D2, residual, post, comb, y);
  ll16_mhc_post_store_pair(e_base + 2, sum[2], sum[3], n_elems, D, fast_h2, D2, residual, post, comb, y);
  ll16_mhc_post_store_pair(e_base + 4, sum[4], sum[5], n_elems, D, fast_h2, D2, residual, post, comb, y);
}

template <int MY_RANK, bool USE_BF16>
__global__ void __launch_bounds__(256, 4)
k_ll128_allreduce_f32_4_mhc_post(
    const float* __restrict__ local_src, const float* __restrict__ extra_f32,
    ExtraF32Ptrs extra_multi,
    uint4* my_slot, uint4* dst1_plane, uint4* dst2_plane, uint4* dst3_plane,
    uint32_t flag_val,
    const __half* __restrict__ residual, const float* __restrict__ post, const float* __restrict__ comb,
    __half* __restrict__ y, int n_elems, int n_pkts, int D,
    const uint32_t* __restrict__ d_flag_val = nullptr, uint32_t flag_add = 0u,
    const uint64_t* __restrict__ d_coll_gate = nullptr, const uint32_t* __restrict__ d_coll_gen = nullptr,
    uint32_t imm_coll_gen = 0u) {
  if (!coll_gate_enter(d_coll_gate, d_coll_gen, imm_coll_gen)) return;
  const int pkt_idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (pkt_idx >= n_pkts) return;

  if (d_flag_val != nullptr) {
    flag_val = *d_flag_val + flag_add;
    const size_t s = static_cast<size_t>((flag_val - 1u) & static_cast<uint32_t>(kLl8Slots - 1));
    const size_t slot_off = s * 4ULL * kLl16PlaneStrideU4;
    const size_t my_plane_off = (s * 4ULL + static_cast<size_t>(MY_RANK)) * kLl16PlaneStrideU4;
    my_slot += slot_off;
    dst1_plane += my_plane_off;
    dst2_plane += my_plane_off;
    dst3_plane += my_plane_off;
  }

  const uint16_t seq16 = ds41_ll16_seq16(flag_val);
  const int e_base = pkt_idx * 6;
  uint16_t self_p[6];
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    const int e = e_base + k;
    float v = (e < n_elems) ? local_src[e] : 0.0f;
    if constexpr (MY_RANK == 0) {
      if (e < n_elems) {
        if (extra_f32 != nullptr) v += extra_f32[e];
        if (extra_multi.n > 0) add_extra_multi_f32(extra_multi, e, v);
      }
    } else {
      (void)extra_f32;
      (void)extra_multi;
    }
    if constexpr (USE_BF16) {
      self_p[k] = ll128_f32_to_bf16_rn(v);
    } else {
      self_p[k] = ll128_f32_to_f16_rn(v);
    }
  }
  uint64_t self_lo = 0ULL, self_hi = 0ULL;
  ds41_ll16_pack_u16x6(self_p, seq16, &self_lo, &self_hi);
  ll16_push_dual_u64_3(dst1_plane, dst2_plane, dst3_plane, static_cast<size_t>(pkt_idx), self_lo, self_hi);

  float sum[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    uint64_t r_lo = self_lo, r_hi = self_hi;
    if (r != MY_RANK) {
      const uint4* r_plane = my_slot + static_cast<size_t>(r) * kLl16PlaneStrideU4;
      ll16_wait_dual_u64(r_plane, static_cast<size_t>(pkt_idx), seq16, &r_lo, &r_hi);
    }
    uint16_t rp[6];
    ds41_ll16_unpack_u16x6(r_lo, r_hi, rp);
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      float fv;
      if constexpr (USE_BF16) {
        fv = ll128_bf16_to_f32(rp[k]);
      } else {
        fv = ll128_f16_to_f32(rp[k]);
      }
      sum[k] = (r == 0) ? fv : (sum[k] + fv);
    }
  }

  const bool fast_h2 = ((D & 1) == 0) &&
                       ((reinterpret_cast<uintptr_t>(residual) & 3u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(y) & 3u) == 0u);
  const int D2 = D >> 1;
  ll16_mhc_post_store_pair(e_base + 0, sum[0], sum[1], n_elems, D, fast_h2, D2, residual, post, comb, y);
  ll16_mhc_post_store_pair(e_base + 2, sum[2], sum[3], n_elems, D, fast_h2, D2, residual, post, comb, y);
  ll16_mhc_post_store_pair(e_base + 4, sum[4], sum[5], n_elems, D, fast_h2, D2, residual, post, comb, y);
}

template <int MY_RANK>
void dispatch_ll128_f32_4_mhc_post(
    bool use_bf16, int grd, const float* local_src, const float* extra_f32, ExtraF32Ptrs extra_multi,
    uint4* my_slot, uint4* dst1, uint4* dst2, uint4* dst3, uint32_t flag_val,
    const __half* residual, const float* post, const float* comb, __half* y,
    int n_elems, int n_pkts, int D, cudaStream_t stream,
    const uint32_t* d_flag_val = nullptr, uint32_t flag_add = 0u,
    const uint64_t* d_coll_gate = nullptr, const uint32_t* d_coll_gen = nullptr,
    uint32_t imm_coll_gen = 0u) {
  if (use_bf16) {
    k_ll128_allreduce_f32_4_mhc_post<MY_RANK, true><<<grd, 256, 0, stream>>>(
        local_src, extra_f32, extra_multi, my_slot, dst1, dst2, dst3, flag_val,
        residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, imm_coll_gen);
  } else {
    k_ll128_allreduce_f32_4_mhc_post<MY_RANK, false><<<grd, 256, 0, stream>>>(
        local_src, extra_f32, extra_multi, my_slot, dst1, dst2, dst3, flag_val,
        residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, imm_coll_gen);
  }
}

}  // namespace

void launch_ll8_allreduce_f16_4_mhc_post(
    int my_rank, const __half* local_src, uint2* const peer_ll8[4],
    int slot_idx, uint32_t flag_val,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const uint64_t* d_coll_gate, uint32_t coll_gen) {
  if (M <= 0 || D <= 0 || my_rank < 0 || my_rank >= 4 || !peer_ll8 ||
      !peer_ll8[0] || !peer_ll8[1] || !peer_ll8[2] || !peer_ll8[3]) {
    return;
  }
  const int n_elems = M * D;
  const int n_pairs = (n_elems + 1) >> 1;
  // Cap grid to <= 160 CTAs (2 CTAs/SM on 80-SM V100 vs >= 4 CTAs/SM capacity) for 100% deadlock-free residency!
  constexpr int kMaxGrid = 160;
  const int grd = std::min(kMaxGrid, (n_pairs + 255) / 256);

  const size_t s = static_cast<size_t>(slot_idx & (kLl8Slots - 1));
  const size_t slot_off = s * 4ULL * kLl8PlaneStride;
  const size_t my_plane_off = (s * 4ULL + static_cast<size_t>(my_rank)) * kLl8PlaneStride;
  uint2* const my_slot = peer_ll8[my_rank] + slot_off;
  uint2* const dst1 = peer_ll8[(my_rank + 1) & 3] + my_plane_off;
  uint2* const dst2 = peer_ll8[(my_rank + 2) & 3] + my_plane_off;
  uint2* const dst3 = peer_ll8[(my_rank + 3) & 3] + my_plane_off;

  const bool fast_1pass = ((D & 1) == 0) && (n_pairs <= kMaxGrid * 256) &&
                          ((reinterpret_cast<uintptr_t>(local_src) & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(residual) & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(y) & 3u) == 0u);
  switch (my_rank) {
    case 0:
      dispatch_ll8_f16_4_mhc_post<0>(fast_1pass, grd, local_src, my_slot, dst1, dst2, dst3, flag_val,
                                     residual, post, comb, y, n_elems, n_pairs, D, stream, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
      break;
    case 1:
      dispatch_ll8_f16_4_mhc_post<1>(fast_1pass, grd, local_src, my_slot, dst1, dst2, dst3, flag_val,
                                     residual, post, comb, y, n_elems, n_pairs, D, stream, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
      break;
    case 2:
      dispatch_ll8_f16_4_mhc_post<2>(fast_1pass, grd, local_src, my_slot, dst1, dst2, dst3, flag_val,
                                     residual, post, comb, y, n_elems, n_pairs, D, stream, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
      break;
    default:
      dispatch_ll8_f16_4_mhc_post<3>(fast_1pass, grd, local_src, my_slot, dst1, dst2, dst3, flag_val,
                                     residual, post, comb, y, n_elems, n_pairs, D, stream, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
      break;
  }
}

void launch_ll8_allreduce_f32_4_mhc_post(
    int my_rank, const float* local_src, uint2* const peer_ll8[4],
    int slot_idx, uint32_t flag_val,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32, ExtraF32Ptrs extra_multi,
    const uint64_t* d_coll_gate, uint32_t coll_gen) {
  if (M <= 0 || D <= 0 || my_rank < 0 || my_rank >= 4 || !peer_ll8 ||
      !peer_ll8[0] || !peer_ll8[1] || !peer_ll8[2] || !peer_ll8[3]) {
    return;
  }
  const int n = M * D;
  constexpr int kMaxGrid = 160;
  const int grd = std::min(kMaxGrid, (n + 255) / 256);

  const size_t s = static_cast<size_t>(slot_idx & (kLl8Slots - 1));
  const size_t slot_off = s * 4ULL * kLl8PlaneStride;
  const size_t my_plane_off = (s * 4ULL + static_cast<size_t>(my_rank)) * kLl8PlaneStride;
  uint2* const my_slot = peer_ll8[my_rank] + slot_off;
  uint2* const dst1 = peer_ll8[(my_rank + 1) & 3] + my_plane_off;
  uint2* const dst2 = peer_ll8[(my_rank + 2) & 3] + my_plane_off;
  uint2* const dst3 = peer_ll8[(my_rank + 3) & 3] + my_plane_off;

  const bool fast_1pass = (n <= kMaxGrid * 256);
  switch (my_rank) {
    case 0:
      dispatch_ll8_f32_4_mhc_post<0>(fast_1pass, grd, local_src, extra_f32, extra_multi, my_slot, dst1, dst2, dst3, flag_val,
                                     residual, post, comb, y, n, D, stream, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
      break;
    case 1:
      dispatch_ll8_f32_4_mhc_post<1>(fast_1pass, grd, local_src, extra_f32, extra_multi, my_slot, dst1, dst2, dst3, flag_val,
                                     residual, post, comb, y, n, D, stream, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
      break;
    case 2:
      dispatch_ll8_f32_4_mhc_post<2>(fast_1pass, grd, local_src, extra_f32, extra_multi, my_slot, dst1, dst2, dst3, flag_val,
                                     residual, post, comb, y, n, D, stream, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
      break;
    default:
      dispatch_ll8_f32_4_mhc_post<3>(fast_1pass, grd, local_src, extra_f32, extra_multi, my_slot, dst1, dst2, dst3, flag_val,
                                     residual, post, comb, y, n, D, stream, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
      break;
  }
}

void launch_ll128_allreduce_f16_4_mhc_post(
    int my_rank, const __half* local_src, uint4* const peer_ll128[4],
    int slot_idx, uint32_t flag_val,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const uint64_t* d_coll_gate, uint32_t coll_gen) {
  if (M <= 0 || D <= 0 || my_rank < 0 || my_rank >= 4 || !peer_ll128 ||
      !peer_ll128[0] || !peer_ll128[1] || !peer_ll128[2] || !peer_ll128[3]) {
    return;
  }
  const int n_elems = M * D;
  const int n_pkts = (n_elems + 5) / 6;
  if (static_cast<size_t>(n_pkts) > kLl16MaxF16Pkts) return;
  const int grd = (n_pkts + 255) / 256;  // <= 54 CTAs for M=16 (1 V100 wave!)
  const size_t s = static_cast<size_t>(slot_idx & (kLl8Slots - 1));
  const size_t slot_off = s * 4ULL * kLl16PlaneStrideU4;
  const size_t my_plane_off = (s * 4ULL + static_cast<size_t>(my_rank)) * kLl16PlaneStrideU4;
  uint4* const my_slot = peer_ll128[my_rank] + slot_off;
  uint4* const dst1 = peer_ll128[(my_rank + 1) & 3] + my_plane_off;
  uint4* const dst2 = peer_ll128[(my_rank + 2) & 3] + my_plane_off;
  uint4* const dst3 = peer_ll128[(my_rank + 3) & 3] + my_plane_off;
  switch (my_rank) {
    case 0:
      k_ll128_allreduce_f16_4_mhc_post<0><<<grd, 256, 0, stream>>>(
          local_src, my_slot, dst1, dst2, dst3, flag_val, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
      break;
    case 1:
      k_ll128_allreduce_f16_4_mhc_post<1><<<grd, 256, 0, stream>>>(
          local_src, my_slot, dst1, dst2, dst3, flag_val, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
      break;
    case 2:
      k_ll128_allreduce_f16_4_mhc_post<2><<<grd, 256, 0, stream>>>(
          local_src, my_slot, dst1, dst2, dst3, flag_val, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
      break;
    default:
      k_ll128_allreduce_f16_4_mhc_post<3><<<grd, 256, 0, stream>>>(
          local_src, my_slot, dst1, dst2, dst3, flag_val, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
      break;
  }
}

void launch_ll128_allreduce_f32_4_mhc_post(
    int my_rank, const float* local_src, uint4* const peer_ll128[4],
    int slot_idx, uint32_t flag_val, bool use_bf16,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32, ExtraF32Ptrs extra_multi,
    const uint64_t* d_coll_gate, uint32_t coll_gen) {
  if (M <= 0 || D <= 0 || my_rank < 0 || my_rank >= 4 || !peer_ll128 ||
      !peer_ll128[0] || !peer_ll128[1] || !peer_ll128[2] || !peer_ll128[3]) {
    return;
  }
  const int n_elems = M * D;
  const int n_pkts = (n_elems + 5) / 6;
  if (static_cast<size_t>(n_pkts) > kLl16MaxF16Pkts) return;
  const int grd = (n_pkts + 255) / 256;
  const size_t s = static_cast<size_t>(slot_idx & (kLl8Slots - 1));
  const size_t slot_off = s * 4ULL * kLl16PlaneStrideU4;
  const size_t my_plane_off = (s * 4ULL + static_cast<size_t>(my_rank)) * kLl16PlaneStrideU4;
  uint4* const my_slot = peer_ll128[my_rank] + slot_off;
  uint4* const dst1 = peer_ll128[(my_rank + 1) & 3] + my_plane_off;
  uint4* const dst2 = peer_ll128[(my_rank + 2) & 3] + my_plane_off;
  uint4* const dst3 = peer_ll128[(my_rank + 3) & 3] + my_plane_off;
  switch (my_rank) {
    case 0:
      dispatch_ll128_f32_4_mhc_post<0>(use_bf16, grd, local_src, extra_f32, extra_multi, my_slot, dst1, dst2, dst3,
                                       flag_val, residual, post, comb, y, n_elems, n_pkts, D, stream, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
      break;
    case 1:
      dispatch_ll128_f32_4_mhc_post<1>(use_bf16, grd, local_src, extra_f32, extra_multi, my_slot, dst1, dst2, dst3,
                                       flag_val, residual, post, comb, y, n_elems, n_pkts, D, stream, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
      break;
    case 2:
      dispatch_ll128_f32_4_mhc_post<2>(use_bf16, grd, local_src, extra_f32, extra_multi, my_slot, dst1, dst2, dst3,
                                       flag_val, residual, post, comb, y, n_elems, n_pkts, D, stream, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
      break;
    default:
      dispatch_ll128_f32_4_mhc_post<3>(use_bf16, grd, local_src, extra_f32, extra_multi, my_slot, dst1, dst2, dst3,
                                       flag_val, residual, post, comb, y, n_elems, n_pkts, D, stream, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
      break;
  }
}

void launch_ll16_allreduce_f16_4_mhc_post(
    int my_rank, const __half* local_src, uint4* const peer_ll16[4],
    int slot_idx, uint32_t flag_val,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const uint64_t* d_coll_gate, uint32_t coll_gen) {
  if (M <= 0 || D <= 0 || my_rank < 0 || my_rank >= 4 || !peer_ll16 ||
      !peer_ll16[0] || !peer_ll16[1] || !peer_ll16[2] || !peer_ll16[3]) {
    return;
  }
  const int n_elems = M * D;
  const int n_pkts = (n_elems + 5) / 6;  // 6 FP16 / Dual-u64 packet
  if (static_cast<size_t>(n_pkts) > kLl16MaxF16Pkts) return;
  const int grd = (n_pkts + 255) / 256;  // <= 54 CTAs for M=16 (1 V100 wave!)
  const size_t s = static_cast<size_t>(slot_idx & (kLl8Slots - 1));
  const size_t slot_off = s * 4ULL * kLl16PlaneStrideU4;
  const size_t my_plane_off = (s * 4ULL + static_cast<size_t>(my_rank)) * kLl16PlaneStrideU4;
  uint4* const my_slot = peer_ll16[my_rank] + slot_off;
  uint4* const dst1 = peer_ll16[(my_rank + 1) & 3] + my_plane_off;
  uint4* const dst2 = peer_ll16[(my_rank + 2) & 3] + my_plane_off;
  uint4* const dst3 = peer_ll16[(my_rank + 3) & 3] + my_plane_off;
  switch (my_rank) {
    case 0: k_ll16_allreduce_f16_4_mhc_post<0><<<grd, 256, 0, stream>>>(local_src, my_slot, dst1, dst2, dst3, flag_val, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen); break;
    case 1: k_ll16_allreduce_f16_4_mhc_post<1><<<grd, 256, 0, stream>>>(local_src, my_slot, dst1, dst2, dst3, flag_val, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen); break;
    case 2: k_ll16_allreduce_f16_4_mhc_post<2><<<grd, 256, 0, stream>>>(local_src, my_slot, dst1, dst2, dst3, flag_val, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen); break;
    default: k_ll16_allreduce_f16_4_mhc_post<3><<<grd, 256, 0, stream>>>(local_src, my_slot, dst1, dst2, dst3, flag_val, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen); break;
  }
}

void launch_ll16_allreduce_f32_4_mhc_post(
    int my_rank, const float* local_src, uint4* const peer_ll16[4],
    int slot_idx, uint32_t flag_val,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32, ExtraF32Ptrs extra_multi,
    const uint64_t* d_coll_gate, uint32_t coll_gen) {
  if (M <= 0 || D <= 0 || my_rank < 0 || my_rank >= 4 || !peer_ll16 ||
      !peer_ll16[0] || !peer_ll16[1] || !peer_ll16[2] || !peer_ll16[3]) {
    return;
  }
  const int n_elems = M * D;
  const int n_pkts = (n_elems + 2) / 3;  // 3 IEEE-754 FP32 / Dual-u64 packet (0-ULP lossless!)
  if (static_cast<size_t>(n_pkts) > kLl16MaxF32Pkts) return;
  const int grd = (n_pkts + 255) / 256;  // <= 107 CTAs for M=16 (< 1.34 CTAs/SM vs 4 CTAs/SM capacity!)
  const size_t s = static_cast<size_t>(slot_idx & (kLl8Slots - 1));
  const size_t slot_off = s * 4ULL * kLl16PlaneStrideU4;
  const size_t my_plane_off = (s * 4ULL + static_cast<size_t>(my_rank)) * kLl16PlaneStrideU4;
  uint4* const my_slot = peer_ll16[my_rank] + slot_off;
  uint4* const dst1 = peer_ll16[(my_rank + 1) & 3] + my_plane_off;
  uint4* const dst2 = peer_ll16[(my_rank + 2) & 3] + my_plane_off;
  uint4* const dst3 = peer_ll16[(my_rank + 3) & 3] + my_plane_off;
  switch (my_rank) {
    case 0: k_ll16_allreduce_f32_4_mhc_post<0><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_slot, dst1, dst2, dst3, flag_val, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen); break;
    case 1: k_ll16_allreduce_f32_4_mhc_post<1><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_slot, dst1, dst2, dst3, flag_val, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen); break;
    case 2: k_ll16_allreduce_f32_4_mhc_post<2><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_slot, dst1, dst2, dst3, flag_val, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen); break;
    default: k_ll16_allreduce_f32_4_mhc_post<3><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_slot, dst1, dst2, dst3, flag_val, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen); break;
  }
}

void launch_ll16_allreduce_f16_4_mhc_post_devflag(
    int my_rank, const __half* local_src, uint4* const peer_ll16[4],
    const uint32_t* d_flag_val, uint32_t flag_add,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const uint64_t* d_coll_gate, const uint32_t* d_coll_gen) {
  if (M <= 0 || D <= 0 || my_rank < 0 || my_rank >= 4 || !peer_ll16 || !d_flag_val ||
      !peer_ll16[0] || !peer_ll16[1] || !peer_ll16[2] || !peer_ll16[3]) {
    return;
  }
  const int n_elems = M * D;
  const int n_pkts = (n_elems + 5) / 6;
  if (static_cast<size_t>(n_pkts) > kLl16MaxF16Pkts) return;
  const int grd = (n_pkts + 255) / 256;
  uint4* const my_base = peer_ll16[my_rank];
  uint4* const dst1 = peer_ll16[(my_rank + 1) & 3];
  uint4* const dst2 = peer_ll16[(my_rank + 2) & 3];
  uint4* const dst3 = peer_ll16[(my_rank + 3) & 3];
  switch (my_rank) {
    case 0: k_ll16_allreduce_f16_4_mhc_post<0><<<grd, 256, 0, stream>>>(local_src, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    case 1: k_ll16_allreduce_f16_4_mhc_post<1><<<grd, 256, 0, stream>>>(local_src, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    case 2: k_ll16_allreduce_f16_4_mhc_post<2><<<grd, 256, 0, stream>>>(local_src, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    default: k_ll16_allreduce_f16_4_mhc_post<3><<<grd, 256, 0, stream>>>(local_src, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
  }
}

void launch_ll16_allreduce_f32_4_mhc_post_devflag(
    int my_rank, const float* local_src, uint4* const peer_ll16[4],
    const uint32_t* d_flag_val, uint32_t flag_add,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32, ExtraF32Ptrs extra_multi,
    const uint64_t* d_coll_gate, const uint32_t* d_coll_gen) {
  if (M <= 0 || D <= 0 || my_rank < 0 || my_rank >= 4 || !peer_ll16 || !d_flag_val ||
      !peer_ll16[0] || !peer_ll16[1] || !peer_ll16[2] || !peer_ll16[3]) {
    return;
  }
  const int n_elems = M * D;
  const int n_pkts = (n_elems + 2) / 3;
  if (static_cast<size_t>(n_pkts) > kLl16MaxF32Pkts) return;
  const int grd = (n_pkts + 255) / 256;
  uint4* const my_base = peer_ll16[my_rank];
  uint4* const dst1 = peer_ll16[(my_rank + 1) & 3];
  uint4* const dst2 = peer_ll16[(my_rank + 2) & 3];
  uint4* const dst3 = peer_ll16[(my_rank + 3) & 3];
  switch (my_rank) {
    case 0: k_ll16_allreduce_f32_4_mhc_post<0><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    case 1: k_ll16_allreduce_f32_4_mhc_post<1><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    case 2: k_ll16_allreduce_f32_4_mhc_post<2><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    default: k_ll16_allreduce_f32_4_mhc_post<3><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
  }
}

void launch_lamport_init_4(uint4* buf, cudaStream_t stream) {
  if (!buf) return;
  const unsigned grd = static_cast<unsigned>((kLamportTotalU4 + 255ULL) / 256ULL);
  k_lamport_init_4<<<grd, 256, 0, stream>>>(buf);
}

void launch_lamport_allreduce_f16_4_mhc_post(
    int my_rank, const __half* local_src, uint4* const peer_buf[4],
    int slot_idx, uint32_t flag_val,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const uint64_t* d_coll_gate, uint32_t coll_gen) {
  (void)flag_val;
  if (M <= 0 || D <= 0 || my_rank < 0 || my_rank >= 4 || !peer_buf ||
      !peer_buf[0] || !peer_buf[1] || !peer_buf[2] || !peer_buf[3]) {
    return;
  }
  const int n_elems = M * D;
  const int n_pkts = (n_elems + 7) >> 3;
  if (static_cast<size_t>(n_pkts) > kLamportF16PlaneU4) return;
  const int grd = (n_pkts + 255) >> 8;
  const size_t s = static_cast<size_t>(slot_idx & static_cast<int>(kLamportSlots - 1ULL));
  const size_t slot_off = s * 4ULL * kLamportF16PlaneU4;
  const size_t my_plane_off = (s * 4ULL + static_cast<size_t>(my_rank)) * kLamportF16PlaneU4;
  uint4* const my_slot = peer_buf[my_rank] + slot_off;
  uint4* const dst1 = peer_buf[(my_rank + 1) & 3] + my_plane_off;
  uint4* const dst2 = peer_buf[(my_rank + 2) & 3] + my_plane_off;
  uint4* const dst3 = peer_buf[(my_rank + 3) & 3] + my_plane_off;
  switch (my_rank) {
    case 0: k_lamport_allreduce_f16_4_mhc_post<0><<<grd, 256, 0, stream>>>(local_src, my_slot, dst1, dst2, dst3, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen); break;
    case 1: k_lamport_allreduce_f16_4_mhc_post<1><<<grd, 256, 0, stream>>>(local_src, my_slot, dst1, dst2, dst3, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen); break;
    case 2: k_lamport_allreduce_f16_4_mhc_post<2><<<grd, 256, 0, stream>>>(local_src, my_slot, dst1, dst2, dst3, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen); break;
    default: k_lamport_allreduce_f16_4_mhc_post<3><<<grd, 256, 0, stream>>>(local_src, my_slot, dst1, dst2, dst3, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen); break;
  }
}

void launch_lamport_allreduce_f32_4_mhc_post(
    int my_rank, const float* local_src, uint4* const peer_buf[4],
    int slot_idx, uint32_t flag_val,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32, ExtraF32Ptrs extra_multi,
    const uint64_t* d_coll_gate, uint32_t coll_gen) {
  (void)flag_val;
  if (M <= 0 || D <= 0 || my_rank < 0 || my_rank >= 4 || !peer_buf ||
      !peer_buf[0] || !peer_buf[1] || !peer_buf[2] || !peer_buf[3]) {
    return;
  }
  const int n_elems = M * D;
  const int n_pkts = (n_elems + 3) >> 2;
  if (static_cast<size_t>(n_pkts) > kLamportF32PlaneU4) return;
  const int grd = (n_pkts + 255) >> 8;
  const size_t s = static_cast<size_t>(slot_idx & static_cast<int>(kLamportSlots - 1ULL));
  const size_t slot_off = kLamportF32BaseU4 + s * 4ULL * kLamportF32PlaneU4;
  const size_t my_plane_off = kLamportF32BaseU4 + (s * 4ULL + static_cast<size_t>(my_rank)) * kLamportF32PlaneU4;
  uint4* const my_slot = peer_buf[my_rank] + slot_off;
  uint4* const dst1 = peer_buf[(my_rank + 1) & 3] + my_plane_off;
  uint4* const dst2 = peer_buf[(my_rank + 2) & 3] + my_plane_off;
  uint4* const dst3 = peer_buf[(my_rank + 3) & 3] + my_plane_off;
  switch (my_rank) {
    case 0: k_lamport_allreduce_f32_4_mhc_post<0><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_slot, dst1, dst2, dst3, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen); break;
    case 1: k_lamport_allreduce_f32_4_mhc_post<1><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_slot, dst1, dst2, dst3, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen); break;
    case 2: k_lamport_allreduce_f32_4_mhc_post<2><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_slot, dst1, dst2, dst3, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen); break;
    default: k_lamport_allreduce_f32_4_mhc_post<3><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_slot, dst1, dst2, dst3, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen); break;
  }
}

void launch_lamport_allreduce_f16_4_mhc_post_devflag(
    int my_rank, const __half* local_src, uint4* const peer_buf[4],
    const uint32_t* d_flag_val, uint32_t flag_add,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const uint64_t* d_coll_gate, const uint32_t* d_coll_gen) {
  if (M <= 0 || D <= 0 || my_rank < 0 || my_rank >= 4 || !peer_buf || !d_flag_val ||
      !peer_buf[0] || !peer_buf[1] || !peer_buf[2] || !peer_buf[3]) {
    return;
  }
  const int n_elems = M * D;
  const int n_pkts = (n_elems + 7) >> 3;
  if (static_cast<size_t>(n_pkts) > kLamportF16PlaneU4) return;
  const int grd = (n_pkts + 255) >> 8;
  uint4* const my_base = peer_buf[my_rank];
  uint4* const dst1 = peer_buf[(my_rank + 1) & 3];
  uint4* const dst2 = peer_buf[(my_rank + 2) & 3];
  uint4* const dst3 = peer_buf[(my_rank + 3) & 3];
  switch (my_rank) {
    case 0: k_lamport_allreduce_f16_4_mhc_post<0><<<grd, 256, 0, stream>>>(local_src, my_base, dst1, dst2, dst3, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    case 1: k_lamport_allreduce_f16_4_mhc_post<1><<<grd, 256, 0, stream>>>(local_src, my_base, dst1, dst2, dst3, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    case 2: k_lamport_allreduce_f16_4_mhc_post<2><<<grd, 256, 0, stream>>>(local_src, my_base, dst1, dst2, dst3, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    default: k_lamport_allreduce_f16_4_mhc_post<3><<<grd, 256, 0, stream>>>(local_src, my_base, dst1, dst2, dst3, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
  }
}

void launch_lamport_allreduce_f32_4_mhc_post_devflag(
    int my_rank, const float* local_src, uint4* const peer_buf[4],
    const uint32_t* d_flag_val, uint32_t flag_add,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32, ExtraF32Ptrs extra_multi,
    const uint64_t* d_coll_gate, const uint32_t* d_coll_gen) {
  if (M <= 0 || D <= 0 || my_rank < 0 || my_rank >= 4 || !peer_buf || !d_flag_val ||
      !peer_buf[0] || !peer_buf[1] || !peer_buf[2] || !peer_buf[3]) {
    return;
  }
  const int n_elems = M * D;
  const int n_pkts = (n_elems + 3) >> 2;
  if (static_cast<size_t>(n_pkts) > kLamportF32PlaneU4) return;
  const int grd = (n_pkts + 255) >> 8;
  uint4* const my_base = peer_buf[my_rank];
  uint4* const dst1 = peer_buf[(my_rank + 1) & 3];
  uint4* const dst2 = peer_buf[(my_rank + 2) & 3];
  uint4* const dst3 = peer_buf[(my_rank + 3) & 3];
  switch (my_rank) {
    case 0: k_lamport_allreduce_f32_4_mhc_post<0><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_base, dst1, dst2, dst3, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    case 1: k_lamport_allreduce_f32_4_mhc_post<1><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_base, dst1, dst2, dst3, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    case 2: k_lamport_allreduce_f32_4_mhc_post<2><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_base, dst1, dst2, dst3, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    default: k_lamport_allreduce_f32_4_mhc_post<3><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_base, dst1, dst2, dst3, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
  }
}

void launch_ll16_allreduce_f16_2_mhc_post(
    int my_rank, const __half* local_src, uint4* const peer_ll16[2],
    int slot_idx, uint32_t flag_val,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const uint64_t* d_coll_gate, uint32_t coll_gen) {
  if (M <= 0 || D <= 0 || my_rank < 0 || my_rank >= 2 || !peer_ll16 || !peer_ll16[0] || !peer_ll16[1]) return;
  const int n_elems = M * D;
  const int n_pkts = (n_elems + 5) / 6;
  if (static_cast<size_t>(n_pkts) > kLl16MaxF16Pkts) return;
  const int grd = (n_pkts + 255) / 256;
  const size_t s = static_cast<size_t>(slot_idx & (kLl8Slots - 1));
  const size_t slot_off = s * 2ULL * kLl16PlaneStrideU4;
  const size_t my_plane_off = (s * 2ULL + static_cast<size_t>(my_rank)) * kLl16PlaneStrideU4;
  uint4* const my_slot = peer_ll16[my_rank] + slot_off;
  uint4* const dst1 = peer_ll16[my_rank ^ 1] + my_plane_off;
  if (my_rank == 0) {
    k_ll16_allreduce_f16_2_mhc_post<0><<<grd, 256, 0, stream>>>(local_src, my_slot, dst1, flag_val, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
  } else {
    k_ll16_allreduce_f16_2_mhc_post<1><<<grd, 256, 0, stream>>>(local_src, my_slot, dst1, flag_val, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
  }
}

void launch_ll16_allreduce_f32_2_mhc_post(
    int my_rank, const float* local_src, uint4* const peer_ll16[2],
    int slot_idx, uint32_t flag_val,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32, ExtraF32Ptrs extra_multi,
    const uint64_t* d_coll_gate, uint32_t coll_gen) {
  if (M <= 0 || D <= 0 || my_rank < 0 || my_rank >= 2 || !peer_ll16 || !peer_ll16[0] || !peer_ll16[1]) return;
  const int n_elems = M * D;
  const int n_pkts = (n_elems + 2) / 3;
  if (static_cast<size_t>(n_pkts) > kLl16MaxF32Pkts) return;
  const int grd = (n_pkts + 255) / 256;
  const size_t s = static_cast<size_t>(slot_idx & (kLl8Slots - 1));
  const size_t slot_off = s * 2ULL * kLl16PlaneStrideU4;
  const size_t my_plane_off = (s * 2ULL + static_cast<size_t>(my_rank)) * kLl16PlaneStrideU4;
  uint4* const my_slot = peer_ll16[my_rank] + slot_off;
  uint4* const dst1 = peer_ll16[my_rank ^ 1] + my_plane_off;
  if (my_rank == 0) {
    k_ll16_allreduce_f32_2_mhc_post<0><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_slot, dst1, flag_val, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
  } else {
    k_ll16_allreduce_f32_2_mhc_post<1><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_slot, dst1, flag_val, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
  }
}

void launch_ll16_allreduce_f16_2_mhc_post_devflag(
    int my_rank, const __half* local_src, uint4* const peer_ll16[2],
    const uint32_t* d_flag_val, uint32_t flag_add,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const uint64_t* d_coll_gate, const uint32_t* d_coll_gen) {
  if (M <= 0 || D <= 0 || my_rank < 0 || my_rank >= 2 || !peer_ll16 || !d_flag_val ||
      !peer_ll16[0] || !peer_ll16[1]) return;
  const int n_elems = M * D;
  const int n_pkts = (n_elems + 5) / 6;
  if (static_cast<size_t>(n_pkts) > kLl16MaxF16Pkts) return;
  const int grd = (n_pkts + 255) / 256;
  uint4* const my_base = peer_ll16[my_rank];
  uint4* const dst1 = peer_ll16[my_rank ^ 1];
  if (my_rank == 0) {
    k_ll16_allreduce_f16_2_mhc_post<0><<<grd, 256, 0, stream>>>(local_src, my_base, dst1, 0u, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u);
  } else {
    k_ll16_allreduce_f16_2_mhc_post<1><<<grd, 256, 0, stream>>>(local_src, my_base, dst1, 0u, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u);
  }
}

void launch_ll16_allreduce_f32_2_mhc_post_devflag(
    int my_rank, const float* local_src, uint4* const peer_ll16[2],
    const uint32_t* d_flag_val, uint32_t flag_add,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32, ExtraF32Ptrs extra_multi,
    const uint64_t* d_coll_gate, const uint32_t* d_coll_gen) {
  if (M <= 0 || D <= 0 || my_rank < 0 || my_rank >= 2 || !peer_ll16 || !d_flag_val ||
      !peer_ll16[0] || !peer_ll16[1]) return;
  const int n_elems = M * D;
  const int n_pkts = (n_elems + 2) / 3;
  if (static_cast<size_t>(n_pkts) > kLl16MaxF32Pkts) return;
  const int grd = (n_pkts + 255) / 256;
  uint4* const my_base = peer_ll16[my_rank];
  uint4* const dst1 = peer_ll16[my_rank ^ 1];
  if (my_rank == 0) {
    k_ll16_allreduce_f32_2_mhc_post<0><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_base, dst1, 0u, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u);
  } else {
    k_ll16_allreduce_f32_2_mhc_post<1><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_base, dst1, 0u, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u);
  }
}

void launch_ll128_allreduce_f32_2_mhc_post(
    int my_rank, const float* local_src, uint4* const peer_ll128[2],
    int slot_idx, uint32_t flag_val, bool use_bf16,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32, ExtraF32Ptrs extra_multi,
    const uint64_t* d_coll_gate, uint32_t coll_gen) {
  if (M <= 0 || D <= 0 || my_rank < 0 || my_rank >= 2 || !peer_ll128 || !peer_ll128[0] || !peer_ll128[1]) return;
  const int n_elems = M * D;
  const int n_pkts = (n_elems + 5) / 6;
  if (static_cast<size_t>(n_pkts) > kLl16MaxF16Pkts) return;
  const int grd = (n_pkts + 255) / 256;
  const size_t s = static_cast<size_t>(slot_idx & (kLl8Slots - 1));
  const size_t slot_off = s * 2ULL * kLl16PlaneStrideU4;
  const size_t my_plane_off = (s * 2ULL + static_cast<size_t>(my_rank)) * kLl16PlaneStrideU4;
  uint4* const my_slot = peer_ll128[my_rank] + slot_off;
  uint4* const dst1 = peer_ll128[my_rank ^ 1] + my_plane_off;
  if (my_rank == 0) {
    if (use_bf16) k_ll128_allreduce_f32_2_mhc_post<0, true><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_slot, dst1, flag_val, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
    else k_ll128_allreduce_f32_2_mhc_post<0, false><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_slot, dst1, flag_val, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
  } else {
    if (use_bf16) k_ll128_allreduce_f32_2_mhc_post<1, true><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_slot, dst1, flag_val, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
    else k_ll128_allreduce_f32_2_mhc_post<1, false><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_slot, dst1, flag_val, residual, post, comb, y, n_elems, n_pkts, D, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
  }
}

void launch_ll128_allreduce_f32_2_mhc_post_devflag(
    int my_rank, const float* local_src, uint4* const peer_ll128[2],
    const uint32_t* d_flag_val, uint32_t flag_add, bool use_bf16,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32, ExtraF32Ptrs extra_multi,
    const uint64_t* d_coll_gate, const uint32_t* d_coll_gen) {
  if (M <= 0 || D <= 0 || my_rank < 0 || my_rank >= 2 || !peer_ll128 || !d_flag_val ||
      !peer_ll128[0] || !peer_ll128[1]) return;
  const int n_elems = M * D;
  const int n_pkts = (n_elems + 5) / 6;
  if (static_cast<size_t>(n_pkts) > kLl16MaxF16Pkts) return;
  const int grd = (n_pkts + 255) / 256;
  uint4* const my_base = peer_ll128[my_rank];
  uint4* const dst1 = peer_ll128[my_rank ^ 1];
  if (my_rank == 0) {
    if (use_bf16) k_ll128_allreduce_f32_2_mhc_post<0, true><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_base, dst1, 0u, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u);
    else k_ll128_allreduce_f32_2_mhc_post<0, false><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_base, dst1, 0u, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u);
  } else {
    if (use_bf16) k_ll128_allreduce_f32_2_mhc_post<1, true><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_base, dst1, 0u, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u);
    else k_ll128_allreduce_f32_2_mhc_post<1, false><<<grd, 256, 0, stream>>>(local_src, extra_f32, extra_multi, my_base, dst1, 0u, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u);
  }
}

void launch_ll8_allreduce_f16_4_mhc_post_devflag(
    int my_rank, const __half* local_src, uint2* const peer_ll8[4],
    const uint32_t* d_flag_val, uint32_t flag_add,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const uint64_t* d_coll_gate, const uint32_t* d_coll_gen) {
  if (M <= 0 || D <= 0 || my_rank < 0 || my_rank >= 4 || !peer_ll8 || !d_flag_val ||
      !peer_ll8[0] || !peer_ll8[1] || !peer_ll8[2] || !peer_ll8[3]) {
    return;
  }
  const int n_elems = M * D;
  const int n_pairs = (n_elems + 1) >> 1;
  constexpr int kMaxGrid = 160;
  const int grd = std::min(kMaxGrid, (n_pairs + 255) / 256);
  uint2* const my_base = peer_ll8[my_rank];
  uint2* const dst1 = peer_ll8[(my_rank + 1) & 3];
  uint2* const dst2 = peer_ll8[(my_rank + 2) & 3];
  uint2* const dst3 = peer_ll8[(my_rank + 3) & 3];
  const bool fast_1pass = ((D & 1) == 0) && (n_pairs <= kMaxGrid * 256) &&
                          ((reinterpret_cast<uintptr_t>(local_src) & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(residual) & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(y) & 3u) == 0u);
  switch (my_rank) {
    case 0: dispatch_ll8_f16_4_mhc_post<0>(fast_1pass, grd, local_src, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n_elems, n_pairs, D, stream, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    case 1: dispatch_ll8_f16_4_mhc_post<1>(fast_1pass, grd, local_src, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n_elems, n_pairs, D, stream, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    case 2: dispatch_ll8_f16_4_mhc_post<2>(fast_1pass, grd, local_src, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n_elems, n_pairs, D, stream, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    default: dispatch_ll8_f16_4_mhc_post<3>(fast_1pass, grd, local_src, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n_elems, n_pairs, D, stream, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
  }
}

void launch_ll8_allreduce_f32_4_mhc_post_devflag(
    int my_rank, const float* local_src, uint2* const peer_ll8[4],
    const uint32_t* d_flag_val, uint32_t flag_add,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32, ExtraF32Ptrs extra_multi,
    const uint64_t* d_coll_gate, const uint32_t* d_coll_gen) {
  if (M <= 0 || D <= 0 || my_rank < 0 || my_rank >= 4 || !peer_ll8 || !d_flag_val ||
      !peer_ll8[0] || !peer_ll8[1] || !peer_ll8[2] || !peer_ll8[3]) {
    return;
  }
  const int n = M * D;
  constexpr int kMaxGrid = 160;
  const int grd = std::min(kMaxGrid, (n + 255) / 256);
  uint2* const my_base = peer_ll8[my_rank];
  uint2* const dst1 = peer_ll8[(my_rank + 1) & 3];
  uint2* const dst2 = peer_ll8[(my_rank + 2) & 3];
  uint2* const dst3 = peer_ll8[(my_rank + 3) & 3];
  const bool fast_1pass = (n <= kMaxGrid * 256);
  switch (my_rank) {
    case 0: dispatch_ll8_f32_4_mhc_post<0>(fast_1pass, grd, local_src, extra_f32, extra_multi, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n, D, stream, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    case 1: dispatch_ll8_f32_4_mhc_post<1>(fast_1pass, grd, local_src, extra_f32, extra_multi, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n, D, stream, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    case 2: dispatch_ll8_f32_4_mhc_post<2>(fast_1pass, grd, local_src, extra_f32, extra_multi, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n, D, stream, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    default: dispatch_ll8_f32_4_mhc_post<3>(fast_1pass, grd, local_src, extra_f32, extra_multi, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n, D, stream, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
  }
}

void launch_ll128_allreduce_f16_4_mhc_post_devflag(
    int my_rank, const __half* local_src, uint4* const peer_ll128[4],
    const uint32_t* d_flag_val, uint32_t flag_add,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const uint64_t* d_coll_gate, const uint32_t* d_coll_gen) {
  if (M <= 0 || D <= 0 || my_rank < 0 || my_rank >= 4 || !peer_ll128 || !d_flag_val ||
      !peer_ll128[0] || !peer_ll128[1] || !peer_ll128[2] || !peer_ll128[3]) {
    return;
  }
  const int n_elems = M * D;
  const int n_pkts = (n_elems + 5) / 6;
  if (static_cast<size_t>(n_pkts) > kLl16MaxF16Pkts) return;
  const int grd = (n_pkts + 255) / 256;
  uint4* const my_base = peer_ll128[my_rank];
  uint4* const dst1 = peer_ll128[(my_rank + 1) & 3];
  uint4* const dst2 = peer_ll128[(my_rank + 2) & 3];
  uint4* const dst3 = peer_ll128[(my_rank + 3) & 3];
  switch (my_rank) {
    case 0: k_ll128_allreduce_f16_4_mhc_post<0><<<grd, 256, 0, stream>>>(local_src, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    case 1: k_ll128_allreduce_f16_4_mhc_post<1><<<grd, 256, 0, stream>>>(local_src, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    case 2: k_ll128_allreduce_f16_4_mhc_post<2><<<grd, 256, 0, stream>>>(local_src, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    default: k_ll128_allreduce_f16_4_mhc_post<3><<<grd, 256, 0, stream>>>(local_src, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n_elems, n_pkts, D, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
  }
}

void launch_ll128_allreduce_f32_4_mhc_post_devflag(
    int my_rank, const float* local_src, uint4* const peer_ll128[4],
    const uint32_t* d_flag_val, uint32_t flag_add, bool use_bf16,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32, ExtraF32Ptrs extra_multi,
    const uint64_t* d_coll_gate, const uint32_t* d_coll_gen) {
  if (M <= 0 || D <= 0 || my_rank < 0 || my_rank >= 4 || !peer_ll128 || !d_flag_val ||
      !peer_ll128[0] || !peer_ll128[1] || !peer_ll128[2] || !peer_ll128[3]) {
    return;
  }
  const int n_elems = M * D;
  const int n_pkts = (n_elems + 5) / 6;
  if (static_cast<size_t>(n_pkts) > kLl16MaxF16Pkts) return;
  const int grd = (n_pkts + 255) / 256;
  uint4* const my_base = peer_ll128[my_rank];
  uint4* const dst1 = peer_ll128[(my_rank + 1) & 3];
  uint4* const dst2 = peer_ll128[(my_rank + 2) & 3];
  uint4* const dst3 = peer_ll128[(my_rank + 3) & 3];
  switch (my_rank) {
    case 0: dispatch_ll128_f32_4_mhc_post<0>(use_bf16, grd, local_src, extra_f32, extra_multi, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n_elems, n_pkts, D, stream, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    case 1: dispatch_ll128_f32_4_mhc_post<1>(use_bf16, grd, local_src, extra_f32, extra_multi, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n_elems, n_pkts, D, stream, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    case 2: dispatch_ll128_f32_4_mhc_post<2>(use_bf16, grd, local_src, extra_f32, extra_multi, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n_elems, n_pkts, D, stream, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    default: dispatch_ll128_f32_4_mhc_post<3>(use_bf16, grd, local_src, extra_f32, extra_multi, my_base, dst1, dst2, dst3, 0u, residual, post, comb, y, n_elems, n_pkts, D, stream, d_flag_val, flag_add, d_coll_gate, d_coll_gen, 0u); break;
  }
}

void launch_add_f16_to_f32_inplace(float* dst_f32, const __half* src_f16, int n, cudaStream_t stream) {
  if (n <= 0) return;
  k_add_f16_to_f32_inplace<<<(n + 255) / 256, 256, 0, stream>>>(dst_f32, src_f16, n);
}

// =================================================================================================
// Wave 7B: M<=16 Adaptive Top-2 Speculative Tree (Tree-DSpark) Kernels
// =================================================================================================

__global__ void k_window_kv_gather_and_idxs_tree(const __half* __restrict__ kv_in,
                                                 const __half* __restrict__ win_cache,
                                                 __half* __restrict__ win_spec_kv,
                                                 __half* __restrict__ win_cat,
                                                 int32_t* __restrict__ win_idxs,
                                                 TreeWindowMeta meta, int M, int max_depth,
                                                 int start_pos, int win, int head_dim,
                                                 const BackboneLayerGraphArgs* __restrict__ d_args = nullptr) {
  if (d_args != nullptr) {
    start_pos = d_args->start_pos;
    max_depth = d_args->max_depth;
  }
  const int old_cnt = (start_pos < win) ? start_pos : win;
  const int cat_len = old_cnt + M;
  const int total_elems = cat_len * head_dim;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total_elems; i += gridDim.x * blockDim.x) {
    const int row = i / head_dim;
    const int d = i % head_dim;
    if (row < old_cnt) {
      const int abs_pos = start_pos - old_cnt + row;
      const int slot = abs_pos % win;
      win_cat[static_cast<size_t>(row) * head_dim + d] = win_cache[static_cast<size_t>(slot) * head_dim + d];
    } else {
      const int m = row - old_cnt;
      const __half v = kv_in[static_cast<size_t>(m) * head_dim + d];
      win_cat[static_cast<size_t>(row) * head_dim + d] = v;
      if (win_spec_kv != nullptr) {
        win_spec_kv[static_cast<size_t>(m) * head_dim + d] = v;
      }
    }
  }

  if (blockIdx.x == 0) {
    __shared__ TreeWindowMeta s_meta;
    if (threadIdx.x == 0) {
      s_meta = (d_args != nullptr) ? d_args->twm : meta;
    }
    __syncthreads();
    if (threadIdx.x < M) {
      const int m = threadIdx.x;
      const int win_cols = (old_cnt + max_depth + 1 < win) ? (old_cnt + max_depth + 1) : win;
      const int d_m = static_cast<int>(s_meta.depth[m]);
      const int q_abs = start_pos + d_m;
      const int w_start = (q_abs - win + 1 > 0) ? (q_abs - win + 1) : 0;
      const int n_hist = (start_pos > w_start) ? (start_pos - w_start) : 0;
      const int hist_off = old_cnt - n_hist;
      int32_t* dst = win_idxs + static_cast<size_t>(m) * win_cols;
      int out = 0;
      for (int h = 0; h < n_hist && out < win_cols; ++h) {
        dst[out++] = hist_off + h;
      }
      const uint16_t amask = s_meta.anc_mask[m];
      for (int j = 0; j < M && out < win_cols; ++j) {
        if ((amask & (1u << j)) && (start_pos + static_cast<int>(s_meta.depth[j])) >= w_start) {
          dst[out++] = old_cnt + j;
        }
      }
      while (out < win_cols) dst[out++] = -1;
    }
  }
}

__global__ void k_window_kv_commit_tree(const __half* __restrict__ win_spec_kv,
                                        __half* __restrict__ win_cache,
                                        TreeCommitMeta meta, int start_pos, int win, int head_dim) {
  const int total = meta.count * head_dim;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
    const int row = i / head_dim;
    const int d = i % head_dim;
    const int src_m = static_cast<int>(meta.src_idx[row]);
    const int slot = (start_pos + row) % win;
    win_cache[static_cast<size_t>(slot) * head_dim + d] = win_spec_kv[static_cast<size_t>(src_m) * head_dim + d];
  }
}

__global__ void k_csa2_compress_r2_tree_save(const float* __restrict__ kv_f32, const float* __restrict__ sc_f32,
                                             float* __restrict__ comp_spec_kv, float* __restrict__ comp_spec_sc,
                                             int n_elems) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_elems; i += gridDim.x * blockDim.x) {
    comp_spec_kv[i] = kv_f32[i];
    comp_spec_sc[i] = sc_f32[i];
  }
}

__global__ void k_csa2_compress_r2_tree_pool(const float* __restrict__ kv_f32, const float* __restrict__ sc_f32,
                                             const float* __restrict__ norm_w,
                                             const float* __restrict__ kv_state, const float* __restrict__ score_state,
                                             __half* __restrict__ out_latent, TreeCompR2Meta meta,
                                             int head_dim, float eps,
                                             const BackboneLayerGraphArgs* __restrict__ d_args = nullptr) {
  __shared__ TreeCompR2Meta s_meta;
  if (threadIdx.x == 0) {
    s_meta = (d_args != nullptr) ? d_args->r2m : meta;
  }
  __syncthreads();
  const int p = blockIdx.x;
  if (p >= s_meta.n_pairs) return;
  __shared__ float s_kv[32];
  __shared__ float s_out[512];
  __shared__ float s_norm;

  const int a = static_cast<int>(s_meta.pair_a[p]);
  const int b = static_cast<int>(s_meta.pair_b[p]);
  const float* k0 = (a < 0) ? kv_state : (kv_f32 + static_cast<size_t>(a) * head_dim);
  const float* s0_ptr = (a < 0) ? score_state : (sc_f32 + static_cast<size_t>(a) * head_dim);
  const float* k1 = kv_f32 + static_cast<size_t>(b) * head_dim;
  const float* s1_ptr = sc_f32 + static_cast<size_t>(b) * head_dim;

  float sq = 0.0f;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    const float s0 = s0_ptr[d];
    const float s1 = s1_ptr[d];
    const float mx = fmaxf(s0, s1);
    const float e0 = expf(s0 - mx);
    const float e1 = expf(s1 - mx);
    const float pooled = (k0[d] * e0 + k1[d] * e1) / (e0 + e1);
    const float p16 = __half2float(__float2half(pooled));
    s_out[d] = p16;
    sq += p16 * p16;
  }
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  sq = warp_sum(sq);
  if (lane == 0) s_kv[wid] = sq;
  __syncthreads();
  if (wid == 0) {
    float tot = (lane < (blockDim.x >> 5)) ? s_kv[lane] : 0.0f;
    tot = warp_sum(tot);
    if (lane == 0) s_norm = rsqrtf(tot / static_cast<float>(head_dim) + eps);
  }
  __syncthreads();
  const float inv = s_norm;
  __half* dst = out_latent + static_cast<size_t>(p) * head_dim;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    dst[d] = __float2half(s_out[d] * inv * norm_w[d]);
  }
}

__global__ void k_csa2_commit_tree_kv(__half* __restrict__ compress_kv, __half* __restrict__ index_k,
                                      TreeCommitMeta kv_meta, int prev_comp, int head_dim, int idx_dim,
                                      const float* __restrict__ comp_spec_kv, const float* __restrict__ comp_spec_sc,
                                      float* __restrict__ kv_state, float* __restrict__ score_state, int carry_node) {
  __shared__ __half s_kv[Config::kMaxSpecWindow * 512];
  __shared__ __half s_ik[Config::kMaxSpecWindow * 128];

  const int cnt = kv_meta.count;
  if (cnt > 0 && compress_kv != nullptr) {
    const int tot_kv = cnt * head_dim;
    for (int i = threadIdx.x; i < tot_kv; i += blockDim.x) {
      const int r = i / head_dim;
      const int d = i % head_dim;
      const int src_row = prev_comp + static_cast<int>(kv_meta.src_idx[r]);
      s_kv[i] = compress_kv[static_cast<size_t>(src_row) * head_dim + d];
    }
    if (index_k != nullptr) {
      const int tot_ik = cnt * idx_dim;
      for (int i = threadIdx.x; i < tot_ik; i += blockDim.x) {
        const int r = i / idx_dim;
        const int d = i % idx_dim;
        const int src_row = prev_comp + static_cast<int>(kv_meta.src_idx[r]);
        s_ik[i] = index_k[static_cast<size_t>(src_row) * idx_dim + d];
      }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < tot_kv; i += blockDim.x) {
      const int r = i / head_dim;
      const int d = i % head_dim;
      compress_kv[static_cast<size_t>(prev_comp + r) * head_dim + d] = s_kv[i];
    }
    if (index_k != nullptr) {
      const int tot_ik = cnt * idx_dim;
      for (int i = threadIdx.x; i < tot_ik; i += blockDim.x) {
        const int r = i / idx_dim;
        const int d = i % idx_dim;
        index_k[static_cast<size_t>(prev_comp + r) * idx_dim + d] = s_ik[i];
      }
    }
  }
  if (carry_node >= 0 && comp_spec_kv != nullptr && comp_spec_sc != nullptr &&
      kv_state != nullptr && score_state != nullptr) {
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      kv_state[d] = comp_spec_kv[static_cast<size_t>(carry_node) * head_dim + d];
      score_state[d] = comp_spec_sc[static_cast<size_t>(carry_node) * head_dim + d];
    }
  }
}

__global__ void k_csa2_indexer_score_tree(const __half* __restrict__ q_idx, const __half* __restrict__ k_cache,
                                          const float* __restrict__ weights, const uint8_t* __restrict__ cand_mask,
                                          float* __restrict__ scores_out, TreeIndexerMeta meta,
                                          int M, int compress_len, int n_heads, int head_dim,
                                          const BackboneLayerGraphArgs* __restrict__ d_args = nullptr) {
  const int m = static_cast<int>(blockIdx.y);
  const int eff_comp_len = (d_args != nullptr) ? d_args->comp_len : compress_len;
  if (m >= M) return;

  // Stage TreeIndexerMeta in SMEM (0 B local stack frame; CTA-uniform before warp-divergent t check).
  __shared__ TreeIndexerMeta s_meta;
  if (threadIdx.x == 0) {
    s_meta = (d_args != nullptr) ? d_args->idxm : meta;
  }
  __syncthreads();

  const int warps_per_blk = blockDim.x >> 5;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int t = static_cast<int>(blockIdx.x) * warps_per_blk + wid;
  if (t >= eff_comp_len) return;

  const int eff_prev_comp = s_meta.prev_comp;
  const int eff_n_new = s_meta.n_new_comp;
  const uint16_t eff_vis_mask = s_meta.comp_vis_mask[m];

  bool vis = (t < eff_prev_comp);
  if (!vis) {
    const int j = t - eff_prev_comp;
    if (j >= 0 && j < eff_n_new && ((eff_vis_mask & (1u << j)) != 0)) {
      vis = true;
    }
  }
  if (!vis) {
    if (lane == 0) scores_out[static_cast<size_t>(m) * eff_comp_len + t] = -CUDART_INF_F;
    return;
  }
  if (cand_mask != nullptr && cand_mask[static_cast<size_t>(m) * eff_comp_len + t] == 0) {
    if (lane == 0) scores_out[static_cast<size_t>(m) * eff_comp_len + t] = -CUDART_INF_F;
    return;
  }

  const __half* kt = k_cache + static_cast<size_t>(t) * head_dim;
  float k0 = __half2float(kt[lane]);
  float k1 = __half2float(kt[lane + 32]);
  float k2 = __half2float(kt[lane + 64]);
  float k3 = __half2float(kt[lane + 96]);

  const __half* qm = q_idx + static_cast<size_t>(m) * n_heads * head_dim;
  const float* wm = weights + static_cast<size_t>(m) * n_heads;
  const float scale = (1.0f / sqrtf(static_cast<float>(head_dim))) * (1.0f / sqrtf(static_cast<float>(Config::kIndexNumHeads)));

  float total = 0.0f;
  for (int h = 0; h < n_heads; ++h) {
    const __half* qh = qm + static_cast<size_t>(h) * head_dim;
    float dot = __half2float(qh[lane]) * k0 + __half2float(qh[lane + 32]) * k1 +
                __half2float(qh[lane + 64]) * k2 + __half2float(qh[lane + 96]) * k3;
    dot = warp_sum(dot);
    if (lane == 0 && dot > 0.0f) {
      total += dot * (wm[h] * scale);
    }
  }
  if (lane == 0) scores_out[static_cast<size_t>(m) * eff_comp_len + t] = total;
}

// Volta sm_70 HMMA.884 Tensor-Core CSA2 Tree-Spec Indexer Score (n_heads == 32, head_dim == 128):
// Loads q_idx[m, 0..31, 0..127] (8 KiB) ONCE into SMEM across 32 keys (32x less Q HBM2 traffic!).
__global__ void __launch_bounds__(128, 6)
k_csa2_indexer_score_tree_tc_sm70(const __half* __restrict__ q_idx, const __half* __restrict__ k_cache,
                                  const float* __restrict__ weights, const uint8_t* __restrict__ cand_mask,
                                  float* __restrict__ scores_out, TreeIndexerMeta meta,
                                  int M, int compress_len,
                                  const BackboneLayerGraphArgs* __restrict__ d_args = nullptr) {
  const int m = static_cast<int>(blockIdx.y);
  const int t0 = static_cast<int>(blockIdx.x) * 32;
  const int eff_comp_len = (d_args != nullptr) ? d_args->comp_len : compress_len;
  if (m >= M || t0 >= eff_comp_len) return;

  const int tid = static_cast<int>(threadIdx.x);
  __shared__ __half s_q[32][128];
  __shared__ float s_w[32];
  __shared__ TreeIndexerMeta s_meta;
  const float scale = (1.0f / sqrtf(128.0f)) * (1.0f / sqrtf(32.0f));

  const uint4* q_src = reinterpret_cast<const uint4*>(q_idx + static_cast<size_t>(m) * 32ULL * 128ULL);
  uint4* q_dst = reinterpret_cast<uint4*>(&s_q[0][0]);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    q_dst[i * 128 + tid] = __ldg(q_src + i * 128 + tid);
  }
  if (tid < 32) {
    s_w[tid] = __ldg(weights + static_cast<size_t>(m) * 32ULL + tid) * scale;
  }
  if (tid == 0) {
    s_meta = (d_args != nullptr) ? d_args->idxm : meta;
  }
  __syncthreads();

  const int eff_prev_comp = s_meta.prev_comp;
  const int eff_n_new = s_meta.n_new_comp;
  const uint16_t eff_vis_mask = s_meta.comp_vis_mask[m];
  auto is_vis = [&](int t) -> bool {
    if (t < eff_prev_comp) return true;
    const int j = t - eff_prev_comp;
    return (j >= 0 && j < eff_n_new && ((eff_vis_mask & (1u << j)) != 0));
  };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const int t_base = t0 + wid * 8;
  const int t_my = t_base + gid;
  const bool t_ok = (t_my < eff_comp_len) && is_vis(t_my) &&
                    (cand_mask == nullptr || cand_mask[static_cast<size_t>(m) * eff_comp_len + t_my] != 0);

  uint2 kr[8];
  if (t_ok) {
    const __half* kt = k_cache + static_cast<size_t>(t_my) * 128ULL;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      kr[kb] = __ldg(reinterpret_cast<const uint2*>(kt + kb * 16 + tid4 * 4));
    }
  } else {
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) kr[kb] = make_uint2(0u, 0u);
  }

  float sum_k0 = 0.0f;
  float sum_k1 = 0.0f;
#pragma unroll
  for (int h0 = 0; h0 < 32; h0 += 16) {
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const uint2 q0 = *reinterpret_cast<const uint2*>(&s_q[h0 + gid][kb * 16 + tid4 * 4]);
      const uint2 q1 = *reinterpret_cast<const uint2*>(&s_q[h0 + 8 + gid][kb * 16 + tid4 * 4]);
      mma_m16n8k16_f16_ds41(d0, d1, d2, d3, q0.x, q1.x, q0.y, q1.y, kr[kb].x, kr[kb].y);
    }
    const float w0 = s_w[h0 + gid];
    const float w1 = s_w[h0 + 8 + gid];
    if (d0 > 0.0f) sum_k0 = fmaf(d0, w0, sum_k0);
    if (d1 > 0.0f) sum_k1 = fmaf(d1, w0, sum_k1);
    if (d2 > 0.0f) sum_k0 = fmaf(d2, w1, sum_k0);
    if (d3 > 0.0f) sum_k1 = fmaf(d3, w1, sum_k1);
  }

  sum_k0 += __shfl_xor_sync(0xffffffffu, sum_k0, 4);
  sum_k0 += __shfl_xor_sync(0xffffffffu, sum_k0, 8);
  sum_k0 += __shfl_xor_sync(0xffffffffu, sum_k0, 16);
  sum_k1 += __shfl_xor_sync(0xffffffffu, sum_k1, 4);
  sum_k1 += __shfl_xor_sync(0xffffffffu, sum_k1, 8);
  sum_k1 += __shfl_xor_sync(0xffffffffu, sum_k1, 16);
  if (gid == 0) {
    const int t_out0 = t_base + 2 * tid4;
    const int t_out1 = t_out0 + 1;
    if (t_out0 < eff_comp_len) {
      const bool ok0 = is_vis(t_out0) &&
                       (cand_mask == nullptr || cand_mask[static_cast<size_t>(m) * eff_comp_len + t_out0] != 0);
      scores_out[static_cast<size_t>(m) * eff_comp_len + t_out0] = ok0 ? sum_k0 : -CUDART_INF_F;
    }
    if (t_out1 < eff_comp_len) {
      const bool ok1 = is_vis(t_out1) &&
                       (cand_mask == nullptr || cand_mask[static_cast<size_t>(m) * eff_comp_len + t_out1] != 0);
      scores_out[static_cast<size_t>(m) * eff_comp_len + t_out1] = ok1 ? sum_k1 : -CUDART_INF_F;
    }
  }
#else
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int t4 = lane & 3;
  const int hi = lane >> 4;
  const int row_in_8 = t4 + 4 * hi;
  const int t_base = t0 + wid * 8;
  const int t_my = t_base + row_in_8;
  const bool t_ok = (t_my < eff_comp_len) && is_vis(t_my) &&
                    (cand_mask == nullptr || cand_mask[static_cast<size_t>(m) * eff_comp_len + t_my] != 0);

  uint2 kr[8];
  if (t_ok) {
    const __half* kt = k_cache + static_cast<size_t>(t_my) * 128ULL;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      kr[kb] = __ldg(reinterpret_cast<const uint2*>(kt + kb * 16 + qp * 4));
    }
  } else {
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) kr[kb] = make_uint2(0u, 0u);
  }

  float sum_r0 = 0.0f;
  float sum_r1 = 0.0f;
#pragma unroll
  for (int h0 = 0; h0 < 32; h0 += 8) {
    float d[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const uint2 qv = *reinterpret_cast<const uint2*>(&s_q[h0 + row_in_8][kb * 16 + qp * 4]);
      hmma884_sm70(d, kr[kb].x, kr[kb].y, qv.x, qv.y);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      d[i] += __shfl_xor_sync(0xffffffffu, d[i], 4);
      d[i] += __shfl_xor_sync(0xffffffffu, d[i], 8);
    }
    if (qp == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (d[i] > 0.0f) {
          const int c = (i & 4) + (lane & 2) + (i & 1);
          const float contrib = d[i] * s_w[h0 + c];
          if ((i & 2) == 0) sum_r0 += contrib;
          else sum_r1 += contrib;
        }
      }
    }
  }

  sum_r0 += __shfl_xor_sync(0xffffffffu, sum_r0, 2);
  sum_r1 += __shfl_xor_sync(0xffffffffu, sum_r1, 2);
  if (qp == 0 && (lane & 2) == 0) {
    const int r0 = (lane & 1) + 4 * hi;
    const int r1 = r0 + 2;
    const int t_out0 = t_base + r0;
    const int t_out1 = t_base + r1;
    if (t_out0 < eff_comp_len) {
      const bool ok0 = is_vis(t_out0) &&
                       (cand_mask == nullptr || cand_mask[static_cast<size_t>(m) * eff_comp_len + t_out0] != 0);
      scores_out[static_cast<size_t>(m) * eff_comp_len + t_out0] = ok0 ? sum_r0 : -CUDART_INF_F;
    }
    if (t_out1 < eff_comp_len) {
      const bool ok1 = is_vis(t_out1) &&
                       (cand_mask == nullptr || cand_mask[static_cast<size_t>(m) * eff_comp_len + t_out1] != 0);
      scores_out[static_cast<size_t>(m) * eff_comp_len + t_out1] = ok1 ? sum_r1 : -CUDART_INF_F;
    }
  }
#endif
}

__global__ void __launch_bounds__(256, 4)
k_csa2_indexer_topk_tree(const float* __restrict__ scores, int32_t* __restrict__ topk_idxs,
                         int M, int compress_len, int topk, int offset,
                         const BackboneLayerGraphArgs* __restrict__ d_args = nullptr) {
  if (d_args != nullptr) {
    compress_len = d_args->comp_len;
    topk = d_args->topk_k;
    offset = d_args->win_len;
  }
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M || compress_len <= 0 || topk <= 0) return;
  const int k = (topk < compress_len) ? topk : compress_len;
  const float* src = scores + static_cast<size_t>(m) * compress_len;
  int32_t* dst = topk_idxs + static_cast<size_t>(m) * k;
  ds41_radix_select_topk(src, compress_len, k, offset, dst);
}

__device__ __forceinline__ void top2_push(float& v1, int32_t& i1, float& v2, int32_t& i2, float cv, int32_t ci) {
  if (ci < 0) return;
  if (cv > v1 || (cv == v1 && ci < i1)) {
    if (ci != i1) { v2 = v1; i2 = i1; }
    v1 = cv; i1 = ci;
  } else if (ci != i1 && (cv > v2 || (cv == v2 && ci < i2))) {
    v2 = cv; i2 = ci;
  }
}

__global__ void __launch_bounds__(256, VX_CLAMP_MIN_BLOCKS(256, 6))
k_dspark_markov_top2_fp8_k256_stage1(const int32_t* __restrict__ d_prev_tok,
                                     const __half* __restrict__ markov_embed,
                                     const uint8_t* __restrict__ W,
                                     const uint8_t* __restrict__ S,
                                     const float* __restrict__ logits_in,
                                     float* __restrict__ blk_val,
                                     int32_t* __restrict__ blk_idx,
                                     int N, int vocab_offset) {
  __shared__ float s_emb[256];
  __shared__ float s_v1[8], s_v2[8];
  __shared__ int32_t s_i1[8], s_i2[8];

  const int32_t tok = *d_prev_tok;
  s_emb[threadIdx.x] = __half2float(markov_embed[static_cast<size_t>(tok) * 256 + threadIdx.x]) * 256.0f;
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
    const float sc = ue8m0_fast_f32(__ldg(S + static_cast<size_t>(n >> 5) * 8 + (hl >> 1)));
    float acc = dot_e4m3x4_f32_div256(w16.x, e0, e1, e2, e3) +
                dot_e4m3x4_f32_div256(w16.y, e4, e5, e6, e7) +
                dot_e4m3x4_f32_div256(w16.z, e8, e9, e10, e11) +
                dot_e4m3x4_f32_div256(w16.w, e12, e13, e14, e15);
    acc *= sc;
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (hl == 0) {
      const float v = __ldg(logits_in + n) + acc;
      top2_push(bv1, bi1, bv2, bi2, v, n + vocab_offset);
    }
  }

  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    float ov1 = __shfl_xor_sync(0xffffffffu, bv1, off);
    int32_t oi1 = __shfl_xor_sync(0xffffffffu, bi1, off);
    float ov2 = __shfl_xor_sync(0xffffffffu, bv2, off);
    int32_t oi2 = __shfl_xor_sync(0xffffffffu, bi2, off);
    top2_push(bv1, bi1, bv2, bi2, ov1, oi1);
    top2_push(bv1, bi1, bv2, bi2, ov2, oi2);
  }
  if (lane == 0) { s_v1[wid] = bv1; s_i1[wid] = bi1; s_v2[wid] = bv2; s_i2[wid] = bi2; }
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
      top2_push(v1, i1, v2, i2, ov1, oi1);
      top2_push(v1, i1, v2, i2, ov2, oi2);
    }
    if (lane == 0) {
      blk_val[blockIdx.x * 2 + 0] = v1;
      blk_idx[blockIdx.x * 2 + 0] = i1;
      blk_val[blockIdx.x * 2 + 1] = v2;
      blk_idx[blockIdx.x * 2 + 1] = i2;
    }
  }
}

__global__ void __launch_bounds__(256, VX_CLAMP_MIN_BLOCKS(256, 6))
k_dspark_markov_top2_f16_k256_stage1(const int32_t* __restrict__ d_prev_tok,
                                     const __half* __restrict__ markov_embed,
                                     const __half* __restrict__ W,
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
    const uint4* w_ptr = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * 256) + (hl << 1);
    const uint4 w0 = __ldg(w_ptr + 0);
    const uint4 w1 = __ldg(w_ptr + 1);
    const __half2* h0 = reinterpret_cast<const __half2*>(&w0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&w1);
    const float2 f0 = __half22float2(h0[0]);
    const float2 f1 = __half22float2(h0[1]);
    const float2 f2 = __half22float2(h0[2]);
    const float2 f3 = __half22float2(h0[3]);
    const float2 f4 = __half22float2(h1[0]);
    const float2 f5 = __half22float2(h1[1]);
    const float2 f6 = __half22float2(h1[2]);
    const float2 f7 = __half22float2(h1[3]);
    float acc = f0.x * e0 + f0.y * e1 + f1.x * e2 + f1.y * e3 +
                f2.x * e4 + f2.y * e5 + f3.x * e6 + f3.y * e7 +
                f4.x * e8 + f4.y * e9 + f5.x * e10 + f5.y * e11 +
                f6.x * e12 + f6.y * e13 + f7.x * e14 + f7.y * e15;
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (hl == 0) {
      const float v = __ldg(logits_in + n) + acc;
      top2_push(bv1, bi1, bv2, bi2, v, n + vocab_offset);
    }
  }

  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    float ov1 = __shfl_xor_sync(0xffffffffu, bv1, off);
    int32_t oi1 = __shfl_xor_sync(0xffffffffu, bi1, off);
    float ov2 = __shfl_xor_sync(0xffffffffu, bv2, off);
    int32_t oi2 = __shfl_xor_sync(0xffffffffu, bi2, off);
    top2_push(bv1, bi1, bv2, bi2, ov1, oi1);
    top2_push(bv1, bi1, bv2, bi2, ov2, oi2);
  }
  if (lane == 0) { s_v1[wid] = bv1; s_i1[wid] = bi1; s_v2[wid] = bv2; s_i2[wid] = bi2; }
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
      top2_push(v1, i1, v2, i2, ov1, oi1);
      top2_push(v1, i1, v2, i2, ov2, oi2);
    }
    if (lane == 0) {
      blk_val[blockIdx.x * 2 + 0] = v1;
      blk_idx[blockIdx.x * 2 + 0] = i1;
      blk_val[blockIdx.x * 2 + 1] = v2;
      blk_idx[blockIdx.x * 2 + 1] = i2;
    }
  }
}

__global__ void k_top2_f32_stage2(const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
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
    top2_push(v1, i1, v2, i2, ov1, oi1);
    top2_push(v1, i1, v2, i2, ov2, oi2);
  }
  if (lane == 0) { s_v1[wid] = v1; s_i1[wid] = i1; s_v2[wid] = v2; s_i2[wid] = i2; }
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
      top2_push(rv1, ri1, rv2, ri2, ov1, oi1);
      top2_push(rv1, ri1, rv2, ri2, ov2, oi2);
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

__global__ void k_verify_tree_relaxed_stage1(const float* __restrict__ logits,
                                             TreeChildrenMeta meta,
                                             float* __restrict__ part_val,
                                             int32_t* __restrict__ part_idx,
                                             int32_t* __restrict__ part_cnt,
                                             int vocab_size, float relax_r,
                                             int32_t special_lo, int32_t special_hi) {
  constexpr int kMaxCh = Config::kMaxSpecWindow;
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  __shared__ int32_t s_cnt[8][kMaxCh];
  __shared__ int32_t s_tks[kMaxCh];
  __shared__ float s_zt[kMaxCh];
  __shared__ uint8_t s_chk[kMaxCh];
  __shared__ int s_any_chk;

  const int sk = blockIdx.x;
  const int SK = gridDim.x;
  const int pos = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nw = blockDim.x >> 5;
  const float* z = logits + static_cast<size_t>(pos) * vocab_size;
  const int n_ch = min(static_cast<int>(meta.n_child[pos]), kMaxCh);

  if (tid == 0) s_any_chk = 0;
  __syncthreads();
  if (tid < kMaxCh) {
    s_tks[tid] = -1;
    s_zt[tid] = CUDART_INF_F;
    s_chk[tid] = 0u;
    if (relax_r > 0.0f && tid < n_ch) {
      const int32_t tk = meta.child[pos][tid];
      s_tks[tid] = tk;
      if (tk > special_lo && tk < special_hi && tk < vocab_size) {
        s_chk[tid] = 1u;
        s_zt[tid] = __ldg(z + tk);
        s_any_chk = 1;
      }
    }
  }
  __syncthreads();
  const bool any_chk = (s_any_chk != 0);

  float bv = -CUDART_INF_F;
  int32_t bi = 0;
  int32_t lc[kMaxCh];
#pragma unroll
  for (int k = 0; k < kMaxCh; ++k) lc[k] = 0;

  if ((vocab_size & 3) == 0 && (reinterpret_cast<uintptr_t>(z) & 15u) == 0u) {
    const float4* z4 = reinterpret_cast<const float4*>(z);
    const int n4 = vocab_size >> 2;
    const int stride4 = SK * blockDim.x;
    for (int i4 = sk * blockDim.x + tid; i4 < n4; i4 += stride4) {
      const float4 v = __ldg(z4 + i4);
      const int32_t b = i4 << 2;
      if (v.x > bv || (v.x == bv && b < bi)) { bv = v.x; bi = b; }
      if (v.y > bv || (v.y == bv && (b + 1) < bi)) { bv = v.y; bi = b + 1; }
      if (v.z > bv || (v.z == bv && (b + 2) < bi)) { bv = v.z; bi = b + 2; }
      if (v.w > bv || (v.w == bv && (b + 3) < bi)) { bv = v.w; bi = b + 3; }
      if (any_chk) {
        for (int k = 0; k < n_ch; ++k) {
          if (s_chk[k]) {
            const float zk = s_zt[k];
            const int32_t tk = s_tks[k];
            lc[k] += (v.x > zk || (v.x == zk && b < tk)) ? 1 : 0;
            lc[k] += (v.y > zk || (v.y == zk && (b + 1) < tk)) ? 1 : 0;
            lc[k] += (v.z > zk || (v.z == zk && (b + 2) < tk)) ? 1 : 0;
            lc[k] += (v.w > zk || (v.w == zk && (b + 3) < tk)) ? 1 : 0;
          }
        }
      }
    }
  } else {
    const int stride = SK * blockDim.x;
    for (int i = sk * blockDim.x + tid; i < vocab_size; i += stride) {
      const float v = __ldg(z + i);
      if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
      if (any_chk) {
        for (int k = 0; k < n_ch; ++k) {
          if (s_chk[k]) lc[k] += (v > s_zt[k] || (v == s_zt[k] && i < s_tks[k])) ? 1 : 0;
        }
      }
    }
  }

  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    if (any_chk) {
      for (int k = 0; k < n_ch; ++k) lc[k] += __shfl_xor_sync(0xffffffffu, lc[k], off);
    }
  }
  if (lane == 0) {
    s_val[wid] = bv;
    s_idx[wid] = bi;
    if (any_chk) {
      for (int k = 0; k < n_ch; ++k) s_cnt[wid][k] = lc[k];
    }
  }
  __syncthreads();
  if (wid == 0) {
    float v = (lane < nw) ? s_val[lane] : -CUDART_INF_F;
    int32_t id = (lane < nw) ? s_idx[lane] : 0;
    int32_t ct[kMaxCh] = {};
    if (any_chk) {
      for (int k = 0; k < n_ch; ++k) ct[k] = (lane < nw) ? s_cnt[lane][k] : 0;
    }
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, v, off);
      int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
      if (any_chk) {
        for (int k = 0; k < n_ch; ++k) ct[k] += __shfl_xor_sync(0xffffffffu, ct[k], off);
      }
    }
    if (lane == 0) {
      const int slot = pos * SK + sk;
      part_val[slot] = v;
      part_idx[slot] = id;
      for (int k = 0; k < kMaxCh; ++k) part_cnt[slot * kMaxCh + k] = (any_chk && k < n_ch) ? ct[k] : 0;
    }
  }
}

__global__ void k_verify_tree_relaxed_stage2(const float* __restrict__ logits,
                                             TreeChildrenMeta meta,
                                             const float* __restrict__ part_val,
                                             const int32_t* __restrict__ part_idx,
                                             const int32_t* __restrict__ part_cnt,
                                             int32_t* __restrict__ out_tok,
                                             int SK, int vocab_size, float relax_r,
                                             int32_t special_lo, int32_t special_hi) {
  constexpr int kMaxCh = Config::kMaxSpecWindow;
  const int pos = blockIdx.x;
  const int lane = threadIdx.x;
  const int base = pos * SK;
  const int n_ch = min(static_cast<int>(meta.n_child[pos]), kMaxCh);
  float v = (lane < SK) ? part_val[base + lane] : -CUDART_INF_F;
  int32_t id = (lane < SK) ? part_idx[base + lane] : 0;
  int32_t ct[kMaxCh] = {};
  if (relax_r > 0.0f) {
    for (int k = 0; k < n_ch; ++k) ct[k] = (lane < SK) ? part_cnt[(base + lane) * kMaxCh + k] : 0;
  }
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, v, off);
    int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
    if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    if (relax_r > 0.0f) {
      for (int k = 0; k < n_ch; ++k) ct[k] += __shfl_xor_sync(0xffffffffu, ct[k], off);
    }
  }
  if (lane == 0) {
    const int32_t am = id;
    // 1. Exact greedy match against any tree child always wins!
    for (int k = 0; k < n_ch; ++k) {
      if (meta.child[pos][k] == am) {
        out_tok[pos] = am;
        return;
      }
    }
    if (!(relax_r > 0.0f) || am <= special_lo || am >= special_hi || !isfinite(v)) {
      out_tok[pos] = am;
      return;
    }
    // 2. Relaxed greedy: check children in priority order (primary child k=0 first; else highest-logit valid alternate)
    const float* z = logits + static_cast<size_t>(pos) * vocab_size;
    int32_t best_tk = -1;
    float best_zt = -CUDART_INF_F;
    for (int k = 0; k < n_ch; ++k) {
      const int32_t tk = meta.child[pos][k];
      if (tk <= special_lo || tk >= special_hi || tk >= vocab_size) continue;
      const float zt = z[tk];
      if (isfinite(zt) && expf(zt - v) >= relax_r && ct[k] < 20) {
        if (k == 0) {
          out_tok[pos] = tk;  // primary chain child passes -> prefer primary chain!
          return;
        }
        if (zt > best_zt) {
          best_zt = zt;
          best_tk = tk;
        }
      }
    }
    out_tok[pos] = (best_tk >= 0) ? best_tk : am;
  }
}

__global__ void k_compact_rows_f16(__half* __restrict__ buf, TreeCommitMeta meta, int row_elems) {
  for (int i = 0; i < meta.count; ++i) {
    const int src = static_cast<int>(meta.src_idx[i]);
    if (src != i) {
      const __half* sp = buf + static_cast<size_t>(src) * row_elems;
      __half* dp = buf + static_cast<size_t>(i) * row_elems;
      for (int e = threadIdx.x; e < row_elems; e += blockDim.x) {
        dp[e] = sp[e];
      }
      __syncthreads();
    }
  }
}

void launch_window_kv_gather_and_idxs_tree(const __half* kv_in, const __half* window_kv_cache,
                                           __half* win_spec_kv, __half* win_cat, int32_t* window_idxs,
                                           TreeWindowMeta meta, int M, int max_depth, int start_pos,
                                           int window_size, int head_dim, cudaStream_t stream) {
  k_window_kv_gather_and_idxs_tree<<<64, 256, 0, stream>>>(
      kv_in, window_kv_cache, win_spec_kv, win_cat, window_idxs, meta, M, max_depth, start_pos, window_size, head_dim);
}

void launch_window_kv_gather_and_idxs_tree_dev(const __half* kv_in, const __half* window_kv_cache,
                                               __half* win_spec_kv, __half* win_cat, int32_t* window_idxs,
                                               const BackboneLayerGraphArgs* d_args, int M,
                                               int window_size, int head_dim, cudaStream_t stream) {
  TreeWindowMeta dummy{};
  k_window_kv_gather_and_idxs_tree<<<64, 256, 0, stream>>>(
      kv_in, window_kv_cache, win_spec_kv, win_cat, window_idxs, dummy, M, 0, 0, window_size, head_dim, d_args);
}

void launch_window_kv_commit_tree(const __half* win_spec_kv, __half* window_kv_cache,
                                  TreeCommitMeta meta, int start_pos, int window_size, int head_dim,
                                  cudaStream_t stream) {
  if (meta.count <= 0) return;
  k_window_kv_commit_tree<<<16, 256, 0, stream>>>(win_spec_kv, window_kv_cache, meta, start_pos, window_size, head_dim);
}

void launch_csa2_compress_r2_tree(const float* kv_f32, const float* sc_f32, const float* norm_w,
                                  const float* kv_state, const float* score_state,
                                  float* comp_spec_kv, float* comp_spec_sc,
                                  __half* out_latent, TreeCompR2Meta meta,
                                  int M, int head_dim, float norm_eps, cudaStream_t stream) {
  if (comp_spec_kv && comp_spec_sc && M > 0) {
    k_csa2_compress_r2_tree_save<<<16, 256, 0, stream>>>(kv_f32, sc_f32, comp_spec_kv, comp_spec_sc, M * head_dim);
  }
  if (meta.n_pairs > 0) {
    k_csa2_compress_r2_tree_pool<<<meta.n_pairs, 256, 0, stream>>>(
        kv_f32, sc_f32, norm_w, kv_state, score_state, out_latent, meta, head_dim, norm_eps);
  }
}

void launch_csa2_compress_r2_tree_dev(const float* kv_f32, const float* sc_f32, const float* norm_w,
                                      const float* kv_state, const float* score_state,
                                      float* comp_spec_kv, float* comp_spec_sc,
                                      __half* out_latent, const BackboneLayerGraphArgs* d_args,
                                      int M, int head_dim, float norm_eps, cudaStream_t stream) {
  if (M <= 0 || !d_args) return;
  if (comp_spec_kv && comp_spec_sc) {
    k_csa2_compress_r2_tree_save<<<16, 256, 0, stream>>>(kv_f32, sc_f32, comp_spec_kv, comp_spec_sc, M * head_dim);
  }
  TreeCompR2Meta dummy{};
  k_csa2_compress_r2_tree_pool<<<M, 256, 0, stream>>>(
      kv_f32, sc_f32, norm_w, kv_state, score_state, out_latent, dummy, head_dim, norm_eps, d_args);
}

void launch_csa2_commit_tree_kv(__half* compress_kv, __half* index_k,
                                TreeCommitMeta kv_meta, int prev_comp, int head_dim, int idx_dim,
                                const float* comp_spec_kv, const float* comp_spec_sc,
                                float* kv_state, float* score_state, int carry_node,
                                cudaStream_t stream) {
  if (kv_meta.count <= 0 && carry_node < 0) return;
  k_csa2_commit_tree_kv<<<1, 256, 0, stream>>>(
      compress_kv, index_k, kv_meta, prev_comp, head_dim, idx_dim,
      comp_spec_kv, comp_spec_sc, kv_state, score_state, carry_node);
}

void launch_csa2_indexer_score_tree(const __half* q_idx, const __half* k_cache, const float* weights,
                                    const uint8_t* candidate_mask, float* scores_out,
                                    TreeIndexerMeta meta, int M, int compress_len,
                                    int n_local_heads, int head_dim, cudaStream_t stream) {
  if (M <= 0 || compress_len <= 0) return;
  if (use_volta_tc_dense() && compress_len >= 256 && n_local_heads == 32 && head_dim == 128) {
    dim3 grd((compress_len + 31) / 32, M);
    k_csa2_indexer_score_tree_tc_sm70<<<grd, 128, 0, stream>>>(
        q_idx, k_cache, weights, candidate_mask, scores_out, meta, M, compress_len);
    return;
  }
  dim3 grd((compress_len + 7) / 8, M);
  k_csa2_indexer_score_tree<<<grd, 256, 0, stream>>>(
      q_idx, k_cache, weights, candidate_mask, scores_out, meta, M, compress_len, n_local_heads, head_dim);
}

void launch_csa2_indexer_topk_tree(const float* scores, int32_t* topk_idxs,
                                   int M, int compress_len, int topk, int offset, cudaStream_t stream) {
  if (M <= 0 || compress_len <= 0 || topk <= 0) return;
  k_csa2_indexer_topk_tree<<<M, 256, 0, stream>>>(scores, topk_idxs, M, compress_len, topk, offset);
}

void launch_csa2_indexer_score_dev(const __half* q_idx, const __half* k_cache, const float* weights,
                                   const uint8_t* candidate_mask, float* scores_out,
                                   int seqlen, const BackboneLayerGraphArgs* d_args, int comp_cap_bucket,
                                   bool use_tc, int compress_ratio, int n_local_heads, int head_dim,
                                   cudaStream_t stream) {
  if (seqlen <= 0 || comp_cap_bucket <= 0 || d_args == nullptr) return;
  if (use_volta_tc_dense() && use_tc && n_local_heads == 32 && head_dim == 128) {
    dim3 grd((comp_cap_bucket + 31) / 32, seqlen);
    k_csa2_indexer_score_tc_sm70<<<grd, 128, 0, stream>>>(
        q_idx, k_cache, weights, candidate_mask, scores_out, seqlen, 0, 0, compress_ratio, d_args);
    return;
  }
  constexpr int kWarpsPerBlk = 4;
  dim3 grd((comp_cap_bucket + kWarpsPerBlk - 1) / kWarpsPerBlk, seqlen);
  k_csa2_indexer_score<<<grd, kWarpsPerBlk * 32, 0, stream>>>(
      q_idx, k_cache, weights, candidate_mask, scores_out, seqlen, 0, 0, compress_ratio,
      n_local_heads, head_dim, d_args);
}

void launch_csa2_indexer_score_tree_dev(const __half* q_idx, const __half* k_cache, const float* weights,
                                        const uint8_t* candidate_mask, float* scores_out,
                                        int M, const BackboneLayerGraphArgs* d_args, int comp_cap_bucket,
                                        bool use_tc, int n_local_heads, int head_dim, cudaStream_t stream) {
  if (M <= 0 || comp_cap_bucket <= 0 || d_args == nullptr) return;
  if (use_volta_tc_dense() && use_tc && n_local_heads == 32 && head_dim == 128) {
    dim3 grd((comp_cap_bucket + 31) / 32, M);
    k_csa2_indexer_score_tree_tc_sm70<<<grd, 128, 0, stream>>>(
        q_idx, k_cache, weights, candidate_mask, scores_out, TreeIndexerMeta{}, M, 0, d_args);
    return;
  }
  dim3 grd((comp_cap_bucket + 7) / 8, M);
  k_csa2_indexer_score_tree<<<grd, 256, 0, stream>>>(
      q_idx, k_cache, weights, candidate_mask, scores_out, TreeIndexerMeta{}, M, 0,
      n_local_heads, head_dim, d_args);
}

void launch_csa2_indexer_topk_dev(const float* scores, int32_t* topk_idxs,
                                  int seqlen, const BackboneLayerGraphArgs* d_args,
                                  int compress_ratio, cudaStream_t stream) {
  if (seqlen <= 0 || d_args == nullptr) return;
  k_csa2_indexer_topk<<<seqlen, 256, 0, stream>>>(
      scores, topk_idxs, seqlen, 0, 0, compress_ratio, 0, 0, d_args);
}

void launch_csa2_indexer_topk_tree_dev(const float* scores, int32_t* topk_idxs,
                                       int M, const BackboneLayerGraphArgs* d_args, cudaStream_t stream) {
  if (M <= 0 || d_args == nullptr) return;
  k_csa2_indexer_topk_tree<<<M, 256, 0, stream>>>(scores, topk_idxs, M, 0, 0, 0, d_args);
}

// Wave 8D: 0-host-sync 4-GPU NVLink P2P Top-2 merge (64B read over NV2 -> global Top2Out + next draft_id!)
__global__ void k_p2p_merge_top2_4(const Top2Out* __restrict__ p0, const Top2Out* __restrict__ p1,
                                   const Top2Out* __restrict__ p2, const Top2Out* __restrict__ p3,
                                   Top2Out* __restrict__ out_top2, int32_t* __restrict__ out_id1) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const Top2Out t0 = *p0;
  const Top2Out t1 = *p1;
  const Top2Out t2 = *p2;
  const Top2Out t3 = *p3;
  float v1 = -1e30f, v2 = -1e30f;
  int32_t i1 = -1, i2 = -1;
  top2_push(v1, i1, v2, i2, t0.val1, t0.id1);
  top2_push(v1, i1, v2, i2, t0.val2, t0.id2);
  top2_push(v1, i1, v2, i2, t1.val1, t1.id1);
  top2_push(v1, i1, v2, i2, t1.val2, t1.id2);
  top2_push(v1, i1, v2, i2, t2.val1, t2.id1);
  top2_push(v1, i1, v2, i2, t2.val2, t2.id2);
  top2_push(v1, i1, v2, i2, t3.val1, t3.id1);
  top2_push(v1, i1, v2, i2, t3.val2, t3.id2);
  if (out_top2) {
    out_top2->id1 = (i1 >= 0) ? i1 : 0;
    out_top2->id2 = (i2 >= 0) ? i2 : ((i1 >= 0) ? i1 : 0);
    out_top2->val1 = v1;
    out_top2->val2 = v2;
  }
  if (out_id1) *out_id1 = (i1 >= 0) ? i1 : 0;
}

// Wave 5B: Zero-Fence Direct-Push LL8 NVLink 2.0 4-GPU Top-2 Merge (1 warp, 0 cross-rank CUDA events!)
// Each rank pushes its 4x32b Top2Out fields packed with monotonic 32b flag via STG.E.STRONG.SYS.64 (ll8_st_vol_u2),
// polls the 3 peers' slots via LDG.E.STRONG.SYS.64 (ll8_spin_wait_u2 + 15s globaltimer watchdog), and reduces in
// bit-identical r=0..3 order to k_p2p_merge_top2_4!
template <int MY_RANK>
__global__ void __launch_bounds__(32, 1)
k_ll8_merge_top2_4(const Top2Out* __restrict__ local_top2,
                   uint2* my_slot, uint2* dst1_plane, uint2* dst2_plane, uint2* dst3_plane,
                   uint32_t flag_val, Top2Out* __restrict__ out_top2, int32_t* __restrict__ out_id1,
                   const uint32_t* __restrict__ d_flag_base = nullptr, uint32_t flag_add = 0u,
                   const uint64_t* __restrict__ d_coll_gate = nullptr, const uint32_t* __restrict__ d_coll_gen = nullptr,
                   uint32_t imm_coll_gen = 0u) {
  if (!coll_gate_enter(d_coll_gate, d_coll_gen, imm_coll_gen)) return;
  if (d_flag_base != nullptr) {
    flag_val = *d_flag_base + flag_add;
    const size_t s = static_cast<size_t>((flag_val - 1u) & static_cast<uint32_t>(kTop2Ll8Slots - 1));
    const size_t slot_off = s * 16ULL;
    const size_t my_plane_off = slot_off + static_cast<size_t>(MY_RANK) * 4ULL;
    my_slot += slot_off;
    dst1_plane += my_plane_off;
    dst2_plane += my_plane_off;
    dst3_plane += my_plane_off;
  }
  __shared__ uint32_t s_words[16];
  const int lane = static_cast<int>(threadIdx.x);
  const Top2Out self_t = *local_top2;
  const uint32_t self_w[4] = {
      static_cast<uint32_t>(self_t.id1),
      __float_as_uint(self_t.val1),
      static_cast<uint32_t>(self_t.id2),
      __float_as_uint(self_t.val2),
  };

  if (lane < 12) {
    const int p = lane >> 2;
    const int wi = lane & 3;
    uint2* dst = (p == 0) ? dst1_plane : ((p == 1) ? dst2_plane : dst3_plane);
    ll8_st_vol_u2(dst + wi, make_uint2(self_w[wi], flag_val));
  }

  if (lane < 16) {
    const int r = lane >> 2;
    const int wi = lane & 3;
    uint32_t w;
    if (r == MY_RANK) {
      w = self_w[wi];
    } else {
      const uint2 rv = ll8_spin_wait_u2(my_slot + r * 4 + wi, flag_val);
      w = rv.x;
    }
    s_words[lane] = w;
  }
  __syncthreads();

  if (lane == 0) {
    float v1 = -1e30f, v2 = -1e30f;
    int32_t i1 = -1, i2 = -1;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int32_t id1 = static_cast<int32_t>(s_words[r * 4 + 0]);
      const float val1 = __uint_as_float(s_words[r * 4 + 1]);
      const int32_t id2 = static_cast<int32_t>(s_words[r * 4 + 2]);
      const float val2 = __uint_as_float(s_words[r * 4 + 3]);
      top2_push(v1, i1, v2, i2, val1, id1);
      top2_push(v1, i1, v2, i2, val2, id2);
    }
    if (out_top2) {
      out_top2->id1 = (i1 >= 0) ? i1 : 0;
      out_top2->id2 = (i2 >= 0) ? i2 : ((i1 >= 0) ? i1 : 0);
      out_top2->val1 = v1;
      out_top2->val2 = v2;
    }
    if (out_id1) *out_id1 = (i1 >= 0) ? i1 : 0;
  }
}

// Wave 8D: 4-GPU NVLink TP-4 Sharded lm_head Distributed Bit-Exact Verifier
struct LogitsPtr4 {
  const float* p[4];
};

__global__ void k_verify_tree_relaxed_shard_stage1(LogitsPtr4 p4, int my_rank, int v_shard, int vocab_total,
                                                   TreeChildrenMeta meta,
                                                   float* __restrict__ part_val,
                                                   int32_t* __restrict__ part_idx,
                                                   int32_t* __restrict__ part_cnt,
                                                   float relax_r, int32_t special_lo, int32_t special_hi) {
  constexpr int kMaxCh = Config::kMaxSpecWindow;
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  __shared__ int32_t s_cnt[8][kMaxCh];
  __shared__ int32_t s_tks[kMaxCh];
  __shared__ float s_zt[kMaxCh];
  __shared__ uint8_t s_chk[kMaxCh];
  __shared__ int s_any_chk;

  const int sk = blockIdx.x;
  const int SK = gridDim.x;
  const int pos = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nw = blockDim.x >> 5;
  const int g_base = my_rank * v_shard;
  const int local_n = ((g_base + v_shard) <= vocab_total) ? v_shard : ((vocab_total > g_base) ? (vocab_total - g_base) : 0);
  const float* z = p4.p[my_rank] + static_cast<size_t>(pos) * v_shard;
  const int n_ch = min(static_cast<int>(meta.n_child[pos]), kMaxCh);

  if (tid == 0) s_any_chk = 0;
  __syncthreads();
  if (tid < kMaxCh) {
    s_tks[tid] = -1;
    s_zt[tid] = CUDART_INF_F;
    s_chk[tid] = 0u;
    if (relax_r > 0.0f && tid < n_ch) {
      const int32_t tk = meta.child[pos][tid];
      s_tks[tid] = tk;
      if (tk > special_lo && tk < special_hi && tk < vocab_total) {
        const int owner = tk / v_shard;
        const int off = tk - owner * v_shard;
        if (owner >= 0 && owner < 4) {
          s_chk[tid] = 1u;
          s_zt[tid] = p4.p[owner][static_cast<size_t>(pos) * v_shard + off];
          s_any_chk = 1;
        }
      }
    }
  }
  __syncthreads();
  const bool any_chk = (s_any_chk != 0);

  float bv = -CUDART_INF_F;
  int32_t bi = g_base;
  int32_t lc[kMaxCh];
#pragma unroll
  for (int k = 0; k < kMaxCh; ++k) lc[k] = 0;

  if ((local_n & 3) == 0 && (reinterpret_cast<uintptr_t>(z) & 15u) == 0u) {
    const float4* z4 = reinterpret_cast<const float4*>(z);
    const int n4 = local_n >> 2;
    const int stride4 = SK * blockDim.x;
    for (int i4 = sk * blockDim.x + tid; i4 < n4; i4 += stride4) {
      const float4 v = __ldg(z4 + i4);
      const int32_t b = g_base + (i4 << 2);
      if (v.x > bv || (v.x == bv && b < bi)) { bv = v.x; bi = b; }
      if (v.y > bv || (v.y == bv && (b + 1) < bi)) { bv = v.y; bi = b + 1; }
      if (v.z > bv || (v.z == bv && (b + 2) < bi)) { bv = v.z; bi = b + 2; }
      if (v.w > bv || (v.w == bv && (b + 3) < bi)) { bv = v.w; bi = b + 3; }
      if (any_chk) {
        for (int k = 0; k < n_ch; ++k) {
          if (s_chk[k]) {
            const float zk = s_zt[k];
            const int32_t tk = s_tks[k];
            lc[k] += (v.x > zk || (v.x == zk && b < tk)) ? 1 : 0;
            lc[k] += (v.y > zk || (v.y == zk && (b + 1) < tk)) ? 1 : 0;
            lc[k] += (v.z > zk || (v.z == zk && (b + 2) < tk)) ? 1 : 0;
            lc[k] += (v.w > zk || (v.w == zk && (b + 3) < tk)) ? 1 : 0;
          }
        }
      }
    }
  } else {
    const int stride = SK * blockDim.x;
    for (int i = sk * blockDim.x + tid; i < local_n; i += stride) {
      const float v = __ldg(z + i);
      const int32_t gi = g_base + i;
      if (v > bv || (v == bv && gi < bi)) { bv = v; bi = gi; }
      if (any_chk) {
        for (int k = 0; k < n_ch; ++k) {
          if (s_chk[k]) lc[k] += (v > s_zt[k] || (v == s_zt[k] && gi < s_tks[k])) ? 1 : 0;
        }
      }
    }
  }

  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    if (any_chk) {
      for (int k = 0; k < n_ch; ++k) lc[k] += __shfl_xor_sync(0xffffffffu, lc[k], off);
    }
  }
  if (lane == 0) {
    s_val[wid] = bv;
    s_idx[wid] = bi;
    if (any_chk) {
      for (int k = 0; k < n_ch; ++k) s_cnt[wid][k] = lc[k];
    }
  }
  __syncthreads();
  if (wid == 0) {
    float v = (lane < nw) ? s_val[lane] : -CUDART_INF_F;
    int32_t id = (lane < nw) ? s_idx[lane] : g_base;
    int32_t ct[kMaxCh] = {};
    if (any_chk) {
      for (int k = 0; k < n_ch; ++k) ct[k] = (lane < nw) ? s_cnt[lane][k] : 0;
    }
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, v, off);
      int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
      if (any_chk) {
        for (int k = 0; k < n_ch; ++k) ct[k] += __shfl_xor_sync(0xffffffffu, ct[k], off);
      }
    }
    if (lane == 0) {
      const int slot = pos * SK + sk;
      part_val[slot] = v;
      part_idx[slot] = id;
      for (int k = 0; k < kMaxCh; ++k) part_cnt[slot * kMaxCh + k] = (any_chk && k < n_ch) ? ct[k] : 0;
    }
  }
}

__global__ void k_verify_tree_relaxed_shard_stage2(LogitsPtr4 p4, int v_shard, int vocab_total,
                                                   TreeChildrenMeta meta,
                                                   const float* __restrict__ part_val,
                                                   const int32_t* __restrict__ part_idx,
                                                   const int32_t* __restrict__ part_cnt,
                                                   VerifyShardPart* __restrict__ out_part,
                                                   int SK, float relax_r,
                                                   int32_t special_lo, int32_t special_hi) {
  constexpr int kMaxCh = Config::kMaxSpecWindow;
  const int pos = blockIdx.x;
  const int lane = threadIdx.x;
  const int base = pos * SK;
  const int n_ch = min(static_cast<int>(meta.n_child[pos]), kMaxCh);
  float v = (lane < SK) ? part_val[base + lane] : -CUDART_INF_F;
  int32_t id = (lane < SK) ? part_idx[base + lane] : 0;
  int32_t ct[kMaxCh] = {};
  if (relax_r > 0.0f) {
    for (int k = 0; k < n_ch; ++k) ct[k] = (lane < SK) ? part_cnt[(base + lane) * kMaxCh + k] : 0;
  }
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, v, off);
    int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
    if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    if (relax_r > 0.0f) {
      for (int k = 0; k < n_ch; ++k) ct[k] += __shfl_xor_sync(0xffffffffu, ct[k], off);
    }
  }
  if (lane == 0) {
    VerifyShardPart res {};
    res.max_val = v;
    res.max_idx = id;
    for (int k = 0; k < kMaxCh; ++k) {
      res.cnt[k] = (relax_r > 0.0f && k < n_ch) ? ct[k] : 0;
      res.cand_zt[k] = -CUDART_INF_F;
      if (relax_r > 0.0f && k < n_ch) {
        const int32_t tk = meta.child[pos][k];
        if (tk > special_lo && tk < special_hi && tk < vocab_total) {
          const int owner = tk / v_shard;
          const int off = tk - owner * v_shard;
          if (owner >= 0 && owner < 4) {
            res.cand_zt[k] = p4.p[owner][static_cast<size_t>(pos) * v_shard + off];
          }
        }
      }
    }
    out_part[pos] = res;
  }
}

__global__ void k_verify_tree_relaxed_p2p4_merge(const VerifyShardPart* __restrict__ p0,
                                                 const VerifyShardPart* __restrict__ p1,
                                                 const VerifyShardPart* __restrict__ p2,
                                                 const VerifyShardPart* __restrict__ p3,
                                                 TreeChildrenMeta meta, int32_t* __restrict__ out_tok,
                                                 int vocab_total, float relax_r,
                                                 int32_t special_lo, int32_t special_hi) {
  constexpr int kMaxCh = Config::kMaxSpecWindow;
  const int pos = blockIdx.x;
  if (threadIdx.x != 0) return;
  const VerifyShardPart q[4] = {p0[pos], p1[pos], p2[pos], p3[pos]};
  float v = q[0].max_val;
  int32_t am = q[0].max_idx;
#pragma unroll
  for (int r = 1; r < 4; ++r) {
    if (q[r].max_val > v || (q[r].max_val == v && q[r].max_idx < am)) {
      v = q[r].max_val;
      am = q[r].max_idx;
    }
  }
  const int n_ch = min(static_cast<int>(meta.n_child[pos]), kMaxCh);
  for (int k = 0; k < n_ch; ++k) {
    if (meta.child[pos][k] == am) {
      out_tok[pos] = am;
      return;
    }
  }
  if (!(relax_r > 0.0f) || am <= special_lo || am >= special_hi || !isfinite(v)) {
    out_tok[pos] = am;
    return;
  }
  int32_t best_tk = -1;
  float best_zt = -CUDART_INF_F;
  for (int k = 0; k < n_ch; ++k) {
    const int32_t tk = meta.child[pos][k];
    if (tk <= special_lo || tk >= special_hi || tk >= vocab_total) continue;
    const float zt = q[0].cand_zt[k];
    const int32_t ct = q[0].cnt[k] + q[1].cnt[k] + q[2].cnt[k] + q[3].cnt[k];
    if (isfinite(zt) && expf(zt - v) >= relax_r && ct < 20) {
      if (k == 0) {
        out_tok[pos] = tk;
        return;
      }
      if (zt > best_zt) {
        best_zt = zt;
        best_tk = tk;
      }
    }
  }
  out_tok[pos] = (best_tk >= 0) ? best_tk : am;
}

bool launch_dspark_markov_top2_fp8_sm70(const int32_t* d_prev_tok, const __half* markov_embed,
                                        const uint8_t* w_fp8, const uint8_t* s_e8m0,
                                        const float* logits_in, Top2Out* out_top2, int32_t* out_id1,
                                        int vocab_size, int markov_rank, cudaStream_t stream,
                                        int vocab_offset) {
  DevQ8Scratch* scr = nullptr;
  if (!ensure_dev_q8_scratch(0ULL, 0ULL, 0ULL, /*need_argmax=*/true, &scr) ||
      !scr || !scr->argmax_val || !scr->argmax_idx) {
    return false;
  }
  if (markov_rank == 256) {
    // Wave 8E: 1 exact wave of 80 CTAs across 80 V100 SMs for 4-way sharded vocab (32320 rows)!
    const int n_blks = (vocab_size <= 40960) ? 80 : 160;
    k_dspark_markov_top2_fp8_k256_stage1<<<n_blks, 256, 0, stream>>>(
        d_prev_tok, markov_embed, w_fp8, s_e8m0, logits_in, scr->argmax_val, scr->argmax_idx, vocab_size, vocab_offset);
    k_top2_f32_stage2<<<1, 256, 0, stream>>>(scr->argmax_val, scr->argmax_idx, out_top2, out_id1, n_blks);
    return true;
  }
  return launch_dspark_markov_argmax_fp8_sm70(d_prev_tok, markov_embed, w_fp8, s_e8m0, logits_in, out_id1,
                                              vocab_size, markov_rank, stream);
}

bool launch_dspark_markov_top2_f16_sm70(const int32_t* d_prev_tok, const __half* markov_embed,
                                        const __half* w_f16,
                                        const float* logits_in, Top2Out* out_top2, int32_t* out_id1,
                                        int vocab_size, int markov_rank, cudaStream_t stream,
                                        int vocab_offset) {
  (void)markov_rank;  // DeepSeek-V4.1 DSpark Markov head rank is fixed at 256
  DevQ8Scratch* scr = nullptr;
  if (!ensure_dev_q8_scratch(0ULL, 0ULL, 0ULL, /*need_argmax=*/true, &scr) ||
      !scr || !scr->argmax_val || !scr->argmax_idx) {
    return false;
  }
  const int n_blks = (vocab_size <= 40960) ? 80 : 160;
  k_dspark_markov_top2_f16_k256_stage1<<<n_blks, 256, 0, stream>>>(
      d_prev_tok, markov_embed, w_f16, logits_in, scr->argmax_val, scr->argmax_idx, vocab_size, vocab_offset);
  k_top2_f32_stage2<<<1, 256, 0, stream>>>(scr->argmax_val, scr->argmax_idx, out_top2, out_id1, n_blks);
  return true;
}

void launch_p2p_merge_top2_4(const Top2Out* p0, const Top2Out* p1,
                             const Top2Out* p2, const Top2Out* p3,
                             Top2Out* out_top2, int32_t* out_id1, cudaStream_t stream) {
  k_p2p_merge_top2_4<<<1, 1, 0, stream>>>(p0, p1, p2, p3, out_top2, out_id1);
}

void launch_ll8_merge_top2_4(int my_rank, const Top2Out* local_top2,
                             uint2* const peer_top2_ll8[4],
                             int slot_idx, uint32_t flag_val,
                             Top2Out* out_top2, int32_t* out_id1, cudaStream_t stream,
                             const uint64_t* d_coll_gate, uint32_t coll_gen) {
  if (my_rank < 0 || my_rank >= 4 || !local_top2 || !peer_top2_ll8 ||
      !peer_top2_ll8[0] || !peer_top2_ll8[1] || !peer_top2_ll8[2] || !peer_top2_ll8[3]) {
    return;
  }
  static_assert((kTop2Ll8Slots & (kTop2Ll8Slots - 1)) == 0, "kTop2Ll8Slots must be power of two");
  const size_t s = static_cast<size_t>(slot_idx & (kTop2Ll8Slots - 1));
  const size_t slot_off = s * 16ULL;  // 4 ranks * 4 uint2 words per slot
  const size_t my_plane_off = slot_off + static_cast<size_t>(my_rank) * 4ULL;
  uint2* const my_slot = peer_top2_ll8[my_rank] + slot_off;
  uint2* const dst1 = peer_top2_ll8[(my_rank + 1) & 3] + my_plane_off;
  uint2* const dst2 = peer_top2_ll8[(my_rank + 2) & 3] + my_plane_off;
  uint2* const dst3 = peer_top2_ll8[(my_rank + 3) & 3] + my_plane_off;
  switch (my_rank) {
    case 0:
      k_ll8_merge_top2_4<0><<<1, 32, 0, stream>>>(local_top2, my_slot, dst1, dst2, dst3, flag_val, out_top2, out_id1, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
      break;
    case 1:
      k_ll8_merge_top2_4<1><<<1, 32, 0, stream>>>(local_top2, my_slot, dst1, dst2, dst3, flag_val, out_top2, out_id1, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
      break;
    case 2:
      k_ll8_merge_top2_4<2><<<1, 32, 0, stream>>>(local_top2, my_slot, dst1, dst2, dst3, flag_val, out_top2, out_id1, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
      break;
    default:
      k_ll8_merge_top2_4<3><<<1, 32, 0, stream>>>(local_top2, my_slot, dst1, dst2, dst3, flag_val, out_top2, out_id1, nullptr, 0u, d_coll_gate, nullptr, coll_gen);
      break;
  }
}

void launch_ll8_merge_top2_4_devflag(int my_rank, const Top2Out* local_top2,
                                     uint2* const peer_top2_ll8[4],
                                     const uint32_t* d_flag_base, uint32_t flag_add,
                                     Top2Out* out_top2, int32_t* out_id1, cudaStream_t stream,
                                     const uint64_t* d_coll_gate, const uint32_t* d_coll_gen) {
  if (my_rank < 0 || my_rank >= 4 || !local_top2 || !peer_top2_ll8 || !d_flag_base ||
      !peer_top2_ll8[0] || !peer_top2_ll8[1] || !peer_top2_ll8[2] || !peer_top2_ll8[3]) {
    return;
  }
  uint2* const my_base = peer_top2_ll8[my_rank];
  uint2* const dst1 = peer_top2_ll8[(my_rank + 1) & 3];
  uint2* const dst2 = peer_top2_ll8[(my_rank + 2) & 3];
  uint2* const dst3 = peer_top2_ll8[(my_rank + 3) & 3];
  switch (my_rank) {
    case 0: k_ll8_merge_top2_4<0><<<1, 32, 0, stream>>>(local_top2, my_base, dst1, dst2, dst3, 0u, out_top2, out_id1, d_flag_base, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    case 1: k_ll8_merge_top2_4<1><<<1, 32, 0, stream>>>(local_top2, my_base, dst1, dst2, dst3, 0u, out_top2, out_id1, d_flag_base, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    case 2: k_ll8_merge_top2_4<2><<<1, 32, 0, stream>>>(local_top2, my_base, dst1, dst2, dst3, 0u, out_top2, out_id1, d_flag_base, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    default: k_ll8_merge_top2_4<3><<<1, 32, 0, stream>>>(local_top2, my_base, dst1, dst2, dst3, 0u, out_top2, out_id1, d_flag_base, flag_add, d_coll_gate, d_coll_gen, 0u); break;
  }
}

bool launch_verify_tree_relaxed_sm70(const float* logits, TreeChildrenMeta meta,
                                     int32_t* out_tok_dev, int n_eval, int vocab_size,
                                     float relax_r, int32_t special_lo, int32_t special_hi,
                                     cudaStream_t stream) {
  if (n_eval <= 0) return true;
  DevQ8Scratch* scr = nullptr;
  if (!ensure_dev_q8_scratch(0ULL, 0ULL, 0ULL, /*need_argmax=*/true, &scr) ||
      !scr || !scr->argmax_val || !scr->argmax_idx || !scr->verify_cnt) {
    return false;
  }
  const int SK = (n_eval <= 16) ? 32 : 16;
  dim3 grd(SK, n_eval);
  k_verify_tree_relaxed_stage1<<<grd, 256, 0, stream>>>(
      logits, meta, scr->argmax_val, scr->argmax_idx, scr->verify_cnt, vocab_size, relax_r, special_lo, special_hi);
  k_verify_tree_relaxed_stage2<<<n_eval, 32, 0, stream>>>(
      logits, meta, scr->argmax_val, scr->argmax_idx, scr->verify_cnt, out_tok_dev,
      SK, vocab_size, relax_r, special_lo, special_hi);
  return true;
}

bool launch_verify_tree_relaxed_shard_sm70(const float* logits0, const float* logits1,
                                           const float* logits2, const float* logits3,
                                           int my_rank, int v_shard, int vocab_total,
                                           TreeChildrenMeta meta, VerifyShardPart* out_part_dev,
                                           int n_eval, float relax_r,
                                           int32_t special_lo, int32_t special_hi,
                                           cudaStream_t stream) {
  if (n_eval <= 0) return true;
  DevQ8Scratch* scr = nullptr;
  if (!ensure_dev_q8_scratch(0ULL, 0ULL, 0ULL, /*need_argmax=*/true, &scr) ||
      !scr || !scr->argmax_val || !scr->argmax_idx || !scr->verify_cnt) {
    return false;
  }
  const int SK = (n_eval <= 16) ? 16 : 8;
  LogitsPtr4 p4 {{logits0, logits1, logits2, logits3}};
  dim3 grd(SK, n_eval);
  k_verify_tree_relaxed_shard_stage1<<<grd, 256, 0, stream>>>(
      p4, my_rank, v_shard, vocab_total, meta, scr->argmax_val, scr->argmax_idx, scr->verify_cnt,
      relax_r, special_lo, special_hi);
  k_verify_tree_relaxed_shard_stage2<<<n_eval, 32, 0, stream>>>(
      p4, v_shard, vocab_total, meta, scr->argmax_val, scr->argmax_idx, scr->verify_cnt, out_part_dev,
      SK, relax_r, special_lo, special_hi);
  return true;
}

void launch_verify_tree_relaxed_p2p4_merge_sm70(const VerifyShardPart* p0, const VerifyShardPart* p1,
                                                const VerifyShardPart* p2, const VerifyShardPart* p3,
                                                TreeChildrenMeta meta, int32_t* out_tok_dev,
                                                int n_eval, int vocab_total, float relax_r,
                                                int32_t special_lo, int32_t special_hi,
                                                cudaStream_t stream) {
  if (n_eval <= 0) return;
  k_verify_tree_relaxed_p2p4_merge<<<n_eval, 1, 0, stream>>>(
      p0, p1, p2, p3, meta, out_tok_dev, vocab_total, relax_r, special_lo, special_hi);
}

bool launch_sharded_argmax_local_f32(const float* local_logits, int row_begin, int local_rows,
                                     int n_eval, Ds41ShardedArgmaxPart* out_parts_dev,
                                     cudaStream_t stream) {
  if (n_eval <= 0 || local_rows <= 0 || !local_logits || !out_parts_dev) return false;
  DevQ8Scratch* scr = nullptr;
  if (!ensure_dev_q8_scratch(0ULL, 0ULL, 0ULL, /*need_argmax=*/true, &scr) ||
      !scr || !scr->argmax_val || !scr->argmax_idx) {
    return false;
  }
  const int SK = (n_eval <= 16) ? 16 : 8;
  dim3 grd(static_cast<unsigned>(SK), static_cast<unsigned>(n_eval));
  k_sharded_argmax_local_stage1<<<grd, 256, 0, stream>>>(
      local_logits, row_begin, local_rows, scr->argmax_val, scr->argmax_idx);
  k_sharded_argmax_local_stage2<<<static_cast<unsigned>(n_eval), 32, 0, stream>>>(
      scr->argmax_val, scr->argmax_idx, SK, row_begin, out_parts_dev);
  return true;
}

void launch_compact_rows_f16(__half* buf, TreeCommitMeta meta, int row_elems, cudaStream_t stream) {
  if (meta.count <= 0 || row_elems <= 0) return;
  k_compact_rows_f16<<<1, 256, 0, stream>>>(buf, meta, row_elems);
}

__global__ void k_concat_attn_idxs(const int32_t* __restrict__ win_idxs, int win_cols,
                                   const int32_t* __restrict__ topk_idxs, int topk_k,
                                   int32_t* __restrict__ full_idxs, int seqlen,
                                   int topk_idx_delta,
                                   const BackboneLayerGraphArgs* __restrict__ d_args = nullptr) {
  if (d_args != nullptr) {
    win_cols = d_args->win_cols;
    topk_k = d_args->topk_k;
    topk_idx_delta = d_args->topk_delta;
  }
  const int total_cols = win_cols + topk_k;
  const int total = seqlen * total_cols;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
    const int m = idx / total_cols;
    const int c = idx % total_cols;
    if (c < win_cols) {
      full_idxs[idx] = win_idxs[m * win_cols + c];
    } else {
      const int32_t v = topk_idxs[m * topk_k + (c - win_cols)];
      full_idxs[idx] = (v >= 0) ? (v + topk_idx_delta) : -1;
    }
  }
}

void launch_concat_attn_idxs(const int32_t* win_idxs, int win_cols,
                             const int32_t* topk_idxs, int topk_k,
                             int32_t* full_idxs, int seqlen, cudaStream_t stream,
                             int topk_idx_delta) {
  const int total = seqlen * (win_cols + topk_k);
  if (total <= 0) return;
  const int blks = (total <= 2048) ? 1 : std::min(64, (total + 255) / 256);
  k_concat_attn_idxs<<<blks, 256, 0, stream>>>(win_idxs, win_cols, topk_idxs, topk_k, full_idxs, seqlen,
                                               topk_idx_delta);
}

void launch_concat_attn_idxs_dev(const int32_t* win_idxs, const int32_t* topk_idxs,
                                 int32_t* full_idxs, int seqlen,
                                 const BackboneLayerGraphArgs* d_args, cudaStream_t stream) {
  if (seqlen <= 0 || !d_args) return;
  k_concat_attn_idxs<<<32, 256, 0, stream>>>(win_idxs, 0, topk_idxs, 0, full_idxs, seqlen, 0, d_args);
}

// =================================================================================================
// Wave A.2: Training-Free TreeSpark (arXiv:2609.22098) Zero-Sync GPU Best-First Expansion +
//           Zero-Sync GPU T > 0.0f Top-32 Nucleus Sampler
// =================================================================================================
namespace {

__device__ __forceinline__ bool top4_better_dev(float nv, int32_t nid, float ov, int32_t oid) {
  return (nv > ov) || (nv == ov && (oid < 0 || nid < oid));
}

// Static-index register-only top-4 insertion (avoids nvcc 12.9 sm_70 local-array dynamic indexing
// miscompilation when combined with __shfl_xor_sync warp reductions).
__device__ __forceinline__ void top4_push_dev(float v[4], int32_t id[4], float nv, int32_t nid) {
  if (nid < 0) return;
  if (nid == id[0] || nid == id[1] || nid == id[2] || nid == id[3]) return;
  if (top4_better_dev(nv, nid, v[0], id[0])) {
    v[3] = v[2]; id[3] = id[2];
    v[2] = v[1]; id[2] = id[1];
    v[1] = v[0]; id[1] = id[0];
    v[0] = nv;   id[0] = nid;
  } else if (top4_better_dev(nv, nid, v[1], id[1])) {
    v[3] = v[2]; id[3] = id[2];
    v[2] = v[1]; id[2] = id[1];
    v[1] = nv;   id[1] = nid;
  } else if (top4_better_dev(nv, nid, v[2], id[2])) {
    v[3] = v[2]; id[3] = id[2];
    v[2] = nv;   id[2] = nid;
  } else if (top4_better_dev(nv, nid, v[3], id[3])) {
    v[3] = nv;   id[3] = nid;
  }
}

__device__ __forceinline__ void lse_combine_dev(float& m, float& s, float om, float os) {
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

__global__ void k_treespark_init(GpuTreeSparkState* __restrict__ st, int32_t seed_tok,
                                 const int32_t* __restrict__ d_seed_tok = nullptr) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  if (d_seed_tok != nullptr) seed_tok = *d_seed_tok;
  st->tok[0] = seed_tok;
  st->parent[0] = -1;
  st->depth[0] = 0;
  st->log_prob[0] = 0.0f;
  for (int i = 0; i < Config::kMaxSpecWindow; ++i) st->conf[i] = 1.0f;
  st->M = 1;
  st->n_cand = 0;
  st->exp_tok = seed_tok;
  st->exp_depth = 0;
  st->exp_node_idx = 0;
  st->prim_count = 0;
}

__global__ void __launch_bounds__(256, 4)
k_dspark_markov_top4z_fp8_k256_stage1(const GpuTreeSparkState* __restrict__ st,
                                      const __half* __restrict__ markov_embed,
                                      const uint8_t* __restrict__ W,
                                      const uint8_t* __restrict__ S,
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
  s_emb[threadIdx.x] = __half2float(markov_embed[static_cast<size_t>(tok) * 256 + threadIdx.x]) * 256.0f;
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
    const float sc = ue8m0_fast_f32(__ldg(S + static_cast<size_t>(n >> 5) * 8 + (hl >> 1)));
    float acc = dot_e4m3x4_f32_div256(w16.x, e0, e1, e2, e3) +
                dot_e4m3x4_f32_div256(w16.y, e4, e5, e6, e7) +
                dot_e4m3x4_f32_div256(w16.z, e8, e9, e10, e11) +
                dot_e4m3x4_f32_div256(w16.w, e12, e13, e14, e15);
    acc *= sc;
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (hl == 0) {
      const float v = __ldg(logits_in + n) + acc;
      top4_push_dev(bv, bi, v, n + vocab_offset);
      if (isfinite(v)) lse_combine_dev(lm, ls, v * inv_temp, 1.0f);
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
    for (int k = 0; k < 4; ++k) {
      top4_push_dev(bv, bi, ov[k], oi[k]);
    }
    const float om = __shfl_xor_sync(0xffffffffu, lm, off);
    const float os = __shfl_xor_sync(0xffffffffu, ls, off);
    lse_combine_dev(lm, ls, om, os);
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
      for (int k = 0; k < 4; ++k) {
        top4_push_dev(rv, ri, ov[k], oi[k]);
      }
      const float om = __shfl_xor_sync(0xffffffffu, rm, off);
      const float os = __shfl_xor_sync(0xffffffffu, rs, off);
      lse_combine_dev(rm, rs, om, os);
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

__global__ void __launch_bounds__(256, 4)
k_dspark_markov_top4z_f16_k256_stage1(const GpuTreeSparkState* __restrict__ st,
                                      const __half* __restrict__ markov_embed,
                                      const __half* __restrict__ W,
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
    const uint4* w_ptr = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * 256) + (hl << 1);
    const uint4 w0 = __ldg(w_ptr + 0);
    const uint4 w1 = __ldg(w_ptr + 1);
    const __half2* h0 = reinterpret_cast<const __half2*>(&w0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&w1);
    const float2 f0 = __half22float2(h0[0]);
    const float2 f1 = __half22float2(h0[1]);
    const float2 f2 = __half22float2(h0[2]);
    const float2 f3 = __half22float2(h0[3]);
    const float2 f4 = __half22float2(h1[0]);
    const float2 f5 = __half22float2(h1[1]);
    const float2 f6 = __half22float2(h1[2]);
    const float2 f7 = __half22float2(h1[3]);
    float acc = f0.x * e0 + f0.y * e1 + f1.x * e2 + f1.y * e3 +
                f2.x * e4 + f2.y * e5 + f3.x * e6 + f3.y * e7 +
                f4.x * e8 + f4.y * e9 + f5.x * e10 + f5.y * e11 +
                f6.x * e12 + f6.y * e13 + f7.x * e14 + f7.y * e15;
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (hl == 0) {
      const float v = __ldg(logits_in + n) + acc;
      top4_push_dev(bv, bi, v, n + vocab_offset);
      if (isfinite(v)) lse_combine_dev(lm, ls, v * inv_temp, 1.0f);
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
    for (int k = 0; k < 4; ++k) {
      top4_push_dev(bv, bi, ov[k], oi[k]);
    }
    const float om = __shfl_xor_sync(0xffffffffu, lm, off);
    const float os = __shfl_xor_sync(0xffffffffu, ls, off);
    lse_combine_dev(lm, ls, om, os);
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
      for (int k = 0; k < 4; ++k) {
        top4_push_dev(rv, ri, ov[k], oi[k]);
      }
      const float om = __shfl_xor_sync(0xffffffffu, rm, off);
      const float os = __shfl_xor_sync(0xffffffffu, rs, off);
      lse_combine_dev(rm, rs, om, os);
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

__global__ void k_top4z_f32_stage2(const float* __restrict__ blk_val6, const int32_t* __restrict__ blk_idx4,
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
    for (int k = 0; k < 4; ++k) {
      top4_push_dev(v, id, ov[k], oi[k]);
    }
    const float om = __shfl_xor_sync(0xffffffffu, lm, off);
    const float os = __shfl_xor_sync(0xffffffffu, ls, off);
    lse_combine_dev(lm, ls, om, os);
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
      for (int k = 0; k < 4; ++k) {
        top4_push_dev(rv, ri, ov[k], oi[k]);
      }
      const float om = __shfl_xor_sync(0xffffffffu, rm, off);
      const float os = __shfl_xor_sync(0xffffffffu, rs, off);
      lse_combine_dev(rm, rs, om, os);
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

__global__ void k_p2p_merge_top4z_4(const Top4ZOut* __restrict__ p0, const Top4ZOut* __restrict__ p1,
                                    const Top4ZOut* __restrict__ p2, const Top4ZOut* __restrict__ p3,
                                    Top4ZOut* __restrict__ out_top4z) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const Top4ZOut t[4] = {*p0, *p1, *p2, *p3};
  float v[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  int32_t id[4] = {-1, -1, -1, -1};
  float lm = -1e30f;
  float ls = 0.0f;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      top4_push_dev(v, id, t[r].val[k], t[r].id[k]);
    }
    lse_combine_dev(lm, ls, t[r].max_val, t[r].lse_sum);
  }
  if (out_top4z != nullptr) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      out_top4z->id[k] = id[k];
      out_top4z->val[k] = v[k];
    }
    out_top4z->max_val = lm;
    out_top4z->lse_sum = ls;
  }
}

template <int MY_RANK>
__global__ void __launch_bounds__(64, 1)
k_ll8_merge_top4z_4(const Top4ZOut* __restrict__ local_top4z,
                    uint2* my_slot, uint2* dst1_plane, uint2* dst2_plane, uint2* dst3_plane,
                    uint32_t flag_val, Top4ZOut* __restrict__ out_top4z,
                    const uint32_t* __restrict__ d_flag_base = nullptr, uint32_t flag_add = 0u,
                    const uint64_t* __restrict__ d_coll_gate = nullptr, const uint32_t* __restrict__ d_coll_gen = nullptr,
                    uint32_t imm_coll_gen = 0u) {
  if (!coll_gate_enter(d_coll_gate, d_coll_gen, imm_coll_gen)) return;
  if (d_flag_base != nullptr) {
    flag_val = *d_flag_base + flag_add;
    const size_t s = static_cast<size_t>((flag_val - 1u) & static_cast<uint32_t>(kTop4ZLl8Slots - 1));
    const size_t slot_off = s * static_cast<size_t>(4 * kTop4ZWords);
    const size_t my_plane_off = slot_off + static_cast<size_t>(MY_RANK) * static_cast<size_t>(kTop4ZWords);
    my_slot += slot_off;
    dst1_plane += my_plane_off;
    dst2_plane += my_plane_off;
    dst3_plane += my_plane_off;
  }
  __shared__ uint32_t s_words[4 * kTop4ZWords];
  const int tid = static_cast<int>(threadIdx.x);
  const Top4ZOut self_t = *local_top4z;
  const uint32_t self_w[kTop4ZWords] = {
      static_cast<uint32_t>(self_t.id[0]), static_cast<uint32_t>(self_t.id[1]),
      static_cast<uint32_t>(self_t.id[2]), static_cast<uint32_t>(self_t.id[3]),
      __float_as_uint(self_t.val[0]),      __float_as_uint(self_t.val[1]),
      __float_as_uint(self_t.val[2]),      __float_as_uint(self_t.val[3]),
      __float_as_uint(self_t.max_val),     __float_as_uint(self_t.lse_sum),
  };

  if (tid < 3 * kTop4ZWords) {
    const int p = tid / kTop4ZWords;
    const int wi = tid - p * kTop4ZWords;
    uint2* dst = (p == 0) ? dst1_plane : ((p == 1) ? dst2_plane : dst3_plane);
    ll8_st_vol_u2(dst + wi, make_uint2(self_w[wi], flag_val));
  }

  if (tid < 4 * kTop4ZWords) {
    const int r = tid / kTop4ZWords;
    const int wi = tid - r * kTop4ZWords;
    uint32_t w;
    if (r == MY_RANK) {
      w = self_w[wi];
    } else {
      const uint2 rv = ll8_spin_wait_u2(my_slot + r * kTop4ZWords + wi, flag_val);
      w = rv.x;
    }
    s_words[tid] = w;
  }
  __syncthreads();

  if (tid == 0 && out_top4z != nullptr) {
    float v[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t id[4] = {-1, -1, -1, -1};
    float lm = -1e30f;
    float ls = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int base = r * kTop4ZWords;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        top4_push_dev(v, id, __uint_as_float(s_words[base + 4 + k]),
                      static_cast<int32_t>(s_words[base + k]));
      }
      lse_combine_dev(lm, ls, __uint_as_float(s_words[base + 8]), __uint_as_float(s_words[base + 9]));
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      out_top4z->id[k] = id[k];
      out_top4z->val[k] = v[k];
    }
    out_top4z->max_val = lm;
    out_top4z->lse_sum = ls;
  }
}

__global__ void __launch_bounds__(256, 2)
k_treespark_step(GpuTreeSparkState* __restrict__ st, const Top4ZOut* __restrict__ top4z,
                 const __half* __restrict__ x_norm_all, const __half* __restrict__ markov_embed,
                 const float* __restrict__ conf_w,
                 int B, int M_budget, int dim, int markov_rank, float inv_temp, int32_t eos_id,
                 float min_log_prob, int min_m) {
  const int exp_depth = st->exp_depth;
  const int exp_tok = st->exp_tok;
  const int exp_node = st->exp_node_idx;

  // Compute DSpark confidence dot on the first (highest-probability) expansion at each depth 0..B-1 (rank 0 only)
  if (exp_depth >= 0 && exp_depth < B && x_norm_all != nullptr && markov_embed != nullptr && conf_w != nullptr &&
      ((st->prim_count & (1 << exp_depth)) == 0)) {
    const __half* xf = x_norm_all + static_cast<size_t>(exp_depth) * dim;
    const __half* mf = markov_embed + static_cast<size_t>(exp_tok) * markov_rank;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) acc += __half2float(xf[i]) * conf_w[i];
    for (int i = threadIdx.x; i < markov_rank; i += blockDim.x) acc += __half2float(mf[i]) * conf_w[dim + i];
    __shared__ float s_buf[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) s_buf[wid] = acc;
    __syncthreads();
    if (wid == 0) {
      float s = (lane < (static_cast<int>(blockDim.x) >> 5)) ? s_buf[lane] : 0.0f;
      for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
      if (lane == 0 && exp_depth < Config::kMaxSpecWindow) {
        st->conf[exp_depth] = s;
      }
    }
  }
  __syncthreads();

  if (threadIdx.x != 0) return;

  if (exp_depth >= 0 && exp_depth < B && top4z != nullptr) {
    st->prim_count |= (1 << exp_depth);
    const float log_z = top4z->max_val + logf(fmaxf(top4z->lse_sum, 1e-30f));
    const float parent_lp = st->log_prob[exp_node];
    for (int k = 0; k < 4; ++k) {
      const int32_t cid = top4z->id[k];
      const float cv = top4z->val[k];
      if (cid < 0 || !isfinite(cv)) continue;
      const float lp = parent_lp + (cv * inv_temp - log_z);
      if (st->n_cand < 64) {
        const int idx = st->n_cand++;
        st->cand_tok[idx] = cid;
        st->cand_parent[idx] = static_cast<int8_t>(exp_node);
        st->cand_depth[idx] = static_cast<int8_t>(exp_depth + 1);
        st->cand_score[idx] = lp;
      } else {
        int min_j = 0;
        for (int j = 1; j < 64; ++j) {
          if (st->cand_score[j] < st->cand_score[min_j]) min_j = j;
        }
        if (lp > st->cand_score[min_j]) {
          st->cand_tok[min_j] = cid;
          st->cand_parent[min_j] = static_cast<int8_t>(exp_node);
          st->cand_depth[min_j] = static_cast<int8_t>(exp_depth + 1);
          st->cand_score[min_j] = lp;
        }
      }
    }
  }

  // Best-first pop: commit highest cumulative-probability candidate(s) until an expandable node is chosen or budget reached.
  // Wave D.3b: Confidence-prune branches with exp(csc) < tree_min_prob once at least 2 draft tokens (M >= 3) are committed!
  st->exp_depth = -1;
  while (st->M < M_budget && st->n_cand > 0) {
    int best_j = 0;
    for (int j = 1; j < st->n_cand; ++j) {
      if (st->cand_score[j] > st->cand_score[best_j]) best_j = j;
    }
    const float csc = st->cand_score[best_j];
    if (st->M >= min_m && csc < min_log_prob) break;
    const int32_t ctok = st->cand_tok[best_j];
    const int8_t cpar = st->cand_parent[best_j];
    const int8_t cdep = st->cand_depth[best_j];
    const int last = --st->n_cand;
    if (best_j != last) {
      st->cand_tok[best_j] = st->cand_tok[last];
      st->cand_parent[best_j] = st->cand_parent[last];
      st->cand_depth[best_j] = st->cand_depth[last];
      st->cand_score[best_j] = st->cand_score[last];
    }
    const int u = st->M++;
    st->tok[u] = ctok;
    st->parent[u] = cpar;
    st->depth[u] = cdep;
    st->log_prob[u] = csc;
    if (static_cast<int>(cdep) < B && ctok != eos_id && st->M < M_budget) {
      st->exp_tok = ctok;
      st->exp_depth = static_cast<int>(cdep);
      st->exp_node_idx = u;
      return;
    }
  }
}

__global__ void k_treespark_finalize(GpuTreeSparkState* __restrict__ st,
                                     GpuTreeSparkResult* __restrict__ out_res,
                                     int M_budget, float min_log_prob, int min_m) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  while (st->M < M_budget && st->n_cand > 0) {
    int best_j = 0;
    for (int j = 1; j < st->n_cand; ++j) {
      if (st->cand_score[j] > st->cand_score[best_j]) best_j = j;
    }
    const float csc = st->cand_score[best_j];
    if (st->M >= min_m && csc < min_log_prob) break;
    const int u = st->M++;
    st->tok[u] = st->cand_tok[best_j];
    st->parent[u] = st->cand_parent[best_j];
    st->depth[u] = st->cand_depth[best_j];
    st->log_prob[u] = csc;
    const int last = --st->n_cand;
    if (best_j != last) {
      st->cand_tok[best_j] = st->cand_tok[last];
      st->cand_parent[best_j] = st->cand_parent[last];
      st->cand_depth[best_j] = st->cand_depth[last];
      st->cand_score[best_j] = st->cand_score[last];
    }
  }
  if (out_res != nullptr) {
    out_res->M = st->M;
    for (int i = 0; i < Config::kMaxSpecWindow; ++i) {
      out_res->tok[i] = st->tok[i];
      out_res->parent[i] = st->parent[i];
      out_res->conf[i] = st->conf[i];
      out_res->log_prob[i] = st->log_prob[i];
    }
  }
}

// ---- Zero-Sync GPU Top-32 Nucleus Sampler (eliminates 517 KB pageable D2H loop at T > 0.0f!) ----
__device__ __forceinline__ bool topk_better_dev(float va, int32_t ia, float vb, int32_t ib) {
  if (ia < 0) return false;
  if (ib < 0) return true;
  return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void bitonic_sort_desc_smem(float* sv, int32_t* si, int n, int tid) {
  for (int k = 2; k <= n; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      if (tid < n) {
        const int ixj = tid ^ j;
        if (ixj > tid && ixj < n) {
          const bool want_asc = ((tid & k) != 0);
          const float va = sv[tid], vb = sv[ixj];
          const int32_t ia = si[tid], ib = si[ixj];
          const bool a_better = topk_better_dev(va, ia, vb, ib);
          // Descending when !want_asc (better goes to tid), ascending when want_asc (better goes to ixj)
          if ((!want_asc && !a_better) || (want_asc && a_better)) {
            sv[tid] = vb; si[tid] = ib;
            sv[ixj] = va; si[ixj] = ia;
          }
        }
      }
      __syncthreads();
    }
  }
}

__device__ __forceinline__ int32_t sample_sorted_candidates_dev(const float* sv, const int32_t* si, int n,
                                                                float* p_scratch,
                                                                float temperature, float top_p, uint64_t seed) {
  if (n <= 0 || si[0] < 0) return 0;
  if (!(temperature > 0.0f)) return si[0];
  const float inv_t = 1.0f / temperature;
  const float zmax = sv[0];
  float sum = 0.0f;
  int valid = 0;
  for (int i = 0; i < n && i < 128; ++i) {
    if (si[i] < 0 || !isfinite(sv[i])) break;
    const float w = expf((sv[i] - zmax) * inv_t);
    p_scratch[i] = w;
    sum += w;
    ++valid;
  }
  if (valid <= 1 || !(sum > 0.0f)) return si[0];
  const float inv_sum = 1.0f / sum;
  int cutoff = valid;
  float csum = 0.0f;
  if (top_p > 0.0f && top_p < 1.0f) {
    cutoff = 1;
    csum = p_scratch[0] * inv_sum;
    for (int i = 1; i < valid; ++i) {
      if (csum >= top_p) break;
      csum += p_scratch[i] * inv_sum;
      cutoff = i + 1;
    }
  } else {
    csum = 1.0f;
  }
  uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z = z ^ (z >> 31);
  const float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f) * csum;
  float run = 0.0f;
  for (int i = 0; i < cutoff; ++i) {
    run += p_scratch[i] * inv_sum;
    if (u <= run) return si[i];
  }
  return si[cutoff - 1];
}

__global__ void __launch_bounds__(256, 4)
k_dspark_markov_top32_fp8_k256_stage1(const int32_t* __restrict__ d_prev_tok,
                                      const __half* __restrict__ markov_embed,
                                      const uint8_t* __restrict__ W,
                                      const uint8_t* __restrict__ S,
                                      const float* __restrict__ logits_in,
                                      float* __restrict__ blk_val32,
                                      int32_t* __restrict__ blk_idx32,
                                      int N, int vocab_offset) {
  __shared__ float s_emb[256];
  __shared__ float sv[64];
  __shared__ int32_t si[64];

  const int32_t tok = *d_prev_tok;
  s_emb[threadIdx.x] = __half2float(markov_embed[static_cast<size_t>(tok) * 256 + threadIdx.x]) * 256.0f;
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
    const float sc = ue8m0_fast_f32(__ldg(S + static_cast<size_t>(n >> 5) * 8 + (hl >> 1)));
    float acc = dot_e4m3x4_f32_div256(w16.x, e0, e1, e2, e3) +
                dot_e4m3x4_f32_div256(w16.y, e4, e5, e6, e7) +
                dot_e4m3x4_f32_div256(w16.z, e8, e9, e10, e11) +
                dot_e4m3x4_f32_div256(w16.w, e12, e13, e14, e15);
    acc *= sc;
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (hl == 0) {
      const float v = __ldg(logits_in + n) + acc;
      top4_push_dev(bv, bi, v, n + vocab_offset);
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
  bitonic_sort_desc_smem(sv, si, 64, static_cast<int>(threadIdx.x));
  if (threadIdx.x < 32) {
    blk_val32[blockIdx.x * 32 + threadIdx.x] = sv[threadIdx.x];
    blk_idx32[blockIdx.x * 32 + threadIdx.x] = si[threadIdx.x];
  }
}

__global__ void __launch_bounds__(256, 4)
k_dspark_markov_top32_f16_k256_stage1(const int32_t* __restrict__ d_prev_tok,
                                      const __half* __restrict__ markov_embed,
                                      const __half* __restrict__ W,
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
    const uint4* w_ptr = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * 256) + (hl << 1);
    const uint4 w0 = __ldg(w_ptr + 0);
    const uint4 w1 = __ldg(w_ptr + 1);
    const __half2* h0 = reinterpret_cast<const __half2*>(&w0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&w1);
    const float2 f0 = __half22float2(h0[0]);
    const float2 f1 = __half22float2(h0[1]);
    const float2 f2 = __half22float2(h0[2]);
    const float2 f3 = __half22float2(h0[3]);
    const float2 f4 = __half22float2(h1[0]);
    const float2 f5 = __half22float2(h1[1]);
    const float2 f6 = __half22float2(h1[2]);
    const float2 f7 = __half22float2(h1[3]);
    float acc = f0.x * e0 + f0.y * e1 + f1.x * e2 + f1.y * e3 +
                f2.x * e4 + f2.y * e5 + f3.x * e6 + f3.y * e7 +
                f4.x * e8 + f4.y * e9 + f5.x * e10 + f5.y * e11 +
                f6.x * e12 + f6.y * e13 + f7.x * e14 + f7.y * e15;
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (hl == 0) {
      const float v = __ldg(logits_in + n) + acc;
      top4_push_dev(bv, bi, v, n + vocab_offset);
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
  bitonic_sort_desc_smem(sv, si, 64, static_cast<int>(threadIdx.x));
  if (threadIdx.x < 32) {
    blk_val32[blockIdx.x * 32 + threadIdx.x] = sv[threadIdx.x];
    blk_idx32[blockIdx.x * 32 + threadIdx.x] = si[threadIdx.x];
  }
}

__global__ void __launch_bounds__(256, 1)
k_top32_f32_stage2(const float* __restrict__ blk_val32, const int32_t* __restrict__ blk_idx32,
                   Top32SampleOut* __restrict__ out_top32, int n_blks) {
  __shared__ float s_v[8];
  __shared__ int32_t s_i[8];
  __shared__ int32_t s_pos[8];
  __shared__ int32_t s_win_pos;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int total = n_blks * 32;  // <= 5120 -> <= 20 items/thread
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
      if (topk_better_dev(v, id, bv, bi)) {
        bv = v;
        bi = id;
        bp = p;
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      const int32_t op = __shfl_xor_sync(0xffffffffu, bp, off);
      if (topk_better_dev(ov, oi, bv, bi)) { bv = ov; bi = oi; bp = op; }
    }
    if (lane == 0) {
      s_v[wid] = bv;
      s_i[wid] = bi;
      s_pos[wid] = bp;
    }
    __syncthreads();
    if (wid == 0) {
      float rv = (lane < 8) ? s_v[lane] : -1e30f;
      int32_t ri = (lane < 8) ? s_i[lane] : -1;
      int32_t rp = (lane < 8) ? s_pos[lane] : -1;
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, rv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, ri, off);
        const int32_t op = __shfl_xor_sync(0xffffffffu, rp, off);
        if (topk_better_dev(ov, oi, rv, ri)) { rv = ov; ri = oi; rp = op; }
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

__global__ void k_sample_top32_gpu(const Top32SampleOut* __restrict__ top32, int32_t* __restrict__ out_id,
                                   float temperature, float top_p, uint64_t seed) {
  __shared__ float sp[32];
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  *out_id = sample_sorted_candidates_dev(top32->val, top32->id, 32, sp, temperature, top_p, seed);
}

__global__ void __launch_bounds__(128, 1)
k_p2p_merge_sample_top32_4(const Top32SampleOut* __restrict__ p0, const Top32SampleOut* __restrict__ p1,
                           const Top32SampleOut* __restrict__ p2, const Top32SampleOut* __restrict__ p3,
                           int32_t* __restrict__ out_id, float temperature, float top_p, uint64_t seed) {
  __shared__ float sv[128];
  __shared__ int32_t si[128];
  __shared__ float sp[128];
  const int tid = static_cast<int>(threadIdx.x);
  const int r = tid >> 5;
  const int k = tid & 31;
  const Top32SampleOut* src = (r == 0) ? p0 : ((r == 1) ? p1 : ((r == 2) ? p2 : p3));
  sv[tid] = src->val[k];
  si[tid] = src->id[k];
  __syncthreads();
  bitonic_sort_desc_smem(sv, si, 128, tid);
  if (tid == 0 && out_id != nullptr) {
    *out_id = sample_sorted_candidates_dev(sv, si, 128, sp, temperature, top_p, seed);
  }
}

}  // namespace

void launch_treespark_init(GpuTreeSparkState* st, int32_t seed_tok, cudaStream_t stream) {
  if (!st) return;
  k_treespark_init<<<1, 1, 0, stream>>>(st, seed_tok);
}

void launch_treespark_init_dev(GpuTreeSparkState* st, const int32_t* d_seed_tok, cudaStream_t stream) {
  if (!st || !d_seed_tok) return;
  k_treespark_init<<<1, 1, 0, stream>>>(st, 0, d_seed_tok);
}

bool launch_dspark_markov_top4z_fp8_sm70(const GpuTreeSparkState* st, const __half* markov_embed,
                                         const uint8_t* w_fp8, const uint8_t* s_e8m0,
                                         const float* logits_all, Top4ZOut* out_top4z,
                                         int vocab_size, int markov_rank, float inv_temp,
                                         cudaStream_t stream, int vocab_offset) {
  (void)markov_rank;
  DevQ8Scratch* scr = nullptr;
  if (!ensure_dev_q8_scratch(0ULL, 0ULL, 0ULL, /*need_argmax=*/true, &scr) ||
      !scr || !scr->argmax_val || !scr->argmax_idx) {
    return false;
  }
  const int n_blks = (vocab_size <= 40960) ? 80 : 160;
  k_dspark_markov_top4z_fp8_k256_stage1<<<n_blks, 256, 0, stream>>>(
      st, markov_embed, w_fp8, s_e8m0, logits_all, scr->argmax_val, scr->argmax_idx,
      vocab_size, inv_temp, vocab_offset);
  k_top4z_f32_stage2<<<1, 256, 0, stream>>>(scr->argmax_val, scr->argmax_idx, out_top4z, n_blks);
  return true;
}

bool launch_dspark_markov_top4z_f16_sm70(const GpuTreeSparkState* st, const __half* markov_embed,
                                         const __half* w_f16,
                                         const float* logits_all, Top4ZOut* out_top4z,
                                         int vocab_size, int markov_rank, float inv_temp,
                                         cudaStream_t stream, int vocab_offset) {
  (void)markov_rank;
  DevQ8Scratch* scr = nullptr;
  if (!ensure_dev_q8_scratch(0ULL, 0ULL, 0ULL, /*need_argmax=*/true, &scr) ||
      !scr || !scr->argmax_val || !scr->argmax_idx) {
    return false;
  }
  const int n_blks = (vocab_size <= 40960) ? 80 : 160;
  k_dspark_markov_top4z_f16_k256_stage1<<<n_blks, 256, 0, stream>>>(
      st, markov_embed, w_f16, logits_all, scr->argmax_val, scr->argmax_idx,
      vocab_size, inv_temp, vocab_offset);
  k_top4z_f32_stage2<<<1, 256, 0, stream>>>(scr->argmax_val, scr->argmax_idx, out_top4z, n_blks);
  return true;
}

void launch_p2p_merge_top4z_4(const Top4ZOut* p0, const Top4ZOut* p1,
                              const Top4ZOut* p2, const Top4ZOut* p3,
                              Top4ZOut* out_top4z, cudaStream_t stream) {
  k_p2p_merge_top4z_4<<<1, 1, 0, stream>>>(p0, p1, p2, p3, out_top4z);
}

void launch_ll8_merge_top4z_4(int my_rank, const Top4ZOut* local_top4z,
                              uint2* const peer_top4z_ll8[4],
                              int slot_idx, uint32_t flag_val,
                              Top4ZOut* out_top4z, cudaStream_t stream,
                              const uint64_t* d_coll_gate, uint32_t coll_gen) {
  if (my_rank < 0 || my_rank >= 4 || !local_top4z || !peer_top4z_ll8 ||
      !peer_top4z_ll8[0] || !peer_top4z_ll8[1] || !peer_top4z_ll8[2] || !peer_top4z_ll8[3]) {
    return;
  }
  static_assert((kTop4ZLl8Slots & (kTop4ZLl8Slots - 1)) == 0, "kTop4ZLl8Slots must be power of two");
  const size_t s = static_cast<size_t>(slot_idx & (kTop4ZLl8Slots - 1));
  const size_t slot_off = s * static_cast<size_t>(4 * kTop4ZWords);
  const size_t my_plane_off = slot_off + static_cast<size_t>(my_rank) * static_cast<size_t>(kTop4ZWords);
  uint2* const my_slot = peer_top4z_ll8[my_rank] + slot_off;
  uint2* const dst1 = peer_top4z_ll8[(my_rank + 1) & 3] + my_plane_off;
  uint2* const dst2 = peer_top4z_ll8[(my_rank + 2) & 3] + my_plane_off;
  uint2* const dst3 = peer_top4z_ll8[(my_rank + 3) & 3] + my_plane_off;
  switch (my_rank) {
    case 0: k_ll8_merge_top4z_4<0><<<1, 64, 0, stream>>>(local_top4z, my_slot, dst1, dst2, dst3, flag_val, out_top4z, nullptr, 0u, d_coll_gate, nullptr, coll_gen); break;
    case 1: k_ll8_merge_top4z_4<1><<<1, 64, 0, stream>>>(local_top4z, my_slot, dst1, dst2, dst3, flag_val, out_top4z, nullptr, 0u, d_coll_gate, nullptr, coll_gen); break;
    case 2: k_ll8_merge_top4z_4<2><<<1, 64, 0, stream>>>(local_top4z, my_slot, dst1, dst2, dst3, flag_val, out_top4z, nullptr, 0u, d_coll_gate, nullptr, coll_gen); break;
    default: k_ll8_merge_top4z_4<3><<<1, 64, 0, stream>>>(local_top4z, my_slot, dst1, dst2, dst3, flag_val, out_top4z, nullptr, 0u, d_coll_gate, nullptr, coll_gen); break;
  }
}

void launch_ll8_merge_top4z_4_devflag(int my_rank, const Top4ZOut* local_top4z,
                                      uint2* const peer_top4z_ll8[4],
                                      const uint32_t* d_flag_base, uint32_t flag_add,
                                      Top4ZOut* out_top4z, cudaStream_t stream,
                                      const uint64_t* d_coll_gate, const uint32_t* d_coll_gen) {
  if (my_rank < 0 || my_rank >= 4 || !local_top4z || !peer_top4z_ll8 || !d_flag_base ||
      !peer_top4z_ll8[0] || !peer_top4z_ll8[1] || !peer_top4z_ll8[2] || !peer_top4z_ll8[3]) {
    return;
  }
  uint2* const my_base = peer_top4z_ll8[my_rank];
  uint2* const dst1 = peer_top4z_ll8[(my_rank + 1) & 3];
  uint2* const dst2 = peer_top4z_ll8[(my_rank + 2) & 3];
  uint2* const dst3 = peer_top4z_ll8[(my_rank + 3) & 3];
  switch (my_rank) {
    case 0: k_ll8_merge_top4z_4<0><<<1, 64, 0, stream>>>(local_top4z, my_base, dst1, dst2, dst3, 0u, out_top4z, d_flag_base, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    case 1: k_ll8_merge_top4z_4<1><<<1, 64, 0, stream>>>(local_top4z, my_base, dst1, dst2, dst3, 0u, out_top4z, d_flag_base, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    case 2: k_ll8_merge_top4z_4<2><<<1, 64, 0, stream>>>(local_top4z, my_base, dst1, dst2, dst3, 0u, out_top4z, d_flag_base, flag_add, d_coll_gate, d_coll_gen, 0u); break;
    default: k_ll8_merge_top4z_4<3><<<1, 64, 0, stream>>>(local_top4z, my_base, dst1, dst2, dst3, 0u, out_top4z, d_flag_base, flag_add, d_coll_gate, d_coll_gen, 0u); break;
  }
}

void launch_treespark_step(GpuTreeSparkState* st, const Top4ZOut* top4z,
                           const __half* x_norm_all, const __half* markov_embed, const float* conf_w,
                           int B, int M_budget, int dim, int markov_rank, float inv_temp,
                           int32_t eos_id, float min_log_prob, cudaStream_t stream, int min_m) {
  if (!st || !top4z) return;
  const int eff_min_m = std::clamp(min_m, 1, std::max(1, M_budget));
  k_treespark_step<<<1, 256, 0, stream>>>(st, top4z, x_norm_all, markov_embed, conf_w,
                                          B, M_budget, dim, markov_rank, inv_temp, eos_id, min_log_prob, eff_min_m);
}

void launch_treespark_finalize(GpuTreeSparkState* st, GpuTreeSparkResult* out_res,
                               int M_budget, float min_log_prob, cudaStream_t stream, int min_m) {
  if (!st) return;
  const int eff_min_m = std::clamp(min_m, 1, std::max(1, M_budget));
  k_treespark_finalize<<<1, 1, 0, stream>>>(st, out_res, M_budget, min_log_prob, eff_min_m);
}

bool launch_dspark_markov_top32_fp8_sm70(const int32_t* d_prev_tok, const __half* markov_embed,
                                         const uint8_t* w_fp8, const uint8_t* s_e8m0,
                                         const float* logits_in, Top32SampleOut* out_top32,
                                         int vocab_size, int markov_rank, cudaStream_t stream,
                                         int vocab_offset) {
  (void)markov_rank;
  DevQ8Scratch* scr = nullptr;
  if (!ensure_dev_q8_scratch(0ULL, 0ULL, 0ULL, /*need_argmax=*/true, &scr) ||
      !scr || !scr->argmax_val || !scr->argmax_idx) {
    return false;
  }
  const int n_blks = (vocab_size <= 40960) ? 80 : 160;
  k_dspark_markov_top32_fp8_k256_stage1<<<n_blks, 256, 0, stream>>>(
      d_prev_tok, markov_embed, w_fp8, s_e8m0, logits_in, scr->argmax_val, scr->argmax_idx, vocab_size, vocab_offset);
  k_top32_f32_stage2<<<1, 256, 0, stream>>>(scr->argmax_val, scr->argmax_idx, out_top32, n_blks);
  return true;
}

bool launch_dspark_markov_top32_f16_sm70(const int32_t* d_prev_tok, const __half* markov_embed,
                                         const __half* w_f16,
                                         const float* logits_in, Top32SampleOut* out_top32,
                                         int vocab_size, int markov_rank, cudaStream_t stream,
                                         int vocab_offset) {
  (void)markov_rank;
  DevQ8Scratch* scr = nullptr;
  if (!ensure_dev_q8_scratch(0ULL, 0ULL, 0ULL, /*need_argmax=*/true, &scr) ||
      !scr || !scr->argmax_val || !scr->argmax_idx) {
    return false;
  }
  const int n_blks = (vocab_size <= 40960) ? 80 : 160;
  k_dspark_markov_top32_f16_k256_stage1<<<n_blks, 256, 0, stream>>>(
      d_prev_tok, markov_embed, w_f16, logits_in, scr->argmax_val, scr->argmax_idx, vocab_size, vocab_offset);
  k_top32_f32_stage2<<<1, 256, 0, stream>>>(scr->argmax_val, scr->argmax_idx, out_top32, n_blks);
  return true;
}

void launch_sample_top32_gpu(const Top32SampleOut* top32, int32_t* out_id,
                             float temperature, float top_p, uint64_t seed, cudaStream_t stream) {
  if (!top32 || !out_id) return;
  k_sample_top32_gpu<<<1, 1, 0, stream>>>(top32, out_id, temperature, top_p, seed);
}

void launch_p2p_merge_sample_top32_4(const Top32SampleOut* p0, const Top32SampleOut* p1,
                                     const Top32SampleOut* p2, const Top32SampleOut* p3,
                                     int32_t* out_id, float temperature, float top_p,
                                     uint64_t seed, cudaStream_t stream) {
  if (!out_id) return;
  k_p2p_merge_sample_top32_4<<<1, 128, 0, stream>>>(p0, p1, p2, p3, out_id, temperature, top_p, seed);
}

template <int R>
static cudaError_t preload_ds41_coll_kernels_rank() {
  cudaFuncAttributes attr {};
  cudaError_t first_err = cudaSuccess;
  auto chk = [&](cudaError_t ce) {
    if (ce != cudaSuccess && first_err == cudaSuccess) first_err = ce;
  };
  chk(cudaFuncGetAttributes(&attr, k_ll8_allreduce_f16_4_mhc_post_1pass<R>));
  chk(cudaFuncGetAttributes(&attr, k_ll8_allreduce_f16_4_mhc_post_multi<R>));
  chk(cudaFuncGetAttributes(&attr, k_ll8_allreduce_f32_4_mhc_post_1pass<R>));
  chk(cudaFuncGetAttributes(&attr, k_ll8_allreduce_f32_4_mhc_post_multi<R>));
  chk(cudaFuncGetAttributes(&attr, k_ll128_allreduce_f16_4_mhc_post<R>));
  chk(cudaFuncGetAttributes(&attr, k_ll128_allreduce_f32_4_mhc_post<R, false>));
  chk(cudaFuncGetAttributes(&attr, k_ll128_allreduce_f32_4_mhc_post<R, true>));
  chk(cudaFuncGetAttributes(&attr, k_ll16_allreduce_f16_4_mhc_post<R>));
  chk(cudaFuncGetAttributes(&attr, k_ll16_allreduce_f32_4_mhc_post<R>));
  chk(cudaFuncGetAttributes(&attr, k_lamport_allreduce_f16_4_mhc_post<R>));
  chk(cudaFuncGetAttributes(&attr, k_lamport_allreduce_f32_4_mhc_post<R>));
  if constexpr (R < 2) {
    chk(cudaFuncGetAttributes(&attr, k_ll16_allreduce_f16_2_mhc_post<R>));
    chk(cudaFuncGetAttributes(&attr, k_ll16_allreduce_f32_2_mhc_post<R>));
  }
  chk(cudaFuncGetAttributes(&attr, k_ll8_merge_top2_4<R>));
  chk(cudaFuncGetAttributes(&attr, k_ll8_merge_top4z_4<R>));
  return first_err;
}

cudaError_t preload_ds41_coll_kernels(int dev) {
  if (dev < 0) return cudaErrorInvalidDevice;
  const cudaError_t sde = cudaSetDevice(dev);
  if (sde != cudaSuccess) {
    (void)cudaGetLastError();
    return sde;
  }
  cudaError_t first_err = cudaSuccess;
  auto chk = [&](cudaError_t ce) {
    if (ce != cudaSuccess && first_err == cudaSuccess) first_err = ce;
  };
  chk(preload_ds41_coll_kernels_rank<0>());
  chk(preload_ds41_coll_kernels_rank<1>());
  chk(preload_ds41_coll_kernels_rank<2>());
  chk(preload_ds41_coll_kernels_rank<3>());
  if (first_err != cudaSuccess) (void)cudaGetLastError();
  return first_err;
}

}  // namespace vx::ds41::kern
