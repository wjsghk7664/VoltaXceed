// Native Ampere sm_80/sm_86 CUDA kernels for Morrowmake FITQ 1.0 (.fitq) containers.
#include "mistral5/mistral5_fitq1.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "core/error.h"
#include "fitq/fitq_file.h"
#include "gpu/arch_policy.cuh"
#include "gpu/device_ctx.cuh"
#include "kern/kcommon.cuh"
#include "mistral5/mistral5_fitq1_cpu.h"
#include "mistral5/mistral5_kernels.cuh"
#if defined(CX_ARCH_PACK_ADA)
#include "arch/ada/ada_l2_policy.cuh"
#include "arch/ada/ada_moe_policy.h"
#endif

namespace vx::mistral5::fitq1 {
namespace {

__device__ constexpr uint32_t kSyAvK[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
__device__ constexpr uint32_t kFitqK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
__device__ constexpr uint32_t kFitqK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

template <int CODE>
struct CodeTraits;

template <> struct CodeTraits<kCodeT2> {
  static constexpr int W = 16;
  static constexpr int kS = 8;
  static constexpr int L = 32;
  static constexpr int c256 = 32347;
  static constexpr bool is_split = false;
  static constexpr int W_c = 16;
};
template <> struct CodeTraits<kCodeT2P5> {
  static constexpr int W = 20;
  static constexpr int kS = 10;
  static constexpr int L = 32;
  static constexpr int c256 = 32347;
  static constexpr bool is_split = false;
  static constexpr int W_c = 20;
};
template <> struct CodeTraits<kCodeT3> {
  static constexpr int W = 24;
  static constexpr int kS = 12;
  static constexpr int L = 32;
  static constexpr int c256 = 32347;
  static constexpr bool is_split = false;
  static constexpr int W_c = 24;
};
template <> struct CodeTraits<kCodeT3P5> {
  static constexpr int W = 28;
  static constexpr int kS = 6;
  static constexpr int L = 24;
  static constexpr int c256 = 5376;
  static constexpr bool is_split = true;
  static constexpr int W_c = 12;
  static constexpr int f_bits = 2;
  static constexpr bool is_q2 = true;
  static constexpr int sc = 1;
  static constexpr int delta = 4;
};
template <> struct CodeTraits<kCodeT4> {
  static constexpr int W = 32;
  static constexpr int kS = 8;
  static constexpr int L = 32;
  static constexpr int c256 = 7296;
  static constexpr bool is_split = true;
  static constexpr int W_c = 16;
  static constexpr int f_bits = 2;
  static constexpr bool is_q2 = false;
  static constexpr int sc = 1;
  static constexpr int delta = 4;
};
template <> struct CodeTraits<kCodeT5> {
  static constexpr int W = 40;
  static constexpr int kS = 8;
  static constexpr int L = 32;
  static constexpr int c256 = 29312;
  static constexpr bool is_split = true;
  static constexpr int W_c = 16;
  static constexpr int f_bits = 3;
  static constexpr bool is_q2 = false;
  static constexpr int sc = 4;
  static constexpr int delta = 7;
};
template <> struct CodeTraits<kCodeT6> {
  static constexpr int W = 48;
  static constexpr int kS = 8;
  static constexpr int L = 32;
  static constexpr int c256 = 28800;
  static constexpr bool is_split = true;
  static constexpr int W_c = 16;
  static constexpr int f_bits = 4;
  static constexpr bool is_q2 = false;
  static constexpr int sc = 4;
  static constexpr int delta = 3;
};

__device__ __forceinline__ float fitq1_f16(uint16_t bits) {
  return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

__device__ __forceinline__ int32_t dp4a_u8s8(uint32_t u8_4, int32_t s8_4, int32_t acc) {
  int32_t out = acc;
  asm volatile("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(u8_4), "r"(s8_4), "r"(acc));
  return out;
}

__device__ __forceinline__ float clamped_relu2(float x, float clamp_c) {
  if (x <= 0.0f) return 0.0f;
  if (clamp_c > 0.0f) {
    const float y = clamp_c * tanhf(x / clamp_c);
    return y * y;
  }
  return x * x;
}

// IEEE-754 bit-exact doubled-angle Pade [7/6] clamped_relu2 (max abs err <= 3.05e-8 vs exact tanh).
// Matches CPU AVX2 and scalar clamped_relu2 bit-for-bit so hybrid GPU+CPU MoE produces identical A8
// quantizations with zero 1-LSB rounding-tie drift across 28+ MoE layers!
__device__ __forceinline__ float clamped_relu2_pade(float x, float clamp_c) {
  const float pos = fmaxf(x, 0.0f);
  if (clamp_c <= 0.0f) return __fmul_rn(pos, pos);
  const float inv_c = __fdiv_rn(1.0f, clamp_c);
  const float z = fminf(__fmul_rn(pos, inv_c), 9.0f);
  const float zq = __fmul_rn(z, 0.25f);
  const float z2 = __fmul_rn(zq, zq);
  float num = __fmaf_rn(z2, __fadd_rn(378.0f, z2), 17325.0f);
  num = __fmul_rn(zq, __fmaf_rn(z2, num, 135135.0f));
  float den = __fmaf_rn(z2, __fmaf_rn(z2, 28.0f, 3150.0f), 62370.0f);
  den = __fmaf_rn(z2, den, 135135.0f);
  float t = __fdiv_rn(num, den);
  t = __fdiv_rn(__fmul_rn(2.0f, t), __fmaf_rn(t, t, 1.0f));
  t = __fdiv_rn(__fmul_rn(2.0f, t), __fmaf_rn(t, t, 1.0f));
  const float y = __fmul_rn(clamp_c, t);
  return __fmul_rn(y, y);
}

__device__ __forceinline__ float sign_mul(const uint32_t* bits, int idx) {
  if (!bits) return 1.0f;
  return ((__ldg(bits + (idx >> 5)) >> (idx & 31)) & 1u) ? -1.0f : 1.0f;
}

// Decode 4 u8 weights (packed in one u32) for step `step` (0..63) of a 16x16 FITQ 1.0 tile in smem.
template <int CODE>
__device__ __forceinline__ uint32_t decode_tile_step_smem(const uint32_t* sm_tile, int step) {
  using T = CodeTraits<CODE>;
  constexpr int B_c = 64 * T::kS;
  int s0 = (step + 1) * T::kS - T::L;
  if (s0 < 0) s0 += B_c;
  const int j = s0 >> 5;
  const int off = s0 & 31;
  const int j1 = (j + 1 == T::W_c) ? 0 : (j + 1);
  const uint32_t w_hi = sm_tile[j];
  const uint32_t w_lo = sm_tile[j1];
  uint32_t state = __funnelshift_l(w_lo, w_hi, static_cast<uint32_t>(off));
  if constexpr (T::L == 24) state >>= 8;

  if constexpr (!T::is_split) {
    const uint32_t r1 = state * kSyAvK[step & 3];
    return (r1 & 0x87878787u) * 0x11u + r1;
  } else {
    const uint32_t* wf = sm_tile + T::W_c;
    uint32_t f = 0;
    if constexpr (T::f_bits == 2) {
      f = (wf[step >> 2] >> (2 * (step & 3))) & 0x03030303u;
    } else if constexpr (T::f_bits == 4) {
      f = (wf[step >> 1] >> (4 * (step & 1))) & 0x0F0F0F0Fu;
    } else {
      // f_bits == 3
      const int g = step >> 3;
      const int s = step & 7;
      const uint32_t w0 = wf[3 * g];
      const uint32_t w1 = wf[3 * g + 1];
      const uint32_t w2 = wf[3 * g + 2];
      if (s == 0) f = w0 & 0x07070707u;
      else if (s == 1) f = (w0 >> 3) & 0x07070707u;
      else if (s == 2) f = w1 & 0x07070707u;
      else if (s == 3) f = (w1 >> 3) & 0x07070707u;
      else if (s == 4) f = w2 & 0x07070707u;
      else if (s == 5) f = (w2 >> 3) & 0x07070707u;
      else if (s == 6) f = ((w0 >> 6) & 0x03030303u) | ((w1 >> 4) & 0x04040404u);
      else f = ((w1 >> 7) & 0x01010101u) | ((w2 >> 5) & 0x06060606u);
    }
    const uint32_t A = state * kFitqK0[step & 3];
    uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
    if constexpr (!T::is_q2) {
      const uint32_t B_ = state * kFitqK1[step & 3];
      c += (B_ & 0x0F0F0F0Fu);
    }
    return static_cast<uint32_t>(T::sc) * c + static_cast<uint32_t>(T::delta) * f;
  }
}

template <int W>
__device__ __forceinline__ void load_tile_warp(const uint32_t* src, uint32_t* sm_tile, int lane) {
  constexpr int W4 = W >> 2;  // W is 16/20/24/28/32/40/48; src is >=16B aligned
  if (lane < W4) {
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(src) + lane);
    const int base = lane << 2;
    sm_tile[base + 0] = v.x;
    sm_tile[base + 1] = v.y;
    sm_tile[base + 2] = v.z;
    sm_tile[base + 3] = v.w;
  }
}

template <int W>
__device__ __forceinline__ void load_tile_warp_cpasync(const uint32_t* src, uint32_t* sm_tile, int lane) {
  static_assert((W & 3) == 0, "FITQ 1.0 tile word count must be a multiple of 4 (16B)");
  constexpr int W4 = W >> 2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (lane < W4) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tile + (lane << 2)));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(saddr), "l"(src + (lane << 2)));
  }
#else
  load_tile_warp<W>(src, sm_tile, lane);
#endif
}

template <int W>
__device__ __forceinline__ void load_tile_pair_warp(const uint32_t* src, uint32_t* sm_t0, uint32_t* sm_t1, int lane) {
  constexpr int W4 = W >> 2;  // 2 * W4 is 8..24 <= 32 -> load both adjacent tiles in ONE coalesced uint4 pass!
  if (lane < (W4 << 1)) {
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(src) + lane);
    uint32_t* dst = (lane < W4) ? (sm_t0 + (lane << 2)) : (sm_t1 + ((lane - W4) << 2));
    dst[0] = v.x;
    dst[1] = v.y;
    dst[2] = v.z;
    dst[3] = v.w;
  }
}

template <int W>
__device__ __forceinline__ void load_tile_pair_warp_cpasync(const uint32_t* src, uint32_t* sm_pair, int lane) {
  static_assert((W & 3) == 0, "FITQ 1.0 tile word count must be a multiple of 4 (16B)");
  constexpr int W4 = W >> 2;  // 2 * W4 in [8..24] <= 32: single coalesced 16B async copy into contiguous sm_pair[2*W]
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (lane < (W4 << 1)) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(sm_pair + (lane << 2)));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(saddr), "l"(src + (lane << 2)));
  }
#else
  load_tile_pair_warp<W>(src, sm_pair, sm_pair + W, lane);
#endif
}

__device__ __forceinline__ float fitq1_epilogue_scale(int32_t acc, int32_t sum_a, int32_t c256,
                                                      float x_scale, float sr_unit) {
  const int64_t centered =
      256LL * static_cast<int64_t>(acc) - static_cast<int64_t>(c256) * static_cast<int64_t>(sum_a);
  return static_cast<float>(centered) * (1.0f / 256.0f) * x_scale * sr_unit;
}

// ---- 1. Input Rotation R_in(x) + A8 Quantization / Exact FP32 Rotation ----

// Shared helper: in-CTA Sylvester FWHT of block size `b` (1..4096) in `sm[0..b-1]` using 256 threads.
__device__ __forceinline__ void cta_fwht_256(float* sm, int b, int tid) {
  if (b <= 1) return;
  const int half_b = b >> 1;
  for (int h = 1; h < b; h <<= 1) {
    const int mask = h - 1;
    for (int t = tid; t < half_b; t += 256) {
      const int lo = ((t & ~mask) << 1) | (t & mask);
      const int hi = lo | h;
      const float a = sm[lo];
      const float c = sm[hi];
      sm[lo] = a + c;
      sm[hi] = a - c;
    }
    __syncthreads();
  }
  const float inv_s = __fdiv_rn(1.0f, sqrtf(static_cast<float>(b)));
  for (int i = tid; i < b; i += 256) {
    sm[i] *= inv_s;
  }
  __syncthreads();
}

__device__ __forceinline__ float cta_reduce_max_256(float v, float* sm_red, int tid) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
  if (lane == 0) sm_red[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float x = (lane < 8) ? sm_red[lane] : 0.0f;
    for (int o = 4; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, o));
    if (lane == 0) sm_red[0] = x;
  }
  __syncthreads();
  return sm_red[0];
}

__device__ __forceinline__ int32_t cta_reduce_sum_i32_256(int32_t v, int32_t* sm_red, int tid) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  if (lane == 0) sm_red[warp] = v;
  __syncthreads();
  if (warp == 0) {
    int32_t x = (lane < 8) ? sm_red[lane] : 0;
    for (int o = 4; o > 0; o >>= 1) x += __shfl_xor_sync(0xFFFFFFFFu, x, o);
    if (lane == 0) sm_red[0] = x;
  }
  __syncthreads();
  return sm_red[0];
}

// Zero-SMEM, zero-barrier warp-level Sylvester FWHT-512 + A8 quantization for K <= 4096, K % 512 == 0, b == 512.
// Bit-for-bit identical butterfly order & rounding to cta_fwht_256 while replacing 88 __syncthreads() with 2!
__device__ __forceinline__ void cta_rot512_a8_fast(
    const float* __restrict__ xrow, const uint32_t* __restrict__ sign_in,
    int K, bool apply_relu2, float clamp_c,
    int8_t* __restrict__ dst_i8, float* __restrict__ x_scale_out, int32_t* __restrict__ x_sum_out,
    float* sm_rmax, int32_t* sm_rsum, int tid) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 9;  // 1..8 warps
  float r[16];
  float loc_max = 0.0f;

  if (warp < n_blks) {
    const int base = (warp << 9) + (lane << 4);
    const bool align16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
    if (align16) {
      const float4* p4 = reinterpret_cast<const float4*>(xrow + base);
      const float4 v0 = __ldg(p4 + 0);
      const float4 v1 = __ldg(p4 + 1);
      const float4 v2 = __ldg(p4 + 2);
      const float4 v3 = __ldg(p4 + 3);
      r[0] = v0.x; r[1] = v0.y; r[2] = v0.z; r[3] = v0.w;
      r[4] = v1.x; r[5] = v1.y; r[6] = v1.z; r[7] = v1.w;
      r[8] = v2.x; r[9] = v2.y; r[10] = v2.z; r[11] = v2.w;
      r[12] = v3.x; r[13] = v3.y; r[14] = v3.z; r[15] = v3.w;
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) r[j] = __ldg(xrow + base + j);
    }
    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = (lane & 1) << 4;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      float v = r[j];
      if (apply_relu2) v = clamped_relu2_pade(v, clamp_c);
      if ((sw >> (sh + j)) & 1u) v = -v;
      r[j] = v;
    }
    // Stages h = 1, 2, 4, 8 in-register
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
      const float a = r[i], c = r[i + 1];
      r[i] = a + c; r[i + 1] = a - c;
    }
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
      const float a0 = r[i + 0], c0 = r[i + 2]; r[i + 0] = a0 + c0; r[i + 2] = a0 - c0;
      const float a1 = r[i + 1], c1 = r[i + 3]; r[i + 1] = a1 + c1; r[i + 3] = a1 - c1;
    }
#pragma unroll
    for (int i = 0; i < 16; i += 8) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float a = r[i + k], c = r[i + k + 4];
        r[i + k] = a + c; r[i + k + 4] = a - c;
      }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float a = r[k], c = r[k + 8];
      r[k] = a + c; r[k + 8] = a - c;
    }
    // Stages h = 16, 32, 64, 128, 256 via warp shuffle (zero SMEM, zero __syncthreads!)
#pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
      const bool hi = (lane & m) != 0;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float p = __shfl_xor_sync(0xFFFFFFFFu, r[j], m);
        r[j] = hi ? (p - r[j]) : (r[j] + p);
      }
    }
    const float inv_s = __fdiv_rn(1.0f, sqrtf(512.0f));
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      r[j] *= inv_s;
      loc_max = fmaxf(loc_max, fabsf(r[j]));
    }
  }

  const float amax = fmaxf(cta_reduce_max_256(loc_max, sm_rmax, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;
  if (warp < n_blks) {
    const int base = (warp << 9) + (lane << 4);
    auto quant_pack4 = [&](float f0, float f1, float f2, float f3) -> uint32_t {
      const int q0 = max(-127, min(127, __float2int_rn(f0 * inv_s_q)));
      const int q1 = max(-127, min(127, __float2int_rn(f1 * inv_s_q)));
      const int q2 = max(-127, min(127, __float2int_rn(f2 * inv_s_q)));
      const int q3 = max(-127, min(127, __float2int_rn(f3 * inv_s_q)));
      loc_sum += q0 + q1 + q2 + q3;
      return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
             (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
             (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
             (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    };
    const uint32_t w0 = quant_pack4(r[0], r[1], r[2], r[3]);
    const uint32_t w1 = quant_pack4(r[4], r[5], r[6], r[7]);
    const uint32_t w2 = quant_pack4(r[8], r[9], r[10], r[11]);
    const uint32_t w3 = quant_pack4(r[12], r[13], r[14], r[15]);
    int8_t* dst = dst_i8 + base;
    if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
      *reinterpret_cast<uint4*>(dst) = make_uint4(w0, w1, w2, w3);
    } else {
      const uint32_t ws[4] = {w0, w1, w2, w3};
#pragma unroll
      for (int wi = 0; wi < 4; ++wi) {
        dst[wi * 4 + 0] = static_cast<int8_t>(ws[wi] & 0xFFu);
        dst[wi * 4 + 1] = static_cast<int8_t>((ws[wi] >> 8) & 0xFFu);
        dst[wi * 4 + 2] = static_cast<int8_t>((ws[wi] >> 16) & 0xFFu);
        dst[wi * 4 + 3] = static_cast<int8_t>((ws[wi] >> 24) & 0xFFu);
      }
    }
  }
  const int32_t tot_sum = cta_reduce_sum_i32_256(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    *x_scale_out = amax * (1.0f / 127.0f);
    *x_sum_out = tot_sum;
  }
}

// Zero-SMEM, 2-barrier warp-level Sylvester FWHT-256 + A8 quantization for K <= 2048, K % 256 == 0 (e.g. D_lat=768!).
// Bit-for-bit identical butterfly order & rounding to cta_fwht_256.
__device__ __forceinline__ void cta_rot256_a8_fast(
    const float* __restrict__ xrow, const uint32_t* __restrict__ sign_in,
    int K, bool apply_relu2, float clamp_c,
    int8_t* __restrict__ dst_i8, float* __restrict__ x_scale_out, int32_t* __restrict__ x_sum_out,
    float* sm_rmax, int32_t* sm_rsum, int tid) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 8;  // 1..8 warps
  float r[8];
  float loc_max = 0.0f;

  if (warp < n_blks) {
    const int base = (warp << 8) + (lane << 3);
    if ((reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u) {
      const float4* p4 = reinterpret_cast<const float4*>(xrow + base);
      const float4 v0 = __ldg(p4 + 0);
      const float4 v1 = __ldg(p4 + 1);
      r[0] = v0.x; r[1] = v0.y; r[2] = v0.z; r[3] = v0.w;
      r[4] = v1.x; r[5] = v1.y; r[6] = v1.z; r[7] = v1.w;
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) r[j] = __ldg(xrow + base + j);
    }
    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = (lane & 3) << 3;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float v = r[j];
      if (apply_relu2) v = clamped_relu2_pade(v, clamp_c);
      if ((sw >> (sh + j)) & 1u) v = -v;
      r[j] = v;
    }
    // Stages h = 1, 2, 4 in-register
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const float a = r[i], c = r[i + 1];
      r[i] = a + c; r[i + 1] = a - c;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
      const float a0 = r[i + 0], c0 = r[i + 2]; r[i + 0] = a0 + c0; r[i + 2] = a0 - c0;
      const float a1 = r[i + 1], c1 = r[i + 3]; r[i + 1] = a1 + c1; r[i + 3] = a1 - c1;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float a = r[k], c = r[k + 4];
      r[k] = a + c; r[k + 4] = a - c;
    }
    // Stages h = 8, 16, 32, 64, 128 via warp shuffle
#pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
      const bool hi = (lane & m) != 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float p = __shfl_xor_sync(0xFFFFFFFFu, r[j], m);
        r[j] = hi ? (p - r[j]) : (r[j] + p);
      }
    }
    const float inv_s = __fdiv_rn(1.0f, sqrtf(256.0f));
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      r[j] *= inv_s;
      loc_max = fmaxf(loc_max, fabsf(r[j]));
    }
  }

  const float amax = fmaxf(cta_reduce_max_256(loc_max, sm_rmax, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;
  if (warp < n_blks) {
    const int base = (warp << 8) + (lane << 3);
    auto quant_pack4 = [&](float f0, float f1, float f2, float f3) -> uint32_t {
      const int q0 = max(-127, min(127, __float2int_rn(f0 * inv_s_q)));
      const int q1 = max(-127, min(127, __float2int_rn(f1 * inv_s_q)));
      const int q2 = max(-127, min(127, __float2int_rn(f2 * inv_s_q)));
      const int q3 = max(-127, min(127, __float2int_rn(f3 * inv_s_q)));
      loc_sum += q0 + q1 + q2 + q3;
      return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
             (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
             (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
             (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    };
    const uint32_t w0 = quant_pack4(r[0], r[1], r[2], r[3]);
    const uint32_t w1 = quant_pack4(r[4], r[5], r[6], r[7]);
    int8_t* dst = dst_i8 + base;
    if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
      *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
    } else {
      const uint32_t ws[2] = {w0, w1};
#pragma unroll
      for (int wi = 0; wi < 2; ++wi) {
        dst[wi * 4 + 0] = static_cast<int8_t>(ws[wi] & 0xFFu);
        dst[wi * 4 + 1] = static_cast<int8_t>((ws[wi] >> 8) & 0xFFu);
        dst[wi * 4 + 2] = static_cast<int8_t>((ws[wi] >> 16) & 0xFFu);
        dst[wi * 4 + 3] = static_cast<int8_t>((ws[wi] >> 24) & 0xFFu);
      }
    }
  }
  const int32_t tot_sum = cta_reduce_sum_i32_256(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    *x_scale_out = amax * (1.0f / 127.0f);
    *x_sum_out = tot_sum;
  }
}

// 2-barrier, <=8 KB SMEM warp-level Sylvester FWHT-1024 + A8 quantization for K <= 4096, K % 1024 == 0
// (hits 100% of NemoChonk-95B MoE down K=4096 & linear_attn K=3072!). Replaces 48 barriers + 16 KB SMEM with 4 barriers + 8 KB SMEM!
// Bit-for-bit identical butterfly order & rounding to cta_fwht_256.
__device__ __forceinline__ void cta_rot1024_a8_fast(
    const float* __restrict__ xrow, const uint32_t* __restrict__ sign_in,
    int K, bool apply_relu2, float clamp_c,
    int8_t* __restrict__ dst_i8, float* __restrict__ x_scale_out, int32_t* __restrict__ x_sum_out,
    float* sm_ex, float* sm_rmax, int32_t* sm_rsum, int tid) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 10;       // 1..4 blocks of 1024
  const int act_warps = n_blks << 1; // 2..8 warps
  const bool active = (warp < act_warps);
  const int blk = warp >> 1;
  const bool is_hi = (warp & 1) != 0;
  float r[16];
  float loc_max = 0.0f;

  if (active) {
    const int base = (warp << 9) + (lane << 4);
    if ((reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u) {
      const float4* p4 = reinterpret_cast<const float4*>(xrow + base);
      const float4 v0 = __ldg(p4 + 0);
      const float4 v1 = __ldg(p4 + 1);
      const float4 v2 = __ldg(p4 + 2);
      const float4 v3 = __ldg(p4 + 3);
      r[0] = v0.x; r[1] = v0.y; r[2] = v0.z; r[3] = v0.w;
      r[4] = v1.x; r[5] = v1.y; r[6] = v1.z; r[7] = v1.w;
      r[8] = v2.x; r[9] = v2.y; r[10] = v2.z; r[11] = v2.w;
      r[12] = v3.x; r[13] = v3.y; r[14] = v3.z; r[15] = v3.w;
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) r[j] = __ldg(xrow + base + j);
    }
    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = (lane & 1) << 4;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      float v = r[j];
      if (apply_relu2) v = clamped_relu2_pade(v, clamp_c);
      if ((sw >> (sh + j)) & 1u) v = -v;
      r[j] = v;
    }
    // Stages h = 1, 2, 4, 8 in-register
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
      const float a = r[i], c = r[i + 1];
      r[i] = a + c; r[i + 1] = a - c;
    }
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
      const float a0 = r[i + 0], c0 = r[i + 2]; r[i + 0] = a0 + c0; r[i + 2] = a0 - c0;
      const float a1 = r[i + 1], c1 = r[i + 3]; r[i + 1] = a1 + c1; r[i + 3] = a1 - c1;
    }
#pragma unroll
    for (int i = 0; i < 16; i += 8) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float a = r[i + k], c = r[i + k + 4];
        r[i + k] = a + c; r[i + k + 4] = a - c;
      }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float a = r[k], c = r[k + 8];
      r[k] = a + c; r[k + 8] = a - c;
    }
    // Stages h = 16, 32, 64, 128, 256 via warp shuffle
#pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
      const bool hi = (lane & m) != 0;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float p = __shfl_xor_sync(0xFFFFFFFFu, r[j], m);
        r[j] = hi ? (p - r[j]) : (r[j] + p);
      }
    }
  }

  // Stage h = 512 cross-warp butterfly via sm_ex[n_blks * 512] (<= 8 KB SMEM, 100% float4 coalesced!)
  const int ex_off = (blk << 9) + (lane << 4);
  if (active && is_hi) {
    float4* s4 = reinterpret_cast<float4*>(sm_ex + ex_off);
    s4[0] = make_float4(r[0], r[1], r[2], r[3]);
    s4[1] = make_float4(r[4], r[5], r[6], r[7]);
    s4[2] = make_float4(r[8], r[9], r[10], r[11]);
    s4[3] = make_float4(r[12], r[13], r[14], r[15]);
  }
  __syncthreads();
  if (active && !is_hi) {
    float4* s4 = reinterpret_cast<float4*>(sm_ex + ex_off);
    const float4 o0 = s4[0];
    const float4 o1 = s4[1];
    const float4 o2 = s4[2];
    const float4 o3 = s4[3];
    const float h0 = r[0] - o0.x, h1 = r[1] - o0.y, h2 = r[2] - o0.z, h3 = r[3] - o0.w;
    const float h4 = r[4] - o1.x, h5 = r[5] - o1.y, h6 = r[6] - o1.z, h7 = r[7] - o1.w;
    const float h8 = r[8] - o2.x, h9 = r[9] - o2.y, h10 = r[10] - o2.z, h11 = r[11] - o2.w;
    const float h12 = r[12] - o3.x, h13 = r[13] - o3.y, h14 = r[14] - o3.z, h15 = r[15] - o3.w;
    r[0] += o0.x; r[1] += o0.y; r[2] += o0.z; r[3] += o0.w;
    r[4] += o1.x; r[5] += o1.y; r[6] += o1.z; r[7] += o1.w;
    r[8] += o2.x; r[9] += o2.y; r[10] += o2.z; r[11] += o2.w;
    r[12] += o3.x; r[13] += o3.y; r[14] += o3.z; r[15] += o3.w;
    s4[0] = make_float4(h0, h1, h2, h3);
    s4[1] = make_float4(h4, h5, h6, h7);
    s4[2] = make_float4(h8, h9, h10, h11);
    s4[3] = make_float4(h12, h13, h14, h15);
  }
  __syncthreads();
  if (active && is_hi) {
    const float4* s4 = reinterpret_cast<const float4*>(sm_ex + ex_off);
    const float4 h0 = s4[0];
    const float4 h1 = s4[1];
    const float4 h2 = s4[2];
    const float4 h3 = s4[3];
    r[0] = h0.x; r[1] = h0.y; r[2] = h0.z; r[3] = h0.w;
    r[4] = h1.x; r[5] = h1.y; r[6] = h1.z; r[7] = h1.w;
    r[8] = h2.x; r[9] = h2.y; r[10] = h2.z; r[11] = h2.w;
    r[12] = h3.x; r[13] = h3.y; r[14] = h3.z; r[15] = h3.w;
  }

  if (active) {
    const float inv_s = __fdiv_rn(1.0f, sqrtf(1024.0f));
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      r[j] *= inv_s;
      loc_max = fmaxf(loc_max, fabsf(r[j]));
    }
  }

  const float amax = fmaxf(cta_reduce_max_256(loc_max, sm_rmax, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;
  if (active) {
    const int base = (warp << 9) + (lane << 4);
    auto quant_pack4 = [&](float f0, float f1, float f2, float f3) -> uint32_t {
      const int q0 = max(-127, min(127, __float2int_rn(f0 * inv_s_q)));
      const int q1 = max(-127, min(127, __float2int_rn(f1 * inv_s_q)));
      const int q2 = max(-127, min(127, __float2int_rn(f2 * inv_s_q)));
      const int q3 = max(-127, min(127, __float2int_rn(f3 * inv_s_q)));
      loc_sum += q0 + q1 + q2 + q3;
      return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
             (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
             (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
             (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    };
    const uint32_t w0 = quant_pack4(r[0], r[1], r[2], r[3]);
    const uint32_t w1 = quant_pack4(r[4], r[5], r[6], r[7]);
    const uint32_t w2 = quant_pack4(r[8], r[9], r[10], r[11]);
    const uint32_t w3 = quant_pack4(r[12], r[13], r[14], r[15]);
    int8_t* dst = dst_i8 + base;
    if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
      *reinterpret_cast<uint4*>(dst) = make_uint4(w0, w1, w2, w3);
    } else {
      const uint32_t ws[4] = {w0, w1, w2, w3};
#pragma unroll
      for (int wi = 0; wi < 4; ++wi) {
        dst[wi * 4 + 0] = static_cast<int8_t>(ws[wi] & 0xFFu);
        dst[wi * 4 + 1] = static_cast<int8_t>((ws[wi] >> 8) & 0xFFu);
        dst[wi * 4 + 2] = static_cast<int8_t>((ws[wi] >> 16) & 0xFFu);
        dst[wi * 4 + 3] = static_cast<int8_t>((ws[wi] >> 24) & 0xFFu);
      }
    }
  }
  const int32_t tot_sum = cta_reduce_sum_i32_256(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    *x_scale_out = amax * (1.0f / 127.0f);
    *x_sum_out = tot_sum;
  }
}

// Zero-SMEM, 2-barrier warp-level Sylvester FWHT-512 + A8 quantization for 4096 < K <= 8192, K % 512 == 0
// (hits 100% of NemoChonk-Flash-422B D=5632, shared_ff=7168, and 512-aligned MoE exp_ff up to 7168!).
// Bit-for-bit identical butterfly order & rounding to cta_fwht_256.
__device__ __forceinline__ void cta_rot512_a8_fast_8k(
    const float* __restrict__ xrow, const uint32_t* __restrict__ sign_in,
    int K, bool apply_relu2, float clamp_c,
    int8_t* __restrict__ dst_i8, float* __restrict__ x_scale_out, int32_t* __restrict__ x_sum_out,
    float* sm_rmax, int32_t* sm_rsum, int tid) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 9;  // 9..16 blocks of 512 (2 passes over 8 warps)
  const bool align16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
  const float inv_s = __fdiv_rn(1.0f, sqrtf(512.0f));
  float r[2][16];
  float loc_max = 0.0f;

#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int blk = warp + (p << 3);
    if (blk < n_blks) {
      const int base = (blk << 9) + (lane << 4);
      if (align16) {
        const float4* p4 = reinterpret_cast<const float4*>(xrow + base);
        const float4 v0 = __ldg(p4 + 0);
        const float4 v1 = __ldg(p4 + 1);
        const float4 v2 = __ldg(p4 + 2);
        const float4 v3 = __ldg(p4 + 3);
        r[p][0] = v0.x; r[p][1] = v0.y; r[p][2] = v0.z; r[p][3] = v0.w;
        r[p][4] = v1.x; r[p][5] = v1.y; r[p][6] = v1.z; r[p][7] = v1.w;
        r[p][8] = v2.x; r[p][9] = v2.y; r[p][10] = v2.z; r[p][11] = v2.w;
        r[p][12] = v3.x; r[p][13] = v3.y; r[p][14] = v3.z; r[p][15] = v3.w;
      } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) r[p][j] = __ldg(xrow + base + j);
      }
      const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
      const int sh = (lane & 1) << 4;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        float v = r[p][j];
        if (apply_relu2) v = clamped_relu2_pade(v, clamp_c);
        if ((sw >> (sh + j)) & 1u) v = -v;
        r[p][j] = v;
      }
#pragma unroll
      for (int i = 0; i < 16; i += 2) {
        const float a = r[p][i], c = r[p][i + 1];
        r[p][i] = a + c; r[p][i + 1] = a - c;
      }
#pragma unroll
      for (int i = 0; i < 16; i += 4) {
        const float a0 = r[p][i + 0], c0 = r[p][i + 2]; r[p][i + 0] = a0 + c0; r[p][i + 2] = a0 - c0;
        const float a1 = r[p][i + 1], c1 = r[p][i + 3]; r[p][i + 1] = a1 + c1; r[p][i + 3] = a1 - c1;
      }
#pragma unroll
      for (int i = 0; i < 16; i += 8) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float a = r[p][i + k], c = r[p][i + k + 4];
          r[p][i + k] = a + c; r[p][i + k + 4] = a - c;
        }
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float a = r[p][k], c = r[p][k + 8];
        r[p][k] = a + c; r[p][k + 8] = a - c;
      }
#pragma unroll
      for (int m = 1; m <= 16; m <<= 1) {
        const bool hi = (lane & m) != 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float pr = __shfl_xor_sync(0xFFFFFFFFu, r[p][j], m);
          r[p][j] = hi ? (pr - r[p][j]) : (r[p][j] + pr);
        }
      }
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        r[p][j] *= inv_s;
        loc_max = fmaxf(loc_max, fabsf(r[p][j]));
      }
    }
  }

  const float amax = fmaxf(cta_reduce_max_256(loc_max, sm_rmax, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;
  auto quant_pack4 = [&](float f0, float f1, float f2, float f3) -> uint32_t {
    const int q0 = max(-127, min(127, __float2int_rn(f0 * inv_s_q)));
    const int q1 = max(-127, min(127, __float2int_rn(f1 * inv_s_q)));
    const int q2 = max(-127, min(127, __float2int_rn(f2 * inv_s_q)));
    const int q3 = max(-127, min(127, __float2int_rn(f3 * inv_s_q)));
    loc_sum += q0 + q1 + q2 + q3;
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
  };
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int blk = warp + (p << 3);
    if (blk < n_blks) {
      const int base = (blk << 9) + (lane << 4);
      const uint32_t w0 = quant_pack4(r[p][0], r[p][1], r[p][2], r[p][3]);
      const uint32_t w1 = quant_pack4(r[p][4], r[p][5], r[p][6], r[p][7]);
      const uint32_t w2 = quant_pack4(r[p][8], r[p][9], r[p][10], r[p][11]);
      const uint32_t w3 = quant_pack4(r[p][12], r[p][13], r[p][14], r[p][15]);
      int8_t* dst = dst_i8 + base;
      if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
        *reinterpret_cast<uint4*>(dst) = make_uint4(w0, w1, w2, w3);
      } else {
        const uint32_t ws[4] = {w0, w1, w2, w3};
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
          dst[wi * 4 + 0] = static_cast<int8_t>(ws[wi] & 0xFFu);
          dst[wi * 4 + 1] = static_cast<int8_t>((ws[wi] >> 8) & 0xFFu);
          dst[wi * 4 + 2] = static_cast<int8_t>((ws[wi] >> 16) & 0xFFu);
          dst[wi * 4 + 3] = static_cast<int8_t>((ws[wi] >> 24) & 0xFFu);
        }
      }
    }
  }
  const int32_t tot_sum = cta_reduce_sum_i32_256(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    *x_scale_out = amax * (1.0f / 127.0f);
    *x_sum_out = tot_sum;
  }
}

// 8 KB SMEM warp-level Sylvester FWHT-1024 + A8 quantization for 4096 < K <= 8192, K % 1024 == 0
// (hits Flash-422B shared_ff=7168 & MoE exp_ff=5120/6144/7168 with 0 global f32_buf round-trips!).
__device__ __forceinline__ void cta_rot1024_a8_fast_8k(
    const float* __restrict__ xrow, const uint32_t* __restrict__ sign_in,
    int K, bool apply_relu2, float clamp_c,
    int8_t* __restrict__ dst_i8, float* __restrict__ x_scale_out, int32_t* __restrict__ x_sum_out,
    float* sm_ex, float* sm_rmax, int32_t* sm_rsum, int tid) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 10;  // 5..8 blocks of 1024 (2 passes of <=4 blocks reusing 8 KB sm_ex!)
  const bool align16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
  const int loc_blk = warp >> 1;
  const bool is_hi = (warp & 1) != 0;
  const int ex_off = (loc_blk << 9) + (lane << 4);
  const float inv_s = __fdiv_rn(1.0f, sqrtf(1024.0f));
  float r[2][16];
  float loc_max = 0.0f;

#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int g_blk = (p << 2) + loc_blk;
    const bool active = (g_blk < n_blks);
    const int g_warp = (p << 3) + warp;
    if (active) {
      const int base = (g_warp << 9) + (lane << 4);
      if (align16) {
        const float4* p4 = reinterpret_cast<const float4*>(xrow + base);
        const float4 v0 = __ldg(p4 + 0);
        const float4 v1 = __ldg(p4 + 1);
        const float4 v2 = __ldg(p4 + 2);
        const float4 v3 = __ldg(p4 + 3);
        r[p][0] = v0.x; r[p][1] = v0.y; r[p][2] = v0.z; r[p][3] = v0.w;
        r[p][4] = v1.x; r[p][5] = v1.y; r[p][6] = v1.z; r[p][7] = v1.w;
        r[p][8] = v2.x; r[p][9] = v2.y; r[p][10] = v2.z; r[p][11] = v2.w;
        r[p][12] = v3.x; r[p][13] = v3.y; r[p][14] = v3.z; r[p][15] = v3.w;
      } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) r[p][j] = __ldg(xrow + base + j);
      }
      const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
      const int sh = (lane & 1) << 4;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        float v = r[p][j];
        if (apply_relu2) v = clamped_relu2_pade(v, clamp_c);
        if ((sw >> (sh + j)) & 1u) v = -v;
        r[p][j] = v;
      }
#pragma unroll
      for (int i = 0; i < 16; i += 2) {
        const float a = r[p][i], c = r[p][i + 1];
        r[p][i] = a + c; r[p][i + 1] = a - c;
      }
#pragma unroll
      for (int i = 0; i < 16; i += 4) {
        const float a0 = r[p][i + 0], c0 = r[p][i + 2]; r[p][i + 0] = a0 + c0; r[p][i + 2] = a0 - c0;
        const float a1 = r[p][i + 1], c1 = r[p][i + 3]; r[p][i + 1] = a1 + c1; r[p][i + 3] = a1 - c1;
      }
#pragma unroll
      for (int i = 0; i < 16; i += 8) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float a = r[p][i + k], c = r[p][i + k + 4];
          r[p][i + k] = a + c; r[p][i + k + 4] = a - c;
        }
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float a = r[p][k], c = r[p][k + 8];
        r[p][k] = a + c; r[p][k + 8] = a - c;
      }
#pragma unroll
      for (int m = 1; m <= 16; m <<= 1) {
        const bool hi = (lane & m) != 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float pr = __shfl_xor_sync(0xFFFFFFFFu, r[p][j], m);
          r[p][j] = hi ? (pr - r[p][j]) : (r[p][j] + pr);
        }
      }
    }
    if (p == 1) __syncthreads();  // ensure pass 0 finished reading sm_ex before pass 1 writes it
    if (active && is_hi) {
      float4* s4 = reinterpret_cast<float4*>(sm_ex + ex_off);
      s4[0] = make_float4(r[p][0], r[p][1], r[p][2], r[p][3]);
      s4[1] = make_float4(r[p][4], r[p][5], r[p][6], r[p][7]);
      s4[2] = make_float4(r[p][8], r[p][9], r[p][10], r[p][11]);
      s4[3] = make_float4(r[p][12], r[p][13], r[p][14], r[p][15]);
    }
    __syncthreads();
    if (active && !is_hi) {
      float4* s4 = reinterpret_cast<float4*>(sm_ex + ex_off);
      const float4 o0 = s4[0], o1 = s4[1], o2 = s4[2], o3 = s4[3];
      const float h0 = r[p][0] - o0.x, h1 = r[p][1] - o0.y, h2 = r[p][2] - o0.z, h3 = r[p][3] - o0.w;
      const float h4 = r[p][4] - o1.x, h5 = r[p][5] - o1.y, h6 = r[p][6] - o1.z, h7 = r[p][7] - o1.w;
      const float h8 = r[p][8] - o2.x, h9 = r[p][9] - o2.y, h10 = r[p][10] - o2.z, h11 = r[p][11] - o2.w;
      const float h12 = r[p][12] - o3.x, h13 = r[p][13] - o3.y, h14 = r[p][14] - o3.z, h15 = r[p][15] - o3.w;
      r[p][0] += o0.x; r[p][1] += o0.y; r[p][2] += o0.z; r[p][3] += o0.w;
      r[p][4] += o1.x; r[p][5] += o1.y; r[p][6] += o1.z; r[p][7] += o1.w;
      r[p][8] += o2.x; r[p][9] += o2.y; r[p][10] += o2.z; r[p][11] += o2.w;
      r[p][12] += o3.x; r[p][13] += o3.y; r[p][14] += o3.z; r[p][15] += o3.w;
      s4[0] = make_float4(h0, h1, h2, h3);
      s4[1] = make_float4(h4, h5, h6, h7);
      s4[2] = make_float4(h8, h9, h10, h11);
      s4[3] = make_float4(h12, h13, h14, h15);
    }
    __syncthreads();
    if (active && is_hi) {
      const float4* s4 = reinterpret_cast<const float4*>(sm_ex + ex_off);
      const float4 h0 = s4[0], h1 = s4[1], h2 = s4[2], h3 = s4[3];
      r[p][0] = h0.x; r[p][1] = h0.y; r[p][2] = h0.z; r[p][3] = h0.w;
      r[p][4] = h1.x; r[p][5] = h1.y; r[p][6] = h1.z; r[p][7] = h1.w;
      r[p][8] = h2.x; r[p][9] = h2.y; r[p][10] = h2.z; r[p][11] = h2.w;
      r[p][12] = h3.x; r[p][13] = h3.y; r[p][14] = h3.z; r[p][15] = h3.w;
    }
    if (active) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        r[p][j] *= inv_s;
        loc_max = fmaxf(loc_max, fabsf(r[p][j]));
      }
    }
  }

  const float amax = fmaxf(cta_reduce_max_256(loc_max, sm_rmax, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;
  auto quant_pack4 = [&](float f0, float f1, float f2, float f3) -> uint32_t {
    const int q0 = max(-127, min(127, __float2int_rn(f0 * inv_s_q)));
    const int q1 = max(-127, min(127, __float2int_rn(f1 * inv_s_q)));
    const int q2 = max(-127, min(127, __float2int_rn(f2 * inv_s_q)));
    const int q3 = max(-127, min(127, __float2int_rn(f3 * inv_s_q)));
    loc_sum += q0 + q1 + q2 + q3;
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
  };
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int g_blk = (p << 2) + loc_blk;
    if (g_blk < n_blks) {
      const int g_warp = (p << 3) + warp;
      const int base = (g_warp << 9) + (lane << 4);
      const uint32_t w0 = quant_pack4(r[p][0], r[p][1], r[p][2], r[p][3]);
      const uint32_t w1 = quant_pack4(r[p][4], r[p][5], r[p][6], r[p][7]);
      const uint32_t w2 = quant_pack4(r[p][8], r[p][9], r[p][10], r[p][11]);
      const uint32_t w3 = quant_pack4(r[p][12], r[p][13], r[p][14], r[p][15]);
      int8_t* dst = dst_i8 + base;
      if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
        *reinterpret_cast<uint4*>(dst) = make_uint4(w0, w1, w2, w3);
      } else {
        const uint32_t ws[4] = {w0, w1, w2, w3};
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
          dst[wi * 4 + 0] = static_cast<int8_t>(ws[wi] & 0xFFu);
          dst[wi * 4 + 1] = static_cast<int8_t>((ws[wi] >> 8) & 0xFFu);
          dst[wi * 4 + 2] = static_cast<int8_t>((ws[wi] >> 16) & 0xFFu);
          dst[wi * 4 + 3] = static_cast<int8_t>((ws[wi] >> 24) & 0xFFu);
        }
      }
    }
  }
  const int32_t tot_sum = cta_reduce_sum_i32_256(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    *x_scale_out = amax * (1.0f / 127.0f);
    *x_sum_out = tot_sum;
  }
}

template <bool ExactOnly>
__global__ void __launch_bounds__(256) m5_fitq1_rot_row_kernel(
    const float* __restrict__ x, const uint32_t* __restrict__ sign_in,
    int R, int K, int rot_in, bool apply_relu2, float clamp_c,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum,
    float* __restrict__ f32_buf) {
  extern __shared__ float sm_dyn[];
  __shared__ float sm_rmax[8];
  __shared__ int32_t sm_rsum[8];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const float* xrow = x + static_cast<int64_t>(row) * K;
  const int b = (rot_in > 1) ? rot_in : 1;

  if constexpr (ExactOnly) {
    float* dst = f32_buf + static_cast<int64_t>(row) * K;
    if (b == 1) {
      for (int i = tid; i < K; i += 256) {
        float v = __ldg(xrow + i);
        if (apply_relu2) v = clamped_relu2(v, clamp_c);
        dst[i] = v;
      }
      return;
    }
    for (int blk = 0; blk < K; blk += b) {
      for (int i = tid; i < b; i += 256) {
        float v = __ldg(xrow + blk + i);
        if (apply_relu2) v = clamped_relu2(v, clamp_c);
        sm_dyn[i] = v * sign_mul(sign_in, blk + i);
      }
      __syncthreads();
      cta_fwht_256(sm_dyn, b, tid);
      for (int i = tid; i < b; i += 256) {
        dst[blk + i] = sm_dyn[i];
      }
      __syncthreads();
    }
    return;
  } else {
    float loc_max = 0.0f;
    // Zero-SMEM / 2-barrier warp-register fast paths for b==256, 512, 1024 (hits 100% of Nano-95B & Flash-422B!)
    if (b == 512 && K <= 4096 && (K & 511) == 0) {
      cta_rot512_a8_fast(xrow, sign_in, K, apply_relu2, clamp_c,
                         x_i8 + static_cast<int64_t>(row) * K, &x_scale[row], &x_sum[row],
                         sm_rmax, sm_rsum, tid);
      return;
    }
    if (b == 512 && K <= 8192 && (K & 511) == 0) {
      cta_rot512_a8_fast_8k(xrow, sign_in, K, apply_relu2, clamp_c,
                            x_i8 + static_cast<int64_t>(row) * K, &x_scale[row], &x_sum[row],
                            sm_rmax, sm_rsum, tid);
      return;
    }
    if (b == 256 && K <= 2048 && (K & 255) == 0) {
      cta_rot256_a8_fast(xrow, sign_in, K, apply_relu2, clamp_c,
                         x_i8 + static_cast<int64_t>(row) * K, &x_scale[row], &x_sum[row],
                         sm_rmax, sm_rsum, tid);
      return;
    }
    if (b == 1024 && K <= 4096 && (K & 1023) == 0) {
      cta_rot1024_a8_fast(xrow, sign_in, K, apply_relu2, clamp_c,
                          x_i8 + static_cast<int64_t>(row) * K, &x_scale[row], &x_sum[row],
                          sm_dyn, sm_rmax, sm_rsum, tid);
      return;
    }
    if (b == 1024 && K <= 8192 && (K & 1023) == 0) {
      cta_rot1024_a8_fast_8k(xrow, sign_in, K, apply_relu2, clamp_c,
                             x_i8 + static_cast<int64_t>(row) * K, &x_scale[row], &x_sum[row],
                             sm_dyn, sm_rmax, sm_rsum, tid);
      return;
    }
    // Fast 100%-smem path for K <= 8192 (<= 32 KB smem -> 0 B global spill, 3 CTAs/SM on sm_86!).
    if (K <= 8192) {
      if (b == 1) {
        for (int i = tid; i < K; i += 256) {
          float v = __ldg(xrow + i);
          if (apply_relu2) v = clamped_relu2_pade(v, clamp_c);
          sm_dyn[i] = v;
          loc_max = fmaxf(loc_max, fabsf(v));
        }
        __syncthreads();
      } else {
        for (int blk = 0; blk < K; blk += b) {
          float* sb = sm_dyn + blk;
          for (int i = tid; i < b; i += 256) {
            float v = __ldg(xrow + blk + i);
            if (apply_relu2) v = clamped_relu2_pade(v, clamp_c);
            sb[i] = v * sign_mul(sign_in, blk + i);
          }
          __syncthreads();
          cta_fwht_256(sb, b, tid);
          for (int i = tid; i < b; i += 256) {
            loc_max = fmaxf(loc_max, fabsf(sb[i]));
          }
        }
      }
      const float amax = fmaxf(cta_reduce_max_256(loc_max, sm_rmax, tid), 1e-8f);
      const float inv_s = 127.0f / amax;
      int8_t* dst = x_i8 + static_cast<int64_t>(row) * K;
      int32_t loc_sum = 0;
      for (int i = tid; i < K; i += 256) {
        const int q = max(-127, min(127, __float2int_rn(sm_dyn[i] * inv_s)));
        dst[i] = static_cast<int8_t>(q);
        loc_sum += q;
      }
      const int32_t tot_sum = cta_reduce_sum_i32_256(loc_sum, sm_rsum, tid);
      if (tid == 0) {
        x_scale[row] = amax * (1.0f / 127.0f);
        x_sum[row] = tot_sum;
      }
      return;
    }

    // Large-K path (K > 8192, e.g., dense ffn.w2 K=12288/22528): stage x_rot in f32_buf, then quantize.
    float* tmp = f32_buf + static_cast<int64_t>(row) * K;
    if (b == 1) {
      for (int i = tid; i < K; i += 256) {
        float v = __ldg(xrow + i);
        if (apply_relu2) v = clamped_relu2_pade(v, clamp_c);
        tmp[i] = v;
        loc_max = fmaxf(loc_max, fabsf(v));
      }
    } else {
      for (int blk = 0; blk < K; blk += b) {
        for (int i = tid; i < b; i += 256) {
          float v = __ldg(xrow + blk + i);
          if (apply_relu2) v = clamped_relu2_pade(v, clamp_c);
          sm_dyn[i] = v * sign_mul(sign_in, blk + i);
        }
        __syncthreads();
        cta_fwht_256(sm_dyn, b, tid);
        for (int i = tid; i < b; i += 256) {
          const float v = sm_dyn[i];
          tmp[blk + i] = v;
          loc_max = fmaxf(loc_max, fabsf(v));
        }
        __syncthreads();
      }
    }
    const float amax = fmaxf(cta_reduce_max_256(loc_max, sm_rmax, tid), 1e-8f);
    const float inv_s = 127.0f / amax;
    int8_t* dst = x_i8 + static_cast<int64_t>(row) * K;
    int32_t loc_sum = 0;
    for (int i = tid; i < K; i += 256) {
      const int q = max(-127, min(127, __float2int_rn(tmp[i] * inv_s)));
      dst[i] = static_cast<int8_t>(q);
      loc_sum += q;
    }
    const int32_t tot_sum = cta_reduce_sum_i32_256(loc_sum, sm_rsum, tid);
    if (tid == 0) {
      x_scale[row] = amax * (1.0f / 127.0f);
      x_sum[row] = tot_sum;
    }
  }
}

// Grouped MoE per-expert input rotation (each expert g has its own sign_in & rot_in in dn_descs[g]).
template <bool ExactOnly>
__global__ void __launch_bounds__(256, 2) m5_fitq1_moe_rot_cell_kernel(
    const float* __restrict__ h_in, const Fitq1ExpertDesc* __restrict__ dn_descs,
    const int32_t* __restrict__ starts, int ng_max, int cells_max, int K,
    bool apply_relu2, float clamp_c,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum,
    float* __restrict__ f32_buf, const int32_t* __restrict__ d_counts) {
  extern __shared__ float sm_dyn[];
  __shared__ float sm_rmax[8];
  __shared__ int32_t sm_rsum[8];
  __shared__ int sm_g;

  const int ng = d_counts ? d_counts[0] : ng_max;
  const int n_cells = d_counts ? d_counts[1] : cells_max;
  const int cell = static_cast<int>(blockIdx.x);
  if (cell >= n_cells || ng <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (starts[mid] <= cell) lo = mid;
      else hi = mid - 1;
    }
    sm_g = lo;
  }
  __syncthreads();
  const int g = sm_g;
  const uint32_t* sign_in = dn_descs[g].sign_in;
  const int b = (dn_descs[g].rot_in > 1) ? static_cast<int>(dn_descs[g].rot_in) : 1;
  const float* xrow = h_in + static_cast<int64_t>(cell) * K;

  if constexpr (ExactOnly) {
    float* dst = f32_buf + static_cast<int64_t>(cell) * K;
    if (b == 1) {
      for (int i = tid; i < K; i += 256) {
        float v = __ldg(xrow + i);
        if (apply_relu2) v = clamped_relu2(v, clamp_c);
        dst[i] = v;
      }
      return;
    }
    for (int blk = 0; blk < K; blk += b) {
      for (int i = tid; i < b; i += 256) {
        float v = __ldg(xrow + blk + i);
        if (apply_relu2) v = clamped_relu2(v, clamp_c);
        sm_dyn[i] = v * sign_mul(sign_in, blk + i);
      }
      __syncthreads();
      cta_fwht_256(sm_dyn, b, tid);
      for (int i = tid; i < b; i += 256) dst[blk + i] = sm_dyn[i];
      __syncthreads();
    }
    return;
  } else {
    int8_t* dst = x_i8 + static_cast<int64_t>(cell) * K;
    float* dst_sc = x_scale + cell;
    int32_t* dst_su = x_sum + cell;
    if (b == 512 && K <= 4096 && (K & 511) == 0) {
      cta_rot512_a8_fast(xrow, sign_in, K, apply_relu2, clamp_c,
                         dst, dst_sc, dst_su, sm_rmax, sm_rsum, tid);
      return;
    }
    if (b == 512 && K <= 8192 && (K & 511) == 0) {
      cta_rot512_a8_fast_8k(xrow, sign_in, K, apply_relu2, clamp_c,
                            dst, dst_sc, dst_su, sm_rmax, sm_rsum, tid);
      return;
    }
    if (b == 256 && K <= 2048 && (K & 255) == 0) {
      cta_rot256_a8_fast(xrow, sign_in, K, apply_relu2, clamp_c,
                         dst, dst_sc, dst_su, sm_rmax, sm_rsum, tid);
      return;
    }
    if (b == 1024 && K <= 4096 && (K & 1023) == 0) {
      cta_rot1024_a8_fast(xrow, sign_in, K, apply_relu2, clamp_c,
                          dst, dst_sc, dst_su, sm_dyn, sm_rmax, sm_rsum, tid);
      return;
    }
    if (b == 1024 && K <= 8192 && (K & 1023) == 0) {
      cta_rot1024_a8_fast_8k(xrow, sign_in, K, apply_relu2, clamp_c,
                             dst, dst_sc, dst_su, sm_dyn, sm_rmax, sm_rsum, tid);
      return;
    }
    float loc_max = 0.0f;
    if (K <= 8192) {
      if (b == 1) {
        for (int i = tid; i < K; i += 256) {
          float v = __ldg(xrow + i);
          if (apply_relu2) v = clamped_relu2_pade(v, clamp_c);
          sm_dyn[i] = v;
          loc_max = fmaxf(loc_max, fabsf(v));
        }
        __syncthreads();
      } else {
        for (int blk = 0; blk < K; blk += b) {
          float* sb = sm_dyn + blk;
          for (int i = tid; i < b; i += 256) {
            float v = __ldg(xrow + blk + i);
            if (apply_relu2) v = clamped_relu2_pade(v, clamp_c);
            sb[i] = v * sign_mul(sign_in, blk + i);
          }
          __syncthreads();
          cta_fwht_256(sb, b, tid);
          for (int i = tid; i < b; i += 256) {
            loc_max = fmaxf(loc_max, fabsf(sb[i]));
          }
        }
      }
      const float amax = fmaxf(cta_reduce_max_256(loc_max, sm_rmax, tid), 1e-8f);
      const float inv_s = 127.0f / amax;
      int32_t loc_sum = 0;
      for (int i = tid; i < K; i += 256) {
        const int q = max(-127, min(127, __float2int_rn(sm_dyn[i] * inv_s)));
        dst[i] = static_cast<int8_t>(q);
        loc_sum += q;
      }
      const int32_t tot_sum = cta_reduce_sum_i32_256(loc_sum, sm_rsum, tid);
      if (tid == 0) {
        *dst_sc = amax * (1.0f / 127.0f);
        *dst_su = tot_sum;
      }
      return;
    }
    float* tmp = f32_buf + static_cast<int64_t>(cell) * K;
    for (int blk = 0; blk < K; blk += b) {
      for (int i = tid; i < b; i += 256) {
        float v = __ldg(xrow + blk + i);
        if (apply_relu2) v = clamped_relu2_pade(v, clamp_c);
        sm_dyn[i] = (b > 1) ? (v * sign_mul(sign_in, blk + i)) : v;
      }
      __syncthreads();
      if (b > 1) cta_fwht_256(sm_dyn, b, tid);
      for (int i = tid; i < b; i += 256) {
        const float v = sm_dyn[i];
        tmp[blk + i] = v;
        loc_max = fmaxf(loc_max, fabsf(v));
      }
      __syncthreads();
    }
    const float amax = fmaxf(cta_reduce_max_256(loc_max, sm_rmax, tid), 1e-8f);
    const float inv_s = 127.0f / amax;
    int32_t loc_sum = 0;
    for (int i = tid; i < K; i += 256) {
      const int q = max(-127, min(127, __float2int_rn(tmp[i] * inv_s)));
      dst[i] = static_cast<int8_t>(q);
      loc_sum += q;
    }
    const int32_t tot_sum = cta_reduce_sum_i32_256(loc_sum, sm_rsum, tid);
    if (tid == 0) {
      *dst_sc = amax * (1.0f / 127.0f);
      *dst_su = tot_sum;
    }
  }
}

// ---- 2. Output Inverse Rotation R_out^-1(y~) = sigma_out * had_b(y~) ----

__device__ __forceinline__ void warp_fwht128_in_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
  // Stage h=1 (pairs (0,1), (2,3))
  {
    const float a0 = v0 + v1, b0 = v0 - v1;
    const float a1 = v2 + v3, b1 = v2 - v3;
    v0 = a0; v1 = b0; v2 = a1; v3 = b1;
  }
  // Stage h=2 (pairs (0,2), (1,3))
  {
    const float a0 = v0 + v2, b0 = v0 - v2;
    const float a1 = v1 + v3, b1 = v1 - v3;
    v0 = a0; v1 = a1; v2 = b0; v3 = b1;
  }
  // Stages h=4, 8, 16, 32, 64 across warp lanes (masks 1, 2, 4, 8, 16)
#pragma unroll
  for (int m = 1; m <= 16; m <<= 1) {
    const bool hi = (lane & m) != 0;
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, m);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, m);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, m);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, m);
    v0 = hi ? (p0 - v0) : (v0 + p0);
    v1 = hi ? (p1 - v1) : (v1 + p1);
    v2 = hi ? (p2 - v2) : (v2 + p2);
    v3 = hi ? (p3 - v3) : (v3 + p3);
  }
  constexpr float kInvSqrt128 = 0.08838834764831844f;
  v0 *= kInvSqrt128;
  v1 *= kInvSqrt128;
  v2 *= kInvSqrt128;
  v3 *= kInvSqrt128;
}

// Note: y_in, y_out, and y_out2 intentionally omit __restrict__ because in-place launches pass (y1, ..., y1).
__global__ void __launch_bounds__(128) m5_fitq1_inv_rot128_kernel(
    const float* y_in, const uint32_t* __restrict__ out_signs,
    int R, int M, int ld_in, int ld_out, bool add_to_y, float* y_out,
    float* y_out2 = nullptr, int ld_out2 = 0, int split_m = 0) {
  const int nblk = M >> 7;
  const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (wid >= R * nblk) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int r = wid / nblk;
  const int blk = wid - r * nblk;
  const int col0 = blk * 128 + lane * 4;

  const bool is_s2 = (y_out2 != nullptr && col0 >= split_m);
  const float* src_p = is_s2 ? (y_out2 + static_cast<int64_t>(r) * ld_out2 + (col0 - split_m))
                             : (y_in + static_cast<int64_t>(r) * ld_in + col0);
  const float4 v = *reinterpret_cast<const float4*>(src_p);
  float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
  warp_fwht128_in_reg(v0, v1, v2, v3, lane);

  if (out_signs) {
    const uint32_t sw = __ldg(out_signs + (col0 >> 5));
    const int sh = col0 & 31;
    if ((sw >> (sh + 0)) & 1u) v0 = -v0;
    if ((sw >> (sh + 1)) & 1u) v1 = -v1;
    if ((sw >> (sh + 2)) & 1u) v2 = -v2;
    if ((sw >> (sh + 3)) & 1u) v3 = -v3;
  }
  float* dst = is_s2 ? (y_out2 + static_cast<int64_t>(r) * ld_out2 + (col0 - split_m))
                     : (y_out + static_cast<int64_t>(r) * ld_out + col0);
  if (add_to_y) {
    const float4 cur = *reinterpret_cast<const float4*>(dst);
    *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
  } else {
    *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
  }
}

// Note: y_in, y_out, and y_out2 intentionally omit __restrict__ because in-place launches pass (y1, ..., y1).
__global__ void __launch_bounds__(256) m5_fitq1_inv_rot_gen_kernel(
    const float* y_in, const uint32_t* __restrict__ out_signs,
    int R, int M, int ld_in, int ld_out, int rot_out, bool add_to_y, float* y_out,
    float* y_out2 = nullptr, int ld_out2 = 0, int split_m = 0) {
  extern __shared__ float sm[];
  const int nblk = M / rot_out;
  const int bid = static_cast<int>(blockIdx.x);
  if (bid >= R * nblk) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int r = bid / nblk;
  const int blk = bid - r * nblk;
  const int col0 = blk * rot_out;
  const bool is_s2 = (y_out2 != nullptr && col0 >= split_m);
  const float* src_row = is_s2 ? (y_out2 + static_cast<int64_t>(r) * ld_out2 + (col0 - split_m))
                               : (y_in + static_cast<int64_t>(r) * ld_in + col0);
  float* dst_row = is_s2 ? (y_out2 + static_cast<int64_t>(r) * ld_out2 + (col0 - split_m))
                         : (y_out + static_cast<int64_t>(r) * ld_out + col0);
  for (int i = tid; i < rot_out; i += 256) {
    sm[i] = src_row[i];
  }
  __syncthreads();
  cta_fwht_256(sm, rot_out, tid);
  for (int i = tid; i < rot_out; i += 256) {
    const float v = sm[i] * sign_mul(out_signs, col0 + i);
    float* dst = dst_row + i;
    *dst = add_to_y ? (*dst + v) : v;
  }
}

// Grouped MoE output inverse rotation + optional weighted scatter (for Up in-place or Down weighted combine).
// Note: y_in and out intentionally omit __restrict__ because the Up path invokes this kernel in-place (h_out -> h_out).
template <bool IsDown, bool AtomicOut>
__global__ void __launch_bounds__(128) m5_fitq1_moe_inv_rot_kernel(
    const float* y_in, const Fitq1ExpertDesc* __restrict__ descs,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ cell_row,
    const float* __restrict__ cell_w,
    int ng_max, int cells_max, int M, float* out,
    const int32_t* __restrict__ d_counts) {
  const int ng = d_counts ? d_counts[0] : ng_max;
  const int n_cells = d_counts ? d_counts[1] : cells_max;
  const int nblk128 = M >> 7;
  const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (wid >= n_cells * nblk128 || ng <= 0) return;

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int cell = wid / nblk128;
  const int blk = wid - cell * nblk128;

  int g = 0;
  if (lane == 0) {
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (starts[mid] <= cell) lo = mid;
      else hi = mid - 1;
    }
    g = lo;
  }
  g = __shfl_sync(0xFFFFFFFFu, g, 0);

  const int rot_out = static_cast<int>(descs[g].rot_out);
  const uint32_t* out_signs = descs[g].out_signs;
  const int col0 = blk * 128 + lane * 4;

  const float4 v = *reinterpret_cast<const float4*>(y_in + static_cast<int64_t>(cell) * M + col0);
  float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;

  if (rot_out == 128) {
    warp_fwht128_in_reg(v0, v1, v2, v3, lane);
  } else if (rot_out > 1) {
    // Sub-128 power-of-2 block inside the 128-element warp span
    if (rot_out >= 2) {
      const float a0 = v0 + v1, b0 = v0 - v1;
      const float a1 = v2 + v3, b1 = v2 - v3;
      v0 = a0; v1 = b0; v2 = a1; v3 = b1;
    }
    if (rot_out >= 4) {
      const float a0 = v0 + v2, b0 = v0 - v2;
      const float a1 = v1 + v3, b1 = v1 - v3;
      v0 = a0; v1 = a1; v2 = b0; v3 = b1;
    }
    for (int h = 4; h < rot_out; h <<= 1) {
      const int m = h >> 2;
      const bool hi = (lane & m) != 0;
      const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, m);
      const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, m);
      const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, m);
      const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, m);
      v0 = hi ? (p0 - v0) : (v0 + p0);
      v1 = hi ? (p1 - v1) : (v1 + p1);
      v2 = hi ? (p2 - v2) : (v2 + p2);
      v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    const float inv_s = rsqrtf(static_cast<float>(rot_out));
    v0 *= inv_s; v1 *= inv_s; v2 *= inv_s; v3 *= inv_s;
  }

  if (rot_out > 1 && out_signs) {
    const uint32_t sw = __ldg(out_signs + (col0 >> 5));
    const int sh = col0 & 31;
    if ((sw >> (sh + 0)) & 1u) v0 = -v0;
    if ((sw >> (sh + 1)) & 1u) v1 = -v1;
    if ((sw >> (sh + 2)) & 1u) v2 = -v2;
    if ((sw >> (sh + 3)) & 1u) v3 = -v3;
  }

  if constexpr (IsDown) {
    const float w = cell_w[cell];
    v0 *= w; v1 *= w; v2 *= w; v3 *= w;
    if constexpr (AtomicOut) {
      float* dst = out + static_cast<int64_t>(cell_row[cell]) * M + col0;
      atomicAdd(dst + 0, v0);
      atomicAdd(dst + 1, v1);
      atomicAdd(dst + 2, v2);
      atomicAdd(dst + 3, v3);
    } else {
      *reinterpret_cast<float4*>(out + static_cast<int64_t>(cell) * M + col0) = make_float4(v0, v1, v2, v3);
    }
  } else {
    *reinterpret_cast<float4*>(out + static_cast<int64_t>(cell) * M + col0) = make_float4(v0, v1, v2, v3);
  }
}

// ---- 3. Dense Packed Linear Kernels (Exact FP32, Decode dp4a, Prefill mma.m16n8k32) ----

template <int CODE>
__global__ void __launch_bounds__(128) m5_fitq1_packed_exact_kernel(
    const uint32_t* __restrict__ streams, const uint16_t* __restrict__ s_row,
    float unit, const float* __restrict__ x_rot,
    int R, int M, int K, int ld_y, bool add_to_y, float* __restrict__ y_out,
    float* __restrict__ y_out2 = nullptr, int ld_y2 = 0, int split_m = 0) {
  using T = CodeTraits<CODE>;
  __shared__ uint32_t sm_tile[4][T::W];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tr = static_cast<int>(blockIdx.x) * 4 + warp;
  const int row0 = tr * 16;
  if (row0 >= M) return;

  const int lr = lane >> 1;    // 0..15 (row within 16x16 tile)
  const int half = lane & 1;   // 0..1 (cols 0..7 vs 8..15)
  const int row = row0 + lr;
  const int tc_n = K >> 4;
  constexpr float kCentre = static_cast<float>(T::c256) / 256.0f;
  const float sr_u = fitq1_f16(__ldg(s_row + row)) * unit;

  for (int r0 = 0; r0 < R; r0 += 4) {
    const int nr = min(4, R - r0);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int tc = 0; tc < tc_n; ++tc) {
      const uint32_t* tptr = streams + (static_cast<int64_t>(tr) * tc_n + tc) * T::W;
      load_tile_warp<T::W>(tptr, sm_tile[warp], lane);
      __syncwarp();
      const uint32_t q0 = decode_tile_step_smem<CODE>(sm_tile[warp], lr * 4 + half * 2 + 0);
      const uint32_t q1 = decode_tile_step_smem<CODE>(sm_tile[warp], lr * 4 + half * 2 + 1);
      const float w00 = static_cast<float>(q0 & 0xFFu) - kCentre;
      const float w01 = static_cast<float>((q0 >> 8) & 0xFFu) - kCentre;
      const float w02 = static_cast<float>((q0 >> 16) & 0xFFu) - kCentre;
      const float w03 = static_cast<float>((q0 >> 24) & 0xFFu) - kCentre;
      const float w10 = static_cast<float>(q1 & 0xFFu) - kCentre;
      const float w11 = static_cast<float>((q1 >> 8) & 0xFFu) - kCentre;
      const float w12 = static_cast<float>((q1 >> 16) & 0xFFu) - kCentre;
      const float w13 = static_cast<float>((q1 >> 24) & 0xFFu) - kCentre;
      const int col = tc * 16 + half * 8;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < nr) {
          const float* xp = x_rot + static_cast<int64_t>(r0 + i) * K + col;
          const float4 x0 = *reinterpret_cast<const float4*>(xp);
          const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
          acc[i] = fmaf(w00, x0.x, fmaf(w01, x0.y, fmaf(w02, x0.z, fmaf(w03, x0.w, acc[i]))));
          acc[i] = fmaf(w10, x1.x, fmaf(w11, x1.y, fmaf(w12, x1.z, fmaf(w13, x1.w, acc[i]))));
        }
      }
      __syncwarp();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (i < nr) {
        const float sum = acc[i] + __shfl_xor_sync(0xFFFFFFFFu, acc[i], 1);
        if (half == 0) {
          float* dst = (y_out2 != nullptr && row >= split_m)
                           ? (y_out2 + static_cast<int64_t>(r0 + i) * ld_y2 + (row - split_m))
                           : (y_out + static_cast<int64_t>(r0 + i) * ld_y + row);
          const float val = sum * sr_u;
          *dst = add_to_y ? (*dst + val) : val;
        }
      }
    }
  }
}

template <int CODE, int KS, int R_BLK>
__global__ void __launch_bounds__(256, 4) m5_fitq1_packed_dp4a_ks_kernel(
    const uint32_t* __restrict__ streams, const uint16_t* __restrict__ s_row,
    float unit, const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, int ld_y, bool add_to_y, float* __restrict__ y_out,
    float* __restrict__ y_out2 = nullptr, int ld_y2 = 0, int split_m = 0) {
  using T = CodeTraits<CODE>;
  constexpr int kTrPerCta = 8 / KS;
  constexpr int kStages = 3;
  __shared__ alignas(16) uint32_t sm_tile[kStages][8][T::W];
  __shared__ int32_t sm_red[kTrPerCta][KS][R_BLK][16];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int sub_tr = (KS == 8) ? 0 : (warp / KS);
  const int ks_id = (KS == 8) ? warp : (warp % KS);
  const int tr = static_cast<int>(blockIdx.x) * kTrPerCta + sub_tr;
  const int row0 = tr * 16;
  const bool active_tr = (row0 < M);

  const int lr = lane >> 1;   // 0..15
  const int half = lane & 1;  // 0..1
  const int row = row0 + lr;
  const int tc_n = K >> 4;
  const float sr_u = active_tr ? (fitq1_f16(__ldg(s_row + row)) * unit) : 0.0f;
  const uint32_t* row_tiles = active_tr ? (streams + static_cast<int64_t>(tr) * tc_n * T::W) : nullptr;

  for (int r0 = 0; r0 < R; r0 += R_BLK) {
    const int nr = (R_BLK == 1) ? 1 : min(R_BLK, R - r0);
    int32_t acc[R_BLK];
#pragma unroll
    for (int i = 0; i < R_BLK; ++i) acc[i] = 0;

    if (active_tr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      int tc_ld = ks_id;
      int st_ld = 0;
#pragma unroll
      for (int s = 0; s < kStages - 1; ++s) {
        if (tc_ld < tc_n) {
          load_tile_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(tc_ld) * T::W, sm_tile[st_ld][warp], lane);
        }
        asm volatile("cp.async.commit_group;\n");
        tc_ld += KS;
        st_ld = (st_ld + 1 == kStages) ? 0 : (st_ld + 1);
      }
      int st_cur = 0;
      for (int tc = ks_id; tc < tc_n; tc += KS) {
        asm volatile("cp.async.wait_group 1;\n");
        __syncwarp();
        if (tc_ld < tc_n) {
          load_tile_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(tc_ld) * T::W, sm_tile[st_ld][warp], lane);
        }
        asm volatile("cp.async.commit_group;\n");
        tc_ld += KS;
        st_ld = (st_ld + 1 == kStages) ? 0 : (st_ld + 1);
        const uint32_t q0 = decode_tile_step_smem<CODE>(sm_tile[st_cur][warp], lr * 4 + half * 2 + 0);
        const uint32_t q1 = decode_tile_step_smem<CODE>(sm_tile[st_cur][warp], lr * 4 + half * 2 + 1);
        const int col = tc * 16 + half * 8;
#pragma unroll
        for (int i = 0; i < R_BLK; ++i) {
          if (R_BLK == 1 || i < nr) {
            const int2 xv = *reinterpret_cast<const int2*>(x_i8 + static_cast<int64_t>(r0 + i) * K + col);
            acc[i] = dp4a_u8s8(q0, xv.x, acc[i]);
            acc[i] = dp4a_u8s8(q1, xv.y, acc[i]);
          }
        }
        __syncwarp();
        st_cur = (st_cur + 1 == kStages) ? 0 : (st_cur + 1);
      }
      asm volatile("cp.async.wait_group 0;\n");
      __syncwarp();
#else
      for (int tc = ks_id; tc < tc_n; tc += KS) {
        load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_tile[0][warp], lane);
        __syncwarp();
        const uint32_t q0 = decode_tile_step_smem<CODE>(sm_tile[0][warp], lr * 4 + half * 2 + 0);
        const uint32_t q1 = decode_tile_step_smem<CODE>(sm_tile[0][warp], lr * 4 + half * 2 + 1);
        const int col = tc * 16 + half * 8;
#pragma unroll
        for (int i = 0; i < R_BLK; ++i) {
          if (R_BLK == 1 || i < nr) {
            const int2 xv = *reinterpret_cast<const int2*>(x_i8 + static_cast<int64_t>(r0 + i) * K + col);
            acc[i] = dp4a_u8s8(q0, xv.x, acc[i]);
            acc[i] = dp4a_u8s8(q1, xv.y, acc[i]);
          }
        }
        __syncwarp();
      }
#endif
#pragma unroll
      for (int i = 0; i < R_BLK; ++i) {
        if (R_BLK == 1 || i < nr) {
          const int32_t sum = acc[i] + __shfl_xor_sync(0xFFFFFFFFu, acc[i], 1);
          if (half == 0) sm_red[sub_tr][ks_id][i][lr] = sum;
        }
      }
    }
    __syncthreads();

    if (active_tr && ks_id == 0 && half == 0) {
#pragma unroll
      for (int i = 0; i < R_BLK; ++i) {
        if (R_BLK == 1 || i < nr) {
          int32_t tot = 0;
#pragma unroll
          for (int k = 0; k < KS; ++k) tot += sm_red[sub_tr][k][i][lr];
          const float val = fitq1_epilogue_scale(tot, __ldg(x_sum + r0 + i), T::c256,
                                                 __ldg(x_scale + r0 + i), sr_u);
          float* dst = (y_out2 != nullptr && row >= split_m)
                           ? (y_out2 + static_cast<int64_t>(r0 + i) * ld_y2 + (row - split_m))
                           : (y_out + static_cast<int64_t>(r0 + i) * ld_y + row);
          *dst = add_to_y ? (*dst + val) : val;
        }
      }
    }
    if (r0 + R_BLK < R) __syncthreads();
  }
}

// Native Ampere sm_80/sm_86 INT8 Tensor Core Prefill GEMM for FITQ 1.0 packed 16x16 tiles!
// ZERO sm_q transpose: 2 adjacent 16x16 tiles map 1-to-1 to mma.m16n8k32.row.col.s32.u8.s8.s32 A-fragments!
template <int CODE>
__global__ void __launch_bounds__(128, 4) m5_fitq1_packed_imma_kernel(
    const uint32_t* __restrict__ streams, const uint16_t* __restrict__ s_row,
    float unit, const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, int ld_y, bool add_to_y, float* __restrict__ y_out,
    float* __restrict__ y_out2 = nullptr, int ld_y2 = 0, int split_m = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using T = CodeTraits<CODE>;
  __shared__ alignas(16) uint32_t sm_tile[2][4][2 * T::W];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;  // 0..7
  const int t_id = lane & 3;   // 0..3

  const int tr = static_cast<int>(blockIdx.x) * 4 + warp;
  const int row0 = tr * 16;
  const int r_base = static_cast<int>(blockIdx.y) * 32;
  if (row0 >= M || r_base >= R) return;

  const int nr = min(32, R - r_base);
  const bool has_t1 = (nr > 8);
  const bool has_t2 = (nr > 16);
  const bool has_t3 = (nr > 24);
  const int r_g0 = r_base + min(g_id, nr - 1);
  const int r_g1 = r_base + min(8 + g_id, nr - 1);
  const int r_g2 = r_base + min(16 + g_id, nr - 1);
  const int r_g3 = r_base + min(24 + g_id, nr - 1);

  int32_t id0[4] = {0, 0, 0, 0};
  int32_t id1[4] = {0, 0, 0, 0};
  int32_t id2[4] = {0, 0, 0, 0};
  int32_t id3[4] = {0, 0, 0, 0};

  const int tc_n = K >> 4;
  const uint32_t* row_tiles = streams + static_cast<int64_t>(tr) * tc_n * T::W;

  if (tc_n > 0) {
    load_tile_pair_warp_cpasync<T::W>(row_tiles, sm_tile[0][warp], lane);
    asm volatile("cp.async.commit_group;\n");
#pragma unroll 1
    for (int tc = 0; tc < tc_n; tc += 2) {
      const int st = (tc >> 1) & 1;
      const bool has_next = (tc + 2 < tc_n);
      if (has_next) {
        load_tile_pair_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(tc + 2) * T::W, sm_tile[st ^ 1][warp], lane);
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 1;\n");
      } else {
        asm volatile("cp.async.wait_group 0;\n");
      }
      __syncwarp();
      const uint32_t* sm_t0 = sm_tile[st][warp];
      const uint32_t* sm_t1 = sm_t0 + T::W;
      const uint32_t a0 = decode_tile_step_smem<CODE>(sm_t0, lane);
      const uint32_t a1 = decode_tile_step_smem<CODE>(sm_t0, lane + 32);
      const uint32_t a2 = decode_tile_step_smem<CODE>(sm_t1, lane);
      const uint32_t a3 = decode_tile_step_smem<CODE>(sm_t1, lane + 32);
      __syncwarp();

      const int k_off = tc * 16 + t_id * 4;
      {
        const int8_t* xp = x_i8 + static_cast<int64_t>(r_g0) * K + k_off;
        const int32_t b0 = *reinterpret_cast<const int32_t*>(xp);
        const int32_t b1 = *reinterpret_cast<const int32_t*>(xp + 16);
        vx::gpu::mma_m16n8k32_s32_u8_s8(id0[0], id0[1], id0[2], id0[3], a0, a1, a2, a3, b0, b1);
      }
      if (has_t1) {
        const int8_t* xp = x_i8 + static_cast<int64_t>(r_g1) * K + k_off;
        const int32_t b0 = *reinterpret_cast<const int32_t*>(xp);
        const int32_t b1 = *reinterpret_cast<const int32_t*>(xp + 16);
        vx::gpu::mma_m16n8k32_s32_u8_s8(id1[0], id1[1], id1[2], id1[3], a0, a1, a2, a3, b0, b1);
      }
      if (has_t2) {
        const int8_t* xp = x_i8 + static_cast<int64_t>(r_g2) * K + k_off;
        const int32_t b0 = *reinterpret_cast<const int32_t*>(xp);
        const int32_t b1 = *reinterpret_cast<const int32_t*>(xp + 16);
        vx::gpu::mma_m16n8k32_s32_u8_s8(id2[0], id2[1], id2[2], id2[3], a0, a1, a2, a3, b0, b1);
      }
      if (has_t3) {
        const int8_t* xp = x_i8 + static_cast<int64_t>(r_g3) * K + k_off;
        const int32_t b0 = *reinterpret_cast<const int32_t*>(xp);
        const int32_t b1 = *reinterpret_cast<const int32_t*>(xp + 16);
        vx::gpu::mma_m16n8k32_s32_u8_s8(id3[0], id3[1], id3[2], id3[3], a0, a1, a2, a3, b0, b1);
      }
    }
  }

  const int out_lo = row0 + g_id;
  const int out_hi = row0 + g_id + 8;
  const float sr_lo = fitq1_f16(__ldg(s_row + out_lo)) * unit;
  const float sr_hi = fitq1_f16(__ldg(s_row + out_hi)) * unit;

  auto dst_ptr = [&](int col_r, int out_r) -> float* {
    return (y_out2 != nullptr && out_r >= split_m)
               ? (y_out2 + static_cast<int64_t>(col_r) * ld_y2 + (out_r - split_m))
               : (y_out + static_cast<int64_t>(col_r) * ld_y + out_r);
  };
  auto store_ntile = [&](int n_off, const int32_t (&id)[4]) {
    const int c0 = r_base + n_off + 2 * t_id;
    const int c1 = c0 + 1;
    if (c0 < R) {
      const float xs = __ldg(x_scale + c0);
      const int32_t xa = __ldg(x_sum + c0);
      const float v0 = fitq1_epilogue_scale(id[0], xa, T::c256, xs, sr_lo);
      const float v2 = fitq1_epilogue_scale(id[2], xa, T::c256, xs, sr_hi);
      float* p0 = dst_ptr(c0, out_lo);
      float* p2 = dst_ptr(c0, out_hi);
      *p0 = add_to_y ? (*p0 + v0) : v0;
      *p2 = add_to_y ? (*p2 + v2) : v2;
    }
    if (c1 < R) {
      const float xs = __ldg(x_scale + c1);
      const int32_t xa = __ldg(x_sum + c1);
      const float v1 = fitq1_epilogue_scale(id[1], xa, T::c256, xs, sr_lo);
      const float v3 = fitq1_epilogue_scale(id[3], xa, T::c256, xs, sr_hi);
      float* p1 = dst_ptr(c1, out_lo);
      float* p3 = dst_ptr(c1, out_hi);
      *p1 = add_to_y ? (*p1 + v1) : v1;
      *p3 = add_to_y ? (*p3 + v3) : v3;
    }
  };
  store_ntile(0, id0);
  if (has_t1) store_ntile(8, id1);
  if (has_t2) store_ntile(16, id2);
  if (has_t3) store_ntile(24, id3);
#else
  (void)streams; (void)s_row; (void)unit; (void)x_i8; (void)x_scale; (void)x_sum;
  (void)R; (void)M; (void)K; (void)ld_y; (void)add_to_y; (void)y_out;
  (void)y_out2; (void)ld_y2; (void)split_m;
#endif
}

// ---- 4. Plain8 Linear Kernels (Exact FP32, Decode dp4a, Prefill mma.m16n8k32, Fused LM Argmax) ----

__global__ void __launch_bounds__(128) m5_fitq1_plain8_exact_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const float* __restrict__ x_rot, int R, int M, int K, int ld_y,
    bool add_to_y, float* __restrict__ y_out,
    float* __restrict__ y2 = nullptr, int ld_y2 = 0, int split_m = 0) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp;
  if (row >= M) return;
  const uint8_t* wrow = u8_w + static_cast<int64_t>(row) * K;
  const float sr = fitq1_f16(__ldg(s_row + row));

  for (int r0 = 0; r0 < R; r0 += 4) {
    const int nr = min(4, R - r0);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = lane * 4; k < K; k += 128) {
      const uint32_t uw = *reinterpret_cast<const uint32_t*>(wrow + k);
      const float w0 = static_cast<float>(uw & 0xFFu) - 128.0f;
      const float w1 = static_cast<float>((uw >> 8) & 0xFFu) - 128.0f;
      const float w2 = static_cast<float>((uw >> 16) & 0xFFu) - 128.0f;
      const float w3 = static_cast<float>((uw >> 24) & 0xFFu) - 128.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < nr) {
          const float4 xv = *reinterpret_cast<const float4*>(x_rot + static_cast<int64_t>(r0 + i) * K + k);
          acc[i] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[i]))));
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (i < nr) {
        float v = acc[i];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
        if (lane == 0) {
          float* dst = (y2 && row >= split_m)
                           ? (y2 + static_cast<int64_t>(r0 + i) * ld_y2 + (row - split_m))
                           : (y_out + static_cast<int64_t>(r0 + i) * ld_y + row);
          const float val = v * sr;
          *dst = add_to_y ? (*dst + val) : val;
        }
      }
    }
  }
}

template <int R_BLK>
__global__ void __launch_bounds__(256, 4) m5_fitq1_plain8_dp4a_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, int ld_y, bool add_to_y, float* __restrict__ y_out,
    float* __restrict__ y2 = nullptr, int ld_y2 = 0, int split_m = 0) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int stride_rows = static_cast<int>(gridDim.x) * 8;
  const bool k16 = ((K & 15) == 0) &&
                   (((reinterpret_cast<uintptr_t>(u8_w) | reinterpret_cast<uintptr_t>(x_i8)) & 15u) == 0u);
  const int64_t K64 = static_cast<int64_t>(K);

  for (int row = static_cast<int>(blockIdx.x) * 8 + warp; row < M; row += stride_rows) {
    const uint8_t* wrow = u8_w + static_cast<int64_t>(row) * K64;
    const float sr = fitq1_f16(__ldg(s_row + row));
    const bool to_y2 = (y2 != nullptr && row >= split_m);

    if constexpr (R_BLK == 1) {
      int32_t acc = 0;
      if (k16) {
        for (int k = lane * 16; k < K; k += 512) {
          const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wrow + k));
          const int4 xv = __ldg(reinterpret_cast<const int4*>(x_i8 + k));
          acc = dp4a_u8s8(wv.x, xv.x, acc);
          acc = dp4a_u8s8(wv.y, xv.y, acc);
          acc = dp4a_u8s8(wv.z, xv.z, acc);
          acc = dp4a_u8s8(wv.w, xv.w, acc);
        }
      } else {
        for (int k = lane * 4; k < K; k += 128) {
          const uint32_t wv = __ldg(reinterpret_cast<const uint32_t*>(wrow + k));
          const int32_t xv = __ldg(reinterpret_cast<const int32_t*>(x_i8 + k));
          acc = dp4a_u8s8(wv, xv, acc);
        }
      }
      for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
      if (lane == 0) {
        const int64_t diff = static_cast<int64_t>(acc) - 128LL * static_cast<int64_t>(__ldg(x_sum));
        const float val = static_cast<float>(diff) * __ldg(x_scale) * sr;
        float* dst = to_y2 ? (y2 + (row - split_m)) : (y_out + row);
        *dst = add_to_y ? (*dst + val) : val;
      }
    } else {
      for (int r0 = 0; r0 < R; r0 += R_BLK) {
        const int nr = min(R_BLK, R - r0);
        int32_t acc[R_BLK];
#pragma unroll
        for (int i = 0; i < R_BLK; ++i) acc[i] = 0;
        const int8_t* xbase = x_i8 + static_cast<int64_t>(r0) * K64;
        if (k16) {
          for (int k = lane * 16; k < K; k += 512) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wrow + k));
            const int8_t* xk = xbase + k;
#pragma unroll
            for (int i = 0; i < R_BLK; ++i) {
              if (i < nr) {
                const int4 xv = __ldg(reinterpret_cast<const int4*>(xk + static_cast<int64_t>(i) * K64));
                acc[i] = dp4a_u8s8(wv.x, xv.x, acc[i]);
                acc[i] = dp4a_u8s8(wv.y, xv.y, acc[i]);
                acc[i] = dp4a_u8s8(wv.z, xv.z, acc[i]);
                acc[i] = dp4a_u8s8(wv.w, xv.w, acc[i]);
              }
            }
          }
        } else {
          for (int k = lane * 4; k < K; k += 128) {
            const uint32_t wv = __ldg(reinterpret_cast<const uint32_t*>(wrow + k));
            const int8_t* xk = xbase + k;
#pragma unroll
            for (int i = 0; i < R_BLK; ++i) {
              if (i < nr) {
                const int32_t xv = __ldg(reinterpret_cast<const int32_t*>(xk + static_cast<int64_t>(i) * K64));
                acc[i] = dp4a_u8s8(wv, xv, acc[i]);
              }
            }
          }
        }
#pragma unroll
        for (int i = 0; i < R_BLK; ++i) {
          if (i < nr) {
            int32_t sum = acc[i];
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
            if (lane == 0) {
              const int64_t diff = static_cast<int64_t>(sum) - 128LL * static_cast<int64_t>(__ldg(x_sum + r0 + i));
              const float val = static_cast<float>(diff) * __ldg(x_scale + r0 + i) * sr;
              float* dst = to_y2 ? (y2 + static_cast<int64_t>(r0 + i) * ld_y2 + (row - split_m))
                                 : (y_out + static_cast<int64_t>(r0 + i) * ld_y + row);
              *dst = add_to_y ? (*dst + val) : val;
            }
          }
        }
      }
    }
  }
}

// 4-warp-per-row (128 threads/row, 2 rows/CTA) Split-K plain8 R=1 decode kernel for small-M matrices
// (e.g. Flash-422B gate_inp M=512 K=5632, routed_down M=1536 K=5632, k/v_proj M=256 K=5632):
// multiplies CTA occupancy by 4x to saturate all 82 SMs on RTX 3090 with 0 atomicAdd & bit-exact int32 sum!
__global__ void __launch_bounds__(256, 4) m5_fitq1_plain8_dp4a_r1_split4_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int M, int K, bool add_to_y, float* __restrict__ y_out,
    float* __restrict__ y2 = nullptr, int split_m = 0) {
  __shared__ int32_t sm_acc[2][4];
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int r_loc = warp >> 2;    // 0 or 1
  const int sub_w = warp & 3;     // 0..3
  const int row = static_cast<int>(blockIdx.x) * 2 + r_loc;
  if (row >= M) return;

  const uint8_t* wrow = u8_w + static_cast<int64_t>(row) * static_cast<int64_t>(K);
  int32_t acc = 0;
  for (int k = ((sub_w << 5) + lane) << 4; k < K; k += 2048) {
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wrow + k));
    const int4 xv = __ldg(reinterpret_cast<const int4*>(x_i8 + k));
    acc = dp4a_u8s8(wv.x, xv.x, acc);
    acc = dp4a_u8s8(wv.y, xv.y, acc);
    acc = dp4a_u8s8(wv.z, xv.z, acc);
    acc = dp4a_u8s8(wv.w, xv.w, acc);
  }
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
  if (lane == 0) sm_acc[r_loc][sub_w] = acc;
  __syncthreads();
  if (sub_w == 0 && lane == 0) {
    const int32_t tot = sm_acc[r_loc][0] + sm_acc[r_loc][1] + sm_acc[r_loc][2] + sm_acc[r_loc][3];
    const float sr = fitq1_f16(__ldg(s_row + row));
    const int64_t diff = static_cast<int64_t>(tot) - 128LL * static_cast<int64_t>(__ldg(x_sum));
    const float val = static_cast<float>(diff) * __ldg(x_scale) * sr;
    const bool to_y2 = (y2 != nullptr && row >= split_m);
    float* dst = to_y2 ? (y2 + (row - split_m)) : (y_out + row);
    *dst = add_to_y ? (*dst + val) : val;
  }
}

__global__ void __launch_bounds__(128, 4) m5_fitq1_plain8_imma_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, int ld_y, bool add_to_y, float* __restrict__ y_out,
    float* __restrict__ y2 = nullptr, int ld_y2 = 0, int split_m = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;  // 0..7
  const int t_id = lane & 3;   // 0..3

  const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * 16;
  const int r_base = static_cast<int>(blockIdx.y) * 32;
  if (row0 >= M || r_base >= R) return;

  const int nr = min(32, R - r_base);
  const bool has_t1 = (nr > 8);
  const bool has_t2 = (nr > 16);
  const bool has_t3 = (nr > 24);
  const int r_g0 = r_base + min(g_id, nr - 1);
  const int r_g1 = r_base + min(8 + g_id, nr - 1);
  const int r_g2 = r_base + min(16 + g_id, nr - 1);
  const int r_g3 = r_base + min(24 + g_id, nr - 1);

  int32_t id0[4] = {0, 0, 0, 0};
  int32_t id1[4] = {0, 0, 0, 0};
  int32_t id2[4] = {0, 0, 0, 0};
  int32_t id3[4] = {0, 0, 0, 0};

  const uint8_t* w_lo = u8_w + static_cast<int64_t>(row0 + g_id) * K;
  const uint8_t* w_hi = u8_w + static_cast<int64_t>(row0 + g_id + 8) * K;

#pragma unroll 1
  for (int k = 0; k < K; k += 32) {
    const int k_off = k + t_id * 4;
    const uint32_t a0 = __ldg(reinterpret_cast<const uint32_t*>(w_lo + k_off));
    const uint32_t a1 = __ldg(reinterpret_cast<const uint32_t*>(w_hi + k_off));
    const uint32_t a2 = __ldg(reinterpret_cast<const uint32_t*>(w_lo + k_off + 16));
    const uint32_t a3 = __ldg(reinterpret_cast<const uint32_t*>(w_hi + k_off + 16));
    {
      const int8_t* xp = x_i8 + static_cast<int64_t>(r_g0) * K + k_off;
      vx::gpu::mma_m16n8k32_s32_u8_s8(id0[0], id0[1], id0[2], id0[3], a0, a1, a2, a3,
                                      *reinterpret_cast<const int32_t*>(xp),
                                      *reinterpret_cast<const int32_t*>(xp + 16));
    }
    if (has_t1) {
      const int8_t* xp = x_i8 + static_cast<int64_t>(r_g1) * K + k_off;
      vx::gpu::mma_m16n8k32_s32_u8_s8(id1[0], id1[1], id1[2], id1[3], a0, a1, a2, a3,
                                      *reinterpret_cast<const int32_t*>(xp),
                                      *reinterpret_cast<const int32_t*>(xp + 16));
    }
    if (has_t2) {
      const int8_t* xp = x_i8 + static_cast<int64_t>(r_g2) * K + k_off;
      vx::gpu::mma_m16n8k32_s32_u8_s8(id2[0], id2[1], id2[2], id2[3], a0, a1, a2, a3,
                                      *reinterpret_cast<const int32_t*>(xp),
                                      *reinterpret_cast<const int32_t*>(xp + 16));
    }
    if (has_t3) {
      const int8_t* xp = x_i8 + static_cast<int64_t>(r_g3) * K + k_off;
      vx::gpu::mma_m16n8k32_s32_u8_s8(id3[0], id3[1], id3[2], id3[3], a0, a1, a2, a3,
                                      *reinterpret_cast<const int32_t*>(xp),
                                      *reinterpret_cast<const int32_t*>(xp + 16));
    }
  }

  const int out_lo = row0 + g_id;
  const int out_hi = row0 + g_id + 8;
  const float sr_lo = fitq1_f16(__ldg(s_row + out_lo));
  const float sr_hi = fitq1_f16(__ldg(s_row + out_hi));

  const bool lo_y2 = (y2 && out_lo >= split_m);
  const bool hi_y2 = (y2 && out_hi >= split_m);
  auto store_ntile = [&](int n_off, const int32_t (&id)[4]) {
    const int c0 = r_base + n_off + 2 * t_id;
    const int c1 = c0 + 1;
    if (c0 < R) {
      const float xs = __ldg(x_scale + c0);
      const int64_t bias = 128LL * static_cast<int64_t>(__ldg(x_sum + c0));
      const float v0 = static_cast<float>(static_cast<int64_t>(id[0]) - bias) * xs * sr_lo;
      const float v2 = static_cast<float>(static_cast<int64_t>(id[2]) - bias) * xs * sr_hi;
      float* p0 = lo_y2 ? (y2 + static_cast<int64_t>(c0) * ld_y2 + (out_lo - split_m))
                        : (y_out + static_cast<int64_t>(c0) * ld_y + out_lo);
      float* p2 = hi_y2 ? (y2 + static_cast<int64_t>(c0) * ld_y2 + (out_hi - split_m))
                        : (y_out + static_cast<int64_t>(c0) * ld_y + out_hi);
      *p0 = add_to_y ? (*p0 + v0) : v0;
      *p2 = add_to_y ? (*p2 + v2) : v2;
    }
    if (c1 < R) {
      const float xs = __ldg(x_scale + c1);
      const int64_t bias = 128LL * static_cast<int64_t>(__ldg(x_sum + c1));
      const float v1 = static_cast<float>(static_cast<int64_t>(id[1]) - bias) * xs * sr_lo;
      const float v3 = static_cast<float>(static_cast<int64_t>(id[3]) - bias) * xs * sr_hi;
      float* p1 = lo_y2 ? (y2 + static_cast<int64_t>(c1) * ld_y2 + (out_lo - split_m))
                        : (y_out + static_cast<int64_t>(c1) * ld_y + out_lo);
      float* p3 = hi_y2 ? (y2 + static_cast<int64_t>(c1) * ld_y2 + (out_hi - split_m))
                        : (y_out + static_cast<int64_t>(c1) * ld_y + out_hi);
      *p1 = add_to_y ? (*p1 + v1) : v1;
      *p3 = add_to_y ? (*p3 + v3) : v3;
    }
  };
  store_ntile(0, id0);
  if (has_t1) store_ntile(8, id1);
  if (has_t2) store_ntile(16, id2);
  if (has_t3) store_ntile(24, id3);
#else
  (void)u8_w; (void)s_row; (void)x_i8; (void)x_scale; (void)x_sum;
  (void)R; (void)M; (void)K; (void)ld_y; (void)add_to_y; (void)y_out;
  (void)y2; (void)ld_y2; (void)split_m;
#endif
}

// High-throughput shared-memory tiled 64x128x32 Ampere INT8 Tensor Core GEMM for Plain8 prefill (R >= 32).
// Cuts global u8_w VRAM traffic 4x vs non-tiled 16x32 IMMA and uses coalesced uint2/uint4 smem staging (0 spill!).
__global__ void __launch_bounds__(256, 4) m5_fitq1_plain8_imma_tiled_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, int ld_y, bool add_to_y, float* __restrict__ y_out,
    float* __restrict__ y2 = nullptr, int ld_y2 = 0, int split_m = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  alignas(16) __shared__ uint8_t sm_a[64][32];
  alignas(16) __shared__ int8_t sm_b[128][32];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;  // 0..7
  const int t_id = lane & 3;   // 0..3
  const int wm = warp >> 2;    // 0..1 (32 M-rows per warp)
  const int wn = warp & 3;     // 0..3 (32 N-rows per warp)

  const int bm0 = static_cast<int>(blockIdx.x) * 64;
  const int bn0 = static_cast<int>(blockIdx.y) * 128;
  if (bm0 >= M || bn0 >= R) return;

  const int am = tid >> 2;          // 0..63
  const int ak = (tid & 3) << 3;    // 0, 8, 16, 24
  const int ak_swz = ak ^ ((am & 4) << 2);
  const int bn = tid >> 1;          // 0..127
  const int bk = (tid & 1) << 4;    // 0, 16
  const int bk_swz = bk ^ ((bn & 4) << 2);
  const bool a_valid = (bm0 + am < M);
  const bool b_valid = (bn0 + bn < R);
  const uint8_t* a_gptr = a_valid ? (u8_w + static_cast<int64_t>(bm0 + am) * K + ak) : nullptr;
  const int8_t* b_gptr = b_valid ? (x_i8 + static_cast<int64_t>(bn0 + bn) * K + bk) : nullptr;

  int32_t acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0;
      acc[mi][ni][1] = 0;
      acc[mi][ni][2] = 0;
      acc[mi][ni][3] = 0;
    }
  }

  const int k_off = t_id << 2;
  const int swz_g = (g_id & 4) << 2;  // 0 for g_id 0..3, 16 for g_id 4..7 -> 32/32 bank-conflict-free!
  const int k_sw0 = k_off ^ swz_g;
  const int k_sw1 = (k_off + 16) ^ swz_g;
  const int mr_base = wm * 32 + g_id;
  const int nr_base = wn * 32 + g_id;

#pragma unroll 1
  for (int k = 0; k < K; k += 32) {
    *reinterpret_cast<uint2*>(&sm_a[am][ak_swz]) =
        a_valid ? __ldg(reinterpret_cast<const uint2*>(a_gptr + k)) : make_uint2(0u, 0u);
    *reinterpret_cast<uint4*>(&sm_b[bn][bk_swz]) =
        b_valid ? __ldg(reinterpret_cast<const uint4*>(b_gptr + k)) : make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    uint32_t af[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = mr_base + mi * 16;
      const int r1 = r0 + 8;
      af[mi][0] = *reinterpret_cast<const uint32_t*>(&sm_a[r0][k_sw0]);
      af[mi][1] = *reinterpret_cast<const uint32_t*>(&sm_a[r1][k_sw0]);
      af[mi][2] = *reinterpret_cast<const uint32_t*>(&sm_a[r0][k_sw1]);
      af[mi][3] = *reinterpret_cast<const uint32_t*>(&sm_a[r1][k_sw1]);
    }
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int nr_i = nr_base + ni * 8;
      const int32_t b0 = *reinterpret_cast<const int32_t*>(&sm_b[nr_i][k_sw0]);
      const int32_t b1 = *reinterpret_cast<const int32_t*>(&sm_b[nr_i][k_sw1]);
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        vx::gpu::mma_m16n8k32_s32_u8_s8(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                        af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int out_lo = bm0 + mr_base + mi * 16;
    const int out_hi = out_lo + 8;
    const bool valid_lo = (out_lo < M);
    const bool valid_hi = (out_hi < M);
    if (!valid_lo && !valid_hi) continue;
    const float sr_lo = valid_lo ? fitq1_f16(__ldg(s_row + out_lo)) : 0.0f;
    const float sr_hi = valid_hi ? fitq1_f16(__ldg(s_row + out_hi)) : 0.0f;
    const bool lo_y2 = (y2 && out_lo >= split_m);
    const bool hi_y2 = (y2 && out_hi >= split_m);

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int c0 = bn0 + wn * 32 + ni * 8 + 2 * t_id;
      const int c1 = c0 + 1;
      if (c0 < R) {
        const float xs = __ldg(x_scale + c0);
        const int64_t bias = 128LL * static_cast<int64_t>(__ldg(x_sum + c0));
        if (valid_lo) {
          const float v0 = static_cast<float>(static_cast<int64_t>(acc[mi][ni][0]) - bias) * xs * sr_lo;
          float* p0 = lo_y2 ? (y2 + static_cast<int64_t>(c0) * ld_y2 + (out_lo - split_m))
                            : (y_out + static_cast<int64_t>(c0) * ld_y + out_lo);
          *p0 = add_to_y ? (*p0 + v0) : v0;
        }
        if (valid_hi) {
          const float v2 = static_cast<float>(static_cast<int64_t>(acc[mi][ni][2]) - bias) * xs * sr_hi;
          float* p2 = hi_y2 ? (y2 + static_cast<int64_t>(c0) * ld_y2 + (out_hi - split_m))
                            : (y_out + static_cast<int64_t>(c0) * ld_y + out_hi);
          *p2 = add_to_y ? (*p2 + v2) : v2;
        }
      }
      if (c1 < R) {
        const float xs = __ldg(x_scale + c1);
        const int64_t bias = 128LL * static_cast<int64_t>(__ldg(x_sum + c1));
        if (valid_lo) {
          const float v1 = static_cast<float>(static_cast<int64_t>(acc[mi][ni][1]) - bias) * xs * sr_lo;
          float* p1 = lo_y2 ? (y2 + static_cast<int64_t>(c1) * ld_y2 + (out_lo - split_m))
                            : (y_out + static_cast<int64_t>(c1) * ld_y + out_lo);
          *p1 = add_to_y ? (*p1 + v1) : v1;
        }
        if (valid_hi) {
          const float v3 = static_cast<float>(static_cast<int64_t>(acc[mi][ni][3]) - bias) * xs * sr_hi;
          float* p3 = hi_y2 ? (y2 + static_cast<int64_t>(c1) * ld_y2 + (out_hi - split_m))
                            : (y_out + static_cast<int64_t>(c1) * ld_y + out_hi);
          *p3 = add_to_y ? (*p3 + v3) : v3;
        }
      }
    }
  }
#else
  (void)u8_w; (void)s_row; (void)x_i8; (void)x_scale; (void)x_sum;
  (void)R; (void)M; (void)K; (void)ld_y; (void)add_to_y; (void)y_out;
  (void)y2; (void)ld_y2; (void)split_m;
#endif
}

// 2-stage cp.async.cg.16B + ldmatrix + L2-swizzled 128x128x64 Ampere INT8 Tensor Core GEMM for Plain8 prefill.
// 32/32 bank-conflict-free swizzle (k16 ^ ((row >> 1) & 3)), 32 MMAs per K=64 stage, 100% DMA-compute overlap!
__device__ __forceinline__ void fitq1_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(saddr), "l"(gmem_ptr), "r"(src_bytes));
#else
  if (src_bytes == 16) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
  else *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void fitq1_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                  const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
#else
  (void)smem_ptr; r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void fitq1_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(saddr));
#else
  (void)smem_ptr; r0 = r1 = 0u;
#endif
}

__global__ void __launch_bounds__(256, 2) m5_fitq1_plain8_imma_cpasync_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, int ld_y, bool add_to_y, float* __restrict__ y_out,
    float* __restrict__ y2 = nullptr, int ld_y2 = 0, int split_m = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  union SmemBuf {
    struct {
      alignas(16) uint8_t a[2][128][64];  // 16 KB
      alignas(16) int8_t b[2][128][64];   // 16 KB (Total 32 KB -> 2 CTAs/SM sm_86, 3 sm_80!)
    } ab;
    alignas(16) float c[32][132];         // 16.5 KB <= 32 KB: bank-conflict-free coalesced epilogue staging!
  };
  __shared__ SmemBuf sm;

  const int grid_m = (M + 127) >> 7;
  const int grid_n = (R + 127) >> 7;
  const int bid = static_cast<int>(blockIdx.x);
  if (bid >= grid_m * grid_n) return;

  // L2 tile swizzle: hold kGrpN=4 N-tiles (512 rows of x_i8 = 1.5 MB) resident in L2 while sweeping M!
  constexpr int kGrpN = 4;
  const int blk_per_grp = grid_m * kGrpN;
  const int grp_id = bid / blk_per_grp;
  const int first_n = grp_id * kGrpN;
  const int grp_n = min(kGrpN, grid_n - first_n);
  const int in_grp = bid - grp_id * blk_per_grp;
  const int bm0 = (in_grp / grp_n) * 128;
  const int bn0 = (first_n + (in_grp % grp_n)) * 128;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int wm = warp >> 2;  // 0..1 (64 M-rows/warp -> 4 m16 tiles)
  const int wn = warp & 3;   // 0..3 (32 N-rows/warp -> 4 n8 tiles)

  int32_t acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0; acc[mi][ni][1] = 0; acc[mi][ni][2] = 0; acc[mi][ni][3] = 0;
    }
  }

  auto load_stage = [&](int st, int k_base) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = p * 256 + tid;
      const int r = idx >> 2;
      const int k16 = idx & 3;
      const int k16_swz = k16 ^ ((r >> 1) & 3);
      const bool av = (bm0 + r < M);
      const bool bv = (bn0 + r < R);
      const uint8_t* ap = av ? (u8_w + static_cast<int64_t>(bm0 + r) * K + k_base + (k16 << 4)) : u8_w;
      const int8_t* bp = bv ? (x_i8 + static_cast<int64_t>(bn0 + r) * K + k_base + (k16 << 4)) : x_i8;
      fitq1_cp_async_cg_16(&sm.ab.a[st][r][k16_swz << 4], ap, av ? 16 : 0);
      fitq1_cp_async_cg_16(&sm.ab.b[st][r][k16_swz << 4], bp, bv ? 16 : 0);
    }
    asm volatile("cp.async.commit_group;\n");
  };

  const int a_ld_r = wm * 64 + (lane & 15);
  const int a_ld_k16 = lane >> 4;
  const int b_ld_r = wn * 32 + (lane & 7);
  const int b_ld_k16 = (lane >> 3) & 1;

  load_stage(0, 0);
  int st = 0;
#pragma unroll 1
  for (int k = 0; k < K; k += 64) {
    const bool has_next = (k + 64 < K);
    if (has_next) {
      load_stage(st ^ 1, k + 64);
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int k16_off = ks * 2;
      uint32_t af[4][4];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int r = a_ld_r + mi * 16;
        const int k16_swz = (k16_off + a_ld_k16) ^ ((r >> 1) & 3);
        fitq1_ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], &sm.ab.a[st][r][k16_swz << 4]);
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int r = b_ld_r + ni * 8;
        const int k16_swz = (k16_off + b_ld_k16) ^ ((r >> 1) & 3);
        uint32_t b0, b1;
        fitq1_ldmatrix_x2(b0, b1, &sm.ab.b[st][r][k16_swz << 4]);
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          vx::gpu::mma_m16n8k32_s32_u8_s8(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                          af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                          static_cast<int32_t>(b0), static_cast<int32_t>(b1));
        }
      }
    }
    __syncthreads();
    st ^= 1;
  }

  // Coalesced SMEM-staged epilogue (reuses dead sm.ab -> 0 extra SMEM, 0 bank conflicts, 32x fewer global write txns!).
  const int mr_base = wm * 64 + g_id;
  float sr_lo_arr[4], sr_hi_arr[4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int out_lo = bm0 + mr_base + mi * 16;
    const int out_hi = out_lo + 8;
    sr_lo_arr[mi] = (out_lo < M) ? fitq1_f16(__ldg(s_row + out_lo)) : 0.0f;
    sr_hi_arr[mi] = (out_hi < M) ? fitq1_f16(__ldg(s_row + out_hi)) : 0.0f;
  }

#pragma unroll
  for (int p = 0; p < 4; ++p) {
    if (p > 0) __syncthreads();
    if (wn == p) {
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int rn0 = ni * 8 + 2 * t_id;
        const int rn1 = rn0 + 1;
        const int c0 = bn0 + p * 32 + rn0;
        const int c1 = c0 + 1;
        if (c0 < R) {
          const float xs = __ldg(x_scale + c0);
          const int64_t bias = 128LL * static_cast<int64_t>(__ldg(x_sum + c0));
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            const int col_lo = mr_base + mi * 16;
            sm.c[rn0][col_lo] = static_cast<float>(static_cast<int64_t>(acc[mi][ni][0]) - bias) * xs * sr_lo_arr[mi];
            sm.c[rn0][col_lo + 8] = static_cast<float>(static_cast<int64_t>(acc[mi][ni][2]) - bias) * xs * sr_hi_arr[mi];
          }
        }
        if (c1 < R) {
          const float xs = __ldg(x_scale + c1);
          const int64_t bias = 128LL * static_cast<int64_t>(__ldg(x_sum + c1));
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            const int col_lo = mr_base + mi * 16;
            sm.c[rn1][col_lo] = static_cast<float>(static_cast<int64_t>(acc[mi][ni][1]) - bias) * xs * sr_lo_arr[mi];
            sm.c[rn1][col_lo + 8] = static_cast<float>(static_cast<int64_t>(acc[mi][ni][3]) - bias) * xs * sr_hi_arr[mi];
          }
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const int r_loc = warp + rr * 8;
      const int gn = bn0 + p * 32 + r_loc;
      if (gn < R) {
#pragma unroll
        for (int seg = 0; seg < 4; ++seg) {
          const int col = seg * 32 + lane;
          const int gm = bm0 + col;
          if (gm < M) {
            const float val = sm.c[r_loc][col];
            float* dst = (y2 && gm >= split_m)
                             ? (y2 + static_cast<int64_t>(gn) * ld_y2 + (gm - split_m))
                             : (y_out + static_cast<int64_t>(gn) * ld_y + gm);
            *dst = add_to_y ? (*dst + val) : val;
          }
        }
      }
    }
  }
#else
  (void)u8_w; (void)s_row; (void)x_i8; (void)x_scale; (void)x_sum;
  (void)R; (void)M; (void)K; (void)ld_y; (void)add_to_y; (void)y_out;
  (void)y2; (void)ld_y2; (void)split_m;
#endif
}

// Fused Plain8 LM Head + 2-Stage Masked Argmax (ZERO global d_logits write/read, ZERO local-memory spill!).
template <bool ExactMode, int MAX_R>
__global__ void __launch_bounds__(256) m5_fitq1_plain8_lm_argmax_stage1_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum, const float* __restrict__ x_rot,
    int R, int V_local, int v0, int K,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
  __shared__ float sm_v[MAX_R][8];
  __shared__ int32_t sm_i[MAX_R][8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;  // 0..7
  const int lane = tid & 31;
  const int bid = static_cast<int>(blockIdx.x);
  const int n_blks = static_cast<int>(gridDim.x);

  float best_v[MAX_R];
  int32_t best_i[MAX_R];
  float xs_reg[MAX_R];
  int64_t bias_reg[MAX_R];
#pragma unroll
  for (int r = 0; r < MAX_R; ++r) {
    best_v[r] = -3.402823466e+38f;
    best_i[r] = -1;
    if constexpr (!ExactMode) {
      xs_reg[r] = (r < R) ? __ldg(x_scale + r) : 0.0f;
      bias_reg[r] = (r < R) ? (128LL * static_cast<int64_t>(__ldg(x_sum + r))) : 0LL;
    } else {
      xs_reg[r] = 0.0f;
      bias_reg[r] = 0LL;
    }
  }

  for (int row = bid * 8 + warp; row < V_local; row += n_blks * 8) {
    const int gid = v0 + row;
    uint32_t allow_mask = (1u << R) - 1u;
    if (mask_words) {
      allow_mask = 0u;
      const int wi = gid >> 5;
      const int bi = gid & 31;
#pragma unroll
      for (int r = 0; r < MAX_R; ++r) {
        if (r < R && ((__ldg(mask_words + static_cast<int64_t>(r) * mask_stride_words + wi) >> bi) & 1u)) {
          allow_mask |= (1u << r);
        }
      }
      if (allow_mask == 0u) continue;
    }

    const uint8_t* wrow = u8_w + static_cast<int64_t>(row) * K;
    const float sr = fitq1_f16(__ldg(s_row + row));

    if constexpr (ExactMode) {
      float acc[MAX_R];
#pragma unroll
      for (int r = 0; r < MAX_R; ++r) acc[r] = 0.0f;
      for (int k = lane * 4; k < K; k += 128) {
        const uint32_t uw = *reinterpret_cast<const uint32_t*>(wrow + k);
        const float w0 = static_cast<float>(uw & 0xFFu) - 128.0f;
        const float w1 = static_cast<float>((uw >> 8) & 0xFFu) - 128.0f;
        const float w2 = static_cast<float>((uw >> 16) & 0xFFu) - 128.0f;
        const float w3 = static_cast<float>((uw >> 24) & 0xFFu) - 128.0f;
#pragma unroll
        for (int r = 0; r < MAX_R; ++r) {
          if (r < R && (allow_mask & (1u << r))) {
            const float4 xv = *reinterpret_cast<const float4*>(x_rot + static_cast<int64_t>(r) * K + k);
            acc[r] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[r]))));
          }
        }
      }
#pragma unroll
      for (int r = 0; r < MAX_R; ++r) {
        if (r < R && (allow_mask & (1u << r))) {
          float v = acc[r];
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
          if (lane == 0) {
            const float lv = v * sr;
            if (isfinite(lv) && (best_i[r] < 0 || lv > best_v[r] || (lv == best_v[r] && gid < best_i[r]))) {
              best_v[r] = lv;
              best_i[r] = gid;
            }
          }
        }
      }
    } else {
      int32_t acc[MAX_R];
#pragma unroll
      for (int r = 0; r < MAX_R; ++r) acc[r] = 0;
      for (int k = lane * 16; k < K; k += 512) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wrow + k));
#pragma unroll
        for (int r = 0; r < MAX_R; ++r) {
          if (r < R && (allow_mask & (1u << r))) {
            const int4 xv = *reinterpret_cast<const int4*>(x_i8 + static_cast<int64_t>(r) * K + k);
            acc[r] = dp4a_u8s8(wv.x, xv.x, acc[r]);
            acc[r] = dp4a_u8s8(wv.y, xv.y, acc[r]);
            acc[r] = dp4a_u8s8(wv.z, xv.z, acc[r]);
            acc[r] = dp4a_u8s8(wv.w, xv.w, acc[r]);
          }
        }
      }
#pragma unroll
      for (int r = 0; r < MAX_R; ++r) {
        if (r < R && (allow_mask & (1u << r))) {
          int32_t sum = acc[r];
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
          if (lane == 0) {
            const int64_t diff = static_cast<int64_t>(sum) - bias_reg[r];
            const float lv = static_cast<float>(diff) * xs_reg[r] * sr;
            if (isfinite(lv) && (best_i[r] < 0 || lv > best_v[r] || (lv == best_v[r] && gid < best_i[r]))) {
              best_v[r] = lv;
              best_i[r] = gid;
            }
          }
        }
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
      if (r < R) {
        sm_v[r][warp] = best_v[r];
        sm_i[r][warp] = best_i[r];
      }
    }
  }
  __syncthreads();
  if (tid < R) {
    float bv = -3.402823466e+38f;
    int32_t bi = -1;
    for (int w = 0; w < 8; ++w) {
      const float v = sm_v[tid][w];
      const int32_t id = sm_i[tid][w];
      if (id >= 0 && (bi < 0 || v > bv || (v == bv && id < bi))) {
        bv = v;
        bi = id;
      }
    }
    blk_val[static_cast<int64_t>(tid) * n_blks + bid] = bv;
    blk_idx[static_cast<int64_t>(tid) * n_blks + bid] = bi;
  }
}

__global__ void __launch_bounds__(256) m5_fitq1_lm_argmax_stage2_kernel(
    const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
    int R, int n_blks, float* __restrict__ max_val_out, int32_t* __restrict__ argmax_out) {
  __shared__ float sm_v[8];
  __shared__ int32_t sm_i[8];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float bv = -3.402823466e+38f;
  int32_t bi = -1;
  const float* rv = blk_val + static_cast<int64_t>(r) * n_blks;
  const int32_t* ri = blk_idx + static_cast<int64_t>(r) * n_blks;
  for (int i = tid; i < n_blks; i += 256) {
    const float v = rv[i];
    const int32_t id = ri[i];
    if (id >= 0 && (bi < 0 || v > bv || (v == bv && id < bi))) {
      bv = v;
      bi = id;
    }
  }
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
    if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0) {
    sm_v[warp] = bv;
    sm_i[warp] = bi;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = -3.402823466e+38f;
    int32_t fi = -1;
    for (int w = 0; w < 8; ++w) {
      const float v = sm_v[w];
      const int32_t id = sm_i[w];
      if (id >= 0 && (fi < 0 || v > fv || (v == fv && id < fi))) {
        fv = v;
        fi = id;
      }
    }
    max_val_out[r] = fv;
    argmax_out[r] = fi;
  }
}

// ---- 4b. Draft-Only Compact Group-32 Q4 Shortlist LM Head Kernels ----

__global__ void __launch_bounds__(256) m5_fitq1_build_q4_draft_lm_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const int32_t* __restrict__ d_ids, int V_draft, int v0, int K,
    uint8_t* __restrict__ q4_out, uint16_t* __restrict__ sblk_out) {
  const int n_blks_k = K >> 5;
  const int64_t total = static_cast<int64_t>(V_draft) * n_blks_k;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
  if (idx >= total) return;

  const int row = static_cast<int>(idx / n_blks_k);
  const int b = static_cast<int>(idx - static_cast<int64_t>(row) * n_blks_k);
  const int32_t gid = d_ids[row];
  if (gid < 0) return;
  const int local_row = gid - v0;
  const float sr = fitq1_f16(__ldg(s_row + local_row));
  const uint8_t* src = u8_w + static_cast<int64_t>(local_row) * K + (b << 5);

  float vals[32];
  float m_abs = 0.0f;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const float v = static_cast<float>(src[j]) - 128.0f;
    vals[j] = v;
    m_abs = fmaxf(m_abs, fabsf(v));
  }
  const float inv = (m_abs > 0.0f) ? (7.0f / m_abs) : 0.0f;
  const float sb = (m_abs > 0.0f) ? ((m_abs * (1.0f / 7.0f)) * sr) : 0.0f;
  sblk_out[idx] = __half_as_ushort(__float2half(sb));

  uint8_t packed[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int qlo = min(15, max(1, __float2int_rn(vals[j] * inv) + 8));
    const int qhi = min(15, max(1, __float2int_rn(vals[j + 16] * inv) + 8));
    packed[j] = static_cast<uint8_t>((qlo & 0x0F) | ((qhi & 0x0F) << 4));
  }
  *reinterpret_cast<uint4*>(q4_out + (idx << 4)) = *reinterpret_cast<const uint4*>(packed);
}

__global__ void __launch_bounds__(32) m5_fitq1_fill_empty_argmax_kernel(
    int R, float* __restrict__ max_val_out, int32_t* __restrict__ argmax_out) {
  const int r = static_cast<int>(threadIdx.x);
  if (r < R) {
    max_val_out[r] = -3.402823466e+38f;
    argmax_out[r] = -1;
  }
}

template <int MAX_R>
__global__ void __launch_bounds__(256) m5_fitq1_q4_draft_lm_argmax_stage1_kernel(
    const uint8_t* __restrict__ q4_w, const uint16_t* __restrict__ s_blk,
    const int32_t* __restrict__ d_ids,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    int R, int V_draft, int K,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
  __shared__ int32_t sm_xsum8[MAX_R][256];
  __shared__ float sm_v[MAX_R][8];
  __shared__ int32_t sm_i[MAX_R][8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bid = static_cast<int>(blockIdx.x);
  const int n_blks = static_cast<int>(gridDim.x);
  const int n_blks_k = K >> 5;

  for (int idx = tid; idx < R * n_blks_k; idx += 256) {
    const int r = idx / n_blks_k;
    const int b = idx - r * n_blks_k;
    const int4 x0 = *reinterpret_cast<const int4*>(x_i8 + static_cast<int64_t>(r) * K + (b << 5));
    const int4 x1 = *reinterpret_cast<const int4*>(x_i8 + static_cast<int64_t>(r) * K + (b << 5) + 16);
    int32_t s = dp4a_u8s8(0x01010101u, x0.x, 0);
    s = dp4a_u8s8(0x01010101u, x0.y, s);
    s = dp4a_u8s8(0x01010101u, x0.z, s);
    s = dp4a_u8s8(0x01010101u, x0.w, s);
    s = dp4a_u8s8(0x01010101u, x1.x, s);
    s = dp4a_u8s8(0x01010101u, x1.y, s);
    s = dp4a_u8s8(0x01010101u, x1.z, s);
    s = dp4a_u8s8(0x01010101u, x1.w, s);
    sm_xsum8[r][b] = s << 3;
  }
  __syncthreads();

  float best_v[MAX_R];
  int32_t best_i[MAX_R];
  float xs_reg[MAX_R];
#pragma unroll
  for (int r = 0; r < MAX_R; ++r) {
    best_v[r] = -3.402823466e+38f;
    best_i[r] = -1;
    xs_reg[r] = (r < R) ? __ldg(x_scale + r) : 0.0f;
  }

  for (int row = bid * 8 + warp; row < V_draft; row += n_blks * 8) {
    const int32_t gid = __ldg(d_ids + row);
    if (gid < 0) continue;
    uint32_t allow_mask = (1u << R) - 1u;
    if (mask_words) {
      allow_mask = 0u;
      const int wi = gid >> 5;
      const int bi = gid & 31;
#pragma unroll
      for (int r = 0; r < MAX_R; ++r) {
        if (r < R && ((__ldg(mask_words + static_cast<int64_t>(r) * mask_stride_words + wi) >> bi) & 1u)) {
          allow_mask |= (1u << r);
        }
      }
      if (allow_mask == 0u) continue;
    }

    const uint8_t* qrow = q4_w + static_cast<int64_t>(row) * (K >> 1);
    const uint16_t* srow = s_blk + static_cast<int64_t>(row) * n_blks_k;
    float acc[MAX_R];
#pragma unroll
    for (int r = 0; r < MAX_R; ++r) acc[r] = 0.0f;

    for (int b = lane; b < n_blks_k; b += 32) {
      const uint4 qv = __ldg(reinterpret_cast<const uint4*>(qrow + (b << 4)));
      const float sb = fitq1_f16(__ldg(srow + b));
      const uint32_t lo0 = qv.x & 0x0F0F0F0Fu;
      const uint32_t lo1 = qv.y & 0x0F0F0F0Fu;
      const uint32_t lo2 = qv.z & 0x0F0F0F0Fu;
      const uint32_t lo3 = qv.w & 0x0F0F0F0Fu;
      const uint32_t hi0 = (qv.x >> 4) & 0x0F0F0F0Fu;
      const uint32_t hi1 = (qv.y >> 4) & 0x0F0F0F0Fu;
      const uint32_t hi2 = (qv.z >> 4) & 0x0F0F0F0Fu;
      const uint32_t hi3 = (qv.w >> 4) & 0x0F0F0F0Fu;
#pragma unroll
      for (int r = 0; r < MAX_R; ++r) {
        if (r < R && (allow_mask & (1u << r))) {
          const int4 x0 = *reinterpret_cast<const int4*>(x_i8 + static_cast<int64_t>(r) * K + (b << 5));
          const int4 x1 = *reinterpret_cast<const int4*>(x_i8 + static_cast<int64_t>(r) * K + (b << 5) + 16);
          int32_t dot = dp4a_u8s8(lo0, x0.x, 0);
          dot = dp4a_u8s8(lo1, x0.y, dot);
          dot = dp4a_u8s8(lo2, x0.z, dot);
          dot = dp4a_u8s8(lo3, x0.w, dot);
          dot = dp4a_u8s8(hi0, x1.x, dot);
          dot = dp4a_u8s8(hi1, x1.y, dot);
          dot = dp4a_u8s8(hi2, x1.z, dot);
          dot = dp4a_u8s8(hi3, x1.w, dot);
          acc[r] = fmaf(sb, static_cast<float>(dot - sm_xsum8[r][b]), acc[r]);
        }
      }
    }

#pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
      if (r < R && (allow_mask & (1u << r))) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
        if (lane == 0) {
          const float lv = v * xs_reg[r];
          if (isfinite(lv) && (best_i[r] < 0 || lv > best_v[r] || (lv == best_v[r] && gid < best_i[r]))) {
            best_v[r] = lv;
            best_i[r] = gid;
          }
        }
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
      if (r < R) {
        sm_v[r][warp] = best_v[r];
        sm_i[r][warp] = best_i[r];
      }
    }
  }
  __syncthreads();
  if (tid < R) {
    float bv = -3.402823466e+38f;
    int32_t bi = -1;
    for (int w = 0; w < 8; ++w) {
      const float v = sm_v[tid][w];
      const int32_t id = sm_i[tid][w];
      if (id >= 0 && (bi < 0 || v > bv || (v == bv && id < bi))) {
        bv = v;
        bi = id;
      }
    }
    blk_val[static_cast<int64_t>(tid) * n_blks + bid] = bv;
    blk_idx[static_cast<int64_t>(tid) * n_blks + bid] = bi;
  }
}

template <int MAX_R>
__global__ void __launch_bounds__(256) m5_fitq1_q4_draft_lm_logits_kernel(
    const uint8_t* __restrict__ q4_w, const uint16_t* __restrict__ s_blk,
    const int32_t* __restrict__ d_ids,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    int R, int V_draft, int K, float* __restrict__ logits_out) {
  __shared__ int32_t sm_xsum8[MAX_R][256];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bid = static_cast<int>(blockIdx.x);
  const int n_blks = static_cast<int>(gridDim.x);
  const int n_blks_k = K >> 5;

  for (int idx = tid; idx < R * n_blks_k; idx += 256) {
    const int r = idx / n_blks_k;
    const int b = idx - r * n_blks_k;
    const int4 x0 = *reinterpret_cast<const int4*>(x_i8 + static_cast<int64_t>(r) * K + (b << 5));
    const int4 x1 = *reinterpret_cast<const int4*>(x_i8 + static_cast<int64_t>(r) * K + (b << 5) + 16);
    int32_t s = dp4a_u8s8(0x01010101u, x0.x, 0);
    s = dp4a_u8s8(0x01010101u, x0.y, s);
    s = dp4a_u8s8(0x01010101u, x0.z, s);
    s = dp4a_u8s8(0x01010101u, x0.w, s);
    s = dp4a_u8s8(0x01010101u, x1.x, s);
    s = dp4a_u8s8(0x01010101u, x1.y, s);
    s = dp4a_u8s8(0x01010101u, x1.z, s);
    s = dp4a_u8s8(0x01010101u, x1.w, s);
    sm_xsum8[r][b] = s << 3;
  }
  __syncthreads();

  float xs_reg[MAX_R];
#pragma unroll
  for (int r = 0; r < MAX_R; ++r) xs_reg[r] = (r < R) ? __ldg(x_scale + r) : 0.0f;

  for (int row = bid * 8 + warp; row < V_draft; row += n_blks * 8) {
    if (d_ids && __ldg(d_ids + row) < 0) {
      if (lane == 0) {
#pragma unroll
        for (int r = 0; r < MAX_R; ++r) {
          if (r < R) logits_out[static_cast<int64_t>(r) * V_draft + row] = -INFINITY;
        }
      }
      continue;
    }
    const uint8_t* qrow = q4_w + static_cast<int64_t>(row) * (K >> 1);
    const uint16_t* srow = s_blk + static_cast<int64_t>(row) * n_blks_k;
    float acc[MAX_R];
#pragma unroll
    for (int r = 0; r < MAX_R; ++r) acc[r] = 0.0f;

    for (int b = lane; b < n_blks_k; b += 32) {
      const uint4 qv = __ldg(reinterpret_cast<const uint4*>(qrow + (b << 4)));
      const float sb = fitq1_f16(__ldg(srow + b));
      const uint32_t lo0 = qv.x & 0x0F0F0F0Fu;
      const uint32_t lo1 = qv.y & 0x0F0F0F0Fu;
      const uint32_t lo2 = qv.z & 0x0F0F0F0Fu;
      const uint32_t lo3 = qv.w & 0x0F0F0F0Fu;
      const uint32_t hi0 = (qv.x >> 4) & 0x0F0F0F0Fu;
      const uint32_t hi1 = (qv.y >> 4) & 0x0F0F0F0Fu;
      const uint32_t hi2 = (qv.z >> 4) & 0x0F0F0F0Fu;
      const uint32_t hi3 = (qv.w >> 4) & 0x0F0F0F0Fu;
#pragma unroll
      for (int r = 0; r < MAX_R; ++r) {
        if (r < R) {
          const int4 x0 = *reinterpret_cast<const int4*>(x_i8 + static_cast<int64_t>(r) * K + (b << 5));
          const int4 x1 = *reinterpret_cast<const int4*>(x_i8 + static_cast<int64_t>(r) * K + (b << 5) + 16);
          int32_t dot = dp4a_u8s8(lo0, x0.x, 0);
          dot = dp4a_u8s8(lo1, x0.y, dot);
          dot = dp4a_u8s8(lo2, x0.z, dot);
          dot = dp4a_u8s8(lo3, x0.w, dot);
          dot = dp4a_u8s8(hi0, x1.x, dot);
          dot = dp4a_u8s8(hi1, x1.y, dot);
          dot = dp4a_u8s8(hi2, x1.z, dot);
          dot = dp4a_u8s8(hi3, x1.w, dot);
          acc[r] = fmaf(sb, static_cast<float>(dot - sm_xsum8[r][b]), acc[r]);
        }
      }
    }

#pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
      if (r < R) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
        if (lane == 0) {
          logits_out[static_cast<int64_t>(r) * V_draft + row] = v * xs_reg[r];
        }
      }
    }
  }
}

// ---- 5. Grouped MoE FITQ 1.0 Kernels (Mixed-Code T2..T6 Support + CUDA-Graph Safe) ----

template <int CODE, bool IsDown>
__device__ __forceinline__ void moe_tile_dp4a_ks4_code(
    const Fitq1ExpertDesc* __restrict__ descs, int g, const int32_t* cell_row,
    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
    int tr, bool active_tr, int sub_tr, int ks_id, int K, int M, int c0, int c1, int warp, int lane,
    uint32_t (&sm_tile)[3][8][48], int32_t (&sm_red)[2][4][4][16], float* y_tilde_out) {
  using T = CodeTraits<CODE>;
  const int lr = lane >> 1;
  const int half = lane & 1;
  const int row = tr * 16 + lr;
  const int tc_n = K >> 4;
  const uint32_t* row_tiles = active_tr ? (descs[g].streams + static_cast<int64_t>(tr) * tc_n * T::W) : nullptr;

  if (c1 - c0 == 1) {
    // Fast single-cell path (>99% of active experts on R=1 decode): 3-stage cp.async.cg weight ring!
    int32_t acc = 0;
    const int ar = IsDown ? c0 : cell_row[c0];
    if (active_tr) {
      const int8_t* xrow = x_i8 + static_cast<int64_t>(ar) * K;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      if (ks_id < tc_n) {
        load_tile_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(ks_id) * T::W, sm_tile[0][warp], lane);
      }
      asm volatile("cp.async.commit_group;\n");
      if (ks_id + 4 < tc_n) {
        load_tile_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(ks_id + 4) * T::W, sm_tile[1][warp], lane);
      }
      asm volatile("cp.async.commit_group;\n");
      int st_cur = 0;
#pragma unroll 1
      for (int tc = ks_id; tc < tc_n; tc += 4) {
        asm volatile("cp.async.wait_group 1;\n");
        __syncwarp();
        const int tc_ld = tc + 8;
        const int st_ld = (st_cur == 0) ? 2 : (st_cur - 1);
        if (tc_ld < tc_n) {
          load_tile_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(tc_ld) * T::W, sm_tile[st_ld][warp], lane);
        }
        asm volatile("cp.async.commit_group;\n");
        const uint32_t q0 = decode_tile_step_smem<CODE>(sm_tile[st_cur][warp], lr * 4 + half * 2 + 0);
        const uint32_t q1 = decode_tile_step_smem<CODE>(sm_tile[st_cur][warp], lr * 4 + half * 2 + 1);
        const int2 xv = *reinterpret_cast<const int2*>(xrow + tc * 16 + half * 8);
        acc = dp4a_u8s8(q0, xv.x, acc);
        acc = dp4a_u8s8(q1, xv.y, acc);
        __syncwarp();
        st_cur = (st_cur == 2) ? 0 : (st_cur + 1);
      }
      asm volatile("cp.async.wait_group 0;\n");
      __syncwarp();
#else
      for (int tc = ks_id; tc < tc_n; tc += 4) {
        load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_tile[0][warp], lane);
        __syncwarp();
        const uint32_t q0 = decode_tile_step_smem<CODE>(sm_tile[0][warp], lr * 4 + half * 2 + 0);
        const uint32_t q1 = decode_tile_step_smem<CODE>(sm_tile[0][warp], lr * 4 + half * 2 + 1);
        const int2 xv = *reinterpret_cast<const int2*>(xrow + tc * 16 + half * 8);
        acc = dp4a_u8s8(q0, xv.x, acc);
        acc = dp4a_u8s8(q1, xv.y, acc);
        __syncwarp();
      }
#endif
      const int32_t sum = acc + __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
      if (half == 0) sm_red[sub_tr][ks_id][0][lr] = sum;
    }
    __syncthreads();
    if (active_tr && ks_id == 0 && half == 0) {
      const float sr_u = fitq1_f16(__ldg(descs[g].s_row + row)) * descs[g].unit;
      const int32_t tot = sm_red[sub_tr][0][0][lr] + sm_red[sub_tr][1][0][lr] +
                          sm_red[sub_tr][2][0][lr] + sm_red[sub_tr][3][0][lr];
      y_tilde_out[static_cast<int64_t>(c0) * M + row] =
          fitq1_epilogue_scale(tot, __ldg(x_sum + ar), T::c256, __ldg(x_scale + ar), sr_u);
    }
    return;
  }

  for (int ec = c0; ec < c1; ec += 4) {
    const int nc = min(4, c1 - ec);
    int32_t acc[4] = {0, 0, 0, 0};
    if (active_tr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      if (ks_id < tc_n) {
        load_tile_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(ks_id) * T::W, sm_tile[0][warp], lane);
      }
      asm volatile("cp.async.commit_group;\n");
      if (ks_id + 4 < tc_n) {
        load_tile_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(ks_id + 4) * T::W, sm_tile[1][warp], lane);
      }
      asm volatile("cp.async.commit_group;\n");
      int st_cur = 0;
#pragma unroll 1
      for (int tc = ks_id; tc < tc_n; tc += 4) {
        asm volatile("cp.async.wait_group 1;\n");
        __syncwarp();
        const int tc_ld = tc + 8;
        const int st_ld = (st_cur == 0) ? 2 : (st_cur - 1);
        if (tc_ld < tc_n) {
          load_tile_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(tc_ld) * T::W, sm_tile[st_ld][warp], lane);
        }
        asm volatile("cp.async.commit_group;\n");
        const uint32_t q0 = decode_tile_step_smem<CODE>(sm_tile[st_cur][warp], lr * 4 + half * 2 + 0);
        const uint32_t q1 = decode_tile_step_smem<CODE>(sm_tile[st_cur][warp], lr * 4 + half * 2 + 1);
        const int col = tc * 16 + half * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (i < nc) {
            const int ar = IsDown ? (ec + i) : cell_row[ec + i];
            const int2 xv = *reinterpret_cast<const int2*>(x_i8 + static_cast<int64_t>(ar) * K + col);
            acc[i] = dp4a_u8s8(q0, xv.x, acc[i]);
            acc[i] = dp4a_u8s8(q1, xv.y, acc[i]);
          }
        }
        __syncwarp();
        st_cur = (st_cur == 2) ? 0 : (st_cur + 1);
      }
      asm volatile("cp.async.wait_group 0;\n");
      __syncwarp();
#else
      for (int tc = ks_id; tc < tc_n; tc += 4) {
        load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_tile[0][warp], lane);
        __syncwarp();
        const uint32_t q0 = decode_tile_step_smem<CODE>(sm_tile[0][warp], lr * 4 + half * 2 + 0);
        const uint32_t q1 = decode_tile_step_smem<CODE>(sm_tile[0][warp], lr * 4 + half * 2 + 1);
        const int col = tc * 16 + half * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (i < nc) {
            const int ar = IsDown ? (ec + i) : cell_row[ec + i];
            const int2 xv = *reinterpret_cast<const int2*>(x_i8 + static_cast<int64_t>(ar) * K + col);
            acc[i] = dp4a_u8s8(q0, xv.x, acc[i]);
            acc[i] = dp4a_u8s8(q1, xv.y, acc[i]);
          }
        }
        __syncwarp();
      }
#endif
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < nc) {
          const int32_t sum = acc[i] + __shfl_xor_sync(0xFFFFFFFFu, acc[i], 1);
          if (half == 0) sm_red[sub_tr][ks_id][i][lr] = sum;
        }
      }
    }
    __syncthreads();
    if (active_tr && ks_id == 0 && half == 0) {
      const float sr_u = fitq1_f16(__ldg(descs[g].s_row + row)) * descs[g].unit;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < nc) {
          const int32_t tot = sm_red[sub_tr][0][i][lr] + sm_red[sub_tr][1][i][lr] +
                              sm_red[sub_tr][2][i][lr] + sm_red[sub_tr][3][i][lr];
          const int ar = IsDown ? (ec + i) : cell_row[ec + i];
          y_tilde_out[static_cast<int64_t>(ec + i) * M + row] =
              fitq1_epilogue_scale(tot, __ldg(x_sum + ar), T::c256, __ldg(x_scale + ar), sr_u);
        }
      }
    }
    if (ec + 4 < c1) __syncthreads();
  }
}

template <int CODE, bool IsDown>
__device__ __forceinline__ void moe_tile_exact_code(
    const Fitq1ExpertDesc& desc, const int32_t* cell_row,
    const float* x_rot, int tr, int K, int M, int c0, int c1, int lane,
    uint32_t* sm_tile_w, float* y_tilde_out) {
  using T = CodeTraits<CODE>;
  const int lr = lane >> 1;
  const int half = lane & 1;
  const int row = tr * 16 + lr;
  const int tc_n = K >> 4;
  constexpr float kCentre = static_cast<float>(T::c256) / 256.0f;
  const float sr_u = fitq1_f16(__ldg(desc.s_row + row)) * desc.unit;
  const uint32_t* row_tiles = desc.streams + static_cast<int64_t>(tr) * tc_n * T::W;

  for (int ec = c0; ec < c1; ec += 4) {
    const int nc = min(4, c1 - ec);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int tc = 0; tc < tc_n; ++tc) {
      load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_tile_w, lane);
      __syncwarp();
      const uint32_t q0 = decode_tile_step_smem<CODE>(sm_tile_w, lr * 4 + half * 2 + 0);
      const uint32_t q1 = decode_tile_step_smem<CODE>(sm_tile_w, lr * 4 + half * 2 + 1);
      const float w00 = static_cast<float>(q0 & 0xFFu) - kCentre;
      const float w01 = static_cast<float>((q0 >> 8) & 0xFFu) - kCentre;
      const float w02 = static_cast<float>((q0 >> 16) & 0xFFu) - kCentre;
      const float w03 = static_cast<float>((q0 >> 24) & 0xFFu) - kCentre;
      const float w10 = static_cast<float>(q1 & 0xFFu) - kCentre;
      const float w11 = static_cast<float>((q1 >> 8) & 0xFFu) - kCentre;
      const float w12 = static_cast<float>((q1 >> 16) & 0xFFu) - kCentre;
      const float w13 = static_cast<float>((q1 >> 24) & 0xFFu) - kCentre;
      const int col = tc * 16 + half * 8;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < nc) {
          const int ar = IsDown ? (ec + i) : cell_row[ec + i];
          const float* xp = x_rot + static_cast<int64_t>(ar) * K + col;
          const float4 x0 = *reinterpret_cast<const float4*>(xp);
          const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
          acc[i] = fmaf(w00, x0.x, fmaf(w01, x0.y, fmaf(w02, x0.z, fmaf(w03, x0.w, acc[i]))));
          acc[i] = fmaf(w10, x1.x, fmaf(w11, x1.y, fmaf(w12, x1.z, fmaf(w13, x1.w, acc[i]))));
        }
      }
      __syncwarp();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (i < nc) {
        const float sum = acc[i] + __shfl_xor_sync(0xFFFFFFFFu, acc[i], 1);
        if (half == 0) {
          y_tilde_out[static_cast<int64_t>(ec + i) * M + row] = sum * sr_u;
        }
      }
    }
  }
}

template <int CODE, bool IsDown>
__device__ __forceinline__ void moe_tile_imma_code(
    const Fitq1ExpertDesc& desc, const int32_t* cell_row,
    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
    int tr, int K, int M, int c0, int c1, int lane,
    uint32_t* sm_t0, uint32_t* sm_t1, float* y_tilde_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using T = CodeTraits<CODE>;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int row0 = tr * 16;
  const int tc_n = K >> 4;
  const uint32_t* row_tiles = desc.streams + static_cast<int64_t>(tr) * tc_n * T::W;
  const float sr_lo = fitq1_f16(__ldg(desc.s_row + row0 + g_id)) * desc.unit;
  const float sr_hi = fitq1_f16(__ldg(desc.s_row + row0 + g_id + 8)) * desc.unit;

  for (int ec = c0; ec < c1; ec += 64) {
    const int nc = min(64, c1 - ec);
    const int fb = IsDown ? ec : cell_row[ec];
    int ar[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const int idx = t * 8 + g_id;
      ar[t] = (idx < nc) ? (IsDown ? (ec + idx) : cell_row[ec + idx]) : fb;
    }
    const bool has_t1 = (nc > 8);
    const bool has_t2 = (nc > 16);
    const bool has_t3 = (nc > 24);
    const bool has_t4 = (nc > 32);
    const bool has_t5 = (nc > 40);
    const bool has_t6 = (nc > 48);
    const bool has_t7 = (nc > 56);

    int32_t id[8][4];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      id[t][0] = 0; id[t][1] = 0; id[t][2] = 0; id[t][3] = 0;
    }

#pragma unroll 1
    for (int tc = 0; tc < tc_n; tc += 2) {
      load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_t0, lane);
      load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc + 1) * T::W, sm_t1, lane);
      __syncwarp();
      const uint32_t a0 = decode_tile_step_smem<CODE>(sm_t0, lane);
      const uint32_t a1 = decode_tile_step_smem<CODE>(sm_t0, lane + 32);
      const uint32_t a2 = decode_tile_step_smem<CODE>(sm_t1, lane);
      const uint32_t a3 = decode_tile_step_smem<CODE>(sm_t1, lane + 32);

      const int k_off = tc * 16 + t_id * 4;
      auto mma_nt = [&](int t) {
        const int8_t* xp = x_i8 + static_cast<int64_t>(ar[t]) * K + k_off;
        vx::gpu::mma_m16n8k32_s32_u8_s8(id[t][0], id[t][1], id[t][2], id[t][3], a0, a1, a2, a3,
                                        *reinterpret_cast<const int32_t*>(xp),
                                        *reinterpret_cast<const int32_t*>(xp + 16));
      };
      mma_nt(0);
      if (has_t1) mma_nt(1);
      if (has_t2) mma_nt(2);
      if (has_t3) mma_nt(3);
      if (has_t4) mma_nt(4);
      if (has_t5) mma_nt(5);
      if (has_t6) mma_nt(6);
      if (has_t7) mma_nt(7);
      __syncwarp();
    }

    auto store_ntile = [&](int t) {
      const int k0 = t * 8 + 2 * t_id;
      const int k1 = k0 + 1;
      if (k0 < nc) {
        const int cell = ec + k0;
        const int arow = IsDown ? cell : cell_row[cell];
        const float xs = __ldg(x_scale + arow);
        const int32_t xa = __ldg(x_sum + arow);
        y_tilde_out[static_cast<int64_t>(cell) * M + row0 + g_id] =
            fitq1_epilogue_scale(id[t][0], xa, T::c256, xs, sr_lo);
        y_tilde_out[static_cast<int64_t>(cell) * M + row0 + g_id + 8] =
            fitq1_epilogue_scale(id[t][2], xa, T::c256, xs, sr_hi);
      }
      if (k1 < nc) {
        const int cell = ec + k1;
        const int arow = IsDown ? cell : cell_row[cell];
        const float xs = __ldg(x_scale + arow);
        const int32_t xa = __ldg(x_sum + arow);
        y_tilde_out[static_cast<int64_t>(cell) * M + row0 + g_id] =
            fitq1_epilogue_scale(id[t][1], xa, T::c256, xs, sr_lo);
        y_tilde_out[static_cast<int64_t>(cell) * M + row0 + g_id + 8] =
            fitq1_epilogue_scale(id[t][3], xa, T::c256, xs, sr_hi);
      }
    };
    store_ntile(0);
    if (has_t1) store_ntile(1);
    if (has_t2) store_ntile(2);
    if (has_t3) store_ntile(3);
    if (has_t4) store_ntile(4);
    if (has_t5) store_ntile(5);
    if (has_t6) store_ntile(6);
    if (has_t7) store_ntile(7);
  }
#else
  (void)desc; (void)cell_row; (void)x_i8; (void)x_scale; (void)x_sum;
  (void)tr; (void)K; (void)M; (void)c0; (void)c1; (void)lane;
  (void)sm_t0; (void)sm_t1; (void)y_tilde_out;
#endif
}

template <bool IsDown>
__global__ void __launch_bounds__(128, 4) m5_fitq1_moe_exact_kernel(
    const Fitq1ExpertDesc* __restrict__ descs, const int32_t* __restrict__ starts,
    const int32_t* __restrict__ cell_row, const float* __restrict__ x_rot,
    int ng_max, int K, int M, float* __restrict__ y_tilde_out,
    const int32_t* __restrict__ d_counts) {
  __shared__ uint32_t sm_tile[4][49];

  const int ng = d_counts ? d_counts[0] : ng_max;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tr = static_cast<int>(blockIdx.x) * 4 + warp;
  if (tr * 16 >= M) return;

  const int c0 = starts[g];
  const int c1 = starts[g + 1];
  if (c0 >= c1) return;

  const Fitq1ExpertDesc desc = descs[g];
  switch (desc.code) {
    case kCodeT2:   moe_tile_exact_code<kCodeT2, IsDown>(desc, cell_row, x_rot, tr, K, M, c0, c1, lane, sm_tile[warp], y_tilde_out); break;
    case kCodeT2P5: moe_tile_exact_code<kCodeT2P5, IsDown>(desc, cell_row, x_rot, tr, K, M, c0, c1, lane, sm_tile[warp], y_tilde_out); break;
    case kCodeT3:   moe_tile_exact_code<kCodeT3, IsDown>(desc, cell_row, x_rot, tr, K, M, c0, c1, lane, sm_tile[warp], y_tilde_out); break;
    case kCodeT3P5: moe_tile_exact_code<kCodeT3P5, IsDown>(desc, cell_row, x_rot, tr, K, M, c0, c1, lane, sm_tile[warp], y_tilde_out); break;
    case kCodeT4:   moe_tile_exact_code<kCodeT4, IsDown>(desc, cell_row, x_rot, tr, K, M, c0, c1, lane, sm_tile[warp], y_tilde_out); break;
    case kCodeT5:   moe_tile_exact_code<kCodeT5, IsDown>(desc, cell_row, x_rot, tr, K, M, c0, c1, lane, sm_tile[warp], y_tilde_out); break;
    case kCodeT6:   moe_tile_exact_code<kCodeT6, IsDown>(desc, cell_row, x_rot, tr, K, M, c0, c1, lane, sm_tile[warp], y_tilde_out); break;
    default: break;
  }
}

template <bool IsDown>
__global__ void __launch_bounds__(256, 4) m5_fitq1_moe_dp4a_ks4_kernel(
    const Fitq1ExpertDesc* __restrict__ descs, const int32_t* __restrict__ starts,
    const int32_t* __restrict__ cell_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int ng_max, int K, int M, float* __restrict__ y_tilde_out,
    const int32_t* __restrict__ d_counts) {
  __shared__ alignas(16) uint32_t sm_tile[3][8][48];
  __shared__ int32_t sm_red[2][4][4][16];

  const int ng = d_counts ? d_counts[0] : ng_max;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;

  const int c0 = starts[g];
  const int c1 = starts[g + 1];
  if (c0 >= c1) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int sub_tr = warp >> 2;  // 0..1
  const int ks_id = warp & 3;    // 0..3
  const int tr = static_cast<int>(blockIdx.x) * 2 + sub_tr;
  const bool active_tr = (tr * 16 < M);

  const int code = static_cast<int>(descs[g].code);
  switch (code) {
    case kCodeT2:   moe_tile_dp4a_ks4_code<kCodeT2, IsDown>(descs, g, cell_row, x_i8, x_scale, x_sum, tr, active_tr, sub_tr, ks_id, K, M, c0, c1, warp, lane, sm_tile, sm_red, y_tilde_out); break;
    case kCodeT2P5: moe_tile_dp4a_ks4_code<kCodeT2P5, IsDown>(descs, g, cell_row, x_i8, x_scale, x_sum, tr, active_tr, sub_tr, ks_id, K, M, c0, c1, warp, lane, sm_tile, sm_red, y_tilde_out); break;
    case kCodeT3:   moe_tile_dp4a_ks4_code<kCodeT3, IsDown>(descs, g, cell_row, x_i8, x_scale, x_sum, tr, active_tr, sub_tr, ks_id, K, M, c0, c1, warp, lane, sm_tile, sm_red, y_tilde_out); break;
    case kCodeT3P5: moe_tile_dp4a_ks4_code<kCodeT3P5, IsDown>(descs, g, cell_row, x_i8, x_scale, x_sum, tr, active_tr, sub_tr, ks_id, K, M, c0, c1, warp, lane, sm_tile, sm_red, y_tilde_out); break;
    case kCodeT4:   moe_tile_dp4a_ks4_code<kCodeT4, IsDown>(descs, g, cell_row, x_i8, x_scale, x_sum, tr, active_tr, sub_tr, ks_id, K, M, c0, c1, warp, lane, sm_tile, sm_red, y_tilde_out); break;
    case kCodeT5:   moe_tile_dp4a_ks4_code<kCodeT5, IsDown>(descs, g, cell_row, x_i8, x_scale, x_sum, tr, active_tr, sub_tr, ks_id, K, M, c0, c1, warp, lane, sm_tile, sm_red, y_tilde_out); break;
    case kCodeT6:   moe_tile_dp4a_ks4_code<kCodeT6, IsDown>(descs, g, cell_row, x_i8, x_scale, x_sum, tr, active_tr, sub_tr, ks_id, K, M, c0, c1, warp, lane, sm_tile, sm_red, y_tilde_out); break;
    default: break;
  }
}

template <int CODE, bool IsDown>
__device__ __forceinline__ void moe_128x64_kloop_code(
    const uint32_t* __restrict__ streams, const int32_t* sm_ar,
    const int8_t* x_i8, int tr, int K, int ec, int nc, int tid, int warp, int lane,
    uint32_t (&sm_tile)[2][8][96], int8_t (&sm_b)[3][64][32], int32_t (&id)[8][4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using T = CodeTraits<CODE>;
  const int tc_n = K >> 4;
  if (tc_n <= 0) return;
  const uint32_t* row_tiles = streams + static_cast<int64_t>(tr) * tc_n * T::W;

  auto issue_b = [&](int st, int k_base) {
    if (tid < 128) {
      const int r = tid >> 1;
      const int k16 = tid & 1;
      const int k16_swz = k16 ^ ((r >> 2) & 1);
      const bool valid = (r < nc);
      const int arow = IsDown ? (ec + r) : sm_ar[r];
      const int8_t* src = valid ? (x_i8 + static_cast<int64_t>(arow) * K + k_base + (k16 << 4)) : x_i8;
      fitq1_cp_async_cg_16(&sm_b[st][r][k16_swz << 4], src, valid ? 16 : 0);
    }
  };

  issue_b(0, 0);
  load_tile_pair_warp_cpasync<T::W>(row_tiles, sm_tile[0][warp], lane);
  asm volatile("cp.async.commit_group;\n");
  int st = 0;
#pragma unroll 1
  for (int tc = 0; tc < tc_n; tc += 2) {
    const int cur_t = (tc >> 1) & 1;
    const int next_st = (st == 2) ? 0 : (st + 1);
    const bool has_next = (tc + 2 < tc_n);
    if (has_next) {
      issue_b(next_st, (tc + 2) * 16);
      load_tile_pair_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(tc + 2) * T::W, sm_tile[cur_t ^ 1][warp], lane);
      asm volatile("cp.async.commit_group;\n");
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();  // 3-stage sm_b[3] + 2-stage warp-private sm_tile[2]: ONLY 1 barrier per K=32!

    const uint32_t* sm_t0 = sm_tile[cur_t][warp];
    const uint32_t* sm_t1 = sm_t0 + T::W;
    const uint32_t a0 = decode_tile_step_smem<CODE>(sm_t0, lane);
    const uint32_t a1 = decode_tile_step_smem<CODE>(sm_t0, lane + 32);
    const uint32_t a2 = decode_tile_step_smem<CODE>(sm_t1, lane);
    const uint32_t a3 = decode_tile_step_smem<CODE>(sm_t1, lane + 32);
    __syncwarp();  // All 32 lanes done reading sm_tile[cur_t][warp] before tc+2 overwrites it!

#pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t == 0 || (t * 8 < nc)) {
        const int r = t * 8 + (lane & 7);
        const int k16_swz = ((lane >> 3) & 1) ^ ((r >> 2) & 1);
        uint32_t b0, b1;
        fitq1_ldmatrix_x2(b0, b1, &sm_b[st][r][k16_swz << 4]);
        vx::gpu::mma_m16n8k32_s32_u8_s8(id[t][0], id[t][1], id[t][2], id[t][3], a0, a1, a2, a3,
                                        static_cast<int32_t>(b0), static_cast<int32_t>(b1));
      }
    }
    st = next_st;
  }
  __syncthreads();  // Ensure all warps finish reading sm_b before epilogue aliases sm.ep!
#else
  (void)streams; (void)sm_ar; (void)x_i8; (void)tr; (void)K; (void)ec; (void)nc;
  (void)tid; (void)warp; (void)lane; (void)sm_tile; (void)sm_b; (void)id;
#endif
}

// High-throughput Ampere 128x64x32 Grouped MoE IMMA Kernel with:
// - 8-warp 3-stage cp.async.cg.16B sm_b[3] + 2-stage cp.async.cg.16B sm_tile[2] (1 __syncthreads()/K32, 3 CTAs/SM!)
// - Zero blocking weight loads inside K-loop + 32/32 bank-conflict-free ldmatrix.m8n8.x2
// - Coalesced float4 SMEM epilogue with FUSED inv_rot_out (FWHT-128 + out_signs) + Down cell_w/atomicAdd
template <bool IsDown, bool AtomicOut>
__global__ void __launch_bounds__(256, 3) m5_fitq1_moe_imma_128x64_kernel(
    const Fitq1ExpertDesc* __restrict__ descs, const int32_t* __restrict__ starts,
    const int32_t* __restrict__ cell_row, const float* __restrict__ cell_w,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int ng_max, int K, int M, float* __restrict__ out,
    const int32_t* __restrict__ d_counts) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  union SmemUnion {
    struct {
      alignas(16) uint32_t tile[2][8][96];  // 6,144 B (2-stage async weight tile-pair ring)
      alignas(16) int8_t b[3][64][32];      // 6,144 B (3-stage pipeline -> 1 barrier/K32, 12.3 KB total -> 3 CTAs/SM!)
    } kloop;
    float ep[16][132];                      // 8,448 B (float4-aligned, bank-conflict-free)
  };
  __shared__ SmemUnion sm;
  __shared__ int32_t sm_ar[64];
  __shared__ float sm_scale[64];
  __shared__ int32_t sm_sum[64];
  __shared__ float sm_cw[64];

  const int ng = d_counts ? d_counts[0] : ng_max;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;

  const int c0 = starts[g];
  const int c1 = starts[g + 1];
  if (c0 >= c1) return;

  const int bm0 = static_cast<int>(blockIdx.x) * 128;
  if (bm0 >= M) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..7 (each warp owns 16 M-rows)
  const int lane = tid & 31;

  for (int ec = c0 + static_cast<int>(blockIdx.z) * 64; ec < c1; ec += static_cast<int>(gridDim.z) * 64) {
    const int nc = min(64, c1 - ec);
    if (tid < 64) {
      if (tid < nc) {
        const int cell = ec + tid;
        const int crow = __ldg(cell_row + cell);
        const int arow = IsDown ? cell : crow;
        sm_ar[tid] = crow;
        sm_scale[tid] = __ldg(x_scale + arow);
        sm_sum[tid] = __ldg(x_sum + arow);
        if constexpr (IsDown) sm_cw[tid] = __ldg(cell_w + cell);
      } else {
        sm_ar[tid] = 0;
        sm_scale[tid] = 0.0f;
        sm_sum[tid] = 0;
        if constexpr (IsDown) sm_cw[tid] = 0.0f;
      }
    }
    __syncthreads();

    int32_t id[8][4];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      id[t][0] = 0; id[t][1] = 0; id[t][2] = 0; id[t][3] = 0;
    }

    {
      const uint32_t* const streams = descs[g].streams;
      const int tr = (bm0 >> 4) + warp;
      switch (descs[g].code) {
        case kCodeT2:   moe_128x64_kloop_code<kCodeT2, IsDown>(streams, sm_ar, x_i8, tr, K, ec, nc, tid, warp, lane, sm.kloop.tile, sm.kloop.b, id); break;
        case kCodeT2P5: moe_128x64_kloop_code<kCodeT2P5, IsDown>(streams, sm_ar, x_i8, tr, K, ec, nc, tid, warp, lane, sm.kloop.tile, sm.kloop.b, id); break;
        case kCodeT3:   moe_128x64_kloop_code<kCodeT3, IsDown>(streams, sm_ar, x_i8, tr, K, ec, nc, tid, warp, lane, sm.kloop.tile, sm.kloop.b, id); break;
        case kCodeT3P5: moe_128x64_kloop_code<kCodeT3P5, IsDown>(streams, sm_ar, x_i8, tr, K, ec, nc, tid, warp, lane, sm.kloop.tile, sm.kloop.b, id); break;
        case kCodeT4:   moe_128x64_kloop_code<kCodeT4, IsDown>(streams, sm_ar, x_i8, tr, K, ec, nc, tid, warp, lane, sm.kloop.tile, sm.kloop.b, id); break;
        case kCodeT5:   moe_128x64_kloop_code<kCodeT5, IsDown>(streams, sm_ar, x_i8, tr, K, ec, nc, tid, warp, lane, sm.kloop.tile, sm.kloop.b, id); break;
        case kCodeT6:   moe_128x64_kloop_code<kCodeT6, IsDown>(streams, sm_ar, x_i8, tr, K, ec, nc, tid, warp, lane, sm.kloop.tile, sm.kloop.b, id); break;
        default: break;
      }
    }

    // Coalesced epilogue in waves of 16 tokens x 128 contiguous M-columns + fused inv_rot_out!
    const int g_id = lane >> 2;  // 0..7
    const int t_id = lane & 3;   // 0..3
    const Fitq1ExpertDesc ep_desc = descs[g];
    const float sr_lo = fitq1_f16(__ldg(ep_desc.s_row + bm0 + warp * 16 + g_id)) * ep_desc.unit;
    const float sr_hi = fitq1_f16(__ldg(ep_desc.s_row + bm0 + warp * 16 + g_id + 8)) * ep_desc.unit;
    const int32_t c256 = ep_desc.c256;
    const int rot_out = static_cast<int>(ep_desc.rot_out);
    const uint32_t* out_signs = ep_desc.out_signs;

    const int ep_col_lo = warp * 16 + g_id;
    const int ep_col_hi = ep_col_lo + 8;
    const int col0 = lane * 4;
    uint32_t out_sw = 0u;
    if (rot_out > 1 && out_signs) {
      out_sw = __ldg(out_signs + ((bm0 + col0) >> 5));
    }
    const int out_sh = (bm0 + col0) & 31;

    for (int p = 0; p < 4; ++p) {
      const int tok_base = p * 16;
      if (tok_base >= nc) break;
      const int n_toks = min(16, nc - tok_base);

      // Compile-time constant extraction keeps all 32 id[8][4] accumulators in registers (STACK:0!)
      int32_t d00 = 0, d01 = 0, d02 = 0, d03 = 0;
      int32_t d10 = 0, d11 = 0, d12 = 0, d13 = 0;
      switch (p) {
        case 0: d00 = id[0][0]; d01 = id[0][1]; d02 = id[0][2]; d03 = id[0][3]; d10 = id[1][0]; d11 = id[1][1]; d12 = id[1][2]; d13 = id[1][3]; break;
        case 1: d00 = id[2][0]; d01 = id[2][1]; d02 = id[2][2]; d03 = id[2][3]; d10 = id[3][0]; d11 = id[3][1]; d12 = id[3][2]; d13 = id[3][3]; break;
        case 2: d00 = id[4][0]; d01 = id[4][1]; d02 = id[4][2]; d03 = id[4][3]; d10 = id[5][0]; d11 = id[5][1]; d12 = id[5][2]; d13 = id[5][3]; break;
        case 3: d00 = id[6][0]; d01 = id[6][1]; d02 = id[6][2]; d03 = id[6][3]; d10 = id[7][0]; d11 = id[7][1]; d12 = id[7][2]; d13 = id[7][3]; break;
        default: break;
      }

      // Write 2 n8 tiles (16 tokens) from registers into sm.ep[0..15][0..127]
      {
        const int k0 = 2 * t_id;
        const int k1 = k0 + 1;
        if (k0 < n_toks) {
          const int ti = tok_base + k0;
          const float xs = sm_scale[ti];
          const int32_t xa = sm_sum[ti];
          sm.ep[k0][ep_col_lo] = fitq1_epilogue_scale(d00, xa, c256, xs, sr_lo);
          sm.ep[k0][ep_col_hi] = fitq1_epilogue_scale(d02, xa, c256, xs, sr_hi);
        }
        if (k1 < n_toks) {
          const int ti = tok_base + k1;
          const float xs = sm_scale[ti];
          const int32_t xa = sm_sum[ti];
          sm.ep[k1][ep_col_lo] = fitq1_epilogue_scale(d01, xa, c256, xs, sr_lo);
          sm.ep[k1][ep_col_hi] = fitq1_epilogue_scale(d03, xa, c256, xs, sr_hi);
        }
      }
      {
        const int k0 = 8 + 2 * t_id;
        const int k1 = k0 + 1;
        if (k0 < n_toks) {
          const int ti = tok_base + k0;
          const float xs = sm_scale[ti];
          const int32_t xa = sm_sum[ti];
          sm.ep[k0][ep_col_lo] = fitq1_epilogue_scale(d10, xa, c256, xs, sr_lo);
          sm.ep[k0][ep_col_hi] = fitq1_epilogue_scale(d12, xa, c256, xs, sr_hi);
        }
        if (k1 < n_toks) {
          const int ti = tok_base + k1;
          const float xs = sm_scale[ti];
          const int32_t xa = sm_sum[ti];
          sm.ep[k1][ep_col_lo] = fitq1_epilogue_scale(d11, xa, c256, xs, sr_lo);
          sm.ep[k1][ep_col_hi] = fitq1_epilogue_scale(d13, xa, c256, xs, sr_hi);
        }
      }
      __syncthreads();

      // 8 warps cooperatively run inv_rot_out (FWHT + out_signs) + coalesced float4 store / atomicAdd!
      for (int tok = warp; tok < n_toks; tok += 8) {
        const float4 v = *reinterpret_cast<const float4*>(&sm.ep[tok][col0]);
        float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
        if (rot_out == 128) {
          warp_fwht128_in_reg(v0, v1, v2, v3, lane);
        } else if (rot_out > 1) {
          if (rot_out >= 2) {
            const float a0 = v0 + v1, b0 = v0 - v1;
            const float a1 = v2 + v3, b1 = v2 - v3;
            v0 = a0; v1 = b0; v2 = a1; v3 = b1;
          }
          if (rot_out >= 4) {
            const float a0 = v0 + v2, b0 = v0 - v2;
            const float a1 = v1 + v3, b1 = v1 - v3;
            v0 = a0; v1 = a1; v2 = b0; v3 = b1;
          }
          for (int h = 4; h < rot_out; h <<= 1) {
            const int m = h >> 2;
            const bool hi = (lane & m) != 0;
            const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, m);
            const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, m);
            const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, m);
            const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, m);
            v0 = hi ? (p0 - v0) : (v0 + p0);
            v1 = hi ? (p1 - v1) : (v1 + p1);
            v2 = hi ? (p2 - v2) : (v2 + p2);
            v3 = hi ? (p3 - v3) : (v3 + p3);
          }
          const float inv_s = rsqrtf(static_cast<float>(rot_out));
          v0 *= inv_s; v1 *= inv_s; v2 *= inv_s; v3 *= inv_s;
        }
        if (rot_out > 1 && out_signs) {
          if ((out_sw >> (out_sh + 0)) & 1u) v0 = -v0;
          if ((out_sw >> (out_sh + 1)) & 1u) v1 = -v1;
          if ((out_sw >> (out_sh + 2)) & 1u) v2 = -v2;
          if ((out_sw >> (out_sh + 3)) & 1u) v3 = -v3;
        }
        const int ti = tok_base + tok;
        if constexpr (IsDown) {
          const float w = sm_cw[ti];
          v0 *= w; v1 *= w; v2 *= w; v3 *= w;
          if constexpr (AtomicOut) {
            float* dst = out + static_cast<int64_t>(sm_ar[ti]) * M + bm0 + col0;
            atomicAdd(dst + 0, v0);
            atomicAdd(dst + 1, v1);
            atomicAdd(dst + 2, v2);
            atomicAdd(dst + 3, v3);
          } else {
            *reinterpret_cast<float4*>(out + static_cast<int64_t>(ec + ti) * M + bm0 + col0) =
                make_float4(v0, v1, v2, v3);
          }
        } else {
          *reinterpret_cast<float4*>(out + static_cast<int64_t>(ec + ti) * M + bm0 + col0) =
              make_float4(v0, v1, v2, v3);
        }
      }
      if (p + 1 < 4 && (p + 1) * 16 < nc) __syncthreads();
    }
    if (ec + static_cast<int>(gridDim.z) * 64 < c1) __syncthreads();
  }
#else
  (void)descs; (void)starts; (void)cell_row; (void)cell_w;
  (void)x_i8; (void)x_scale; (void)x_sum; (void)ng_max; (void)K; (void)M; (void)out; (void)d_counts;
#endif
}

template <int CODE, bool IsDown>
__device__ __forceinline__ void moe_128x128_kloop_code(
    const uint32_t* __restrict__ streams, const int32_t* sm_ar,
    const int8_t* x_i8, int tr, int K, int ec, int nc, int tid, int warp, int lane,
    uint32_t (&sm_tile)[2][8][96], int8_t (&sm_b)[3][128][32], int32_t (&id)[16][4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using T = CodeTraits<CODE>;
  const int tc_n = K >> 4;
  if (tc_n <= 0) return;
  const uint32_t* row_tiles = streams + static_cast<int64_t>(tr) * tc_n * T::W;
  const int b_ld_r_off = lane & 7;
  const int b_ld_k16 = (lane >> 3) & 1;

  // All 256 threads actively load 128x32 B (256 x 16B cp.async.cg, zero idle threads!).
  auto issue_b = [&](int st, int k_base) {
    const int r = tid >> 1;
    const int k16 = tid & 1;
    const int k16_swz = k16 ^ ((r >> 2) & 1);
    const bool valid = (r < nc);
    const int arow = IsDown ? (ec + r) : sm_ar[r];
    const int8_t* src = valid ? (x_i8 + static_cast<int64_t>(arow) * K + k_base + (k16 << 4)) : x_i8;
    fitq1_cp_async_cg_16(&sm_b[st][r][k16_swz << 4], src, valid ? 16 : 0);
  };

  issue_b(0, 0);
  load_tile_pair_warp_cpasync<T::W>(row_tiles, sm_tile[0][warp], lane);
  asm volatile("cp.async.commit_group;\n");
  int st = 0;
  int next_st = 1;
#pragma unroll 1
  for (int tc = 0; tc < tc_n; tc += 2) {
    const int cur_t = (tc >> 1) & 1;
    const bool has_next = (tc + 2 < tc_n);
    if (has_next) {
      issue_b(next_st, (tc + 2) * 16);
      load_tile_pair_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(tc + 2) * T::W, sm_tile[cur_t ^ 1][warp], lane);
      asm volatile("cp.async.commit_group;\n");
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    const uint32_t* sm_t0 = sm_tile[cur_t][warp];
    const uint32_t* sm_t1 = sm_t0 + T::W;
    const uint32_t a0 = decode_tile_step_smem<CODE>(sm_t0, lane);
    const uint32_t a1 = decode_tile_step_smem<CODE>(sm_t0, lane + 32);
    const uint32_t a2 = decode_tile_step_smem<CODE>(sm_t1, lane);
    const uint32_t a3 = decode_tile_step_smem<CODE>(sm_t1, lane + 32);
    __syncwarp();

#pragma unroll
    for (int t = 0; t < 16; ++t) {
      if (t == 0 || (t * 8 < nc)) {
        const int r = t * 8 + b_ld_r_off;
        const int k16_swz = b_ld_k16 ^ ((r >> 2) & 1);
        uint32_t b0, b1;
        fitq1_ldmatrix_x2(b0, b1, &sm_b[st][r][k16_swz << 4]);
        vx::gpu::mma_m16n8k32_s32_u8_s8(id[t][0], id[t][1], id[t][2], id[t][3], a0, a1, a2, a3,
                                        static_cast<int32_t>(b0), static_cast<int32_t>(b1));
      }
    }
    st = next_st;
    next_st = (next_st == 2) ? 0 : (next_st + 1);
  }
  __syncthreads();
#else
  (void)streams; (void)sm_ar; (void)x_i8; (void)tr; (void)K; (void)ec; (void)nc;
  (void)tid; (void)warp; (void)lane; (void)sm_tile; (void)sm_b; (void)id;
#endif
}

// High-reuse Ampere 128x128x32 Grouped MoE IMMA Kernel for prefill (nc >= 72):
// - 2.0x fewer FITQ weight HBM reads & tile decodes vs 128x64 (16 MMAs per decoded tile pair!)
// - 3-stage sm_b[3] + 2-stage sm_tile[2] unified cp.async.cg.16B pipeline (18.4 KB SMEM -> 2 CTAs/SM, 16 warps/SM)
// - Coalesced float4 SMEM epilogue with FUSED inv_rot_out (FWHT-128 + out_signs) + Down cell_w/atomicAdd
template <bool IsDown, bool AtomicOut>
__global__ void __launch_bounds__(256, 2) m5_fitq1_moe_imma_128x128_kernel(
    const Fitq1ExpertDesc* __restrict__ descs, const int32_t* __restrict__ starts,
    const int32_t* __restrict__ cell_row, const float* __restrict__ cell_w,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int ng_max, int K, int M, float* __restrict__ out,
    const int32_t* __restrict__ d_counts) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  union SmemUnion {
    struct {
      alignas(16) uint32_t tile[2][8][96];  // 6,144 B (2-stage async weight tile-pair ring)
      alignas(16) int8_t b[3][128][32];     // 12,288 B (3-stage -> 1 barrier/K32, 18.4 KB total -> 2 CTAs/SM!)
    } kloop;
    float ep[16][132];                      // 8,448 B
  };
  __shared__ SmemUnion sm;
  __shared__ int32_t sm_ar[128];
  __shared__ float sm_scale[128];
  __shared__ int32_t sm_sum[128];
  __shared__ float sm_cw[128];

  const int ng = d_counts ? d_counts[0] : ng_max;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;

  const int c0 = starts[g];
  const int c1 = starts[g + 1];
  if (c0 >= c1) return;

  const int bm0 = static_cast<int>(blockIdx.x) * 128;
  if (bm0 >= M) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int tr = (bm0 >> 4) + warp;

  const Fitq1ExpertDesc desc = descs[g];
  const float sr_lo = fitq1_f16(__ldg(desc.s_row + bm0 + warp * 16 + g_id)) * desc.unit;
  const float sr_hi = fitq1_f16(__ldg(desc.s_row + bm0 + warp * 16 + g_id + 8)) * desc.unit;
  const int32_t c256 = desc.c256;
  const int rot_out = static_cast<int>(desc.rot_out);
  const uint32_t* out_signs = desc.out_signs;

  const int ec_start = c0 + static_cast<int>(blockIdx.z) * 128;
  const int ec_step = static_cast<int>(gridDim.z) * 128;

  for (int ec = ec_start; ec < c1; ec += ec_step) {
    const int nc = min(128, c1 - ec);
    if (tid < 128) {
      if (tid < nc) {
        const int cell = ec + tid;
        const int crow = __ldg(cell_row + cell);
        const int arow = IsDown ? cell : crow;
        sm_ar[tid] = crow;
        sm_scale[tid] = __ldg(x_scale + arow);
        sm_sum[tid] = __ldg(x_sum + arow);
        if constexpr (IsDown) sm_cw[tid] = __ldg(cell_w + cell);
      } else {
        sm_ar[tid] = 0;
        sm_scale[tid] = 0.0f;
        sm_sum[tid] = 0;
        if constexpr (IsDown) sm_cw[tid] = 0.0f;
      }
    }
    __syncthreads();

    int32_t id[16][4];
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      id[t][0] = 0; id[t][1] = 0; id[t][2] = 0; id[t][3] = 0;
    }

    switch (desc.code) {
      case kCodeT2:   moe_128x128_kloop_code<kCodeT2, IsDown>(desc.streams, sm_ar, x_i8, tr, K, ec, nc, tid, warp, lane, sm.kloop.tile, sm.kloop.b, id); break;
      case kCodeT2P5: moe_128x128_kloop_code<kCodeT2P5, IsDown>(desc.streams, sm_ar, x_i8, tr, K, ec, nc, tid, warp, lane, sm.kloop.tile, sm.kloop.b, id); break;
      case kCodeT3:   moe_128x128_kloop_code<kCodeT3, IsDown>(desc.streams, sm_ar, x_i8, tr, K, ec, nc, tid, warp, lane, sm.kloop.tile, sm.kloop.b, id); break;
      case kCodeT3P5: moe_128x128_kloop_code<kCodeT3P5, IsDown>(desc.streams, sm_ar, x_i8, tr, K, ec, nc, tid, warp, lane, sm.kloop.tile, sm.kloop.b, id); break;
      case kCodeT4:   moe_128x128_kloop_code<kCodeT4, IsDown>(desc.streams, sm_ar, x_i8, tr, K, ec, nc, tid, warp, lane, sm.kloop.tile, sm.kloop.b, id); break;
      case kCodeT5:   moe_128x128_kloop_code<kCodeT5, IsDown>(desc.streams, sm_ar, x_i8, tr, K, ec, nc, tid, warp, lane, sm.kloop.tile, sm.kloop.b, id); break;
      case kCodeT6:   moe_128x128_kloop_code<kCodeT6, IsDown>(desc.streams, sm_ar, x_i8, tr, K, ec, nc, tid, warp, lane, sm.kloop.tile, sm.kloop.b, id); break;
      default: break;
    }

    const int ep_col_lo = warp * 16 + g_id;
    const int ep_col_hi = ep_col_lo + 8;
    const int col0 = lane * 4;
    uint32_t out_sw = 0u;
    if (rot_out > 1 && out_signs) {
      out_sw = __ldg(out_signs + ((bm0 + col0) >> 5));
    }
    const int out_sh = (bm0 + col0) & 31;

    for (int p = 0; p < 8; ++p) {
      const int tok_base = p * 16;
      if (tok_base >= nc) break;
      const int n_toks = min(16, nc - tok_base);

      // Compile-time constant extraction keeps all 64 id[16][4] accumulators in registers (STACK:0, zero code bloat!)
      int32_t d00 = 0, d01 = 0, d02 = 0, d03 = 0;
      int32_t d10 = 0, d11 = 0, d12 = 0, d13 = 0;
      switch (p) {
        case 0: d00=id[0][0];  d01=id[0][1];  d02=id[0][2];  d03=id[0][3];  d10=id[1][0];  d11=id[1][1];  d12=id[1][2];  d13=id[1][3];  break;
        case 1: d00=id[2][0];  d01=id[2][1];  d02=id[2][2];  d03=id[2][3];  d10=id[3][0];  d11=id[3][1];  d12=id[3][2];  d13=id[3][3];  break;
        case 2: d00=id[4][0];  d01=id[4][1];  d02=id[4][2];  d03=id[4][3];  d10=id[5][0];  d11=id[5][1];  d12=id[5][2];  d13=id[5][3];  break;
        case 3: d00=id[6][0];  d01=id[6][1];  d02=id[6][2];  d03=id[6][3];  d10=id[7][0];  d11=id[7][1];  d12=id[7][2];  d13=id[7][3];  break;
        case 4: d00=id[8][0];  d01=id[8][1];  d02=id[8][2];  d03=id[8][3];  d10=id[9][0];  d11=id[9][1];  d12=id[9][2];  d13=id[9][3];  break;
        case 5: d00=id[10][0]; d01=id[10][1]; d02=id[10][2]; d03=id[10][3]; d10=id[11][0]; d11=id[11][1]; d12=id[11][2]; d13=id[11][3]; break;
        case 6: d00=id[12][0]; d01=id[12][1]; d02=id[12][2]; d03=id[12][3]; d10=id[13][0]; d11=id[13][1]; d12=id[13][2]; d13=id[13][3]; break;
        default: d00=id[14][0]; d01=id[14][1]; d02=id[14][2]; d03=id[14][3]; d10=id[15][0]; d11=id[15][1]; d12=id[15][2]; d13=id[15][3]; break;
      }
      {
        const int k0 = 2 * t_id, k1 = k0 + 1;
        if (k0 < n_toks) {
          const int ti = tok_base + k0;
          const float xs = sm_scale[ti];
          const int32_t xa = sm_sum[ti];
          sm.ep[k0][ep_col_lo] = fitq1_epilogue_scale(d00, xa, c256, xs, sr_lo);
          sm.ep[k0][ep_col_hi] = fitq1_epilogue_scale(d02, xa, c256, xs, sr_hi);
        }
        if (k1 < n_toks) {
          const int ti = tok_base + k1;
          const float xs = sm_scale[ti];
          const int32_t xa = sm_sum[ti];
          sm.ep[k1][ep_col_lo] = fitq1_epilogue_scale(d01, xa, c256, xs, sr_lo);
          sm.ep[k1][ep_col_hi] = fitq1_epilogue_scale(d03, xa, c256, xs, sr_hi);
        }
      }
      {
        const int k0 = 8 + 2 * t_id, k1 = k0 + 1;
        if (k0 < n_toks) {
          const int ti = tok_base + k0;
          const float xs = sm_scale[ti];
          const int32_t xa = sm_sum[ti];
          sm.ep[k0][ep_col_lo] = fitq1_epilogue_scale(d10, xa, c256, xs, sr_lo);
          sm.ep[k0][ep_col_hi] = fitq1_epilogue_scale(d12, xa, c256, xs, sr_hi);
        }
        if (k1 < n_toks) {
          const int ti = tok_base + k1;
          const float xs = sm_scale[ti];
          const int32_t xa = sm_sum[ti];
          sm.ep[k1][ep_col_lo] = fitq1_epilogue_scale(d11, xa, c256, xs, sr_lo);
          sm.ep[k1][ep_col_hi] = fitq1_epilogue_scale(d13, xa, c256, xs, sr_hi);
        }
      }
      __syncthreads();

      for (int tok = warp; tok < n_toks; tok += 8) {
        const float4 v = *reinterpret_cast<const float4*>(&sm.ep[tok][col0]);
        float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
        if (rot_out == 128) {
          warp_fwht128_in_reg(v0, v1, v2, v3, lane);
        } else if (rot_out > 1) {
          if (rot_out >= 2) {
            const float a0 = v0 + v1, b0 = v0 - v1;
            const float a1 = v2 + v3, b1 = v2 - v3;
            v0 = a0; v1 = b0; v2 = a1; v3 = b1;
          }
          if (rot_out >= 4) {
            const float a0 = v0 + v2, b0 = v0 - v2;
            const float a1 = v1 + v3, b1 = v1 - v3;
            v0 = a0; v1 = a1; v2 = b0; v3 = b1;
          }
          for (int h = 4; h < rot_out; h <<= 1) {
            const int m = h >> 2;
            const bool hi = (lane & m) != 0;
            const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, m);
            const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, m);
            const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, m);
            const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, m);
            v0 = hi ? (p0 - v0) : (v0 + p0);
            v1 = hi ? (p1 - v1) : (v1 + p1);
            v2 = hi ? (p2 - v2) : (v2 + p2);
            v3 = hi ? (p3 - v3) : (v3 + p3);
          }
          const float inv_s = rsqrtf(static_cast<float>(rot_out));
          v0 *= inv_s; v1 *= inv_s; v2 *= inv_s; v3 *= inv_s;
        }
        if (rot_out > 1 && out_signs) {
          if ((out_sw >> (out_sh + 0)) & 1u) v0 = -v0;
          if ((out_sw >> (out_sh + 1)) & 1u) v1 = -v1;
          if ((out_sw >> (out_sh + 2)) & 1u) v2 = -v2;
          if ((out_sw >> (out_sh + 3)) & 1u) v3 = -v3;
        }
        const int ti = tok_base + tok;
        if constexpr (IsDown) {
          const float w = sm_cw[ti];
          v0 *= w; v1 *= w; v2 *= w; v3 *= w;
          if constexpr (AtomicOut) {
            float* dst = out + static_cast<int64_t>(sm_ar[ti]) * M + bm0 + col0;
            atomicAdd(dst + 0, v0);
            atomicAdd(dst + 1, v1);
            atomicAdd(dst + 2, v2);
            atomicAdd(dst + 3, v3);
          } else {
            *reinterpret_cast<float4*>(out + static_cast<int64_t>(ec + ti) * M + bm0 + col0) =
                make_float4(v0, v1, v2, v3);
          }
        } else {
          *reinterpret_cast<float4*>(out + static_cast<int64_t>(ec + ti) * M + bm0 + col0) =
              make_float4(v0, v1, v2, v3);
        }
      }
      if (p + 1 < 8 && (p + 1) * 16 < nc) __syncthreads();
    }
    if (ec + static_cast<int>(gridDim.z) * 64 < c1) __syncthreads();
  }
#else
  (void)descs; (void)starts; (void)cell_row; (void)cell_w;
  (void)x_i8; (void)x_scale; (void)x_sum; (void)ng_max; (void)K; (void)M; (void)out; (void)d_counts;
#endif
}

template <bool IsDown>
__global__ void __launch_bounds__(128, 4) m5_fitq1_moe_imma_kernel(
    const Fitq1ExpertDesc* __restrict__ descs, const int32_t* __restrict__ starts,
    const int32_t* __restrict__ cell_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int ng_max, int K, int M, float* __restrict__ y_tilde_out,
    const int32_t* __restrict__ d_counts) {
  __shared__ uint32_t sm_tile[4][2][49];

  const int ng = d_counts ? d_counts[0] : ng_max;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tr = static_cast<int>(blockIdx.x) * 4 + warp;
  if (tr * 16 >= M) return;

  const int c0 = starts[g];
  const int c1 = starts[g + 1];
  if (c0 >= c1) return;

  const Fitq1ExpertDesc desc = descs[g];
  switch (desc.code) {
    case kCodeT2:   moe_tile_imma_code<kCodeT2, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, K, M, c0, c1, lane, sm_tile[warp][0], sm_tile[warp][1], y_tilde_out); break;
    case kCodeT2P5: moe_tile_imma_code<kCodeT2P5, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, K, M, c0, c1, lane, sm_tile[warp][0], sm_tile[warp][1], y_tilde_out); break;
    case kCodeT3:   moe_tile_imma_code<kCodeT3, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, K, M, c0, c1, lane, sm_tile[warp][0], sm_tile[warp][1], y_tilde_out); break;
    case kCodeT3P5: moe_tile_imma_code<kCodeT3P5, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, K, M, c0, c1, lane, sm_tile[warp][0], sm_tile[warp][1], y_tilde_out); break;
    case kCodeT4:   moe_tile_imma_code<kCodeT4, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, K, M, c0, c1, lane, sm_tile[warp][0], sm_tile[warp][1], y_tilde_out); break;
    case kCodeT5:   moe_tile_imma_code<kCodeT5, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, K, M, c0, c1, lane, sm_tile[warp][0], sm_tile[warp][1], y_tilde_out); break;
    case kCodeT6:   moe_tile_imma_code<kCodeT6, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, K, M, c0, c1, lane, sm_tile[warp][0], sm_tile[warp][1], y_tilde_out); break;
    default: break;
  }
}

// Fused Router Top-K + Resident FITQ 1.0 Expert Bucketing (zero host sync, CUDA-Graph safe!).
__global__ void __launch_bounds__(256) m5_fitq1_router_topk_bucket_resident_kernel(
    const float* __restrict__ router_logits, const float* __restrict__ exp_bias,
    int R, int n_exp, int K_top, bool bias_in_logits, bool weights_norm, float routed_scale,
    int e0, int E_l, int D_lat,
    const Fitq1ExpertDesc* __restrict__ all_up, const Fitq1ExpertDesc* __restrict__ all_dn,
    int32_t* __restrict__ top_ids, float* __restrict__ top_w,
    Fitq1ExpertDesc* __restrict__ active_up, Fitq1ExpertDesc* __restrict__ active_dn,
    int32_t* __restrict__ starts, int32_t* __restrict__ cell_row, float* __restrict__ cell_w,
    int32_t* __restrict__ counts, float* __restrict__ ar_buf_zero) {
  __shared__ int32_t sm_cnt[512];
  __shared__ int32_t sm_off[512];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // 1. Zero z_out region [R, D_lat] of d_ar_buf
  const int n_zero = R * D_lat;
  for (int i = tid; i < n_zero; i += 256) ar_buf_zero[i] = 0.0f;
  for (int i = tid; i < E_l; i += 256) sm_cnt[i] = 0;
  __syncthreads();

  // 2. Normalized Sigmoid Top-K per row (lowest-index tie-break, exact §9.4!)
  for (int row = warp; row < R; row += 8) {
    const float* lg = router_logits + static_cast<int64_t>(row) * n_exp;
    float sc[16], sl[16];
    int n_loc = 0;
    for (int e = lane; e < n_exp; e += 32) {
      const float lv = __ldg(lg + e);
      const float sv = 1.0f / (1.0f + expf(-lv));
      const float bv = exp_bias ? __ldg(exp_bias + e) : 0.0f;
      sc[n_loc] = sv;
      sl[n_loc] = (bias_in_logits ? lv : sv) + bv;
      ++n_loc;
    }
    int32_t picked[32];
    float picked_w[32];
    float sum_w = 0.0f;
    for (int k = 0; k < K_top; ++k) {
      float bv = -3.402823466e+38f;
      int32_t bi = n_exp;
      float bs = 0.0f;
      for (int i = 0; i < n_loc; ++i) {
        const int ge = lane + i * 32;
        if (sl[i] > bv || (sl[i] == bv && ge < bi)) {
          bv = sl[i];
          bi = ge;
          bs = sc[i];
        }
      }
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, o);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
          bs = os;
        }
      }
      if ((bi & 31) == lane) {
        const int li = bi >> 5;
        if (li < n_loc) sl[li] = -3.402823466e+38f;
      }
      if (lane == 0) {
        picked[k] = bi;
        picked_w[k] = bs;
        sum_w += bs;
      }
    }
    if (lane == 0) {
      const float scale = weights_norm ? (routed_scale / fmaxf(sum_w, 1e-20f)) : routed_scale;
      int32_t* g_ids = top_ids + static_cast<int64_t>(row) * K_top;
      float* g_w = top_w + static_cast<int64_t>(row) * K_top;
      for (int k = 0; k < K_top; ++k) {
        g_ids[k] = picked[k];
        g_w[k] = picked_w[k] * scale;
        const int le = picked[k] - e0;
        if (le >= 0 && le < E_l) atomicAdd(&sm_cnt[le], 1);
      }
    }
  }
  __syncthreads();

  // 3. Prefix sum active local experts on tid 0
  if (tid == 0) {
    int ng = 0;
    int total = 0;
    starts[0] = 0;
    for (int le = 0; le < E_l; ++le) {
      const int c = sm_cnt[le];
      if (c > 0) {
        active_up[ng] = all_up[le];
        active_dn[ng] = all_dn[le];
        sm_off[le] = total;
        total += c;
        ++ng;
        starts[ng] = total;
      } else {
        sm_off[le] = 0;
      }
    }
    counts[0] = ng;
    counts[1] = total;
  }
  __syncthreads();

  // 4. Deterministic row-order cell fill on tid 0 (keeps order identical across runs)
  if (tid == 0) {
    const int tot_rk = R * K_top;
    for (int idx = 0; idx < tot_rk; ++idx) {
      const int le = top_ids[idx] - e0;
      if (le >= 0 && le < E_l) {
        const int p = sm_off[le]++;
        cell_row[p] = idx / K_top;
        cell_w[p] = top_w[idx];
      }
    }
  }
}

}  // namespace

// ---- Host Launchers ----

void launch_m5_fitq1_rot_a8(const float* x, const uint32_t* sign_in, int R, int K, int rot_in,
                            bool apply_relu2, float clamp_c,
                            int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out,
                            float* f32_tmp, cudaStream_t s) {
  if (R <= 0 || K <= 0) return;
  if (K > 8192 && !f32_tmp) {
    fail("mistral5 fitq1: launch_m5_fitq1_rot_a8 K={} > 8192 requires non-null f32_tmp", K);
  }
  const int b = (rot_in > 1) ? rot_in : 1;
  size_t smem = static_cast<size_t>((K <= 8192) ? std::max(K, 256) : std::max(b, 256)) * sizeof(float);
  if ((b == 256 && K <= 2048 && (K & 255) == 0) || (b == 512 && K <= 8192 && (K & 511) == 0)) {
    smem = 0;
  } else if (b == 1024 && K <= 8192 && (K & 1023) == 0) {
    smem = static_cast<size_t>(std::min(K >> 1, 2048)) * sizeof(float);
  }
  m5_fitq1_rot_row_kernel<false><<<static_cast<unsigned>(R), 256, smem, s>>>(
      x, sign_in, R, K, rot_in, apply_relu2, clamp_c, x_i8_out, x_scale_out, x_sum_out, f32_tmp);
}

void launch_m5_fitq1_rot_f32(const float* x, const uint32_t* sign_in, int R, int K, int rot_in,
                             bool apply_relu2, float clamp_c,
                             float* x_rot_out, cudaStream_t s) {
  if (R <= 0 || K <= 0) return;
  if (!x_rot_out) {
    fail("mistral5 fitq1: launch_m5_fitq1_rot_f32 requires non-null x_rot_out");
  }
  const int b = (rot_in > 1) ? rot_in : 1;
  const size_t smem = static_cast<size_t>(std::max(b, 256)) * sizeof(float);
  m5_fitq1_rot_row_kernel<true><<<static_cast<unsigned>(R), 256, smem, s>>>(
      x, sign_in, R, K, rot_in, apply_relu2, clamp_c, nullptr, nullptr, nullptr, x_rot_out);
}

void launch_m5_fitq1_moe_rot_a8(const float* h_in, const Fitq1ExpertDesc* dn_descs,
                                const int32_t* starts, int ng_max, int cells_max, int K,
                                bool apply_relu2, float clamp_c,
                                int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out,
                                float* f32_tmp, cudaStream_t s, const int32_t* d_counts,
                                int known_rot_in) {
  if (cells_max <= 0 || ng_max <= 0 || K <= 0) return;
  if (K > 8192 && !f32_tmp) {
    fail("mistral5 fitq1: launch_m5_fitq1_moe_rot_a8 K={} > 8192 requires non-null f32_tmp", K);
  }
  const int max_b = std::min(4096, K & (-K));
  size_t smem = static_cast<size_t>((K <= 8192) ? std::max(K, 256) : std::max(max_b, 256)) * sizeof(float);
  if ((known_rot_in == 256 && K <= 2048 && (K & 255) == 0) ||
      (known_rot_in == 512 && K <= 8192 && (K & 511) == 0)) {
    smem = 0;
  } else if (known_rot_in == 1024 && K <= 8192 && (K & 1023) == 0) {
    smem = static_cast<size_t>(std::min(K >> 1, 2048)) * sizeof(float);
  }
  m5_fitq1_moe_rot_cell_kernel<false><<<static_cast<unsigned>(cells_max), 256, smem, s>>>(
      h_in, dn_descs, starts, ng_max, cells_max, K, apply_relu2, clamp_c,
      x_i8_out, x_scale_out, x_sum_out, f32_tmp, d_counts);
}

void launch_m5_fitq1_moe_rot_f32(const float* h_in, const Fitq1ExpertDesc* dn_descs,
                                 const int32_t* starts, int ng_max, int cells_max, int K,
                                 bool apply_relu2, float clamp_c,
                                 float* x_rot_out, cudaStream_t s, const int32_t* d_counts) {
  if (cells_max <= 0 || ng_max <= 0 || K <= 0) return;
  if (!x_rot_out) {
    fail("mistral5 fitq1: launch_m5_fitq1_moe_rot_f32 requires non-null x_rot_out");
  }
  const int max_b = std::min(4096, K & (-K));
  const size_t smem = static_cast<size_t>(std::max(max_b, 256)) * sizeof(float);
  m5_fitq1_moe_rot_cell_kernel<true><<<static_cast<unsigned>(cells_max), 256, smem, s>>>(
      h_in, dn_descs, starts, ng_max, cells_max, K, apply_relu2, clamp_c,
      nullptr, nullptr, nullptr, x_rot_out, d_counts);
}

void launch_m5_fitq1_inv_rot_out(const float* y_tilde, const uint32_t* out_signs,
                                 int R, int M, int ld_in, int ld_out, int rot_out,
                                 bool add_to_y, float* y_out, cudaStream_t s) {
  if (R <= 0 || M <= 0 || rot_out <= 1) return;
  if (rot_out == 128 && (M & 127) == 0) {
    const int n_warps = R * (M >> 7);
    const int grid = (n_warps + 3) >> 2;
    m5_fitq1_inv_rot128_kernel<<<static_cast<unsigned>(grid), 128, 0, s>>>(
        y_tilde, out_signs, R, M, ld_in, ld_out, add_to_y, y_out);
    return;
  }
  const int grid = R * (M / rot_out);
  const size_t smem = static_cast<size_t>(std::max(rot_out, 256)) * sizeof(float);
  m5_fitq1_inv_rot_gen_kernel<<<static_cast<unsigned>(grid), 256, smem, s>>>(
      y_tilde, out_signs, R, M, ld_in, ld_out, rot_out, add_to_y, y_out);
}

void launch_m5_fitq1_packed_linear(uint8_t code, const uint32_t* streams, const uint16_t* s_row,
                                   const uint32_t* out_signs, float unit, int32_t /*c256*/, int rot_out,
                                   const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                   const float* x_rot_f32,
                                   int R, int M, int K, int ld_y, bool add_to_y,
                                   bool exact_mode, bool det_mode,
                                   float* y_out, float* y_tmp, cudaStream_t s) {
  if (R <= 0 || M <= 0 || K <= 0) return;
  const bool need_rot_out = (rot_out > 1);
  // If rot_out > 1 and add_to_y == true, compute y~ into y_tmp so we don't clobber y_out before adding!
  float* raw_dst = (need_rot_out && add_to_y) ? y_tmp : y_out;
  const int raw_ld = (need_rot_out && add_to_y) ? M : ld_y;
  const bool raw_add = (!need_rot_out) && add_to_y;

  const bool use_imma = !exact_mode && !det_mode && (R >= 8) && ((K & 31) == 0);
  const int gx_tile = (M + 63) >> 6;
  const int tr_n = (M + 15) >> 4;
  const bool use_ks8 = (tr_n < 288);

  auto dispatch = [&]<int C>() {
    if (exact_mode) {
      m5_fitq1_packed_exact_kernel<C><<<static_cast<unsigned>(gx_tile), 128, 0, s>>>(
          streams, s_row, unit, x_rot_f32, R, M, K, raw_ld, raw_add, raw_dst);
    } else if (use_imma) {
      const dim3 grid(static_cast<unsigned>(gx_tile), static_cast<unsigned>((R + 31) >> 5));
      m5_fitq1_packed_imma_kernel<C><<<grid, 128, 0, s>>>(
          streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
    } else if (use_ks8) {
      if (R == 1) {
        m5_fitq1_packed_dp4a_ks_kernel<C, 8, 1><<<static_cast<unsigned>(tr_n), 256, 0, s>>>(
            streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
      } else {
        m5_fitq1_packed_dp4a_ks_kernel<C, 8, 4><<<static_cast<unsigned>(tr_n), 256, 0, s>>>(
            streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
      }
    } else {
      const unsigned gx4 = static_cast<unsigned>((tr_n + 1) >> 1);
      if (R == 1) {
        m5_fitq1_packed_dp4a_ks_kernel<C, 4, 1><<<gx4, 256, 0, s>>>(
            streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
      } else {
        m5_fitq1_packed_dp4a_ks_kernel<C, 4, 4><<<gx4, 256, 0, s>>>(
            streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
      }
    }
  };

  switch (code) {
    case kCodeT2:   dispatch.template operator()<kCodeT2>(); break;
    case kCodeT2P5: dispatch.template operator()<kCodeT2P5>(); break;
    case kCodeT3:   dispatch.template operator()<kCodeT3>(); break;
    case kCodeT3P5: dispatch.template operator()<kCodeT3P5>(); break;
    case kCodeT4:   dispatch.template operator()<kCodeT4>(); break;
    case kCodeT5:   dispatch.template operator()<kCodeT5>(); break;
    case kCodeT6:   dispatch.template operator()<kCodeT6>(); break;
    default: fail("mistral5 fitq1: unsupported code id {}", static_cast<int>(code));
  }

  if (need_rot_out) {
    launch_m5_fitq1_inv_rot_out(raw_dst, out_signs, R, M, raw_ld, ld_y, rot_out, add_to_y, y_out, s);
  }
}

void launch_m5_fitq1_plain8_linear(const uint8_t* u8_w, const uint16_t* s_row,
                                   const uint32_t* out_signs, int rot_out,
                                   const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                   const float* x_rot_f32,
                                   int R, int M, int K, int ld_y, bool add_to_y,
                                   bool exact_mode, bool det_mode,
                                   float* y_out, float* y_tmp, cudaStream_t s) {
  if (R <= 0 || M <= 0 || K <= 0) return;
  const bool need_rot_out = (rot_out > 1);
  float* raw_dst = (need_rot_out && add_to_y) ? y_tmp : y_out;
  const int raw_ld = (need_rot_out && add_to_y) ? M : ld_y;
  const bool raw_add = (!need_rot_out) && add_to_y;

  // Coalesced 128-bit uint4 1-pass dp4a<1/4/8/12> saturates HBM bandwidth (~290+ GB/s on sm_86,
  // ~1.6+ TB/s on sm_80) for all R<=12 verify/decode windows without uncoalesced 4B row-strided loads.
  // Switch to Ampere INT8 Tensor Core IMMA at R>=13 where compute begins to overtake HBM bandwidth.
  int dev_p8 = 0;
  (void)cudaGetDevice(&dev_p8);
  const auto dinfo_p8 = vx::gpu::query_device_exec_info(dev_p8);
  const bool sm80_ok = dinfo_p8.cc >= 80;
  const bool use_imma = sm80_ok && !exact_mode && !det_mode && (R >= 13) && ((K & 31) == 0) && ((M & 15) == 0);
  if (exact_mode) {
    const int gx = (M + 3) >> 2;
    m5_fitq1_plain8_exact_kernel<<<static_cast<unsigned>(gx), 128, 0, s>>>(
        u8_w, s_row, x_rot_f32, R, M, K, raw_ld, raw_add, raw_dst);
  } else if (use_imma) {
    const bool align16 = ((reinterpret_cast<uintptr_t>(u8_w) | reinterpret_cast<uintptr_t>(x_i8)) & 15u) == 0u;
    if (R >= 64 && M >= 128 && (K & 63) == 0 && align16) {
#if defined(CX_ARCH_PACK_ADA)
      const auto ada_tel = (dinfo_p8.cc >= 89) ? vx::arch::ada::query_ada_telemetry(dev_p8, s) : vx::arch::ada::AdaDeviceTelemetry{};
      const auto& ada_env = vx::arch::ada::cached_ada_env_config();
      const size_t x_bytes = static_cast<size_t>(R) * static_cast<size_t>(K);
      vx::arch::ada::AdaL2PersistGuard l2_x(
          s, ada_tel, ada_env, vx::arch::ada::AdaWorkloadKind::Prefill,
          (dinfo_p8.cc >= 89) ? const_cast<void*>(static_cast<const void*>(x_i8)) : nullptr, x_bytes);
#endif
      const unsigned nblks = static_cast<unsigned>(((M + 127) >> 7) * ((R + 127) >> 7));
      m5_fitq1_plain8_imma_cpasync_kernel<<<nblks, 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
    } else if (R >= 32) {
      const dim3 grid(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>((R + 127) >> 7));
      m5_fitq1_plain8_imma_tiled_kernel<<<grid, 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
    } else {
      const dim3 grid(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>((R + 31) >> 5));
      m5_fitq1_plain8_imma_kernel<<<grid, 128, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
    }
  } else {
    const int gx = std::min(1024, std::max(1, (M + 7) >> 3));
    const bool align16 = ((reinterpret_cast<uintptr_t>(u8_w) | reinterpret_cast<uintptr_t>(x_i8)) & 15u) == 0u;
    if (R == 1 && !det_mode && M <= 2048 && K >= 2048 && (K & 15) == 0 && align16) {
      const unsigned gx2 = static_cast<unsigned>((M + 1) >> 1);
      m5_fitq1_plain8_dp4a_r1_split4_kernel<<<gx2, 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, M, K, raw_add, raw_dst);
    } else if (R == 1) {
      m5_fitq1_plain8_dp4a_kernel<1><<<static_cast<unsigned>(gx), 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
    } else if (R <= 4) {
      m5_fitq1_plain8_dp4a_kernel<4><<<static_cast<unsigned>(gx), 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
    } else if (R <= 8) {
      m5_fitq1_plain8_dp4a_kernel<8><<<static_cast<unsigned>(gx), 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
    } else {
      m5_fitq1_plain8_dp4a_kernel<12><<<static_cast<unsigned>(gx), 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
    }
  }

  if (need_rot_out) {
    launch_m5_fitq1_inv_rot_out(raw_dst, out_signs, R, M, raw_ld, ld_y, rot_out, add_to_y, y_out, s);
  }
}

void launch_m5_fitq1_plain8_linear_split2(const uint8_t* u8_w, const uint16_t* s_row,
                                          const uint32_t* out_signs, int rot_out,
                                          const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                          const float* x_rot_f32,
                                          int R, int split_m, int M, int K,
                                          float* y1, int ld_y1, float* y2, int ld_y2,
                                          bool exact_mode, bool det_mode, cudaStream_t s) {
  if (R <= 0 || M <= 0 || K <= 0) return;
  const bool use_imma = !exact_mode && !det_mode && (R >= 13) && ((K & 31) == 0) && ((M & 15) == 0);
  if (exact_mode) {
    const int gx = (M + 3) >> 2;
    m5_fitq1_plain8_exact_kernel<<<static_cast<unsigned>(gx), 128, 0, s>>>(
        u8_w, s_row, x_rot_f32, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
  } else if (use_imma) {
    const bool align16 = ((reinterpret_cast<uintptr_t>(u8_w) | reinterpret_cast<uintptr_t>(x_i8)) & 15u) == 0u;
    if (R >= 64 && M >= 128 && (K & 63) == 0 && align16) {
      const unsigned nblks = static_cast<unsigned>(((M + 127) >> 7) * ((R + 127) >> 7));
      m5_fitq1_plain8_imma_cpasync_kernel<<<nblks, 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
    } else if (R >= 32) {
      const dim3 grid(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>((R + 127) >> 7));
      m5_fitq1_plain8_imma_tiled_kernel<<<grid, 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
    } else {
      const dim3 grid(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>((R + 31) >> 5));
      m5_fitq1_plain8_imma_kernel<<<grid, 128, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
    }
  } else {
    const int gx = std::min(1024, std::max(1, (M + 7) >> 3));
    const bool align16 = ((reinterpret_cast<uintptr_t>(u8_w) | reinterpret_cast<uintptr_t>(x_i8)) & 15u) == 0u;
    if (R == 1 && !det_mode && M <= 2048 && K >= 2048 && (K & 15) == 0 && align16) {
      const unsigned gx2 = static_cast<unsigned>((M + 1) >> 1);
      m5_fitq1_plain8_dp4a_r1_split4_kernel<<<gx2, 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, M, K, false, y1, y2, split_m);
    } else if (R == 1) {
      m5_fitq1_plain8_dp4a_kernel<1><<<static_cast<unsigned>(gx), 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
    } else if (R <= 4) {
      m5_fitq1_plain8_dp4a_kernel<4><<<static_cast<unsigned>(gx), 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
    } else if (R <= 8) {
      m5_fitq1_plain8_dp4a_kernel<8><<<static_cast<unsigned>(gx), 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
    } else {
      m5_fitq1_plain8_dp4a_kernel<12><<<static_cast<unsigned>(gx), 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
    }
  }

  if (rot_out > 1) {
    if (rot_out == 128 && (M & 127) == 0 && (split_m & 127) == 0) {
      const int n_warps = R * (M >> 7);
      const int grid = (n_warps + 3) >> 2;
      m5_fitq1_inv_rot128_kernel<<<static_cast<unsigned>(grid), 128, 0, s>>>(
          y1, out_signs, R, M, ld_y1, ld_y1, false, y1, y2, ld_y2, split_m);
    } else {
      const int grid = R * (M / rot_out);
      const size_t smem = static_cast<size_t>(std::max(rot_out, 256)) * sizeof(float);
      m5_fitq1_inv_rot_gen_kernel<<<static_cast<unsigned>(grid), 256, smem, s>>>(
          y1, out_signs, R, M, ld_y1, ld_y1, rot_out, false, y1, y2, ld_y2, split_m);
    }
  }
}

void launch_m5_fitq1_packed_linear_split2(uint8_t code, const uint32_t* streams, const uint16_t* s_row,
                                          const uint32_t* out_signs, float unit, int32_t /*c256*/, int rot_out,
                                          const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                          const float* x_rot_f32,
                                          int R, int split_m, int M, int K,
                                          float* y1, int ld_y1, float* y2, int ld_y2,
                                          bool exact_mode, bool det_mode, cudaStream_t s) {
  if (R <= 0 || M <= 0 || K <= 0) return;
  const bool use_imma = !exact_mode && !det_mode && (R >= 8) && ((K & 31) == 0);
  const int gx_tile = (M + 63) >> 6;
  const int tr_n = (M + 15) >> 4;
  const bool use_ks8 = (tr_n < 288);

  auto dispatch = [&]<int C>() {
    if (exact_mode) {
      m5_fitq1_packed_exact_kernel<C><<<static_cast<unsigned>(gx_tile), 128, 0, s>>>(
          streams, s_row, unit, x_rot_f32, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
    } else if (use_imma) {
      const dim3 grid(static_cast<unsigned>(gx_tile), static_cast<unsigned>((R + 31) >> 5));
      m5_fitq1_packed_imma_kernel<C><<<grid, 128, 0, s>>>(
          streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
    } else if (use_ks8) {
      if (R == 1) {
        m5_fitq1_packed_dp4a_ks_kernel<C, 8, 1><<<static_cast<unsigned>(tr_n), 256, 0, s>>>(
            streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
      } else {
        m5_fitq1_packed_dp4a_ks_kernel<C, 8, 4><<<static_cast<unsigned>(tr_n), 256, 0, s>>>(
            streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
      }
    } else {
      const unsigned gx4 = static_cast<unsigned>((tr_n + 1) >> 1);
      if (R == 1) {
        m5_fitq1_packed_dp4a_ks_kernel<C, 4, 1><<<gx4, 256, 0, s>>>(
            streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
      } else {
        m5_fitq1_packed_dp4a_ks_kernel<C, 4, 4><<<gx4, 256, 0, s>>>(
            streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
      }
    }
  };

  switch (code) {
    case kCodeT2:   dispatch.template operator()<kCodeT2>(); break;
    case kCodeT2P5: dispatch.template operator()<kCodeT2P5>(); break;
    case kCodeT3:   dispatch.template operator()<kCodeT3>(); break;
    case kCodeT3P5: dispatch.template operator()<kCodeT3P5>(); break;
    case kCodeT4:   dispatch.template operator()<kCodeT4>(); break;
    case kCodeT5:   dispatch.template operator()<kCodeT5>(); break;
    case kCodeT6:   dispatch.template operator()<kCodeT6>(); break;
    default: fail("mistral5 fitq1: unsupported code id {}", static_cast<int>(code));
  }

  if (rot_out > 1) {
    if (rot_out == 128 && (M & 127) == 0 && (split_m & 127) == 0) {
      const int n_warps = R * (M >> 7);
      const int grid = (n_warps + 3) >> 2;
      m5_fitq1_inv_rot128_kernel<<<static_cast<unsigned>(grid), 128, 0, s>>>(
          y1, out_signs, R, M, ld_y1, ld_y1, false, y1, y2, ld_y2, split_m);
    } else {
      const int grid = R * (M / rot_out);
      const size_t smem = static_cast<size_t>(std::max(rot_out, 256)) * sizeof(float);
      m5_fitq1_inv_rot_gen_kernel<<<static_cast<unsigned>(grid), 256, smem, s>>>(
          y1, out_signs, R, M, ld_y1, ld_y1, rot_out, false, y1, y2, ld_y2, split_m);
    }
  }
}

bool launch_m5_fitq1_plain8_lm_argmax(const uint8_t* u8_w, const uint16_t* s_row,
                                      const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                      const float* x_rot_f32,
                                      int R, int V_local, int v0, int K, bool exact_mode,
                                      float* blk_val_scratch, int32_t* blk_idx_scratch,
                                      float* max_val_out, int32_t* argmax_out, cudaStream_t s,
                                      const uint32_t* mask_words, int mask_stride_words) {
  if (R <= 0 || R > 16 || V_local <= 0 || (K & 15) != 0) return false;
  const int n_blks = std::min(1024, std::max(1, (V_local + 7) >> 3));
  auto launch_stage1 = [&]<bool Ex, int MR>() {
    m5_fitq1_plain8_lm_argmax_stage1_kernel<Ex, MR><<<static_cast<unsigned>(n_blks), 256, 0, s>>>(
        u8_w, s_row, Ex ? nullptr : x_i8, Ex ? nullptr : x_scale, Ex ? nullptr : x_sum,
        Ex ? x_rot_f32 : nullptr, R, V_local, v0, K,
        mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch);
  };
  if (exact_mode) {
    if (R == 1) launch_stage1.template operator()<true, 1>();
    else if (R <= 4) launch_stage1.template operator()<true, 4>();
    else if (R <= 8) launch_stage1.template operator()<true, 8>();
    else launch_stage1.template operator()<true, 16>();
  } else {
    if (R == 1) launch_stage1.template operator()<false, 1>();
    else if (R <= 4) launch_stage1.template operator()<false, 4>();
    else if (R <= 8) launch_stage1.template operator()<false, 8>();
    else launch_stage1.template operator()<false, 16>();
  }
  m5_fitq1_lm_argmax_stage2_kernel<<<static_cast<unsigned>(R), 256, 0, s>>>(
      blk_val_scratch, blk_idx_scratch, R, n_blks, max_val_out, argmax_out);
  return true;
}

void launch_m5_fitq1_build_q4_draft_lm(const uint8_t* u8_w, const uint16_t* s_row,
                                       const int32_t* d_ids, int V_draft, int v0, int K,
                                       uint8_t* q4_out, uint16_t* sblk_out, cudaStream_t s) {
  if (V_draft <= 0 || K <= 0 || (K & 31) != 0) return;
  const int64_t total = static_cast<int64_t>(V_draft) * (K >> 5);
  const unsigned grid = static_cast<unsigned>((total + 255) / 256);
  m5_fitq1_build_q4_draft_lm_kernel<<<grid, 256, 0, s>>>(
      u8_w, s_row, d_ids, V_draft, v0, K, q4_out, sblk_out);
}

bool launch_m5_fitq1_q4_draft_lm_argmax(const uint8_t* q4_w, const uint16_t* s_blk, const int32_t* d_ids,
                                        const int8_t* x_i8, const float* x_scale,
                                        int R, int V_draft, int K,
                                        float* blk_val_scratch, int32_t* blk_idx_scratch,
                                        float* max_val_out, int32_t* argmax_out, cudaStream_t s,
                                        const uint32_t* mask_words, int mask_stride_words) {
  if (R <= 0 || R > 16 || (K & 31) != 0 || K > 8192) return false;
  if (V_draft <= 0) {
    m5_fitq1_fill_empty_argmax_kernel<<<1, 32, 0, s>>>(R, max_val_out, argmax_out);
    return true;
  }
  const int n_blks = std::min(512, std::max(1, (V_draft + 7) >> 3));
  const uint32_t* mw = (mask_words != nullptr && mask_stride_words > 0) ? mask_words : nullptr;
  auto launch_stage1 = [&]<int MR>() {
    m5_fitq1_q4_draft_lm_argmax_stage1_kernel<MR><<<static_cast<unsigned>(n_blks), 256, 0, s>>>(
        q4_w, s_blk, d_ids, x_i8, x_scale, R, V_draft, K, mw, mask_stride_words,
        blk_val_scratch, blk_idx_scratch);
  };
  if (R == 1) launch_stage1.template operator()<1>();
  else if (R <= 4) launch_stage1.template operator()<4>();
  else if (R <= 8) launch_stage1.template operator()<8>();
  else launch_stage1.template operator()<16>();
  m5_fitq1_lm_argmax_stage2_kernel<<<static_cast<unsigned>(R), 256, 0, s>>>(
      blk_val_scratch, blk_idx_scratch, R, n_blks, max_val_out, argmax_out);
  return true;
}

bool launch_m5_fitq1_q4_draft_lm_logits(const uint8_t* q4_w, const uint16_t* s_blk, const int32_t* d_ids,
                                        const int8_t* x_i8, const float* x_scale,
                                        int R, int V_draft, int K,
                                        float* logits_out, cudaStream_t s) {
  if (R <= 0 || R > 16 || (K & 31) != 0 || K > 8192) return false;
  if (V_draft <= 0) return true;
  const int n_blks = std::min(512, std::max(1, (V_draft + 7) >> 3));
  auto launch_lg = [&]<int MR>() {
    m5_fitq1_q4_draft_lm_logits_kernel<MR><<<static_cast<unsigned>(n_blks), 256, 0, s>>>(
        q4_w, s_blk, d_ids, x_i8, x_scale, R, V_draft, K, logits_out);
  };
  if (R == 1) launch_lg.template operator()<1>();
  else if (R <= 4) launch_lg.template operator()<4>();
  else if (R <= 8) launch_lg.template operator()<8>();
  else launch_lg.template operator()<16>();
  return true;
}

void launch_m5_fitq1_router_topk_bucket_resident(
    const float* router_logits, const float* exp_bias,
    int R, int n_exp, int K_top, bool bias_in_logits,
    bool weights_norm, float routed_scale,
    int e0, int E_l, int D_lat,
    const Fitq1ExpertDesc* d_all_up_descs, const Fitq1ExpertDesc* d_all_dn_descs,
    int32_t* top_ids, float* top_w,
    Fitq1ExpertDesc* d_active_up_descs, Fitq1ExpertDesc* d_active_dn_descs,
    int32_t* d_starts, int32_t* d_cell_row, float* d_cell_w,
    int32_t* d_counts, float* d_ar_buf_zero, cudaStream_t s) {
  if (R <= 0 || n_exp <= 0 || K_top <= 0) return;
  m5_fitq1_router_topk_bucket_resident_kernel<<<1, 256, 0, s>>>(
      router_logits, exp_bias, R, n_exp, K_top, bias_in_logits, weights_norm, routed_scale,
      e0, E_l, D_lat, d_all_up_descs, d_all_dn_descs, top_ids, top_w,
      d_active_up_descs, d_active_dn_descs, d_starts, d_cell_row, d_cell_w, d_counts, d_ar_buf_zero);
}

void launch_m5_fitq1_moe_up(int ng_max, int cells_max, int K, int M,
                            bool exact_mode, bool det_mode, bool decode_fast,
                            const Fitq1ExpertDesc* d_up_descs, const int32_t* d_starts,
                            const int32_t* d_cell_row,
                            const int8_t* z_i8, const float* z_scale, const int32_t* z_sum,
                            const float* z_rot_f32,
                            float* h_out, cudaStream_t s, const int32_t* d_counts) {
  if (ng_max <= 0 || cells_max <= 0 || K <= 0 || M <= 0) return;
  int dev_moe = 0;
  (void)cudaGetDevice(&dev_moe);
  const auto dinfo_moe = vx::gpu::query_device_exec_info(dev_moe);
  const bool sm80_ok = dinfo_moe.cc >= 80;
  const dim3 grid4(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>(ng_max));
  const bool use_imma = sm80_ok && !exact_mode && !det_mode && !decode_fast && ((K & 31) == 0);
  if (use_imma && (M & 127) == 0 && ((reinterpret_cast<uintptr_t>(z_i8) & 15u) == 0u)) {
    const int base_ctas = (M >> 7) * ng_max;
    if (!d_counts && cells_max >= ng_max * 72) {
#if defined(CX_ARCH_PACK_ADA)
      const int n_splits = (dinfo_moe.cc >= 89)
                               ? vx::arch::ada::plan_m5_moe_splits(base_ctas, ng_max, cells_max, true, dinfo_moe.sm_count)
                               : ((base_ctas < 384 && cells_max >= ng_max * 128)
                                      ? std::min(4, std::max(2, cells_max / (ng_max * 128)))
                                      : 1);
#else
      const int n_splits = (base_ctas < 384 && cells_max >= ng_max * 128)
                               ? std::min(4, std::max(2, cells_max / (ng_max * 128)))
                               : 1;
#endif
      const dim3 grid128(static_cast<unsigned>(M >> 7), static_cast<unsigned>(ng_max), static_cast<unsigned>(n_splits));
      m5_fitq1_moe_imma_128x128_kernel<false, false><<<grid128, 256, 0, s>>>(
          d_up_descs, d_starts, d_cell_row, nullptr, z_i8, z_scale, z_sum,
          ng_max, K, M, h_out, d_counts);
      return;
    }
#if defined(CX_ARCH_PACK_ADA)
    const int n_splits = !d_counts
                             ? ((dinfo_moe.cc >= 89)
                                    ? vx::arch::ada::plan_m5_moe_splits(base_ctas, ng_max, cells_max, false, dinfo_moe.sm_count)
                                    : ((base_ctas < 128 && cells_max >= ng_max * 128)
                                           ? std::min({4, std::max(1, cells_max / (ng_max * 64)), (128 + base_ctas - 1) / std::max(1, base_ctas)})
                                           : 1))
                             : 1;
#else
    const int n_splits = (!d_counts && base_ctas < 128 && cells_max >= ng_max * 128)
                             ? std::min({4, std::max(1, cells_max / (ng_max * 64)), (128 + base_ctas - 1) / std::max(1, base_ctas)})
                             : 1;
#endif
    const dim3 grid128(static_cast<unsigned>(M >> 7), static_cast<unsigned>(ng_max), static_cast<unsigned>(n_splits));
    m5_fitq1_moe_imma_128x64_kernel<false, false><<<grid128, 256, 0, s>>>(
        d_up_descs, d_starts, d_cell_row, nullptr, z_i8, z_scale, z_sum,
        ng_max, K, M, h_out, d_counts);
    return;
  }
  if (exact_mode) {
    m5_fitq1_moe_exact_kernel<false><<<grid4, 128, 0, s>>>(
        d_up_descs, d_starts, d_cell_row, z_rot_f32,
        ng_max, K, M, h_out, d_counts);
  } else if (use_imma) {
    m5_fitq1_moe_imma_kernel<false><<<grid4, 128, 0, s>>>(
        d_up_descs, d_starts, d_cell_row, z_i8, z_scale, z_sum,
        ng_max, K, M, h_out, d_counts);
  } else {
    const dim3 grid_ks4(static_cast<unsigned>((M + 31) >> 5), static_cast<unsigned>(ng_max));
    m5_fitq1_moe_dp4a_ks4_kernel<false><<<grid_ks4, 256, 0, s>>>(
        d_up_descs, d_starts, d_cell_row, z_i8, z_scale, z_sum,
        ng_max, K, M, h_out, d_counts);
  }
  const int n_warps = cells_max * (M >> 7);
  const int rgrid = (n_warps + 3) >> 2;
  m5_fitq1_moe_inv_rot_kernel<false, false><<<static_cast<unsigned>(rgrid), 128, 0, s>>>(
      h_out, d_up_descs, d_starts, d_cell_row, nullptr, ng_max, cells_max, M, h_out, d_counts);
}

void launch_m5_fitq1_moe_down(int ng_max, int cells_max, int K, int M,
                              bool exact_mode, bool det_mode, bool atomic_out, bool decode_fast,
                              const Fitq1ExpertDesc* d_dn_descs, const int32_t* d_starts,
                              const int32_t* d_cell_row, const float* d_cell_w,
                              const int8_t* h_i8, const float* h_scale, const int32_t* h_sum,
                              const float* h_rot_f32,
                              float* cell_tmp, float* z_out, cudaStream_t s,
                              const int32_t* d_counts) {
  if (ng_max <= 0 || cells_max <= 0 || K <= 0 || M <= 0) return;
  int dev_moe = 0;
  (void)cudaGetDevice(&dev_moe);
  const auto dinfo_moe = vx::gpu::query_device_exec_info(dev_moe);
  const bool sm80_ok = dinfo_moe.cc >= 80;
  const dim3 grid4(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>(ng_max));
  const bool use_imma = sm80_ok && !exact_mode && !det_mode && !decode_fast && ((K & 31) == 0);
  if (use_imma && (M & 127) == 0 && ((reinterpret_cast<uintptr_t>(h_i8) & 15u) == 0u)) {
    const int base_ctas = (M >> 7) * ng_max;
#if defined(CX_ARCH_PACK_ADA)
    const auto ada_tel = (dinfo_moe.cc >= 89) ? vx::arch::ada::query_ada_telemetry(dev_moe, s) : vx::arch::ada::AdaDeviceTelemetry{};
    const auto& ada_env = vx::arch::ada::cached_ada_env_config();
    const size_t h_bytes = static_cast<size_t>(cells_max) * static_cast<size_t>(K);
    vx::arch::ada::AdaL2PersistGuard l2_h(
        s, ada_tel, ada_env, vx::arch::ada::AdaWorkloadKind::Prefill,
        (dinfo_moe.cc >= 89) ? const_cast<void*>(static_cast<const void*>(h_i8)) : nullptr, h_bytes);
#endif
    if (!d_counts && cells_max >= ng_max * 72) {
#if defined(CX_ARCH_PACK_ADA)
      const int n_splits = (dinfo_moe.cc >= 89)
                               ? vx::arch::ada::plan_m5_moe_splits(base_ctas, ng_max, cells_max, true, dinfo_moe.sm_count)
                               : ((base_ctas < 384 && cells_max >= ng_max * 128)
                                      ? std::min(4, std::max(2, cells_max / (ng_max * 128)))
                                      : 1);
#else
      const int n_splits = (base_ctas < 384 && cells_max >= ng_max * 128)
                               ? std::min(4, std::max(2, cells_max / (ng_max * 128)))
                               : 1;
#endif
      const dim3 grid128(static_cast<unsigned>(M >> 7), static_cast<unsigned>(ng_max), static_cast<unsigned>(n_splits));
      if (atomic_out) {
        m5_fitq1_moe_imma_128x128_kernel<true, true><<<grid128, 256, 0, s>>>(
            d_dn_descs, d_starts, d_cell_row, d_cell_w, h_i8, h_scale, h_sum,
            ng_max, K, M, z_out, d_counts);
      } else {
        m5_fitq1_moe_imma_128x128_kernel<true, false><<<grid128, 256, 0, s>>>(
            d_dn_descs, d_starts, d_cell_row, d_cell_w, h_i8, h_scale, h_sum,
            ng_max, K, M, z_out, d_counts);
      }
      return;
    }
#if defined(CX_ARCH_PACK_ADA)
    const int n_splits = !d_counts
                             ? ((dinfo_moe.cc >= 89)
                                    ? vx::arch::ada::plan_m5_moe_splits(base_ctas, ng_max, cells_max, false, dinfo_moe.sm_count)
                                    : ((base_ctas < 128 && cells_max >= ng_max * 128)
                                           ? std::min({4, std::max(1, cells_max / (ng_max * 64)), (128 + base_ctas - 1) / std::max(1, base_ctas)})
                                           : 1))
                             : 1;
#else
    const int n_splits = (!d_counts && base_ctas < 128 && cells_max >= ng_max * 128)
                             ? std::min({4, std::max(1, cells_max / (ng_max * 64)), (128 + base_ctas - 1) / std::max(1, base_ctas)})
                             : 1;
#endif
    const dim3 grid128(static_cast<unsigned>(M >> 7), static_cast<unsigned>(ng_max), static_cast<unsigned>(n_splits));
    if (atomic_out) {
      m5_fitq1_moe_imma_128x64_kernel<true, true><<<grid128, 256, 0, s>>>(
          d_dn_descs, d_starts, d_cell_row, d_cell_w, h_i8, h_scale, h_sum,
          ng_max, K, M, z_out, d_counts);
    } else {
      m5_fitq1_moe_imma_128x64_kernel<true, false><<<grid128, 256, 0, s>>>(
          d_dn_descs, d_starts, d_cell_row, d_cell_w, h_i8, h_scale, h_sum,
          ng_max, K, M, z_out, d_counts);
    }
    return;
  }
  if (exact_mode) {
    m5_fitq1_moe_exact_kernel<true><<<grid4, 128, 0, s>>>(
        d_dn_descs, d_starts, d_cell_row, h_rot_f32,
        ng_max, K, M, cell_tmp, d_counts);
  } else if (use_imma) {
    m5_fitq1_moe_imma_kernel<true><<<grid4, 128, 0, s>>>(
        d_dn_descs, d_starts, d_cell_row, h_i8, h_scale, h_sum,
        ng_max, K, M, cell_tmp, d_counts);
  } else {
    const dim3 grid_ks4(static_cast<unsigned>((M + 31) >> 5), static_cast<unsigned>(ng_max));
    m5_fitq1_moe_dp4a_ks4_kernel<true><<<grid_ks4, 256, 0, s>>>(
        d_dn_descs, d_starts, d_cell_row, h_i8, h_scale, h_sum,
        ng_max, K, M, cell_tmp, d_counts);
  }
  const int n_warps = cells_max * (M >> 7);
  const int rgrid = (n_warps + 3) >> 2;
  if (atomic_out) {
    m5_fitq1_moe_inv_rot_kernel<true, true><<<static_cast<unsigned>(rgrid), 128, 0, s>>>(
        cell_tmp, d_dn_descs, d_starts, d_cell_row, d_cell_w, ng_max, cells_max, M, z_out, d_counts);
  } else {
    m5_fitq1_moe_inv_rot_kernel<true, false><<<static_cast<unsigned>(rgrid), 128, 0, s>>>(
        cell_tmp, d_dn_descs, d_starts, d_cell_row, d_cell_w, ng_max, cells_max, M, z_out, d_counts);
  }
}

// ---- 6. Synthetic Ampere GPU Conformance & Kernel Self-Check ----

int run_fitq1_synthetic_kcheck(int dev) {
  VX_CK(cudaSetDevice(dev));
  int fails = 0;

  auto next_u32 = [](uint64_t& st) -> uint32_t {
    st = st * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(st >> 32);
  };
  auto f32_to_f16 = [](float f) -> uint16_t {
    __half h = __float2half_rn(f);
    uint16_t b = 0;
    std::memcpy(&b, &h, 2);
    return b;
  };
  auto cpu_rot_x = [](const std::vector<float>& x, int R, int K, const std::vector<uint32_t>& sin, int rot_in) {
    std::vector<double> xd(x.size());
    for (int r = 0; r < R; ++r) {
      for (int c = 0; c < K; ++c) {
        const double s = (rot_in > 1 && ((sin[static_cast<size_t>(c >> 5)] >> (c & 31)) & 1u)) ? -1.0 : 1.0;
        xd[static_cast<size_t>(r) * K + c] = static_cast<double>(x[static_cast<size_t>(r) * K + c]) * s;
      }
    }
    vx::fitq::fwht_rows_f64(xd.data(), R, K, rot_in);
    std::vector<float> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) out[i] = static_cast<float>(xd[i]);
    return out;
  };
  auto cpu_inv_rot_y = [](const std::vector<float>& y, int R, int M, const std::vector<uint32_t>& sout, int rot_out) {
    std::vector<double> yd(y.size());
    for (size_t i = 0; i < y.size(); ++i) yd[i] = static_cast<double>(y[i]);
    vx::fitq::fwht_rows_f64(yd.data(), R, M, rot_out);
    std::vector<float> out(y.size());
    for (int r = 0; r < R; ++r) {
      for (int c = 0; c < M; ++c) {
        const double s = (rot_out > 1 && ((sout[static_cast<size_t>(c >> 5)] >> (c & 31)) & 1u)) ? -1.0 : 1.0;
        out[static_cast<size_t>(r) * M + c] = static_cast<float>(yd[static_cast<size_t>(r) * M + c] * s);
      }
    }
    return out;
  };

  uint64_t rng = 0xF17010012026ULL;
  // 1. Test ALL 7 packed code types (t2..t6) on R=1, 3 (dp4a) and R=17 (mma.m16n8k32), plus exact FP32!
  const int M = 256, K = 512, rot_in = 512, rot_out = 128;
  std::vector<uint32_t> h_sin(static_cast<size_t>(K / 32));
  std::vector<uint32_t> h_sout(static_cast<size_t>(M / 32));
  for (auto& w : h_sin) w = next_u32(rng);
  for (auto& w : h_sout) w = next_u32(rng);

  uint32_t *d_sin = nullptr, *d_sout = nullptr;
  VX_CK_ALLOC(cudaMalloc(&d_sin, h_sin.size() * 4));
  VX_CK_ALLOC(cudaMalloc(&d_sout, h_sout.size() * 4));
  VX_CK(cudaMemcpy(d_sin, h_sin.data(), h_sin.size() * 4, cudaMemcpyHostToDevice));
  VX_CK(cudaMemcpy(d_sout, h_sout.data(), h_sout.size() * 4, cudaMemcpyHostToDevice));

  const int R_max = 17;
  std::vector<float> h_x(static_cast<size_t>(R_max) * K);
  for (float& v : h_x) v = (static_cast<float>(next_u32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 1.5f;

  float *d_x = nullptr, *d_xrot = nullptr, *d_xs = nullptr, *d_y = nullptr, *d_ytmp = nullptr;
  int8_t* d_xi8 = nullptr;
  int32_t* d_xsum = nullptr;
  VX_CK_ALLOC(cudaMalloc(&d_x, h_x.size() * 4));
  VX_CK_ALLOC(cudaMalloc(&d_xrot, h_x.size() * 4));
  VX_CK_ALLOC(cudaMalloc(&d_xi8, h_x.size()));
  VX_CK_ALLOC(cudaMalloc(&d_xs, R_max * 4));
  VX_CK_ALLOC(cudaMalloc(&d_xsum, R_max * 4));
  VX_CK_ALLOC(cudaMalloc(&d_y, static_cast<size_t>(R_max) * M * 4));
  VX_CK_ALLOC(cudaMalloc(&d_ytmp, static_cast<size_t>(R_max) * M * 4));
  VX_CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

  const auto h_xrot_ref = cpu_rot_x(h_x, R_max, K, h_sin, rot_in);
  // Precompute CPU A8 reference matching FORMAT.md §9.2
  std::vector<int8_t> h_xi8_ref(static_cast<size_t>(R_max) * K);
  std::vector<float> h_xs_ref(R_max);
  std::vector<int32_t> h_xsum_ref(R_max, 0);
  for (int r = 0; r < R_max; ++r) {
    float am = 1e-8f;
    for (int c = 0; c < K; ++c) am = std::max(am, std::fabs(h_xrot_ref[static_cast<size_t>(r) * K + c]));
    const float inv_s = 127.0f / am;
    h_xs_ref[r] = am / 127.0f;
    int32_t sm = 0;
    for (int c = 0; c < K; ++c) {
      const int q = std::clamp(static_cast<int>(std::nearbyint(h_xrot_ref[static_cast<size_t>(r) * K + c] * inv_s)), -127, 127);
      h_xi8_ref[static_cast<size_t>(r) * K + c] = static_cast<int8_t>(q);
      sm += q;
    }
    h_xsum_ref[r] = sm;
  }

  for (int ci = kCodeT2; ci <= kCodeT6; ++ci) {
    const auto* cs = vx::fitq::code_spec(static_cast<vx::fitq::CodeType>(ci));
    const int n_tiles = (M / 16) * (K / 16);
    std::vector<uint32_t> h_streams(static_cast<size_t>(n_tiles) * cs->W);
    for (auto& w : h_streams) w = next_u32(rng);
    std::vector<uint16_t> h_srow(M);
    for (int r = 0; r < M; ++r) h_srow[r] = f32_to_f16(0.25f + 0.01f * (r % 17));
    const float unit = 0.02f;

    // CPU reference decoded rotated weight matrix
    std::vector<float> w_rot(static_cast<size_t>(M) * K);
    std::vector<uint8_t> q_tiles(static_cast<size_t>(n_tiles) * 256);
    vx::fitq::decode_rings(h_streams.data(), static_cast<size_t>(n_tiles), 256, cs->code, q_tiles.data());
    for (int tr = 0; tr < M / 16; ++tr) {
      for (int tc = 0; tc < K / 16; ++tc) {
        const uint8_t* qt = q_tiles.data() + (tr * (K / 16) + tc) * 256;
        for (int lr = 0; lr < 16; ++lr) {
          const int row = tr * 16 + lr;
          const float sr = vx::fitq::f16_bits_to_f32(h_srow[row]);
          for (int lc = 0; lc < 16; ++lc) {
            w_rot[static_cast<size_t>(row) * K + tc * 16 + lc] =
                ((static_cast<float>(qt[lr * 16 + lc]) - cs->centre) * unit) * sr;
          }
        }
      }
    }

    uint32_t* d_streams = nullptr;
    uint16_t* d_srow = nullptr;
    VX_CK_ALLOC(cudaMalloc(&d_streams, h_streams.size() * 4));
    VX_CK_ALLOC(cudaMalloc(&d_srow, h_srow.size() * 2));
    VX_CK(cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_srow, h_srow.data(), h_srow.size() * 2, cudaMemcpyHostToDevice));

    for (int test_r : {3, 17}) {
      // Exact FP32 check
      launch_m5_fitq1_rot_f32(d_x, d_sin, test_r, K, rot_in, false, 0.0f, d_xrot, nullptr);
      launch_m5_fitq1_packed_linear(static_cast<uint8_t>(ci), d_streams, d_srow, d_sout,
                                    unit, cs->c256, rot_out, nullptr, nullptr, nullptr, d_xrot,
                                    test_r, M, K, M, false, true, true, d_y, d_ytmp, nullptr);
      VX_CK(cudaDeviceSynchronize());
      std::vector<float> h_y_exact(static_cast<size_t>(test_r) * M);
      VX_CK(cudaMemcpy(h_y_exact.data(), d_y, h_y_exact.size() * 4, cudaMemcpyDeviceToHost));

      std::vector<float> y_tilde_ref(static_cast<size_t>(test_r) * M, 0.0f);
      for (int r = 0; r < test_r; ++r) {
        for (int o = 0; o < M; ++o) {
          double s = 0.0;
          for (int k = 0; k < K; ++k) {
            s += static_cast<double>(w_rot[static_cast<size_t>(o) * K + k]) *
                 static_cast<double>(h_xrot_ref[static_cast<size_t>(r) * K + k]);
          }
          y_tilde_ref[static_cast<size_t>(r) * M + o] = static_cast<float>(s);
        }
      }
      const auto y_ref = cpu_inv_rot_y(y_tilde_ref, test_r, M, h_sout, rot_out);
      double max_exact = 0.0;
      for (size_t i = 0; i < y_ref.size(); ++i) {
        max_exact = std::max(max_exact, std::fabs(static_cast<double>(h_y_exact[i]) - static_cast<double>(y_ref[i])));
      }

      // Fast A8 check (dp4a for R=3, IMMA m16n8k32 for R=17)
      launch_m5_fitq1_rot_a8(d_x, d_sin, test_r, K, rot_in, false, 0.0f, d_xi8, d_xs, d_xsum, d_xrot, nullptr);
      launch_m5_fitq1_packed_linear(static_cast<uint8_t>(ci), d_streams, d_srow, d_sout,
                                    unit, cs->c256, rot_out, d_xi8, d_xs, d_xsum, nullptr,
                                    test_r, M, K, M, false, false, false, d_y, d_ytmp, nullptr);
      VX_CK(cudaDeviceSynchronize());
      std::vector<float> h_y_a8(static_cast<size_t>(test_r) * M);
      VX_CK(cudaMemcpy(h_y_a8.data(), d_y, h_y_a8.size() * 4, cudaMemcpyDeviceToHost));

      // Compare against CPU A8 integer formula (§9.3)
      std::vector<float> y_a8_tilde_ref(static_cast<size_t>(test_r) * M, 0.0f);
      for (int r = 0; r < test_r; ++r) {
        for (int o = 0; o < M; ++o) {
          int64_t acc = 0;
          const int tr = o / 16, lr = o % 16;
          for (int tc = 0; tc < K / 16; ++tc) {
            const uint8_t* qt = q_tiles.data() + (tr * (K / 16) + tc) * 256 + lr * 16;
            for (int lc = 0; lc < 16; ++lc) {
              acc += static_cast<int64_t>(qt[lc]) *
                     static_cast<int64_t>(h_xi8_ref[static_cast<size_t>(r) * K + tc * 16 + lc]);
            }
          }
          const int64_t ctd = 256LL * acc - static_cast<int64_t>(cs->c256) * h_xsum_ref[r];
          y_a8_tilde_ref[static_cast<size_t>(r) * M + o] =
              static_cast<float>(ctd) * (1.0f / 256.0f) * h_xs_ref[r] * unit * vx::fitq::f16_bits_to_f32(h_srow[o]);
        }
      }
      const auto y_a8_ref = cpu_inv_rot_y(y_a8_tilde_ref, test_r, M, h_sout, rot_out);
      double max_a8 = 0.0;
      for (size_t i = 0; i < y_a8_ref.size(); ++i) {
        max_a8 = std::max(max_a8, std::fabs(static_cast<double>(h_y_a8[i]) - static_cast<double>(y_a8_ref[i])));
      }

      const bool ok = (max_exact < 2e-3) && (max_a8 < 5e-3);
      if (!ok) ++fails;
      std::printf("  fitq1 %-4s R=%2d (%s): exact_err=%.3e a8_err=%.3e [%s]\n",
                  cs->name, test_r, test_r >= 8 ? "IMMA" : "dp4a", max_exact, max_a8, ok ? "PASS" : "FAIL");
    }
    if (ci == kCodeT2) {
      // Verify fused split2 output (exact FP32 + dp4a R=3 + IMMA R=17) bit-identically matches single output!
      float *d_y1 = nullptr, *d_y2 = nullptr;
      const int split_m = 128;
      VX_CK_ALLOC(cudaMalloc(&d_y1, static_cast<size_t>(R_max) * split_m * 4));
      VX_CK_ALLOC(cudaMalloc(&d_y2, static_cast<size_t>(R_max) * (M - split_m) * 4));
      for (int test_r : {3, 17}) {
        launch_m5_fitq1_rot_a8(d_x, d_sin, test_r, K, rot_in, false, 0.0f, d_xi8, d_xs, d_xsum, d_xrot, nullptr);
        launch_m5_fitq1_packed_linear(static_cast<uint8_t>(ci), d_streams, d_srow, d_sout,
                                      unit, cs->c256, rot_out, d_xi8, d_xs, d_xsum, nullptr,
                                      test_r, M, K, M, false, false, false, d_y, d_ytmp, nullptr);
        launch_m5_fitq1_packed_linear_split2(static_cast<uint8_t>(ci), d_streams, d_srow, d_sout,
                                             unit, cs->c256, rot_out, d_xi8, d_xs, d_xsum, nullptr,
                                             test_r, split_m, M, K, d_y1, split_m, d_y2, M - split_m,
                                             false, false, nullptr);
        VX_CK(cudaDeviceSynchronize());
        std::vector<float> hy(static_cast<size_t>(test_r) * M);
        std::vector<float> hy1(static_cast<size_t>(test_r) * split_m);
        std::vector<float> hy2(static_cast<size_t>(test_r) * (M - split_m));
        VX_CK(cudaMemcpy(hy.data(), d_y, hy.size() * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(hy1.data(), d_y1, hy1.size() * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(hy2.data(), d_y2, hy2.size() * 4, cudaMemcpyDeviceToHost));
        double max_sp = 0.0;
        for (int r = 0; r < test_r; ++r) {
          for (int c = 0; c < split_m; ++c)
            max_sp = std::max(max_sp, std::fabs(static_cast<double>(hy[static_cast<size_t>(r) * M + c]) -
                                                static_cast<double>(hy1[static_cast<size_t>(r) * split_m + c])));
          for (int c = split_m; c < M; ++c)
            max_sp = std::max(max_sp, std::fabs(static_cast<double>(hy[static_cast<size_t>(r) * M + c]) -
                                                static_cast<double>(hy2[static_cast<size_t>(r) * (M - split_m) + (c - split_m)])));
        }
        const bool ok_sp = (max_sp == 0.0);
        if (!ok_sp) ++fails;
        std::printf("  fitq1 t2 split2 R=%2d: max_diff=%.3e [%s]\n", test_r, max_sp, ok_sp ? "PASS" : "FAIL");
      }
      cudaFree(d_y1);
      cudaFree(d_y2);
    }
    cudaFree(d_streams);
    cudaFree(d_srow);
  }

  // 2. Test Plain8 (dp4a + IMMA + Fused Masked LM Argmax)
  {
    std::vector<uint8_t> h_u8(static_cast<size_t>(M) * K);
    for (uint8_t& b : h_u8) b = static_cast<uint8_t>(next_u32(rng) & 0xFFu);
    std::vector<uint16_t> h_srow(M);
    for (int r = 0; r < M; ++r) h_srow[r] = f32_to_f16(0.01f * (1 + (r % 19)));
    uint8_t* d_u8 = nullptr;
    uint16_t* d_srow = nullptr;
    VX_CK_ALLOC(cudaMalloc(&d_u8, h_u8.size()));
    VX_CK_ALLOC(cudaMalloc(&d_srow, h_srow.size() * 2));
    VX_CK(cudaMemcpy(d_u8, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_srow, h_srow.data(), h_srow.size() * 2, cudaMemcpyHostToDevice));

    launch_m5_fitq1_rot_a8(d_x, d_sin, 17, K, rot_in, false, 0.0f, d_xi8, d_xs, d_xsum, d_xrot, nullptr);
    launch_m5_fitq1_plain8_linear(d_u8, d_srow, d_sout, rot_out, d_xi8, d_xs, d_xsum, nullptr,
                                  17, M, K, M, false, false, false, d_y, d_ytmp, nullptr);
    VX_CK(cudaDeviceSynchronize());
    std::vector<float> h_y_p8(17 * M);
    VX_CK(cudaMemcpy(h_y_p8.data(), d_y, h_y_p8.size() * 4, cudaMemcpyDeviceToHost));

    std::vector<float> yt_ref(17 * M);
    for (int r = 0; r < 17; ++r) {
      for (int o = 0; o < M; ++o) {
        int64_t acc = 0;
        for (int k = 0; k < K; ++k) {
          acc += static_cast<int64_t>(h_u8[static_cast<size_t>(o) * K + k]) *
                 static_cast<int64_t>(h_xi8_ref[static_cast<size_t>(r) * K + k]);
        }
        yt_ref[static_cast<size_t>(r) * M + o] =
            static_cast<float>(acc - 128LL * h_xsum_ref[r]) * h_xs_ref[r] * vx::fitq::f16_bits_to_f32(h_srow[o]);
      }
    }
    const auto y_p8_ref = cpu_inv_rot_y(yt_ref, 17, M, h_sout, rot_out);
    double max_p8 = 0.0;
    for (size_t i = 0; i < y_p8_ref.size(); ++i) {
      max_p8 = std::max(max_p8, std::fabs(static_cast<double>(h_y_p8[i]) - static_cast<double>(y_p8_ref[i])));
    }

    // Fused LM argmax (rot_out=1) check across all 3 zero-spill template specializations (R=1, 4, 9)
    float *d_bv = nullptr, *d_mv = nullptr;
    int32_t *d_bi = nullptr, *d_mi = nullptr;
    VX_CK_ALLOC(cudaMalloc(&d_bv, 16 * 1024 * 4));
    VX_CK_ALLOC(cudaMalloc(&d_bi, 16 * 1024 * 4));
    VX_CK_ALLOC(cudaMalloc(&d_mv, 16 * 4));
    VX_CK_ALLOC(cudaMalloc(&d_mi, 16 * 4));
    bool am_ok = true;
    for (int R_lm : {1, 4, 6, 9}) {
      const bool launched = launch_m5_fitq1_plain8_lm_argmax(
          d_u8, d_srow, d_xi8, d_xs, d_xsum, nullptr, R_lm, M, 1000, K, false,
          d_bv, d_bi, d_mv, d_mi, nullptr);
      VX_CK(cudaDeviceSynchronize());
      int32_t h_mi[16] = {};
      VX_CK(cudaMemcpy(h_mi, d_mi, static_cast<size_t>(R_lm) * sizeof(int32_t), cudaMemcpyDeviceToHost));
      if (!launched) am_ok = false;
      for (int r = 0; r < R_lm; ++r) {
        float bv = -1e38f;
        int32_t bi = -1;
        for (int o = 0; o < M; ++o) {
          const float lv = yt_ref[static_cast<size_t>(r) * M + o];
          if (bi < 0 || lv > bv || (lv == bv && (1000 + o) < bi)) {
            bv = lv;
            bi = 1000 + o;
          }
        }
        if (h_mi[r] != bi) am_ok = false;
      }
    }
    const bool ok = (max_p8 < 5e-3) && am_ok;
    if (!ok) ++fails;
    std::printf("  fitq1 plain8 R=17 (IMMA) + LM-argmax(R=1/4/6/9): err=%.3e argmax=%s [%s]\n",
                max_p8, am_ok ? "MATCH" : "MISMATCH", ok ? "PASS" : "FAIL");

    // Plain8 split2 + CPU int64 reference match check across all dp4a<1/4/8/12> and IMMA (R=17) paths
    const int sp_m = 128;
    const int m2 = M - sp_m;
    float *d_p1 = nullptr, *d_p2 = nullptr;
    VX_CK_ALLOC(cudaMalloc(&d_p1, static_cast<size_t>(140 * sp_m) * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&d_p2, static_cast<size_t>(140 * m2) * sizeof(float)));
    for (int R_sp : {1, 3, 4, 6, 8, 10, 12, 17}) {
      for (bool ex_m : {false, true}) {
        if (ex_m && R_sp != 4) continue;
        if (ex_m) {
          launch_m5_fitq1_rot_f32(d_x, d_sin, R_sp, K, rot_in, false, 0.0f, d_xrot, nullptr);
        } else {
          launch_m5_fitq1_rot_a8(d_x, d_sin, R_sp, K, rot_in, false, 0.0f, d_xi8, d_xs, d_xsum, d_xrot, nullptr);
        }
        launch_m5_fitq1_plain8_linear(d_u8, d_srow, d_sout, rot_out, d_xi8, d_xs, d_xsum, ex_m ? d_xrot : nullptr,
                                      R_sp, M, K, M, false, ex_m, ex_m, d_y, d_ytmp, nullptr);
        launch_m5_fitq1_plain8_linear_split2(d_u8, d_srow, d_sout, rot_out, d_xi8, d_xs, d_xsum,
                                             ex_m ? d_xrot : nullptr,
                                             R_sp, sp_m, M, K, d_p1, sp_m, d_p2, m2, ex_m, ex_m, nullptr);
        VX_CK(cudaDeviceSynchronize());
        std::vector<float> h_full(static_cast<size_t>(R_sp * M));
        std::vector<float> h_p1(static_cast<size_t>(R_sp * sp_m)), h_p2(static_cast<size_t>(R_sp * m2));
        VX_CK(cudaMemcpy(h_full.data(), d_y, h_full.size() * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(h_p1.data(), d_p1, h_p1.size() * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(h_p2.data(), d_p2, h_p2.size() * 4, cudaMemcpyDeviceToHost));
        double sp_err = 0.0;
        double ref_err = 0.0;
        int bit_diffs = 0;
        for (int r = 0; r < R_sp; ++r) {
          for (int o = 0; o < sp_m; ++o) {
            const float a = h_full[r * M + o];
            const float b = h_p1[r * sp_m + o];
            sp_err = std::max(sp_err, std::fabs(double(a) - double(b)));
            if (!ex_m) ref_err = std::max(ref_err, std::fabs(double(a) - double(y_p8_ref[r * M + o])));
            if (std::memcmp(&a, &b, sizeof(float)) != 0) ++bit_diffs;
          }
          for (int o = 0; o < m2; ++o) {
            const float a = h_full[r * M + sp_m + o];
            const float b = h_p2[r * m2 + o];
            sp_err = std::max(sp_err, std::fabs(double(a) - double(b)));
            if (!ex_m) ref_err = std::max(ref_err, std::fabs(double(a) - double(y_p8_ref[r * M + sp_m + o])));
            if (std::memcmp(&a, &b, sizeof(float)) != 0) ++bit_diffs;
          }
        }
        const bool ok_sp = (bit_diffs == 0) && (ex_m || ref_err < 5e-3);
        if (!ok_sp) ++fails;
        std::printf("  fitq1 plain8 split2 R=%2d (%s): ref_err=%.3e sp_diff=%.3e bit_diffs=%d [%s]\n",
                    R_sp, ex_m ? "exact" : "a8", ref_err, sp_err, bit_diffs, ok_sp ? "PASS" : "FAIL");
      }
    }
    // Verify coalesced dp4a<4/8/12> (R=3,6,10), IMMA (R=17), Tiled 64x128x32 IMMA (R=37) & cp.async 128x128x64 IMMA (R=135) vs det_mode + split2!
    for (int R_ti : {3, 6, 10, 17, 37, 135}) {
      std::vector<float> h_x37(static_cast<size_t>(R_ti * K));
      for (float& v : h_x37) v = (static_cast<float>(next_u32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 1.5f;
      float *d_x37 = nullptr, *d_xs37 = nullptr, *d_y37_t = nullptr, *d_y37_ref = nullptr, *d_yt37 = nullptr;
      int8_t* d_xi8_37 = nullptr;
      int32_t* d_xsum37 = nullptr;
      VX_CK_ALLOC(cudaMalloc(&d_x37, h_x37.size() * 4));
      VX_CK_ALLOC(cudaMalloc(&d_xi8_37, h_x37.size()));
      VX_CK_ALLOC(cudaMalloc(&d_xs37, static_cast<size_t>(R_ti) * 4));
      VX_CK_ALLOC(cudaMalloc(&d_xsum37, static_cast<size_t>(R_ti) * 4));
      VX_CK_ALLOC(cudaMalloc(&d_y37_t, static_cast<size_t>(R_ti * M) * 4));
      VX_CK_ALLOC(cudaMalloc(&d_y37_ref, static_cast<size_t>(R_ti * M) * 4));
      VX_CK_ALLOC(cudaMalloc(&d_yt37, static_cast<size_t>(R_ti * M) * 4));
      VX_CK(cudaMemcpy(d_x37, h_x37.data(), h_x37.size() * 4, cudaMemcpyHostToDevice));
      launch_m5_fitq1_rot_a8(d_x37, d_sin, R_ti, K, rot_in, false, 0.0f, d_xi8_37, d_xs37, d_xsum37, nullptr, nullptr);
      // det_mode=false -> dp4a<4/8/12> (R<=12) or IMMA/tiled/cp.async (R>=13); det_mode=true -> dp4a reference
      launch_m5_fitq1_plain8_linear(d_u8, d_srow, d_sout, rot_out, d_xi8_37, d_xs37, d_xsum37, nullptr,
                                    R_ti, M, K, M, false, false, false, d_y37_t, d_yt37, nullptr);
      launch_m5_fitq1_plain8_linear(d_u8, d_srow, d_sout, rot_out, d_xi8_37, d_xs37, d_xsum37, nullptr,
                                    R_ti, M, K, M, false, false, true, d_y37_ref, d_yt37, nullptr);
      launch_m5_fitq1_plain8_linear_split2(d_u8, d_srow, d_sout, rot_out, d_xi8_37, d_xs37, d_xsum37, nullptr,
                                           R_ti, sp_m, M, K, d_p1, sp_m, d_p2, m2, false, false, nullptr);
      VX_CK(cudaDeviceSynchronize());
      std::vector<float> h_t(static_cast<size_t>(R_ti * M)), h_r(static_cast<size_t>(R_ti * M));
      std::vector<float> h_p1(static_cast<size_t>(R_ti * sp_m)), h_p2(static_cast<size_t>(R_ti * m2));
      VX_CK(cudaMemcpy(h_t.data(), d_y37_t, h_t.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(h_r.data(), d_y37_ref, h_r.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(h_p1.data(), d_p1, h_p1.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(h_p2.data(), d_p2, h_p2.size() * 4, cudaMemcpyDeviceToHost));
      int bd_ref = 0, bd_sp = 0;
      double err_ref = 0.0;
      for (int r = 0; r < R_ti; ++r) {
        for (int o = 0; o < M; ++o) {
          const float a = h_t[r * M + o], b = h_r[r * M + o];
          err_ref = std::max(err_ref, std::fabs(double(a) - double(b)));
          if (std::memcmp(&a, &b, sizeof(float)) != 0) ++bd_ref;
          const float spv = (o < sp_m) ? h_p1[r * sp_m + o] : h_p2[r * m2 + (o - sp_m)];
          if (std::memcmp(&a, &spv, sizeof(float)) != 0) ++bd_sp;
        }
      }
      const bool ok_ti = (bd_ref == 0 && bd_sp == 0);
      if (!ok_ti) ++fails;
      std::printf("  fitq1 plain8 %s R=%3d: err=%.3e bit_diffs=%d split2_diffs=%d [%s]\n",
                  (R_ti <= 4) ? "dp4a-r4" : ((R_ti <= 8) ? "dp4a-r8" : ((R_ti <= 12) ? "dp4a-r12" : ((R_ti < 32) ? "imma-r16" : ((R_ti >= 64) ? "cpasync-128x128" : "tiled-64x128")))),
                  R_ti, err_ref, bd_ref, bd_sp,
                  ok_ti ? "PASS" : "FAIL");
      cudaFree(d_x37); cudaFree(d_xi8_37); cudaFree(d_xs37); cudaFree(d_xsum37);
      cudaFree(d_y37_t); cudaFree(d_y37_ref); cudaFree(d_yt37);
    }

    // Verify 4-warp-per-row Split-K plain8 R=1 decode kernel (Flash-422B M=512 K=5632 & M=1536 K=5632) is bit-exact!
    {
      const int M_s = 512, K_s = 5632, sp_s = 256;
      std::vector<uint8_t> h_u8s(static_cast<size_t>(M_s) * K_s);
      for (auto& b : h_u8s) b = static_cast<uint8_t>(next_u32(rng) & 0xFFu);
      std::vector<uint16_t> h_srs(static_cast<size_t>(M_s));
      for (auto& h : h_srs) h = static_cast<uint16_t>(0x3400u + (next_u32(rng) & 0x03FFu));
      std::vector<int8_t> h_xs8(static_cast<size_t>(K_s));
      int32_t xsum_s = 0;
      for (auto& v : h_xs8) {
        v = static_cast<int8_t>((static_cast<int>(next_u32(rng) % 255u)) - 127);
        xsum_s += v;
      }
      const float xsc_s = 0.025f;
      uint8_t* d_u8s = nullptr;
      uint16_t* d_srs = nullptr;
      int8_t* d_xs8 = nullptr;
      float *d_xsc_s = nullptr, *d_yf = nullptr, *d_yr = nullptr, *d_yp1 = nullptr, *d_yp2 = nullptr;
      int32_t* d_xsum_s = nullptr;
      VX_CK_ALLOC(cudaMalloc(&d_u8s, h_u8s.size()));
      VX_CK_ALLOC(cudaMalloc(&d_srs, h_srs.size() * 2));
      VX_CK_ALLOC(cudaMalloc(&d_xs8, h_xs8.size()));
      VX_CK_ALLOC(cudaMalloc(&d_xsc_s, 4));
      VX_CK_ALLOC(cudaMalloc(&d_xsum_s, 4));
      VX_CK_ALLOC(cudaMalloc(&d_yf, static_cast<size_t>(M_s) * 4));
      VX_CK_ALLOC(cudaMalloc(&d_yr, static_cast<size_t>(M_s) * 4));
      VX_CK_ALLOC(cudaMalloc(&d_yp1, static_cast<size_t>(sp_s) * 4));
      VX_CK_ALLOC(cudaMalloc(&d_yp2, static_cast<size_t>(M_s - sp_s) * 4));
      VX_CK(cudaMemcpy(d_u8s, h_u8s.data(), h_u8s.size(), cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_srs, h_srs.data(), h_srs.size() * 2, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_xs8, h_xs8.data(), h_xs8.size(), cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_xsc_s, &xsc_s, 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_xsum_s, &xsum_s, 4, cudaMemcpyHostToDevice));
      launch_m5_fitq1_plain8_linear(d_u8s, d_srs, nullptr, 1, d_xs8, d_xsc_s, d_xsum_s, nullptr,
                                    1, M_s, K_s, M_s, false, false, false, d_yf, nullptr, nullptr);
      launch_m5_fitq1_plain8_linear(d_u8s, d_srs, nullptr, 1, d_xs8, d_xsc_s, d_xsum_s, nullptr,
                                    1, M_s, K_s, M_s, false, false, true, d_yr, nullptr, nullptr);
      launch_m5_fitq1_plain8_linear_split2(d_u8s, d_srs, nullptr, 1, d_xs8, d_xsc_s, d_xsum_s, nullptr,
                                           1, sp_s, M_s, K_s, d_yp1, sp_s, d_yp2, M_s - sp_s, false, false, nullptr);
      VX_CK(cudaDeviceSynchronize());
      std::vector<float> hyf(M_s), hyr(M_s), hyp1(sp_s), hyp2(M_s - sp_s);
      VX_CK(cudaMemcpy(hyf.data(), d_yf, hyf.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hyr.data(), d_yr, hyr.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hyp1.data(), d_yp1, hyp1.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hyp2.data(), d_yp2, hyp2.size() * 4, cudaMemcpyDeviceToHost));
      int bd_s = 0, bd_sp2 = 0;
      for (int o = 0; o < M_s; ++o) {
        if (std::memcmp(&hyf[o], &hyr[o], 4) != 0) ++bd_s;
        const float spv = (o < sp_s) ? hyp1[o] : hyp2[o - sp_s];
        if (std::memcmp(&hyf[o], &spv, 4) != 0) ++bd_sp2;
      }
      const bool ok_s4 = (bd_s == 0 && bd_sp2 == 0);
      if (!ok_s4) ++fails;
      std::printf("  fitq1 plain8 dp4a-r1-split4 (M=%d K=%d): bit_diffs=%d split2_diffs=%d [%s]\n",
                  M_s, K_s, bd_s, bd_sp2, ok_s4 ? "PASS" : "FAIL");
      cudaFree(d_u8s); cudaFree(d_srs); cudaFree(d_xs8); cudaFree(d_xsc_s); cudaFree(d_xsum_s);
      cudaFree(d_yf); cudaFree(d_yr); cudaFree(d_yp1); cudaFree(d_yp2);
    }

    // Verify Draft-Only Group-32 Q4 Shortlist LM Head (build + argmax + logits + mask + V_draft=0)
    {
      const int V_dr = 96;
      std::vector<int32_t> h_dids(static_cast<size_t>(V_dr));
      for (int i = 0; i < V_dr; ++i) h_dids[static_cast<size_t>(i)] = 1000 + i * 2;
      int32_t* d_dids = nullptr;
      uint8_t* d_q4 = nullptr;
      uint16_t* d_sblk = nullptr;
      float* d_qlg = nullptr;
      VX_CK_ALLOC(cudaMalloc(&d_dids, static_cast<size_t>(V_dr) * 4));
      VX_CK_ALLOC(cudaMalloc(&d_q4, static_cast<size_t>(V_dr) * (K >> 1)));
      VX_CK_ALLOC(cudaMalloc(&d_sblk, static_cast<size_t>(V_dr) * (K >> 5) * 2));
      VX_CK_ALLOC(cudaMalloc(&d_qlg, static_cast<size_t>(4 * V_dr) * 4));
      VX_CK(cudaMemcpy(d_dids, h_dids.data(), static_cast<size_t>(V_dr) * 4, cudaMemcpyHostToDevice));
      launch_m5_fitq1_build_q4_draft_lm(d_u8, d_srow, d_dids, V_dr, 1000, K, d_q4, d_sblk, nullptr);

      launch_m5_fitq1_rot_a8(d_x, d_sin, 4, K, rot_in, false, 0.0f, d_xi8, d_xs, d_xsum, d_xrot, nullptr);
      bool q4_ok = launch_m5_fitq1_q4_draft_lm_logits(d_q4, d_sblk, d_dids, d_xi8, d_xs, 4, V_dr, K, d_qlg, nullptr);
      q4_ok = q4_ok && launch_m5_fitq1_q4_draft_lm_argmax(d_q4, d_sblk, d_dids, d_xi8, d_xs, 4, V_dr, K,
                                                          d_bv, d_bi, d_mv, d_mi, nullptr);
      VX_CK(cudaDeviceSynchronize());
      std::vector<float> h_qlg(static_cast<size_t>(4 * V_dr));
      std::vector<int32_t> h_qmi(4, -1);
      std::vector<float> h_qmv(4, 0.0f);
      VX_CK(cudaMemcpy(h_qlg.data(), d_qlg, h_qlg.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(h_qmi.data(), d_mi, 16, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(h_qmv.data(), d_mv, 16, cudaMemcpyDeviceToHost));
      for (int r = 0; r < 4; ++r) {
        float bv = -1e38f;
        int32_t bi = -1;
        for (int i = 0; i < V_dr; ++i) {
          const float v = h_qlg[static_cast<size_t>(r) * V_dr + i];
          const int32_t gid = h_dids[static_cast<size_t>(i)];
          if (bi < 0 || v > bv || (v == bv && gid < bi)) { bv = v; bi = gid; }
        }
        if (h_qmi[r] != bi || std::fabs(h_qmv[r] - bv) > 1e-5f) q4_ok = false;
      }
      // Verify clearing a dynamic tail slot (d_ids[row] = -1) completely isolates argmax (no leaked tail token!)
      {
        const int32_t saved_id = h_dids[V_dr - 1];
        const int32_t cleared_id = -1;
        VX_CK(cudaMemcpy(d_dids + (V_dr - 1), &cleared_id, sizeof(int32_t), cudaMemcpyHostToDevice));
        q4_ok = q4_ok && launch_m5_fitq1_q4_draft_lm_argmax(d_q4, d_sblk, d_dids, d_xi8, d_xs, 4, V_dr, K,
                                                            d_bv, d_bi, d_mv, d_mi, nullptr);
        VX_CK(cudaDeviceSynchronize());
        std::vector<int32_t> h_clr(4, -1);
        VX_CK(cudaMemcpy(h_clr.data(), d_mi, 16, cudaMemcpyDeviceToHost));
        for (int r = 0; r < 4; ++r) {
          float bv = -1e38f;
          int32_t bi = -1;
          for (int i = 0; i < V_dr - 1; ++i) {
            const float v = h_qlg[static_cast<size_t>(r) * V_dr + i];
            const int32_t gid = h_dids[static_cast<size_t>(i)];
            if (bi < 0 || v > bv || (v == bv && gid < bi)) { bv = v; bi = gid; }
          }
          if (h_clr[r] != bi || h_clr[r] == saved_id) q4_ok = false;
        }
      }
      // Also verify V_draft == 0 emits -1 cleanly
      q4_ok = q4_ok && launch_m5_fitq1_q4_draft_lm_argmax(nullptr, nullptr, nullptr, d_xi8, d_xs, 1, 0, K,
                                                          d_bv, d_bi, d_mv, d_mi, nullptr);
      VX_CK(cudaDeviceSynchronize());
      int32_t empty_id = 0;
      VX_CK(cudaMemcpy(&empty_id, d_mi, 4, cudaMemcpyDeviceToHost));
      if (empty_id != -1) q4_ok = false;
      if (!q4_ok) ++fails;
      std::printf("  fitq1 Q4 draft LM head (R=4 + logits/argmax parity + empty): [%s]\n", q4_ok ? "PASS" : "FAIL");
      cudaFree(d_dids); cudaFree(d_q4); cudaFree(d_sblk); cudaFree(d_qlg);
    }
    cudaFree(d_p1);
    cudaFree(d_p2);
    cudaFree(d_u8);
    cudaFree(d_srow);
    cudaFree(d_bv);
    cudaFree(d_bi);
    cudaFree(d_mv);
    cudaFree(d_mi);
  }

  // GPU CUDA vs CPU AVX2 End-to-End MoE Parity (mixed t3p5 / t4 / t2 / t5 / t3 experts at R=1, 4, 17)
  {
    constexpr uint8_t ucodes[] = {kCodeT3P5, kCodeT4, kCodeT2, kCodeT5};
    constexpr uint8_t dcodes[] = {kCodeT4, kCodeT3P5, kCodeT4, kCodeT3};
    static_assert(sizeof(ucodes) == sizeof(dcodes), "ucodes and dcodes must have equal expert count");
    constexpr int ne = static_cast<int>(sizeof(ucodes) / sizeof(ucodes[0]));
    static_assert(ne == 4, "0%-residency split test expects 4 experts (indices 0..3)");
    const int D_m = 256, F_m = 512, R_m = 135;
    const float clamp_m = 16.0f;
    struct DevExpBuf {
      std::vector<uint32_t> h_ust, h_dst, h_uso, h_dso, h_dsi;
      std::vector<uint16_t> h_usr, h_dsr;
      uint32_t *d_ust = nullptr, *d_dst = nullptr, *d_uso = nullptr, *d_dso = nullptr, *d_dsi = nullptr;
      uint16_t *d_usr = nullptr, *d_dsr = nullptr;
    };
    std::vector<DevExpBuf> eb(static_cast<size_t>(ne));
    std::vector<Fitq1ExpertDesc> g_up(static_cast<size_t>(ne)), g_dn(static_cast<size_t>(ne));
    std::vector<fitq1_cpu::HostExpertDesc> c_exp(static_cast<size_t>(ne));
    for (int e = 0; e < ne; ++e) {
      const auto* us = vx::fitq::code_spec(static_cast<vx::fitq::CodeType>(ucodes[e]));
      const auto* ds = vx::fitq::code_spec(static_cast<vx::fitq::CodeType>(dcodes[e]));
      auto& b = eb[static_cast<size_t>(e)];
      b.h_ust.resize(static_cast<size_t>((F_m / 16) * (D_m / 16) * us->W));
      b.h_dst.resize(static_cast<size_t>((D_m / 16) * (F_m / 16) * ds->W));
      for (auto& w : b.h_ust) w = next_u32(rng);
      for (auto& w : b.h_dst) w = next_u32(rng);
      b.h_usr.resize(static_cast<size_t>(F_m));
      b.h_dsr.resize(static_cast<size_t>(D_m));
      for (auto& h : b.h_usr) h = static_cast<uint16_t>(0x3400u + (next_u32(rng) & 0x03FFu));
      for (auto& h : b.h_dsr) h = static_cast<uint16_t>(0x3400u + (next_u32(rng) & 0x03FFu));
      b.h_uso.resize(static_cast<size_t>(F_m / 32));
      b.h_dso.resize(static_cast<size_t>(D_m / 32));
      b.h_dsi.resize(static_cast<size_t>(F_m / 32));
      for (auto& w : b.h_uso) w = next_u32(rng);
      for (auto& w : b.h_dso) w = next_u32(rng);
      for (auto& w : b.h_dsi) w = next_u32(rng);

      VX_CK_ALLOC(cudaMalloc(&b.d_ust, b.h_ust.size() * 4));
      VX_CK_ALLOC(cudaMalloc(&b.d_dst, b.h_dst.size() * 4));
      VX_CK_ALLOC(cudaMalloc(&b.d_usr, b.h_usr.size() * 2));
      VX_CK_ALLOC(cudaMalloc(&b.d_dsr, b.h_dsr.size() * 2));
      VX_CK_ALLOC(cudaMalloc(&b.d_uso, b.h_uso.size() * 4));
      VX_CK_ALLOC(cudaMalloc(&b.d_dso, b.h_dso.size() * 4));
      VX_CK_ALLOC(cudaMalloc(&b.d_dsi, b.h_dsi.size() * 4));
      VX_CK(cudaMemcpy(b.d_ust, b.h_ust.data(), b.h_ust.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(b.d_dst, b.h_dst.data(), b.h_dst.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(b.d_usr, b.h_usr.data(), b.h_usr.size() * 2, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(b.d_dsr, b.h_dsr.data(), b.h_dsr.size() * 2, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(b.d_uso, b.h_uso.data(), b.h_uso.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(b.d_dso, b.h_dso.data(), b.h_dso.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(b.d_dsi, b.h_dsi.data(), b.h_dsi.size() * 4, cudaMemcpyHostToDevice));

      g_up[static_cast<size_t>(e)] = {b.d_ust, b.d_usr, b.d_uso, d_sin, 0.05f, us->c256, ucodes[e], {}, 256, 128};
      g_dn[static_cast<size_t>(e)] = {b.d_dst, b.d_dsr, b.d_dso, b.d_dsi, 0.05f, ds->c256, dcodes[e], {}, 512, 128};
      c_exp[static_cast<size_t>(e)] = {
          b.h_ust.data(), b.h_usr.data(), b.h_uso.data(), 0.05f, us->c256, ucodes[e], 128,
          b.h_dst.data(), b.h_dsr.data(), b.h_dso.data(), b.h_dsi.data(), 0.05f, ds->c256, dcodes[e], 512, 128};
    }

    Fitq1ExpertDesc *d_gup = nullptr, *d_gdn = nullptr;
    int32_t *d_st = nullptr, *d_cr = nullptr, *d_esum = nullptr;
    float *d_cw = nullptr, *d_eh = nullptr, *d_esc = nullptr, *d_ctmp = nullptr, *d_zout = nullptr;
    int8_t* d_ei8 = nullptr;
    const int max_c = R_m * ne;
    VX_CK_ALLOC(cudaMalloc(&d_gup, static_cast<size_t>(ne) * sizeof(Fitq1ExpertDesc)));
    VX_CK_ALLOC(cudaMalloc(&d_gdn, static_cast<size_t>(ne) * sizeof(Fitq1ExpertDesc)));
    VX_CK_ALLOC(cudaMalloc(&d_st, static_cast<size_t>(ne + 1) * 4));
    VX_CK_ALLOC(cudaMalloc(&d_cr, static_cast<size_t>(max_c) * 4));
    VX_CK_ALLOC(cudaMalloc(&d_cw, static_cast<size_t>(max_c) * 4));
    VX_CK_ALLOC(cudaMalloc(&d_eh, static_cast<size_t>(max_c * F_m) * 4));
    VX_CK_ALLOC(cudaMalloc(&d_ei8, static_cast<size_t>(max_c * F_m)));
    VX_CK_ALLOC(cudaMalloc(&d_esc, static_cast<size_t>(max_c) * 4));
    VX_CK_ALLOC(cudaMalloc(&d_esum, static_cast<size_t>(max_c) * 4));
    VX_CK_ALLOC(cudaMalloc(&d_ctmp, static_cast<size_t>(max_c * D_m) * 4));
    VX_CK_ALLOC(cudaMalloc(&d_zout, static_cast<size_t>(R_m * D_m) * 4));
    VX_CK(cudaMemcpy(d_gup, g_up.data(), static_cast<size_t>(ne) * sizeof(Fitq1ExpertDesc), cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(d_gdn, g_dn.data(), static_cast<size_t>(ne) * sizeof(Fitq1ExpertDesc), cudaMemcpyHostToDevice));

    std::vector<float> h_xm(static_cast<size_t>(R_m * D_m));
    for (float& v : h_xm) v = (static_cast<float>(next_u32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 1.2f;
    float *d_xm = nullptr, *d_xsm = nullptr, *d_xrotm = nullptr;
    int8_t* d_xi8m = nullptr;
    int32_t* d_xsumm = nullptr;
    VX_CK_ALLOC(cudaMalloc(&d_xm, h_xm.size() * 4));
    VX_CK_ALLOC(cudaMalloc(&d_xrotm, h_xm.size() * 4));
    VX_CK_ALLOC(cudaMalloc(&d_xi8m, h_xm.size()));
    VX_CK_ALLOC(cudaMalloc(&d_xsm, static_cast<size_t>(R_m) * 4));
    VX_CK_ALLOC(cudaMalloc(&d_xsumm, static_cast<size_t>(R_m) * 4));
    VX_CK(cudaMemcpy(d_xm, h_xm.data(), h_xm.size() * 4, cudaMemcpyHostToDevice));

    for (int rt : {1, 4, 17, 135}) {
      launch_m5_fitq1_rot_a8(d_xm, d_sin, rt, D_m, 256, false, 0.0f, d_xi8m, d_xsm, d_xsumm, d_xrotm, nullptr);
      VX_CK(cudaDeviceSynchronize());
      std::vector<int8_t> h_zi8(static_cast<size_t>(rt * D_m));
      std::vector<float> h_zsc(static_cast<size_t>(rt));
      std::vector<int32_t> h_zsu(static_cast<size_t>(rt));
      VX_CK(cudaMemcpy(h_zi8.data(), d_xi8m, h_zi8.size(), cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(h_zsc.data(), d_xsm, h_zsc.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(h_zsu.data(), d_xsumm, h_zsu.size() * 4, cudaMemcpyDeviceToHost));

      std::vector<int32_t> st_v{0}, cr_v;
      std::vector<float> cw_v;
      for (int e = 0; e < ne; ++e) {
        for (int r = 0; r < rt; ++r) {
          cr_v.push_back(r);
          cw_v.push_back(0.4f + 0.2f * static_cast<float>((r + e) & 3));
        }
        st_v.push_back(static_cast<int32_t>(cr_v.size()));
      }
      const int nc = static_cast<int>(cr_v.size());
      VX_CK(cudaMemcpy(d_st, st_v.data(), st_v.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_cr, cr_v.data(), cr_v.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_cw, cw_v.data(), cw_v.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemset(d_zout, 0, static_cast<size_t>(rt * D_m) * 4));

      launch_m5_fitq1_moe_up(ne, nc, D_m, F_m, false, false, rt <= 8, d_gup, d_st, d_cr,
                             d_xi8m, d_xsm, d_xsumm, nullptr, d_eh, nullptr);
      launch_m5_fitq1_moe_rot_a8(d_eh, d_gdn, d_st, ne, nc, F_m, true, clamp_m, d_ei8, d_esc, d_esum, nullptr, nullptr);
      launch_m5_fitq1_moe_down(ne, nc, F_m, D_m, false, false, true, rt <= 8, d_gdn, d_st, d_cr, d_cw,
                               d_ei8, d_esc, d_esum, nullptr, d_ctmp, d_zout, nullptr);
      VX_CK(cudaDeviceSynchronize());

      std::vector<float> h_gpu(static_cast<size_t>(rt * D_m));
      VX_CK(cudaMemcpy(h_gpu.data(), d_zout, h_gpu.size() * 4, cudaMemcpyDeviceToHost));

      std::vector<float> h_cpu(static_cast<size_t>(rt * D_m), 0.0f);
      fitq1_cpu::BatchJob cj{};
      cj.experts = c_exp.data();
      cj.n_experts = ne;
      cj.starts = st_v.data();
      cj.cell_row = cr_v.data();
      cj.cell_w = cw_v.data();
      cj.n_cells = nc;
      cj.z_i8 = h_zi8.data();
      cj.z_scale = h_zsc.data();
      cj.z_sum = h_zsu.data();
      cj.R = rt;
      cj.D_lat = D_m;
      cj.exp_ff = F_m;
      cj.clamp_c = clamp_m;
      cj.z_out = h_cpu.data();
      const auto isa = fitq1_cpu::select_cpu_isa();
      fitq1_cpu::run_batch_sync(cj, isa, 4);

      double max_gc = 0.0;
      for (size_t i = 0; i < h_gpu.size(); ++i) {
        max_gc = std::max(max_gc, std::fabs(static_cast<double>(h_gpu[i]) - static_cast<double>(h_cpu[i])));
      }

      // Also verify GPU cell-out vs CPU cell_out is BIT-FOR-BIT IDENTICAL (0 bit diffs across CUDA & CPU AVX2!),
      // and for R <= 4 verify 0%-residency out-of-order GPU+CPU split (and 100%-CPU split) ordered cell reduction
      // via launch_m5_moe_reduce_cells matches pure-GPU ascending-le reduction with 0 bit diffs!
      float* d_gcell = nullptr;
      VX_CK_ALLOC(cudaMalloc(&d_gcell, static_cast<size_t>(nc * D_m) * sizeof(float)));
      launch_m5_fitq1_moe_down(ne, nc, F_m, D_m, false, false, false, rt <= 8, d_gdn, d_st, d_cr, d_cw,
                               d_ei8, d_esc, d_esum, nullptr, d_ctmp, d_gcell, nullptr);
      VX_CK(cudaDeviceSynchronize());
      std::vector<float> h_gcell(static_cast<size_t>(nc * D_m));
      VX_CK(cudaMemcpy(h_gcell.data(), d_gcell, h_gcell.size() * sizeof(float), cudaMemcpyDeviceToHost));
      std::vector<float> h_ccell(static_cast<size_t>(nc * D_m), 0.0f);
      cj.z_out = nullptr;
      cj.cell_out = h_ccell.data();
      fitq1_cpu::run_batch_sync(cj, isa, 4);
      size_t cell_bdiff = 0;
      for (size_t i = 0; i < h_gcell.size(); ++i) {
        uint32_t ba = 0, bb = 0;
        std::memcpy(&ba, &h_gcell[i], 4);
        std::memcpy(&bb, &h_ccell[i], 4);
        if (ba != bb) ++cell_bdiff;
      }

      size_t split_bdiff = 0;
      if (rt <= 8) {
        // Pure-GPU ascending-le baseline reduction via launch_m5_moe_reduce_cells
        VX_CK(cudaMemset(d_zout, 0, static_cast<size_t>(rt * D_m) * sizeof(float)));
        kern::launch_m5_moe_reduce_cells(d_gcell, d_cr, nc, rt, D_m, d_zout, nullptr);
        VX_CK(cudaDeviceSynchronize());
        std::vector<float> h_ref_ord(static_cast<size_t>(rt * D_m));
        VX_CK(cudaMemcpy(h_ref_ord.data(), d_zout, h_ref_ord.size() * sizeof(float), cudaMemcpyDeviceToHost));

        int32_t* d_ord = nullptr;
        VX_CK_ALLOC(cudaMalloc(&d_ord, static_cast<size_t>(nc) * sizeof(int32_t)));
        // Test 2 splits: (a) 0%-residency non-ascending GPU={3,1} + CPU={2,0}; (b) 100%-CPU={3,1,2,0}
        const std::vector<std::pair<std::vector<int>, std::vector<int>>> splits = {
            {{3, 1}, {2, 0}},
            {{}, {3, 1, 2, 0}},
        };
        for (const auto& sp : splits) {
          const auto& g_les = sp.first;
          const auto& c_les = sp.second;
          std::vector<int32_t> le_base(static_cast<size_t>(ne), -1);
          std::vector<int32_t> comb_crow;
          comb_crow.reserve(static_cast<size_t>(nc));
          int off = 0;

          if (!g_les.empty()) {
            std::vector<Fitq1ExpertDesc> sg_up, sg_dn;
            std::vector<int32_t> sg_st{0}, sg_cr;
            std::vector<float> sg_cw;
            for (int e : g_les) {
              if (e < 0 || e >= ne) fail("fitq1 synthetic split test: invalid GPU expert index");
              sg_up.push_back(g_up[static_cast<size_t>(e)]);
              sg_dn.push_back(g_dn[static_cast<size_t>(e)]);
              le_base[static_cast<size_t>(e)] = off;
              for (int c = st_v[static_cast<size_t>(e)]; c < st_v[static_cast<size_t>(e + 1)]; ++c) {
                sg_cr.push_back(cr_v[static_cast<size_t>(c)]);
                sg_cw.push_back(cw_v[static_cast<size_t>(c)]);
                comb_crow.push_back(cr_v[static_cast<size_t>(c)]);
                ++off;
              }
              sg_st.push_back(static_cast<int32_t>(sg_cr.size()));
            }
            const int g_nc = static_cast<int>(sg_cr.size());
            VX_CK(cudaMemcpy(d_gup, sg_up.data(), sg_up.size() * sizeof(Fitq1ExpertDesc), cudaMemcpyHostToDevice));
            VX_CK(cudaMemcpy(d_gdn, sg_dn.data(), sg_dn.size() * sizeof(Fitq1ExpertDesc), cudaMemcpyHostToDevice));
            VX_CK(cudaMemcpy(d_st, sg_st.data(), sg_st.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            VX_CK(cudaMemcpy(d_cr, sg_cr.data(), sg_cr.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            VX_CK(cudaMemcpy(d_cw, sg_cw.data(), sg_cw.size() * sizeof(float), cudaMemcpyHostToDevice));
            launch_m5_fitq1_moe_up(static_cast<int>(sg_up.size()), g_nc, D_m, F_m, false, false, true,
                                   d_gup, d_st, d_cr, d_xi8m, d_xsm, d_xsumm, nullptr, d_eh, nullptr);
            launch_m5_fitq1_moe_rot_a8(d_eh, d_gdn, d_st, static_cast<int>(sg_dn.size()), g_nc, F_m,
                                       true, clamp_m, d_ei8, d_esc, d_esum, nullptr, nullptr);
            launch_m5_fitq1_moe_down(static_cast<int>(sg_dn.size()), g_nc, F_m, D_m, false, false, false, true,
                                     d_gdn, d_st, d_cr, d_cw, d_ei8, d_esc, d_esum, nullptr, d_ctmp, d_gcell, nullptr);
          }

          if (!c_les.empty()) {
            std::vector<fitq1_cpu::HostExpertDesc> sc_ex;
            std::vector<int32_t> sc_st{0}, sc_cr;
            std::vector<float> sc_cw;
            const int c_off = off;
            for (int e : c_les) {
              if (e < 0 || e >= ne) fail("fitq1 synthetic split test: invalid CPU expert index");
              sc_ex.push_back(c_exp[static_cast<size_t>(e)]);
              le_base[static_cast<size_t>(e)] = off;
              for (int c = st_v[static_cast<size_t>(e)]; c < st_v[static_cast<size_t>(e + 1)]; ++c) {
                sc_cr.push_back(cr_v[static_cast<size_t>(c)]);
                sc_cw.push_back(cw_v[static_cast<size_t>(c)]);
                comb_crow.push_back(cr_v[static_cast<size_t>(c)]);
                ++off;
              }
              sc_st.push_back(static_cast<int32_t>(sc_cr.size()));
            }
            std::vector<float> h_scell(sc_cr.size() * static_cast<size_t>(D_m), 0.0f);
            fitq1_cpu::BatchJob scj = cj;
            scj.experts = sc_ex.data();
            scj.n_experts = static_cast<int>(sc_ex.size());
            scj.starts = sc_st.data();
            scj.cell_row = sc_cr.data();
            scj.cell_w = sc_cw.data();
            scj.n_cells = static_cast<int>(sc_cr.size());
            scj.z_out = nullptr;
            scj.cell_out = h_scell.data();
            fitq1_cpu::run_batch_sync(scj, isa, 4);
            VX_CK(cudaMemcpy(d_gcell + static_cast<size_t>(c_off) * D_m, h_scell.data(),
                             h_scell.size() * sizeof(float), cudaMemcpyHostToDevice));
          }

          std::vector<int32_t> c_ord;
          c_ord.reserve(static_cast<size_t>(off));
          for (int e = 0; e < ne; ++e) {
            const int cnt = st_v[static_cast<size_t>(e + 1)] - st_v[static_cast<size_t>(e)];
            for (int k = 0; k < cnt; ++k) c_ord.push_back(le_base[static_cast<size_t>(e)] + k);
          }
          VX_CK(cudaMemcpy(d_cr, comb_crow.data(), comb_crow.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
          VX_CK(cudaMemcpy(d_ord, c_ord.data(), c_ord.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
          VX_CK(cudaMemset(d_zout, 0, static_cast<size_t>(rt * D_m) * sizeof(float)));
          kern::launch_m5_moe_reduce_cells(d_gcell, d_cr, off, rt, D_m, d_zout, nullptr, nullptr, d_ord);
          VX_CK(cudaDeviceSynchronize());
          std::vector<float> h_split_ord(static_cast<size_t>(rt * D_m));
          VX_CK(cudaMemcpy(h_split_ord.data(), d_zout, h_split_ord.size() * sizeof(float), cudaMemcpyDeviceToHost));
          for (size_t i = 0; i < h_ref_ord.size(); ++i) {
            uint32_t ba = 0, bb = 0;
            std::memcpy(&ba, &h_ref_ord[i], 4);
            std::memcpy(&bb, &h_split_ord[i], 4);
            if (ba != bb) ++split_bdiff;
          }
        }
        // Restore full g_up/g_dn descriptors for subsequent rt iterations
        VX_CK(cudaMemcpy(d_gup, g_up.data(), static_cast<size_t>(ne) * sizeof(Fitq1ExpertDesc), cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(d_gdn, g_dn.data(), static_cast<size_t>(ne) * sizeof(Fitq1ExpertDesc), cudaMemcpyHostToDevice));
        cudaFree(d_ord);
      }
      cudaFree(d_gcell);

      const bool ok_gc = (max_gc < 2e-3) && (cell_bdiff == 0) && (split_bdiff == 0);
      if (!ok_gc) ++fails;
      std::printf("  fitq1 GPU-vs-CPU(%s) MoE R=%3d: max_diff=%.3e cell_bit_diffs=%zu split0_bit_diffs=%zu [%s]\n",
                  fitq1_cpu::cpu_isa_name(isa), rt, max_gc, cell_bdiff, split_bdiff, ok_gc ? "PASS" : "FAIL");
    }

    cudaFree(d_xm); cudaFree(d_xrotm); cudaFree(d_xi8m); cudaFree(d_xsm); cudaFree(d_xsumm);

    for (auto& b : eb) {
      cudaFree(b.d_ust); cudaFree(b.d_dst); cudaFree(b.d_usr); cudaFree(b.d_dsr);
      cudaFree(b.d_uso); cudaFree(b.d_dso); cudaFree(b.d_dsi);
    }
    cudaFree(d_gup); cudaFree(d_gdn); cudaFree(d_st); cudaFree(d_cr); cudaFree(d_cw);
    cudaFree(d_eh); cudaFree(d_ei8); cudaFree(d_esc); cudaFree(d_esum); cudaFree(d_ctmp); cudaFree(d_zout);
  }

  // Verify fast warp-register FWHT-256/512/1024 & 8K SMEM A8 quantization matches exact FP32 rotation bit-for-bit!
  {
    struct RotCase { int R; int K; int b; bool relu2; };
    const RotCase rcases[] = {
        {4, 768, 256, false},
        {4, 3072, 1024, false},
        {4, 4096, 1024, true},
        {4, 5632, 512, false},
        {4, 7168, 512, true},
        {4, 7168, 1024, true},
        {4, 5248, 128, true},
    };
    for (const auto& rc : rcases) {
      std::vector<float> hx(static_cast<size_t>(rc.R * rc.K));
      for (size_t i = 0; i < hx.size(); ++i) {
        hx[i] = (static_cast<float>(next_u32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 3.0f;
      }
      std::vector<uint32_t> hsi(static_cast<size_t>((rc.K + 31) >> 5));
      for (auto& w : hsi) w = next_u32(rng);

      float* dx = nullptr;
      float* dx_ref = nullptr;
      uint32_t* dsi = nullptr;
      int8_t* di8 = nullptr;
      float* dsc = nullptr;
      int32_t* dsu = nullptr;
      VX_CK_ALLOC(cudaMalloc(&dx, hx.size() * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&dx_ref, hx.size() * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&dsi, hsi.size() * sizeof(uint32_t)));
      VX_CK_ALLOC(cudaMalloc(&di8, hx.size()));
      VX_CK_ALLOC(cudaMalloc(&dsc, static_cast<size_t>(rc.R) * sizeof(float)));
      VX_CK_ALLOC(cudaMalloc(&dsu, static_cast<size_t>(rc.R) * sizeof(int32_t)));
      VX_CK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(dsi, hsi.data(), hsi.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

      launch_m5_fitq1_rot_f32(dx, dsi, rc.R, rc.K, rc.b, rc.relu2, 16.0f, dx_ref, nullptr);
      launch_m5_fitq1_rot_a8(dx, dsi, rc.R, rc.K, rc.b, rc.relu2, 16.0f, di8, dsc, dsu, nullptr, nullptr);
      VX_CK(cudaDeviceSynchronize());

      std::vector<float> href(hx.size());
      std::vector<int8_t> hi8(hx.size());
      std::vector<float> hsc(static_cast<size_t>(rc.R));
      std::vector<int32_t> hsu(static_cast<size_t>(rc.R));
      VX_CK(cudaMemcpy(href.data(), dx_ref, href.size() * sizeof(float), cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hi8.data(), di8, hi8.size(), cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hsc.data(), dsc, hsc.size() * sizeof(float), cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hsu.data(), dsu, hsu.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

      size_t q_diffs = 0;
      double max_deq = 0.0;
      for (int r = 0; r < rc.R; ++r) {
        float amax = 0.0f;
        for (int c = 0; c < rc.K; ++c) amax = std::max(amax, std::fabs(href[static_cast<size_t>(r) * rc.K + c]));
        amax = std::max(amax, 1e-8f);
        const float inv_s = 127.0f / amax;
        int32_t rsum = 0;
        for (int c = 0; c < rc.K; ++c) {
          const float rf = href[static_cast<size_t>(r) * rc.K + c];
          const int rq = std::clamp(static_cast<int>(std::nearbyint(rf * inv_s)), -127, 127);
          const int gq = static_cast<int>(hi8[static_cast<size_t>(r) * rc.K + c]);
          if (std::abs(rq - gq) > (rc.relu2 ? 1 : 0)) ++q_diffs;
          rsum += gq;
          max_deq = std::max(max_deq, std::fabs(static_cast<double>(gq) * static_cast<double>(hsc[static_cast<size_t>(r)]) - static_cast<double>(rf)));
        }
        if (rsum != hsu[static_cast<size_t>(r)]) ++q_diffs;
      }
      const bool ok_r = (q_diffs == 0);
      if (!ok_r) ++fails;
      std::printf("  fitq1 fast rot_a8 K=%4d b=%4d relu2=%d: diffs=%zu max_deq=%.3e [%s]\n",
                  rc.K, rc.b, rc.relu2 ? 1 : 0, q_diffs, max_deq, ok_r ? "PASS" : "FAIL");
      cudaFree(dx); cudaFree(dx_ref); cudaFree(dsi); cudaFree(di8); cudaFree(dsc); cudaFree(dsu);
    }
  }

  cudaFree(d_sin);
  cudaFree(d_sout);
  cudaFree(d_x);
  cudaFree(d_xrot);
  cudaFree(d_xi8);
  cudaFree(d_xs);
  cudaFree(d_xsum);
  cudaFree(d_y);
  cudaFree(d_ytmp);
  return fails;
}

}  // namespace vx::mistral5::fitq1
