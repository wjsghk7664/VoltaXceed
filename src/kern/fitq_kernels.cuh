#pragma once
// Volta sm_70+ FITQ 128-element rotated trellis kernels (GGUF types 58-63: FITQ_T2 .. FITQ_T5).
//
// Zero-stack-spill (STACK:0) SMEM-direct 4-step vectorized decoding across all 6 formats:
//   1. Register-only warp-shuffle R_128 = D(s_128) * H_128 forward transform + per-128-block INT8 quantizer
//      (FitqAct128 = 144 B = 4 * sizeof(block_q8_1), zero extra VRAM allocation in hc3::Scratch).
//   2. decode_4steps_smem<FTYPE>: loads 2-5 u32 words ONCE per 16 weights (8x fewer SMEM reads), eliminates
//      modulo/division, hoists block alignment, and turns k_syav/k_fitq0/k_fitq1 into compile-time immediates.
//   3. Batch-invariant dense GEMV kernels (exact rotated FP32 + Default-mode dp4a.u32.s32) supporting
//      multi-segment GemvArgs and EpStore / EpInject / EpCombine fused output stages with 128-bit vector loads.
//   4. Exact rotated FP32 routed-expert kernels (dense2 track: Mode::Exact / Mode::Reproducible / kcheck).
//   5. Grouped dp4a.u32.s32 routed-expert kernels (hc3 track: 2*n_ff split gate/up + fused SiLU*Mul+FWHT128+INT8
//      + down, specialized nc==1 fast path, 128-bit int4 activation loads, streaming ld.global.cs.nc.u32).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "exec/window.h"
#include "kern/deq.cuh"
#include "kern/gemv.cuh"
#include "quant/fitq.h"

namespace vx::kern::fitq_k {

// 128-element rotated INT8 activation block: 144 B == 4 * sizeof(block_q8_1), 16-byte aligned qs[32].
struct alignas(16) FitqAct128 {
  float scale;
  float sum_a;
  uint32_t pad[2];
  int32_t qs[32];
};
static_assert(sizeof(FitqAct128) == 144, "FitqAct128 must match 4 x block_q8_1 (144 bytes)");

inline thread_local int g_fitq_disable_dense_dp4a = 0;

struct ScopedDenseDp4aDisable {
  bool active = false;
  explicit ScopedDenseDp4aDisable(bool disable) : active(disable) {
    if (active) ++g_fitq_disable_dense_dp4a;
  }
  ~ScopedDenseDp4aDisable() {
    if (active) --g_fitq_disable_dense_dp4a;
  }
};

inline bool dense_dp4a_enabled() {
  if (g_fitq_disable_dense_dp4a > 0) return false;
  static const bool flag = [] {
    const char* s = std::getenv("VX_FITQ_DENSE_DP4A");
    return (s && *s) ? (std::atoi(s) != 0) : true;
  }();
  return flag;
}

__device__ __forceinline__ int32_t dp4a_u8s8(uint32_t a_u8, int32_t b_s8, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  int32_t d;
  asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a_u8), "r"(static_cast<uint32_t>(b_s8)), "r"(c));
  return d;
#else
  int32_t acc = c;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int32_t av = static_cast<int32_t>((a_u8 >> (8 * k)) & 0xFFu);
    const int32_t bv = static_cast<int32_t>(static_cast<int8_t>((static_cast<uint32_t>(b_s8) >> (8 * k)) & 0xFFu));
    acc += av * bv;
  }
  return acc;
#endif
}

__device__ __forceinline__ int32_t pack_s8x4(int q0, int q1, int q2, int q3) {
  const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
  return static_cast<int32_t>(u);
}

// 100%-in-register R_128 = D(s_128) * H_128 forward transform across one warp (32 lanes x 4 floats = 128 elems).
__device__ __forceinline__ void fwht128_sign_in_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
  const uint32_t sm = (quant::fitq::sign128_word(lane >> 3) >> ((lane & 7) * 4)) & 0xFu;
  if (sm & 1u) v0 = -v0;
  if (sm & 2u) v1 = -v1;
  if (sm & 4u) v2 = -v2;
  if (sm & 8u) v3 = -v3;

  const float a0 = v0 + v1, a1 = v0 - v1;
  const float a2 = v2 + v3, a3 = v2 - v3;
  v0 = a0 + a2;
  v1 = a1 + a3;
  v2 = a0 - a2;
  v3 = a1 - a3;

#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const bool hi = (lane & mask) != 0;
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
    v0 = hi ? (p0 - v0) : (v0 + p0);
    v1 = hi ? (p1 - v1) : (v1 + p1);
    v2 = hi ? (p2 - v2) : (v2 + p2);
    v3 = hi ? (p3 - v3) : (v3 + p3);
  }
  v0 *= quant::fitq::kInvSqrt128;
  v1 *= quant::fitq::kInvSqrt128;
  v2 *= quant::fitq::kInvSqrt128;
  v3 *= quant::fitq::kInvSqrt128;
}

// Quantize one warp's 128 floats -> FitqAct128 (in-register R_128 + per-128 amax/sum_a, zero SMEM).
__device__ __forceinline__ void quant_act128_in_reg(float v0, float v1, float v2, float v3, int lane, FitqAct128* dst) {
  fwht128_sign_in_reg(v0, v1, v2, v3, lane);
  float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
  const float scale = (mx > 0.0f && isfinite(mx)) ? (mx * (1.0f / 127.0f)) : 0.0f;
  const float inv_s = (mx > 0.0f && isfinite(mx)) ? (127.0f / mx) : 0.0f;
  const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
  const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
  const int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
  const int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
  dst->qs[lane] = pack_s8x4(q0, q1, q2, q3);
  int32_t lsum = q0 + q1 + q2 + q3;
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
  if (lane == 0) {
    dst->scale = scale;
    dst->sum_a = static_cast<float>(lsum);
  }
}

// Evict-first streaming global load for MoE weights (preserves L2 for dense weights & activations).
__device__ __forceinline__ uint32_t wld_cs_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__)
  uint32_t v;
  asm("ld.global.cs.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
#else
  return *p;
#endif
}

// Warp-cooperative coalesced load of nbytes (2-byte aligned) into sm_u32 with zero global over-read.
// STREAM_CS=true uses ld.global.cs.nc.u32 (MoE); STREAM_CS=false uses wld (dense L2-cached).
template <bool STREAM_CS = false>
__device__ __forceinline__ int stage_fitq_bytes_warp(const uint8_t* src, int nbytes, int lane, uint32_t* sm_u32) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  const int lead = static_cast<int>(addr & 3u);
  const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
  const int total = lead + nbytes;
  const int nw_full = total >> 2;
  const int first_full = lead ? 1 : 0;
  if (lead && lane == 0) {
    sm_u32[0] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(src))) << 16;
  }
  for (int i = first_full + lane; i < nw_full; i += 32) {
    sm_u32[i] = STREAM_CS ? wld_cs_u32(s4 + i) : wld(s4 + i);
  }
  if ((total & 2) != 0 && lane == 0) {
    sm_u32[nw_full] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s4 + nw_full)));
  }
  return lead;
}

__device__ __forceinline__ float fitq_smem_d(const uint32_t* sm_u32, int base_w, bool odd) {
  const uint32_t w0 = sm_u32[base_w];
  return f16f(odd ? (w0 >> 16) : (w0 & 0xFFFFu));
}

__device__ __forceinline__ uint32_t fitq_smem_w(const uint32_t* sm_u32, int base_w, bool odd, int i) {
  if (odd) return sm_u32[base_w + 1 + i];
  return __funnelshift_r(sm_u32[base_w + i], sm_u32[base_w + i + 1], 16);
}

// Vectorized 4-step SMEM decoder for steps [4*sub .. 4*sub+3] (sub in 0..7):
// Loads 2-5 u32 words ONCE into registers (8x fewer SMEM ops), zero modulo/div, compile-time k_syav/k_fitq0/k_fitq1.
// Bit-identical to quant::fitq::Traits<FTYPE>::decode_step across all 6 formats!
template <int FTYPE>
__device__ __forceinline__ void decode_4steps_smem(const uint32_t* sm_u32, int base_w, bool odd, int sub, uint32_t (&q)[4]) {
  using namespace quant::fitq;
  if constexpr (FTYPE == T_FITQ_T2) {
    const uint32_t w_prev = fitq_smem_w(sm_u32, base_w, odd, (sub + 7) & 7);
    const uint32_t w_cur = fitq_smem_w(sm_u32, base_w, odd, sub);
    const uint32_t xs[4] = {
        __byte_perm(w_cur, w_prev, 0x6543u),
        __byte_perm(w_cur, w_prev, 0x5432u),
        __byte_perm(w_cur, w_prev, 0x4321u),
        w_cur,
    };
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t r1 = xs[st] * k_syav(st);
      q[st] = (r1 & 0x87878787u) * 0x11u + r1;
    }
  } else if constexpr (FTYPE == T_FITQ_T2P5) {
    const int b_base = (sub == 0) ? 298 : (sub * 40 - 22);
    const int wi0 = b_base >> 5;
    const int bo0 = b_base & 31;
    const int wi1 = (wi0 + 1 == 10) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 10) ? 0 : (wi1 + 1);
    const uint32_t c0 = fitq_smem_w(sm_u32, base_w, odd, wi0);
    const uint32_t c1 = fitq_smem_w(sm_u32, base_w, odd, wi1);
    const uint32_t c2 = fitq_smem_w(sm_u32, base_w, odd, wi2);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const int bit = bo0 + 10 * st;
      uint32_t x;
      if (bit < 32) {
        x = __funnelshift_l(c1, c0, static_cast<unsigned>(bit));
      } else if (bit == 32) {
        x = c1;
      } else {
        x = __funnelshift_l(c2, c1, static_cast<unsigned>(bit - 32));
      }
      const uint32_t r1 = x * k_syav(st);
      q[st] = (r1 & 0x87878787u) * 0x11u + r1;
    }
  } else if constexpr (FTYPE == T_FITQ_T3) {
    const int b_base = (sub == 0) ? 364 : (sub * 48 - 20);
    const int wi0 = b_base >> 5;
    const int wi1 = (wi0 + 1 == 12) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 12) ? 0 : (wi1 + 1);
    const uint32_t c0 = fitq_smem_w(sm_u32, base_w, odd, wi0);
    const uint32_t c1 = fitq_smem_w(sm_u32, base_w, odd, wi1);
    const uint32_t c2 = fitq_smem_w(sm_u32, base_w, odd, wi2);
    uint32_t xs[4];
    if ((sub & 1) == 0) {
      xs[0] = __funnelshift_l(c1, c0, 12u);
      xs[1] = __funnelshift_l(c1, c0, 24u);
      xs[2] = __funnelshift_l(c2, c1, 4u);
      xs[3] = __funnelshift_l(c2, c1, 16u);
    } else {
      xs[0] = __funnelshift_l(c1, c0, 28u);
      xs[1] = __funnelshift_l(c2, c1, 8u);
      xs[2] = __funnelshift_l(c2, c1, 20u);
      xs[3] = c2;
    }
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t r1 = xs[st] * k_syav(st);
      q[st] = (r1 & 0x87878787u) * 0x11u + r1;
    }
  } else if constexpr (FTYPE == T_FITQ_T3P5) {
    const int b_base = (sub == 0) ? 174 : (sub * 24 - 18);
    const int wi0 = b_base >> 5;
    const int bo0 = b_base & 31;
    const int wi1 = (wi0 + 1 == 6) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 6) ? 0 : (wi1 + 1);
    const uint32_t c0 = fitq_smem_w(sm_u32, base_w, odd, wi0);
    const uint32_t c1 = fitq_smem_w(sm_u32, base_w, odd, wi1);
    const uint32_t c2 = fitq_smem_w(sm_u32, base_w, odd, wi2);
    const uint32_t fw = fitq_smem_w(sm_u32, base_w, odd, 6 + sub);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const int bit = bo0 + 6 * st;
      uint32_t x;
      if (bit < 32) {
        x = __funnelshift_l(c1, c0, static_cast<unsigned>(bit));
      } else if (bit == 32) {
        x = c1;
      } else {
        x = __funnelshift_l(c2, c1, static_cast<unsigned>(bit - 32));
      }
      x >>= 8;
      const uint32_t A = x * k_fitq0(st);
      const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
      const uint32_t fv = (fw >> (2 * st)) & 0x03030303u;
      q[st] = cv + (fv << 2);
    }
  } else if constexpr (FTYPE == T_FITQ_T4) {
    const uint32_t w_prev = fitq_smem_w(sm_u32, base_w, odd, (sub + 7) & 7);
    const uint32_t w_cur = fitq_smem_w(sm_u32, base_w, odd, sub);
    const uint32_t fw = fitq_smem_w(sm_u32, base_w, odd, 8 + sub);
    const uint32_t xs[4] = {
        __byte_perm(w_cur, w_prev, 0x6543u),
        __byte_perm(w_cur, w_prev, 0x5432u),
        __byte_perm(w_cur, w_prev, 0x4321u),
        w_cur,
    };
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t A = xs[st] * k_fitq0(st);
      const uint32_t B = xs[st] * k_fitq1(st);
      const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
      const uint32_t fv = (fw >> (2 * st)) & 0x03030303u;
      q[st] = cv + (fv << 2);
    }
  } else {
    // T_FITQ_T5
    const uint32_t w_prev = fitq_smem_w(sm_u32, base_w, odd, (sub + 7) & 7);
    const uint32_t w_cur = fitq_smem_w(sm_u32, base_w, odd, sub);
    const int wf0 = 8 + 3 * (sub >> 1);
    const uint32_t f0 = fitq_smem_w(sm_u32, base_w, odd, wf0 + 0);
    const uint32_t f1 = fitq_smem_w(sm_u32, base_w, odd, wf0 + 1);
    uint32_t fv[4];
    if ((sub & 1) == 0) {
      fv[0] = f0 & 0x07070707u;
      fv[1] = (f0 >> 3) & 0x07070707u;
      fv[2] = f1 & 0x07070707u;
      fv[3] = (f1 >> 3) & 0x07070707u;
    } else {
      const uint32_t f2 = fitq_smem_w(sm_u32, base_w, odd, wf0 + 2);
      fv[0] = f2 & 0x07070707u;
      fv[1] = (f2 >> 3) & 0x07070707u;
      fv[2] = ((f0 >> 6) & 0x03030303u) | ((f1 >> 4) & 0x04040404u);
      fv[3] = ((f1 >> 7) & 0x01010101u) | ((f2 >> 5) & 0x06060606u);
    }
    const uint32_t xs[4] = {
        __byte_perm(w_cur, w_prev, 0x6543u),
        __byte_perm(w_cur, w_prev, 0x5432u),
        __byte_perm(w_cur, w_prev, 0x4321u),
        w_cur,
    };
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t A = xs[st] * k_fitq0(st);
      const uint32_t B = xs[st] * k_fitq1(st);
      const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
      q[st] = (cv << 2) + 7u * fv[st];
    }
  }
}

// ============================================================================================================
// 1. Dense GEMV v2 Kernels (Exact rotated FP32 & Default-mode dp4a.u32.s32, STACK:0, 128-bit vector loads)
// ============================================================================================================

template <int FTYPE, int T, class EP>
__global__ void __launch_bounds__(256, 2)
fitq_gemv2_f32_kernel(const GemvArgs a, const EP ep) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ float sm_x[T][4][128];
  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;

  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < a.total_rows;
  int s = 0, lo = 0;
  if (valid) {
    int rem_o = o;
    while (s + 1 < a.nseg && rem_o >= a.seg[s].rows) rem_o -= a.seg[s++].rows;
    lo = rem_o;
  }
  const int n_act = active_rows(a.hdr, a.rows, T);
  const int nb = a.ncols >> 7;
  const uint8_t* wrow = valid ? (a.seg[s].w + static_cast<int64_t>(lo) * a.seg[s].row_bytes) : a.seg[0].w;

  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.0f;

  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    const int n_jobs = T * rem;
    for (int job = warp; job < n_jobs; job += 8) {
      const int tok = job / rem;
      const int bj = job - tok * rem;
      const int gtok = tok < n_act ? tok : 0;
      const float4 xv = __ldg(reinterpret_cast<const float4*>(
          a.x + static_cast<int64_t>(gtok) * a.ldx + static_cast<int64_t>(b0 + bj) * 128 + lane * 4));
      float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
      fwht128_sign_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_x[tok][bj])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

    const int lead = stage_fitq_bytes_warp<false>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
    __syncwarp();

    float bsum[T];
#pragma unroll
    for (int t = 0; t < T; ++t) bsum[t] = 0.0f;

    if (bi < rem) {
      const int boff = lead + bi * BB;
      const int base_w = boff >> 2;
      const bool odd = (boff & 2) != 0;
      const float d = fitq_smem_d(sm_w[warp], base_w, odd);
      uint32_t q[4];
      decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
      const int t_beg = sub * 4;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const float w0 = static_cast<float>(q[st] & 0xFFu) - Tr::kCentre;
        const float w1 = static_cast<float>((q[st] >> 8) & 0xFFu) - Tr::kCentre;
        const float w2 = static_cast<float>((q[st] >> 16) & 0xFFu) - Tr::kCentre;
        const float w3 = static_cast<float>((q[st] >> 24) & 0xFFu) - Tr::kCentre;
#pragma unroll
        for (int t = 0; t < T; ++t) {
          const float4 xf = reinterpret_cast<const float4*>(sm_x[t][bi])[t_beg + st];
          float p = bsum[t];
          p = fmaf(w0, xf.x, p);
          p = fmaf(w1, xf.y, p);
          p = fmaf(w2, xf.z, p);
          p = fmaf(w3, xf.w, p);
          bsum[t] = p;
        }
      }
#pragma unroll
      for (int t = 0; t < T; ++t) bsum[t] *= d;
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
      float v = bsum[t];
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
      acc[t] += v;
    }
    __syncthreads();
  }

  if (valid && lane == 0) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t < n_act) ep.store(a, s, lo, t, acc[t]);
    }
  }
}

template <int FTYPE, int T, class EP>
__global__ void __launch_bounds__(256, 3)
fitq_gemv2_dp4a_kernel(const GemvArgs a, const EP ep) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ FitqAct128 sm_x[T][4];
  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;

  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < a.total_rows;
  int s = 0, lo = 0;
  if (valid) {
    int rem_o = o;
    while (s + 1 < a.nseg && rem_o >= a.seg[s].rows) rem_o -= a.seg[s++].rows;
    lo = rem_o;
  }
  const int n_act = active_rows(a.hdr, a.rows, T);
  const int nb = a.ncols >> 7;
  const uint8_t* wrow = valid ? (a.seg[s].w + static_cast<int64_t>(lo) * a.seg[s].row_bytes) : a.seg[0].w;

  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.0f;

  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    const int n_jobs = T * rem;
    for (int job = warp; job < n_jobs; job += 8) {
      const int tok = job / rem;
      const int bj = job - tok * rem;
      const int gtok = tok < n_act ? tok : 0;
      const float4 xv = __ldg(reinterpret_cast<const float4*>(
          a.x + static_cast<int64_t>(gtok) * a.ldx + static_cast<int64_t>(b0 + bj) * 128 + lane * 4));
      quant_act128_in_reg(xv.x, xv.y, xv.z, xv.w, lane, &sm_x[tok][bj]);
    }
    __syncthreads();

    const int lead = stage_fitq_bytes_warp<false>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
    __syncwarp();

    float d_val = 0.0f;
    int32_t idot[T];
#pragma unroll
    for (int t = 0; t < T; ++t) idot[t] = 0;

    if (bi < rem) {
      const int boff = lead + bi * BB;
      const int base_w = boff >> 2;
      const bool odd = (boff & 2) != 0;
      d_val = fitq_smem_d(sm_w[warp], base_w, odd);
      uint32_t q[4];
      decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const int4 xq4 = reinterpret_cast<const int4*>(sm_x[t][bi].qs)[sub];
        int32_t isum = 0;
        isum = dp4a_u8s8(q[0], xq4.x, isum);
        isum = dp4a_u8s8(q[1], xq4.y, isum);
        isum = dp4a_u8s8(q[2], xq4.z, isum);
        isum = dp4a_u8s8(q[3], xq4.w, isum);
        idot[t] = isum;
      }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
      int32_t isum = idot[t];
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
      float v = 0.0f;
      if (bi < rem && sub == 0) {
        v = __fmaf_rn(-Tr::kCentre, sm_x[t][bi].sum_a, static_cast<float>(isum)) * (d_val * sm_x[t][bi].scale);
      }
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
      acc[t] += v;
    }
    __syncthreads();
  }

  if (valid && lane == 0) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t < n_act) ep.store(a, s, lo, t, acc[t]);
    }
  }
}

template <int FTYPE, int T, class EP>
inline void launch_fitq_gemv2_t(const GemvArgs& a, cudaStream_t st, const EP& ep) {
  if (a.total_rows <= 0) return;
  const unsigned blocks = static_cast<unsigned>((a.total_rows + 7) / 8);
  if (dense_dp4a_enabled()) {
    fitq_gemv2_dp4a_kernel<FTYPE, T, EP><<<blocks, 256, 0, st>>>(a, ep);
  } else {
    fitq_gemv2_f32_kernel<FTYPE, T, EP><<<blocks, 256, 0, st>>>(a, ep);
  }
}

template <int FTYPE, class EP>
inline void launch_fitq_gemv2(const GemvArgs& a, int T, cudaStream_t st, const EP& ep) {
  switch (T) {
    case 1: launch_fitq_gemv2_t<FTYPE, 1, EP>(a, st, ep); break;
    case 2: launch_fitq_gemv2_t<FTYPE, 2, EP>(a, st, ep); break;
    case 3: launch_fitq_gemv2_t<FTYPE, 3, EP>(a, st, ep); break;
    case 4: launch_fitq_gemv2_t<FTYPE, 4, EP>(a, st, ep); break;
    default: launch_fitq_gemv2_t<FTYPE, 8, EP>(a, st, ep); break;
  }
}

// ============================================================================================================
// 2. Dense2 Exact Rotated FP32 Routed-Expert Kernels (Mode::Exact / Mode::Reproducible / kcheck, STACK:0)
// ============================================================================================================

template <int FTYPE>
__global__ void __launch_bounds__(256, 3)
fitq_expert_gate_up2_kernel(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab_bytes,
                            const float* x, Dims d, float* hbuf) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ float sm_x[4][128];
  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int cell = static_cast<int>(blockIdx.y);
  const int r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int j = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = j < d.ff;
  const int jc = valid ? j : (d.ff - 1);

  const int64_t row_bytes = slab_bytes / d.ff;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(cell_ptr[cell]);
  const uint8_t* wr[2] = {base + static_cast<int64_t>(jc) * row_bytes,
                          base + slab_bytes + static_cast<int64_t>(jc) * row_bytes};
  const float* xr = x + static_cast<int64_t>(r) * d.H;
  const int nb = d.H >> 7;

  float acc[2] = {0.0f, 0.0f};
  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    if (warp < rem) {
      const float4 xv = __ldg(reinterpret_cast<const float4*>(xr + static_cast<int64_t>(b0 + warp) * 128 + lane * 4));
      float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
      fwht128_sign_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_x[warp])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int lead = stage_fitq_bytes_warp<true>(wr[m] + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
      __syncwarp();
      float p = 0.0f;
      if (bi < rem) {
        const int boff = lead + bi * BB;
        const int base_w = boff >> 2;
        const bool odd = (boff & 2) != 0;
        const float sc = fitq_smem_d(sm_w[warp], base_w, odd);
        uint32_t q[4];
        decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
        const int t_beg = sub * 4;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const float4 xf = reinterpret_cast<const float4*>(sm_x[bi])[t_beg + st];
          p = fmaf(static_cast<float>(q[st] & 0xFFu) - Tr::kCentre, xf.x, p);
          p = fmaf(static_cast<float>((q[st] >> 8) & 0xFFu) - Tr::kCentre, xf.y, p);
          p = fmaf(static_cast<float>((q[st] >> 16) & 0xFFu) - Tr::kCentre, xf.z, p);
          p = fmaf(static_cast<float>((q[st] >> 24) & 0xFFu) - Tr::kCentre, xf.w, p);
        }
        p *= sc;
      }
      __syncwarp();
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
      acc[m] += p;
    }
    __syncthreads();
  }

  if (valid && lane == 0) {
    hbuf[static_cast<int64_t>(cell) * d.ff + j] = silu_f(acc[0]) * acc[1];
  }
}

template <int FTYPE>
__global__ void __launch_bounds__(256, 3)
fitq_expert_down2_kernel(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab,
                         int64_t down_row, const float* h, Dims d, float* out) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ float sm_h[4][128];
  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int cell = static_cast<int>(blockIdx.y);
  const int r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < d.H;
  const int oc = valid ? o : (d.H - 1);

  const uint8_t* wrow = reinterpret_cast<const uint8_t*>(cell_ptr[cell]) + 2 * gu_slab + static_cast<int64_t>(oc) * down_row;
  const float* hr = h + static_cast<int64_t>(cell) * d.ff;
  const int nb = d.ff >> 7;

  float acc = 0.0f;
  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    if (warp < rem) {
      const float4 hv = __ldg(reinterpret_cast<const float4*>(hr + static_cast<int64_t>(b0 + warp) * 128 + lane * 4));
      float v0 = hv.x, v1 = hv.y, v2 = hv.z, v3 = hv.w;
      fwht128_sign_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_h[warp])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

    const int lead = stage_fitq_bytes_warp<true>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
    __syncwarp();

    float p = 0.0f;
    if (bi < rem) {
      const int boff = lead + bi * BB;
      const int base_w = boff >> 2;
      const bool odd = (boff & 2) != 0;
      const float sc = fitq_smem_d(sm_w[warp], base_w, odd);
      uint32_t q[4];
      decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
      const int t_beg = sub * 4;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const float4 hf = reinterpret_cast<const float4*>(sm_h[bi])[t_beg + st];
        p = fmaf(static_cast<float>(q[st] & 0xFFu) - Tr::kCentre, hf.x, p);
        p = fmaf(static_cast<float>((q[st] >> 8) & 0xFFu) - Tr::kCentre, hf.y, p);
        p = fmaf(static_cast<float>((q[st] >> 16) & 0xFFu) - Tr::kCentre, hf.z, p);
        p = fmaf(static_cast<float>((q[st] >> 24) & 0xFFu) - Tr::kCentre, hf.w, p);
      }
      p *= sc;
    }
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
    acc += p;
    __syncthreads();
  }

  if (valid && lane == 0) {
    out[static_cast<int64_t>(cell) * d.H + o] = acc;
  }
}

// ============================================================================================================
// 3. HC3 Grouped dp4a.u32.s32 Routed-Expert Kernels (STACK:0, nc==1 fast path, 128-bit int4 loads, ld.cs.nc)
//    Reuses hc3::Scratch::xq and hc3::Scratch::hq directly via FitqAct128 (144 B == 4 * sizeof(block_q8_1)).
// ============================================================================================================

[[maybe_unused]] static __global__ void __launch_bounds__(256)
fitq_hc3_quant_x_kernel(const exec::WindowHeader* hdr, const float* x, int H, int max_rows, FitqAct128* dst) {
  const int n_rows = min(hdr->n_rows, max_rows);
  const int nb = H >> 7;
  const int idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (idx >= n_rows * nb) return;
  const int r = idx / nb;
  const int b = idx - r * nb;
  const int lane = threadIdx.x & 31;
  const float4 xv = __ldg(reinterpret_cast<const float4*>(
      x + static_cast<int64_t>(r) * H + static_cast<int64_t>(b) * 128 + lane * 4));
  quant_act128_in_reg(xv.x, xv.y, xv.z, xv.w, lane, dst + idx);
}

// Grouped gate/up dp4a kernel: flattens 2*n_ff rows (0..n_ff-1 = gate, n_ff..2*n_ff-1 = up) across persistent CTAs.
// Specialized nc==1 fast path cuts register & shuffle work 4x for decode R=1..4; multi-nc reuses decoded q[4] across tokens.
template <int FTYPE, int GRP_NC_MAX = 4>
__global__ void __launch_bounds__(256, 3)
fitq_hc3_gulop_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                      const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_tok,
                      const FitqAct128* __restrict__ xq, int64_t up_off, int64_t gu_row,
                      int n_ff, int n_embd, float* __restrict__ gate_out, float* __restrict__ up_out) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int n_groups = *n_groups_ptr;
  if (n_groups <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int nb = n_embd >> 7;
  const int total_rows = 2 * n_ff;
  const int row_tiles = (total_rows + 7) >> 3;
  const int stride = static_cast<int>(gridDim.x);

  int unit_base = 0;
  for (int g = 0; g < n_groups; ++g) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    for (int ec = e0; ec < e1; ec += GRP_NC_MAX) {
      const int nc = min(GRP_NC_MAX, e1 - ec);
      const int first_rt = ((static_cast<int>(blockIdx.x) - unit_base) % stride + stride) % stride;

      if (nc == 1) {
        const FitqAct128* xq0 = xq + static_cast<int64_t>(ent_tok[ec]) * nb;
        for (int rt = first_rt; rt < row_tiles; rt += stride) {
          const int row = rt * 8 + warp;
          const bool valid = row < total_rows;
          const int rc = valid ? row : (total_rows - 1);
          const bool is_up = rc >= n_ff;
          const int j = is_up ? (rc - n_ff) : rc;
          const uint8_t* w_ptr = base + (is_up ? up_off : 0) + static_cast<int64_t>(j) * gu_row;

          float acc0 = 0.0f;
          for (int b0 = 0; b0 < nb; b0 += 4) {
            const int rem = min(4, nb - b0);
            const int lead = stage_fitq_bytes_warp<true>(w_ptr + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
            __syncwarp();

            float sc = 0.0f;
            int32_t isum = 0;
            const FitqAct128* ax = nullptr;
            if (bi < rem) {
              const int boff = lead + bi * BB;
              const int base_w = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc = fitq_smem_d(sm_w[warp], base_w, odd);
              uint32_t q[4];
              decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
              ax = xq0 + (b0 + bi);
              const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
              isum = dp4a_u8s8(q[0], xq4.x, isum);
              isum = dp4a_u8s8(q[1], xq4.y, isum);
              isum = dp4a_u8s8(q[2], xq4.z, isum);
              isum = dp4a_u8s8(q[3], xq4.w, isum);
            }
            __syncwarp();
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
            float v = 0.0f;
            if (bi < rem && sub == 0) {
              v = __fmaf_rn(-Tr::kCentre, __ldg(&ax->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ax->scale));
            }
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            acc0 += v;
          }
          if (valid && lane == 0) {
            (is_up ? up_out : gate_out)[static_cast<int64_t>(ec) * n_ff + j] = acc0;
          }
        }
      } else {
        int toks[GRP_NC_MAX];
#pragma unroll
        for (int c = 0; c < GRP_NC_MAX; ++c) toks[c] = (c < nc) ? ent_tok[ec + c] : ent_tok[ec];

        for (int rt = first_rt; rt < row_tiles; rt += stride) {
          const int row = rt * 8 + warp;
          const bool valid = row < total_rows;
          const int rc = valid ? row : (total_rows - 1);
          const bool is_up = rc >= n_ff;
          const int j = is_up ? (rc - n_ff) : rc;
          const uint8_t* w_ptr = base + (is_up ? up_off : 0) + static_cast<int64_t>(j) * gu_row;

          float acc[GRP_NC_MAX];
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) acc[c] = 0.0f;

          for (int b0 = 0; b0 < nb; b0 += 4) {
            const int rem = min(4, nb - b0);
            const int lead = stage_fitq_bytes_warp<true>(w_ptr + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
            __syncwarp();

            float sc = 0.0f;
            int32_t idot[GRP_NC_MAX];
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) idot[c] = 0;

            if (bi < rem) {
              const int boff = lead + bi * BB;
              const int base_w = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc = fitq_smem_d(sm_w[warp], base_w, odd);
              uint32_t q[4];
              decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
#pragma unroll
              for (int c = 0; c < GRP_NC_MAX; ++c) {
                if (c < nc) {
                  const FitqAct128* ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + bi);
                  const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
                  int32_t isum = 0;
                  isum = dp4a_u8s8(q[0], xq4.x, isum);
                  isum = dp4a_u8s8(q[1], xq4.y, isum);
                  isum = dp4a_u8s8(q[2], xq4.z, isum);
                  isum = dp4a_u8s8(q[3], xq4.w, isum);
                  idot[c] = isum;
                }
              }
            }
            __syncwarp();
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) {
                int32_t isum = idot[c];
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
                float v = 0.0f;
                if (bi < rem && sub == 0) {
                  const FitqAct128* ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + bi);
                  v = __fmaf_rn(-Tr::kCentre, __ldg(&ax->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ax->scale));
                }
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                acc[c] += v;
              }
            }
          }

          if (valid && lane == 0) {
            float* dst = is_up ? up_out : gate_out;
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) dst[static_cast<int64_t>(ec + c) * n_ff + j] = acc[c];
            }
          }
        }
      }
      unit_base += row_tiles;
    }
  }
}

// Opt 3: Fused SwiGLU + In-Register BS=128 FWHT + INT8 Quant directly into FitqAct128 (reusing sc.hq).
[[maybe_unused]] static __global__ void __launch_bounds__(256)
fitq_hc3_swiglu_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                               const int* __restrict__ grp_start, const int* __restrict__ n_groups_ptr,
                               int n_ff, FitqAct128* __restrict__ hq) {
  const int ng = *n_groups_ptr;
  if (ng <= 0) return;
  const int total_entries = grp_start[ng];
  const int e = static_cast<int>(blockIdx.x);
  if (e >= total_entries) return;
  const int nb = n_ff >> 7;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const float* gr = gate + static_cast<int64_t>(e) * n_ff;
  const float* ur = up + static_cast<int64_t>(e) * n_ff;
  FitqAct128* dst = hq + static_cast<int64_t>(e) * nb;
  for (int b = warp; b < nb; b += 8) {
    const int off = b * 128 + lane * 4;
    const float4 gv = __ldg(reinterpret_cast<const float4*>(gr + off));
    const float4 uv = __ldg(reinterpret_cast<const float4*>(ur + off));
    quant_act128_in_reg(silu_f(gv.x) * uv.x, silu_f(gv.y) * uv.y, silu_f(gv.z) * uv.z, silu_f(gv.w) * uv.w, lane, dst + b);
  }
}

[[maybe_unused]] static __global__ void __launch_bounds__(256)
fitq_hc3_hbuf_entries_kernel(const float* __restrict__ hbuf, const int* __restrict__ grp_start,
                             const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                             int n_ff, FitqAct128* __restrict__ hq) {
  const int ng = *n_groups_ptr;
  if (ng <= 0) return;
  const int total_entries = grp_start[ng];
  const int e = static_cast<int>(blockIdx.x);
  if (e >= total_entries) return;
  const int nb = n_ff >> 7;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int cell = ent_dst[e];
  const float* hr = hbuf + static_cast<int64_t>(cell) * n_ff;
  FitqAct128* dst = hq + static_cast<int64_t>(e) * nb;
  for (int b = warp; b < nb; b += 8) {
    const int off = b * 128 + lane * 4;
    const float4 hv = __ldg(reinterpret_cast<const float4*>(hr + off));
    quant_act128_in_reg(hv.x, hv.y, hv.z, hv.w, lane, dst + b);
  }
}

// Grouped expert down dp4a kernel: STACK:0, nc==1 fast path, 128-bit int4 loads, streaming ld.cs.nc.
template <int FTYPE, int GRP_NC_MAX = 4>
__global__ void __launch_bounds__(256, 3)
fitq_hc3_exp_down_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                         const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                         const FitqAct128* __restrict__ hq, int64_t down_off, int64_t d_row,
                         int n_ff, int n_embd, float* __restrict__ dbuf) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int ng = *n_groups_ptr;
  if (ng <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < n_embd;
  const int oc = valid ? o : (n_embd - 1);
  const int nb = n_ff >> 7;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* wrow = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off + static_cast<int64_t>(oc) * d_row;

    for (int ec = e0; ec < e1; ec += GRP_NC_MAX) {
      const int nc = min(GRP_NC_MAX, e1 - ec);

      if (nc == 1) {
        const FitqAct128* hq0 = hq + static_cast<int64_t>(ec) * nb;
        float acc0 = 0.0f;
        for (int b0 = 0; b0 < nb; b0 += 4) {
          const int rem = min(4, nb - b0);
          const int lead = stage_fitq_bytes_warp<true>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
          __syncwarp();
          float sc = 0.0f;
          int32_t isum = 0;
          const FitqAct128* ah = nullptr;
          if (bi < rem) {
            const int boff = lead + bi * BB;
            const int base_w = boff >> 2;
            const bool odd = (boff & 2) != 0;
            sc = fitq_smem_d(sm_w[warp], base_w, odd);
            uint32_t q[4];
            decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
            ah = hq0 + (b0 + bi);
            const int4 hq4 = __ldg(reinterpret_cast<const int4*>(ah->qs) + sub);
            isum = dp4a_u8s8(q[0], hq4.x, isum);
            isum = dp4a_u8s8(q[1], hq4.y, isum);
            isum = dp4a_u8s8(q[2], hq4.z, isum);
            isum = dp4a_u8s8(q[3], hq4.w, isum);
          }
          __syncwarp();
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
          float v = 0.0f;
          if (bi < rem && sub == 0) {
            v = __fmaf_rn(-Tr::kCentre, __ldg(&ah->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ah->scale));
          }
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
          acc0 += v;
        }
        if (valid && lane == 0) {
          dbuf[static_cast<int64_t>(ent_dst[ec]) * n_embd + o] = acc0;
        }
      } else {
        float acc[GRP_NC_MAX];
#pragma unroll
        for (int c = 0; c < GRP_NC_MAX; ++c) acc[c] = 0.0f;

        for (int b0 = 0; b0 < nb; b0 += 4) {
          const int rem = min(4, nb - b0);
          const int lead = stage_fitq_bytes_warp<true>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
          __syncwarp();
          float sc = 0.0f;
          int32_t idot[GRP_NC_MAX];
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) idot[c] = 0;
          if (bi < rem) {
            const int boff = lead + bi * BB;
            const int base_w = boff >> 2;
            const bool odd = (boff & 2) != 0;
            sc = fitq_smem_d(sm_w[warp], base_w, odd);
            uint32_t q[4];
            decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) {
                const FitqAct128* ah = hq + static_cast<int64_t>(ec + c) * nb + (b0 + bi);
                const int4 hq4 = __ldg(reinterpret_cast<const int4*>(ah->qs) + sub);
                int32_t isum = 0;
                isum = dp4a_u8s8(q[0], hq4.x, isum);
                isum = dp4a_u8s8(q[1], hq4.y, isum);
                isum = dp4a_u8s8(q[2], hq4.z, isum);
                isum = dp4a_u8s8(q[3], hq4.w, isum);
                idot[c] = isum;
              }
            }
          }
          __syncwarp();
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) {
            if (c < nc) {
              int32_t isum = idot[c];
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
              float v = 0.0f;
              if (bi < rem && sub == 0) {
                const FitqAct128* ah = hq + static_cast<int64_t>(ec + c) * nb + (b0 + bi);
                v = __fmaf_rn(-Tr::kCentre, __ldg(&ah->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ah->scale));
              }
              v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
              v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
              acc[c] += v;
            }
          }
        }

        if (valid && lane == 0) {
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) {
            if (c < nc) dbuf[static_cast<int64_t>(ent_dst[ec + c]) * n_embd + o] = acc[c];
          }
        }
      }
    }
  }
}

}  // namespace vx::kern::fitq_k
