// Native Ampere sm_80/sm_86 CUDA kernels for Morrowmake FITQ 1.0 (.fitq) containers.
#include "kern/gpu_fitq1.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "core/error.h"
#include "fitq/fitq_file.h"
#include "kern/arch_policy.cuh"
#include "kern/cpu_fitq1_avx2.h"

#ifndef VX_CK
#define VX_CK(call)                                                                              \
  do {                                                                                           \
    cudaError_t err__ = (call);                                                                  \
    if (err__ != cudaSuccess) {                                                                  \
      vx::fail("CUDA error at {}:{}: {} ({})", __FILE__, __LINE__, cudaGetErrorString(err__),    \
               static_cast<int>(err__));                                                         \
    }                                                                                            \
  } while (0)
#endif
#ifndef VX_CK_ALLOC
#define VX_CK_ALLOC(call) VX_CK(call)
#endif

namespace vx::dense_fitq1 {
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

// 2-deep register software-pipelined tile-pair load/store helpers (overlaps ~350-cycle GDDR fetch with decode ALU!).
template <int W>
__device__ __forceinline__ uint4 prefetch_tile_pair_reg(const uint32_t* src, int lane) {
  constexpr int W4 = W >> 2;
  return (lane < (W4 << 1)) ? __ldg(reinterpret_cast<const uint4*>(src) + lane) : make_uint4(0u, 0u, 0u, 0u);
}

// Single-instruction 16B-aligned bank-conflict-free STS.128 into contiguous tile[warp][2][W] (W is always a multiple of 4!).
template <int W>
__device__ __forceinline__ void store_tile_pair_smem_contig(const uint4& v, uint32_t* sm_pair, int lane) {
  constexpr int W4 = W >> 2;
  if (lane < (W4 << 1)) {
    reinterpret_cast<uint4*>(sm_pair)[lane] = v;
  }
}

__device__ __forceinline__ void fitq1_resolve_seg(const Fitq1OutSeg4& segs, int row,
                                                  float*& out_y, int& out_base, int& out_ldy) {
  if (segs.nseg == 1 || row < segs.end_row[0]) {
    out_y = segs.y[0]; out_base = 0; out_ldy = segs.ldy[0];
  } else if (segs.nseg == 2 || row < segs.end_row[1]) {
    out_y = segs.y[1]; out_base = segs.end_row[0]; out_ldy = segs.ldy[1];
  } else if (segs.nseg == 3 || row < segs.end_row[2]) {
    out_y = segs.y[2]; out_base = segs.end_row[1]; out_ldy = segs.ldy[2];
  } else {
    out_y = segs.y[3]; out_base = segs.end_row[2]; out_ldy = segs.ldy[3];
  }
}

__device__ __forceinline__ float* fitq1_seg_ptr(const Fitq1OutSeg4& segs, int tok, int row) {
  float* sy = nullptr;
  int base = 0;
  int ldy = 0;
  fitq1_resolve_seg(segs, row, sy, base, ldy);
  return sy + static_cast<int64_t>(tok) * ldy + (row - base);
}

// Loop-invariant per-thread FITQ 1.0 tile decode plan (hoisted outside K-loop: ZERO branches for all codes incl. t5!).
template <int CODE>
struct Fitq1StepPlan {
  using T = CodeTraits<CODE>;
  int j = 0;
  int j1 = 0;
  uint32_t off = 0u;
  uint32_t k0 = 0u;
  uint32_t k1 = 0u;
  int f_idx = 0;
  int f_sub = 0;
  int f_w1 = 0;
  uint32_t f_sh1 = 0u;
  uint32_t f_m0 = 0u;
  uint32_t f_m1 = 0u;

  __device__ __forceinline__ void init(int step) {
    constexpr int B_c = 64 * T::kS;
    int s0 = (step + 1) * T::kS - T::L;
    if (s0 < 0) s0 += B_c;
    j = s0 >> 5;
    off = static_cast<uint32_t>(s0 & 31);
    j1 = (j + 1 == T::W_c) ? 0 : (j + 1);
    if constexpr (!T::is_split) {
      k0 = kSyAvK[step & 3];
    } else {
      k0 = kFitqK0[step & 3];
      k1 = kFitqK1[step & 3];
      if constexpr (T::f_bits == 2) {
        f_idx = step >> 2;
        f_sub = 2 * (step & 3);
      } else if constexpr (T::f_bits == 4) {
        f_idx = step >> 1;
        f_sub = 4 * (step & 1);
      } else {
        // Branchless precomputed bit-extract descriptors for f_bits == 3 (t5): eliminates 8-way warp divergence!
        const int g3 = (step >> 3) * 3;
        const int s3 = step & 7;
        if (s3 < 6) {
          f_idx = g3 + (s3 >> 1);
          f_sub = (s3 & 1) ? 3 : 0;
          f_m0 = 0x07070707u;
          f_w1 = f_idx;
          f_sh1 = 0u;
          f_m1 = 0u;
        } else if (s3 == 6) {
          f_idx = g3 + 0;
          f_sub = 6;
          f_m0 = 0x03030303u;
          f_w1 = g3 + 1;
          f_sh1 = 4u;
          f_m1 = 0x04040404u;
        } else {
          f_idx = g3 + 1;
          f_sub = 7;
          f_m0 = 0x01010101u;
          f_w1 = g3 + 2;
          f_sh1 = 5u;
          f_m1 = 0x06060606u;
        }
      }
    }
  }

  __device__ __forceinline__ uint32_t decode(const uint32_t* sm_tile) const {
    const uint32_t w_hi = sm_tile[j];
    const uint32_t w_lo = sm_tile[j1];
    uint32_t state = __funnelshift_l(w_lo, w_hi, off);
    if constexpr (T::L == 24) state >>= 8;
    if constexpr (!T::is_split) {
      const uint32_t r1 = state * k0;
      return (r1 & 0x87878787u) * 0x11u + r1;
    } else {
      const uint32_t* wf = sm_tile + T::W_c;
      uint32_t f = 0u;
      if constexpr (T::f_bits == 2) {
        f = (wf[f_idx] >> f_sub) & 0x03030303u;
      } else if constexpr (T::f_bits == 4) {
        f = (wf[f_idx] >> f_sub) & 0x0F0F0F0Fu;
      } else {
        f = ((wf[f_idx] >> f_sub) & f_m0) | ((wf[f_w1] >> f_sh1) & f_m1);
      }
      const uint32_t A = state * k0;
      uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
      if constexpr (!T::is_q2) {
        const uint32_t B_ = state * k1;
        c += (B_ & 0x0F0F0F0Fu);
      }
      return static_cast<uint32_t>(T::sc) * c + static_cast<uint32_t>(T::delta) * f;
    }
  }
  __device__ __forceinline__ uint32_t decode_hi(const uint32_t* sm_tile) const {
    // Decodes `step + 32` for `step in 0..31` reusing `p_lo` (saves 10-12 registers in every IMMA kernel!).
    constexpr int H_c = T::W_c >> 1;
    const int jh = ((H_c & (H_c - 1)) == 0) ? (j ^ H_c) : ((j < H_c) ? (j + H_c) : (j - H_c));
    const int j1h = ((H_c & (H_c - 1)) == 0) ? (j1 ^ H_c) : ((j1 < H_c) ? (j1 + H_c) : (j1 - H_c));
    const uint32_t w_hi = sm_tile[jh];
    const uint32_t w_lo = sm_tile[j1h];
    uint32_t state = __funnelshift_l(w_lo, w_hi, off);
    if constexpr (T::L == 24) state >>= 8;
    if constexpr (!T::is_split) {
      const uint32_t r1 = state * k0;
      return (r1 & 0x87878787u) * 0x11u + r1;
    } else {
      constexpr int H_f = (T::W - T::W_c) >> 1;
      const uint32_t* wf = sm_tile + T::W_c + H_f;
      uint32_t f = 0u;
      if constexpr (T::f_bits == 2) {
        f = (wf[f_idx] >> f_sub) & 0x03030303u;
      } else if constexpr (T::f_bits == 4) {
        f = (wf[f_idx] >> f_sub) & 0x0F0F0F0Fu;
      } else {
        f = ((wf[f_idx] >> f_sub) & f_m0) | ((wf[f_w1] >> f_sh1) & f_m1);
      }
      const uint32_t A = state * k0;
      uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
      if constexpr (!T::is_q2) {
        const uint32_t B_ = state * k1;
        c += (B_ & 0x0F0F0F0Fu);
      }
      return static_cast<uint32_t>(T::sc) * c + static_cast<uint32_t>(T::delta) * f;
    }
  }

  // Direct FITQ 1.0 -> packed s4 bytes (byte 0 = s0|(s1<<4), byte 2 = s2|(s3<<4)) for Ampere IMMA4 (`m16n8k64.s4`).
  __device__ __forceinline__ static uint32_t s4_pack_q_bytes(uint32_t q) {
    if constexpr (CODE == kCodeT3P5) {
      const uint32_t e = (q & 0x00FF00FFu) * 43u + 0x04AB04ABu;
      const uint32_t o = ((q >> 8) & 0x00FF00FFu) * 43u + 0x04AB04ABu;
      return ((e >> 7) & 0x000F000Fu) | ((o >> 3) & 0x00F000F0u);
    } else {
      uint32_t s = 0u;
      if constexpr (CODE == kCodeT5) {
        const uint32_t u = ((q + 0x05050505u) >> 4) & 0x0F0F0F0Fu;
        s = (u + 0x09090909u) & 0x0F0F0F0Fu;
      } else if constexpr (CODE == kCodeT6) {
        const uint32_t u = ((q + 0x07070707u) >> 4) & 0x0F0F0F0Fu;
        s = (u + 0x09090909u) & 0x0F0F0F0Fu;
      } else {
        s = ((q >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u;
      }
      return s | (s >> 4);
    }
  }

  __device__ __forceinline__ uint32_t decode_s4_t(const uint32_t* sm_tile) const {
    if constexpr (CODE == kCodeT4) {
      const uint32_t w_hi = sm_tile[j];
      const uint32_t w_lo = sm_tile[j1];
      const uint32_t state = __funnelshift_l(w_lo, w_hi, off);
      const uint32_t f = (sm_tile[T::W_c + f_idx] >> f_sub) & 0x03030303u;
      const uint32_t A = state * k0;
      const uint32_t B_ = state * k1;
      const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B_ & 0x0F0F0F0Fu);
      const uint32_t s = ((((c + 0x01010101u) >> 2) & 0x0F0F0F0Fu) + f + 0x09090909u) & 0x0F0F0F0Fu;
      return s | (s >> 4);
    } else {
      return s4_pack_q_bytes(decode(sm_tile));
    }
  }

  __device__ __forceinline__ uint32_t decode_hi_s4_t(const uint32_t* sm_tile) const {
    if constexpr (CODE == kCodeT4) {
      constexpr int H_c = T::W_c >> 1;
      constexpr int H_f = (T::W - T::W_c) >> 1;
      const int jh = j ^ H_c;
      const int j1h = j1 ^ H_c;
      const uint32_t w_hi = sm_tile[jh];
      const uint32_t w_lo = sm_tile[j1h];
      const uint32_t state = __funnelshift_l(w_lo, w_hi, off);
      const uint32_t f = (sm_tile[T::W_c + H_f + f_idx] >> f_sub) & 0x03030303u;
      const uint32_t A = state * k0;
      const uint32_t B_ = state * k1;
      const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B_ & 0x0F0F0F0Fu);
      const uint32_t s = ((((c + 0x01010101u) >> 2) & 0x0F0F0F0Fu) + f + 0x09090909u) & 0x0F0F0F0Fu;
      return s | (s >> 4);
    } else {
      return s4_pack_q_bytes(decode_hi(sm_tile));
    }
  }
};

// Decode an adjacent even/odd pair `(step0, step0 + 1)` sharing a single `wf` SMEM read for `f_bits == 2` (`t3p5/t4`)
// and `f_bits == 4` (`t6`) with zero warp divergence (keeps branchless `Fitq1StepPlan` for `t5`!).
template <int CODE>
__device__ __forceinline__ void decode_step_pair_smem(
    const uint32_t* sm_tile, const Fitq1StepPlan<CODE>& p0, const Fitq1StepPlan<CODE>& p1,
    uint32_t& q0_out, uint32_t& q1_out) {
  using T = CodeTraits<CODE>;
  if constexpr (T::is_split) {
    if constexpr (T::f_bits == 2 || T::f_bits == 4) {
      const uint32_t wf_word = sm_tile[T::W_c + p0.f_idx];
      uint32_t st0 = __funnelshift_l(sm_tile[p0.j1], sm_tile[p0.j], p0.off);
      uint32_t st1 = __funnelshift_l(sm_tile[p1.j1], sm_tile[p1.j], p1.off);
      if constexpr (T::L == 24) { st0 >>= 8; st1 >>= 8; }
      uint32_t f0 = 0u, f1 = 0u;
      if constexpr (T::f_bits == 2) {
        f0 = (wf_word >> p0.f_sub) & 0x03030303u;
        f1 = (wf_word >> p1.f_sub) & 0x03030303u;
      } else {
        f0 = wf_word & 0x0F0F0F0Fu;
        f1 = (wf_word >> 4) & 0x0F0F0F0Fu;
      }
      const uint32_t A0 = st0 * p0.k0;
      const uint32_t A1 = st1 * p1.k0;
      uint32_t c0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4) & 0x0F0F0F0Fu);
      uint32_t c1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4) & 0x0F0F0F0Fu);
      if constexpr (!T::is_q2) {
        c0 += (st0 * p0.k1) & 0x0F0F0F0Fu;
        c1 += (st1 * p1.k1) & 0x0F0F0F0Fu;
      }
      q0_out = static_cast<uint32_t>(T::sc) * c0 + static_cast<uint32_t>(T::delta) * f0;
      q1_out = static_cast<uint32_t>(T::sc) * c1 + static_cast<uint32_t>(T::delta) * f1;
      return;
    }
  }
  q0_out = p0.decode(sm_tile);
  q1_out = p1.decode(sm_tile);
}

// Hardware-adaptive per-device SM count & opt-in SMEM query + CUDA-Graph-safe self-resetting int32 Split-K scratch!
inline int fitq1_device_sm_count() {
  static std::array<int, 16> cached{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 64;
  int v = cached[static_cast<size_t>(dev)];
  if (v <= 0) {
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
      v = sms;
    } else {
      v = 64;
    }
    cached[static_cast<size_t>(dev)] = v;
  }
  return v;
}

inline int fitq1_device_cc() {
  static std::array<std::atomic<int>, 16> cached{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return 0;
  if (dev >= 16) return vx::gpu::device_arch_traits(dev).cc;
  int v = cached[static_cast<size_t>(dev)].load(std::memory_order_relaxed);
  if (v == 0) {
    v = vx::gpu::device_arch_traits(dev).cc;
    cached[static_cast<size_t>(dev)].store(v, std::memory_order_relaxed);
  }
  return v;
}

inline bool fitq1_device_sm80_ok() {
  return fitq1_device_cc() >= 75;
}

inline int fitq1_device_max_optin_smem() {
  static std::array<int, 16> cached{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 49152;
  int v = cached[static_cast<size_t>(dev)];
  if (v <= 0) {
    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || optin < 49152) {
      optin = 49152;
    }
    v = optin;
    cached[static_cast<size_t>(dev)] = v;
  }
  return v;
}

inline int fitq1_device_cc_major() {
  static std::array<int, 16> cached{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 8;
  int v = cached[static_cast<size_t>(dev)];
  if (v <= 0) {
    int maj = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj <= 0) {
      maj = 8;
    }
    v = maj;
    cached[static_cast<size_t>(dev)] = v;
  }
  return v;
}

inline bool fitq1_stream_is_capturing(cudaStream_t s) {
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  const cudaError_t err = cudaStreamIsCapturing(s, &cap_st);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return true;
  }
  return cap_st != cudaStreamCaptureStatusNone;
}

struct Fitq1SplitKScratch {
  static constexpr int kMaxSplits = 4;
  static constexpr int kMaxR = 32;
  static constexpr int kMaxRows = 16384;
  static constexpr size_t kBaseWsElems = static_cast<size_t>(kMaxSplits) * kMaxR * kMaxRows;   // 8.0 MiB
  static constexpr size_t kHighBatchWsElems = static_cast<size_t>(3) * 256 * 10240;            // 30.0 MiB (covers M=6656/10240 up to R=256, gz=3!)
  static constexpr size_t kPrefillWsElems = static_cast<size_t>(3) * 512 * 7168;               // 42.0 MiB (covers M=6656 @ R=512, gz=3 on 24GB+!)
  static constexpr int kMaxCnt = 4096;                                                          // 16 KiB (covers all (m_blks128, n_blks) tiles!)
  int32_t* d_ws = nullptr;       // int32 partial accumulators -> 100% bit-exact deterministic!
  unsigned int* d_cnt = nullptr; // auto-resets to 0 via atomicInc(..., gz - 1)!
  size_t ws_elems = 0;
};

// Per-(device, stream) CUDA-Graph-safe scratch for Ampere sm_80/sm_86 INT4 Tensor Core (`mma.m16n8k64.s4.s4`) prefill.
// Stores per-row ACIQ-clipped packed s4 activations (`x_s4[R, K/2]`), row scales (`x_rscale[R]`), and
// row sums (`x_rsum[R]`, used only for exact zero-bias compensation on SyAv t2/t2p5/t3).
struct Fitq1Imma4Scratch {
  uint8_t* d_x_s4 = nullptr;
  float* d_x_rscale = nullptr;
  int32_t* d_x_rsum = nullptr;
  size_t cap_s4_bytes = 0;
  size_t cap_rows = 0;
};

struct Fitq1StreamScratchKey {
  int dev = 0;
  uintptr_t stream = 0;
  bool operator==(const Fitq1StreamScratchKey& o) const noexcept {
    return dev == o.dev && stream == o.stream;
  }
};

struct Fitq1StreamScratchKeyHash {
  size_t operator()(const Fitq1StreamScratchKey& k) const noexcept {
    return std::hash<uintptr_t>{}(k.stream) ^ (static_cast<size_t>(k.dev) * 0x9e3779b97f4a7c15ull);
  }
};

struct Fitq1StreamScratchEntry {
  Fitq1SplitKScratch sk{};
  Fitq1Imma4Scratch im4{};
  bool pinned = false;
  bool used_in_capture = false;
};

struct Fitq1StreamScratchRegistry {
  std::mutex mu;
  std::unordered_map<Fitq1StreamScratchKey, Fitq1StreamScratchEntry, Fitq1StreamScratchKeyHash> map;
};

inline Fitq1StreamScratchRegistry& fitq1_scratch_registry() {
  static Fitq1StreamScratchRegistry reg;
  return reg;
}

inline thread_local Fitq1DispatchDiag g_fitq1_last_dispatch{};

inline int fitq1_imma4_env_mode() {
  static const int cached = []() {
    const char* env = std::getenv("AXD_IMMA4_MODE");
    if (env && env[0] != '\0') return std::atoi(env);
    return 2;  // Default FFN + Attention prefill on Ampere sm_80/sm_86!
  }();
  return cached;
}

inline float fitq1_imma4_clip_sigma() {
  static const float cached = []() {
    const char* env = std::getenv("AXD_IMMA4_CLIP");
    if (env && env[0] != '\0') {
      const float v = std::strtof(env, nullptr);
      return (v > 0.0f) ? v : 100.0f;
    }
    return 3.0f;  // ACIQ-near-optimal Gaussian 4-bit clip (~20.0 dB SQNR, zero clip on uniform!)
  }();
  return cached;
}

inline Fitq1SplitKScratch alloc_fitq1_splitk_for_entry(Fitq1StreamScratchEntry& e, cudaStream_t s,
                                                       bool large_splitk) {
  if (e.sk.d_ws && e.sk.d_cnt) return e.sk;
  const size_t cnt_b = static_cast<size_t>(Fitq1SplitKScratch::kMaxCnt) * sizeof(unsigned int);
  size_t free_b = 0, total_b = 0;
  const bool mem_ok = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
  if (!mem_ok) (void)cudaGetLastError();
  const bool has_large_headroom =
      large_splitk && mem_ok &&
      (free_b > Fitq1SplitKScratch::kPrefillWsElems * sizeof(int32_t) + (1536ull << 20));
  const bool has_high_headroom =
      mem_ok && (free_b > Fitq1SplitKScratch::kHighBatchWsElems * sizeof(int32_t) + (512ull << 20));
  if (!large_splitk && mem_ok &&
      free_b <= Fitq1SplitKScratch::kBaseWsElems * sizeof(int32_t) + (96ull << 20)) {
    return {};
  }
  size_t want_elems = has_large_headroom
                          ? Fitq1SplitKScratch::kPrefillWsElems
                          : ((large_splitk && has_high_headroom) ? Fitq1SplitKScratch::kHighBatchWsElems
                                                                 : Fitq1SplitKScratch::kBaseWsElems);
  int32_t* new_ws = nullptr;
  if (cudaMalloc(&new_ws, want_elems * sizeof(int32_t)) != cudaSuccess) {
    (void)cudaGetLastError();
    if (want_elems > Fitq1SplitKScratch::kHighBatchWsElems) {
      want_elems = Fitq1SplitKScratch::kHighBatchWsElems;
      if (cudaMalloc(&new_ws, want_elems * sizeof(int32_t)) != cudaSuccess) {
        (void)cudaGetLastError();
        new_ws = nullptr;
      }
    }
    if (!new_ws) {
      want_elems = Fitq1SplitKScratch::kBaseWsElems;
      if (cudaMalloc(&new_ws, want_elems * sizeof(int32_t)) != cudaSuccess) {
        (void)cudaGetLastError();
        return {};
      }
    }
  }
  unsigned int* new_cnt = nullptr;
  if (cudaMalloc(&new_cnt, cnt_b) != cudaSuccess) {
    (void)cudaGetLastError();
    (void)cudaFree(new_ws);
    return {};
  }
  if (cudaMemsetAsync(new_cnt, 0, cnt_b, s) != cudaSuccess) {
    (void)cudaGetLastError();
    (void)cudaFree(new_ws);
    (void)cudaFree(new_cnt);
    return {};
  }
  e.sk.d_ws = new_ws;
  e.sk.d_cnt = new_cnt;
  e.sk.ws_elems = want_elems;
  return e.sk;
}

inline Fitq1SplitKScratch get_fitq1_splitk_scratch(cudaStream_t s = nullptr) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return {};
  const bool capturing = fitq1_stream_is_capturing(s);
  auto& reg = fitq1_scratch_registry();
  std::lock_guard<std::mutex> lk(reg.mu);
  const Fitq1StreamScratchKey key{dev, reinterpret_cast<uintptr_t>(s)};
  auto it = reg.map.find(key);
  if (it != reg.map.end() && it->second.sk.d_ws && it->second.sk.d_cnt) {
    if (capturing) it->second.used_in_capture = true;
    return it->second.sk;
  }
  if (capturing) return {};
  if (it != reg.map.end() && (it->second.pinned || it->second.used_in_capture)) {
    return {};
  }
  auto& entry = reg.map[key];
  return alloc_fitq1_splitk_for_entry(entry, s, /*large_splitk=*/true);
}

inline Fitq1Imma4Scratch alloc_fitq1_imma4_for_entry(Fitq1StreamScratchEntry& e, int R, int K, cudaStream_t s) {
  const size_t need_s4 = static_cast<size_t>(R) * static_cast<size_t>(K >> 1);
  const size_t need_rows = static_cast<size_t>(R);
  if (need_s4 == 0u || need_rows == 0u) return {};
  if (e.im4.d_x_s4 && e.im4.cap_s4_bytes >= need_s4 && e.im4.cap_rows >= need_rows) {
    return e.im4;
  }
  if (e.im4.d_x_s4) {
    (void)cudaStreamSynchronize(s);
  }
  const size_t want_s4 = std::max<size_t>(need_s4, 10ull << 20);  // >= 10 MiB (covers R=512, K=32768!)
  const size_t want_rows = std::max<size_t>(need_rows, 2048ull);
  uint8_t* new_s4 = nullptr;
  float* new_rs = nullptr;
  int32_t* new_rm = nullptr;
  size_t alloc_s4 = want_s4;
  size_t alloc_rows = want_rows;
  if (cudaMalloc(&new_s4, alloc_s4) != cudaSuccess) {
    (void)cudaGetLastError();
    alloc_s4 = need_s4;
    if (cudaMalloc(&new_s4, alloc_s4) != cudaSuccess) {
      (void)cudaGetLastError();
      return {};
    }
  }
  if (cudaMalloc(&new_rs, alloc_rows * sizeof(float)) != cudaSuccess) {
    (void)cudaGetLastError();
    alloc_rows = need_rows;
    if (cudaMalloc(&new_rs, alloc_rows * sizeof(float)) != cudaSuccess) {
      (void)cudaGetLastError();
      (void)cudaFree(new_s4);
      return {};
    }
  }
  if (cudaMalloc(&new_rm, alloc_rows * sizeof(int32_t)) != cudaSuccess) {
    (void)cudaGetLastError();
    (void)cudaFree(new_s4);
    (void)cudaFree(new_rs);
    return {};
  }
  if (e.im4.d_x_s4) (void)cudaFree(e.im4.d_x_s4);
  if (e.im4.d_x_rscale) (void)cudaFree(e.im4.d_x_rscale);
  if (e.im4.d_x_rsum) (void)cudaFree(e.im4.d_x_rsum);
  e.im4.d_x_s4 = new_s4;
  e.im4.d_x_rscale = new_rs;
  e.im4.d_x_rsum = new_rm;
  e.im4.cap_s4_bytes = alloc_s4;
  e.im4.cap_rows = alloc_rows;
  return e.im4;
}

inline Fitq1Imma4Scratch get_fitq1_imma4_scratch(int R, int K, cudaStream_t s = nullptr) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return {};
  const size_t need_s4 = static_cast<size_t>(R) * static_cast<size_t>(K >> 1);
  const size_t need_rows = static_cast<size_t>(R);
  if (need_s4 == 0u || need_rows == 0u) return {};
  const bool capturing = fitq1_stream_is_capturing(s);
  auto& reg = fitq1_scratch_registry();
  std::lock_guard<std::mutex> lk(reg.mu);
  const Fitq1StreamScratchKey key{dev, reinterpret_cast<uintptr_t>(s)};
  auto it = reg.map.find(key);
  if (it != reg.map.end() && it->second.im4.d_x_s4 &&
      it->second.im4.cap_s4_bytes >= need_s4 && it->second.im4.cap_rows >= need_rows) {
    if (capturing) it->second.used_in_capture = true;
    return it->second.im4;
  }
  if (capturing) return {};
  if (it != reg.map.end() && (it->second.pinned || it->second.used_in_capture)) {
    return {};
  }
  auto& entry = reg.map[key];
  return alloc_fitq1_imma4_for_entry(entry, R, K, s);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
template <int CODE>
struct Fitq1S4Traits;

template <> struct Fitq1S4Traits<kCodeT2> {
  [[maybe_unused]] static constexpr float kStep = 16.0f;
  [[maybe_unused]] static constexpr bool kHasBiasRem = true;
  [[maybe_unused]] static constexpr float kBiasOverStep = (135.5f - static_cast<float>(CodeTraits<kCodeT2>::c256) / 256.0f) / 16.0f;
};
template <> struct Fitq1S4Traits<kCodeT2P5> {
  [[maybe_unused]] static constexpr float kStep = 16.0f;
  [[maybe_unused]] static constexpr bool kHasBiasRem = true;
  [[maybe_unused]] static constexpr float kBiasOverStep = (135.5f - static_cast<float>(CodeTraits<kCodeT2P5>::c256) / 256.0f) / 16.0f;
};
template <> struct Fitq1S4Traits<kCodeT3> {
  [[maybe_unused]] static constexpr float kStep = 16.0f;
  [[maybe_unused]] static constexpr bool kHasBiasRem = true;
  [[maybe_unused]] static constexpr float kBiasOverStep = (135.5f - static_cast<float>(CodeTraits<kCodeT3>::c256) / 256.0f) / 16.0f;
};
template <> struct Fitq1S4Traits<kCodeT3P5> {
  [[maybe_unused]] static constexpr float kStep = 3.0f;
  [[maybe_unused]] static constexpr bool kHasBiasRem = false;
};
template <> struct Fitq1S4Traits<kCodeT4> {
  [[maybe_unused]] static constexpr float kStep = 4.0f;
  [[maybe_unused]] static constexpr bool kHasBiasRem = false;
};
template <> struct Fitq1S4Traits<kCodeT5> {
  [[maybe_unused]] static constexpr float kStep = 16.0f;
  [[maybe_unused]] static constexpr bool kHasBiasRem = false;
};
template <> struct Fitq1S4Traits<kCodeT6> {
  [[maybe_unused]] static constexpr float kStep = 16.0f;
  [[maybe_unused]] static constexpr bool kHasBiasRem = false;
};
#endif

__device__ __forceinline__ uint32_t fitq1_pack8_i8_to_s4(uint32_t w0, uint32_t w1, float inv, int32_t& sum_acc) {
  int v[8];
  v[0] = static_cast<int>(static_cast<int8_t>(w0 & 0xFFu));
  v[1] = static_cast<int>(static_cast<int8_t>((w0 >> 8) & 0xFFu));
  v[2] = static_cast<int>(static_cast<int8_t>((w0 >> 16) & 0xFFu));
  v[3] = static_cast<int>(static_cast<int8_t>((w0 >> 24) & 0xFFu));
  v[4] = static_cast<int>(static_cast<int8_t>(w1 & 0xFFu));
  v[5] = static_cast<int>(static_cast<int8_t>((w1 >> 8) & 0xFFu));
  v[6] = static_cast<int>(static_cast<int8_t>((w1 >> 16) & 0xFFu));
  v[7] = static_cast<int>(static_cast<int8_t>((w1 >> 24) & 0xFFu));
  uint32_t out = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int q = max(-7, min(7, __float2int_rn(static_cast<float>(v[i]) * inv)));
    sum_acc += q;
    out |= (static_cast<uint32_t>(q) & 0xFu) << (i << 2);
  }
  return out;
}

// Zero-spill per-row ACIQ-clipped `int8 -> s4` packer (`1` CTA/row, scalar 2-reg cache for K<=8192, L1-hit 2-pass for K>8192).
__global__ void __launch_bounds__(256, 4) m5_fitq1_pack_i8_to_s4_row_kernel(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    int R, int K, float clip_sigma,
    uint8_t* __restrict__ x_s4, float* __restrict__ x_rscale, int32_t* __restrict__ x_rsum) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k16 = K >> 4;
  const uint4* src = reinterpret_cast<const uint4*>(x_i8 + static_cast<int64_t>(r) * K);
  uint2* dst = reinterpret_cast<uint2*>(x_s4 + static_cast<int64_t>(r) * (K >> 1));

  __shared__ uint32_t sm_sq[8];
  __shared__ int sm_mx[8];
  __shared__ int32_t sm_su[8];
  __shared__ float sm_clip;

  uint32_t loc_sq = 0u;
  int loc_mx = 0;
  auto accum_u4 = [&](const uint4& v) {
    const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int b0 = static_cast<int>(static_cast<int8_t>(ws[j] & 0xFFu));
      const int b1 = static_cast<int>(static_cast<int8_t>((ws[j] >> 8) & 0xFFu));
      const int b2 = static_cast<int>(static_cast<int8_t>((ws[j] >> 16) & 0xFFu));
      const int b3 = static_cast<int>(static_cast<int8_t>((ws[j] >> 24) & 0xFFu));
      loc_sq += static_cast<uint32_t>(b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3);
      loc_mx = max(loc_mx, max(max(abs(b0), abs(b1)), max(abs(b2), abs(b3))));
    }
  };

  uint4 c0{}, c1{};
  const bool fast2 = (k16 <= 512);
  if (fast2) {
    if (tid < k16) { c0 = __ldg(src + tid); accum_u4(c0); }
    if (tid + 256 < k16) { c1 = __ldg(src + tid + 256); accum_u4(c1); }
  } else {
    for (int i = tid; i < k16; i += 256) {
      accum_u4(__ldg(src + i));
    }
  }

#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    loc_sq += __shfl_xor_sync(0xFFFFFFFFu, loc_sq, o);
    loc_mx = max(loc_mx, __shfl_xor_sync(0xFFFFFFFFu, loc_mx, o));
  }
  if (lane == 0) {
    sm_sq[warp] = loc_sq;
    sm_mx[warp] = loc_mx;
  }
  __syncthreads();
  if (warp == 0) {
    uint32_t sq = (lane < 8) ? sm_sq[lane] : 0u;
    int mx = (lane < 8) ? sm_mx[lane] : 0;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);
      mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    }
    if (lane == 0) {
      const float rms = sqrtf(static_cast<float>(sq) / static_cast<float>(K));
      const float amax_f = static_cast<float>(mx);
      const float clip = (mx > 0) ? fmaxf(1.0f, fminf(amax_f, clip_sigma * rms)) : 0.0f;
      sm_clip = clip;
    }
  }
  __syncthreads();

  const float clip = sm_clip;
  const float inv = (clip > 0.0f) ? (7.0f / clip) : 0.0f;
  int32_t loc_sum = 0;
  if (fast2) {
    if (tid < k16) {
      uint2 out2;
      out2.x = fitq1_pack8_i8_to_s4(c0.x, c0.y, inv, loc_sum);
      out2.y = fitq1_pack8_i8_to_s4(c0.z, c0.w, inv, loc_sum);
      dst[tid] = out2;
    }
    if (tid + 256 < k16) {
      uint2 out2;
      out2.x = fitq1_pack8_i8_to_s4(c1.x, c1.y, inv, loc_sum);
      out2.y = fitq1_pack8_i8_to_s4(c1.z, c1.w, inv, loc_sum);
      dst[tid + 256] = out2;
    }
  } else {
    for (int i = tid; i < k16; i += 256) {
      const uint4 v = __ldg(src + i);
      uint2 out2;
      out2.x = fitq1_pack8_i8_to_s4(v.x, v.y, inv, loc_sum);
      out2.y = fitq1_pack8_i8_to_s4(v.z, v.w, inv, loc_sum);
      dst[i] = out2;
    }
  }

#pragma unroll
  for (int o = 16; o > 0; o >>= 1) loc_sum += __shfl_xor_sync(0xFFFFFFFFu, loc_sum, o);
  if (lane == 0) sm_su[warp] = loc_sum;
  __syncthreads();
  if (warp == 0) {
    int32_t su = (lane < 8) ? sm_su[lane] : 0;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) su += __shfl_xor_sync(0xFFFFFFFFu, su, o);
    if (lane == 0) {
      x_rscale[r] = __ldg(x_scale + r) * (clip * (1.0f / 7.0f));
      x_rsum[r] = su;
    }
  }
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

template <int NTHREADS>
__device__ __forceinline__ float cta_reduce_max_nt(float v, float* sm_red, int tid) {
  constexpr int kWarps = NTHREADS >> 5;
  const int warp = tid >> 5;
  const int lane = tid & 31;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
  if (lane == 0) sm_red[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float x = (lane < kWarps) ? sm_red[lane] : 0.0f;
#pragma unroll
    for (int o = (kWarps >> 1); o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, o));
    if (lane == 0) sm_red[0] = x;
  }
  __syncthreads();
  return sm_red[0];
}

template <int NTHREADS>
__device__ __forceinline__ int32_t cta_reduce_sum_i32_nt(int32_t v, int32_t* sm_red, int tid) {
  constexpr int kWarps = NTHREADS >> 5;
  const int warp = tid >> 5;
  const int lane = tid & 31;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  if (lane == 0) sm_red[warp] = v;
  __syncthreads();
  if (warp == 0) {
    int32_t x = (lane < kWarps) ? sm_red[lane] : 0;
#pragma unroll
    for (int o = (kWarps >> 1); o > 0; o >>= 1) x += __shfl_xor_sync(0xFFFFFFFFu, x, o);
    if (lane == 0) sm_red[0] = x;
  }
  __syncthreads();
  return sm_red[0];
}

template <int NTHREADS>
__device__ __forceinline__ float cta_reduce_sum_f32_nt(float v, float* sm_red, int tid) {
  constexpr int kWarps = NTHREADS >> 5;
  const int warp = tid >> 5;
  const int lane = tid & 31;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  if (lane == 0) sm_red[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float x = (lane < kWarps) ? sm_red[lane] : 0.0f;
#pragma unroll
    for (int o = (kWarps >> 1); o > 0; o >>= 1) x += __shfl_xor_sync(0xFFFFFFFFu, x, o);
    if (lane == 0) sm_red[0] = x;
  }
  __syncthreads();
  return sm_red[0];
}

__device__ __forceinline__ float cta_reduce_max_256(float v, float* sm_red, int tid) {
  return cta_reduce_max_nt<256>(v, sm_red, tid);
}

__device__ __forceinline__ int32_t cta_reduce_sum_i32_256(int32_t v, int32_t* sm_red, int tid) {
  return cta_reduce_sum_i32_nt<256>(v, sm_red, tid);
}

// 1-barrier bank-conflict-free Sylvester FWHT-4096 + A8 quantization for K == 4096, b == 4096 (e.g. o_proj)!
// Replaces 12-barrier cta_fwht_256 with warp-reg FWHT-512 -> 1 SMEM transpose-free 8-pt reg FWHT -> direct A8 quant!
__device__ __forceinline__ void cta_rot4096_a8_fast(
    const float* __restrict__ xrow, const uint32_t* __restrict__ sign_in,
    bool apply_relu2, float clamp_c,
    int8_t* __restrict__ dst_i8, float* __restrict__ x_scale_out, int32_t* __restrict__ x_sum_out,
    float* sm_4096, float* sm_rmax, int32_t* sm_rsum, int tid,
    const float* __restrict__ gate_row = nullptr) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float r[16];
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
  if (gate_row) {
    if ((reinterpret_cast<uintptr_t>(gate_row) & 15u) == 0u) {
      const float4* g4 = reinterpret_cast<const float4*>(gate_row + base);
      const float4 gv0 = __ldg(g4 + 0);
      const float4 gv1 = __ldg(g4 + 1);
      const float4 gv2 = __ldg(g4 + 2);
      const float4 gv3 = __ldg(g4 + 3);
      r[0] *= 1.0f / (1.0f + expf(-gv0.x)); r[1] *= 1.0f / (1.0f + expf(-gv0.y));
      r[2] *= 1.0f / (1.0f + expf(-gv0.z)); r[3] *= 1.0f / (1.0f + expf(-gv0.w));
      r[4] *= 1.0f / (1.0f + expf(-gv1.x)); r[5] *= 1.0f / (1.0f + expf(-gv1.y));
      r[6] *= 1.0f / (1.0f + expf(-gv1.z)); r[7] *= 1.0f / (1.0f + expf(-gv1.w));
      r[8] *= 1.0f / (1.0f + expf(-gv2.x)); r[9] *= 1.0f / (1.0f + expf(-gv2.y));
      r[10] *= 1.0f / (1.0f + expf(-gv2.z)); r[11] *= 1.0f / (1.0f + expf(-gv2.w));
      r[12] *= 1.0f / (1.0f + expf(-gv3.x)); r[13] *= 1.0f / (1.0f + expf(-gv3.y));
      r[14] *= 1.0f / (1.0f + expf(-gv3.z)); r[15] *= 1.0f / (1.0f + expf(-gv3.w));
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) r[j] *= 1.0f / (1.0f + expf(-__ldg(gate_row + base + j)));
    }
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
  // Stages h = 1, 2, 4, 8 in-register + h = 16, 32, 64, 128, 256 via warp shuffle (0 barriers!)
#pragma unroll
  for (int i = 0; i < 16; i += 2) { const float a = r[i], c = r[i + 1]; r[i] = a + c; r[i + 1] = a - c; }
#pragma unroll
  for (int i = 0; i < 16; i += 4) {
    const float a0 = r[i + 0], c0 = r[i + 2]; r[i + 0] = a0 + c0; r[i + 2] = a0 - c0;
    const float a1 = r[i + 1], c1 = r[i + 3]; r[i + 1] = a1 + c1; r[i + 3] = a1 - c1;
  }
#pragma unroll
  for (int i = 0; i < 16; i += 8) {
#pragma unroll
    for (int k = 0; k < 4; ++k) { const float a = r[i + k], c = r[i + k + 4]; r[i + k] = a + c; r[i + k + 4] = a - c; }
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) { const float a = r[k], c = r[k + 8]; r[k] = a + c; r[k + 8] = a - c; }
#pragma unroll
  for (int m = 1; m <= 16; m <<= 1) {
    const bool hi = (lane & m) != 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float p = __shfl_xor_sync(0xFFFFFFFFu, r[j], m);
      r[j] = hi ? (p - r[j]) : (r[j] + p);
    }
  }
  float4* s4 = reinterpret_cast<float4*>(sm_4096 + base);
  s4[0] = make_float4(r[0], r[1], r[2], r[3]);
  s4[1] = make_float4(r[4], r[5], r[6], r[7]);
  s4[2] = make_float4(r[8], r[9], r[10], r[11]);
  s4[3] = make_float4(r[12], r[13], r[14], r[15]);
  __syncthreads();

  // Stages h = 512, 1024, 2048: 100%-in-register 8-pt FWHT across the 8 blocks (0 bank conflicts, 0 SMEM writeback!)
  float a0[8], a1[8];
  const int j0 = tid;
  const int j1 = tid + 256;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    a0[w] = sm_4096[(w << 9) + j0];
    a1[w] = sm_4096[(w << 9) + j1];
  }
  auto fwht8_scale = [](float (&a)[8]) -> float {
#pragma unroll
    for (int i = 0; i < 8; i += 2) { const float x = a[i], y = a[i + 1]; a[i] = x + y; a[i + 1] = x - y; }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
      const float x0 = a[i + 0], y0 = a[i + 2]; a[i + 0] = x0 + y0; a[i + 2] = x0 - y0;
      const float x1 = a[i + 1], y1 = a[i + 3]; a[i + 1] = x1 + y1; a[i + 3] = x1 - y1;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) { const float x = a[i], y = a[i + 4]; a[i] = x + y; a[i + 4] = x - y; }
    constexpr float kInv64 = 1.0f / 64.0f;
    float mx = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      a[i] *= kInv64;
      mx = fmaxf(mx, fabsf(a[i]));
    }
    return mx;
  };
  const float loc_max = fmaxf(fwht8_scale(a0), fwht8_scale(a1));
  const float amax = fmaxf(cta_reduce_max_256(loc_max, sm_rmax, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const int q0 = max(-127, min(127, __float2int_rn(a0[w] * inv_s_q)));
    const int q1 = max(-127, min(127, __float2int_rn(a1[w] * inv_s_q)));
    dst_i8[(w << 9) + j0] = static_cast<int8_t>(q0);
    dst_i8[(w << 9) + j1] = static_cast<int8_t>(q1);
    loc_sum += q0 + q1;
  }
  const int32_t tot_sum = cta_reduce_sum_i32_256(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    *x_scale_out = amax * (1.0f / 127.0f);
    *x_sum_out = tot_sum;
  }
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

// Warp-register Sylvester FWHT-512 + A8 quantization for K > 4096 (K = 6656, 8192, 17408, 19968!).
// Stages rotated floats directly into dynamic SMEM when `stage_buf == sm_dyn` (0 global round-trip up to 96 KB on sm_86/sm_80!),
// or falls back to global `f32_buf` when K exceeds device max opt-in shared memory.
__device__ __forceinline__ void cta_rot512_a8_large_k(
    const float* __restrict__ xrow, const uint32_t* __restrict__ sign_in,
    int K, bool apply_relu2, float clamp_c,
    int8_t* __restrict__ dst_i8, float* __restrict__ x_scale_out, int32_t* __restrict__ x_sum_out,
    float* stage_buf, float* sm_rmax, int32_t* sm_rsum, int tid) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 9;
  const bool x_align16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
  const bool t_align16 = (reinterpret_cast<uintptr_t>(stage_buf) & 15u) == 0u;
  const float inv_s = __fdiv_rn(1.0f, sqrtf(512.0f));
  float loc_max = 0.0f;

  for (int blk = warp; blk < n_blks; blk += 8) {
    float r[16];
    const int base = (blk << 9) + (lane << 4);
    if (x_align16) {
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
#pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
      const bool hi = (lane & m) != 0;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float p = __shfl_xor_sync(0xFFFFFFFFu, r[j], m);
        r[j] = hi ? (p - r[j]) : (r[j] + p);
      }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      r[j] *= inv_s;
      loc_max = fmaxf(loc_max, fabsf(r[j]));
    }
    if (t_align16) {
      float4* d4 = reinterpret_cast<float4*>(stage_buf + base);
      d4[0] = make_float4(r[0], r[1], r[2], r[3]);
      d4[1] = make_float4(r[4], r[5], r[6], r[7]);
      d4[2] = make_float4(r[8], r[9], r[10], r[11]);
      d4[3] = make_float4(r[12], r[13], r[14], r[15]);
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) stage_buf[base + j] = r[j];
    }
  }

  const float amax = fmaxf(cta_reduce_max_256(loc_max, sm_rmax, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;
  const bool d_align16 = (reinterpret_cast<uintptr_t>(dst_i8) & 15u) == 0u;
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

  for (int blk = warp; blk < n_blks; blk += 8) {
    const int base = (blk << 9) + (lane << 4);
    float4 v0, v1, v2, v3;
    if (t_align16) {
      const float4* s4 = reinterpret_cast<const float4*>(stage_buf + base);
      v0 = s4[0]; v1 = s4[1]; v2 = s4[2]; v3 = s4[3];
    } else {
      const float* sp = stage_buf + base;
      v0 = make_float4(sp[0], sp[1], sp[2], sp[3]);
      v1 = make_float4(sp[4], sp[5], sp[6], sp[7]);
      v2 = make_float4(sp[8], sp[9], sp[10], sp[11]);
      v3 = make_float4(sp[12], sp[13], sp[14], sp[15]);
    }
    const uint32_t w0 = quant_pack4(v0.x, v0.y, v0.z, v0.w);
    const uint32_t w1 = quant_pack4(v1.x, v1.y, v1.z, v1.w);
    const uint32_t w2 = quant_pack4(v2.x, v2.y, v2.z, v2.w);
    const uint32_t w3 = quant_pack4(v3.x, v3.y, v3.z, v3.w);
    int8_t* dst = dst_i8 + base;
    if (d_align16) {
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

__device__ __forceinline__ float fitq1_glu_elem(float g, float u, bool is_geglu) {
  if (is_geglu) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float inner = kSqrt2OverPi * (g + kCoeff * g * g * g);
    return (0.5f * g * (1.0f + tanhf(inner))) * u;
  }
  return (g / (1.0f + expf(-g))) * u;
}

__device__ __forceinline__ uint32_t fitq1_quant_pack4(float f0, float f1, float f2, float f3,
                                                      float inv_s_q, int32_t& loc_sum) {
  const int q0 = max(-127, min(127, __float2int_rn(f0 * inv_s_q)));
  const int q1 = max(-127, min(127, __float2int_rn(f1 * inv_s_q)));
  const int q2 = max(-127, min(127, __float2int_rn(f2 * inv_s_q)));
  const int q3 = max(-127, min(127, __float2int_rn(f3 * inv_s_q)));
  loc_sum += q0 + q1 + q2 + q3;
  return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
}

__device__ __forceinline__ void fitq1_store_i8x16(int8_t* dst, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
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

__device__ __forceinline__ void fitq1_store_i8x8(int8_t* dst, uint32_t w0, uint32_t w1) {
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

__device__ __forceinline__ float warp_fwht512_inplace(float (&r)[16], int lane) {
#pragma unroll
  for (int i = 0; i < 16; i += 2) { const float a = r[i], c = r[i + 1]; r[i] = a + c; r[i + 1] = a - c; }
#pragma unroll
  for (int i = 0; i < 16; i += 4) {
    const float a0 = r[i + 0], c0 = r[i + 2]; r[i + 0] = a0 + c0; r[i + 2] = a0 - c0;
    const float a1 = r[i + 1], c1 = r[i + 3]; r[i + 1] = a1 + c1; r[i + 3] = a1 - c1;
  }
#pragma unroll
  for (int i = 0; i < 16; i += 8) {
#pragma unroll
    for (int k = 0; k < 4; ++k) { const float a = r[i + k], c = r[i + k + 4]; r[i + k] = a + c; r[i + k + 4] = a - c; }
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) { const float a = r[k], c = r[k + 8]; r[k] = a + c; r[k + 8] = a - c; }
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
  float mx = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) { r[j] *= inv_s; mx = fmaxf(mx, fabsf(r[j])); }
  return mx;
}

__device__ __forceinline__ float warp_fwht256_inplace(float (&r)[8], int lane) {
#pragma unroll
  for (int i = 0; i < 8; i += 2) { const float a = r[i], c = r[i + 1]; r[i] = a + c; r[i + 1] = a - c; }
#pragma unroll
  for (int i = 0; i < 8; i += 4) {
    const float a0 = r[i + 0], c0 = r[i + 2]; r[i + 0] = a0 + c0; r[i + 2] = a0 - c0;
    const float a1 = r[i + 1], c1 = r[i + 3]; r[i + 1] = a1 + c1; r[i + 3] = a1 - c1;
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) { const float a = r[k], c = r[k + 4]; r[k] = a + c; r[k + 4] = a - c; }
#pragma unroll
  for (int m = 1; m <= 16; m <<= 1) {
    const bool hi = (lane & m) != 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float p = __shfl_xor_sync(0xFFFFFFFFu, r[j], m);
      r[j] = hi ? (p - r[j]) : (r[j] + p);
    }
  }
  constexpr float kInv16 = 1.0f / 16.0f;  // Exact 1 / sqrt(256)
  float mx = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) { r[j] *= kInv16; mx = fmaxf(mx, fabsf(r[j])); }
  return mx;
}

// Zero-SMEM, Zero-DRAM-Spill Fused SwiGLU / GeGLU + FWHT-512 + A8 Quantization for ALL K <= 32768!
// Covers Muse-Glimmer (19968), Gemma 4 31B (21504), Qwen3-32B (25600), and Llama-3.3-70B (28672)
// 100% in registers (MAX_PASSES=1 for K<=16384; MAX_PASSES=2 for K<=32768) -> ZERO SMEM & ZERO f32_buf spill!
template <int NTHREADS, int MAX_PASSES>
__global__ void __launch_bounds__(NTHREADS, (NTHREADS <= 512) ? 2 : 1) m5_fitq1_glu_rot512_reg_a8_kernel(
    const float* __restrict__ gate, const float* __restrict__ up, const uint32_t* __restrict__ sign_in,
    int R, int K, bool is_geglu,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum) {
  constexpr int kWarps = NTHREADS >> 5;
  __shared__ float sm_rmax[kWarps];
  __shared__ int32_t sm_rsum[kWarps];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 9;
  const float* grow = gate + static_cast<int64_t>(row) * K;
  const float* urow = up + static_cast<int64_t>(row) * K;
  const bool g_align16 = ((reinterpret_cast<uintptr_t>(grow) | reinterpret_cast<uintptr_t>(urow)) & 15u) == 0u;
  const int sh = (lane & 1) << 4;

  float r[MAX_PASSES][16];
  float loc_max = 0.0f;
#pragma unroll
  for (int p = 0; p < MAX_PASSES; ++p) {
    const int blk = warp + p * kWarps;
    if (blk < n_blks) {
      const int base = (blk << 9) + (lane << 4);
      if (g_align16) {
        const float4* gp4 = reinterpret_cast<const float4*>(grow + base);
        const float4* up4 = reinterpret_cast<const float4*>(urow + base);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float4 gv = __ldg(gp4 + q);
          const float4 uv = __ldg(up4 + q);
          r[p][q * 4 + 0] = fitq1_glu_elem(gv.x, uv.x, is_geglu);
          r[p][q * 4 + 1] = fitq1_glu_elem(gv.y, uv.y, is_geglu);
          r[p][q * 4 + 2] = fitq1_glu_elem(gv.z, uv.z, is_geglu);
          r[p][q * 4 + 3] = fitq1_glu_elem(gv.w, uv.w, is_geglu);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) r[p][j] = fitq1_glu_elem(__ldg(grow + base + j), __ldg(urow + base + j), is_geglu);
      }
      const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        if ((sw >> (sh + j)) & 1u) r[p][j] = -r[p][j];
      }
      loc_max = fmaxf(loc_max, warp_fwht512_inplace(r[p], lane));
    }
  }

  const float amax = fmaxf(cta_reduce_max_nt<NTHREADS>(loc_max, sm_rmax, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;
  int8_t* dst_row = x_i8 + static_cast<int64_t>(row) * K;
#pragma unroll
  for (int p = 0; p < MAX_PASSES; ++p) {
    const int blk = warp + p * kWarps;
    if (blk < n_blks) {
      const int base = (blk << 9) + (lane << 4);
      const uint32_t w0 = fitq1_quant_pack4(r[p][0], r[p][1], r[p][2], r[p][3], inv_s_q, loc_sum);
      const uint32_t w1 = fitq1_quant_pack4(r[p][4], r[p][5], r[p][6], r[p][7], inv_s_q, loc_sum);
      const uint32_t w2 = fitq1_quant_pack4(r[p][8], r[p][9], r[p][10], r[p][11], inv_s_q, loc_sum);
      const uint32_t w3 = fitq1_quant_pack4(r[p][12], r[p][13], r[p][14], r[p][15], inv_s_q, loc_sum);
      fitq1_store_i8x16(dst_row + base, w0, w1, w2, w3);
    }
  }
  const int32_t tot_sum = cta_reduce_sum_i32_nt<NTHREADS>(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    x_scale[row] = amax * (1.0f / 127.0f);
    x_sum[row] = tot_sum;
  }
}

// Zero-SMEM Fused SwiGLU / GeGLU + FWHT-256 + A8 Quantization for K <= 16384 (K % 256 == 0).
template <int NTHREADS, int MAX_PASSES>
__global__ void __launch_bounds__(NTHREADS, (NTHREADS <= 512) ? 2 : 1) m5_fitq1_glu_rot256_reg_a8_kernel(
    const float* __restrict__ gate, const float* __restrict__ up, const uint32_t* __restrict__ sign_in,
    int R, int K, bool is_geglu,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum) {
  constexpr int kWarps = NTHREADS >> 5;
  __shared__ float sm_rmax[kWarps];
  __shared__ int32_t sm_rsum[kWarps];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 8;
  const float* grow = gate + static_cast<int64_t>(row) * K;
  const float* urow = up + static_cast<int64_t>(row) * K;
  const bool g_align16 = ((reinterpret_cast<uintptr_t>(grow) | reinterpret_cast<uintptr_t>(urow)) & 15u) == 0u;
  const int sh = (lane & 3) << 3;

  float r[MAX_PASSES][8];
  float loc_max = 0.0f;
#pragma unroll
  for (int p = 0; p < MAX_PASSES; ++p) {
    const int blk = warp + p * kWarps;
    if (blk < n_blks) {
      const int base = (blk << 8) + (lane << 3);
      if (g_align16) {
        const float4* gp4 = reinterpret_cast<const float4*>(grow + base);
        const float4* up4 = reinterpret_cast<const float4*>(urow + base);
        const float4 gv0 = __ldg(gp4 + 0), gv1 = __ldg(gp4 + 1);
        const float4 uv0 = __ldg(up4 + 0), uv1 = __ldg(up4 + 1);
        r[p][0] = fitq1_glu_elem(gv0.x, uv0.x, is_geglu); r[p][1] = fitq1_glu_elem(gv0.y, uv0.y, is_geglu);
        r[p][2] = fitq1_glu_elem(gv0.z, uv0.z, is_geglu); r[p][3] = fitq1_glu_elem(gv0.w, uv0.w, is_geglu);
        r[p][4] = fitq1_glu_elem(gv1.x, uv1.x, is_geglu); r[p][5] = fitq1_glu_elem(gv1.y, uv1.y, is_geglu);
        r[p][6] = fitq1_glu_elem(gv1.z, uv1.z, is_geglu); r[p][7] = fitq1_glu_elem(gv1.w, uv1.w, is_geglu);
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) r[p][j] = fitq1_glu_elem(__ldg(grow + base + j), __ldg(urow + base + j), is_geglu);
      }
      const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if ((sw >> (sh + j)) & 1u) r[p][j] = -r[p][j];
      }
      loc_max = fmaxf(loc_max, warp_fwht256_inplace(r[p], lane));
    }
  }

  const float amax = fmaxf(cta_reduce_max_nt<NTHREADS>(loc_max, sm_rmax, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;
  int8_t* dst_row = x_i8 + static_cast<int64_t>(row) * K;
#pragma unroll
  for (int p = 0; p < MAX_PASSES; ++p) {
    const int blk = warp + p * kWarps;
    if (blk < n_blks) {
      const int base = (blk << 8) + (lane << 3);
      const uint32_t w0 = fitq1_quant_pack4(r[p][0], r[p][1], r[p][2], r[p][3], inv_s_q, loc_sum);
      const uint32_t w1 = fitq1_quant_pack4(r[p][4], r[p][5], r[p][6], r[p][7], inv_s_q, loc_sum);
      fitq1_store_i8x8(dst_row + base, w0, w1);
    }
  }
  const int32_t tot_sum = cta_reduce_sum_i32_nt<NTHREADS>(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    x_scale[row] = amax * (1.0f / 127.0f);
    x_sum[row] = tot_sum;
  }
}

// Zero-SMEM Register-Resident FWHT-512 + A8 Quantization for 8192 < K <= 32768 (0 SMEM, 0 global f32_buf spill!).
template <int MAX_PASSES>
__global__ void __launch_bounds__(1024, 1) m5_fitq1_rot512_reg_1024t_kernel(
    const float* __restrict__ x, const uint32_t* __restrict__ sign_in,
    int R, int K, bool apply_relu2, float clamp_c,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum) {
  constexpr int kWarps = 32;
  __shared__ float sm_rmax[kWarps];
  __shared__ int32_t sm_rsum[kWarps];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 9;
  const float* xrow = x + static_cast<int64_t>(row) * K;
  const bool x_align16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
  const int sh = (lane & 1) << 4;

  float r[MAX_PASSES][16];
  float loc_max = 0.0f;
#pragma unroll
  for (int p = 0; p < MAX_PASSES; ++p) {
    const int blk = warp + p * kWarps;
    if (blk < n_blks) {
      const int base = (blk << 9) + (lane << 4);
      if (x_align16) {
        const float4* p4 = reinterpret_cast<const float4*>(xrow + base);
        const float4 v0 = __ldg(p4 + 0), v1 = __ldg(p4 + 1), v2 = __ldg(p4 + 2), v3 = __ldg(p4 + 3);
        r[p][0] = v0.x; r[p][1] = v0.y; r[p][2] = v0.z; r[p][3] = v0.w;
        r[p][4] = v1.x; r[p][5] = v1.y; r[p][6] = v1.z; r[p][7] = v1.w;
        r[p][8] = v2.x; r[p][9] = v2.y; r[p][10] = v2.z; r[p][11] = v2.w;
        r[p][12] = v3.x; r[p][13] = v3.y; r[p][14] = v3.z; r[p][15] = v3.w;
      } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) r[p][j] = __ldg(xrow + base + j);
      }
      const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        float v = r[p][j];
        if (apply_relu2) v = clamped_relu2_pade(v, clamp_c);
        if ((sw >> (sh + j)) & 1u) v = -v;
        r[p][j] = v;
      }
      loc_max = fmaxf(loc_max, warp_fwht512_inplace(r[p], lane));
    }
  }

  const float amax = fmaxf(cta_reduce_max_nt<1024>(loc_max, sm_rmax, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;
  int8_t* dst_row = x_i8 + static_cast<int64_t>(row) * K;
#pragma unroll
  for (int p = 0; p < MAX_PASSES; ++p) {
    const int blk = warp + p * kWarps;
    if (blk < n_blks) {
      const int base = (blk << 9) + (lane << 4);
      const uint32_t w0 = fitq1_quant_pack4(r[p][0], r[p][1], r[p][2], r[p][3], inv_s_q, loc_sum);
      const uint32_t w1 = fitq1_quant_pack4(r[p][4], r[p][5], r[p][6], r[p][7], inv_s_q, loc_sum);
      const uint32_t w2 = fitq1_quant_pack4(r[p][8], r[p][9], r[p][10], r[p][11], inv_s_q, loc_sum);
      const uint32_t w3 = fitq1_quant_pack4(r[p][12], r[p][13], r[p][14], r[p][15], inv_s_q, loc_sum);
      fitq1_store_i8x16(dst_row + base, w0, w1, w2, w3);
    }
  }
  const int32_t tot_sum = cta_reduce_sum_i32_nt<1024>(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    x_scale[row] = amax * (1.0f / 127.0f);
    x_sum[row] = tot_sum;
  }
}

// Zero-SMEM Register-Resident FWHT-256 + A8 Quantization for K <= 8192 (Gemma 4 31B K=5376, Gemma 4 12B K=3840!).
template <int NTHREADS>
__global__ void __launch_bounds__(NTHREADS, (NTHREADS <= 512) ? 2 : 1) m5_fitq1_rot256_a8_reg_kernel(
    const float* __restrict__ x, const uint32_t* __restrict__ sign_in,
    int R, int K, bool apply_relu2, float clamp_c,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum,
    const float* __restrict__ gate_mul = nullptr) {
  constexpr int kWarps = NTHREADS >> 5;
  __shared__ float sm_rmax[kWarps];
  __shared__ int32_t sm_rsum[kWarps];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 8;
  const float* xrow = x + static_cast<int64_t>(row) * K;
  const float* grow = gate_mul ? (gate_mul + static_cast<int64_t>(row) * K) : nullptr;
  const bool x_align16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
  const bool g_align16 = (reinterpret_cast<uintptr_t>(grow) & 15u) == 0u;

  float r[8];
  float loc_max = 0.0f;
  if (warp < n_blks) {
    const int base = (warp << 8) + (lane << 3);
    if (x_align16) {
      const float4* p4 = reinterpret_cast<const float4*>(xrow + base);
      const float4 v0 = __ldg(p4 + 0), v1 = __ldg(p4 + 1);
      r[0] = v0.x; r[1] = v0.y; r[2] = v0.z; r[3] = v0.w;
      r[4] = v1.x; r[5] = v1.y; r[6] = v1.z; r[7] = v1.w;
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) r[j] = __ldg(xrow + base + j);
    }
    if (grow) {
      if (g_align16) {
        const float4* g4 = reinterpret_cast<const float4*>(grow + base);
        const float4 gv0 = __ldg(g4 + 0), gv1 = __ldg(g4 + 1);
        r[0] *= 1.0f / (1.0f + expf(-gv0.x)); r[1] *= 1.0f / (1.0f + expf(-gv0.y));
        r[2] *= 1.0f / (1.0f + expf(-gv0.z)); r[3] *= 1.0f / (1.0f + expf(-gv0.w));
        r[4] *= 1.0f / (1.0f + expf(-gv1.x)); r[5] *= 1.0f / (1.0f + expf(-gv1.y));
        r[6] *= 1.0f / (1.0f + expf(-gv1.z)); r[7] *= 1.0f / (1.0f + expf(-gv1.w));
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) r[j] *= 1.0f / (1.0f + expf(-__ldg(grow + base + j)));
      }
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
    loc_max = warp_fwht256_inplace(r, lane);
  }
  const float amax = fmaxf(cta_reduce_max_nt<NTHREADS>(loc_max, sm_rmax, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;
  if (warp < n_blks) {
    const int base = (warp << 8) + (lane << 3);
    const uint32_t w0 = fitq1_quant_pack4(r[0], r[1], r[2], r[3], inv_s_q, loc_sum);
    const uint32_t w1 = fitq1_quant_pack4(r[4], r[5], r[6], r[7], inv_s_q, loc_sum);
    fitq1_store_i8x8(x_i8 + static_cast<int64_t>(row) * K + base, w0, w1);
  }
  const int32_t tot_sum = cta_reduce_sum_i32_nt<NTHREADS>(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    x_scale[row] = amax * (1.0f / 127.0f);
    x_sum[row] = tot_sum;
  }
}

// Zero-SMEM Register-Resident Fused RMSNorm + FWHT-256 + A8 Quantization for K <= 8192 (Gemma 4 31B/12B!).
template <int NTHREADS>
__global__ void __launch_bounds__(NTHREADS, (NTHREADS <= 512) ? 2 : 1) m5_fitq1_rmsnorm_rot256_a8_reg_kernel(
    const float* __restrict__ x, const float* __restrict__ norm_w, float rms_eps, bool add_unit_offset,
    const uint32_t* __restrict__ sign_in, int R, int K,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum,
    float* __restrict__ x_norm_out) {
  constexpr int kWarps = NTHREADS >> 5;
  __shared__ float sm_red[kWarps];
  __shared__ int32_t sm_rsum[kWarps];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 8;

  const float* xrow = x + static_cast<int64_t>(row) * K;
  const bool x_align16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
  const bool w_align16 = (reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u;

  float r[8];
  float loc_sq = 0.0f;
  if (warp < n_blks) {
    const int base = (warp << 8) + (lane << 3);
    if (x_align16) {
      const float4* p4 = reinterpret_cast<const float4*>(xrow + base);
      const float4 v0 = __ldg(p4 + 0), v1 = __ldg(p4 + 1);
      r[0] = v0.x; r[1] = v0.y; r[2] = v0.z; r[3] = v0.w;
      r[4] = v1.x; r[5] = v1.y; r[6] = v1.z; r[7] = v1.w;
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) r[j] = __ldg(xrow + base + j);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) loc_sq = __fmaf_rn(r[j], r[j], loc_sq);
  }
  const float tot_sq = cta_reduce_sum_f32_nt<NTHREADS>(loc_sq, sm_red, tid);
  const float inv_rms = rsqrtf(tot_sq / static_cast<float>(K) + rms_eps);

  float loc_max = 0.0f;
  if (warp < n_blks) {
    const int base = (warp << 8) + (lane << 3);
    if (norm_w) {
      if (w_align16) {
        const float4* w4 = reinterpret_cast<const float4*>(norm_w + base);
        const float4 wv0 = __ldg(w4 + 0), wv1 = __ldg(w4 + 1);
        const float ws[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) r[j] *= inv_rms * (add_unit_offset ? (1.0f + ws[j]) : ws[j]);
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float w = __ldg(norm_w + base + j);
          r[j] *= inv_rms * (add_unit_offset ? (1.0f + w) : w);
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) r[j] *= inv_rms;
    }
    if (x_norm_out) {
      float* xn = x_norm_out + static_cast<int64_t>(row) * K + base;
      if ((reinterpret_cast<uintptr_t>(xn) & 15u) == 0u) {
        float4* n4 = reinterpret_cast<float4*>(xn);
        n4[0] = make_float4(r[0], r[1], r[2], r[3]);
        n4[1] = make_float4(r[4], r[5], r[6], r[7]);
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) xn[j] = r[j];
      }
    }
    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = (lane & 3) << 3;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if ((sw >> (sh + j)) & 1u) r[j] = -r[j];
    }
    loc_max = warp_fwht256_inplace(r, lane);
  }
  const float amax = fmaxf(cta_reduce_max_nt<NTHREADS>(loc_max, sm_red, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;
  if (warp < n_blks) {
    const int base = (warp << 8) + (lane << 3);
    const uint32_t w0 = fitq1_quant_pack4(r[0], r[1], r[2], r[3], inv_s_q, loc_sum);
    const uint32_t w1 = fitq1_quant_pack4(r[4], r[5], r[6], r[7], inv_s_q, loc_sum);
    fitq1_store_i8x8(x_i8 + static_cast<int64_t>(row) * K + base, w0, w1);
  }
  const int32_t tot_sum = cta_reduce_sum_i32_nt<NTHREADS>(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    x_scale[row] = amax * (1.0f / 127.0f);
    x_sum[row] = tot_sum;
  }
}

// Zero-SMEM Register-Resident Fused 4-Norm Post-Sublayer RMSNorm + Residual + layer_scalar + Next Pre-RMSNorm
// + FWHT-256 + A8 Quantization for K <= 8192 (Gemma 4 31B K=5376, Gemma 4 12B K=3840!).
template <int NTHREADS>
__global__ void __launch_bounds__(NTHREADS, (NTHREADS <= 512) ? 2 : 1) m5_fitq1_postnorm_res_rmsnorm_rot256_a8_reg_kernel(
    float* __restrict__ x_res, const float* __restrict__ proj_a, const float* __restrict__ proj_b,
    const float* __restrict__ post_norm_w, const float* __restrict__ layer_scalar_ptr, float post_eps,
    const float* __restrict__ next_norm_w, float next_eps, bool add_unit_offset,
    const uint32_t* __restrict__ sign_in, int R, int K,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum) {
  constexpr int kWarps = NTHREADS >> 5;
  __shared__ float sm_red[kWarps];
  __shared__ int32_t sm_rsum[kWarps];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 8;

  float* xrow = x_res + static_cast<int64_t>(row) * K;
  const float* arow = proj_a + static_cast<int64_t>(row) * K;
  const float* brow = proj_b ? (proj_b + static_cast<int64_t>(row) * K) : nullptr;
  const float l_scale = layer_scalar_ptr ? __ldg(layer_scalar_ptr) : 1.0f;

  float p[8];
  float loc_sq_p = 0.0f;
  if (warp < n_blks) {
    const int base = (warp << 8) + (lane << 3);
    if (!brow && (reinterpret_cast<uintptr_t>(arow) & 15u) == 0u) {
      const float4* a4 = reinterpret_cast<const float4*>(arow + base);
      const float4 v0 = __ldg(a4 + 0), v1 = __ldg(a4 + 1);
      p[0] = v0.x; p[1] = v0.y; p[2] = v0.z; p[3] = v0.w;
      p[4] = v1.x; p[5] = v1.y; p[6] = v1.z; p[7] = v1.w;
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) p[j] = __ldg(arow + base + j) + (brow ? brow[base + j] : 0.0f);
    }
    if (post_norm_w) {
#pragma unroll
      for (int j = 0; j < 8; ++j) loc_sq_p = __fmaf_rn(p[j], p[j], loc_sq_p);
    }
  }
  float inv_p = 1.0f;
  if (post_norm_w) {
    const float tot_sq_p = cta_reduce_sum_f32_nt<NTHREADS>(loc_sq_p, sm_red, tid);
    inv_p = rsqrtf(tot_sq_p / static_cast<float>(K) + post_eps);
  }

  float r[8];
  float loc_sq_x = 0.0f;
  if (warp < n_blks) {
    const int base = (warp << 8) + (lane << 3);
    const bool x_align16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
    if (x_align16) {
      const float4* x4 = reinterpret_cast<const float4*>(xrow + base);
      const float4 xv0 = x4[0], xv1 = x4[1];
      r[0] = xv0.x; r[1] = xv0.y; r[2] = xv0.z; r[3] = xv0.w;
      r[4] = xv1.x; r[5] = xv1.y; r[6] = xv1.z; r[7] = xv1.w;
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) r[j] = xrow[base + j];
    }
    if (post_norm_w) {
      if ((reinterpret_cast<uintptr_t>(post_norm_w) & 15u) == 0u) {
        const float4* pw4 = reinterpret_cast<const float4*>(post_norm_w + base);
        const float4 w0 = __ldg(pw4 + 0), w1 = __ldg(pw4 + 1);
        const float pw[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float nw = add_unit_offset ? (1.0f + pw[j]) : pw[j];
          r[j] = (r[j] + p[j] * (inv_p * nw)) * l_scale;
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float raw_w = __ldg(post_norm_w + base + j);
          const float nw = add_unit_offset ? (1.0f + raw_w) : raw_w;
          r[j] = (r[j] + p[j] * (inv_p * nw)) * l_scale;
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) r[j] = (r[j] + p[j]) * l_scale;
    }
    if (x_align16) {
      float4* x4 = reinterpret_cast<float4*>(xrow + base);
      x4[0] = make_float4(r[0], r[1], r[2], r[3]);
      x4[1] = make_float4(r[4], r[5], r[6], r[7]);
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) xrow[base + j] = r[j];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) loc_sq_x = __fmaf_rn(r[j], r[j], loc_sq_x);
  }
  const float tot_sq_x = cta_reduce_sum_f32_nt<NTHREADS>(loc_sq_x, sm_red, tid);
  const float inv_rms = rsqrtf(tot_sq_x / static_cast<float>(K) + next_eps);

  float loc_max = 0.0f;
  if (warp < n_blks) {
    const int base = (warp << 8) + (lane << 3);
    if (next_norm_w) {
      if ((reinterpret_cast<uintptr_t>(next_norm_w) & 15u) == 0u) {
        const float4* w4 = reinterpret_cast<const float4*>(next_norm_w + base);
        const float4 wv0 = __ldg(w4 + 0), wv1 = __ldg(w4 + 1);
        const float ws[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) r[j] *= inv_rms * (add_unit_offset ? (1.0f + ws[j]) : ws[j]);
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float raw_w = __ldg(next_norm_w + base + j);
          r[j] *= inv_rms * (add_unit_offset ? (1.0f + raw_w) : raw_w);
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) r[j] *= inv_rms;
    }
    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = (lane & 3) << 3;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if ((sw >> (sh + j)) & 1u) r[j] = -r[j];
    }
    loc_max = warp_fwht256_inplace(r, lane);
  }
  const float amax = fmaxf(cta_reduce_max_nt<NTHREADS>(loc_max, sm_red, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;
  if (warp < n_blks) {
    const int base = (warp << 8) + (lane << 3);
    const uint32_t w0 = fitq1_quant_pack4(r[0], r[1], r[2], r[3], inv_s_q, loc_sum);
    const uint32_t w1 = fitq1_quant_pack4(r[4], r[5], r[6], r[7], inv_s_q, loc_sum);
    fitq1_store_i8x8(x_i8 + static_cast<int64_t>(row) * K + base, w0, w1);
  }
  const int32_t tot_sum = cta_reduce_sum_i32_nt<NTHREADS>(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    x_scale[row] = amax * (1.0f / 127.0f);
    x_sum[row] = tot_sum;
  }
}

// Universal Zero-SMEM Fused Split-KV FlashAttention Combine (`n_splits <= 16`, `head_dim` in {128,256,512}, `K <= 8192`)
// + Optional Sigmoid Gate (`gate` may be nullptr!) + FWHT-(256|512) + A8 Quantization directly into `o_proj`!
template <int ROT_B, int NTHREADS>
__global__ void __launch_bounds__(NTHREADS, (NTHREADS <= 512) ? 2 : 1) m5_fitq1_flash_combine_rot_a8_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_m, const float* __restrict__ part_l,
    int n_splits, int n_head, int head_dim, const float* __restrict__ gate, const uint32_t* __restrict__ sign_in,
    int R, int K, int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum) {
  static_assert(ROT_B == 256 || ROT_B == 512, "ROT_B must be 256 or 512");
  constexpr int kWarps = NTHREADS >> 5;
  constexpr int kE = ROT_B >> 5;  // 8 or 16
  __shared__ float sm_w[64][16];  // 4 KiB: precomputed normalized split weights -> 0 B local stack frame & 8-16x fewer expf()!
  __shared__ float sm_rmax[kWarps];
  __shared__ int32_t sm_rsum[kWarps];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K / ROT_B;

  if (tid < n_head) {
    const size_t ml_base = static_cast<size_t>(row * n_head + tid) * static_cast<size_t>(n_splits);
    float g_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
      const float pm = __ldg(part_m + ml_base + sp);
      const float pl = __ldg(part_l + ml_base + sp);
      if (pl > 0.0f) g_max = fmaxf(g_max, pm);
    }
    float g_sum = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
      const float pm = __ldg(part_m + ml_base + sp);
      const float pl = __ldg(part_l + ml_base + sp);
      const float w = (pl > 0.0f) ? expf(pm - g_max) : 0.0f;
      sm_w[tid][sp] = w;
      g_sum += pl * w;
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
      sm_w[tid][sp] *= inv_sum;
    }
  }
  __syncthreads();

  float r[kE];
  float loc_max = 0.0f;
  if (warp < n_blks) {
    const int base = warp * ROT_B + lane * kE;
    const int h = base / head_dim;
    const int d_off = base - h * head_dim;
    const size_t ml_base = static_cast<size_t>(row * n_head + h) * static_cast<size_t>(n_splits);

#pragma unroll
    for (int j = 0; j < kE; ++j) r[j] = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
      const float w = sm_w[h][sp];
      if (w != 0.0f) {
        const float4* po4 = reinterpret_cast<const float4*>(
            part_o + (ml_base + sp) * static_cast<size_t>(head_dim) + d_off);
#pragma unroll
        for (int q = 0; q < kE / 4; ++q) {
          const float4 v = __ldg(po4 + q);
          r[q * 4 + 0] = __fmaf_rn(v.x, w, r[q * 4 + 0]);
          r[q * 4 + 1] = __fmaf_rn(v.y, w, r[q * 4 + 1]);
          r[q * 4 + 2] = __fmaf_rn(v.z, w, r[q * 4 + 2]);
          r[q * 4 + 3] = __fmaf_rn(v.w, w, r[q * 4 + 3]);
        }
      }
    }
    if (gate) {
      const float* grow = gate + static_cast<int64_t>(row) * K + base;
      if ((reinterpret_cast<uintptr_t>(grow) & 15u) == 0u) {
        const float4* g4 = reinterpret_cast<const float4*>(grow);
#pragma unroll
        for (int q = 0; q < kE / 4; ++q) {
          const float4 gv = __ldg(g4 + q);
          r[q * 4 + 0] /= (1.0f + expf(-gv.x));
          r[q * 4 + 1] /= (1.0f + expf(-gv.y));
          r[q * 4 + 2] /= (1.0f + expf(-gv.z));
          r[q * 4 + 3] /= (1.0f + expf(-gv.w));
        }
      } else {
#pragma unroll
        for (int j = 0; j < kE; ++j) r[j] /= (1.0f + expf(-__ldg(grow + j)));
      }
    }

    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = (ROT_B == 512) ? ((lane & 1) << 4) : ((lane & 3) << 3);
#pragma unroll
    for (int j = 0; j < kE; ++j) {
      if ((sw >> (sh + j)) & 1u) r[j] = -r[j];
    }
    if constexpr (ROT_B == 512) {
      loc_max = warp_fwht512_inplace(r, lane);
    } else {
      loc_max = warp_fwht256_inplace(r, lane);
    }
  }

  const float amax = fmaxf(cta_reduce_max_nt<NTHREADS>(loc_max, sm_rmax, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;
  if (warp < n_blks) {
    const int base = warp * ROT_B + lane * kE;
    int8_t* dst = x_i8 + static_cast<int64_t>(row) * K + base;
    if constexpr (ROT_B == 512) {
      const uint32_t w0 = fitq1_quant_pack4(r[0], r[1], r[2], r[3], inv_s_q, loc_sum);
      const uint32_t w1 = fitq1_quant_pack4(r[4], r[5], r[6], r[7], inv_s_q, loc_sum);
      const uint32_t w2 = fitq1_quant_pack4(r[8], r[9], r[10], r[11], inv_s_q, loc_sum);
      const uint32_t w3 = fitq1_quant_pack4(r[12], r[13], r[14], r[15], inv_s_q, loc_sum);
      fitq1_store_i8x16(dst, w0, w1, w2, w3);
    } else {
      const uint32_t w0 = fitq1_quant_pack4(r[0], r[1], r[2], r[3], inv_s_q, loc_sum);
      const uint32_t w1 = fitq1_quant_pack4(r[4], r[5], r[6], r[7], inv_s_q, loc_sum);
      fitq1_store_i8x8(dst, w0, w1);
    }
  }
  const int32_t tot_sum = cta_reduce_sum_i32_nt<NTHREADS>(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    x_scale[row] = amax * (1.0f / 127.0f);
    x_sum[row] = tot_sum;
  }
}

// Fused SwiGLU / GeGLU + Warp-Register FWHT-512 + A8 Quantization (0 global intermediate GLU write/read!).
// Templatized on NTHREADS (256 for K<=4096, 512 for 4096<K<12288, 1024=32 warps/SM for large K=19968 with 78 KiB SMEM!).
template <int NTHREADS>
__global__ void __launch_bounds__(NTHREADS, (NTHREADS <= 512) ? 2 : 1) m5_fitq1_glu_rot512_a8_kernel(
    const float* __restrict__ gate, const float* __restrict__ up, const uint32_t* __restrict__ sign_in,
    int R, int K, bool is_geglu, bool use_smem_stage,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum,
    float* f32_buf) {
  constexpr int kWarps = NTHREADS >> 5;
  extern __shared__ float sm_dyn[];
  __shared__ float sm_rmax[kWarps];
  __shared__ int32_t sm_rsum[kWarps];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 9;
  const float* grow = gate + static_cast<int64_t>(row) * K;
  const float* urow = up + static_cast<int64_t>(row) * K;
  const float inv_s = __fdiv_rn(1.0f, sqrtf(512.0f));
  const bool g_align16 = ((reinterpret_cast<uintptr_t>(grow) | reinterpret_cast<uintptr_t>(urow)) & 15u) == 0u;

  if constexpr (NTHREADS == 256) {
    if (K <= 4096) {
      float r[16];
      float loc_max = 0.0f;
      if (warp < n_blks) {
        const int base = (warp << 9) + (lane << 4);
        const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
        const int sh = (lane & 1) << 4;
        if (g_align16) {
          const float4* gp4 = reinterpret_cast<const float4*>(grow + base);
          const float4* up4 = reinterpret_cast<const float4*>(urow + base);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float4 gv = __ldg(gp4 + q);
            const float4 uv = __ldg(up4 + q);
            r[q * 4 + 0] = fitq1_glu_elem(gv.x, uv.x, is_geglu);
            r[q * 4 + 1] = fitq1_glu_elem(gv.y, uv.y, is_geglu);
            r[q * 4 + 2] = fitq1_glu_elem(gv.z, uv.z, is_geglu);
            r[q * 4 + 3] = fitq1_glu_elem(gv.w, uv.w, is_geglu);
          }
        } else {
#pragma unroll
          for (int j = 0; j < 16; ++j) r[j] = fitq1_glu_elem(__ldg(grow + base + j), __ldg(urow + base + j), is_geglu);
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          if ((sw >> (sh + j)) & 1u) r[j] = -r[j];
        }
#pragma unroll
        for (int i = 0; i < 16; i += 2) { const float a = r[i], c = r[i + 1]; r[i] = a + c; r[i + 1] = a - c; }
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
          const float a0 = r[i + 0], c0 = r[i + 2]; r[i + 0] = a0 + c0; r[i + 2] = a0 - c0;
          const float a1 = r[i + 1], c1 = r[i + 3]; r[i + 1] = a1 + c1; r[i + 3] = a1 - c1;
        }
#pragma unroll
        for (int i = 0; i < 16; i += 8) {
#pragma unroll
          for (int k = 0; k < 4; ++k) { const float a = r[i + k], c = r[i + k + 4]; r[i + k] = a + c; r[i + k + 4] = a - c; }
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) { const float a = r[k], c = r[k + 8]; r[k] = a + c; r[k + 8] = a - c; }
#pragma unroll
        for (int m = 1; m <= 16; m <<= 1) {
          const bool hi = (lane & m) != 0;
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            const float p = __shfl_xor_sync(0xFFFFFFFFu, r[j], m);
            r[j] = hi ? (p - r[j]) : (r[j] + p);
          }
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) { r[j] *= inv_s; loc_max = fmaxf(loc_max, fabsf(r[j])); }
      }
      const float amax = fmaxf(cta_reduce_max_nt<NTHREADS>(loc_max, sm_rmax, tid), 1e-8f);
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
        int8_t* dst = x_i8 + static_cast<int64_t>(row) * K + base;
        const uint32_t w0 = quant_pack4(r[0], r[1], r[2], r[3]);
        const uint32_t w1 = quant_pack4(r[4], r[5], r[6], r[7]);
        const uint32_t w2 = quant_pack4(r[8], r[9], r[10], r[11]);
        const uint32_t w3 = quant_pack4(r[12], r[13], r[14], r[15]);
        *reinterpret_cast<uint4*>(dst) = make_uint4(w0, w1, w2, w3);
      }
      const int32_t tot_sum = cta_reduce_sum_i32_nt<NTHREADS>(loc_sum, sm_rsum, tid);
      if (tid == 0) {
        x_scale[row] = amax * (1.0f / 127.0f);
        x_sum[row] = tot_sum;
      }
      return;
    }
  }

  float* stage_buf = use_smem_stage ? sm_dyn : (f32_buf + static_cast<int64_t>(row) * K);
  const bool t_align16 = (reinterpret_cast<uintptr_t>(stage_buf) & 15u) == 0u;
  float loc_max = 0.0f;

  for (int blk = warp; blk < n_blks; blk += kWarps) {
    float r[16];
    const int base = (blk << 9) + (lane << 4);
    if (g_align16) {
      const float4* gp4 = reinterpret_cast<const float4*>(grow + base);
      const float4* up4 = reinterpret_cast<const float4*>(urow + base);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 gv = __ldg(gp4 + q);
        const float4 uv = __ldg(up4 + q);
        r[q * 4 + 0] = fitq1_glu_elem(gv.x, uv.x, is_geglu);
        r[q * 4 + 1] = fitq1_glu_elem(gv.y, uv.y, is_geglu);
        r[q * 4 + 2] = fitq1_glu_elem(gv.z, uv.z, is_geglu);
        r[q * 4 + 3] = fitq1_glu_elem(gv.w, uv.w, is_geglu);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) r[j] = fitq1_glu_elem(__ldg(grow + base + j), __ldg(urow + base + j), is_geglu);
    }
    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = (lane & 1) << 4;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      if ((sw >> (sh + j)) & 1u) r[j] = -r[j];
    }
#pragma unroll
    for (int i = 0; i < 16; i += 2) { const float a = r[i], c = r[i + 1]; r[i] = a + c; r[i + 1] = a - c; }
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
      const float a0 = r[i + 0], c0 = r[i + 2]; r[i + 0] = a0 + c0; r[i + 2] = a0 - c0;
      const float a1 = r[i + 1], c1 = r[i + 3]; r[i + 1] = a1 + c1; r[i + 3] = a1 - c1;
    }
#pragma unroll
    for (int i = 0; i < 16; i += 8) {
#pragma unroll
      for (int k = 0; k < 4; ++k) { const float a = r[i + k], c = r[i + k + 4]; r[i + k] = a + c; r[i + k + 4] = a - c; }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) { const float a = r[k], c = r[k + 8]; r[k] = a + c; r[k + 8] = a - c; }
#pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
      const bool hi = (lane & m) != 0;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float p = __shfl_xor_sync(0xFFFFFFFFu, r[j], m);
        r[j] = hi ? (p - r[j]) : (r[j] + p);
      }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) { r[j] *= inv_s; loc_max = fmaxf(loc_max, fabsf(r[j])); }
    if (t_align16) {
      float4* d4 = reinterpret_cast<float4*>(stage_buf + base);
      d4[0] = make_float4(r[0], r[1], r[2], r[3]);
      d4[1] = make_float4(r[4], r[5], r[6], r[7]);
      d4[2] = make_float4(r[8], r[9], r[10], r[11]);
      d4[3] = make_float4(r[12], r[13], r[14], r[15]);
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) stage_buf[base + j] = r[j];
    }
  }

  const float amax = fmaxf(cta_reduce_max_nt<NTHREADS>(loc_max, sm_rmax, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;
  int8_t* dst_row = x_i8 + static_cast<int64_t>(row) * K;
  const bool d_align16 = (reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u;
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

  for (int blk = warp; blk < n_blks; blk += kWarps) {
    const int base = (blk << 9) + (lane << 4);
    float4 v0, v1, v2, v3;
    if (t_align16) {
      const float4* s4 = reinterpret_cast<const float4*>(stage_buf + base);
      v0 = s4[0]; v1 = s4[1]; v2 = s4[2]; v3 = s4[3];
    } else {
      const float* sp = stage_buf + base;
      v0 = make_float4(sp[0], sp[1], sp[2], sp[3]);
      v1 = make_float4(sp[4], sp[5], sp[6], sp[7]);
      v2 = make_float4(sp[8], sp[9], sp[10], sp[11]);
      v3 = make_float4(sp[12], sp[13], sp[14], sp[15]);
    }
    const uint32_t w0 = quant_pack4(v0.x, v0.y, v0.z, v0.w);
    const uint32_t w1 = quant_pack4(v1.x, v1.y, v1.z, v1.w);
    const uint32_t w2 = quant_pack4(v2.x, v2.y, v2.z, v2.w);
    const uint32_t w3 = quant_pack4(v3.x, v3.y, v3.z, v3.w);
    int8_t* dst = dst_row + base;
    if (d_align16) {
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
  const int32_t tot_sum = cta_reduce_sum_i32_nt<NTHREADS>(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    x_scale[row] = amax * (1.0f / 127.0f);
    x_sum[row] = tot_sum;
  }
}

// High-parallelism 512-thread (16-warp) FWHT-512 + A8 quantization for K <= 8192 (0-SMEM register-resident!)
// and K > 8192 (opt-in SMEM / f32_buf). Supports optional fused `gate_mul` (`x * sigmoid(gate)`).
__global__ void __launch_bounds__(512, 2) m5_fitq1_rot512_a8_512t_kernel(
    const float* __restrict__ x, const uint32_t* __restrict__ sign_in,
    int R, int K, bool apply_relu2, float clamp_c, bool use_smem_stage,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum,
    float* __restrict__ f32_buf, const float* __restrict__ gate_mul = nullptr) {
  extern __shared__ float sm_dyn[];
  __shared__ float sm_rmax[16];
  __shared__ int32_t sm_rsum[16];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 9;

  const float* xrow = x + static_cast<int64_t>(row) * K;
  const float* grow = gate_mul ? (gate_mul + static_cast<int64_t>(row) * K) : nullptr;
  const bool x_align16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
  const bool g_align16 = (reinterpret_cast<uintptr_t>(grow) & 15u) == 0u;
  const float inv_s = __fdiv_rn(1.0f, sqrtf(512.0f));
  int8_t* dst_row = x_i8 + static_cast<int64_t>(row) * K;
  const bool d_align16 = (reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u;

  auto quant_pack4_acc = [&](float f0, float f1, float f2, float f3, float inv_s_q, int32_t& loc_sum) -> uint32_t {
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

  // Zero-SMEM 100%-register-resident fast path for K <= 8192 (e.g. K=6656 = 13 blocks <= 16 warps!):
  // Each warp owns <= 1 block of 512 elements in r[16] -> ZERO SMEM write/read & higher CTA occupancy!
  if (n_blks <= 16) {
    float r[16];
    float loc_max = 0.0f;
    if (warp < n_blks) {
      const int base = (warp << 9) + (lane << 4);
      if (x_align16) {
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
      if (grow) {
        if (g_align16) {
          const float4* g4 = reinterpret_cast<const float4*>(grow + base);
          const float4 gv0 = __ldg(g4 + 0);
          const float4 gv1 = __ldg(g4 + 1);
          const float4 gv2 = __ldg(g4 + 2);
          const float4 gv3 = __ldg(g4 + 3);
          r[0] *= 1.0f / (1.0f + expf(-gv0.x)); r[1] *= 1.0f / (1.0f + expf(-gv0.y));
          r[2] *= 1.0f / (1.0f + expf(-gv0.z)); r[3] *= 1.0f / (1.0f + expf(-gv0.w));
          r[4] *= 1.0f / (1.0f + expf(-gv1.x)); r[5] *= 1.0f / (1.0f + expf(-gv1.y));
          r[6] *= 1.0f / (1.0f + expf(-gv1.z)); r[7] *= 1.0f / (1.0f + expf(-gv1.w));
          r[8] *= 1.0f / (1.0f + expf(-gv2.x)); r[9] *= 1.0f / (1.0f + expf(-gv2.y));
          r[10] *= 1.0f / (1.0f + expf(-gv2.z)); r[11] *= 1.0f / (1.0f + expf(-gv2.w));
          r[12] *= 1.0f / (1.0f + expf(-gv3.x)); r[13] *= 1.0f / (1.0f + expf(-gv3.y));
          r[14] *= 1.0f / (1.0f + expf(-gv3.z)); r[15] *= 1.0f / (1.0f + expf(-gv3.w));
        } else {
#pragma unroll
          for (int j = 0; j < 16; ++j) r[j] *= 1.0f / (1.0f + expf(-__ldg(grow + base + j)));
        }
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
#pragma unroll
      for (int i = 0; i < 16; i += 2) { const float a = r[i], c = r[i + 1]; r[i] = a + c; r[i + 1] = a - c; }
#pragma unroll
      for (int i = 0; i < 16; i += 4) {
        const float a0 = r[i + 0], c0 = r[i + 2]; r[i + 0] = a0 + c0; r[i + 2] = a0 - c0;
        const float a1 = r[i + 1], c1 = r[i + 3]; r[i + 1] = a1 + c1; r[i + 3] = a1 - c1;
      }
#pragma unroll
      for (int i = 0; i < 16; i += 8) {
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float a = r[i + k], c = r[i + k + 4]; r[i + k] = a + c; r[i + k + 4] = a - c; }
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) { const float a = r[k], c = r[k + 8]; r[k] = a + c; r[k + 8] = a - c; }
#pragma unroll
      for (int m = 1; m <= 16; m <<= 1) {
        const bool hi = (lane & m) != 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float p = __shfl_xor_sync(0xFFFFFFFFu, r[j], m);
          r[j] = hi ? (p - r[j]) : (r[j] + p);
        }
      }
#pragma unroll
      for (int j = 0; j < 16; ++j) { r[j] *= inv_s; loc_max = fmaxf(loc_max, fabsf(r[j])); }
    }
    const float amax = fmaxf(cta_reduce_max_nt<512>(loc_max, sm_rmax, tid), 1e-8f);
    const float inv_s_q = 127.0f / amax;
    int32_t loc_sum = 0;
    if (warp < n_blks) {
      const int base = (warp << 9) + (lane << 4);
      const uint32_t w0 = quant_pack4_acc(r[0], r[1], r[2], r[3], inv_s_q, loc_sum);
      const uint32_t w1 = quant_pack4_acc(r[4], r[5], r[6], r[7], inv_s_q, loc_sum);
      const uint32_t w2 = quant_pack4_acc(r[8], r[9], r[10], r[11], inv_s_q, loc_sum);
      const uint32_t w3 = quant_pack4_acc(r[12], r[13], r[14], r[15], inv_s_q, loc_sum);
      int8_t* dst = dst_row + base;
      if (d_align16) {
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
    const int32_t tot_sum = cta_reduce_sum_i32_nt<512>(loc_sum, sm_rsum, tid);
    if (tid == 0) {
      x_scale[row] = amax * (1.0f / 127.0f);
      x_sum[row] = tot_sum;
    }
    return;
  }

  float* stage_buf = use_smem_stage ? sm_dyn : (f32_buf + static_cast<int64_t>(row) * K);
  const bool t_align16 = (reinterpret_cast<uintptr_t>(stage_buf) & 15u) == 0u;
  float loc_max = 0.0f;

  for (int blk = warp; blk < n_blks; blk += 16) {
    float r[16];
    const int base = (blk << 9) + (lane << 4);
    if (x_align16) {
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
    if (grow) {
      if (g_align16) {
        const float4* g4 = reinterpret_cast<const float4*>(grow + base);
        const float4 gv0 = __ldg(g4 + 0);
        const float4 gv1 = __ldg(g4 + 1);
        const float4 gv2 = __ldg(g4 + 2);
        const float4 gv3 = __ldg(g4 + 3);
        r[0] *= 1.0f / (1.0f + expf(-gv0.x)); r[1] *= 1.0f / (1.0f + expf(-gv0.y));
        r[2] *= 1.0f / (1.0f + expf(-gv0.z)); r[3] *= 1.0f / (1.0f + expf(-gv0.w));
        r[4] *= 1.0f / (1.0f + expf(-gv1.x)); r[5] *= 1.0f / (1.0f + expf(-gv1.y));
        r[6] *= 1.0f / (1.0f + expf(-gv1.z)); r[7] *= 1.0f / (1.0f + expf(-gv1.w));
        r[8] *= 1.0f / (1.0f + expf(-gv2.x)); r[9] *= 1.0f / (1.0f + expf(-gv2.y));
        r[10] *= 1.0f / (1.0f + expf(-gv2.z)); r[11] *= 1.0f / (1.0f + expf(-gv2.w));
        r[12] *= 1.0f / (1.0f + expf(-gv3.x)); r[13] *= 1.0f / (1.0f + expf(-gv3.y));
        r[14] *= 1.0f / (1.0f + expf(-gv3.z)); r[15] *= 1.0f / (1.0f + expf(-gv3.w));
      } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) r[j] *= 1.0f / (1.0f + expf(-__ldg(grow + base + j)));
      }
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
#pragma unroll
    for (int i = 0; i < 16; i += 2) { const float a = r[i], c = r[i + 1]; r[i] = a + c; r[i + 1] = a - c; }
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
      const float a0 = r[i + 0], c0 = r[i + 2]; r[i + 0] = a0 + c0; r[i + 2] = a0 - c0;
      const float a1 = r[i + 1], c1 = r[i + 3]; r[i + 1] = a1 + c1; r[i + 3] = a1 - c1;
    }
#pragma unroll
    for (int i = 0; i < 16; i += 8) {
#pragma unroll
      for (int k = 0; k < 4; ++k) { const float a = r[i + k], c = r[i + k + 4]; r[i + k] = a + c; r[i + k + 4] = a - c; }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) { const float a = r[k], c = r[k + 8]; r[k] = a + c; r[k + 8] = a - c; }
#pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
      const bool hi = (lane & m) != 0;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float p = __shfl_xor_sync(0xFFFFFFFFu, r[j], m);
        r[j] = hi ? (p - r[j]) : (r[j] + p);
      }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) { r[j] *= inv_s; loc_max = fmaxf(loc_max, fabsf(r[j])); }
    if (t_align16) {
      float4* d4 = reinterpret_cast<float4*>(stage_buf + base);
      d4[0] = make_float4(r[0], r[1], r[2], r[3]);
      d4[1] = make_float4(r[4], r[5], r[6], r[7]);
      d4[2] = make_float4(r[8], r[9], r[10], r[11]);
      d4[3] = make_float4(r[12], r[13], r[14], r[15]);
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) stage_buf[base + j] = r[j];
    }
  }

  const float amax = fmaxf(cta_reduce_max_nt<512>(loc_max, sm_rmax, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;

  for (int blk = warp; blk < n_blks; blk += 16) {
    const int base = (blk << 9) + (lane << 4);
    float4 v0, v1, v2, v3;
    if (t_align16) {
      const float4* s4 = reinterpret_cast<const float4*>(stage_buf + base);
      v0 = s4[0]; v1 = s4[1]; v2 = s4[2]; v3 = s4[3];
    } else {
      const float* sp = stage_buf + base;
      v0 = make_float4(sp[0], sp[1], sp[2], sp[3]);
      v1 = make_float4(sp[4], sp[5], sp[6], sp[7]);
      v2 = make_float4(sp[8], sp[9], sp[10], sp[11]);
      v3 = make_float4(sp[12], sp[13], sp[14], sp[15]);
    }
    const uint32_t w0 = quant_pack4_acc(v0.x, v0.y, v0.z, v0.w, inv_s_q, loc_sum);
    const uint32_t w1 = quant_pack4_acc(v1.x, v1.y, v1.z, v1.w, inv_s_q, loc_sum);
    const uint32_t w2 = quant_pack4_acc(v2.x, v2.y, v2.z, v2.w, inv_s_q, loc_sum);
    const uint32_t w3 = quant_pack4_acc(v3.x, v3.y, v3.z, v3.w, inv_s_q, loc_sum);
    int8_t* dst = dst_row + base;
    if (d_align16) {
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
  const int32_t tot_sum = cta_reduce_sum_i32_nt<512>(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    x_scale[row] = amax * (1.0f / 127.0f);
    x_sum[row] = tot_sum;
  }
}

// Fused Zero-SMEM Register-Resident RMSNorm + FWHT-512 + A8 Quantization for K <= 8192 (K % 512 == 0):
// Eliminates global `x_norm` DRAM write+read AND 26 KiB SMEM staging across 105 norm+rot calls/step!
__global__ void __launch_bounds__(512, 2) m5_fitq1_rmsnorm_rot512_a8_512t_kernel(
    const float* __restrict__ x, const float* __restrict__ norm_w, float rms_eps, bool add_unit_offset,
    const uint32_t* __restrict__ sign_in, int R, int K,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum,
    float* __restrict__ x_norm_out) {
  __shared__ float sm_red[16];
  __shared__ int32_t sm_rsum[16];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 9;  // <= 16

  const float* xrow = x + static_cast<int64_t>(row) * K;
  const bool x_align16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
  const bool w_align16 = (reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u;

  float r[16];
  float loc_sq = 0.0f;
  if (warp < n_blks) {
    const int base = (warp << 9) + (lane << 4);
    if (x_align16) {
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
#pragma unroll
    for (int j = 0; j < 16; ++j) loc_sq = __fmaf_rn(r[j], r[j], loc_sq);
  }

  const float tot_sq = cta_reduce_sum_f32_nt<512>(loc_sq, sm_red, tid);
  const float inv_rms = rsqrtf(tot_sq / static_cast<float>(K) + rms_eps);

  float loc_max = 0.0f;
  if (warp < n_blks) {
    const int base = (warp << 9) + (lane << 4);
    if (norm_w) {
      if (w_align16) {
        const float4* w4 = reinterpret_cast<const float4*>(norm_w + base);
        const float4 wv0 = __ldg(w4 + 0);
        const float4 wv1 = __ldg(w4 + 1);
        const float4 wv2 = __ldg(w4 + 2);
        const float4 wv3 = __ldg(w4 + 3);
        const float ws[16] = {
            wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w,
            wv2.x, wv2.y, wv2.z, wv2.w, wv3.x, wv3.y, wv3.z, wv3.w};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float w = add_unit_offset ? (1.0f + ws[j]) : ws[j];
          r[j] *= inv_rms * w;
        }
      } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float w = add_unit_offset ? (1.0f + __ldg(norm_w + base + j)) : __ldg(norm_w + base + j);
          r[j] *= inv_rms * w;
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) r[j] *= inv_rms;
    }

    if (x_norm_out) {
      float* xn = x_norm_out + static_cast<int64_t>(row) * K + base;
      if ((reinterpret_cast<uintptr_t>(xn) & 15u) == 0u) {
        float4* n4 = reinterpret_cast<float4*>(xn);
        n4[0] = make_float4(r[0], r[1], r[2], r[3]);
        n4[1] = make_float4(r[4], r[5], r[6], r[7]);
        n4[2] = make_float4(r[8], r[9], r[10], r[11]);
        n4[3] = make_float4(r[12], r[13], r[14], r[15]);
      } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) xn[j] = r[j];
      }
    }

    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = (lane & 1) << 4;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      if ((sw >> (sh + j)) & 1u) r[j] = -r[j];
    }
#pragma unroll
    for (int i = 0; i < 16; i += 2) { const float a = r[i], c = r[i + 1]; r[i] = a + c; r[i + 1] = a - c; }
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
      const float a0 = r[i + 0], c0 = r[i + 2]; r[i + 0] = a0 + c0; r[i + 2] = a0 - c0;
      const float a1 = r[i + 1], c1 = r[i + 3]; r[i + 1] = a1 + c1; r[i + 3] = a1 - c1;
    }
#pragma unroll
    for (int i = 0; i < 16; i += 8) {
#pragma unroll
      for (int k = 0; k < 4; ++k) { const float a = r[i + k], c = r[i + k + 4]; r[i + k] = a + c; r[i + k + 4] = a - c; }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) { const float a = r[k], c = r[k + 8]; r[k] = a + c; r[k + 8] = a - c; }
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
    for (int j = 0; j < 16; ++j) { r[j] *= inv_s; loc_max = fmaxf(loc_max, fabsf(r[j])); }
  }

  const float amax = fmaxf(cta_reduce_max_nt<512>(loc_max, sm_red, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;
  if (warp < n_blks) {
    const int base = (warp << 9) + (lane << 4);
    auto qp4 = [&](float f0, float f1, float f2, float f3) -> uint32_t {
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
    const uint32_t w0 = qp4(r[0], r[1], r[2], r[3]);
    const uint32_t w1 = qp4(r[4], r[5], r[6], r[7]);
    const uint32_t w2 = qp4(r[8], r[9], r[10], r[11]);
    const uint32_t w3 = qp4(r[12], r[13], r[14], r[15]);
    int8_t* dst = x_i8 + static_cast<int64_t>(row) * K + base;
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
  const int32_t tot_sum = cta_reduce_sum_i32_nt<512>(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    x_scale[row] = amax * (1.0f / 127.0f);
    x_sum[row] = tot_sum;
  }
}

// Fused 4-Norm Post-Sublayer RMSNorm + Residual Update + Next Sublayer RMSNorm + FWHT-512 + A8 Quant (0 extra SMEM!).
__global__ void __launch_bounds__(512, 2) m5_fitq1_postnorm_res_rmsnorm_rot512_a8_512t_kernel(
    float* __restrict__ x_res, const float* __restrict__ proj_a, const float* __restrict__ proj_b,
    const float* __restrict__ post_norm_w, const float* __restrict__ layer_scalar_ptr, float post_eps,
    const float* __restrict__ next_norm_w, float next_eps, bool add_unit_offset,
    const uint32_t* __restrict__ sign_in, int R, int K,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum) {
  __shared__ float sm_red[16];
  __shared__ int32_t sm_rsum[16];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 9;  // <= 16

  float* xrow = x_res + static_cast<int64_t>(row) * K;
  const float* arow = proj_a + static_cast<int64_t>(row) * K;
  const float* brow = proj_b ? (proj_b + static_cast<int64_t>(row) * K) : nullptr;
  const float l_scale = layer_scalar_ptr ? __ldg(layer_scalar_ptr) : 1.0f;

  float p[16];
  float loc_sq_p = 0.0f;
  if (warp < n_blks) {
    const int base = (warp << 9) + (lane << 4);
    if (!brow && (reinterpret_cast<uintptr_t>(arow) & 15u) == 0u) {
      const float4* a4 = reinterpret_cast<const float4*>(arow + base);
      const float4 v0 = __ldg(a4 + 0);
      const float4 v1 = __ldg(a4 + 1);
      const float4 v2 = __ldg(a4 + 2);
      const float4 v3 = __ldg(a4 + 3);
      p[0] = v0.x; p[1] = v0.y; p[2] = v0.z; p[3] = v0.w;
      p[4] = v1.x; p[5] = v1.y; p[6] = v1.z; p[7] = v1.w;
      p[8] = v2.x; p[9] = v2.y; p[10] = v2.z; p[11] = v2.w;
      p[12] = v3.x; p[13] = v3.y; p[14] = v3.z; p[15] = v3.w;
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) p[j] = __ldg(arow + base + j) + (brow ? brow[base + j] : 0.0f);
    }
    if (post_norm_w) {
#pragma unroll
      for (int j = 0; j < 16; ++j) loc_sq_p = __fmaf_rn(p[j], p[j], loc_sq_p);
    }
  }

  float inv_p = 1.0f;
  if (post_norm_w) {
    const float tot_sq_p = cta_reduce_sum_f32_nt<512>(loc_sq_p, sm_red, tid);
    inv_p = rsqrtf(tot_sq_p / static_cast<float>(K) + post_eps);
  }

  float r[16];
  float loc_sq_x = 0.0f;
  if (warp < n_blks) {
    const int base = (warp << 9) + (lane << 4);
    const bool x_align16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
    if (x_align16) {
      const float4* x4 = reinterpret_cast<const float4*>(xrow + base);
      const float4 xv0 = x4[0], xv1 = x4[1], xv2 = x4[2], xv3 = x4[3];
      r[0] = xv0.x; r[1] = xv0.y; r[2] = xv0.z; r[3] = xv0.w;
      r[4] = xv1.x; r[5] = xv1.y; r[6] = xv1.z; r[7] = xv1.w;
      r[8] = xv2.x; r[9] = xv2.y; r[10] = xv2.z; r[11] = xv2.w;
      r[12] = xv3.x; r[13] = xv3.y; r[14] = xv3.z; r[15] = xv3.w;
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) r[j] = xrow[base + j];
    }

    if (post_norm_w) {
      if ((reinterpret_cast<uintptr_t>(post_norm_w) & 15u) == 0u) {
        const float4* pw4 = reinterpret_cast<const float4*>(post_norm_w + base);
        const float4 w0 = __ldg(pw4 + 0), w1 = __ldg(pw4 + 1), w2 = __ldg(pw4 + 2), w3 = __ldg(pw4 + 3);
        const float pw[16] = {
            w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w,
            w2.x, w2.y, w2.z, w2.w, w3.x, w3.y, w3.z, w3.w};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float nw = add_unit_offset ? (1.0f + pw[j]) : pw[j];
          r[j] = (r[j] + p[j] * (inv_p * nw)) * l_scale;
        }
      } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float raw_w = __ldg(post_norm_w + base + j);
          const float nw = add_unit_offset ? (1.0f + raw_w) : raw_w;
          r[j] = (r[j] + p[j] * (inv_p * nw)) * l_scale;
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) r[j] = (r[j] + p[j]) * l_scale;
    }

    if (x_align16) {
      float4* x4 = reinterpret_cast<float4*>(xrow + base);
      x4[0] = make_float4(r[0], r[1], r[2], r[3]);
      x4[1] = make_float4(r[4], r[5], r[6], r[7]);
      x4[2] = make_float4(r[8], r[9], r[10], r[11]);
      x4[3] = make_float4(r[12], r[13], r[14], r[15]);
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) xrow[base + j] = r[j];
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) loc_sq_x = __fmaf_rn(r[j], r[j], loc_sq_x);
  }

  const float tot_sq_x = cta_reduce_sum_f32_nt<512>(loc_sq_x, sm_red, tid);
  const float inv_rms = rsqrtf(tot_sq_x / static_cast<float>(K) + next_eps);

  float loc_max = 0.0f;
  if (warp < n_blks) {
    const int base = (warp << 9) + (lane << 4);
    if (next_norm_w) {
      if ((reinterpret_cast<uintptr_t>(next_norm_w) & 15u) == 0u) {
        const float4* w4 = reinterpret_cast<const float4*>(next_norm_w + base);
        const float4 wv0 = __ldg(w4 + 0), wv1 = __ldg(w4 + 1), wv2 = __ldg(w4 + 2), wv3 = __ldg(w4 + 3);
        const float ws[16] = {
            wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w,
            wv2.x, wv2.y, wv2.z, wv2.w, wv3.x, wv3.y, wv3.z, wv3.w};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float w = add_unit_offset ? (1.0f + ws[j]) : ws[j];
          r[j] *= inv_rms * w;
        }
      } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float raw_w = __ldg(next_norm_w + base + j);
          const float w = add_unit_offset ? (1.0f + raw_w) : raw_w;
          r[j] *= inv_rms * w;
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) r[j] *= inv_rms;
    }

    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = (lane & 1) << 4;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      if ((sw >> (sh + j)) & 1u) r[j] = -r[j];
    }
#pragma unroll
    for (int i = 0; i < 16; i += 2) { const float a = r[i], c = r[i + 1]; r[i] = a + c; r[i + 1] = a - c; }
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
      const float a0 = r[i + 0], c0 = r[i + 2]; r[i + 0] = a0 + c0; r[i + 2] = a0 - c0;
      const float a1 = r[i + 1], c1 = r[i + 3]; r[i + 1] = a1 + c1; r[i + 3] = a1 - c1;
    }
#pragma unroll
    for (int i = 0; i < 16; i += 8) {
#pragma unroll
      for (int k = 0; k < 4; ++k) { const float a = r[i + k], c = r[i + k + 4]; r[i + k] = a + c; r[i + k + 4] = a - c; }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) { const float a = r[k], c = r[k + 8]; r[k] = a + c; r[k + 8] = a - c; }
#pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
      const bool hi = (lane & m) != 0;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float pv = __shfl_xor_sync(0xFFFFFFFFu, r[j], m);
        r[j] = hi ? (pv - r[j]) : (r[j] + pv);
      }
    }
    const float inv_s = __fdiv_rn(1.0f, sqrtf(512.0f));
#pragma unroll
    for (int j = 0; j < 16; ++j) { r[j] *= inv_s; loc_max = fmaxf(loc_max, fabsf(r[j])); }
  }

  const float amax = fmaxf(cta_reduce_max_nt<512>(loc_max, sm_red, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;
  if (warp < n_blks) {
    const int base = (warp << 9) + (lane << 4);
    auto qp4 = [&](float f0, float f1, float f2, float f3) -> uint32_t {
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
    const uint32_t w0 = qp4(r[0], r[1], r[2], r[3]);
    const uint32_t w1 = qp4(r[4], r[5], r[6], r[7]);
    const uint32_t w2 = qp4(r[8], r[9], r[10], r[11]);
    const uint32_t w3 = qp4(r[12], r[13], r[14], r[15]);
    int8_t* dst = x_i8 + static_cast<int64_t>(row) * K + base;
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
  const int32_t tot_sum = cta_reduce_sum_i32_nt<512>(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    x_scale[row] = amax * (1.0f / 127.0f);
    x_sum[row] = tot_sum;
  }
}

// Fused Split-KV FlashAttention Combine (`n_splits <= 16`, `head_dim == 128`, `n_head == 32`) + Optional Sigmoid Gate + FWHT-4096 + A8!
__global__ void __launch_bounds__(256, 4) m5_fitq1_flash_combine_sigmoid_rot4096_a8_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_m, const float* __restrict__ part_l,
    int n_splits, const float* __restrict__ gate, const uint32_t* __restrict__ sign_in,
    int R, int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum) {
  extern __shared__ float sm_4096[];
  __shared__ float sm_w[32][16];  // 2 KiB: normalized per-head split weights -> 0 B stack frame & 8x fewer expf()!
  __shared__ float sm_rmax[8];
  __shared__ int32_t sm_rsum[8];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int base = (warp << 9) + (lane << 4);  // 0..4080 step 16
  const int h = base >> 7;                     // 0..31 (single head!)
  const int d_off = base & 127;                // 0, 16, .., 112 (64B aligned!)

  if (tid < 32) {
    const size_t ml_h = static_cast<size_t>(row * 32 + tid) * static_cast<size_t>(n_splits);
    float g_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
      const float pm = __ldg(part_m + ml_h + sp);
      const float pl = __ldg(part_l + ml_h + sp);
      if (pl > 0.0f) g_max = fmaxf(g_max, pm);
    }
    float g_sum = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
      const float pm = __ldg(part_m + ml_h + sp);
      const float pl = __ldg(part_l + ml_h + sp);
      const float w = (pl > 0.0f) ? expf(pm - g_max) : 0.0f;
      sm_w[tid][sp] = w;
      g_sum += pl * w;
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) sm_w[tid][sp] *= inv_sum;
  }
  __syncthreads();

  const size_t ml_base = static_cast<size_t>(row * 32 + h) * static_cast<size_t>(n_splits);
  float r[16] = {};
  for (int sp = 0; sp < n_splits; ++sp) {
    const float w = sm_w[h][sp];
    if (w != 0.0f) {
      const float4* po4 = reinterpret_cast<const float4*>(part_o + (ml_base + sp) * 128 + d_off);
      const float4 v0 = __ldg(po4 + 0);
      const float4 v1 = __ldg(po4 + 1);
      const float4 v2 = __ldg(po4 + 2);
      const float4 v3 = __ldg(po4 + 3);
      r[0] = __fmaf_rn(v0.x, w, r[0]); r[1] = __fmaf_rn(v0.y, w, r[1]);
      r[2] = __fmaf_rn(v0.z, w, r[2]); r[3] = __fmaf_rn(v0.w, w, r[3]);
      r[4] = __fmaf_rn(v1.x, w, r[4]); r[5] = __fmaf_rn(v1.y, w, r[5]);
      r[6] = __fmaf_rn(v1.z, w, r[6]); r[7] = __fmaf_rn(v1.w, w, r[7]);
      r[8] = __fmaf_rn(v2.x, w, r[8]); r[9] = __fmaf_rn(v2.y, w, r[9]);
      r[10] = __fmaf_rn(v2.z, w, r[10]); r[11] = __fmaf_rn(v2.w, w, r[11]);
      r[12] = __fmaf_rn(v3.x, w, r[12]); r[13] = __fmaf_rn(v3.y, w, r[13]);
      r[14] = __fmaf_rn(v3.z, w, r[14]); r[15] = __fmaf_rn(v3.w, w, r[15]);
    }
  }

  if (gate) {
    const float* grow = gate + static_cast<int64_t>(row) * 4096 + base;
    if ((reinterpret_cast<uintptr_t>(grow) & 15u) == 0u) {
      const float4* g4 = reinterpret_cast<const float4*>(grow);
      const float4 gv0 = __ldg(g4 + 0);
      const float4 gv1 = __ldg(g4 + 1);
      const float4 gv2 = __ldg(g4 + 2);
      const float4 gv3 = __ldg(g4 + 3);
      r[0] /= (1.0f + expf(-gv0.x)); r[1] /= (1.0f + expf(-gv0.y));
      r[2] /= (1.0f + expf(-gv0.z)); r[3] /= (1.0f + expf(-gv0.w));
      r[4] /= (1.0f + expf(-gv1.x)); r[5] /= (1.0f + expf(-gv1.y));
      r[6] /= (1.0f + expf(-gv1.z)); r[7] /= (1.0f + expf(-gv1.w));
      r[8] /= (1.0f + expf(-gv2.x)); r[9] /= (1.0f + expf(-gv2.y));
      r[10] /= (1.0f + expf(-gv2.z)); r[11] /= (1.0f + expf(-gv2.w));
      r[12] /= (1.0f + expf(-gv3.x)); r[13] /= (1.0f + expf(-gv3.y));
      r[14] /= (1.0f + expf(-gv3.z)); r[15] /= (1.0f + expf(-gv3.w));
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) r[j] /= (1.0f + expf(-__ldg(grow + j)));
    }
  }

  const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
  const int sh = (lane & 1) << 4;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    if ((sw >> (sh + j)) & 1u) r[j] = -r[j];
  }
#pragma unroll
  for (int i = 0; i < 16; i += 2) { const float a = r[i], c = r[i + 1]; r[i] = a + c; r[i + 1] = a - c; }
#pragma unroll
  for (int i = 0; i < 16; i += 4) {
    const float a0 = r[i + 0], c0 = r[i + 2]; r[i + 0] = a0 + c0; r[i + 2] = a0 - c0;
    const float a1 = r[i + 1], c1 = r[i + 3]; r[i + 1] = a1 + c1; r[i + 3] = a1 - c1;
  }
#pragma unroll
  for (int i = 0; i < 16; i += 8) {
#pragma unroll
    for (int k = 0; k < 4; ++k) { const float a = r[i + k], c = r[i + k + 4]; r[i + k] = a + c; r[i + k + 4] = a - c; }
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) { const float a = r[k], c = r[k + 8]; r[k] = a + c; r[k + 8] = a - c; }
#pragma unroll
  for (int m = 1; m <= 16; m <<= 1) {
    const bool hi = (lane & m) != 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float pv = __shfl_xor_sync(0xFFFFFFFFu, r[j], m);
      r[j] = hi ? (pv - r[j]) : (r[j] + pv);
    }
  }
  float4* s4 = reinterpret_cast<float4*>(sm_4096 + base);
  s4[0] = make_float4(r[0], r[1], r[2], r[3]);
  s4[1] = make_float4(r[4], r[5], r[6], r[7]);
  s4[2] = make_float4(r[8], r[9], r[10], r[11]);
  s4[3] = make_float4(r[12], r[13], r[14], r[15]);
  __syncthreads();

  float a0[8], a1[8];
  const int j0 = tid;
  const int j1 = tid + 256;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    a0[w] = sm_4096[(w << 9) + j0];
    a1[w] = sm_4096[(w << 9) + j1];
  }
  auto fwht8_scale = [](float (&a)[8]) -> float {
#pragma unroll
    for (int i = 0; i < 8; i += 2) { const float x = a[i], y = a[i + 1]; a[i] = x + y; a[i + 1] = x - y; }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
      const float x0 = a[i + 0], y0 = a[i + 2]; a[i + 0] = x0 + y0; a[i + 2] = x0 - y0;
      const float x1 = a[i + 1], y1 = a[i + 3]; a[i + 1] = x1 + y1; a[i + 3] = x1 - y1;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) { const float x = a[i], y = a[i + 4]; a[i] = x + y; a[i + 4] = x - y; }
    constexpr float kInv64 = 1.0f / 64.0f;
    float mx = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      a[i] *= kInv64;
      mx = fmaxf(mx, fabsf(a[i]));
    }
    return mx;
  };
  const float loc_max = fmaxf(fwht8_scale(a0), fwht8_scale(a1));
  const float amax = fmaxf(cta_reduce_max_256(loc_max, sm_rmax, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int8_t* dst_i8 = x_i8 + static_cast<int64_t>(row) * 4096;
  int32_t loc_sum = 0;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const int q0 = max(-127, min(127, __float2int_rn(a0[w] * inv_s_q)));
    const int q1 = max(-127, min(127, __float2int_rn(a1[w] * inv_s_q)));
    dst_i8[(w << 9) + j0] = static_cast<int8_t>(q0);
    dst_i8[(w << 9) + j1] = static_cast<int8_t>(q1);
    loc_sum += q0 + q1;
  }
  const int32_t tot_sum = cta_reduce_sum_i32_256(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    x_scale[row] = amax * (1.0f / 127.0f);
    x_sum[row] = tot_sum;
  }
}

template <bool ExactOnly>
__global__ void __launch_bounds__(256, 4) m5_fitq1_rot_row_kernel(
    const float* __restrict__ x, const uint32_t* __restrict__ sign_in,
    int R, int K, int rot_in, bool apply_relu2, float clamp_c,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum,
    float* __restrict__ f32_buf, bool use_smem_large_k = false,
    const float* __restrict__ gate_mul = nullptr) {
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
    // Zero-SMEM/SMEM-backed 2-barrier warp-register fast path for b==512 (both K<=4096 and large K=6656/8192/19968!)
    if (b == 512 && (K & 511) == 0) {
      if (K <= 4096) {
        cta_rot512_a8_fast(xrow, sign_in, K, apply_relu2, clamp_c,
                           x_i8 + static_cast<int64_t>(row) * K, &x_scale[row], &x_sum[row],
                           sm_rmax, sm_rsum, tid);
      } else {
        float* stage_buf = use_smem_large_k ? sm_dyn : (f32_buf + static_cast<int64_t>(row) * K);
        cta_rot512_a8_large_k(xrow, sign_in, K, apply_relu2, clamp_c,
                              x_i8 + static_cast<int64_t>(row) * K, &x_scale[row], &x_sum[row],
                              stage_buf, sm_rmax, sm_rsum, tid);
      }
      return;
    }
    // Fast 1-barrier bank-conflict-free warp-reg + 8-pt FWHT-4096 path (e.g. o_proj K=4096, rot_in=4096!)
    if (b == 4096 && K == 4096) {
      const float* grow = gate_mul ? (gate_mul + static_cast<int64_t>(row) * K) : nullptr;
      cta_rot4096_a8_fast(xrow, sign_in, apply_relu2, clamp_c,
                          x_i8 + static_cast<int64_t>(row) * K, &x_scale[row], &x_sum[row],
                          sm_dyn, sm_rmax, sm_rsum, tid, grow);
      return;
    }
    // Fast 100%-smem path for K <= 4096 (<= 16 KB smem -> 0 B register spill, 3-6 CTAs/SM!).
    if (K <= 4096) {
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

    // Large-K path (K > 4096, e.g., dense ffn.w2 K=12288): stage x_rot in f32_buf, then quantize.
    float* tmp = f32_buf + static_cast<int64_t>(row) * K;
    if (b == 1) {
      for (int i = tid; i < K; i += 256) {
        float v = __ldg(xrow + i);
        if (apply_relu2) v = clamped_relu2(v, clamp_c);
        tmp[i] = v;
        loc_max = fmaxf(loc_max, fabsf(v));
      }
    } else {
      for (int blk = 0; blk < K; blk += b) {
        for (int i = tid; i < b; i += 256) {
          float v = __ldg(xrow + blk + i);
          if (apply_relu2) v = clamped_relu2(v, clamp_c);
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
__global__ void __launch_bounds__(256) m5_fitq1_moe_rot_cell_kernel(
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
    if (b == 512 && K <= 4096 && (K & 511) == 0) {
      cta_rot512_a8_fast(xrow, sign_in, K, apply_relu2, clamp_c,
                         x_i8 + static_cast<int64_t>(cell) * K, &x_scale[cell], &x_sum[cell],
                         sm_rmax, sm_rsum, tid);
      return;
    }
    float loc_max = 0.0f;
    if (K <= 4096) {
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
      int8_t* dst = x_i8 + static_cast<int64_t>(cell) * K;
      int32_t loc_sum = 0;
      for (int i = tid; i < K; i += 256) {
        const int q = max(-127, min(127, __float2int_rn(sm_dyn[i] * inv_s)));
        dst[i] = static_cast<int8_t>(q);
        loc_sum += q;
      }
      const int32_t tot_sum = cta_reduce_sum_i32_256(loc_sum, sm_rsum, tid);
      if (tid == 0) {
        x_scale[cell] = amax * (1.0f / 127.0f);
        x_sum[cell] = tot_sum;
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
    int8_t* dst = x_i8 + static_cast<int64_t>(cell) * K;
    int32_t loc_sum = 0;
    for (int i = tid; i < K; i += 256) {
      const int q = max(-127, min(127, __float2int_rn(tmp[i] * inv_s)));
      dst[i] = static_cast<int8_t>(q);
      loc_sum += q;
    }
    const int32_t tot_sum = cta_reduce_sum_i32_256(loc_sum, sm_rsum, tid);
    if (tid == 0) {
      x_scale[cell] = amax * (1.0f / 127.0f);
      x_sum[cell] = tot_sum;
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

__global__ void __launch_bounds__(128) m5_fitq1_inv_rot128_segs_kernel(
    const uint32_t* __restrict__ out_signs, int R, int M, Fitq1OutSeg4 segs) {
  const int nblk = M >> 7;
  const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (wid >= R * nblk) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int r = wid / nblk;
  const int blk = wid - r * nblk;
  const int col0 = blk * 128 + lane * 4;

  float* seg_y = nullptr;
  int base = 0, seg_ldy = 0;
  fitq1_resolve_seg(segs, blk * 128, seg_y, base, seg_ldy);
  float* ptr = seg_y + static_cast<int64_t>(r) * seg_ldy + (col0 - base);
  const float4 v = *reinterpret_cast<const float4*>(ptr);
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
  *reinterpret_cast<float4*>(ptr) = make_float4(v0, v1, v2, v3);
}

__global__ void __launch_bounds__(256) m5_fitq1_inv_rot_gen_segs_kernel(
    const uint32_t* __restrict__ out_signs, int R, int M, int rot_out, Fitq1OutSeg4 segs) {
  extern __shared__ float sm[];
  const int nblk = M / rot_out;
  const int bid = static_cast<int>(blockIdx.x);
  if (bid >= R * nblk) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int r = bid / nblk;
  const int blk = bid - r * nblk;
  const int col0 = blk * rot_out;
  float* seg_y = nullptr;
  int base = 0, seg_ldy = 0;
  fitq1_resolve_seg(segs, col0, seg_y, base, seg_ldy);
  float* row_ptr = seg_y + static_cast<int64_t>(r) * seg_ldy + (col0 - base);
  for (int i = tid; i < rot_out; i += 256) sm[i] = row_ptr[i];
  __syncthreads();
  cta_fwht_256(sm, rot_out, tid);
  for (int i = tid; i < rot_out; i += 256) row_ptr[i] = sm[i] * sign_mul(out_signs, col0 + i);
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
    const float inv_s = __fdiv_rn(1.0f, sqrtf(static_cast<float>(rot_out)));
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
    int R, int M, int K, bool add_to_y, Fitq1OutSeg4 segs) {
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
          float* dst = fitq1_seg_ptr(segs, r0 + i, row);
          const float val = sum * sr_u;
          *dst = add_to_y ? (*dst + val) : val;
        }
      }
    }
  }
}

template <int CODE, int KS, int R_BLK, bool SPLIT_Z = false>
__global__ void __launch_bounds__(256, 4) m5_fitq1_packed_dp4a_ks_kernel(
    const uint32_t* __restrict__ streams, const uint16_t* __restrict__ s_row,
    float unit, const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, bool add_to_y, Fitq1OutSeg4 segs,
    int gz = 1, int32_t* __restrict__ split_ws = nullptr, unsigned int* __restrict__ split_cnt = nullptr) {
  using T = CodeTraits<CODE>;
  constexpr int kTrPerCta = 8 / KS;
  alignas(16) __shared__ uint32_t sm_tile[8][2][T::W];
  __shared__ int32_t sm_red[kTrPerCta][KS][R_BLK][16];
  __shared__ int sm_is_last;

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
  const int step0 = lr * 4 + half * 2;

  Fitq1StepPlan<CODE> p0, p1;
  p0.init(step0 + 0);
  p1.init(step0 + 1);

  const int z = SPLIT_Z ? static_cast<int>(blockIdx.y) : 0;
  const int n_pairs = tc_n >> 1;
  const int p_start = SPLIT_Z ? ((n_pairs * z) / gz) : 0;
  const int p_end = SPLIT_Z ? ((n_pairs * (z + 1)) / gz) : n_pairs;

  for (int r0 = 0; r0 < R; r0 += R_BLK) {
    const int nr = (R_BLK == 1) ? 1 : min(R_BLK, R - r0);
    int32_t acc[R_BLK];
#pragma unroll
    for (int i = 0; i < R_BLK; ++i) acc[i] = 0;

    if (active_tr) {
      if ((tc_n & 1) == 0) {
        // 2-deep register software-pipelined tile-pair loop with bank-conflict-free STS.128!
        int p = p_start + ks_id;
        if (p < p_end) {
          uint4 v_cur = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(p * 2) * T::W, lane);
          for (; p < p_end; p += KS) {
            store_tile_pair_smem_contig<T::W>(v_cur, sm_tile[warp][0], lane);
            const int p_next = p + KS;
            uint4 v_next = make_uint4(0u, 0u, 0u, 0u);
            if (p_next < p_end) {
              v_next = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(p_next * 2) * T::W, lane);
            }
            __syncwarp();
            uint32_t q00, q01, q10, q11;
            decode_step_pair_smem<CODE>(sm_tile[warp][0], p0, p1, q00, q01);
            decode_step_pair_smem<CODE>(sm_tile[warp][1], p0, p1, q10, q11);
            const int col = p * 32 + half * 8;
#pragma unroll
            for (int i = 0; i < R_BLK; ++i) {
              if (R_BLK == 1 || i < nr) {
                const int8_t* xp = x_i8 + static_cast<int64_t>(r0 + i) * K + col;
                const int2 xv0 = __ldg(reinterpret_cast<const int2*>(xp));
                const int2 xv1 = __ldg(reinterpret_cast<const int2*>(xp + 16));
                acc[i] = dp4a_u8s8(q00, xv0.x, acc[i]);
                acc[i] = dp4a_u8s8(q01, xv0.y, acc[i]);
                acc[i] = dp4a_u8s8(q10, xv1.x, acc[i]);
                acc[i] = dp4a_u8s8(q11, xv1.y, acc[i]);
              }
            }
            __syncwarp();
            v_cur = v_next;
          }
        }
      } else {
        for (int tc = ks_id; tc < tc_n; tc += KS) {
          load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_tile[warp][0], lane);
          __syncwarp();
          uint32_t q0, q1;
          decode_step_pair_smem<CODE>(sm_tile[warp][0], p0, p1, q0, q1);
          const int col = tc * 16 + half * 8;
#pragma unroll
          for (int i = 0; i < R_BLK; ++i) {
            if (R_BLK == 1 || i < nr) {
              const int2 xv = __ldg(reinterpret_cast<const int2*>(x_i8 + static_cast<int64_t>(r0 + i) * K + col));
              acc[i] = dp4a_u8s8(q0, xv.x, acc[i]);
              acc[i] = dp4a_u8s8(q1, xv.y, acc[i]);
            }
          }
          __syncwarp();
        }
      }
#pragma unroll
      for (int i = 0; i < R_BLK; ++i) {
        if (R_BLK == 1 || i < nr) {
          const int32_t sum = acc[i] + __shfl_xor_sync(0xFFFFFFFFu, acc[i], 1);
          if (half == 0) sm_red[sub_tr][ks_id][i][lr] = sum;
        }
      }
    }
    __syncthreads();

    if constexpr (!SPLIT_Z) {
      if (active_tr && ks_id == 0 && half == 0) {
#pragma unroll
        for (int i = 0; i < R_BLK; ++i) {
          if (R_BLK == 1 || i < nr) {
            int32_t tot = 0;
#pragma unroll
            for (int k = 0; k < KS; ++k) tot += sm_red[sub_tr][k][i][lr];
            const float val = fitq1_epilogue_scale(tot, __ldg(x_sum + r0 + i), T::c256,
                                                   __ldg(x_scale + r0 + i), sr_u);
            float* dst = fitq1_seg_ptr(segs, r0 + i, row);
            *dst = add_to_y ? (*dst + val) : val;
          }
        }
      }
      if (r0 + R_BLK < R) __syncthreads();
    } else {
      if (active_tr && ks_id == 0 && half == 0) {
#pragma unroll
        for (int i = 0; i < R_BLK; ++i) {
          if (R_BLK == 1 || i < nr) {
            int32_t tot = 0;
#pragma unroll
            for (int k = 0; k < KS; ++k) tot += sm_red[sub_tr][k][i][lr];
            split_ws[(static_cast<int64_t>(z) * R + (r0 + i)) * M + row] = tot;
          }
        }
      }
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        sm_is_last = (atomicInc(&split_cnt[blockIdx.x], static_cast<unsigned int>(gz - 1)) ==
                      static_cast<unsigned int>(gz - 1)) ? 1 : 0;
      }
      __syncthreads();
      if (sm_is_last) {
        __threadfence();
        const int base_row = static_cast<int>(blockIdx.x) * kTrPerCta * 16;
        const int tile_rows = min(kTrPerCta * 16, M - base_row);
        const int total_cells = R * tile_rows;
        for (int c = tid; c < total_cells; c += 256) {
          const int ri = c / tile_rows;
          const int gr = base_row + (c - ri * tile_rows);
          int32_t tot = 0;
          for (int zz = 0; zz < gz; ++zz) {
            const int32_t* p_ws = split_ws + (static_cast<int64_t>(zz) * R + ri) * M + gr;
#if defined(__CUDA_ARCH__)
            int32_t v;
            asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p_ws));
            tot += v;
#else
            tot += *p_ws;
#endif
          }
          const float sr_g = fitq1_f16(__ldg(s_row + gr)) * unit;
          const float val = fitq1_epilogue_scale(tot, __ldg(x_sum + ri), T::c256, __ldg(x_scale + ri), sr_g);
          float* dst = fitq1_seg_ptr(segs, ri, gr);
          *dst = add_to_y ? (*dst + val) : val;
        }
      }
      break;
    }
  }
}

// Universal Ampere sm_80/sm_86 Split-K INT8 IMMA Kernel for non-128-aligned / small-M SpecDecode (`R = 8..32`):
template <int CODE, int KS, int NTILES, bool SPLIT_Z = false>
__global__ void __launch_bounds__(256, 4) m5_fitq1_packed_imma_ks_kernel(
    const uint32_t* __restrict__ streams, const uint16_t* __restrict__ s_row,
    float unit, const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, bool add_to_y, Fitq1OutSeg4 segs,
    int gz = 1, int32_t* __restrict__ split_ws = nullptr, unsigned int* __restrict__ split_cnt = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  using T = CodeTraits<CODE>;
  constexpr int kTrPerCta = 8 / KS;
  constexpr int kMaxTok = NTILES * 8;
  union SmemUnion {
    alignas(16) uint32_t tile[8][2][T::W];
    int32_t red[kTrPerCta][KS][kMaxTok][17];
  };
  __shared__ SmemUnion sm;
  __shared__ int sm_is_last;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;  // 0..7
  const int t_id = lane & 3;   // 0..3
  const int sub_tr = (KS == 8) ? 0 : (warp / KS);
  const int ks_id = (KS == 8) ? warp : (warp % KS);
  const int tr = static_cast<int>(blockIdx.x) * kTrPerCta + sub_tr;
  const int row0 = tr * 16;
  const bool active_tr = (row0 < M);

  const int tc_n = K >> 4;
  const int n_pairs = tc_n >> 1;
  const int z = SPLIT_Z ? static_cast<int>(blockIdx.y) : 0;
  const int p_start = SPLIT_Z ? ((n_pairs * z) / gz) : 0;
  const int p_end = SPLIT_Z ? ((n_pairs * (z + 1)) / gz) : n_pairs;

  int32_t id[NTILES][4];
  const int8_t* xp_base[NTILES];
  bool has_nt[NTILES];
#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    id[nt][0] = 0; id[nt][1] = 0; id[nt][2] = 0; id[nt][3] = 0;
    has_nt[nt] = (nt == 0) || (nt * 8 < R);
    const int rg = min(nt * 8 + g_id, R - 1);
    xp_base[nt] = x_i8 + static_cast<int64_t>(rg) * K + t_id * 4;
  }

  Fitq1StepPlan<CODE> p_lo;
  p_lo.init(lane);

  if (active_tr) {
    const uint32_t* row_tiles = streams + static_cast<int64_t>(tr) * tc_n * T::W;
    int p = p_start + ks_id;
    if (p < p_end) {
      uint4 v_cur = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(p * 2) * T::W, lane);
#pragma unroll 1
      for (; p < p_end; p += KS) {
        store_tile_pair_smem_contig<T::W>(v_cur, sm.tile[warp][0], lane);
        const int p_next = p + KS;
        uint4 v_next = make_uint4(0u, 0u, 0u, 0u);
        if (p_next < p_end) {
          v_next = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(p_next * 2) * T::W, lane);
        }
        __syncwarp();
        const uint32_t a0 = p_lo.decode(sm.tile[warp][0]);
        const uint32_t a1 = p_lo.decode_hi(sm.tile[warp][0]);
        const uint32_t a2 = p_lo.decode(sm.tile[warp][1]);
        const uint32_t a3 = p_lo.decode_hi(sm.tile[warp][1]);
        const int k_base = p * 32;
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
          if (has_nt[nt]) {
            const int8_t* xp = xp_base[nt] + k_base;
            const int32_t b0 = __ldg(reinterpret_cast<const int32_t*>(xp));
            const int32_t b1 = __ldg(reinterpret_cast<const int32_t*>(xp + 16));
            vx::gpu::mma_m16n8k32_s32_u8_s8(id[nt][0], id[nt][1], id[nt][2], id[nt][3], a0, a1, a2, a3, b0, b1);
          }
        }
        __syncwarp();
        v_cur = v_next;
      }
    }
  }
  __syncthreads();

  if (active_tr) {
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      if (has_nt[nt]) {
        const int c0 = nt * 8 + 2 * t_id;
        const int c1 = c0 + 1;
        if (c0 < R) {
          sm.red[sub_tr][ks_id][c0][g_id] = id[nt][0];
          sm.red[sub_tr][ks_id][c0][g_id + 8] = id[nt][2];
        }
        if (c1 < R) {
          sm.red[sub_tr][ks_id][c1][g_id] = id[nt][1];
          sm.red[sub_tr][ks_id][c1][g_id + 8] = id[nt][3];
        }
      }
    }
  }
  __syncthreads();

  if (active_tr) {
    const int sub_tid = ks_id * 32 + lane;
    const int sub_threads = KS * 32;
    const int n_cells = R * 16;
    for (int cell = sub_tid; cell < n_cells; cell += sub_threads) {
      const int tok = cell >> 4;
      const int lr = cell & 15;
      const int gr = row0 + lr;
      int32_t tot = 0;
#pragma unroll
      for (int k = 0; k < KS; ++k) tot += sm.red[sub_tr][k][tok][lr];
      if constexpr (!SPLIT_Z) {
        const float sr_g = fitq1_f16(__ldg(s_row + gr)) * unit;
        const float val = fitq1_epilogue_scale(tot, __ldg(x_sum + tok), T::c256, __ldg(x_scale + tok), sr_g);
        float* dst = fitq1_seg_ptr(segs, tok, gr);
        *dst = add_to_y ? (*dst + val) : val;
      } else {
        split_ws[(static_cast<int64_t>(z) * R + tok) * M + gr] = tot;
      }
    }
  }

  if constexpr (SPLIT_Z) {
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      sm_is_last = (atomicInc(&split_cnt[blockIdx.x], static_cast<unsigned int>(gz - 1)) ==
                    static_cast<unsigned int>(gz - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (sm_is_last) {
      __threadfence();
      const int base_row = static_cast<int>(blockIdx.x) * kTrPerCta * 16;
      const int tile_rows = min(kTrPerCta * 16, M - base_row);
      const int total_cells = R * tile_rows;
      for (int c = tid; c < total_cells; c += 256) {
        const int tok = c / tile_rows;
        const int gr = base_row + (c - tok * tile_rows);
        int32_t tot = 0;
        for (int zz = 0; zz < gz; ++zz) {
          const int32_t* p_ws = split_ws + (static_cast<int64_t>(zz) * R + tok) * M + gr;
          int32_t v;
          asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p_ws));
          tot += v;
        }
        const float sr_g = fitq1_f16(__ldg(s_row + gr)) * unit;
        const float val = fitq1_epilogue_scale(tot, __ldg(x_sum + tok), T::c256, __ldg(x_scale + tok), sr_g);
        float* dst = fitq1_seg_ptr(segs, tok, gr);
        *dst = add_to_y ? (*dst + val) : val;
      }
    }
  }
#else
  (void)streams; (void)s_row; (void)unit; (void)x_i8; (void)x_scale; (void)x_sum;
  (void)R; (void)M; (void)K; (void)add_to_y; (void)segs; (void)gz; (void)split_ws; (void)split_cnt;
#endif
}

// Native Ampere sm_80/sm_86 INT8 Tensor Core fallback IMMA kernel (non-128-aligned M, R >= 33).
template <int CODE>
__global__ void __launch_bounds__(128, 4) m5_fitq1_packed_imma_kernel(
    const uint32_t* __restrict__ streams, const uint16_t* __restrict__ s_row,
    float unit, const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, bool add_to_y, Fitq1OutSeg4 segs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  using T = CodeTraits<CODE>;
  alignas(16) __shared__ uint32_t sm_tile[4][2][T::W];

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
  Fitq1StepPlan<CODE> p_lo;
  p_lo.init(lane);

#pragma unroll 1
  for (int tc = 0; tc < tc_n; tc += 2) {
    uint4 v = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, lane);
    store_tile_pair_smem_contig<T::W>(v, sm_tile[warp][0], lane);
    __syncwarp();

    const uint32_t a0 = p_lo.decode(sm_tile[warp][0]);
    const uint32_t a1 = p_lo.decode_hi(sm_tile[warp][0]);
    const uint32_t a2 = p_lo.decode(sm_tile[warp][1]);
    const uint32_t a3 = p_lo.decode_hi(sm_tile[warp][1]);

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
    __syncwarp();
  }

  const int out_lo = row0 + g_id;
  const int out_hi = row0 + g_id + 8;
  const float sr_lo = fitq1_f16(__ldg(s_row + out_lo)) * unit;
  const float sr_hi = fitq1_f16(__ldg(s_row + out_hi)) * unit;

  auto store_ntile = [&](int n_off, const int32_t (&id)[4]) {
    const int c0 = r_base + n_off + 2 * t_id;
    const int c1 = c0 + 1;
    if (c0 < R) {
      const float xs = __ldg(x_scale + c0);
      const int32_t xa = __ldg(x_sum + c0);
      const float v0 = fitq1_epilogue_scale(id[0], xa, T::c256, xs, sr_lo);
      const float v2 = fitq1_epilogue_scale(id[2], xa, T::c256, xs, sr_hi);
      float* p0 = fitq1_seg_ptr(segs, c0, out_lo);
      float* p2 = fitq1_seg_ptr(segs, c0, out_hi);
      *p0 = add_to_y ? (*p0 + v0) : v0;
      *p2 = add_to_y ? (*p2 + v2) : v2;
    }
    if (c1 < R) {
      const float xs = __ldg(x_scale + c1);
      const int32_t xa = __ldg(x_sum + c1);
      const float v1 = fitq1_epilogue_scale(id[1], xa, T::c256, xs, sr_lo);
      const float v3 = fitq1_epilogue_scale(id[3], xa, T::c256, xs, sr_hi);
      float* p1 = fitq1_seg_ptr(segs, c1, out_lo);
      float* p3 = fitq1_seg_ptr(segs, c1, out_hi);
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
  (void)R; (void)M; (void)K; (void)add_to_y; (void)segs;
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
  const bool k16 = ((K & 15) == 0);

  for (int row = static_cast<int>(blockIdx.x) * 8 + warp; row < M; row += stride_rows) {
    const uint8_t* wrow = u8_w + static_cast<int64_t>(row) * K;
    const float sr = fitq1_f16(__ldg(s_row + row));
    const bool to_y2 = (y2 != nullptr && row >= split_m);

    if constexpr (R_BLK == 1) {
      int32_t acc = 0;
      if (k16) {
        for (int k = lane * 16; k < K; k += 512) {
          const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wrow + k));
          const int4 xv = *reinterpret_cast<const int4*>(x_i8 + k);
          acc = dp4a_u8s8(wv.x, xv.x, acc);
          acc = dp4a_u8s8(wv.y, xv.y, acc);
          acc = dp4a_u8s8(wv.z, xv.z, acc);
          acc = dp4a_u8s8(wv.w, xv.w, acc);
        }
      } else {
        for (int k = lane * 4; k < K; k += 128) {
          const uint32_t wv = __ldg(reinterpret_cast<const uint32_t*>(wrow + k));
          const int32_t xv = *reinterpret_cast<const int32_t*>(x_i8 + k);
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
      for (int r0 = 0; r0 < R; r0 += 4) {
        const int nr = min(4, R - r0);
        int32_t acc[4] = {0, 0, 0, 0};
        if (k16 && nr == 4) {
          const int8_t* x0 = x_i8 + static_cast<int64_t>(r0 + 0) * K;
          const int8_t* x1 = x_i8 + static_cast<int64_t>(r0 + 1) * K;
          const int8_t* x2 = x_i8 + static_cast<int64_t>(r0 + 2) * K;
          const int8_t* x3 = x_i8 + static_cast<int64_t>(r0 + 3) * K;
          for (int k = lane * 16; k < K; k += 512) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wrow + k));
            const int4 v0 = *reinterpret_cast<const int4*>(x0 + k);
            const int4 v1 = *reinterpret_cast<const int4*>(x1 + k);
            const int4 v2 = *reinterpret_cast<const int4*>(x2 + k);
            const int4 v3 = *reinterpret_cast<const int4*>(x3 + k);
            acc[0] = dp4a_u8s8(wv.x, v0.x, acc[0]);
            acc[0] = dp4a_u8s8(wv.y, v0.y, acc[0]);
            acc[0] = dp4a_u8s8(wv.z, v0.z, acc[0]);
            acc[0] = dp4a_u8s8(wv.w, v0.w, acc[0]);
            acc[1] = dp4a_u8s8(wv.x, v1.x, acc[1]);
            acc[1] = dp4a_u8s8(wv.y, v1.y, acc[1]);
            acc[1] = dp4a_u8s8(wv.z, v1.z, acc[1]);
            acc[1] = dp4a_u8s8(wv.w, v1.w, acc[1]);
            acc[2] = dp4a_u8s8(wv.x, v2.x, acc[2]);
            acc[2] = dp4a_u8s8(wv.y, v2.y, acc[2]);
            acc[2] = dp4a_u8s8(wv.z, v2.z, acc[2]);
            acc[2] = dp4a_u8s8(wv.w, v2.w, acc[2]);
            acc[3] = dp4a_u8s8(wv.x, v3.x, acc[3]);
            acc[3] = dp4a_u8s8(wv.y, v3.y, acc[3]);
            acc[3] = dp4a_u8s8(wv.z, v3.z, acc[3]);
            acc[3] = dp4a_u8s8(wv.w, v3.w, acc[3]);
          }
        } else if (k16) {
          for (int k = lane * 16; k < K; k += 512) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wrow + k));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              if (i < nr) {
                const int4 xv = *reinterpret_cast<const int4*>(x_i8 + static_cast<int64_t>(r0 + i) * K + k);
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
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              if (i < nr) {
                const int32_t xv = *reinterpret_cast<const int32_t*>(x_i8 + static_cast<int64_t>(r0 + i) * K + k);
                acc[i] = dp4a_u8s8(wv, xv, acc[i]);
              }
            }
          }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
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

__global__ void __launch_bounds__(128, 4) m5_fitq1_plain8_imma_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, int ld_y, bool add_to_y, float* __restrict__ y_out,
    float* __restrict__ y2 = nullptr, int ld_y2 = 0, int split_m = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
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

    if (bn0 + wn * 32 < R) {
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
        if (bn0 + wn * 32 + ni * 8 < R) {
          const int nr_i = nr_base + ni * 8;
          const int32_t b0 = *reinterpret_cast<const int32_t*>(&sm_b[nr_i][k_sw0]);
          const int32_t b1 = *reinterpret_cast<const int32_t*>(&sm_b[nr_i][k_sw1]);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            vx::gpu::mma_m16n8k32_s32_u8_s8(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                            af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1);
          }
        }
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
// 2-stage cp.async.cg.16B + ldmatrix + L2-swizzled 128x128x64 Ampere INT8 Tensor Core GEMM for Plain8 prefill.
// 32/32 bank-conflict-free swizzle (k16 ^ ((row >> 1) & 3)), 32 MMAs per K=64 stage, 100% DMA-compute overlap!
__device__ __forceinline__ void fitq1_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
  vx::gpu::cp_async_cg_16B_pred(smem_ptr, gmem_ptr, src_bytes != 0);
}

__device__ __forceinline__ void fitq1_cp_async_ca_16(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
  vx::gpu::cp_async_ca_16B_pred(smem_ptr, gmem_ptr, src_bytes != 0);
}

__device__ __forceinline__ void fitq1_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                  const void* smem_ptr) {
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
}

__device__ __forceinline__ void fitq1_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(saddr));
}
#endif

// High-throughput Dense Ampere 128x64x32 FITQ 1.0 IMMA Kernel (Medium Batch / Small-M Prefill):
// - 8-warp 3-stage 1-commit `cp.async.cg.16B` sm_b[3][64][32] + compact <= 9.7 KiB SMEM (preserves full 96 KiB L1!)
// - Single `Fitq1StepPlan` (`decode` + `decode_hi`, -12 regs!) + bank-conflict-free STS.128 + FUSED inv_rot128!
// - Optional bit-exact int32 Split-K (`SPLIT_Z`) saturating all SMs on narrow-M projections (`Wo`/`FFN Down` M=6656)!
template <int CODE, bool SPLIT_Z = false>
__global__ void __launch_bounds__(256, 2) m5_fitq1_packed_imma_128x64_kernel(
    const uint32_t* __restrict__ streams, const uint16_t* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, float unit, int rot_out,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, bool add_to_y, Fitq1OutSeg4 segs,
    int gz = 1, int32_t* __restrict__ split_ws = nullptr, unsigned int* __restrict__ split_cnt = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  using T = CodeTraits<CODE>;
  union SmemUnion {
    struct {
      alignas(16) uint32_t tile[8][2][T::W];
      alignas(16) int8_t b[3][64][32];
    } kloop;
    float ep[16][132];
  };
  __shared__ SmemUnion sm;
  __shared__ float sm_scale[64];
  __shared__ int32_t sm_sum[64];
  __shared__ int sm_is_last;

  const int grid_m = M >> 7;
  const int grid_n = (R + 63) >> 6;
  constexpr int kGrpM = 4;
  const int bid = static_cast<int>(blockIdx.y) * grid_m + static_cast<int>(blockIdx.x);
  const int blk_per_grp = kGrpM * grid_n;
  const int grp_id = bid / blk_per_grp;
  const int first_m = grp_id * kGrpM;
  const int grp_m = min(kGrpM, grid_m - first_m);
  const int in_grp = bid - grp_id * blk_per_grp;
  const int bm0 = (first_m + (in_grp % grp_m)) * 128;
  const int r_base = (in_grp / grp_m) * 64;
  if (bm0 >= M || r_base >= R) return;
  const int nc = min(64, R - r_base);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int tr = (bm0 >> 4) + warp;

  if (tid < 64) {
    if (tid < nc) {
      sm_scale[tid] = __ldg(x_scale + r_base + tid);
      sm_sum[tid] = __ldg(x_sum + r_base + tid);
    } else {
      sm_scale[tid] = 0.0f;
      sm_sum[tid] = 0;
    }
  }

  int32_t id[8][4];
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    id[t][0] = 0; id[t][1] = 0; id[t][2] = 0; id[t][3] = 0;
  }

  const int tc_n = K >> 4;
  const int n_pairs = tc_n >> 1;
  const int z = SPLIT_Z ? static_cast<int>(blockIdx.z) : 0;
  const int tc_start = SPLIT_Z ? (((n_pairs * z) / gz) * 2) : 0;
  const int tc_end = SPLIT_Z ? (((n_pairs * (z + 1)) / gz) * 2) : tc_n;
  const uint32_t* row_tiles = streams + static_cast<int64_t>(tr) * tc_n * T::W;
  const int b4_r_off = ((lane >> 4) << 3) | (lane & 7);
  const int b4_k16 = (lane >> 3) & 1;

  Fitq1StepPlan<CODE> p_lo;
  p_lo.init(lane);

  auto load_b = [&](int st, int k_base) {
    if (tid < 128) {
      const int r = tid >> 1;
      const int k16 = tid & 1;
      const int k16_swz = k16 ^ ((r >> 2) & 1);
      const bool valid = (r < nc);
      const int8_t* src = valid ? (x_i8 + static_cast<int64_t>(r_base + r) * K + k_base + (k16 << 4)) : x_i8;
      fitq1_cp_async_cg_16(&sm.kloop.b[st][r][k16_swz << 4], src, valid ? 16 : 0);
    }
    vx::gpu::cp_async_commit();
  };

  if (tc_start < tc_end) {
    uint32_t* sm_t0 = sm.kloop.tile[warp][0];
    uint32_t* sm_t1 = sm.kloop.tile[warp][1];
    load_b(0, tc_start * 16);
    uint4 v_cur = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(tc_start) * T::W, lane);
    if (tc_start + 2 < tc_end) load_b(1, (tc_start + 2) * 16);
    store_tile_pair_smem_contig<T::W>(v_cur, sm_t0, lane);
    if (tc_start + 2 < tc_end) {
      v_cur = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(tc_start + 2) * T::W, lane);
    }
    __syncwarp();
    uint32_t a0 = p_lo.decode(sm_t0);
    uint32_t a1 = p_lo.decode_hi(sm_t0);
    uint32_t a2 = p_lo.decode(sm_t1);
    uint32_t a3 = p_lo.decode_hi(sm_t1);
    if (tc_start + 2 < tc_end) {
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();

    int st = 0;
    int next_st = 1;
    int next2_st = 2;
    const bool full_n = (nc == 64);
#pragma unroll 1
    for (int tc = tc_start; tc < tc_end; tc += 2) {
      const bool has_next = (tc + 2 < tc_end);
      const bool has_next2 = (tc + 4 < tc_end);
      if (has_next2) load_b(next2_st, (tc + 4) * 16);

      uint32_t na0 = 0u, na1 = 0u, na2 = 0u, na3 = 0u;
      if (full_n) {
#pragma unroll
        for (int tp = 0; tp < 4; ++tp) {
          const int r = tp * 16 + b4_r_off;
          const int k16_swz = b4_k16 ^ ((r >> 2) & 1);
          uint32_t b0, b1, b2, b3;
          fitq1_ldmatrix_x4(b0, b1, b2, b3, &sm.kloop.b[st][r][k16_swz << 4]);
          vx::gpu::mma_m16n8k32_s32_u8_s8(id[2 * tp][0], id[2 * tp][1], id[2 * tp][2], id[2 * tp][3],
                                          a0, a1, a2, a3, static_cast<int32_t>(b0), static_cast<int32_t>(b1));
          vx::gpu::mma_m16n8k32_s32_u8_s8(id[2 * tp + 1][0], id[2 * tp + 1][1], id[2 * tp + 1][2], id[2 * tp + 1][3],
                                          a0, a1, a2, a3, static_cast<int32_t>(b2), static_cast<int32_t>(b3));
          if (tp == 0 && has_next) {
            store_tile_pair_smem_contig<T::W>(v_cur, sm_t0, lane);
            if (has_next2) v_cur = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(tc + 4) * T::W, lane);
            __syncwarp();
          } else if (tp == 1 && has_next) {
            na0 = p_lo.decode(sm_t0);
            na1 = p_lo.decode_hi(sm_t0);
          } else if (tp == 2 && has_next) {
            na2 = p_lo.decode(sm_t1);
            na3 = p_lo.decode_hi(sm_t1);
          }
        }
      } else {
#pragma unroll
        for (int tp = 0; tp < 4; ++tp) {
          if (tp == 0 || (tp * 16 < nc)) {
            const int r = tp * 16 + b4_r_off;
            const int k16_swz = b4_k16 ^ ((r >> 2) & 1);
            uint32_t b0, b1, b2, b3;
            fitq1_ldmatrix_x4(b0, b1, b2, b3, &sm.kloop.b[st][r][k16_swz << 4]);
            vx::gpu::mma_m16n8k32_s32_u8_s8(id[2 * tp][0], id[2 * tp][1], id[2 * tp][2], id[2 * tp][3],
                                            a0, a1, a2, a3, static_cast<int32_t>(b0), static_cast<int32_t>(b1));
            if ((2 * tp + 1) * 8 < nc) {
              vx::gpu::mma_m16n8k32_s32_u8_s8(id[2 * tp + 1][0], id[2 * tp + 1][1], id[2 * tp + 1][2], id[2 * tp + 1][3],
                                              a0, a1, a2, a3, static_cast<int32_t>(b2), static_cast<int32_t>(b3));
            }
          }
        }
        if (has_next) {
          store_tile_pair_smem_contig<T::W>(v_cur, sm_t0, lane);
          if (has_next2) v_cur = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(tc + 4) * T::W, lane);
          __syncwarp();
          na0 = p_lo.decode(sm_t0);
          na1 = p_lo.decode_hi(sm_t0);
          na2 = p_lo.decode(sm_t1);
          na3 = p_lo.decode_hi(sm_t1);
        }
      }

      if (has_next) {
        if (has_next2) {
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncthreads();
        a0 = na0; a1 = na1; a2 = na2; a3 = na3;
        const int old_st = st;
        st = next_st;
        next_st = next2_st;
        next2_st = old_st;
      }
    }
  }
  __syncthreads();

  const int ep_col_lo = warp * 16 + g_id;
  const int ep_col_hi = ep_col_lo + 8;
  const int col0 = lane * 4;
  uint32_t out_sw = 0u;
  if (rot_out == 128 && out_signs) {
    out_sw = __ldg(out_signs + ((bm0 + col0) >> 5));
  }
  const int out_sh = (bm0 + col0) & 31;
  float* seg_y = nullptr;
  int seg_base = 0, seg_ldy = 0;
  fitq1_resolve_seg(segs, bm0, seg_y, seg_base, seg_ldy);
  const int seg_col_off = (bm0 - seg_base) + col0;

  if constexpr (!SPLIT_Z) {
    (void)sm_is_last; (void)gz; (void)split_ws; (void)split_cnt;
    const float sr_lo = fitq1_f16(__ldg(s_row + bm0 + ep_col_lo)) * unit;
    const float sr_hi = fitq1_f16(__ldg(s_row + bm0 + ep_col_hi)) * unit;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int tok_base = p * 16;
      if (tok_base < nc) {
        const int n_toks = min(16, nc - tok_base);

#pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
          const int t = p * 2 + dt;
          const int k0 = dt * 8 + 2 * t_id;
          const int k1 = k0 + 1;
          if (k0 < n_toks) {
            const int ti = tok_base + k0;
            const float xs = sm_scale[ti];
            const int32_t xa = sm_sum[ti];
            sm.ep[k0][ep_col_lo] = fitq1_epilogue_scale(id[t][0], xa, T::c256, xs, sr_lo);
            sm.ep[k0][ep_col_hi] = fitq1_epilogue_scale(id[t][2], xa, T::c256, xs, sr_hi);
          }
          if (k1 < n_toks) {
            const int ti = tok_base + k1;
            const float xs = sm_scale[ti];
            const int32_t xa = sm_sum[ti];
            sm.ep[k1][ep_col_lo] = fitq1_epilogue_scale(id[t][1], xa, T::c256, xs, sr_lo);
            sm.ep[k1][ep_col_hi] = fitq1_epilogue_scale(id[t][3], xa, T::c256, xs, sr_hi);
          }
        }
        __syncthreads();

        for (int tok = warp; tok < n_toks; tok += 8) {
          const float4 v = *reinterpret_cast<const float4*>(&sm.ep[tok][col0]);
          float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
          if (rot_out == 128) {
            warp_fwht128_in_reg(v0, v1, v2, v3, lane);
            if (out_signs) {
              if ((out_sw >> (out_sh + 0)) & 1u) v0 = -v0;
              if ((out_sw >> (out_sh + 1)) & 1u) v1 = -v1;
              if ((out_sw >> (out_sh + 2)) & 1u) v2 = -v2;
              if ((out_sw >> (out_sh + 3)) & 1u) v3 = -v3;
            }
          }
          float* dst = seg_y + static_cast<int64_t>(r_base + tok_base + tok) * seg_ldy + seg_col_off;
          if (add_to_y) {
            const float4 cur = *reinterpret_cast<const float4*>(dst);
            *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
          } else {
            *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
          }
        }
        if (p + 1 < 4 && (p + 1) * 16 < nc) __syncthreads();
      }
    }
  } else {
    const int gr_lo = bm0 + ep_col_lo;
    const int gr_hi = bm0 + ep_col_hi;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const int c0 = t * 8 + 2 * t_id;
      const int c1 = c0 + 1;
      if (c0 < nc) {
        const int64_t base0 = (static_cast<int64_t>(z) * R + r_base + c0) * M;
        split_ws[base0 + gr_lo] = id[t][0];
        split_ws[base0 + gr_hi] = id[t][2];
      }
      if (c1 < nc) {
        const int64_t base1 = (static_cast<int64_t>(z) * R + r_base + c1) * M;
        split_ws[base1 + gr_lo] = id[t][1];
        split_ws[base1 + gr_hi] = id[t][3];
      }
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      sm_is_last = (atomicInc(&split_cnt[bid], static_cast<unsigned int>(gz - 1)) ==
                    static_cast<unsigned int>(gz - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (sm_is_last) {
      __threadfence();
      for (int p = 0; p < 4; ++p) {
        const int tok_base = p * 16;
        if (tok_base >= nc) break;
        const int n_toks = min(16, nc - tok_base);
        const int n_cells = n_toks * 128;
        for (int cell = tid; cell < n_cells; cell += 256) {
          const int lt = cell >> 7;
          const int lr = cell & 127;
          const int ti = tok_base + lt;
          const int tok = r_base + ti;
          const int gr = bm0 + lr;
          int32_t tot = 0;
          for (int zz = 0; zz < gz; ++zz) {
            const int32_t* p_ws = split_ws + (static_cast<int64_t>(zz) * R + tok) * M + gr;
            int32_t v;
            asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p_ws));
            tot += v;
          }
          const float sr_g = fitq1_f16(__ldg(s_row + gr)) * unit;
          sm.ep[lt][lr] = fitq1_epilogue_scale(tot, sm_sum[ti], T::c256, sm_scale[ti], sr_g);
        }
        __syncthreads();
        for (int tok = warp; tok < n_toks; tok += 8) {
          const float4 v = *reinterpret_cast<const float4*>(&sm.ep[tok][col0]);
          float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
          if (rot_out == 128) {
            warp_fwht128_in_reg(v0, v1, v2, v3, lane);
            if (out_signs) {
              if ((out_sw >> (out_sh + 0)) & 1u) v0 = -v0;
              if ((out_sw >> (out_sh + 1)) & 1u) v1 = -v1;
              if ((out_sw >> (out_sh + 2)) & 1u) v2 = -v2;
              if ((out_sw >> (out_sh + 3)) & 1u) v3 = -v3;
            }
          }
          float* dst = seg_y + static_cast<int64_t>(r_base + tok_base + tok) * seg_ldy + seg_col_off;
          if (add_to_y) {
            const float4 cur = *reinterpret_cast<const float4*>(dst);
            *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
          } else {
            *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
          }
        }
        if (p + 1 < 4 && (p + 1) * 16 < nc) __syncthreads();
      }
    }
  }
#else
  (void)streams; (void)s_row; (void)out_signs; (void)unit; (void)rot_out;
  (void)x_i8; (void)x_scale; (void)x_sum; (void)R; (void)M; (void)K; (void)add_to_y; (void)segs;
  (void)gz; (void)split_ws; (void)split_cnt;
#endif
}

// High-throughput Dense Ampere 2x4 Warp-Tiled 128x128x64 FITQ 1.0 IMMA Prefill / High-Batch Kernel (R >= 65, K%64==0):
// - Decodes 128x64 FITQ weights into XOR-swizzled double-buffered SMEM (`sm.a[2][128][64]`, ZERO bank conflicts) while
//   `cp.async.cg.16B` streams 128x64 `x_i8` (`sm.b[2][128][64]`), overlapped with 2x4 warp-tiled (`64x32`/warp) 4x4 outer-
//   product `mma.sync.m16n8k32` (32 MMAs per SINGLE `__syncthreads()` -> 4x less B-SMEM traffic, 2x fewer barriers, ~2x TOPS!).
// - Coalesced `float4` SMEM-transposed epilogue with FUSED `inv_rot128` + optional bit-exact int32 Split-K (`SPLIT_Z`)!
template <int CODE, bool SPLIT_Z = false>
__global__ void __launch_bounds__(256, 2) m5_fitq1_packed_imma_128x128_kernel(
    const uint32_t* __restrict__ streams, const uint16_t* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, float unit, int rot_out,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, bool add_to_y, Fitq1OutSeg4 segs,
    int gz = 1, int32_t* __restrict__ split_ws = nullptr, unsigned int* __restrict__ split_cnt = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  using T = CodeTraits<CODE>;
  union SmemUnion {
    struct {
      alignas(16) uint8_t a[2][128][64];  // 16 KiB (XOR-swizzled: k16 ^ ((r >> 1) & 3))
      alignas(16) int8_t b[2][128][64];   // 16 KiB (XOR-swizzled: k16 ^ ((r >> 1) & 3))
      alignas(16) uint32_t tile[8][2][T::W];
    } kloop;
    alignas(16) float ep[32][132];        // 16.5 KiB (32 tokens x 128 M-rows, padded +4)
  };
  __shared__ SmemUnion sm;
  __shared__ float sm_scale[128];
  __shared__ int32_t sm_sum[128];
  __shared__ int sm_is_last;

  const int grid_m = M >> 7;
  const int grid_n = (R + 127) >> 7;
  constexpr int kGrpM = 4;
  const int bid = static_cast<int>(blockIdx.y) * grid_m + static_cast<int>(blockIdx.x);
  const int blk_per_grp = kGrpM * grid_n;
  const int grp_id = bid / blk_per_grp;
  const int first_m = grp_id * kGrpM;
  const int grp_m = min(kGrpM, grid_m - first_m);
  const int in_grp = bid - grp_id * blk_per_grp;
  const int bm0 = (first_m + (in_grp % grp_m)) * 128;
  const int r_base = (in_grp / grp_m) * 128;
  if (bm0 >= M || r_base >= R) return;
  const int nc = min(128, R - r_base);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int wm = warp >> 2;   // 0..1 (64 M-rows / warp -> 4 m16 tiles)
  const int wn = warp & 3;    // 0..3 (32 N-rows / warp -> 4 n8 tiles)

  if (tid < 128) {
    if (tid < nc) {
      sm_scale[tid] = __ldg(x_scale + r_base + tid);
      sm_sum[tid] = __ldg(x_sum + r_base + tid);
    } else {
      sm_scale[tid] = 0.0f;
      sm_sum[tid] = 0;
    }
  }

  int32_t acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0; acc[mi][ni][1] = 0; acc[mi][ni][2] = 0; acc[mi][ni][3] = 0;
    }
  }

  const int tc_n = K >> 4;
  const int n_quads = tc_n >> 2;
  const int z = SPLIT_Z ? static_cast<int>(blockIdx.z) : 0;
  const int tc_start = SPLIT_Z ? (((n_quads * z) / gz) * 4) : 0;
  const int tc_end = SPLIT_Z ? (((n_quads * (z + 1)) / gz) * 4) : tc_n;
  const int tr = (bm0 >> 4) + warp;
  const uint32_t* row_tiles = streams + static_cast<int64_t>(tr) * tc_n * T::W;

  Fitq1StepPlan<CODE> p_lo;
  p_lo.init(lane);

  const int w_r_lo = warp * 16 + g_id;
  const int w_r_hi = w_r_lo + 8;
  const int a_swz_mask = (g_id >> 1) & 3;
  uint32_t* sm_t0 = sm.kloop.tile[warp][0];
  uint32_t* sm_t1 = sm.kloop.tile[warp][1];

  auto decode_pair_to_a = [&](int dst_st, int k16_base, const uint4& v_pair) {
    store_tile_pair_smem_contig<T::W>(v_pair, sm_t0, lane);
    __syncwarp();
    const uint32_t q0_lo = p_lo.decode(sm_t0);
    const uint32_t q0_hi = p_lo.decode_hi(sm_t0);
    const uint32_t q1_lo = p_lo.decode(sm_t1);
    const uint32_t q1_hi = p_lo.decode_hi(sm_t1);
    const int swz0 = (k16_base ^ a_swz_mask) << 4;
    const int swz1 = ((k16_base + 1) ^ a_swz_mask) << 4;
    reinterpret_cast<uint32_t*>(&sm.kloop.a[dst_st][w_r_lo][swz0])[t_id] = q0_lo;
    reinterpret_cast<uint32_t*>(&sm.kloop.a[dst_st][w_r_hi][swz0])[t_id] = q0_hi;
    reinterpret_cast<uint32_t*>(&sm.kloop.a[dst_st][w_r_lo][swz1])[t_id] = q1_lo;
    reinterpret_cast<uint32_t*>(&sm.kloop.a[dst_st][w_r_hi][swz1])[t_id] = q1_hi;
  };

  auto load_b = [&](int dst_st, int k_base) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = p * 256 + tid;
      const int r = idx >> 2;
      const int k16 = idx & 3;
      const int k16_swz = k16 ^ ((r >> 1) & 3);
      const bool bv = (r < nc);
      const int8_t* bp = bv ? (x_i8 + static_cast<int64_t>(r_base + r) * K + k_base + (k16 << 4)) : x_i8;
      fitq1_cp_async_cg_16(&sm.kloop.b[dst_st][r][k16_swz << 4], bp, bv ? 16 : 0);
    }
    vx::gpu::cp_async_commit();
  };

  const int a_ld_r = wm * 64 + (lane & 15);
  const int a_ld_k16 = lane >> 4;
  const int b_ld_r = wn * 32 + (lane & 7);
  const int b_ld_k16 = (lane >> 3) & 1;
  const bool warp_n_full = (wn * 32 + 32 <= nc);
  const bool warp_n_active = (wn * 32 < nc);

  if (tc_start < tc_end) {
    load_b(0, tc_start * 16);
    const uint4 v0 = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(tc_start) * T::W, lane);
    const uint4 v1 = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(tc_start + 2) * T::W, lane);
    decode_pair_to_a(0, 0, v0);
    __syncwarp();
    decode_pair_to_a(0, 2, v1);
    vx::gpu::cp_async_wait<0>();
    __syncthreads();

    int st = 0;
#pragma unroll 1
    for (int tc = tc_start; tc < tc_end; tc += 4) {
      const bool has_next = (tc + 4 < tc_end);
      const int next_st = st ^ 1;
      uint4 nv0{}, nv1{};
      if (has_next) {
        load_b(next_st, (tc + 4) * 16);
        nv0 = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(tc + 4) * T::W, lane);
        nv1 = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(tc + 6) * T::W, lane);
      }

      if (warp_n_full) {
        // K-substep 0 (k=0..31): 16 MMAs overlapped with decoding next tile pair 0
        {
          uint32_t af[4][4];
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            const int r = a_ld_r + mi * 16;
            const int k16_swz = a_ld_k16 ^ ((r >> 1) & 3);
            fitq1_ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], &sm.kloop.a[st][r][k16_swz << 4]);
          }
#pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
            const int r = b_ld_r + ni * 8;
            const int k16_swz = b_ld_k16 ^ ((r >> 1) & 3);
            uint32_t b0, b1;
            fitq1_ldmatrix_x2(b0, b1, &sm.kloop.b[st][r][k16_swz << 4]);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
              vx::gpu::mma_m16n8k32_s32_u8_s8(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                              af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                              static_cast<int32_t>(b0), static_cast<int32_t>(b1));
            }
          }
        }
        if (has_next) {
          decode_pair_to_a(next_st, 0, nv0);
        }
        // K-substep 1 (k=32..63): 16 MMAs overlapped with decoding next tile pair 1
        {
          uint32_t af[4][4];
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            const int r = a_ld_r + mi * 16;
            const int k16_swz = (2 + a_ld_k16) ^ ((r >> 1) & 3);
            fitq1_ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], &sm.kloop.a[st][r][k16_swz << 4]);
          }
#pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
            const int r = b_ld_r + ni * 8;
            const int k16_swz = (2 + b_ld_k16) ^ ((r >> 1) & 3);
            uint32_t b0, b1;
            fitq1_ldmatrix_x2(b0, b1, &sm.kloop.b[st][r][k16_swz << 4]);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
              vx::gpu::mma_m16n8k32_s32_u8_s8(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                              af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                              static_cast<int32_t>(b0), static_cast<int32_t>(b1));
            }
          }
        }
        if (has_next) {
          __syncwarp();
          decode_pair_to_a(next_st, 2, nv1);
        }
      } else {
        if (warp_n_active) {
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const int k16_off = ks * 2;
            uint32_t af[4][4];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
              const int r = a_ld_r + mi * 16;
              const int k16_swz = (k16_off + a_ld_k16) ^ ((r >> 1) & 3);
              fitq1_ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], &sm.kloop.a[st][r][k16_swz << 4]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
              if (wn * 32 + ni * 8 < nc) {
                const int r = b_ld_r + ni * 8;
                const int k16_swz = (k16_off + b_ld_k16) ^ ((r >> 1) & 3);
                uint32_t b0, b1;
                fitq1_ldmatrix_x2(b0, b1, &sm.kloop.b[st][r][k16_swz << 4]);
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                  vx::gpu::mma_m16n8k32_s32_u8_s8(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                                  af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                                  static_cast<int32_t>(b0), static_cast<int32_t>(b1));
                }
              }
            }
          }
        }
        // ALL 8 warps unconditionally decode their 16 M-rows of `sm.kloop.a[next_st]` even on partial N-tiles!
        if (has_next) {
          decode_pair_to_a(next_st, 0, nv0);
          __syncwarp();
          decode_pair_to_a(next_st, 2, nv1);
        }
      }

      if (has_next) {
        vx::gpu::cp_async_wait<0>();
        __syncthreads();
        st = next_st;
      }
    }
  }
  __syncthreads();

  const int col0 = lane * 4;
  uint32_t out_sw = 0u;
  if (rot_out == 128 && out_signs) {
    out_sw = __ldg(out_signs + ((bm0 + col0) >> 5));
  }
  const int out_sh = (bm0 + col0) & 31;
  float* seg_y = nullptr;
  int seg_base = 0, seg_ldy = 0;
  fitq1_resolve_seg(segs, bm0, seg_y, seg_base, seg_ldy);
  const int seg_col_off = (bm0 - seg_base) + col0;

  if constexpr (!SPLIT_Z) {
    (void)sm_is_last; (void)gz; (void)split_ws; (void)split_cnt;
    float sr_lo[4], sr_hi[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int m_lo = wm * 64 + mi * 16 + g_id;
      sr_lo[mi] = fitq1_f16(__ldg(s_row + bm0 + m_lo)) * unit;
      sr_hi[mi] = fitq1_f16(__ldg(s_row + bm0 + m_lo + 8)) * unit;
    }
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int ti0 = wn * 32 + ni * 8 + 2 * t_id;
      const int ti1 = ti0 + 1;
      const int ep_r0 = wn * 8 + 2 * t_id;
      const int ep_r1 = ep_r0 + 1;
      if (ti0 < nc) {
        const float xs0 = sm_scale[ti0];
        const int32_t xa0 = sm_sum[ti0];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int m_lo = wm * 64 + mi * 16 + g_id;
          sm.ep[ep_r0][m_lo] = fitq1_epilogue_scale(acc[mi][ni][0], xa0, T::c256, xs0, sr_lo[mi]);
          sm.ep[ep_r0][m_lo + 8] = fitq1_epilogue_scale(acc[mi][ni][2], xa0, T::c256, xs0, sr_hi[mi]);
        }
      }
      if (ti1 < nc) {
        const float xs1 = sm_scale[ti1];
        const int32_t xa1 = sm_sum[ti1];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int m_lo = wm * 64 + mi * 16 + g_id;
          sm.ep[ep_r1][m_lo] = fitq1_epilogue_scale(acc[mi][ni][1], xa1, T::c256, xs1, sr_lo[mi]);
          sm.ep[ep_r1][m_lo + 8] = fitq1_epilogue_scale(acc[mi][ni][3], xa1, T::c256, xs1, sr_hi[mi]);
        }
      }
      __syncthreads();

#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int row_e = warp + p * 8;
        const int ti = (row_e >> 3) * 32 + ni * 8 + (row_e & 7);
        if (ti < nc) {
          const float4 v = *reinterpret_cast<const float4*>(&sm.ep[row_e][col0]);
          float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
          if (rot_out == 128) {
            warp_fwht128_in_reg(v0, v1, v2, v3, lane);
            if (out_signs) {
              if ((out_sw >> (out_sh + 0)) & 1u) v0 = -v0;
              if ((out_sw >> (out_sh + 1)) & 1u) v1 = -v1;
              if ((out_sw >> (out_sh + 2)) & 1u) v2 = -v2;
              if ((out_sw >> (out_sh + 3)) & 1u) v3 = -v3;
            }
          }
          float* dst = seg_y + static_cast<int64_t>(r_base + ti) * seg_ldy + seg_col_off;
          if (add_to_y) {
            const float4 cur = *reinterpret_cast<const float4*>(dst);
            *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
          } else {
            *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
          }
        }
      }
      if (ni < 3) __syncthreads();
    }
  } else {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int ti0 = wn * 32 + ni * 8 + 2 * t_id;
      const int ti1 = ti0 + 1;
      if (ti0 < nc) {
        const int64_t base0 = (static_cast<int64_t>(z) * R + r_base + ti0) * M;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int gr_lo = bm0 + wm * 64 + mi * 16 + g_id;
          split_ws[base0 + gr_lo] = acc[mi][ni][0];
          split_ws[base0 + gr_lo + 8] = acc[mi][ni][2];
        }
      }
      if (ti1 < nc) {
        const int64_t base1 = (static_cast<int64_t>(z) * R + r_base + ti1) * M;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int gr_lo = bm0 + wm * 64 + mi * 16 + g_id;
          split_ws[base1 + gr_lo] = acc[mi][ni][1];
          split_ws[base1 + gr_lo + 8] = acc[mi][ni][3];
        }
      }
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      sm_is_last = (atomicInc(&split_cnt[bid], static_cast<unsigned int>(gz - 1)) ==
                    static_cast<unsigned int>(gz - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (sm_is_last) {
      __threadfence();
      for (int p = 0; p < 4; ++p) {
        const int tok_base = p * 32;
        if (tok_base >= nc) break;
        const int n_toks = min(32, nc - tok_base);
        const int n_cells = n_toks * 128;
        for (int cell = tid; cell < n_cells; cell += 256) {
          const int lt = cell >> 7;
          const int lr = cell & 127;
          const int ti = tok_base + lt;
          const int tok = r_base + ti;
          const int gr = bm0 + lr;
          int32_t tot = 0;
          for (int zz = 0; zz < gz; ++zz) {
            const int32_t* p_ws = split_ws + (static_cast<int64_t>(zz) * R + tok) * M + gr;
            int32_t v;
            asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p_ws));
            tot += v;
          }
          const float sr_g = fitq1_f16(__ldg(s_row + gr)) * unit;
          sm.ep[lt][lr] = fitq1_epilogue_scale(tot, sm_sum[ti], T::c256, sm_scale[ti], sr_g);
        }
        __syncthreads();
        for (int tok = warp; tok < n_toks; tok += 8) {
          const float4 v = *reinterpret_cast<const float4*>(&sm.ep[tok][col0]);
          float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
          if (rot_out == 128) {
            warp_fwht128_in_reg(v0, v1, v2, v3, lane);
            if (out_signs) {
              if ((out_sw >> (out_sh + 0)) & 1u) v0 = -v0;
              if ((out_sw >> (out_sh + 1)) & 1u) v1 = -v1;
              if ((out_sw >> (out_sh + 2)) & 1u) v2 = -v2;
              if ((out_sw >> (out_sh + 3)) & 1u) v3 = -v3;
            }
          }
          float* dst = seg_y + static_cast<int64_t>(r_base + tok_base + tok) * seg_ldy + seg_col_off;
          if (add_to_y) {
            const float4 cur = *reinterpret_cast<const float4*>(dst);
            *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
          } else {
            *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
          }
        }
        if (p + 1 < 4 && (p + 1) * 32 < nc) __syncthreads();
      }
    }
  }
#else
  (void)streams; (void)s_row; (void)out_signs; (void)unit; (void)rot_out;
  (void)x_i8; (void)x_scale; (void)x_sum; (void)R; (void)M; (void)K; (void)add_to_y; (void)segs;
  (void)gz; (void)split_ws; (void)split_cnt;
#endif
}

// Ultra-High-Throughput Ampere sm_80/sm_86 Native INT4 Tensor Core (`mma.m16n8k64.s4.s4`, 569 TOP/s on RTX 3090,
// 202 TOP/s on RTX 3060!) 64x256x128 Zero-Spill Per-Row ACIQ Prefill Kernel (`R >= 129`, `M % 64 == 0`, `K % 128 == 0`):
//   - 2x higher weight reuse (`N_CTA=256`, ONLY 4 FITQ tiles/warp = exact same decode budget as INT8 128x128x64 for 2x MACs!)
//   - 100% int32 accumulation (`acc[2][8][4]` = 64 regs -> ZERO spills, ZERO I2F/FFMA in K-loop!)
//   - `ldmatrix.x4` for BOTH A and B + 3-instr `PRMT+SHFL+PRMT` bank-conflict-free s4 packing!
//   - <= 46 KiB SMEM -> guaranteed 2 CTAs/SM (`16` warps/SM) across all 7 codes (`t2..t6`).
template <int CODE, bool SPLIT_Z = false>
__global__ void __launch_bounds__(256, 2) m5_fitq1_packed_imma4_64x256_kernel(
    const uint32_t* __restrict__ streams, const uint16_t* __restrict__ s_row,
    float unit,
    const uint8_t* __restrict__ x_s4, const float* __restrict__ x_rscale, const int32_t* __restrict__ x_rsum,
    int R, int M, int K, bool add_to_y, Fitq1OutSeg4 segs,
    int gz = 1, int32_t* __restrict__ split_ws = nullptr, unsigned int* __restrict__ split_cnt = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  using T = CodeTraits<CODE>;
  using S4 = Fitq1S4Traits<CODE>;
  union SmemUnion {
    struct {
      alignas(16) uint8_t a[2][64][64];   //  8 KiB: 64 rows x 128 s4 nibbles (XOR-swizzled)
      alignas(16) uint8_t b[2][256][64];  // 32 KiB: 256 toks x 128 s4 nibbles (XOR-swizzled)
      alignas(16) uint32_t tile[8][2][T::W];
    } kloop;
    alignas(16) float ep[32][68];         //  8.5 KiB coalesced float4 epilogue (0 extra SMEM!)
  };
  __shared__ SmemUnion sm;
  __shared__ int sm_is_last;

  const int grid_m = M >> 6;
  const int grid_n = (R + 255) >> 8;
  constexpr int kGrpM = 8;
  const int bid = static_cast<int>(blockIdx.y) * grid_m + static_cast<int>(blockIdx.x);
  const int blk_per_grp = kGrpM * grid_n;
  const int grp_id = bid / blk_per_grp;
  const int first_m = grp_id * kGrpM;
  const int grp_m = min(kGrpM, grid_m - first_m);
  const int in_grp = bid - grp_id * blk_per_grp;
  const int bm0 = (first_m + (in_grp % grp_m)) * 64;
  const int r_base = (in_grp / grp_m) * 256;
  if (bm0 >= M || r_base >= R) return;
  const int nc = min(256, R - r_base);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int wm = warp >> 2;   // 0..1 (32 M-rows / warp -> 2 m16 tiles)
  const int wn = warp & 3;    // 0..3 (64 N-toks / warp -> 8 n8 tiles = 4 x ldmatrix.x4!)

  int32_t acc[2][8][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      acc[mi][ni][0] = 0; acc[mi][ni][1] = 0; acc[mi][ni][2] = 0; acc[mi][ni][3] = 0;
    }
  }

  const int tc_n = K >> 4;
  const int nb = K >> 7;
  const int z = SPLIT_Z ? static_cast<int>(blockIdx.z) : 0;
  const int b_start = SPLIT_Z ? ((nb * z) / gz) : 0;
  const int b_end = SPLIT_Z ? ((nb * (z + 1)) / gz) : nb;

  // Cooperative 8-warp decode: 4 row-tiles x 2 K-halves = ONLY 2 tile-pairs (4 FITQ tiles) per warp per K=128!
  const int w_rt = warp >> 1;
  const int w_kh = warp & 1;
  const int tr = (bm0 >> 4) + w_rt;
  const uint32_t* row_tiles = streams + static_cast<int64_t>(tr) * tc_n * T::W;

  Fitq1StepPlan<CODE> p_lo;
  p_lo.init(lane);

  const int w_r_lo = w_rt * 16 + g_id;
  const int w_r_hi = w_r_lo + 8;
  const int a_swz_mask = (g_id >> 1) & 3;
  const int is_odd_t = t_id & 1;
  const int s4_widx = (is_odd_t << 1) | (t_id >> 1);
  const uint32_t s4_perm = is_odd_t ? 0x3276u : 0x5410u;
  uint32_t* sm_t0 = sm.kloop.tile[warp][0];
  uint32_t* sm_t1 = sm.kloop.tile[warp][1];

  auto decode_pair_to_a_s4 = [&](int dst_st, int k16_idx, const uint4& v_pair) {
    store_tile_pair_smem_contig<T::W>(v_pair, sm_t0, lane);
    __syncwarp();
    const uint32_t t0_lo = p_lo.decode_s4_t(sm_t0);
    const uint32_t t1_lo = p_lo.decode_s4_t(sm_t1);
    const uint32_t p_lo_w = __byte_perm(t0_lo, t1_lo, 0x6420u);
    const uint32_t peer_lo = __shfl_xor_sync(0xFFFFFFFFu, p_lo_w, 1);
    const uint32_t word_lo = __byte_perm(p_lo_w, peer_lo, s4_perm);

    const uint32_t t0_hi = p_lo.decode_hi_s4_t(sm_t0);
    const uint32_t t1_hi = p_lo.decode_hi_s4_t(sm_t1);
    const uint32_t p_hi_w = __byte_perm(t0_hi, t1_hi, 0x6420u);
    const uint32_t peer_hi = __shfl_xor_sync(0xFFFFFFFFu, p_hi_w, 1);
    const uint32_t word_hi = __byte_perm(p_hi_w, peer_hi, s4_perm);

    const int swz = (k16_idx ^ a_swz_mask) << 4;
    reinterpret_cast<uint32_t*>(&sm.kloop.a[dst_st][w_r_lo][swz])[s4_widx] = word_lo;
    reinterpret_cast<uint32_t*>(&sm.kloop.a[dst_st][w_r_hi][swz])[s4_widx] = word_hi;
  };

  auto load_b = [&](int dst_st, int blk) {
    const int k_byte_base = blk << 6;
    const int k_half = K >> 1;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int idx = p * 256 + tid;
      const int r = idx >> 2;
      const int k16 = idx & 3;
      const int k16_swz = k16 ^ ((r >> 1) & 3);
      const bool bv = (r < nc);
      const uint8_t* bp = bv ? (x_s4 + static_cast<int64_t>(r_base + r) * k_half + k_byte_base + (k16 << 4)) : x_s4;
      fitq1_cp_async_cg_16(&sm.kloop.b[dst_st][r][k16_swz << 4], bp, bv ? 16 : 0);
    }
    vx::gpu::cp_async_commit();
  };

  const int a_ld_r = wm * 32 + (lane & 15);
  const int a_ld_k16 = lane >> 4;
  const int b4_tok = ((lane >> 4) << 3) | (lane & 7);
  const int b4_k16 = (lane >> 3) & 1;
  const int b_ld_r = wn * 64 + b4_tok;
  const bool warp_n_full = (wn * 64 + 64 <= nc);
  const bool warp_n_active = (wn * 64 < nc);
  const int w_tc_off = w_kh * 4;
  const int w_k16_base = w_kh * 2;

  if (b_start < b_end) {
    load_b(0, b_start);
    const int tc0 = (b_start << 3) + w_tc_off;
    const uint4 v0 = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(tc0 + 0) * T::W, lane);
    const uint4 v1 = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(tc0 + 2) * T::W, lane);
    decode_pair_to_a_s4(0, w_k16_base + 0, v0);
    __syncwarp();
    decode_pair_to_a_s4(0, w_k16_base + 1, v1);
    vx::gpu::cp_async_wait<0>();
    __syncthreads();

    int st = 0;
#pragma unroll 1
    for (int b128 = b_start; b128 < b_end; ++b128) {
      const bool has_next = (b128 + 1 < b_end);
      const int next_st = st ^ 1;
      const int ntc = ((b128 + 1) << 3) + w_tc_off;
      uint4 nv0{}, nv1{};
      if (has_next) {
        load_b(next_st, b128 + 1);
        nv0 = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(ntc + 0) * T::W, lane);
      }

      if (warp_n_full) {
        // K-substep 0 (k=0..63): 16 m16n8k64.s4 MMAs overlapped with next tile-pair 0!
        {
          uint32_t af[2][4];
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            const int r = a_ld_r + mi * 16;
            const int k16_swz = a_ld_k16 ^ ((r >> 1) & 3);
            fitq1_ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], &sm.kloop.a[st][r][k16_swz << 4]);
          }
#pragma unroll
          for (int np = 0; np < 4; ++np) {
            const int r = b_ld_r + np * 16;
            const int k16_swz = b4_k16 ^ ((r >> 1) & 3);
            uint32_t b0, b1, b2, b3;
            fitq1_ldmatrix_x4(b0, b1, b2, b3, &sm.kloop.b[st][r][k16_swz << 4]);
            const int n0 = np * 2;
            const int n1 = n0 + 1;
            vx::gpu::mma_m16n8k64_s32_s4(acc[0][n0][0], acc[0][n0][1], acc[0][n0][2], acc[0][n0][3],
                                         af[0][0], af[0][1], af[0][2], af[0][3], b0, b1);
            vx::gpu::mma_m16n8k64_s32_s4(acc[1][n0][0], acc[1][n0][1], acc[1][n0][2], acc[1][n0][3],
                                         af[1][0], af[1][1], af[1][2], af[1][3], b0, b1);
            vx::gpu::mma_m16n8k64_s32_s4(acc[0][n1][0], acc[0][n1][1], acc[0][n1][2], acc[0][n1][3],
                                         af[0][0], af[0][1], af[0][2], af[0][3], b2, b3);
            vx::gpu::mma_m16n8k64_s32_s4(acc[1][n1][0], acc[1][n1][1], acc[1][n1][2], acc[1][n1][3],
                                         af[1][0], af[1][1], af[1][2], af[1][3], b2, b3);
          }
        }
        if (has_next) {
          nv1 = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(ntc + 2) * T::W, lane);
          decode_pair_to_a_s4(next_st, w_k16_base + 0, nv0);
        }
        // K-substep 1 (k=64..127): 16 m16n8k64.s4 MMAs overlapped with next tile-pair 1!
        {
          uint32_t af[2][4];
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            const int r = a_ld_r + mi * 16;
            const int k16_swz = (2 + a_ld_k16) ^ ((r >> 1) & 3);
            fitq1_ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], &sm.kloop.a[st][r][k16_swz << 4]);
          }
#pragma unroll
          for (int np = 0; np < 4; ++np) {
            const int r = b_ld_r + np * 16;
            const int k16_swz = (2 + b4_k16) ^ ((r >> 1) & 3);
            uint32_t b0, b1, b2, b3;
            fitq1_ldmatrix_x4(b0, b1, b2, b3, &sm.kloop.b[st][r][k16_swz << 4]);
            const int n0 = np * 2;
            const int n1 = n0 + 1;
            vx::gpu::mma_m16n8k64_s32_s4(acc[0][n0][0], acc[0][n0][1], acc[0][n0][2], acc[0][n0][3],
                                         af[0][0], af[0][1], af[0][2], af[0][3], b0, b1);
            vx::gpu::mma_m16n8k64_s32_s4(acc[1][n0][0], acc[1][n0][1], acc[1][n0][2], acc[1][n0][3],
                                         af[1][0], af[1][1], af[1][2], af[1][3], b0, b1);
            vx::gpu::mma_m16n8k64_s32_s4(acc[0][n1][0], acc[0][n1][1], acc[0][n1][2], acc[0][n1][3],
                                         af[0][0], af[0][1], af[0][2], af[0][3], b2, b3);
            vx::gpu::mma_m16n8k64_s32_s4(acc[1][n1][0], acc[1][n1][1], acc[1][n1][2], acc[1][n1][3],
                                         af[1][0], af[1][1], af[1][2], af[1][3], b2, b3);
          }
        }
        if (has_next) {
          __syncwarp();
          decode_pair_to_a_s4(next_st, w_k16_base + 1, nv1);
        }
      } else {
        if (warp_n_active) {
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const int k16_off = ks * 2;
            uint32_t af[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              const int r = a_ld_r + mi * 16;
              const int k16_swz = (k16_off + a_ld_k16) ^ ((r >> 1) & 3);
              fitq1_ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], &sm.kloop.a[st][r][k16_swz << 4]);
            }
#pragma unroll
            for (int np = 0; np < 4; ++np) {
              if (wn * 64 + np * 16 < nc) {
                const int r = b_ld_r + np * 16;
                const int k16_swz = (k16_off + b4_k16) ^ ((r >> 1) & 3);
                uint32_t b0, b1, b2, b3;
                fitq1_ldmatrix_x4(b0, b1, b2, b3, &sm.kloop.b[st][r][k16_swz << 4]);
                const int n0 = np * 2;
                const int n1 = n0 + 1;
                vx::gpu::mma_m16n8k64_s32_s4(acc[0][n0][0], acc[0][n0][1], acc[0][n0][2], acc[0][n0][3],
                                             af[0][0], af[0][1], af[0][2], af[0][3], b0, b1);
                vx::gpu::mma_m16n8k64_s32_s4(acc[1][n0][0], acc[1][n0][1], acc[1][n0][2], acc[1][n0][3],
                                             af[1][0], af[1][1], af[1][2], af[1][3], b0, b1);
                vx::gpu::mma_m16n8k64_s32_s4(acc[0][n1][0], acc[0][n1][1], acc[0][n1][2], acc[0][n1][3],
                                             af[0][0], af[0][1], af[0][2], af[0][3], b2, b3);
                vx::gpu::mma_m16n8k64_s32_s4(acc[1][n1][0], acc[1][n1][1], acc[1][n1][2], acc[1][n1][3],
                                             af[1][0], af[1][1], af[1][2], af[1][3], b2, b3);
              }
            }
          }
        }
        if (has_next) {
          nv1 = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(ntc + 2) * T::W, lane);
          decode_pair_to_a_s4(next_st, w_k16_base + 0, nv0);
          __syncwarp();
          decode_pair_to_a_s4(next_st, w_k16_base + 1, nv1);
        }
      }

      if (has_next) {
        vx::gpu::cp_async_wait<0>();
        __syncthreads();
        st = next_st;
      }
    }
  }
  __syncthreads();

  const int hw = tid >> 4;
  const int hl = tid & 15;
  const int col0 = hl * 4;
  float* seg_y = nullptr;
  int seg_base = 0, seg_ldy = 0;
  fitq1_resolve_seg(segs, bm0, seg_y, seg_base, seg_ldy);
  const int seg_col_off = (bm0 - seg_base) + col0;
  const float unit_s4 = unit * S4::kStep;

  auto scale_val = [](int32_t av, float xs, int32_t xa, float sr_u4) -> float {
    if constexpr (S4::kHasBiasRem) {
      return __fmaf_rn(static_cast<float>(av), xs, (S4::kBiasOverStep * static_cast<float>(xa)) * xs) * sr_u4;
    } else {
      (void)xa;
      return static_cast<float>(av) * (xs * sr_u4);
    }
  };

  if constexpr (!SPLIT_Z) {
    (void)sm_is_last; (void)gz; (void)split_ws; (void)split_cnt;
    float sr_lo[2], sr_hi[2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int m_lo = wm * 32 + mi * 16 + g_id;
      sr_lo[mi] = fitq1_f16(__ldg(s_row + bm0 + m_lo)) * unit_s4;
      sr_hi[mi] = fitq1_f16(__ldg(s_row + bm0 + m_lo + 8)) * unit_s4;
    }
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int ti0 = wn * 64 + ni * 8 + 2 * t_id;
      const int ti1 = ti0 + 1;
      const int ep_r0 = wn * 8 + 2 * t_id;
      const int ep_r1 = ep_r0 + 1;
      if (ti0 < nc) {
        const float xs0 = __ldg(x_rscale + r_base + ti0);
        const int32_t xa0 = S4::kHasBiasRem ? __ldg(x_rsum + r_base + ti0) : 0;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          const int m_lo = wm * 32 + mi * 16 + g_id;
          sm.ep[ep_r0][m_lo] = scale_val(acc[mi][ni][0], xs0, xa0, sr_lo[mi]);
          sm.ep[ep_r0][m_lo + 8] = scale_val(acc[mi][ni][2], xs0, xa0, sr_hi[mi]);
        }
      }
      if (ti1 < nc) {
        const float xs1 = __ldg(x_rscale + r_base + ti1);
        const int32_t xa1 = S4::kHasBiasRem ? __ldg(x_rsum + r_base + ti1) : 0;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          const int m_lo = wm * 32 + mi * 16 + g_id;
          sm.ep[ep_r1][m_lo] = scale_val(acc[mi][ni][1], xs1, xa1, sr_lo[mi]);
          sm.ep[ep_r1][m_lo + 8] = scale_val(acc[mi][ni][3], xs1, xa1, sr_hi[mi]);
        }
      }
      __syncthreads();

#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int row_e = hw + p * 16;
        const int ti = (row_e >> 3) * 64 + ni * 8 + (row_e & 7);
        if (ti < nc) {
          const float4 v = *reinterpret_cast<const float4*>(&sm.ep[row_e][col0]);
          float* dst = seg_y + static_cast<int64_t>(r_base + ti) * seg_ldy + seg_col_off;
          if (add_to_y) {
            const float4 cur = *reinterpret_cast<const float4*>(dst);
            *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v.x, cur.y + v.y, cur.z + v.z, cur.w + v.w);
          } else {
            *reinterpret_cast<float4*>(dst) = v;
          }
        }
      }
      if (ni < 7) __syncthreads();
    }
  } else {
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int ti0 = wn * 64 + ni * 8 + 2 * t_id;
      const int ti1 = ti0 + 1;
      if (ti0 < nc) {
        const int64_t base0 = (static_cast<int64_t>(z) * R + r_base + ti0) * M;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          const int gr_lo = bm0 + wm * 32 + mi * 16 + g_id;
          split_ws[base0 + gr_lo] = acc[mi][ni][0];
          split_ws[base0 + gr_lo + 8] = acc[mi][ni][2];
        }
      }
      if (ti1 < nc) {
        const int64_t base1 = (static_cast<int64_t>(z) * R + r_base + ti1) * M;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          const int gr_lo = bm0 + wm * 32 + mi * 16 + g_id;
          split_ws[base1 + gr_lo] = acc[mi][ni][1];
          split_ws[base1 + gr_lo + 8] = acc[mi][ni][3];
        }
      }
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      sm_is_last = (atomicInc(&split_cnt[bid], static_cast<unsigned int>(gz - 1)) ==
                    static_cast<unsigned int>(gz - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (sm_is_last) {
      __threadfence();
      for (int p = 0; p < 8; ++p) {
        const int tok_base = p * 32;
        if (tok_base >= nc) break;
        const int n_toks = min(32, nc - tok_base);
        const int n_cells = n_toks * 64;
        for (int cell = tid; cell < n_cells; cell += 256) {
          const int lt = cell >> 6;
          const int lr = cell & 63;
          const int ti = tok_base + lt;
          const int tok = r_base + ti;
          const int gr = bm0 + lr;
          int32_t tot = 0;
          for (int zz = 0; zz < gz; ++zz) {
            const int32_t* p_ws = split_ws + (static_cast<int64_t>(zz) * R + tok) * M + gr;
            int32_t v;
            asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p_ws));
            tot += v;
          }
          const float sr_g = fitq1_f16(__ldg(s_row + gr)) * unit_s4;
          sm.ep[lt][lr] = scale_val(tot, __ldg(x_rscale + tok), S4::kHasBiasRem ? __ldg(x_rsum + tok) : 0, sr_g);
        }
        __syncthreads();
        for (int tok = hw; tok < n_toks; tok += 16) {
          const float4 v = *reinterpret_cast<const float4*>(&sm.ep[tok][col0]);
          float* dst = seg_y + static_cast<int64_t>(r_base + tok_base + tok) * seg_ldy + seg_col_off;
          if (add_to_y) {
            const float4 cur = *reinterpret_cast<const float4*>(dst);
            *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v.x, cur.y + v.y, cur.z + v.z, cur.w + v.w);
          } else {
            *reinterpret_cast<float4*>(dst) = v;
          }
        }
        if (p + 1 < 8 && (p + 1) * 32 < nc) __syncthreads();
      }
    }
  }
#else
  (void)streams; (void)s_row; (void)unit;
  (void)x_s4; (void)x_rscale; (void)x_rsum; (void)R; (void)M; (void)K; (void)add_to_y; (void)segs;
  (void)gz; (void)split_ws; (void)split_cnt;
#endif
}

// Zero-Spill Ampere sm_80/sm_86 Native INT4 Tensor Core (`mma.m16n8k64.s4.s4`) 128x128x128 FITQ 1.0 Prefill Kernel
// (for `R = 65..128` or fused `rot_out=128 + add_to_y` when no scratch `y_tmp` is provided):
template <int CODE, bool SPLIT_Z = false>
__global__ void __launch_bounds__(256, 2) m5_fitq1_packed_imma4_128x128_kernel(
    const uint32_t* __restrict__ streams, const uint16_t* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, float unit, int rot_out,
    const uint8_t* __restrict__ x_s4, const float* __restrict__ x_rscale, const int32_t* __restrict__ x_rsum,
    int R, int M, int K, bool add_to_y, Fitq1OutSeg4 segs,
    int gz = 1, int32_t* __restrict__ split_ws = nullptr, unsigned int* __restrict__ split_cnt = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  using T = CodeTraits<CODE>;
  using S4 = Fitq1S4Traits<CODE>;
  union SmemUnion {
    struct {
      alignas(16) uint8_t a[2][128][64];  // 16 KiB: 128 rows x 128 s4 nibbles (XOR-swizzled)
      alignas(16) uint8_t b[2][128][64];  // 16 KiB: 128 toks x 128 s4 nibbles (XOR-swizzled)
      alignas(16) uint32_t tile[8][2][T::W];
    } kloop;
    alignas(16) float ep[32][132];        // 16.5 KiB coalesced float4 transpose epilogue
  };
  __shared__ SmemUnion sm;
  __shared__ float sm_scale[128];
  __shared__ int32_t sm_sum[128];
  __shared__ int sm_is_last;

  const int grid_m = M >> 7;
  const int grid_n = (R + 127) >> 7;
  constexpr int kGrpM = 4;
  const int bid = static_cast<int>(blockIdx.y) * grid_m + static_cast<int>(blockIdx.x);
  const int blk_per_grp = kGrpM * grid_n;
  const int grp_id = bid / blk_per_grp;
  const int first_m = grp_id * kGrpM;
  const int grp_m = min(kGrpM, grid_m - first_m);
  const int in_grp = bid - grp_id * blk_per_grp;
  const int bm0 = (first_m + (in_grp % grp_m)) * 128;
  const int r_base = (in_grp / grp_m) * 128;
  if (bm0 >= M || r_base >= R) return;
  const int nc = min(128, R - r_base);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int wm = warp >> 2;   // 0..1 (64 M-rows / warp -> 4 m16 tiles)
  const int wn = warp & 3;    // 0..3 (32 N-rows / warp -> 4 n8 tiles = 2 x ldmatrix.x4!)

  if (tid < 128) {
    if (tid < nc) {
      sm_scale[tid] = __ldg(x_rscale + r_base + tid);
      if constexpr (S4::kHasBiasRem) sm_sum[tid] = __ldg(x_rsum + r_base + tid);
    } else {
      sm_scale[tid] = 0.0f;
      if constexpr (S4::kHasBiasRem) sm_sum[tid] = 0;
    }
  }

  int32_t acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0; acc[mi][ni][1] = 0; acc[mi][ni][2] = 0; acc[mi][ni][3] = 0;
    }
  }

  const int tc_n = K >> 4;
  const int nb = K >> 7;
  const int z = SPLIT_Z ? static_cast<int>(blockIdx.z) : 0;
  const int b_start = SPLIT_Z ? ((nb * z) / gz) : 0;
  const int b_end = SPLIT_Z ? ((nb * (z + 1)) / gz) : nb;
  const int tr = (bm0 >> 4) + warp;
  const uint32_t* row_tiles = streams + static_cast<int64_t>(tr) * tc_n * T::W;

  Fitq1StepPlan<CODE> p_lo;
  p_lo.init(lane);

  const int w_r_lo = warp * 16 + g_id;
  const int w_r_hi = w_r_lo + 8;
  const int a_swz_mask = (g_id >> 1) & 3;
  const int is_odd_t = t_id & 1;
  const int s4_widx = (is_odd_t << 1) | (t_id >> 1);
  const uint32_t s4_perm = is_odd_t ? 0x3276u : 0x5410u;
  uint32_t* sm_t0 = sm.kloop.tile[warp][0];
  uint32_t* sm_t1 = sm.kloop.tile[warp][1];

  auto decode_pair_to_a_s4 = [&](int dst_st, int k16_idx, const uint4& v_pair) {
    store_tile_pair_smem_contig<T::W>(v_pair, sm_t0, lane);
    __syncwarp();
    const uint32_t t0_lo = p_lo.decode_s4_t(sm_t0);
    const uint32_t t1_lo = p_lo.decode_s4_t(sm_t1);
    const uint32_t p_lo_w = __byte_perm(t0_lo, t1_lo, 0x6420u);
    const uint32_t peer_lo = __shfl_xor_sync(0xFFFFFFFFu, p_lo_w, 1);
    const uint32_t word_lo = __byte_perm(p_lo_w, peer_lo, s4_perm);

    const uint32_t t0_hi = p_lo.decode_hi_s4_t(sm_t0);
    const uint32_t t1_hi = p_lo.decode_hi_s4_t(sm_t1);
    const uint32_t p_hi_w = __byte_perm(t0_hi, t1_hi, 0x6420u);
    const uint32_t peer_hi = __shfl_xor_sync(0xFFFFFFFFu, p_hi_w, 1);
    const uint32_t word_hi = __byte_perm(p_hi_w, peer_hi, s4_perm);

    const int swz = (k16_idx ^ a_swz_mask) << 4;
    reinterpret_cast<uint32_t*>(&sm.kloop.a[dst_st][w_r_lo][swz])[s4_widx] = word_lo;
    reinterpret_cast<uint32_t*>(&sm.kloop.a[dst_st][w_r_hi][swz])[s4_widx] = word_hi;
  };

  auto load_b = [&](int dst_st, int blk) {
    const int k_byte_base = blk << 6;
    const int k_half = K >> 1;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = p * 256 + tid;
      const int r = idx >> 2;
      const int k16 = idx & 3;
      const int k16_swz = k16 ^ ((r >> 1) & 3);
      const bool bv = (r < nc);
      const uint8_t* bp = bv ? (x_s4 + static_cast<int64_t>(r_base + r) * k_half + k_byte_base + (k16 << 4)) : x_s4;
      fitq1_cp_async_cg_16(&sm.kloop.b[dst_st][r][k16_swz << 4], bp, bv ? 16 : 0);
    }
    vx::gpu::cp_async_commit();
  };

  const int a_ld_r = wm * 64 + (lane & 15);
  const int a_ld_k16 = lane >> 4;
  const int b4_tok = ((lane >> 4) << 3) | (lane & 7);
  const int b4_k16 = (lane >> 3) & 1;
  const int b_ld_r = wn * 32 + b4_tok;
  const bool warp_n_full = (wn * 32 + 32 <= nc);
  const bool warp_n_active = (wn * 32 < nc);

  if (b_start < b_end) {
    load_b(0, b_start);
    const int tc0 = b_start << 3;
    uint4 vp = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(tc0 + 0) * T::W, lane);
    uint4 vn = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(tc0 + 2) * T::W, lane);
    decode_pair_to_a_s4(0, 0, vp);
    vp = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(tc0 + 4) * T::W, lane);
    __syncwarp();
    decode_pair_to_a_s4(0, 1, vn);
    vn = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(tc0 + 6) * T::W, lane);
    __syncwarp();
    decode_pair_to_a_s4(0, 2, vp);
    __syncwarp();
    decode_pair_to_a_s4(0, 3, vn);
    vx::gpu::cp_async_wait<0>();
    __syncthreads();

    int st = 0;
#pragma unroll 1
    for (int b128 = b_start; b128 < b_end; ++b128) {
      const bool has_next = (b128 + 1 < b_end);
      const int next_st = st ^ 1;
      const int ntc = (b128 + 1) << 3;
      uint4 np0{}, np1{};
      if (has_next) {
        load_b(next_st, b128 + 1);
        np0 = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(ntc + 0) * T::W, lane);
      }

      if (warp_n_full) {
        // K-substep 0 (k=0..63): 16 m16n8k64.s4 MMAs
        {
          uint32_t af[4][4];
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            const int r = a_ld_r + mi * 16;
            const int k16_swz = a_ld_k16 ^ ((r >> 1) & 3);
            fitq1_ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], &sm.kloop.a[st][r][k16_swz << 4]);
          }
#pragma unroll
          for (int np = 0; np < 2; ++np) {
            const int r = b_ld_r + np * 16;
            const int k16_swz = b4_k16 ^ ((r >> 1) & 3);
            uint32_t b0, b1, b2, b3;
            fitq1_ldmatrix_x4(b0, b1, b2, b3, &sm.kloop.b[st][r][k16_swz << 4]);
            const int n0 = np * 2;
            const int n1 = n0 + 1;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
              vx::gpu::mma_m16n8k64_s32_s4(acc[mi][n0][0], acc[mi][n0][1], acc[mi][n0][2], acc[mi][n0][3],
                                           af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1);
              vx::gpu::mma_m16n8k64_s32_s4(acc[mi][n1][0], acc[mi][n1][1], acc[mi][n1][2], acc[mi][n1][3],
                                           af[mi][0], af[mi][1], af[mi][2], af[mi][3], b2, b3);
            }
          }
        }
        if (has_next) {
          np1 = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(ntc + 2) * T::W, lane);
          decode_pair_to_a_s4(next_st, 0, np0);
          np0 = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(ntc + 4) * T::W, lane);
          __syncwarp();
          decode_pair_to_a_s4(next_st, 1, np1);
        }
        // K-substep 1 (k=64..127): 16 m16n8k64.s4 MMAs
        {
          uint32_t af[4][4];
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            const int r = a_ld_r + mi * 16;
            const int k16_swz = (2 + a_ld_k16) ^ ((r >> 1) & 3);
            fitq1_ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], &sm.kloop.a[st][r][k16_swz << 4]);
          }
#pragma unroll
          for (int np = 0; np < 2; ++np) {
            const int r = b_ld_r + np * 16;
            const int k16_swz = (2 + b4_k16) ^ ((r >> 1) & 3);
            uint32_t b0, b1, b2, b3;
            fitq1_ldmatrix_x4(b0, b1, b2, b3, &sm.kloop.b[st][r][k16_swz << 4]);
            const int n0 = np * 2;
            const int n1 = n0 + 1;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
              vx::gpu::mma_m16n8k64_s32_s4(acc[mi][n0][0], acc[mi][n0][1], acc[mi][n0][2], acc[mi][n0][3],
                                           af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1);
              vx::gpu::mma_m16n8k64_s32_s4(acc[mi][n1][0], acc[mi][n1][1], acc[mi][n1][2], acc[mi][n1][3],
                                           af[mi][0], af[mi][1], af[mi][2], af[mi][3], b2, b3);
            }
          }
        }
        if (has_next) {
          np1 = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(ntc + 6) * T::W, lane);
          __syncwarp();
          decode_pair_to_a_s4(next_st, 2, np0);
          __syncwarp();
          decode_pair_to_a_s4(next_st, 3, np1);
        }
      } else {
        if (warp_n_active) {
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const int k16_off = ks * 2;
            uint32_t af[4][4];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
              const int r = a_ld_r + mi * 16;
              const int k16_swz = (k16_off + a_ld_k16) ^ ((r >> 1) & 3);
              fitq1_ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], &sm.kloop.a[st][r][k16_swz << 4]);
            }
#pragma unroll
            for (int np = 0; np < 2; ++np) {
              if (wn * 32 + np * 16 < nc) {
                const int r = b_ld_r + np * 16;
                const int k16_swz = (k16_off + b4_k16) ^ ((r >> 1) & 3);
                uint32_t b0, b1, b2, b3;
                fitq1_ldmatrix_x4(b0, b1, b2, b3, &sm.kloop.b[st][r][k16_swz << 4]);
                const int n0 = np * 2;
                const int n1 = n0 + 1;
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                  vx::gpu::mma_m16n8k64_s32_s4(acc[mi][n0][0], acc[mi][n0][1], acc[mi][n0][2], acc[mi][n0][3],
                                               af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1);
                  vx::gpu::mma_m16n8k64_s32_s4(acc[mi][n1][0], acc[mi][n1][1], acc[mi][n1][2], acc[mi][n1][3],
                                               af[mi][0], af[mi][1], af[mi][2], af[mi][3], b2, b3);
                }
              }
            }
          }
        }
        if (has_next) {
          np1 = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(ntc + 2) * T::W, lane);
          decode_pair_to_a_s4(next_st, 0, np0);
          np0 = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(ntc + 4) * T::W, lane);
          __syncwarp();
          decode_pair_to_a_s4(next_st, 1, np1);
          np1 = prefetch_tile_pair_reg<T::W>(row_tiles + static_cast<int64_t>(ntc + 6) * T::W, lane);
          __syncwarp();
          decode_pair_to_a_s4(next_st, 2, np0);
          __syncwarp();
          decode_pair_to_a_s4(next_st, 3, np1);
        }
      }

      if (has_next) {
        vx::gpu::cp_async_wait<0>();
        __syncthreads();
        st = next_st;
      }
    }
  }
  __syncthreads();

  const int col0 = lane * 4;
  uint32_t out_sw = 0u;
  if (rot_out == 128 && out_signs) {
    out_sw = __ldg(out_signs + ((bm0 + col0) >> 5));
  }
  const int out_sh = (bm0 + col0) & 31;
  float* seg_y = nullptr;
  int seg_base = 0, seg_ldy = 0;
  fitq1_resolve_seg(segs, bm0, seg_y, seg_base, seg_ldy);
  const int seg_col_off = (bm0 - seg_base) + col0;
  const float unit_s4 = unit * S4::kStep;

  auto scale_val = [](int32_t av, float xs, int32_t xa, float sr_u4) -> float {
    if constexpr (S4::kHasBiasRem) {
      return __fmaf_rn(static_cast<float>(av), xs, (S4::kBiasOverStep * static_cast<float>(xa)) * xs) * sr_u4;
    } else {
      (void)xa;
      return static_cast<float>(av) * (xs * sr_u4);
    }
  };

  if constexpr (!SPLIT_Z) {
    (void)sm_is_last; (void)gz; (void)split_ws; (void)split_cnt;
    float sr_lo[4], sr_hi[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int m_lo = wm * 64 + mi * 16 + g_id;
      sr_lo[mi] = fitq1_f16(__ldg(s_row + bm0 + m_lo)) * unit_s4;
      sr_hi[mi] = fitq1_f16(__ldg(s_row + bm0 + m_lo + 8)) * unit_s4;
    }
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int ti0 = wn * 32 + ni * 8 + 2 * t_id;
      const int ti1 = ti0 + 1;
      const int ep_r0 = wn * 8 + 2 * t_id;
      const int ep_r1 = ep_r0 + 1;
      if (ti0 < nc) {
        const float xs0 = sm_scale[ti0];
        const int32_t xa0 = S4::kHasBiasRem ? sm_sum[ti0] : 0;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int m_lo = wm * 64 + mi * 16 + g_id;
          sm.ep[ep_r0][m_lo] = scale_val(acc[mi][ni][0], xs0, xa0, sr_lo[mi]);
          sm.ep[ep_r0][m_lo + 8] = scale_val(acc[mi][ni][2], xs0, xa0, sr_hi[mi]);
        }
      }
      if (ti1 < nc) {
        const float xs1 = sm_scale[ti1];
        const int32_t xa1 = S4::kHasBiasRem ? sm_sum[ti1] : 0;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int m_lo = wm * 64 + mi * 16 + g_id;
          sm.ep[ep_r1][m_lo] = scale_val(acc[mi][ni][1], xs1, xa1, sr_lo[mi]);
          sm.ep[ep_r1][m_lo + 8] = scale_val(acc[mi][ni][3], xs1, xa1, sr_hi[mi]);
        }
      }
      __syncthreads();

#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int row_e = warp + p * 8;
        const int ti = (row_e >> 3) * 32 + ni * 8 + (row_e & 7);
        if (ti < nc) {
          const float4 v = *reinterpret_cast<const float4*>(&sm.ep[row_e][col0]);
          float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
          if (rot_out == 128) {
            warp_fwht128_in_reg(v0, v1, v2, v3, lane);
            if (out_signs) {
              if ((out_sw >> (out_sh + 0)) & 1u) v0 = -v0;
              if ((out_sw >> (out_sh + 1)) & 1u) v1 = -v1;
              if ((out_sw >> (out_sh + 2)) & 1u) v2 = -v2;
              if ((out_sw >> (out_sh + 3)) & 1u) v3 = -v3;
            }
          }
          float* dst = seg_y + static_cast<int64_t>(r_base + ti) * seg_ldy + seg_col_off;
          if (add_to_y) {
            const float4 cur = *reinterpret_cast<const float4*>(dst);
            *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
          } else {
            *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
          }
        }
      }
      if (ni < 3) __syncthreads();
    }
  } else {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int ti0 = wn * 32 + ni * 8 + 2 * t_id;
      const int ti1 = ti0 + 1;
      if (ti0 < nc) {
        const int64_t base0 = (static_cast<int64_t>(z) * R + r_base + ti0) * M;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int gr_lo = bm0 + wm * 64 + mi * 16 + g_id;
          split_ws[base0 + gr_lo] = acc[mi][ni][0];
          split_ws[base0 + gr_lo + 8] = acc[mi][ni][2];
        }
      }
      if (ti1 < nc) {
        const int64_t base1 = (static_cast<int64_t>(z) * R + r_base + ti1) * M;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int gr_lo = bm0 + wm * 64 + mi * 16 + g_id;
          split_ws[base1 + gr_lo] = acc[mi][ni][1];
          split_ws[base1 + gr_lo + 8] = acc[mi][ni][3];
        }
      }
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      sm_is_last = (atomicInc(&split_cnt[bid], static_cast<unsigned int>(gz - 1)) ==
                    static_cast<unsigned int>(gz - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (sm_is_last) {
      __threadfence();
      for (int p = 0; p < 4; ++p) {
        const int tok_base = p * 32;
        if (tok_base >= nc) break;
        const int n_toks = min(32, nc - tok_base);
        const int n_cells = n_toks * 128;
        for (int cell = tid; cell < n_cells; cell += 256) {
          const int lt = cell >> 7;
          const int lr = cell & 127;
          const int ti = tok_base + lt;
          const int tok = r_base + ti;
          const int gr = bm0 + lr;
          int32_t tot = 0;
          for (int zz = 0; zz < gz; ++zz) {
            const int32_t* p_ws = split_ws + (static_cast<int64_t>(zz) * R + tok) * M + gr;
            int32_t v;
            asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p_ws));
            tot += v;
          }
          const float sr_g = fitq1_f16(__ldg(s_row + gr)) * unit_s4;
          sm.ep[lt][lr] = scale_val(tot, __ldg(x_rscale + tok), S4::kHasBiasRem ? __ldg(x_rsum + tok) : 0, sr_g);
        }
        __syncthreads();
        for (int tok = warp; tok < n_toks; tok += 8) {
          const float4 v = *reinterpret_cast<const float4*>(&sm.ep[tok][col0]);
          float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
          if (rot_out == 128) {
            warp_fwht128_in_reg(v0, v1, v2, v3, lane);
            if (out_signs) {
              if ((out_sw >> (out_sh + 0)) & 1u) v0 = -v0;
              if ((out_sw >> (out_sh + 1)) & 1u) v1 = -v1;
              if ((out_sw >> (out_sh + 2)) & 1u) v2 = -v2;
              if ((out_sw >> (out_sh + 3)) & 1u) v3 = -v3;
            }
          }
          float* dst = seg_y + static_cast<int64_t>(r_base + tok_base + tok) * seg_ldy + seg_col_off;
          if (add_to_y) {
            const float4 cur = *reinterpret_cast<const float4*>(dst);
            *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
          } else {
            *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
          }
        }
        if (p + 1 < 4 && (p + 1) * 32 < nc) __syncthreads();
      }
    }
  }
#else
  (void)streams; (void)s_row; (void)out_signs; (void)unit; (void)rot_out;
  (void)x_s4; (void)x_rscale; (void)x_rsum; (void)R; (void)M; (void)K; (void)add_to_y; (void)segs;
  (void)gz; (void)split_ws; (void)split_cnt;
#endif
}

// High-occupancy Super-Step Ampere 128x16 / 128x32 FITQ 1.0 IMMA SpecDecode Kernel (`R = 8..32`):
// - Stages full 128B cache-line `x_i8` super-steps (`b[2][16][128]` = 4 KiB for R<=16, `b[2][32][64]` for R=17..32),
//   cutting CTA `__syncthreads()` by 2x (t2..t5) to 4x (t6!) while 8 warps stream `tile[warp][2]` independently via `__syncwarp()`!
// - Every tier (`t2..t6`) fits single-pass warp-uniform `cp.async.cg.16B` (`<= 32` chunks, zero loop!) & <= 12.5 KiB SMEM (4 CTAs/SM!).
// - Single `Fitq1StepPlan` (`decode` + `decode_hi`) + overlapped step-1 decode + FUSED `inv_rot128` + optional bit-exact Split-K!
template <int CODE, int NTILES, bool SPLIT_Z = false>
__global__ void __launch_bounds__(256, 4) m5_fitq1_packed_imma_128x16_kernel(
    const uint32_t* __restrict__ streams, const uint16_t* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, float unit, int rot_out,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, bool add_to_y, Fitq1OutSeg4 segs,
    int gz = 1, int32_t* __restrict__ split_ws = nullptr, unsigned int* __restrict__ split_cnt = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  using T = CodeTraits<CODE>;
  constexpr int kMaxR = NTILES * 8;
  constexpr int kBTiles = (NTILES == 2) ? 8 : 4;       // 128 cols (full 128B L2 line!) for R<=16, 64 cols for R<=32
  constexpr int kWTiles = 4;                           // 4 tiles (64 cols) for all t2..t6 (<=16.6 KiB, 4 CTAs/SM w/ c100 for t6!)
  constexpr int kSubSteps = kBTiles / kWTiles;         // 2 (R<=16) or 1 (R=17..32) independent warp steps per __syncthreads()!
  constexpr int kStageWords = kWTiles * T::W;
  constexpr int kBCols = kBTiles * 16;
  static_assert((kStageWords & 3) == 0, "kStageWords must be 16B-aligned");
  static_assert(kBTiles % kWTiles == 0, "kBTiles must be a multiple of kWTiles");
  union SmemUnion {
    struct {
      alignas(16) uint32_t tile[8][2][kStageWords];
      alignas(16) int8_t b[2][kMaxR][kBCols];
    } kloop;
    float ep[16][132];
  };
  __shared__ SmemUnion sm;
  __shared__ float sm_scale[kMaxR];
  __shared__ int32_t sm_sum[kMaxR];
  __shared__ int sm_is_last;

  const int bm0 = static_cast<int>(blockIdx.x) * 128;
  if (bm0 >= M) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int tr = (bm0 >> 4) + warp;

  if (tid < kMaxR) {
    if (tid < R) {
      sm_scale[tid] = __ldg(x_scale + tid);
      sm_sum[tid] = __ldg(x_sum + tid);
    } else {
      sm_scale[tid] = 0.0f;
      sm_sum[tid] = 0;
    }
  }

  int32_t id[NTILES][4];
#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    id[nt][0] = 0; id[nt][1] = 0; id[nt][2] = 0; id[nt][3] = 0;
  }

  const int tc_n = K >> 4;
  const int n_pairs = tc_n >> 1;
  const int z = SPLIT_Z ? static_cast<int>(blockIdx.y) : 0;
  const int tc_start = SPLIT_Z ? (((n_pairs * z) / gz) * 2) : 0;
  const int tc_end = SPLIT_Z ? (((n_pairs * (z + 1)) / gz) * 2) : tc_n;
  const uint32_t* row_tiles = streams + static_cast<int64_t>(tr) * tc_n * T::W;
  const int b4_r_off = ((lane >> 4) << 3) | (lane & 7);
  const int b4_k16 = (lane >> 3) & 1;

  Fitq1StepPlan<CODE> p_lo;
  p_lo.init(lane);

  constexpr int kBChunks = kMaxR * kBTiles;  // always 128!
  const bool b_loader = (tid < kBChunks);
  const int br = (kBTiles == 8) ? (tid >> 3) : (tid >> 2);
  const int bk16 = (kBTiles == 8) ? (tid & 7) : (tid & 3);
  const int bk16_swz = (kBTiles == 8) ? (bk16 ^ (br & 7)) : (bk16 ^ (br & 2));
  const bool b_row_valid = b_loader && (br < R);
  const int8_t* b_src_base = b_row_valid ? (x_i8 + static_cast<int64_t>(br) * K + (bk16 << 4)) : x_i8;
  const bool full_r = (R == kMaxR);

  auto issue_w = [&](int st_t, int tc_base, int n_t) {
    const int n_chunks = (n_t * T::W) >> 2;
    if constexpr (kStageWords <= 128) {
      if (lane < n_chunks) {
        const uint32_t* gsrc = row_tiles + static_cast<int64_t>(tc_base) * T::W + (lane << 2);
        fitq1_cp_async_cg_16(sm.kloop.tile[warp][st_t] + (lane << 2), gsrc, 16);
      }
    } else {
#pragma unroll
      for (int c = lane; c < n_chunks; c += 32) {
        const uint32_t* gsrc = row_tiles + static_cast<int64_t>(tc_base) * T::W + (c << 2);
        fitq1_cp_async_cg_16(sm.kloop.tile[warp][st_t] + (c << 2), gsrc, 16);
      }
    }
  };
  auto issue_b = [&](int st_b, int tc_base, int n_b) {
    if (b_loader) {
      const bool valid = b_row_valid && (bk16 < n_b);
      fitq1_cp_async_ca_16(&sm.kloop.b[st_b][br][bk16_swz << 4], b_src_base + tc_base * 16, valid ? 16 : 0);
    }
  };

  if (tc_start < tc_end) {
    issue_b(0, tc_start, min(kBTiles, tc_end - tc_start));
    issue_w(0, tc_start, min(kWTiles, tc_end - tc_start));
    vx::gpu::cp_async_commit();
    vx::gpu::cp_async_wait<0>();
    __syncthreads();

    int st_b = 0;
    int st_t = 0;
#pragma unroll 1
    for (int tc_b = tc_start; tc_b < tc_end; tc_b += kBTiles) {
      const int next_tcb = tc_b + kBTiles;
      const bool has_next_b = (next_tcb < tc_end);
      const int next_nb = has_next_b ? min(kBTiles, tc_end - next_tcb) : 0;

#pragma unroll
      for (int sub = 0; sub < kSubSteps; ++sub) {
        const int tc = tc_b + sub * kWTiles;
        if (tc >= tc_end) break;
        const int cur_nt = min(kWTiles, tc_end - tc);
        const int next_tc = tc + kWTiles;
        const bool has_next_w = (next_tc < tc_end);
        const bool load_nb = (sub == 0) && has_next_b;

        const bool defer_b = (kSubSteps > 1) && load_nb && has_next_w;
        if (defer_b) {
          issue_w(st_t ^ 1, next_tc, min(kWTiles, tc_end - next_tc));
          vx::gpu::cp_async_commit();
          issue_b(st_b ^ 1, next_tcb, next_nb);
          vx::gpu::cp_async_commit();
        } else {
          if (load_nb) issue_b(st_b ^ 1, next_tcb, next_nb);
          if (has_next_w) issue_w(st_t ^ 1, next_tc, min(kWTiles, tc_end - next_tc));
          if (load_nb || has_next_w) vx::gpu::cp_async_commit();
        }

        const int k16_sub = sub * kWTiles;
        const uint32_t* sm_t0 = sm.kloop.tile[warp][st_t];
        const uint32_t* sm_t1 = sm_t0 + T::W;
        const uint32_t a0 = p_lo.decode(sm_t0);
        const uint32_t a1 = p_lo.decode_hi(sm_t0);
        const uint32_t a2 = p_lo.decode(sm_t1);
        const uint32_t a3 = p_lo.decode_hi(sm_t1);

        if constexpr (kWTiles == 4) {
          const bool has_s1 = (cur_nt > 2);
          const uint32_t* sm_t2 = sm_t0 + 2 * T::W;
          const uint32_t* sm_t3 = sm_t2 + T::W;
          uint32_t b2_a0 = 0u, b2_a1 = 0u, b2_a2 = 0u, b2_a3 = 0u;
          constexpr int kNP = NTILES >> 1;
#pragma unroll
          for (int np = 0; np < kNP; ++np) {
            if (full_r || np == 0 || (np * 16 < R)) {
              const int r = np * 16 + b4_r_off;
              const int k16_swz = (kBTiles == 8) ? ((k16_sub + b4_k16) ^ (r & 7)) : (b4_k16 ^ (r & 2));
              uint32_t b0, b1, b2, b3;
              fitq1_ldmatrix_x4(b0, b1, b2, b3, &sm.kloop.b[st_b][r][k16_swz << 4]);
              vx::gpu::mma_m16n8k32_s32_u8_s8(id[2 * np][0], id[2 * np][1], id[2 * np][2], id[2 * np][3],
                                              a0, a1, a2, a3, static_cast<int32_t>(b0), static_cast<int32_t>(b1));
              if (full_r || (2 * np + 1) * 8 < R) {
                vx::gpu::mma_m16n8k32_s32_u8_s8(id[2 * np + 1][0], id[2 * np + 1][1], id[2 * np + 1][2], id[2 * np + 1][3],
                                                a0, a1, a2, a3, static_cast<int32_t>(b2), static_cast<int32_t>(b3));
              }
            }
            if (has_s1 && np == 0) {
              b2_a0 = p_lo.decode(sm_t2);
              b2_a1 = p_lo.decode_hi(sm_t2);
              b2_a2 = p_lo.decode(sm_t3);
              b2_a3 = p_lo.decode_hi(sm_t3);
            }
          }
          if (has_s1) {
#pragma unroll
            for (int np = 0; np < kNP; ++np) {
              if (full_r || np == 0 || (np * 16 < R)) {
                const int r = np * 16 + b4_r_off;
                const int k16_swz = (kBTiles == 8) ? ((k16_sub + 2 + b4_k16) ^ (r & 7)) : ((2 + b4_k16) ^ (r & 2));
                uint32_t b0, b1, b2, b3;
                fitq1_ldmatrix_x4(b0, b1, b2, b3, &sm.kloop.b[st_b][r][k16_swz << 4]);
                vx::gpu::mma_m16n8k32_s32_u8_s8(id[2 * np][0], id[2 * np][1], id[2 * np][2], id[2 * np][3],
                                                b2_a0, b2_a1, b2_a2, b2_a3, static_cast<int32_t>(b0), static_cast<int32_t>(b1));
                if (full_r || (2 * np + 1) * 8 < R) {
                  vx::gpu::mma_m16n8k32_s32_u8_s8(id[2 * np + 1][0], id[2 * np + 1][1], id[2 * np + 1][2], id[2 * np + 1][3],
                                                  b2_a0, b2_a1, b2_a2, b2_a3, static_cast<int32_t>(b2), static_cast<int32_t>(b3));
                }
              }
            }
          }
        } else {
          constexpr int kNP = NTILES >> 1;
#pragma unroll
          for (int np = 0; np < kNP; ++np) {
            if (full_r || np == 0 || (np * 16 < R)) {
              const int r = np * 16 + b4_r_off;
              const int k16_swz = (kBTiles == 8) ? ((k16_sub + b4_k16) ^ (r & 7)) : ((k16_sub + b4_k16) ^ (r & 2));
              uint32_t b0, b1, b2, b3;
              fitq1_ldmatrix_x4(b0, b1, b2, b3, &sm.kloop.b[st_b][r][k16_swz << 4]);
              vx::gpu::mma_m16n8k32_s32_u8_s8(id[2 * np][0], id[2 * np][1], id[2 * np][2], id[2 * np][3],
                                              a0, a1, a2, a3, static_cast<int32_t>(b0), static_cast<int32_t>(b1));
              if (full_r || (2 * np + 1) * 8 < R) {
                vx::gpu::mma_m16n8k32_s32_u8_s8(id[2 * np + 1][0], id[2 * np + 1][1], id[2 * np + 1][2], id[2 * np + 1][3],
                                                a0, a1, a2, a3, static_cast<int32_t>(b2), static_cast<int32_t>(b3));
              }
            }
          }
        }

        if (defer_b) {
          vx::gpu::cp_async_wait<1>();
        } else if (load_nb || has_next_w) {
          vx::gpu::cp_async_wait<0>();
        }
        if (has_next_w) __syncwarp();
        st_t ^= 1;
      }

      if (has_next_b) {
        __syncthreads();
        st_b ^= 1;
      }
    }
  }
  __syncthreads();

  const int ep_col_lo = warp * 16 + g_id;
  const int ep_col_hi = ep_col_lo + 8;
  const int col0 = lane * 4;
  uint32_t out_sw = 0u;
  if (rot_out == 128 && out_signs) {
    out_sw = __ldg(out_signs + ((bm0 + col0) >> 5));
  }
  const int out_sh = (bm0 + col0) & 31;
  float* seg_y = nullptr;
  int seg_base = 0, seg_ldy = 0;
  fitq1_resolve_seg(segs, bm0, seg_y, seg_base, seg_ldy);
  const int seg_col_off = (bm0 - seg_base) + col0;

  if constexpr (!SPLIT_Z) {
    const float sr_lo = fitq1_f16(__ldg(s_row + bm0 + ep_col_lo)) * unit;
    const float sr_hi = fitq1_f16(__ldg(s_row + bm0 + ep_col_hi)) * unit;
    constexpr int kWaves = NTILES >> 1;
#pragma unroll
    for (int p = 0; p < kWaves; ++p) {
      const int tok_base = p * 16;
      if (tok_base < R) {
        const int n_toks = min(16, R - tok_base);

#pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
          const int t = p * 2 + dt;
          const int k0 = dt * 8 + 2 * t_id;
          const int k1 = k0 + 1;
          if (k0 < n_toks) {
            const int ti = tok_base + k0;
            const float xs = sm_scale[ti];
            const int32_t xa = sm_sum[ti];
            sm.ep[k0][ep_col_lo] = fitq1_epilogue_scale(id[t][0], xa, T::c256, xs, sr_lo);
            sm.ep[k0][ep_col_hi] = fitq1_epilogue_scale(id[t][2], xa, T::c256, xs, sr_hi);
          }
          if (k1 < n_toks) {
            const int ti = tok_base + k1;
            const float xs = sm_scale[ti];
            const int32_t xa = sm_sum[ti];
            sm.ep[k1][ep_col_lo] = fitq1_epilogue_scale(id[t][1], xa, T::c256, xs, sr_lo);
            sm.ep[k1][ep_col_hi] = fitq1_epilogue_scale(id[t][3], xa, T::c256, xs, sr_hi);
          }
        }
        __syncthreads();

        for (int tok = warp; tok < n_toks; tok += 8) {
          const float4 v = *reinterpret_cast<const float4*>(&sm.ep[tok][col0]);
          float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
          if (rot_out == 128) {
            warp_fwht128_in_reg(v0, v1, v2, v3, lane);
            if (out_signs) {
              if ((out_sw >> (out_sh + 0)) & 1u) v0 = -v0;
              if ((out_sw >> (out_sh + 1)) & 1u) v1 = -v1;
              if ((out_sw >> (out_sh + 2)) & 1u) v2 = -v2;
              if ((out_sw >> (out_sh + 3)) & 1u) v3 = -v3;
            }
          }
          float* dst = seg_y + static_cast<int64_t>(tok_base + tok) * seg_ldy + seg_col_off;
          if (add_to_y) {
            const float4 cur = *reinterpret_cast<const float4*>(dst);
            *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
          } else {
            *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
          }
        }
        if (p + 1 < kWaves && (p + 1) * 16 < R) __syncthreads();
      }
    }
  } else {
    const int gr_lo = bm0 + ep_col_lo;
    const int gr_hi = bm0 + ep_col_hi;
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      if (nt == 0 || (nt * 8 < R)) {
        const int c0 = nt * 8 + 2 * t_id;
        const int c1 = c0 + 1;
        if (c0 < R) {
          split_ws[(static_cast<int64_t>(z) * R + c0) * M + gr_lo] = id[nt][0];
          split_ws[(static_cast<int64_t>(z) * R + c0) * M + gr_hi] = id[nt][2];
        }
        if (c1 < R) {
          split_ws[(static_cast<int64_t>(z) * R + c1) * M + gr_lo] = id[nt][1];
          split_ws[(static_cast<int64_t>(z) * R + c1) * M + gr_hi] = id[nt][3];
        }
      }
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      sm_is_last = (atomicInc(&split_cnt[blockIdx.x], static_cast<unsigned int>(gz - 1)) ==
                    static_cast<unsigned int>(gz - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (sm_is_last) {
      __threadfence();
      for (int tok_base = 0; tok_base < R; tok_base += 16) {
        const int n_toks = min(16, R - tok_base);
        const int n_cells = n_toks * 128;
        for (int cell = tid; cell < n_cells; cell += 256) {
          const int tok_loc = cell >> 7;
          const int lr = cell & 127;
          const int ti = tok_base + tok_loc;
          const int gr = bm0 + lr;
          int32_t tot = 0;
          for (int zz = 0; zz < gz; ++zz) {
            const int32_t* p_ws = split_ws + (static_cast<int64_t>(zz) * R + ti) * M + gr;
            int32_t v;
            asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p_ws));
            tot += v;
          }
          const float sr_g = fitq1_f16(__ldg(s_row + gr)) * unit;
          sm.ep[tok_loc][lr] = fitq1_epilogue_scale(tot, sm_sum[ti], T::c256, sm_scale[ti], sr_g);
        }
        __syncthreads();

        for (int tok = warp; tok < n_toks; tok += 8) {
          const float4 v = *reinterpret_cast<const float4*>(&sm.ep[tok][col0]);
          float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
          if (rot_out == 128) {
            warp_fwht128_in_reg(v0, v1, v2, v3, lane);
            if (out_signs) {
              if ((out_sw >> (out_sh + 0)) & 1u) v0 = -v0;
              if ((out_sw >> (out_sh + 1)) & 1u) v1 = -v1;
              if ((out_sw >> (out_sh + 2)) & 1u) v2 = -v2;
              if ((out_sw >> (out_sh + 3)) & 1u) v3 = -v3;
            }
          }
          float* dst = seg_y + static_cast<int64_t>(tok_base + tok) * seg_ldy + seg_col_off;
          if (add_to_y) {
            const float4 cur = *reinterpret_cast<const float4*>(dst);
            *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
          } else {
            *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
          }
        }
        if (tok_base + 16 < R) __syncthreads();
      }
    }
  }
#else
  (void)streams; (void)s_row; (void)out_signs; (void)unit; (void)rot_out;
  (void)x_i8; (void)x_scale; (void)x_sum; (void)R; (void)M; (void)K; (void)add_to_y; (void)segs;
  (void)gz; (void)split_ws; (void)split_cnt;
#endif
}

// High-bandwidth Ampere `M=1..7` Pure-AR `dp4a_128` Kernel (`sm_80`/`sm_86`, 1 CTA = 128 output rows = 8 warps):
// - Warp-local 2-stage `cp.async.cg.16B` (L1 bypass -> `x_i8` stays 100% resident in L1 cache across all K-iters!)
// - Batches 4 tiles (`64` cols, `256..512 B` coalesced) for `W <= 32` (`t2..t4`) or 2 tiles for `t5/t6`, ZERO `__syncthreads()` in K-loop!
// - FUSED `inv_rot128` + `out_signs` + `add_to_y` + `float4` `Fitq1OutSeg4` store (eliminates 208 launches & global round-trips/tok!)
// - Optional bit-exact `int32_t` Grid-Z Split-K up to `gz = 8` saturating 28..108 SM Ampere GPUs with zero tail wave!
template <int CODE, int R_BLK, bool SPLIT_Z = false>
__global__ void __launch_bounds__(256, 4) m5_fitq1_packed_dp4a_128_kernel(
    const uint32_t* __restrict__ streams, const uint16_t* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, float unit, int rot_out,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, bool add_to_y, Fitq1OutSeg4 segs,
    int gz = 1, int32_t* __restrict__ split_ws = nullptr, unsigned int* __restrict__ split_cnt = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  using T = CodeTraits<CODE>;
  constexpr int kTiles = 4;
  constexpr int kBatchW = kTiles * T::W;
  constexpr int kLoadChunks = kBatchW >> 2;  // 16..48 -> 1..2 cp.async.cg.16B per lane!

  union SmemUnion {
    alignas(16) uint32_t tile[8][2][kBatchW];
    float ep[R_BLK][132];
  };
  __shared__ SmemUnion sm;
  __shared__ int sm_is_last;

  const int bm0 = static_cast<int>(blockIdx.x) * 128;
  if (bm0 >= M) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tr = (bm0 >> 4) + warp;
  const int lr = lane >> 1;    // 0..15
  const int half = lane & 1;   // 0..1
  const int row = bm0 + warp * 16 + lr;

  const int tc_n = K >> 4;
  const int n_batches = tc_n / kTiles;
  const int z = SPLIT_Z ? static_cast<int>(blockIdx.y) : 0;
  const int b_start = SPLIT_Z ? ((n_batches * z) / gz) : 0;
  const int b_end = SPLIT_Z ? ((n_batches * (z + 1)) / gz) : n_batches;

  const float sr_u = fitq1_f16(__ldg(s_row + row)) * unit;
  const uint32_t* row_tiles = streams + static_cast<int64_t>(tr) * tc_n * T::W;
  const int step0 = lr * 4 + half * 2;
  Fitq1StepPlan<CODE> p0, p1;
  p0.init(step0 + 0);
  p1.init(step0 + 1);

  const int col0 = lane * 4;
  uint32_t out_sw = 0u;
  if (rot_out == 128 && out_signs) {
    out_sw = __ldg(out_signs + ((bm0 + col0) >> 5));
  }
  const int out_sh = (bm0 + col0) & 31;
  float* seg_y = nullptr;
  int seg_base = 0, seg_ldy = 0;
  fitq1_resolve_seg(segs, bm0, seg_y, seg_base, seg_ldy);
  const int seg_col_off = (bm0 - seg_base) + col0;

  auto issue_batch = [&](int st_idx, int batch_idx) {
    if constexpr (kLoadChunks <= 32) {
      if (lane < kLoadChunks) {
        const uint32_t* gsrc = row_tiles + static_cast<int64_t>(batch_idx) * kBatchW + (lane << 2);
        fitq1_cp_async_cg_16(sm.tile[warp][st_idx] + (lane << 2), gsrc, 16);
      }
    } else {
#pragma unroll
      for (int c = lane; c < kLoadChunks; c += 32) {
        const uint32_t* gsrc = row_tiles + static_cast<int64_t>(batch_idx) * kBatchW + (c << 2);
        fitq1_cp_async_cg_16(sm.tile[warp][st_idx] + (c << 2), gsrc, 16);
      }
    }
    vx::gpu::cp_async_commit();
  };

  for (int r0 = 0; r0 < R; r0 += R_BLK) {
    const int nr = (R_BLK == 1) ? 1 : min(R_BLK, R - r0);
    int32_t acc[R_BLK];
#pragma unroll
    for (int i = 0; i < R_BLK; ++i) acc[i] = 0;

    if (b_start < b_end) {
      issue_batch(0, b_start);
      int st = 0;
#pragma unroll 1
      for (int b = b_start; b < b_end; ++b) {
        const bool has_next = (b + 1 < b_end);
        if (has_next) {
          issue_batch(st ^ 1, b + 1);
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncwarp();

        const uint32_t* sm_b = sm.tile[warp][st];
        const int col_base = b * (kTiles * 16) + half * 8;
#pragma unroll
        for (int t = 0; t < kTiles; ++t) {
          uint32_t q0, q1;
          decode_step_pair_smem<CODE>(sm_b + t * T::W, p0, p1, q0, q1);
          const int col = col_base + t * 16;
#pragma unroll
          for (int i = 0; i < R_BLK; ++i) {
            if (R_BLK == 1 || i < nr) {
              const int2 xv = __ldg(reinterpret_cast<const int2*>(x_i8 + static_cast<int64_t>(r0 + i) * K + col));
              acc[i] = dp4a_u8s8(q0, xv.x, acc[i]);
              acc[i] = dp4a_u8s8(q1, xv.y, acc[i]);
            }
          }
        }
        __syncwarp();
        st ^= 1;
      }
    }

    if constexpr (!SPLIT_Z) {
      __syncthreads();
#pragma unroll
      for (int i = 0; i < R_BLK; ++i) {
        if (R_BLK == 1 || i < nr) {
          const int32_t sum = acc[i] + __shfl_xor_sync(0xFFFFFFFFu, acc[i], 1);
          if (half == 0) {
            sm.ep[i][warp * 16 + lr] = fitq1_epilogue_scale(
                sum, __ldg(x_sum + r0 + i), T::c256, __ldg(x_scale + r0 + i), sr_u);
          }
        }
      }
      __syncthreads();
      if (warp < nr) {
        const float4 v = *reinterpret_cast<const float4*>(&sm.ep[warp][col0]);
        float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
        if (rot_out == 128) {
          warp_fwht128_in_reg(v0, v1, v2, v3, lane);
          if (out_signs) {
            if ((out_sw >> (out_sh + 0)) & 1u) v0 = -v0;
            if ((out_sw >> (out_sh + 1)) & 1u) v1 = -v1;
            if ((out_sw >> (out_sh + 2)) & 1u) v2 = -v2;
            if ((out_sw >> (out_sh + 3)) & 1u) v3 = -v3;
          }
        }
        float* dst = seg_y + static_cast<int64_t>(r0 + warp) * seg_ldy + seg_col_off;
        if (add_to_y) {
          const float4 cur = *reinterpret_cast<const float4*>(dst);
          *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
        } else {
          *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
        }
      }
      if (r0 + R_BLK < R) __syncthreads();
    } else {
#pragma unroll
      for (int i = 0; i < R_BLK; ++i) {
        if (R_BLK == 1 || i < nr) {
          const int32_t sum = acc[i] + __shfl_xor_sync(0xFFFFFFFFu, acc[i], 1);
          if (half == 0) {
            split_ws[(static_cast<int64_t>(z) * R + (r0 + i)) * M + row] = sum;
          }
        }
      }
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        sm_is_last = (atomicInc(&split_cnt[blockIdx.x], static_cast<unsigned int>(gz - 1)) ==
                      static_cast<unsigned int>(gz - 1)) ? 1 : 0;
      }
      __syncthreads();
      if (sm_is_last) {
        __threadfence();
        const int total_cells = R * 128;
        for (int c = tid; c < total_cells; c += 256) {
          const int ri = c >> 7;
          const int lr128 = c & 127;
          const int gr = bm0 + lr128;
          int32_t tot = 0;
          for (int zz = 0; zz < gz; ++zz) {
            const int32_t* p_ws = split_ws + (static_cast<int64_t>(zz) * R + ri) * M + gr;
            int32_t v;
            asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p_ws));
            tot += v;
          }
          const float sr_g = fitq1_f16(__ldg(s_row + gr)) * unit;
          sm.ep[ri][lr128] = fitq1_epilogue_scale(tot, __ldg(x_sum + ri), T::c256, __ldg(x_scale + ri), sr_g);
        }
        __syncthreads();
        if (warp < R) {
          const float4 v = *reinterpret_cast<const float4*>(&sm.ep[warp][col0]);
          float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
          if (rot_out == 128) {
            warp_fwht128_in_reg(v0, v1, v2, v3, lane);
            if (out_signs) {
              if ((out_sw >> (out_sh + 0)) & 1u) v0 = -v0;
              if ((out_sw >> (out_sh + 1)) & 1u) v1 = -v1;
              if ((out_sw >> (out_sh + 2)) & 1u) v2 = -v2;
              if ((out_sw >> (out_sh + 3)) & 1u) v3 = -v3;
            }
          }
          float* dst = seg_y + static_cast<int64_t>(warp) * seg_ldy + seg_col_off;
          if (add_to_y) {
            const float4 cur = *reinterpret_cast<const float4*>(dst);
            *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
          } else {
            *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
          }
        }
      }
      break;
    }
  }
#else
  (void)streams; (void)s_row; (void)out_signs; (void)unit; (void)rot_out;
  (void)x_i8; (void)x_scale; (void)x_sum; (void)R; (void)M; (void)K; (void)add_to_y; (void)segs;
  (void)gz; (void)split_ws; (void)split_cnt;
#endif
}

// 100%-cache-line-coalesced 3-stage cp.async.cg.16B (64x128) + ldmatrix.x4/.x2 Ampere Plain8 IMMA for SpecDecode R=8..32!
// 128B contiguous row loads (1 full 128B L2 line per 8 threads!), ONLY 1 __syncthreads() per K=128 (4x fewer barriers),
// 0 bank conflicts (k16 ^ (r & 7)), 3 CTAs/SM -> saturates ~100% of GDDR/HBM bandwidth on LM Head!
template <int NTILES>
__global__ void __launch_bounds__(128, 3) m5_fitq1_plain8_imma_r32_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, int ld_y, bool add_to_y, float* __restrict__ y_out,
    float* __restrict__ y2 = nullptr, int ld_y2 = 0, int split_m = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  constexpr int kMaxR = NTILES * 8;
  alignas(16) __shared__ uint8_t sm_a[3][64][128];   // 24 KB (3-stage 128B-coalesced cp.async.cg.16B)
  alignas(16) __shared__ int8_t sm_b[3][kMaxR][128]; // 6 KB (NTILES=2 -> 30KB -> 3 CTAs/SM) or 12 KB (NTILES=4 -> 2 CTAs/SM)

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int bm0 = static_cast<int>(blockIdx.x) * 64;
  const int row0 = bm0 + warp * 16;

  int32_t id[NTILES][4];
#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    id[nt][0] = 0; id[nt][1] = 0; id[nt][2] = 0; id[nt][3] = 0;
  }

  auto load_stage = [&](int st, int k_base) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int idx = p * 128 + tid;
      const int r = idx >> 3;
      const int k16 = idx & 7;
      const int k16_swz = k16 ^ (r & 7);
      const int k_off = k_base + (k16 << 4);
      const bool ok = (bm0 + r < M) && (k_off < K);
      const uint8_t* ap = ok ? (u8_w + static_cast<int64_t>(bm0 + r) * K + k_off) : u8_w;
      fitq1_cp_async_cg_16(&sm_a[st][r][k16_swz << 4], ap, ok ? 16 : 0);
    }
    constexpr int kBPasses = NTILES >> 1;
#pragma unroll
    for (int p = 0; p < kBPasses; ++p) {
      const int idx = p * 128 + tid;
      const int r = idx >> 3;
      const int k16 = idx & 7;
      const int k16_swz = k16 ^ (r & 7);
      const int k_off = k_base + (k16 << 4);
      const bool ok = (r < R) && (k_off < K);
      const int8_t* bp = ok ? (x_i8 + static_cast<int64_t>(r) * K + k_off) : x_i8;
      fitq1_cp_async_ca_16(&sm_b[st][r][k16_swz << 4], bp, ok ? 16 : 0);
    }
    vx::gpu::cp_async_commit();
  };

  const int a_ld_r = warp * 16 + (lane & 15);
  const int a_ld_k16 = lane >> 4;
  const int a_swz = a_ld_r & 7;
  const int b_ld_r = lane & 7;
  const int b_ld_k16 = (lane >> 3) & 1;

  load_stage(0, 0);
  if (128 < K) {
    load_stage(1, 128);
    vx::gpu::cp_async_wait<1>();
  } else {
    vx::gpu::cp_async_wait<0>();
  }
  __syncthreads();

  int st = 0;
  int st_load = 2;
#pragma unroll 1
  for (int k = 0; k < K; k += 128) {
    const bool has_next2 = (k + 256 < K);
    if (has_next2) load_stage(st_load, k + 256);

    if (row0 < M) {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int k16_off = ks * 2;
        uint32_t a0, a1, a2, a3;
        const int a_k16_swz = (k16_off + a_ld_k16) ^ a_swz;
        fitq1_ldmatrix_x4(a0, a1, a2, a3, &sm_a[st][a_ld_r][a_k16_swz << 4]);
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
          if (nt == 0 || nt * 8 < R) {
            const int r = nt * 8 + b_ld_r;
            const int k16_swz = (k16_off + b_ld_k16) ^ (r & 7);
            uint32_t b0, b1;
            fitq1_ldmatrix_x2(b0, b1, &sm_b[st][r][k16_swz << 4]);
            vx::gpu::mma_m16n8k32_s32_u8_s8(id[nt][0], id[nt][1], id[nt][2], id[nt][3],
                                            a0, a1, a2, a3, static_cast<int32_t>(b0), static_cast<int32_t>(b1));
          }
        }
      }
    }
    if (k + 128 < K) {
      if (has_next2) {
        vx::gpu::cp_async_wait<1>();
      } else {
        vx::gpu::cp_async_wait<0>();
      }
      __syncthreads();
    }
    st = (st == 2) ? 0 : (st + 1);
    st_load = (st_load == 2) ? 0 : (st_load + 1);
  }

  const int out_lo = row0 + g_id;
  const int out_hi = row0 + g_id + 8;
  const bool valid_lo = (out_lo < M);
  const bool valid_hi = (out_hi < M);
  if (!valid_lo && !valid_hi) return;
  const float sr_lo = valid_lo ? fitq1_f16(__ldg(s_row + out_lo)) : 0.0f;
  const float sr_hi = valid_hi ? fitq1_f16(__ldg(s_row + out_hi)) : 0.0f;
  const bool lo_y2 = (y2 && out_lo >= split_m);
  const bool hi_y2 = (y2 && out_hi >= split_m);
#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    if (nt > 0 && nt * 8 >= R) break;
    const int c0 = nt * 8 + 2 * t_id;
    const int c1 = c0 + 1;
    if (c0 < R) {
      const float xs = __ldg(x_scale + c0);
      const int64_t bias = 128LL * static_cast<int64_t>(__ldg(x_sum + c0));
      if (valid_lo) {
        const float v0 = static_cast<float>(static_cast<int64_t>(id[nt][0]) - bias) * xs * sr_lo;
        float* p0 = lo_y2 ? (y2 + static_cast<int64_t>(c0) * ld_y2 + (out_lo - split_m))
                          : (y_out + static_cast<int64_t>(c0) * ld_y + out_lo);
        *p0 = add_to_y ? (*p0 + v0) : v0;
      }
      if (valid_hi) {
        const float v2 = static_cast<float>(static_cast<int64_t>(id[nt][2]) - bias) * xs * sr_hi;
        float* p2 = hi_y2 ? (y2 + static_cast<int64_t>(c0) * ld_y2 + (out_hi - split_m))
                          : (y_out + static_cast<int64_t>(c0) * ld_y + out_hi);
        *p2 = add_to_y ? (*p2 + v2) : v2;
      }
    }
    if (c1 < R) {
      const float xs = __ldg(x_scale + c1);
      const int64_t bias = 128LL * static_cast<int64_t>(__ldg(x_sum + c1));
      if (valid_lo) {
        const float v1 = static_cast<float>(static_cast<int64_t>(id[nt][1]) - bias) * xs * sr_lo;
        float* p1 = lo_y2 ? (y2 + static_cast<int64_t>(c1) * ld_y2 + (out_lo - split_m))
                          : (y_out + static_cast<int64_t>(c1) * ld_y + out_lo);
        *p1 = add_to_y ? (*p1 + v1) : v1;
      }
      if (valid_hi) {
        const float v3 = static_cast<float>(static_cast<int64_t>(id[nt][3]) - bias) * xs * sr_hi;
        float* p3 = hi_y2 ? (y2 + static_cast<int64_t>(c1) * ld_y2 + (out_hi - split_m))
                          : (y_out + static_cast<int64_t>(c1) * ld_y + out_hi);
        *p3 = add_to_y ? (*p3 + v3) : v3;
      }
    }
  }
#else
  (void)u8_w; (void)s_row; (void)x_i8; (void)x_scale; (void)x_sum;
  (void)R; (void)M; (void)K; (void)ld_y; (void)add_to_y; (void)y_out;
  (void)y2; (void)ld_y2; (void)split_m;
#endif
}

__global__ void __launch_bounds__(256, 2) m5_fitq1_plain8_imma_cpasync_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, int ld_y, bool add_to_y, float* __restrict__ y_out,
    float* __restrict__ y2 = nullptr, int ld_y2 = 0, int split_m = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  union SmemUnion {
    struct {
      alignas(16) uint8_t a[2][128][64];  // 16 KB
      alignas(16) int8_t b[2][128][64];   // 16 KB (Total 32 KB -> 2 CTAs/SM sm_86, 3 sm_80!)
    } kloop;
    alignas(16) float ep[32][132];        // 16.5 KB coalesced float4 transpose epilogue (0 extra SMEM!)
  };
  __shared__ SmemUnion sm;
  __shared__ float sm_xs[128];
  __shared__ int64_t sm_bias[128];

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

  if (tid < 128) {
    if (bn0 + tid < R) {
      sm_xs[tid] = __ldg(x_scale + bn0 + tid);
      sm_bias[tid] = 128LL * static_cast<int64_t>(__ldg(x_sum + bn0 + tid));
    } else {
      sm_xs[tid] = 0.0f;
      sm_bias[tid] = 0LL;
    }
  }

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
      fitq1_cp_async_cg_16(&sm.kloop.a[st][r][k16_swz << 4], ap, av ? 16 : 0);
      fitq1_cp_async_cg_16(&sm.kloop.b[st][r][k16_swz << 4], bp, bv ? 16 : 0);
    }
    vx::gpu::cp_async_commit();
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
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();

    if (bn0 + wn * 32 < R) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int k16_off = ks * 2;
        uint32_t af[4][4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int r = a_ld_r + mi * 16;
          const int k16_swz = (k16_off + a_ld_k16) ^ ((r >> 1) & 3);
          fitq1_ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], &sm.kloop.a[st][r][k16_swz << 4]);
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          if (bn0 + wn * 32 + ni * 8 < R) {
            const int r = b_ld_r + ni * 8;
            const int k16_swz = (k16_off + b_ld_k16) ^ ((r >> 1) & 3);
            uint32_t b0, b1;
            fitq1_ldmatrix_x2(b0, b1, &sm.kloop.b[st][r][k16_swz << 4]);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
              vx::gpu::mma_m16n8k32_s32_u8_s8(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                              af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                              static_cast<int32_t>(b0), static_cast<int32_t>(b1));
            }
          }
        }
      }
    }
    __syncthreads();
    st ^= 1;
  }

  // Coalesced SMEM-transposed `float4` (`STG.128`) epilogue (eliminates 808 KB non-coalesced scatter on 202K vocab!):
  float sr_lo_reg[4], sr_hi_reg[4];
  const int mr_base = wm * 64 + g_id;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int out_lo = bm0 + mr_base + mi * 16;
    const int out_hi = out_lo + 8;
    sr_lo_reg[mi] = (out_lo < M) ? fitq1_f16(__ldg(s_row + out_lo)) : 0.0f;
    sr_hi_reg[mi] = (out_hi < M) ? fitq1_f16(__ldg(s_row + out_hi)) : 0.0f;
  }

  const bool fast_vec4 = (bm0 + 128 <= M) &&
                         ((reinterpret_cast<uintptr_t>(y_out) & 15u) == 0u) && ((ld_y & 3) == 0) &&
                         (y2 == nullptr || ((bm0 + 128 <= split_m) || (bm0 >= split_m && ((split_m & 3) == 0) &&
                          ((reinterpret_cast<uintptr_t>(y2) & 15u) == 0u) && ((ld_y2 & 3) == 0))));
  const int col4 = lane * 4;

#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int lt0 = wn * 32 + ni * 8 + 2 * t_id;
    const int lt1 = lt0 + 1;
    const float xs0 = sm_xs[lt0];
    const float xs1 = sm_xs[lt1];
    const int64_t bs0 = sm_bias[lt0];
    const int64_t bs1 = sm_bias[lt1];
    const int ep_r0 = wn * 8 + 2 * t_id;
    const int ep_r1 = ep_r0 + 1;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int cm_lo = mr_base + mi * 16;
      const int cm_hi = cm_lo + 8;
      sm.ep[ep_r0][cm_lo] = static_cast<float>(static_cast<int64_t>(acc[mi][ni][0]) - bs0) * xs0 * sr_lo_reg[mi];
      sm.ep[ep_r1][cm_lo] = static_cast<float>(static_cast<int64_t>(acc[mi][ni][1]) - bs1) * xs1 * sr_lo_reg[mi];
      sm.ep[ep_r0][cm_hi] = static_cast<float>(static_cast<int64_t>(acc[mi][ni][2]) - bs0) * xs0 * sr_hi_reg[mi];
      sm.ep[ep_r1][cm_hi] = static_cast<float>(static_cast<int64_t>(acc[mi][ni][3]) - bs1) * xs1 * sr_hi_reg[mi];
    }
    __syncthreads();

    for (int tok_i = warp; tok_i < 32; tok_i += 8) {
      const int wn_o = tok_i >> 3;
      const int off_o = tok_i & 7;
      const int r_tok = bn0 + wn_o * 32 + ni * 8 + off_o;
      if (r_tok < R) {
        const float4 v = *reinterpret_cast<const float4*>(&sm.ep[tok_i][col4]);
        if (fast_vec4) {
          const bool use_y2 = (y2 != nullptr && bm0 >= split_m);
          float* dst = use_y2 ? (y2 + static_cast<int64_t>(r_tok) * ld_y2 + (bm0 - split_m) + col4)
                              : (y_out + static_cast<int64_t>(r_tok) * ld_y + bm0 + col4);
          if (add_to_y) {
            const float4 cur = *reinterpret_cast<const float4*>(dst);
            *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v.x, cur.y + v.y, cur.z + v.z, cur.w + v.w);
          } else {
            *reinterpret_cast<float4*>(dst) = v;
          }
        } else {
          const float vals[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int g_row = bm0 + col4 + q;
            if (g_row < M) {
              const bool use_y2 = (y2 != nullptr && g_row >= split_m);
              float* dst = use_y2 ? (y2 + static_cast<int64_t>(r_tok) * ld_y2 + (g_row - split_m))
                                  : (y_out + static_cast<int64_t>(r_tok) * ld_y + g_row);
              *dst = add_to_y ? (*dst + vals[q]) : vals[q];
            }
          }
        }
      }
    }
    if (ni + 1 < 4) __syncthreads();
  }
#else
  (void)u8_w; (void)s_row; (void)x_i8; (void)x_scale; (void)x_sum;
  (void)R; (void)M; (void)K; (void)ld_y; (void)add_to_y; (void)y_out;
  (void)y2; (void)ld_y2; (void)split_m;
#endif
}

// Bit-exact FITQ 1.0 packed tile -> row-major uint8_t[M, K] unpacker (1 warp / 16x16 tile, 4 warps / CTA).
template <int CODE>
__global__ void __launch_bounds__(128) m5_fitq1_unpack_packed_to_u8_kernel(
    const uint32_t* __restrict__ streams, int M, int K, uint8_t* __restrict__ u8_out) {
  using T = CodeTraits<CODE>;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tc_n = K >> 4;
  const int tr_n = M >> 4;
  const int tile_idx = static_cast<int>(blockIdx.x) * 4 + warp;
  if (tile_idx >= tr_n * tc_n) return;
  const int tr = tile_idx / tc_n;
  const int tc = tile_idx - tr * tc_n;
  __shared__ uint32_t sm_tile[4][T::W];
  const uint32_t* tsrc = streams + static_cast<int64_t>(tile_idx) * T::W;
  for (int w = lane; w < T::W; w += 32) {
    sm_tile[warp][w] = __ldg(tsrc + w);
  }
  __syncwarp();
  Fitq1StepPlan<CODE> p0, p1;
  p0.init(lane * 2);
  p1.init(lane * 2 + 1);
  uint32_t q0, q1;
  decode_step_pair_smem<CODE>(sm_tile[warp], p0, p1, q0, q1);
  const int r = tr * 16 + (lane >> 1);
  const int c = tc * 16 + (lane & 1) * 8;
  *reinterpret_cast<uint2*>(u8_out + static_cast<int64_t>(r) * K + c) = make_uint2(q0, q1);
}

// High-bandwidth Ampere `M=1` Scaled Plain8 `dp4a_128` Kernel (128 rows/CTA, 8 warps, 4-row x_i8 register reuse,
// fused inv_rot128 + out_signs + Fitq1OutSeg4 + bit-exact int32 Grid-Z Split-K up to gz=8).
template <bool SPLIT_Z = false>
__global__ void __launch_bounds__(256, 4) m5_fitq1_plain8_dp4a_128_segs_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, float unit, int32_t c256, int rot_out,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int M, int K, bool add_to_y, Fitq1OutSeg4 segs,
    int gz = 1, int32_t* __restrict__ split_ws = nullptr, unsigned int* __restrict__ split_cnt = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  alignas(16) __shared__ float sm_ep[132];
  __shared__ int sm_is_last;

  const int bm0 = static_cast<int>(blockIdx.x) * 128;
  if (bm0 >= M) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k_vec = K >> 4;
  const int z = SPLIT_Z ? static_cast<int>(blockIdx.y) : 0;
  const int v_start = SPLIT_Z ? ((k_vec * z) / gz) : 0;
  const int v_end = SPLIT_Z ? ((k_vec * (z + 1)) / gz) : k_vec;

  const int row_base = bm0 + warp * 16;
  const float xs = SPLIT_Z ? 0.0f : __ldg(x_scale);
  const int32_t xa = SPLIT_Z ? 0 : __ldg(x_sum);

#pragma unroll
  for (int rb = 0; rb < 16; rb += 4) {
    const int r0 = row_base + rb;
    const uint8_t* w0 = u8_w + static_cast<int64_t>(r0 + 0) * K;
    const uint8_t* w1 = u8_w + static_cast<int64_t>(r0 + 1) * K;
    const uint8_t* w2 = u8_w + static_cast<int64_t>(r0 + 2) * K;
    const uint8_t* w3 = u8_w + static_cast<int64_t>(r0 + 3) * K;
    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int kv = v_start + lane; kv < v_end; kv += 32) {
      const int4 xv = __ldg(reinterpret_cast<const int4*>(x_i8) + kv);
      const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(w0) + kv);
      const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(w1) + kv);
      const uint4 v2 = __ldg(reinterpret_cast<const uint4*>(w2) + kv);
      const uint4 v3 = __ldg(reinterpret_cast<const uint4*>(w3) + kv);
      a0 = dp4a_u8s8(v0.x, xv.x, a0); a0 = dp4a_u8s8(v0.y, xv.y, a0);
      a0 = dp4a_u8s8(v0.z, xv.z, a0); a0 = dp4a_u8s8(v0.w, xv.w, a0);
      a1 = dp4a_u8s8(v1.x, xv.x, a1); a1 = dp4a_u8s8(v1.y, xv.y, a1);
      a1 = dp4a_u8s8(v1.z, xv.z, a1); a1 = dp4a_u8s8(v1.w, xv.w, a1);
      a2 = dp4a_u8s8(v2.x, xv.x, a2); a2 = dp4a_u8s8(v2.y, xv.y, a2);
      a2 = dp4a_u8s8(v2.z, xv.z, a2); a2 = dp4a_u8s8(v2.w, xv.w, a2);
      a3 = dp4a_u8s8(v3.x, xv.x, a3); a3 = dp4a_u8s8(v3.y, xv.y, a3);
      a3 = dp4a_u8s8(v3.z, xv.z, a3); a3 = dp4a_u8s8(v3.w, xv.w, a3);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, o);
      a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, o);
      a2 += __shfl_xor_sync(0xFFFFFFFFu, a2, o);
      a3 += __shfl_xor_sync(0xFFFFFFFFu, a3, o);
    }
    if (lane == 0) {
      if constexpr (!SPLIT_Z) {
        const float sr0 = fitq1_f16(__ldg(s_row + r0 + 0)) * unit;
        const float sr1 = fitq1_f16(__ldg(s_row + r0 + 1)) * unit;
        const float sr2 = fitq1_f16(__ldg(s_row + r0 + 2)) * unit;
        const float sr3 = fitq1_f16(__ldg(s_row + r0 + 3)) * unit;
        sm_ep[warp * 16 + rb + 0] = fitq1_epilogue_scale(a0, xa, c256, xs, sr0);
        sm_ep[warp * 16 + rb + 1] = fitq1_epilogue_scale(a1, xa, c256, xs, sr1);
        sm_ep[warp * 16 + rb + 2] = fitq1_epilogue_scale(a2, xa, c256, xs, sr2);
        sm_ep[warp * 16 + rb + 3] = fitq1_epilogue_scale(a3, xa, c256, xs, sr3);
      } else {
        int32_t* base = split_ws + static_cast<int64_t>(z) * M + r0;
        base[0] = a0;
        base[1] = a1;
        base[2] = a2;
        base[3] = a3;
      }
    }
  }

  const int col0 = lane * 4;
  uint32_t out_sw = 0u;
  if (rot_out == 128 && out_signs) out_sw = __ldg(out_signs + ((bm0 + col0) >> 5));
  const int out_sh = (bm0 + col0) & 31;
  float* seg_y = nullptr;
  int seg_base = 0, seg_ldy = 0;
  fitq1_resolve_seg(segs, bm0, seg_y, seg_base, seg_ldy);
  const int seg_col_off = (bm0 - seg_base) + col0;

  if constexpr (!SPLIT_Z) {
    __syncthreads();
    if (warp == 0) {
      const float4 v = *reinterpret_cast<const float4*>(&sm_ep[col0]);
      float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
      if (rot_out == 128) {
        warp_fwht128_in_reg(v0, v1, v2, v3, lane);
        if (out_signs) {
          if ((out_sw >> (out_sh + 0)) & 1u) v0 = -v0;
          if ((out_sw >> (out_sh + 1)) & 1u) v1 = -v1;
          if ((out_sw >> (out_sh + 2)) & 1u) v2 = -v2;
          if ((out_sw >> (out_sh + 3)) & 1u) v3 = -v3;
        }
      }
      float* dst = seg_y + seg_col_off;
      if (add_to_y) {
        const float4 cur = *reinterpret_cast<const float4*>(dst);
        *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
      } else {
        *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
      }
    }
  } else {
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      sm_is_last = (atomicInc(&split_cnt[blockIdx.x], static_cast<unsigned int>(gz - 1)) ==
                    static_cast<unsigned int>(gz - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (sm_is_last) {
      __threadfence();
      if (tid < 128) {
        const int gr = bm0 + tid;
        int32_t tot = 0;
        for (int zz = 0; zz < gz; ++zz) {
          const int32_t* p_ws = split_ws + static_cast<int64_t>(zz) * M + gr;
          int32_t v;
          asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p_ws));
          tot += v;
        }
        const float sr_g = fitq1_f16(__ldg(s_row + gr)) * unit;
        sm_ep[tid] = fitq1_epilogue_scale(tot, __ldg(x_sum), c256, __ldg(x_scale), sr_g);
      }
      __syncthreads();
      if (warp == 0) {
        const float4 v = *reinterpret_cast<const float4*>(&sm_ep[col0]);
        float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
        if (rot_out == 128) {
          warp_fwht128_in_reg(v0, v1, v2, v3, lane);
          if (out_signs) {
            if ((out_sw >> (out_sh + 0)) & 1u) v0 = -v0;
            if ((out_sw >> (out_sh + 1)) & 1u) v1 = -v1;
            if ((out_sw >> (out_sh + 2)) & 1u) v2 = -v2;
            if ((out_sw >> (out_sh + 3)) & 1u) v3 = -v3;
          }
        }
        float* dst = seg_y + seg_col_off;
        if (add_to_y) {
          const float4 cur = *reinterpret_cast<const float4*>(dst);
          *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
        } else {
          *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
        }
      }
    }
  }
#else
  (void)u8_w; (void)s_row; (void)out_signs; (void)unit; (void)c256; (void)rot_out;
  (void)x_i8; (void)x_scale; (void)x_sum; (void)M; (void)K; (void)add_to_y; (void)segs;
  (void)gz; (void)split_ws; (void)split_cnt;
#endif
}

// High-bandwidth Ampere `R=2..32` Scaled Plain8 3-Stage 128B-coalesced `cp.async.cg.16B` + `ldmatrix` IMMA
// (64 rows/CTA, 4 warps, 3-stage [3][64][128] = 24 KB + B-tile 6/12 KB, 1 __syncthreads()/K=128,
//  0 bank conflicts, 3 CTAs/SM for NT=2, full FITQ 1.0 (unit, c256) epilogue + Fitq1OutSeg4).
template <int NTILES>
__global__ void __launch_bounds__(128, (NTILES <= 2) ? 3 : 2) m5_fitq1_plain8_imma_r32_scaled_segs_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    float unit, int32_t c256,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, bool add_to_y, Fitq1OutSeg4 segs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  constexpr int kMaxR = NTILES * 8;
  alignas(16) __shared__ uint8_t sm_a[3][64][128];
  alignas(16) __shared__ int8_t sm_b[3][kMaxR][128];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int bm0 = static_cast<int>(blockIdx.x) * 64;
  const int row0 = bm0 + warp * 16;

  int32_t id[NTILES][4];
#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    id[nt][0] = 0; id[nt][1] = 0; id[nt][2] = 0; id[nt][3] = 0;
  }

  auto load_stage = [&](int st, int k_base) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int idx = p * 128 + tid;
      const int r = idx >> 3;
      const int k16 = idx & 7;
      const int k16_swz = k16 ^ (r & 7);
      const int k_off = k_base + (k16 << 4);
      const bool ok = (bm0 + r < M) && (k_off < K);
      const uint8_t* ap = ok ? (u8_w + static_cast<int64_t>(bm0 + r) * K + k_off) : u8_w;
      fitq1_cp_async_cg_16(&sm_a[st][r][k16_swz << 4], ap, ok ? 16 : 0);
    }
    constexpr int kBPasses = NTILES >> 1;
#pragma unroll
    for (int p = 0; p < kBPasses; ++p) {
      const int idx = p * 128 + tid;
      const int r = idx >> 3;
      const int k16 = idx & 7;
      const int k16_swz = k16 ^ (r & 7);
      const int k_off = k_base + (k16 << 4);
      const bool ok = (r < R) && (k_off < K);
      const int8_t* bp = ok ? (x_i8 + static_cast<int64_t>(r) * K + k_off) : x_i8;
      fitq1_cp_async_ca_16(&sm_b[st][r][k16_swz << 4], bp, ok ? 16 : 0);
    }
    vx::gpu::cp_async_commit();
  };

  const int a_ld_r = warp * 16 + (lane & 15);
  const int a_ld_k16 = lane >> 4;
  const int a_swz = a_ld_r & 7;
  const int b_ld_r = lane & 7;
  const int b_ld_k16 = (lane >> 3) & 1;

  load_stage(0, 0);
  if (128 < K) {
    load_stage(1, 128);
    vx::gpu::cp_async_wait<1>();
  } else {
    vx::gpu::cp_async_wait<0>();
  }
  __syncthreads();

  int st = 0;
  int st_load = 2;
#pragma unroll 1
  for (int k = 0; k < K; k += 128) {
    const bool has_next2 = (k + 256 < K);
    if (has_next2) load_stage(st_load, k + 256);

    if (row0 < M) {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int k16_off = ks * 2;
        uint32_t a0, a1, a2, a3;
        const int a_k16_swz = (k16_off + a_ld_k16) ^ a_swz;
        fitq1_ldmatrix_x4(a0, a1, a2, a3, &sm_a[st][a_ld_r][a_k16_swz << 4]);
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
          if (nt == 0 || nt * 8 < R) {
            const int r = nt * 8 + b_ld_r;
            const int k16_swz = (k16_off + b_ld_k16) ^ (r & 7);
            uint32_t b0, b1;
            fitq1_ldmatrix_x2(b0, b1, &sm_b[st][r][k16_swz << 4]);
            vx::gpu::mma_m16n8k32_s32_u8_s8(id[nt][0], id[nt][1], id[nt][2], id[nt][3],
                                            a0, a1, a2, a3, static_cast<int32_t>(b0), static_cast<int32_t>(b1));
          }
        }
      }
    }
    if (k + 128 < K) {
      if (has_next2) {
        vx::gpu::cp_async_wait<1>();
      } else {
        vx::gpu::cp_async_wait<0>();
      }
      __syncthreads();
    }
    st = (st == 2) ? 0 : (st + 1);
    st_load = (st_load == 2) ? 0 : (st_load + 1);
  }

  const int out_lo = row0 + g_id;
  const int out_hi = row0 + g_id + 8;
  float* seg_y = nullptr;
  int seg_base = 0, seg_ldy = 0;
  fitq1_resolve_seg(segs, bm0, seg_y, seg_base, seg_ldy);

  const float sr_lo = fitq1_f16(__ldg(s_row + out_lo)) * unit;
  const float sr_hi = fitq1_f16(__ldg(s_row + out_hi)) * unit;
#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    if (nt > 0 && nt * 8 >= R) break;
    const int c0 = nt * 8 + 2 * t_id;
    const int c1 = c0 + 1;
    if (c0 < R) {
      const float xs = __ldg(x_scale + c0);
      const int32_t xa = __ldg(x_sum + c0);
      float* p0 = seg_y + static_cast<int64_t>(c0) * seg_ldy + (out_lo - seg_base);
      float* p2 = seg_y + static_cast<int64_t>(c0) * seg_ldy + (out_hi - seg_base);
      const float v0 = fitq1_epilogue_scale(id[nt][0], xa, c256, xs, sr_lo);
      const float v2 = fitq1_epilogue_scale(id[nt][2], xa, c256, xs, sr_hi);
      *p0 = add_to_y ? (*p0 + v0) : v0;
      *p2 = add_to_y ? (*p2 + v2) : v2;
    }
    if (c1 < R) {
      const float xs = __ldg(x_scale + c1);
      const int32_t xa = __ldg(x_sum + c1);
      float* p1 = seg_y + static_cast<int64_t>(c1) * seg_ldy + (out_lo - seg_base);
      float* p3 = seg_y + static_cast<int64_t>(c1) * seg_ldy + (out_hi - seg_base);
      const float v1 = fitq1_epilogue_scale(id[nt][1], xa, c256, xs, sr_lo);
      const float v3 = fitq1_epilogue_scale(id[nt][3], xa, c256, xs, sr_hi);
      *p1 = add_to_y ? (*p1 + v1) : v1;
      *p3 = add_to_y ? (*p3 + v3) : v3;
    }
  }
#else
  (void)u8_w; (void)s_row; (void)unit; (void)c256; (void)x_i8; (void)x_scale; (void)x_sum;
  (void)R; (void)M; (void)K; (void)add_to_y; (void)segs;
#endif
}

// High-throughput `R >= 33` Prefill Scaled Plain8 `cp.async` 128x128x64 IMMA Kernel with Fitq1OutSeg4 + (unit, c256).
__global__ void __launch_bounds__(256, 2) m5_fitq1_plain8_imma_cpasync_segs_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    float unit, int32_t c256,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, bool add_to_y, Fitq1OutSeg4 segs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  union SmemUnion {
    struct {
      alignas(16) uint8_t a[2][128][64];
      alignas(16) int8_t b[2][128][64];
    } kloop;
    alignas(16) float ep[32][132];
  };
  __shared__ SmemUnion sm;
  __shared__ float sm_xs[128];
  __shared__ int32_t sm_sum[128];

  const int grid_m = (M + 127) >> 7;
  const int grid_n = (R + 127) >> 7;
  const int bid = static_cast<int>(blockIdx.x);
  if (bid >= grid_m * grid_n) return;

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
  const int wm = warp >> 2;
  const int wn = warp & 3;

  if (tid < 128) {
    if (bn0 + tid < R) {
      sm_xs[tid] = __ldg(x_scale + bn0 + tid);
      sm_sum[tid] = __ldg(x_sum + bn0 + tid);
    } else {
      sm_xs[tid] = 0.0f;
      sm_sum[tid] = 0;
    }
  }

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
      fitq1_cp_async_cg_16(&sm.kloop.a[st][r][k16_swz << 4], ap, av ? 16 : 0);
      fitq1_cp_async_cg_16(&sm.kloop.b[st][r][k16_swz << 4], bp, bv ? 16 : 0);
    }
    vx::gpu::cp_async_commit();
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
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();
    if (bn0 + wn * 32 < R) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int k16_off = ks * 2;
        uint32_t af[4][4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int r = a_ld_r + mi * 16;
          const int k16_swz = (k16_off + a_ld_k16) ^ ((r >> 1) & 3);
          fitq1_ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], &sm.kloop.a[st][r][k16_swz << 4]);
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          if (bn0 + wn * 32 + ni * 8 < R) {
            const int r = b_ld_r + ni * 8;
            const int k16_swz = (k16_off + b_ld_k16) ^ ((r >> 1) & 3);
            uint32_t b0, b1;
            fitq1_ldmatrix_x2(b0, b1, &sm.kloop.b[st][r][k16_swz << 4]);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
              vx::gpu::mma_m16n8k32_s32_u8_s8(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                              af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                              static_cast<int32_t>(b0), static_cast<int32_t>(b1));
            }
          }
        }
      }
    }
    __syncthreads();
    st ^= 1;
  }

  float sr_lo_reg[4], sr_hi_reg[4];
  const int mr_base = wm * 64 + g_id;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int out_lo = bm0 + mr_base + mi * 16;
    const int out_hi = out_lo + 8;
    sr_lo_reg[mi] = fitq1_f16(__ldg(s_row + out_lo)) * unit;
    sr_hi_reg[mi] = fitq1_f16(__ldg(s_row + out_hi)) * unit;
  }

  float* seg_y = nullptr;
  int seg_base = 0, seg_ldy = 0;
  fitq1_resolve_seg(segs, bm0, seg_y, seg_base, seg_ldy);
  const int col4 = lane * 4;
  const int seg_col_off = (bm0 - seg_base) + col4;

#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int lt0 = wn * 32 + ni * 8 + 2 * t_id;
    const int lt1 = lt0 + 1;
    const float xs0 = sm_xs[lt0];
    const float xs1 = sm_xs[lt1];
    const int32_t su0 = sm_sum[lt0];
    const int32_t su1 = sm_sum[lt1];
    const int ep_r0 = wn * 8 + 2 * t_id;
    const int ep_r1 = ep_r0 + 1;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int cm_lo = mr_base + mi * 16;
      const int cm_hi = cm_lo + 8;
      sm.ep[ep_r0][cm_lo] = fitq1_epilogue_scale(acc[mi][ni][0], su0, c256, xs0, sr_lo_reg[mi]);
      sm.ep[ep_r1][cm_lo] = fitq1_epilogue_scale(acc[mi][ni][1], su1, c256, xs1, sr_lo_reg[mi]);
      sm.ep[ep_r0][cm_hi] = fitq1_epilogue_scale(acc[mi][ni][2], su0, c256, xs0, sr_hi_reg[mi]);
      sm.ep[ep_r1][cm_hi] = fitq1_epilogue_scale(acc[mi][ni][3], su1, c256, xs1, sr_hi_reg[mi]);
    }
    __syncthreads();
    for (int tok_i = warp; tok_i < 32; tok_i += 8) {
      const int wn_o = tok_i >> 3;
      const int off_o = tok_i & 7;
      const int r_tok = bn0 + wn_o * 32 + ni * 8 + off_o;
      if (r_tok < R) {
        const float4 v = *reinterpret_cast<const float4*>(&sm.ep[tok_i][col4]);
        float* dst = seg_y + static_cast<int64_t>(r_tok) * seg_ldy + seg_col_off;
        if (add_to_y) {
          const float4 cur = *reinterpret_cast<const float4*>(dst);
          *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v.x, cur.y + v.y, cur.z + v.z, cur.w + v.w);
        } else {
          *reinterpret_cast<float4*>(dst) = v;
        }
      }
    }
    if (ni + 1 < 4) __syncthreads();
  }
#else
  (void)u8_w; (void)s_row; (void)unit; (void)c256; (void)x_i8; (void)x_scale; (void)x_sum;
  (void)R; (void)M; (void)K; (void)add_to_y; (void)segs;
#endif
}

// Fused Ampere 128x128 `cp.async` IMMA Plain8 LM Head + In-CTA Block Argmax (Stage 1, ZERO global d_logits!):
// Eliminates 100% of `R * V_local * 4 B` (`207 MB` at R=256) logit write/read traffic for greedy batched decoding!
__global__ void __launch_bounds__(256, 2) m5_fitq1_plain8_imma_lm_argmax_stage1_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int V_local, int v0, int K,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  union SmemUnion {
    struct {
      alignas(16) uint8_t a[2][128][64];
      alignas(16) int8_t b[2][128][64];
    } kloop;
    struct {
      float val[2][128];
      int32_t idx[2][128];
    } red;
  };
  __shared__ SmemUnion sm;
  __shared__ float sm_xs[128];
  __shared__ int64_t sm_bias[128];

  const int grid_m = (V_local + 127) >> 7;
  const int grid_n = (R + 127) >> 7;
  const int bid = static_cast<int>(blockIdx.x);
  if (bid >= grid_m * grid_n) return;

  constexpr int kGrpN = 4;
  const int blk_per_grp = grid_m * kGrpN;
  const int grp_id = bid / blk_per_grp;
  const int first_n = grp_id * kGrpN;
  const int grp_n = min(kGrpN, grid_n - first_n);
  const int in_grp = bid - grp_id * blk_per_grp;
  const int bm_blk = in_grp / grp_n;
  const int bm0 = bm_blk * 128;
  const int bn0 = (first_n + (in_grp % grp_n)) * 128;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int wm = warp >> 2;  // 0..1
  const int wn = warp & 3;   // 0..3

  if (tid < 128) {
    if (bn0 + tid < R) {
      sm_xs[tid] = __ldg(x_scale + bn0 + tid);
      sm_bias[tid] = 128LL * static_cast<int64_t>(__ldg(x_sum + bn0 + tid));
    } else {
      sm_xs[tid] = 0.0f;
      sm_bias[tid] = 0LL;
    }
  }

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
      const bool av = (bm0 + r < V_local);
      const bool bv = (bn0 + r < R);
      const uint8_t* ap = av ? (u8_w + static_cast<int64_t>(bm0 + r) * K + k_base + (k16 << 4)) : u8_w;
      const int8_t* bp = bv ? (x_i8 + static_cast<int64_t>(bn0 + r) * K + k_base + (k16 << 4)) : x_i8;
      fitq1_cp_async_cg_16(&sm.kloop.a[st][r][k16_swz << 4], ap, av ? 16 : 0);
      fitq1_cp_async_cg_16(&sm.kloop.b[st][r][k16_swz << 4], bp, bv ? 16 : 0);
    }
    vx::gpu::cp_async_commit();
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
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();

    if (bn0 + wn * 32 < R) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int k16_off = ks * 2;
        uint32_t af[4][4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int r = a_ld_r + mi * 16;
          const int k16_swz = (k16_off + a_ld_k16) ^ ((r >> 1) & 3);
          fitq1_ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], &sm.kloop.a[st][r][k16_swz << 4]);
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          if (bn0 + wn * 32 + ni * 8 < R) {
            const int r = b_ld_r + ni * 8;
            const int k16_swz = (k16_off + b_ld_k16) ^ ((r >> 1) & 3);
            uint32_t b0, b1;
            fitq1_ldmatrix_x2(b0, b1, &sm.kloop.b[st][r][k16_swz << 4]);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
              vx::gpu::mma_m16n8k32_s32_u8_s8(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                              af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                              static_cast<int32_t>(b0), static_cast<int32_t>(b1));
            }
          }
        }
      }
    }
    __syncthreads();
    st ^= 1;
  }

  float sr_lo_reg[4], sr_hi_reg[4];
  const int mr_base = wm * 64 + g_id;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int out_lo = bm0 + mr_base + mi * 16;
    const int out_hi = out_lo + 8;
    sr_lo_reg[mi] = (out_lo < V_local) ? fitq1_f16(__ldg(s_row + out_lo)) : 0.0f;
    sr_hi_reg[mi] = (out_hi < V_local) ? fitq1_f16(__ldg(s_row + out_hi)) : 0.0f;
  }

  auto upd_best = [](float& bv, int32_t& bi, float v, int32_t id) {
    if (isfinite(v) && (bi < 0 || v > bv || (v == bv && id < bi))) {
      bv = v;
      bi = id;
    }
  };

#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int lt0 = wn * 32 + ni * 8 + 2 * t_id;
    const int lt1 = lt0 + 1;
    const float xs0 = sm_xs[lt0];
    const float xs1 = sm_xs[lt1];
    const int64_t bs0 = sm_bias[lt0];
    const int64_t bs1 = sm_bias[lt1];

    float bv0 = -3.402823466e+38f, bv1 = -3.402823466e+38f;
    int32_t bi0 = -1, bi1 = -1;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int r_lo = bm0 + mr_base + mi * 16;
      const int r_hi = r_lo + 8;
      if (r_lo < V_local) {
        upd_best(bv0, bi0, static_cast<float>(static_cast<int64_t>(acc[mi][ni][0]) - bs0) * xs0 * sr_lo_reg[mi], v0 + r_lo);
        upd_best(bv1, bi1, static_cast<float>(static_cast<int64_t>(acc[mi][ni][1]) - bs1) * xs1 * sr_lo_reg[mi], v0 + r_lo);
      }
      if (r_hi < V_local) {
        upd_best(bv0, bi0, static_cast<float>(static_cast<int64_t>(acc[mi][ni][2]) - bs0) * xs0 * sr_hi_reg[mi], v0 + r_hi);
        upd_best(bv1, bi1, static_cast<float>(static_cast<int64_t>(acc[mi][ni][3]) - bs1) * xs1 * sr_hi_reg[mi], v0 + r_hi);
      }
    }
    // Warp-reduce across g_id = 0..7 keeping t_id fixed (masks 4, 8, 16!)
#pragma unroll
    for (int o = 4; o <= 16; o <<= 1) {
      const float ov0 = __shfl_xor_sync(0xFFFFFFFFu, bv0, o);
      const int32_t oi0 = __shfl_xor_sync(0xFFFFFFFFu, bi0, o);
      if (oi0 >= 0 && (bi0 < 0 || ov0 > bv0 || (ov0 == bv0 && oi0 < bi0))) { bv0 = ov0; bi0 = oi0; }
      const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, bv1, o);
      const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, bi1, o);
      if (oi1 >= 0 && (bi1 < 0 || ov1 > bv1 || (ov1 == bv1 && oi1 < bi1))) { bv1 = ov1; bi1 = oi1; }
    }
    if (g_id == 0) {
      sm.red.val[wm][lt0] = bv0;
      sm.red.idx[wm][lt0] = bi0;
      sm.red.val[wm][lt1] = bv1;
      sm.red.idx[wm][lt1] = bi1;
    }
  }
  __syncthreads();

  if (tid < 128 && bn0 + tid < R) {
    float bv = sm.red.val[0][tid];
    int32_t bi = sm.red.idx[0][tid];
    const float v1 = sm.red.val[1][tid];
    const int32_t i1 = sm.red.idx[1][tid];
    if (i1 >= 0 && (bi < 0 || v1 > bv || (v1 == bv && i1 < bi))) {
      bv = v1;
      bi = i1;
    }
    const int64_t out_pos = static_cast<int64_t>(bn0 + tid) * grid_m + bm_blk;
    blk_val[out_pos] = bv;
    blk_idx[out_pos] = bi;
  }
#else
  (void)u8_w; (void)s_row; (void)x_i8; (void)x_scale; (void)x_sum;
  (void)R; (void)V_local; (void)v0; (void)K; (void)blk_val; (void)blk_idx;
#endif
}

// Persistent 3-stage `cp.async.cg.16B` Ampere IMMA Plain8 LM Head + In-CTA Argmax for `R = 2..32`!
// Eliminates 100% of global `d_logits` write/read (`33.5 MB` at R=32 on Gemma 4 262K vocab!) for
// SpecDecode (`M=2..16`) and Continuous Batching (`C=2..32`) while saturating 100% of GDDR/HBM bandwidth!
template <int NTILES>
__global__ void __launch_bounds__(128, (NTILES <= 2) ? 3 : 2) m5_fitq1_plain8_imma_r32_lm_argmax_stage1_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int V_local, int v0, int K,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  constexpr int kMaxR = NTILES * 8;
  union SmemUnion {
    struct {
      alignas(16) uint8_t a[3][64][128];     // 24 KB
      alignas(16) int8_t b[3][kMaxR][128];   // 6 KB (NTILES=2) or 12 KB (NTILES=4)
    } kloop;
    struct {
      float val[4][kMaxR];
      int32_t idx[4][kMaxR];
    } red;
  };
  __shared__ SmemUnion sm;
  __shared__ float sm_xs[kMaxR];
  __shared__ int64_t sm_bias[kMaxR];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int bid = static_cast<int>(blockIdx.x);
  const int n_blks = static_cast<int>(gridDim.x);

  if (tid < kMaxR) {
    if (tid < R) {
      sm_xs[tid] = __ldg(x_scale + tid);
      sm_bias[tid] = 128LL * static_cast<int64_t>(__ldg(x_sum + tid));
    } else {
      sm_xs[tid] = 0.0f;
      sm_bias[tid] = 0LL;
    }
  }
  __syncthreads();

  float bv0[NTILES], bv1[NTILES];
  int32_t bi0[NTILES], bi1[NTILES];
#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    bv0[nt] = -3.402823466e+38f;
    bv1[nt] = -3.402823466e+38f;
    bi0[nt] = -1;
    bi1[nt] = -1;
  }

  const int a_ld_r = warp * 16 + (lane & 15);
  const int a_ld_k16 = lane >> 4;
  const int a_swz = a_ld_r & 7;
  const int b_ld_r = lane & 7;
  const int b_ld_k16 = (lane >> 3) & 1;

  auto upd_best = [](float& bv, int32_t& bi, float v, int32_t id) {
    if (isfinite(v) && (bi < 0 || v > bv || (v == bv && id < bi))) {
      bv = v;
      bi = id;
    }
  };

  for (int bm0 = bid * 64; bm0 < V_local; bm0 += n_blks * 64) {
    const int row0 = bm0 + warp * 16;
    int32_t id[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      id[nt][0] = 0; id[nt][1] = 0; id[nt][2] = 0; id[nt][3] = 0;
    }

    auto load_stage = [&](int st, int k_base) {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int idx = p * 128 + tid;
        const int r = idx >> 3;
        const int k16 = idx & 7;
        const int k16_swz = k16 ^ (r & 7);
        const int k_off = k_base + (k16 << 4);
        const bool ok = (bm0 + r < V_local) && (k_off < K);
        const uint8_t* ap = ok ? (u8_w + static_cast<int64_t>(bm0 + r) * K + k_off) : u8_w;
        fitq1_cp_async_cg_16(&sm.kloop.a[st][r][k16_swz << 4], ap, ok ? 16 : 0);
      }
      constexpr int kBPasses = NTILES >> 1;
#pragma unroll
      for (int p = 0; p < kBPasses; ++p) {
        const int idx = p * 128 + tid;
        const int r = idx >> 3;
        const int k16 = idx & 7;
        const int k16_swz = k16 ^ (r & 7);
        const int k_off = k_base + (k16 << 4);
        const bool ok = (r < R) && (k_off < K);
        const int8_t* bp = ok ? (x_i8 + static_cast<int64_t>(r) * K + k_off) : x_i8;
        fitq1_cp_async_ca_16(&sm.kloop.b[st][r][k16_swz << 4], bp, ok ? 16 : 0);
      }
      vx::gpu::cp_async_commit();
    };

    load_stage(0, 0);
    if (128 < K) {
      load_stage(1, 128);
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();

    int st = 0;
    int st_load = 2;
#pragma unroll 1
    for (int k = 0; k < K; k += 128) {
      const bool has_next2 = (k + 256 < K);
      if (has_next2) load_stage(st_load, k + 256);

      if (row0 < V_local) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const int k16_off = ks * 2;
          uint32_t a0, a1, a2, a3;
          const int a_k16_swz = (k16_off + a_ld_k16) ^ a_swz;
          fitq1_ldmatrix_x4(a0, a1, a2, a3, &sm.kloop.a[st][a_ld_r][a_k16_swz << 4]);
#pragma unroll
          for (int nt = 0; nt < NTILES; ++nt) {
            if (nt == 0 || nt * 8 < R) {
              const int r = nt * 8 + b_ld_r;
              const int k16_swz = (k16_off + b_ld_k16) ^ (r & 7);
              uint32_t b0, b1;
              fitq1_ldmatrix_x2(b0, b1, &sm.kloop.b[st][r][k16_swz << 4]);
              vx::gpu::mma_m16n8k32_s32_u8_s8(id[nt][0], id[nt][1], id[nt][2], id[nt][3],
                                              a0, a1, a2, a3, static_cast<int32_t>(b0), static_cast<int32_t>(b1));
            }
          }
        }
      }
      if (k + 128 < K) {
        if (has_next2) {
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncthreads();
      }
      st = (st == 2) ? 0 : (st + 1);
      st_load = (st_load == 2) ? 0 : (st_load + 1);
    }

    const int out_lo = row0 + g_id;
    const int out_hi = row0 + g_id + 8;
    const bool valid_lo = (out_lo < V_local);
    const bool valid_hi = (out_hi < V_local);
    if (valid_lo || valid_hi) {
      const float sr_lo = valid_lo ? fitq1_f16(__ldg(s_row + out_lo)) : 0.0f;
      const float sr_hi = valid_hi ? fitq1_f16(__ldg(s_row + out_hi)) : 0.0f;
#pragma unroll
      for (int nt = 0; nt < NTILES; ++nt) {
        if (nt > 0 && nt * 8 >= R) break;
        const int c0 = nt * 8 + 2 * t_id;
        const int c1 = c0 + 1;
        if (c0 < R) {
          const float xs0 = sm_xs[c0];
          const int64_t bs0 = sm_bias[c0];
          if (valid_lo) upd_best(bv0[nt], bi0[nt], static_cast<float>(static_cast<int64_t>(id[nt][0]) - bs0) * xs0 * sr_lo, v0 + out_lo);
          if (valid_hi) upd_best(bv0[nt], bi0[nt], static_cast<float>(static_cast<int64_t>(id[nt][2]) - bs0) * xs0 * sr_hi, v0 + out_hi);
        }
        if (c1 < R) {
          const float xs1 = sm_xs[c1];
          const int64_t bs1 = sm_bias[c1];
          if (valid_lo) upd_best(bv1[nt], bi1[nt], static_cast<float>(static_cast<int64_t>(id[nt][1]) - bs1) * xs1 * sr_lo, v0 + out_lo);
          if (valid_hi) upd_best(bv1[nt], bi1[nt], static_cast<float>(static_cast<int64_t>(id[nt][3]) - bs1) * xs1 * sr_hi, v0 + out_hi);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    if (nt > 0 && nt * 8 >= R) break;
    float v0_cur = bv0[nt], v1_cur = bv1[nt];
    int32_t i0_cur = bi0[nt], i1_cur = bi1[nt];
#pragma unroll
    for (int o = 4; o <= 16; o <<= 1) {
      const float ov0 = __shfl_xor_sync(0xFFFFFFFFu, v0_cur, o);
      const int32_t oi0 = __shfl_xor_sync(0xFFFFFFFFu, i0_cur, o);
      if (oi0 >= 0 && (i0_cur < 0 || ov0 > v0_cur || (ov0 == v0_cur && oi0 < i0_cur))) { v0_cur = ov0; i0_cur = oi0; }
      const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1_cur, o);
      const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1_cur, o);
      if (oi1 >= 0 && (i1_cur < 0 || ov1 > v1_cur || (ov1 == v1_cur && oi1 < i1_cur))) { v1_cur = ov1; i1_cur = oi1; }
    }
    if (g_id == 0) {
      const int c0 = nt * 8 + 2 * t_id;
      sm.red.val[warp][c0] = v0_cur;
      sm.red.idx[warp][c0] = i0_cur;
      sm.red.val[warp][c0 + 1] = v1_cur;
      sm.red.idx[warp][c0 + 1] = i1_cur;
    }
  }
  __syncthreads();

  if (tid < R) {
    float bv = -3.402823466e+38f;
    int32_t bi = -1;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float v = sm.red.val[w][tid];
      const int32_t id = sm.red.idx[w][tid];
      if (id >= 0 && (bi < 0 || v > bv || (v == bv && id < bi))) {
        bv = v;
        bi = id;
      }
    }
    blk_val[static_cast<int64_t>(tid) * n_blks + bid] = bv;
    blk_idx[static_cast<int64_t>(tid) * n_blks + bid] = bi;
  }
#else
  (void)u8_w; (void)s_row; (void)x_i8; (void)x_scale; (void)x_sum;
  (void)R; (void)V_local; (void)v0; (void)K; (void)blk_val; (void)blk_idx;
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

// ---- 5. Grouped MoE FITQ 1.0 Kernels (Mixed-Code T2..T6 Support + CUDA-Graph Safe) ----

template <int CODE, bool IsDown>
__device__ __forceinline__ void moe_tile_dp4a_ks4_code(
    const Fitq1ExpertDesc& desc, const int32_t* cell_row,
    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
    int tr, bool active_tr, int sub_tr, int ks_id, int K, int M, int c0, int c1, int lane,
    uint32_t* sm_tile_w, int32_t (&sm_red)[2][4][4][16], float* y_tilde_out) {
  using T = CodeTraits<CODE>;
  const int lr = lane >> 1;
  const int half = lane & 1;
  const int row = tr * 16 + lr;
  const int tc_n = K >> 4;
  const float sr_u = active_tr ? (fitq1_f16(__ldg(desc.s_row + row)) * desc.unit) : 0.0f;
  const uint32_t* row_tiles = active_tr ? (desc.streams + static_cast<int64_t>(tr) * tc_n * T::W) : nullptr;

  if (c1 - c0 == 1) {
    // Fast single-cell path (>99% of active experts on R=1 decode): zero inner cell loop!
    int32_t acc = 0;
    const int ar = IsDown ? c0 : cell_row[c0];
    if (active_tr) {
      const int8_t* xrow = x_i8 + static_cast<int64_t>(ar) * K;
      for (int tc = ks_id; tc < tc_n; tc += 4) {
        load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_tile_w, lane);
        __syncwarp();
        const uint32_t q0 = decode_tile_step_smem<CODE>(sm_tile_w, lr * 4 + half * 2 + 0);
        const uint32_t q1 = decode_tile_step_smem<CODE>(sm_tile_w, lr * 4 + half * 2 + 1);
        const int2 xv = *reinterpret_cast<const int2*>(xrow + tc * 16 + half * 8);
        acc = dp4a_u8s8(q0, xv.x, acc);
        acc = dp4a_u8s8(q1, xv.y, acc);
        __syncwarp();
      }
      const int32_t sum = acc + __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
      if (half == 0) sm_red[sub_tr][ks_id][0][lr] = sum;
    }
    __syncthreads();
    if (active_tr && ks_id == 0 && half == 0) {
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
      for (int tc = ks_id; tc < tc_n; tc += 4) {
        load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_tile_w, lane);
        __syncwarp();
        const uint32_t q0 = decode_tile_step_smem<CODE>(sm_tile_w, lr * 4 + half * 2 + 0);
        const uint32_t q1 = decode_tile_step_smem<CODE>(sm_tile_w, lr * 4 + half * 2 + 1);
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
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
  __shared__ uint32_t sm_tile[8][49];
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

  const Fitq1ExpertDesc desc = descs[g];
  switch (desc.code) {
    case kCodeT2:   moe_tile_dp4a_ks4_code<kCodeT2, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, active_tr, sub_tr, ks_id, K, M, c0, c1, lane, sm_tile[warp], sm_red, y_tilde_out); break;
    case kCodeT2P5: moe_tile_dp4a_ks4_code<kCodeT2P5, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, active_tr, sub_tr, ks_id, K, M, c0, c1, lane, sm_tile[warp], sm_red, y_tilde_out); break;
    case kCodeT3:   moe_tile_dp4a_ks4_code<kCodeT3, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, active_tr, sub_tr, ks_id, K, M, c0, c1, lane, sm_tile[warp], sm_red, y_tilde_out); break;
    case kCodeT3P5: moe_tile_dp4a_ks4_code<kCodeT3P5, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, active_tr, sub_tr, ks_id, K, M, c0, c1, lane, sm_tile[warp], sm_red, y_tilde_out); break;
    case kCodeT4:   moe_tile_dp4a_ks4_code<kCodeT4, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, active_tr, sub_tr, ks_id, K, M, c0, c1, lane, sm_tile[warp], sm_red, y_tilde_out); break;
    case kCodeT5:   moe_tile_dp4a_ks4_code<kCodeT5, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, active_tr, sub_tr, ks_id, K, M, c0, c1, lane, sm_tile[warp], sm_red, y_tilde_out); break;
    case kCodeT6:   moe_tile_dp4a_ks4_code<kCodeT6, IsDown>(desc, cell_row, x_i8, x_scale, x_sum, tr, active_tr, sub_tr, ks_id, K, M, c0, c1, lane, sm_tile[warp], sm_red, y_tilde_out); break;
    default: break;
  }
}

template <int CODE, bool IsDown>
__device__ __forceinline__ void moe_128x64_kloop_code(
    const Fitq1ExpertDesc& desc, const int32_t* sm_ar,
    const int8_t* x_i8, int tr, int K, int ec, int nc, int tid, int warp, int lane,
    uint32_t (&sm_tile)[8][2][49], int8_t (&sm_b)[3][64][32], int32_t (&id)[8][4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  using T = CodeTraits<CODE>;
  const int tc_n = K >> 4;
  const uint32_t* row_tiles = desc.streams + static_cast<int64_t>(tr) * tc_n * T::W;
  const int b_ld_r_off = lane & 7;
  const int b_ld_k16 = (lane >> 3) & 1;

  auto load_b = [&](int st, int k_base) {
    if (tid < 128) {
      const int r = tid >> 1;
      const int k16 = tid & 1;
      const int k16_swz = k16 ^ ((r >> 2) & 1);
      const bool valid = (r < nc);
      const int arow = IsDown ? (ec + r) : sm_ar[r];
      const int8_t* src = valid ? (x_i8 + static_cast<int64_t>(arow) * K + k_base + (k16 << 4)) : x_i8;
      fitq1_cp_async_cg_16(&sm_b[st][r][k16_swz << 4], src, valid ? 16 : 0);
    }
    vx::gpu::cp_async_commit();
  };

  load_b(0, 0);
  int st = 0;
  int next_st = 1;
#pragma unroll 1
  for (int tc = 0; tc < tc_n; tc += 2) {
    const bool has_next = (tc + 2 < tc_n);
    if (has_next) {
      load_b(next_st, (tc + 2) * 16);
    }
    // Single coalesced 128-bit warp load for BOTH adjacent FITQ tiles while cp.async fetches sm_b!
    uint32_t* sm_t0 = sm_tile[warp][0];
    uint32_t* sm_t1 = sm_tile[warp][1];
    load_tile_pair_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_t0, sm_t1, lane);
    __syncwarp();
    const uint32_t a0 = decode_tile_step_smem<CODE>(sm_t0, lane);
    const uint32_t a1 = decode_tile_step_smem<CODE>(sm_t0, lane + 32);
    const uint32_t a2 = decode_tile_step_smem<CODE>(sm_t1, lane);
    const uint32_t a3 = decode_tile_step_smem<CODE>(sm_t1, lane + 32);

    if (has_next) {
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();  // 3-stage sm_b[3]: ONLY 1 barrier per K=32 (no race with tc+2 writing next_st)!

#pragma unroll
    for (int t = 0; t < 8; ++t) {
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
  __syncthreads();  // Ensure all warps finish reading sm_b before epilogue aliases sm.ep!
#else
  (void)desc; (void)sm_ar; (void)x_i8; (void)tr; (void)K; (void)ec; (void)nc;
  (void)tid; (void)warp; (void)lane; (void)sm_tile; (void)sm_b; (void)id;
#endif
}

// High-throughput Ampere 128x64x32 Grouped MoE IMMA Kernel with:
// - 8-warp 3-stage cp.async.cg.16B sm_b[3] (1 __syncthreads() per K=32, 2 CTAs/SM, STACK:0!)
// - Single-pass coalesced 128-bit load_tile_pair_warp + 32/32 bank-conflict-free ldmatrix.m8n8.x2
// - Coalesced float4 SMEM epilogue with FUSED inv_rot_out (FWHT-128 + out_signs) + Down cell_w/atomicAdd
template <bool IsDown, bool AtomicOut>
__global__ void __launch_bounds__(256, 3) m5_fitq1_moe_imma_128x64_kernel(
    const Fitq1ExpertDesc* __restrict__ descs, const int32_t* __restrict__ starts,
    const int32_t* __restrict__ cell_row, const float* __restrict__ cell_w,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int ng_max, int K, int M, float* __restrict__ out,
    const int32_t* __restrict__ d_counts) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  union SmemUnion {
    struct {
      uint32_t tile[8][2][49];           // 3,136 B
      alignas(16) int8_t b[3][64][32];   // 6,144 B (3-stage pipeline -> 1 barrier/K32, 10.3 KB total -> 2 CTAs/SM!)
    } kloop;
    float ep[16][132];                   // 8,448 B (float4-aligned, bank-conflict-free)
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
  const int g_id = lane >> 2;  // 0..7
  const int t_id = lane & 3;   // 0..3
  const int tr = (bm0 >> 4) + warp;

  const Fitq1ExpertDesc desc = descs[g];
  const float sr_lo = fitq1_f16(__ldg(desc.s_row + bm0 + warp * 16 + g_id)) * desc.unit;
  const float sr_hi = fitq1_f16(__ldg(desc.s_row + bm0 + warp * 16 + g_id + 8)) * desc.unit;
  const int32_t c256 = desc.c256;
  const int rot_out = static_cast<int>(desc.rot_out);
  const uint32_t* out_signs = desc.out_signs;

  const int ec_start = c0 + static_cast<int>(blockIdx.z) * 64;
  const int ec_step = static_cast<int>(gridDim.z) * 64;

  for (int ec = ec_start; ec < c1; ec += ec_step) {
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

    switch (desc.code) {
      case kCodeT2:   moe_128x64_kloop_code<kCodeT2, IsDown>(desc, sm_ar, x_i8, tr, K, ec, nc, tid, warp, lane, sm.kloop.tile, sm.kloop.b, id); break;
      case kCodeT2P5: moe_128x64_kloop_code<kCodeT2P5, IsDown>(desc, sm_ar, x_i8, tr, K, ec, nc, tid, warp, lane, sm.kloop.tile, sm.kloop.b, id); break;
      case kCodeT3:   moe_128x64_kloop_code<kCodeT3, IsDown>(desc, sm_ar, x_i8, tr, K, ec, nc, tid, warp, lane, sm.kloop.tile, sm.kloop.b, id); break;
      case kCodeT3P5: moe_128x64_kloop_code<kCodeT3P5, IsDown>(desc, sm_ar, x_i8, tr, K, ec, nc, tid, warp, lane, sm.kloop.tile, sm.kloop.b, id); break;
      case kCodeT4:   moe_128x64_kloop_code<kCodeT4, IsDown>(desc, sm_ar, x_i8, tr, K, ec, nc, tid, warp, lane, sm.kloop.tile, sm.kloop.b, id); break;
      case kCodeT5:   moe_128x64_kloop_code<kCodeT5, IsDown>(desc, sm_ar, x_i8, tr, K, ec, nc, tid, warp, lane, sm.kloop.tile, sm.kloop.b, id); break;
      case kCodeT6:   moe_128x64_kloop_code<kCodeT6, IsDown>(desc, sm_ar, x_i8, tr, K, ec, nc, tid, warp, lane, sm.kloop.tile, sm.kloop.b, id); break;
      default: break;
    }

    // Coalesced epilogue in waves of 16 tokens x 128 contiguous M-columns + fused inv_rot_out!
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

      // Write 2 n8 tiles (16 tokens) from registers into sm.ep[0..15][0..127]
#pragma unroll
      for (int dt = 0; dt < 2; ++dt) {
        const int t = p * 2 + dt;
        const int k0 = dt * 8 + 2 * t_id;
        const int k1 = k0 + 1;
        if (k0 < n_toks) {
          const int ti = tok_base + k0;
          const float xs = sm_scale[ti];
          const int32_t xa = sm_sum[ti];
          sm.ep[k0][ep_col_lo] = fitq1_epilogue_scale(id[t][0], xa, c256, xs, sr_lo);
          sm.ep[k0][ep_col_hi] = fitq1_epilogue_scale(id[t][2], xa, c256, xs, sr_hi);
        }
        if (k1 < n_toks) {
          const int ti = tok_base + k1;
          const float xs = sm_scale[ti];
          const int32_t xa = sm_sum[ti];
          sm.ep[k1][ep_col_lo] = fitq1_epilogue_scale(id[t][1], xa, c256, xs, sr_lo);
          sm.ep[k1][ep_col_hi] = fitq1_epilogue_scale(id[t][3], xa, c256, xs, sr_hi);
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
    if (ec + ec_step < c1) __syncthreads();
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

  // 2. Normalized Sigmoid Top-K per row (lowest-index tie-break, exact 짠9.4!)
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

__global__ void __launch_bounds__(256) m5_fitq1_glu_elemwise_kernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    int total_elems, bool is_geglu, float* __restrict__ out) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total_elems) {
    out[idx] = fitq1_glu_elem(gate[idx], up[idx], is_geglu);
  }
}

template <typename KernelFn>
inline bool fitq1_ensure_optin_smem(KernelFn fn, size_t need_smem, std::array<int, 16>& configured, cudaStream_t s) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
  cudaFuncAttributes fa{};
  int static_smem = 1024;
  if (cudaFuncGetAttributes(&fa, fn) == cudaSuccess) {
    static_smem = static_cast<int>(fa.sharedSizeBytes);
  } else {
    (void)cudaGetLastError();
  }
  const int max_optin = fitq1_device_max_optin_smem();
  const int avail = std::max(0, max_optin - static_smem);
  if (need_smem > static_cast<size_t>(avail)) return false;
  if (need_smem + static_cast<size_t>(static_smem) <= 49152u) return true;
  int cur = configured[static_cast<size_t>(dev)];
  if (cur >= static_cast<int>(need_smem)) return true;
  if (fitq1_stream_is_capturing(s)) {
    return false;
  }
  if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, avail) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  configured[static_cast<size_t>(dev)] = avail;
  return true;
}

template <typename KernelFn>
inline void fitq1_ensure_carveout(KernelFn fn, int pct, std::array<uint8_t, 16>& done, cudaStream_t s) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return;
  if (done[static_cast<size_t>(dev)]) return;
  if (fitq1_stream_is_capturing(s)) {
    return;
  }
  (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
  done[static_cast<size_t>(dev)] = 1;
}

template <typename KernelFn>
inline void fitq1_ensure_carveout_100(KernelFn fn, std::array<uint8_t, 16>& done, cudaStream_t s) {
  fitq1_ensure_carveout(fn, 100, done, s);
}

}  // namespace

// ---- Host Launchers ----

int fitq1_imma4_mode_active() {
  return fitq1_imma4_env_mode();
}

Fitq1DispatchDiag fitq1_last_packed_dispatch() {
  return g_fitq1_last_dispatch;
}

void prealloc_m5_fitq1_imma4_scratch(int max_R, int max_K, cudaStream_t s,
                                     bool alloc_imma4, bool large_splitk) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return;
  if (fitq1_stream_is_capturing(s)) return;
  auto& reg = fitq1_scratch_registry();
  std::lock_guard<std::mutex> lk(reg.mu);
  const Fitq1StreamScratchKey key{dev, reinterpret_cast<uintptr_t>(s)};
  auto& entry = reg.map[key];
  const bool frozen = entry.pinned || entry.used_in_capture;
  if (!entry.sk.d_ws || !entry.sk.d_cnt) {
    (void)alloc_fitq1_splitk_for_entry(entry, s, large_splitk);
  }
  if (alloc_imma4 && max_R > 0 && max_K >= 128 &&
      fitq1_imma4_env_mode() > 0 && fitq1_device_cc() >= 75) {
    if (!frozen || !entry.im4.d_x_s4) {
      (void)alloc_fitq1_imma4_for_entry(entry, max_R, max_K, s);
    }
  }
  entry.pinned = true;
}

void release_m5_fitq1_scratch(cudaStream_t s) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return;
  auto& reg = fitq1_scratch_registry();
  Fitq1StreamScratchEntry entry{};
  {
    std::lock_guard<std::mutex> lk(reg.mu);
    const Fitq1StreamScratchKey key{dev, reinterpret_cast<uintptr_t>(s)};
    auto it = reg.map.find(key);
    if (it == reg.map.end()) return;
    entry = it->second;
    reg.map.erase(it);
  }
  if (entry.im4.d_x_s4) (void)cudaFree(entry.im4.d_x_s4);
  if (entry.im4.d_x_rscale) (void)cudaFree(entry.im4.d_x_rscale);
  if (entry.im4.d_x_rsum) (void)cudaFree(entry.im4.d_x_rsum);
  if (entry.sk.d_ws) (void)cudaFree(entry.sk.d_ws);
  if (entry.sk.d_cnt) (void)cudaFree(entry.sk.d_cnt);
}

void launch_m5_fitq1_rot_a8(const float* x, const uint32_t* sign_in, int R, int K, int rot_in,
                            bool apply_relu2, float clamp_c,
                            int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out,
                            float* f32_tmp, cudaStream_t s) {
  if (R <= 0 || K <= 0) return;
  const int b = (rot_in > 1) ? rot_in : 1;
  if (b == 512 && (K & 511) == 0) {
    if (K <= 4096) {
      m5_fitq1_rot_row_kernel<false><<<static_cast<unsigned>(R), 256, 0, s>>>(
          x, sign_in, R, K, rot_in, apply_relu2, clamp_c, x_i8_out, x_scale_out, x_sum_out, f32_tmp, false);
      return;
    }
    if (K <= 8192) {
      // Zero-SMEM 100%-register-resident 512t fast path (1 block/warp -> 0 dynamic SMEM, 2+ CTAs/SM!)
      m5_fitq1_rot512_a8_512t_kernel<<<static_cast<unsigned>(R), 512, 0, s>>>(
          x, sign_in, R, K, apply_relu2, clamp_c, false, x_i8_out, x_scale_out, x_sum_out, f32_tmp, nullptr);
      return;
    }
    if (K <= 16384) {
      m5_fitq1_rot512_reg_1024t_kernel<1><<<static_cast<unsigned>(R), 1024, 0, s>>>(
          x, sign_in, R, K, apply_relu2, clamp_c, x_i8_out, x_scale_out, x_sum_out);
      return;
    }
    if (K <= 32768) {
      // Zero-SMEM, Zero-DRAM-spill 2-pass register-resident path (covers Muse 19968, Gemma4 21504, Qwen3 25600, Llama70B 28672!)
      m5_fitq1_rot512_reg_1024t_kernel<2><<<static_cast<unsigned>(R), 1024, 0, s>>>(
          x, sign_in, R, K, apply_relu2, clamp_c, x_i8_out, x_scale_out, x_sum_out);
      return;
    }
    static std::array<int, 16> rot_optin_cfg512{};
    const size_t need_smem = static_cast<size_t>(K) * sizeof(float);
    if (fitq1_ensure_optin_smem(m5_fitq1_rot512_a8_512t_kernel, need_smem, rot_optin_cfg512, s)) {
      m5_fitq1_rot512_a8_512t_kernel<<<static_cast<unsigned>(R), 512, need_smem, s>>>(
          x, sign_in, R, K, apply_relu2, clamp_c, true, x_i8_out, x_scale_out, x_sum_out, f32_tmp, nullptr);
      return;
    }
    if (!f32_tmp) {
      fail("mistral5 fitq1: launch_m5_fitq1_rot_a8 K={} exceeds opt-in SMEM and requires non-null f32_tmp", K);
    }
    m5_fitq1_rot512_a8_512t_kernel<<<static_cast<unsigned>(R), 512, 0, s>>>(
        x, sign_in, R, K, apply_relu2, clamp_c, false, x_i8_out, x_scale_out, x_sum_out, f32_tmp, nullptr);
    return;
  }
  if (b == 256 && (K & 255) == 0 && K <= 8192) {
    if (K <= 4096) {
      m5_fitq1_rot256_a8_reg_kernel<512><<<static_cast<unsigned>(R), 512, 0, s>>>(
          x, sign_in, R, K, apply_relu2, clamp_c, x_i8_out, x_scale_out, x_sum_out, nullptr);
    } else {
      m5_fitq1_rot256_a8_reg_kernel<1024><<<static_cast<unsigned>(R), 1024, 0, s>>>(
          x, sign_in, R, K, apply_relu2, clamp_c, x_i8_out, x_scale_out, x_sum_out, nullptr);
    }
    return;
  }
  if (K > 4096 && !f32_tmp) {
    fail("mistral5 fitq1: launch_m5_fitq1_rot_a8 K={} > 4096 requires non-null f32_tmp", K);
  }
  const size_t smem = static_cast<size_t>((K <= 4096) ? std::max(K, 256) : std::max(b, 256)) * sizeof(float);
  static std::array<int, 16> rot_row_optin_cfg{};
  if (smem > 49152u && !fitq1_ensure_optin_smem(m5_fitq1_rot_row_kernel<false>, smem, rot_row_optin_cfg, s)) {
    fail("mistral5 fitq1: launch_m5_fitq1_rot_a8 smem={} exceeds device opt-in SMEM", smem);
  }
  m5_fitq1_rot_row_kernel<false><<<static_cast<unsigned>(R), 256, smem, s>>>(
      x, sign_in, R, K, rot_in, apply_relu2, clamp_c, x_i8_out, x_scale_out, x_sum_out, f32_tmp, false);
}

void launch_m5_fitq1_glu_rot_a8(const float* gate, const float* up, const uint32_t* sign_in,
                                int R, int K, int rot_in, bool is_geglu,
                                int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out,
                                float* f32_tmp, cudaStream_t s) {
  if (R <= 0 || K <= 0) return;
  if (rot_in == 512 && (K & 511) == 0) {
    if (K <= 4096) {
      m5_fitq1_glu_rot512_a8_kernel<256><<<static_cast<unsigned>(R), 256, 0, s>>>(
          gate, up, sign_in, R, K, is_geglu, false, x_i8_out, x_scale_out, x_sum_out, f32_tmp);
      return;
    }
    if (K <= 8192) {
      m5_fitq1_glu_rot512_reg_a8_kernel<512, 1><<<static_cast<unsigned>(R), 512, 0, s>>>(
          gate, up, sign_in, R, K, is_geglu, x_i8_out, x_scale_out, x_sum_out);
      return;
    }
    if (K <= 16384) {
      m5_fitq1_glu_rot512_reg_a8_kernel<1024, 1><<<static_cast<unsigned>(R), 1024, 0, s>>>(
          gate, up, sign_in, R, K, is_geglu, x_i8_out, x_scale_out, x_sum_out);
      return;
    }
    if (K <= 32768) {
      // Zero-SMEM, Zero-DRAM-spill register-resident path (eliminates 78-84 KiB SMEM on Muse/Gemma4
      // AND eliminates global f32_buf DRAM spill on Qwen3-32B K=25600 & Llama-3.3-70B K=28672!)
      m5_fitq1_glu_rot512_reg_a8_kernel<1024, 2><<<static_cast<unsigned>(R), 1024, 0, s>>>(
          gate, up, sign_in, R, K, is_geglu, x_i8_out, x_scale_out, x_sum_out);
      return;
    }
    const size_t need_smem = static_cast<size_t>(K) * sizeof(float);
    static std::array<int, 16> glu_optin_cfg512{};
    if (fitq1_ensure_optin_smem(m5_fitq1_glu_rot512_a8_kernel<512>, need_smem, glu_optin_cfg512, s)) {
      m5_fitq1_glu_rot512_a8_kernel<512><<<static_cast<unsigned>(R), 512, need_smem, s>>>(
          gate, up, sign_in, R, K, is_geglu, true, x_i8_out, x_scale_out, x_sum_out, f32_tmp);
      return;
    }
    if (!f32_tmp) {
      fail("mistral5 fitq1: launch_m5_fitq1_glu_rot_a8 K={} exceeds opt-in SMEM and requires non-null f32_tmp", K);
    }
    m5_fitq1_glu_rot512_a8_kernel<512><<<static_cast<unsigned>(R), 512, 0, s>>>(
        gate, up, sign_in, R, K, is_geglu, false, x_i8_out, x_scale_out, x_sum_out, f32_tmp);
    return;
  }
  if (rot_in == 256 && (K & 255) == 0 && K <= 16384) {
    if (K <= 4096) {
      m5_fitq1_glu_rot256_reg_a8_kernel<512, 1><<<static_cast<unsigned>(R), 512, 0, s>>>(
          gate, up, sign_in, R, K, is_geglu, x_i8_out, x_scale_out, x_sum_out);
    } else if (K <= 8192) {
      m5_fitq1_glu_rot256_reg_a8_kernel<1024, 1><<<static_cast<unsigned>(R), 1024, 0, s>>>(
          gate, up, sign_in, R, K, is_geglu, x_i8_out, x_scale_out, x_sum_out);
    } else {
      m5_fitq1_glu_rot256_reg_a8_kernel<1024, 2><<<static_cast<unsigned>(R), 1024, 0, s>>>(
          gate, up, sign_in, R, K, is_geglu, x_i8_out, x_scale_out, x_sum_out);
    }
    return;
  }
  if (!f32_tmp) {
    fail("mistral5 fitq1: launch_m5_fitq1_glu_rot_a8 fallback requires non-null f32_tmp");
  }
  const int tot = R * K;
  m5_fitq1_glu_elemwise_kernel<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, s>>>(
      gate, up, tot, is_geglu, f32_tmp);
  launch_m5_fitq1_rot_a8(f32_tmp, sign_in, R, K, rot_in, false, 0.0f,
                         x_i8_out, x_scale_out, x_sum_out, f32_tmp, s);
}

bool launch_m5_fitq1_rmsnorm_rot_a8(const float* x, const float* norm_w, float rms_eps, bool add_unit_offset,
                                    const uint32_t* sign_in, int R, int K, int rot_in,
                                    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out,
                                    float* x_norm_out, cudaStream_t s) {
  if (R <= 0 || K <= 0) return true;
  if (rot_in == 512 && K <= 8192 && (K & 511) == 0) {
    m5_fitq1_rmsnorm_rot512_a8_512t_kernel<<<static_cast<unsigned>(R), 512, 0, s>>>(
        x, norm_w, rms_eps, add_unit_offset, sign_in, R, K, x_i8_out, x_scale_out, x_sum_out, x_norm_out);
    return true;
  }
  if (rot_in == 256 && K <= 8192 && (K & 255) == 0) {
    if (K <= 4096) {
      m5_fitq1_rmsnorm_rot256_a8_reg_kernel<512><<<static_cast<unsigned>(R), 512, 0, s>>>(
          x, norm_w, rms_eps, add_unit_offset, sign_in, R, K, x_i8_out, x_scale_out, x_sum_out, x_norm_out);
    } else {
      m5_fitq1_rmsnorm_rot256_a8_reg_kernel<1024><<<static_cast<unsigned>(R), 1024, 0, s>>>(
          x, norm_w, rms_eps, add_unit_offset, sign_in, R, K, x_i8_out, x_scale_out, x_sum_out, x_norm_out);
    }
    return true;
  }
  return false;
}

bool launch_m5_fitq1_sigmoid_gate_rot_a8(const float* x, const float* gate, const uint32_t* sign_in,
                                         int R, int K, int rot_in,
                                         int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out,
                                         cudaStream_t s) {
  if (R <= 0 || K <= 0 || !gate) return false;
  if (rot_in == 4096 && K == 4096) {
    const size_t smem = static_cast<size_t>(K) * sizeof(float);
    m5_fitq1_rot_row_kernel<false><<<static_cast<unsigned>(R), 256, smem, s>>>(
        x, sign_in, R, K, rot_in, false, 0.0f, x_i8_out, x_scale_out, x_sum_out, nullptr, false, gate);
    return true;
  }
  if (rot_in == 512 && K <= 8192 && (K & 511) == 0) {
    m5_fitq1_rot512_a8_512t_kernel<<<static_cast<unsigned>(R), 512, 0, s>>>(
        x, sign_in, R, K, false, 0.0f, false, x_i8_out, x_scale_out, x_sum_out, nullptr, gate);
    return true;
  }
  if (rot_in == 256 && K <= 8192 && (K & 255) == 0) {
    if (K <= 4096) {
      m5_fitq1_rot256_a8_reg_kernel<512><<<static_cast<unsigned>(R), 512, 0, s>>>(
          x, sign_in, R, K, false, 0.0f, x_i8_out, x_scale_out, x_sum_out, gate);
    } else {
      m5_fitq1_rot256_a8_reg_kernel<1024><<<static_cast<unsigned>(R), 1024, 0, s>>>(
          x, sign_in, R, K, false, 0.0f, x_i8_out, x_scale_out, x_sum_out, gate);
    }
    return true;
  }
  return false;
}

bool launch_m5_fitq1_postnorm_res_rmsnorm_rot_a8(
    float* x_res, const float* proj_a, const float* proj_b,
    const float* post_norm_w, const float* layer_scalar_ptr, float post_eps,
    const float* next_norm_w, float next_eps, bool add_unit_offset,
    const uint32_t* sign_in, int R, int K, int rot_in,
    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out,
    cudaStream_t s) {
  if (R <= 0 || K <= 0 || !x_res || !proj_a) return false;
  if (rot_in == 512 && K <= 8192 && (K & 511) == 0) {
    m5_fitq1_postnorm_res_rmsnorm_rot512_a8_512t_kernel<<<static_cast<unsigned>(R), 512, 0, s>>>(
        x_res, proj_a, proj_b, post_norm_w, layer_scalar_ptr, post_eps,
        next_norm_w, next_eps, add_unit_offset, sign_in, R, K,
        x_i8_out, x_scale_out, x_sum_out);
    return true;
  }
  if (rot_in == 256 && K <= 8192 && (K & 255) == 0) {
    if (K <= 4096) {
      m5_fitq1_postnorm_res_rmsnorm_rot256_a8_reg_kernel<512><<<static_cast<unsigned>(R), 512, 0, s>>>(
          x_res, proj_a, proj_b, post_norm_w, layer_scalar_ptr, post_eps,
          next_norm_w, next_eps, add_unit_offset, sign_in, R, K,
          x_i8_out, x_scale_out, x_sum_out);
    } else {
      m5_fitq1_postnorm_res_rmsnorm_rot256_a8_reg_kernel<1024><<<static_cast<unsigned>(R), 1024, 0, s>>>(
          x_res, proj_a, proj_b, post_norm_w, layer_scalar_ptr, post_eps,
          next_norm_w, next_eps, add_unit_offset, sign_in, R, K,
          x_i8_out, x_scale_out, x_sum_out);
    }
    return true;
  }
  return false;
}

bool launch_m5_fitq1_flash_combine_sigmoid_rot4096_a8(
    const float* part_o, const float* part_m, const float* part_l, int n_splits,
    const float* gate, const uint32_t* sign_in,
    int R, int K, int rot_in,
    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out,
    cudaStream_t s) {
  if (R <= 0 || K != 4096 || rot_in != 4096 || n_splits <= 1 || n_splits > 16 ||
      !part_o || !part_m || !part_l) {
    return false;
  }
  const size_t smem = static_cast<size_t>(4096) * sizeof(float);
  m5_fitq1_flash_combine_sigmoid_rot4096_a8_kernel<<<static_cast<unsigned>(R), 256, smem, s>>>(
      part_o, part_m, part_l, n_splits, gate, sign_in, R, x_i8_out, x_scale_out, x_sum_out);
  return true;
}

bool launch_m5_fitq1_flash_combine_rot_a8(
    const float* part_o, const float* part_m, const float* part_l, int n_splits,
    int n_head, int head_dim, const float* gate, const uint32_t* sign_in,
    int R, int K, int rot_in,
    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out,
    cudaStream_t s) {
  if (R <= 0 || K <= 0 || n_head <= 0 || n_splits <= 1 || n_splits > 16 ||
      !part_o || !part_m || !part_l || n_head * head_dim != K) {
    return false;
  }
  if (rot_in == 4096 && K == 4096 && head_dim == 128 && n_head == 32) {
    return launch_m5_fitq1_flash_combine_sigmoid_rot4096_a8(
        part_o, part_m, part_l, n_splits, gate, sign_in, R, K, rot_in,
        x_i8_out, x_scale_out, x_sum_out, s);
  }
  if (head_dim != 128 && head_dim != 256 && head_dim != 512) return false;
  if (rot_in == 512 && K <= 8192 && (K & 511) == 0) {
    if (K <= 4096) {
      m5_fitq1_flash_combine_rot_a8_kernel<512, 256><<<static_cast<unsigned>(R), 256, 0, s>>>(
          part_o, part_m, part_l, n_splits, n_head, head_dim, gate, sign_in, R, K,
          x_i8_out, x_scale_out, x_sum_out);
    } else {
      m5_fitq1_flash_combine_rot_a8_kernel<512, 512><<<static_cast<unsigned>(R), 512, 0, s>>>(
          part_o, part_m, part_l, n_splits, n_head, head_dim, gate, sign_in, R, K,
          x_i8_out, x_scale_out, x_sum_out);
    }
    return true;
  }
  if (rot_in == 256 && K <= 8192 && (K & 255) == 0) {
    if (K <= 4096) {
      m5_fitq1_flash_combine_rot_a8_kernel<256, 512><<<static_cast<unsigned>(R), 512, 0, s>>>(
          part_o, part_m, part_l, n_splits, n_head, head_dim, gate, sign_in, R, K,
          x_i8_out, x_scale_out, x_sum_out);
    } else {
      m5_fitq1_flash_combine_rot_a8_kernel<256, 1024><<<static_cast<unsigned>(R), 1024, 0, s>>>(
          part_o, part_m, part_l, n_splits, n_head, head_dim, gate, sign_in, R, K,
          x_i8_out, x_scale_out, x_sum_out);
    }
    return true;
  }
  return false;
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
                                float* f32_tmp, cudaStream_t s, const int32_t* d_counts) {
  if (cells_max <= 0 || ng_max <= 0 || K <= 0) return;
  if (K > 4096 && !f32_tmp) {
    fail("mistral5 fitq1: launch_m5_fitq1_moe_rot_a8 K={} > 4096 requires non-null f32_tmp", K);
  }
  const int max_b = std::min(4096, K & (-K));
  const size_t smem = static_cast<size_t>((K <= 4096) ? std::max(K, 256) : std::max(max_b, 256)) * sizeof(float);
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

void launch_m5_fitq1_packed_linear_segs(uint8_t code, const uint32_t* streams, const uint16_t* s_row,
                                        const uint32_t* out_signs, float unit, int32_t /*c256*/, int rot_out,
                                        const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                        const float* x_rot_f32,
                                        int R, int M, int K, const Fitq1OutSeg4& segs,
                                        bool add_to_y, bool exact_mode, bool det_mode, cudaStream_t s,
                                        bool allow_imma4) {
  if (R <= 0 || M <= 0 || K <= 0 || segs.nseg <= 0) return;
  const int sms = fitq1_device_sm_count();
  const bool sm80_ok = fitq1_device_sm80_ok();
  const bool use_imma = sm80_ok && !exact_mode && !det_mode && (R >= 2) && ((K & 31) == 0);
  const bool align16_x = (reinterpret_cast<uintptr_t>(x_i8) & 15u) == 0u;
  const bool align16_w = (reinterpret_cast<uintptr_t>(streams) & 15u) == 0u;
  bool all_128 = ((M & 127) == 0);
  bool all_64 = ((M & 63) == 0);
  bool all_y16 = true;
  for (int i = 0; i < segs.nseg; ++i) {
    if ((segs.end_row[i] & 127) != 0) all_128 = false;
    if ((segs.end_row[i] & 63) != 0) all_64 = false;
    if ((reinterpret_cast<uintptr_t>(segs.y[i]) & 15u) != 0u || (segs.ldy[i] & 3) != 0) all_y16 = false;
  }
  const bool can_fuse_128 = use_imma && all_128 && (rot_out == 1 || rot_out == 128) && align16_x && align16_w && all_y16;
  const int m_blks128 = M >> 7;
  const int m_blks64 = M >> 6;
  const int imma4_mode = fitq1_imma4_env_mode();
  const bool want_imma4 = (fitq1_device_cc() >= 75) &&
                          ((imma4_mode >= 3) || ((imma4_mode >= 1) && allow_imma4));
  Fitq1Imma4Scratch sc4{};
  // 64x256x128 is primary prefill beast for R>=129 (2x weight reuse, 4 FITQ tiles/warp, STACK:0);
  // cannot directly fuse `rot_out > 1` with `add_to_y == true` (handled via y_tmp in packed_linear or 128x128 fallback).
  bool use_imma4_64x256 = use_imma && all_64 && align16_x && align16_w && all_y16 && want_imma4 &&
                          ((K & 127) == 0) && (R >= 129) && !(add_to_y && rot_out > 1);
  bool use_imma4_128x128 = !use_imma4_64x256 && can_fuse_128 && want_imma4 && ((K & 127) == 0) && (R >= 65);
  if (use_imma4_64x256 || use_imma4_128x128) {
    sc4 = get_fitq1_imma4_scratch(R, K, s);
    if (!sc4.d_x_s4) {
      use_imma4_64x256 = false;
      use_imma4_128x128 = false;
    }
  }
  const bool use_imma4 = use_imma4_64x256 || use_imma4_128x128;
  const bool use_imma_128x128 = can_fuse_128 && !use_imma4 && ((K & 63) == 0) && (R >= 65);
  const bool use_imma_128x64 = can_fuse_128 && !use_imma4 && !use_imma_128x128 && (R >= 33);
  const bool use_imma_128x16 = can_fuse_128 && (R <= 32) && (m_blks128 >= 16);
  const bool use_imma_ks = use_imma && !use_imma4 && !use_imma_128x128 && !use_imma_128x64 && !use_imma_128x16 &&
                           (R <= 32) && ((M & 15) == 0);
  const bool use_dp4a_128 = sm80_ok && !exact_mode && !det_mode && !use_imma && all_128 &&
                            (rot_out == 1 || rot_out == 128) && ((K & 63) == 0) &&
                            align16_x && align16_w && all_y16 && (m_blks128 >= 2);
  const bool fused_inv_rot = use_imma4_128x128 || use_imma_128x128 || use_imma_128x64 || use_imma_128x16 || use_dp4a_128;

  const int gx_tile = (M + 63) >> 6;
  const int tr_n = (M + 15) >> 4;
  const bool use_ks8 = (tr_n < sms * 4);

  int gz = 1;
  Fitq1SplitKScratch sc{};
  constexpr int kWsCapRows = Fitq1SplitKScratch::kMaxSplits * Fitq1SplitKScratch::kMaxR;  // 128
  const int max_ws_splits = std::min(8, kWsCapRows / std::max(1, R));
  if (use_imma4_64x256 || use_imma4_128x128 || use_imma_128x128 || use_imma_128x64) {
    const int m_ctas = use_imma4_64x256 ? m_blks64 : m_blks128;
    const int n_blks = use_imma4_64x256 ? ((R + 255) >> 8)
                                        : ((use_imma4_128x128 || use_imma_128x128) ? ((R + 127) >> 7) : ((R + 63) >> 6));
    const int base_ctas = m_ctas * n_blks;
    const int wave_sz = use_imma4_64x256 ? (2 * sms) : sms;
    const int k_cap = use_imma4 ? ((K >> 7) / 4) : (use_imma_128x128 ? ((K >> 6) / 8) : ((K >> 5) / 16));  // >= 512 K-elements per split
    if (base_ctas > 0 && base_ctas < 2 * wave_sz &&
        (base_ctas < wave_sz || (use_imma4_64x256 ? (K >= 8192) : (K >= 4096))) &&
        base_ctas <= Fitq1SplitKScratch::kMaxCnt && k_cap >= 2) {
      sc = get_fitq1_splitk_scratch(s);
      if (sc.d_ws && sc.d_cnt) {
        const size_t per_split_elems = static_cast<size_t>(R) * static_cast<size_t>(M);
        const int max_ws_gz = (per_split_elems > 0) ? static_cast<int>(sc.ws_elems / per_split_elems) : 1;
        const int max_gz = std::min({(base_ctas >= wave_sz ? 3 : 4), k_cap, max_ws_gz});
        if (max_gz >= 2) {
          // On Ampere sm_86, `64x256` runs 2 CTAs/SM (`wave_sz = 2*sms = 164` on RTX 3090);
          // e.g. Muse-Glimmer W_down at R=512 (`base_ctas=208`) wastes 36.6% on wave-2 tail (`164 + 44`);
          // `gz=3` yields 624 CTAs = 95.1% wave balance across all 82 SMs!
          auto wave_eff = [&](int g) {
            const int c = base_ctas * g;
            const int waves = (c + wave_sz - 1) / wave_sz;
            return static_cast<double>(c) / static_cast<double>(waves * wave_sz);
          };
          const double base_eff = wave_eff(1);
          int best_g = 1;
          double best_score = base_eff * (base_ctas >= wave_sz ? 1.0 : 0.80);
          for (int g = 2; g <= max_gz; ++g) {
            const int c = base_ctas * g;
            const double eff = wave_eff(g);
            // Penalize reduction bandwidth proportionally so only tail-heavy high-K projections split
            const double split_pen = (base_ctas >= wave_sz) ? (0.04 * (g - 1)) : (0.02 * (g - 1));
            const double score = eff - split_pen;
            if (score > best_score + 0.05) {
              best_score = score;
              best_g = g;
              if (c >= 2 * wave_sz && eff >= 0.93) break;
            }
          }
          gz = best_g;
        }
      }
    }
  } else if (use_imma_128x16) {
    if (m_blks128 < 4 * sms && m_blks128 <= Fitq1SplitKScratch::kMaxCnt && (K >> 5) >= 16) {
      const int k_cap = (m_blks128 < sms && K >= 2048) ? (K / 512)
                                                       : ((K >= 2048) ? (K / 1024) : ((K >> 5) / 8));
      const int max_gz = std::min(max_ws_splits, std::max(1, k_cap));
      int cand_gz = std::clamp((4 * sms) / std::max(1, m_blks128), 1, max_gz);
      if (cand_gz > 1) {
        sc = get_fitq1_splitk_scratch(s);
        const size_t max_ws_gz = (static_cast<size_t>(R) * static_cast<size_t>(M) > 0)
                                     ? (sc.ws_elems / (static_cast<size_t>(R) * static_cast<size_t>(M)))
                                     : 0;
        cand_gz = std::min(cand_gz, static_cast<int>(max_ws_gz));
        if (M > Fitq1SplitKScratch::kMaxRows && cand_gz > 2) cand_gz = 2;
        if (cand_gz > 1 && sc.d_ws && sc.d_cnt) gz = cand_gz;
      }
    }
  } else if (use_dp4a_128) {
    const int k_tiles_b = 4;
    const int n_batches = (K >> 4) / k_tiles_b;
    if (R <= 4 && m_blks128 < 2 * sms && M <= Fitq1SplitKScratch::kMaxRows && n_batches >= 8) {
      const int max_gz = std::min(max_ws_splits, n_batches / 2);
      const int cand_gz = std::clamp((4 * sms) / std::max(1, m_blks128), 1, max_gz);
      if (cand_gz > 1) {
        sc = get_fitq1_splitk_scratch(s);
        if (sc.d_ws && sc.d_cnt) gz = cand_gz;
      }
    }
  } else {
    const bool allow_split_z =
        !exact_mode && !det_mode && use_ks8 && ((K & 31) == 0) && (M <= Fitq1SplitKScratch::kMaxRows) &&
        (tr_n < 2 * sms) && ((K >> 5) >= 16) && (use_imma_ks || (!use_imma && R <= 4));
    if (allow_split_z) {
      const int max_gz = std::min(max_ws_splits, (K >> 5) / 8);
      const int cand_gz = std::clamp((3 * sms + tr_n / 2) / std::max(1, tr_n), 1, max_gz);
      if (cand_gz > 1) {
        sc = get_fitq1_splitk_scratch(s);
        if (sc.d_ws && sc.d_cnt) gz = cand_gz;
      }
    }
  }

  g_fitq1_last_dispatch = Fitq1DispatchDiag{
      use_imma4,
      use_imma4_64x256 ? 64 : (use_imma4_128x128 ? 128 : 0),
      use_imma4_64x256 ? 256 : (use_imma4_128x128 ? 128 : 0),
      gz};

  if (use_imma4) {
    m5_fitq1_pack_i8_to_s4_row_kernel<<<static_cast<unsigned>(R), 256, 0, s>>>(
        x_i8, x_scale, R, K, fitq1_imma4_clip_sigma(), sc4.d_x_s4, sc4.d_x_rscale, sc4.d_x_rsum);
  }

  auto dispatch = [&]<int C>() {
    if (exact_mode) {
      m5_fitq1_packed_exact_kernel<C><<<static_cast<unsigned>(gx_tile), 128, 0, s>>>(
          streams, s_row, unit, x_rot_f32, R, M, K, add_to_y, segs);
    } else if (use_imma4_64x256) {
      if (gz > 1) {
        static std::array<uint8_t, 16> c100_imma4_64x256_sz{};
        fitq1_ensure_carveout_100(m5_fitq1_packed_imma4_64x256_kernel<C, true>, c100_imma4_64x256_sz, s);
        const dim3 grid(static_cast<unsigned>(m_blks64), static_cast<unsigned>((R + 255) >> 8), static_cast<unsigned>(gz));
        m5_fitq1_packed_imma4_64x256_kernel<C, true><<<grid, 256, 0, s>>>(
            streams, s_row, unit, sc4.d_x_s4, sc4.d_x_rscale, sc4.d_x_rsum,
            R, M, K, add_to_y, segs, gz, sc.d_ws, sc.d_cnt);
      } else {
        static std::array<uint8_t, 16> c100_imma4_64x256{};
        fitq1_ensure_carveout_100(m5_fitq1_packed_imma4_64x256_kernel<C, false>, c100_imma4_64x256, s);
        const dim3 grid(static_cast<unsigned>(m_blks64), static_cast<unsigned>((R + 255) >> 8));
        m5_fitq1_packed_imma4_64x256_kernel<C, false><<<grid, 256, 0, s>>>(
            streams, s_row, unit, sc4.d_x_s4, sc4.d_x_rscale, sc4.d_x_rsum,
            R, M, K, add_to_y, segs);
      }
    } else if (use_imma4_128x128) {
      if (gz > 1) {
        static std::array<uint8_t, 16> c100_imma4_sz{};
        fitq1_ensure_carveout_100(m5_fitq1_packed_imma4_128x128_kernel<C, true>, c100_imma4_sz, s);
        const dim3 grid(static_cast<unsigned>(m_blks128), static_cast<unsigned>((R + 127) >> 7), static_cast<unsigned>(gz));
        m5_fitq1_packed_imma4_128x128_kernel<C, true><<<grid, 256, 0, s>>>(
            streams, s_row, out_signs, unit, rot_out, sc4.d_x_s4, sc4.d_x_rscale, sc4.d_x_rsum,
            R, M, K, add_to_y, segs, gz, sc.d_ws, sc.d_cnt);
      } else {
        static std::array<uint8_t, 16> c100_imma4{};
        fitq1_ensure_carveout_100(m5_fitq1_packed_imma4_128x128_kernel<C, false>, c100_imma4, s);
        const dim3 grid(static_cast<unsigned>(m_blks128), static_cast<unsigned>((R + 127) >> 7));
        m5_fitq1_packed_imma4_128x128_kernel<C, false><<<grid, 256, 0, s>>>(
            streams, s_row, out_signs, unit, rot_out, sc4.d_x_s4, sc4.d_x_rscale, sc4.d_x_rsum,
            R, M, K, add_to_y, segs);
      }
    } else if (use_imma_128x128) {
      if (gz > 1) {
        static std::array<uint8_t, 16> c100_128x128_sz{};
        fitq1_ensure_carveout_100(m5_fitq1_packed_imma_128x128_kernel<C, true>, c100_128x128_sz, s);
        const dim3 grid(static_cast<unsigned>(m_blks128), static_cast<unsigned>((R + 127) >> 7), static_cast<unsigned>(gz));
        m5_fitq1_packed_imma_128x128_kernel<C, true><<<grid, 256, 0, s>>>(
            streams, s_row, out_signs, unit, rot_out, x_i8, x_scale, x_sum, R, M, K, add_to_y, segs,
            gz, sc.d_ws, sc.d_cnt);
      } else {
        static std::array<uint8_t, 16> c100_128x128{};
        fitq1_ensure_carveout_100(m5_fitq1_packed_imma_128x128_kernel<C, false>, c100_128x128, s);
        const dim3 grid(static_cast<unsigned>(m_blks128), static_cast<unsigned>((R + 127) >> 7));
        m5_fitq1_packed_imma_128x128_kernel<C, false><<<grid, 256, 0, s>>>(
            streams, s_row, out_signs, unit, rot_out, x_i8, x_scale, x_sum, R, M, K, add_to_y, segs);
      }
    } else if (use_imma_128x64) {
      if (gz > 1) {
        const dim3 grid(static_cast<unsigned>(m_blks128), static_cast<unsigned>((R + 63) >> 6), static_cast<unsigned>(gz));
        m5_fitq1_packed_imma_128x64_kernel<C, true><<<grid, 256, 0, s>>>(
            streams, s_row, out_signs, unit, rot_out, x_i8, x_scale, x_sum, R, M, K, add_to_y, segs,
            gz, sc.d_ws, sc.d_cnt);
      } else {
        const dim3 grid(static_cast<unsigned>(m_blks128), static_cast<unsigned>((R + 63) >> 6));
        m5_fitq1_packed_imma_128x64_kernel<C, false><<<grid, 256, 0, s>>>(
            streams, s_row, out_signs, unit, rot_out, x_i8, x_scale, x_sum, R, M, K, add_to_y, segs);
      }
    } else if (use_imma_128x16) {
      auto launch_128x16 = [&]<int NT>() {
        if (gz > 1) {
          if constexpr (C >= kCodeT3P5 && C <= kCodeT5) {
            static std::array<uint8_t, 16> c65_sz{};
            fitq1_ensure_carveout(m5_fitq1_packed_imma_128x16_kernel<C, NT, true>, 65, c65_sz, s);
          } else if constexpr (C == kCodeT6) {
            static std::array<uint8_t, 16> c100_sz{};
            fitq1_ensure_carveout_100(m5_fitq1_packed_imma_128x16_kernel<C, NT, true>, c100_sz, s);
          }
          const dim3 grid(static_cast<unsigned>(m_blks128), static_cast<unsigned>(gz));
          m5_fitq1_packed_imma_128x16_kernel<C, NT, true><<<grid, 256, 0, s>>>(
              streams, s_row, out_signs, unit, rot_out, x_i8, x_scale, x_sum, R, M, K, add_to_y, segs,
              gz, sc.d_ws, sc.d_cnt);
        } else {
          if constexpr (C >= kCodeT3P5 && C <= kCodeT5) {
            static std::array<uint8_t, 16> c65_ns{};
            fitq1_ensure_carveout(m5_fitq1_packed_imma_128x16_kernel<C, NT, false>, 65, c65_ns, s);
          } else if constexpr (C == kCodeT6) {
            static std::array<uint8_t, 16> c100_ns{};
            fitq1_ensure_carveout_100(m5_fitq1_packed_imma_128x16_kernel<C, NT, false>, c100_ns, s);
          }
          m5_fitq1_packed_imma_128x16_kernel<C, NT, false><<<static_cast<unsigned>(m_blks128), 256, 0, s>>>(
              streams, s_row, out_signs, unit, rot_out, x_i8, x_scale, x_sum, R, M, K, add_to_y, segs);
        }
      };
      if (R <= 16) launch_128x16.template operator()<2>();
      else launch_128x16.template operator()<4>();
    } else if (use_imma_ks) {
      auto launch_ks = [&]<int NT>() {
        if (use_ks8) {
          if (gz > 1) {
            const dim3 grid(static_cast<unsigned>(tr_n), static_cast<unsigned>(gz));
            m5_fitq1_packed_imma_ks_kernel<C, 8, NT, true><<<grid, 256, 0, s>>>(
                streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, add_to_y, segs, gz, sc.d_ws, sc.d_cnt);
          } else {
            m5_fitq1_packed_imma_ks_kernel<C, 8, NT, false><<<static_cast<unsigned>(tr_n), 256, 0, s>>>(
                streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, add_to_y, segs);
          }
        } else {
          const unsigned gx4 = static_cast<unsigned>((tr_n + 1) >> 1);
          m5_fitq1_packed_imma_ks_kernel<C, 4, NT, false><<<gx4, 256, 0, s>>>(
              streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, add_to_y, segs);
        }
      };
      if (R <= 16) launch_ks.template operator()<2>();
      else launch_ks.template operator()<4>();
    } else if (use_imma) {
      const dim3 grid(static_cast<unsigned>(gx_tile), static_cast<unsigned>((R + 31) >> 5));
      m5_fitq1_packed_imma_kernel<C><<<grid, 128, 0, s>>>(
          streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, add_to_y, segs);
    } else if (use_dp4a_128) {
      if (R == 1) {
        if (gz > 1) {
          if constexpr (C == kCodeT6) {
            static std::array<uint8_t, 16> dp_c65_1z{};
            fitq1_ensure_carveout(m5_fitq1_packed_dp4a_128_kernel<C, 1, true>, 65, dp_c65_1z, s);
          }
          const dim3 grid(static_cast<unsigned>(m_blks128), static_cast<unsigned>(gz));
          m5_fitq1_packed_dp4a_128_kernel<C, 1, true><<<grid, 256, 0, s>>>(
              streams, s_row, out_signs, unit, rot_out, x_i8, x_scale, x_sum, R, M, K, add_to_y, segs,
              gz, sc.d_ws, sc.d_cnt);
        } else {
          if constexpr (C == kCodeT6) {
            static std::array<uint8_t, 16> dp_c65_1{};
            fitq1_ensure_carveout(m5_fitq1_packed_dp4a_128_kernel<C, 1, false>, 65, dp_c65_1, s);
          }
          m5_fitq1_packed_dp4a_128_kernel<C, 1, false><<<static_cast<unsigned>(m_blks128), 256, 0, s>>>(
              streams, s_row, out_signs, unit, rot_out, x_i8, x_scale, x_sum, R, M, K, add_to_y, segs);
        }
      } else {
        if (gz > 1) {
          if constexpr (C == kCodeT6) {
            static std::array<uint8_t, 16> dp_c65_4z{};
            fitq1_ensure_carveout(m5_fitq1_packed_dp4a_128_kernel<C, 4, true>, 65, dp_c65_4z, s);
          }
          const dim3 grid(static_cast<unsigned>(m_blks128), static_cast<unsigned>(gz));
          m5_fitq1_packed_dp4a_128_kernel<C, 4, true><<<grid, 256, 0, s>>>(
              streams, s_row, out_signs, unit, rot_out, x_i8, x_scale, x_sum, R, M, K, add_to_y, segs,
              gz, sc.d_ws, sc.d_cnt);
        } else {
          if constexpr (C == kCodeT6) {
            static std::array<uint8_t, 16> dp_c65_4{};
            fitq1_ensure_carveout(m5_fitq1_packed_dp4a_128_kernel<C, 4, false>, 65, dp_c65_4, s);
          }
          m5_fitq1_packed_dp4a_128_kernel<C, 4, false><<<static_cast<unsigned>(m_blks128), 256, 0, s>>>(
              streams, s_row, out_signs, unit, rot_out, x_i8, x_scale, x_sum, R, M, K, add_to_y, segs);
        }
      }
    } else if (use_ks8) {
      if (R == 1) {
        if (gz > 1) {
          const dim3 grid(static_cast<unsigned>(tr_n), static_cast<unsigned>(gz));
          m5_fitq1_packed_dp4a_ks_kernel<C, 8, 1, true><<<grid, 256, 0, s>>>(
              streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, add_to_y, segs, gz, sc.d_ws, sc.d_cnt);
        } else {
          m5_fitq1_packed_dp4a_ks_kernel<C, 8, 1, false><<<static_cast<unsigned>(tr_n), 256, 0, s>>>(
              streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, add_to_y, segs);
        }
      } else {
        if (gz > 1) {
          const dim3 grid(static_cast<unsigned>(tr_n), static_cast<unsigned>(gz));
          m5_fitq1_packed_dp4a_ks_kernel<C, 8, 4, true><<<grid, 256, 0, s>>>(
              streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, add_to_y, segs, gz, sc.d_ws, sc.d_cnt);
        } else {
          m5_fitq1_packed_dp4a_ks_kernel<C, 8, 4, false><<<static_cast<unsigned>(tr_n), 256, 0, s>>>(
              streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, add_to_y, segs);
        }
      }
    } else {
      const unsigned gx4 = static_cast<unsigned>((tr_n + 1) >> 1);
      if (R == 1) {
        m5_fitq1_packed_dp4a_ks_kernel<C, 4, 1, false><<<gx4, 256, 0, s>>>(
            streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, add_to_y, segs);
      } else {
        m5_fitq1_packed_dp4a_ks_kernel<C, 4, 4, false><<<gx4, 256, 0, s>>>(
            streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, add_to_y, segs);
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

  if (rot_out > 1 && !fused_inv_rot) {
    if (rot_out == 128 && all_128) {
      const int n_warps = R * (M >> 7);
      const int grid = (n_warps + 3) >> 2;
      m5_fitq1_inv_rot128_segs_kernel<<<static_cast<unsigned>(grid), 128, 0, s>>>(out_signs, R, M, segs);
    } else {
      const int grid = R * (M / rot_out);
      const size_t smem = static_cast<size_t>(std::max(rot_out, 256)) * sizeof(float);
      m5_fitq1_inv_rot_gen_segs_kernel<<<static_cast<unsigned>(grid), 256, smem, s>>>(
          out_signs, R, M, rot_out, segs);
    }
  }
}

void launch_m5_fitq1_packed_linear(uint8_t code, const uint32_t* streams, const uint16_t* s_row,
                                   const uint32_t* out_signs, float unit, int32_t c256, int rot_out,
                                   const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                   const float* x_rot_f32,
                                   int R, int M, int K, int ld_y, bool add_to_y,
                                   bool exact_mode, bool det_mode,
                                   float* y_out, float* y_tmp, cudaStream_t s,
                                   bool allow_imma4) {
  if (R <= 0 || M <= 0 || K <= 0) return;
  const bool need_rot_out = (rot_out > 1);
  const bool sm80_ok = fitq1_device_sm80_ok();
  const bool use_imma = sm80_ok && !exact_mode && !det_mode && (R >= 2) && ((K & 31) == 0);
  const bool align16_x = (reinterpret_cast<uintptr_t>(x_i8) & 15u) == 0u;
  const bool align16_w = (reinterpret_cast<uintptr_t>(streams) & 15u) == 0u;
  const bool align16_y = (reinterpret_cast<uintptr_t>(y_out) & 15u) == 0u && ((ld_y & 3) == 0);
  const bool can_fuse_128 = use_imma && ((M & 127) == 0) && (rot_out == 1 || rot_out == 128) && align16_x && align16_w && align16_y;
  const bool use_dp4a_128 = sm80_ok && !exact_mode && !det_mode && !use_imma && ((M & 127) == 0) &&
                            (rot_out == 1 || rot_out == 128) && ((K & 63) == 0) &&
                            align16_x && align16_w && align16_y && ((M >> 7) >= 2);
  const int imma4_mode = fitq1_imma4_env_mode();
  const bool want_imma4_64x256 = use_imma && ((M & 63) == 0) && align16_x && align16_w && align16_y &&
                                 ((imma4_mode >= 3) || ((imma4_mode >= 1) && allow_imma4)) &&
                                 ((K & 127) == 0) && (R >= 129);
  const bool will_fuse_inv_rot =
      ((can_fuse_128 && ((R >= 33) || ((M >> 7) >= 16))) || use_dp4a_128) && !(want_imma4_64x256 && y_tmp != nullptr);

  if (need_rot_out && add_to_y && !will_fuse_inv_rot) {
    if (!y_tmp) {
      fail("fitq1 packed_linear: non-null y_tmp required when add_to_y && rot_out > 1 without fused inv_rot");
    }
    Fitq1OutSeg4 tmp_seg{};
    tmp_seg.y[0] = y_tmp;
    tmp_seg.end_row[0] = M;
    tmp_seg.ldy[0] = M;
    tmp_seg.nseg = 1;
    launch_m5_fitq1_packed_linear_segs(code, streams, s_row, nullptr, unit, c256, /*rot_out=*/1,
                                       x_i8, x_scale, x_sum, x_rot_f32, R, M, K, tmp_seg,
                                       /*add_to_y=*/false, exact_mode, det_mode, s, allow_imma4);
    launch_m5_fitq1_inv_rot_out(y_tmp, out_signs, R, M, M, ld_y, rot_out, /*add_to_y=*/true, y_out, s);
    return;
  }

  Fitq1OutSeg4 seg{};
  seg.y[0] = y_out;
  seg.end_row[0] = M;
  seg.ldy[0] = ld_y;
  seg.nseg = 1;
  launch_m5_fitq1_packed_linear_segs(code, streams, s_row, out_signs, unit, c256, rot_out,
                                     x_i8, x_scale, x_sum, x_rot_f32, R, M, K, seg,
                                     add_to_y, exact_mode, det_mode, s, allow_imma4);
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

  const bool use_imma = fitq1_device_sm80_ok() && !exact_mode && !det_mode && (R >= 2) && ((K & 31) == 0) && ((M & 15) == 0);
  if (exact_mode) {
    const int gx = (M + 3) >> 2;
    m5_fitq1_plain8_exact_kernel<<<static_cast<unsigned>(gx), 128, 0, s>>>(
        u8_w, s_row, x_rot_f32, R, M, K, raw_ld, raw_add, raw_dst);
  } else if (use_imma) {
    const bool align16 = ((reinterpret_cast<uintptr_t>(u8_w) | reinterpret_cast<uintptr_t>(x_i8)) & 15u) == 0u;
    if (R >= 33 && M >= 128 && (K & 63) == 0 && align16) {
      const unsigned nblks = static_cast<unsigned>(((M + 127) >> 7) * ((R + 127) >> 7));
      m5_fitq1_plain8_imma_cpasync_kernel<<<nblks, 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
    } else if (R >= 33 && align16) {
      const dim3 grid(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>((R + 127) >> 7));
      m5_fitq1_plain8_imma_tiled_kernel<<<grid, 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
    } else if (R <= 32 && (K & 31) == 0 && align16) {
      const unsigned gx = static_cast<unsigned>((M + 63) >> 6);
      if (R <= 16) {
        static std::array<uint8_t, 16> p8_r16_carve{};
        fitq1_ensure_carveout_100(m5_fitq1_plain8_imma_r32_kernel<2>, p8_r16_carve, s);
        m5_fitq1_plain8_imma_r32_kernel<2><<<gx, 128, 0, s>>>(
            u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
      } else {
        static std::array<uint8_t, 16> p8_r32_carve{};
        fitq1_ensure_carveout_100(m5_fitq1_plain8_imma_r32_kernel<4>, p8_r32_carve, s);
        m5_fitq1_plain8_imma_r32_kernel<4><<<gx, 128, 0, s>>>(
            u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
      }
    } else {
      const dim3 grid(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>((R + 31) >> 5));
      m5_fitq1_plain8_imma_kernel<<<grid, 128, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
    }
  } else {
    const int gx = std::min(1024, std::max(1, (M + 7) >> 3));
    if (R == 1) {
      m5_fitq1_plain8_dp4a_kernel<1><<<static_cast<unsigned>(gx), 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
    } else {
      m5_fitq1_plain8_dp4a_kernel<4><<<static_cast<unsigned>(gx), 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
    }
  }

  if (need_rot_out) {
    launch_m5_fitq1_inv_rot_out(raw_dst, out_signs, R, M, raw_ld, ld_y, rot_out, add_to_y, y_out, s);
  }
}

bool fitq1_plain8_scaled_supported() {
  return fitq1_device_sm80_ok();
}

void launch_m5_fitq1_unpack_to_u8(uint8_t code, const uint32_t* streams, int M, int K,
                                  uint8_t* u8_out, cudaStream_t s) {
  if (M <= 0 || K <= 0) return;
  if ((M & 15) != 0 || (K & 15) != 0) {
    fail("m5_fitq1_unpack_to_u8: requires M,K multiples of 16 (got M={}, K={})", M, K);
  }
  const int n_tiles = (M >> 4) * (K >> 4);
  const unsigned grid = static_cast<unsigned>((n_tiles + 3) >> 2);
  switch (code) {
    case kCodeT2:   m5_fitq1_unpack_packed_to_u8_kernel<kCodeT2><<<grid, 128, 0, s>>>(streams, M, K, u8_out); break;
    case kCodeT2P5: m5_fitq1_unpack_packed_to_u8_kernel<kCodeT2P5><<<grid, 128, 0, s>>>(streams, M, K, u8_out); break;
    case kCodeT3:   m5_fitq1_unpack_packed_to_u8_kernel<kCodeT3><<<grid, 128, 0, s>>>(streams, M, K, u8_out); break;
    case kCodeT3P5: m5_fitq1_unpack_packed_to_u8_kernel<kCodeT3P5><<<grid, 128, 0, s>>>(streams, M, K, u8_out); break;
    case kCodeT4:   m5_fitq1_unpack_packed_to_u8_kernel<kCodeT4><<<grid, 128, 0, s>>>(streams, M, K, u8_out); break;
    case kCodeT5:   m5_fitq1_unpack_packed_to_u8_kernel<kCodeT5><<<grid, 128, 0, s>>>(streams, M, K, u8_out); break;
    case kCodeT6:   m5_fitq1_unpack_packed_to_u8_kernel<kCodeT6><<<grid, 128, 0, s>>>(streams, M, K, u8_out); break;
    default: fail("m5_fitq1_unpack_to_u8: unsupported code id {}", static_cast<int>(code));
  }
}

void launch_m5_fitq1_plain8_scaled_linear_segs(const uint8_t* u8_w, const uint16_t* s_row,
                                               const uint32_t* out_signs, float unit, int32_t c256, int rot_out,
                                               const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                               int R, int M, int K, const Fitq1OutSeg4& segs,
                                               bool add_to_y, cudaStream_t s) {
  if (R <= 0 || M <= 0 || K <= 0) return;
  if (!fitq1_device_sm80_ok()) {
    fail("launch_m5_fitq1_plain8_scaled_linear_segs: requires Turing sm_75+ (cc >= 7.5)");
  }
  const int sms = fitq1_device_sm_count();
  const int m_blks128 = M >> 7;
  bool all_128 = ((M & 127) == 0) &&
                 (((reinterpret_cast<uintptr_t>(u8_w) | reinterpret_cast<uintptr_t>(x_i8)) & 15u) == 0u);
  int prev_end = 0;
  for (int i = 0; i < segs.nseg; ++i) {
    if (((segs.end_row[i] - prev_end) & 127) != 0 || ((segs.ldy[i] & 3) != 0) ||
        (reinterpret_cast<uintptr_t>(segs.y[i]) & 15u) != 0u) {
      all_128 = false;
      break;
    }
    prev_end = segs.end_row[i];
  }
  if (!all_128 || (K & 63) != 0 || (rot_out != 1 && rot_out != 128)) {
    fail("launch_m5_fitq1_plain8_scaled_linear_segs: unsupported shape R={} M={} K={} rot_out={}", R, M, K, rot_out);
  }
  if (R >= 2 && rot_out > 1 && add_to_y) {
    fail("launch_m5_fitq1_plain8_scaled_linear_segs: add_to_y with rot_out > 1 for R >= 2 requires y_tmp");
  }

  constexpr int kWsCapRows = Fitq1SplitKScratch::kMaxSplits * Fitq1SplitKScratch::kMaxR;
  const int max_ws_splits = std::min(8, kWsCapRows / std::max(1, R));
  int gz = 1;
  Fitq1SplitKScratch sc{};

  if (R == 1) {
    const int k_vec = K >> 4;
    if (m_blks128 < 4 * sms && m_blks128 <= Fitq1SplitKScratch::kMaxCnt && k_vec >= 64) {
      const int k_cap = std::max(1, k_vec / 32);
      const int max_gz = std::min(max_ws_splits, k_cap);
      int cand_gz = std::clamp((4 * sms) / std::max(1, m_blks128), 1, max_gz);
      if (cand_gz > 1) {
        sc = get_fitq1_splitk_scratch(s);
        const size_t max_ws_gz = (M > 0) ? (sc.ws_elems / static_cast<size_t>(M)) : 0;
        cand_gz = std::min(cand_gz, static_cast<int>(max_ws_gz));
        if (cand_gz > 1 && sc.d_ws && sc.d_cnt) gz = cand_gz;
      }
    }
    if (gz > 1) {
      const dim3 grid(static_cast<unsigned>(m_blks128), static_cast<unsigned>(gz));
      m5_fitq1_plain8_dp4a_128_segs_kernel<true><<<grid, 256, 0, s>>>(
          u8_w, s_row, out_signs, unit, c256, rot_out, x_i8, x_scale, x_sum,
          M, K, add_to_y, segs, gz, sc.d_ws, sc.d_cnt);
    } else {
      m5_fitq1_plain8_dp4a_128_segs_kernel<false><<<static_cast<unsigned>(m_blks128), 256, 0, s>>>(
          u8_w, s_row, out_signs, unit, c256, rot_out, x_i8, x_scale, x_sum,
          M, K, add_to_y, segs);
    }
    return;
  }

  if (R <= 32) {
    const unsigned gx = static_cast<unsigned>(M >> 6);
    const bool eff_add = (rot_out == 1) && add_to_y;
    if (R <= 16) {
      static std::array<uint8_t, 16> c100_r32_nt2{};
      fitq1_ensure_carveout_100(m5_fitq1_plain8_imma_r32_scaled_segs_kernel<2>, c100_r32_nt2, s);
      m5_fitq1_plain8_imma_r32_scaled_segs_kernel<2><<<gx, 128, 0, s>>>(
          u8_w, s_row, unit, c256, x_i8, x_scale, x_sum, R, M, K, eff_add, segs);
    } else {
      static std::array<uint8_t, 16> c100_r32_nt4{};
      fitq1_ensure_carveout_100(m5_fitq1_plain8_imma_r32_scaled_segs_kernel<4>, c100_r32_nt4, s);
      m5_fitq1_plain8_imma_r32_scaled_segs_kernel<4><<<gx, 128, 0, s>>>(
          u8_w, s_row, unit, c256, x_i8, x_scale, x_sum, R, M, K, eff_add, segs);
    }
    if (rot_out == 128) {
      const int n_warps = R * (M >> 7);
      const int grid = (n_warps + 3) >> 2;
      m5_fitq1_inv_rot128_segs_kernel<<<static_cast<unsigned>(grid), 128, 0, s>>>(out_signs, R, M, segs);
    }
    return;
  }

  // R >= 33 (Prefill): 128x128x64 cp.async IMMA + optional inv_rot128_segs post-pass.
  const unsigned nblks = static_cast<unsigned>(((M + 127) >> 7) * ((R + 127) >> 7));
  m5_fitq1_plain8_imma_cpasync_segs_kernel<<<nblks, 256, 0, s>>>(
      u8_w, s_row, unit, c256, x_i8, x_scale, x_sum, R, M, K, (rot_out == 1) && add_to_y, segs);
  if (rot_out == 128) {
    const int n_warps = R * (M >> 7);
    const int grid = (n_warps + 3) >> 2;
    m5_fitq1_inv_rot128_segs_kernel<<<static_cast<unsigned>(grid), 128, 0, s>>>(out_signs, R, M, segs);
  }
}

void launch_m5_fitq1_plain8_scaled_linear(const uint8_t* u8_w, const uint16_t* s_row,
                                          const uint32_t* out_signs, float unit, int32_t c256, int rot_out,
                                          const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                          int R, int M, int K, int ld_y, bool add_to_y,
                                          float* y_out, float* y_tmp, cudaStream_t s) {
  if (R <= 0 || M <= 0 || K <= 0) return;
  const bool need_rot_out = (rot_out > 1);
  if (R >= 2 && need_rot_out && add_to_y) {
    if (!y_tmp) {
      fail("fitq1 plain8_scaled_linear: non-null y_tmp required when add_to_y && rot_out > 1 && R >= 2");
    }
    Fitq1OutSeg4 tmp_seg{};
    tmp_seg.y[0] = y_tmp;
    tmp_seg.end_row[0] = M;
    tmp_seg.ldy[0] = M;
    tmp_seg.nseg = 1;
    launch_m5_fitq1_plain8_scaled_linear_segs(u8_w, s_row, nullptr, unit, c256, 1,
                                              x_i8, x_scale, x_sum, R, M, K, tmp_seg, false, s);
    launch_m5_fitq1_inv_rot_out(y_tmp, out_signs, R, M, M, ld_y, rot_out, true, y_out, s);
    return;
  }
  Fitq1OutSeg4 seg{};
  seg.y[0] = y_out;
  seg.end_row[0] = M;
  seg.ldy[0] = ld_y;
  seg.nseg = 1;
  launch_m5_fitq1_plain8_scaled_linear_segs(u8_w, s_row, out_signs, unit, c256, rot_out,
                                            x_i8, x_scale, x_sum, R, M, K, seg, add_to_y, s);
}

void launch_m5_fitq1_plain8_linear_split2(const uint8_t* u8_w, const uint16_t* s_row,
                                          const uint32_t* out_signs, int rot_out,
                                          const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                          const float* x_rot_f32,
                                          int R, int split_m, int M, int K,
                                          float* y1, int ld_y1, float* y2, int ld_y2,
                                          bool exact_mode, bool det_mode, cudaStream_t s) {
  if (R <= 0 || M <= 0 || K <= 0) return;
  const bool use_imma = fitq1_device_sm80_ok() && !exact_mode && !det_mode && (R >= 2) && ((K & 31) == 0) && ((M & 15) == 0);
  if (exact_mode) {
    const int gx = (M + 3) >> 2;
    m5_fitq1_plain8_exact_kernel<<<static_cast<unsigned>(gx), 128, 0, s>>>(
        u8_w, s_row, x_rot_f32, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
  } else if (use_imma) {
    const bool align16 = ((reinterpret_cast<uintptr_t>(u8_w) | reinterpret_cast<uintptr_t>(x_i8)) & 15u) == 0u;
    if (R >= 33 && M >= 128 && (K & 63) == 0 && align16) {
      const unsigned nblks = static_cast<unsigned>(((M + 127) >> 7) * ((R + 127) >> 7));
      m5_fitq1_plain8_imma_cpasync_kernel<<<nblks, 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
    } else if (R >= 33 && align16) {
      const dim3 grid(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>((R + 127) >> 7));
      m5_fitq1_plain8_imma_tiled_kernel<<<grid, 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
    } else if (R <= 32 && (K & 31) == 0 && align16) {
      const unsigned gx = static_cast<unsigned>((M + 63) >> 6);
      if (R <= 16) {
        static std::array<uint8_t, 16> p8s_r16_carve{};
        fitq1_ensure_carveout_100(m5_fitq1_plain8_imma_r32_kernel<2>, p8s_r16_carve, s);
        m5_fitq1_plain8_imma_r32_kernel<2><<<gx, 128, 0, s>>>(
            u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
      } else {
        static std::array<uint8_t, 16> p8s_r32_carve{};
        fitq1_ensure_carveout_100(m5_fitq1_plain8_imma_r32_kernel<4>, p8s_r32_carve, s);
        m5_fitq1_plain8_imma_r32_kernel<4><<<gx, 128, 0, s>>>(
            u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
      }
    } else {
      const dim3 grid(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>((R + 31) >> 5));
      m5_fitq1_plain8_imma_kernel<<<grid, 128, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
    }
  } else {
    const int gx = std::min(1024, std::max(1, (M + 7) >> 3));
    if (R == 1) {
      m5_fitq1_plain8_dp4a_kernel<1><<<static_cast<unsigned>(gx), 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
    } else {
      m5_fitq1_plain8_dp4a_kernel<4><<<static_cast<unsigned>(gx), 256, 0, s>>>(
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
                                          const uint32_t* out_signs, float unit, int32_t c256, int rot_out,
                                          const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                          const float* x_rot_f32,
                                          int R, int split_m, int M, int K,
                                          float* y1, int ld_y1, float* y2, int ld_y2,
                                          bool exact_mode, bool det_mode, cudaStream_t s) {
  if (R <= 0 || M <= 0 || K <= 0) return;
  Fitq1OutSeg4 segs{};
  segs.y[0] = y1; segs.end_row[0] = split_m; segs.ldy[0] = ld_y1;
  segs.y[1] = y2; segs.end_row[1] = M;       segs.ldy[1] = ld_y2;
  segs.nseg = 2;
  launch_m5_fitq1_packed_linear_segs(code, streams, s_row, out_signs, unit, c256, rot_out,
                                     x_i8, x_scale, x_sum, x_rot_f32, R, M, K, segs,
                                     /*add_to_y=*/false, exact_mode, det_mode, s);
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
    else launch_stage1.template operator()<true, 16>();
  } else {
    if (R == 1) launch_stage1.template operator()<false, 1>();
    else if (R <= 4) launch_stage1.template operator()<false, 4>();
    else launch_stage1.template operator()<false, 16>();
  }
  m5_fitq1_lm_argmax_stage2_kernel<<<static_cast<unsigned>(R), 256, 0, s>>>(
      blk_val_scratch, blk_idx_scratch, R, n_blks, max_val_out, argmax_out);
  return true;
}

bool launch_m5_fitq1_plain8_imma_lm_argmax(const uint8_t* u8_w, const uint16_t* s_row,
                                           const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                           int R, int V_local, int v0, int K,
                                           float* blk_val_scratch, int32_t* blk_idx_scratch,
                                           float* max_val_out, int32_t* argmax_out, cudaStream_t s) {
  if (!fitq1_device_sm80_ok() || R < 2 || V_local <= 0 || (K & 31) != 0) return false;
  const bool align16 = ((reinterpret_cast<uintptr_t>(u8_w) | reinterpret_cast<uintptr_t>(x_i8)) & 15u) == 0u;
  if (!align16) return false;
  if (R <= 32) {
    const int n_blks = std::min(1024, std::max(1, (V_local + 63) >> 6));
    if (R <= 16) {
      static std::array<uint8_t, 16> p8arg_r16_carve{};
      fitq1_ensure_carveout_100(m5_fitq1_plain8_imma_r32_lm_argmax_stage1_kernel<2>, p8arg_r16_carve, s);
      m5_fitq1_plain8_imma_r32_lm_argmax_stage1_kernel<2><<<static_cast<unsigned>(n_blks), 128, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, V_local, v0, K, blk_val_scratch, blk_idx_scratch);
    } else {
      static std::array<uint8_t, 16> p8arg_r32_carve{};
      fitq1_ensure_carveout_100(m5_fitq1_plain8_imma_r32_lm_argmax_stage1_kernel<4>, p8arg_r32_carve, s);
      m5_fitq1_plain8_imma_r32_lm_argmax_stage1_kernel<4><<<static_cast<unsigned>(n_blks), 128, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, V_local, v0, K, blk_val_scratch, blk_idx_scratch);
    }
    m5_fitq1_lm_argmax_stage2_kernel<<<static_cast<unsigned>(R), 256, 0, s>>>(
        blk_val_scratch, blk_idx_scratch, R, n_blks, max_val_out, argmax_out);
    return true;
  }
  if (V_local < 128 || (K & 63) != 0) return false;
  const int grid_m = (V_local + 127) >> 7;
  const int grid_n = (R + 127) >> 7;
  const unsigned nblks = static_cast<unsigned>(grid_m * grid_n);
  m5_fitq1_plain8_imma_lm_argmax_stage1_kernel<<<nblks, 256, 0, s>>>(
      u8_w, s_row, x_i8, x_scale, x_sum, R, V_local, v0, K, blk_val_scratch, blk_idx_scratch);
  m5_fitq1_lm_argmax_stage2_kernel<<<static_cast<unsigned>(R), 256, 0, s>>>(
      blk_val_scratch, blk_idx_scratch, R, grid_m, max_val_out, argmax_out);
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
  const dim3 grid4(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>(ng_max));
  const bool use_imma = fitq1_device_sm80_ok() && !exact_mode && !det_mode && !decode_fast && ((K & 31) == 0);
  if (use_imma && (M & 127) == 0 && ((reinterpret_cast<uintptr_t>(z_i8) & 15u) == 0u)) {
    const int base_ctas = (M >> 7) * ng_max;
    const int n_splits = (!d_counts && base_ctas < 128 && cells_max >= ng_max * 128)
                             ? std::min({4, std::max(1, cells_max / (ng_max * 64)), (128 + base_ctas - 1) / std::max(1, base_ctas)})
                             : 1;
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
  const dim3 grid4(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>(ng_max));
  const bool use_imma = fitq1_device_sm80_ok() && !exact_mode && !det_mode && !decode_fast && ((K & 31) == 0);
  if (use_imma && (M & 127) == 0 && ((reinterpret_cast<uintptr_t>(h_i8) & 15u) == 0u)) {
    const int base_ctas = (M >> 7) * ng_max;
    const int n_splits = (!d_counts && base_ctas < 128 && cells_max >= ng_max * 128)
                             ? std::min({4, std::max(1, cells_max / (ng_max * 64)), (128 + base_ctas - 1) / std::max(1, base_ctas)})
                             : 1;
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

__global__ void k_fitq1_reduce_cells_kcheck(const float* __restrict__ cell_out,
                                            const int32_t* __restrict__ cell_row,
                                            int n_cells, int R, int D,
                                            float* __restrict__ z_out,
                                            const int32_t* __restrict__ cell_order) {
  const int r = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (r >= R || d >= D) return;
  float acc = 0.0f;
  for (int i = 0; i < n_cells; ++i) {
    const int c = cell_order ? cell_order[i] : i;
    if (cell_row[c] == r) {
      acc += cell_out[static_cast<int64_t>(c) * D + d];
    }
  }
  z_out[static_cast<int64_t>(r) * D + d] = acc;
}

void fitq1_reduce_cells_kcheck(const float* cell_out, const int32_t* cell_row,
                               int n_cells, int R, int D, float* z_out,
                               cudaStream_t s, const int32_t* cell_order = nullptr) {
  if (R <= 0 || D <= 0) return;
  const dim3 grid(static_cast<unsigned>((D + 255) / 256), static_cast<unsigned>(R));
  k_fitq1_reduce_cells_kcheck<<<grid, 256, 0, s>>>(cell_out, cell_row, n_cells, R, D, z_out, cell_order);
}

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

  const int R_max = 64;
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
  // Precompute CPU A8 reference matching FORMAT.md 짠9.2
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

    for (int test_r : {1, 3, 16, 17, 64}) {
      if (ci != kCodeT3P5 && ci != kCodeT4 && (test_r == 1 || test_r == 16 || test_r == 64)) continue;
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

      // Compare against CPU A8 integer formula (짠9.3)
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

    // Verify Plain8 R=15/16 (plain8_imma_r32_kernel<2>) and R=17 (plain8_imma_r32_kernel<4>) vs CPU!
    for (int R_r32 : {15, 16}) {
      launch_m5_fitq1_rot_a8(d_x, d_sin, R_r32, K, rot_in, false, 0.0f, d_xi8, d_xs, d_xsum, d_xrot, nullptr);
      launch_m5_fitq1_plain8_linear(d_u8, d_srow, d_sout, rot_out, d_xi8, d_xs, d_xsum, nullptr,
                                    R_r32, M, K, M, false, false, false, d_y, d_ytmp, nullptr);
      VX_CK(cudaDeviceSynchronize());
      std::vector<float> h_yr(static_cast<size_t>(R_r32) * M);
      VX_CK(cudaMemcpy(h_yr.data(), d_y, h_yr.size() * 4, cudaMemcpyDeviceToHost));
      double err_r = 0.0;
      for (size_t i = 0; i < h_yr.size(); ++i) {
        err_r = std::max(err_r, std::fabs(static_cast<double>(h_yr[i]) - static_cast<double>(y_p8_ref[i])));
      }
      const bool ok_r = (err_r < 5e-3);
      if (!ok_r) ++fails;
      std::printf("  fitq1 plain8 R=%2d (IMMA-r32): err=%.3e [%s]\n", R_r32, err_r, ok_r ? "PASS" : "FAIL");
    }

    // Fused LM argmax (rot_out=1) check across all 3 zero-spill template specializations (R=1, 4, 9)
    float *d_bv = nullptr, *d_mv = nullptr;
    int32_t *d_bi = nullptr, *d_mi = nullptr;
    VX_CK_ALLOC(cudaMalloc(&d_bv, 16 * 1024 * 4));
    VX_CK_ALLOC(cudaMalloc(&d_bi, 16 * 1024 * 4));
    VX_CK_ALLOC(cudaMalloc(&d_mv, 16 * 4));
    VX_CK_ALLOC(cudaMalloc(&d_mi, 16 * 4));
    bool am_ok = true;
    for (int R_lm : {1, 4, 9}) {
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
    std::printf("  fitq1 plain8 R=17 (IMMA) + LM-argmax(R=1/4/9): err=%.3e argmax=%s [%s]\n",
                max_p8, am_ok ? "MATCH" : "MISMATCH", ok ? "PASS" : "FAIL");

    // Plain8 split2 exact match check (dp4a R=1/3/4, IMMA R=17, Tiled 64x128x32 R=37, cp.async 128x128x64 R=135)
    const int sp_m = 128;
    const int m2 = M - sp_m;
    float *d_p1 = nullptr, *d_p2 = nullptr;
    VX_CK_ALLOC(cudaMalloc(&d_p1, static_cast<size_t>(140 * sp_m) * sizeof(float)));
    VX_CK_ALLOC(cudaMalloc(&d_p2, static_cast<size_t>(140 * m2) * sizeof(float)));
    for (int R_sp : {1, 3, 4, 17}) {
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
        int bit_diffs = 0;
        for (int r = 0; r < R_sp; ++r) {
          for (int o = 0; o < sp_m; ++o) {
            const float a = h_full[r * M + o];
            const float b = h_p1[r * sp_m + o];
            sp_err = std::max(sp_err, std::fabs(double(a) - double(b)));
            if (std::memcmp(&a, &b, sizeof(float)) != 0) ++bit_diffs;
          }
          for (int o = 0; o < m2; ++o) {
            const float a = h_full[r * M + sp_m + o];
            const float b = h_p2[r * m2 + o];
            sp_err = std::max(sp_err, std::fabs(double(a) - double(b)));
            if (std::memcmp(&a, &b, sizeof(float)) != 0) ++bit_diffs;
          }
        }
        const bool ok_sp = (bit_diffs == 0);
        if (!ok_sp) ++fails;
        std::printf("  fitq1 plain8 split2 R=%2d (%s): max_diff=%.3e bit_diffs=%d [%s]\n",
                    R_sp, ex_m ? "exact" : "a8", sp_err, bit_diffs, ok_sp ? "PASS" : "FAIL");
      }
    }
    // Verify Tiled 64x128x32 IMMA (R=37) & 2-stage cp.async 128x128x64 IMMA (R=135) vs dp4a reference + split2!
    for (int R_ti : {37, 135}) {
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
      // det_mode=false -> tiled / cp.async IMMA; det_mode=true -> dp4a reference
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
                  (R_ti >= 64) ? "cpasync-128x128" : "tiled-64x128", R_ti, err_ref, bd_ref, bd_sp,
                  ok_ti ? "PASS" : "FAIL");
      cudaFree(d_x37); cudaFree(d_xi8_37); cudaFree(d_xs37); cudaFree(d_xsum37);
      cudaFree(d_y37_t); cudaFree(d_y37_ref); cudaFree(d_yt37);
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

  // 2c. Verify bit-exact GPU unpack (t6/t5 -> plain8) + scaled plain8 (R=1, 16, 16+add, 32, 135; rot_out=128; segs)
  if (!fitq1_device_sm80_ok()) {
    std::printf("  [SKIP] fitq1 unpack-t5/t6->plain8 tests (requires sm_80+, cc=%d.x)\n",
                fitq1_device_cc_major());
  } else {
    const int Mu = 512, Ku = 512, rot_u = 128;
    const int n_tiles_u = (Mu >> 4) * (Ku >> 4);
    for (uint8_t cu : {kCodeT5, kCodeT6}) {
      const int W = (cu == kCodeT5) ? 40 : 48;
      const int c256_u = (cu == kCodeT5) ? 29312 : 28800;
      const float unit_u = 0.0367f;
      std::vector<uint32_t> h_st(static_cast<size_t>(n_tiles_u) * W);
      for (uint32_t& w : h_st) w = next_u32(rng);
      std::vector<uint16_t> h_sru(static_cast<size_t>(Mu), 0x3C00u);
      std::vector<uint32_t> h_osu(static_cast<size_t>(Mu / 32));
      for (uint32_t& w : h_osu) w = next_u32(rng);

      uint32_t *d_st = nullptr, *d_osu = nullptr;
      uint16_t* d_sru = nullptr;
      uint8_t* d_u8u = nullptr;
      VX_CK_ALLOC(cudaMalloc(&d_st, h_st.size() * 4));
      VX_CK_ALLOC(cudaMalloc(&d_sru, h_sru.size() * 2));
      VX_CK_ALLOC(cudaMalloc(&d_osu, h_osu.size() * 4));
      VX_CK_ALLOC(cudaMalloc(&d_u8u, static_cast<size_t>(Mu) * Ku));
      VX_CK(cudaMemcpy(d_st, h_st.data(), h_st.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_sru, h_sru.data(), h_sru.size() * 2, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_osu, h_osu.data(), h_osu.size() * 4, cudaMemcpyHostToDevice));
      launch_m5_fitq1_unpack_to_u8(cu, d_st, Mu, Ku, d_u8u, nullptr);

      for (int Ru : {1, 16, 32, 135}) {
        std::vector<float> h_xu(static_cast<size_t>(Ru) * Ku);
        for (float& v : h_xu) v = (static_cast<float>(next_u32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
        float *d_xu = nullptr, *d_xsu = nullptr, *d_xru = nullptr, *d_yp = nullptr, *d_yu = nullptr, *d_yt = nullptr;
        int8_t* d_xiu = nullptr;
        int32_t* d_xsu_i = nullptr;
        VX_CK_ALLOC(cudaMalloc(&d_xu, h_xu.size() * 4));
        VX_CK_ALLOC(cudaMalloc(&d_xiu, h_xu.size()));
        VX_CK_ALLOC(cudaMalloc(&d_xsu, static_cast<size_t>(Ru) * 4));
        VX_CK_ALLOC(cudaMalloc(&d_xsu_i, static_cast<size_t>(Ru) * 4));
        VX_CK_ALLOC(cudaMalloc(&d_xru, h_xu.size() * 4));
        VX_CK_ALLOC(cudaMalloc(&d_yp, static_cast<size_t>(Ru) * Mu * 4));
        VX_CK_ALLOC(cudaMalloc(&d_yu, static_cast<size_t>(Ru) * Mu * 4));
        VX_CK_ALLOC(cudaMalloc(&d_yt, static_cast<size_t>(Ru) * Mu * 4));
        VX_CK(cudaMemcpy(d_xu, h_xu.data(), h_xu.size() * 4, cudaMemcpyHostToDevice));
        launch_m5_fitq1_rot_a8(d_xu, d_sin, Ru, Ku, 512, false, 0.0f, d_xiu, d_xsu, d_xsu_i, d_xru, nullptr);
        Fitq1OutSeg4 segp{}, segu{};
        segp.nseg = 2; segp.y[0] = d_yp; segp.end_row[0] = 256; segp.ldy[0] = 256;
        segp.y[1] = d_yp + static_cast<size_t>(Ru) * 256; segp.end_row[1] = Mu; segp.ldy[1] = 256;
        segu.nseg = 2; segu.y[0] = d_yu; segu.end_row[0] = 256; segu.ldy[0] = 256;
        segu.y[1] = d_yu + static_cast<size_t>(Ru) * 256; segu.end_row[1] = Mu; segu.ldy[1] = 256;
        launch_m5_fitq1_packed_linear_segs(cu, d_st, d_sru, d_osu, unit_u, c256_u, rot_u,
                                           d_xiu, d_xsu, d_xsu_i, nullptr, Ru, Mu, Ku, segp, false, false, false, nullptr, false);
        launch_m5_fitq1_plain8_scaled_linear_segs(d_u8u, d_sru, d_osu, unit_u, c256_u, rot_u,
                                                  d_xiu, d_xsu, d_xsu_i, Ru, Mu, Ku, segu, false, nullptr);
        VX_CK(cudaDeviceSynchronize());
        std::vector<float> h_p(static_cast<size_t>(Ru) * Mu), h_u(static_cast<size_t>(Ru) * Mu);
        VX_CK(cudaMemcpy(h_p.data(), d_yp, h_p.size() * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(h_u.data(), d_yu, h_u.size() * 4, cudaMemcpyDeviceToHost));
        double max_d = 0.0;
        int bdiff = 0;
        for (size_t i = 0; i < h_p.size(); ++i) {
          max_d = std::max(max_d, std::fabs(double(h_p[i]) - double(h_u[i])));
          uint32_t a, b;
          std::memcpy(&a, &h_p[i], 4);
          std::memcpy(&b, &h_u[i], 4);
          if (a != b) ++bdiff;
        }
        const bool ok_u = (max_d <= 1e-6);
        if (!ok_u) ++fails;
        std::printf("  fitq1 unpack-%s->plain8 R=%3d seg2+rot128: max_diff=%.3e bit_diffs=%d [%s]\n",
                    (cu == kCodeT5) ? "t5" : "t6", Ru, max_d, bdiff, ok_u ? "PASS" : "FAIL");
        if (Ru == 16 && cu == kCodeT6) {
          std::vector<float> h_base(static_cast<size_t>(Ru) * Mu);
          for (float& v : h_base) v = (static_cast<float>(next_u32(rng) & 0xFFFFu) / 32768.0f - 1.0f);
          VX_CK(cudaMemcpy(d_yp, h_base.data(), h_base.size() * 4, cudaMemcpyHostToDevice));
          VX_CK(cudaMemcpy(d_yu, h_base.data(), h_base.size() * 4, cudaMemcpyHostToDevice));
          launch_m5_fitq1_packed_linear(cu, d_st, d_sru, d_osu, unit_u, c256_u, rot_u,
                                        d_xiu, d_xsu, d_xsu_i, nullptr, Ru, Mu, Ku, Mu, true, false, false, d_yp, d_yt, nullptr, false);
          launch_m5_fitq1_plain8_scaled_linear(d_u8u, d_sru, d_osu, unit_u, c256_u, rot_u,
                                               d_xiu, d_xsu, d_xsu_i, Ru, Mu, Ku, Mu, true, d_yu, d_yt, nullptr);
          VX_CK(cudaDeviceSynchronize());
          VX_CK(cudaMemcpy(h_p.data(), d_yp, h_p.size() * 4, cudaMemcpyDeviceToHost));
          VX_CK(cudaMemcpy(h_u.data(), d_yu, h_u.size() * 4, cudaMemcpyDeviceToHost));
          double add_d = 0.0; int add_bd = 0;
          for (size_t i = 0; i < h_p.size(); ++i) {
            add_d = std::max(add_d, std::fabs(double(h_p[i]) - double(h_u[i])));
            uint32_t a, b; std::memcpy(&a, &h_p[i], 4); std::memcpy(&b, &h_u[i], 4);
            if (a != b) ++add_bd;
          }
          const bool ok_a = (add_d <= 1e-6);
          if (!ok_a) ++fails;
          std::printf("  fitq1 unpack-t6->plain8 R= 16 add+rot128: max_diff=%.3e bit_diffs=%d [%s]\n",
                      add_d, add_bd, ok_a ? "PASS" : "FAIL");
        }
        cudaFree(d_xu); cudaFree(d_xiu); cudaFree(d_xsu); cudaFree(d_xsu_i); cudaFree(d_xru);
        cudaFree(d_yp); cudaFree(d_yu); cudaFree(d_yt);
      }
      cudaFree(d_st); cudaFree(d_sru); cudaFree(d_osu); cudaFree(d_u8u);
    }
  }

  // 2b. Verify Fused GLU + FWHT-512 + A8 (`launch_m5_fitq1_glu_rot_a8`) at K=512 (reg) and K=6656 (SMEM opt-in) vs CPU!
  {
    for (int K_g : {512, 6656}) {
      for (bool is_geglu : {false, true}) {
        const int R_g = 4;
        std::vector<float> h_gate(static_cast<size_t>(R_g) * K_g);
        std::vector<float> h_up(static_cast<size_t>(R_g) * K_g);
        std::vector<uint32_t> h_gsin(static_cast<size_t>(K_g / 32));
        for (float& v : h_gate) v = (static_cast<float>(next_u32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 2.0f;
        for (float& v : h_up) v = (static_cast<float>(next_u32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 2.0f;
        for (uint32_t& w : h_gsin) w = next_u32(rng);

        float *d_g = nullptr, *d_u = nullptr, *d_gsc = nullptr;
        uint32_t* d_gsi = nullptr;
        int8_t* d_gi8 = nullptr;
        int32_t* d_gsu = nullptr;
        VX_CK_ALLOC(cudaMalloc(&d_g, h_gate.size() * 4));
        VX_CK_ALLOC(cudaMalloc(&d_u, h_up.size() * 4));
        VX_CK_ALLOC(cudaMalloc(&d_gsi, h_gsin.size() * 4));
        VX_CK_ALLOC(cudaMalloc(&d_gi8, h_gate.size()));
        VX_CK_ALLOC(cudaMalloc(&d_gsc, static_cast<size_t>(R_g) * 4));
        VX_CK_ALLOC(cudaMalloc(&d_gsu, static_cast<size_t>(R_g) * 4));
        VX_CK(cudaMemcpy(d_g, h_gate.data(), h_gate.size() * 4, cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(d_u, h_up.data(), h_up.size() * 4, cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(d_gsi, h_gsin.data(), h_gsin.size() * 4, cudaMemcpyHostToDevice));

        launch_m5_fitq1_glu_rot_a8(d_g, d_u, d_gsi, R_g, K_g, 512, is_geglu, d_gi8, d_gsc, d_gsu, d_u, nullptr);
        VX_CK(cudaDeviceSynchronize());

        std::vector<int8_t> h_gi8(h_gate.size());
        std::vector<float> h_gsc(static_cast<size_t>(R_g));
        std::vector<int32_t> h_gsu(static_cast<size_t>(R_g));
        VX_CK(cudaMemcpy(h_gi8.data(), d_gi8, h_gi8.size(), cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(h_gsc.data(), d_gsc, h_gsc.size() * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(h_gsu.data(), d_gsu, h_gsu.size() * 4, cudaMemcpyDeviceToHost));

        std::vector<float> h_glu(h_gate.size());
        for (size_t i = 0; i < h_gate.size(); ++i) {
          const float gv = h_gate[i], uv = h_up[i];
          if (is_geglu) {
            const float inner = 0.7978845608028654f * (gv + 0.044715f * gv * gv * gv);
            h_glu[i] = (0.5f * gv * (1.0f + std::tanh(inner))) * uv;
          } else {
            h_glu[i] = (gv / (1.0f + std::exp(-gv))) * uv;
          }
        }
        const auto h_grot = cpu_rot_x(h_glu, R_g, K_g, h_gsin, 512);
        double max_dq_err = 0.0;
        bool sum_ok = true;
        for (int r = 0; r < R_g; ++r) {
          int32_t s_chk = 0;
          for (int c = 0; c < K_g; ++c) {
            const int q = static_cast<int>(h_gi8[static_cast<size_t>(r) * K_g + c]);
            s_chk += q;
            const double dq = static_cast<double>(q) * static_cast<double>(h_gsc[r]);
            max_dq_err = std::max(max_dq_err, std::fabs(dq - static_cast<double>(h_grot[static_cast<size_t>(r) * K_g + c])));
          }
          if (s_chk != h_gsu[r]) sum_ok = false;
        }
        const bool ok_glu = sum_ok && (max_dq_err < 0.15);
        if (!ok_glu) ++fails;
        std::printf("  fitq1 glu_rot512_a8 K=%4d (%s): dq_err=%.3e sum=%s [%s]\n",
                    K_g, is_geglu ? "GeGLU" : "SwiGLU", max_dq_err, sum_ok ? "MATCH" : "MISMATCH",
                    ok_glu ? "PASS" : "FAIL");
        cudaFree(d_g); cudaFree(d_u); cudaFree(d_gsi);
        cudaFree(d_gi8); cudaFree(d_gsc); cudaFree(d_gsu);
      }
    }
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
    std::vector<dense_fitq1_cpu::HostExpertDesc> c_exp(static_cast<size_t>(ne));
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
      dense_fitq1_cpu::BatchJob cj{};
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
      const auto isa = dense_fitq1_cpu::select_cpu_isa();
      dense_fitq1_cpu::run_batch_sync(cj, isa, 4);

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
      dense_fitq1_cpu::run_batch_sync(cj, isa, 4);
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
        fitq1_reduce_cells_kcheck(d_gcell, d_cr, nc, rt, D_m, d_zout, nullptr);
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
            std::vector<dense_fitq1_cpu::HostExpertDesc> sc_ex;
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
            dense_fitq1_cpu::BatchJob scj = cj;
            scj.experts = sc_ex.data();
            scj.n_experts = static_cast<int>(sc_ex.size());
            scj.starts = sc_st.data();
            scj.cell_row = sc_cr.data();
            scj.cell_w = sc_cw.data();
            scj.n_cells = static_cast<int>(sc_cr.size());
            scj.z_out = nullptr;
            scj.cell_out = h_scell.data();
            dense_fitq1_cpu::run_batch_sync(scj, isa, 4);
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
          fitq1_reduce_cells_kcheck(d_gcell, d_cr, off, rt, D_m, d_zout, nullptr, d_ord);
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
                  dense_fitq1_cpu::cpu_isa_name(isa), rt, max_gc, cell_bdiff, split_bdiff, ok_gc ? "PASS" : "FAIL");
    }

    cudaFree(d_xm); cudaFree(d_xrotm); cudaFree(d_xi8m); cudaFree(d_xsm); cudaFree(d_xsumm);

    for (auto& b : eb) {
      cudaFree(b.d_ust); cudaFree(b.d_dst); cudaFree(b.d_usr); cudaFree(b.d_dsr);
      cudaFree(b.d_uso); cudaFree(b.d_dso); cudaFree(b.d_dsi);
    }
    cudaFree(d_gup); cudaFree(d_gdn); cudaFree(d_st); cudaFree(d_cr); cudaFree(d_cw);
    cudaFree(d_eh); cudaFree(d_ei8); cudaFree(d_esc); cudaFree(d_esum); cudaFree(d_ctmp); cudaFree(d_zout);
  }

  // Round-2 synthetic verification:
  //   (a) Fast 1-barrier FWHT-4096 rot_a8 (K=4096, b=4096) vs CPU fwht_rows_f64
  //   (b) Packed 128x128 Prefill + 128x16 SpecDecode (with gz>1 Split-K) + 4-Segment QKVG + Branchless t5!
  {
    const int K4 = 4096, R4 = 4;
    std::vector<float> hx4(static_cast<size_t>(R4) * K4);
    for (float& v : hx4) v = (static_cast<float>(next_u32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 1.3f;
    std::vector<uint32_t> hsi4(static_cast<size_t>(K4 / 32));
    for (auto& w : hsi4) w = next_u32(rng);
    float *dx4 = nullptr, *dxs4 = nullptr;
    uint32_t* dsi4 = nullptr;
    int8_t* di84 = nullptr;
    int32_t* dsu4 = nullptr;
    VX_CK_ALLOC(cudaMalloc(&dx4, hx4.size() * 4));
    VX_CK_ALLOC(cudaMalloc(&dsi4, hsi4.size() * 4));
    VX_CK_ALLOC(cudaMalloc(&di84, hx4.size()));
    VX_CK_ALLOC(cudaMalloc(&dxs4, static_cast<size_t>(R4) * 4));
    VX_CK_ALLOC(cudaMalloc(&dsu4, static_cast<size_t>(R4) * 4));
    VX_CK(cudaMemcpy(dx4, hx4.data(), hx4.size() * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(dsi4, hsi4.data(), hsi4.size() * 4, cudaMemcpyHostToDevice));
    launch_m5_fitq1_rot_a8(dx4, dsi4, R4, K4, 4096, false, 0.0f, di84, dxs4, dsu4, nullptr, nullptr);
    VX_CK(cudaDeviceSynchronize());
    std::vector<int8_t> hi84(hx4.size());
    std::vector<float> hxs4(static_cast<size_t>(R4));
    std::vector<int32_t> hsu4(static_cast<size_t>(R4));
    VX_CK(cudaMemcpy(hi84.data(), di84, hi84.size(), cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(hxs4.data(), dxs4, hxs4.size() * 4, cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(hsu4.data(), dsu4, hsu4.size() * 4, cudaMemcpyDeviceToHost));
    const auto xr4 = cpu_rot_x(hx4, R4, K4, hsi4, 4096);
    int max_qd = 0;
    int32_t max_sd = 0;
    for (int r = 0; r < R4; ++r) {
      float am = 1e-8f;
      for (int c = 0; c < K4; ++c) am = std::max(am, std::fabs(xr4[static_cast<size_t>(r) * K4 + c]));
      const float inv = 127.0f / am;
      int32_t sm_ref = 0;
      for (int c = 0; c < K4; ++c) {
        const int q = std::clamp(static_cast<int>(std::nearbyint(xr4[static_cast<size_t>(r) * K4 + c] * inv)), -127, 127);
        sm_ref += q;
        max_qd = std::max(max_qd, std::abs(static_cast<int>(hi84[static_cast<size_t>(r) * K4 + c]) - q));
      }
      max_sd = std::max(max_sd, std::abs(hsu4[static_cast<size_t>(r)] - sm_ref));
    }
    const bool ok4 = (max_qd <= 1) && (max_sd <= 2);
    if (!ok4) ++fails;
    std::printf("  fitq1 rot4096_a8 K=4096 b=4096: max_qdiff=%d sum_diff=%d [%s]\n", max_qd, max_sd, ok4 ? "PASS" : "FAIL");
    cudaFree(dx4); cudaFree(dsi4); cudaFree(di84); cudaFree(dxs4); cudaFree(dsu4);
  }

  {
    // Verify 128x128 Prefill (R=135), 128x16 Split-K SpecDecode (R=16, 17), and 4-seg QKVG on BOTH t4 & t5!
    const int M_big = 6656;  // 52 * 128 -> triggers 128x16 Split-K & 128x128 Prefill on 28..108 SM GPUs!
    const int K_big = 512;
    const int R_big = 135;
    std::vector<int8_t> hxi(static_cast<size_t>(R_big) * K_big);
    std::vector<float> hxs(static_cast<size_t>(R_big));
    std::vector<int32_t> hxu(static_cast<size_t>(R_big), 0);
    for (int r = 0; r < R_big; ++r) {
      hxs[static_cast<size_t>(r)] = 0.01f + 0.001f * static_cast<float>(r % 7);
      int32_t s_a = 0;
      for (int c = 0; c < K_big; ++c) {
        const int8_t q = static_cast<int8_t>(static_cast<int>(next_u32(rng) % 255u) - 127);
        hxi[static_cast<size_t>(r) * K_big + c] = q;
        s_a += q;
      }
      hxu[static_cast<size_t>(r)] = s_a;
    }
    int8_t* dxi = nullptr;
    float *dxs = nullptr, *dy_ref = nullptr, *dy_s0 = nullptr, *dy_s1 = nullptr, *dy_s2 = nullptr, *dy_s3 = nullptr;
    int32_t* dxu = nullptr;
    uint16_t* dsr = nullptr;
    uint32_t* dos = nullptr;
    const int s0 = 2048, s1 = 256, s2 = 256, s3 = M_big - s0 - s1 - s2;
    VX_CK_ALLOC(cudaMalloc(&dxi, hxi.size()));
    VX_CK_ALLOC(cudaMalloc(&dxs, hxs.size() * 4));
    VX_CK_ALLOC(cudaMalloc(&dxu, hxu.size() * 4));
    VX_CK_ALLOC(cudaMalloc(&dsr, static_cast<size_t>(M_big) * 2));
    VX_CK_ALLOC(cudaMalloc(&dos, static_cast<size_t>(M_big / 32) * 4));
    VX_CK_ALLOC(cudaMalloc(&dy_ref, static_cast<size_t>(R_big) * M_big * 4));
    VX_CK_ALLOC(cudaMalloc(&dy_s0, static_cast<size_t>(R_big) * s0 * 4));
    VX_CK_ALLOC(cudaMalloc(&dy_s1, static_cast<size_t>(R_big) * s1 * 4));
    VX_CK_ALLOC(cudaMalloc(&dy_s2, static_cast<size_t>(R_big) * s2 * 4));
    VX_CK_ALLOC(cudaMalloc(&dy_s3, static_cast<size_t>(R_big) * s3 * 4));
    VX_CK(cudaMemcpy(dxi, hxi.data(), hxi.size(), cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(dxs, hxs.data(), hxs.size() * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(dxu, hxu.data(), hxu.size() * 4, cudaMemcpyHostToDevice));
    std::vector<uint16_t> hsr(static_cast<size_t>(M_big));
    for (int i = 0; i < M_big; ++i) hsr[static_cast<size_t>(i)] = f32_to_f16(0.2f + 0.01f * static_cast<float>(i % 13));
    std::vector<uint32_t> hos(static_cast<size_t>(M_big / 32));
    for (auto& w : hos) w = next_u32(rng);
    VX_CK(cudaMemcpy(dsr, hsr.data(), hsr.size() * 2, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(dos, hos.data(), hos.size() * 4, cudaMemcpyHostToDevice));

    for (uint8_t ci : {static_cast<uint8_t>(kCodeT3), static_cast<uint8_t>(kCodeT4), static_cast<uint8_t>(kCodeT5), static_cast<uint8_t>(kCodeT6)}) {
      const auto* cs = vx::fitq::code_spec(static_cast<vx::fitq::CodeType>(ci));
      std::vector<uint32_t> hst(static_cast<size_t>((M_big / 16) * (K_big / 16) * cs->W));
      for (auto& w : hst) w = next_u32(rng);
      uint32_t* dst = nullptr;
      VX_CK_ALLOC(cudaMalloc(&dst, hst.size() * 4));
      VX_CK(cudaMemcpy(dst, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice));

      Fitq1OutSeg4 seg4{};
      seg4.y[0] = dy_s0; seg4.end_row[0] = s0;           seg4.ldy[0] = s0;
      seg4.y[1] = dy_s1; seg4.end_row[1] = s0 + s1;      seg4.ldy[1] = s1;
      seg4.y[2] = dy_s2; seg4.end_row[2] = s0 + s1 + s2; seg4.ldy[2] = s2;
      seg4.y[3] = dy_s3; seg4.end_row[3] = M_big;        seg4.ldy[3] = s3;
      seg4.nseg = 4;

      // Reference via det_mode=true (dp4a_ks + inv_rot128) vs dp4a_128 (R=1/3/5) & IMMA 128x16(Split-K)/128x128 + seg4!
      for (int rt : {1, 3, 5, 16, 17, 135}) {
        if (ci == kCodeT3 && rt > 5) continue;
        launch_m5_fitq1_packed_linear(ci, dst, dsr, dos, 0.02f, cs->c256, 128,
                                      dxi, dxs, dxu, nullptr, rt, M_big, K_big, M_big, false, false, /*det=*/true,
                                      dy_ref, nullptr, nullptr);
        launch_m5_fitq1_packed_linear_segs(ci, dst, dsr, dos, 0.02f, cs->c256, 128,
                                           dxi, dxs, dxu, nullptr, rt, M_big, K_big, seg4, false, false, /*det=*/false,
                                           nullptr);
        VX_CK(cudaDeviceSynchronize());
        std::vector<float> href(static_cast<size_t>(rt) * M_big);
        std::vector<float> h0(static_cast<size_t>(rt) * s0), h1(static_cast<size_t>(rt) * s1);
        std::vector<float> h2(static_cast<size_t>(rt) * s2), h3(static_cast<size_t>(rt) * s3);
        VX_CK(cudaMemcpy(href.data(), dy_ref, href.size() * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(h0.data(), dy_s0, h0.size() * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(h1.data(), dy_s1, h1.size() * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(h2.data(), dy_s2, h2.size() * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(h3.data(), dy_s3, h3.size() * 4, cudaMemcpyDeviceToHost));
        double md = 0.0;
        for (int r = 0; r < rt; ++r) {
          for (int c = 0; c < s0; ++c) md = std::max(md, std::fabs(static_cast<double>(href[static_cast<size_t>(r) * M_big + c] - h0[static_cast<size_t>(r) * s0 + c])));
          for (int c = 0; c < s1; ++c) md = std::max(md, std::fabs(static_cast<double>(href[static_cast<size_t>(r) * M_big + s0 + c] - h1[static_cast<size_t>(r) * s1 + c])));
          for (int c = 0; c < s2; ++c) md = std::max(md, std::fabs(static_cast<double>(href[static_cast<size_t>(r) * M_big + s0 + s1 + c] - h2[static_cast<size_t>(r) * s2 + c])));
          for (int c = 0; c < s3; ++c) md = std::max(md, std::fabs(static_cast<double>(href[static_cast<size_t>(r) * M_big + s0 + s1 + s2 + c] - h3[static_cast<size_t>(r) * s3 + c])));
        }
        const bool ok_s = (md < 1e-4);
        if (!ok_s) ++fails;
        std::printf("  fitq1 %-4s seg4+%s M=%d R=%3d: max_diff=%.3e [%s]\n",
                    cs->name, (rt <= 7) ? "dp4a_128" : "128x{16,128}", M_big, rt, md, ok_s ? "PASS" : "FAIL");
      }

      // Verify fused `add_to_y=true` + `rot_out=128` on `dp4a_128` (`R=1` & `R=3`, Split-K) vs `det_mode=true`!
      if (ci == kCodeT4 || ci == kCodeT5) {
        for (int rt : {1, 3}) {
          std::vector<float> h_init(static_cast<size_t>(rt) * M_big);
          for (size_t i = 0; i < h_init.size(); ++i) h_init[i] = -0.35f + 0.001f * static_cast<float>(i % 701);
          float *dy_add_fast = nullptr, *dy_add_tmp = nullptr;
          VX_CK_ALLOC(cudaMalloc(&dy_add_fast, h_init.size() * 4));
          VX_CK_ALLOC(cudaMalloc(&dy_add_tmp, h_init.size() * 4));
          VX_CK(cudaMemcpy(dy_ref, h_init.data(), h_init.size() * 4, cudaMemcpyHostToDevice));
          VX_CK(cudaMemcpy(dy_add_fast, h_init.data(), h_init.size() * 4, cudaMemcpyHostToDevice));
          launch_m5_fitq1_packed_linear(ci, dst, dsr, dos, 0.02f, cs->c256, 128,
                                        dxi, dxs, dxu, nullptr, rt, M_big, K_big, M_big, /*add=*/true, false, /*det=*/true,
                                        dy_ref, dy_add_tmp, nullptr);
          launch_m5_fitq1_packed_linear(ci, dst, dsr, dos, 0.02f, cs->c256, 128,
                                        dxi, dxs, dxu, nullptr, rt, M_big, K_big, M_big, /*add=*/true, false, /*det=*/false,
                                        dy_add_fast, dy_add_tmp, nullptr);
          VX_CK(cudaDeviceSynchronize());
          std::vector<float> h_ref_a(h_init.size()), h_fast_a(h_init.size());
          VX_CK(cudaMemcpy(h_ref_a.data(), dy_ref, h_init.size() * 4, cudaMemcpyDeviceToHost));
          VX_CK(cudaMemcpy(h_fast_a.data(), dy_add_fast, h_init.size() * 4, cudaMemcpyDeviceToHost));
          double md_a = 0.0;
          for (size_t i = 0; i < h_init.size(); ++i) {
            md_a = std::max(md_a, std::fabs(static_cast<double>(h_ref_a[i] - h_fast_a[i])));
          }
          const bool ok_a = (md_a < 1e-4);
          if (!ok_a) ++fails;
          std::printf("  fitq1 %-4s dp4a_128 add_to_y+rot128 M=%d R=%d: max_diff=%.3e [%s]\n",
                      cs->name, M_big, rt, md_a, ok_a ? "PASS" : "FAIL");
          cudaFree(dy_add_fast);
          cudaFree(dy_add_tmp);
        }
      }
      cudaFree(dst);
    }
    cudaFree(dxi); cudaFree(dxs); cudaFree(dxu); cudaFree(dsr); cudaFree(dos);
    cudaFree(dy_ref); cudaFree(dy_s0); cudaFree(dy_s1); cudaFree(dy_s2); cudaFree(dy_s3);
  }

  // Round-3 synthetic check: 512-thread FWHT-512 rot_a8 (`K=6656, b=512, R=1, 4`) vs CPU!
  {
    const int K6 = 6656, R6 = 4;
    std::vector<float> hx6(static_cast<size_t>(R6) * K6);
    for (float& v : hx6) v = (static_cast<float>(next_u32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 1.4f;
    std::vector<uint32_t> hsi6(static_cast<size_t>(K6 / 32));
    for (auto& w : hsi6) w = next_u32(rng);
    float *dx6 = nullptr, *dxs6 = nullptr, *dtmp6 = nullptr;
    uint32_t* dsi6 = nullptr;
    int8_t* di86 = nullptr;
    int32_t* dsu6 = nullptr;
    VX_CK_ALLOC(cudaMalloc(&dx6, hx6.size() * 4));
    VX_CK_ALLOC(cudaMalloc(&dtmp6, hx6.size() * 4));
    VX_CK_ALLOC(cudaMalloc(&dsi6, hsi6.size() * 4));
    VX_CK_ALLOC(cudaMalloc(&di86, hx6.size()));
    VX_CK_ALLOC(cudaMalloc(&dxs6, static_cast<size_t>(R6) * 4));
    VX_CK_ALLOC(cudaMalloc(&dsu6, static_cast<size_t>(R6) * 4));
    VX_CK(cudaMemcpy(dx6, hx6.data(), hx6.size() * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(dsi6, hsi6.data(), hsi6.size() * 4, cudaMemcpyHostToDevice));
    launch_m5_fitq1_rot_a8(dx6, dsi6, R6, K6, 512, false, 0.0f, di86, dxs6, dsu6, dtmp6, nullptr);
    VX_CK(cudaDeviceSynchronize());
    std::vector<int8_t> hi86(hx6.size());
    std::vector<int32_t> hsu6(static_cast<size_t>(R6));
    VX_CK(cudaMemcpy(hi86.data(), di86, hi86.size(), cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(hsu6.data(), dsu6, hsu6.size() * 4, cudaMemcpyDeviceToHost));
    const auto xr6 = cpu_rot_x(hx6, R6, K6, hsi6, 512);
    int max_qd6 = 0;
    int32_t max_sd6 = 0;
    for (int r = 0; r < R6; ++r) {
      float am = 1e-8f;
      for (int c = 0; c < K6; ++c) am = std::max(am, std::fabs(xr6[static_cast<size_t>(r) * K6 + c]));
      const float inv = 127.0f / am;
      int32_t sm_ref = 0;
      for (int c = 0; c < K6; ++c) {
        const int q = std::clamp(static_cast<int>(std::nearbyint(xr6[static_cast<size_t>(r) * K6 + c] * inv)), -127, 127);
        sm_ref += q;
        max_qd6 = std::max(max_qd6, std::abs(static_cast<int>(hi86[static_cast<size_t>(r) * K6 + c]) - q));
      }
      max_sd6 = std::max(max_sd6, std::abs(hsu6[static_cast<size_t>(r)] - sm_ref));
    }
    const bool ok6 = (max_qd6 <= 1) && (max_sd6 <= 3);
    if (!ok6) ++fails;
    std::printf("  fitq1 rot512_a8_512t K=6656 b=512 R=4: max_qdiff=%d sum_diff=%d [%s]\n", max_qd6, max_sd6, ok6 ? "PASS" : "FAIL");

    // Round-4 synthetic check: fused zero-SMEM RMSNorm + rot512_a8 (`K=6656, b=512, R=4`) & SigmoidGate + rot_a8 (`K=4096 b=4096` & `K=6656 b=512`)!
    std::vector<float> hnw(K6), hg6(hx6.size());
    for (float& w : hnw) w = 0.5f + static_cast<float>(next_u32(rng) & 0xFFFFu) / 65536.0f;
    for (float& g : hg6) g = (static_cast<float>(next_u32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 2.0f;
    float *dnw = nullptr, *dg6 = nullptr;
    VX_CK_ALLOC(cudaMalloc(&dnw, hnw.size() * 4));
    VX_CK_ALLOC(cudaMalloc(&dg6, hg6.size() * 4));
    VX_CK(cudaMemcpy(dnw, hnw.data(), hnw.size() * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(dg6, hg6.data(), hg6.size() * 4, cudaMemcpyHostToDevice));

    // (a) Fused RMSNorm + rot512_a8
    const float eps_t = 1e-6f;
    const bool ran_nr = launch_m5_fitq1_rmsnorm_rot_a8(
        dx6, dnw, eps_t, false, dsi6, R6, K6, 512, di86, dxs6, dsu6, nullptr, nullptr);
    VX_CK(cudaDeviceSynchronize());
    VX_CK(cudaMemcpy(hi86.data(), di86, hi86.size(), cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(hsu6.data(), dsu6, hsu6.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<float> hxn(hx6.size());
    for (int r = 0; r < R6; ++r) {
      double sq = 0.0;
      for (int c = 0; c < K6; ++c) {
        const double v = hx6[static_cast<size_t>(r) * K6 + c];
        sq += v * v;
      }
      const float inv_r = 1.0f / std::sqrt(static_cast<float>(sq / K6) + eps_t);
      for (int c = 0; c < K6; ++c) hxn[static_cast<size_t>(r) * K6 + c] = hx6[static_cast<size_t>(r) * K6 + c] * inv_r * hnw[c];
    }
    const auto xnr = cpu_rot_x(hxn, R6, K6, hsi6, 512);
    int mq_nr = 0;
    int32_t ms_nr = 0;
    for (int r = 0; r < R6; ++r) {
      float am = 1e-8f;
      for (int c = 0; c < K6; ++c) am = std::max(am, std::fabs(xnr[static_cast<size_t>(r) * K6 + c]));
      const float inv = 127.0f / am;
      int32_t sm_ref = 0;
      for (int c = 0; c < K6; ++c) {
        const int q = std::clamp(static_cast<int>(std::nearbyint(xnr[static_cast<size_t>(r) * K6 + c] * inv)), -127, 127);
        sm_ref += q;
        mq_nr = std::max(mq_nr, std::abs(static_cast<int>(hi86[static_cast<size_t>(r) * K6 + c]) - q));
      }
      ms_nr = std::max(ms_nr, std::abs(hsu6[static_cast<size_t>(r)] - sm_ref));
    }
    const bool ok_nr = ran_nr && (mq_nr <= 1) && (ms_nr <= 4);
    if (!ok_nr) ++fails;
    std::printf("  fitq1 rmsnorm_rot512_a8 K=6656 b=512 R=4: max_qdiff=%d sum_diff=%d [%s]\n", mq_nr, ms_nr, ok_nr ? "PASS" : "FAIL");

    // (b) Fused SigmoidGate + rot4096_a8 (K=4096) & rot512_a8 (K=6656)
    const int K4 = 4096;
    const bool ran_sg4 = launch_m5_fitq1_sigmoid_gate_rot_a8(
        dx6, dg6, dsi6, R6, K4, 4096, di86, dxs6, dsu6, nullptr);
    VX_CK(cudaDeviceSynchronize());
    std::vector<int8_t> hi84(static_cast<size_t>(R6) * K4);
    VX_CK(cudaMemcpy(hi84.data(), di86, hi84.size(), cudaMemcpyDeviceToHost));
    VX_CK(cudaMemcpy(hsu6.data(), dsu6, hsu6.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<float> hsg4(static_cast<size_t>(R6) * K4);
    for (size_t i = 0; i < hsg4.size(); ++i) hsg4[i] = hx6[i] * (1.0f / (1.0f + std::exp(-hg6[i])));
    std::vector<uint32_t> hsi4(hsi6.begin(), hsi6.begin() + (K4 / 32));
    const auto xsg4 = cpu_rot_x(hsg4, R6, K4, hsi4, 4096);
    int mq_sg4 = 0;
    int32_t ms_sg4 = 0;
    for (int r = 0; r < R6; ++r) {
      float am = 1e-8f;
      for (int c = 0; c < K4; ++c) am = std::max(am, std::fabs(xsg4[static_cast<size_t>(r) * K4 + c]));
      const float inv = 127.0f / am;
      int32_t sm_ref = 0;
      for (int c = 0; c < K4; ++c) {
        const int q = std::clamp(static_cast<int>(std::nearbyint(xsg4[static_cast<size_t>(r) * K4 + c] * inv)), -127, 127);
        sm_ref += q;
        mq_sg4 = std::max(mq_sg4, std::abs(static_cast<int>(hi84[static_cast<size_t>(r) * K4 + c]) - q));
      }
      ms_sg4 = std::max(ms_sg4, std::abs(hsu6[static_cast<size_t>(r)] - sm_ref));
    }
    const bool ok_sg4 = ran_sg4 && (mq_sg4 <= 1) && (ms_sg4 <= 4);
    if (!ok_sg4) ++fails;
    std::printf("  fitq1 sigmoid_gate_rot4096_a8 K=4096 b=4096 R=4: max_qdiff=%d sum_diff=%d [%s]\n", mq_sg4, ms_sg4, ok_sg4 ? "PASS" : "FAIL");

    // (c) Fused 4-Norm PostNorm + Residual Update + Next RMSNorm + rot512_a8 (K=6656, R=4)
    {
      std::vector<float> hres(hx6), hpnw(K6);
      for (int c = 0; c < K6; ++c) hpnw[c] = 0.8f + 0.3f * std::sin(0.017f * c);
      float *dres = nullptr, *dpnw = nullptr;
      VX_CK(cudaMalloc(&dres, hres.size() * 4));
      VX_CK(cudaMalloc(&dpnw, hpnw.size() * 4));
      VX_CK(cudaMemcpy(dres, hres.data(), hres.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(dpnw, hpnw.data(), hpnw.size() * 4, cudaMemcpyHostToDevice));
      const bool ran_pn = launch_m5_fitq1_postnorm_res_rmsnorm_rot_a8(
          dres, dg6, nullptr, dpnw, nullptr, 1e-8f, dnw, eps_t, false, dsi6, R6, K6, 512,
          di86, dxs6, dsu6, nullptr);
      VX_CK(cudaDeviceSynchronize());
      std::vector<float> hres_got(hres.size());
      VX_CK(cudaMemcpy(hres_got.data(), dres, hres_got.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hi86.data(), di86, hi86.size(), cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hsu6.data(), dsu6, hsu6.size() * 4, cudaMemcpyDeviceToHost));
      std::vector<float> hres_ref(hres.size()), hxn2(hres.size());
      float max_res_err = 0.0f;
      for (int r = 0; r < R6; ++r) {
        double sqp = 0.0;
        for (int c = 0; c < K6; ++c) { const double v = hg6[static_cast<size_t>(r) * K6 + c]; sqp += v * v; }
        const float inv_p = 1.0f / std::sqrt(static_cast<float>(sqp / K6) + 1e-8f);
        double sqx = 0.0;
        for (int c = 0; c < K6; ++c) {
          const size_t idx = static_cast<size_t>(r) * K6 + c;
          const float xr = hres[idx] + hg6[idx] * (inv_p * hpnw[c]);
          hres_ref[idx] = xr;
          max_res_err = std::max(max_res_err, std::fabs(hres_got[idx] - xr));
          sqx += static_cast<double>(xr) * static_cast<double>(xr);
        }
        const float inv_x = 1.0f / std::sqrt(static_cast<float>(sqx / K6) + eps_t);
        for (int c = 0; c < K6; ++c) {
          const size_t idx = static_cast<size_t>(r) * K6 + c;
          hxn2[idx] = hres_ref[idx] * inv_x * hnw[c];
        }
      }
      const auto xpn = cpu_rot_x(hxn2, R6, K6, hsi6, 512);
      int mq_pn = 0;
      int32_t ms_pn = 0;
      for (int r = 0; r < R6; ++r) {
        float am = 1e-8f;
        for (int c = 0; c < K6; ++c) am = std::max(am, std::fabs(xpn[static_cast<size_t>(r) * K6 + c]));
        const float inv = 127.0f / am;
        int32_t sm_ref = 0;
        for (int c = 0; c < K6; ++c) {
          const int q = std::clamp(static_cast<int>(std::nearbyint(xpn[static_cast<size_t>(r) * K6 + c] * inv)), -127, 127);
          sm_ref += q;
          mq_pn = std::max(mq_pn, std::abs(static_cast<int>(hi86[static_cast<size_t>(r) * K6 + c]) - q));
        }
        ms_pn = std::max(ms_pn, std::abs(hsu6[static_cast<size_t>(r)] - sm_ref));
      }
      const bool ok_pn = ran_pn && (max_res_err < 1e-5f) && (mq_pn <= 1) && (ms_pn <= 4);
      if (!ok_pn) ++fails;
      std::printf("  fitq1 postnorm_res_rmsnorm_rot512_a8 K=6656 R=4: res_err=%.2e max_qdiff=%d sum_diff=%d [%s]\n",
                  max_res_err, mq_pn, ms_pn, ok_pn ? "PASS" : "FAIL");
      cudaFree(dres); cudaFree(dpnw);
    }

    // (d) Fused Split-KV FlashCombine (n_splits=8) + SigmoidGate + rot4096_a8 (K=4096, R=4)
    {
      const int n_sp = 8;
      const int n_qh = R6 * 32;
      std::vector<float> hpo(static_cast<size_t>(n_qh) * n_sp * 128);
      std::vector<float> hpm(static_cast<size_t>(n_qh) * n_sp);
      std::vector<float> hpl(static_cast<size_t>(n_qh) * n_sp);
      for (int qh = 0; qh < n_qh; ++qh) {
        for (int sp = 0; sp < n_sp; ++sp) {
          const size_t ml = static_cast<size_t>(qh) * n_sp + sp;
          const bool empty_sp = (sp >= 5);
          hpm[ml] = empty_sp ? -1e30f : (-2.0f + 0.7f * std::sin(0.31f * qh + 1.1f * sp));
          hpl[ml] = empty_sp ? 0.0f : (0.5f + 0.4f * std::cos(0.19f * qh + 0.7f * sp));
          for (int d = 0; d < 128; ++d) {
            hpo[ml * 128 + d] = empty_sp ? 0.0f : (0.3f * std::sin(0.05f * d + 0.23f * qh + 0.41f * sp));
          }
        }
      }
      float *dpo = nullptr, *dpm = nullptr, *dpl = nullptr;
      VX_CK(cudaMalloc(&dpo, hpo.size() * 4));
      VX_CK(cudaMalloc(&dpm, hpm.size() * 4));
      VX_CK(cudaMalloc(&dpl, hpl.size() * 4));
      VX_CK(cudaMemcpy(dpo, hpo.data(), hpo.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(dpm, hpm.data(), hpm.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(dpl, hpl.data(), hpl.size() * 4, cudaMemcpyHostToDevice));
      const bool ran_fc = launch_m5_fitq1_flash_combine_sigmoid_rot4096_a8(
          dpo, dpm, dpl, n_sp, dg6, dsi6, R6, K4, 4096, di86, dxs6, dsu6, nullptr);
      VX_CK(cudaDeviceSynchronize());
      VX_CK(cudaMemcpy(hi84.data(), di86, hi84.size(), cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hsu6.data(), dsu6, hsu6.size() * 4, cudaMemcpyDeviceToHost));
      std::vector<float> hfc_ref(static_cast<size_t>(R6) * K4, 0.0f);
      for (int r = 0; r < R6; ++r) {
        for (int h = 0; h < 32; ++h) {
          const int qh = r * 32 + h;
          float gm = -1e30f;
          for (int sp = 0; sp < n_sp; ++sp) if (hpl[qh * n_sp + sp] > 0.0f) gm = std::max(gm, hpm[qh * n_sp + sp]);
          float gs = 0.0f;
          float w[8] = {};
          for (int sp = 0; sp < n_sp; ++sp) {
            w[sp] = (hpl[qh * n_sp + sp] > 0.0f) ? std::exp(hpm[qh * n_sp + sp] - gm) : 0.0f;
            gs += hpl[qh * n_sp + sp] * w[sp];
          }
          const float inv_gs = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
          for (int d = 0; d < 128; ++d) {
            float acc = 0.0f;
            for (int sp = 0; sp < n_sp; ++sp) acc += hpo[(static_cast<size_t>(qh) * n_sp + sp) * 128 + d] * w[sp];
            const size_t idx = static_cast<size_t>(r) * K4 + h * 128 + d;
            hfc_ref[idx] = (acc * inv_gs) * (1.0f / (1.0f + std::exp(-hg6[idx])));
          }
        }
      }
      const auto xfc = cpu_rot_x(hfc_ref, R6, K4, hsi4, 4096);
      int mq_fc = 0;
      int32_t ms_fc = 0;
      for (int r = 0; r < R6; ++r) {
        float am = 1e-8f;
        for (int c = 0; c < K4; ++c) am = std::max(am, std::fabs(xfc[static_cast<size_t>(r) * K4 + c]));
        const float inv = 127.0f / am;
        int32_t sm_ref = 0;
        for (int c = 0; c < K4; ++c) {
          const int q = std::clamp(static_cast<int>(std::nearbyint(xfc[static_cast<size_t>(r) * K4 + c] * inv)), -127, 127);
          sm_ref += q;
          mq_fc = std::max(mq_fc, std::abs(static_cast<int>(hi84[static_cast<size_t>(r) * K4 + c]) - q));
        }
        ms_fc = std::max(ms_fc, std::abs(hsu6[static_cast<size_t>(r)] - sm_ref));
      }
      const bool ok_fc = ran_fc && (mq_fc <= 1) && (ms_fc <= 4);
      if (!ok_fc) ++fails;
      std::printf("  fitq1 flash_combine_sigmoid_rot4096_a8 K=4096 S=8 R=4: max_qdiff=%d sum_diff=%d [%s]\n",
                  mq_fc, ms_fc, ok_fc ? "PASS" : "FAIL");
      cudaFree(dpo); cudaFree(dpm); cudaFree(dpl);
    }

    cudaFree(dnw); cudaFree(dg6);
    cudaFree(dx6); cudaFree(dtmp6); cudaFree(dsi6); cudaFree(di86); cudaFree(dxs6); cudaFree(dsu6);
  }

  // Ampere sm_80/sm_86 Native INT4 Tensor Core (`mma.m16n8k64.s4.s4`, 128x128x128) Parity + TOP/s Audit!
  {
    const int M4 = 1024, K4 = 1024, R4 = 135;  // partial N-tile (128+7) + rot_out=128 + add_to_y + Split-K!
    std::vector<int8_t> hxi(static_cast<size_t>(R4) * K4);
    std::vector<float> hxs(static_cast<size_t>(R4));
    std::vector<int32_t> hxu(static_cast<size_t>(R4), 0);
    for (int r = 0; r < R4; ++r) {
      hxs[static_cast<size_t>(r)] = 0.015f + 0.0002f * static_cast<float>(r % 19);
      for (int c = 0; c < K4; ++c) {
        int v = static_cast<int>(next_u32(rng) & 63u) + static_cast<int>(next_u32(rng) & 63u) +
                static_cast<int>(next_u32(rng) & 63u) + static_cast<int>(next_u32(rng) & 63u) - 126;
        v = std::clamp(v, -127, 127);
        hxi[static_cast<size_t>(r) * K4 + c] = static_cast<int8_t>(v);
        hxu[static_cast<size_t>(r)] += v;
      }
    }
    std::vector<uint16_t> hsr(static_cast<size_t>(M4));
    for (int i = 0; i < M4; ++i) hsr[static_cast<size_t>(i)] = f32_to_f16(0.25f + 0.01f * static_cast<float>(i % 11));
    std::vector<uint32_t> hos(static_cast<size_t>(M4 / 32));
    for (auto& w : hos) w = next_u32(rng);

    int8_t* dxi = nullptr;
    float *dxs = nullptr, *dy_i8 = nullptr, *dy_i4 = nullptr, *dy_i4_add = nullptr;
    int32_t* dxu = nullptr;
    uint16_t* dsr = nullptr;
    uint32_t* dos = nullptr;
    VX_CK_ALLOC(cudaMalloc(&dxi, hxi.size()));
    VX_CK_ALLOC(cudaMalloc(&dxs, hxs.size() * 4));
    VX_CK_ALLOC(cudaMalloc(&dxu, hxu.size() * 4));
    VX_CK_ALLOC(cudaMalloc(&dsr, hsr.size() * 2));
    VX_CK_ALLOC(cudaMalloc(&dos, hos.size() * 4));
    VX_CK_ALLOC(cudaMalloc(&dy_i8, static_cast<size_t>(R4) * M4 * 4));
    VX_CK_ALLOC(cudaMalloc(&dy_i4, static_cast<size_t>(R4) * M4 * 4));
    VX_CK_ALLOC(cudaMalloc(&dy_i4_add, static_cast<size_t>(R4) * M4 * 4));
    VX_CK(cudaMemcpy(dxi, hxi.data(), hxi.size(), cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(dxs, hxs.data(), hxs.size() * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(dxu, hxu.data(), hxu.size() * 4, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(dsr, hsr.data(), hsr.size() * 2, cudaMemcpyHostToDevice));
    VX_CK(cudaMemcpy(dos, hos.data(), hos.size() * 4, cudaMemcpyHostToDevice));

    const bool imma4_enabled = (fitq1_imma4_env_mode() >= 1) && (fitq1_device_cc() >= 75);
    if (!imma4_enabled) {
      std::printf("  [SKIP] fitq1 IMMA4 m16n8k64.s4 tests & microbench (AXD_IMMA4_MODE=%d, cc=%d.x)\n",
                  fitq1_imma4_env_mode(), fitq1_device_cc_major());
    } else {
      for (uint8_t ci : {static_cast<uint8_t>(kCodeT2), static_cast<uint8_t>(kCodeT2P5), static_cast<uint8_t>(kCodeT3),
                         static_cast<uint8_t>(kCodeT3P5), static_cast<uint8_t>(kCodeT4), static_cast<uint8_t>(kCodeT5),
                         static_cast<uint8_t>(kCodeT6)}) {
        const auto* cs = vx::fitq::code_spec(static_cast<vx::fitq::CodeType>(ci));
        std::vector<uint32_t> hst(static_cast<size_t>((M4 / 16) * (K4 / 16) * cs->W));
        for (auto& w : hst) w = next_u32(rng);
        uint32_t* dst = nullptr;
        VX_CK_ALLOC(cudaMalloc(&dst, hst.size() * 4));
        VX_CK(cudaMemcpy(dst, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice));

        launch_m5_fitq1_packed_linear(ci, dst, dsr, dos, 0.02f, cs->c256, 128,
                                      dxi, dxs, dxu, nullptr, R4, M4, K4, M4, false, false, /*det=*/true,
                                      dy_i8, nullptr, nullptr, /*allow_imma4=*/false);
        launch_m5_fitq1_packed_linear(ci, dst, dsr, dos, 0.02f, cs->c256, 128,
                                      dxi, dxs, dxu, nullptr, R4, M4, K4, M4, false, false, /*det=*/false,
                                      dy_i4, nullptr, nullptr, /*allow_imma4=*/true);
        const auto diag_i4 = fitq1_last_packed_dispatch();
        std::vector<float> h_init(static_cast<size_t>(R4) * M4, 0.25f);
        VX_CK(cudaMemcpy(dy_i4_add, h_init.data(), h_init.size() * 4, cudaMemcpyHostToDevice));
        launch_m5_fitq1_packed_linear(ci, dst, dsr, dos, 0.02f, cs->c256, 128,
                                      dxi, dxs, dxu, nullptr, R4, M4, K4, M4, /*add=*/true, false, /*det=*/false,
                                      dy_i4_add, nullptr, nullptr, /*allow_imma4=*/true);
        const auto diag_add = fitq1_last_packed_dispatch();
        VX_CK(cudaDeviceSynchronize());

        std::vector<float> h_i8(static_cast<size_t>(R4) * M4);
        std::vector<float> h_i4(static_cast<size_t>(R4) * M4);
        std::vector<float> h_i4a(static_cast<size_t>(R4) * M4);
        VX_CK(cudaMemcpy(h_i8.data(), dy_i8, h_i8.size() * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(h_i4.data(), dy_i4, h_i4.size() * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(h_i4a.data(), dy_i4_add, h_i4a.size() * 4, cudaMemcpyDeviceToHost));
        double dot = 0.0, n8 = 0.0, n4 = 0.0, max_add_err = 0.0;
        for (size_t i = 0; i < h_i8.size(); ++i) {
          dot += static_cast<double>(h_i8[i]) * static_cast<double>(h_i4[i]);
          n8 += static_cast<double>(h_i8[i]) * static_cast<double>(h_i8[i]);
          n4 += static_cast<double>(h_i4[i]) * static_cast<double>(h_i4[i]);
          max_add_err = std::max(max_add_err, std::fabs(static_cast<double>(h_i4a[i]) - (static_cast<double>(h_i4[i]) + 0.25)));
        }
        const double cos_sim = (n8 > 0.0 && n4 > 0.0) ? (dot / std::sqrt(n8 * n4)) : 0.0;
        const double rel_norm = (n8 > 0.0) ? std::sqrt(n4 / n8) : 0.0;
        const bool ok4 = diag_i4.used_imma4 && diag_add.used_imma4 &&
                         (cos_sim > 0.980) && (rel_norm > 0.95 && rel_norm < 1.05) && (max_add_err < 1e-4);
        if (!ok4) ++fails;
        std::printf("  fitq1 %-4s IMMA4 m16n8k64.s4 M=%d K=%d R=%d (%dx%d gz=%d): cos=%.5f norm_r=%.4f add_err=%.1e [%s]\n",
                    cs->name, M4, K4, R4, diag_i4.tile_m, diag_i4.tile_r, diag_i4.split_z,
                    cos_sim, rel_norm, max_add_err, ok4 ? "PASS" : "FAIL");
        cudaFree(dst);
      }

      // Split-Z (`gz >= 2`, M=1024, K=2048 -> base_ctas=16, triggers gz>=2 across 14..170 SMs!) + Non-Blocking Stream CUDA Graph Capture & Replay verification!
      {
        constexpr int Ms = 1024, Ks = 2048, Rs = 135;
        const auto* cs4 = vx::fitq::code_spec(vx::fitq::CodeType::T4);
        std::vector<int8_t> hx_s(static_cast<size_t>(Rs) * Ks);
        std::vector<float> hxs_s(Rs, 0.02f);
        std::vector<int32_t> hxu_s(Rs, 0);
        for (int r = 0; r < Rs; ++r) {
          int32_t sm = 0;
          for (int k = 0; k < Ks; ++k) {
            int v = static_cast<int>(next_u32(rng) % 201u) - 100;
            hx_s[static_cast<size_t>(r) * Ks + k] = static_cast<int8_t>(v);
            sm += v;
          }
          hxu_s[r] = sm;
        }
        std::vector<uint16_t> hsr_s(Ms);
        for (int m = 0; m < Ms; ++m) {
          const float v = 0.01f + 0.03f * static_cast<float>(next_u32(rng) & 255u) / 255.0f;
          __half hh = __float2half(v);
          std::memcpy(&hsr_s[m], &hh, 2);
        }
        std::vector<uint32_t> hst_s(static_cast<size_t>((Ms / 16) * (Ks / 16) * cs4->W));
        for (auto& w : hst_s) w = next_u32(rng);
        int8_t* d_xis = nullptr;
        float *d_xss = nullptr, *d_y8s = nullptr, *d_y4s = nullptr, *d_y4as = nullptr, *d_ygs = nullptr;
        int32_t* d_xus = nullptr;
        uint16_t* d_srs = nullptr;
        uint32_t* d_ws = nullptr;
        VX_CK_ALLOC(cudaMalloc(&d_xis, hx_s.size()));
        VX_CK_ALLOC(cudaMalloc(&d_xss, hxs_s.size() * 4));
        VX_CK_ALLOC(cudaMalloc(&d_xus, hxu_s.size() * 4));
        VX_CK_ALLOC(cudaMalloc(&d_srs, hsr_s.size() * 2));
        VX_CK_ALLOC(cudaMalloc(&d_ws, hst_s.size() * 4));
        VX_CK_ALLOC(cudaMalloc(&d_y8s, static_cast<size_t>(Rs) * Ms * 4));
        VX_CK_ALLOC(cudaMalloc(&d_y4s, static_cast<size_t>(Rs) * Ms * 4));
        VX_CK_ALLOC(cudaMalloc(&d_y4as, static_cast<size_t>(Rs) * Ms * 4));
        VX_CK_ALLOC(cudaMalloc(&d_ygs, static_cast<size_t>(Rs) * Ms * 4));
        VX_CK(cudaMemcpy(d_xis, hx_s.data(), hx_s.size(), cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(d_xss, hxs_s.data(), hxs_s.size() * 4, cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(d_xus, hxu_s.data(), hxu_s.size() * 4, cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(d_srs, hsr_s.data(), hsr_s.size() * 2, cudaMemcpyHostToDevice));
        VX_CK(cudaMemcpy(d_ws, hst_s.data(), hst_s.size() * 4, cudaMemcpyHostToDevice));

        cudaStream_t s_nb = nullptr, s_nocap = nullptr;
        VX_CK(cudaStreamCreateWithFlags(&s_nb, cudaStreamNonBlocking));
        VX_CK(cudaStreamCreateWithFlags(&s_nocap, cudaStreamNonBlocking));
        prealloc_m5_fitq1_imma4_scratch(Rs, Ks, s_nb, /*alloc_imma4=*/true, /*large_splitk=*/true);

        launch_m5_fitq1_packed_linear(kCodeT4, d_ws, d_srs, nullptr, 0.02f, cs4->c256, 1,
                                      d_xis, d_xss, d_xus, nullptr, Rs, Ms, Ks, Ms, false, false, /*det=*/true,
                                      d_y8s, nullptr, s_nb, /*allow_imma4=*/false);
        launch_m5_fitq1_packed_linear(kCodeT4, d_ws, d_srs, nullptr, 0.02f, cs4->c256, 1,
                                      d_xis, d_xss, d_xus, nullptr, Rs, Ms, Ks, Ms, false, false, /*det=*/false,
                                      d_y4s, nullptr, s_nb, /*allow_imma4=*/true);
        const auto diag_sz = fitq1_last_packed_dispatch();
        std::vector<float> h_init_s(static_cast<size_t>(Rs) * Ms, 0.25f);
        VX_CK(cudaMemcpyAsync(d_y4as, h_init_s.data(), h_init_s.size() * 4, cudaMemcpyHostToDevice, s_nb));
        launch_m5_fitq1_packed_linear(kCodeT4, d_ws, d_srs, nullptr, 0.02f, cs4->c256, 1,
                                      d_xis, d_xss, d_xus, nullptr, Rs, Ms, Ks, Ms, /*add=*/true, false, /*det=*/false,
                                      d_y4as, nullptr, s_nb, /*allow_imma4=*/true);
        const auto diag_sza = fitq1_last_packed_dispatch();
        VX_CK(cudaStreamSynchronize(s_nb));

        // Direct CUDA Graph capture & double replay on preallocated non-blocking stream `s_nb`
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t gre = nullptr;
        bool graph_ok = (cudaStreamBeginCapture(s_nb, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
        Fitq1DispatchDiag diag_gr{};
        if (graph_ok) {
          launch_m5_fitq1_packed_linear(kCodeT4, d_ws, d_srs, nullptr, 0.02f, cs4->c256, 1,
                                        d_xis, d_xss, d_xus, nullptr, Rs, Ms, Ks, Ms, false, false, /*det=*/false,
                                        d_ygs, nullptr, s_nb, /*allow_imma4=*/true);
          diag_gr = fitq1_last_packed_dispatch();
          graph_ok = (cudaStreamEndCapture(s_nb, &gr) == cudaSuccess) && (gr != nullptr);
        }
        if (graph_ok) graph_ok = (cudaGraphInstantiate(&gre, gr, nullptr, nullptr, 0) == cudaSuccess) && (gre != nullptr);
        if (graph_ok) {
          VX_CK(cudaMemsetAsync(d_ygs, 0, static_cast<size_t>(Rs) * Ms * 4, s_nb));
          graph_ok = (cudaGraphLaunch(gre, s_nb) == cudaSuccess) && (cudaGraphLaunch(gre, s_nb) == cudaSuccess) &&
                     (cudaStreamSynchronize(s_nb) == cudaSuccess);
        }
        if (gre) (void)cudaGraphExecDestroy(gre);
        if (gr) (void)cudaGraphDestroy(gr);

        // Un-preallocated non-blocking stream capture MUST fall back cleanly, instantiate, replay & match INT8 output
        cudaGraph_t gr_fb = nullptr;
        cudaGraphExec_t gre_fb = nullptr;
        bool fb_cap_ok = (cudaStreamBeginCapture(s_nocap, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
        Fitq1DispatchDiag diag_fb{};
        if (fb_cap_ok) {
          launch_m5_fitq1_packed_linear(kCodeT4, d_ws, d_srs, nullptr, 0.02f, cs4->c256, 1,
                                        d_xis, d_xss, d_xus, nullptr, Rs, Ms, Ks, Ms, false, false, /*det=*/false,
                                        d_ygs, nullptr, s_nocap, /*allow_imma4=*/true);
          diag_fb = fitq1_last_packed_dispatch();
          fb_cap_ok = (cudaStreamEndCapture(s_nocap, &gr_fb) == cudaSuccess) && (gr_fb != nullptr) &&
                      !diag_fb.used_imma4 && (diag_fb.split_z == 1);
        }
        if (fb_cap_ok) fb_cap_ok = (cudaGraphInstantiate(&gre_fb, gr_fb, nullptr, nullptr, 0) == cudaSuccess) && (gre_fb != nullptr);
        std::vector<float> h_yfb(static_cast<size_t>(Rs) * Ms, 0.0f);
        if (fb_cap_ok) {
          VX_CK(cudaMemsetAsync(d_ygs, 0, static_cast<size_t>(Rs) * Ms * 4, s_nocap));
          fb_cap_ok = (cudaGraphLaunch(gre_fb, s_nocap) == cudaSuccess) && (cudaStreamSynchronize(s_nocap) == cudaSuccess);
          if (fb_cap_ok) VX_CK(cudaMemcpy(h_yfb.data(), d_ygs, h_yfb.size() * 4, cudaMemcpyDeviceToHost));
        }
        if (gre_fb) (void)cudaGraphExecDestroy(gre_fb);
        if (gr_fb) (void)cudaGraphDestroy(gr_fb);
        (void)cudaGetLastError();

        // Re-run preallocated graph into d_ygs so h_ygs compares against preallocated IMMA4+Split-Z eager output
        if (graph_ok) {
          cudaGraph_t gr2 = nullptr;
          cudaGraphExec_t gre2 = nullptr;
          graph_ok = (cudaStreamBeginCapture(s_nb, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
          if (graph_ok) {
            launch_m5_fitq1_packed_linear(kCodeT4, d_ws, d_srs, nullptr, 0.02f, cs4->c256, 1,
                                          d_xis, d_xss, d_xus, nullptr, Rs, Ms, Ks, Ms, false, false, /*det=*/false,
                                          d_ygs, nullptr, s_nb, /*allow_imma4=*/true);
            graph_ok = (cudaStreamEndCapture(s_nb, &gr2) == cudaSuccess) && (gr2 != nullptr);
          }
          if (graph_ok) graph_ok = (cudaGraphInstantiate(&gre2, gr2, nullptr, nullptr, 0) == cudaSuccess) && (gre2 != nullptr);
          if (graph_ok) {
            VX_CK(cudaMemsetAsync(d_ygs, 0, static_cast<size_t>(Rs) * Ms * 4, s_nb));
            graph_ok = (cudaGraphLaunch(gre2, s_nb) == cudaSuccess) && (cudaStreamSynchronize(s_nb) == cudaSuccess);
          }
          if (gre2) (void)cudaGraphExecDestroy(gre2);
          if (gr2) (void)cudaGraphDestroy(gr2);
        }

        std::vector<float> h_y8s(static_cast<size_t>(Rs) * Ms), h_y4s(static_cast<size_t>(Rs) * Ms),
            h_y4as(static_cast<size_t>(Rs) * Ms), h_ygs(static_cast<size_t>(Rs) * Ms);
        VX_CK(cudaMemcpy(h_y8s.data(), d_y8s, h_y8s.size() * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(h_y4s.data(), d_y4s, h_y4s.size() * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(h_y4as.data(), d_y4as, h_y4as.size() * 4, cudaMemcpyDeviceToHost));
        VX_CK(cudaMemcpy(h_ygs.data(), d_ygs, h_ygs.size() * 4, cudaMemcpyDeviceToHost));
        double dot = 0.0, n8 = 0.0, n4 = 0.0, add_err = 0.0, gr_diff = 0.0, fb_dot = 0.0, nfb = 0.0;
        for (size_t i = 0; i < h_y8s.size(); ++i) {
          dot += static_cast<double>(h_y8s[i]) * static_cast<double>(h_y4s[i]);
          n8 += static_cast<double>(h_y8s[i]) * static_cast<double>(h_y8s[i]);
          n4 += static_cast<double>(h_y4s[i]) * static_cast<double>(h_y4s[i]);
          fb_dot += static_cast<double>(h_y8s[i]) * static_cast<double>(h_yfb[i]);
          nfb += static_cast<double>(h_yfb[i]) * static_cast<double>(h_yfb[i]);
          add_err = std::max(add_err, std::fabs(static_cast<double>(h_y4as[i]) - (static_cast<double>(h_y4s[i]) + 0.25)));
          gr_diff = std::max(gr_diff, std::fabs(static_cast<double>(h_ygs[i]) - static_cast<double>(h_y4s[i])));
        }
        const double cos_s = (n8 > 0.0 && n4 > 0.0) ? (dot / std::sqrt(n8 * n4)) : 0.0;
        const double cos_fb = (n8 > 0.0 && nfb > 0.0) ? (fb_dot / std::sqrt(n8 * nfb)) : 0.0;
        const double nr_s = (n8 > 0.0) ? std::sqrt(n4 / n8) : 0.0;
        fb_cap_ok = fb_cap_ok && (cos_fb > 0.999);
        const bool ok_sz = diag_sz.used_imma4 && diag_sz.split_z >= 2 && diag_sza.used_imma4 &&
                           diag_sza.split_z >= 2 && diag_gr.used_imma4 && diag_gr.split_z >= 2 &&
                           graph_ok && fb_cap_ok && (gr_diff == 0.0) &&
                           (cos_s > 0.980) && (nr_s > 0.95 && nr_s < 1.05) && (add_err < 1e-4);
        if (!ok_sz) ++fails;
        std::printf("  fitq1 t4   IMMA4 Split-Z+Graph (M=%d K=%d R=%d gz=%d): cos=%.5f add=%.1e gr_diff=%.1e fb_cap=%d [%s]\n",
                    Ms, Ks, Rs, diag_sz.split_z, cos_s, add_err, gr_diff, fb_cap_ok ? 1 : 0, ok_sz ? "PASS" : "FAIL");

        release_m5_fitq1_scratch(s_nb);
        release_m5_fitq1_scratch(s_nocap);
        (void)cudaStreamDestroy(s_nb);
        (void)cudaStreamDestroy(s_nocap);
        cudaFree(d_xis); cudaFree(d_xss); cudaFree(d_xus); cudaFree(d_srs); cudaFree(d_ws);
        cudaFree(d_y8s); cudaFree(d_y4s); cudaFree(d_y4as); cudaFree(d_ygs);
      }

      // Real-silicon TOP/s head-to-head microbench: INT8 IMMA vs INT4 IMMA (64x256x128) on real Muse-Glimmer FFN shapes!
      {
        const int Kb_max = 19968, Mb_max = 19968, Rb_max = 512;
        const auto* cs4 = vx::fitq::code_spec(vx::fitq::CodeType::T4);
        uint32_t* d_wb = nullptr;
        uint16_t* d_srb = nullptr;
        uint32_t* d_osb = nullptr;
        int8_t* d_xb = nullptr;
        float *d_xsb = nullptr, *d_yb = nullptr;
        int32_t* d_xub = nullptr;
        const size_t w_bytes = static_cast<size_t>(Mb_max / 16) * (6656 / 16) * cs4->W * 4;
        if (cudaMalloc(&d_wb, w_bytes) == cudaSuccess &&
            cudaMalloc(&d_srb, static_cast<size_t>(Mb_max) * 2) == cudaSuccess &&
            cudaMalloc(&d_osb, static_cast<size_t>(Mb_max / 32) * 4) == cudaSuccess &&
            cudaMalloc(&d_xb, static_cast<size_t>(Rb_max) * Kb_max) == cudaSuccess &&
            cudaMalloc(&d_xsb, static_cast<size_t>(Rb_max) * 4) == cudaSuccess &&
            cudaMalloc(&d_xub, static_cast<size_t>(Rb_max) * 4) == cudaSuccess &&
            cudaMalloc(&d_yb, static_cast<size_t>(Rb_max) * Mb_max * 4) == cudaSuccess) {
          (void)cudaMemset(d_wb, 0x5A, w_bytes);
          (void)cudaMemset(d_srb, 0x3C, static_cast<size_t>(Mb_max) * 2);
          (void)cudaMemset(d_osb, 0xA5, static_cast<size_t>(Mb_max / 32) * 4);
          (void)cudaMemset(d_xb, 0x15, static_cast<size_t>(Rb_max) * Kb_max);
          (void)cudaMemset(d_xsb, 0x3C, static_cast<size_t>(Rb_max) * 4);
          (void)cudaMemset(d_xub, 0, static_cast<size_t>(Rb_max) * 4);
          cudaEvent_t ev0 = nullptr, ev1 = nullptr;
          (void)cudaEventCreate(&ev0);
          (void)cudaEventCreate(&ev1);
          struct BenchCase { const char* name; uint8_t code; int M; int K; int R; int rot_out; };
          const BenchCase cases[] = {
              {"t4   GU  [19968x6656, R=512]", kCodeT4,   19968,  6656, 512,   1},
              {"t4   GU  [19968x6656, R=256]", kCodeT4,   19968,  6656, 256,   1},
              {"t3p5 GU  [19968x6656, R=512]", kCodeT3P5, 19968,  6656, 512,   1},
              {"t4   DN  [ 6656x19968,R=512]", kCodeT4,    6656, 19968, 512, 128},
          };
          for (const auto& bc : cases) {
            const auto* cs = vx::fitq::code_spec(static_cast<vx::fitq::CodeType>(bc.code));
            const double ops = 2.0 * static_cast<double>(bc.M) * static_cast<double>(bc.K) * static_cast<double>(bc.R);
            for (int w = 0; w < 2; ++w) {
              launch_m5_fitq1_packed_linear(bc.code, d_wb, d_srb, d_osb, 0.02f, cs->c256, bc.rot_out,
                                            d_xb, d_xsb, d_xub, nullptr, bc.R, bc.M, bc.K, bc.M, false, false, false,
                                            d_yb, nullptr, nullptr, /*allow_imma4=*/false);
            }
            (void)cudaDeviceSynchronize();
            (void)cudaEventRecord(ev0, nullptr);
            constexpr int kIters = 10;
            for (int it = 0; it < kIters; ++it) {
              launch_m5_fitq1_packed_linear(bc.code, d_wb, d_srb, d_osb, 0.02f, cs->c256, bc.rot_out,
                                            d_xb, d_xsb, d_xub, nullptr, bc.R, bc.M, bc.K, bc.M, false, false, false,
                                            d_yb, nullptr, nullptr, /*allow_imma4=*/false);
            }
            (void)cudaEventRecord(ev1, nullptr);
            (void)cudaEventSynchronize(ev1);
            float ms_i8 = 0.0f;
            (void)cudaEventElapsedTime(&ms_i8, ev0, ev1);
            ms_i8 /= kIters;
            bool bench_used_i4 = true;
            int bench_gz = 1;
            for (int w = 0; w < 2; ++w) {
              launch_m5_fitq1_packed_linear(bc.code, d_wb, d_srb, d_osb, 0.02f, cs->c256, bc.rot_out,
                                            d_xb, d_xsb, d_xub, nullptr, bc.R, bc.M, bc.K, bc.M, false, false, false,
                                            d_yb, nullptr, nullptr, /*allow_imma4=*/true);
              const auto bd = fitq1_last_packed_dispatch();
              bench_used_i4 = bench_used_i4 && bd.used_imma4;
              bench_gz = bd.split_z;
            }
            (void)cudaDeviceSynchronize();
            (void)cudaEventRecord(ev0, nullptr);
            for (int it = 0; it < kIters; ++it) {
              launch_m5_fitq1_packed_linear(bc.code, d_wb, d_srb, d_osb, 0.02f, cs->c256, bc.rot_out,
                                            d_xb, d_xsb, d_xub, nullptr, bc.R, bc.M, bc.K, bc.M, false, false, false,
                                            d_yb, nullptr, nullptr, /*allow_imma4=*/true);
            }
            (void)cudaEventRecord(ev1, nullptr);
            (void)cudaEventSynchronize(ev1);
            float ms_i4 = 0.0f;
            (void)cudaEventElapsedTime(&ms_i4, ev0, ev1);
            ms_i4 /= kIters;
            if (!bench_used_i4) ++fails;
            const double tops_i8 = (ms_i8 > 0.0f) ? (ops / (ms_i8 * 1e9)) : 0.0;
            const double tops_i4 = (ms_i4 > 0.0f) ? (ops / (ms_i4 * 1e9)) : 0.0;
            std::printf("  fitq1 %s: INT8=%.2f ms (%.1f TOP/s) -> INT4=%.2f ms (%.1f TOP/s, %.2fx, gz=%d)%s\n",
                        bc.name, ms_i8, tops_i8, ms_i4, tops_i4, (ms_i4 > 0.0f) ? (ms_i8 / ms_i4) : 0.0,
                        bench_gz, bench_used_i4 ? "" : " [FAIL:FALLBACK]");
          }
          (void)cudaEventDestroy(ev0);
          (void)cudaEventDestroy(ev1);
        } else {
          (void)cudaGetLastError();
        }
        if (d_wb) cudaFree(d_wb);
        if (d_srb) cudaFree(d_srb);
        if (d_osb) cudaFree(d_osb);
        if (d_xb) cudaFree(d_xb);
        if (d_xsb) cudaFree(d_xsb);
        if (d_xub) cudaFree(d_xub);
        if (d_yb) cudaFree(d_yb);
      }
    }

    release_m5_fitq1_scratch(nullptr);
    cudaFree(dxi); cudaFree(dxs); cudaFree(dxu); cudaFree(dsr); cudaFree(dos);
    cudaFree(dy_i8); cudaFree(dy_i4); cudaFree(dy_i4_add);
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

}  // namespace vx::dense_fitq1
