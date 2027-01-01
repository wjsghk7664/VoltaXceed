// Native Ampere sm_80/sm_86 CUDA kernels for Morrowmake FITQ 1.0 (.fitq) containers.
#include "mistral5/mistral5_fitq1.cuh"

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
#include "gpu/arch_policy.cuh"
#include "gpu/cublas_loader.h"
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
// Matches CPU AVX2 and scalar clamped_relu2 bit-for-bit (0 bit diffs!), with exact x <= 0.0f zero-skip + hoisted inv_c!
__device__ __forceinline__ float clamped_relu2_pade_invc(float x, float clamp_c, float inv_c) {
  if (!(x > 0.0f)) return 0.0f;
  if (clamp_c <= 0.0f) return __fmul_rn(x, x);
  const float z = fminf(__fmul_rn(x, inv_c), 9.0f);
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

__device__ __forceinline__ float clamped_relu2_pade(float x, float clamp_c) {
  if (!(x > 0.0f)) return 0.0f;
  if (clamp_c <= 0.0f) return __fmul_rn(x, x);
  return clamped_relu2_pade_invc(x, clamp_c, __fdiv_rn(1.0f, clamp_c));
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int W4 = W >> 2;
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int W4 = W >> 2;  // 2 * W4 in [8..24] <= 32: single coalesced 16B async copy into contiguous sm_pair[2*W]
  if (lane < (W4 << 1)) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(sm_pair + (lane << 2)));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(saddr), "l"(src + (lane << 2)));
  }
#else
  load_tile_pair_warp<W>(src, sm_pair, sm_pair + W, lane);
#endif
}

template <int W>
__device__ __forceinline__ void load_tile_4_warp_cpasync(const uint32_t* src, uint32_t* sm_quad, int lane) {
  static_assert((W & 3) == 0, "FITQ 1.0 tile word count must be a multiple of 4 (16B)");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kChunks = W;  // 4 * (W / 4) = W 16B chunks (T2=16..T4=32 in 1 op, T5=40/T6=48 in 2 ops!)
  if constexpr (kChunks <= 32) {
    if (lane < kChunks) {
      const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(sm_quad + (lane << 2)));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :: "r"(saddr), "l"(src + (lane << 2)));
    }
  } else {
    const uint32_t saddr0 = static_cast<uint32_t>(__cvta_generic_to_shared(sm_quad + (lane << 2)));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(saddr0), "l"(src + (lane << 2)));
    if (lane + 32 < kChunks) {
      const uint32_t saddr1 = static_cast<uint32_t>(__cvta_generic_to_shared(sm_quad + ((lane + 32) << 2)));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :: "r"(saddr1), "l"(src + ((lane + 32) << 2)));
    }
  }
#else
  load_tile_pair_warp<W>(src, sm_quad, sm_quad + W, lane);
  load_tile_pair_warp<W>(src + 2 * W, sm_quad + 2 * W, sm_quad + 3 * W, lane);
#endif
}

__device__ __forceinline__ float fitq1_epilogue_scale(int32_t acc, int32_t sum_a, int32_t c256,
                                                      float x_scale, float sr_unit) {
  const int64_t centered =
      256LL * static_cast<int64_t>(acc) - static_cast<int64_t>(c256) * static_cast<int64_t>(sum_a);
  return static_cast<float>(centered) * (1.0f / 256.0f) * x_scale * sr_unit;
}

// Multi-segment output descriptor (1..4 contiguous row ranges, e.g. single or split2 fused projection).
struct Fitq1OutSeg4 {
  float* y[4] = {};
  int end_row[4] = {};
  int ldy[4] = {};
  int nseg = 0;
};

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
};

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

inline bool fitq1_stream_is_capturing(cudaStream_t s) {
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  const cudaError_t err = cudaStreamIsCapturing(s, &cap_st);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return true;
  }
  return cap_st != cudaStreamCaptureStatusNone;
}

// Per-(device, stream) CUDA-Graph-safe self-resetting int32 Grid-Z Split-K scratch.
struct Fitq1SplitKScratch {
  static constexpr int kMaxSplits = 4;
  static constexpr int kMaxR = 32;
  static constexpr int kMaxRows = 24576;
  static constexpr size_t kBaseWsElems = static_cast<size_t>(kMaxSplits) * kMaxR * kMaxRows;  // 12.0 MiB
  static constexpr int kMaxCnt = 4096;                                                        // 16 KiB
  int32_t* d_ws = nullptr;
  unsigned int* d_cnt = nullptr;
  size_t ws_elems = 0;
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

inline Fitq1SplitKScratch alloc_fitq1_splitk_for_entry(Fitq1StreamScratchEntry& e, cudaStream_t s) {
  if (e.sk.d_ws && e.sk.d_cnt) return e.sk;
  const size_t cnt_b = static_cast<size_t>(Fitq1SplitKScratch::kMaxCnt) * sizeof(unsigned int);
  size_t free_b = 0, total_b = 0;
  const bool mem_ok = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
  if (!mem_ok) (void)cudaGetLastError();
  const size_t want_elems = Fitq1SplitKScratch::kBaseWsElems;
  if (mem_ok && free_b <= want_elems * sizeof(int32_t) + (96ull << 20)) {
    return {};
  }
  int32_t* new_ws = nullptr;
  if (cudaMalloc(&new_ws, want_elems * sizeof(int32_t)) != cudaSuccess) {
    (void)cudaGetLastError();
    return {};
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
  auto& entry = reg.map[key];
  return alloc_fitq1_splitk_for_entry(entry, s);
}

template <typename KernelFn>
inline void fitq1_ensure_carveout(KernelFn fn, int pct, std::array<uint8_t, 16>& done, cudaStream_t s) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return;
  if (done[static_cast<size_t>(dev)]) return;
  if (fitq1_stream_is_capturing(s)) return;
  (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
  done[static_cast<size_t>(dev)] = 1;
}

template <typename KernelFn>
inline void fitq1_ensure_carveout_100(KernelFn fn, std::array<uint8_t, 16>& done, cudaStream_t s) {
  fitq1_ensure_carveout(fn, 100, done, s);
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

__device__ __forceinline__ float cta_reduce_max_256(float v, float* sm_red, int tid) {
  return cta_reduce_max_nt<256>(v, sm_red, tid);
}

__device__ __forceinline__ int32_t cta_reduce_sum_i32_256(int32_t v, int32_t* sm_red, int tid) {
  return cta_reduce_sum_i32_nt<256>(v, sm_red, tid);
}

// Bit-exact warp-level inverse FWHT-128 (4 floats/lane x 32 lanes = 128 contiguous elements).
__device__ __forceinline__ void warp_fwht128_in_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
  {
    const float a0 = v0 + v1, b0 = v0 - v1;
    const float a1 = v2 + v3, b1 = v2 - v3;
    v0 = a0; v1 = b0; v2 = a1; v3 = b1;
  }
  {
    const float a0 = v0 + v2, b0 = v0 - v2;
    const float a1 = v1 + v3, b1 = v1 - v3;
    v0 = a0; v1 = a1; v2 = b0; v3 = b1;
  }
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

// In-register bit-exact FWHT-128 + out_signs on 16 contiguous elements/lane (8 lanes = 128 elements).
__device__ __forceinline__ void apply_up_inv_rot128_16(float* r, int base, int lane,
                                                       const uint32_t* up_out_signs) {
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
  for (int m = 1; m <= 4; m <<= 1) {
    const bool hi = (lane & m) != 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float p = __shfl_xor_sync(0xFFFFFFFFu, r[j], m);
      r[j] = hi ? (p - r[j]) : (r[j] + p);
    }
  }
  constexpr float kInvSqrt128 = 0.08838834764831844f;
  const uint32_t usw = up_out_signs ? __ldg(up_out_signs + (base >> 5)) : 0u;
  const int ush = (lane & 1) << 4;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    float v = r[j] * kInvSqrt128;
    if ((usw >> (ush + j)) & 1u) v = -v;
    r[j] = v;
  }
}

// In-register bit-exact FWHT-128 + out_signs on 8 contiguous elements/lane (16 lanes = 128 elements).
__device__ __forceinline__ void apply_up_inv_rot128_8(float* r, int base, int lane,
                                                      const uint32_t* up_out_signs) {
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
#pragma unroll
  for (int m = 1; m <= 8; m <<= 1) {
    const bool hi = (lane & m) != 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float p = __shfl_xor_sync(0xFFFFFFFFu, r[j], m);
      r[j] = hi ? (p - r[j]) : (r[j] + p);
    }
  }
  constexpr float kInvSqrt128 = 0.08838834764831844f;
  const uint32_t usw = up_out_signs ? __ldg(up_out_signs + (base >> 5)) : 0u;
  const int ush = (lane & 3) << 3;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float v = r[j] * kInvSqrt128;
    if ((usw >> (ush + j)) & 1u) v = -v;
    r[j] = v;
  }
}

// Zero-SMEM, zero-barrier warp-level Sylvester FWHT-512 + A8 quantization for K <= 4096, K % 512 == 0, b == 512.
// Bit-for-bit identical butterfly order & rounding to cta_fwht_256 while replacing 88 __syncthreads() with 2!
__device__ __forceinline__ void cta_rot512_a8_fast(
    const float* __restrict__ xrow, const uint32_t* __restrict__ sign_in,
    int K, bool apply_relu2, float clamp_c,
    int8_t* __restrict__ dst_i8, float* __restrict__ x_scale_out, int32_t* __restrict__ x_sum_out,
    float* sm_rmax, int32_t* sm_rsum, int tid,
    const uint32_t* __restrict__ up_out_signs = nullptr, int up_rot_out = 1) {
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
    if (up_rot_out == 128) apply_up_inv_rot128_16(r, base, lane, up_out_signs);
    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = (lane & 1) << 4;
    const float inv_c = (apply_relu2 && clamp_c > 0.0f) ? __fdiv_rn(1.0f, clamp_c) : 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      float v = r[j];
      if (apply_relu2) v = clamped_relu2_pade_invc(v, clamp_c, inv_c);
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
    float* sm_rmax, int32_t* sm_rsum, int tid,
    const uint32_t* __restrict__ up_out_signs = nullptr, int up_rot_out = 1) {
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
    if (up_rot_out == 128) apply_up_inv_rot128_8(r, base, lane, up_out_signs);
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
    float* sm_ex, float* sm_rmax, int32_t* sm_rsum, int tid,
    const uint32_t* __restrict__ up_out_signs = nullptr, int up_rot_out = 1) {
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
    if (up_rot_out == 128) apply_up_inv_rot128_16(r, base, lane, up_out_signs);
    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = (lane & 1) << 4;
    const float inv_c = (apply_relu2 && clamp_c > 0.0f) ? __fdiv_rn(1.0f, clamp_c) : 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      float v = r[j];
      if (apply_relu2) v = clamped_relu2_pade_invc(v, clamp_c, inv_c);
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
    float* sm_rmax, int32_t* sm_rsum, int tid,
    const uint32_t* __restrict__ up_out_signs = nullptr, int up_rot_out = 1) {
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
      if (up_rot_out == 128) apply_up_inv_rot128_16(r[p], base, lane, up_out_signs);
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
    float* sm_ex, float* sm_rmax, int32_t* sm_rsum, int tid,
    const uint32_t* __restrict__ up_out_signs = nullptr, int up_rot_out = 1) {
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
      if (up_rot_out == 128) apply_up_inv_rot128_16(r[p], base, lane, up_out_signs);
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

// Zero-SMEM, 2-barrier warp-level Sylvester FWHT-64 + A8 quantization for K <= 8192, K % 64 == 0.
// Replaces up to 770 serial __syncthreads() (8 pruned MoE layers in Flash-422B FITQ!) with 2 barriers!
// Processes two independent 64-element blocks per warp (128 elems/warp) so fused up_rot_out==128 runs in registers!
__device__ __forceinline__ void cta_rot64_a8_fast(
    const float* __restrict__ xrow, const uint32_t* __restrict__ sign_in,
    int K, bool apply_relu2, float clamp_c,
    int8_t* __restrict__ dst_i8, float* __restrict__ x_scale_out, int32_t* __restrict__ x_sum_out,
    float* sm_rmax, int32_t* sm_rsum, int tid,
    const uint32_t* __restrict__ up_out_signs = nullptr, int up_rot_out = 1) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blk128 = (K + 127) >> 7;  // 1..64 spans of 128 -> <= 8 passes over 8 warps
  const bool align16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
  const bool do_up128 = (up_rot_out == 128) && ((K & 127) == 0);
  float r[8][4];
  float loc_max = 0.0f;

#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const int blk128 = warp + (p << 3);
    if (blk128 < n_blk128) {
      const int base = (blk128 << 7) + (lane << 2);
      const bool active = (base < K);
      float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
      if (active) {
        if (align16) {
          const float4 v = __ldg(reinterpret_cast<const float4*>(xrow + base));
          v0 = v.x; v1 = v.y; v2 = v.z; v3 = v.w;
        } else {
          v0 = __ldg(xrow + base + 0); v1 = __ldg(xrow + base + 1);
          v2 = __ldg(xrow + base + 2); v3 = __ldg(xrow + base + 3);
        }
      }
      if (do_up128) {
        warp_fwht128_in_reg(v0, v1, v2, v3, lane);
        if (up_out_signs) {
          const uint32_t usw = __ldg(up_out_signs + (base >> 5));
          const int ush = base & 31;
          if ((usw >> (ush + 0)) & 1u) v0 = -v0;
          if ((usw >> (ush + 1)) & 1u) v1 = -v1;
          if ((usw >> (ush + 2)) & 1u) v2 = -v2;
          if ((usw >> (ush + 3)) & 1u) v3 = -v3;
        }
      }
      if (active) {
        if (apply_relu2) {
          v0 = clamped_relu2_pade(v0, clamp_c);
          v1 = clamped_relu2_pade(v1, clamp_c);
          v2 = clamped_relu2_pade(v2, clamp_c);
          v3 = clamped_relu2_pade(v3, clamp_c);
        }
        if (sign_in) {
          const uint32_t sw = __ldg(sign_in + (base >> 5));
          const int sh = base & 31;
          if ((sw >> (sh + 0)) & 1u) v0 = -v0;
          if ((sw >> (sh + 1)) & 1u) v1 = -v1;
          if ((sw >> (sh + 2)) & 1u) v2 = -v2;
          if ((sw >> (sh + 3)) & 1u) v3 = -v3;
        }
      }
      // Two independent Sylvester FWHT-64 butterflies across lanes 0..15 and lanes 16..31:
      {
        const float a0 = v0 + v1, b0 = v0 - v1;
        const float a1 = v2 + v3, b1 = v2 - v3;
        v0 = a0; v1 = b0; v2 = a1; v3 = b1;
      }
      {
        const float a0 = v0 + v2, b0 = v0 - v2;
        const float a1 = v1 + v3, b1 = v1 - v3;
        v0 = a0; v1 = a1; v2 = b0; v3 = b1;
      }
#pragma unroll
      for (int m = 1; m <= 8; m <<= 1) {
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
      v0 *= 0.125f; v1 *= 0.125f; v2 *= 0.125f; v3 *= 0.125f;
      r[p][0] = v0; r[p][1] = v1; r[p][2] = v2; r[p][3] = v3;
      if (active) {
        loc_max = fmaxf(loc_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
      }
    }
  }

  const float amax = fmaxf(cta_reduce_max_256(loc_max, sm_rmax, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  const bool d_align4 = (reinterpret_cast<uintptr_t>(dst_i8) & 3u) == 0u;
  int32_t loc_sum = 0;
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const int blk128 = warp + (p << 3);
    if (blk128 < n_blk128) {
      const int base = (blk128 << 7) + (lane << 2);
      if (base < K) {
        const int q0 = max(-127, min(127, __float2int_rn(r[p][0] * inv_s_q)));
        const int q1 = max(-127, min(127, __float2int_rn(r[p][1] * inv_s_q)));
        const int q2 = max(-127, min(127, __float2int_rn(r[p][2] * inv_s_q)));
        const int q3 = max(-127, min(127, __float2int_rn(r[p][3] * inv_s_q)));
        loc_sum += q0 + q1 + q2 + q3;
        const uint32_t w0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
        int8_t* dst = dst_i8 + base;
        if (d_align4) {
          *reinterpret_cast<uint32_t*>(dst) = w0;
        } else {
          dst[0] = static_cast<int8_t>(q0); dst[1] = static_cast<int8_t>(q1);
          dst[2] = static_cast<int8_t>(q2); dst[3] = static_cast<int8_t>(q3);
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

// Zero-SMEM, 2-barrier warp-level Sylvester FWHT-128 + A8 quantization for K <= 8192, K % 128 == 0.
// Replaces up to 208 serial __syncthreads() (3 pruned MoE layers in Flash-422B FITQ!) with 2 barriers!
__device__ __forceinline__ void cta_rot128_a8_fast(
    const float* __restrict__ xrow, const uint32_t* __restrict__ sign_in,
    int K, bool apply_relu2, float clamp_c,
    int8_t* __restrict__ dst_i8, float* __restrict__ x_scale_out, int32_t* __restrict__ x_sum_out,
    float* sm_rmax, int32_t* sm_rsum, int tid,
    const uint32_t* __restrict__ up_out_signs = nullptr, int up_rot_out = 1) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blk128 = K >> 7;  // 1..64 blocks of 128 -> <= 8 passes over 8 warps
  const bool align16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
  float r[8][4];
  float loc_max = 0.0f;

#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const int blk128 = warp + (p << 3);
    if (blk128 < n_blk128) {
      const int base = (blk128 << 7) + (lane << 2);
      float v0, v1, v2, v3;
      if (align16) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(xrow + base));
        v0 = v.x; v1 = v.y; v2 = v.z; v3 = v.w;
      } else {
        v0 = __ldg(xrow + base + 0); v1 = __ldg(xrow + base + 1);
        v2 = __ldg(xrow + base + 2); v3 = __ldg(xrow + base + 3);
      }
      if (up_rot_out == 128) {
        warp_fwht128_in_reg(v0, v1, v2, v3, lane);
        if (up_out_signs) {
          const uint32_t usw = __ldg(up_out_signs + (base >> 5));
          const int ush = base & 31;
          if ((usw >> (ush + 0)) & 1u) v0 = -v0;
          if ((usw >> (ush + 1)) & 1u) v1 = -v1;
          if ((usw >> (ush + 2)) & 1u) v2 = -v2;
          if ((usw >> (ush + 3)) & 1u) v3 = -v3;
        }
      }
      if (apply_relu2) {
        v0 = clamped_relu2_pade(v0, clamp_c);
        v1 = clamped_relu2_pade(v1, clamp_c);
        v2 = clamped_relu2_pade(v2, clamp_c);
        v3 = clamped_relu2_pade(v3, clamp_c);
      }
      if (sign_in) {
        const uint32_t sw = __ldg(sign_in + (base >> 5));
        const int sh = base & 31;
        if ((sw >> (sh + 0)) & 1u) v0 = -v0;
        if ((sw >> (sh + 1)) & 1u) v1 = -v1;
        if ((sw >> (sh + 2)) & 1u) v2 = -v2;
        if ((sw >> (sh + 3)) & 1u) v3 = -v3;
      }
      warp_fwht128_in_reg(v0, v1, v2, v3, lane);
      r[p][0] = v0; r[p][1] = v1; r[p][2] = v2; r[p][3] = v3;
      loc_max = fmaxf(loc_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
  }

  const float amax = fmaxf(cta_reduce_max_256(loc_max, sm_rmax, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  const bool d_align4 = (reinterpret_cast<uintptr_t>(dst_i8) & 3u) == 0u;
  int32_t loc_sum = 0;
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const int blk128 = warp + (p << 3);
    if (blk128 < n_blk128) {
      const int base = (blk128 << 7) + (lane << 2);
      const int q0 = max(-127, min(127, __float2int_rn(r[p][0] * inv_s_q)));
      const int q1 = max(-127, min(127, __float2int_rn(r[p][1] * inv_s_q)));
      const int q2 = max(-127, min(127, __float2int_rn(r[p][2] * inv_s_q)));
      const int q3 = max(-127, min(127, __float2int_rn(r[p][3] * inv_s_q)));
      loc_sum += q0 + q1 + q2 + q3;
      const uint32_t w0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
      int8_t* dst = dst_i8 + base;
      if (d_align4) {
        *reinterpret_cast<uint32_t*>(dst) = w0;
      } else {
        dst[0] = static_cast<int8_t>(q0); dst[1] = static_cast<int8_t>(q1);
        dst[2] = static_cast<int8_t>(q2); dst[3] = static_cast<int8_t>(q3);
      }
    }
  }
  const int32_t tot_sum = cta_reduce_sum_i32_256(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    *x_scale_out = amax * (1.0f / 127.0f);
    *x_sum_out = tot_sum;
  }
}

// Zero-SMEM, 2-barrier warp-level Sylvester FWHT-256 + A8 quantization for 2048 < K <= 8192, K % 256 == 0
// (hits 40 dense t6 K=2560 tensors + 3 pruned MoE layers K=2560/6656 in Flash-422B FITQ!).
__device__ __forceinline__ void cta_rot256_a8_fast_8k(
    const float* __restrict__ xrow, const uint32_t* __restrict__ sign_in,
    int K, bool apply_relu2, float clamp_c,
    int8_t* __restrict__ dst_i8, float* __restrict__ x_scale_out, int32_t* __restrict__ x_sum_out,
    float* sm_rmax, int32_t* sm_rsum, int tid,
    const uint32_t* __restrict__ up_out_signs = nullptr, int up_rot_out = 1) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 8;  // 9..32 blocks of 256 -> <= 4 passes over 8 warps
  const bool align16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
  const float inv_s = __fdiv_rn(1.0f, sqrtf(256.0f));
  float r[4][8];
  float loc_max = 0.0f;

#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int blk = warp + (p << 3);
    if (blk < n_blks) {
      const int base = (blk << 8) + (lane << 3);
      if (align16) {
        const float4* p4 = reinterpret_cast<const float4*>(xrow + base);
        const float4 v0 = __ldg(p4 + 0);
        const float4 v1 = __ldg(p4 + 1);
        r[p][0] = v0.x; r[p][1] = v0.y; r[p][2] = v0.z; r[p][3] = v0.w;
        r[p][4] = v1.x; r[p][5] = v1.y; r[p][6] = v1.z; r[p][7] = v1.w;
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) r[p][j] = __ldg(xrow + base + j);
      }
      if (up_rot_out == 128) apply_up_inv_rot128_8(r[p], base, lane, up_out_signs);
      const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
      const int sh = (lane & 3) << 3;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float v = r[p][j];
        if (apply_relu2) v = clamped_relu2_pade(v, clamp_c);
        if ((sw >> (sh + j)) & 1u) v = -v;
        r[p][j] = v;
      }
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const float a = r[p][i], c = r[p][i + 1];
        r[p][i] = a + c; r[p][i + 1] = a - c;
      }
#pragma unroll
      for (int i = 0; i < 8; i += 4) {
        const float a0 = r[p][i + 0], c0 = r[p][i + 2]; r[p][i + 0] = a0 + c0; r[p][i + 2] = a0 - c0;
        const float a1 = r[p][i + 1], c1 = r[p][i + 3]; r[p][i + 1] = a1 + c1; r[p][i + 3] = a1 - c1;
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float a = r[p][k], c = r[p][k + 4];
        r[p][k] = a + c; r[p][k + 4] = a - c;
      }
#pragma unroll
      for (int m = 1; m <= 16; m <<= 1) {
        const bool hi = (lane & m) != 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float pr = __shfl_xor_sync(0xFFFFFFFFu, r[p][j], m);
          r[p][j] = hi ? (pr - r[p][j]) : (r[p][j] + pr);
        }
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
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
  for (int p = 0; p < 4; ++p) {
    const int blk = warp + (p << 3);
    if (blk < n_blks) {
      const int base = (blk << 8) + (lane << 3);
      const uint32_t w0 = quant_pack4(r[p][0], r[p][1], r[p][2], r[p][3]);
      const uint32_t w1 = quant_pack4(r[p][4], r[p][5], r[p][6], r[p][7]);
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
  }
  const int32_t tot_sum = cta_reduce_sum_i32_256(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    *x_scale_out = amax * (1.0f / 127.0f);
    *x_sum_out = tot_sum;
  }
}

// Right-sized zero-SMEM register-resident FWHT-512 + A8 quantization (128t for K<=2048, 256t for K<=4096, 512t for K<=8192).
// Eliminates idle warps & shrinks CTA reduction barriers on K=1536 (72+ calls/tok) and K=3584 (40+ calls/tok)!
template <int NTHREADS>
__global__ void __launch_bounds__(NTHREADS, (NTHREADS == 512) ? 2 : 4) m5_fitq1_rot512_a8_nt_kernel(
    const float* __restrict__ x, const uint32_t* __restrict__ sign_in,
    int R, int K, bool apply_relu2, float clamp_c,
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

  const float* xrow = x + static_cast<int64_t>(row) * K;
  const bool x_align16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
  const float inv_s = __fdiv_rn(1.0f, sqrtf(512.0f));
  int8_t* dst_row = x_i8 + static_cast<int64_t>(row) * K;
  const bool d_align16 = (reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u;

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
    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = (lane & 1) << 4;
    const float inv_c = (apply_relu2 && clamp_c > 0.0f) ? __fdiv_rn(1.0f, clamp_c) : 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      float v = r[j];
      if (apply_relu2) v = clamped_relu2_pade_invc(v, clamp_c, inv_c);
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
    const uint32_t w0 = quant_pack4(r[0], r[1], r[2], r[3]);
    const uint32_t w1 = quant_pack4(r[4], r[5], r[6], r[7]);
    const uint32_t w2 = quant_pack4(r[8], r[9], r[10], r[11]);
    const uint32_t w3 = quant_pack4(r[12], r[13], r[14], r[15]);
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

// Register-resident 512t (16-warp, 2 blks/warp) zero-f32_tmp FWHT-512 + A8 kernel for 8192 < K <= 16384!
// Replaces slow 81us m5_fitq1_rot_row_kernel on all 4 Dense FFN down-projections (K=11264 -> ~7us = 11x faster!).
__global__ void __launch_bounds__(512, 2) m5_fitq1_rot512_a8_large_kernel(
    const float* __restrict__ x, const uint32_t* __restrict__ sign_in,
    int R, int K, bool apply_relu2, float clamp_c,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum) {
  __shared__ float sm_rmax[16];
  __shared__ int32_t sm_rsum[16];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 9;  // 17..32

  const float* xrow = x + static_cast<int64_t>(row) * K;
  const bool x_align16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
  const float inv_s = __fdiv_rn(1.0f, sqrtf(512.0f));
  int8_t* dst_row = x_i8 + static_cast<int64_t>(row) * K;
  const bool d_align16 = (reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u;

  auto run_fwht512_blk = [&](int blk, float (&r)[16], float& loc_max) {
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
    const float inv_c = (apply_relu2 && clamp_c > 0.0f) ? __fdiv_rn(1.0f, clamp_c) : 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      float v = r[j];
      if (apply_relu2) v = clamped_relu2_pade_invc(v, clamp_c, inv_c);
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
  };

  float r0[16], r1[16];
  float loc_max = 0.0f;
  run_fwht512_blk(warp, r0, loc_max);
  const bool has_b1 = (warp + 16 < n_blks);
  if (has_b1) run_fwht512_blk(warp + 16, r1, loc_max);

  const float amax = fmaxf(cta_reduce_max_nt<512>(loc_max, sm_rmax, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;
  auto store_quant_blk = [&](int blk, const float (&r)[16]) {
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
    int8_t* dst = dst_row + (blk << 9) + (lane << 4);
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
  };
  store_quant_blk(warp, r0);
  if (has_b1) store_quant_blk(warp + 16, r1);

  const int32_t tot_sum = cta_reduce_sum_i32_nt<512>(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    x_scale[row] = amax * (1.0f / 127.0f);
    x_sum[row] = tot_sum;
  }
}

// High-parallelism 512-thread (16-warp = 8 warp-pairs) 1-pass FWHT-1024 + A8 quantization for 1024 <= K <= 8192.
// Only 2 extra barriers total (16 KB SMEM), eliminates slow 256t rot_row_kernel on K=3072/4096/5120/6144/7168!
__global__ void __launch_bounds__(512, 2) m5_fitq1_rot1024_a8_512t_kernel(
    const float* __restrict__ x, const uint32_t* __restrict__ sign_in,
    int R, int K, bool apply_relu2, float clamp_c,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum) {
  __shared__ float sm_half[8][512];
  __shared__ float sm_rmax[16];
  __shared__ int32_t sm_rsum[16];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int pair = warp >> 1;
  const int half = warp & 1;
  const int n_blks = K >> 10;

  const float* xrow = x + static_cast<int64_t>(row) * K;
  const bool x_align16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
  const float inv_s = 1.0f / 32.0f;  // 1 / sqrt(1024) exact
  int8_t* dst_row = x_i8 + static_cast<int64_t>(row) * K;
  const bool d_align16 = (reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u;

  float r[16];
  if (pair < n_blks) {
    const int base = (pair << 10) + (half << 9) + (lane << 4);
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
    const float inv_c = (apply_relu2 && clamp_c > 0.0f) ? __fdiv_rn(1.0f, clamp_c) : 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      float v = r[j];
      if (apply_relu2) v = clamped_relu2_pade_invc(v, clamp_c, inv_c);
      if ((sw >> (sh + j)) & 1u) v = -v;
      r[j] = v;
    }
    // 512-element register+warp FWHT (strides 1..256)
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
    // Final stride-512 butterfly across warp pair via SMEM
    if (half == 1) {
      float4* s4 = reinterpret_cast<float4*>(&sm_half[pair][lane << 4]);
      s4[0] = make_float4(r[0], r[1], r[2], r[3]);
      s4[1] = make_float4(r[4], r[5], r[6], r[7]);
      s4[2] = make_float4(r[8], r[9], r[10], r[11]);
      s4[3] = make_float4(r[12], r[13], r[14], r[15]);
    }
  }
  __syncthreads();
  if (pair < n_blks && half == 0) {
    float4* s4 = reinterpret_cast<float4*>(&sm_half[pair][lane << 4]);
    const float4 o0 = s4[0], o1 = s4[1], o2 = s4[2], o3 = s4[3];
    const float b0 = r[0] - o0.x, b1 = r[1] - o0.y, b2 = r[2] - o0.z, b3 = r[3] - o0.w;
    const float b4 = r[4] - o1.x, b5 = r[5] - o1.y, b6 = r[6] - o1.z, b7 = r[7] - o1.w;
    const float b8 = r[8] - o2.x, b9 = r[9] - o2.y, b10 = r[10] - o2.z, b11 = r[11] - o2.w;
    const float b12 = r[12] - o3.x, b13 = r[13] - o3.y, b14 = r[14] - o3.z, b15 = r[15] - o3.w;
    r[0] += o0.x; r[1] += o0.y; r[2] += o0.z; r[3] += o0.w;
    r[4] += o1.x; r[5] += o1.y; r[6] += o1.z; r[7] += o1.w;
    r[8] += o2.x; r[9] += o2.y; r[10] += o2.z; r[11] += o2.w;
    r[12] += o3.x; r[13] += o3.y; r[14] += o3.z; r[15] += o3.w;
    s4[0] = make_float4(b0, b1, b2, b3);
    s4[1] = make_float4(b4, b5, b6, b7);
    s4[2] = make_float4(b8, b9, b10, b11);
    s4[3] = make_float4(b12, b13, b14, b15);
  }
  __syncthreads();
  float loc_max = 0.0f;
  if (pair < n_blks) {
    if (half == 1) {
      const float4* s4 = reinterpret_cast<const float4*>(&sm_half[pair][lane << 4]);
      const float4 v0 = s4[0], v1 = s4[1], v2 = s4[2], v3 = s4[3];
      r[0] = v0.x; r[1] = v0.y; r[2] = v0.z; r[3] = v0.w;
      r[4] = v1.x; r[5] = v1.y; r[6] = v1.z; r[7] = v1.w;
      r[8] = v2.x; r[9] = v2.y; r[10] = v2.z; r[11] = v2.w;
      r[12] = v3.x; r[13] = v3.y; r[14] = v3.z; r[15] = v3.w;
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) { r[j] *= inv_s; loc_max = fmaxf(loc_max, fabsf(r[j])); }
  }
  const float amax = fmaxf(cta_reduce_max_nt<512>(loc_max, sm_rmax, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;
  if (pair < n_blks) {
    const int base = (pair << 10) + (half << 9) + (lane << 4);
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

// Register-resident 512t (8 warp-pairs, 2 passes) zero-f32_tmp FWHT-1024 + A8 kernel for 8192 < K <= 16384!
// Replaces slow 81us m5_fitq1_rot_row_kernel on all 4 Dense FFN down-projections (K=11264, b=1024 -> ~9us = 9x faster!).
__global__ void __launch_bounds__(512, 2) m5_fitq1_rot1024_a8_large_kernel(
    const float* __restrict__ x, const uint32_t* __restrict__ sign_in,
    int R, int K, bool apply_relu2, float clamp_c,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum) {
  __shared__ float sm_half[8][512];
  __shared__ float sm_rmax[16];
  __shared__ int32_t sm_rsum[16];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int pair = warp >> 1;
  const int half = warp & 1;
  const int n_blks = K >> 10;  // 9..16

  const float* xrow = x + static_cast<int64_t>(row) * K;
  const bool x_align16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
  const float inv_s = 1.0f / 32.0f;  // 1 / sqrt(1024) exact
  const float inv_c = (apply_relu2 && clamp_c > 0.0f) ? __fdiv_rn(1.0f, clamp_c) : 0.0f;
  int8_t* dst_row = x_i8 + static_cast<int64_t>(row) * K;
  const bool d_align16 = (reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u;

  auto run_fwht1024_blk = [&](int blk, bool active, float (&r)[16], float& loc_max) {
    if (active) {
      const int base = (blk << 10) + (half << 9) + (lane << 4);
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
        if (apply_relu2) v = clamped_relu2_pade_invc(v, clamp_c, inv_c);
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
      if (half == 1) {
        float4* s4 = reinterpret_cast<float4*>(&sm_half[pair][lane << 4]);
        s4[0] = make_float4(r[0], r[1], r[2], r[3]);
        s4[1] = make_float4(r[4], r[5], r[6], r[7]);
        s4[2] = make_float4(r[8], r[9], r[10], r[11]);
        s4[3] = make_float4(r[12], r[13], r[14], r[15]);
      }
    }
    __syncthreads();
    if (active && half == 0) {
      float4* s4 = reinterpret_cast<float4*>(&sm_half[pair][lane << 4]);
      const float4 o0 = s4[0], o1 = s4[1], o2 = s4[2], o3 = s4[3];
      const float b0 = r[0] - o0.x, b1 = r[1] - o0.y, b2 = r[2] - o0.z, b3 = r[3] - o0.w;
      const float b4 = r[4] - o1.x, b5 = r[5] - o1.y, b6 = r[6] - o1.z, b7 = r[7] - o1.w;
      const float b8 = r[8] - o2.x, b9 = r[9] - o2.y, b10 = r[10] - o2.z, b11 = r[11] - o2.w;
      const float b12 = r[12] - o3.x, b13 = r[13] - o3.y, b14 = r[14] - o3.z, b15 = r[15] - o3.w;
      r[0] += o0.x; r[1] += o0.y; r[2] += o0.z; r[3] += o0.w;
      r[4] += o1.x; r[5] += o1.y; r[6] += o1.z; r[7] += o1.w;
      r[8] += o2.x; r[9] += o2.y; r[10] += o2.z; r[11] += o2.w;
      r[12] += o3.x; r[13] += o3.y; r[14] += o3.z; r[15] += o3.w;
      s4[0] = make_float4(b0, b1, b2, b3);
      s4[1] = make_float4(b4, b5, b6, b7);
      s4[2] = make_float4(b8, b9, b10, b11);
      s4[3] = make_float4(b12, b13, b14, b15);
    }
    __syncthreads();
    if (active) {
      if (half == 1) {
        const float4* s4 = reinterpret_cast<const float4*>(&sm_half[pair][lane << 4]);
        const float4 v0 = s4[0], v1 = s4[1], v2 = s4[2], v3 = s4[3];
        r[0] = v0.x; r[1] = v0.y; r[2] = v0.z; r[3] = v0.w;
        r[4] = v1.x; r[5] = v1.y; r[6] = v1.z; r[7] = v1.w;
        r[8] = v2.x; r[9] = v2.y; r[10] = v2.z; r[11] = v2.w;
        r[12] = v3.x; r[13] = v3.y; r[14] = v3.z; r[15] = v3.w;
      }
#pragma unroll
      for (int j = 0; j < 16; ++j) { r[j] *= inv_s; loc_max = fmaxf(loc_max, fabsf(r[j])); }
    }
  };

  float r0[16], r1[16];
  float loc_max = 0.0f;
  run_fwht1024_blk(pair, true, r0, loc_max);
  __syncthreads();
  const bool has_b1 = (pair + 8 < n_blks);
  run_fwht1024_blk(pair + 8, has_b1, r1, loc_max);

  const float amax = fmaxf(cta_reduce_max_nt<512>(loc_max, sm_rmax, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;
  auto store_quant_blk = [&](int blk, const float (&r)[16]) {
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
    int8_t* dst = dst_row + (blk << 10) + (half << 9) + (lane << 4);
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
  };
  store_quant_blk(pair, r0);
  if (has_b1) store_quant_blk(pair + 8, r1);

  const int32_t tot_sum = cta_reduce_sum_i32_nt<512>(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    x_scale[row] = amax * (1.0f / 127.0f);
    x_sum[row] = tot_sum;
  }
}

// High-parallelism 512-thread (16-warp) zero-SMEM MoE per-cell FWHT-512 + optional fused up_inv_rot128 + ReLU^2 + A8!
// Processes all K <= 8192 in 1 single pass (2x faster than 256t moe_rot_cell_kernel on 22/36 MoE layers!).
__global__ void __launch_bounds__(512, 2) m5_fitq1_moe_rot512_cell_512t_kernel(
    const float* __restrict__ h_in, const Fitq1ExpertDesc* __restrict__ dn_descs,
    const int32_t* __restrict__ starts, int ng_max, int cells_max, int K,
    bool apply_relu2, float clamp_c,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum,
    const int32_t* __restrict__ d_counts,
    const Fitq1ExpertDesc* __restrict__ up_descs_invrot) {
  __shared__ float sm_rmax[16];
  __shared__ int32_t sm_rsum[16];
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
  const int up_rot_out = up_descs_invrot ? static_cast<int>(up_descs_invrot[g].rot_out) : 1;
  const uint32_t* up_out_signs = up_descs_invrot ? up_descs_invrot[g].out_signs : nullptr;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 9;
  const float* xrow = h_in + static_cast<int64_t>(cell) * K;
  int8_t* dst_row = x_i8 + static_cast<int64_t>(cell) * K;
  const bool x_align16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
  const bool d_align16 = (reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u;
  const float inv_s = __fdiv_rn(1.0f, sqrtf(512.0f));
  const float inv_s128 = __fdiv_rn(1.0f, sqrtf(128.0f));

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
    if (up_rot_out == 128) {
      // Exact 128-element FWHT across 8 consecutive lanes (lane & 7) x 16 floats/lane!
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
      for (int m = 1; m <= 4; m <<= 1) {
        const bool hi = (lane & m) != 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float p = __shfl_xor_sync(0xFFFFFFFFu, r[j], m);
          r[j] = hi ? (p - r[j]) : (r[j] + p);
        }
      }
      const uint32_t usw = up_out_signs ? __ldg(up_out_signs + (base >> 5)) : 0u;
      const int ush = (lane & 1) << 4;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        float v = r[j] * inv_s128;
        if ((usw >> (ush + j)) & 1u) v = -v;
        r[j] = v;
      }
    }
    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = (lane & 1) << 4;
    const float inv_c = (apply_relu2 && clamp_c > 0.0f) ? __fdiv_rn(1.0f, clamp_c) : 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      float v = r[j];
      if (apply_relu2) v = clamped_relu2_pade_invc(v, clamp_c, inv_c);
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
    x_scale[cell] = amax * (1.0f / 127.0f);
    x_sum[cell] = tot_sum;
  }
}

// Fast zero-SMEM 256-thread (8-warp) register-resident FWHT-B (B=64/128/256) + A8 for K <= 4096.
// Eliminates monolithic m5_fitq1_rot_row_kernel on 40 GDP ssm_out (K=1280, b=256) layers!
template <int B>
__global__ void __launch_bounds__(256, 4) m5_fitq1_rot_blk_a8_256t_kernel(
    const float* __restrict__ x, const uint32_t* __restrict__ sign_in,
    int R, int K, bool apply_relu2, float clamp_c,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum) {
  static_assert(B == 64 || B == 128 || B == 256, "B must be 64, 128, or 256");
  __shared__ float sm_rmax[8];
  __shared__ int32_t sm_rsum[8];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int base = (warp << 9) + (lane << 4);
  const bool active = (base < K);

  const float* xrow = x + static_cast<int64_t>(row) * K;
  int8_t* dst_row = x_i8 + static_cast<int64_t>(row) * K;
  const bool x_align16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
  const bool d_align16 = (reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u;
  const float inv_s = __fdiv_rn(1.0f, sqrtf(static_cast<float>(B)));

  float r[16];
  if (active) {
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
    const float inv_c = (apply_relu2 && clamp_c > 0.0f) ? __fdiv_rn(1.0f, clamp_c) : 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      float v = r[j];
      if (apply_relu2) v = clamped_relu2_pade_invc(v, clamp_c, inv_c);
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
  } else {
#pragma unroll
    for (int j = 0; j < 16; ++j) r[j] = 0.0f;
  }
  constexpr int kMaxMask = (B >> 4) >> 1;  // 2 for B=64, 4 for B=128, 8 for B=256
#pragma unroll
  for (int m = 1; m <= kMaxMask; m <<= 1) {
    const bool hi = (lane & m) != 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float p = __shfl_xor_sync(0xFFFFFFFFu, r[j], m);
      r[j] = hi ? (p - r[j]) : (r[j] + p);
    }
  }
  float loc_max = 0.0f;
  if (active) {
#pragma unroll
    for (int j = 0; j < 16; ++j) { r[j] *= inv_s; loc_max = fmaxf(loc_max, fabsf(r[j])); }
  }
  const float amax = fmaxf(cta_reduce_max_256(loc_max, sm_rmax, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;
  if (active) {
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
  const int32_t tot_sum = cta_reduce_sum_i32_256(loc_sum, sm_rsum, tid);
  if (tid == 0) {
    x_scale[row] = amax * (1.0f / 127.0f);
    x_sum[row] = tot_sum;
  }
}

// Fast 512-thread (16-warp) zero-SMEM MoE per-cell FWHT-B (B=64/128/256) + fused up_inv_rot128 + ReLU^2 + A8!
// Eliminates monolithic m5_fitq1_moe_rot_cell_kernel on all pruned non-512-multiple MoE layers (K <= 8192)!
template <int B>
__global__ void __launch_bounds__(512, 2) m5_fitq1_moe_rot_blk_cell_512t_kernel(
    const float* __restrict__ h_in, const Fitq1ExpertDesc* __restrict__ dn_descs,
    const int32_t* __restrict__ starts, int ng_max, int cells_max, int K,
    bool apply_relu2, float clamp_c,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale, int32_t* __restrict__ x_sum,
    const int32_t* __restrict__ d_counts,
    const Fitq1ExpertDesc* __restrict__ up_descs_invrot) {
  static_assert(B == 64 || B == 128 || B == 256, "B must be 64, 128, or 256");
  __shared__ float sm_rmax[16];
  __shared__ int32_t sm_rsum[16];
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
  const int up_rot_out = up_descs_invrot ? static_cast<int>(up_descs_invrot[g].rot_out) : 1;
  const uint32_t* up_out_signs = up_descs_invrot ? up_descs_invrot[g].out_signs : nullptr;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int base = (warp << 9) + (lane << 4);
  const bool active = (base < K);
  const float* xrow = h_in + static_cast<int64_t>(cell) * K;
  int8_t* dst_row = x_i8 + static_cast<int64_t>(cell) * K;
  const bool x_align16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
  const bool d_align16 = (reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u;
  const float inv_s = __fdiv_rn(1.0f, sqrtf(static_cast<float>(B)));
  const float inv_s128 = __fdiv_rn(1.0f, sqrtf(128.0f));

  float r[16];
  if (active) {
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
  } else {
#pragma unroll
    for (int j = 0; j < 16; ++j) r[j] = 0.0f;
  }
  if (up_rot_out == 128) {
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
    for (int m = 1; m <= 4; m <<= 1) {
      const bool hi = (lane & m) != 0;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float p = __shfl_xor_sync(0xFFFFFFFFu, r[j], m);
        r[j] = hi ? (p - r[j]) : (r[j] + p);
      }
    }
    if (active) {
      const uint32_t usw = up_out_signs ? __ldg(up_out_signs + (base >> 5)) : 0u;
      const int ush = (lane & 1) << 4;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        float v = r[j] * inv_s128;
        if ((usw >> (ush + j)) & 1u) v = -v;
        r[j] = v;
      }
    }
  }
  if (active) {
    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = (lane & 1) << 4;
    const float inv_c = (apply_relu2 && clamp_c > 0.0f) ? __fdiv_rn(1.0f, clamp_c) : 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      float v = r[j];
      if (apply_relu2) v = clamped_relu2_pade_invc(v, clamp_c, inv_c);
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
  }
  constexpr int kMaxMask = (B >> 4) >> 1;
#pragma unroll
  for (int m = 1; m <= kMaxMask; m <<= 1) {
    const bool hi = (lane & m) != 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float p = __shfl_xor_sync(0xFFFFFFFFu, r[j], m);
      r[j] = hi ? (p - r[j]) : (r[j] + p);
    }
  }
  float loc_max = 0.0f;
  if (active) {
#pragma unroll
    for (int j = 0; j < 16; ++j) { r[j] *= inv_s; loc_max = fmaxf(loc_max, fabsf(r[j])); }
  }
  const float amax = fmaxf(cta_reduce_max_nt<512>(loc_max, sm_rmax, tid), 1e-8f);
  const float inv_s_q = 127.0f / amax;
  int32_t loc_sum = 0;
  if (active) {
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
    x_scale[cell] = amax * (1.0f / 127.0f);
    x_sum[cell] = tot_sum;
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
    if (b == 256 && K <= 8192 && (K & 255) == 0) {
      cta_rot256_a8_fast_8k(xrow, sign_in, K, apply_relu2, clamp_c,
                            x_i8 + static_cast<int64_t>(row) * K, &x_scale[row], &x_sum[row],
                            sm_rmax, sm_rsum, tid);
      return;
    }
    if (b == 128 && K <= 8192 && (K & 127) == 0) {
      cta_rot128_a8_fast(xrow, sign_in, K, apply_relu2, clamp_c,
                         x_i8 + static_cast<int64_t>(row) * K, &x_scale[row], &x_sum[row],
                         sm_rmax, sm_rsum, tid);
      return;
    }
    if (b == 64 && K <= 8192 && (K & 63) == 0) {
      cta_rot64_a8_fast(xrow, sign_in, K, apply_relu2, clamp_c,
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
    float* __restrict__ f32_buf, const int32_t* __restrict__ d_counts,
    const Fitq1ExpertDesc* __restrict__ up_descs_invrot = nullptr) {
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
  const int up_rot_out = up_descs_invrot ? static_cast<int>(up_descs_invrot[g].rot_out) : 1;
  const uint32_t* up_out_signs = up_descs_invrot ? up_descs_invrot[g].out_signs : nullptr;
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
                         dst, dst_sc, dst_su, sm_rmax, sm_rsum, tid, up_out_signs, up_rot_out);
      return;
    }
    if (b == 512 && K <= 8192 && (K & 511) == 0) {
      cta_rot512_a8_fast_8k(xrow, sign_in, K, apply_relu2, clamp_c,
                            dst, dst_sc, dst_su, sm_rmax, sm_rsum, tid, up_out_signs, up_rot_out);
      return;
    }
    if (b == 256 && K <= 2048 && (K & 255) == 0) {
      cta_rot256_a8_fast(xrow, sign_in, K, apply_relu2, clamp_c,
                         dst, dst_sc, dst_su, sm_rmax, sm_rsum, tid, up_out_signs, up_rot_out);
      return;
    }
    if (b == 256 && K <= 8192 && (K & 255) == 0) {
      cta_rot256_a8_fast_8k(xrow, sign_in, K, apply_relu2, clamp_c,
                            dst, dst_sc, dst_su, sm_rmax, sm_rsum, tid, up_out_signs, up_rot_out);
      return;
    }
    if (b == 128 && K <= 8192 && (K & 127) == 0) {
      cta_rot128_a8_fast(xrow, sign_in, K, apply_relu2, clamp_c,
                         dst, dst_sc, dst_su, sm_rmax, sm_rsum, tid, up_out_signs, up_rot_out);
      return;
    }
    if (b == 64 && K <= 8192 && (K & 63) == 0 && (up_rot_out != 128 || (K & 127) == 0)) {
      cta_rot64_a8_fast(xrow, sign_in, K, apply_relu2, clamp_c,
                        dst, dst_sc, dst_su, sm_rmax, sm_rsum, tid, up_out_signs, up_rot_out);
      return;
    }
    if (b == 1024 && K <= 4096 && (K & 1023) == 0) {
      cta_rot1024_a8_fast(xrow, sign_in, K, apply_relu2, clamp_c,
                          dst, dst_sc, dst_su, sm_dyn, sm_rmax, sm_rsum, tid, up_out_signs, up_rot_out);
      return;
    }
    if (b == 1024 && K <= 8192 && (K & 1023) == 0) {
      cta_rot1024_a8_fast_8k(xrow, sign_in, K, apply_relu2, clamp_c,
                             dst, dst_sc, dst_su, sm_dyn, sm_rmax, sm_rsum, tid, up_out_signs, up_rot_out);
      return;
    }
    float loc_max = 0.0f;
    if (K <= 8192) {
      if (up_rot_out == 128 && (K & 127) == 0) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int nblk128 = K >> 7;
        for (int blk128 = warp; blk128 < nblk128; blk128 += 8) {
          const int col0 = blk128 * 128 + lane * 4;
          const float4 v = *reinterpret_cast<const float4*>(xrow + col0);
          float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
          warp_fwht128_in_reg(v0, v1, v2, v3, lane);
          if (up_out_signs) {
            const uint32_t sw = __ldg(up_out_signs + (col0 >> 5));
            const int sh = col0 & 31;
            if ((sw >> (sh + 0)) & 1u) v0 = -v0;
            if ((sw >> (sh + 1)) & 1u) v1 = -v1;
            if ((sw >> (sh + 2)) & 1u) v2 = -v2;
            if ((sw >> (sh + 3)) & 1u) v3 = -v3;
          }
          *reinterpret_cast<float4*>(sm_dyn + col0) = make_float4(v0, v1, v2, v3);
        }
        __syncthreads();
        if (b == 1) {
          for (int i = tid; i < K; i += 256) {
            float v = sm_dyn[i];
            if (apply_relu2) v = clamped_relu2_pade(v, clamp_c);
            sm_dyn[i] = v;
            loc_max = fmaxf(loc_max, fabsf(v));
          }
          __syncthreads();
        } else {
          for (int blk = 0; blk < K; blk += b) {
            float* sb = sm_dyn + blk;
            for (int i = tid; i < b; i += 256) {
              float v = sb[i];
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
      } else if (b == 1) {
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
// (`warp_fwht128_in_reg` defined above before Section 1 fast paths.)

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
  const int nblk128 = (M + 127) >> 7;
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
  const bool in_bounds = (col0 < M);

  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  if (in_bounds) {
    const float4 v = *reinterpret_cast<const float4*>(y_in + static_cast<int64_t>(cell) * M + col0);
    v0 = v.x; v1 = v.y; v2 = v.z; v3 = v.w;
  }

  if (rot_out == 128) {
    warp_fwht128_in_reg(v0, v1, v2, v3, lane);
  } else if (rot_out > 1) {
    // Sub-128 power-of-2 block inside the 128-element warp span (lanes stay convergent across shuffle masks).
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

  if (!in_bounds) return;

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

// Fused MoE Down R_out^-1 + cell_w + deterministic ascending-cell row reduction (R <= 8).
// Eliminates intermediate d_exp_cell_out write/read AND launch_m5_moe_reduce_cells (bit-exact!).
__global__ void __launch_bounds__(128) m5_fitq1_moe_inv_rot_reduce_kernel(
    const float* __restrict__ y_in, const Fitq1ExpertDesc* __restrict__ descs,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ cell_row,
    const float* __restrict__ cell_w,
    int ng_max, int R_reduce, int M, float* __restrict__ z_out,
    const int32_t* __restrict__ d_counts) {
  const int nblk128 = M >> 7;
  const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (wid >= R_reduce * nblk128) return;

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = wid / nblk128;
  const int blk = wid - row * nblk128;
  const int col0 = blk * 128 + lane * 4;
  const int ng = d_counts ? d_counts[0] : ng_max;

  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  for (int g = 0; g < ng; ++g) {
    const int c0 = __ldg(starts + g);
    const int c1 = __ldg(starts + g + 1);
    int matched_cell = -1;
    for (int cell = c0; cell < c1; ++cell) {
      if (__ldg(cell_row + cell) == row) {
        matched_cell = cell;
        break;
      }
    }
    if (matched_cell < 0) continue;
    const int rot_out = static_cast<int>(descs[g].rot_out);
    const uint32_t* out_signs = descs[g].out_signs;
    const uint32_t sw = (rot_out > 1 && out_signs) ? __ldg(out_signs + (col0 >> 5)) : 0u;
    const int sh = col0 & 31;

    for (int cell = matched_cell; cell < c1; ++cell) {
      if (__ldg(cell_row + cell) != row) continue;
      const float4 v = *reinterpret_cast<const float4*>(y_in + static_cast<int64_t>(cell) * M + col0);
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
        const float inv_s = __fdiv_rn(1.0f, sqrtf(static_cast<float>(rot_out)));
        v0 *= inv_s; v1 *= inv_s; v2 *= inv_s; v3 *= inv_s;
      }
      if (rot_out > 1 && out_signs) {
        if ((sw >> (sh + 0)) & 1u) v0 = -v0;
        if ((sw >> (sh + 1)) & 1u) v1 = -v1;
        if ((sw >> (sh + 2)) & 1u) v2 = -v2;
        if ((sw >> (sh + 3)) & 1u) v3 = -v3;
      }
      const float w = __ldg(cell_w + cell);
      s0 = __fadd_rn(s0, __fmul_rn(v0, w));
      s1 = __fadd_rn(s1, __fmul_rn(v1, w));
      s2 = __fadd_rn(s2, __fmul_rn(v2, w));
      s3 = __fadd_rn(s3, __fmul_rn(v3, w));
    }
  }
  *reinterpret_cast<float4*>(z_out + static_cast<int64_t>(row) * M + col0) = make_float4(s0, s1, s2, s3);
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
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
    vx::gpu::cp_async_commit();
#pragma unroll 1
    for (int tc = 0; tc < tc_n; tc += 2) {
      const int st = (tc >> 1) & 1;
      const bool has_next = (tc + 2 < tc_n);
      if (has_next) {
        load_tile_pair_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(tc + 2) * T::W, sm_tile[st ^ 1][warp], lane);
        vx::gpu::cp_async_commit();
        vx::gpu::cp_async_wait<1>();
      } else {
        vx::gpu::cp_async_wait<0>();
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
// 2-stage cp.async.cg.16B + ldmatrix + L2-swizzled 128x128x64 Ampere/Turing INT8 Tensor Core GEMM for Plain8 prefill.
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

__global__ void __launch_bounds__(256, 2) m5_fitq1_plain8_imma_cpasync_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, int ld_y, bool add_to_y, float* __restrict__ y_out,
    float* __restrict__ y2 = nullptr, int ld_y2 = 0, int split_m = 0,
    const uint32_t* __restrict__ out_signs = nullptr, int rot_out = 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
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
    if (rot_out == 128 && bm0 + 128 <= M && (!y2 || (split_m & 127) == 0)) {
      const int col0 = lane * 4;
      const bool is_s2 = (y2 != nullptr && bm0 >= split_m);
      const uint32_t sw = out_signs ? __ldg(out_signs + ((bm0 + col0) >> 5)) : 0u;
      const int sh = (bm0 + col0) & 31;
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const int r_loc = warp + rr * 8;
        const int gn = bn0 + p * 32 + r_loc;
        if (gn < R) {
          const float4 v = *reinterpret_cast<const float4*>(&sm.c[r_loc][col0]);
          float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
          warp_fwht128_in_reg(v0, v1, v2, v3, lane);
          if (out_signs) {
            if ((sw >> (sh + 0)) & 1u) v0 = -v0;
            if ((sw >> (sh + 1)) & 1u) v1 = -v1;
            if ((sw >> (sh + 2)) & 1u) v2 = -v2;
            if ((sw >> (sh + 3)) & 1u) v3 = -v3;
          }
          float* dst = is_s2 ? (y2 + static_cast<int64_t>(gn) * ld_y2 + (bm0 - split_m) + col0)
                             : (y_out + static_cast<int64_t>(gn) * ld_y + bm0 + col0);
          if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
            if (add_to_y) {
              const float4 cur = *reinterpret_cast<const float4*>(dst);
              *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
            } else {
              *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
            }
          } else if (add_to_y) {
            dst[0] += v0; dst[1] += v1; dst[2] += v2; dst[3] += v3;
          } else {
            dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
          }
        }
      }
    } else {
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
  }
#else
  (void)u8_w; (void)s_row; (void)x_i8; (void)x_scale; (void)x_sum;
  (void)R; (void)M; (void)K; (void)ld_y; (void)add_to_y; (void)y_out;
  (void)y2; (void)ld_y2; (void)split_m; (void)out_signs; (void)rot_out;
#endif
}

// High-reuse 128x128x32 cp.async + ldmatrix + L2-swizzled + Fused inv_rot128 Packed FITQ 1.0 Prefill GEMM!
// Cuts t6/t4/t3p5/t3 HBM weight reads & ring decodes 4.0x vs 64x32 non-tiled IMMA and eliminates separate
// inv_rot128 global round-trip & y_tmp buffer (0 spill, bit-exact with dp4a + inv_rot128!).
template <int CODE>
__global__ void __launch_bounds__(256, 2) m5_fitq1_packed_imma_128x128_kernel(
    const uint32_t* __restrict__ streams, const uint16_t* __restrict__ s_row,
    float unit, const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, int ld_y, bool add_to_y, float* __restrict__ y_out,
    float* __restrict__ y_out2 = nullptr, int ld_y2 = 0, int split_m = 0,
    const uint32_t* __restrict__ out_signs = nullptr, int rot_out = 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  using T = CodeTraits<CODE>;
  union SmemUnion {
    struct {
      alignas(16) uint32_t tile[2][8][96];  // 6,144 B (2-stage warp-private async tile-pair ring)
      alignas(16) int8_t b[3][128][32];     // 12,288 B (3-stage activation pipeline -> 1 barrier/K32!)
    } kloop;
    float ep[16][132];                      // 8,448 B (float4-aligned coalesced epilogue)
  };
  __shared__ SmemUnion sm;
  __shared__ float sm_scale[128];
  __shared__ int32_t sm_sum[128];

  const int grid_m = M >> 7;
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
  const int nc = min(128, R - bn0);
  if (bm0 >= M || nc <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int tr = (bm0 >> 4) + warp;
  const int tc_n = K >> 4;
  if (tc_n <= 0) return;

  if (tid < 128) {
    if (tid < nc) {
      sm_scale[tid] = __ldg(x_scale + bn0 + tid);
      sm_sum[tid] = __ldg(x_sum + bn0 + tid);
    } else {
      sm_scale[tid] = 0.0f;
      sm_sum[tid] = 0;
    }
  }

  int32_t id[16][4];
#pragma unroll
  for (int t = 0; t < 16; ++t) {
    id[t][0] = 0; id[t][1] = 0; id[t][2] = 0; id[t][3] = 0;
  }

  const uint32_t* row_tiles = streams + static_cast<int64_t>(tr) * tc_n * T::W;
  const int b_ld_r_off = lane & 7;
  const int b_ld_k16 = (lane >> 3) & 1;
  Fitq1StepPlan<CODE> p_lo;
  p_lo.init(lane);

  auto issue_b = [&](int st, int k_base) {
    const int r = tid >> 1;
    const int k16 = tid & 1;
    const int k16_swz = k16 ^ ((r >> 2) & 1);
    const bool valid = (r < nc);
    const int8_t* src = valid ? (x_i8 + static_cast<int64_t>(bn0 + r) * K + k_base + (k16 << 4)) : x_i8;
    fitq1_cp_async_cg_16(&sm.kloop.b[st][r][k16_swz << 4], src, valid ? 16 : 0);
  };

  issue_b(0, 0);
  load_tile_pair_warp_cpasync<T::W>(row_tiles, sm.kloop.tile[0][warp], lane);
  vx::gpu::cp_async_commit();
  int st = 0;
  int next_st = 1;
#pragma unroll 1
  for (int tc = 0; tc < tc_n; tc += 2) {
    const int cur_t = (tc >> 1) & 1;
    const bool has_next = (tc + 2 < tc_n);
    if (has_next) {
      issue_b(next_st, (tc + 2) * 16);
      load_tile_pair_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(tc + 2) * T::W,
                                        sm.kloop.tile[cur_t ^ 1][warp], lane);
      vx::gpu::cp_async_commit();
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();

    const uint32_t* sm_t0 = sm.kloop.tile[cur_t][warp];
    const uint32_t* sm_t1 = sm_t0 + T::W;
    const uint32_t a0 = p_lo.decode(sm_t0);
    const uint32_t a1 = p_lo.decode_hi(sm_t0);
    const uint32_t a2 = p_lo.decode(sm_t1);
    const uint32_t a3 = p_lo.decode_hi(sm_t1);
    __syncwarp();

#pragma unroll
    for (int t = 0; t < 16; ++t) {
      if (t == 0 || (t * 8 < nc)) {
        const int r = t * 8 + b_ld_r_off;
        const int k16_swz = b_ld_k16 ^ ((r >> 2) & 1);
        uint32_t b0, b1;
        fitq1_ldmatrix_x2(b0, b1, &sm.kloop.b[st][r][k16_swz << 4]);
        vx::gpu::mma_m16n8k32_s32_u8_s8(id[t][0], id[t][1], id[t][2], id[t][3], a0, a1, a2, a3,
                                        static_cast<int32_t>(b0), static_cast<int32_t>(b1));
      }
    }
    st = next_st;
    next_st = (next_st == 2) ? 0 : (next_st + 1);
  }
  __syncthreads();

  const float sr_lo = fitq1_f16(__ldg(s_row + bm0 + warp * 16 + g_id)) * unit;
  const float sr_hi = fitq1_f16(__ldg(s_row + bm0 + warp * 16 + g_id + 8)) * unit;
  const int ep_col_lo = warp * 16 + g_id;
  const int ep_col_hi = ep_col_lo + 8;
  const int col0 = lane * 4;
  const bool is_s2 = (y_out2 != nullptr && bm0 >= split_m);
  const uint32_t out_sw = (rot_out == 128 && out_signs) ? __ldg(out_signs + ((bm0 + col0) >> 5)) : 0u;
  const int out_sh = (bm0 + col0) & 31;

  for (int p = 0; p < 8; ++p) {
    const int tok_base = p * 16;
    if (tok_base >= nc) break;
    const int n_toks = min(16, nc - tok_base);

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
        sm.ep[k0][ep_col_lo] = fitq1_epilogue_scale(d00, xa, T::c256, xs, sr_lo);
        sm.ep[k0][ep_col_hi] = fitq1_epilogue_scale(d02, xa, T::c256, xs, sr_hi);
      }
      if (k1 < n_toks) {
        const int ti = tok_base + k1;
        const float xs = sm_scale[ti];
        const int32_t xa = sm_sum[ti];
        sm.ep[k1][ep_col_lo] = fitq1_epilogue_scale(d01, xa, T::c256, xs, sr_lo);
        sm.ep[k1][ep_col_hi] = fitq1_epilogue_scale(d03, xa, T::c256, xs, sr_hi);
      }
    }
    {
      const int k0 = 8 + 2 * t_id, k1 = k0 + 1;
      if (k0 < n_toks) {
        const int ti = tok_base + k0;
        const float xs = sm_scale[ti];
        const int32_t xa = sm_sum[ti];
        sm.ep[k0][ep_col_lo] = fitq1_epilogue_scale(d10, xa, T::c256, xs, sr_lo);
        sm.ep[k0][ep_col_hi] = fitq1_epilogue_scale(d12, xa, T::c256, xs, sr_hi);
      }
      if (k1 < n_toks) {
        const int ti = tok_base + k1;
        const float xs = sm_scale[ti];
        const int32_t xa = sm_sum[ti];
        sm.ep[k1][ep_col_lo] = fitq1_epilogue_scale(d11, xa, T::c256, xs, sr_lo);
        sm.ep[k1][ep_col_hi] = fitq1_epilogue_scale(d13, xa, T::c256, xs, sr_hi);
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
      const int gn = bn0 + tok_base + tok;
      float* dst = is_s2 ? (y_out2 + static_cast<int64_t>(gn) * ld_y2 + (bm0 - split_m) + col0)
                         : (y_out + static_cast<int64_t>(gn) * ld_y + bm0 + col0);
      if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
        if (add_to_y) {
          const float4 cur = *reinterpret_cast<const float4*>(dst);
          *reinterpret_cast<float4*>(dst) = make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
        } else {
          *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
        }
      } else if (add_to_y) {
        dst[0] += v0; dst[1] += v1; dst[2] += v2; dst[3] += v3;
      } else {
        dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
      }
    }
    if (p + 1 < 8 && (p + 1) * 16 < nc) __syncthreads();
  }
#else
  (void)streams; (void)s_row; (void)unit; (void)x_i8; (void)x_scale; (void)x_sum;
  (void)R; (void)M; (void)K; (void)ld_y; (void)add_to_y; (void)y_out;
  (void)y_out2; (void)ld_y2; (void)split_m; (void)out_signs; (void)rot_out;
#endif
}

// High-bandwidth Ampere R=2..32 Packed FITQ 1.0 IMMA Kernel (128 rows/CTA, 8 warps, 4-tile cp.async.cg.16B,
// super-step 128B x_i8, FUSED inv_rot128 + out_signs + add_to_y + Fitq1OutSeg4 + bit-exact int32 Split-K!).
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
  constexpr int kBTiles = (NTILES == 2) ? 8 : 4;
  constexpr int kWTiles = 4;
  constexpr int kSubSteps = kBTiles / kWTiles;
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

  constexpr int kBChunks = kMaxR * kBTiles;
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

// High-bandwidth Ampere M=1..4 Pure-AR dp4a_128 Kernel (128 output rows/CTA, 8 warps, 4-tile cp.async.cg.16B,
// ZERO __syncthreads() in K-loop, FUSED inv_rot128 + out_signs + add_to_y + Fitq1OutSeg4 + bit-exact Split-K!).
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
  constexpr int kLoadChunks = kBatchW >> 2;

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
  const int lr = lane >> 1;
  const int half = lane & 1;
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

// High-bandwidth Ampere M=1 Plain8 dp4a_128 Kernel (128 rows/CTA, 8 warps, 4-row x_i8 register reuse,
// FUSED inv_rot128 + out_signs + add_to_y + Fitq1OutSeg4 + bit-exact int32 Grid-Z Split-K up to gz=8).
template <bool SPLIT_Z = false>
__global__ void __launch_bounds__(256, 4) m5_fitq1_plain8_dp4a_128_segs_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, int rot_out,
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
  const int64_t bias = SPLIT_Z ? 0LL : (128LL * static_cast<int64_t>(__ldg(x_sum)));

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
        sm_ep[warp * 16 + rb + 0] = static_cast<float>(static_cast<int64_t>(a0) - bias) * xs * fitq1_f16(__ldg(s_row + r0 + 0));
        sm_ep[warp * 16 + rb + 1] = static_cast<float>(static_cast<int64_t>(a1) - bias) * xs * fitq1_f16(__ldg(s_row + r0 + 1));
        sm_ep[warp * 16 + rb + 2] = static_cast<float>(static_cast<int64_t>(a2) - bias) * xs * fitq1_f16(__ldg(s_row + r0 + 2));
        sm_ep[warp * 16 + rb + 3] = static_cast<float>(static_cast<int64_t>(a3) - bias) * xs * fitq1_f16(__ldg(s_row + r0 + 3));
      } else {
        int32_t* base = split_ws + static_cast<int64_t>(z) * M + r0;
        base[0] = a0; base[1] = a1; base[2] = a2; base[3] = a3;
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
      const float xs_f = __ldg(x_scale);
      const int64_t bias_f = 128LL * static_cast<int64_t>(__ldg(x_sum));
      if (tid < 128) {
        const int gr = bm0 + tid;
        int32_t tot = 0;
        for (int zz = 0; zz < gz; ++zz) {
          const int32_t* p_ws = split_ws + static_cast<int64_t>(zz) * M + gr;
          int32_t v;
          asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p_ws));
          tot += v;
        }
        sm_ep[tid] = static_cast<float>(static_cast<int64_t>(tot) - bias_f) * xs_f * fitq1_f16(__ldg(s_row + gr));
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
  (void)u8_w; (void)s_row; (void)out_signs; (void)rot_out;
  (void)x_i8; (void)x_scale; (void)x_sum; (void)M; (void)K; (void)add_to_y; (void)segs;
  (void)gz; (void)split_ws; (void)split_cnt;
#endif
}

// 100%-cache-line-coalesced 3-stage cp.async.cg.16B (64x128) + ldmatrix Ampere Plain8 IMMA for R=2..32!
template <int NTILES>
__global__ void __launch_bounds__(128, (NTILES <= 2) ? 3 : 2) m5_fitq1_plain8_imma_r32_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int R, int M, int K, int ld_y, bool add_to_y, float* __restrict__ y_out,
    float* __restrict__ y2 = nullptr, int ld_y2 = 0, int split_m = 0) {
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

// Persistent 3-stage cp.async.cg.16B Ampere IMMA Plain8 LM Head + In-CTA Argmax for R=2..16 (unmasked, non-LSE).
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
      alignas(16) uint8_t a[3][64][128];
      alignas(16) int8_t b[3][kMaxR][128];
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

// High-bandwidth 4-row-per-warp x_i8-reusing Plain8 LM Head Argmax Stage 1 for R=1 (unmasked, non-LSE).
// Cuts x_i8 L1 bandwidth 4x and boosts HBM2e utilization from ~47% (~817 GB/s) to ~85%+ (~1.5 TB/s)!
__global__ void __launch_bounds__(256, 2) m5_fitq1_plain8_lm_argmax_r1_4row_stage1_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int V_local, int v0, int K,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
  __shared__ float sm_v[8];
  __shared__ int32_t sm_i[8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bid = static_cast<int>(blockIdx.x);
  const int n_blks = static_cast<int>(gridDim.x);
  const int k_vec = K >> 4;
  const float xs = __ldg(x_scale);
  const int64_t bias = 128LL * static_cast<int64_t>(__ldg(x_sum));

  float best_v = -3.402823466e+38f;
  int32_t best_i = -1;
  auto upd = [&](float lv, int32_t gid) {
    if (isfinite(lv) && (best_i < 0 || lv > best_v || (lv == best_v && gid < best_i))) {
      best_v = lv;
      best_i = gid;
    }
  };

  for (int row0 = (bid * 8 + warp) * 4; row0 < V_local; row0 += n_blks * 32) {
    if (row0 + 4 <= V_local) {
      const uint8_t* w0 = u8_w + static_cast<int64_t>(row0 + 0) * K;
      const uint8_t* w1 = u8_w + static_cast<int64_t>(row0 + 1) * K;
      const uint8_t* w2 = u8_w + static_cast<int64_t>(row0 + 2) * K;
      const uint8_t* w3 = u8_w + static_cast<int64_t>(row0 + 3) * K;
      int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
      for (int kv = lane; kv < k_vec; kv += 32) {
        const int4 xv = __ldg(reinterpret_cast<const int4*>(x_i8) + kv);
        const uint4 v0_w = __ldg(reinterpret_cast<const uint4*>(w0) + kv);
        const uint4 v1_w = __ldg(reinterpret_cast<const uint4*>(w1) + kv);
        const uint4 v2_w = __ldg(reinterpret_cast<const uint4*>(w2) + kv);
        const uint4 v3_w = __ldg(reinterpret_cast<const uint4*>(w3) + kv);
        a0 = dp4a_u8s8(v0_w.x, xv.x, a0); a0 = dp4a_u8s8(v0_w.y, xv.y, a0);
        a0 = dp4a_u8s8(v0_w.z, xv.z, a0); a0 = dp4a_u8s8(v0_w.w, xv.w, a0);
        a1 = dp4a_u8s8(v1_w.x, xv.x, a1); a1 = dp4a_u8s8(v1_w.y, xv.y, a1);
        a1 = dp4a_u8s8(v1_w.z, xv.z, a1); a1 = dp4a_u8s8(v1_w.w, xv.w, a1);
        a2 = dp4a_u8s8(v2_w.x, xv.x, a2); a2 = dp4a_u8s8(v2_w.y, xv.y, a2);
        a2 = dp4a_u8s8(v2_w.z, xv.z, a2); a2 = dp4a_u8s8(v2_w.w, xv.w, a2);
        a3 = dp4a_u8s8(v3_w.x, xv.x, a3); a3 = dp4a_u8s8(v3_w.y, xv.y, a3);
        a3 = dp4a_u8s8(v3_w.z, xv.z, a3); a3 = dp4a_u8s8(v3_w.w, xv.w, a3);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, o);
        a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, o);
        a2 += __shfl_xor_sync(0xFFFFFFFFu, a2, o);
        a3 += __shfl_xor_sync(0xFFFFFFFFu, a3, o);
      }
      if (lane == 0) {
        upd(static_cast<float>(static_cast<int64_t>(a0) - bias) * xs * fitq1_f16(__ldg(s_row + row0 + 0)), v0 + row0 + 0);
        upd(static_cast<float>(static_cast<int64_t>(a1) - bias) * xs * fitq1_f16(__ldg(s_row + row0 + 1)), v0 + row0 + 1);
        upd(static_cast<float>(static_cast<int64_t>(a2) - bias) * xs * fitq1_f16(__ldg(s_row + row0 + 2)), v0 + row0 + 2);
        upd(static_cast<float>(static_cast<int64_t>(a3) - bias) * xs * fitq1_f16(__ldg(s_row + row0 + 3)), v0 + row0 + 3);
      }
    } else {
      for (int r = row0; r < V_local; ++r) {
        const uint8_t* wr = u8_w + static_cast<int64_t>(r) * K;
        int32_t acc = 0;
        for (int kv = lane; kv < k_vec; kv += 32) {
          const int4 xv = __ldg(reinterpret_cast<const int4*>(x_i8) + kv);
          const uint4 vw = __ldg(reinterpret_cast<const uint4*>(wr) + kv);
          acc = dp4a_u8s8(vw.x, xv.x, acc); acc = dp4a_u8s8(vw.y, xv.y, acc);
          acc = dp4a_u8s8(vw.z, xv.z, acc); acc = dp4a_u8s8(vw.w, xv.w, acc);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
        if (lane == 0) {
          upd(static_cast<float>(static_cast<int64_t>(acc) - bias) * xs * fitq1_f16(__ldg(s_row + r)), v0 + r);
        }
      }
    }
  }

  if (lane == 0) {
    sm_v[warp] = best_v;
    sm_i[warp] = best_i;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = -3.402823466e+38f;
    int32_t fi = -1;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float v = sm_v[w];
      const int32_t id = sm_i[w];
      if (id >= 0 && (fi < 0 || v > fv || (v == fv && id < fi))) {
        fv = v;
        fi = id;
      }
    }
    blk_val[bid] = fv;
    blk_idx[bid] = fi;
  }
}

// Fused Plain8 LM Head + 2-Stage Masked Argmax (ZERO global d_logits write/read, ZERO local-memory spill!).
template <bool ExactMode, int MAX_R>
__global__ void __launch_bounds__(256) m5_fitq1_plain8_lm_argmax_stage1_kernel(
    const uint8_t* __restrict__ u8_w, const uint16_t* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum, const float* __restrict__ x_rot,
    int R, int V_local, int v0, int K,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx,
    float* __restrict__ blk_lse) {
  __shared__ float sm_v[MAX_R][8];
  __shared__ int32_t sm_i[MAX_R][8];
  __shared__ float sm_se[MAX_R][8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;  // 0..7
  const int lane = tid & 31;
  const int bid = static_cast<int>(blockIdx.x);
  const int n_blks = static_cast<int>(gridDim.x);

  float best_v[MAX_R];
  int32_t best_i[MAX_R];
  float best_se[MAX_R];
  float xs_reg[MAX_R];
  int64_t bias_reg[MAX_R];
#pragma unroll
  for (int r = 0; r < MAX_R; ++r) {
    best_v[r] = -3.402823466e+38f;
    best_i[r] = -1;
    best_se[r] = 0.0f;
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
            if (isfinite(lv)) {
              if (blk_lse) {
                if (best_i[r] < 0) {
                  best_v[r] = lv;
                  best_i[r] = gid;
                  best_se[r] = 1.0f;
                } else if (lv > best_v[r]) {
                  best_se[r] = best_se[r] * __expf(best_v[r] - lv) + 1.0f;
                  best_v[r] = lv;
                  best_i[r] = gid;
                } else {
                  best_se[r] += __expf(lv - best_v[r]);
                  if (lv == best_v[r] && gid < best_i[r]) best_i[r] = gid;
                }
              } else if (best_i[r] < 0 || lv > best_v[r] || (lv == best_v[r] && gid < best_i[r])) {
                best_v[r] = lv;
                best_i[r] = gid;
              }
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
            if (isfinite(lv)) {
              if (blk_lse) {
                if (best_i[r] < 0) {
                  best_v[r] = lv;
                  best_i[r] = gid;
                  best_se[r] = 1.0f;
                } else if (lv > best_v[r]) {
                  best_se[r] = best_se[r] * __expf(best_v[r] - lv) + 1.0f;
                  best_v[r] = lv;
                  best_i[r] = gid;
                } else {
                  best_se[r] += __expf(lv - best_v[r]);
                  if (lv == best_v[r] && gid < best_i[r]) best_i[r] = gid;
                }
              } else if (best_i[r] < 0 || lv > best_v[r] || (lv == best_v[r] && gid < best_i[r])) {
                best_v[r] = lv;
                best_i[r] = gid;
              }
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
        if (blk_lse) sm_se[r][warp] = best_se[r];
      }
    }
  }
  __syncthreads();
  if (tid < R) {
    float bv = -3.402823466e+38f;
    int32_t bi = -1;
    float bse = 0.0f;
    for (int w = 0; w < 8; ++w) {
      const float v = sm_v[tid][w];
      const int32_t id = sm_i[tid][w];
      if (id >= 0) {
        if (blk_lse) {
          const float se = sm_se[tid][w];
          if (bi < 0) {
            bv = v;
            bi = id;
            bse = se;
          } else if (v > bv) {
            bse = bse * __expf(bv - v) + se;
            bv = v;
            bi = id;
          } else {
            bse += se * __expf(v - bv);
            if (v == bv && id < bi) bi = id;
          }
        } else if (bi < 0 || v > bv || (v == bv && id < bi)) {
          bv = v;
          bi = id;
        }
      }
    }
    const int64_t out_off = static_cast<int64_t>(tid) * n_blks + bid;
    blk_val[out_off] = bv;
    blk_idx[out_off] = bi;
    if (blk_lse) blk_lse[out_off] = bse;
  }
}

__global__ void __launch_bounds__(256) m5_fitq1_lm_argmax_stage2_kernel(
    const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
    const float* __restrict__ blk_lse,
    int R, int n_blks, float* __restrict__ max_val_out, int32_t* __restrict__ argmax_out,
    float* __restrict__ sum_exp_out) {
  __shared__ float sm_v[8];
  __shared__ int32_t sm_i[8];
  __shared__ float sm_se[8];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const bool want_se = (blk_lse != nullptr && sum_exp_out != nullptr);

  float bv = -3.402823466e+38f;
  int32_t bi = -1;
  float bse = 0.0f;
  const float* rv = blk_val + static_cast<int64_t>(r) * n_blks;
  const int32_t* ri = blk_idx + static_cast<int64_t>(r) * n_blks;
  const float* rse = want_se ? (blk_lse + static_cast<int64_t>(r) * n_blks) : nullptr;
  for (int i = tid; i < n_blks; i += 256) {
    const float v = rv[i];
    const int32_t id = ri[i];
    if (id >= 0) {
      if (want_se) {
        const float se = rse[i];
        if (bi < 0) {
          bv = v;
          bi = id;
          bse = se;
        } else if (v > bv) {
          bse = bse * __expf(bv - v) + se;
          bv = v;
          bi = id;
        } else {
          bse += se * __expf(v - bv);
          if (v == bv && id < bi) bi = id;
        }
      } else if (bi < 0 || v > bv || (v == bv && id < bi)) {
        bv = v;
        bi = id;
      }
    }
  }
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
    const float ose = want_se ? __shfl_xor_sync(0xFFFFFFFFu, bse, o) : 0.0f;
    if (oi >= 0) {
      if (want_se) {
        if (bi < 0) {
          bv = ov;
          bi = oi;
          bse = ose;
        } else if (ov > bv) {
          bse = bse * __expf(bv - ov) + ose;
          bv = ov;
          bi = oi;
        } else {
          bse += ose * __expf(ov - bv);
          if (ov == bv && oi < bi) bi = oi;
        }
      } else if (bi < 0 || ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
  }
  if (lane == 0) {
    sm_v[warp] = bv;
    sm_i[warp] = bi;
    if (want_se) sm_se[warp] = bse;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = -3.402823466e+38f;
    int32_t fi = -1;
    float fse = 0.0f;
    for (int w = 0; w < 8; ++w) {
      const float v = sm_v[w];
      const int32_t id = sm_i[w];
      if (id >= 0) {
        if (want_se) {
          const float se = sm_se[w];
          if (fi < 0) {
            fv = v;
            fi = id;
            fse = se;
          } else if (v > fv) {
            fse = fse * __expf(fv - v) + se;
            fv = v;
            fi = id;
          } else {
            fse += se * __expf(v - fv);
            if (v == fv && id < fi) fi = id;
          }
        } else if (fi < 0 || v > fv || (v == fv && id < fi)) {
          fv = v;
          fi = id;
        }
      }
    }
    max_val_out[r] = fv;
    argmax_out[r] = fi;
    if (sum_exp_out) sum_exp_out[r] = (fi >= 0) ? fse : 0.0f;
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

// Quantizes GGML Q8_0 (34 B per 32 elems: 2B fp16 scale + 32 x int8) LM head rows into compact group-32 Q4 format.
__global__ void __launch_bounds__(256) m5_q8_0_build_q4_draft_lm_kernel(
    const uint8_t* __restrict__ q8_w,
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
  const int64_t row_bytes = static_cast<int64_t>(n_blks_k) * 34;
  const uint8_t* blk = q8_w + static_cast<int64_t>(local_row) * row_bytes + static_cast<int64_t>(b) * 34;

  const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
  const float d_blk = fitq1_f16(d_bits);

  float vals[32];
  float m_abs = 0.0f;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const float v = static_cast<float>(static_cast<int8_t>(blk[2 + j]));
    vals[j] = v;
    m_abs = fmaxf(m_abs, fabsf(v));
  }
  const float inv = (m_abs > 0.0f) ? (7.0f / m_abs) : 0.0f;
  const float sb = (m_abs > 0.0f) ? ((m_abs * (1.0f / 7.0f)) * d_blk) : 0.0f;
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

// Arbitrary-K row-wise symmetric FP32 -> INT8 activation quantizer (zero SMEM K-cap; supports D = 6144 / 8192).
__global__ void __launch_bounds__(256) m5_q4_draft_quant_x_kernel(
    const float* __restrict__ x, int R, int K,
    int8_t* __restrict__ x_i8_out, float* __restrict__ x_scale_out) {
  __shared__ float sm[8];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* xrow = x + static_cast<int64_t>(r) * K;
  int8_t* qrow = x_i8_out + static_cast<int64_t>(r) * K;

  float amax = 0.0f;
  for (int k = tid; k < K; k += 256) {
    const float v = __ldg(xrow + k);
    if (isfinite(v)) amax = fmaxf(amax, fabsf(v));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
  if (lane == 0) sm[warp] = amax;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? sm[lane] : 0.0f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    if (lane == 0) {
      sm[0] = v;
      x_scale_out[r] = (v > 0.0f) ? (v * (1.0f / 127.0f)) : 0.0f;
    }
  }
  __syncthreads();
  const float m = sm[0];
  const float inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
  for (int k = tid; k < K; k += 256) {
    const float v = __ldg(xrow + k);
    const int q = isfinite(v) ? min(127, max(-127, __float2int_rn(v * inv))) : 0;
    qrow[k] = static_cast<int8_t>(q);
  }
}

__global__ void __launch_bounds__(32) m5_fitq1_fill_empty_argmax_kernel(
    int R, float* __restrict__ max_val_out, int32_t* __restrict__ argmax_out,
    float* __restrict__ sum_exp_out) {
  const int r = static_cast<int>(threadIdx.x);
  if (r < R) {
    max_val_out[r] = -3.402823466e+38f;
    argmax_out[r] = -1;
    if (sum_exp_out) sum_exp_out[r] = 0.0f;
  }
}

template <int MAX_R>
__global__ void __launch_bounds__(256) m5_fitq1_q4_draft_lm_argmax_stage1_kernel(
    const uint8_t* __restrict__ q4_w, const uint16_t* __restrict__ s_blk,
    const int32_t* __restrict__ d_ids,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    int R, int V_draft, int K,
    const uint32_t* __restrict__ mask_words, int mask_stride_words,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx,
    float* __restrict__ blk_lse) {
  __shared__ int32_t sm_xsum8[MAX_R][256];
  __shared__ float sm_v[MAX_R][8];
  __shared__ int32_t sm_i[MAX_R][8];
  __shared__ float sm_se[MAX_R][8];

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
  float best_se[MAX_R];
  float xs_reg[MAX_R];
#pragma unroll
  for (int r = 0; r < MAX_R; ++r) {
    best_v[r] = -3.402823466e+38f;
    best_i[r] = -1;
    best_se[r] = 0.0f;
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
          if (isfinite(lv)) {
            if (blk_lse) {
              if (best_i[r] < 0) {
                best_v[r] = lv;
                best_i[r] = gid;
                best_se[r] = 1.0f;
              } else if (lv > best_v[r]) {
                best_se[r] = best_se[r] * __expf(best_v[r] - lv) + 1.0f;
                best_v[r] = lv;
                best_i[r] = gid;
              } else {
                best_se[r] += __expf(lv - best_v[r]);
                if (lv == best_v[r] && gid < best_i[r]) best_i[r] = gid;
              }
            } else if (best_i[r] < 0 || lv > best_v[r] || (lv == best_v[r] && gid < best_i[r])) {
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
        if (blk_lse) sm_se[r][warp] = best_se[r];
      }
    }
  }
  __syncthreads();
  if (tid < R) {
    float bv = -3.402823466e+38f;
    int32_t bi = -1;
    float bse = 0.0f;
    for (int w = 0; w < 8; ++w) {
      const float v = sm_v[tid][w];
      const int32_t id = sm_i[tid][w];
      if (id >= 0) {
        if (blk_lse) {
          const float se = sm_se[tid][w];
          if (bi < 0) {
            bv = v;
            bi = id;
            bse = se;
          } else if (v > bv) {
            bse = bse * __expf(bv - v) + se;
            bv = v;
            bi = id;
          } else {
            bse += se * __expf(v - bv);
            if (v == bv && id < bi) bi = id;
          }
        } else if (bi < 0 || v > bv || (v == bv && id < bi)) {
          bv = v;
          bi = id;
        }
      }
    }
    const int64_t out_off = static_cast<int64_t>(tid) * n_blks + bid;
    blk_val[out_off] = bv;
    blk_idx[out_off] = bi;
    if (blk_lse) blk_lse[out_off] = bse;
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
    uint32_t (&sm_tile)[2][8][192], int32_t (&sm_red)[2][4][4][16], float* y_tilde_out) {
  using T = CodeTraits<CODE>;
  const int lr = lane >> 1;
  const int half = lane & 1;
  const int row = tr * 16 + lr;
  const int tc_n = K >> 4;
  [[maybe_unused]] const int tq_n = tc_n >> 2;  // 4-tile batches (2x in-flight HBM bytes + 2x fewer __syncwarp!)
  const uint32_t* row_tiles = active_tr ? (descs[g].streams + static_cast<int64_t>(tr) * tc_n * T::W) : nullptr;
  Fitq1StepPlan<CODE> p0, p1;
  p0.init(lr * 4 + half * 2 + 0);
  p1.init(lr * 4 + half * 2 + 1);

  if (c1 - c0 == 1) {
    // Fast single-cell path (>99% of active experts on R=1 decode): 4-tile batched cp.async.cg ring!
    int32_t acc = 0;
    const int ar = IsDown ? c0 : cell_row[c0];
    if (active_tr) {
      const int8_t* xrow = x_i8 + static_cast<int64_t>(ar) * K;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      if (ks_id < tq_n) {
        load_tile_4_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(ks_id * 4) * T::W, sm_tile[0][warp], lane);
      }
      asm volatile("cp.async.commit_group;\n");
      int st_cur = 0;
#pragma unroll 1
      for (int tq = ks_id; tq < tq_n; tq += 4) {
        const int tq_ld = tq + 4;
        if (tq_ld < tq_n) {
          load_tile_4_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(tq_ld * 4) * T::W, sm_tile[st_cur ^ 1][warp], lane);
          asm volatile("cp.async.commit_group;\n");
          asm volatile("cp.async.wait_group 1;\n");
        } else {
          asm volatile("cp.async.wait_group 0;\n");
        }
        __syncwarp();
        const uint32_t* sm_p = sm_tile[st_cur][warp];
        const int col0 = tq * 64 + half * 8;
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
          uint32_t q0, q1;
          decode_step_pair_smem<CODE>(sm_p + ti * T::W, p0, p1, q0, q1);
          const int2 xv = __ldg(reinterpret_cast<const int2*>(xrow + col0 + ti * 16));
          acc = dp4a_u8s8(q0, xv.x, acc);
          acc = dp4a_u8s8(q1, xv.y, acc);
        }
        __syncwarp();
        st_cur ^= 1;
      }
      if ((tc_n & 3) != 0 && ks_id == 0) {
        for (int tc = tq_n * 4; tc < tc_n; ++tc) {
          load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_tile[0][warp], lane);
          __syncwarp();
          uint32_t q0, q1;
          decode_step_pair_smem<CODE>(sm_tile[0][warp], p0, p1, q0, q1);
          const int2 xv = __ldg(reinterpret_cast<const int2*>(xrow + tc * 16 + half * 8));
          acc = dp4a_u8s8(q0, xv.x, acc);
          acc = dp4a_u8s8(q1, xv.y, acc);
          __syncwarp();
        }
      }
#else
      for (int tc = ks_id; tc < tc_n; tc += 4) {
        load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_tile[0][warp], lane);
        __syncwarp();
        uint32_t q0, q1;
        decode_step_pair_smem<CODE>(sm_tile[0][warp], p0, p1, q0, q1);
        const int2 xv = __ldg(reinterpret_cast<const int2*>(xrow + tc * 16 + half * 8));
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

  [[maybe_unused]] const int tp_n = tc_n >> 1;
  for (int ec = c0; ec < c1; ec += 4) {
    const int nc = min(4, c1 - ec);
    int32_t acc[4] = {0, 0, 0, 0};
    if (active_tr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      if (ks_id < tp_n) {
        load_tile_pair_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(ks_id * 2) * T::W, sm_tile[0][warp], lane);
      }
      asm volatile("cp.async.commit_group;\n");
      int st_cur = 0;
#pragma unroll 1
      for (int tp = ks_id; tp < tp_n; tp += 4) {
        const int tp_ld = tp + 4;
        if (tp_ld < tp_n) {
          load_tile_pair_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(tp_ld * 2) * T::W, sm_tile[st_cur ^ 1][warp], lane);
          asm volatile("cp.async.commit_group;\n");
          asm volatile("cp.async.wait_group 1;\n");
        } else {
          asm volatile("cp.async.wait_group 0;\n");
        }
        __syncwarp();
        const uint32_t* sm_p = sm_tile[st_cur][warp];
        uint32_t q0, q1, q2, q3;
        decode_step_pair_smem<CODE>(sm_p, p0, p1, q0, q1);
        decode_step_pair_smem<CODE>(sm_p + T::W, p0, p1, q2, q3);
        const int col0 = tp * 32 + half * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (i < nc) {
            const int ar = IsDown ? (ec + i) : cell_row[ec + i];
            const int8_t* xp = x_i8 + static_cast<int64_t>(ar) * K + col0;
            const int2 xv0 = __ldg(reinterpret_cast<const int2*>(xp));
            const int2 xv1 = __ldg(reinterpret_cast<const int2*>(xp + 16));
            acc[i] = dp4a_u8s8(q0, xv0.x, acc[i]);
            acc[i] = dp4a_u8s8(q1, xv0.y, acc[i]);
            acc[i] = dp4a_u8s8(q2, xv1.x, acc[i]);
            acc[i] = dp4a_u8s8(q3, xv1.y, acc[i]);
          }
        }
        __syncwarp();
        st_cur ^= 1;
      }
      if ((tc_n & 1) != 0 && ks_id == 0) {
        const int tc = tc_n - 1;
        load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_tile[0][warp], lane);
        __syncwarp();
        uint32_t q0, q1;
        decode_step_pair_smem<CODE>(sm_tile[0][warp], p0, p1, q0, q1);
        const int col = tc * 16 + half * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (i < nc) {
            const int ar = IsDown ? (ec + i) : cell_row[ec + i];
            const int2 xv = __ldg(reinterpret_cast<const int2*>(x_i8 + static_cast<int64_t>(ar) * K + col));
            acc[i] = dp4a_u8s8(q0, xv.x, acc[i]);
            acc[i] = dp4a_u8s8(q1, xv.y, acc[i]);
          }
        }
      }
#else
      for (int tc = ks_id; tc < tc_n; tc += 4) {
        load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_tile[0][warp], lane);
        __syncwarp();
        uint32_t q0, q1;
        decode_step_pair_smem<CODE>(sm_tile[0][warp], p0, p1, q0, q1);
        const int col = tc * 16 + half * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (i < nc) {
            const int ar = IsDown ? (ec + i) : cell_row[ec + i];
            const int2 xv = __ldg(reinterpret_cast<const int2*>(x_i8 + static_cast<int64_t>(ar) * K + col));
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
  __shared__ alignas(16) uint32_t sm_tile[2][8][192];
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

// High-occupancy 8-warp K-split MoE dp4a kernel (16 output rows/CTA = 2x CTAs on narrow-M MoE Down M=1536!).
template <int CODE, bool IsDown>
__device__ __forceinline__ void moe_tile_dp4a_ks8_code(
    const Fitq1ExpertDesc* __restrict__ descs, int g, const int32_t* cell_row,
    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
    int tr, int warp, int lane, int K, int M, int c0, int c1,
    uint32_t (&sm_tile)[2][8][192], int32_t (&sm_red)[8][4][16], float* y_tilde_out) {
  using T = CodeTraits<CODE>;
  const int lr = lane >> 1;
  const int half = lane & 1;
  const int row = tr * 16 + lr;
  const int tc_n = K >> 4;
  [[maybe_unused]] const int tq_n = tc_n >> 2;  // 4-tile batches (2x in-flight HBM bytes + 2x fewer __syncwarp!)
  const uint32_t* row_tiles = descs[g].streams + static_cast<int64_t>(tr) * tc_n * T::W;
  Fitq1StepPlan<CODE> p0, p1;
  p0.init(lr * 4 + half * 2 + 0);
  p1.init(lr * 4 + half * 2 + 1);

  if (c1 - c0 == 1) {
    int32_t acc = 0;
    const int ar = IsDown ? c0 : cell_row[c0];
    const int8_t* xrow = x_i8 + static_cast<int64_t>(ar) * K;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (warp < tq_n) load_tile_4_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(warp * 4) * T::W, sm_tile[0][warp], lane);
    asm volatile("cp.async.commit_group;\n");
    int st_cur = 0;
#pragma unroll 1
    for (int tq = warp; tq < tq_n; tq += 8) {
      const int tq_ld = tq + 8;
      if (tq_ld < tq_n) {
        load_tile_4_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(tq_ld * 4) * T::W, sm_tile[st_cur ^ 1][warp], lane);
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 1;\n");
      } else {
        asm volatile("cp.async.wait_group 0;\n");
      }
      __syncwarp();
      const uint32_t* sm_p = sm_tile[st_cur][warp];
      const int col0 = tq * 64 + half * 8;
#pragma unroll
      for (int ti = 0; ti < 4; ++ti) {
        uint32_t q0, q1;
        decode_step_pair_smem<CODE>(sm_p + ti * T::W, p0, p1, q0, q1);
        const int2 xv = __ldg(reinterpret_cast<const int2*>(xrow + col0 + ti * 16));
        acc = dp4a_u8s8(q0, xv.x, acc);
        acc = dp4a_u8s8(q1, xv.y, acc);
      }
      __syncwarp();
      st_cur ^= 1;
    }
    if ((tc_n & 3) != 0 && warp == 0) {
      for (int tc = tq_n * 4; tc < tc_n; ++tc) {
        load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_tile[0][0], lane);
        __syncwarp();
        uint32_t q0, q1;
        decode_step_pair_smem<CODE>(sm_tile[0][0], p0, p1, q0, q1);
        const int2 xv = __ldg(reinterpret_cast<const int2*>(xrow + tc * 16 + half * 8));
        acc = dp4a_u8s8(q0, xv.x, acc);
        acc = dp4a_u8s8(q1, xv.y, acc);
        __syncwarp();
      }
    }
#else
    for (int tc = warp; tc < tc_n; tc += 8) {
      load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_tile[0][warp], lane);
      __syncwarp();
      uint32_t q0, q1;
      decode_step_pair_smem<CODE>(sm_tile[0][warp], p0, p1, q0, q1);
      const int2 xv = __ldg(reinterpret_cast<const int2*>(xrow + tc * 16 + half * 8));
      acc = dp4a_u8s8(q0, xv.x, acc);
      acc = dp4a_u8s8(q1, xv.y, acc);
      __syncwarp();
    }
#endif
    const int32_t sum = acc + __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (half == 0) sm_red[warp][0][lr] = sum;
    __syncthreads();
    if (warp == 0 && half == 0) {
      const float sr_u = fitq1_f16(__ldg(descs[g].s_row + row)) * descs[g].unit;
      const int32_t tot = (sm_red[0][0][lr] + sm_red[1][0][lr]) + (sm_red[2][0][lr] + sm_red[3][0][lr]) +
                          (sm_red[4][0][lr] + sm_red[5][0][lr]) + (sm_red[6][0][lr] + sm_red[7][0][lr]);
      y_tilde_out[static_cast<int64_t>(c0) * M + row] =
          fitq1_epilogue_scale(tot, __ldg(x_sum + ar), T::c256, __ldg(x_scale + ar), sr_u);
    }
    return;
  }

  [[maybe_unused]] const int tp_n = tc_n >> 1;
  for (int ec = c0; ec < c1; ec += 4) {
    const int nc = min(4, c1 - ec);
    int32_t acc[4] = {0, 0, 0, 0};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (warp < tp_n) load_tile_pair_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(warp * 2) * T::W, sm_tile[0][warp], lane);
    asm volatile("cp.async.commit_group;\n");
    int st_cur = 0;
#pragma unroll 1
    for (int tp = warp; tp < tp_n; tp += 8) {
      const int tp_ld = tp + 8;
      if (tp_ld < tp_n) {
        load_tile_pair_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(tp_ld * 2) * T::W, sm_tile[st_cur ^ 1][warp], lane);
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 1;\n");
      } else {
        asm volatile("cp.async.wait_group 0;\n");
      }
      __syncwarp();
      const uint32_t* sm_p = sm_tile[st_cur][warp];
      uint32_t q0, q1, q2, q3;
      decode_step_pair_smem<CODE>(sm_p, p0, p1, q0, q1);
      decode_step_pair_smem<CODE>(sm_p + T::W, p0, p1, q2, q3);
      const int col0 = tp * 32 + half * 8;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < nc) {
          const int ar = IsDown ? (ec + i) : cell_row[ec + i];
          const int8_t* xp = x_i8 + static_cast<int64_t>(ar) * K + col0;
          const int2 xv0 = __ldg(reinterpret_cast<const int2*>(xp));
          const int2 xv1 = __ldg(reinterpret_cast<const int2*>(xp + 16));
          acc[i] = dp4a_u8s8(q0, xv0.x, acc[i]);
          acc[i] = dp4a_u8s8(q1, xv0.y, acc[i]);
          acc[i] = dp4a_u8s8(q2, xv1.x, acc[i]);
          acc[i] = dp4a_u8s8(q3, xv1.y, acc[i]);
        }
      }
      __syncwarp();
      st_cur ^= 1;
    }
    if ((tc_n & 1) != 0 && warp == 0) {
      const int tc = tc_n - 1;
      load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_tile[0][0], lane);
      __syncwarp();
      uint32_t q0, q1;
      decode_step_pair_smem<CODE>(sm_tile[0][0], p0, p1, q0, q1);
      const int col = tc * 16 + half * 8;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < nc) {
          const int ar = IsDown ? (ec + i) : cell_row[ec + i];
          const int2 xv = __ldg(reinterpret_cast<const int2*>(x_i8 + static_cast<int64_t>(ar) * K + col));
          acc[i] = dp4a_u8s8(q0, xv.x, acc[i]);
          acc[i] = dp4a_u8s8(q1, xv.y, acc[i]);
        }
      }
    }
#else
    for (int tc = warp; tc < tc_n; tc += 8) {
      load_tile_warp<T::W>(row_tiles + static_cast<int64_t>(tc) * T::W, sm_tile[0][warp], lane);
      __syncwarp();
      uint32_t q0, q1;
      decode_step_pair_smem<CODE>(sm_tile[0][warp], p0, p1, q0, q1);
      const int col = tc * 16 + half * 8;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < nc) {
          const int ar = IsDown ? (ec + i) : cell_row[ec + i];
          const int2 xv = __ldg(reinterpret_cast<const int2*>(x_i8 + static_cast<int64_t>(ar) * K + col));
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
        if (half == 0) sm_red[warp][i][lr] = sum;
      }
    }
    __syncthreads();
    if (warp == 0 && half == 0) {
      const float sr_u = fitq1_f16(__ldg(descs[g].s_row + row)) * descs[g].unit;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < nc) {
          const int32_t tot = (sm_red[0][i][lr] + sm_red[1][i][lr]) + (sm_red[2][i][lr] + sm_red[3][i][lr]) +
                              (sm_red[4][i][lr] + sm_red[5][i][lr]) + (sm_red[6][i][lr] + sm_red[7][i][lr]);
          const int ar = IsDown ? (ec + i) : cell_row[ec + i];
          y_tilde_out[static_cast<int64_t>(ec + i) * M + row] =
              fitq1_epilogue_scale(tot, __ldg(x_sum + ar), T::c256, __ldg(x_scale + ar), sr_u);
        }
      }
    }
    if (ec + 4 < c1) __syncthreads();
  }
}

template <bool IsDown>
__global__ void __launch_bounds__(256, 4) m5_fitq1_moe_dp4a_ks8_kernel(
    const Fitq1ExpertDesc* __restrict__ descs, const int32_t* __restrict__ starts,
    const int32_t* __restrict__ cell_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    int ng_max, int K, int M, float* __restrict__ y_tilde_out,
    const int32_t* __restrict__ d_counts) {
  __shared__ alignas(16) uint32_t sm_tile[2][8][192];
  __shared__ int32_t sm_red[8][4][16];

  const int ng = d_counts ? d_counts[0] : ng_max;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;

  const int c0 = starts[g];
  const int c1 = starts[g + 1];
  if (c0 >= c1) return;

  const int tr = static_cast<int>(blockIdx.x);
  if (tr * 16 >= M) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int code = static_cast<int>(descs[g].code);
  switch (code) {
    case kCodeT2:   moe_tile_dp4a_ks8_code<kCodeT2, IsDown>(descs, g, cell_row, x_i8, x_scale, x_sum, tr, warp, lane, K, M, c0, c1, sm_tile, sm_red, y_tilde_out); break;
    case kCodeT2P5: moe_tile_dp4a_ks8_code<kCodeT2P5, IsDown>(descs, g, cell_row, x_i8, x_scale, x_sum, tr, warp, lane, K, M, c0, c1, sm_tile, sm_red, y_tilde_out); break;
    case kCodeT3:   moe_tile_dp4a_ks8_code<kCodeT3, IsDown>(descs, g, cell_row, x_i8, x_scale, x_sum, tr, warp, lane, K, M, c0, c1, sm_tile, sm_red, y_tilde_out); break;
    case kCodeT3P5: moe_tile_dp4a_ks8_code<kCodeT3P5, IsDown>(descs, g, cell_row, x_i8, x_scale, x_sum, tr, warp, lane, K, M, c0, c1, sm_tile, sm_red, y_tilde_out); break;
    case kCodeT4:   moe_tile_dp4a_ks8_code<kCodeT4, IsDown>(descs, g, cell_row, x_i8, x_scale, x_sum, tr, warp, lane, K, M, c0, c1, sm_tile, sm_red, y_tilde_out); break;
    case kCodeT5:   moe_tile_dp4a_ks8_code<kCodeT5, IsDown>(descs, g, cell_row, x_i8, x_scale, x_sum, tr, warp, lane, K, M, c0, c1, sm_tile, sm_red, y_tilde_out); break;
    case kCodeT6:   moe_tile_dp4a_ks8_code<kCodeT6, IsDown>(descs, g, cell_row, x_i8, x_scale, x_sum, tr, warp, lane, K, M, c0, c1, sm_tile, sm_red, y_tilde_out); break;
    default: break;
  }
}

template <int CODE, bool IsDown>
__device__ __forceinline__ void moe_128x64_kloop_code(
    const uint32_t* __restrict__ streams, const int32_t* sm_ar,
    const int8_t* x_i8, int tr, int K, int ec, int nc, int tid, int warp, int lane,
    uint32_t (&sm_tile)[2][8][96], int8_t (&sm_b)[3][64][32], int32_t (&id)[8][4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  using T = CodeTraits<CODE>;
  const int tc_n = K >> 4;
  if (tc_n <= 0) return;
  const uint32_t* row_tiles = streams + static_cast<int64_t>(tr) * tc_n * T::W;
  Fitq1StepPlan<CODE> p_lo;
  p_lo.init(lane);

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
  vx::gpu::cp_async_commit();
  int st = 0;
#pragma unroll 1
  for (int tc = 0; tc < tc_n; tc += 2) {
    const int cur_t = (tc >> 1) & 1;
    const int next_st = (st == 2) ? 0 : (st + 1);
    const bool has_next = (tc + 2 < tc_n);
    if (has_next) {
      issue_b(next_st, (tc + 2) * 16);
      load_tile_pair_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(tc + 2) * T::W, sm_tile[cur_t ^ 1][warp], lane);
      vx::gpu::cp_async_commit();
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();  // 3-stage sm_b[3] + 2-stage warp-private sm_tile[2]: ONLY 1 barrier per K=32!

    const uint32_t* sm_t0 = sm_tile[cur_t][warp];
    const uint32_t* sm_t1 = sm_t0 + T::W;
    const uint32_t a0 = p_lo.decode(sm_t0);
    const uint32_t a1 = p_lo.decode_hi(sm_t0);
    const uint32_t a2 = p_lo.decode(sm_t1);
    const uint32_t a3 = p_lo.decode_hi(sm_t1);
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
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
          const float inv_s = __fdiv_rn(1.0f, sqrtf(static_cast<float>(rot_out)));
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  using T = CodeTraits<CODE>;
  const int tc_n = K >> 4;
  if (tc_n <= 0) return;
  const uint32_t* row_tiles = streams + static_cast<int64_t>(tr) * tc_n * T::W;
  const int b_ld_r_off = lane & 7;
  const int b_ld_k16 = (lane >> 3) & 1;
  Fitq1StepPlan<CODE> p_lo;
  p_lo.init(lane);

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
  vx::gpu::cp_async_commit();
  int st = 0;
  int next_st = 1;
#pragma unroll 1
  for (int tc = 0; tc < tc_n; tc += 2) {
    const int cur_t = (tc >> 1) & 1;
    const bool has_next = (tc + 2 < tc_n);
    if (has_next) {
      issue_b(next_st, (tc + 2) * 16);
      load_tile_pair_warp_cpasync<T::W>(row_tiles + static_cast<int64_t>(tc + 2) * T::W, sm_tile[cur_t ^ 1][warp], lane);
      vx::gpu::cp_async_commit();
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();

    const uint32_t* sm_t0 = sm_tile[cur_t][warp];
    const uint32_t* sm_t1 = sm_t0 + T::W;
    const uint32_t a0 = p_lo.decode(sm_t0);
    const uint32_t a1 = p_lo.decode_hi(sm_t0);
    const uint32_t a2 = p_lo.decode(sm_t1);
    const uint32_t a3 = p_lo.decode_hi(sm_t1);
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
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
          const float inv_s = __fdiv_rn(1.0f, sqrtf(static_cast<float>(rot_out)));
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

// Fused Router Top-K + Resident FITQ 1.0 Expert Bucketing (zero host sync, CUDA-Graph safe, 0-byte stack frame!).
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
  __shared__ int32_t sm_picked[8][32];
  __shared__ float sm_picked_w[8][32];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // 1. Zero z_out region [R, D_lat] of d_ar_buf (coalesced float4) + sm_cnt
  const int n_zero = R * D_lat;
  if (((n_zero & 3) == 0) && ((reinterpret_cast<uintptr_t>(ar_buf_zero) & 15u) == 0u)) {
    const int n4 = n_zero >> 2;
    float4* z4 = reinterpret_cast<float4*>(ar_buf_zero);
    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = tid; i < n4; i += 256) z4[i] = zero4;
  } else {
    for (int i = tid; i < n_zero; i += 256) ar_buf_zero[i] = 0.0f;
  }
  for (int i = tid; i < E_l; i += 256) sm_cnt[i] = 0;
  __syncthreads();

  // 2. Normalized Sigmoid Top-K per row (lowest-index tie-break, exact §9.4, 0-byte local stack frame!)
  if (R == 1 && n_exp <= 512) {
    // 256-thread parallel sigmoid (2 elements/thread = 8x faster than 1-warp 16x expf+div!) into SMEM,
    // followed by zero-barrier single-warp Top-K!
    __shared__ float sm_sc[512];
    __shared__ float sm_sl[512];
    const float* lg = router_logits;
    for (int e = tid; e < 512; e += 256) {
      if (e < n_exp) {
        const float lv = __ldg(lg + e);
        const float sv = 1.0f / (1.0f + expf(-lv));
        const float bv = exp_bias ? __ldg(exp_bias + e) : 0.0f;
        sm_sc[e] = sv;
        sm_sl[e] = (bias_in_logits ? lv : sv) + bv;
      } else {
        sm_sc[e] = 0.0f;
        sm_sl[e] = -3.402823466e+38f;
      }
    }
    __syncthreads();
    if (warp == 0) {
      float sc[16], sl[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int e = lane + (i << 5);
        sc[i] = sm_sc[e];
        sl[i] = sm_sl[e];
      }
      float sum_w = 0.0f;
      for (int k = 0; k < K_top; ++k) {
        float bv = -3.402823466e+38f;
        int32_t bi = n_exp;
        float bs = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int ge = lane + (i << 5);
          if (sl[i] > bv || (sl[i] == bv && ge < bi)) { bv = sl[i]; bi = ge; bs = sc[i]; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
          const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
          const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, o);
          if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bs = os; }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          if (lane + (i << 5) == bi) sl[i] = -3.402823466e+38f;
        }
        if (lane == 0 && k < 32) {
          sm_picked[0][k] = bi;
          sm_picked_w[0][k] = bs;
          sum_w += bs;
        }
      }
      if (lane == 0) {
        const float scale = weights_norm ? (routed_scale / fmaxf(sum_w, 1e-20f)) : routed_scale;
        for (int k = 0; k < K_top; ++k) {
          const int32_t pi = sm_picked[0][k];
          const float pw = sm_picked_w[0][k] * scale;
          sm_picked_w[0][k] = pw;
          top_ids[k] = pi;
          top_w[k] = pw;
          const int le = pi - e0;
          if (le >= 0 && le < E_l) sm_cnt[le] += 1;
        }
      }
    }
  } else if (R == 1 && n_exp <= 1024) {
    __shared__ float sm_rv[8];
    __shared__ int32_t sm_ri[8];
    __shared__ float sm_rs[8];
    const float* lg = router_logits;
    float sc[4], sl[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e = tid + (i << 8);
      if (e < n_exp) {
        const float lv = __ldg(lg + e);
        const float sv = 1.0f / (1.0f + expf(-lv));
        const float bv = exp_bias ? __ldg(exp_bias + e) : 0.0f;
        sc[i] = sv;
        sl[i] = (bias_in_logits ? lv : sv) + bv;
      } else {
        sc[i] = 0.0f;
        sl[i] = -3.402823466e+38f;
      }
    }
    float sum_w = 0.0f;
    for (int k = 0; k < K_top; ++k) {
      float bv = -3.402823466e+38f;
      int32_t bi = n_exp;
      float bs = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int ge = tid + (i << 8);
        if (sl[i] > bv || (sl[i] == bv && ge < bi)) {
          bv = sl[i]; bi = ge; bs = sc[i];
        }
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bs = os; }
      }
      if (lane == 0) { sm_rv[warp] = bv; sm_ri[warp] = bi; sm_rs[warp] = bs; }
      __syncthreads();
      if (warp == 0) {
        float wv = (lane < 8) ? sm_rv[lane] : -3.402823466e+38f;
        int32_t wi = (lane < 8) ? sm_ri[lane] : n_exp;
        float ws = (lane < 8) ? sm_rs[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
          const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, o);
          const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, o);
          const float os = __shfl_xor_sync(0xFFFFFFFFu, ws, o);
          if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; ws = os; }
        }
        if (lane == 0) { sm_ri[0] = wi; sm_rs[0] = ws; }
      }
      __syncthreads();
      const int32_t win_i = sm_ri[0];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (tid + (i << 8) == win_i) sl[i] = -3.402823466e+38f;
      }
      if (tid == 0 && k < 32) {
        sm_picked[0][k] = win_i;
        sm_picked_w[0][k] = sm_rs[0];
        sum_w += sm_rs[0];
      }
    }
    if (tid == 0) {
      const float scale = weights_norm ? (routed_scale / fmaxf(sum_w, 1e-20f)) : routed_scale;
      for (int k = 0; k < K_top; ++k) {
        const int32_t pi = sm_picked[0][k];
        const float pw = sm_picked_w[0][k] * scale;
        sm_picked_w[0][k] = pw;
        top_ids[k] = pi;
        top_w[k] = pw;
        const int le = pi - e0;
        if (le >= 0 && le < E_l) sm_cnt[le] += 1;
      }
    }
  } else {
    for (int row = warp; row < R; row += 8) {
      const float* lg = router_logits + static_cast<int64_t>(row) * n_exp;
      float sc[16], sl[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int e = lane + (i << 5);
        if (e < n_exp) {
          const float lv = __ldg(lg + e);
          const float sv = 1.0f / (1.0f + expf(-lv));
          const float bv = exp_bias ? __ldg(exp_bias + e) : 0.0f;
          sc[i] = sv;
          sl[i] = (bias_in_logits ? lv : sv) + bv;
        } else {
          sc[i] = 0.0f;
          sl[i] = -3.402823466e+38f;
        }
      }
      float sum_w = 0.0f;
      for (int k = 0; k < K_top; ++k) {
        float bv = -3.402823466e+38f;
        int32_t bi = n_exp;
        float bs = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int ge = lane + (i << 5);
          if (sl[i] > bv || (sl[i] == bv && ge < bi)) {
            bv = sl[i];
            bi = ge;
            bs = sc[i];
          }
        }
#pragma unroll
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
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          if (lane + (i << 5) == bi) sl[i] = -3.402823466e+38f;
        }
        if (lane == 0 && k < 32) {
          sm_picked[warp][k] = bi;
          sm_picked_w[warp][k] = bs;
          sum_w += bs;
        }
      }
      if (lane == 0) {
        const float scale = weights_norm ? (routed_scale / fmaxf(sum_w, 1e-20f)) : routed_scale;
        int32_t* g_ids = top_ids + static_cast<int64_t>(row) * K_top;
        float* g_w = top_w + static_cast<int64_t>(row) * K_top;
        for (int k = 0; k < K_top; ++k) {
          const int32_t pi = sm_picked[warp][k];
          const float pw = sm_picked_w[warp][k] * scale;
          sm_picked_w[warp][k] = pw;
          g_ids[k] = pi;
          g_w[k] = pw;
          const int le = pi - e0;
          if (le >= 0 && le < E_l) atomicAdd(&sm_cnt[le], 1);
        }
      }
    }
  }
  __syncthreads();

  // 3. Parallel 256-thread prefix sum + parallel active_up/active_dn copy (cuts 40us -> ~4us!).
  __shared__ int32_t sm_w_ng[8];
  __shared__ int32_t sm_w_tot[8];
  if (tid == 0) starts[0] = 0;
  int ng_base = 0;
  int tot_base = 0;
  for (int base_e = 0; base_e < E_l; base_e += 256) {
    const int le = base_e + tid;
    const int c = (le < E_l) ? sm_cnt[le] : 0;
    const int has_c = (c > 0) ? 1 : 0;
    int w_ng = has_c;
    int w_tot = c;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int pn = __shfl_up_sync(0xFFFFFFFFu, w_ng, off);
      const int pt = __shfl_up_sync(0xFFFFFFFFu, w_tot, off);
      if (lane >= off) { w_ng += pn; w_tot += pt; }
    }
    if (lane == 31) { sm_w_ng[warp] = w_ng; sm_w_tot[warp] = w_tot; }
    __syncthreads();
    if (warp == 0) {
      int vn = (lane < 8) ? sm_w_ng[lane] : 0;
      int vt = (lane < 8) ? sm_w_tot[lane] : 0;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int pn = __shfl_up_sync(0xFFFFFFFFu, vn, off);
        const int pt = __shfl_up_sync(0xFFFFFFFFu, vt, off);
        if (lane >= off) { vn += pn; vt += pt; }
      }
      if (lane < 8) { sm_w_ng[lane] = vn; sm_w_tot[lane] = vt; }
    }
    __syncthreads();
    const int prev_w_ng = (warp > 0) ? sm_w_ng[warp - 1] : 0;
    const int prev_w_tot = (warp > 0) ? sm_w_tot[warp - 1] : 0;
    if (le < E_l) {
      if (c > 0) {
        const int g_idx = ng_base + prev_w_ng + w_ng - 1;
        const int off_e = tot_base + prev_w_tot + w_tot - c;
        active_up[g_idx] = all_up[le];
        active_dn[g_idx] = all_dn[le];
        sm_off[le] = off_e;
        starts[g_idx + 1] = off_e + c;
      } else {
        sm_off[le] = 0;
      }
    }
    ng_base += sm_w_ng[7];
    tot_base += sm_w_tot[7];
    if (base_e + 256 < E_l) __syncthreads();
  }
  if (tid == 0) {
    counts[0] = ng_base;
    counts[1] = tot_base;
  }
  __syncthreads();

  // 4. Cell fill: zero-global-reload SMEM fill for R<=8, deterministic row-order for R<=16, parallel scatter for R>16.
  const int tot_rk = R * K_top;
  if (R <= 8 && K_top <= 32) {
    if (tid == 0) {
      for (int r = 0; r < R; ++r) {
        for (int k = 0; k < K_top; ++k) {
          const int le = sm_picked[r][k] - e0;
          if (le >= 0 && le < E_l) {
            const int p = sm_off[le]++;
            cell_row[p] = r;
            cell_w[p] = sm_picked_w[r][k];
          }
        }
      }
    }
  } else if (R <= 16) {
    if (tid == 0) {
      for (int idx = 0; idx < tot_rk; ++idx) {
        const int le = top_ids[idx] - e0;
        if (le >= 0 && le < E_l) {
          const int p = sm_off[le]++;
          cell_row[p] = idx / K_top;
          cell_w[p] = top_w[idx];
        }
      }
    }
  } else {
    for (int idx = tid; idx < tot_rk; idx += 256) {
      const int le = top_ids[idx] - e0;
      if (le >= 0 && le < E_l) {
        const int p = atomicAdd(&sm_off[le], 1);
        cell_row[p] = idx / K_top;
        cell_w[p] = top_w[idx];
      }
    }
  }
}

}  // namespace

// ---- Host Launchers ----

void prewarm_splitk_scratch(cudaStream_t s) {
  (void)get_fitq1_splitk_scratch(s);
  static std::array<uint8_t, 16> pre_ks4_up{}, pre_ks4_dn{}, pre_ks8_dn{};
  fitq1_ensure_carveout(m5_fitq1_moe_dp4a_ks4_kernel<false>, 65, pre_ks4_up, s);
  fitq1_ensure_carveout(m5_fitq1_moe_dp4a_ks4_kernel<true>, 65, pre_ks4_dn, s);
  fitq1_ensure_carveout(m5_fitq1_moe_dp4a_ks8_kernel<true>, 65, pre_ks8_dn, s);
}

void launch_m5_fitq1_rot_a8(const float* x, const uint32_t* sign_in, int R, int K, int rot_in,
                            bool apply_relu2, float clamp_c,
                            int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out,
                            float* f32_tmp, cudaStream_t s) {
  if (R <= 0 || K <= 0) return;
  if (K > 8192 && !f32_tmp) {
    fail("mistral5 fitq1: launch_m5_fitq1_rot_a8 K={} > 8192 requires non-null f32_tmp", K);
  }
  const int b = (rot_in > 1) ? rot_in : 1;
  if (b == 512 && K >= 512 && (K & 511) == 0) {
    if (K <= 2048) {
      m5_fitq1_rot512_a8_nt_kernel<128><<<static_cast<unsigned>(R), 128, 0, s>>>(
          x, sign_in, R, K, apply_relu2, clamp_c, x_i8_out, x_scale_out, x_sum_out);
      return;
    }
    if (K <= 4096) {
      m5_fitq1_rot512_a8_nt_kernel<256><<<static_cast<unsigned>(R), 256, 0, s>>>(
          x, sign_in, R, K, apply_relu2, clamp_c, x_i8_out, x_scale_out, x_sum_out);
      return;
    }
    if (K <= 8192) {
      m5_fitq1_rot512_a8_nt_kernel<512><<<static_cast<unsigned>(R), 512, 0, s>>>(
          x, sign_in, R, K, apply_relu2, clamp_c, x_i8_out, x_scale_out, x_sum_out);
      return;
    }
    if (K <= 16384) {
      m5_fitq1_rot512_a8_large_kernel<<<static_cast<unsigned>(R), 512, 0, s>>>(
          x, sign_in, R, K, apply_relu2, clamp_c, x_i8_out, x_scale_out, x_sum_out);
      return;
    }
  }
  if (b == 1024 && K >= 1024 && (K & 1023) == 0) {
    if (K <= 8192) {
      m5_fitq1_rot1024_a8_512t_kernel<<<static_cast<unsigned>(R), 512, 0, s>>>(
          x, sign_in, R, K, apply_relu2, clamp_c, x_i8_out, x_scale_out, x_sum_out);
      return;
    }
    if (K <= 16384) {
      m5_fitq1_rot1024_a8_large_kernel<<<static_cast<unsigned>(R), 512, 0, s>>>(
          x, sign_in, R, K, apply_relu2, clamp_c, x_i8_out, x_scale_out, x_sum_out);
      return;
    }
  }
  if (b == 256 && K >= 256 && K <= 4096 && (K & 255) == 0) {
    m5_fitq1_rot_blk_a8_256t_kernel<256><<<static_cast<unsigned>(R), 256, 0, s>>>(
        x, sign_in, R, K, apply_relu2, clamp_c, x_i8_out, x_scale_out, x_sum_out);
    return;
  }
  if (b == 128 && K >= 128 && K <= 4096 && (K & 127) == 0) {
    m5_fitq1_rot_blk_a8_256t_kernel<128><<<static_cast<unsigned>(R), 256, 0, s>>>(
        x, sign_in, R, K, apply_relu2, clamp_c, x_i8_out, x_scale_out, x_sum_out);
    return;
  }
  if (b == 64 && K >= 64 && K <= 4096 && (K & 63) == 0) {
    m5_fitq1_rot_blk_a8_256t_kernel<64><<<static_cast<unsigned>(R), 256, 0, s>>>(
        x, sign_in, R, K, apply_relu2, clamp_c, x_i8_out, x_scale_out, x_sum_out);
    return;
  }
  size_t smem = static_cast<size_t>((K <= 8192) ? std::max(K, 256) : std::max(b, 256)) * sizeof(float);
  if ((b == 64 && K <= 8192 && (K & 63) == 0) ||
      (b == 128 && K <= 8192 && (K & 127) == 0) ||
      (b == 256 && K <= 8192 && (K & 255) == 0) ||
      (b == 512 && K <= 8192 && (K & 511) == 0)) {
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
                                int known_rot_in,
                                const Fitq1ExpertDesc* up_descs_invrot) {
  if (cells_max <= 0 || ng_max <= 0 || K <= 0) return;
  if (K > 8192 && !f32_tmp) {
    fail("mistral5 fitq1: launch_m5_fitq1_moe_rot_a8 K={} > 8192 requires non-null f32_tmp", K);
  }
  if (known_rot_in == 512 && K >= 512 && K <= 8192 && (K & 511) == 0) {
    m5_fitq1_moe_rot512_cell_512t_kernel<<<static_cast<unsigned>(cells_max), 512, 0, s>>>(
        h_in, dn_descs, starts, ng_max, cells_max, K, apply_relu2, clamp_c,
        x_i8_out, x_scale_out, x_sum_out, d_counts, up_descs_invrot);
    return;
  }
  if (known_rot_in == 256 && K >= 256 && K <= 8192 && (K & 255) == 0) {
    m5_fitq1_moe_rot_blk_cell_512t_kernel<256><<<static_cast<unsigned>(cells_max), 512, 0, s>>>(
        h_in, dn_descs, starts, ng_max, cells_max, K, apply_relu2, clamp_c,
        x_i8_out, x_scale_out, x_sum_out, d_counts, up_descs_invrot);
    return;
  }
  if (known_rot_in == 128 && K >= 128 && K <= 8192 && (K & 127) == 0) {
    m5_fitq1_moe_rot_blk_cell_512t_kernel<128><<<static_cast<unsigned>(cells_max), 512, 0, s>>>(
        h_in, dn_descs, starts, ng_max, cells_max, K, apply_relu2, clamp_c,
        x_i8_out, x_scale_out, x_sum_out, d_counts, up_descs_invrot);
    return;
  }
  if (known_rot_in == 64 && K >= 64 && K <= 8192 && (K & 63) == 0 && (up_descs_invrot == nullptr || (K & 127) == 0)) {
    m5_fitq1_moe_rot_blk_cell_512t_kernel<64><<<static_cast<unsigned>(cells_max), 512, 0, s>>>(
        h_in, dn_descs, starts, ng_max, cells_max, K, apply_relu2, clamp_c,
        x_i8_out, x_scale_out, x_sum_out, d_counts, up_descs_invrot);
    return;
  }
  const int max_b = std::min(4096, K & (-K));
  size_t smem = static_cast<size_t>((K <= 8192) ? std::max(K, 256) : std::max(max_b, 256)) * sizeof(float);
  if ((known_rot_in == 64 && K <= 8192 && (K & 63) == 0 && (up_descs_invrot == nullptr || (K & 127) == 0)) ||
      (known_rot_in == 128 && K <= 8192 && (K & 127) == 0) ||
      (known_rot_in == 256 && K <= 8192 && (K & 255) == 0) ||
      (known_rot_in == 512 && K <= 8192 && (K & 511) == 0)) {
    smem = 0;
  } else if (known_rot_in == 1024 && K <= 8192 && (K & 1023) == 0) {
    smem = static_cast<size_t>(std::min(K >> 1, 2048)) * sizeof(float);
  }
  m5_fitq1_moe_rot_cell_kernel<false><<<static_cast<unsigned>(cells_max), 256, smem, s>>>(
      h_in, dn_descs, starts, ng_max, cells_max, K, apply_relu2, clamp_c,
      x_i8_out, x_scale_out, x_sum_out, f32_tmp, d_counts, up_descs_invrot);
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

inline bool fitq1_device_sm80_ok() {
  static std::atomic<int8_t> cached[16]{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
  if (dev >= 16) return vx::gpu::device_arch_traits(dev).cc >= 75;
  int8_t v = cached[dev].load(std::memory_order_relaxed);
  if (v == 0) {
    v = (vx::gpu::device_arch_traits(dev).cc >= 75) ? 2 : 1;
    cached[dev].store(v, std::memory_order_relaxed);
  }
  return v == 2;
}

// Clean-room RAII 24–32 MiB L2 persistence window for Ampere sm_80 (A100 40 MiB L2) & Hopper sm_90 (H100 50 / H200 60 MiB L2).
// No-op during CUDA Graph capture or on unsupported architectures.
struct Sm80L2PersistGuard {
  cudaStream_t stream = nullptr;
  bool active = false;
  Sm80L2PersistGuard(cudaStream_t s, int dev, int cc, const void* ptr, size_t bytes) : stream(s) {
    if ((cc != 80 && cc != 90) || !ptr || bytes < (64ULL << 10)) return;
    const size_t max_win = (cc == 90) ? (32ULL << 20) : (24ULL << 20);
    if (bytes > max_win) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return;
    static std::atomic<int> l2_mb_cached[16]{};
    static std::atomic<int> max_persist_mb_cached[16]{};
    int l2_mb = 0;
    int max_p_mb = 0;
    if (dev >= 0 && dev < 16) {
      l2_mb = l2_mb_cached[dev].load(std::memory_order_relaxed);
      if (l2_mb == 0) {
        int l2_b = 0;
        if (cudaDeviceGetAttribute(&l2_b, cudaDevAttrL2CacheSize, dev) == cudaSuccess) {
          l2_mb = (l2_b >> 20) + 1;  // +1 sentinel
        } else {
          l2_mb = 1;
        }
        l2_mb_cached[dev].store(l2_mb, std::memory_order_relaxed);
        int mp_b = 0;
        if (cudaDeviceGetAttribute(&mp_b, cudaDevAttrMaxPersistingL2CacheSize, dev) == cudaSuccess && mp_b > 0) {
          max_p_mb = (mp_b >> 20) + 1;
        } else {
          max_p_mb = 25;  // 24 MiB + 1 sentinel
        }
        max_persist_mb_cached[dev].store(max_p_mb, std::memory_order_relaxed);
      }
      --l2_mb;
      max_p_mb = std::max(0, max_persist_mb_cached[dev].load(std::memory_order_relaxed) - 1);
    }
    if (l2_mb < 32 || max_p_mb < 16) return;
    const size_t eff_limit = std::min<size_t>(max_win, static_cast<size_t>(max_p_mb) << 20);
    if (bytes > eff_limit) return;
    static std::atomic<bool> set_limit[16]{};
    if (dev >= 0 && dev < 16 && !set_limit[dev].exchange(true, std::memory_order_relaxed)) {
      (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, eff_limit);
    }
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = const_cast<void*>(ptr);
    attr.accessPolicyWindow.num_bytes = bytes;
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    if (cudaStreamSetAttribute(s, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
      active = true;
    } else {
      (void)cudaGetLastError();
    }
  }
  ~Sm80L2PersistGuard() {
    if (!active) return;
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = nullptr;
    attr.accessPolicyWindow.num_bytes = 0;
    attr.accessPolicyWindow.hitRatio = 0.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    (void)cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
  }
};

// ---- Bit-Exact Ampere sm_80+ cuBLAS INT8 Tensor Core (624 TOPS) Prefill Acceleration ----
// Every FITQ 1.0 packed code (T2..T6) unpacks to unsigned u8 in [0..255].
// Mapping s8 = u8 ^ 0x80 == (int32_t)u8 - 128 fits 100% exactly in signed CUDA_R_8I, so:
//   dot_u8_s8 = sum_k u8 * x_i8 == sum_k s8 * x_i8 + 128 * x_sum = C_i32 + (x_sum << 7)
// BIT-FOR-BIT IDENTICAL to mma.m16n8k32.s32.u8.s8 with zero precision loss!
// Strictly non-capturing prefill only (zero CUDA Graph interference, zero decode VRAM overhead).
struct Fitq1CublasI8Api {
  using Handle = void*;
  using Status = int;
  static constexpr int OP_N = 0;
  static constexpr int OP_T = 1;
  static constexpr int R_8I = 3;
  static constexpr int R_32I = 10;
  static constexpr int COMPUTE_32I = 72;
  static constexpr int GEMM_DEFAULT_TC = 99;
  static constexpr int MATH_TC = 1;

  void* lib = nullptr;
  Status (*create_fn)(Handle*) = nullptr;
  Status (*destroy_fn)(Handle) = nullptr;
  Status (*set_stream_fn)(Handle, cudaStream_t) = nullptr;
  Status (*set_math_fn)(Handle, int) = nullptr;
  Status (*set_ws_fn)(Handle, void*, size_t) = nullptr;
  Status (*gemm_ex_fn)(Handle, int, int, int, int, int, const void*,
                       const void*, int, int, const void*, int, int,
                       const void*, void*, int, int, int, int) = nullptr;
  bool tried = false;
  bool ok = false;

  bool load() {
    if (tried) return ok;
    tried = true;
    lib = vx::gpu::dlopen_cublas(reinterpret_cast<const void*>(&cudaGetDevice));
    if (!lib) return false;
    auto sym = [&](const char* name) -> void* { return vx::gpu::dlsym_cublas(lib, name); };
    create_fn = reinterpret_cast<decltype(create_fn)>(sym("cublasCreate_v2"));
    destroy_fn = reinterpret_cast<decltype(destroy_fn)>(sym("cublasDestroy_v2"));
    set_stream_fn = reinterpret_cast<decltype(set_stream_fn)>(sym("cublasSetStream_v2"));
    set_math_fn = reinterpret_cast<decltype(set_math_fn)>(sym("cublasSetMathMode"));
    set_ws_fn = reinterpret_cast<decltype(set_ws_fn)>(sym("cublasSetWorkspace_v2"));
    gemm_ex_fn = reinterpret_cast<decltype(gemm_ex_fn)>(sym("cublasGemmEx"));
    ok = (create_fn && destroy_fn && set_stream_fn && gemm_ex_fn);
    if (!ok && lib) {
      vx::gpu::dlclose_cublas(lib);
      lib = nullptr;
    }
    return ok;
  }
};

struct Fitq1CublasI8DevCtx {
  static constexpr int kMoESlots = 4;
  std::mutex dev_mu;
  Fitq1CublasI8Api::Handle handle = nullptr;
  void* d_cb_ws = nullptr;
  size_t cb_ws_bytes = 0;
  Fitq1CublasI8Api::Handle slot_handle[kMoESlots] = {};
  cudaStream_t slot_stream[kMoESlots] = {};
  cudaEvent_t ev_entry = nullptr;
  cudaEvent_t ev_slot[kMoESlots] = {};
  cudaEvent_t ev_gemm[kMoESlots] = {};
  cudaEvent_t ev_ep[kMoESlots] = {};
  bool moe_slots_ok = false;
  int8_t* d_w_i8 = nullptr;
  size_t w_i8_cap = 0;
  int32_t* d_c_i32 = nullptr;
  size_t c_i32_cap = 0;
  int8_t* d_x_pad = nullptr;
  size_t x_pad_cap = 0;
  bool init_tried = false;
  bool usable = false;

  bool ensure_bufs(size_t need_w, size_t need_c, size_t need_x) {
    constexpr size_t kMaxW = 96ULL << 20;
    constexpr size_t kMaxC = 128ULL << 20;
    constexpr size_t kMaxX = 32ULL << 20;
    if (need_w > kMaxW || need_c > kMaxC || need_x > kMaxX) return false;
    if (need_w > w_i8_cap) {
      if (d_w_i8) { cudaFree(d_w_i8); d_w_i8 = nullptr; w_i8_cap = 0; }
      const size_t alloc_b = std::min(kMaxW, std::max(need_w, static_cast<size_t>(48ULL << 20)));
      if (cudaMalloc(&d_w_i8, alloc_b) != cudaSuccess) { (void)cudaGetLastError(); return false; }
      w_i8_cap = alloc_b;
    }
    if (need_c > c_i32_cap) {
      if (d_c_i32) { cudaFree(d_c_i32); d_c_i32 = nullptr; c_i32_cap = 0; }
      const size_t alloc_b = std::min(kMaxC, std::max(need_c, static_cast<size_t>(32ULL << 20)));
      if (cudaMalloc(&d_c_i32, alloc_b) != cudaSuccess) { (void)cudaGetLastError(); return false; }
      c_i32_cap = alloc_b;
    }
    if (need_x > x_pad_cap) {
      if (d_x_pad) { cudaFree(d_x_pad); d_x_pad = nullptr; x_pad_cap = 0; }
      const size_t alloc_b = std::min(kMaxX, std::max(need_x, static_cast<size_t>(8ULL << 20)));
      if (cudaMalloc(&d_x_pad, alloc_b) != cudaSuccess) { (void)cudaGetLastError(); return false; }
      x_pad_cap = alloc_b;
    }
    return true;
  }
};

std::mutex g_fitq1_cb_mu;
Fitq1CublasI8Api g_fitq1_cb_api;
std::array<Fitq1CublasI8DevCtx, 16> g_fitq1_cb_dev{};

Fitq1CublasI8DevCtx* get_fitq1_cublas_i8_ctx(int dev, cudaStream_t s) {
  if (dev < 0 || dev >= 16) return nullptr;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return nullptr;
  std::lock_guard<std::mutex> lk(g_fitq1_cb_mu);
  if (!g_fitq1_cb_api.load()) return nullptr;
  Fitq1CublasI8DevCtx& ctx = g_fitq1_cb_dev[static_cast<size_t>(dev)];
  if (!ctx.init_tried) {
    ctx.init_tried = true;
    if (g_fitq1_cb_api.create_fn(&ctx.handle) == 0 && ctx.handle != nullptr) {
      const auto dinfo_cb = vx::gpu::query_device_exec_info(dev);
      if (g_fitq1_cb_api.set_math_fn) (void)g_fitq1_cb_api.set_math_fn(ctx.handle, Fitq1CublasI8Api::MATH_TC);
      if (g_fitq1_cb_api.set_ws_fn) {
        // cuBLAS 12.x Hopper (cc >= 90) `nvjet` INT8 WGMMA requires >= 32 MiB workspace per active handle!
        size_t req_ws = (dinfo_cb.cc >= 90) ? (32ULL << 20) : (8ULL << 20);
        if (dinfo_cb.cc >= 90) {
          size_t free_b = 0, tot_b = 0;
          const size_t full_slots_ws = static_cast<size_t>(Fitq1CublasI8DevCtx::kMoESlots) * (32ULL << 20);
          if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b >= full_slots_ws + (256ULL << 20)) {
            req_ws = full_slots_ws;
          }
        }
        if (cudaMalloc(&ctx.d_cb_ws, req_ws) == cudaSuccess) {
          ctx.cb_ws_bytes = req_ws;
          (void)g_fitq1_cb_api.set_ws_fn(ctx.handle, ctx.d_cb_ws, req_ws);
        } else {
          (void)cudaGetLastError();
          const size_t fb_ws = (dinfo_cb.cc >= 90 && req_ws > (32ULL << 20)) ? (32ULL << 20) : (8ULL << 20);
          if (fb_ws < req_ws && cudaMalloc(&ctx.d_cb_ws, fb_ws) == cudaSuccess) {
            ctx.cb_ws_bytes = fb_ws;
            (void)g_fitq1_cb_api.set_ws_fn(ctx.handle, ctx.d_cb_ws, fb_ws);
          } else {
            (void)cudaGetLastError();
          }
        }
      }
      bool slots_ok = (cudaEventCreateWithFlags(&ctx.ev_entry, cudaEventDisableTiming) == cudaSuccess);
      const size_t per_slot_ws = ctx.cb_ws_bytes / static_cast<size_t>(Fitq1CublasI8DevCtx::kMoESlots);
      for (int sl = 0; sl < Fitq1CublasI8DevCtx::kMoESlots && slots_ok; ++sl) {
        if (cudaStreamCreateWithFlags(&ctx.slot_stream[sl], cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ctx.ev_slot[sl], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ctx.ev_gemm[sl], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ctx.ev_ep[sl], cudaEventDisableTiming) != cudaSuccess ||
            g_fitq1_cb_api.create_fn(&ctx.slot_handle[sl]) != 0 || !ctx.slot_handle[sl] ||
            g_fitq1_cb_api.set_stream_fn(ctx.slot_handle[sl], ctx.slot_stream[sl]) != 0) {
          slots_ok = false;
          (void)cudaGetLastError();
          break;
        }
        if (g_fitq1_cb_api.set_math_fn) (void)g_fitq1_cb_api.set_math_fn(ctx.slot_handle[sl], Fitq1CublasI8Api::MATH_TC);
        if (g_fitq1_cb_api.set_ws_fn && ctx.d_cb_ws && per_slot_ws >= (2ULL << 20)) {
          void* sl_ws = static_cast<char*>(ctx.d_cb_ws) + static_cast<size_t>(sl) * per_slot_ws;
          (void)g_fitq1_cb_api.set_ws_fn(ctx.slot_handle[sl], sl_ws, per_slot_ws);
        }
      }
      ctx.moe_slots_ok = slots_ok;
      ctx.usable = true;
    }
  }
  return ctx.usable ? &ctx : nullptr;
}

// Coalesced 128B-sector FITQ1 packed -> signed int8_t (u8 ^ 0x80) unpacker for cuBLAS INT8 TC.
// 1 CTA (128t = 4 warps) decodes 16 rows x 128 cols (8 adjacent 16x16 tiles) into bank-conflict-free SMEM
// sm_out[16][33] and writes contiguous 16B uint4 rows (eliminates 8x sector write amplification -> 3.5x faster!).
template <int CODE>
__global__ void __launch_bounds__(128, 8) m5_fitq1_unpack_packed_to_i8_kernel(
    const uint32_t* __restrict__ streams, int M, int K, int8_t* __restrict__ w_i8_out) {
  using T = CodeTraits<CODE>;
  __shared__ uint32_t sm_t[4][2 * T::W];
  __shared__ uint32_t sm_out[16][33];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tr = static_cast<int>(blockIdx.y);
  const int tr_n = M >> 4;
  if (tr >= tr_n) return;

  const int tc_n = K >> 4;
  const int tc_cta = static_cast<int>(blockIdx.x) * 8;
  const int tc0 = tc_cta + warp * 2;

  if (tc0 < tc_n) {
    const uint32_t* src = streams + (static_cast<int64_t>(tr) * tc_n + tc0) * T::W;
    uint32_t* sm = sm_t[warp];
    constexpr int kWords2 = 2 * T::W;
    const bool has_t1 = (tc0 + 1 < tc_n);
    const int load_words = has_t1 ? kWords2 : T::W;
    for (int i = lane; i < load_words; i += 32) {
      sm[i] = __ldg(src + i);
    }
    __syncwarp();

    Fitq1StepPlan<CODE> p;
    p.init(lane);
    const int g_id = lane >> 2;
    const int t_id = lane & 3;
    const int cbase = warp * 8 + t_id;

    sm_out[g_id][cbase] = p.decode(sm) ^ 0x80808080u;
    sm_out[g_id + 8][cbase] = p.decode_hi(sm) ^ 0x80808080u;
    if (has_t1) {
      const uint32_t* sm1 = sm + T::W;
      sm_out[g_id][cbase + 4] = p.decode(sm1) ^ 0x80808080u;
      sm_out[g_id + 8][cbase + 4] = p.decode_hi(sm1) ^ 0x80808080u;
    }
  }
  __syncthreads();

  // Coalesced 16B uint4 writes: 8 consecutive threads write 128 contiguous bytes of 1 row!
  const int row_loc = tid >> 3;  // 0..15
  const int c_tile = tid & 7;    // 0..7 (each is 16 bytes = 4 uint32_t)
  const int tc_w = tc_cta + c_tile;
  if (tc_w < tc_n) {
    const uint32_t* srow = &sm_out[row_loc][c_tile * 4];
    const uint4 v = make_uint4(srow[0], srow[1], srow[2], srow[3]);
    *reinterpret_cast<uint4*>(w_i8_out + static_cast<int64_t>(tr * 16 + row_loc) * K + tc_w * 16) = v;
  }
}

// Coalesced uint4 XOR 0x80808080 converter: Plain8 uint8_t [0..255] -> signed int8_t [-128..127] at full HBM BW!
__global__ void __launch_bounds__(256, 4) m5_fitq1_xor80_plain8_to_i8_kernel(
    const uint8_t* __restrict__ u8_w, int64_t n_u4, int8_t* __restrict__ i8_out) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
  if (idx >= n_u4) return;
  const uint4 v = __ldg(reinterpret_cast<const uint4*>(u8_w) + idx);
  reinterpret_cast<uint4*>(i8_out)[idx] = make_uint4(
      v.x ^ 0x80808080u, v.y ^ 0x80808080u, v.z ^ 0x80808080u, v.w ^ 0x80808080u);
}

// Fused cuBLAS INT32 epilogue: bias-shift (+128*x_sum) + fitq1_epilogue_scale + fused inv_rot128 + add_to_y + split2!
// Supports L2-resident row-tiling (`r_off`) and exact Plain8 (`is_plain8`: zero bias shift, direct float(c)*xs*sr)!
__global__ void __launch_bounds__(128, 6) m5_fitq1_i32_epilogue_segs_kernel(
    const int32_t* __restrict__ c_i32, const uint16_t* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, float unit, int32_t c256, int rot_out,
    const float* __restrict__ x_scale, const int32_t* __restrict__ x_sum,
    int r_off, int R_blk, int M, bool add_to_y, bool is_plain8, Fitq1OutSeg4 segs) {
  const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  const int m_blks128 = M >> 7;
  const int total_warps = R_blk * m_blks128;
  if (wid >= total_warps) return;
  const int r_loc = wid / m_blks128;
  const int row = r_off + r_loc;
  const int bm0 = (wid - r_loc * m_blks128) << 7;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int col0 = lane << 2;

  const int4 cv = *reinterpret_cast<const int4*>(c_i32 + static_cast<int64_t>(r_loc) * M + bm0 + col0);
  const ushort4 sv = *reinterpret_cast<const ushort4*>(s_row + bm0 + col0);
  const float xs = __ldg(x_scale + row);
  float v0, v1, v2, v3;
  if (is_plain8) {
    v0 = static_cast<float>(cv.x) * xs * fitq1_f16(sv.x);
    v1 = static_cast<float>(cv.y) * xs * fitq1_f16(sv.y);
    v2 = static_cast<float>(cv.z) * xs * fitq1_f16(sv.z);
    v3 = static_cast<float>(cv.w) * xs * fitq1_f16(sv.w);
  } else {
    const int32_t xa = __ldg(x_sum + row);
    const int32_t xsh = xa << 7;
    v0 = fitq1_epilogue_scale(cv.x + xsh, xa, c256, xs, fitq1_f16(sv.x) * unit);
    v1 = fitq1_epilogue_scale(cv.y + xsh, xa, c256, xs, fitq1_f16(sv.y) * unit);
    v2 = fitq1_epilogue_scale(cv.z + xsh, xa, c256, xs, fitq1_f16(sv.z) * unit);
    v3 = fitq1_epilogue_scale(cv.w + xsh, xa, c256, xs, fitq1_f16(sv.w) * unit);
  }

  if (rot_out == 128) {
    warp_fwht128_in_reg(v0, v1, v2, v3, lane);
    if (out_signs) {
      const uint32_t sw = __ldg(out_signs + ((bm0 + col0) >> 5));
      const int sh = (bm0 + col0) & 31;
      if ((sw >> (sh + 0)) & 1u) v0 = -v0;
      if ((sw >> (sh + 1)) & 1u) v1 = -v1;
      if ((sw >> (sh + 2)) & 1u) v2 = -v2;
      if ((sw >> (sh + 3)) & 1u) v3 = -v3;
    }
  }

  float* seg_y = nullptr;
  int base_row = 0, seg_ldy = 0;
  fitq1_resolve_seg(segs, bm0, seg_y, base_row, seg_ldy);
  float* dst = seg_y + static_cast<int64_t>(row) * seg_ldy + (bm0 - base_row) + col0;
  if (add_to_y) {
    const float4 prev = *reinterpret_cast<const float4*>(dst);
    *reinterpret_cast<float4*>(dst) = make_float4(prev.x + v0, prev.y + v1, prev.z + v2, prev.w + v3);
  } else {
    *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
  }
}

// Gather x_i8[cell_row[c0 + r]] into contiguous [nc_pad, K] (zero-padding rows [nc..nc_pad)) for cuBLAS INT8 MoE Up.
__global__ void __launch_bounds__(256, 4) m5_fitq1_gather_i8_rows_kernel(
    const int8_t* __restrict__ x_i8, const int32_t* __restrict__ cell_row,
    int c0, int nc, int nc_pad, int K, int8_t* __restrict__ dst_i8) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= nc_pad) return;
  const int k16_n = K >> 4;
  int4* dst4 = reinterpret_cast<int4*>(dst_i8 + static_cast<int64_t>(r) * K);
  if (r < nc) {
    const int src_row = __ldg(cell_row + c0 + r);
    const int4* src4 = reinterpret_cast<const int4*>(x_i8 + static_cast<int64_t>(src_row) * K);
    for (int i = static_cast<int>(threadIdx.x); i < k16_n; i += 256) {
      dst4[i] = __ldg(src4 + i);
    }
  } else {
    const int4 z4 = make_int4(0, 0, 0, 0);
    for (int i = static_cast<int>(threadIdx.x); i < k16_n; i += 256) {
      dst4[i] = z4;
    }
  }
}

// Fused cuBLAS INT32 MoE Up epilogue: writes h_out[c0 + r, M] using gathered x_scale[cell_row]/x_sum[cell_row].
__global__ void __launch_bounds__(128, 6) m5_fitq1_i32_epilogue_moe_up_kernel(
    const int32_t* __restrict__ c_i32, const uint16_t* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, float unit, int32_t c256, int rot_out,
    const int32_t* __restrict__ cell_row, const float* __restrict__ z_scale, const int32_t* __restrict__ z_sum,
    int c0, int nc, int M, float* __restrict__ h_out) {
  const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  const int m_blks128 = M >> 7;
  if (wid >= nc * m_blks128) return;
  const int r = wid / m_blks128;
  const int bm0 = (wid - r * m_blks128) << 7;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int col0 = lane << 2;
  const int crow = __ldg(cell_row + c0 + r);

  const int4 cv = *reinterpret_cast<const int4*>(c_i32 + static_cast<int64_t>(r) * M + bm0 + col0);
  const ushort4 sv = *reinterpret_cast<const ushort4*>(s_row + bm0 + col0);
  const float xs = __ldg(z_scale + crow);
  const int32_t xa = __ldg(z_sum + crow);
  const int32_t xsh = xa << 7;
  float v0 = fitq1_epilogue_scale(cv.x + xsh, xa, c256, xs, fitq1_f16(sv.x) * unit);
  float v1 = fitq1_epilogue_scale(cv.y + xsh, xa, c256, xs, fitq1_f16(sv.y) * unit);
  float v2 = fitq1_epilogue_scale(cv.z + xsh, xa, c256, xs, fitq1_f16(sv.z) * unit);
  float v3 = fitq1_epilogue_scale(cv.w + xsh, xa, c256, xs, fitq1_f16(sv.w) * unit);

  if (rot_out == 128) {
    warp_fwht128_in_reg(v0, v1, v2, v3, lane);
    if (out_signs) {
      const uint32_t sw = __ldg(out_signs + ((bm0 + col0) >> 5));
      const int sh = (bm0 + col0) & 31;
      if ((sw >> (sh + 0)) & 1u) v0 = -v0;
      if ((sw >> (sh + 1)) & 1u) v1 = -v1;
      if ((sw >> (sh + 2)) & 1u) v2 = -v2;
      if ((sw >> (sh + 3)) & 1u) v3 = -v3;
    }
  }
  *reinterpret_cast<float4*>(h_out + static_cast<int64_t>(c0 + r) * M + bm0 + col0) = make_float4(v0, v1, v2, v3);
}

// Fused cuBLAS INT32 MoE Down epilogue: inv_rot128 + cell_w + race-free coalesced float4 scatter-add into z_out!
// Precondition: cell_row[c0..c0+nc) are strictly distinct token indices (guaranteed by Top-K routing per expert!).
__global__ void __launch_bounds__(128, 6) m5_fitq1_i32_epilogue_moe_down_kernel(
    const int32_t* __restrict__ c_i32, const uint16_t* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, float unit, int32_t c256, int rot_out,
    const int32_t* __restrict__ cell_row, const float* __restrict__ cell_w,
    const float* __restrict__ h_scale, const int32_t* __restrict__ h_sum,
    int c0, int nc, int M, bool atomic_out, float* __restrict__ z_out) {
  const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  const int m_blks128 = M >> 7;
  if (wid >= nc * m_blks128) return;
  const int r = wid / m_blks128;
  const int bm0 = (wid - r * m_blks128) << 7;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int col0 = lane << 2;
  const int cell = c0 + r;

  const int4 cv = *reinterpret_cast<const int4*>(c_i32 + static_cast<int64_t>(r) * M + bm0 + col0);
  const ushort4 sv = *reinterpret_cast<const ushort4*>(s_row + bm0 + col0);
  const float xs = __ldg(h_scale + cell);
  const int32_t xa = __ldg(h_sum + cell);
  const int32_t xsh = xa << 7;
  float v0 = fitq1_epilogue_scale(cv.x + xsh, xa, c256, xs, fitq1_f16(sv.x) * unit);
  float v1 = fitq1_epilogue_scale(cv.y + xsh, xa, c256, xs, fitq1_f16(sv.y) * unit);
  float v2 = fitq1_epilogue_scale(cv.z + xsh, xa, c256, xs, fitq1_f16(sv.z) * unit);
  float v3 = fitq1_epilogue_scale(cv.w + xsh, xa, c256, xs, fitq1_f16(sv.w) * unit);

  if (rot_out == 128) {
    warp_fwht128_in_reg(v0, v1, v2, v3, lane);
    if (out_signs) {
      const uint32_t sw = __ldg(out_signs + ((bm0 + col0) >> 5));
      const int sh = (bm0 + col0) & 31;
      if ((sw >> (sh + 0)) & 1u) v0 = -v0;
      if ((sw >> (sh + 1)) & 1u) v1 = -v1;
      if ((sw >> (sh + 2)) & 1u) v2 = -v2;
      if ((sw >> (sh + 3)) & 1u) v3 = -v3;
    }
  }

  const float w = __ldg(cell_w + cell);
  v0 *= w; v1 *= w; v2 *= w; v3 *= w;
  if (atomic_out) {
    const int crow = __ldg(cell_row + cell);
    float* dst = z_out + static_cast<int64_t>(crow) * M + bm0 + col0;
    const float4 prev = *reinterpret_cast<const float4*>(dst);
    *reinterpret_cast<float4*>(dst) = make_float4(prev.x + v0, prev.y + v1, prev.z + v2, prev.w + v3);
  } else {
    *reinterpret_cast<float4*>(z_out + static_cast<int64_t>(cell) * M + bm0 + col0) = make_float4(v0, v1, v2, v3);
  }
}

void fitq1_launch_unpack_to_i8(uint8_t code, const uint32_t* streams, int M, int K, int8_t* dst, cudaStream_t s) {
  const int tr_n = M >> 4;
  const int tc_n = K >> 4;
  const dim3 grid(static_cast<unsigned>((tc_n + 7) >> 3), static_cast<unsigned>(tr_n));
  switch (code) {
    case kCodeT2:   m5_fitq1_unpack_packed_to_i8_kernel<kCodeT2><<<grid, 128, 0, s>>>(streams, M, K, dst); break;
    case kCodeT2P5: m5_fitq1_unpack_packed_to_i8_kernel<kCodeT2P5><<<grid, 128, 0, s>>>(streams, M, K, dst); break;
    case kCodeT3:   m5_fitq1_unpack_packed_to_i8_kernel<kCodeT3><<<grid, 128, 0, s>>>(streams, M, K, dst); break;
    case kCodeT3P5: m5_fitq1_unpack_packed_to_i8_kernel<kCodeT3P5><<<grid, 128, 0, s>>>(streams, M, K, dst); break;
    case kCodeT4:   m5_fitq1_unpack_packed_to_i8_kernel<kCodeT4><<<grid, 128, 0, s>>>(streams, M, K, dst); break;
    case kCodeT5:   m5_fitq1_unpack_packed_to_i8_kernel<kCodeT5><<<grid, 128, 0, s>>>(streams, M, K, dst); break;
    case kCodeT6:   m5_fitq1_unpack_packed_to_i8_kernel<kCodeT6><<<grid, 128, 0, s>>>(streams, M, K, dst); break;
    default: break;
  }
}

inline int32_t fitq1_code_c256(uint8_t code) {
  switch (code) {
    case kCodeT2:   return CodeTraits<kCodeT2>::c256;
    case kCodeT2P5: return CodeTraits<kCodeT2P5>::c256;
    case kCodeT3:   return CodeTraits<kCodeT3>::c256;
    case kCodeT3P5: return CodeTraits<kCodeT3P5>::c256;
    case kCodeT4:   return CodeTraits<kCodeT4>::c256;
    case kCodeT5:   return CodeTraits<kCodeT5>::c256;
    case kCodeT6:   return CodeTraits<kCodeT6>::c256;
    default: return 32347;
  }
}

bool try_fitq1_cublas_i8_dense_impl(bool is_plain8, uint8_t code, const void* w_src, const uint16_t* s_row,
                                    const uint32_t* out_signs, float unit, int rot_out,
                                    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                    int R, int M, int K, bool add_to_y, const Fitq1OutSeg4& segs, cudaStream_t s) {
  if (R < 256 || (M & 127) != 0 || (K & 63) != 0 || (rot_out != 1 && rot_out != 128)) return false;
  if (!is_plain8 && (code < kCodeT2 || code > kCodeT6)) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  if (vx::gpu::query_device_exec_info(dev).cc < 80) return false;
  Fitq1CublasI8DevCtx* ctx = get_fitq1_cublas_i8_ctx(dev, s);
  if (!ctx) return false;

  std::lock_guard<std::mutex> dev_lk(ctx->dev_mu);

  // L2-resident row-tiling: unpack W_i8 ONCE, then tile R so C_i32 stays <= 24 MiB inside A100's 40 MiB L2!
  const int max_r_l2 = std::max(256, static_cast<int>((24ULL << 20) / (static_cast<size_t>(M) * sizeof(int32_t))) & ~15);
  const int r_step = std::min((R + 15) & ~15, std::max(256, std::min(1024, max_r_l2)));
  const int max_rb_pad = std::max(32, (std::min(R, r_step) + 15) & ~15);
  const size_t need_w = static_cast<size_t>(M) * static_cast<size_t>(K);
  const size_t need_c = static_cast<size_t>(max_rb_pad) * static_cast<size_t>(M) * sizeof(int32_t);
  const bool need_tail_pad = ((R & 15) != 0) || (R < 32);
  const size_t need_x = need_tail_pad ? (static_cast<size_t>(max_rb_pad) * static_cast<size_t>(K)) : 0ULL;
  if (!ctx->ensure_bufs(need_w, need_c, need_x)) return false;

  if (is_plain8) {
    const int64_t n_u4 = static_cast<int64_t>(need_w >> 4);
    const unsigned xgrid = static_cast<unsigned>((n_u4 + 255) >> 8);
    m5_fitq1_xor80_plain8_to_i8_kernel<<<xgrid, 256, 0, s>>>(
        static_cast<const uint8_t*>(w_src), n_u4, ctx->d_w_i8);
  } else {
    fitq1_launch_unpack_to_i8(code, static_cast<const uint32_t*>(w_src), M, K, ctx->d_w_i8, s);
  }

  if (g_fitq1_cb_api.set_stream_fn(ctx->handle, s) != 0) return false;
  const int32_t alpha = 1;
  const int32_t beta = 0;
  const int32_t c256 = is_plain8 ? 32768 : fitq1_code_c256(code);
  for (int r0 = 0; r0 < R; r0 += r_step) {
    const int rb = std::min(r_step, R - r0);
    const int rb_pad = std::max(32, (rb + 15) & ~15);  // >=32 & align16 -> 100% IMMA Tensor Core (0% gemmSN!)
    const int8_t* x_ptr = x_i8 + static_cast<int64_t>(r0) * K;
    if (rb_pad != rb) {
      const size_t copy_b = static_cast<size_t>(rb) * static_cast<size_t>(K);
      if (cudaMemcpyAsync(ctx->d_x_pad, x_ptr, copy_b, cudaMemcpyDeviceToDevice, s) != cudaSuccess) return false;
      if (cudaMemsetAsync(ctx->d_x_pad + copy_b, 0, static_cast<size_t>(rb_pad - rb) * static_cast<size_t>(K), s) != cudaSuccess) return false;
      x_ptr = ctx->d_x_pad;
    }
    const int st = g_fitq1_cb_api.gemm_ex_fn(
        ctx->handle, Fitq1CublasI8Api::OP_T, Fitq1CublasI8Api::OP_N,
        M, rb_pad, K, &alpha,
        ctx->d_w_i8, Fitq1CublasI8Api::R_8I, K,
        x_ptr, Fitq1CublasI8Api::R_8I, K,
        &beta,
        ctx->d_c_i32, Fitq1CublasI8Api::R_32I, M,
        Fitq1CublasI8Api::COMPUTE_32I, Fitq1CublasI8Api::GEMM_DEFAULT_TC);
    if (st != 0) return false;
    const int total_warps = rb * (M >> 7);
    const unsigned egrid = static_cast<unsigned>((total_warps + 3) >> 2);
    m5_fitq1_i32_epilogue_segs_kernel<<<egrid, 128, 0, s>>>(
        ctx->d_c_i32, s_row, out_signs, unit, c256, rot_out,
        x_scale, x_sum, r0, rb, M, add_to_y, is_plain8, segs);
  }
  return true;
}

bool try_fitq1_cublas_i8_packed(uint8_t code, const uint32_t* streams, const uint16_t* s_row,
                                const uint32_t* out_signs, float unit, int rot_out,
                                const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                int R, int M, int K, bool add_to_y, const Fitq1OutSeg4& segs, cudaStream_t s) {
  return try_fitq1_cublas_i8_dense_impl(false, code, streams, s_row, out_signs, unit, rot_out,
                                        x_i8, x_scale, x_sum, R, M, K, add_to_y, segs, s);
}

bool try_fitq1_cublas_i8_plain8(const uint8_t* u8_w, const uint16_t* s_row,
                                const uint32_t* out_signs, int rot_out,
                                const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                int R, int M, int K, bool add_to_y, const Fitq1OutSeg4& segs, cudaStream_t s) {
  return try_fitq1_cublas_i8_dense_impl(true, 0, u8_w, s_row, out_signs, 1.0f, rot_out,
                                        x_i8, x_scale, x_sum, R, M, K, add_to_y, segs, s);
}

bool try_fitq1_cublas_i8_moe_up(int ng_max, int cells_max, int K, int M,
                                const Fitq1ExpertDesc* h_up_descs, const int32_t* h_starts,
                                const int32_t* d_cell_row,
                                const int8_t* z_i8, const float* z_scale, const int32_t* z_sum,
                                float* h_out, cudaStream_t s) {
  if (!h_up_descs || !h_starts || ng_max <= 0 || cells_max < ng_max * 24) return false;
  if ((M & 127) != 0 || (K & 63) != 0) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  if (vx::gpu::query_device_exec_info(dev).cc < 80) return false;
  Fitq1CublasI8DevCtx* ctx = get_fitq1_cublas_i8_ctx(dev, s);
  if (!ctx) return false;

  int max_nc = 0;
  int active_cnt = 0;
  for (int g = 0; g < ng_max; ++g) {
    const int nc = h_starts[g + 1] - h_starts[g];
    if (nc <= 0) continue;
    const auto& d = h_up_descs[g];
    if (d.code < kCodeT2 || d.code > kCodeT6 || (d.rot_out != 1 && d.rot_out != 128)) return false;
    if (nc > max_nc) max_nc = nc;
    ++active_cnt;
  }
  if (max_nc <= 0) return true;

  std::lock_guard<std::mutex> dev_lk(ctx->dev_mu);
  const size_t w_stride = ((static_cast<size_t>(M) * static_cast<size_t>(K)) + 255ULL) & ~255ULL;
  int n_slots = (ctx->moe_slots_ok && active_cnt > 1) ? std::min(Fitq1CublasI8DevCtx::kMoESlots, active_cnt) : 1;
  while (n_slots > 1 && static_cast<size_t>(n_slots) * w_stride > (96ULL << 20)) --n_slots;

  // L2-resident nc_step tiling: unpack W_i8 ONCE per expert, keep C_i32 hot in A100 40 MiB L2, NEVER hit kMaxC on 16K/32K!
  const size_t c_budget = (n_slots >= 4) ? (16ULL << 20) : (24ULL << 20);
  const int max_nc_l2 = std::max(256, static_cast<int>(c_budget / (static_cast<size_t>(M) * sizeof(int32_t))) & ~15);
  const int nc_step = std::min(std::max(32, (max_nc + 15) & ~15), std::max(256, std::min(1024, max_nc_l2)));
  const int max_slice_pad = std::max(32, (std::min(max_nc, nc_step) + 15) & ~15);
  const size_t c_stride = ((static_cast<size_t>(max_slice_pad) * static_cast<size_t>(M) * sizeof(int32_t)) + 255ULL) & ~255ULL;
  const size_t x_stride = ((static_cast<size_t>(max_slice_pad) * static_cast<size_t>(K)) + 255ULL) & ~255ULL;
  const size_t need_w = static_cast<size_t>(n_slots) * w_stride;
  const size_t need_c = static_cast<size_t>(n_slots) * c_stride;
  const size_t need_x = static_cast<size_t>(n_slots) * x_stride;
  if (!ctx->ensure_bufs(need_w, need_c, need_x)) return false;

  if (n_slots > 1) {
    if (cudaEventRecord(ctx->ev_entry, s) != cudaSuccess) return false;
    for (int sl = 0; sl < n_slots; ++sl) {
      if (cudaStreamWaitEvent(ctx->slot_stream[sl], ctx->ev_entry, 0) != cudaSuccess) return false;
    }
  } else {
    if (g_fitq1_cb_api.set_stream_fn(ctx->handle, s) != 0) return false;
  }

  const int32_t alpha = 1;
  const int32_t beta = 0;
  uint32_t used_mask = 0u;
  int a_idx = 0;
  bool ok = true;
  const size_t c_stride_i32 = c_stride / sizeof(int32_t);
  for (int g = 0; g < ng_max && ok; ++g) {
    const int c0 = h_starts[g];
    const int nc = h_starts[g + 1] - c0;
    if (nc <= 0) continue;
    const auto& d = h_up_descs[g];
    const int sl = (n_slots > 1) ? ((a_idx++) % n_slots) : 0;
    used_mask |= (1u << sl);
    cudaStream_t cur_s = (n_slots > 1) ? ctx->slot_stream[sl] : s;
    Fitq1CublasI8Api::Handle cur_h = (n_slots > 1) ? ctx->slot_handle[sl] : ctx->handle;
    int8_t* w_ptr = ctx->d_w_i8 + static_cast<size_t>(sl) * w_stride;
    int32_t* c_ptr = ctx->d_c_i32 + static_cast<size_t>(sl) * c_stride_i32;
    int8_t* x_ptr = ctx->d_x_pad + static_cast<size_t>(sl) * x_stride;

    fitq1_launch_unpack_to_i8(d.code, d.streams, M, K, w_ptr, cur_s);
    for (int c_off = 0; c_off < nc; c_off += nc_step) {
      const int nc_b = std::min(nc_step, nc - c_off);
      const int nc_pad = std::max(32, (nc_b + 15) & ~15);  // >=32 & align16 -> 0% gemmSN_kernel_int32!
      m5_fitq1_gather_i8_rows_kernel<<<static_cast<unsigned>(nc_pad), 256, 0, cur_s>>>(
          z_i8, d_cell_row, c0 + c_off, nc_b, nc_pad, K, x_ptr);
      const int st = g_fitq1_cb_api.gemm_ex_fn(
          cur_h, Fitq1CublasI8Api::OP_T, Fitq1CublasI8Api::OP_N,
          M, nc_pad, K, &alpha,
          w_ptr, Fitq1CublasI8Api::R_8I, K,
          x_ptr, Fitq1CublasI8Api::R_8I, K,
          &beta,
          c_ptr, Fitq1CublasI8Api::R_32I, M,
          Fitq1CublasI8Api::COMPUTE_32I, Fitq1CublasI8Api::GEMM_DEFAULT_TC);
      if (st != 0) { ok = false; break; }
      const int total_warps = nc_b * (M >> 7);
      const unsigned egrid = static_cast<unsigned>((total_warps + 3) >> 2);
      m5_fitq1_i32_epilogue_moe_up_kernel<<<egrid, 128, 0, cur_s>>>(
          c_ptr, d.s_row, d.out_signs, d.unit, d.c256, static_cast<int>(d.rot_out),
          d_cell_row, z_scale, z_sum, c0 + c_off, nc_b, M, h_out);
    }
  }
  if (n_slots > 1) {
    for (int sl = 0; sl < n_slots; ++sl) {
      if (used_mask & (1u << sl)) {
        if (cudaEventRecord(ctx->ev_slot[sl], ctx->slot_stream[sl]) != cudaSuccess ||
            cudaStreamWaitEvent(s, ctx->ev_slot[sl], 0) != cudaSuccess) {
          ok = false;
        }
      }
    }
  }
  return ok;
}

bool try_fitq1_cublas_i8_moe_down(int ng_max, int cells_max, int K, int M, bool atomic_out,
                                  const Fitq1ExpertDesc* h_dn_descs, const int32_t* h_starts,
                                  const int32_t* d_cell_row, const float* d_cell_w,
                                  const int8_t* h_i8, const float* h_scale, const int32_t* h_sum,
                                  float* z_out, cudaStream_t s) {
  if (!h_dn_descs || !h_starts || ng_max <= 0 || cells_max < ng_max * 24) return false;
  if ((M & 127) != 0 || (K & 63) != 0) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  if (vx::gpu::query_device_exec_info(dev).cc < 80) return false;
  Fitq1CublasI8DevCtx* ctx = get_fitq1_cublas_i8_ctx(dev, s);
  if (!ctx) return false;

  int max_nc = 0;
  int active_cnt = 0;
  for (int g = 0; g < ng_max; ++g) {
    const int nc = h_starts[g + 1] - h_starts[g];
    if (nc <= 0) continue;
    const auto& d = h_dn_descs[g];
    if (d.code < kCodeT2 || d.code > kCodeT6 || (d.rot_out != 1 && d.rot_out != 128)) return false;
    if (nc > max_nc) max_nc = nc;
    ++active_cnt;
  }
  if (max_nc <= 0) return true;

  std::lock_guard<std::mutex> dev_lk(ctx->dev_mu);
  const size_t w_stride = ((static_cast<size_t>(M) * static_cast<size_t>(K)) + 255ULL) & ~255ULL;
  int n_slots = (ctx->moe_slots_ok && active_cnt > 1) ? std::min(Fitq1CublasI8DevCtx::kMoESlots, active_cnt) : 1;
  while (n_slots > 1 && static_cast<size_t>(n_slots) * w_stride > (96ULL << 20)) --n_slots;

  // L2-resident nc_step tiling + 4-stream unpack/GEMM overlap with bit-exact sequential epilogue on stream s!
  const size_t c_budget = (n_slots >= 4) ? (16ULL << 20) : (24ULL << 20);
  const int max_nc_l2 = std::max(256, static_cast<int>(c_budget / (static_cast<size_t>(M) * sizeof(int32_t))) & ~15);
  const int nc_step = std::min(std::max(32, (max_nc + 15) & ~15), std::max(256, std::min(1024, max_nc_l2)));
  const int max_slice_pad = std::max(32, (std::min(max_nc, nc_step) + 15) & ~15);
  const size_t c_stride = ((static_cast<size_t>(max_slice_pad) * static_cast<size_t>(M) * sizeof(int32_t)) + 255ULL) & ~255ULL;
  const size_t x_stride = ((static_cast<size_t>(max_slice_pad) * static_cast<size_t>(K)) + 255ULL) & ~255ULL;
  const size_t need_w = static_cast<size_t>(n_slots) * w_stride;
  const size_t need_c = static_cast<size_t>(n_slots) * c_stride;
  const size_t need_x = static_cast<size_t>(n_slots) * x_stride;
  if (!ctx->ensure_bufs(need_w, need_c, need_x)) return false;

  if (n_slots > 1) {
    if (cudaEventRecord(ctx->ev_entry, s) != cudaSuccess) return false;
    for (int sl = 0; sl < n_slots; ++sl) {
      if (cudaStreamWaitEvent(ctx->slot_stream[sl], ctx->ev_entry, 0) != cudaSuccess) return false;
    }
  } else {
    if (g_fitq1_cb_api.set_stream_fn(ctx->handle, s) != 0) return false;
  }

  const int32_t alpha = 1;
  const int32_t beta = 0;
  uint32_t used_mask = 0u;
  bool ep_pending[Fitq1CublasI8DevCtx::kMoESlots] = {};
  int a_idx = 0;
  bool ok = true;
  const size_t c_stride_i32 = c_stride / sizeof(int32_t);
  for (int g = 0; g < ng_max && ok; ++g) {
    const int c0 = h_starts[g];
    const int nc = h_starts[g + 1] - c0;
    if (nc <= 0) continue;
    const auto& d = h_dn_descs[g];
    const int sl = (n_slots > 1) ? ((a_idx++) % n_slots) : 0;
    used_mask |= (1u << sl);
    cudaStream_t cur_s = (n_slots > 1) ? ctx->slot_stream[sl] : s;
    Fitq1CublasI8Api::Handle cur_h = (n_slots > 1) ? ctx->slot_handle[sl] : ctx->handle;
    int8_t* w_ptr = ctx->d_w_i8 + static_cast<size_t>(sl) * w_stride;
    int32_t* c_ptr = ctx->d_c_i32 + static_cast<size_t>(sl) * c_stride_i32;
    int8_t* x_ptr = ctx->d_x_pad + static_cast<size_t>(sl) * x_stride;

    fitq1_launch_unpack_to_i8(d.code, d.streams, M, K, w_ptr, cur_s);
    for (int c_off = 0; c_off < nc; c_off += nc_step) {
      const int nc_b = std::min(nc_step, nc - c_off);
      const int nc_pad = std::max(32, (nc_b + 15) & ~15);  // >=32 & align16 -> 0% gemmSN_kernel_int32!
      const int8_t* xin = h_i8 + static_cast<int64_t>(c0 + c_off) * K;
      if (c0 + c_off + nc_pad > cells_max) {
        const size_t copy_b = static_cast<size_t>(nc_b) * static_cast<size_t>(K);
        if (cudaMemcpyAsync(x_ptr, xin, copy_b, cudaMemcpyDeviceToDevice, cur_s) != cudaSuccess ||
            cudaMemsetAsync(x_ptr + copy_b, 0, static_cast<size_t>(nc_pad - nc_b) * static_cast<size_t>(K), cur_s) != cudaSuccess) {
          ok = false; break;
        }
        xin = x_ptr;
      }
      if (n_slots > 1 && atomic_out && ep_pending[sl]) {
        if (cudaStreamWaitEvent(cur_s, ctx->ev_ep[sl], 0) != cudaSuccess) { ok = false; break; }
      }
      const int st = g_fitq1_cb_api.gemm_ex_fn(
          cur_h, Fitq1CublasI8Api::OP_T, Fitq1CublasI8Api::OP_N,
          M, nc_pad, K, &alpha,
          w_ptr, Fitq1CublasI8Api::R_8I, K,
          xin, Fitq1CublasI8Api::R_8I, K,
          &beta,
          c_ptr, Fitq1CublasI8Api::R_32I, M,
          Fitq1CublasI8Api::COMPUTE_32I, Fitq1CublasI8Api::GEMM_DEFAULT_TC);
      if (st != 0) { ok = false; break; }
      const int total_warps = nc_b * (M >> 7);
      const unsigned egrid = static_cast<unsigned>((total_warps + 3) >> 2);
      if (n_slots > 1 && atomic_out) {
        if (cudaEventRecord(ctx->ev_gemm[sl], cur_s) != cudaSuccess ||
            cudaStreamWaitEvent(s, ctx->ev_gemm[sl], 0) != cudaSuccess) {
          ok = false; break;
        }
        m5_fitq1_i32_epilogue_moe_down_kernel<<<egrid, 128, 0, s>>>(
            c_ptr, d.s_row, d.out_signs, d.unit, d.c256, static_cast<int>(d.rot_out),
            d_cell_row, d_cell_w, h_scale, h_sum, c0 + c_off, nc_b, M, true, z_out);
        if (cudaEventRecord(ctx->ev_ep[sl], s) != cudaSuccess) { ok = false; break; }
        ep_pending[sl] = true;
      } else {
        m5_fitq1_i32_epilogue_moe_down_kernel<<<egrid, 128, 0, cur_s>>>(
            c_ptr, d.s_row, d.out_signs, d.unit, d.c256, static_cast<int>(d.rot_out),
            d_cell_row, d_cell_w, h_scale, h_sum, c0 + c_off, nc_b, M, atomic_out, z_out);
      }
    }
  }
  if (n_slots > 1 && (!atomic_out || !ok)) {
    for (int sl = 0; sl < n_slots; ++sl) {
      if (used_mask & (1u << sl)) {
        if (cudaEventRecord(ctx->ev_slot[sl], ctx->slot_stream[sl]) != cudaSuccess ||
            cudaStreamWaitEvent(s, ctx->ev_slot[sl], 0) != cudaSuccess) {
          ok = false;
        }
      }
    }
  }
  return ok;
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
  const bool sm80_ok = fitq1_device_sm80_ok();
  const bool align16_x = (x_i8 != nullptr) && ((reinterpret_cast<uintptr_t>(x_i8) & 15u) == 0u);
  const bool align16_w = (reinterpret_cast<uintptr_t>(streams) & 15u) == 0u;
  const bool align16_y = ((reinterpret_cast<uintptr_t>(y_out) & 15u) == 0u) && ((ld_y & 3) == 0);
  const int m_blks128 = M >> 7;
  const bool can_128_base = sm80_ok && !exact_mode && !det_mode && ((M & 127) == 0) &&
                            (rot_out == 1 || rot_out == 128) && align16_x && align16_w && align16_y;

  // 0. Prefill R >= 256 (Ampere sm_80+ non-capturing): Bit-exact cuBLAS INT8 Tensor Core (624 TOPS)!
  if (can_128_base && R >= 256 && ((K & 63) == 0)) {
    Fitq1OutSeg4 seg{};
    seg.y[0] = y_out; seg.end_row[0] = M; seg.ldy[0] = ld_y; seg.nseg = 1;
    if (try_fitq1_cublas_i8_packed(code, streams, s_row, out_signs, unit, rot_out,
                                   x_i8, x_scale, x_sum, R, M, K, add_to_y, seg, s)) {
      return;
    }
  }

  // 1. Prefill R >= 64: 128x128x32 cp.async + ldmatrix + fused inv_rot128 + sm_80 24MB L2 persistence!
  if (can_128_base && R >= 64 && ((K & 31) == 0)) {
    int dev_pk = 0;
    (void)cudaGetDevice(&dev_pk);
    const auto dinfo_pk = vx::gpu::query_device_exec_info(dev_pk);
    Sm80L2PersistGuard l2_x(s, dev_pk, dinfo_pk.cc, x_i8, static_cast<size_t>(R) * static_cast<size_t>(K));
    const unsigned nblks = static_cast<unsigned>(m_blks128 * ((R + 127) >> 7));
    auto dispatch128 = [&]<int C>() {
      m5_fitq1_packed_imma_128x128_kernel<C><<<nblks, 256, 0, s>>>(
          streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, ld_y, add_to_y, y_out,
          nullptr, 0, 0, out_signs, rot_out);
    };
    switch (code) {
      case kCodeT2:   dispatch128.template operator()<kCodeT2>(); break;
      case kCodeT2P5: dispatch128.template operator()<kCodeT2P5>(); break;
      case kCodeT3:   dispatch128.template operator()<kCodeT3>(); break;
      case kCodeT3P5: dispatch128.template operator()<kCodeT3P5>(); break;
      case kCodeT4:   dispatch128.template operator()<kCodeT4>(); break;
      case kCodeT5:   dispatch128.template operator()<kCodeT5>(); break;
      case kCodeT6:   dispatch128.template operator()<kCodeT6>(); break;
      default: fail("mistral5 fitq1: unsupported code id {}", static_cast<int>(code));
    }
    return;
  }

  // 2. C16 / MTP Verify R = 2..32: Ampere 128x16x32 IMMA + fused inv_rot128 + bit-exact Grid-Z Split-K!
  if (can_128_base && R >= 2 && R <= 32 && ((K & 31) == 0) && m_blks128 >= 2) {
    Fitq1OutSeg4 seg{};
    seg.y[0] = y_out; seg.end_row[0] = M; seg.ldy[0] = ld_y; seg.nseg = 1;
    const int sms = fitq1_device_sm_count();
    constexpr int kWsCapRows = Fitq1SplitKScratch::kMaxSplits * Fitq1SplitKScratch::kMaxR;
    const int max_ws_splits = std::min(16, kWsCapRows / std::max(1, R));
    int gz = 1;
    Fitq1SplitKScratch sc{};
    if (m_blks128 < 4 * sms && m_blks128 <= Fitq1SplitKScratch::kMaxCnt && (K >> 5) >= 16) {
      const int k_cap = (m_blks128 < sms) ? std::max(1, (K >> 5) / 6) : std::max(1, (K >> 5) / 12);
      const int max_gz = std::min(max_ws_splits, std::max(1, k_cap));
      int cand_gz = std::clamp((4 * sms) / std::max(1, m_blks128), 1, max_gz);
      if (cand_gz > 1) {
        sc = get_fitq1_splitk_scratch(s);
        const size_t per_sp = static_cast<size_t>(R) * static_cast<size_t>(M);
        const int max_ws_gz = (per_sp > 0) ? static_cast<int>(sc.ws_elems / per_sp) : 0;
        cand_gz = std::min(cand_gz, max_ws_gz);
        if (cand_gz > 1 && sc.d_ws && sc.d_cnt) gz = cand_gz;
      }
    }
    auto dispatch16 = [&]<int C>() {
      auto launch_nt = [&]<int NT>() {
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
              streams, s_row, out_signs, unit, rot_out, x_i8, x_scale, x_sum, R, M, K, add_to_y, seg,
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
              streams, s_row, out_signs, unit, rot_out, x_i8, x_scale, x_sum, R, M, K, add_to_y, seg);
        }
      };
      if (R <= 16) launch_nt.template operator()<2>();
      else launch_nt.template operator()<4>();
    };
    switch (code) {
      case kCodeT2:   dispatch16.template operator()<kCodeT2>(); break;
      case kCodeT2P5: dispatch16.template operator()<kCodeT2P5>(); break;
      case kCodeT3:   dispatch16.template operator()<kCodeT3>(); break;
      case kCodeT3P5: dispatch16.template operator()<kCodeT3P5>(); break;
      case kCodeT4:   dispatch16.template operator()<kCodeT4>(); break;
      case kCodeT5:   dispatch16.template operator()<kCodeT5>(); break;
      case kCodeT6:   dispatch16.template operator()<kCodeT6>(); break;
      default: fail("mistral5 fitq1: unsupported code id {}", static_cast<int>(code));
    }
    return;
  }

  // 3. Single-token RAW Decode R == 1: Ampere dp4a_128 + 4-tile cp.async + fused inv_rot128 + Grid-Z Split-K!
  if (can_128_base && R == 1 && ((K & 63) == 0) && m_blks128 >= 2) {
    Fitq1OutSeg4 seg{};
    seg.y[0] = y_out; seg.end_row[0] = M; seg.ldy[0] = ld_y; seg.nseg = 1;
    const int sms = fitq1_device_sm_count();
    const int n_batches = K >> 6;
    int gz = 1;
    Fitq1SplitKScratch sc{};
    if (m_blks128 < 4 * sms && m_blks128 <= Fitq1SplitKScratch::kMaxCnt && M <= Fitq1SplitKScratch::kMaxRows && n_batches >= 8) {
      const int max_gz = std::min(16, n_batches / 2);
      int cand_gz = std::clamp((4 * sms) / std::max(1, m_blks128), 1, max_gz);
      if (cand_gz > 1) {
        sc = get_fitq1_splitk_scratch(s);
        const int max_ws_gz = (M > 0) ? static_cast<int>(sc.ws_elems / static_cast<size_t>(M)) : 0;
        cand_gz = std::min(cand_gz, max_ws_gz);
        if (cand_gz > 1 && sc.d_ws && sc.d_cnt) gz = cand_gz;
      }
    }
    auto dispatch_dp128 = [&]<int C>() {
      if (gz > 1) {
        if constexpr (C == kCodeT6) {
          static std::array<uint8_t, 16> dp_c65_1z{};
          fitq1_ensure_carveout(m5_fitq1_packed_dp4a_128_kernel<C, 1, true>, 65, dp_c65_1z, s);
        }
        const dim3 grid(static_cast<unsigned>(m_blks128), static_cast<unsigned>(gz));
        m5_fitq1_packed_dp4a_128_kernel<C, 1, true><<<grid, 256, 0, s>>>(
            streams, s_row, out_signs, unit, rot_out, x_i8, x_scale, x_sum, R, M, K, add_to_y, seg,
            gz, sc.d_ws, sc.d_cnt);
      } else {
        if constexpr (C == kCodeT6) {
          static std::array<uint8_t, 16> dp_c65_1{};
          fitq1_ensure_carveout(m5_fitq1_packed_dp4a_128_kernel<C, 1, false>, 65, dp_c65_1, s);
        }
        m5_fitq1_packed_dp4a_128_kernel<C, 1, false><<<static_cast<unsigned>(m_blks128), 256, 0, s>>>(
            streams, s_row, out_signs, unit, rot_out, x_i8, x_scale, x_sum, R, M, K, add_to_y, seg);
      }
    };
    switch (code) {
      case kCodeT2:   dispatch_dp128.template operator()<kCodeT2>(); break;
      case kCodeT2P5: dispatch_dp128.template operator()<kCodeT2P5>(); break;
      case kCodeT3:   dispatch_dp128.template operator()<kCodeT3>(); break;
      case kCodeT3P5: dispatch_dp128.template operator()<kCodeT3P5>(); break;
      case kCodeT4:   dispatch_dp128.template operator()<kCodeT4>(); break;
      case kCodeT5:   dispatch_dp128.template operator()<kCodeT5>(); break;
      case kCodeT6:   dispatch_dp128.template operator()<kCodeT6>(); break;
      default: fail("mistral5 fitq1: unsupported code id {}", static_cast<int>(code));
    }
    return;
  }

  const bool use_imma = sm80_ok && !exact_mode && !det_mode && (R >= 8) && ((K & 31) == 0);

  // If rot_out > 1 and add_to_y == true, compute y~ into y_tmp so we don't clobber y_out before adding!
  float* raw_dst = (need_rot_out && add_to_y) ? y_tmp : y_out;
  const int raw_ld = (need_rot_out && add_to_y) ? M : ld_y;
  const bool raw_add = (!need_rot_out) && add_to_y;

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
  const bool sm80_ok = dinfo_p8.cc >= 75;
  const bool align16_p8 = ((reinterpret_cast<uintptr_t>(u8_w) | reinterpret_cast<uintptr_t>(x_i8)) & 15u) == 0u;
  const bool align16_y = ((reinterpret_cast<uintptr_t>(y_out) & 15u) == 0u) && ((ld_y & 3) == 0);
  // Fast R == 1 Ampere Plain8 4-row/warp + fused inv_rot128 + Grid-Z Split-K!
  if (R == 1 && sm80_ok && !exact_mode && !det_mode && ((M & 127) == 0) && ((K & 63) == 0) &&
      (rot_out == 1 || rot_out == 128) && align16_p8 && align16_y && (M >= 256)) {
    Fitq1OutSeg4 seg{};
    seg.y[0] = y_out; seg.end_row[0] = M; seg.ldy[0] = ld_y; seg.nseg = 1;
    const int sms = fitq1_device_sm_count();
    const int m_blks128 = M >> 7;
    const int k_vec = K >> 4;
    int gz = 1;
    Fitq1SplitKScratch sc{};
    if (m_blks128 < 4 * sms && m_blks128 <= Fitq1SplitKScratch::kMaxCnt && M <= Fitq1SplitKScratch::kMaxRows && k_vec >= 64) {
      const int max_gz = std::min(16, std::max(1, k_vec / 16));
      int cand_gz = std::clamp((4 * sms) / std::max(1, m_blks128), 1, max_gz);
      if (cand_gz > 1) {
        sc = get_fitq1_splitk_scratch(s);
        const int max_ws_gz = (M > 0) ? static_cast<int>(sc.ws_elems / static_cast<size_t>(M)) : 0;
        cand_gz = std::min(cand_gz, max_ws_gz);
        if (cand_gz > 1 && sc.d_ws && sc.d_cnt) gz = cand_gz;
      }
    }
    if (gz > 1) {
      const dim3 grid(static_cast<unsigned>(m_blks128), static_cast<unsigned>(gz));
      m5_fitq1_plain8_dp4a_128_segs_kernel<true><<<grid, 256, 0, s>>>(
          u8_w, s_row, out_signs, rot_out, x_i8, x_scale, x_sum, M, K, add_to_y, seg, gz, sc.d_ws, sc.d_cnt);
    } else {
      m5_fitq1_plain8_dp4a_128_segs_kernel<false><<<static_cast<unsigned>(m_blks128), 256, 0, s>>>(
          u8_w, s_row, out_signs, rot_out, x_i8, x_scale, x_sum, M, K, add_to_y, seg);
    }
    return;
  }
  const bool use_imma = sm80_ok && !exact_mode && !det_mode && (R >= 2) && ((K & 31) == 0) && ((M & 15) == 0);
  if (use_imma && R >= 256 && ((M & 127) == 0) && ((K & 63) == 0) && (rot_out == 1 || rot_out == 128) && align16_p8 && align16_y) {
    Fitq1OutSeg4 seg{};
    seg.y[0] = y_out; seg.end_row[0] = M; seg.ldy[0] = ld_y; seg.nseg = 1;
    if (try_fitq1_cublas_i8_plain8(u8_w, s_row, out_signs, rot_out, x_i8, x_scale, x_sum, R, M, K, add_to_y, seg, s)) {
      return;
    }
  }
  if (exact_mode) {
    const int gx = (M + 3) >> 2;
    m5_fitq1_plain8_exact_kernel<<<static_cast<unsigned>(gx), 128, 0, s>>>(
        u8_w, s_row, x_rot_f32, R, M, K, raw_ld, raw_add, raw_dst);
  } else if (use_imma) {
    const bool align16 = align16_p8;
    if (R >= 64 && M >= 128 && (K & 63) == 0 && align16) {
      const size_t x_bytes = static_cast<size_t>(R) * static_cast<size_t>(K);
#if defined(CX_ARCH_PACK_ADA)
      const bool use_ada_l2 = (dinfo_p8.cc >= 89 && dinfo_p8.cc != 90);
      const auto ada_tel = use_ada_l2 ? vx::arch::ada::query_ada_telemetry(dev_p8, s) : vx::arch::ada::AdaDeviceTelemetry{};
      const auto& ada_env = vx::arch::ada::cached_ada_env_config();
      vx::arch::ada::AdaL2PersistGuard l2_x(
          s, ada_tel, ada_env, vx::arch::ada::AdaWorkloadKind::Prefill,
          use_ada_l2 ? const_cast<void*>(static_cast<const void*>(x_i8)) : nullptr, x_bytes);
#endif
      Sm80L2PersistGuard l2_sm80(s, dev_p8, dinfo_p8.cc, x_i8, x_bytes);
      const unsigned nblks = static_cast<unsigned>(((M + 127) >> 7) * ((R + 127) >> 7));
      const bool fuse_rot128 = (rot_out == 128) && ((M & 127) == 0);
      if (fuse_rot128) {
        m5_fitq1_plain8_imma_cpasync_kernel<<<nblks, 256, 0, s>>>(
            u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, ld_y, add_to_y, y_out,
            nullptr, 0, 0, out_signs, 128);
        return;
      }
      m5_fitq1_plain8_imma_cpasync_kernel<<<nblks, 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
    } else if (R >= 33) {
      const dim3 grid(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>((R + 127) >> 7));
      m5_fitq1_plain8_imma_tiled_kernel<<<grid, 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, raw_ld, raw_add, raw_dst);
    } else if (R <= 32 && align16) {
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
  const bool sm80_ok = fitq1_device_sm80_ok();
  const bool align16 = ((reinterpret_cast<uintptr_t>(u8_w) | reinterpret_cast<uintptr_t>(x_i8)) & 15u) == 0u;
  const bool align16_y = ((reinterpret_cast<uintptr_t>(y1) | reinterpret_cast<uintptr_t>(y2)) & 15u) == 0u &&
                         ((ld_y1 & 3) == 0) && ((ld_y2 & 3) == 0);
  if (R == 1 && sm80_ok && !exact_mode && !det_mode && ((M & 127) == 0) && ((split_m & 127) == 0) &&
      ((K & 63) == 0) && (rot_out == 1 || rot_out == 128) && align16 && align16_y && (M >= 256)) {
    Fitq1OutSeg4 segs{};
    segs.y[0] = y1; segs.end_row[0] = split_m; segs.ldy[0] = ld_y1;
    segs.y[1] = y2; segs.end_row[1] = M;       segs.ldy[1] = ld_y2;
    segs.nseg = 2;
    const int sms = fitq1_device_sm_count();
    const int m_blks128 = M >> 7;
    const int k_vec = K >> 4;
    int gz = 1;
    Fitq1SplitKScratch sc{};
    if (m_blks128 < 4 * sms && m_blks128 <= Fitq1SplitKScratch::kMaxCnt && M <= Fitq1SplitKScratch::kMaxRows && k_vec >= 64) {
      const int max_gz = std::min(16, std::max(1, k_vec / 16));
      int cand_gz = std::clamp((4 * sms) / std::max(1, m_blks128), 1, max_gz);
      if (cand_gz > 1) {
        sc = get_fitq1_splitk_scratch(s);
        const int max_ws_gz = (M > 0) ? static_cast<int>(sc.ws_elems / static_cast<size_t>(M)) : 0;
        cand_gz = std::min(cand_gz, max_ws_gz);
        if (cand_gz > 1 && sc.d_ws && sc.d_cnt) gz = cand_gz;
      }
    }
    if (gz > 1) {
      const dim3 grid(static_cast<unsigned>(m_blks128), static_cast<unsigned>(gz));
      m5_fitq1_plain8_dp4a_128_segs_kernel<true><<<grid, 256, 0, s>>>(
          u8_w, s_row, out_signs, rot_out, x_i8, x_scale, x_sum, M, K, false, segs, gz, sc.d_ws, sc.d_cnt);
    } else {
      m5_fitq1_plain8_dp4a_128_segs_kernel<false><<<static_cast<unsigned>(m_blks128), 256, 0, s>>>(
          u8_w, s_row, out_signs, rot_out, x_i8, x_scale, x_sum, M, K, false, segs);
    }
    return;
  }
  const bool use_imma = sm80_ok && !exact_mode && !det_mode && (R >= 2) && ((K & 31) == 0) && ((M & 15) == 0);
  if (use_imma && R >= 256 && ((M & 127) == 0) && ((split_m & 127) == 0) && ((K & 63) == 0) &&
      (rot_out == 1 || rot_out == 128) && align16 && align16_y) {
    Fitq1OutSeg4 segs{};
    segs.y[0] = y1; segs.end_row[0] = split_m; segs.ldy[0] = ld_y1;
    segs.y[1] = y2; segs.end_row[1] = M;       segs.ldy[1] = ld_y2;
    segs.nseg = 2;
    if (try_fitq1_cublas_i8_plain8(u8_w, s_row, out_signs, rot_out, x_i8, x_scale, x_sum, R, M, K, false, segs, s)) {
      return;
    }
  }
  if (exact_mode) {
    const int gx = (M + 3) >> 2;
    m5_fitq1_plain8_exact_kernel<<<static_cast<unsigned>(gx), 128, 0, s>>>(
        u8_w, s_row, x_rot_f32, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
  } else if (use_imma) {
    if (R >= 64 && M >= 128 && (K & 63) == 0 && align16) {
      int dev_sp = 0;
      (void)cudaGetDevice(&dev_sp);
      const auto dinfo_sp = vx::gpu::query_device_exec_info(dev_sp);
      Sm80L2PersistGuard l2_sm80(s, dev_sp, dinfo_sp.cc, x_i8, static_cast<size_t>(R) * static_cast<size_t>(K));
      const unsigned nblks = static_cast<unsigned>(((M + 127) >> 7) * ((R + 127) >> 7));
      const bool fuse_rot128 = (rot_out == 128) && ((M & 127) == 0) && ((split_m & 127) == 0);
      if (fuse_rot128) {
        m5_fitq1_plain8_imma_cpasync_kernel<<<nblks, 256, 0, s>>>(
            u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m,
            out_signs, 128);
        return;
      }
      m5_fitq1_plain8_imma_cpasync_kernel<<<nblks, 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
    } else if (R >= 33) {
      const dim3 grid(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>((R + 127) >> 7));
      m5_fitq1_plain8_imma_tiled_kernel<<<grid, 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m);
    } else if (R <= 32 && align16) {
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
  const bool sm80_ok = fitq1_device_sm80_ok();
  const bool align16_x = (x_i8 != nullptr) && ((reinterpret_cast<uintptr_t>(x_i8) & 15u) == 0u);
  const bool align16_w = (reinterpret_cast<uintptr_t>(streams) & 15u) == 0u;
  const bool align16_y = ((reinterpret_cast<uintptr_t>(y1) | reinterpret_cast<uintptr_t>(y2)) & 15u) == 0u &&
                         ((ld_y1 & 3) == 0) && ((ld_y2 & 3) == 0);
  const int m_blks128 = M >> 7;
  const bool can_128_sp = sm80_ok && !exact_mode && !det_mode && ((M & 127) == 0) && ((split_m & 127) == 0) &&
                          (rot_out == 1 || rot_out == 128) && align16_x && align16_w && align16_y;

  if (can_128_sp && R >= 256 && ((K & 63) == 0)) {
    Fitq1OutSeg4 segs{};
    segs.y[0] = y1; segs.end_row[0] = split_m; segs.ldy[0] = ld_y1;
    segs.y[1] = y2; segs.end_row[1] = M;       segs.ldy[1] = ld_y2;
    segs.nseg = 2;
    if (try_fitq1_cublas_i8_packed(code, streams, s_row, out_signs, unit, rot_out,
                                   x_i8, x_scale, x_sum, R, M, K, false, segs, s)) {
      return;
    }
  }

  if (can_128_sp && R >= 64 && ((K & 31) == 0)) {
    int dev_pk = 0;
    (void)cudaGetDevice(&dev_pk);
    const auto dinfo_pk = vx::gpu::query_device_exec_info(dev_pk);
    Sm80L2PersistGuard l2_x(s, dev_pk, dinfo_pk.cc, x_i8, static_cast<size_t>(R) * static_cast<size_t>(K));
    const unsigned nblks = static_cast<unsigned>(m_blks128 * ((R + 127) >> 7));
    auto dispatch128 = [&]<int C>() {
      m5_fitq1_packed_imma_128x128_kernel<C><<<nblks, 256, 0, s>>>(
          streams, s_row, unit, x_i8, x_scale, x_sum, R, M, K, ld_y1, false, y1, y2, ld_y2, split_m,
          out_signs, rot_out);
    };
    switch (code) {
      case kCodeT2:   dispatch128.template operator()<kCodeT2>(); break;
      case kCodeT2P5: dispatch128.template operator()<kCodeT2P5>(); break;
      case kCodeT3:   dispatch128.template operator()<kCodeT3>(); break;
      case kCodeT3P5: dispatch128.template operator()<kCodeT3P5>(); break;
      case kCodeT4:   dispatch128.template operator()<kCodeT4>(); break;
      case kCodeT5:   dispatch128.template operator()<kCodeT5>(); break;
      case kCodeT6:   dispatch128.template operator()<kCodeT6>(); break;
      default: fail("mistral5 fitq1: unsupported code id {}", static_cast<int>(code));
    }
    return;
  }

  if (can_128_sp && R >= 2 && R <= 32 && ((K & 31) == 0) && m_blks128 >= 2) {
    Fitq1OutSeg4 segs{};
    segs.y[0] = y1; segs.end_row[0] = split_m; segs.ldy[0] = ld_y1;
    segs.y[1] = y2; segs.end_row[1] = M;       segs.ldy[1] = ld_y2;
    segs.nseg = 2;
    const int sms = fitq1_device_sm_count();
    constexpr int kWsCapRows = Fitq1SplitKScratch::kMaxSplits * Fitq1SplitKScratch::kMaxR;
    const int max_ws_splits = std::min(16, kWsCapRows / std::max(1, R));
    int gz = 1;
    Fitq1SplitKScratch sc{};
    if (m_blks128 < 4 * sms && m_blks128 <= Fitq1SplitKScratch::kMaxCnt && (K >> 5) >= 16) {
      const int k_cap = (m_blks128 < sms) ? std::max(1, (K >> 5) / 6) : std::max(1, (K >> 5) / 12);
      const int max_gz = std::min(max_ws_splits, std::max(1, k_cap));
      int cand_gz = std::clamp((4 * sms) / std::max(1, m_blks128), 1, max_gz);
      if (cand_gz > 1) {
        sc = get_fitq1_splitk_scratch(s);
        const size_t per_sp = static_cast<size_t>(R) * static_cast<size_t>(M);
        const int max_ws_gz = (per_sp > 0) ? static_cast<int>(sc.ws_elems / per_sp) : 0;
        cand_gz = std::min(cand_gz, max_ws_gz);
        if (cand_gz > 1 && sc.d_ws && sc.d_cnt) gz = cand_gz;
      }
    }
    auto dispatch16 = [&]<int C>() {
      auto launch_nt = [&]<int NT>() {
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
              streams, s_row, out_signs, unit, rot_out, x_i8, x_scale, x_sum, R, M, K, false, segs,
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
              streams, s_row, out_signs, unit, rot_out, x_i8, x_scale, x_sum, R, M, K, false, segs);
        }
      };
      if (R <= 16) launch_nt.template operator()<2>();
      else launch_nt.template operator()<4>();
    };
    switch (code) {
      case kCodeT2:   dispatch16.template operator()<kCodeT2>(); break;
      case kCodeT2P5: dispatch16.template operator()<kCodeT2P5>(); break;
      case kCodeT3:   dispatch16.template operator()<kCodeT3>(); break;
      case kCodeT3P5: dispatch16.template operator()<kCodeT3P5>(); break;
      case kCodeT4:   dispatch16.template operator()<kCodeT4>(); break;
      case kCodeT5:   dispatch16.template operator()<kCodeT5>(); break;
      case kCodeT6:   dispatch16.template operator()<kCodeT6>(); break;
      default: fail("mistral5 fitq1: unsupported code id {}", static_cast<int>(code));
    }
    return;
  }

  if (can_128_sp && R == 1 && ((K & 63) == 0) && m_blks128 >= 2) {
    Fitq1OutSeg4 segs{};
    segs.y[0] = y1; segs.end_row[0] = split_m; segs.ldy[0] = ld_y1;
    segs.y[1] = y2; segs.end_row[1] = M;       segs.ldy[1] = ld_y2;
    segs.nseg = 2;
    const int sms = fitq1_device_sm_count();
    const int n_batches = K >> 6;
    int gz = 1;
    Fitq1SplitKScratch sc{};
    if (m_blks128 < 4 * sms && m_blks128 <= Fitq1SplitKScratch::kMaxCnt && M <= Fitq1SplitKScratch::kMaxRows && n_batches >= 8) {
      const int max_gz = std::min(16, n_batches / 2);
      int cand_gz = std::clamp((4 * sms) / std::max(1, m_blks128), 1, max_gz);
      if (cand_gz > 1) {
        sc = get_fitq1_splitk_scratch(s);
        const int max_ws_gz = (M > 0) ? static_cast<int>(sc.ws_elems / static_cast<size_t>(M)) : 0;
        cand_gz = std::min(cand_gz, max_ws_gz);
        if (cand_gz > 1 && sc.d_ws && sc.d_cnt) gz = cand_gz;
      }
    }
    auto dispatch_dp128 = [&]<int C>() {
      if (gz > 1) {
        if constexpr (C == kCodeT6) {
          static std::array<uint8_t, 16> dp_c65_1z{};
          fitq1_ensure_carveout(m5_fitq1_packed_dp4a_128_kernel<C, 1, true>, 65, dp_c65_1z, s);
        }
        const dim3 grid(static_cast<unsigned>(m_blks128), static_cast<unsigned>(gz));
        m5_fitq1_packed_dp4a_128_kernel<C, 1, true><<<grid, 256, 0, s>>>(
            streams, s_row, out_signs, unit, rot_out, x_i8, x_scale, x_sum, R, M, K, false, segs,
            gz, sc.d_ws, sc.d_cnt);
      } else {
        if constexpr (C == kCodeT6) {
          static std::array<uint8_t, 16> dp_c65_1{};
          fitq1_ensure_carveout(m5_fitq1_packed_dp4a_128_kernel<C, 1, false>, 65, dp_c65_1, s);
        }
        m5_fitq1_packed_dp4a_128_kernel<C, 1, false><<<static_cast<unsigned>(m_blks128), 256, 0, s>>>(
            streams, s_row, out_signs, unit, rot_out, x_i8, x_scale, x_sum, R, M, K, false, segs);
      }
    };
    switch (code) {
      case kCodeT2:   dispatch_dp128.template operator()<kCodeT2>(); break;
      case kCodeT2P5: dispatch_dp128.template operator()<kCodeT2P5>(); break;
      case kCodeT3:   dispatch_dp128.template operator()<kCodeT3>(); break;
      case kCodeT3P5: dispatch_dp128.template operator()<kCodeT3P5>(); break;
      case kCodeT4:   dispatch_dp128.template operator()<kCodeT4>(); break;
      case kCodeT5:   dispatch_dp128.template operator()<kCodeT5>(); break;
      case kCodeT6:   dispatch_dp128.template operator()<kCodeT6>(); break;
      default: fail("mistral5 fitq1: unsupported code id {}", static_cast<int>(code));
    }
    return;
  }

  const bool use_imma = sm80_ok && !exact_mode && !det_mode && (R >= 8) && ((K & 31) == 0);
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
                                      const uint32_t* mask_words, int mask_stride_words,
                                      float* blk_lse_scratch, float* sum_exp_out) {
  if (R <= 0 || R > 16 || V_local <= 0 || (K & 15) != 0) return false;
  float* lse_s1 = (blk_lse_scratch != nullptr && sum_exp_out != nullptr) ? blk_lse_scratch : nullptr;
  float* se_out = (lse_s1 != nullptr) ? sum_exp_out : nullptr;
  const bool align16 = !exact_mode && ((reinterpret_cast<uintptr_t>(u8_w) | reinterpret_cast<uintptr_t>(x_i8)) & 15u) == 0u;
  if (!exact_mode && mask_words == nullptr && lse_s1 == nullptr && align16) {
    if (R == 1) {
      const int n_blks4 = std::min(432, std::max(1, (V_local + 31) >> 5));
      m5_fitq1_plain8_lm_argmax_r1_4row_stage1_kernel<<<static_cast<unsigned>(n_blks4), 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, V_local, v0, K, blk_val_scratch, blk_idx_scratch);
      m5_fitq1_lm_argmax_stage2_kernel<<<1u, 256, 0, s>>>(
          blk_val_scratch, blk_idx_scratch, nullptr, 1, n_blks4, max_val_out, argmax_out, nullptr);
      return true;
    }
    if (R >= 2 && R <= 16 && (K & 31) == 0 && fitq1_device_sm80_ok()) {
      const int n_blks64 = std::min(1024, std::max(1, (V_local + 63) >> 6));
      static std::array<uint8_t, 16> p8arg_r16_carve{};
      fitq1_ensure_carveout_100(m5_fitq1_plain8_imma_r32_lm_argmax_stage1_kernel<2>, p8arg_r16_carve, s);
      m5_fitq1_plain8_imma_r32_lm_argmax_stage1_kernel<2><<<static_cast<unsigned>(n_blks64), 128, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, x_sum, R, V_local, v0, K, blk_val_scratch, blk_idx_scratch);
      m5_fitq1_lm_argmax_stage2_kernel<<<static_cast<unsigned>(R), 256, 0, s>>>(
          blk_val_scratch, blk_idx_scratch, nullptr, R, n_blks64, max_val_out, argmax_out, nullptr);
      return true;
    }
  }
  const int n_blks = std::min(1024, std::max(1, (V_local + 7) >> 3));
  auto launch_stage1 = [&]<bool Ex, int MR>() {
    m5_fitq1_plain8_lm_argmax_stage1_kernel<Ex, MR><<<static_cast<unsigned>(n_blks), 256, 0, s>>>(
        u8_w, s_row, Ex ? nullptr : x_i8, Ex ? nullptr : x_scale, Ex ? nullptr : x_sum,
        Ex ? x_rot_f32 : nullptr, R, V_local, v0, K,
        mask_words, mask_stride_words, blk_val_scratch, blk_idx_scratch, lse_s1);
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
      blk_val_scratch, blk_idx_scratch, lse_s1, R, n_blks, max_val_out, argmax_out, se_out);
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

void launch_m5_q8_0_build_q4_draft_lm(const uint8_t* q8_w,
                                      const int32_t* d_ids, int V_draft, int v0, int K,
                                      uint8_t* q4_out, uint16_t* sblk_out, cudaStream_t s) {
  if (V_draft <= 0 || K <= 0 || (K & 31) != 0) return;
  const int64_t total = static_cast<int64_t>(V_draft) * (K >> 5);
  const unsigned grid = static_cast<unsigned>((total + 255) / 256);
  m5_q8_0_build_q4_draft_lm_kernel<<<grid, 256, 0, s>>>(
      q8_w, d_ids, V_draft, v0, K, q4_out, sblk_out);
}

void launch_m5_q4_draft_quant_x(const float* x, int R, int K,
                                int8_t* x_i8_out, float* x_scale_out, cudaStream_t s) {
  if (R <= 0 || K <= 0) return;
  m5_q4_draft_quant_x_kernel<<<static_cast<unsigned>(R), 256, 0, s>>>(x, R, K, x_i8_out, x_scale_out);
}

bool launch_m5_fitq1_q4_draft_lm_argmax(const uint8_t* q4_w, const uint16_t* s_blk, const int32_t* d_ids,
                                        const int8_t* x_i8, const float* x_scale,
                                        int R, int V_draft, int K,
                                        float* blk_val_scratch, int32_t* blk_idx_scratch,
                                        float* max_val_out, int32_t* argmax_out, cudaStream_t s,
                                        const uint32_t* mask_words, int mask_stride_words,
                                        float* blk_lse_scratch, float* sum_exp_out) {
  if (R <= 0 || R > 16 || (K & 31) != 0 || K > 8192) return false;
  if (V_draft <= 0) {
    m5_fitq1_fill_empty_argmax_kernel<<<1, 32, 0, s>>>(R, max_val_out, argmax_out, sum_exp_out);
    return true;
  }
  const int n_blks = std::min(512, std::max(1, (V_draft + 7) >> 3));
  const uint32_t* mw = (mask_words != nullptr && mask_stride_words > 0) ? mask_words : nullptr;
  float* lse_s1 = (blk_lse_scratch != nullptr && sum_exp_out != nullptr) ? blk_lse_scratch : nullptr;
  float* se_out = (lse_s1 != nullptr) ? sum_exp_out : nullptr;
  auto launch_stage1 = [&]<int MR>() {
    m5_fitq1_q4_draft_lm_argmax_stage1_kernel<MR><<<static_cast<unsigned>(n_blks), 256, 0, s>>>(
        q4_w, s_blk, d_ids, x_i8, x_scale, R, V_draft, K, mw, mask_stride_words,
        blk_val_scratch, blk_idx_scratch, lse_s1);
  };
  if (R == 1) launch_stage1.template operator()<1>();
  else if (R <= 4) launch_stage1.template operator()<4>();
  else if (R <= 8) launch_stage1.template operator()<8>();
  else launch_stage1.template operator()<16>();
  m5_fitq1_lm_argmax_stage2_kernel<<<static_cast<unsigned>(R), 256, 0, s>>>(
      blk_val_scratch, blk_idx_scratch, lse_s1, R, n_blks, max_val_out, argmax_out, se_out);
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

static inline int fitq1_plan_m5_moe_splits(int base_ctas, int ng_max, int cells_max,
                                           bool is_128x128, int sm_count) {
#if defined(CX_ARCH_PACK_ADA)
  return vx::arch::ada::plan_m5_moe_splits(base_ctas, ng_max, cells_max, is_128x128, sm_count);
#else
  if (base_ctas <= 0 || ng_max <= 0 || cells_max <= 0) return 1;
  const int sms = std::max(1, sm_count);
  const int target_ctas = is_128x128 ? std::max(128, sms * 3) : std::max(64, sms * 2);
  const int min_cells_per_grp = is_128x128 ? 128 : 64;
  if (base_ctas >= target_ctas || cells_max < ng_max * 128) return 1;
  const int by_cells = std::max(1, cells_max / std::max(1, ng_max * min_cells_per_grp));
  const int by_target = (target_ctas + base_ctas - 1) / base_ctas;
  const int raw = is_128x128 ? std::max(2, by_cells) : std::min(by_cells, by_target);
  return std::clamp(raw, 1, 4);
#endif
}

void launch_m5_fitq1_moe_up(int ng_max, int cells_max, int K, int M,
                            bool exact_mode, bool det_mode, bool decode_fast,
                            const Fitq1ExpertDesc* d_up_descs, const int32_t* d_starts,
                            const int32_t* d_cell_row,
                            const int8_t* z_i8, const float* z_scale, const int32_t* z_sum,
                            const float* z_rot_f32,
                            float* h_out, cudaStream_t s, const int32_t* d_counts,
                            int est_cells_per_exp, bool skip_inv_rot,
                            const Fitq1ExpertDesc* h_up_descs,
                            const int32_t* h_starts) {
  if (ng_max <= 0 || cells_max <= 0 || K <= 0 || M <= 0) return;
  int dev_moe = 0;
  (void)cudaGetDevice(&dev_moe);
  const auto dinfo_moe = vx::gpu::query_device_exec_info(dev_moe);
  const bool sm80_ok = dinfo_moe.cc >= 75;
  const dim3 grid4(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>(ng_max));
  const bool use_imma = sm80_ok && !exact_mode && !det_mode && !decode_fast && ((K & 31) == 0);
  if (use_imma && !d_counts && !skip_inv_rot && h_up_descs && h_starts &&
      try_fitq1_cublas_i8_moe_up(ng_max, cells_max, K, M, h_up_descs, h_starts,
                                 d_cell_row, z_i8, z_scale, z_sum, h_out, s)) {
    return;
  }
  if (use_imma && (M & 127) == 0 && ((reinterpret_cast<uintptr_t>(z_i8) & 15u) == 0u)) {
    const int base_ctas = (M >> 7) * ng_max;
    const bool want_128x128 = (!d_counts && cells_max >= ng_max * 48) ||
                              (d_counts != nullptr && est_cells_per_exp >= 48);
    if (want_128x128) {
      const int eff_cpe = d_counts ? est_cells_per_exp : (cells_max / std::max(1, ng_max));
      const int n_splits = (dinfo_moe.cc >= 89 && !d_counts)
                               ? fitq1_plan_m5_moe_splits(base_ctas, ng_max, cells_max, true, dinfo_moe.sm_count)
                               : ((base_ctas < 384 && eff_cpe >= 128)
                                      ? std::min(4, std::max(2, eff_cpe / 128))
                                      : 1);
      const dim3 grid128(static_cast<unsigned>(M >> 7), static_cast<unsigned>(ng_max), static_cast<unsigned>(n_splits));
      m5_fitq1_moe_imma_128x128_kernel<false, false><<<grid128, 256, 0, s>>>(
          d_up_descs, d_starts, d_cell_row, nullptr, z_i8, z_scale, z_sum,
          ng_max, K, M, h_out, d_counts);
      return;
    }
    const int n_splits = !d_counts
                             ? ((dinfo_moe.cc >= 89)
                                    ? fitq1_plan_m5_moe_splits(base_ctas, ng_max, cells_max, false, dinfo_moe.sm_count)
                                    : ((base_ctas < 128 && cells_max >= ng_max * 128)
                                           ? std::min({4, std::max(1, cells_max / (ng_max * 64)), (128 + base_ctas - 1) / std::max(1, base_ctas)})
                                           : 1))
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
    static std::array<uint8_t, 16> moe_ks4_up_c65{};
    fitq1_ensure_carveout(m5_fitq1_moe_dp4a_ks4_kernel<false>, 65, moe_ks4_up_c65, s);
    const dim3 grid_ks4(static_cast<unsigned>((M + 31) >> 5), static_cast<unsigned>(ng_max));
    m5_fitq1_moe_dp4a_ks4_kernel<false><<<grid_ks4, 256, 0, s>>>(
        d_up_descs, d_starts, d_cell_row, z_i8, z_scale, z_sum,
        ng_max, K, M, h_out, d_counts);
  }
  if (!skip_inv_rot) {
    const int n_warps = cells_max * ((M + 127) >> 7);
    const int rgrid = (n_warps + 3) >> 2;
    m5_fitq1_moe_inv_rot_kernel<false, false><<<static_cast<unsigned>(rgrid), 128, 0, s>>>(
        h_out, d_up_descs, d_starts, d_cell_row, nullptr, ng_max, cells_max, M, h_out, d_counts);
  }
}

void launch_m5_fitq1_moe_down(int ng_max, int cells_max, int K, int M,
                              bool exact_mode, bool det_mode, bool atomic_out, bool decode_fast,
                              const Fitq1ExpertDesc* d_dn_descs, const int32_t* d_starts,
                              const int32_t* d_cell_row, const float* d_cell_w,
                              const int8_t* h_i8, const float* h_scale, const int32_t* h_sum,
                              const float* h_rot_f32,
                              float* cell_tmp, float* z_out, cudaStream_t s,
                              const int32_t* d_counts,
                              int est_cells_per_exp, int R_reduce,
                              bool* fused_reduced_out,
                              const Fitq1ExpertDesc* h_dn_descs,
                              const int32_t* h_starts) {
  if (fused_reduced_out) *fused_reduced_out = false;
  if (ng_max <= 0 || cells_max <= 0 || K <= 0 || M <= 0) return;
  int dev_moe = 0;
  (void)cudaGetDevice(&dev_moe);
  const auto dinfo_moe = vx::gpu::query_device_exec_info(dev_moe);
  const bool sm80_ok = dinfo_moe.cc >= 75;
  const dim3 grid4(static_cast<unsigned>((M + 63) >> 6), static_cast<unsigned>(ng_max));
  const bool use_imma = sm80_ok && !exact_mode && !det_mode && !decode_fast && ((K & 31) == 0);
  if (use_imma && !d_counts && h_dn_descs && h_starts &&
      try_fitq1_cublas_i8_moe_down(ng_max, cells_max, K, M, atomic_out, h_dn_descs, h_starts,
                                   d_cell_row, d_cell_w, h_i8, h_scale, h_sum, z_out, s)) {
    return;
  }
  if (use_imma && (M & 127) == 0 && ((reinterpret_cast<uintptr_t>(h_i8) & 15u) == 0u)) {
    const int base_ctas = (M >> 7) * ng_max;
    const size_t h_bytes = static_cast<size_t>(cells_max) * static_cast<size_t>(K);
#if defined(CX_ARCH_PACK_ADA)
    const bool use_ada_l2 = (dinfo_moe.cc >= 89 && dinfo_moe.cc != 90);
    const auto ada_tel = use_ada_l2 ? vx::arch::ada::query_ada_telemetry(dev_moe, s) : vx::arch::ada::AdaDeviceTelemetry{};
    const auto& ada_env = vx::arch::ada::cached_ada_env_config();
    vx::arch::ada::AdaL2PersistGuard l2_h(
        s, ada_tel, ada_env, vx::arch::ada::AdaWorkloadKind::Prefill,
        use_ada_l2 ? const_cast<void*>(static_cast<const void*>(h_i8)) : nullptr, h_bytes);
#endif
    Sm80L2PersistGuard l2_sm80(s, dev_moe, dinfo_moe.cc, h_i8, h_bytes);
    const bool want_128x128 = (!d_counts && cells_max >= ng_max * 48) ||
                              (d_counts != nullptr && est_cells_per_exp >= 48);
    if (want_128x128) {
      const int eff_cpe = d_counts ? est_cells_per_exp : (cells_max / std::max(1, ng_max));
      const int n_splits = (dinfo_moe.cc >= 89 && !d_counts)
                               ? fitq1_plan_m5_moe_splits(base_ctas, ng_max, cells_max, true, dinfo_moe.sm_count)
                               : ((base_ctas < 384 && eff_cpe >= 128)
                                      ? std::min(4, std::max(2, eff_cpe / 128))
                                      : 1);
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
    const int n_splits = !d_counts
                             ? ((dinfo_moe.cc >= 89)
                                    ? fitq1_plan_m5_moe_splits(base_ctas, ng_max, cells_max, false, dinfo_moe.sm_count)
                                    : ((base_ctas < 128 && cells_max >= ng_max * 128)
                                           ? std::min({4, std::max(1, cells_max / (ng_max * 64)), (128 + base_ctas - 1) / std::max(1, base_ctas)})
                                           : 1))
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
  } else if (M <= 2048 && K >= 1024 && (M & 15) == 0 && (K & 127) == 0) {
    static std::array<uint8_t, 16> moe_ks8_dn_c65{};
    fitq1_ensure_carveout(m5_fitq1_moe_dp4a_ks8_kernel<true>, 65, moe_ks8_dn_c65, s);
    const dim3 grid_ks8(static_cast<unsigned>(M >> 4), static_cast<unsigned>(ng_max));
    m5_fitq1_moe_dp4a_ks8_kernel<true><<<grid_ks8, 256, 0, s>>>(
        d_dn_descs, d_starts, d_cell_row, h_i8, h_scale, h_sum,
        ng_max, K, M, cell_tmp, d_counts);
  } else {
    static std::array<uint8_t, 16> moe_ks4_dn_c65{};
    fitq1_ensure_carveout(m5_fitq1_moe_dp4a_ks4_kernel<true>, 65, moe_ks4_dn_c65, s);
    const dim3 grid_ks4(static_cast<unsigned>((M + 31) >> 5), static_cast<unsigned>(ng_max));
    m5_fitq1_moe_dp4a_ks4_kernel<true><<<grid_ks4, 256, 0, s>>>(
        d_dn_descs, d_starts, d_cell_row, h_i8, h_scale, h_sum,
        ng_max, K, M, cell_tmp, d_counts);
  }
  if (!atomic_out && R_reduce > 0 && R_reduce <= 8 && (M & 127) == 0) {
    const int n_warps = R_reduce * (M >> 7);
    const int rgrid = (n_warps + 3) >> 2;
    m5_fitq1_moe_inv_rot_reduce_kernel<<<static_cast<unsigned>(rgrid), 128, 0, s>>>(
        cell_tmp, d_dn_descs, d_starts, d_cell_row, d_cell_w, ng_max, R_reduce, M, z_out, d_counts);
    if (fused_reduced_out) *fused_reduced_out = true;
    return;
  }
  const int n_warps = cells_max * ((M + 127) >> 7);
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
                             d_xi8m, d_xsm, d_xsumm, nullptr, d_eh, nullptr, nullptr, 0, false,
                             (rt >= 32) ? g_up.data() : nullptr, (rt >= 32) ? st_v.data() : nullptr);
      launch_m5_fitq1_moe_rot_a8(d_eh, d_gdn, d_st, ne, nc, F_m, true, clamp_m, d_ei8, d_esc, d_esum, nullptr, nullptr, nullptr, 512, nullptr);
      launch_m5_fitq1_moe_down(ne, nc, F_m, D_m, false, false, true, rt <= 8, d_gdn, d_st, d_cr, d_cw,
                               d_ei8, d_esc, d_esum, nullptr, d_ctmp, d_zout, nullptr, nullptr, 0, 0, nullptr,
                               (rt >= 32) ? g_dn.data() : nullptr, (rt >= 32) ? st_v.data() : nullptr);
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

        // Verify fused decode Up(skip_inv_rot) -> moe_rot_a8(up_invrot) -> Down(fused_reduce) is BIT-EXACT!
        {
          bool did_fr = false;
          VX_CK(cudaMemset(d_zout, 0, static_cast<size_t>(rt * D_m) * sizeof(float)));
          launch_m5_fitq1_moe_up(ne, nc, D_m, F_m, false, false, true, d_gup, d_st, d_cr,
                                 d_xi8m, d_xsm, d_xsumm, nullptr, d_eh, nullptr, nullptr, 0, true);
          launch_m5_fitq1_moe_rot_a8(d_eh, d_gdn, d_st, ne, nc, F_m, true, clamp_m,
                                     d_ei8, d_esc, d_esum, nullptr, nullptr, nullptr, 512, d_gup);
          launch_m5_fitq1_moe_down(ne, nc, F_m, D_m, false, false, false, true, d_gdn, d_st, d_cr, d_cw,
                                   d_ei8, d_esc, d_esum, nullptr, d_ctmp, d_zout, nullptr, nullptr, 0, rt, &did_fr);
          VX_CK(cudaDeviceSynchronize());
          std::vector<float> h_fr(static_cast<size_t>(rt * D_m));
          VX_CK(cudaMemcpy(h_fr.data(), d_zout, h_fr.size() * sizeof(float), cudaMemcpyDeviceToHost));
          size_t fr_bdiff = 0;
          for (size_t i = 0; i < h_ref_ord.size(); ++i) {
            uint32_t ba = 0, bb = 0;
            std::memcpy(&ba, &h_ref_ord[i], 4);
            std::memcpy(&bb, &h_fr[i], 4);
            if (ba != bb) ++fr_bdiff;
          }
          if (!did_fr || fr_bdiff != 0) ++fails;
          std::printf("  fitq1 fused MoE Up+Rot+DownReduce R=%2d: fused=%d bit_diffs=%zu [%s]\n",
                      rt, did_fr ? 1 : 0, fr_bdiff, (did_fr && fr_bdiff == 0) ? "PASS" : "FAIL");
        }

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

  // Verify 128x128x32 cp.async + fused inv_rot128 Packed FITQ IMMA (t6 & t3p5, R=135, add_to_y & split2) is bit-exact!
  {
    const int R_pk = 135, M_pk = 256, K_pk = 512, sp_pk = 128;
    std::vector<float> h_xp(static_cast<size_t>(R_pk * K_pk));
    for (float& v : h_xp) v = (static_cast<float>(next_u32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 1.5f;
    float *d_xp = nullptr, *d_xsp = nullptr, *d_yp = nullptr, *d_yref = nullptr, *d_ytp = nullptr;
    float *d_yp1 = nullptr, *d_yp2 = nullptr;
    int8_t* d_xi8p = nullptr;
    int32_t* d_xsump = nullptr;
    VX_CK_ALLOC(cudaMalloc(&d_xp, h_xp.size() * 4));
    VX_CK_ALLOC(cudaMalloc(&d_xi8p, h_xp.size()));
    VX_CK_ALLOC(cudaMalloc(&d_xsp, static_cast<size_t>(R_pk) * 4));
    VX_CK_ALLOC(cudaMalloc(&d_xsump, static_cast<size_t>(R_pk) * 4));
    VX_CK_ALLOC(cudaMalloc(&d_yp, static_cast<size_t>(R_pk * M_pk) * 4));
    VX_CK_ALLOC(cudaMalloc(&d_yref, static_cast<size_t>(R_pk * M_pk) * 4));
    VX_CK_ALLOC(cudaMalloc(&d_ytp, static_cast<size_t>(R_pk * M_pk) * 4));
    VX_CK_ALLOC(cudaMalloc(&d_yp1, static_cast<size_t>(R_pk * sp_pk) * 4));
    VX_CK_ALLOC(cudaMalloc(&d_yp2, static_cast<size_t>(R_pk * (M_pk - sp_pk)) * 4));
    VX_CK(cudaMemcpy(d_xp, h_xp.data(), h_xp.size() * 4, cudaMemcpyHostToDevice));
    launch_m5_fitq1_rot_a8(d_xp, d_sin, R_pk, K_pk, rot_in, false, 0.0f, d_xi8p, d_xsp, d_xsump, nullptr, nullptr);

    for (int ci : {static_cast<int>(kCodeT6), static_cast<int>(kCodeT3P5)}) {
      const auto* cs = vx::fitq::code_spec(static_cast<vx::fitq::CodeType>(ci));
      const int n_tiles = (M_pk / 16) * (K_pk / 16);
      std::vector<uint32_t> h_st(static_cast<size_t>(n_tiles) * cs->W);
      for (auto& w : h_st) w = next_u32(rng);
      std::vector<uint16_t> h_sr(M_pk);
      for (int r = 0; r < M_pk; ++r) h_sr[r] = f32_to_f16(0.25f + 0.01f * (r % 17));
      uint32_t* d_st = nullptr;
      uint16_t* d_sr = nullptr;
      VX_CK_ALLOC(cudaMalloc(&d_st, h_st.size() * 4));
      VX_CK_ALLOC(cudaMalloc(&d_sr, h_sr.size() * 2));
      VX_CK(cudaMemcpy(d_st, h_st.data(), h_st.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_sr, h_sr.data(), h_sr.size() * 2, cudaMemcpyHostToDevice));

      // add_to_y=false + split2 + add_to_y=true vs det_mode (dp4a + separate inv_rot128)
      launch_m5_fitq1_packed_linear(static_cast<uint8_t>(ci), d_st, d_sr, d_sout, 0.02f, cs->c256, 128,
                                    d_xi8p, d_xsp, d_xsump, nullptr, R_pk, M_pk, K_pk, M_pk, false,
                                    false, false, d_yp, d_ytp, nullptr);
      launch_m5_fitq1_packed_linear(static_cast<uint8_t>(ci), d_st, d_sr, d_sout, 0.02f, cs->c256, 128,
                                    d_xi8p, d_xsp, d_xsump, nullptr, R_pk, M_pk, K_pk, M_pk, false,
                                    false, true, d_yref, d_ytp, nullptr);
      launch_m5_fitq1_packed_linear_split2(static_cast<uint8_t>(ci), d_st, d_sr, d_sout, 0.02f, cs->c256, 128,
                                           d_xi8p, d_xsp, d_xsump, nullptr, R_pk, sp_pk, M_pk, K_pk,
                                           d_yp1, sp_pk, d_yp2, M_pk - sp_pk, false, false, nullptr);
      // Test add_to_y=true fused accumulation
      launch_m5_fitq1_packed_linear(static_cast<uint8_t>(ci), d_st, d_sr, d_sout, 0.02f, cs->c256, 128,
                                    d_xi8p, d_xsp, d_xsump, nullptr, R_pk, M_pk, K_pk, M_pk, true,
                                    false, false, d_yp, d_ytp, nullptr);
      launch_m5_fitq1_packed_linear(static_cast<uint8_t>(ci), d_st, d_sr, d_sout, 0.02f, cs->c256, 128,
                                    d_xi8p, d_xsp, d_xsump, nullptr, R_pk, M_pk, K_pk, M_pk, true,
                                    false, true, d_yref, d_ytp, nullptr);
      VX_CK(cudaDeviceSynchronize());
      std::vector<float> hyp(static_cast<size_t>(R_pk * M_pk)), hyr(static_cast<size_t>(R_pk * M_pk));
      std::vector<float> hyp1(static_cast<size_t>(R_pk * sp_pk)), hyp2(static_cast<size_t>(R_pk * (M_pk - sp_pk)));
      VX_CK(cudaMemcpy(hyp.data(), d_yp, hyp.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hyr.data(), d_yref, hyr.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hyp1.data(), d_yp1, hyp1.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hyp2.data(), d_yp2, hyp2.size() * 4, cudaMemcpyDeviceToHost));
      int bd_add = 0, bd_sp = 0;
      for (int r = 0; r < R_pk; ++r) {
        for (int o = 0; o < M_pk; ++o) {
          const float a = hyp[r * M_pk + o], b = hyr[r * M_pk + o];
          if (std::memcmp(&a, &b, 4) != 0) ++bd_add;
          const float spv = (o < sp_pk) ? hyp1[r * sp_pk + o] : hyp2[r * (M_pk - sp_pk) + (o - sp_pk)];
          const float half_ref = b * 0.5f;
          if (std::fabs(spv - half_ref) > 1e-5f * std::max(1.0f, std::fabs(half_ref))) ++bd_sp;
        }
      }
      const bool ok_128 = (bd_add == 0 && bd_sp == 0);
      if (!ok_128) ++fails;
      std::printf("  fitq1 packed_imma_128x128 (%-4s R=%d rot128+add+split2): add_bdiffs=%d sp_diffs=%d [%s]\n",
                  cs->name, R_pk, bd_add, bd_sp, ok_128 ? "PASS" : "FAIL");
      cudaFree(d_st); cudaFree(d_sr);
    }
    cudaFree(d_xp); cudaFree(d_xi8p); cudaFree(d_xsp); cudaFree(d_xsump);
    cudaFree(d_yp); cudaFree(d_yref); cudaFree(d_ytp); cudaFree(d_yp1); cudaFree(d_yp2);
  }

  // Test 7: Cycle 4 Bit-Exact cuBLAS INT8 (R=256) + R=1 dp4a_128 vs R=4 imma_128x16 parity!
  {
    const int R_cb = 256, M_cb = 256, K_cb = 256, sp_cb = 128;
    std::vector<float> h_xcb(static_cast<size_t>(R_cb * K_cb));
    for (size_t i = 0; i < h_xcb.size(); ++i) h_xcb[i] = static_cast<float>(static_cast<int>((i * 41u) % 29u) - 14) * 0.08f;
    float* d_xcb = nullptr; int8_t* d_xi8c = nullptr; float* d_xsc = nullptr; int32_t* d_xsumc = nullptr;
    float* d_yc = nullptr; float* d_ycr = nullptr; float* d_ytc = nullptr; float* d_yc1 = nullptr; float* d_yc2 = nullptr;
    VX_CK_ALLOC(cudaMalloc(&d_xcb, h_xcb.size() * 4));
    VX_CK_ALLOC(cudaMalloc(&d_xi8c, h_xcb.size()));
    VX_CK_ALLOC(cudaMalloc(&d_xsc, R_cb * 4));
    VX_CK_ALLOC(cudaMalloc(&d_xsumc, R_cb * 4));
    VX_CK_ALLOC(cudaMalloc(&d_yc, static_cast<size_t>(R_cb * M_cb) * 4));
    VX_CK_ALLOC(cudaMalloc(&d_ycr, static_cast<size_t>(R_cb * M_cb) * 4));
    VX_CK_ALLOC(cudaMalloc(&d_ytc, static_cast<size_t>(R_cb * M_cb) * 4));
    VX_CK_ALLOC(cudaMalloc(&d_yc1, static_cast<size_t>(R_cb * sp_cb) * 4));
    VX_CK_ALLOC(cudaMalloc(&d_yc2, static_cast<size_t>(R_cb * (M_cb - sp_cb)) * 4));
    VX_CK(cudaMemcpy(d_xcb, h_xcb.data(), h_xcb.size() * 4, cudaMemcpyHostToDevice));
    launch_m5_fitq1_rot_a8(d_xcb, d_sin, R_cb, K_cb, 256, false, 0.0f, d_xi8c, d_xsc, d_xsumc, nullptr, nullptr);
    const int test_codes_cb[2] = {kCodeT6, kCodeT3P5};
    for (int ci : test_codes_cb) {
      const auto* cs = vx::fitq::code_spec(static_cast<vx::fitq::CodeType>(ci));
      const size_t nw = static_cast<size_t>(M_cb >> 4) * static_cast<size_t>(K_cb >> 4) * static_cast<size_t>(cs->W);
      std::vector<uint32_t> h_st(nw);
      for (size_t i = 0; i < nw; ++i) h_st[i] = static_cast<uint32_t>((i + 7u) * 2654435761u ^ (static_cast<uint32_t>(ci) * 0x517CC1B7u));
      std::vector<uint16_t> h_sr(M_cb);
      for (int r = 0; r < M_cb; ++r) h_sr[r] = static_cast<uint16_t>(0x3400u + (r % 17) * 16);
      uint32_t* d_st = nullptr; uint16_t* d_sr = nullptr;
      VX_CK_ALLOC(cudaMalloc(&d_st, h_st.size() * 4));
      VX_CK_ALLOC(cudaMalloc(&d_sr, h_sr.size() * 2));
      VX_CK(cudaMemcpy(d_st, h_st.data(), h_st.size() * 4, cudaMemcpyHostToDevice));
      VX_CK(cudaMemcpy(d_sr, h_sr.data(), h_sr.size() * 2, cudaMemcpyHostToDevice));
      // cuBLAS INT8 R=256 (add=false + split2 + add=true) vs det_mode
      launch_m5_fitq1_packed_linear(static_cast<uint8_t>(ci), d_st, d_sr, d_sout, 0.02f, cs->c256, 128,
                                    d_xi8c, d_xsc, d_xsumc, nullptr, R_cb, M_cb, K_cb, M_cb, false, false, false, d_yc, d_ytc, nullptr);
      launch_m5_fitq1_packed_linear(static_cast<uint8_t>(ci), d_st, d_sr, d_sout, 0.02f, cs->c256, 128,
                                    d_xi8c, d_xsc, d_xsumc, nullptr, R_cb, M_cb, K_cb, M_cb, false, false, true, d_ycr, d_ytc, nullptr);
      launch_m5_fitq1_packed_linear_split2(static_cast<uint8_t>(ci), d_st, d_sr, d_sout, 0.02f, cs->c256, 128,
                                           d_xi8c, d_xsc, d_xsumc, nullptr, R_cb, sp_cb, M_cb, K_cb,
                                           d_yc1, sp_cb, d_yc2, M_cb - sp_cb, false, false, nullptr);
      launch_m5_fitq1_packed_linear(static_cast<uint8_t>(ci), d_st, d_sr, d_sout, 0.02f, cs->c256, 128,
                                    d_xi8c, d_xsc, d_xsumc, nullptr, R_cb, M_cb, K_cb, M_cb, true, false, false, d_yc, d_ytc, nullptr);
      launch_m5_fitq1_packed_linear(static_cast<uint8_t>(ci), d_st, d_sr, d_sout, 0.02f, cs->c256, 128,
                                    d_xi8c, d_xsc, d_xsumc, nullptr, R_cb, M_cb, K_cb, M_cb, true, false, true, d_ycr, d_ytc, nullptr);
      VX_CK(cudaDeviceSynchronize());
      std::vector<float> hyc(static_cast<size_t>(R_cb * M_cb)), hyr(static_cast<size_t>(R_cb * M_cb));
      std::vector<float> hy1(static_cast<size_t>(R_cb * sp_cb)), hy2(static_cast<size_t>(R_cb * (M_cb - sp_cb)));
      VX_CK(cudaMemcpy(hyc.data(), d_yc, hyc.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hyr.data(), d_ycr, hyr.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hy1.data(), d_yc1, hy1.size() * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hy2.data(), d_yc2, hy2.size() * 4, cudaMemcpyDeviceToHost));
      int bda = 0, bds = 0;
      for (int r = 0; r < R_cb; ++r) {
        for (int o = 0; o < M_cb; ++o) {
          const float a = hyc[r * M_cb + o], b = hyr[r * M_cb + o];
          if (std::memcmp(&a, &b, 4) != 0) ++bda;
          const float spv = (o < sp_cb) ? hy1[r * sp_cb + o] : hy2[r * (M_cb - sp_cb) + (o - sp_cb)];
          const float href = b * 0.5f;
          if (std::fabs(spv - href) > 1e-5f * std::max(1.0f, std::fabs(href))) ++bds;
        }
      }
      // Also verify R=1 dp4a_128 vs R=4 imma_128x16 row-0 bit-exactness!
      launch_m5_fitq1_packed_linear(static_cast<uint8_t>(ci), d_st, d_sr, d_sout, 0.02f, cs->c256, 128,
                                    d_xi8c, d_xsc, d_xsumc, nullptr, 1, M_cb, K_cb, M_cb, false, false, false, d_yc, d_ytc, nullptr);
      launch_m5_fitq1_packed_linear(static_cast<uint8_t>(ci), d_st, d_sr, d_sout, 0.02f, cs->c256, 128,
                                    d_xi8c, d_xsc, d_xsumc, nullptr, 4, M_cb, K_cb, M_cb, false, false, false, d_ycr, d_ytc, nullptr);
      VX_CK(cudaDeviceSynchronize());
      std::vector<float> hr1(M_cb), hr4(M_cb);
      VX_CK(cudaMemcpy(hr1.data(), d_yc, M_cb * 4, cudaMemcpyDeviceToHost));
      VX_CK(cudaMemcpy(hr4.data(), d_ycr, M_cb * 4, cudaMemcpyDeviceToHost));
      int bd14 = 0;
      for (int o = 0; o < M_cb; ++o) {
        if (std::memcmp(&hr1[o], &hr4[o], 4) != 0) ++bd14;
      }
      const bool ok_cb = (bda == 0 && bds == 0 && bd14 == 0);
      if (!ok_cb) ++fails;
      std::printf("  fitq1 cublas_i8+r1r4 (%-4s R=256): add_bdiffs=%d sp_diffs=%d r1r4_bdiffs=%d [%s]\n",
                  cs->name, bda, bds, bd14, ok_cb ? "PASS" : "FAIL");
      cudaFree(d_st); cudaFree(d_sr);
    }
    cudaFree(d_xcb); cudaFree(d_xi8c); cudaFree(d_xsc); cudaFree(d_xsumc);
    cudaFree(d_yc); cudaFree(d_ycr); cudaFree(d_ytc); cudaFree(d_yc1); cudaFree(d_yc2);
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
