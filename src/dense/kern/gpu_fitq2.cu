#include "kern/gpu_fitq2.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <unordered_map>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/error.h"
#include "fitq/fitq2_codec.h"
#include "gpu/device_ctx.cuh"
#include "kern/cublas_loader.h"
#include "arch/blackwell/bw_tma_reduce.cuh"
#if defined(CX_ARCH_PACK_ADA)
#include "arch/ada/ada_fp8_gemm_sm89.cuh"
#endif
#if defined(CX_ARCH_PACK_HOPPER)
#include "arch/hopper/hopper_kernels.h"
#include "arch/hopper/hopper_pdl.cuh"
#include "arch/hopper/hopper_wgmma.cuh"
#define FQ2_PDL_RESTRICT CX_PDL_RESTRICT
#else
#define FQ2_PDL_RESTRICT __restrict__
#endif

namespace vx::dense_fitq2 {
namespace {

__device__ __forceinline__ void fq2_pdl_wait() {
#if defined(CX_ARCH_PACK_HOPPER)
  vx::arch::hopper::pdl_wait();
#endif
}

__device__ __forceinline__ void fq2_pdl_launch_dependents() {
#if defined(CX_ARCH_PACK_HOPPER)
  vx::arch::hopper::pdl_launch_dependents();
#endif
}

__device__ __forceinline__ void fq2_prefetch_l1(const void* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("prefetch.global.L1 [%0];" :: "l"(p));
#else
  (void)p;
#endif
}

__device__ __forceinline__ void fq2_st_cg_f32(float* p, float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
#else
  *p = v;
#endif
}

__device__ __forceinline__ float fq2_ld_cg_f32(const float* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
#else
  return *p;
#endif
}

// Runtime A/B knob for Cycle 10 Hopper FITQ 2.0 Decode V2 upgrades (default ON on Hopper sm_90):
//   - Wave-exact `choose_fitq2_splitk` (eliminates `312x13` M=1 and `312x5` C=16 multi-wave overhead!)
//   - Native `sm_90a` `BK=128` 2-WG INT8 WGMMA (`m64n16k32.s32.s8.s8`) + PDL for `R = 3..32` (`C = 16`!)
//   - Hopper PDL chaining on `mcta` rot128 / flash_combine / rmsnorm_rot kernels!
// Set `VX_HOPPER_FITQ2_DEC_V2=0` for clean single-variable A/B against Cycle 7/8 baseline.
inline bool hopper_fitq2_dec_v2_enabled() {
  static const bool kOn = []() {
    const char* e = std::getenv("VX_HOPPER_FITQ2_DEC_V2");
    if (!e || !*e) return true;
    return std::atoi(e) != 0;
  }();
  return kOn;
}

template <typename KernelFn, typename... Args>
inline void fq2_launch_pdl(
    KernelFn kernel, dim3 grid, dim3 block, cudaStream_t s, bool use_pdl, Args&&... args) {
#if defined(CX_ARCH_PACK_HOPPER)
  if (use_pdl) {
    (void)vx::arch::hopper::launch_kernel_pdl(
        kernel, grid, block, 0u, s, true, std::forward<Args>(args)...);
    return;
  }
#else
  (void)use_pdl;
#endif
  kernel<<<grid, block, 0, s>>>(std::forward<Args>(args)...);
}

inline bool fq2_hopper_pdl_active(int cc, int dev) {
#if defined(CX_ARCH_PACK_HOPPER)
  return (cc >= 90) && vx::arch::hopper::hopper_pdl_enabled(dev);
#else
  (void)cc; (void)dev;
  return false;
#endif
}

using vx::fitq2::Fitq2Code;
using vx::fitq2::Fitq2CodeSpec;
using vx::fitq2::Fitq2Family;

#define VX_FQ2_CK(call)                                                                          \
  do {                                                                                           \
    cudaError_t _e = (call);                                                                     \
    if (_e != cudaSuccess) {                                                                     \
      vx::fail("gpu_fitq2 CUDA error at {}:{}: {}", __FILE__, __LINE__, cudaGetErrorString(_e)); \
    }                                                                                            \
  } while (0)

template <uint8_t CODE_U8>
struct CodeTraits2 {
  static constexpr Fitq2Code kCode = static_cast<Fitq2Code>(CODE_U8);
  __host__ __device__ static constexpr Fitq2CodeSpec spec() {
    return vx::fitq2::fitq2_code_spec_value(kCode);
  }
  static constexpr int kV = spec().V;
  static constexpr int kL = spec().L;
  static constexpr int kScBits = spec().kS_c;
  static constexpr int kFBits = spec().f_bits;
  static constexpr int kW = spec().W;
  static constexpr int kNs = 256 / kV;
  static constexpr int kWc = (kNs * kScBits + 31) / 32;
  static constexpr Fitq2Family kFamily = spec().family;
  static constexpr bool kXor128 = (spec().q_max > 127);
  static constexpr float kCentre = spec().centre;
  static constexpr float kEffCentre = kXor128 ? (spec().centre - 128.0f) : spec().centre;
};

template <int WC, int NS, int KSC, int L>
__device__ __forceinline__ uint32_t extract_coarse_full256(const uint32_t* w, int t) {
  static_assert(((NS * KSC) & 31) == 0, "Full 256-value ring must have B % 32 == 0");
  constexpr int B = NS * KSC;
  int s0 = (t + 1) * KSC - L;
  if (s0 < 0) s0 += B;
  const int j = s0 >> 5;
  const int off = s0 & 31;
  const uint32_t hi = w[j];
  const uint32_t lo = w[(j + 1 == WC) ? 0 : (j + 1)];
  const uint32_t sh = __funnelshift_l(lo, hi, static_cast<unsigned>(off));
  if constexpr (L == 32) {
    return sh;
  } else {
    return sh >> (32 - L);
  }
}

template <Fitq2Family FAM, int QI>
__device__ __forceinline__ uint32_t decode_coarse_fast(uint32_t A, uint32_t B) {
  if constexpr (FAM == Fitq2Family::V16_LIN) {
    return (A >> (2 * QI)) & 0x03030303u;
  } else if constexpr (FAM == Fitq2Family::V16_TERN) {
    const uint32_t S = A - ((A >> 1) & 0x55555555u);
    return (S >> (2 * QI)) & 0x03030303u;
  } else if constexpr (FAM == Fitq2Family::U4_V8) {
    return (QI == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
  } else if constexpr (FAM == Fitq2Family::Q2) {
    const uint32_t X = (QI == 0) ? A : B;
    return (X & 0x0F0F0F0Fu) + ((X >> 4) & 0x0F0F0F0Fu);
  } else if constexpr (FAM == Fitq2Family::Q3) {
    return ((A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
  } else {
    return ((A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu)) +
           ((B & 0x0F0F0F0Fu) + ((B >> 4) & 0x0F0F0F0Fu));
  }
}

// Loop-invariant per-row coarse bit-window plan hoisted outside the K-loop!
template <uint8_t CODE_U8>
struct Fitq2RowPlan {
  int lr;
  int j0;
  int j1;
  int j2;
  unsigned off0;

  __device__ __forceinline__ static Fitq2RowPlan make(int lr_) {
    using Tr = CodeTraits2<CODE_U8>;
    Fitq2RowPlan p{};
    p.lr = lr_;
    if constexpr (Tr::kV == 4) {
      if constexpr (Tr::kScBits == 8 && Tr::kL == 32) {
        p.j0 = (lr_ - 1) & 15;
        p.j1 = lr_;
        p.j2 = 0;
        p.off0 = 0u;
      } else {
        constexpr int kB = 64 * Tr::kScBits;
        int s0 = ((lr_ << 2) + 1) * Tr::kScBits - Tr::kL;
        if (s0 < 0) s0 += kB;
        p.j0 = s0 >> 5;
        p.j1 = (p.j0 + 1 == Tr::kWc) ? 0 : (p.j0 + 1);
        p.j2 = (p.j1 + 1 == Tr::kWc) ? 0 : (p.j1 + 1);
        p.off0 = static_cast<unsigned>(s0 & 31);
      }
    } else if constexpr (Tr::kV == 8) {
      constexpr int kB = 32 * Tr::kScBits;
      int s0 = ((lr_ << 1) + 1) * Tr::kScBits - 32;
      if (s0 < 0) s0 += kB;
      p.j0 = s0 >> 5;
      p.j1 = (p.j0 + 1 == Tr::kWc) ? 0 : (p.j0 + 1);
      p.j2 = (p.j1 + 1 == Tr::kWc) ? 0 : (p.j1 + 1);
      p.off0 = static_cast<unsigned>(s0 & 31);
    } else {
      constexpr int kB = 16 * Tr::kScBits;
      int s0 = (lr_ + 1) * Tr::kScBits - 32;
      if (s0 < 0) s0 += kB;
      p.j0 = s0 >> 5;
      p.j1 = (p.j0 + 1 == Tr::kWc) ? 0 : (p.j0 + 1);
      p.j2 = 0;
      p.off0 = static_cast<unsigned>(s0 & 31);
    }
    return p;
  }
};

// Decodes all 16 weights (4 quads q0..q3) of row `plan.lr` in one 16x16 FITQ 2.0 tile with:
//   - 2..3 SMEM coarse loads instead of 8, 1..3 SMEM fine loads instead of 4
//   - Compile-time literal hash constants for V==4 (zero runtime phase lookup!)
//   - Zero-IMUL coarse decoding (`lo + hi`) and shift-add fine combination for sc==1
//   - Skips `B = st * k1` completely when `Q2` with `V == 4` (`fq1p75`, `fq3`, `fq3p5`!)
template <uint8_t CODE_U8, bool SIGNED_S8>
__device__ __forceinline__ void decode_row_16(
    const uint32_t* __restrict__ w, const Fitq2RowPlan<CODE_U8>& plan,
    uint32_t& q0, uint32_t& q1, uint32_t& q2, uint32_t& q3) {
  using Tr = CodeTraits2<CODE_U8>;
  if constexpr (Tr::kV == 4) {
    uint32_t st0, st1, st2, st3;
    if constexpr (Tr::kScBits == 8 && Tr::kL == 32) {
      const uint32_t wp = w[plan.j0];
      const uint32_t wc = w[plan.j1];
      st0 = __funnelshift_l(wc, wp, 8u);
      st1 = __funnelshift_l(wc, wp, 16u);
      st2 = __funnelshift_l(wc, wp, 24u);
      st3 = wc;
    } else {
      const uint32_t c0 = w[plan.j0];
      const uint32_t c1 = w[plan.j1];
      const uint32_t c2 = w[plan.j2];
      const uint32_t u0 = __funnelshift_l(c1, c0, plan.off0);
      const uint32_t u1 = __funnelshift_l(c2, c1, plan.off0);
      if constexpr (Tr::kL == 32) {
        st0 = u0;
        st1 = __funnelshift_l(u1, u0, static_cast<unsigned>(Tr::kScBits));
        st2 = __funnelshift_l(u1, u0, static_cast<unsigned>(2 * Tr::kScBits));
        st3 = __funnelshift_l(u1, u0, static_cast<unsigned>(3 * Tr::kScBits));
      } else {
        st0 = u0 >> (32 - Tr::kL);
        st1 = __funnelshift_l(u1, u0, static_cast<unsigned>(Tr::kScBits)) >> (32 - Tr::kL);
        st2 = __funnelshift_l(u1, u0, static_cast<unsigned>(2 * Tr::kScBits)) >> (32 - Tr::kL);
        st3 = __funnelshift_l(u1, u0, static_cast<unsigned>(3 * Tr::kScBits)) >> (32 - Tr::kL);
      }
    }

    const uint32_t k0_0 = vx::fitq2::fitq2_k0(0);
    const uint32_t k0_1 = vx::fitq2::fitq2_k0(1);
    const uint32_t k0_2 = vx::fitq2::fitq2_k0(2);
    const uint32_t k0_3 = vx::fitq2::fitq2_k0(3);

    if constexpr (Tr::kFamily == Fitq2Family::Q2) {
      q0 = decode_coarse_fast<Fitq2Family::Q2, 0>(st0 * k0_0, 0u);
      q1 = decode_coarse_fast<Fitq2Family::Q2, 0>(st1 * k0_1, 0u);
      q2 = decode_coarse_fast<Fitq2Family::Q2, 0>(st2 * k0_2, 0u);
      q3 = decode_coarse_fast<Fitq2Family::Q2, 0>(st3 * k0_3, 0u);
    } else {
      const uint32_t k1_0 = vx::fitq2::fitq2_k1(0);
      const uint32_t k1_1 = vx::fitq2::fitq2_k1(1);
      const uint32_t k1_2 = vx::fitq2::fitq2_k1(2);
      const uint32_t k1_3 = vx::fitq2::fitq2_k1(3);
      q0 = decode_coarse_fast<Tr::kFamily, 0>(st0 * k0_0, st0 * k1_0);
      q1 = decode_coarse_fast<Tr::kFamily, 0>(st1 * k0_1, st1 * k1_1);
      q2 = decode_coarse_fast<Tr::kFamily, 0>(st2 * k0_2, st2 * k1_2);
      q3 = decode_coarse_fast<Tr::kFamily, 0>(st3 * k0_3, st3 * k1_3);
    }

    if constexpr (Tr::kFBits == 1) {
      // fq3: sc=1, delta=8 -> zero IMUL!
      const uint32_t fbase = w[Tr::kWc + (plan.lr >> 1)] >> ((plan.lr & 1) << 2);
      q0 += (fbase << 3) & 0x08080808u;
      q1 += (fbase << 2) & 0x08080808u;
      q2 += (fbase << 1) & 0x08080808u;
      q3 += fbase & 0x08080808u;
    } else if constexpr (Tr::kFBits == 2) {
      // fq3p5, fq4, fq4p5: sc=1, delta=4 -> zero IMUL!
      const uint32_t fw = w[Tr::kWc + plan.lr];
      q0 += (fw << 2) & 0x0C0C0C0Cu;
      q1 += fw & 0x0C0C0C0Cu;
      q2 += (fw >> 2) & 0x0C0C0C0Cu;
      q3 += (fw >> 4) & 0x0C0C0C0Cu;
    } else if constexpr (Tr::kFBits == 3) {
      // fq5: sc=4, delta=7
      const int g = plan.lr >> 1;
      const uint32_t* wf = w + Tr::kWc + g * 3;
      const uint32_t g0 = wf[0];
      const uint32_t g1 = wf[1];
      uint32_t fw0, fw1, fw2, fw3;
      if ((plan.lr & 1) == 0) {
        fw0 = g0 & 0x07070707u;
        fw1 = (g0 >> 3) & 0x07070707u;
        fw2 = g1 & 0x07070707u;
        fw3 = (g1 >> 3) & 0x07070707u;
      } else {
        const uint32_t g2 = wf[2];
        fw0 = g2 & 0x07070707u;
        fw1 = (g2 >> 3) & 0x07070707u;
        fw2 = ((g0 >> 6) & 0x03030303u) | ((g1 >> 4) & 0x04040404u);
        fw3 = ((g1 >> 7) & 0x01010101u) | ((g2 >> 5) & 0x06060606u);
      }
      q0 = (q0 << 2) + fw0 * 7u;
      q1 = (q1 << 2) + fw1 * 7u;
      q2 = (q2 << 2) + fw2 * 7u;
      q3 = (q3 << 2) + fw3 * 7u;
    } else if constexpr (Tr::kFBits == 4) {
      // fq5p5, fq6: sc=3, delta=4
      const uint32_t fa = w[Tr::kWc + (plan.lr << 1)];
      const uint32_t fb = w[Tr::kWc + (plan.lr << 1) + 1];
      q0 = q0 * 3u + ((fa & 0x0F0F0F0Fu) << 2);
      q1 = q1 * 3u + (((fa >> 4) & 0x0F0F0F0Fu) << 2);
      q2 = q2 * 3u + ((fb & 0x0F0F0F0Fu) << 2);
      q3 = q3 * 3u + (((fb >> 4) & 0x0F0F0F0Fu) << 2);
    }

    if constexpr (SIGNED_S8 && Tr::kXor128) {
      q0 ^= 0x80808080u;
      q1 ^= 0x80808080u;
      q2 ^= 0x80808080u;
      q3 ^= 0x80808080u;
    }
  } else if constexpr (Tr::kV == 8) {
    const uint32_t c0 = w[plan.j0];
    const uint32_t c1 = w[plan.j1];
    const uint32_t c2 = w[plan.j2];
    const uint32_t st0 = __funnelshift_l(c1, c0, plan.off0);
    const uint32_t u1 = __funnelshift_l(c2, c1, plan.off0);
    const uint32_t st1 = __funnelshift_l(u1, st0, static_cast<unsigned>(Tr::kScBits));
    const bool ph_hi = (plan.lr & 1) != 0;
    const uint32_t k0_0 = ph_hi ? vx::fitq2::fitq2_k0(2) : vx::fitq2::fitq2_k0(0);
    const uint32_t k0_1 = ph_hi ? vx::fitq2::fitq2_k0(3) : vx::fitq2::fitq2_k0(1);
    const uint32_t A0 = st0 * k0_0;
    const uint32_t B0 = (Tr::kFamily == Fitq2Family::U4_V8)
                            ? 0u
                            : (st0 * (ph_hi ? vx::fitq2::fitq2_k1(2) : vx::fitq2::fitq2_k1(0)));
    const uint32_t A1 = st1 * k0_1;
    const uint32_t B1 = (Tr::kFamily == Fitq2Family::U4_V8)
                            ? 0u
                            : (st1 * (ph_hi ? vx::fitq2::fitq2_k1(3) : vx::fitq2::fitq2_k1(1)));
    q0 = decode_coarse_fast<Tr::kFamily, 0>(A0, B0);
    q1 = decode_coarse_fast<Tr::kFamily, 1>(A0, B0);
    q2 = decode_coarse_fast<Tr::kFamily, 0>(A1, B1);
    q3 = decode_coarse_fast<Tr::kFamily, 1>(A1, B1);
  } else {
    const uint32_t st = __funnelshift_l(w[plan.j1], w[plan.j0], plan.off0);
    const uint32_t k0 = (plan.lr & 2)
                            ? ((plan.lr & 1) ? vx::fitq2::fitq2_k0(3) : vx::fitq2::fitq2_k0(2))
                            : ((plan.lr & 1) ? vx::fitq2::fitq2_k0(1) : vx::fitq2::fitq2_k0(0));
    const uint32_t A = st * k0;
    q0 = decode_coarse_fast<Tr::kFamily, 0>(A, 0u);
    q1 = decode_coarse_fast<Tr::kFamily, 1>(A, 0u);
    q2 = decode_coarse_fast<Tr::kFamily, 2>(A, 0u);
    q3 = decode_coarse_fast<Tr::kFamily, 3>(A, 0u);
  }
}

// Decodes 4 consecutive weights (row `lr` in 0..15, col quad `c4` in 0..3) of a 16x16 FITQ 2.0 tile
// into a packed 4-byte uint32. When `SIGNED_S8 == true`, applies `^ 0x80808080u` for `q_max > 127`
// (`fq5`, `fq5p5`, `fq6`) and zero XOR for the 12/15 codes with `q_max <= 127` (`fq0p5..fq4p5`).
template <uint8_t CODE_U8, bool SIGNED_S8>
__device__ __forceinline__ uint32_t decode_tile_quad(const uint32_t* w, int lr, int c4) {
  using Tr = CodeTraits2<CODE_U8>;
  if constexpr (Tr::kV == 4) {
    const int t = (lr << 2) + c4;
    const uint32_t st = extract_coarse_full256<Tr::kWc, 64, Tr::kScBits, Tr::kL>(w, t);
    const int ph = t & 3;
    const uint32_t A = st * vx::fitq2::fitq2_k0(ph);
    const uint32_t B = st * vx::fitq2::fitq2_k1(ph);
    uint32_t q4 = vx::fitq2::decode_coarse_quad(Tr::kFamily, A, B, 0);
    if constexpr (Tr::kFBits > 0) {
      const uint32_t fw = vx::fitq2::extract_fine_word(w + Tr::kWc, t, Tr::kFBits);
      q4 = q4 * static_cast<uint32_t>(Tr::spec().sc) + fw * static_cast<uint32_t>(Tr::spec().delta);
    }
    if constexpr (SIGNED_S8 && Tr::kXor128) {
      q4 ^= 0x80808080u;
    }
    return q4;
  } else if constexpr (Tr::kV == 8) {
    const int t = (lr << 1) + (c4 >> 1);
    const int qi = c4 & 1;
    const uint32_t st = extract_coarse_full256<Tr::kWc, 32, Tr::kScBits, Tr::kL>(w, t);
    const int ph = t & 3;
    const uint32_t A = st * vx::fitq2::fitq2_k0(ph);
    const uint32_t B = st * vx::fitq2::fitq2_k1(ph);
    return vx::fitq2::decode_coarse_quad(Tr::kFamily, A, B, qi);
  } else {
    const int t = lr;
    const int qi = c4;
    const uint32_t st = extract_coarse_full256<Tr::kWc, 16, Tr::kScBits, Tr::kL>(w, t);
    const int ph = t & 3;
    const uint32_t A = st * vx::fitq2::fitq2_k0(ph);
    const uint32_t B = st * vx::fitq2::fitq2_k1(ph);
    return vx::fitq2::decode_coarse_quad(Tr::kFamily, A, B, qi);
  }
}

// Decodes 8 consecutive weights (half-row: `half == 0` -> cols 0..7, `half == 1` -> cols 8..15).
// Avoids duplicate coarse extraction for `V == 8` and `V == 16`!
template <uint8_t CODE_U8, bool SIGNED_S8>
__device__ __forceinline__ void decode_tile_halfrow(const uint32_t* w, int lr, int half,
                                                    uint32_t& q0, uint32_t& q1) {
  using Tr = CodeTraits2<CODE_U8>;
  if constexpr (Tr::kV == 4) {
    const int c4 = half << 1;
    q0 = decode_tile_quad<CODE_U8, SIGNED_S8>(w, lr, c4);
    q1 = decode_tile_quad<CODE_U8, SIGNED_S8>(w, lr, c4 + 1);
  } else if constexpr (Tr::kV == 8) {
    const int t = (lr << 1) + half;
    const uint32_t st = extract_coarse_full256<Tr::kWc, 32, Tr::kScBits, Tr::kL>(w, t);
    const int ph = t & 3;
    const uint32_t A = st * vx::fitq2::fitq2_k0(ph);
    const uint32_t B = st * vx::fitq2::fitq2_k1(ph);
    q0 = vx::fitq2::decode_coarse_quad(Tr::kFamily, A, B, 0);
    q1 = vx::fitq2::decode_coarse_quad(Tr::kFamily, A, B, 1);
  } else {
    const int t = lr;
    const uint32_t st = extract_coarse_full256<Tr::kWc, 16, Tr::kScBits, Tr::kL>(w, t);
    const int ph = t & 3;
    const uint32_t A = st * vx::fitq2::fitq2_k0(ph);
    const uint32_t B = st * vx::fitq2::fitq2_k1(ph);
    const int qbase = half << 1;
    q0 = vx::fitq2::decode_coarse_quad(Tr::kFamily, A, B, qbase);
    q1 = vx::fitq2::decode_coarse_quad(Tr::kFamily, A, B, qbase + 1);
  }
}

__device__ __forceinline__ int32_t dp4a_s8s8(uint32_t a, uint32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  return __dp4a(static_cast<int>(a), static_cast<int>(b), c);
#else
  int32_t acc = c;
  acc += static_cast<int32_t>(static_cast<int8_t>(a & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>(b & 0xFFu));
  acc += static_cast<int32_t>(static_cast<int8_t>((a >> 8) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((b >> 8) & 0xFFu));
  acc += static_cast<int32_t>(static_cast<int8_t>((a >> 16) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((b >> 16) & 0xFFu));
  acc += static_cast<int32_t>(static_cast<int8_t>((a >> 24) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((b >> 24) & 0xFFu));
  return acc;
#endif
}

__device__ __forceinline__ float fitq2_glu_elem(float g, float u, bool is_geglu) {
  if (is_geglu) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float inner = kSqrt2OverPi * (g + kCoeff * g * g * g);
    return (0.5f * g * (1.0f + tanhf(inner))) * u;
  }
  return (g / (1.0f + expf(-g))) * u;
}

__device__ __forceinline__ uint32_t fitq2_quant_pack4(float f0, float f1, float f2, float f3,
                                                      float inv_s_q, int32_t& loc_sum) {
  const int q0 = max(-127, min(127, static_cast<int>(rintf(__fmul_rn(f0, inv_s_q)))));
  const int q1 = max(-127, min(127, static_cast<int>(rintf(__fmul_rn(f1, inv_s_q)))));
  const int q2 = max(-127, min(127, static_cast<int>(rintf(__fmul_rn(f2, inv_s_q)))));
  const int q3 = max(-127, min(127, static_cast<int>(rintf(__fmul_rn(f3, inv_s_q)))));
  loc_sum += q0 + q1 + q2 + q3;
  return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
}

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

__device__ __forceinline__ float warp_fwht128_4reg(float (&r)[4], int lane) {
  {
    const float a0 = r[0], c0 = r[1]; r[0] = a0 + c0; r[1] = a0 - c0;
    const float a1 = r[2], c1 = r[3]; r[2] = a1 + c1; r[3] = a1 - c1;
  }
  {
    const float a0 = r[0], c0 = r[2]; r[0] = a0 + c0; r[2] = a0 - c0;
    const float a1 = r[1], c1 = r[3]; r[1] = a1 + c1; r[3] = a1 - c1;
  }
#pragma unroll
  for (int m = 1; m <= 16; m <<= 1) {
    const bool hi = (lane & m) != 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float p = __shfl_xor_sync(0xFFFFFFFFu, r[j], m);
      r[j] = hi ? (p - r[j]) : (r[j] + p);
    }
  }
  const float inv_s = __fdiv_rn(1.0f, sqrtf(128.0f));
  float mx = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    r[j] *= inv_s;
    mx = fmaxf(mx, fabsf(r[j]));
  }
  return mx;
}

__device__ __forceinline__ void warp_fwht256_8reg(float (&r)[8], int lane) {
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
  constexpr float kInv16 = 1.0f / 16.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) r[j] *= kInv16;
}

__device__ __forceinline__ void warp_fwht512_16reg(float (&r)[16], int lane) {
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
  for (int j = 0; j < 16; ++j) r[j] *= inv_s;
}

__device__ __forceinline__ void store_i8x16(int8_t* dst, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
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

__device__ __forceinline__ void store_i8x8(int8_t* dst, uint32_t w0, uint32_t w1) {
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

__device__ __forceinline__ void store_i8x4(int8_t* dst, uint32_t w0) {
  if ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u) {
    *reinterpret_cast<uint32_t*>(dst) = w0;
  } else {
    dst[0] = static_cast<int8_t>(w0 & 0xFFu);
    dst[1] = static_cast<int8_t>((w0 >> 8) & 0xFFu);
    dst[2] = static_cast<int8_t>((w0 >> 16) & 0xFFu);
    dst[3] = static_cast<int8_t>((w0 >> 24) & 0xFFu);
  }
}

__device__ __forceinline__ void write_seg_val(Fitq2OutSeg4 segs, int m, int row,
                                              float val, bool add_to_y) {
  float* base = nullptr;
  int local_row = row;
  int ldy = 0;
  if (segs.nseg <= 1 || row < segs.end_row[0]) {
    base = segs.y[0];
    local_row = row;
    ldy = segs.ldy[0];
  } else if (segs.nseg <= 2 || row < segs.end_row[1]) {
    base = segs.y[1];
    local_row = row - segs.end_row[0];
    ldy = segs.ldy[1];
  } else if (segs.nseg <= 3 || row < segs.end_row[2]) {
    base = segs.y[2];
    local_row = row - segs.end_row[1];
    ldy = segs.ldy[2];
  } else {
    base = segs.y[3];
    local_row = row - segs.end_row[2];
    ldy = segs.ldy[3];
  }
  if (!base) return;
  float* dst = base + static_cast<int64_t>(m) * ldy + local_row;
  *dst = add_to_y ? (*dst + val) : val;
}

// ============================================================================
// 1. Input Rotation (FP32) + Block-128 Dynamic INT8 Quantization (`A8`)
// ============================================================================

// Zero-SMEM single-pass fused `rot_in == 128` + Block-128 `A8` (optional SwiGLU/GeGLU).
template <bool FUSE_GLU>
__global__ void __launch_bounds__(256, 4) fitq2_rot128_blk128_a8_kernel(
    const float* __restrict__ x_or_gate, const float* __restrict__ up_opt,
    const uint32_t* __restrict__ sign_in, int R, int K, bool is_geglu,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale,
    int32_t* __restrict__ x_sum, float* __restrict__ x_wsum) {
  __shared__ double sm_ws[8];
  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 7;
  const float* xrow = x_or_gate + static_cast<int64_t>(row) * K;
  const float* urow = FUSE_GLU ? (up_opt + static_cast<int64_t>(row) * K) : nullptr;
  int8_t* drow = x_i8 + static_cast<int64_t>(row) * K;
  float* srow = x_scale + static_cast<int64_t>(row) * n_blks;
  int32_t* uout = x_sum ? (x_sum + static_cast<int64_t>(row) * n_blks) : nullptr;

  double loc_ws = 0.0;
  for (int blk = warp; blk < n_blks; blk += 8) {
    const int base = (blk << 7) + (lane << 2);
    float r[4];
    if ((reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u) {
      const float4 v = *reinterpret_cast<const float4*>(xrow + base);
      r[0] = v.x; r[1] = v.y; r[2] = v.z; r[3] = v.w;
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) r[j] = xrow[base + j];
    }
    if constexpr (FUSE_GLU) {
      float u[4];
      if ((reinterpret_cast<uintptr_t>(urow) & 15u) == 0u) {
        const float4 uv = *reinterpret_cast<const float4*>(urow + base);
        u[0] = uv.x; u[1] = uv.y; u[2] = uv.z; u[3] = uv.w;
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) u[j] = urow[base + j];
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) r[j] = fitq2_glu_elem(r[j], u[j], is_geglu);
    }
    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = base & 31;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if ((sw >> (sh + j)) & 1u) r[j] = -r[j];
    }
    float mx = warp_fwht128_4reg(r, lane);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    const float amax = fmaxf(mx, 1e-8f);
    const float inv_s = __fdiv_rn(127.0f, amax);
    const float sc = __fdiv_rn(amax, 127.0f);
    int32_t bsum = 0;
    const uint32_t p4 = fitq2_quant_pack4(r[0], r[1], r[2], r[3], inv_s, bsum);
    store_i8x4(drow + base, p4);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, o);
    if (lane == 0) {
      srow[blk] = sc;
      if (uout) uout[blk] = bsum;
      loc_ws += static_cast<double>(sc) * static_cast<double>(bsum);
    }
  }
  if (lane == 0) sm_ws[warp] = loc_ws;
  __syncthreads();
  if (tid == 0 && x_wsum) {
    double tot = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += sm_ws[w];
    x_wsum[row] = static_cast<float>(tot);
  }
}

// Zero-SMEM single-pass fused `rot_in == 256` + Block-128 `A8` (2 blocks of 128 per warp).
template <bool FUSE_GLU>
__global__ void __launch_bounds__(256, 3) fitq2_rot256_blk128_a8_kernel(
    const float* __restrict__ x_or_gate, const float* __restrict__ up_opt,
    const uint32_t* __restrict__ sign_in, int R, int K, bool is_geglu,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale,
    int32_t* __restrict__ x_sum, float* __restrict__ x_wsum) {
  __shared__ double sm_ws[8];
  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_rblks = K >> 8;
  const int n_ablks = K >> 7;
  const float* xrow = x_or_gate + static_cast<int64_t>(row) * K;
  const float* urow = FUSE_GLU ? (up_opt + static_cast<int64_t>(row) * K) : nullptr;
  int8_t* drow = x_i8 + static_cast<int64_t>(row) * K;
  float* srow = x_scale + static_cast<int64_t>(row) * n_ablks;
  int32_t* uout = x_sum ? (x_sum + static_cast<int64_t>(row) * n_ablks) : nullptr;

  double loc_ws = 0.0;
  for (int rb = warp; rb < n_rblks; rb += 8) {
    const int base = (rb << 8) + (lane << 3);
    float r[8];
    if ((reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u) {
      const float4 v0 = *reinterpret_cast<const float4*>(xrow + base);
      const float4 v1 = *reinterpret_cast<const float4*>(xrow + base + 4);
      r[0] = v0.x; r[1] = v0.y; r[2] = v0.z; r[3] = v0.w;
      r[4] = v1.x; r[5] = v1.y; r[6] = v1.z; r[7] = v1.w;
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) r[j] = xrow[base + j];
    }
    if constexpr (FUSE_GLU) {
#pragma unroll
      for (int j = 0; j < 8; ++j) r[j] = fitq2_glu_elem(r[j], urow[base + j], is_geglu);
    }
    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = base & 31;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if ((sw >> (sh + j)) & 1u) r[j] = -r[j];
    }
    warp_fwht256_8reg(r, lane);
    // Lanes 0..15 hold block (rb*2 + 0); lanes 16..31 hold block (rb*2 + 1).
    float mx = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(r[j]));
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    const float amax = fmaxf(mx, 1e-8f);
    const float inv_s = __fdiv_rn(127.0f, amax);
    const float sc = __fdiv_rn(amax, 127.0f);
    int32_t bsum = 0;
    const uint32_t w0 = fitq2_quant_pack4(r[0], r[1], r[2], r[3], inv_s, bsum);
    const uint32_t w1 = fitq2_quant_pack4(r[4], r[5], r[6], r[7], inv_s, bsum);
    store_i8x8(drow + base, w0, w1);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, o);
    const int sub = lane >> 4;
    if ((lane & 15) == 0) {
      const int ab = (rb << 1) + sub;
      srow[ab] = sc;
      if (uout) uout[ab] = bsum;
      loc_ws += static_cast<double>(sc) * static_cast<double>(bsum);
    }
  }
  // Combine sub-leaders lane 0 and lane 16 into lane 0 of each warp.
  const double peer_ws = __shfl_xor_sync(0xFFFFFFFFu, loc_ws, 16);
  if (lane == 0) sm_ws[warp] = loc_ws + peer_ws;
  __syncthreads();
  if (tid == 0 && x_wsum) {
    double tot = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += sm_ws[w];
    x_wsum[row] = static_cast<float>(tot);
  }
}

// Zero-SMEM single-pass fused `rot_in == 512` + Block-128 `A8` (4 blocks of 128 per warp, 8 lanes/block!).
template <bool FUSE_GLU>
__global__ void __launch_bounds__(256, 2) fitq2_rot512_blk128_a8_kernel(
    const float* __restrict__ x_or_gate, const float* __restrict__ up_opt,
    const uint32_t* __restrict__ sign_in, int R, int K, bool is_geglu,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale,
    int32_t* __restrict__ x_sum, float* __restrict__ x_wsum) {
  __shared__ double sm_ws[8];
  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_rblks = K >> 9;
  const int n_ablks = K >> 7;
  const float* xrow = x_or_gate + static_cast<int64_t>(row) * K;
  const float* urow = FUSE_GLU ? (up_opt + static_cast<int64_t>(row) * K) : nullptr;
  int8_t* drow = x_i8 + static_cast<int64_t>(row) * K;
  float* srow = x_scale + static_cast<int64_t>(row) * n_ablks;
  int32_t* uout = x_sum ? (x_sum + static_cast<int64_t>(row) * n_ablks) : nullptr;

  double loc_ws = 0.0;
  for (int rb = warp; rb < n_rblks; rb += 8) {
    const int base = (rb << 9) + (lane << 4);
    float r[16];
    if ((reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u) {
      const float4* p4 = reinterpret_cast<const float4*>(xrow + base);
      const float4 v0 = p4[0], v1 = p4[1], v2 = p4[2], v3 = p4[3];
      r[0] = v0.x; r[1] = v0.y; r[2] = v0.z; r[3] = v0.w;
      r[4] = v1.x; r[5] = v1.y; r[6] = v1.z; r[7] = v1.w;
      r[8] = v2.x; r[9] = v2.y; r[10] = v2.z; r[11] = v2.w;
      r[12] = v3.x; r[13] = v3.y; r[14] = v3.z; r[15] = v3.w;
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) r[j] = xrow[base + j];
    }
    if constexpr (FUSE_GLU) {
#pragma unroll
      for (int j = 0; j < 16; ++j) r[j] = fitq2_glu_elem(r[j], urow[base + j], is_geglu);
    }
    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = (lane & 1) << 4;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      if ((sw >> (sh + j)) & 1u) r[j] = -r[j];
    }
    warp_fwht512_16reg(r, lane);
    // 8 lanes per 128-element A8 block: sub = lane >> 3 in {0, 1, 2, 3}.
    float mx = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) mx = fmaxf(mx, fabsf(r[j]));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    const float amax = fmaxf(mx, 1e-8f);
    const float inv_s = __fdiv_rn(127.0f, amax);
    const float sc = __fdiv_rn(amax, 127.0f);
    int32_t bsum = 0;
    const uint32_t w0 = fitq2_quant_pack4(r[0], r[1], r[2], r[3], inv_s, bsum);
    const uint32_t w1 = fitq2_quant_pack4(r[4], r[5], r[6], r[7], inv_s, bsum);
    const uint32_t w2 = fitq2_quant_pack4(r[8], r[9], r[10], r[11], inv_s, bsum);
    const uint32_t w3 = fitq2_quant_pack4(r[12], r[13], r[14], r[15], inv_s, bsum);
    store_i8x16(drow + base, w0, w1, w2, w3);
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, o);
    const int sub = lane >> 3;
    if ((lane & 7) == 0) {
      const int ab = (rb << 2) + sub;
      srow[ab] = sc;
      if (uout) uout[ab] = bsum;
      loc_ws += static_cast<double>(sc) * static_cast<double>(bsum);
    }
  }
  loc_ws += __shfl_xor_sync(0xFFFFFFFFu, loc_ws, 8);
  loc_ws += __shfl_xor_sync(0xFFFFFFFFu, loc_ws, 16);
  if (lane == 0) sm_ws[warp] = loc_ws;
  __syncthreads();
  if (tid == 0 && x_wsum) {
    double tot = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += sm_ws[w];
    x_wsum[row] = static_cast<float>(tot);
  }
}

// Multi-CTA `rot_in == 128` + Block-128 `A8` (optional SwiGLU/GeGLU) for small R & large K (e.g. K=19968):
// Distributes K/128 blocks across up to 32 CTAs/row -> eliminates 1-CTA bottleneck (34 us -> ~3 us)!
template <bool FUSE_GLU>
__global__ void __launch_bounds__(128, 4) fitq2_rot128_blk128_a8_mcta_kernel(
    const float* FQ2_PDL_RESTRICT x_or_gate, const float* FQ2_PDL_RESTRICT up_opt,
    const uint32_t* __restrict__ sign_in, int R, int K, bool is_geglu,
    int8_t* FQ2_PDL_RESTRICT x_i8, float* FQ2_PDL_RESTRICT x_scale,
    int32_t* FQ2_PDL_RESTRICT x_sum, float* FQ2_PDL_RESTRICT x_wsum,
    double* __restrict__ rot_ws, unsigned int* __restrict__ rot_cnt) {
  __shared__ double sm_ws[4];
  __shared__ int sm_is_last;
  const int row = static_cast<int>(blockIdx.y);
  if (row >= R) {
    fq2_pdl_launch_dependents();
    return;
  }
  const int cta = static_cast<int>(blockIdx.x);
  const int n_ctas = static_cast<int>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 7;
  const int stride_w = n_ctas << 2;
  const float* xrow = x_or_gate + static_cast<int64_t>(row) * K;
  const float* urow = FUSE_GLU ? (up_opt + static_cast<int64_t>(row) * K) : nullptr;
  int8_t* drow = x_i8 + static_cast<int64_t>(row) * K;
  float* srow = x_scale + static_cast<int64_t>(row) * n_blks;
  int32_t* uout = x_sum ? (x_sum + static_cast<int64_t>(row) * n_blks) : nullptr;
  const bool x_a16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
  const bool u_a16 = FUSE_GLU && ((reinterpret_cast<uintptr_t>(urow) & 15u) == 0u);

  if (sign_in && lane == 0) {
    const int blk0 = (cta << 2) + warp;
    if (blk0 < n_blks) fq2_prefetch_l1(sign_in + (blk0 << 2));
  }
  fq2_pdl_wait();

  double loc_ws = 0.0;
  for (int blk = (cta << 2) + warp; blk < n_blks; blk += stride_w) {
    const int base = (blk << 7) + (lane << 2);
    float r[4];
    if (x_a16) {
      const float4 v = *reinterpret_cast<const float4*>(xrow + base);
      r[0] = v.x; r[1] = v.y; r[2] = v.z; r[3] = v.w;
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) r[j] = xrow[base + j];
    }
    if constexpr (FUSE_GLU) {
      float u[4];
      if (u_a16) {
        const float4 uv = *reinterpret_cast<const float4*>(urow + base);
        u[0] = uv.x; u[1] = uv.y; u[2] = uv.z; u[3] = uv.w;
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) u[j] = urow[base + j];
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) r[j] = fitq2_glu_elem(r[j], u[j], is_geglu);
    }
    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = base & 31;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if ((sw >> (sh + j)) & 1u) r[j] = -r[j];
    }
    float mx = warp_fwht128_4reg(r, lane);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    const float amax = fmaxf(mx, 1e-8f);
    const float inv_s = __fdiv_rn(127.0f, amax);
    const float sc = __fdiv_rn(amax, 127.0f);
    int32_t bsum = 0;
    const uint32_t p4 = fitq2_quant_pack4(r[0], r[1], r[2], r[3], inv_s, bsum);
    store_i8x4(drow + base, p4);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, o);
    if (lane == 0) {
      srow[blk] = sc;
      if (uout) uout[blk] = bsum;
      loc_ws += static_cast<double>(sc) * static_cast<double>(bsum);
    }
  }

  if (!x_wsum) {
    fq2_pdl_launch_dependents();
    return;
  }
  fq2_pdl_launch_dependents();
  if (lane == 0) sm_ws[warp] = loc_ws;
  __syncthreads();
  if (tid == 0) {
    const double cta_ws = sm_ws[0] + sm_ws[1] + sm_ws[2] + sm_ws[3];
    if (n_ctas == 1) {
      x_wsum[row] = static_cast<float>(cta_ws);
      sm_is_last = 0;
    } else {
      rot_ws[row * 32 + cta] = cta_ws;
      __threadfence();
      const unsigned int done = atomicInc(rot_cnt + row, static_cast<unsigned int>(n_ctas - 1));
      sm_is_last = (done == static_cast<unsigned int>(n_ctas - 1)) ? 1 : 0;
    }
  }
  __syncthreads();
  if (sm_is_last && tid == 0) {
    double tot = 0.0;
    for (int c = 0; c < n_ctas; ++c) tot += rot_ws[row * 32 + c];
    x_wsum[row] = static_cast<float>(tot);
  }
}

template <int NTHREADS>
__device__ __forceinline__ float fitq2_cta_sum_f32(float v, float* sm, int tid) {
  constexpr int kW = NTHREADS >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  if ((tid & 31) == 0) sm[tid >> 5] = v;
  __syncthreads();
  if (tid < 32) {
    float s = (tid < kW) ? sm[tid] : 0.0f;
#pragma unroll
    for (int o = (kW >> 1); o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    if (tid == 0) sm[0] = s;
  }
  __syncthreads();
  return sm[0];
}

template <int NTHREADS>
__device__ __forceinline__ double fitq2_cta_sum_f64(double v, double* sm, int tid) {
  constexpr int kW = NTHREADS >> 5;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) sm[warp] = v;
  __syncthreads();
  if (tid < 32) {
    double tot = (tid < kW) ? sm[tid] : 0.0;
#pragma unroll
    for (int o = (kW >> 1); o > 0; o >>= 1) {
      tot += __shfl_xor_sync(0xFFFFFFFFu, tot, o);
    }
    return (tid == 0) ? tot : 0.0;
  }
  return 0.0;
}

// Helper: quantizes one warp's rotated registers into Block-128 `A8` and returns lane-0 weighted sum contribution.
template <int ROT_B>
__device__ __forceinline__ double fitq2_warp_rot_quant_blk128(
    float* r, const uint32_t* __restrict__ sign_in, int base, int rb, int lane,
    int8_t* __restrict__ drow, float* __restrict__ srow, int32_t* __restrict__ uout) {
  if constexpr (ROT_B == 128) {
    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = base & 31;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if ((sw >> (sh + j)) & 1u) r[j] = -r[j];
    }
    float mx = warp_fwht128_4reg(reinterpret_cast<float (&)[4]>(*r), lane);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    const float amax = fmaxf(mx, 1e-8f);
    const float inv_s = __fdiv_rn(127.0f, amax);
    const float sc = __fdiv_rn(amax, 127.0f);
    int32_t bsum = 0;
    const uint32_t p4 = fitq2_quant_pack4(r[0], r[1], r[2], r[3], inv_s, bsum);
    store_i8x4(drow + base, p4);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, o);
    if (lane == 0) {
      srow[rb] = sc;
      if (uout) uout[rb] = bsum;
      return static_cast<double>(sc) * static_cast<double>(bsum);
    }
    return 0.0;
  } else if constexpr (ROT_B == 256) {
    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = base & 31;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if ((sw >> (sh + j)) & 1u) r[j] = -r[j];
    }
    warp_fwht256_8reg(reinterpret_cast<float (&)[8]>(*r), lane);
    float mx = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(r[j]));
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    const float amax = fmaxf(mx, 1e-8f);
    const float inv_s = __fdiv_rn(127.0f, amax);
    const float sc = __fdiv_rn(amax, 127.0f);
    int32_t bsum = 0;
    const uint32_t w0 = fitq2_quant_pack4(r[0], r[1], r[2], r[3], inv_s, bsum);
    const uint32_t w1 = fitq2_quant_pack4(r[4], r[5], r[6], r[7], inv_s, bsum);
    store_i8x8(drow + base, w0, w1);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, o);
    double ws = 0.0;
    const int sub = lane >> 4;
    if ((lane & 15) == 0) {
      const int ab = (rb << 1) + sub;
      srow[ab] = sc;
      if (uout) uout[ab] = bsum;
      ws = static_cast<double>(sc) * static_cast<double>(bsum);
    }
    ws += __shfl_xor_sync(0xFFFFFFFFu, ws, 16);
    return (lane == 0) ? ws : 0.0;
  } else {
    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = (lane & 1) << 4;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      if ((sw >> (sh + j)) & 1u) r[j] = -r[j];
    }
    warp_fwht512_16reg(reinterpret_cast<float (&)[16]>(*r), lane);
    float mx = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) mx = fmaxf(mx, fabsf(r[j]));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    const float amax = fmaxf(mx, 1e-8f);
    const float inv_s = __fdiv_rn(127.0f, amax);
    const float sc = __fdiv_rn(amax, 127.0f);
    int32_t bsum = 0;
    const uint32_t w0 = fitq2_quant_pack4(r[0], r[1], r[2], r[3], inv_s, bsum);
    const uint32_t w1 = fitq2_quant_pack4(r[4], r[5], r[6], r[7], inv_s, bsum);
    const uint32_t w2 = fitq2_quant_pack4(r[8], r[9], r[10], r[11], inv_s, bsum);
    const uint32_t w3 = fitq2_quant_pack4(r[12], r[13], r[14], r[15], inv_s, bsum);
    store_i8x16(drow + base, w0, w1, w2, w3);
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, o);
    double ws = 0.0;
    const int sub = lane >> 3;
    if ((lane & 7) == 0) {
      const int ab = (rb << 2) + sub;
      srow[ab] = sc;
      if (uout) uout[ab] = bsum;
      ws = static_cast<double>(sc) * static_cast<double>(bsum);
    }
    ws += __shfl_xor_sync(0xFFFFFFFFu, ws, 8);
    ws += __shfl_xor_sync(0xFFFFFFFFu, ws, 16);
    return (lane == 0) ? ws : 0.0;
  }
}

// Fused RMSNorm + `R_in` (128|256|512) + Block-128 `A8` (zero DRAM round-trip, K <= 8192).
template <int ROT_B, int NTHREADS, int MAX_P>
__global__ void __launch_bounds__(NTHREADS, (NTHREADS <= 512) ? 2 : 1) fitq2_rmsnorm_rot_blk128_a8_kernel(
    const float* FQ2_PDL_RESTRICT x, const float* __restrict__ norm_w, float rms_eps, bool add_unit_offset,
    const uint32_t* __restrict__ sign_in, int R, int K,
    int8_t* FQ2_PDL_RESTRICT x_i8, float* FQ2_PDL_RESTRICT x_scale,
    int32_t* FQ2_PDL_RESTRICT x_sum, float* FQ2_PDL_RESTRICT x_wsum,
    float* FQ2_PDL_RESTRICT x_norm_out) {
  constexpr int kW = NTHREADS >> 5;
  constexpr int kE = ROT_B >> 5;
  __shared__ float sm_red[kW];
  __shared__ double sm_ws[kW];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) {
    fq2_pdl_launch_dependents();
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_rblks = K / ROT_B;
  const int n_ablks = K >> 7;

  const float* xrow = x + static_cast<int64_t>(row) * K;
  float* nrow = x_norm_out ? (x_norm_out + static_cast<int64_t>(row) * K) : nullptr;
  int8_t* drow = x_i8 + static_cast<int64_t>(row) * K;
  float* srow = x_scale + static_cast<int64_t>(row) * n_ablks;
  int32_t* uout = x_sum ? (x_sum + static_cast<int64_t>(row) * n_ablks) : nullptr;

  // Prefetch read-only norm weights + sign mask into L1 BEFORE `fq2_pdl_wait()` (0 extra regs!).
#pragma unroll
  for (int p = 0; p < MAX_P; ++p) {
    const int rb = warp + p * kW;
    if (rb < n_rblks) {
      const int base = rb * ROT_B + lane * kE;
      if (norm_w) fq2_prefetch_l1(norm_w + base);
      if (sign_in && lane == 0) fq2_prefetch_l1(sign_in + (base >> 5));
    }
  }
  fq2_pdl_wait();

  float r[MAX_P][kE];
  float loc_sq = 0.0f;
#pragma unroll
  for (int p = 0; p < MAX_P; ++p) {
    const int rb = warp + p * kW;
    if (rb < n_rblks) {
      const int base = rb * ROT_B + lane * kE;
      if ((reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u) {
        const float4* p4 = reinterpret_cast<const float4*>(xrow + base);
#pragma unroll
        for (int q = 0; q < kE / 4; ++q) {
          const float4 v = __ldg(p4 + q);
          r[p][q * 4 + 0] = v.x; r[p][q * 4 + 1] = v.y;
          r[p][q * 4 + 2] = v.z; r[p][q * 4 + 3] = v.w;
        }
      } else {
#pragma unroll
        for (int j = 0; j < kE; ++j) r[p][j] = __ldg(xrow + base + j);
      }
#pragma unroll
      for (int j = 0; j < kE; ++j) loc_sq = __fmaf_rn(r[p][j], r[p][j], loc_sq);
    }
  }

  const float tot_sq = fitq2_cta_sum_f32<NTHREADS>(loc_sq, sm_red, tid);
  const float inv_rms = rsqrtf(tot_sq / static_cast<float>(K) + rms_eps);

  double loc_ws = 0.0;
#pragma unroll
  for (int p = 0; p < MAX_P; ++p) {
    const int rb = warp + p * kW;
    if (rb < n_rblks) {
      const int base = rb * ROT_B + lane * kE;
      if (norm_w) {
#pragma unroll
        for (int j = 0; j < kE; ++j) {
          const float rw = __ldg(norm_w + base + j);
          r[p][j] *= inv_rms * (add_unit_offset ? (1.0f + rw) : rw);
        }
      } else {
#pragma unroll
        for (int j = 0; j < kE; ++j) r[p][j] *= inv_rms;
      }
      if (nrow) {
#pragma unroll
        for (int j = 0; j < kE; ++j) nrow[base + j] = r[p][j];
      }
      loc_ws += fitq2_warp_rot_quant_blk128<ROT_B>(r[p], sign_in, base, rb, lane, drow, srow, uout);
    }
  }
  fq2_pdl_launch_dependents();
  const double tot_ws = fitq2_cta_sum_f64<NTHREADS>(loc_ws, sm_ws, tid);
  if (tid == 0 && x_wsum) x_wsum[row] = static_cast<float>(tot_ws);
}

// Fused Post-Sublayer RMSNorm + Residual + Optional layer_scalar + Next Pre-RMSNorm + `R_in` + Block-128 `A8`.
template <int ROT_B, int NTHREADS, int MAX_P>
__global__ void __launch_bounds__(NTHREADS, (NTHREADS <= 512) ? 2 : 1) fitq2_postnorm_res_rmsnorm_rot_blk128_a8_kernel(
    float* FQ2_PDL_RESTRICT x_res, const float* FQ2_PDL_RESTRICT proj_a, const float* FQ2_PDL_RESTRICT proj_b,
    const float* __restrict__ post_norm_w, const float* __restrict__ layer_scalar_ptr, float post_eps,
    const float* __restrict__ next_norm_w, float next_eps, bool add_unit_offset,
    const uint32_t* __restrict__ sign_in, int R, int K,
    int8_t* FQ2_PDL_RESTRICT x_i8, float* FQ2_PDL_RESTRICT x_scale,
    int32_t* FQ2_PDL_RESTRICT x_sum, float* FQ2_PDL_RESTRICT x_wsum) {
  constexpr int kW = NTHREADS >> 5;
  constexpr int kE = ROT_B >> 5;
  __shared__ float sm_red[kW];
  __shared__ double sm_ws[kW];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) {
    fq2_pdl_launch_dependents();
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_rblks = K / ROT_B;
  const int n_ablks = K >> 7;

  float* xrow = x_res + static_cast<int64_t>(row) * K;
  const float* arow = proj_a + static_cast<int64_t>(row) * K;
  const float* brow = proj_b ? (proj_b + static_cast<int64_t>(row) * K) : nullptr;
  const float l_scale = layer_scalar_ptr ? __ldg(layer_scalar_ptr) : 1.0f;
  int8_t* drow = x_i8 + static_cast<int64_t>(row) * K;
  float* srow = x_scale + static_cast<int64_t>(row) * n_ablks;
  int32_t* uout = x_sum ? (x_sum + static_cast<int64_t>(row) * n_ablks) : nullptr;

  const bool x_a16 = (reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u;
  constexpr bool kRegCacheAll = (ROT_B == 128 && MAX_P <= 2);

  // Pre-load read-only norm weights BEFORE `fq2_pdl_wait()` (hides ~54 KB cold HBM3 norm weights
  // behind preceding GEMV/WGMMA!). For `ROT_B==128 && MAX_P<=2`, keep weights & `x_res` in
  // registers (`<= 56` regs -> 0 B spills) so Pass 2 & Pass 3 issue ZERO global reads!
  float4 pw_reg[kRegCacheAll ? MAX_P : 1];
  float4 nw_reg[kRegCacheAll ? MAX_P : 1];
  float4 xv_reg[kRegCacheAll ? MAX_P : 1];
  if constexpr (!kRegCacheAll) {
    (void)pw_reg;
    (void)nw_reg;
    (void)xv_reg;
  }

  if constexpr (kRegCacheAll) {
    const bool pw_a16 = post_norm_w && ((reinterpret_cast<uintptr_t>(post_norm_w) & 15u) == 0u);
    const bool nw_a16 = next_norm_w && ((reinterpret_cast<uintptr_t>(next_norm_w) & 15u) == 0u);
#pragma unroll
    for (int p = 0; p < MAX_P; ++p) {
      const int rb = warp + p * kW;
      if (rb < n_rblks) {
        const int base = rb * ROT_B + lane * kE;
        if (post_norm_w) {
          pw_reg[p] = pw_a16
                          ? __ldg(reinterpret_cast<const float4*>(post_norm_w + base))
                          : make_float4(__ldg(post_norm_w + base + 0), __ldg(post_norm_w + base + 1),
                                        __ldg(post_norm_w + base + 2), __ldg(post_norm_w + base + 3));
        }
        if (next_norm_w) {
          nw_reg[p] = nw_a16
                          ? __ldg(reinterpret_cast<const float4*>(next_norm_w + base))
                          : make_float4(__ldg(next_norm_w + base + 0), __ldg(next_norm_w + base + 1),
                                        __ldg(next_norm_w + base + 2), __ldg(next_norm_w + base + 3));
        }
        if (sign_in && lane == 0) fq2_prefetch_l1(sign_in + (base >> 5));
      }
    }
  } else {
#pragma unroll
    for (int p = 0; p < MAX_P; ++p) {
      const int rb = warp + p * kW;
      if (rb < n_rblks) {
        const int base = rb * ROT_B + lane * kE;
        if (post_norm_w) fq2_prefetch_l1(post_norm_w + base);
        if (next_norm_w) fq2_prefetch_l1(next_norm_w + base);
        if (sign_in && lane == 0) fq2_prefetch_l1(sign_in + (base >> 5));
      }
    }
  }

  fq2_pdl_wait();

  float pv[MAX_P][kE];
  float loc_sq_p = 0.0f;
#pragma unroll
  for (int p = 0; p < MAX_P; ++p) {
    const int rb = warp + p * kW;
    if (rb < n_rblks) {
      const int base = rb * ROT_B + lane * kE;
      if (!brow && (reinterpret_cast<uintptr_t>(arow) & 15u) == 0u) {
        const float4* a4 = reinterpret_cast<const float4*>(arow + base);
#pragma unroll
        for (int q = 0; q < kE / 4; ++q) {
          const float4 v = __ldg(a4 + q);
          pv[p][q * 4 + 0] = v.x; pv[p][q * 4 + 1] = v.y;
          pv[p][q * 4 + 2] = v.z; pv[p][q * 4 + 3] = v.w;
        }
      } else {
#pragma unroll
        for (int j = 0; j < kE; ++j) pv[p][j] = __ldg(arow + base + j) + (brow ? brow[base + j] : 0.0f);
      }
      // Overlap `x_res` L2/HBM3 load right alongside `proj_a` in Pass 1 (2x MLP, 0 reads in Pass 2!).
      if constexpr (kRegCacheAll) {
        xv_reg[p] = x_a16
                        ? *reinterpret_cast<const float4*>(xrow + base)
                        : make_float4(xrow[base + 0], xrow[base + 1], xrow[base + 2], xrow[base + 3]);
      }
      if (post_norm_w) {
#pragma unroll
        for (int j = 0; j < kE; ++j) loc_sq_p = __fmaf_rn(pv[p][j], pv[p][j], loc_sq_p);
      }
    }
  }
  float inv_p = 1.0f;
  if (post_norm_w) {
    const float tot_sq_p = fitq2_cta_sum_f32<NTHREADS>(loc_sq_p, sm_red, tid);
    inv_p = rsqrtf(tot_sq_p / static_cast<float>(K) + post_eps);
  }

  float loc_sq_x = 0.0f;
#pragma unroll
  for (int p = 0; p < MAX_P; ++p) {
    const int rb = warp + p * kW;
    if (rb < n_rblks) {
      const int base = rb * ROT_B + lane * kE;
      if constexpr (kRegCacheAll) {
        const float4 xv = xv_reg[p];
        if (post_norm_w) {
          const float4 rv = pw_reg[p];
          const float w0 = add_unit_offset ? (1.0f + rv.x) : rv.x;
          const float w1 = add_unit_offset ? (1.0f + rv.y) : rv.y;
          const float w2 = add_unit_offset ? (1.0f + rv.z) : rv.z;
          const float w3 = add_unit_offset ? (1.0f + rv.w) : rv.w;
          pv[p][0] = (xv.x + pv[p][0] * (inv_p * w0)) * l_scale;
          pv[p][1] = (xv.y + pv[p][1] * (inv_p * w1)) * l_scale;
          pv[p][2] = (xv.z + pv[p][2] * (inv_p * w2)) * l_scale;
          pv[p][3] = (xv.w + pv[p][3] * (inv_p * w3)) * l_scale;
        } else {
          pv[p][0] = (xv.x + pv[p][0]) * l_scale;
          pv[p][1] = (xv.y + pv[p][1]) * l_scale;
          pv[p][2] = (xv.z + pv[p][2]) * l_scale;
          pv[p][3] = (xv.w + pv[p][3]) * l_scale;
        }
      } else {
        float xv[kE];
        if (x_a16) {
          const float4* x4 = reinterpret_cast<const float4*>(xrow + base);
#pragma unroll
          for (int q = 0; q < kE / 4; ++q) {
            const float4 v = x4[q];
            xv[q * 4 + 0] = v.x; xv[q * 4 + 1] = v.y;
            xv[q * 4 + 2] = v.z; xv[q * 4 + 3] = v.w;
          }
        } else {
#pragma unroll
          for (int j = 0; j < kE; ++j) xv[j] = xrow[base + j];
        }
        if (post_norm_w) {
          if ((reinterpret_cast<uintptr_t>(post_norm_w) & 15u) == 0u) {
            const float4* pw4 = reinterpret_cast<const float4*>(post_norm_w + base);
#pragma unroll
            for (int q = 0; q < kE / 4; ++q) {
              const float4 rv = __ldg(pw4 + q);
              const float w0 = add_unit_offset ? (1.0f + rv.x) : rv.x;
              const float w1 = add_unit_offset ? (1.0f + rv.y) : rv.y;
              const float w2 = add_unit_offset ? (1.0f + rv.z) : rv.z;
              const float w3 = add_unit_offset ? (1.0f + rv.w) : rv.w;
              pv[p][q * 4 + 0] = (xv[q * 4 + 0] + pv[p][q * 4 + 0] * (inv_p * w0)) * l_scale;
              pv[p][q * 4 + 1] = (xv[q * 4 + 1] + pv[p][q * 4 + 1] * (inv_p * w1)) * l_scale;
              pv[p][q * 4 + 2] = (xv[q * 4 + 2] + pv[p][q * 4 + 2] * (inv_p * w2)) * l_scale;
              pv[p][q * 4 + 3] = (xv[q * 4 + 3] + pv[p][q * 4 + 3] * (inv_p * w3)) * l_scale;
            }
          } else {
#pragma unroll
            for (int j = 0; j < kE; ++j) {
              const float rw = __ldg(post_norm_w + base + j);
              const float nw = add_unit_offset ? (1.0f + rw) : rw;
              pv[p][j] = (xv[j] + pv[p][j] * (inv_p * nw)) * l_scale;
            }
          }
        } else {
#pragma unroll
          for (int j = 0; j < kE; ++j) pv[p][j] = (xv[j] + pv[p][j]) * l_scale;
        }
      }
      if (x_a16) {
        float4* x4 = reinterpret_cast<float4*>(xrow + base);
#pragma unroll
        for (int q = 0; q < kE / 4; ++q) {
          x4[q] = make_float4(pv[p][q * 4 + 0], pv[p][q * 4 + 1], pv[p][q * 4 + 2], pv[p][q * 4 + 3]);
        }
      } else {
#pragma unroll
        for (int j = 0; j < kE; ++j) xrow[base + j] = pv[p][j];
      }
#pragma unroll
      for (int j = 0; j < kE; ++j) loc_sq_x = __fmaf_rn(pv[p][j], pv[p][j], loc_sq_x);
    }
  }
  const float tot_sq_x = fitq2_cta_sum_f32<NTHREADS>(loc_sq_x, sm_red, tid);
  const float inv_rms = rsqrtf(tot_sq_x / static_cast<float>(K) + next_eps);

  double loc_ws = 0.0;
#pragma unroll
  for (int p = 0; p < MAX_P; ++p) {
    const int rb = warp + p * kW;
    if (rb < n_rblks) {
      const int base = rb * ROT_B + lane * kE;
      if (next_norm_w) {
        if constexpr (kRegCacheAll) {
          const float4 rv = nw_reg[p];
          pv[p][0] *= inv_rms * (add_unit_offset ? (1.0f + rv.x) : rv.x);
          pv[p][1] *= inv_rms * (add_unit_offset ? (1.0f + rv.y) : rv.y);
          pv[p][2] *= inv_rms * (add_unit_offset ? (1.0f + rv.z) : rv.z);
          pv[p][3] *= inv_rms * (add_unit_offset ? (1.0f + rv.w) : rv.w);
        } else if ((reinterpret_cast<uintptr_t>(next_norm_w) & 15u) == 0u) {
          const float4* nw4 = reinterpret_cast<const float4*>(next_norm_w + base);
#pragma unroll
          for (int q = 0; q < kE / 4; ++q) {
            const float4 rv = __ldg(nw4 + q);
            pv[p][q * 4 + 0] *= inv_rms * (add_unit_offset ? (1.0f + rv.x) : rv.x);
            pv[p][q * 4 + 1] *= inv_rms * (add_unit_offset ? (1.0f + rv.y) : rv.y);
            pv[p][q * 4 + 2] *= inv_rms * (add_unit_offset ? (1.0f + rv.z) : rv.z);
            pv[p][q * 4 + 3] *= inv_rms * (add_unit_offset ? (1.0f + rv.w) : rv.w);
          }
        } else {
#pragma unroll
          for (int j = 0; j < kE; ++j) {
            const float rw = __ldg(next_norm_w + base + j);
            pv[p][j] *= inv_rms * (add_unit_offset ? (1.0f + rw) : rw);
          }
        }
      } else {
#pragma unroll
        for (int j = 0; j < kE; ++j) pv[p][j] *= inv_rms;
      }
      loc_ws += fitq2_warp_rot_quant_blk128<ROT_B>(pv[p], sign_in, base, rb, lane, drow, srow, uout);
    }
  }
  // Signal dependent GEMV early so it starts launching + fetching cold weights during CTA f64 reduction!
  fq2_pdl_launch_dependents();
  const double tot_ws = fitq2_cta_sum_f64<NTHREADS>(loc_ws, sm_ws, tid);
  if (tid == 0 && x_wsum) x_wsum[row] = static_cast<float>(tot_ws);
}

// Fused Sigmoid Gate + `R_in` (128|256|512) + Block-128 `A8`.
template <int ROT_B, int NTHREADS>
__global__ void __launch_bounds__(NTHREADS, (NTHREADS <= 512) ? 2 : 1) fitq2_sigmoid_gate_rot_blk128_a8_kernel(
    const float* __restrict__ x, const float* __restrict__ gate,
    const uint32_t* __restrict__ sign_in, int R, int K,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale,
    int32_t* __restrict__ x_sum, float* __restrict__ x_wsum) {
  constexpr int kW = NTHREADS >> 5;
  constexpr int kE = ROT_B >> 5;
  __shared__ double sm_ws[kW];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_rblks = K / ROT_B;
  const int n_ablks = K >> 7;
  const float* xrow = x + static_cast<int64_t>(row) * K;
  const float* grow = gate + static_cast<int64_t>(row) * K;
  int8_t* drow = x_i8 + static_cast<int64_t>(row) * K;
  float* srow = x_scale + static_cast<int64_t>(row) * n_ablks;
  int32_t* uout = x_sum ? (x_sum + static_cast<int64_t>(row) * n_ablks) : nullptr;

  double loc_ws = 0.0;
  for (int rb = warp; rb < n_rblks; rb += kW) {
    const int base = rb * ROT_B + lane * kE;
    float r[kE];
#pragma unroll
    for (int j = 0; j < kE; ++j) {
      r[j] = __ldg(xrow + base + j) / (1.0f + expf(-__ldg(grow + base + j)));
    }
    loc_ws += fitq2_warp_rot_quant_blk128<ROT_B>(r, sign_in, base, rb, lane, drow, srow, uout);
  }
  const double tot_ws = fitq2_cta_sum_f64<NTHREADS>(loc_ws, sm_ws, tid);
  if (tid == 0 && x_wsum) x_wsum[row] = static_cast<float>(tot_ws);
}

// Fused Split-KV FlashAttention Combine (up to 64 splits!) + Optional Sigmoid Gate + `R_in` (128|256|512) + Block-128 `A8`.
template <int ROT_B, int NTHREADS>
__global__ void __launch_bounds__(NTHREADS, (NTHREADS <= 512) ? 2 : 1) fitq2_flash_combine_rot_blk128_a8_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_m, const float* __restrict__ part_l,
    int n_splits, int n_head, int head_dim, const float* __restrict__ gate, const uint32_t* __restrict__ sign_in,
    int R, int K,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale,
    int32_t* __restrict__ x_sum, float* __restrict__ x_wsum) {
  constexpr int kW = NTHREADS >> 5;
  constexpr int kE = ROT_B >> 5;
  __shared__ float sm_w[64][64];
  __shared__ uint64_t sm_mask[64];
  __shared__ double sm_ws[kW];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_rblks = K / ROT_B;
  const int n_ablks = K >> 7;

  // Warp-parallel split-softmax reduction across up to 64 splits (skips inactive splits via 64-bit bitmask!).
  for (int h = warp; h < n_head; h += kW) {
    const size_t ml_base = static_cast<size_t>(row * n_head + h) * static_cast<size_t>(n_splits);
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
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      g_max = fmaxf(g_max, __shfl_xor_sync(0xFFFFFFFFu, g_max, o));
    }
    const float w0 = (pl0 > 0.0f) ? __expf(pm0 - g_max) : 0.0f;
    const float w1 = (pl1 > 0.0f) ? __expf(pm1 - g_max) : 0.0f;
    float g_sum = pl0 * w0 + pl1 * w1;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      g_sum += __shfl_xor_sync(0xFFFFFFFFu, g_sum, o);
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    const float nw0 = w0 * inv_sum;
    const float nw1 = w1 * inv_sum;
    if (lane < n_splits) sm_w[h][lane] = nw0;
    if (lane + 32 < n_splits) sm_w[h][lane + 32] = nw1;
    const uint32_t m_lo = __ballot_sync(0xFFFFFFFFu, nw0 != 0.0f);
    const uint32_t m_hi = __ballot_sync(0xFFFFFFFFu, nw1 != 0.0f);
    if (lane == 0) {
      sm_mask[h] = static_cast<uint64_t>(m_lo) | (static_cast<uint64_t>(m_hi) << 32);
    }
  }
  __syncthreads();

  int8_t* drow = x_i8 + static_cast<int64_t>(row) * K;
  float* srow = x_scale + static_cast<int64_t>(row) * n_ablks;
  int32_t* uout = x_sum ? (x_sum + static_cast<int64_t>(row) * n_ablks) : nullptr;

  double loc_ws = 0.0;
  for (int rb = warp; rb < n_rblks; rb += kW) {
    const int base = rb * ROT_B + lane * kE;
    const int h = base / head_dim;
    const int d_off = base - h * head_dim;
    const size_t ml_base = static_cast<size_t>(row * n_head + h) * static_cast<size_t>(n_splits);
    float r[kE];
#pragma unroll
    for (int j = 0; j < kE; ++j) r[j] = 0.0f;
    uint64_t act = sm_mask[h];
    while (act != 0ull) {
      const int sp = __ffsll(static_cast<long long>(act)) - 1;
      act &= (act - 1ull);
      const float w = sm_w[h][sp];
      const float4* po4 = reinterpret_cast<const float4*>(
          part_o + (ml_base + static_cast<size_t>(sp)) * static_cast<size_t>(head_dim) + d_off);
#pragma unroll
      for (int q = 0; q < kE / 4; ++q) {
        const float4 v = __ldg(po4 + q);
        r[q * 4 + 0] = __fmaf_rn(v.x, w, r[q * 4 + 0]);
        r[q * 4 + 1] = __fmaf_rn(v.y, w, r[q * 4 + 1]);
        r[q * 4 + 2] = __fmaf_rn(v.z, w, r[q * 4 + 2]);
        r[q * 4 + 3] = __fmaf_rn(v.w, w, r[q * 4 + 3]);
      }
    }
    if (gate) {
      const float4* g4 = reinterpret_cast<const float4*>(gate + static_cast<int64_t>(row) * K + base);
#pragma unroll
      for (int q = 0; q < kE / 4; ++q) {
        const float4 gv = __ldg(g4 + q);
        r[q * 4 + 0] /= (1.0f + __expf(-gv.x));
        r[q * 4 + 1] /= (1.0f + __expf(-gv.y));
        r[q * 4 + 2] /= (1.0f + __expf(-gv.z));
        r[q * 4 + 3] /= (1.0f + __expf(-gv.w));
      }
    }
    loc_ws += fitq2_warp_rot_quant_blk128<ROT_B>(r, sign_in, base, rb, lane, drow, srow, uout);
  }
  const double tot_ws = fitq2_cta_sum_f64<NTHREADS>(loc_ws, sm_ws, tid);
  if (tid == 0 && x_wsum) x_wsum[row] = static_cast<float>(tot_ws);
}


// Multi-CTA Fused Split-KV FlashAttention Combine + Sigmoid Gate + R_in=128 + Block-128 A8 for R <= 4!
// Spreads heads across up to 32 CTAs (4 warps/CTA = 4 heads/CTA -> 13 CTAs for 52 heads) instead of 1 CTA!
__global__ void __launch_bounds__(128, 4) fitq2_flash_combine_rot128_mcta_kernel(
    const float* FQ2_PDL_RESTRICT part_o, const float* FQ2_PDL_RESTRICT part_m, const float* FQ2_PDL_RESTRICT part_l,
    int n_splits, int n_head, int head_dim, const float* FQ2_PDL_RESTRICT gate, const uint32_t* __restrict__ sign_in,
    int R, int K,
    int8_t* FQ2_PDL_RESTRICT x_i8, float* FQ2_PDL_RESTRICT x_scale,
    int32_t* FQ2_PDL_RESTRICT x_sum, float* FQ2_PDL_RESTRICT x_wsum,
    double* __restrict__ rot_ws, unsigned int* __restrict__ rot_cnt) {
  __shared__ float sm_w[4][64];
  __shared__ double sm_ws[4];
  __shared__ int sm_is_last;

  const int cta = static_cast<int>(blockIdx.x);
  const int n_ctas = static_cast<int>(gridDim.x);
  const int row = static_cast<int>(blockIdx.y);
  if (row >= R) {
    fq2_pdl_launch_dependents();
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_rblks = K >> 7;

  int8_t* drow = x_i8 + static_cast<int64_t>(row) * K;
  float* srow = x_scale + static_cast<int64_t>(row) * n_rblks;
  int32_t* uout = x_sum ? (x_sum + static_cast<int64_t>(row) * n_rblks) : nullptr;

  if (sign_in && lane == 0) {
    const int rb0 = cta * 4 + warp;
    if (rb0 < n_rblks) fq2_prefetch_l1(sign_in + (rb0 << 2));
  }
  fq2_pdl_wait();

  double loc_ws = 0.0;
  for (int rb = cta * 4 + warp; rb < n_rblks; rb += n_ctas * 4) {
    const int base = (rb << 7) + (lane << 2);
    const int h = base / head_dim;
    const int d_off = base - h * head_dim;
    const size_t ml_base = static_cast<size_t>(row * n_head + h) * static_cast<size_t>(n_splits);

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
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) g_max = fmaxf(g_max, __shfl_xor_sync(0xFFFFFFFFu, g_max, o));
    const float w0 = (pl0 > 0.0f) ? __expf(pm0 - g_max) : 0.0f;
    const float w1 = (pl1 > 0.0f) ? __expf(pm1 - g_max) : 0.0f;
    float g_sum = pl0 * w0 + pl1 * w1;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) g_sum += __shfl_xor_sync(0xFFFFFFFFu, g_sum, o);
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    const float nw0 = w0 * inv_sum;
    const float nw1 = w1 * inv_sum;
    if (lane < n_splits) sm_w[warp][lane] = nw0;
    if (lane + 32 < n_splits) sm_w[warp][lane + 32] = nw1;
    const uint32_t m_lo = __ballot_sync(0xFFFFFFFFu, nw0 != 0.0f);
    const uint32_t m_hi = __ballot_sync(0xFFFFFFFFu, nw1 != 0.0f);
    uint64_t act = static_cast<uint64_t>(m_lo) | (static_cast<uint64_t>(m_hi) << 32);
    __syncwarp();

    float r[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    while (act != 0ull) {
      const int sp = __ffsll(static_cast<long long>(act)) - 1;
      act &= (act - 1ull);
      const float w = sm_w[warp][sp];
      const float4 v = __ldg(reinterpret_cast<const float4*>(
          part_o + (ml_base + static_cast<size_t>(sp)) * static_cast<size_t>(head_dim) + d_off));
      r[0] = __fmaf_rn(v.x, w, r[0]);
      r[1] = __fmaf_rn(v.y, w, r[1]);
      r[2] = __fmaf_rn(v.z, w, r[2]);
      r[3] = __fmaf_rn(v.w, w, r[3]);
    }
    if (gate) {
      const float4 gv = __ldg(reinterpret_cast<const float4*>(gate + static_cast<int64_t>(row) * K + base));
      r[0] /= (1.0f + __expf(-gv.x));
      r[1] /= (1.0f + __expf(-gv.y));
      r[2] /= (1.0f + __expf(-gv.z));
      r[3] /= (1.0f + __expf(-gv.w));
    }
    loc_ws += fitq2_warp_rot_quant_blk128<128>(r, sign_in, base, rb, lane, drow, srow, uout);
  }

  if (!x_wsum) {
    fq2_pdl_launch_dependents();
    return;
  }
  fq2_pdl_launch_dependents();
  if (lane == 0) sm_ws[warp] = loc_ws;
  __syncthreads();
  if (tid == 0) {
    const double cta_ws = sm_ws[0] + sm_ws[1] + sm_ws[2] + sm_ws[3];
    if (n_ctas == 1) {
      x_wsum[row] = static_cast<float>(cta_ws);
      sm_is_last = 0;
    } else {
      rot_ws[row * 32 + cta] = cta_ws;
      __threadfence();
      const unsigned int done = atomicInc(rot_cnt + row, static_cast<unsigned int>(n_ctas - 1));
      sm_is_last = (done == static_cast<unsigned int>(n_ctas - 1)) ? 1 : 0;
    }
  }
  __syncthreads();
  if (sm_is_last && tid == 0) {
    double tot = 0.0;
    for (int c = 0; c < n_ctas; ++c) tot += rot_ws[row * 32 + c];
    x_wsum[row] = static_cast<float>(tot);
  }
}

// Fast elementwise kernel for `rot_in <= 1` (optional GLU + optional sign flip).
template <bool FUSE_GLU>
__global__ void __launch_bounds__(256, 4) fitq2_norot_f32_kernel(
    const float* __restrict__ x_or_gate, const float* __restrict__ up_opt,
    const uint32_t* __restrict__ sign_in, int R, int K, bool is_geglu,
    float* __restrict__ out_f32) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
  const int64_t total = static_cast<int64_t>(R) * static_cast<int64_t>(K);
  if (idx >= total) return;
  float v = x_or_gate[idx];
  if constexpr (FUSE_GLU) v = fitq2_glu_elem(v, up_opt[idx], is_geglu);
  if (sign_in) {
    const int c = static_cast<int>(idx % K);
    if ((__ldg(sign_in + (c >> 5)) >> (c & 31)) & 1u) v = -v;
  }
  out_f32[idx] = v;
}

// General FP32 input rotation (supports any power-of-2 `rot_in` in `[2..4096]` + optional SwiGLU/GeGLU).
template <bool FUSE_GLU>
__global__ void __launch_bounds__(256, 2) fitq2_rot_f32_gen_kernel(
    const float* __restrict__ x_or_gate, const float* __restrict__ up_opt,
    const uint32_t* __restrict__ sign_in, int R, int K, int rot_in, bool is_geglu,
    float* __restrict__ out_f32) {
  extern __shared__ float sm_blk[];
  const int n_blks = K / rot_in;
  const int bid = static_cast<int>(blockIdx.x);
  const int row = bid / n_blks;
  const int blk = bid - row * n_blks;
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int col0 = blk * rot_in;
  const float* xrow = x_or_gate + static_cast<int64_t>(row) * K + col0;
  const float* urow = FUSE_GLU ? (up_opt + static_cast<int64_t>(row) * K + col0) : nullptr;
  float* orow = out_f32 + static_cast<int64_t>(row) * K + col0;

  for (int i = tid; i < rot_in; i += 256) {
    float v = xrow[i];
    if constexpr (FUSE_GLU) v = fitq2_glu_elem(v, urow[i], is_geglu);
    if (sign_in) {
      const int g = col0 + i;
      if ((__ldg(sign_in + (g >> 5)) >> (g & 31)) & 1u) v = -v;
    }
    sm_blk[i] = v;
  }
  __syncthreads();
  cta_fwht_256(sm_blk, rot_in, tid);
  for (int i = tid; i < rot_in; i += 256) {
    orow[i] = sm_blk[i];
  }
}

// General Block-`b_a8` dynamic INT8 activation quantizer (any `b_a8 >= 16` dividing `K`, including `b_a8 == K`).
__global__ void __launch_bounds__(256, 2) fitq2_quant_a8_blocks_kernel(
    const float* __restrict__ x_rot, int R, int K, int b_a8,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale,
    int32_t* __restrict__ x_sum, float* __restrict__ x_wsum) {
  __shared__ float sm_max[8];
  __shared__ int32_t sm_sum[8];
  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K / b_a8;
  const float* xrow = x_rot + static_cast<int64_t>(row) * K;
  int8_t* drow = x_i8 + static_cast<int64_t>(row) * K;
  float* srow = x_scale + static_cast<int64_t>(row) * n_blks;
  int32_t* uout = x_sum ? (x_sum + static_cast<int64_t>(row) * n_blks) : nullptr;

  double row_ws = 0.0;
  for (int blk = 0; blk < n_blks; ++blk) {
    const int c0 = blk * b_a8;
    float mx = 0.0f;
    for (int i = tid; i < b_a8; i += 256) {
      mx = fmaxf(mx, fabsf(xrow[c0 + i]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    if (lane == 0) sm_max[warp] = mx;
    __syncthreads();
    if (warp == 0) {
      float m = (lane < 8) ? sm_max[lane] : 0.0f;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
      if (lane == 0) sm_max[0] = fmaxf(m, 1e-8f);
    }
    __syncthreads();
    const float amax = sm_max[0];
    const float inv_s = __fdiv_rn(127.0f, amax);
    const float sc = __fdiv_rn(amax, 127.0f);

    int32_t lsum = 0;
    for (int i = tid; i < b_a8; i += 256) {
      const int q = max(-127, min(127, static_cast<int>(rintf(__fmul_rn(xrow[c0 + i], inv_s)))));
      drow[c0 + i] = static_cast<int8_t>(q);
      lsum += q;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, o);
    if (lane == 0) sm_sum[warp] = lsum;
    __syncthreads();
    if (warp == 0) {
      int32_t s = (lane < 8) ? sm_sum[lane] : 0;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
      if (lane == 0) {
        srow[blk] = sc;
        if (uout) uout[blk] = s;
        row_ws += static_cast<double>(sc) * static_cast<double>(s);
      }
    }
    __syncthreads();
  }
  if (tid == 0 && x_wsum) {
    x_wsum[row] = static_cast<float>(row_ws);
  }
}

// ============================================================================
// 2. Output Inverse Rotation `R_out^{-1}(y_tilde)`
// ============================================================================

__global__ void __launch_bounds__(128, 4) fitq2_inv_rot128_kernel(
    const float* __restrict__ y_tilde, const uint32_t* __restrict__ out_signs,
    int R, int N, int ld_in, int ld_out, bool add_to_y, float* __restrict__ y_out) {
  const int warp_g = (static_cast<int>(blockIdx.x) << 2) + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int n_blks = N >> 7;
  const int row = warp_g / n_blks;
  const int blk = warp_g - row * n_blks;
  if (row >= R) return;

  const int base = (blk << 7) + (lane << 2);
  const float* src = y_tilde + static_cast<int64_t>(row) * ld_in + base;
  float r[4];
  r[0] = src[0]; r[1] = src[1]; r[2] = src[2]; r[3] = src[3];
  (void)warp_fwht128_4reg(r, lane);
  const uint32_t sw = out_signs ? __ldg(out_signs + (base >> 5)) : 0u;
  const int sh = base & 31;
  float* dst = y_out + static_cast<int64_t>(row) * ld_out + base;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float v = r[j];
    if ((sw >> (sh + j)) & 1u) v = -v;
    dst[j] = add_to_y ? (dst[j] + v) : v;
  }
}

__global__ void __launch_bounds__(256, 2) fitq2_inv_rot_gen_kernel(
    const float* __restrict__ y_tilde, const uint32_t* __restrict__ out_signs,
    int R, int N, int ld_in, int ld_out, int rot_out, bool add_to_y, float* __restrict__ y_out) {
  extern __shared__ float sm_y[];
  const int n_blks = N / rot_out;
  const int bid = static_cast<int>(blockIdx.x);
  const int row = bid / n_blks;
  const int blk = bid - row * n_blks;
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int col0 = blk * rot_out;
  const float* src = y_tilde + static_cast<int64_t>(row) * ld_in + col0;
  float* dst = y_out + static_cast<int64_t>(row) * ld_out + col0;

  for (int i = tid; i < rot_out; i += 256) sm_y[i] = src[i];
  __syncthreads();
  cta_fwht_256(sm_y, rot_out, tid);
  for (int i = tid; i < rot_out; i += 256) {
    float v = sm_y[i];
    if (out_signs) {
      const int g = col0 + i;
      if ((__ldg(out_signs + (g >> 5)) >> (g & 31)) & 1u) v = -v;
    }
    dst[i] = add_to_y ? (dst[i] + v) : v;
  }
}

// ============================================================================
// 3. Packed FITQ 2.0 Linear Kernels (`input_major` [K/16, N/16, W], FP32 s_row)
// ============================================================================

// 3a. Exact A16 FP32 Packed Kernel (`rot_in == 1` or `--exact` mode), 4 warps = 4 N-tiles/CTA, 0 B spill!
template <uint8_t CODE_U8>
__global__ void __launch_bounds__(128, 4) fitq2_packed_exact_kernel(
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row, float unit,
    const float* __restrict__ x_rot_f32, int R, int N, int K,
    Fitq2OutSeg4 segs, bool add_to_y) {
  using Tr = CodeTraits2<CODE_U8>;
  __shared__ uint32_t sm_tile[4][Tr::kW];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nt = (static_cast<int>(blockIdx.x) << 2) + warp;
  const int NT = N >> 4;
  if (nt >= NT) return;
  const int KT = K >> 4;
  const int lr = lane & 15;
  const int half = lane >> 4;
  const int row = (nt << 4) + lr;
  const float sr_unit = __ldg(s_row + row) * unit;

  for (int m = static_cast<int>(blockIdx.y); m < R; m += static_cast<int>(gridDim.y)) {
    const float* xm = x_rot_f32 + static_cast<int64_t>(m) * K;
    float acc = 0.0f;
    for (int kt = 0; kt < KT; ++kt) {
      const uint32_t* w_g = streams + (static_cast<int64_t>(kt) * NT + nt) * Tr::kW;
      for (int wi = lane; wi < Tr::kW; wi += 32) {
        sm_tile[warp][wi] = __ldg(w_g + wi);
      }
      __syncwarp();
      uint32_t q0, q1;
      decode_tile_halfrow<CODE_U8, false>(sm_tile[warp], lr, half, q0, q1);
      const int c0 = (kt << 4) + (half << 3);
      const float4 x0 = *reinterpret_cast<const float4*>(xm + c0);
      const float4 x1 = *reinterpret_cast<const float4*>(xm + c0 + 4);
      acc = fmaf(static_cast<float>(q0 & 0xFFu) - Tr::kCentre, x0.x, acc);
      acc = fmaf(static_cast<float>((q0 >> 8) & 0xFFu) - Tr::kCentre, x0.y, acc);
      acc = fmaf(static_cast<float>((q0 >> 16) & 0xFFu) - Tr::kCentre, x0.z, acc);
      acc = fmaf(static_cast<float>((q0 >> 24) & 0xFFu) - Tr::kCentre, x0.w, acc);
      acc = fmaf(static_cast<float>(q1 & 0xFFu) - Tr::kCentre, x1.x, acc);
      acc = fmaf(static_cast<float>((q1 >> 8) & 0xFFu) - Tr::kCentre, x1.y, acc);
      acc = fmaf(static_cast<float>((q1 >> 16) & 0xFFu) - Tr::kCentre, x1.z, acc);
      acc = fmaf(static_cast<float>((q1 >> 24) & 0xFFu) - Tr::kCentre, x1.w, acc);
      __syncwarp();
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    if (half == 0) {
      write_seg_val(segs, m, row, acc * sr_unit, add_to_y);
    }
  }
}

// 3b. Decode Roofline GEMV (`M == 1`) — Cooperative 4-Warp/N-Tile Split-K in SMEM (0 atomics, 100% deterministic,
//     high SM occupancy even for small N=1024..4096, 0 B spill!).
template <uint8_t CODE_U8>
__global__ void __launch_bounds__(128, 4) fitq2_packed_gemv_m1_splitk_kernel(
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row, float unit,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum, const float* __restrict__ x_wsum,
    int N, int K, int b_a8, Fitq2OutSeg4 segs, bool add_to_y) {
  using Tr = CodeTraits2<CODE_U8>;
  __shared__ uint32_t sm_tile[4][Tr::kW];
  __shared__ float sm_red[4][16];
  __shared__ float sm_ws[4];

  const int nt = static_cast<int>(blockIdx.x);
  const int NT = N >> 4;
  if (nt >= NT) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lr = lane & 15;
  const int half = lane >> 4;

  const int n_blks = K / b_a8;
  const int kt_per_blk = b_a8 >> 4;
  float f_acc = 0.0f;
  float wsum_loc = 0.0f;

  for (int blk = warp; blk < n_blks; blk += 4) {
    const int kt0 = blk * kt_per_blk;
    int32_t acc_blk = 0;
    for (int dt = 0; dt < kt_per_blk; ++dt) {
      const int kt = kt0 + dt;
      const uint32_t* w_g = streams + (static_cast<int64_t>(kt) * NT + nt) * Tr::kW;
      for (int wi = lane; wi < Tr::kW; wi += 32) {
        sm_tile[warp][wi] = __ldg(w_g + wi);
      }
      __syncwarp();
      uint32_t q0, q1;
      decode_tile_halfrow<CODE_U8, true>(sm_tile[warp], lr, half, q0, q1);
      const uint2 x2 = *reinterpret_cast<const uint2*>(x_i8 + (kt << 4) + (half << 3));
      acc_blk = dp4a_s8s8(x2.x, q0, acc_blk);
      acc_blk = dp4a_s8s8(x2.y, q1, acc_blk);
      __syncwarp();
    }
    const float sc = __ldg(x_scale + blk);
    f_acc = fmaf(sc, static_cast<float>(acc_blk), f_acc);
    if (!x_wsum && x_sum && lane == 0) {
      wsum_loc = fmaf(sc, static_cast<float>(__ldg(x_sum + blk)), wsum_loc);
    }
  }

  f_acc += __shfl_xor_sync(0xFFFFFFFFu, f_acc, 16);
  if (half == 0) sm_red[warp][lr] = f_acc;
  if (lane == 0) sm_ws[warp] = wsum_loc;
  __syncthreads();

  if (warp == 0 && lane < 16) {
    const float tot = sm_red[0][lane] + sm_red[1][lane] + sm_red[2][lane] + sm_red[3][lane];
    const int row = (nt << 4) + lane;
    const float ws = x_wsum ? __ldg(x_wsum) : (sm_ws[0] + sm_ws[1] + sm_ws[2] + sm_ws[3]);
    const float val = __ldg(s_row + row) * unit * fmaf(-Tr::kEffCentre, ws, tot);
    write_seg_val(segs, 0, row, val, add_to_y);
  }
}

// 3c. Decode Roofline GEMV (`M == 1`, large N >= 6144): 4 warps = 4 adjacent N-tiles/CTA -> contiguous L2 burst!
template <uint8_t CODE_U8>
__global__ void __launch_bounds__(128, 4) fitq2_packed_gemv_m1_wide_kernel(
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row, float unit,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum, const float* __restrict__ x_wsum,
    int N, int K, int b_a8, Fitq2OutSeg4 segs, bool add_to_y) {
  using Tr = CodeTraits2<CODE_U8>;
  __shared__ uint32_t sm_tile[4][Tr::kW];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nt = (static_cast<int>(blockIdx.x) << 2) + warp;
  const int NT = N >> 4;
  if (nt >= NT) return;
  const int lr = lane & 15;
  const int half = lane >> 4;

  const int n_blks = K / b_a8;
  const int kt_per_blk = b_a8 >> 4;
  float f_acc = 0.0f;
  float wsum_loc = 0.0f;

  for (int blk = 0; blk < n_blks; ++blk) {
    const int kt0 = blk * kt_per_blk;
    int32_t acc_blk = 0;
    for (int dt = 0; dt < kt_per_blk; ++dt) {
      const int kt = kt0 + dt;
      const uint32_t* w_g = streams + (static_cast<int64_t>(kt) * NT + nt) * Tr::kW;
      for (int wi = lane; wi < Tr::kW; wi += 32) {
        sm_tile[warp][wi] = __ldg(w_g + wi);
      }
      __syncwarp();
      uint32_t q0, q1;
      decode_tile_halfrow<CODE_U8, true>(sm_tile[warp], lr, half, q0, q1);
      const uint2 x2 = *reinterpret_cast<const uint2*>(x_i8 + (kt << 4) + (half << 3));
      acc_blk = dp4a_s8s8(x2.x, q0, acc_blk);
      acc_blk = dp4a_s8s8(x2.y, q1, acc_blk);
      __syncwarp();
    }
    const float sc = __ldg(x_scale + blk);
    f_acc = fmaf(sc, static_cast<float>(acc_blk), f_acc);
    if (!x_wsum && x_sum) {
      wsum_loc = fmaf(sc, static_cast<float>(__ldg(x_sum + blk)), wsum_loc);
    }
  }

  f_acc += __shfl_xor_sync(0xFFFFFFFFu, f_acc, 16);
  if (half == 0) {
    const int row = (nt << 4) + lr;
    const float ws = x_wsum ? __ldg(x_wsum) : wsum_loc;
    const float val = __ldg(s_row + row) * unit * fmaf(-Tr::kEffCentre, ws, f_acc);
    write_seg_val(segs, 0, row, val, add_to_y);
  }
}

// 3c-m1. Dedicated Single-Token (`M == 1`) Physical-Roofline Decode GEMV (`<= 64` regs -> 8 CTAs/SM = 640 CTAs/wave!):
//   - 2x-KT simultaneous warp `LDG.128` prefetch for `kW <= 32` (`fq2p5..fq4` doubles HBM bytes-in-flight & halves sync!)
//   - Zero-bank-conflict SMEM tile stride (`kTileStride = 16` or `48` -> `ti=0` banks 0..15, `ti=1` banks 16..31!)
//   - Compile-time 4-pair unrolled `B128` (`b_a8 == 128`, `kt_per_blk == 8`) loop with zero prologue software division!
//   - Deterministic self-resetting Split-K + fused `inv_rot128` + `out_signs` + `add_to_y` / `Fitq2OutSeg4` epilogue!
__device__ __forceinline__ uint4 fq2_ld_stream_u4(const uint4* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}

template <uint8_t CODE_U8, bool B128, bool USE_TMA_REDUCE = false>
__global__ void __launch_bounds__(128, 8) fitq2_packed_gemv_m1_roofl_kernel(
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, float unit,
    const int8_t* FQ2_PDL_RESTRICT x_i8, const float* FQ2_PDL_RESTRICT x_scale,
    const int32_t* FQ2_PDL_RESTRICT x_sum, const float* FQ2_PDL_RESTRICT x_wsum,
    int N, int n_blks, int kt_per_blk_arg, int sk_total, bool fuse_rot128,
    Fitq2OutSeg4 segs, bool add_to_y,
    float* __restrict__ d_ws, unsigned int* __restrict__ d_cnt) {
  using Tr = CodeTraits2<CODE_U8>;
  constexpr bool kUseU4 = ((Tr::kW & 3) == 0);
  // Extend 2-KT pair streaming up to W <= 48 (covers FQ4P5 W=36 and FQ6 W=48!) with zero-bank-conflict stride 48!
  constexpr bool kUsePair = B128 && kUseU4 && (Tr::kW <= 48);
  constexpr int kTileStride = (Tr::kW <= 16) ? 16 : 48;
  constexpr int kPairStride = 2 * kTileStride;
  constexpr int kBufWords = kUsePair ? (2 * kPairStride) : kPairStride;

  union SmemUnion {
    uint4 align_dummy;
    uint32_t tile[4][2][kBufWords];
    float out[128];
  };
  __shared__ SmemUnion sm;
  __shared__ float sm_ws;
  __shared__ int sm_is_last;

  const int nb = static_cast<int>(blockIdx.x);
  const int sk = static_cast<int>(blockIdx.y);
  const int NT = N >> 4;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int ti = lane >> 4;
  const int lr = lane & 15;
  const int nt_base = (nb << 3) + (warp << 1);
  const int row = (nb << 7) + tid;

  const int kt_per_blk = B128 ? 8 : kt_per_blk_arg;
  const int blk_start = (sk_total > 1) ? ((n_blks * sk) / sk_total) : 0;
  const int blk_end = (sk_total > 1) ? ((n_blks * (sk + 1)) / sk_total) : n_blks;

  float f_acc = 0.0f;

  if (nt_base < NT && blk_start < blk_end) {
    const bool has_second = (nt_base + 1 < NT);
    const Fitq2RowPlan<CODE_U8> plan = Fitq2RowPlan<CODE_U8>::make(lr);
    const int kt_start = B128 ? (blk_start << 3) : (blk_start * kt_per_blk);
    const int64_t tile_stride_w = static_cast<int64_t>(NT) * Tr::kW;

    if constexpr (kUsePair) {
      constexpr int kU4Tile = Tr::kW >> 2;
      constexpr int kU4Pair = kU4Tile << 1;
      constexpr int kU4Pair2 = kU4Pair << 1;
      constexpr bool kTwoPassU4 = (kU4Pair2 > 32);
      const int kp_l = (lane >= kU4Pair) ? 1 : 0;
      const int rem_l = lane - kp_l * kU4Pair;
      const int sti_l = (rem_l >= kU4Tile) ? 1 : 0;
      const int su4_l = rem_l - sti_l * kU4Tile;
      const bool load_ok = (lane < kU4Pair2) && (sti_l == 0 || has_second);
      const int sm_store_u4 = ((kp_l * kPairStride + sti_l * kTileStride) >> 2) + su4_l;
      const int64_t step_u4 = tile_stride_w >> 2;
      const int64_t step2_u4 = step_u4 << 1;
      const uint4* w_base_u4 = reinterpret_cast<const uint4*>(
          streams + (static_cast<int64_t>(kt_start) * NT + nt_base) * Tr::kW);
      const uint4* w_ptr = w_base_u4 + (kp_l ? step_u4 : 0) + rem_l;

      if constexpr (kTwoPassU4) {
        // W in {36, 40, 44, 48}: 32 lanes load pass-0 (indices 0..31), lanes 0..(kU4Pair2-33) load pass-1 (kp=1).
        const int idx2 = lane + 32;
        const int rem2 = idx2 - kU4Pair;
        const int sti2 = (rem2 >= kU4Tile) ? 1 : 0;
        const int su4_2 = rem2 - sti2 * kU4Tile;
        const bool load_ok2 = (idx2 < kU4Pair2) && (sti2 == 0 || has_second);
        const int sm_store_u4_2 = ((kPairStride + sti2 * kTileStride) >> 2) + su4_2;
        const uint4* w_ptr2 = w_base_u4 + step_u4 + rem2;
        uint4 pref_a = load_ok ? fq2_ld_stream_u4(w_ptr) : make_uint4(0u, 0u, 0u, 0u);
        uint4 pref_b = load_ok2 ? fq2_ld_stream_u4(w_ptr2) : make_uint4(0u, 0u, 0u, 0u);
        w_ptr += step2_u4;
        w_ptr2 += step2_u4;
        fq2_pdl_wait();

        for (int blk = blk_start; blk < blk_end; ++blk) {
          int32_t acc_blk = 0;
          const int8_t* x_blk = x_i8 + (static_cast<int64_t>(blk) << 7);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            uint32_t* sm_b = sm.tile[warp][p & 1];
            if (load_ok) reinterpret_cast<uint4*>(sm_b)[sm_store_u4] = pref_a;
            if (load_ok2) reinterpret_cast<uint4*>(sm_b)[sm_store_u4_2] = pref_b;
            __syncwarp();
            const bool has_nxt = (p < 3) || (blk + 1 < blk_end);
            if (has_nxt && load_ok) pref_a = fq2_ld_stream_u4(w_ptr);
            if (has_nxt && load_ok2) pref_b = fq2_ld_stream_u4(w_ptr2);
            w_ptr += step2_u4;
            w_ptr2 += step2_u4;
            const uint4 x0 = *reinterpret_cast<const uint4*>(x_blk + (p << 5));
            const uint4 x1 = *reinterpret_cast<const uint4*>(x_blk + (p << 5) + 16);
            uint32_t q0, q1, q2, q3;
            decode_row_16<CODE_U8, true>(sm_b + ti * kTileStride, plan, q0, q1, q2, q3);
            acc_blk = dp4a_s8s8(x0.x, q0, acc_blk);
            acc_blk = dp4a_s8s8(x0.y, q1, acc_blk);
            acc_blk = dp4a_s8s8(x0.z, q2, acc_blk);
            acc_blk = dp4a_s8s8(x0.w, q3, acc_blk);
            decode_row_16<CODE_U8, true>(sm_b + kPairStride + ti * kTileStride, plan, q0, q1, q2, q3);
            acc_blk = dp4a_s8s8(x1.x, q0, acc_blk);
            acc_blk = dp4a_s8s8(x1.y, q1, acc_blk);
            acc_blk = dp4a_s8s8(x1.z, q2, acc_blk);
            acc_blk = dp4a_s8s8(x1.w, q3, acc_blk);
          }
          f_acc = fmaf(__ldg(x_scale + blk), static_cast<float>(acc_blk), f_acc);
        }
      } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
        const int pair_total = (blk_end - blk_start) << 2;
        int pair_cur = 0;
        uint4 pref0 = load_ok ? fq2_ld_stream_u4(w_ptr) : make_uint4(0u, 0u, 0u, 0u);
        w_ptr += step2_u4;
        uint4 pref1 = (load_ok && pair_total > 1) ? fq2_ld_stream_u4(w_ptr) : make_uint4(0u, 0u, 0u, 0u);
        w_ptr += step2_u4;
        fq2_pdl_wait();

        for (int blk = blk_start; blk < blk_end; ++blk) {
          int32_t acc_blk = 0;
          const int8_t* x_blk = x_i8 + (static_cast<int64_t>(blk) << 7);
#pragma unroll
          for (int p = 0; p < 4; ++p, ++pair_cur) {
            uint32_t* sm_b = sm.tile[warp][p & 1];
            if (load_ok) reinterpret_cast<uint4*>(sm_b)[sm_store_u4] = pref0;
            __syncwarp();
            pref0 = pref1;
            if (pair_cur + 2 < pair_total && load_ok) pref1 = fq2_ld_stream_u4(w_ptr);
            w_ptr += step2_u4;
#else
        uint4 pref = load_ok ? __ldg(w_ptr) : make_uint4(0u, 0u, 0u, 0u);
        w_ptr += step2_u4;
        fq2_pdl_wait();

        for (int blk = blk_start; blk < blk_end; ++blk) {
          int32_t acc_blk = 0;
          const int8_t* x_blk = x_i8 + (static_cast<int64_t>(blk) << 7);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            uint32_t* sm_b = sm.tile[warp][p & 1];
            if (load_ok) reinterpret_cast<uint4*>(sm_b)[sm_store_u4] = pref;
            __syncwarp();
            if (p < 3) {
              if (load_ok) pref = __ldg(w_ptr);
            } else {
              if (blk + 1 < blk_end && load_ok) pref = __ldg(w_ptr);
            }
            w_ptr += step2_u4;
#endif
            const uint4 x0 = *reinterpret_cast<const uint4*>(x_blk + (p << 5));
            const uint4 x1 = *reinterpret_cast<const uint4*>(x_blk + (p << 5) + 16);
            uint32_t q0, q1, q2, q3;
            decode_row_16<CODE_U8, true>(sm_b + ti * kTileStride, plan, q0, q1, q2, q3);
            acc_blk = dp4a_s8s8(x0.x, q0, acc_blk);
            acc_blk = dp4a_s8s8(x0.y, q1, acc_blk);
            acc_blk = dp4a_s8s8(x0.z, q2, acc_blk);
            acc_blk = dp4a_s8s8(x0.w, q3, acc_blk);
            decode_row_16<CODE_U8, true>(sm_b + kPairStride + ti * kTileStride, plan, q0, q1, q2, q3);
            acc_blk = dp4a_s8s8(x1.x, q0, acc_blk);
            acc_blk = dp4a_s8s8(x1.y, q1, acc_blk);
            acc_blk = dp4a_s8s8(x1.z, q2, acc_blk);
            acc_blk = dp4a_s8s8(x1.w, q3, acc_blk);
          }
          f_acc = fmaf(__ldg(x_scale + blk), static_cast<float>(acc_blk), f_acc);
        }
      }
    } else if constexpr (kUseU4) {
      constexpr int kU4Tile = Tr::kW >> 2;
      constexpr int kU4Pair = kU4Tile << 1;
      const int sti_l = (lane >= kU4Tile) ? 1 : 0;
      const int su4_l = lane - sti_l * kU4Tile;
      const bool load_ok = (lane < kU4Pair) && (sti_l == 0 || has_second);
      const int sm_store_u4 = ((sti_l * kTileStride) >> 2) + su4_l;
      const int64_t step_u4 = tile_stride_w >> 2;
      const uint4* w_ptr = reinterpret_cast<const uint4*>(
          streams + (static_cast<int64_t>(kt_start) * NT + nt_base) * Tr::kW) + lane;

      if constexpr (B128) {
        const int kt_end = blk_end << 3;
        int kt_cur = kt_start;
        uint4 pref0 = load_ok ? fq2_ld_stream_u4(w_ptr) : make_uint4(0u, 0u, 0u, 0u);
        w_ptr += step_u4;
        uint4 pref1 = (load_ok && kt_cur + 1 < kt_end) ? fq2_ld_stream_u4(w_ptr) : make_uint4(0u, 0u, 0u, 0u);
        w_ptr += step_u4;
        fq2_pdl_wait();
        for (int blk = blk_start; blk < blk_end; ++blk) {
          int32_t acc_blk = 0;
          const int8_t* x_blk = x_i8 + (static_cast<int64_t>(blk) << 7);
#pragma unroll
          for (int dt = 0; dt < 8; ++dt, ++kt_cur) {
            uint32_t* sm_b = sm.tile[warp][dt & 1];
            if (load_ok) reinterpret_cast<uint4*>(sm_b)[sm_store_u4] = pref0;
            __syncwarp();
            pref0 = pref1;
            if (kt_cur + 2 < kt_end && load_ok) pref1 = fq2_ld_stream_u4(w_ptr);
            w_ptr += step_u4;
            const uint4 xv = *reinterpret_cast<const uint4*>(x_blk + (dt << 4));
            uint32_t q0, q1, q2, q3;
            decode_row_16<CODE_U8, true>(sm_b + ti * kTileStride, plan, q0, q1, q2, q3);
            acc_blk = dp4a_s8s8(xv.x, q0, acc_blk);
            acc_blk = dp4a_s8s8(xv.y, q1, acc_blk);
            acc_blk = dp4a_s8s8(xv.z, q2, acc_blk);
            acc_blk = dp4a_s8s8(xv.w, q3, acc_blk);
          }
          f_acc = fmaf(__ldg(x_scale + blk), static_cast<float>(acc_blk), f_acc);
        }
      } else {
        uint4 pref = load_ok ? fq2_ld_stream_u4(w_ptr) : make_uint4(0u, 0u, 0u, 0u);
        w_ptr += step_u4;
        fq2_pdl_wait();
        const int kt_end = blk_end * kt_per_blk;
        int kt_cur = kt_start;
        int buf = 0;
        for (int blk = blk_start; blk < blk_end; ++blk) {
          int32_t acc_blk = 0;
          for (int dt = 0; dt < kt_per_blk; ++dt, ++kt_cur, buf ^= 1) {
            uint32_t* sm_b = sm.tile[warp][buf];
            if (load_ok) reinterpret_cast<uint4*>(sm_b)[sm_store_u4] = pref;
            __syncwarp();
            if (kt_cur + 1 < kt_end && load_ok) pref = __ldg(w_ptr);
            w_ptr += step_u4;
            const uint4 xv = *reinterpret_cast<const uint4*>(x_i8 + (static_cast<int64_t>(kt_cur) << 4));
            uint32_t q0, q1, q2, q3;
            decode_row_16<CODE_U8, true>(sm_b + ti * kTileStride, plan, q0, q1, q2, q3);
            acc_blk = dp4a_s8s8(xv.x, q0, acc_blk);
            acc_blk = dp4a_s8s8(xv.y, q1, acc_blk);
            acc_blk = dp4a_s8s8(xv.z, q2, acc_blk);
            acc_blk = dp4a_s8s8(xv.w, q3, acc_blk);
          }
          f_acc = fmaf(__ldg(x_scale + blk), static_cast<float>(acc_blk), f_acc);
        }
      }
    } else {
      constexpr int kU2Tile = Tr::kW >> 1;
      constexpr int kU2Pair = Tr::kW;
      const int sti_l = (lane >= kU2Tile) ? 1 : 0;
      const int su2_l = lane - sti_l * kU2Tile;
      const bool load_ok = (lane < kU2Pair) && (sti_l == 0 || has_second);
      const int sm_store_u2 = ((sti_l * kTileStride) >> 1) + su2_l;
      const int64_t step_u2 = tile_stride_w >> 1;
      const uint2* w_ptr = reinterpret_cast<const uint2*>(
          streams + (static_cast<int64_t>(kt_start) * NT + nt_base) * Tr::kW) + lane;
      uint2 pref = load_ok ? __ldg(w_ptr) : make_uint2(0u, 0u);
      w_ptr += step_u2;
      fq2_pdl_wait();
      const int kt_end = blk_end * kt_per_blk;
      int kt_cur = kt_start;
      int buf = 0;
      for (int blk = blk_start; blk < blk_end; ++blk) {
        int32_t acc_blk = 0;
        for (int dt = 0; dt < kt_per_blk; ++dt, ++kt_cur, buf ^= 1) {
          uint32_t* sm_b = sm.tile[warp][buf];
          if (load_ok) reinterpret_cast<uint2*>(sm_b)[sm_store_u2] = pref;
          __syncwarp();
          if (kt_cur + 1 < kt_end && load_ok) pref = __ldg(w_ptr);
          w_ptr += step_u2;
          const uint4 xv = *reinterpret_cast<const uint4*>(x_i8 + (static_cast<int64_t>(kt_cur) << 4));
          uint32_t q0, q1, q2, q3;
          decode_row_16<CODE_U8, true>(sm_b + ti * kTileStride, plan, q0, q1, q2, q3);
          acc_blk = dp4a_s8s8(xv.x, q0, acc_blk);
          acc_blk = dp4a_s8s8(xv.y, q1, acc_blk);
          acc_blk = dp4a_s8s8(xv.z, q2, acc_blk);
          acc_blk = dp4a_s8s8(xv.w, q3, acc_blk);
        }
        f_acc = fmaf(__ldg(x_scale + blk), static_cast<float>(acc_blk), f_acc);
      }
    }
  } else {
    fq2_pdl_wait();
  }

  // Signal dependent consumer kernels early (PDL overlaps consumer launch + cold weight loads with epilogue!).
  fq2_pdl_launch_dependents();

  // Split-K reduction across CTAs:
  //   - USE_TMA_REDUCE == false (default & mandatory when det_mode == true): deterministic self-resetting
  //     workspace + atomic counter combine (exact bit-reproducible sum order).
  //   - USE_TMA_REDUCE == true (sm_90+ non-deterministic fast path, verified by plan_blackwell_splitk_tma_reduce):
  //     each split applies linear scaling/rotation (with -kEffCentre*ws applied once by sk == 0) and issues
  //     hardware 1D TMA Reduce-Add directly into global output (zero workspace traffic, zero combine pass).
  if constexpr (!USE_TMA_REDUCE) {
    if (sk_total > 1) {
      float* ws_slot = d_ws + static_cast<int64_t>(nb) * sk_total * 128;
      fq2_st_cg_f32(ws_slot + sk * 128 + tid, f_acc);
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        const unsigned int done = atomicInc(d_cnt + nb, static_cast<unsigned int>(sk_total - 1));
        sm_is_last = (done == static_cast<unsigned int>(sk_total - 1)) ? 1 : 0;
      }
      __syncthreads();
      if (!sm_is_last) {
        return;
      }
      float tot = 0.0f;
      for (int s = 0; s < sk_total; ++s) {
        tot += fq2_ld_cg_f32(ws_slot + s * 128 + tid);
      }
      f_acc = tot;
    }
  }

  if (!x_wsum && x_sum && (!USE_TMA_REDUCE || sk == 0)) {
    if (warp == 0) {
      double wloc = 0.0;
      for (int blk = lane; blk < n_blks; blk += 32) {
        wloc += static_cast<double>(__ldg(x_scale + blk)) * static_cast<double>(__ldg(x_sum + blk));
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) wloc += __shfl_xor_sync(0xFFFFFFFFu, wloc, o);
      if (lane == 0) sm_ws = static_cast<float>(wloc);
    }
    __syncthreads();
  }

  const float sr_unit = (row < N) ? (__ldg(s_row + row) * unit) : 0.0f;
  const float ws = (!USE_TMA_REDUCE || sk == 0)
                       ? (x_wsum ? __ldg(x_wsum) : (x_sum ? sm_ws : 0.0f))
                       : 0.0f;
  f_acc = sr_unit * fmaf(-Tr::kEffCentre, ws, f_acc);

  if constexpr (USE_TMA_REDUCE) {
    __syncthreads();
    sm.out[tid] = f_acc;
    __syncthreads();
    if (fuse_rot128) {
      if (warp == 0) {
        const int base = (nb << 7) + (lane << 2);
        const uint32_t sw = out_signs ? __ldg(out_signs + (base >> 5)) : 0u;
        const int sh = base & 31;
        float r[4];
        r[0] = sm.out[(lane << 2) + 0];
        r[1] = sm.out[(lane << 2) + 1];
        r[2] = sm.out[(lane << 2) + 2];
        r[3] = sm.out[(lane << 2) + 3];
        (void)warp_fwht128_4reg(r, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float v = r[j];
          if ((sw >> (sh + j)) & 1u) v = -v;
          sm.out[(lane << 2) + j] = v;
        }
      }
      __syncthreads();
    }
    const int gr_base = nb << 7;
    const int cols_here = min(128, N - gr_base);
    if (cols_here > 0) {
      vx::arch::blackwell::bw_tma_reduce_add_rows_f32(
          segs.y[0] + gr_base, segs.ldy[0], sm.out, 128, 1, cols_here);
    }
    return;
  }

  if (!fuse_rot128) {
    if (row < N) write_seg_val(segs, 0, row, f_acc, add_to_y);
    return;
  }

  __syncthreads();
  sm.out[tid] = f_acc;
  __syncthreads();
  if (warp == 0) {
    const int base = (nb << 7) + (lane << 2);
    const uint32_t sw = out_signs ? __ldg(out_signs + (base >> 5)) : 0u;
    const int sh = base & 31;
    float r[4];
    r[0] = sm.out[(lane << 2) + 0];
    r[1] = sm.out[(lane << 2) + 1];
    r[2] = sm.out[(lane << 2) + 2];
    r[3] = sm.out[(lane << 2) + 3];
    (void)warp_fwht128_4reg(r, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float v = r[j];
      if ((sw >> (sh + j)) & 1u) v = -v;
      write_seg_val(segs, 0, base + j, v, add_to_y);
    }
  }
}

// 3c-m1-256. Dedicated Hopper `sm_90a` 256-Thread (2-Way In-CTA Split-K) Single-Token (`M == 1`) Decode GEMV:
//   - 8 warps = 2 in-CTA K-halves x 128 output rows, `<= 64` regs -> 4 CTAs/SM = 32 warps/SM!
//   - Halves global Split-K (`16->8`, `20->10`, `15->7`) on narrow-N projections (`O_proj`, `QKVG`, `FFN Down`),
//     eliminating 2x global workspace writes, atomic contention, and combine passes while preserving 100% SM occupancy!
//   - Zero-bank-conflict `kTileStride = 48` + 2-KT `uint4` pair streaming across `W <= 48` (`FQ2..FQ6`)!
template <uint8_t CODE_U8, bool USE_TMA_REDUCE = false>
__global__ void __launch_bounds__(256, 4) fitq2_packed_gemv_m1_256_sm90_kernel(
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, float unit,
    const int8_t* FQ2_PDL_RESTRICT x_i8, const float* FQ2_PDL_RESTRICT x_scale,
    const int32_t* FQ2_PDL_RESTRICT x_sum, const float* FQ2_PDL_RESTRICT x_wsum,
    int N, int n_blks, int sk_total, bool fuse_rot128,
    Fitq2OutSeg4 segs, bool add_to_y,
    float* __restrict__ d_ws, unsigned int* __restrict__ d_cnt) {
  using Tr = CodeTraits2<CODE_U8>;
  constexpr bool kUseU4 = ((Tr::kW & 3) == 0);
  if constexpr (!kUseU4 || (Tr::kW > 48)) {
    (void)streams; (void)s_row; (void)out_signs; (void)unit; (void)x_i8; (void)x_scale;
    (void)x_sum; (void)x_wsum; (void)N; (void)n_blks; (void)sk_total; (void)fuse_rot128;
    (void)segs; (void)add_to_y; (void)d_ws; (void)d_cnt;
    return;
  } else {
    constexpr int kTileStride = (Tr::kW <= 16) ? 16 : 48;
    constexpr int kPairStride = 2 * kTileStride;
    constexpr int kBufWords = 2 * kPairStride;

    union SmemUnion {
      uint4 align_dummy;
      uint32_t tile[8][2][kBufWords];
      float out[128];
    };
    __shared__ SmemUnion sm;
    __shared__ float sm_ws;
    __shared__ int sm_is_last;

    const int nb = static_cast<int>(blockIdx.x);
    const int sk = static_cast<int>(blockIdx.y);
    const int NT = N >> 4;

    const int tid = static_cast<int>(threadIdx.x);
    const int half_cta = tid >> 7;
    const int tid128 = tid & 127;
    const int warp = tid >> 5;
    const int warp4 = tid128 >> 5;
    const int lane = tid & 31;
    const int ti = lane >> 4;
    const int lr = lane & 15;
    const int nt_base = (nb << 3) + (warp4 << 1);
    const int row = (nb << 7) + tid128;

    const int cta_blk_start = (sk_total > 1) ? ((n_blks * sk) / sk_total) : 0;
    const int cta_blk_end = (sk_total > 1) ? ((n_blks * (sk + 1)) / sk_total) : n_blks;
    const int cta_blk_mid = cta_blk_start + ((cta_blk_end - cta_blk_start) >> 1);
    const int blk_start = half_cta ? cta_blk_mid : cta_blk_start;
    const int blk_end = half_cta ? cta_blk_end : cta_blk_mid;

    float f_acc = 0.0f;

    if (nt_base < NT && blk_start < blk_end) {
      const bool has_second = (nt_base + 1 < NT);
      const Fitq2RowPlan<CODE_U8> plan = Fitq2RowPlan<CODE_U8>::make(lr);
      const int kt_start = blk_start << 3;
      const int64_t tile_stride_w = static_cast<int64_t>(NT) * Tr::kW;

      constexpr int kU4Tile = Tr::kW >> 2;
      constexpr int kU4Pair = kU4Tile << 1;
      constexpr int kU4Pair2 = kU4Pair << 1;
      constexpr bool kTwoPassU4 = (kU4Pair2 > 32);
      const int kp_l = (lane >= kU4Pair) ? 1 : 0;
      const int rem_l = lane - kp_l * kU4Pair;
      const int sti_l = (rem_l >= kU4Tile) ? 1 : 0;
      const int su4_l = rem_l - sti_l * kU4Tile;
      const bool load_ok = (lane < kU4Pair2) && (sti_l == 0 || has_second);
      const int sm_store_u4 = ((kp_l * kPairStride + sti_l * kTileStride) >> 2) + su4_l;
      const int64_t step_u4 = tile_stride_w >> 2;
      const int64_t step2_u4 = step_u4 << 1;
      const uint4* w_base_u4 = reinterpret_cast<const uint4*>(
          streams + (static_cast<int64_t>(kt_start) * NT + nt_base) * Tr::kW);
      const uint4* w_ptr = w_base_u4 + (kp_l ? step_u4 : 0) + rem_l;

      if constexpr (kTwoPassU4) {
        const int idx2 = lane + 32;
        const int rem2 = idx2 - kU4Pair;
        const int sti2 = (rem2 >= kU4Tile) ? 1 : 0;
        const int su4_2 = rem2 - sti2 * kU4Tile;
        const bool load_ok2 = (idx2 < kU4Pair2) && (sti2 == 0 || has_second);
        const int sm_store_u4_2 = ((kPairStride + sti2 * kTileStride) >> 2) + su4_2;
        const uint4* w_ptr2 = w_base_u4 + step_u4 + rem2;
        uint4 pref_a = load_ok ? fq2_ld_stream_u4(w_ptr) : make_uint4(0u, 0u, 0u, 0u);
        uint4 pref_b = load_ok2 ? fq2_ld_stream_u4(w_ptr2) : make_uint4(0u, 0u, 0u, 0u);
        w_ptr += step2_u4;
        w_ptr2 += step2_u4;
        fq2_pdl_wait();

        for (int blk = blk_start; blk < blk_end; ++blk) {
          int32_t acc_blk = 0;
          const int8_t* x_blk = x_i8 + (static_cast<int64_t>(blk) << 7);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            uint32_t* sm_b = sm.tile[warp][p & 1];
            if (load_ok) reinterpret_cast<uint4*>(sm_b)[sm_store_u4] = pref_a;
            if (load_ok2) reinterpret_cast<uint4*>(sm_b)[sm_store_u4_2] = pref_b;
            __syncwarp();
            const bool has_nxt = (p < 3) || (blk + 1 < blk_end);
            if (has_nxt && load_ok) pref_a = fq2_ld_stream_u4(w_ptr);
            if (has_nxt && load_ok2) pref_b = fq2_ld_stream_u4(w_ptr2);
            w_ptr += step2_u4;
            w_ptr2 += step2_u4;
            const uint4 x0 = *reinterpret_cast<const uint4*>(x_blk + (p << 5));
            const uint4 x1 = *reinterpret_cast<const uint4*>(x_blk + (p << 5) + 16);
            uint32_t q0, q1, q2, q3;
            decode_row_16<CODE_U8, true>(sm_b + ti * kTileStride, plan, q0, q1, q2, q3);
            acc_blk = dp4a_s8s8(x0.x, q0, acc_blk);
            acc_blk = dp4a_s8s8(x0.y, q1, acc_blk);
            acc_blk = dp4a_s8s8(x0.z, q2, acc_blk);
            acc_blk = dp4a_s8s8(x0.w, q3, acc_blk);
            decode_row_16<CODE_U8, true>(sm_b + kPairStride + ti * kTileStride, plan, q0, q1, q2, q3);
            acc_blk = dp4a_s8s8(x1.x, q0, acc_blk);
            acc_blk = dp4a_s8s8(x1.y, q1, acc_blk);
            acc_blk = dp4a_s8s8(x1.z, q2, acc_blk);
            acc_blk = dp4a_s8s8(x1.w, q3, acc_blk);
          }
          f_acc = fmaf(__ldg(x_scale + blk), static_cast<float>(acc_blk), f_acc);
        }
      } else {
        const int pair_total = (blk_end - blk_start) << 2;
        int pair_cur = 0;
        uint4 pref0 = load_ok ? fq2_ld_stream_u4(w_ptr) : make_uint4(0u, 0u, 0u, 0u);
        w_ptr += step2_u4;
        uint4 pref1 = (load_ok && pair_total > 1) ? fq2_ld_stream_u4(w_ptr) : make_uint4(0u, 0u, 0u, 0u);
        w_ptr += step2_u4;
        fq2_pdl_wait();

        for (int blk = blk_start; blk < blk_end; ++blk) {
          int32_t acc_blk = 0;
          const int8_t* x_blk = x_i8 + (static_cast<int64_t>(blk) << 7);
#pragma unroll
          for (int p = 0; p < 4; ++p, ++pair_cur) {
            uint32_t* sm_b = sm.tile[warp][p & 1];
            if (load_ok) reinterpret_cast<uint4*>(sm_b)[sm_store_u4] = pref0;
            __syncwarp();
            pref0 = pref1;
            if (pair_cur + 2 < pair_total && load_ok) pref1 = fq2_ld_stream_u4(w_ptr);
            w_ptr += step2_u4;
            const uint4 x0 = *reinterpret_cast<const uint4*>(x_blk + (p << 5));
            const uint4 x1 = *reinterpret_cast<const uint4*>(x_blk + (p << 5) + 16);
            uint32_t q0, q1, q2, q3;
            decode_row_16<CODE_U8, true>(sm_b + ti * kTileStride, plan, q0, q1, q2, q3);
            acc_blk = dp4a_s8s8(x0.x, q0, acc_blk);
            acc_blk = dp4a_s8s8(x0.y, q1, acc_blk);
            acc_blk = dp4a_s8s8(x0.z, q2, acc_blk);
            acc_blk = dp4a_s8s8(x0.w, q3, acc_blk);
            decode_row_16<CODE_U8, true>(sm_b + kPairStride + ti * kTileStride, plan, q0, q1, q2, q3);
            acc_blk = dp4a_s8s8(x1.x, q0, acc_blk);
            acc_blk = dp4a_s8s8(x1.y, q1, acc_blk);
            acc_blk = dp4a_s8s8(x1.z, q2, acc_blk);
            acc_blk = dp4a_s8s8(x1.w, q3, acc_blk);
          }
          f_acc = fmaf(__ldg(x_scale + blk), static_cast<float>(acc_blk), f_acc);
        }
      }
    } else {
      fq2_pdl_wait();
    }

    // Signal dependent consumer kernels early (PDL overlaps consumer launch + cold weight loads with epilogue!).
    fq2_pdl_launch_dependents();

    // In-CTA 2-way K reduction in SMEM (all 256 threads participate uniformly in every __syncthreads!).
    __syncthreads();
    if (half_cta == 1) sm.out[tid128] = f_acc;
    __syncthreads();
    if (half_cta == 0) f_acc += sm.out[tid128];

    if constexpr (!USE_TMA_REDUCE) {
      if (sk_total > 1) {
        float* ws_slot = d_ws + static_cast<int64_t>(nb) * sk_total * 128;
        if (half_cta == 0) fq2_st_cg_f32(ws_slot + sk * 128 + tid128, f_acc);
        __syncthreads();
        if (tid == 0) {
          __threadfence();
          const unsigned int done = atomicInc(d_cnt + nb, static_cast<unsigned int>(sk_total - 1));
          sm_is_last = (done == static_cast<unsigned int>(sk_total - 1)) ? 1 : 0;
        }
        __syncthreads();
        if (!sm_is_last) {
          return;
        }
        if (half_cta == 0) {
          float tot = 0.0f;
          for (int s = 0; s < sk_total; ++s) {
            tot += fq2_ld_cg_f32(ws_slot + s * 128 + tid128);
          }
          f_acc = tot;
        }
      }
    }

    if (!x_wsum && x_sum && (!USE_TMA_REDUCE || sk == 0)) {
      if (warp == 0) {
        double wloc = 0.0;
        for (int blk = lane; blk < n_blks; blk += 32) {
          wloc += static_cast<double>(__ldg(x_scale + blk)) * static_cast<double>(__ldg(x_sum + blk));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) wloc += __shfl_xor_sync(0xFFFFFFFFu, wloc, o);
        if (lane == 0) sm_ws = static_cast<float>(wloc);
      }
      __syncthreads();
    }

    if (half_cta == 0) {
      const float sr_unit = (row < N) ? (__ldg(s_row + row) * unit) : 0.0f;
      const float ws = (!USE_TMA_REDUCE || sk == 0)
                           ? (x_wsum ? __ldg(x_wsum) : (x_sum ? sm_ws : 0.0f))
                           : 0.0f;
      f_acc = sr_unit * fmaf(-Tr::kEffCentre, ws, f_acc);
    }

    if constexpr (USE_TMA_REDUCE) {
      __syncthreads();
      if (half_cta == 0) sm.out[tid128] = f_acc;
      __syncthreads();
      if (fuse_rot128) {
        if (warp == 0) {
          const int base = (nb << 7) + (lane << 2);
          const uint32_t sw = out_signs ? __ldg(out_signs + (base >> 5)) : 0u;
          const int sh = base & 31;
          float r[4];
          r[0] = sm.out[(lane << 2) + 0];
          r[1] = sm.out[(lane << 2) + 1];
          r[2] = sm.out[(lane << 2) + 2];
          r[3] = sm.out[(lane << 2) + 3];
          (void)warp_fwht128_4reg(r, lane);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float v = r[j];
            if ((sw >> (sh + j)) & 1u) v = -v;
            sm.out[(lane << 2) + j] = v;
          }
        }
        __syncthreads();
      }
      const int gr_base = nb << 7;
      const int cols_here = min(128, N - gr_base);
      if (cols_here > 0) {
        vx::arch::blackwell::bw_tma_reduce_add_rows_f32(
            segs.y[0] + gr_base, segs.ldy[0], sm.out, 128, 1, cols_here);
      }
      return;
    }

    if (!fuse_rot128) {
      if (half_cta == 0 && row < N) write_seg_val(segs, 0, row, f_acc, add_to_y);
      return;
    }

    __syncthreads();
    if (half_cta == 0) sm.out[tid128] = f_acc;
    __syncthreads();
    if (warp == 0) {
      const int base = (nb << 7) + (lane << 2);
      const uint32_t sw = out_signs ? __ldg(out_signs + (base >> 5)) : 0u;
      const int sh = base & 31;
      float r[4];
      r[0] = sm.out[(lane << 2) + 0];
      r[1] = sm.out[(lane << 2) + 1];
      r[2] = sm.out[(lane << 2) + 2];
      r[3] = sm.out[(lane << 2) + 3];
      (void)warp_fwht128_4reg(r, lane);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float v = r[j];
        if ((sw >> (sh + j)) & 1u) v = -v;
        write_seg_val(segs, 0, base + j, v, add_to_y);
      }
    }
  }
}

// 3c-opt. Unified Roofline Small-Batch Multi-Row GEMV (`R_BLK in {1, 2, 4, 8}`):
//   - 4 warps (128 threads) = 8 contiguous N-tiles = 128 rows = 1 exact `rot_out=128` block
//   - 1 warp = 2 adjacent N-tiles (32 rows), 1 lane = 1 complete row (16 cols, hoisted `Fitq2RowPlan`)
//   - Single coalesced `LDG.E.128` (`uint4`) or `LDG.E.64` (`uint2`) per `kt` with 2-deep ping-pong SMEM prefetch
//   - Deterministic self-resetting multi-CTA Split-K (`SK >= 1`) saturates all SMs on V100/Ampere/Blackwell
//   - Zero-launch fused `inv_rot128` + `out_signs` + `add_to_y` / `Fitq2OutSeg4` epilogue!
template <uint8_t CODE_U8, int R_BLK>
__global__ void __launch_bounds__(128, 4) fitq2_packed_gemv_roofl_kernel(
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, float unit,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum, const float* __restrict__ x_wsum,
    int R, int N, int K, int b_a8, int sk_total, bool fuse_rot128,
    Fitq2OutSeg4 segs, bool add_to_y,
    float* __restrict__ d_ws, unsigned int* __restrict__ d_cnt) {
  using Tr = CodeTraits2<CODE_U8>;
  constexpr bool kUseU4 = ((Tr::kW & 3) == 0);
  union SmemUnion {
    uint4 align_dummy;
    uint32_t tile[4][2][2 * Tr::kW];
    float out[4][128];
  };
  __shared__ SmemUnion sm;
  __shared__ float sm_ws[R_BLK];
  __shared__ int sm_is_last;

  const int nb = static_cast<int>(blockIdx.x);
  const int sk = static_cast<int>(blockIdx.y);
  const int m0 = static_cast<int>(blockIdx.z) * R_BLK;
  if (m0 >= R) return;
  const int m_here = min(R_BLK, R - m0);
  const int n_blk128 = static_cast<int>(gridDim.x);
  const int NT = N >> 4;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int ti = lane >> 4;
  const int lr = lane & 15;
  const int nt_base = (nb << 3) + (warp << 1);
  const int row = (nb << 7) + tid;

  const int n_blks = K / b_a8;
  const int kt_per_blk = b_a8 >> 4;
  const int blk_start = (sk_total > 1) ? ((n_blks * sk) / sk_total) : 0;
  const int blk_end = (sk_total > 1) ? ((n_blks * (sk + 1)) / sk_total) : n_blks;

  float f_acc[R_BLK];
#pragma unroll
  for (int mi = 0; mi < R_BLK; ++mi) f_acc[mi] = 0.0f;

  if (nt_base < NT && blk_start < blk_end) {
    const bool has_second = (nt_base + 1 < NT);
    const Fitq2RowPlan<CODE_U8> plan = Fitq2RowPlan<CODE_U8>::make(lr);
    const int kt_start = blk_start * kt_per_blk;
    const int kt_end = blk_end * kt_per_blk;
    const int64_t tile_stride_w = static_cast<int64_t>(NT) * Tr::kW;

    if constexpr (kUseU4) {
      const int n_u4 = has_second ? (Tr::kW >> 1) : (Tr::kW >> 2);
      const int64_t step_u4 = tile_stride_w >> 2;
      const uint4* w_ptr = reinterpret_cast<const uint4*>(
          streams + (static_cast<int64_t>(kt_start) * NT + nt_base) * Tr::kW);
      uint4 pref = (lane < n_u4) ? __ldg(w_ptr + lane) : make_uint4(0u, 0u, 0u, 0u);
      int kt_cur = kt_start;
      int buf = 0;
      for (int blk = blk_start; blk < blk_end; ++blk) {
        int32_t acc_blk[R_BLK];
#pragma unroll
        for (int mi = 0; mi < R_BLK; ++mi) acc_blk[mi] = 0;
        for (int dt = 0; dt < kt_per_blk; ++dt, ++kt_cur, buf ^= 1) {
          if (lane < n_u4) {
            reinterpret_cast<uint4*>(sm.tile[warp][buf])[lane] = pref;
          }
          __syncwarp();
          w_ptr += step_u4;
          if (kt_cur + 1 < kt_end && lane < n_u4) {
            pref = __ldg(w_ptr + lane);
          }
          uint32_t q0, q1, q2, q3;
          decode_row_16<CODE_U8, true>(sm.tile[warp][buf] + ti * Tr::kW, plan, q0, q1, q2, q3);
          const int k_off = kt_cur << 4;
#pragma unroll
          for (int mi = 0; mi < R_BLK; ++mi) {
            if (mi < m_here) {
              const uint4 xv = *reinterpret_cast<const uint4*>(
                  x_i8 + static_cast<int64_t>(m0 + mi) * K + k_off);
              acc_blk[mi] = dp4a_s8s8(xv.x, q0, acc_blk[mi]);
              acc_blk[mi] = dp4a_s8s8(xv.y, q1, acc_blk[mi]);
              acc_blk[mi] = dp4a_s8s8(xv.z, q2, acc_blk[mi]);
              acc_blk[mi] = dp4a_s8s8(xv.w, q3, acc_blk[mi]);
            }
          }
        }
#pragma unroll
        for (int mi = 0; mi < R_BLK; ++mi) {
          if (mi < m_here) {
            const float sc = __ldg(x_scale + static_cast<int64_t>(m0 + mi) * n_blks + blk);
            f_acc[mi] = fmaf(sc, static_cast<float>(acc_blk[mi]), f_acc[mi]);
          }
        }
      }
    } else {
      const int n_u2 = has_second ? Tr::kW : (Tr::kW >> 1);
      const int64_t step_u2 = tile_stride_w >> 1;
      const uint2* w_ptr = reinterpret_cast<const uint2*>(
          streams + (static_cast<int64_t>(kt_start) * NT + nt_base) * Tr::kW);
      uint2 pref = (lane < n_u2) ? __ldg(w_ptr + lane) : make_uint2(0u, 0u);
      int kt_cur = kt_start;
      int buf = 0;
      for (int blk = blk_start; blk < blk_end; ++blk) {
        int32_t acc_blk[R_BLK];
#pragma unroll
        for (int mi = 0; mi < R_BLK; ++mi) acc_blk[mi] = 0;
        for (int dt = 0; dt < kt_per_blk; ++dt, ++kt_cur, buf ^= 1) {
          if (lane < n_u2) {
            reinterpret_cast<uint2*>(sm.tile[warp][buf])[lane] = pref;
          }
          __syncwarp();
          w_ptr += step_u2;
          if (kt_cur + 1 < kt_end && lane < n_u2) {
            pref = __ldg(w_ptr + lane);
          }
          uint32_t q0, q1, q2, q3;
          decode_row_16<CODE_U8, true>(sm.tile[warp][buf] + ti * Tr::kW, plan, q0, q1, q2, q3);
          const int k_off = kt_cur << 4;
#pragma unroll
          for (int mi = 0; mi < R_BLK; ++mi) {
            if (mi < m_here) {
              const uint4 xv = *reinterpret_cast<const uint4*>(
                  x_i8 + static_cast<int64_t>(m0 + mi) * K + k_off);
              acc_blk[mi] = dp4a_s8s8(xv.x, q0, acc_blk[mi]);
              acc_blk[mi] = dp4a_s8s8(xv.y, q1, acc_blk[mi]);
              acc_blk[mi] = dp4a_s8s8(xv.z, q2, acc_blk[mi]);
              acc_blk[mi] = dp4a_s8s8(xv.w, q3, acc_blk[mi]);
            }
          }
        }
#pragma unroll
        for (int mi = 0; mi < R_BLK; ++mi) {
          if (mi < m_here) {
            const float sc = __ldg(x_scale + static_cast<int64_t>(m0 + mi) * n_blks + blk);
            f_acc[mi] = fmaf(sc, static_cast<float>(acc_blk[mi]), f_acc[mi]);
          }
        }
      }
    }
  }

  // Deterministic self-resetting Split-K reduction across CTAs (zero host sync, CUDA-Graph safe!)
  if (sk_total > 1) {
    const int slot = static_cast<int>(blockIdx.z) * n_blk128 + nb;
    float* ws_slot = d_ws + static_cast<int64_t>(slot) * sk_total * R_BLK * 128;
#pragma unroll
    for (int mi = 0; mi < R_BLK; ++mi) {
      if (mi < m_here) {
        ws_slot[(sk * R_BLK + mi) * 128 + tid] = f_acc[mi];
      }
    }
    __syncthreads();
    __threadfence();
    if (tid == 0) {
      const unsigned int done = atomicAdd(d_cnt + slot, 1u);
      sm_is_last = (done == static_cast<unsigned int>(sk_total - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!sm_is_last) return;
    if (tid == 0) d_cnt[slot] = 0u;
#pragma unroll
    for (int mi = 0; mi < R_BLK; ++mi) {
      if (mi < m_here) {
        float tot = 0.0f;
        for (int s = 0; s < sk_total; ++s) {
          tot += ws_slot[(s * R_BLK + mi) * 128 + tid];
        }
        f_acc[mi] = tot;
      }
    }
  }

  // Weighted activation sum `ws[mi]` (fast O(1) read if `x_wsum` provided; warp-0 fallback if nullptr)
  if (!x_wsum && x_sum) {
    if (warp == 0) {
#pragma unroll
      for (int mi = 0; mi < R_BLK; ++mi) {
        if (mi < m_here) {
          double wloc = 0.0;
          const int64_t off = static_cast<int64_t>(m0 + mi) * n_blks;
          for (int blk = lane; blk < n_blks; blk += 32) {
            wloc += static_cast<double>(__ldg(x_scale + off + blk)) *
                    static_cast<double>(__ldg(x_sum + off + blk));
          }
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) wloc += __shfl_xor_sync(0xFFFFFFFFu, wloc, o);
          if (lane == 0) sm_ws[mi] = static_cast<float>(wloc);
        }
      }
    }
    __syncthreads();
  }

  const float sr_unit = (row < N) ? (__ldg(s_row + row) * unit) : 0.0f;
#pragma unroll
  for (int mi = 0; mi < R_BLK; ++mi) {
    if (mi < m_here) {
      const float ws = x_wsum ? __ldg(x_wsum + m0 + mi) : (x_sum ? sm_ws[mi] : 0.0f);
      f_acc[mi] = sr_unit * fmaf(-Tr::kEffCentre, ws, f_acc[mi]);
    }
  }

  if (!fuse_rot128) {
    if (row < N) {
#pragma unroll
      for (int mi = 0; mi < R_BLK; ++mi) {
        if (mi < m_here) write_seg_val(segs, m0 + mi, row, f_acc[mi], add_to_y);
      }
    }
    return;
  }

  // Fused `inv_rot128` + `out_signs` + `add_to_y` / `Fitq2OutSeg4` directly in SMEM/registers!
  __syncthreads();
  const int base = (nb << 7) + (lane << 2);
  const uint32_t sw = out_signs ? __ldg(out_signs + (base >> 5)) : 0u;
  const int sh = base & 31;
  for (int m_pass = 0; m_pass < R_BLK; m_pass += 4) {
    if (m_pass >= m_here) break;
    if (m_pass > 0) __syncthreads();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (m_pass + k < m_here) sm.out[k][tid] = f_acc[m_pass + k];
    }
    __syncthreads();
    const int mi = m_pass + warp;
    if (mi < m_here) {
      float r[4];
      r[0] = sm.out[warp][(lane << 2) + 0];
      r[1] = sm.out[warp][(lane << 2) + 1];
      r[2] = sm.out[warp][(lane << 2) + 2];
      r[3] = sm.out[warp][(lane << 2) + 3];
      (void)warp_fwht128_4reg(r, lane);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float v = r[j];
        if ((sw >> (sh + j)) & 1u) v = -v;
        write_seg_val(segs, m0 + mi, base + j, v, add_to_y);
      }
    }
  }
}

// 3c-lm. Fused Packed FITQ 2.0 LM-Head Argmax Stage 1 (`rot_out == 1`, zero full-vocab logit writeback!):
//        4 warps = 8 N-tiles = 128 vocab rows/CTA, 0-bank-conflict stride 48 + 2-KT pair streaming (`R_BLK == 1`!).
template <uint8_t CODE_U8, int R_BLK>
__global__ void __launch_bounds__(128, (R_BLK == 1) ? 8 : 4) fitq2_packed_lm_argmax_s1_kernel(
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row, float unit,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum, const float* __restrict__ x_wsum,
    int R, int V, int v0_offset, int K, int b_a8, int n_vblks,
    float output_multiplier, float final_logit_softcap,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
  using Tr = CodeTraits2<CODE_U8>;
  constexpr bool kUseU4 = ((Tr::kW & 3) == 0);
  constexpr int kTileStride = (Tr::kW <= 16) ? 16 : 48;
  constexpr int kPairStride = 2 * kTileStride;
  constexpr bool kCanPair = (R_BLK == 1) && kUseU4 && (Tr::kW <= 48);
  constexpr int kBufWords = kCanPair ? (2 * kPairStride) : kPairStride;
  union SmemUnion {
    uint4 align_dummy;
    uint32_t tile[4][2][kBufWords];
  };
  __shared__ SmemUnion sm;
  __shared__ float sm_v[4];
  __shared__ int32_t sm_i[4];
  __shared__ float sm_ws[R_BLK];

  const int vblk = static_cast<int>(blockIdx.x);
  const int m0 = static_cast<int>(blockIdx.y) * R_BLK;
  if (m0 >= R) return;
  const int m_here = min(R_BLK, R - m0);
  const int NT = V >> 4;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int ti = lane >> 4;
  const int lr = lane & 15;
  const int nt_base = (vblk << 3) + (warp << 1);
  const int row = (vblk << 7) + tid;

  const int n_blks = K / b_a8;
  const int kt_per_blk = b_a8 >> 4;
  const int kt_end = n_blks * kt_per_blk;

  float f_acc[R_BLK];
#pragma unroll
  for (int mi = 0; mi < R_BLK; ++mi) f_acc[mi] = 0.0f;

  if (nt_base < NT) {
    const bool has_second = (nt_base + 1 < NT);
    const Fitq2RowPlan<CODE_U8> plan = Fitq2RowPlan<CODE_U8>::make(lr);
    const int64_t tile_stride_w = static_cast<int64_t>(NT) * Tr::kW;
    if constexpr (kCanPair) {
      if (b_a8 == 128) {
        constexpr int kU4Tile = Tr::kW >> 2;
        constexpr int kU4Pair = kU4Tile << 1;
        constexpr int kU4Pair2 = kU4Pair << 1;
        constexpr bool kTwoPassU4 = (kU4Pair2 > 32);
        const int kp_l = (lane >= kU4Pair) ? 1 : 0;
        const int rem_l = lane - kp_l * kU4Pair;
        const int sti_l = (rem_l >= kU4Tile) ? 1 : 0;
        const int su4_l = rem_l - sti_l * kU4Tile;
        const bool load_ok = (lane < kU4Pair2) && (sti_l == 0 || has_second);
        const int sm_store_u4 = ((kp_l * kPairStride + sti_l * kTileStride) >> 2) + su4_l;
        const int64_t step_u4 = tile_stride_w >> 2;
        const int64_t step2_u4 = step_u4 << 1;
        const uint4* w_base_u4 = reinterpret_cast<const uint4*>(
            streams + static_cast<int64_t>(nt_base) * Tr::kW);
        const uint4* w_ptr = w_base_u4 + (kp_l ? step_u4 : 0) + rem_l;
        const int8_t* x_row = x_i8 + static_cast<int64_t>(m0) * K;
        const float* sc_row = x_scale + static_cast<int64_t>(m0) * n_blks;

        if constexpr (kTwoPassU4) {
          const int idx2 = lane + 32;
          const int rem2 = idx2 - kU4Pair;
          const int sti2 = (rem2 >= kU4Tile) ? 1 : 0;
          const int su4_2 = rem2 - sti2 * kU4Tile;
          const bool load_ok2 = (idx2 < kU4Pair2) && (sti2 == 0 || has_second);
          const int sm_store_u4_2 = ((kPairStride + sti2 * kTileStride) >> 2) + su4_2;
          const uint4* w_ptr2 = w_base_u4 + step_u4 + rem2;
          uint4 pref_a = load_ok ? fq2_ld_stream_u4(w_ptr) : make_uint4(0u, 0u, 0u, 0u);
          uint4 pref_b = load_ok2 ? fq2_ld_stream_u4(w_ptr2) : make_uint4(0u, 0u, 0u, 0u);
          w_ptr += step2_u4;
          w_ptr2 += step2_u4;
          for (int blk = 0; blk < n_blks; ++blk) {
            int32_t acc_blk = 0;
            const int8_t* x_blk = x_row + (static_cast<int64_t>(blk) << 7);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              uint32_t* sm_b = sm.tile[warp][p & 1];
              if (load_ok) reinterpret_cast<uint4*>(sm_b)[sm_store_u4] = pref_a;
              if (load_ok2) reinterpret_cast<uint4*>(sm_b)[sm_store_u4_2] = pref_b;
              __syncwarp();
              const bool has_nxt = (p < 3) || (blk + 1 < n_blks);
              if (has_nxt && load_ok) pref_a = fq2_ld_stream_u4(w_ptr);
              if (has_nxt && load_ok2) pref_b = fq2_ld_stream_u4(w_ptr2);
              w_ptr += step2_u4;
              w_ptr2 += step2_u4;
              const uint4 x0 = *reinterpret_cast<const uint4*>(x_blk + (p << 5));
              const uint4 x1 = *reinterpret_cast<const uint4*>(x_blk + (p << 5) + 16);
              uint32_t q0, q1, q2, q3;
              decode_row_16<CODE_U8, true>(sm_b + ti * kTileStride, plan, q0, q1, q2, q3);
              acc_blk = dp4a_s8s8(x0.x, q0, acc_blk);
              acc_blk = dp4a_s8s8(x0.y, q1, acc_blk);
              acc_blk = dp4a_s8s8(x0.z, q2, acc_blk);
              acc_blk = dp4a_s8s8(x0.w, q3, acc_blk);
              decode_row_16<CODE_U8, true>(sm_b + kPairStride + ti * kTileStride, plan, q0, q1, q2, q3);
              acc_blk = dp4a_s8s8(x1.x, q0, acc_blk);
              acc_blk = dp4a_s8s8(x1.y, q1, acc_blk);
              acc_blk = dp4a_s8s8(x1.z, q2, acc_blk);
              acc_blk = dp4a_s8s8(x1.w, q3, acc_blk);
            }
            f_acc[0] = fmaf(__ldg(sc_row + blk), static_cast<float>(acc_blk), f_acc[0]);
          }
        } else {
          const int pair_total = n_blks << 2;
          int pair_cur = 0;
          uint4 pref0 = load_ok ? fq2_ld_stream_u4(w_ptr) : make_uint4(0u, 0u, 0u, 0u);
          w_ptr += step2_u4;
          uint4 pref1 = (load_ok && pair_total > 1) ? fq2_ld_stream_u4(w_ptr) : make_uint4(0u, 0u, 0u, 0u);
          w_ptr += step2_u4;
          for (int blk = 0; blk < n_blks; ++blk) {
            int32_t acc_blk = 0;
            const int8_t* x_blk = x_row + (static_cast<int64_t>(blk) << 7);
#pragma unroll
            for (int p = 0; p < 4; ++p, ++pair_cur) {
              uint32_t* sm_b = sm.tile[warp][p & 1];
              if (load_ok) reinterpret_cast<uint4*>(sm_b)[sm_store_u4] = pref0;
              __syncwarp();
              pref0 = pref1;
              if (pair_cur + 2 < pair_total && load_ok) pref1 = fq2_ld_stream_u4(w_ptr);
              w_ptr += step2_u4;
              const uint4 x0 = *reinterpret_cast<const uint4*>(x_blk + (p << 5));
              const uint4 x1 = *reinterpret_cast<const uint4*>(x_blk + (p << 5) + 16);
              uint32_t q0, q1, q2, q3;
              decode_row_16<CODE_U8, true>(sm_b + ti * kTileStride, plan, q0, q1, q2, q3);
              acc_blk = dp4a_s8s8(x0.x, q0, acc_blk);
              acc_blk = dp4a_s8s8(x0.y, q1, acc_blk);
              acc_blk = dp4a_s8s8(x0.z, q2, acc_blk);
              acc_blk = dp4a_s8s8(x0.w, q3, acc_blk);
              decode_row_16<CODE_U8, true>(sm_b + kPairStride + ti * kTileStride, plan, q0, q1, q2, q3);
              acc_blk = dp4a_s8s8(x1.x, q0, acc_blk);
              acc_blk = dp4a_s8s8(x1.y, q1, acc_blk);
              acc_blk = dp4a_s8s8(x1.z, q2, acc_blk);
              acc_blk = dp4a_s8s8(x1.w, q3, acc_blk);
            }
            f_acc[0] = fmaf(__ldg(sc_row + blk), static_cast<float>(acc_blk), f_acc[0]);
          }
        }
      } else {
        constexpr int kU4Tile = Tr::kW >> 2;
        constexpr int kU4Pair = kU4Tile << 1;
        const int sti_l = (lane >= kU4Tile) ? 1 : 0;
        const int su4_l = lane - sti_l * kU4Tile;
        const bool load_ok = (lane < kU4Pair) && (sti_l == 0 || has_second);
        const int sm_store_u4 = ((sti_l * kTileStride) >> 2) + su4_l;
        const int64_t step_u4 = tile_stride_w >> 2;
        const uint4* w_ptr = reinterpret_cast<const uint4*>(
            streams + static_cast<int64_t>(nt_base) * Tr::kW) + lane;
        uint4 pref0 = load_ok ? fq2_ld_stream_u4(w_ptr) : make_uint4(0u, 0u, 0u, 0u);
        w_ptr += step_u4;
        uint4 pref1 = (kt_end > 1 && load_ok) ? fq2_ld_stream_u4(w_ptr) : make_uint4(0u, 0u, 0u, 0u);
        w_ptr += step_u4;
        int kt_cur = 0;
        int buf = 0;
        for (int blk = 0; blk < n_blks; ++blk) {
          int32_t acc_blk = 0;
          for (int dt = 0; dt < kt_per_blk; ++dt, ++kt_cur, buf ^= 1) {
            uint32_t* sm_b = sm.tile[warp][buf];
            if (load_ok) reinterpret_cast<uint4*>(sm_b)[sm_store_u4] = pref0;
            __syncwarp();
            pref0 = pref1;
            if (kt_cur + 2 < kt_end && load_ok) pref1 = fq2_ld_stream_u4(w_ptr);
            w_ptr += step_u4;
            uint32_t q0, q1, q2, q3;
            decode_row_16<CODE_U8, true>(sm_b + ti * kTileStride, plan, q0, q1, q2, q3);
            const uint4 xv = *reinterpret_cast<const uint4*>(
                x_i8 + static_cast<int64_t>(m0) * K + (kt_cur << 4));
            acc_blk = dp4a_s8s8(xv.x, q0, acc_blk);
            acc_blk = dp4a_s8s8(xv.y, q1, acc_blk);
            acc_blk = dp4a_s8s8(xv.z, q2, acc_blk);
            acc_blk = dp4a_s8s8(xv.w, q3, acc_blk);
          }
          f_acc[0] = fmaf(__ldg(x_scale + static_cast<int64_t>(m0) * n_blks + blk),
                          static_cast<float>(acc_blk), f_acc[0]);
        }
      }
    } else if constexpr (kUseU4) {
      constexpr int kU4Tile = Tr::kW >> 2;
      constexpr int kU4Pair = kU4Tile << 1;
      const int sti_l = (lane >= kU4Tile) ? 1 : 0;
      const int su4_l = lane - sti_l * kU4Tile;
      const bool load_ok = (lane < kU4Pair) && (sti_l == 0 || has_second);
      const int sm_store_u4 = ((sti_l * kTileStride) >> 2) + su4_l;
      const int64_t step_u4 = tile_stride_w >> 2;
      const uint4* w_ptr = reinterpret_cast<const uint4*>(
          streams + static_cast<int64_t>(nt_base) * Tr::kW) + lane;
      uint4 pref0 = load_ok ? fq2_ld_stream_u4(w_ptr) : make_uint4(0u, 0u, 0u, 0u);
      w_ptr += step_u4;
      uint4 pref1 = (kt_end > 1 && load_ok) ? fq2_ld_stream_u4(w_ptr) : make_uint4(0u, 0u, 0u, 0u);
      w_ptr += step_u4;
      int kt_cur = 0;
      int buf = 0;
      for (int blk = 0; blk < n_blks; ++blk) {
        int32_t acc_blk[R_BLK];
#pragma unroll
        for (int mi = 0; mi < R_BLK; ++mi) acc_blk[mi] = 0;
        for (int dt = 0; dt < kt_per_blk; ++dt, ++kt_cur, buf ^= 1) {
          uint32_t* sm_b = sm.tile[warp][buf];
          if (load_ok) reinterpret_cast<uint4*>(sm_b)[sm_store_u4] = pref0;
          __syncwarp();
          pref0 = pref1;
          if (kt_cur + 2 < kt_end && load_ok) pref1 = fq2_ld_stream_u4(w_ptr);
          w_ptr += step_u4;
          uint32_t q0, q1, q2, q3;
          decode_row_16<CODE_U8, true>(sm_b + ti * kTileStride, plan, q0, q1, q2, q3);
          const int k_off = kt_cur << 4;
#pragma unroll
          for (int mi = 0; mi < R_BLK; ++mi) {
            if (mi < m_here) {
              const uint4 xv = *reinterpret_cast<const uint4*>(
                  x_i8 + static_cast<int64_t>(m0 + mi) * K + k_off);
              acc_blk[mi] = dp4a_s8s8(xv.x, q0, acc_blk[mi]);
              acc_blk[mi] = dp4a_s8s8(xv.y, q1, acc_blk[mi]);
              acc_blk[mi] = dp4a_s8s8(xv.z, q2, acc_blk[mi]);
              acc_blk[mi] = dp4a_s8s8(xv.w, q3, acc_blk[mi]);
            }
          }
        }
#pragma unroll
        for (int mi = 0; mi < R_BLK; ++mi) {
          if (mi < m_here) {
            const float sc = __ldg(x_scale + static_cast<int64_t>(m0 + mi) * n_blks + blk);
            f_acc[mi] = fmaf(sc, static_cast<float>(acc_blk[mi]), f_acc[mi]);
          }
        }
      }
    } else {
      constexpr int kU2Tile = Tr::kW >> 1;
      constexpr int kU2Pair = Tr::kW;
      const int sti_l = (lane >= kU2Tile) ? 1 : 0;
      const int su2_l = lane - sti_l * kU2Tile;
      const bool load_ok = (lane < kU2Pair) && (sti_l == 0 || has_second);
      const int sm_store_u2 = ((sti_l * kTileStride) >> 1) + su2_l;
      const int64_t step_u2 = tile_stride_w >> 1;
      const uint2* w_ptr = reinterpret_cast<const uint2*>(
          streams + static_cast<int64_t>(nt_base) * Tr::kW) + lane;
      uint2 pref = load_ok ? __ldg(w_ptr) : make_uint2(0u, 0u);
      int kt_cur = 0;
      int buf = 0;
      for (int blk = 0; blk < n_blks; ++blk) {
        int32_t acc_blk[R_BLK];
#pragma unroll
        for (int mi = 0; mi < R_BLK; ++mi) acc_blk[mi] = 0;
        for (int dt = 0; dt < kt_per_blk; ++dt, ++kt_cur, buf ^= 1) {
          uint32_t* sm_b = sm.tile[warp][buf];
          if (load_ok) reinterpret_cast<uint2*>(sm_b)[sm_store_u2] = pref;
          __syncwarp();
          w_ptr += step_u2;
          if (kt_cur + 1 < kt_end && load_ok) pref = __ldg(w_ptr);
          uint32_t q0, q1, q2, q3;
          decode_row_16<CODE_U8, true>(sm_b + ti * kTileStride, plan, q0, q1, q2, q3);
          const int k_off = kt_cur << 4;
#pragma unroll
          for (int mi = 0; mi < R_BLK; ++mi) {
            if (mi < m_here) {
              const uint4 xv = *reinterpret_cast<const uint4*>(
                  x_i8 + static_cast<int64_t>(m0 + mi) * K + k_off);
              acc_blk[mi] = dp4a_s8s8(xv.x, q0, acc_blk[mi]);
              acc_blk[mi] = dp4a_s8s8(xv.y, q1, acc_blk[mi]);
              acc_blk[mi] = dp4a_s8s8(xv.z, q2, acc_blk[mi]);
              acc_blk[mi] = dp4a_s8s8(xv.w, q3, acc_blk[mi]);
            }
          }
        }
#pragma unroll
        for (int mi = 0; mi < R_BLK; ++mi) {
          if (mi < m_here) {
            const float sc = __ldg(x_scale + static_cast<int64_t>(m0 + mi) * n_blks + blk);
            f_acc[mi] = fmaf(sc, static_cast<float>(acc_blk[mi]), f_acc[mi]);
          }
        }
      }
    }
  }

  if (!x_wsum && x_sum) {
    if (warp == 0) {
#pragma unroll
      for (int mi = 0; mi < R_BLK; ++mi) {
        if (mi < m_here) {
          double wloc = 0.0;
          const int64_t off = static_cast<int64_t>(m0 + mi) * n_blks;
          for (int blk = lane; blk < n_blks; blk += 32) {
            wloc += static_cast<double>(__ldg(x_scale + off + blk)) *
                    static_cast<double>(__ldg(x_sum + off + blk));
          }
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) wloc += __shfl_xor_sync(0xFFFFFFFFu, wloc, o);
          if (lane == 0) sm_ws[mi] = static_cast<float>(wloc);
        }
      }
    }
    __syncthreads();
  }

  const float sr_unit = (row < V) ? (__ldg(s_row + row) * unit) : 0.0f;
  const int32_t gidx = v0_offset + row;
#pragma unroll
  for (int mi = 0; mi < R_BLK; ++mi) {
    if (mi >= m_here) break;
    float bv = -3.402823466e+38f;
    int32_t bi = 0x7FFFFFFF;
    if (row < V) {
      const float ws = x_wsum ? __ldg(x_wsum + m0 + mi) : (x_sum ? sm_ws[mi] : 0.0f);
      bv = sr_unit * fmaf(-Tr::kEffCentre, ws, f_acc[mi]) * output_multiplier;
      if (final_logit_softcap > 0.0f) {
        bv = final_logit_softcap * tanhf(bv / final_logit_softcap);
      }
      bi = gidx;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
      sm_v[warp] = bv;
      sm_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
      float fv = (lane < 4) ? sm_v[lane] : -3.402823466e+38f;
      int32_t fi = (lane < 4) ? sm_i[lane] : 0x7FFFFFFF;
#pragma unroll
      for (int o = 2; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, fv, o);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, fi, o);
        if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
      }
      if (lane == 0) {
        blk_val[static_cast<int64_t>(m0 + mi) * n_vblks + vblk] = fv;
        blk_idx[static_cast<int64_t>(m0 + mi) * n_vblks + vblk] = fi;
      }
    }
    if (mi + 1 < m_here) __syncthreads();
  }
}

// 3d. Batched Tiled Prefill / SpecDecode GEMM (`M > 1`, `BM in {16, 32}`, `BN = 64` = 4 N-tiles, 256 threads):
//     - Contiguous `input_major` burst load of 4 N-tiles
//     - 1 thread = 1 quad (4 weights) branch-free parallel decode into `sm_W[64][4]`
//     - Reuses every decoded weight tile across `BM` tokens via `dp4a.s32.s32` (`1x4` or `2x4` register tile)
//     - Strict `0 B` spill across all 15 codes on `sm_70..sm_121a`!
template <uint8_t CODE_U8, int BM>
__global__ void __launch_bounds__(256, 2) fitq2_packed_gemm_dp4a_kernel(
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row, float unit,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum, const float* __restrict__ x_wsum,
    int R, int N, int K, int b_a8, Fitq2OutSeg4 segs, bool add_to_y) {
  using Tr = CodeTraits2<CODE_U8>;
  static_assert(BM == 16 || BM == 32, "BM must be 16 or 32");
  constexpr int kMR = BM / 16;  // 1 or 2 tokens per thread

  __shared__ uint32_t sm_raw[4 * Tr::kW];
  __shared__ uint32_t sm_W[64][4];
  __shared__ uint32_t sm_X[BM][4];

  const int nt0 = static_cast<int>(blockIdx.x) << 2;
  const int NT = N >> 4;
  if (nt0 >= NT) return;
  const int n_tiles_here = min(4, NT - nt0);
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  if (m0 >= R) return;
  const int m_here = min(BM, R - m0);

  const int tid = static_cast<int>(threadIdx.x);
  const int tm = tid >> 4;     // 0..15
  const int tn = tid & 15;     // 0..15 (owns rows tn*4 + 0..3)

  // Decode mapping: 256 threads = 4 tiles * 16 rows * 4 quads
  const int dec_ti = tid >> 6;          // 0..3
  const int dec_lr = (tid >> 2) & 15;   // 0..15
  const int dec_c4 = tid & 3;           // 0..3

  const int n_blks = K / b_a8;
  const int kt_per_blk = b_a8 >> 4;

  float facc[kMR][4];
  float wsum_loc[kMR];
#pragma unroll
  for (int mi = 0; mi < kMR; ++mi) {
    wsum_loc[mi] = 0.0f;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) facc[mi][ni] = 0.0f;
  }

  const int raw_words = n_tiles_here * Tr::kW;
  for (int blk = 0; blk < n_blks; ++blk) {
    int32_t acc[kMR][4];
#pragma unroll
    for (int mi = 0; mi < kMR; ++mi) {
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = 0;
    }

    const int kt0 = blk * kt_per_blk;
    for (int dt = 0; dt < kt_per_blk; ++dt) {
      const int kt = kt0 + dt;
      // 1) Coalesced contiguous burst load of 4 N-tiles (input_major!)
      const uint32_t* w_base = streams + (static_cast<int64_t>(kt) * NT + nt0) * Tr::kW;
      for (int i = tid; i < raw_words; i += 256) {
        sm_raw[i] = __ldg(w_base + i);
      }
      // 2) Load BM x 16 activations into sm_X[BM][4]
      if constexpr (BM == 16) {
        if (tid < 64) {
          const int lm = tid >> 2;
          const int lc = tid & 3;
          sm_X[lm][lc] = (lm < m_here)
                             ? __ldg(reinterpret_cast<const uint32_t*>(
                                   x_i8 + static_cast<int64_t>(m0 + lm) * K + (kt << 4) + (lc << 2)))
                             : 0u;
        }
      } else {
        if (tid < 128) {
          const int lm = tid >> 2;
          const int lc = tid & 3;
          sm_X[lm][lc] = (lm < m_here)
                             ? __ldg(reinterpret_cast<const uint32_t*>(
                                   x_i8 + static_cast<int64_t>(m0 + lm) * K + (kt << 4) + (lc << 2)))
                             : 0u;
        }
      }
      __syncthreads();

      // 3) Parallel branch-free 1-quad-per-thread decode into sm_W[64][4]
      if (dec_ti < n_tiles_here) {
        sm_W[(dec_ti << 4) + dec_lr][dec_c4] =
            decode_tile_quad<CODE_U8, true>(sm_raw + dec_ti * Tr::kW, dec_lr, dec_c4);
      } else {
        sm_W[(dec_ti << 4) + dec_lr][dec_c4] = 0u;
      }
      __syncthreads();

      // 4) Register-tiled signed s8 x s8 dp4a compute (32x weight reuse!)
      const int nr0 = tn << 2;
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        const uint32_t w0 = sm_W[nr0 + 0][kc];
        const uint32_t w1 = sm_W[nr0 + 1][kc];
        const uint32_t w2 = sm_W[nr0 + 2][kc];
        const uint32_t w3 = sm_W[nr0 + 3][kc];
#pragma unroll
        for (int mi = 0; mi < kMR; ++mi) {
          const uint32_t xv = sm_X[tm + mi * 16][kc];
          acc[mi][0] = dp4a_s8s8(xv, w0, acc[mi][0]);
          acc[mi][1] = dp4a_s8s8(xv, w1, acc[mi][1]);
          acc[mi][2] = dp4a_s8s8(xv, w2, acc[mi][2]);
          acc[mi][3] = dp4a_s8s8(xv, w3, acc[mi][3]);
        }
      }
      __syncthreads();
    }

    // Fold Block-`b_a8` scale once per `b_a8` K-elements!
#pragma unroll
    for (int mi = 0; mi < kMR; ++mi) {
      const int lm = tm + mi * 16;
      if (lm < m_here) {
        const float sc = __ldg(x_scale + static_cast<int64_t>(m0 + lm) * n_blks + blk);
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          facc[mi][ni] = fmaf(sc, static_cast<float>(acc[mi][ni]), facc[mi][ni]);
        }
        if (!x_wsum && x_sum) {
          wsum_loc[mi] = fmaf(sc, static_cast<float>(__ldg(x_sum + static_cast<int64_t>(m0 + lm) * n_blks + blk)),
                              wsum_loc[mi]);
        }
      }
    }
  }

  // Factored-centre epilogue with unconditional FP32 s_row
  const int row0 = (nt0 << 4) + (tn << 2);
#pragma unroll
  for (int mi = 0; mi < kMR; ++mi) {
    const int lm = tm + mi * 16;
    if (lm < m_here) {
      const int gm = m0 + lm;
      const float ws = x_wsum ? __ldg(x_wsum + gm) : wsum_loc[mi];
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int gr = row0 + ni;
        if (gr < N) {
          const float val = __ldg(s_row + gr) * unit * fmaf(-Tr::kEffCentre, ws, facc[mi][ni]);
          write_seg_val(segs, gm, gr, val, add_to_y);
        }
      }
    }
  }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
__device__ __forceinline__ void mma_m8n8k4_rc_sm70(
    float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
__device__ __forceinline__ int fq2_hmma_sw32(int r) {
  return (r >> 1) & 7;
}

__device__ __forceinline__ int fq2_hmma_idx32(int r, int k) {
  return (r << 5) + ((((k >> 2) ^ fq2_hmma_sw32(r)) << 2) | (k & 3));
}

template <bool SUB_128>
__device__ __forceinline__ uint2 u8x4_to_half4_exact(uint32_t w) {
  constexpr uint32_t kExp64 = 0x64006400u;                         // FP16(+1024.0)
  constexpr uint32_t kNegB  = SUB_128 ? 0xE480E480u : 0xE400E400u; // FP16(-1152.0) or FP16(-1024.0)
  const __half2 neg_b = *reinterpret_cast<const __half2*>(&kNegB);
  const uint32_t p0 = __byte_perm(w, kExp64, 0x5150u);
  const uint32_t p1 = __byte_perm(w, kExp64, 0x5352u);
  const __half2 h0 = __hadd2(*reinterpret_cast<const __half2*>(&p0), neg_b);
  const __half2 h1 = __hadd2(*reinterpret_cast<const __half2*>(&p1), neg_b);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1));
}
#endif

// 3e-sm70. Volta `sm_70` FP16 Tensor Core (`HMMA.884`, `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32`) Prefill GEMM:
//   - `BM=64, BN=128` (`8` N-tiles = 1 exact `rot_out=128` block!), `BK=32` (`2` K-tiles), 8 warps = 256 threads
//   - Exact `0x6400` `u8/s8 -> FP16` conversion (`0.0` rounding error vs `dp4a` across 128 K-elements!)
//   - Zero-bank-conflict XOR-swizzled `sm_W[128][32]` + `sm_X[64][32]` (`15 KiB` SMEM, 2 barriers/BK=32!)
//   - Next `raw` HBM2 weight burst completely overlapped with `32` `HMMA.884` instructions!
//   - Fused `inv_rot128` + `out_signs` + `add_to_y` / `Fitq2OutSeg4` epilogue (`0` extra launches, `0 B` spills!)
template <uint8_t CODE_U8>
__global__ void __launch_bounds__(256, 2) fitq2_packed_gemm_hmma_sm70_kernel(
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, float unit,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum, const float* __restrict__ x_wsum,
    int R, int N, int K, int b_a8, bool fuse_rot128,
    Fitq2OutSeg4 segs, bool add_to_y) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  using Tr = CodeTraits2<CODE_U8>;
  constexpr bool kUseU4 = ((Tr::kW & 3) == 0);
  // Exact <= 47 KiB static SMEM -> fits default 48 KiB limit and 2 CTAs/SM on Volta 96 KiB SMEM!
  // Staging `facc[64][128]` in SMEM (touched once per 128 K-elements) frees 32 regs -> 0 B spills across all 15 codes!
  struct SmemLayout {
    alignas(16) uint32_t raw[2][8 * Tr::kW];
    alignas(16) __half W[128 * 32];
    alignas(16) __half X[64 * 32];
    alignas(16) float facc[64][128];
  };
  __shared__ SmemLayout sm;

  const int nb = static_cast<int>(blockIdx.x);
  const int nt0 = nb << 3;
  const int NT = N >> 4;
  if (nt0 >= NT) return;
  const int n_tiles_here = min(8, NT - nt0);
  const int m0 = static_cast<int>(blockIdx.y) << 6;
  if (m0 >= R) return;
  const int m_here = min(64, R - m0);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = (warp >> 1) << 4;  // 0, 16, 32, 48
  const int wn = (warp & 1) << 6;   // 0, 64
  const int qp = (lane >> 2) & 3;
  const int j_row = (lane & 3) + ((lane >> 4) << 2);
  const int ra = (lane & 1) + ((lane >> 4) << 2);
  const int c_off = (qp << 3) + (lane & 2);

  // Zero `sm.facc[64][128]` in 1 coalesced vectorized pass (32 float4/thread).
  {
    float4* fp4 = reinterpret_cast<float4*>(sm.facc);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = tid; i < (64 * 128) / 4; i += 256) fp4[i] = z4;
  }

  // Decode mapping: 256 threads = 2 K-tiles * 8 N-tiles * 16 rows -> 1 hoisted `decode_row_16` per thread!
  const int d_sub = tid >> 7;        // 0..1
  const int d_ti = (tid >> 4) & 7;   // 0..7
  const int d_lr = tid & 15;         // 0..15
  const Fitq2RowPlan<CODE_U8> plan = Fitq2RowPlan<CODE_U8>::make(d_lr);

  const int xl_m = tid >> 2;         // 0..63
  const int xl_k8 = (tid & 3) << 3;  // 0, 8, 16, 24

  const int n_blks = K / b_a8;
  const int kt_per_blk = b_a8 >> 4;
  const int raw_words = n_tiles_here * Tr::kW;
  const int raw_u4 = raw_words >> 2;

  auto load_raw_pair = [&](int kt) {
    const uint32_t* w0 = streams + (static_cast<int64_t>(kt) * NT + nt0) * Tr::kW;
    const uint32_t* w1 = w0 + static_cast<int64_t>(NT) * Tr::kW;
    if constexpr (kUseU4) {
      const uint4* w0_4 = reinterpret_cast<const uint4*>(w0);
      const uint4* w1_4 = reinterpret_cast<const uint4*>(w1);
      uint4* s0_4 = reinterpret_cast<uint4*>(sm.raw[0]);
      uint4* s1_4 = reinterpret_cast<uint4*>(sm.raw[1]);
      for (int i = tid; i < raw_u4; i += 256) {
        s0_4[i] = __ldg(w0_4 + i);
        s1_4[i] = __ldg(w1_4 + i);
      }
    } else {
      for (int i = tid; i < raw_words; i += 256) {
        sm.raw[0][i] = __ldg(w0 + i);
        sm.raw[1][i] = __ldg(w1 + i);
      }
    }
  };

  // Prefetch very first raw pair (`kt = 0, 1`) into `sm.raw`.
  if (n_blks > 0 && kt_per_blk >= 2) {
    load_raw_pair(0);
    __syncthreads();
  }

  for (int blk = 0; blk < n_blks; ++blk) {
    float blk_acc[2][2][8];
#pragma unroll
    for (int mh = 0; mh < 2; ++mh)
#pragma unroll
      for (int nh = 0; nh < 2; ++nh)
#pragma unroll
        for (int i = 0; i < 8; ++i) blk_acc[mh][nh][i] = 0.0f;

    const int kt0 = blk * kt_per_blk;
    for (int dt = 0; dt < kt_per_blk; dt += 2) {
      const int kt = kt0 + dt;
      // Phase A: Parallel 256-thread decode `raw -> W[128][32]` (FP16) AND load+convert `x_i8 -> X[64][32]` (FP16)
      {
        const int wr = (d_ti << 4) + d_lr;
        const int wk0 = d_sub << 4;
        if (d_ti < n_tiles_here) {
          uint32_t q0, q1, q2, q3;
          decode_row_16<CODE_U8, false>(sm.raw[d_sub] + d_ti * Tr::kW, plan, q0, q1, q2, q3);
          *reinterpret_cast<uint2*>(sm.W + fq2_hmma_idx32(wr, wk0 + 0))  = u8x4_to_half4_exact<Tr::kXor128>(q0);
          *reinterpret_cast<uint2*>(sm.W + fq2_hmma_idx32(wr, wk0 + 4))  = u8x4_to_half4_exact<Tr::kXor128>(q1);
          *reinterpret_cast<uint2*>(sm.W + fq2_hmma_idx32(wr, wk0 + 8))  = u8x4_to_half4_exact<Tr::kXor128>(q2);
          *reinterpret_cast<uint2*>(sm.W + fq2_hmma_idx32(wr, wk0 + 12)) = u8x4_to_half4_exact<Tr::kXor128>(q3);
        } else {
          const uint2 z2 = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(sm.W + fq2_hmma_idx32(wr, wk0 + 0))  = z2;
          *reinterpret_cast<uint2*>(sm.W + fq2_hmma_idx32(wr, wk0 + 4))  = z2;
          *reinterpret_cast<uint2*>(sm.W + fq2_hmma_idx32(wr, wk0 + 8))  = z2;
          *reinterpret_cast<uint2*>(sm.W + fq2_hmma_idx32(wr, wk0 + 12)) = z2;
        }
      }
      {
        uint2 h0 = make_uint2(0u, 0u), h1 = make_uint2(0u, 0u);
        if (xl_m < m_here) {
          const uint2 xv = __ldg(reinterpret_cast<const uint2*>(
              x_i8 + static_cast<int64_t>(m0 + xl_m) * K + (kt << 4) + xl_k8));
          h0 = u8x4_to_half4_exact<true>(xv.x ^ 0x80808080u);
          h1 = u8x4_to_half4_exact<true>(xv.y ^ 0x80808080u);
        }
        *reinterpret_cast<uint2*>(sm.X + fq2_hmma_idx32(xl_m, xl_k8 + 0)) = h0;
        *reinterpret_cast<uint2*>(sm.X + fq2_hmma_idx32(xl_m, xl_k8 + 4)) = h1;
      }
      __syncthreads();  // Barrier #1: W and X ready; `raw` is free for next HBM2 burst!

      // Phase B: Issue next `raw` global loads into registers BEFORE HMMA so HBM2/L2 latency overlaps 32x HMMA.884!
      const int next_kt = kt + 2;
      const bool has_next = (next_kt < (n_blks * kt_per_blk));
      uint4 pf0_4 = make_uint4(0u, 0u, 0u, 0u), pf1_4 = make_uint4(0u, 0u, 0u, 0u);
      uint32_t pf0_a = 0u, pf1_a = 0u, pf0_b = 0u, pf1_b = 0u;
      if (has_next) {
        const uint32_t* nw0 = streams + (static_cast<int64_t>(next_kt) * NT + nt0) * Tr::kW;
        const uint32_t* nw1 = nw0 + static_cast<int64_t>(NT) * Tr::kW;
        if constexpr (kUseU4) {
          if (tid < raw_u4) {
            pf0_4 = __ldg(reinterpret_cast<const uint4*>(nw0) + tid);
            pf1_4 = __ldg(reinterpret_cast<const uint4*>(nw1) + tid);
          }
        } else {
          if (tid < raw_words) { pf0_a = __ldg(nw0 + tid); pf1_a = __ldg(nw1 + tid); }
          if (tid + 256 < raw_words) { pf0_b = __ldg(nw0 + tid + 256); pf1_b = __ldg(nw1 + tid + 256); }
        }
      }

      uint2 a0 = *reinterpret_cast<const uint2*>(sm.X + fq2_hmma_idx32(wm + j_row, 0));
      uint2 a1 = *reinterpret_cast<const uint2*>(sm.X + fq2_hmma_idx32(wm + 8 + j_row, 0));
      uint2 b0 = *reinterpret_cast<const uint2*>(sm.W + fq2_hmma_idx32(wn + (qp << 3) + j_row, 0));
      uint2 b1 = *reinterpret_cast<const uint2*>(sm.W + fq2_hmma_idx32(wn + 32 + (qp << 3) + j_row, 0));
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        uint2 na0, na1, nb0, nb1;
        if (ks < 7) {
          const int nkk = (ks + 1) << 2;
          na0 = *reinterpret_cast<const uint2*>(sm.X + fq2_hmma_idx32(wm + j_row, nkk));
          na1 = *reinterpret_cast<const uint2*>(sm.X + fq2_hmma_idx32(wm + 8 + j_row, nkk));
          nb0 = *reinterpret_cast<const uint2*>(sm.W + fq2_hmma_idx32(wn + (qp << 3) + j_row, nkk));
          nb1 = *reinterpret_cast<const uint2*>(sm.W + fq2_hmma_idx32(wn + 32 + (qp << 3) + j_row, nkk));
        }
        mma_m8n8k4_rc_sm70(blk_acc[0][0], a0.x, a0.y, b0.x, b0.y);
        mma_m8n8k4_rc_sm70(blk_acc[0][1], a0.x, a0.y, b1.x, b1.y);
        mma_m8n8k4_rc_sm70(blk_acc[1][0], a1.x, a1.y, b0.x, b0.y);
        mma_m8n8k4_rc_sm70(blk_acc[1][1], a1.x, a1.y, b1.x, b1.y);
        if (ks < 7) { a0 = na0; a1 = na1; b0 = nb0; b1 = nb1; }
      }

      if (has_next) {
        if constexpr (kUseU4) {
          if (tid < raw_u4) {
            reinterpret_cast<uint4*>(sm.raw[0])[tid] = pf0_4;
            reinterpret_cast<uint4*>(sm.raw[1])[tid] = pf1_4;
          }
        } else {
          if (tid < raw_words) { sm.raw[0][tid] = pf0_a; sm.raw[1][tid] = pf1_a; }
          if (tid + 256 < raw_words) { sm.raw[0][tid + 256] = pf0_b; sm.raw[1][tid + 256] = pf1_b; }
        }
      }
      __syncthreads();  // Barrier #2: HMMA done reading W/X AND next `raw` committed to SMEM!
    }

    // Fold Block-`b_a8` scale once per `b_a8` K-elements directly into `sm.facc[64][128]`!
#pragma unroll
    for (int mh = 0; mh < 2; ++mh) {
      const int r_a = wm + (mh << 3) + ra;
      const int r_b = r_a + 2;
      const int gm_a = m0 + r_a;
      const int gm_b = m0 + r_b;
      const float sc_a = (gm_a < R) ? __ldg(x_scale + static_cast<int64_t>(gm_a) * n_blks + blk) : 0.0f;
      const float sc_b = (gm_b < R) ? __ldg(x_scale + static_cast<int64_t>(gm_b) * n_blks + blk) : 0.0f;
#pragma unroll
      for (int nh = 0; nh < 2; ++nh) {
        const int c0 = wn + (nh << 5) + c_off;
        sm.facc[r_a][c0 + 0] = fmaf(sc_a, blk_acc[mh][nh][0], sm.facc[r_a][c0 + 0]);
        sm.facc[r_a][c0 + 1] = fmaf(sc_a, blk_acc[mh][nh][1], sm.facc[r_a][c0 + 1]);
        sm.facc[r_a][c0 + 4] = fmaf(sc_a, blk_acc[mh][nh][4], sm.facc[r_a][c0 + 4]);
        sm.facc[r_a][c0 + 5] = fmaf(sc_a, blk_acc[mh][nh][5], sm.facc[r_a][c0 + 5]);
        sm.facc[r_b][c0 + 0] = fmaf(sc_b, blk_acc[mh][nh][2], sm.facc[r_b][c0 + 0]);
        sm.facc[r_b][c0 + 1] = fmaf(sc_b, blk_acc[mh][nh][3], sm.facc[r_b][c0 + 1]);
        sm.facc[r_b][c0 + 4] = fmaf(sc_b, blk_acc[mh][nh][6], sm.facc[r_b][c0 + 4]);
        sm.facc[r_b][c0 + 5] = fmaf(sc_b, blk_acc[mh][nh][7], sm.facc[r_b][c0 + 5]);
      }
    }
  }
  __syncthreads();

  // Epilogue: 8 warps process 64 tokens (8 tokens/warp) directly from `sm.facc[64][128]`!
  // Computes factored-centre + FP32 `s_row * unit` + optional fused `inv_rot128` + `out_signs` in 1 clean pass!
  const int gr_base = nt0 << 4;
  const int col4 = lane << 2;
  const int out_base = gr_base + col4;
  float sr4[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    sr4[j] = (out_base + j < N) ? (__ldg(s_row + out_base + j) * unit) : 0.0f;
  }
  const uint32_t sw = (fuse_rot128 && out_signs) ? __ldg(out_signs + (out_base >> 5)) : 0u;
  const int sh = out_base & 31;

  for (int lm = warp; lm < m_here; lm += 8) {
    const int gm = m0 + lm;
    float ws = 0.0f;
    if (x_wsum) {
      ws = __ldg(x_wsum + gm);
    } else if (x_sum) {
      double wloc = 0.0;
      const int64_t off = static_cast<int64_t>(gm) * n_blks;
      for (int b = lane; b < n_blks; b += 32) {
        wloc += static_cast<double>(__ldg(x_scale + off + b)) * static_cast<double>(__ldg(x_sum + off + b));
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) wloc += __shfl_xor_sync(0xFFFFFFFFu, wloc, o);
      ws = static_cast<float>(__shfl_sync(0xFFFFFFFFu, wloc, 0));
    }
    float r[4];
    r[0] = sr4[0] * fmaf(-Tr::kEffCentre, ws, sm.facc[lm][col4 + 0]);
    r[1] = sr4[1] * fmaf(-Tr::kEffCentre, ws, sm.facc[lm][col4 + 1]);
    r[2] = sr4[2] * fmaf(-Tr::kEffCentre, ws, sm.facc[lm][col4 + 2]);
    r[3] = sr4[3] * fmaf(-Tr::kEffCentre, ws, sm.facc[lm][col4 + 3]);
    if (fuse_rot128) {
      (void)warp_fwht128_4reg(r, lane);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float v = r[j];
        if ((sw >> (sh + j)) & 1u) v = -v;
        write_seg_val(segs, gm, out_base + j, v, add_to_y);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (out_base + j < N) write_seg_val(segs, gm, out_base + j, r[j], add_to_y);
      }
    }
  }
#else
  (void)streams; (void)s_row; (void)out_signs; (void)unit; (void)x_i8; (void)x_scale;
  (void)x_sum; (void)x_wsum; (void)R; (void)N; (void)K; (void)b_a8; (void)fuse_rot128; (void)segs; (void)add_to_y;
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ void mma_m16n8k32_s32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  // Native Turing sm_75 IMMA.8816 (bit-identical fragment & lane layout to m16n8k32!)
  asm volatile(
      "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%4}, {%8}, {%0, %1};\n"
      "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%2, %3}, {%5}, {%8}, {%2, %3};\n"
      "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%6}, {%9}, {%0, %1};\n"
      "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%2, %3}, {%7}, {%9}, {%2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void fq2_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
#if __CUDA_ARCH__ >= 800
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(saddr), "l"(gmem_ptr), "r"(src_bytes));
#else
  *reinterpret_cast<uint4*>(smem_ptr) =
      (src_bytes >= 16) ? __ldg(reinterpret_cast<const uint4*>(gmem_ptr))
                        : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void fq2_cp_async_commit() {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void fq2_cp_async_wait0() {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void fq2_cp_async_commit_wait0() {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void fq2_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
}

__device__ __forceinline__ void fq2_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1) : "r"(saddr));
}
#endif

// 3e-sm80. `sm_75+` Turing/Ampere/Ada/Blackwell INT8 Tensor Core (`m8n8k16` on sm_75, `m16n8k32` on sm_80+) Roofline Prefill GEMM:
//   - `BM=64, BN=128` (`8` N-tiles = 1 exact `rot_out=128` block!), `BK=32`, 8 warps = 256 threads (`4x2` warp grid!)
//   - `cp.async.cg.16B` (sync `__ldg` on sm_75) for `X[64][32]` + 256-thread hoisted `decode_row_16` -> XOR-swizzled `W[128][32]`
//   - `ldmatrix.x4` / `ldmatrix.x2` + 8x `mma` overlapped with next `raw` burst -> ONLY 2 barriers/BK=32!
//   - Fused `inv_rot128` + `out_signs` + `add_to_y` / `Fitq2OutSeg4` epilogue (`0 B` spills!)
template <uint8_t CODE_U8>
__global__ void __launch_bounds__(256, 2) fitq2_packed_gemm_imma_sm80_kernel(
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, float unit,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum, const float* __restrict__ x_wsum,
    int R, int N, int K, int b_a8, bool fuse_rot128,
    Fitq2OutSeg4 segs, bool add_to_y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  using Tr = CodeTraits2<CODE_U8>;
  constexpr bool kUseU4 = ((Tr::kW & 3) == 0);
  // 41 KiB static SMEM -> fits default 48 KiB limit and 2 CTAs/SM on Ampere/Ada/Blackwell!
  // Staging `facc[64][128]` in SMEM frees 32 regs -> strict 0 B spills across all 15 codes!
  struct SmemLayout {
    alignas(16) uint32_t raw[2][8 * Tr::kW];
    alignas(16) int8_t W[128][32];  // XOR-swizzled: k16 ^ ((r >> 1) & 1)
    alignas(16) int8_t X[64][32];   // XOR-swizzled: k16 ^ ((r >> 1) & 1)
    alignas(16) float facc[64][128];
  };
  __shared__ SmemLayout sm;

  const int nb = static_cast<int>(blockIdx.x);
  const int nt0 = nb << 3;
  const int NT = N >> 4;
  if (nt0 >= NT) return;
  const int n_tiles_here = min(8, NT - nt0);
  const int m0 = static_cast<int>(blockIdx.y) << 6;
  if (m0 >= R) return;
  const int m_here = min(64, R - m0);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = (warp >> 1) << 4;  // 0, 16, 32, 48
  const int wn = (warp & 1) << 6;   // 0, 64
  const int grp = lane >> 2;        // 0..7
  const int t4 = lane & 3;          // 0..3

  {
    float4* fp4 = reinterpret_cast<float4*>(sm.facc);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = tid; i < (64 * 128) / 4; i += 256) fp4[i] = z4;
  }

  const int d_sub = tid >> 7;        // 0..1
  const int d_ti = (tid >> 4) & 7;   // 0..7
  const int d_lr = tid & 15;         // 0..15
  const Fitq2RowPlan<CODE_U8> plan = Fitq2RowPlan<CODE_U8>::make(d_lr);

  const int n_blks = K / b_a8;
  const int kt_per_blk = b_a8 >> 4;
  const int raw_words = n_tiles_here * Tr::kW;
  const int raw_u4 = raw_words >> 2;

  auto load_raw_pair = [&](int kt) {
    const uint32_t* w0 = streams + (static_cast<int64_t>(kt) * NT + nt0) * Tr::kW;
    const uint32_t* w1 = w0 + static_cast<int64_t>(NT) * Tr::kW;
    if constexpr (kUseU4) {
      const uint4* w0_4 = reinterpret_cast<const uint4*>(w0);
      const uint4* w1_4 = reinterpret_cast<const uint4*>(w1);
      uint4* s0_4 = reinterpret_cast<uint4*>(sm.raw[0]);
      uint4* s1_4 = reinterpret_cast<uint4*>(sm.raw[1]);
      for (int i = tid; i < raw_u4; i += 256) {
        s0_4[i] = __ldg(w0_4 + i);
        s1_4[i] = __ldg(w1_4 + i);
      }
    } else {
      for (int i = tid; i < raw_words; i += 256) {
        sm.raw[0][i] = __ldg(w0 + i);
        sm.raw[1][i] = __ldg(w1 + i);
      }
    }
  };

  // `ldmatrix` lane coordinates (precomputed outside K-loop!):
  const int a_ld_r = wm + (lane & 15);
  const int a_ld_k16 = (lane >> 4) ^ ((a_ld_r >> 1) & 1);
  const int b_ld_r_off = lane & 7;
  const int b_ld_k16_base = (lane >> 3) & 1;

  if (n_blks > 0 && kt_per_blk >= 2) {
    load_raw_pair(0);
    __syncthreads();
  }

  for (int blk = 0; blk < n_blks; ++blk) {
    int32_t acc[8][4];
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      acc[ni][0] = 0; acc[ni][1] = 0; acc[ni][2] = 0; acc[ni][3] = 0;
    }

    const int kt0 = blk * kt_per_blk;
    for (int dt = 0; dt < kt_per_blk; dt += 2) {
      const int kt = kt0 + dt;
      if (tid < 128) {
        const int xm = tid >> 1;
        const int xk16 = tid & 1;
        const int xk16_swz = xk16 ^ ((xm >> 1) & 1);
        const bool xv = (xm < m_here);
        const int8_t* xp = xv ? (x_i8 + static_cast<int64_t>(m0 + xm) * K + (kt << 4) + (xk16 << 4)) : x_i8;
        fq2_cp_async_cg_16(&sm.X[xm][xk16_swz << 4], xp, xv ? 16 : 0);
      }
      {
        const int wr = (d_ti << 4) + d_lr;
        const int wk16_swz = d_sub ^ ((wr >> 1) & 1);
        uint4 wv = make_uint4(0u, 0u, 0u, 0u);
        if (d_ti < n_tiles_here) {
          decode_row_16<CODE_U8, true>(sm.raw[d_sub] + d_ti * Tr::kW, plan, wv.x, wv.y, wv.z, wv.w);
        }
        *reinterpret_cast<uint4*>(&sm.W[wr][wk16_swz << 4]) = wv;
      }
      fq2_cp_async_commit_wait0();
      __syncthreads();  // Barrier #1: X and W ready; `raw` is free!

      const int next_kt = kt + 2;
      if (next_kt < (n_blks * kt_per_blk)) {
        load_raw_pair(next_kt);
      }

      uint32_t a0, a1, a2, a3;
      fq2_ldmatrix_x4(a0, a1, a2, a3, &sm.X[a_ld_r][a_ld_k16 << 4]);
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        const int br = wn + (ni << 3) + b_ld_r_off;
        const int bk16_swz = b_ld_k16_base ^ ((br >> 1) & 1);
        uint32_t b0, b1;
        fq2_ldmatrix_x2(b0, b1, &sm.W[br][bk16_swz << 4]);
        mma_m16n8k32_s32_s8(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], a0, a1, a2, a3, b0, b1);
      }
      __syncthreads();  // Barrier #2: MMA done AND next `raw` ready!
    }

    const int r0 = wm + grp;
    const int r1 = r0 + 8;
    const int gm0 = m0 + r0;
    const int gm1 = m0 + r1;
    const float sc0 = (gm0 < R) ? __ldg(x_scale + static_cast<int64_t>(gm0) * n_blks + blk) : 0.0f;
    const float sc1 = (gm1 < R) ? __ldg(x_scale + static_cast<int64_t>(gm1) * n_blks + blk) : 0.0f;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int c0 = wn + (ni << 3) + (t4 << 1);
      sm.facc[r0][c0 + 0] = fmaf(sc0, static_cast<float>(acc[ni][0]), sm.facc[r0][c0 + 0]);
      sm.facc[r0][c0 + 1] = fmaf(sc0, static_cast<float>(acc[ni][1]), sm.facc[r0][c0 + 1]);
      sm.facc[r1][c0 + 0] = fmaf(sc1, static_cast<float>(acc[ni][2]), sm.facc[r1][c0 + 0]);
      sm.facc[r1][c0 + 1] = fmaf(sc1, static_cast<float>(acc[ni][3]), sm.facc[r1][c0 + 1]);
    }
  }
  __syncthreads();

  const int gr_base = nt0 << 4;
  const int col4 = lane << 2;
  const int out_base = gr_base + col4;
  float sr4[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    sr4[j] = (out_base + j < N) ? (__ldg(s_row + out_base + j) * unit) : 0.0f;
  }
  const uint32_t sw = (fuse_rot128 && out_signs) ? __ldg(out_signs + (out_base >> 5)) : 0u;
  const int sh = out_base & 31;

  for (int lm = warp; lm < m_here; lm += 8) {
    const int gm = m0 + lm;
    float ws = 0.0f;
    if (x_wsum) {
      ws = __ldg(x_wsum + gm);
    } else if (x_sum) {
      double wloc = 0.0;
      const int64_t off = static_cast<int64_t>(gm) * n_blks;
      for (int b = lane; b < n_blks; b += 32) {
        wloc += static_cast<double>(__ldg(x_scale + off + b)) * static_cast<double>(__ldg(x_sum + off + b));
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) wloc += __shfl_xor_sync(0xFFFFFFFFu, wloc, o);
      ws = static_cast<float>(__shfl_sync(0xFFFFFFFFu, wloc, 0));
    }
    float r[4];
    r[0] = sr4[0] * fmaf(-Tr::kEffCentre, ws, sm.facc[lm][col4 + 0]);
    r[1] = sr4[1] * fmaf(-Tr::kEffCentre, ws, sm.facc[lm][col4 + 1]);
    r[2] = sr4[2] * fmaf(-Tr::kEffCentre, ws, sm.facc[lm][col4 + 2]);
    r[3] = sr4[3] * fmaf(-Tr::kEffCentre, ws, sm.facc[lm][col4 + 3]);
    if (fuse_rot128) {
      (void)warp_fwht128_4reg(r, lane);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float v = r[j];
        if ((sw >> (sh + j)) & 1u) v = -v;
        write_seg_val(segs, gm, out_base + j, v, add_to_y);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (out_base + j < N) write_seg_val(segs, gm, out_base + j, r[j], add_to_y);
      }
    }
  }
#else
  (void)streams; (void)s_row; (void)out_signs; (void)unit; (void)x_i8; (void)x_scale;
  (void)x_sum; (void)x_wsum; (void)R; (void)N; (void)K; (void)b_a8; (void)fuse_rot128; (void)segs; (void)add_to_y;
#endif
}


#if defined(CX_ARCH_PACK_HOPPER) && VX_ARCH_HAS_HOPPER_WGMMA
__device__ __forceinline__ float fq2_s32_to_f32_exact22(int32_t x) {
  const uint32_t bits = static_cast<uint32_t>(x) + 0x4B400000u;
  return __fsub_rn(__uint_as_float(bits), 12582912.0f);
}

__device__ __forceinline__ void fq2_cp_async_cg_16_l2_256(void* smem_ptr, const void* gmem_ptr) {
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" ::"r"(saddr), "l"(gmem_ptr));
}

template <int ScaleD = 1>
__device__ __forceinline__ void fq2_wgmma_m64n16k32_s32_s8_ss(
    int32_t (&d)[8], uint64_t desc_a, uint64_t desc_b) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %10, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n16k32.s32.s8.s8 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p;\n\t"
      "}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]),
        "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
      : "l"(desc_a), "l"(desc_b), "r"(static_cast<int>(ScaleD)));
}
#endif

#if defined(CX_ARCH_PACK_HOPPER)
// Tiny compile-time probe proving this TU contains real `sm_90a` WGMMA SASS (`sharedSizeBytes >= 2048`).
__global__ void k_probe_fitq2_wgmma_sm90a(int32_t* out) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  __shared__ alignas(1024) int8_t s_a[64 * 32];
  const uint32_t idx = (threadIdx.x + blockIdx.x) & 2047u;
  s_a[idx] = static_cast<int8_t>(idx);
  vx::arch::hopper::wgmma_fence();
  __syncthreads();
  if (threadIdx.x == 0 && out) *out = static_cast<int32_t>(s_a[(blockIdx.x + 17u) & 2047u]);
#else
  (void)out;
#endif
}
#endif

// 3d-sm90-wgmma. Native Hopper `sm_90a` `BM=16, BN=128, BK=128` 2-WG INT8 WGMMA (`m64n16k32.s32.s8.s8`)
// Small-Batch Split-K Kernel (`R = 3..32`, `b_a8 == 128`, all 15 FITQ 2.0 codes, 0 B spills!):
//   - 4x larger K-tile (`BK=128` = 1 full Block-128 A8 -> 4x fewer barriers & 4x more HBM3 bytes in flight:
//     `33–57 KB/SM` = `4.1–7.1x` H100 Little's Law across 4 CTAs/SM in `<= 45 KiB` static SMEM!).
//   - 256 threads = 2 Hopper Warp-Groups (`WG0` = rows 0..63, `WG1` = rows 64..127), `0` `ldmatrix`,
//     4x `wgmma.m64n16k32.s32.s8.s8` (`64` SM-cycles vs `524–1,048` HBM3 cycles -> 100% HBM3-bound!).
//   - Pre-PDL `cp.async.cg.L2::256B` cold weight fetch + early `fq2_pdl_launch_dependents()` + fused `inv_rot128`!
template <uint8_t CODE_U8, bool USE_TMA_REDUCE = false>
__global__ void __launch_bounds__(256, 4) fitq2_packed_gemm_wgmma_r16_sm90_kernel(
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, float unit,
    const int8_t* FQ2_PDL_RESTRICT x_i8, const float* FQ2_PDL_RESTRICT x_scale,
    const int32_t* FQ2_PDL_RESTRICT x_sum, const float* FQ2_PDL_RESTRICT x_wsum,
    int R, int N, int K, int sk_total, bool fuse_rot128,
    Fitq2OutSeg4 segs, bool add_to_y,
    float* __restrict__ d_ws, unsigned int* __restrict__ d_cnt) {
#if defined(CX_ARCH_PACK_HOPPER) && VX_ARCH_HAS_HOPPER_WGMMA
  using Tr = CodeTraits2<CODE_U8>;
  constexpr bool kUseU4 = ((Tr::kW & 3) == 0);
  union SmemUnion {
    struct {
      alignas(1024) int8_t W[128 * 128];            // 16 KiB: 128B-swizzled [128 rows x 128 cols]
      alignas(1024) int8_t X[2][16 * 128];          //  4 KiB: 2-stage 128B-swizzled [16 toks x 128 cols]
      alignas(16)   uint32_t raw[2][64 * Tr::kW];   // <= 24 KiB: 2-stage [8 K-tiles x 8 N-tiles x W]
    } k;
    alignas(16) float out[16][128];                 //  8 KiB: epilogue staging
  };
  __shared__ alignas(1024) SmemUnion sm;
  __shared__ int sm_is_last;

  const int nb = static_cast<int>(blockIdx.x);
  const int sk = static_cast<int>(blockIdx.y);
  const int mb = static_cast<int>(blockIdx.z);
  const int n_blk128 = static_cast<int>(gridDim.x);
  const int nt0 = nb << 3;
  const int NT = N >> 4;
  if (nt0 >= NT) {
    fq2_pdl_launch_dependents();
    return;
  }
  const int n_tiles_here = min(8, NT - nt0);
  const int m0 = mb << 4;
  if (m0 >= R) {
    fq2_pdl_launch_dependents();
    return;
  }
  const int m_here = min(16, R - m0);

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;
  const int wtid = tid & 127;
  const int w_in_wg = wtid >> 5;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;

  const int n_blks = K >> 7;
  const int blk_start = (sk_total > 1) ? ((n_blks * sk) / sk_total) : 0;
  const int blk_end = (sk_total > 1) ? ((n_blks * (sk + 1)) / sk_total) : n_blks;

  float facc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  if (blk_start < blk_end) {
    const int d_khalf = wg;
    const int d_ti = (wtid >> 4) & 7;
    const int d_lr = wtid & 15;
    const int w_row = (d_ti << 4) + d_lr;
    const Fitq2RowPlan<CODE_U8> plan = Fitq2RowPlan<CODE_U8>::make(d_lr);

    constexpr int kWordsPerKt = 8 * Tr::kW;
    constexpr int kU4PerKt = kUseU4 ? (kWordsPerKt >> 2) : 1;
    const int row_words = n_tiles_here * Tr::kW;
    const int row_u4 = row_words >> 2;

    auto issue_raw_stage = [&](int stage, int blk) {
      const int kt0 = blk << 3;
      const uint32_t* w_blk = streams + (static_cast<int64_t>(kt0) * NT + nt0) * Tr::kW;
      if constexpr (kUseU4) {
        constexpr int kTotalU4 = 8 * kU4PerKt;
        const int64_t stride_u4 = (static_cast<int64_t>(NT) * Tr::kW) >> 2;
        const uint4* w_blk_u4 = reinterpret_cast<const uint4*>(w_blk);
        uint4* dst_u4 = reinterpret_cast<uint4*>(sm.k.raw[stage]);
#pragma unroll
        for (int idx = tid; idx < kTotalU4; idx += 256) {
          const int kt_l = idx / kU4PerKt;
          const int off = idx - kt_l * kU4PerKt;
          if (off < row_u4) {
            fq2_cp_async_cg_16_l2_256(dst_u4 + idx, w_blk_u4 + static_cast<int64_t>(kt_l) * stride_u4 + off);
          }
        }
      } else {
        constexpr int kTotalW = 8 * kWordsPerKt;
        const int64_t stride_w = static_cast<int64_t>(NT) * Tr::kW;
        for (int idx = tid; idx < kTotalW; idx += 256) {
          const int kt_l = idx / kWordsPerKt;
          const int off = idx - kt_l * kWordsPerKt;
          if (off < row_words) {
            sm.k.raw[stage][idx] = __ldg(w_blk + static_cast<int64_t>(kt_l) * stride_w + off);
          }
        }
      }
    };

    auto issue_x_stage = [&](int stage, int blk) {
      if (tid < 128) {
        const int xm = tid >> 3;
        const int xk16 = tid & 7;
        const bool xv = (xm < m_here);
        const int8_t* xp = xv ? (x_i8 + static_cast<int64_t>(m0 + xm) * K + (blk << 7) + (xk16 << 4)) : x_i8;
        fq2_cp_async_cg_16(
            sm.k.X[stage] + vx::arch::hopper::gmma_sw128_2d_byte_offset(
                                static_cast<uint32_t>(xm), static_cast<uint32_t>(xk16 << 4)),
            xp, xv ? 16 : 0);
      }
    };

    const uint64_t desc_w_wg = vx::arch::hopper::make_gmma_desc_sw128(sm.k.W + (wg << 13), 1024u, 16u);
    const uint64_t desc_x0 = vx::arch::hopper::make_gmma_desc_sw128(sm.k.X[0], 1024u, 16u);
    const uint64_t desc_x1 = vx::arch::hopper::make_gmma_desc_sw128(sm.k.X[1], 1024u, 16u);

    const int gm_t0 = m0 + (t4 << 1);
    const int gm_t1 = gm_t0 + 1;
    const int gm_t2 = gm_t0 + 8;
    const int gm_t3 = gm_t0 + 9;

    // Overlap cold read-only `streams` weight fetch BEFORE `fq2_pdl_wait()`!
    issue_raw_stage(0, blk_start);
    fq2_pdl_wait();
    issue_x_stage(0, blk_start);
    fq2_cp_async_commit();
    fq2_cp_async_wait0();
    __syncthreads();

    int cur = 0;
    for (int blk = blk_start; blk < blk_end; ++blk, cur ^= 1) {
      const int nxt = cur ^ 1;
      const bool has_next = (blk + 1 < blk_end);
      if (has_next) {
        issue_raw_stage(nxt, blk + 1);
        issue_x_stage(nxt, blk + 1);
        fq2_cp_async_commit();
      }

#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int kt_l = (d_khalf << 2) + j;
        uint4 wv = make_uint4(0u, 0u, 0u, 0u);
        if (d_ti < n_tiles_here) {
          decode_row_16<CODE_U8, true>(
              sm.k.raw[cur] + (kt_l * 8 + d_ti) * Tr::kW, plan, wv.x, wv.y, wv.z, wv.w);
        }
        *reinterpret_cast<uint4*>(
            sm.k.W + vx::arch::hopper::gmma_sw128_2d_byte_offset(
                         static_cast<uint32_t>(w_row), static_cast<uint32_t>(kt_l << 4))) = wv;
      }

      vx::arch::blackwell::bw_fence_proxy_async_shared_cta();
      __syncthreads();

      int32_t acc[8];
      const uint64_t da = desc_w_wg;
      const uint64_t db = (cur == 0) ? desc_x0 : desc_x1;
      vx::arch::hopper::wgmma_fence();
      fq2_wgmma_m64n16k32_s32_s8_ss<0>(acc, da + 0ull, db + 0ull);
      fq2_wgmma_m64n16k32_s32_s8_ss<1>(acc, da + 2ull, db + 2ull);
      fq2_wgmma_m64n16k32_s32_s8_ss<1>(acc, da + 4ull, db + 4ull);
      fq2_wgmma_m64n16k32_s32_s8_ss<1>(acc, da + 6ull, db + 6ull);
      vx::arch::hopper::wgmma_commit_group();

      // Overlap Block-128 activation scale loads behind async 4x IGMMA.64x16x32.S8!
      const float sc0 = (gm_t0 < R) ? __ldg(x_scale + static_cast<int64_t>(gm_t0) * n_blks + blk) : 0.0f;
      const float sc1 = (gm_t1 < R) ? __ldg(x_scale + static_cast<int64_t>(gm_t1) * n_blks + blk) : 0.0f;
      const float sc2 = (gm_t2 < R) ? __ldg(x_scale + static_cast<int64_t>(gm_t2) * n_blks + blk) : 0.0f;
      const float sc3 = (gm_t3 < R) ? __ldg(x_scale + static_cast<int64_t>(gm_t3) * n_blks + blk) : 0.0f;

      vx::arch::hopper::wgmma_wait_group<0>();
#pragma unroll
      for (int i = 0; i < 8; ++i) vx::arch::hopper::warpgroup_fence_s32(acc[i]);

      facc[0] = fmaf(sc0, fq2_s32_to_f32_exact22(acc[0]), facc[0]);
      facc[1] = fmaf(sc1, fq2_s32_to_f32_exact22(acc[1]), facc[1]);
      facc[2] = fmaf(sc0, fq2_s32_to_f32_exact22(acc[2]), facc[2]);
      facc[3] = fmaf(sc1, fq2_s32_to_f32_exact22(acc[3]), facc[3]);
      facc[4] = fmaf(sc2, fq2_s32_to_f32_exact22(acc[4]), facc[4]);
      facc[5] = fmaf(sc3, fq2_s32_to_f32_exact22(acc[5]), facc[5]);
      facc[6] = fmaf(sc2, fq2_s32_to_f32_exact22(acc[6]), facc[6]);
      facc[7] = fmaf(sc3, fq2_s32_to_f32_exact22(acc[7]), facc[7]);

      if (has_next) {
        fq2_cp_async_wait0();
      }
      __syncthreads();
    }
  } else {
    fq2_pdl_wait();
  }

  fq2_pdl_launch_dependents();

  const int col0 = (wg << 6) + (w_in_wg << 4) + g;
  const int col1 = col0 + 8;
  const int t0 = t4 << 1;
  const int t1 = t0 + 1;
  const int t2 = t0 + 8;
  const int t3 = t0 + 9;
  const size_t slot = static_cast<size_t>(mb) * static_cast<size_t>(n_blk128) + static_cast<size_t>(nb);
  const size_t n_slots = static_cast<size_t>(gridDim.z) * static_cast<size_t>(n_blk128);

  if (!USE_TMA_REDUCE && sk_total > 1) {
    float* ws_dst = d_ws + (static_cast<size_t>(sk) * n_slots + slot) * 2048u;
    if (t0 < m_here) {
      fq2_st_cg_f32(ws_dst + t0 * 128 + col0, facc[0]);
      fq2_st_cg_f32(ws_dst + t0 * 128 + col1, facc[2]);
    }
    if (t1 < m_here) {
      fq2_st_cg_f32(ws_dst + t1 * 128 + col0, facc[1]);
      fq2_st_cg_f32(ws_dst + t1 * 128 + col1, facc[3]);
    }
    if (t2 < m_here) {
      fq2_st_cg_f32(ws_dst + t2 * 128 + col0, facc[4]);
      fq2_st_cg_f32(ws_dst + t2 * 128 + col1, facc[6]);
    }
    if (t3 < m_here) {
      fq2_st_cg_f32(ws_dst + t3 * 128 + col0, facc[5]);
      fq2_st_cg_f32(ws_dst + t3 * 128 + col1, facc[7]);
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      const unsigned int done = atomicInc(&d_cnt[slot], static_cast<unsigned int>(sk_total - 1));
      sm_is_last = (done == static_cast<unsigned int>(sk_total - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!sm_is_last) return;

    const int tot_elems = m_here * 128;
    for (int idx = tid; idx < tot_elems; idx += 256) {
      float sum = 0.0f;
      for (int s_i = 0; s_i < sk_total; ++s_i) {
        sum += fq2_ld_cg_f32(d_ws + (static_cast<size_t>(s_i) * n_slots + slot) * 2048u + idx);
      }
      reinterpret_cast<float*>(sm.out)[idx] = sum;
    }
    __syncthreads();
  } else {
    __syncthreads();
    sm.out[t0][col0] = facc[0];
    sm.out[t1][col0] = facc[1];
    sm.out[t0][col1] = facc[2];
    sm.out[t1][col1] = facc[3];
    sm.out[t2][col0] = facc[4];
    sm.out[t3][col0] = facc[5];
    sm.out[t2][col1] = facc[6];
    sm.out[t3][col1] = facc[7];
    __syncthreads();
  }

  const int gr_base = nt0 << 4;
  const int col4 = lane << 2;
  const int out_base = gr_base + col4;
  float sr4[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    sr4[j] = (out_base + j < N) ? (__ldg(s_row + out_base + j) * unit) : 0.0f;
  }
  const uint32_t sw = (fuse_rot128 && out_signs) ? __ldg(out_signs + (out_base >> 5)) : 0u;
  const int sh = out_base & 31;

  for (int lm = warp; lm < m_here; lm += 8) {
    const int gm = m0 + lm;
    float ws = 0.0f;
    if (!USE_TMA_REDUCE || sk == 0) {
      if (x_wsum) {
        ws = __ldg(x_wsum + gm);
      } else if (x_sum) {
        double wloc = 0.0;
        const int64_t off = static_cast<int64_t>(gm) * n_blks;
        for (int b = lane; b < n_blks; b += 32) {
          wloc += static_cast<double>(__ldg(x_scale + off + b)) * static_cast<double>(__ldg(x_sum + off + b));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) wloc += __shfl_xor_sync(0xFFFFFFFFu, wloc, o);
        ws = static_cast<float>(__shfl_sync(0xFFFFFFFFu, wloc, 0));
      }
    }
    const float4 fv = *reinterpret_cast<const float4*>(&sm.out[lm][col4]);
    float r[4];
    r[0] = sr4[0] * fmaf(-Tr::kEffCentre, ws, fv.x);
    r[1] = sr4[1] * fmaf(-Tr::kEffCentre, ws, fv.y);
    r[2] = sr4[2] * fmaf(-Tr::kEffCentre, ws, fv.z);
    r[3] = sr4[3] * fmaf(-Tr::kEffCentre, ws, fv.w);
    if (fuse_rot128) {
      (void)warp_fwht128_4reg(r, lane);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if ((sw >> (sh + j)) & 1u) r[j] = -r[j];
      }
    }
    if constexpr (USE_TMA_REDUCE) {
      *reinterpret_cast<float4*>(&sm.out[lm][col4]) = make_float4(r[0], r[1], r[2], r[3]);
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (fuse_rot128 || (out_base + j < N)) write_seg_val(segs, gm, out_base + j, r[j], add_to_y);
      }
    }
  }
  if constexpr (USE_TMA_REDUCE) {
    const int cols_here = min(128, N - gr_base);
    if (cols_here > 0) {
      vx::arch::blackwell::bw_tma_reduce_add_rows_f32(
          segs.y[0] + static_cast<int64_t>(m0) * segs.ldy[0] + gr_base,
          segs.ldy[0], &sm.out[0][0], 128, m_here, cols_here);
    }
  }
#else
  (void)streams; (void)s_row; (void)out_signs; (void)unit; (void)x_i8; (void)x_scale;
  (void)x_sum; (void)x_wsum; (void)R; (void)N; (void)K; (void)sk_total;
  (void)fuse_rot128; (void)segs; (void)add_to_y; (void)d_ws; (void)d_cnt;
#endif
}

// 3d-r16. Dedicated Zero-Spill Double-Buffered `cp.async` Small-Batch Split-K INT8 Tensor Core
// (`BM=16, BN=128, BK=32`, 256 threads = 8 warps, `<= 64` regs -> 4 CTAs/SM = 32 warps/SM, 0 B spills!).
// - Each warp owns 16 rows (`2x mma.m16n8k32.s32.s8.s8`), cutting register accumulators in half (-16 regs!).
// - 256 threads = 2 K-tiles x 8 N-tiles x 16 rows -> 1 single `decode_row_16` per thread (2x decode speed!).
// - Double-buffered `cp.async.cg.16B` overlaps next `raw` + `X` HBM3 burst behind BOTH decode AND IMMA!
// - Halves global Split-K (`16->8`, `20->10`, `3->1` on FFN Gate+Up!) while keeping 32 warps/SM on 132 H100 SMs!
template <uint8_t CODE_U8, bool USE_TMA_REDUCE = false>
__global__ void __launch_bounds__(256, 4) fitq2_packed_gemm_imma_r16_splitk_kernel(
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs, float unit,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum, const float* __restrict__ x_wsum,
    int R, int N, int K, int b_a8, int sk_total, bool fuse_rot128,
    Fitq2OutSeg4 segs, bool add_to_y,
    float* __restrict__ d_ws, unsigned int* __restrict__ d_cnt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  using Tr = CodeTraits2<CODE_U8>;
  constexpr bool kUseU4 = ((Tr::kW & 3) == 0);
  static_assert(kUseU4 ? (8 * (Tr::kW >> 2) <= 256) : (8 * Tr::kW <= 256),
                "Raw tile burst must fit in 1 thread pass of 256 threads");
  union SmemUnion {
    struct {
      alignas(16) uint32_t raw[2][2][8 * Tr::kW];
      alignas(16) int8_t W[128][32];
      alignas(16) int8_t X[2][16][32];
    } k;
    alignas(16) float out[16][128];
  };
  __shared__ SmemUnion sm;
  __shared__ int sm_is_last;

  const int nb = static_cast<int>(blockIdx.x);
  const int sk = static_cast<int>(blockIdx.y);
  const int mb = static_cast<int>(blockIdx.z);
  const int n_blk128 = static_cast<int>(gridDim.x);
  const int nt0 = nb << 3;
  const int NT = N >> 4;
  if (nt0 >= NT) return;
  const int n_tiles_here = min(8, NT - nt0);
  const int m0 = mb << 4;
  if (m0 >= R) return;
  const int m_here = min(16, R - m0);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wn = warp << 4;
  const int grp = lane >> 2;
  const int t4 = lane & 3;

  const int n_blks = K / b_a8;
  const int kt_per_blk = b_a8 >> 4;
  const int blk_start = (sk_total > 1) ? ((n_blks * sk) / sk_total) : 0;
  const int blk_end = (sk_total > 1) ? ((n_blks * (sk + 1)) / sk_total) : n_blks;

  float facc[2][4];
#pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
    facc[ni][0] = 0.0f; facc[ni][1] = 0.0f; facc[ni][2] = 0.0f; facc[ni][3] = 0.0f;
  }

  if (blk_start < blk_end) {
    const int d_sub = tid >> 7;
    const int d_ti = (tid >> 4) & 7;
    const int d_lr = tid & 15;
    const Fitq2RowPlan<CODE_U8> plan = Fitq2RowPlan<CODE_U8>::make(d_lr);
    const int raw_words = n_tiles_here * Tr::kW;
    const int raw_u4 = raw_words >> 2;
    const int kt_end_all = blk_end * kt_per_blk;

    auto issue_stage = [&](int buf, int kt) {
      if (tid < 32) {
        const int xm = tid >> 1;
        const int xk16 = tid & 1;
        const int xk16_swz = xk16 ^ ((xm >> 1) & 1);
        const bool xv = (xm < m_here);
        const int8_t* xp = xv ? (x_i8 + static_cast<int64_t>(m0 + xm) * K + (kt << 4) + (xk16 << 4)) : x_i8;
        fq2_cp_async_cg_16(&sm.k.X[buf][xm][xk16_swz << 4], xp, xv ? 16 : 0);
      }
      const uint32_t* w0 = streams + (static_cast<int64_t>(kt) * NT + nt0) * Tr::kW;
      const uint32_t* w1 = w0 + static_cast<int64_t>(NT) * Tr::kW;
      if constexpr (kUseU4) {
        if (tid < raw_u4) {
          fq2_cp_async_cg_16(reinterpret_cast<uint4*>(sm.k.raw[buf][0]) + tid,
                             reinterpret_cast<const uint4*>(w0) + tid, 16);
          fq2_cp_async_cg_16(reinterpret_cast<uint4*>(sm.k.raw[buf][1]) + tid,
                             reinterpret_cast<const uint4*>(w1) + tid, 16);
        }
      } else {
        if (tid < raw_words) {
          sm.k.raw[buf][0][tid] = __ldg(w0 + tid);
          sm.k.raw[buf][1][tid] = __ldg(w1 + tid);
        }
      }
      fq2_cp_async_commit();
    };

    const int a_ld_r = lane & 15;
    const int a_ld_k16 = (lane >> 4) ^ ((a_ld_r >> 1) & 1);
    const int b_ld_r_off = lane & 7;
    const int b_ld_k16_base = (lane >> 3) & 1;

    issue_stage(0, blk_start * kt_per_blk);
    fq2_cp_async_wait0();
    __syncthreads();

    int cur = 0;
    for (int blk = blk_start; blk < blk_end; ++blk) {
      int32_t acc[2][4];
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        acc[ni][0] = 0; acc[ni][1] = 0; acc[ni][2] = 0; acc[ni][3] = 0;
      }

      const int kt0 = blk * kt_per_blk;
      for (int dt = 0; dt < kt_per_blk; dt += 2, cur ^= 1) {
        const int kt = kt0 + dt;
        const int next_kt = kt + 2;
        const bool has_next = (next_kt < kt_end_all);
        if (has_next) {
          issue_stage(cur ^ 1, next_kt);
        }
        {
          const int wr = (d_ti << 4) + d_lr;
          uint4 wv = make_uint4(0u, 0u, 0u, 0u);
          if (d_ti < n_tiles_here) {
            decode_row_16<CODE_U8, true>(sm.k.raw[cur][d_sub] + d_ti * Tr::kW, plan, wv.x, wv.y, wv.z, wv.w);
          }
          const int swz_k = d_sub ^ ((wr >> 1) & 1);
          *reinterpret_cast<uint4*>(&sm.k.W[wr][swz_k << 4]) = wv;
        }
        __syncthreads();

        uint32_t a0, a1, a2, a3;
        fq2_ldmatrix_x4(a0, a1, a2, a3, &sm.k.X[cur][a_ld_r][a_ld_k16 << 4]);
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
          const int br = wn + (ni << 3) + b_ld_r_off;
          const int bk16_swz = b_ld_k16_base ^ ((br >> 1) & 1);
          uint32_t b0, b1;
          fq2_ldmatrix_x2(b0, b1, &sm.k.W[br][bk16_swz << 4]);
          mma_m16n8k32_s32_s8(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], a0, a1, a2, a3, b0, b1);
        }
        if (has_next) {
          fq2_cp_async_wait0();
        }
        __syncthreads();
      }

      const int gm0 = m0 + grp;
      const int gm1 = gm0 + 8;
      const float sc0 = (gm0 < R) ? __ldg(x_scale + static_cast<int64_t>(gm0) * n_blks + blk) : 0.0f;
      const float sc1 = (gm1 < R) ? __ldg(x_scale + static_cast<int64_t>(gm1) * n_blks + blk) : 0.0f;
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        facc[ni][0] = fmaf(sc0, static_cast<float>(acc[ni][0]), facc[ni][0]);
        facc[ni][1] = fmaf(sc0, static_cast<float>(acc[ni][1]), facc[ni][1]);
        facc[ni][2] = fmaf(sc1, static_cast<float>(acc[ni][2]), facc[ni][2]);
        facc[ni][3] = fmaf(sc1, static_cast<float>(acc[ni][3]), facc[ni][3]);
      }
    }
  }

  const int r0 = grp;
  const int r1 = grp + 8;
  const size_t slot = static_cast<size_t>(mb) * static_cast<size_t>(n_blk128) + static_cast<size_t>(nb);
  const size_t n_slots = static_cast<size_t>(gridDim.z) * static_cast<size_t>(n_blk128);

  if (!USE_TMA_REDUCE && sk_total > 1) {
    float* ws_dst = d_ws + (static_cast<size_t>(sk) * n_slots + slot) * 2048u;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int c0 = wn + (ni << 3) + (t4 << 1);
      if (r0 < m_here) {
        ws_dst[r0 * 128 + c0 + 0] = facc[ni][0];
        ws_dst[r0 * 128 + c0 + 1] = facc[ni][1];
      }
      if (r1 < m_here) {
        ws_dst[r1 * 128 + c0 + 0] = facc[ni][2];
        ws_dst[r1 * 128 + c0 + 1] = facc[ni][3];
      }
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      const unsigned int done = atomicInc(&d_cnt[slot], static_cast<unsigned int>(sk_total - 1));
      sm_is_last = (done == static_cast<unsigned int>(sk_total - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!sm_is_last) return;
    __threadfence();

    const int tot_elems = m_here * 128;
    for (int idx = tid; idx < tot_elems; idx += 256) {
      float sum = 0.0f;
      for (int s_i = 0; s_i < sk_total; ++s_i) {
        const float* p = d_ws + (static_cast<size_t>(s_i) * n_slots + slot) * 2048u + idx;
        float v;
        asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
        sum += v;
      }
      reinterpret_cast<float*>(sm.out)[idx] = sum;
    }
    __syncthreads();
  } else {
    __syncthreads();
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int c0 = wn + (ni << 3) + (t4 << 1);
      sm.out[r0][c0 + 0] = facc[ni][0];
      sm.out[r0][c0 + 1] = facc[ni][1];
      sm.out[r1][c0 + 0] = facc[ni][2];
      sm.out[r1][c0 + 1] = facc[ni][3];
    }
    __syncthreads();
  }

  const int gr_base = nt0 << 4;
  const int col4 = lane << 2;
  const int out_base = gr_base + col4;
  float sr4[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    sr4[j] = (out_base + j < N) ? (__ldg(s_row + out_base + j) * unit) : 0.0f;
  }
  const uint32_t sw = (fuse_rot128 && out_signs) ? __ldg(out_signs + (out_base >> 5)) : 0u;
  const int sh = out_base & 31;

  for (int lm = warp; lm < m_here; lm += 8) {
    const int gm = m0 + lm;
    float ws = 0.0f;
    if (!USE_TMA_REDUCE || sk == 0) {
      if (x_wsum) {
        ws = __ldg(x_wsum + gm);
      } else if (x_sum) {
        double wloc = 0.0;
        const int64_t off = static_cast<int64_t>(gm) * n_blks;
        for (int b = lane; b < n_blks; b += 32) {
          wloc += static_cast<double>(__ldg(x_scale + off + b)) * static_cast<double>(__ldg(x_sum + off + b));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) wloc += __shfl_xor_sync(0xFFFFFFFFu, wloc, o);
        ws = static_cast<float>(__shfl_sync(0xFFFFFFFFu, wloc, 0));
      }
    }
    const float4 fv = *reinterpret_cast<const float4*>(&sm.out[lm][col4]);
    float r[4];
    r[0] = sr4[0] * fmaf(-Tr::kEffCentre, ws, fv.x);
    r[1] = sr4[1] * fmaf(-Tr::kEffCentre, ws, fv.y);
    r[2] = sr4[2] * fmaf(-Tr::kEffCentre, ws, fv.z);
    r[3] = sr4[3] * fmaf(-Tr::kEffCentre, ws, fv.w);
    if (fuse_rot128) {
      (void)warp_fwht128_4reg(r, lane);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if ((sw >> (sh + j)) & 1u) r[j] = -r[j];
      }
    }
    if constexpr (USE_TMA_REDUCE) {
      *reinterpret_cast<float4*>(&sm.out[lm][col4]) = make_float4(r[0], r[1], r[2], r[3]);
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (fuse_rot128 || (out_base + j < N)) write_seg_val(segs, gm, out_base + j, r[j], add_to_y);
      }
    }
  }
  if constexpr (USE_TMA_REDUCE) {
    const int cols_here = min(128, N - gr_base);
    if (cols_here > 0) {
      vx::arch::blackwell::bw_tma_reduce_add_rows_f32(
          segs.y[0] + static_cast<int64_t>(m0) * segs.ldy[0] + gr_base,
          segs.ldy[0], &sm.out[0][0], 128, m_here, cols_here);
    }
  }
#else
  (void)streams; (void)s_row; (void)out_signs; (void)unit; (void)x_i8; (void)x_scale;
  (void)x_sum; (void)x_wsum; (void)R; (void)N; (void)K; (void)b_a8; (void)sk_total;
  (void)fuse_rot128; (void)segs; (void)add_to_y; (void)d_ws; (void)d_cnt;
#endif
}

// ============================================================================
// 3f. Universal 1x Strip-Unpack + cuBLAS FP16 Tensor Core Prefill (`R >= 65`)
//     Eliminates 64x trellis re-decoding on `sm_70/75/80/86/89/100/120a`:
//       1) Per-row dynamically scaled `x_i8 * (x_scale / s_max) -> FP16` (0 overflow/underflow)
//       2) 1x bit-exact `q_u8 - centre -> FP16` strip unpack (0 ULP error across all 15 codes, 0 B spills)
//       3) `cuBLAS gemm_f16_tn_f32` (`CUBLAS_COMPUTE_32F`) + fused `s_max * s_row * unit` + `inv_rot128` epilogue
// ============================================================================

template <uint8_t CODE_U8>
__device__ __forceinline__ uint2 u8x4_to_centered_half4(uint32_t w) {
  using Tr = CodeTraits2<CODE_U8>;
  constexpr int kC256 = Tr::spec().c256;
  constexpr int kFloorC = kC256 >> 8;
  constexpr bool kHalfC = (kC256 & 255) != 0;
  static_assert((kC256 & 255) == 0 || (kC256 & 255) == 128, "FITQ 2.0 centre must be integer or half-integer");
  static_assert(kFloorC >= 0 && kFloorC <= 255, "FITQ 2.0 floor(centre) out of FP16 1024+u8 range");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
  // Exact IEEE-754 binary16 construction:
  //   0x6400 | u8      == +(1024 + u8)      (exact integer in [1024, 1279])
  //   0xE400 | kFloorC == -(1024 + kFloorC) (exact integer in [-1144, -1025])
  // Sum == u8 - kFloorC (exact), then optional -0.5 (0xB800) == u8 - centre (0 ULP error across all 15 codes!).
  constexpr uint32_t kExp1024 = 0x64006400u;
  constexpr uint16_t kNegInt16 = static_cast<uint16_t>(0xE400u | static_cast<uint16_t>(kFloorC));
  constexpr uint32_t kNegInt32 =
      static_cast<uint32_t>(kNegInt16) | (static_cast<uint32_t>(kNegInt16) << 16);
  const __half2 neg_int = *reinterpret_cast<const __half2*>(&kNegInt32);
  const uint32_t p0 = __byte_perm(w, kExp1024, 0x5150u);
  const uint32_t p1 = __byte_perm(w, kExp1024, 0x5352u);
  __half2 h0 = __hadd2(*reinterpret_cast<const __half2*>(&p0), neg_int);
  __half2 h1 = __hadd2(*reinterpret_cast<const __half2*>(&p1), neg_int);
  if constexpr (kHalfC) {
    constexpr uint32_t kNegHalf32 = 0xB800B800u;  // FP16(-0.5)
    const __half2 neg_half = *reinterpret_cast<const __half2*>(&kNegHalf32);
    h0 = __hadd2(h0, neg_half);
    h1 = __hadd2(h1, neg_half);
  }
  return make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1));
#else
  (void)kFloorC;
  (void)kHalfC;
  const __half h0 = __float2half_rn(static_cast<float>(w & 0xFFu) - Tr::kCentre);
  const __half h1 = __float2half_rn(static_cast<float>((w >> 8) & 0xFFu) - Tr::kCentre);
  const __half h2 = __float2half_rn(static_cast<float>((w >> 16) & 0xFFu) - Tr::kCentre);
  const __half h3 = __float2half_rn(static_cast<float>((w >> 24) & 0xFFu) - Tr::kCentre);
  const __half2 p0 = __halves2half2(h0, h1);
  const __half2 p1 = __halves2half2(h2, h3);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                    *reinterpret_cast<const uint32_t*>(&p1));
#endif
}

__global__ void __launch_bounds__(256, 4) fitq2_dequant_x_a8_to_f16_kernel(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    int r_here,
    int K,
    __half* __restrict__ x_f16_out,
    float* __restrict__ x_rmax_out) {
  __shared__ float sm_max[8];
  const int m = static_cast<int>(blockIdx.x);
  if (m >= r_here) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 7;

  const float* sc_row = x_scale + static_cast<int64_t>(m) * n_blks;
  float loc_max = 0.0f;
  for (int b = tid; b < n_blks; b += 256) {
    loc_max = fmaxf(loc_max, fabsf(__ldg(sc_row + b)));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    loc_max = fmaxf(loc_max, __shfl_xor_sync(0xFFFFFFFFu, loc_max, o));
  }
  if (lane == 0) sm_max[warp] = loc_max;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? sm_max[lane] : 0.0f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    }
    if (lane == 0) {
      sm_max[0] = v;
      x_rmax_out[m] = v;
    }
  }
  __syncthreads();

  const float rmax = sm_max[0];
  const float inv_rmax = (rmax > 0.0f) ? __fdiv_rn(1.0f, rmax) : 0.0f;
  const int8_t* xi_row = x_i8 + static_cast<int64_t>(m) * K;
  __half* dst_row = x_f16_out + static_cast<int64_t>(m) * K;
  const bool aligned4 = ((reinterpret_cast<uintptr_t>(xi_row) & 3u) == 0u);

  for (int blk = warp; blk < n_blks; blk += 8) {
    const float ns = __ldg(sc_row + blk) * inv_rmax;
    const int col = (blk << 7) + (lane << 2);
    int8_t q0, q1, q2, q3;
    if (aligned4) {
      const uint32_t w4 = __ldg(reinterpret_cast<const uint32_t*>(xi_row + col));
      q0 = static_cast<int8_t>(w4 & 0xFFu);
      q1 = static_cast<int8_t>((w4 >> 8) & 0xFFu);
      q2 = static_cast<int8_t>((w4 >> 16) & 0xFFu);
      q3 = static_cast<int8_t>((w4 >> 24) & 0xFFu);
    } else {
      q0 = __ldg(xi_row + col + 0);
      q1 = __ldg(xi_row + col + 1);
      q2 = __ldg(xi_row + col + 2);
      q3 = __ldg(xi_row + col + 3);
    }
    const __half2 h01 = __halves2half2(
        __float2half_rn(static_cast<float>(q0) * ns),
        __float2half_rn(static_cast<float>(q1) * ns));
    const __half2 h23 = __halves2half2(
        __float2half_rn(static_cast<float>(q2) * ns),
        __float2half_rn(static_cast<float>(q3) * ns));
    *reinterpret_cast<uint2*>(dst_row + col) = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h01),
        *reinterpret_cast<const uint32_t*>(&h23));
  }
}

template <uint8_t CODE_U8>
__global__ void __launch_bounds__(256, 4) fitq2_unpack_strip_f16_kernel(
    const uint32_t* __restrict__ streams,
    int NT_total,
    int nt_off,
    int nt_strip,
    int K,
    __half* __restrict__ d_w_f16) {
  using Tr = CodeTraits2<CODE_U8>;
  constexpr bool kUseU4 = ((Tr::kW & 3) == 0);
  struct SmemRaw {
    alignas(16) uint32_t raw[2][8 * Tr::kW];
  };
  __shared__ SmemRaw sm;

  const int ti0 = static_cast<int>(blockIdx.x) << 3;
  if (ti0 >= nt_strip) return;
  const int n_tiles_here = min(8, nt_strip - ti0);
  const int kt0 = static_cast<int>(blockIdx.y) << 1;
  const int KT = K >> 4;
  if (kt0 >= KT) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int raw_words = n_tiles_here * Tr::kW;
  const uint32_t* w0 = streams + (static_cast<int64_t>(kt0) * NT_total + nt_off + ti0) * Tr::kW;
  const uint32_t* w1 = w0 + static_cast<int64_t>(NT_total) * Tr::kW;

  if constexpr (kUseU4) {
    if ((reinterpret_cast<uintptr_t>(w0) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(w1) & 15u) == 0u) {
      const int raw_u4 = raw_words >> 2;
      const uint4* w0_4 = reinterpret_cast<const uint4*>(w0);
      const uint4* w1_4 = reinterpret_cast<const uint4*>(w1);
      uint4* s0_4 = reinterpret_cast<uint4*>(sm.raw[0]);
      uint4* s1_4 = reinterpret_cast<uint4*>(sm.raw[1]);
      for (int i = tid; i < raw_u4; i += 256) {
        s0_4[i] = __ldg(w0_4 + i);
        s1_4[i] = __ldg(w1_4 + i);
      }
    } else {
      for (int i = tid; i < raw_words; i += 256) {
        sm.raw[0][i] = __ldg(w0 + i);
        sm.raw[1][i] = __ldg(w1 + i);
      }
    }
  } else {
    for (int i = tid; i < raw_words; i += 256) {
      sm.raw[0][i] = __ldg(w0 + i);
      sm.raw[1][i] = __ldg(w1 + i);
    }
  }
  __syncthreads();

  const int d_sub = tid >> 7;
  const int d_ti = (tid >> 4) & 7;
  const int d_lr = tid & 15;
  if (d_ti >= n_tiles_here) return;

  const Fitq2RowPlan<CODE_U8> plan = Fitq2RowPlan<CODE_U8>::make(d_lr);
  uint32_t q0, q1, q2, q3;
  decode_row_16<CODE_U8, false>(sm.raw[d_sub] + d_ti * Tr::kW, plan, q0, q1, q2, q3);

  const uint2 h0 = u8x4_to_centered_half4<CODE_U8>(q0);
  const uint2 h1 = u8x4_to_centered_half4<CODE_U8>(q1);
  const uint2 h2 = u8x4_to_centered_half4<CODE_U8>(q2);
  const uint2 h3 = u8x4_to_centered_half4<CODE_U8>(q3);

  const int local_row = ((ti0 + d_ti) << 4) + d_lr;
  const int col0 = (kt0 + d_sub) << 4;
  uint4* dst = reinterpret_cast<uint4*>(d_w_f16 + static_cast<int64_t>(local_row) * K + col0);
  dst[0] = make_uint4(h0.x, h0.y, h1.x, h1.y);
  dst[1] = make_uint4(h2.x, h2.y, h3.x, h3.y);
}

// Unpacks Plain8 (`u8 ^ 0x80`, exact int8 in [-128, 127]) strip `[row_off .. row_off + n_strip) x K`
// directly to row-major FP16 for cuBLAS Tensor Core prefill (`0 B` spill, 0 ULP weight conversion).
__global__ void __launch_bounds__(256, 4) fitq2_unpack_plain8_strip_f16_kernel(
    const uint8_t* __restrict__ u8_w,
    int row_off,
    int n_strip,
    int K,
    __half* __restrict__ d_w_f16) {
  const int lr = static_cast<int>(blockIdx.y);
  if (lr >= n_strip) return;
  const int col = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) << 2;
  if (col >= K) return;
  const uint8_t* src = u8_w + static_cast<int64_t>(row_off + lr) * K + col;
  uint32_t w4 = 0u;
  if ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u) {
    w4 = __ldg(reinterpret_cast<const uint32_t*>(src)) ^ 0x80808080u;
  } else {
    const uint32_t b0 = static_cast<uint32_t>(__ldg(src + 0)) ^ 0x80u;
    const uint32_t b1 = static_cast<uint32_t>(__ldg(src + 1)) ^ 0x80u;
    const uint32_t b2 = static_cast<uint32_t>(__ldg(src + 2)) ^ 0x80u;
    const uint32_t b3 = static_cast<uint32_t>(__ldg(src + 3)) ^ 0x80u;
    w4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
  const int8_t q0 = static_cast<int8_t>(w4 & 0xFFu);
  const int8_t q1 = static_cast<int8_t>((w4 >> 8) & 0xFFu);
  const int8_t q2 = static_cast<int8_t>((w4 >> 16) & 0xFFu);
  const int8_t q3 = static_cast<int8_t>((w4 >> 24) & 0xFFu);
  const __half2 h01 = __halves2half2(__int2half_rn(static_cast<int>(q0)), __int2half_rn(static_cast<int>(q1)));
  const __half2 h23 = __halves2half2(__int2half_rn(static_cast<int>(q2)), __int2half_rn(static_cast<int>(q3)));
  *reinterpret_cast<uint2*>(d_w_f16 + static_cast<int64_t>(lr) * K + col) = make_uint2(
      *reinterpret_cast<const uint32_t*>(&h01),
      *reinterpret_cast<const uint32_t*>(&h23));
}

template <bool FUSE_ROT128>
__global__ void __launch_bounds__(256, 4) fitq2_strip_epilogue_kernel(
    const float* __restrict__ y_raw,
    const float* __restrict__ x_rmax,
    const float* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs,
    float unit,
    int m0,
    int r_here,
    int row_off,
    int n_strip,
    Fitq2OutSeg4 segs,
    bool add_to_y) {
  if constexpr (FUSE_ROT128) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blk128 = static_cast<int>(blockIdx.x);
    const int lm = (static_cast<int>(blockIdx.y) << 3) + warp;
    if (lm >= r_here) return;
    const int col_local = (blk128 << 7) + (lane << 2);
    const int col_global = row_off + col_local;
    const float4 y4 = *reinterpret_cast<const float4*>(
        y_raw + static_cast<int64_t>(lm) * n_strip + col_local);
    const float ru = __ldg(x_rmax + lm) * unit;
    float r[4];
    r[0] = y4.x * (__ldg(s_row + col_global + 0) * ru);
    r[1] = y4.y * (__ldg(s_row + col_global + 1) * ru);
    r[2] = y4.z * (__ldg(s_row + col_global + 2) * ru);
    r[3] = y4.w * (__ldg(s_row + col_global + 3) * ru);
    (void)warp_fwht128_4reg(r, lane);
    const uint32_t sw = out_signs ? __ldg(out_signs + (col_global >> 5)) : 0u;
    const int sh = col_global & 31;
    const int gm = m0 + lm;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float v = r[j];
      if ((sw >> (sh + j)) & 1u) v = -v;
      write_seg_val(segs, gm, col_global + j, v, add_to_y);
    }
  } else {
    (void)out_signs;
    const int col_local = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int lm = static_cast<int>(blockIdx.y);
    if (lm >= r_here || col_local >= n_strip) return;
    const int col_global = row_off + col_local;
    const float ru = __ldg(x_rmax + lm) * unit;
    const float val = y_raw[static_cast<int64_t>(lm) * n_strip + col_local] *
                      (__ldg(s_row + col_global) * ru);
    write_seg_val(segs, m0 + lm, col_global, val, add_to_y);
  }
}

#if defined(CX_ARCH_PACK_ADA)
// ============================================================================
// 3g. Ada `sm_89` (`L4`, `L40S`, `RTX 4090`) 2x Full-Rate Block-128 FP8 E4M3 Prefill (`R >= 65`)
//     - Unpacks FITQ 2.0 trellis streams directly to Block-128 E4M3 with `s_row * unit` fused into `w_scales`
//     - Quantizes Block-128 `x_i8 * x_scale` directly to Block-128 E4M3 (`peak_x = 16.0`, `peak_w = 4.0` -> overflow-free!)
//     - Runs `vx::arch::ada::launch_ada_fp8_block128_gemm` (full-rate `f16`-acc on GeForce / `f32`-acc on DC Ada)
//     - Supports `rot_out <= 1`, in-place `inv_rot_out` (`!add_to_y`), AND fused `inv_rot128` + `add_to_y=true`!
// ============================================================================
struct Fitq2AdaOutSeg4 {
  float* y[4] = {nullptr, nullptr, nullptr, nullptr};
  int end_row[4] = {0, 0, 0, 0};
  int ldy[4] = {0, 0, 0, 0};
  int nseg = 1;

  static Fitq2AdaOutSeg4 from(const Fitq2OutSeg4& s) {
    Fitq2AdaOutSeg4 o{};
    o.nseg = s.nseg;
    for (int i = 0; i < 4; ++i) {
      o.y[i] = s.y[i];
      o.end_row[i] = s.end_row[i];
      o.ldy[i] = s.ldy[i];
    }
    return o;
  }

  static Fitq2AdaOutSeg4 single(float* d_y, int N, int ldy_val) {
    Fitq2AdaOutSeg4 o{};
    o.y[0] = d_y;
    o.end_row[0] = N;
    o.ldy[0] = ldy_val;
    o.nseg = 1;
    return o;
  }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ >= 1200)
  __device__ __forceinline__ float* ptr(int tok, int g_row) const {
    if (nseg <= 1 || g_row < end_row[0]) {
      return y[0] + static_cast<size_t>(tok) * static_cast<size_t>(ldy[0]) + g_row;
    }
    if (nseg <= 2 || g_row < end_row[1]) {
      return y[1] + static_cast<size_t>(tok) * static_cast<size_t>(ldy[1]) + (g_row - end_row[0]);
    }
    if (nseg <= 3 || g_row < end_row[2]) {
      return y[2] + static_cast<size_t>(tok) * static_cast<size_t>(ldy[2]) + (g_row - end_row[1]);
    }
    return y[3] + static_cast<size_t>(tok) * static_cast<size_t>(ldy[3]) + (g_row - end_row[2]);
  }

  __device__ __forceinline__ float scale_at(int /*g_row*/) const { return 1.0f; }
#endif
};

__global__ void __launch_bounds__(256, 4) fitq2_quant_x_a8_to_ada_fp8_sm89_kernel(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    int r_here,
    int K,
    uint8_t* __restrict__ a_codes,
    float* __restrict__ a_scales) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ >= 1200)
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 7;
  const int total_blks = r_here * nb;

  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / nb;
    const int b = idx - r * nb;
    const float sc_in = __ldg(x_scale + static_cast<int64_t>(r) * nb + b);
    const uint32_t q4 = __ldg(
        reinterpret_cast<const uint32_t*>(x_i8 + static_cast<int64_t>(r) * K + (b << 7)) + lane);
    const int i0 = static_cast<int>(static_cast<int8_t>(q4 & 0xFFu));
    const int i1 = static_cast<int>(static_cast<int8_t>((q4 >> 8) & 0xFFu));
    const int i2 = static_cast<int>(static_cast<int8_t>((q4 >> 16) & 0xFFu));
    const int i3 = static_cast<int>(static_cast<int8_t>((q4 >> 24) & 0xFFu));
    int qmax = max(max(abs(i0), abs(i1)), max(abs(i2), abs(i3)));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, m));

    const float amax = fabsf(sc_in) * static_cast<float>(qmax);
    const bool valid = (amax > 0.0f) && isfinite(amax);
    const float blk_sc = valid ? (amax * (1.0f / vx::arch::ada::kAdaFp8ActPeak)) : 0.0f;
    const float mult = valid ? copysignf(vx::arch::ada::kAdaFp8ActPeak / static_cast<float>(qmax), sc_in) : 0.0f;

    const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(static_cast<float>(i0) * mult, static_cast<float>(i1) * mult);
    const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(static_cast<float>(i2) * mult, static_cast<float>(i3) * mult);
    *reinterpret_cast<uint32_t*>(a_codes + static_cast<size_t>(r) * K + (b << 7) + (lane << 2)) =
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    if (lane == 0) {
      a_scales[static_cast<size_t>(b) * static_cast<size_t>(r_here) + r] = blk_sc;
    }
  }
#else
  (void)x_i8; (void)x_scale; (void)r_here; (void)K; (void)a_codes; (void)a_scales;
#endif
}

template <uint8_t CODE_U8>
__global__ void __launch_bounds__(256, 4) fitq2_unpack_strip_ada_fp8_sm89_kernel(
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    float unit,
    int NT_total,
    int nt_off,
    int nt_strip,
    int n_strip,
    int K,
    uint8_t* __restrict__ w_codes_out,
    float* __restrict__ w_scales_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ >= 1200)
  using Tr = CodeTraits2<CODE_U8>;
  constexpr bool kUseU4 = ((Tr::kW & 3) == 0);
  struct SmemRaw {
    alignas(16) uint32_t raw[8][2 * Tr::kW];
  };
  __shared__ SmemRaw sm;

  const int ti0 = static_cast<int>(blockIdx.x) << 1;
  if (ti0 >= nt_strip) return;
  const int n_tiles_here = min(2, nt_strip - ti0);
  const int blk = static_cast<int>(blockIdx.y);
  const int nb = K >> 7;
  if (blk >= nb) return;
  const int kt0 = blk << 3;

  const int tid = static_cast<int>(threadIdx.x);
  const int load_kt = tid >> 5;
  const int load_lane = tid & 31;
  const int raw_words = n_tiles_here * Tr::kW;
  const uint32_t* w_src = streams + (static_cast<int64_t>(kt0 + load_kt) * NT_total + nt_off + ti0) * Tr::kW;
  if constexpr (kUseU4) {
    if ((reinterpret_cast<uintptr_t>(w_src) & 15u) == 0u) {
      const int raw_u4 = raw_words >> 2;
      const uint4* s4 = reinterpret_cast<const uint4*>(w_src);
      uint4* d4 = reinterpret_cast<uint4*>(sm.raw[load_kt]);
      for (int i = load_lane; i < raw_u4; i += 32) d4[i] = __ldg(s4 + i);
    } else {
      for (int i = load_lane; i < raw_words; i += 32) sm.raw[load_kt][i] = __ldg(w_src + i);
    }
  } else {
    for (int i = load_lane; i < raw_words; i += 32) sm.raw[load_kt][i] = __ldg(w_src + i);
  }
  __syncthreads();

  const int row_in_cta = tid >> 3;  // 0..31 (2 N-tiles = 32 rows; 8 consecutive lanes = 8 K-tiles of 1 row!)
  const int d_ti = row_in_cta >> 4; // 0..1 (warp-uniform: warps 0..3 => 0, warps 4..7 => 1)
  if (d_ti >= n_tiles_here) return;
  const int d_lr = row_in_cta & 15;
  const int kt_l = tid & 7;

  const Fitq2RowPlan<CODE_U8> plan = Fitq2RowPlan<CODE_U8>::make(d_lr);
  uint32_t q0, q1, q2, q3;
  decode_row_16<CODE_U8, false>(sm.raw[kt_l] + d_ti * Tr::kW, plan, q0, q1, q2, q3);

  auto max_abs4 = [](uint32_t q) -> float {
    const float f0 = fabsf(static_cast<float>(q & 0xFFu) - Tr::kCentre);
    const float f1 = fabsf(static_cast<float>((q >> 8) & 0xFFu) - Tr::kCentre);
    const float f2 = fabsf(static_cast<float>((q >> 16) & 0xFFu) - Tr::kCentre);
    const float f3 = fabsf(static_cast<float>((q >> 24) & 0xFFu) - Tr::kCentre);
    return fmaxf(fmaxf(f0, f1), fmaxf(f2, f3));
  };
  float amax = fmaxf(fmaxf(max_abs4(q0), max_abs4(q1)), fmaxf(max_abs4(q2), max_abs4(q3)));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));

  const int local_row = ((ti0 + d_ti) << 4) + d_lr;
  const int global_row = (nt_off << 4) + local_row;
  const float sr_u = __ldg(s_row + global_row) * unit;
  const bool valid = (amax > 0.0f) && isfinite(amax) && isfinite(sr_u) && (sr_u != 0.0f);
  const float blk_sc = valid ? (sr_u * amax * (1.0f / vx::arch::ada::kAdaFp8WgtPeak)) : 0.0f;
  const float inv_w = valid ? (vx::arch::ada::kAdaFp8WgtPeak / amax) : 0.0f;

  auto pack_fp8_4 = [&](uint32_t q) -> uint32_t {
    const float v0 = (static_cast<float>(q & 0xFFu) - Tr::kCentre) * inv_w;
    const float v1 = (static_cast<float>((q >> 8) & 0xFFu) - Tr::kCentre) * inv_w;
    const float v2 = (static_cast<float>((q >> 16) & 0xFFu) - Tr::kCentre) * inv_w;
    const float v3 = (static_cast<float>((q >> 24) & 0xFFu) - Tr::kCentre) * inv_w;
    const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v0, v1);
    const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v2, v3);
    return static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
  };
  const uint4 e16 = make_uint4(pack_fp8_4(q0), pack_fp8_4(q1), pack_fp8_4(q2), pack_fp8_4(q3));
  const int col0 = (blk << 7) + (kt_l << 4);
  *reinterpret_cast<uint4*>(w_codes_out + static_cast<size_t>(local_row) * K + col0) = e16;
  if (kt_l == 0) {
    w_scales_out[static_cast<size_t>(blk) * static_cast<size_t>(n_strip) + local_row] = blk_sc;
  }
#else
  (void)streams; (void)s_row; (void)unit; (void)NT_total; (void)nt_off; (void)nt_strip;
  (void)n_strip; (void)K; (void)w_codes_out; (void)w_scales_out;
#endif
}

__global__ void __launch_bounds__(256, 4) fitq2_ada_fp8_rot128_epilogue_kernel(
    const float* __restrict__ y_raw,
    const uint32_t* __restrict__ out_signs,
    int m0,
    int r_here,
    int row_off,
    int n_strip,
    Fitq2OutSeg4 segs,
    bool add_to_y) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int blk128 = static_cast<int>(blockIdx.x);
  const int lm = (static_cast<int>(blockIdx.y) << 3) + warp;
  if (lm >= r_here) return;
  const int col_local = (blk128 << 7) + (lane << 2);
  const int col_global = row_off + col_local;
  const float4 y4 = *reinterpret_cast<const float4*>(
      y_raw + static_cast<int64_t>(lm) * n_strip + col_local);
  float r[4] = {y4.x, y4.y, y4.z, y4.w};
  (void)warp_fwht128_4reg(r, lane);
  const uint32_t sw = out_signs ? __ldg(out_signs + (col_global >> 5)) : 0u;
  const int sh = col_global & 31;
  const int gm = m0 + lm;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float v = r[j];
    if ((sw >> (sh + j)) & 1u) v = -v;
    write_seg_val(segs, gm, col_global + j, v, add_to_y);
  }
}
#endif  // defined(CX_ARCH_PACK_ADA)

// ============================================================================
// 4. Plain8 FITQ 2.0 Linear & Fused LM-Head Argmax (`u8 ^ 0x80`, eff_centre = 0)
// ============================================================================

__global__ void __launch_bounds__(128, 4) fitq2_plain8_exact_kernel(
    const uint8_t* __restrict__ u8_w, const float* __restrict__ s_row,
    const float* __restrict__ x_rot_f32, int R, int N, int K, int ld_y,
    bool add_to_y, float* __restrict__ y_out) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = (static_cast<int>(blockIdx.x) << 2) + warp;
  if (row >= N) return;
  const uint8_t* wrow = u8_w + static_cast<int64_t>(row) * K;
  const float sr = __ldg(s_row + row);

  for (int m = static_cast<int>(blockIdx.y); m < R; m += static_cast<int>(gridDim.y)) {
    const float* xm = x_rot_f32 + static_cast<int64_t>(m) * K;
    float acc = 0.0f;
    for (int c = lane; c < K; c += 32) {
      acc = fmaf(static_cast<float>(__ldg(wrow + c)) - 128.0f, xm[c], acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    if (lane == 0) {
      float* dst = y_out + static_cast<int64_t>(m) * ld_y + row;
      const float val = acc * sr;
      *dst = add_to_y ? (*dst + val) : val;
    }
  }
}

// Decode GEMV (`M == 1..4`): 4 warps = 4 rows/CTA, 16-byte coalesced `uint4` weight loads + signed `u8 ^ 0x80` dp4a!
template <int BM>
__global__ void __launch_bounds__(128, 4) fitq2_plain8_gemv_kernel(
    const uint8_t* __restrict__ u8_w, const float* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    int R, int N, int K, int b_a8, int ld_y, bool add_to_y, float* __restrict__ y_out) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = (static_cast<int>(blockIdx.x) << 2) + warp;
  if (row >= N) return;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  if (m0 >= R) return;
  const int m_here = min(BM, R - m0);

  const uint8_t* wrow = u8_w + static_cast<int64_t>(row) * K;
  const float sr = __ldg(s_row + row);
  const int n_blks = K / b_a8;
  const int b_q4 = b_a8 >> 2;

  float facc[BM];
#pragma unroll
  for (int mi = 0; mi < BM; ++mi) facc[mi] = 0.0f;

  for (int blk = 0; blk < n_blks; ++blk) {
    const int c0 = blk * b_a8;
    int32_t acc[BM];
#pragma unroll
    for (int mi = 0; mi < BM; ++mi) acc[mi] = 0;

    for (int qi = lane; qi < b_q4; qi += 32) {
      const int col = c0 + (qi << 2);
      const uint32_t w4 = __ldg(reinterpret_cast<const uint32_t*>(wrow + col)) ^ 0x80808080u;
#pragma unroll
      for (int mi = 0; mi < BM; ++mi) {
        if (mi < m_here) {
          const uint32_t x4 = __ldg(reinterpret_cast<const uint32_t*>(x_i8 + static_cast<int64_t>(m0 + mi) * K + col));
          acc[mi] = dp4a_s8s8(x4, w4, acc[mi]);
        }
      }
    }
#pragma unroll
    for (int mi = 0; mi < BM; ++mi) {
      if (mi < m_here) {
        int32_t s = acc[mi];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
        if (lane == 0) {
          facc[mi] = fmaf(__ldg(x_scale + static_cast<int64_t>(m0 + mi) * n_blks + blk), static_cast<float>(s), facc[mi]);
        }
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int mi = 0; mi < BM; ++mi) {
      if (mi < m_here) {
        float* dst = y_out + static_cast<int64_t>(m0 + mi) * ld_y + row;
        const float val = facc[mi] * sr;
        *dst = add_to_y ? (*dst + val) : val;
      }
    }
  }
}

// Prefill Batched Tiled Plain8 GEMM (`BM = 32, BN = 64, BK = 16`, 256 threads, `0 B` spill).
__global__ void __launch_bounds__(256, 2) fitq2_plain8_gemm_dp4a_kernel(
    const uint8_t* __restrict__ u8_w, const float* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    int R, int N, int K, int b_a8, int ld_y, bool add_to_y, float* __restrict__ y_out) {
  __shared__ uint32_t sm_W[64][4];
  __shared__ uint32_t sm_X[32][4];

  const int n0 = static_cast<int>(blockIdx.x) << 6;
  if (n0 >= N) return;
  const int n_here = min(64, N - n0);
  const int m0 = static_cast<int>(blockIdx.y) << 5;
  if (m0 >= R) return;
  const int m_here = min(32, R - m0);

  const int tid = static_cast<int>(threadIdx.x);
  const int tm = tid >> 4;
  const int tn = tid & 15;
  const int n_blks = K / b_a8;
  const int kt_per_blk = b_a8 >> 4;

  float facc[2][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) facc[mi][ni] = 0.0f;

  for (int blk = 0; blk < n_blks; ++blk) {
    int32_t acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    const int kt0 = blk * kt_per_blk;
    for (int dt = 0; dt < kt_per_blk; ++dt) {
      const int k_off = (kt0 + dt) << 4;
      // 256 threads load 64 x 4 uint32 weights with signed XOR
      const int wl_r = tid >> 2;
      const int wl_c = tid & 3;
      sm_W[wl_r][wl_c] =
          (wl_r < n_here)
              ? (__ldg(reinterpret_cast<const uint32_t*>(u8_w + static_cast<int64_t>(n0 + wl_r) * K + k_off + (wl_c << 2))) ^
                 0x80808080u)
              : 0u;
      if (tid < 128) {
        const int xl_r = tid >> 2;
        const int xl_c = tid & 3;
        sm_X[xl_r][xl_c] =
            (xl_r < m_here)
                ? __ldg(reinterpret_cast<const uint32_t*>(x_i8 + static_cast<int64_t>(m0 + xl_r) * K + k_off + (xl_c << 2)))
                : 0u;
      }
      __syncthreads();

      const int nr0 = tn << 2;
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        const uint32_t w0 = sm_W[nr0 + 0][kc];
        const uint32_t w1 = sm_W[nr0 + 1][kc];
        const uint32_t w2 = sm_W[nr0 + 2][kc];
        const uint32_t w3 = sm_W[nr0 + 3][kc];
        const uint32_t x0 = sm_X[tm][kc];
        const uint32_t x1 = sm_X[tm + 16][kc];
        acc[0][0] = dp4a_s8s8(x0, w0, acc[0][0]);
        acc[0][1] = dp4a_s8s8(x0, w1, acc[0][1]);
        acc[0][2] = dp4a_s8s8(x0, w2, acc[0][2]);
        acc[0][3] = dp4a_s8s8(x0, w3, acc[0][3]);
        acc[1][0] = dp4a_s8s8(x1, w0, acc[1][0]);
        acc[1][1] = dp4a_s8s8(x1, w1, acc[1][1]);
        acc[1][2] = dp4a_s8s8(x1, w2, acc[1][2]);
        acc[1][3] = dp4a_s8s8(x1, w3, acc[1][3]);
      }
      __syncthreads();
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int lm = tm + mi * 16;
      if (lm < m_here) {
        const float sc = __ldg(x_scale + static_cast<int64_t>(m0 + lm) * n_blks + blk);
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          facc[mi][ni] = fmaf(sc, static_cast<float>(acc[mi][ni]), facc[mi][ni]);
        }
      }
    }
  }

  const int gr0 = n0 + (tn << 2);
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int lm = tm + mi * 16;
    if (lm < m_here) {
      float* dst_row = y_out + static_cast<int64_t>(m0 + lm) * ld_y;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int gr = gr0 + ni;
        if (gr < N) {
          const float val = facc[mi][ni] * __ldg(s_row + gr);
          dst_row[gr] = add_to_y ? (dst_row[gr] + val) : val;
        }
      }
    }
  }
}

// Fused Plain8 LM-Head Argmax Stage 1 (128 rows / CTA -> block max) & Stage 2 (final argmax).
__global__ void __launch_bounds__(256, 2) fitq2_plain8_lm_argmax_s1_kernel(
    const uint8_t* __restrict__ u8_w, const float* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    int R, int V, int K, int b_a8, int n_vblks,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
  __shared__ float sm_v[8];
  __shared__ int32_t sm_i[8];

  const int vblk = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  if (m >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row0 = vblk << 7;  // 128 rows per CTA, 16 rows per warp
  const int n_blks = K / b_a8;
  const int b_q4 = b_a8 >> 2;
  const int8_t* xm = x_i8 + static_cast<int64_t>(m) * K;
  const float* scm = x_scale + static_cast<int64_t>(m) * n_blks;

  float best_v = -1e38f;
  int32_t best_i = 0;

  for (int r_in = warp; r_in < 128; r_in += 8) {
    const int r = row0 + r_in;
    if (r >= V) break;
    const uint8_t* wrow = u8_w + static_cast<int64_t>(r) * K;
    float facc = 0.0f;
    for (int blk = 0; blk < n_blks; ++blk) {
      const int c0 = blk * b_a8;
      int32_t acc = 0;
      for (int qi = lane; qi < b_q4; qi += 32) {
        const int col = c0 + (qi << 2);
        const uint32_t w4 = __ldg(reinterpret_cast<const uint32_t*>(wrow + col)) ^ 0x80808080u;
        const uint32_t x4 = __ldg(reinterpret_cast<const uint32_t*>(xm + col));
        acc = dp4a_s8s8(x4, w4, acc);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
      if (lane == 0) facc = fmaf(__ldg(scm + blk), static_cast<float>(acc), facc);
    }
    if (lane == 0) {
      const float val = facc * __ldg(s_row + r);
      if (val > best_v || (val == best_v && r < best_i)) {
        best_v = val;
        best_i = r;
      }
    }
  }
  if (lane == 0) {
    sm_v[warp] = best_v;
    sm_i[warp] = best_i;
  }
  __syncthreads();
  if (warp == 0) {
    float bv = (lane < 8) ? sm_v[lane] : -1e38f;
    int32_t bi = (lane < 8) ? sm_i[lane] : 0x7FFFFFFF;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      blk_val[static_cast<int64_t>(m) * n_vblks + vblk] = bv;
      blk_idx[static_cast<int64_t>(m) * n_vblks + vblk] = bi;
    }
  }
}

__global__ void __launch_bounds__(256, 2) fitq2_plain8_lm_argmax_s2_kernel(
    const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
    int R, int n_vblks, int32_t* __restrict__ argmax_out, float* __restrict__ maxval_out) {
  __shared__ float sm_v[8];
  __shared__ int32_t sm_i[8];
  const int m = static_cast<int>(blockIdx.x);
  if (m >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* bv_row = blk_val + static_cast<int64_t>(m) * n_vblks;
  const int32_t* bi_row = blk_idx + static_cast<int64_t>(m) * n_vblks;

  float bv = -1e38f;
  int32_t bi = 0x7FFFFFFF;
  for (int i = tid; i < n_vblks; i += 256) {
    const float v = bv_row[i];
    const int32_t idx = bi_row[i];
    if (v > bv || (v == bv && idx < bi)) {
      bv = v;
      bi = idx;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
  __syncthreads();
  if (warp == 0) {
    float fv = (lane < 8) ? sm_v[lane] : -1e38f;
    int32_t fi = (lane < 8) ? sm_i[lane] : 0x7FFFFFFF;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, fv, o);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, fi, o);
      if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
    }
    if (lane == 0) {
      if (argmax_out) argmax_out[m] = fi;
      if (maxval_out) maxval_out[m] = fv;
    }
  }
}

// ============================================================================
// 5. Lookup Table GPU Decoders (`packedrow` & `int8row`)
// ============================================================================

__device__ __forceinline__ float f16_u16_to_f32(uint16_t bits) {
  __half h;
  memcpy(&h, &bits, sizeof(h));
  return __half2float(h);
}

template <uint8_t CODE_U8>
__global__ void __launch_bounds__(256, 2) fitq2_packedrow_lookup_kernel(
    const uint32_t* __restrict__ streams, const uint16_t* __restrict__ scales_f16,
    float unit, const int32_t* __restrict__ token_ids, int M, int d,
    float* __restrict__ out_f32, float embd_scale) {
  using Tr = CodeTraits2<CODE_U8>;
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = static_cast<int>(threadIdx.x);

  const int32_t tok = token_ids[m];
  const int nfull = d / 256;
  const int rem = d - nfull * 256;
  const Fitq2CodeSpec sp = Tr::spec();
  const int rw = vx::fitq2::row_words(d, sp);
  const uint32_t* row_w = streams + static_cast<int64_t>(tok) * rw;
  const float scale = f16_u16_to_f32(__ldg(scales_f16 + tok)) * unit * embd_scale;
  float* dst = out_f32 + static_cast<int64_t>(m) * d;

  // Full 256-value pieces: 64 quads/piece -> 64 threads per piece
  for (int p = 0; p < nfull; ++p) {
    const uint32_t* pw = row_w + p * Tr::kW;
    if (tid < 64) {
      const int lr = tid >> 2;
      const int c4 = tid & 3;
      const uint32_t q4 = decode_tile_quad<CODE_U8, false>(pw, lr, c4);
      const int c0 = p * 256 + (tid << 2);
      dst[c0 + 0] = (static_cast<float>(q4 & 0xFFu) - Tr::kCentre) * scale;
      dst[c0 + 1] = (static_cast<float>((q4 >> 8) & 0xFFu) - Tr::kCentre) * scale;
      dst[c0 + 2] = (static_cast<float>((q4 >> 16) & 0xFFu) - Tr::kCentre) * scale;
      dst[c0 + 3] = (static_cast<float>((q4 >> 24) & 0xFFu) - Tr::kCentre) * scale;
    }
  }
  // Short tail ring (r = d % 256, multiple of 32, or 64 if V == 16)
  if (rem > 0) {
    const uint32_t* tw = row_w + nfull * Tr::kW;
    const int ns = rem / Tr::kV;
    const auto rc = vx::fitq2::ring_word_counts(ns, sp);
    const int nq = Tr::kV / 4;
    if (tid < ns) {
      const int t = tid;
      const uint32_t st = vx::fitq2::extract_coarse_window(tw, rc.w_c, ns, Tr::kScBits, Tr::kL, t);
      const int ph = t & 3;
      const uint32_t A = st * vx::fitq2::fitq2_k0(ph);
      const uint32_t B = st * vx::fitq2::fitq2_k1(ph);
      const uint32_t fw = (Tr::kFBits > 0) ? vx::fitq2::extract_fine_word(tw + rc.w_c, t, Tr::kFBits) : 0u;
      for (int qi = 0; qi < nq; ++qi) {
        uint32_t q4 = vx::fitq2::decode_coarse_quad(Tr::kFamily, A, B, qi);
        if constexpr (Tr::kFBits > 0) {
        q4 = q4 * static_cast<uint32_t>(Tr::spec().sc) + fw * static_cast<uint32_t>(Tr::spec().delta);
      }
        const int c0 = nfull * 256 + t * Tr::kV + qi * 4;
        dst[c0 + 0] = (static_cast<float>(q4 & 0xFFu) - Tr::kCentre) * scale;
        dst[c0 + 1] = (static_cast<float>((q4 >> 8) & 0xFFu) - Tr::kCentre) * scale;
        dst[c0 + 2] = (static_cast<float>((q4 >> 16) & 0xFFu) - Tr::kCentre) * scale;
        dst[c0 + 3] = (static_cast<float>((q4 >> 24) & 0xFFu) - Tr::kCentre) * scale;
      }
    }
  }
}

__global__ void __launch_bounds__(256, 4) fitq2_int8row_lookup_kernel(
    const uint8_t* __restrict__ u8, const uint16_t* __restrict__ scales_f16,
    const int32_t* __restrict__ token_ids, int M, int d,
    float* __restrict__ out_f32, float embd_scale) {
  const int m = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (m >= M || c >= d) return;
  const int32_t tok = token_ids[m];
  const float scale = f16_u16_to_f32(__ldg(scales_f16 + tok)) * embd_scale;
  const uint8_t v = __ldg(u8 + static_cast<int64_t>(tok) * d + c);
  out_f32[static_cast<int64_t>(m) * d + c] = (static_cast<float>(v) - 128.0f) * scale;
}

// ============================================================================
// Device capability query, CUDA-Graph-safe Split-K Scratch & 15-code dispatch
// ============================================================================

struct Fitq2StreamScratchKey {
  int dev = 0;
  uintptr_t stream = 0;
  bool operator==(const Fitq2StreamScratchKey& o) const noexcept {
    return dev == o.dev && stream == o.stream;
  }
};

struct Fitq2StreamScratchKeyHash {
  size_t operator()(const Fitq2StreamScratchKey& k) const noexcept {
    return std::hash<uintptr_t>{}(k.stream) ^ (static_cast<size_t>(k.dev) * 2654435761u);
  }
};

struct Fitq2SplitKScratch {
  static constexpr size_t kLargeWsElems = 4ull * 1024ull * 1024ull;  // 16 MiB (float)
  static constexpr size_t kBaseWsElems = 1ull * 1024ull * 1024ull;   // 4 MiB fallback
  static constexpr size_t kMaxCnt = 16384ull;
  static constexpr int kRotMaxRows = 64;

  float* d_ws = nullptr;
  unsigned int* d_cnt = nullptr;
  double* d_rot_ws = nullptr;
  unsigned int* d_rot_cnt = nullptr;
  size_t ws_elems = 0;
  uint8_t* d_strip_slab = nullptr;
  size_t strip_slab_bytes = 0;
  bool strip_alloc_failed = false;
};

struct Fitq2StripSlab {
  uint8_t* ptr = nullptr;
  size_t bytes = 0;
};

inline bool fitq2_strip_prefill_enabled() {
  static const bool kOn = []() {
    const char* e = std::getenv("VX_FITQ2_STRIP_PREFILL");
    if (!e || !*e) return true;
    return std::atoi(e) != 0;
  }();
  return kOn;
}

inline size_t fitq2_strip_prefill_override_bytes() {
  static const size_t kBytes = []() -> size_t {
    const char* e = std::getenv("VX_FITQ2_STRIP_MB");
    if (!e || !*e) return 0u;
    const int mb = std::atoi(e);
    if (mb <= 0) return 0u;
    return static_cast<size_t>(std::clamp(mb, 16, 512)) << 20;
  }();
  return kBytes;
}

struct Fitq2ScratchRegistry {
  std::mutex mu;
  std::unordered_map<Fitq2StreamScratchKey, Fitq2SplitKScratch, Fitq2StreamScratchKeyHash> map;
};

Fitq2ScratchRegistry& fitq2_scratch_registry() {
  static Fitq2ScratchRegistry* reg = new Fitq2ScratchRegistry();
  return *reg;
}

bool fitq2_stream_is_capturing(cudaStream_t s) {
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &st) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return st != cudaStreamCaptureStatusNone;
}

Fitq2SplitKScratch alloc_fitq2_scratch_for_entry(Fitq2SplitKScratch& sk, cudaStream_t s) {
  if (sk.d_ws && sk.d_cnt && sk.d_rot_ws && sk.d_rot_cnt) return sk;
  size_t free_b = 0, total_b = 0;
  const bool mem_ok = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
  if (!mem_ok) (void)cudaGetLastError();
  size_t want_elems = (mem_ok && free_b > Fitq2SplitKScratch::kLargeWsElems * sizeof(float) + (256ull << 20))
                          ? Fitq2SplitKScratch::kLargeWsElems
                          : Fitq2SplitKScratch::kBaseWsElems;
  if (mem_ok && free_b <= Fitq2SplitKScratch::kBaseWsElems * sizeof(float) + (64ull << 20)) {
    return {};
  }
  float* new_ws = nullptr;
  if (cudaMalloc(&new_ws, want_elems * sizeof(float)) != cudaSuccess) {
    (void)cudaGetLastError();
    want_elems = Fitq2SplitKScratch::kBaseWsElems;
    if (cudaMalloc(&new_ws, want_elems * sizeof(float)) != cudaSuccess) {
      (void)cudaGetLastError();
      return {};
    }
  }
  unsigned int* new_cnt = nullptr;
  double* new_rws = nullptr;
  unsigned int* new_rcnt = nullptr;
  const size_t cnt_b = Fitq2SplitKScratch::kMaxCnt * sizeof(unsigned int);
  const size_t rws_b = static_cast<size_t>(Fitq2SplitKScratch::kRotMaxRows) * 32u * sizeof(double);
  const size_t rcnt_b = static_cast<size_t>(Fitq2SplitKScratch::kRotMaxRows) * sizeof(unsigned int);
  if (cudaMalloc(&new_cnt, cnt_b) != cudaSuccess ||
      cudaMalloc(&new_rws, rws_b) != cudaSuccess ||
      cudaMalloc(&new_rcnt, rcnt_b) != cudaSuccess ||
      cudaMemsetAsync(new_cnt, 0, cnt_b, s) != cudaSuccess ||
      cudaMemsetAsync(new_rcnt, 0, rcnt_b, s) != cudaSuccess) {
    (void)cudaGetLastError();
    if (new_ws) (void)cudaFree(new_ws);
    if (new_cnt) (void)cudaFree(new_cnt);
    if (new_rws) (void)cudaFree(new_rws);
    if (new_rcnt) (void)cudaFree(new_rcnt);
    return {};
  }
  sk.d_ws = new_ws;
  sk.d_cnt = new_cnt;
  sk.d_rot_ws = new_rws;
  sk.d_rot_cnt = new_rcnt;
  sk.ws_elems = want_elems;
  return sk;
}

Fitq2SplitKScratch get_fitq2_scratch(cudaStream_t s) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return {};
  auto& reg = fitq2_scratch_registry();
  std::lock_guard<std::mutex> lk(reg.mu);
  const Fitq2StreamScratchKey key{dev, reinterpret_cast<uintptr_t>(s)};
  auto it = reg.map.find(key);
  if (it != reg.map.end() && it->second.d_ws && it->second.d_cnt) {
    return it->second;
  }
  if (fitq2_stream_is_capturing(s)) return {};
  return alloc_fitq2_scratch_for_entry(reg.map[key], s);
}

Fitq2StripSlab get_fitq2_strip_slab(cudaStream_t s) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return {};
  auto& reg = fitq2_scratch_registry();
  std::lock_guard<std::mutex> lk(reg.mu);
  const Fitq2StreamScratchKey key{dev, reinterpret_cast<uintptr_t>(s)};
  auto& sk = reg.map[key];
  if (sk.d_strip_slab && sk.strip_slab_bytes > 0) {
    return {sk.d_strip_slab, sk.strip_slab_bytes};
  }
  if (sk.strip_alloc_failed || fitq2_stream_is_capturing(s)) return {};

  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
    (void)cudaGetLastError();
    sk.strip_alloc_failed = true;
    return {};
  }

  size_t want_b = fitq2_strip_prefill_override_bytes();
  if (want_b > 0 && free_b <= want_b + (96ull << 20)) {
    want_b = 0;
  }
  if (want_b == 0) {
    if (free_b >= (4096ull << 20))      want_b = 192ull << 20;
    else if (free_b >= (2048ull << 20)) want_b = 96ull << 20;
    else if (free_b >= (1024ull << 20)) want_b = 64ull << 20;
    else if (free_b >= (384ull << 20))  want_b = 32ull << 20;
    else if (free_b >= (160ull << 20))  want_b = 16ull << 20;
    else {
      sk.strip_alloc_failed = true;
      return {};
    }
  }

  uint8_t* ptr = nullptr;
  for (size_t try_b = want_b; try_b >= (16ull << 20); try_b >>= 1) {
    if (cudaMalloc(&ptr, try_b) == cudaSuccess && ptr) {
      sk.d_strip_slab = ptr;
      sk.strip_slab_bytes = try_b;
      return {ptr, try_b};
    }
    (void)cudaGetLastError();
    ptr = nullptr;
  }
  sk.strip_alloc_failed = true;
  return {};
}

#if defined(CX_ARCH_PACK_ADA)
template <uint8_t CODE_U8>
bool launch_fitq2_strip_ada_fp8_prefill(
    const uint32_t* streams,
    const float* s_row,
    const uint32_t* out_signs,
    float unit,
    bool fuse_rot128,
    const int8_t* x_i8,
    const float* x_scale,
    int R,
    int N,
    int K,
    const Fitq2OutSeg4& segs,
    bool add_to_y,
    bool* out_fused_rot,
    cudaStream_t s) {
  if (out_fused_rot) *out_fused_rot = false;
  if (!streams || !s_row || !x_i8 || !x_scale || R < 65 || N <= 0 || K <= 0 ||
      (K & 127) != 0 || (K >> 7) > 65535 || (N & 15) != 0 || ((reinterpret_cast<uintptr_t>(x_i8) & 3u) != 0u)) {
    return false;
  }
  if (fuse_rot128 && (N & 127) != 0) return false;
  if (fitq2_stream_is_capturing(s)) return false;

  const auto tel = vx::arch::ada::query_ada_telemetry(-1, s);
  const auto& env = vx::arch::ada::cached_ada_env_config();
  if (!tel.is_ada_exact() || !tel.compiled_has_fp8 ||
      env.enable_ada_pack == vx::arch::ada::AdaTriState::Off) {
    return false;
  }

  const Fitq2StripSlab slab = get_fitq2_strip_slab(s);
  if (!slab.ptr || slab.bytes < (16ull << 20)) return false;

  const auto al256 = [](size_t n) -> size_t { return (n + 255ull) & ~size_t(255ull); };
  const int nb = K >> 7;
  const size_t row_b = static_cast<size_t>(K) + static_cast<size_t>(nb) * sizeof(float);
  const bool need_y_tmp = fuse_rot128 && add_to_y;
  const int align_strip = fuse_rot128 ? 128 : ((N >= 128) ? 128 : 16);
  const int min_strip = std::min(N, align_strip);
  const size_t min_w = al256(static_cast<size_t>(min_strip) * K) +
                       al256(static_cast<size_t>(min_strip) * nb * sizeof(float)) + 512ull;
  if (slab.bytes <= min_w + 4096ull) return false;

  constexpr int kMaxGridStrip = 65408;
  const int planned_strip = vx::arch::ada::plan_l2_strip_rows(
      tel, env, std::min(N, kMaxGridStrip), K, /*elem_bytes=*/1, slab.bytes / 2ull, align_strip);
  const int target_strip = std::min(std::min(N, kMaxGridStrip), std::max(min_strip, planned_strip));
  const size_t want_w = std::max<size_t>(
      min_w,
      std::min<size_t>(slab.bytes / 2ull,
                       al256(static_cast<size_t>(target_strip) * K) +
                           al256(static_cast<size_t>(target_strip) * nb * sizeof(float)) + 512ull));

  const size_t y_per_mrow = need_y_tmp ? (static_cast<size_t>(target_strip) * sizeof(float)) : 0ull;
  const size_t act_per_mrow = row_b + y_per_mrow;
  int m_chunk = R;
  const size_t full_act_need = al256(static_cast<size_t>(R) * K) +
                               al256(static_cast<size_t>(R) * nb * sizeof(float)) +
                               (need_y_tmp ? al256(static_cast<size_t>(R) * static_cast<size_t>(target_strip) * sizeof(float)) : 0ull);
  if (full_act_need + want_w > slab.bytes) {
    const size_t budget = (slab.bytes > want_w + 1024ull) ? (slab.bytes - want_w - 1024ull) : 0ull;
    m_chunk = static_cast<int>(budget / act_per_mrow);
    if (m_chunk >= 128) m_chunk &= ~127;
    else if (m_chunk >= 64) m_chunk &= ~63;
    if (m_chunk < 64) return false;
    m_chunk = std::min(m_chunk, R);
  }

  const size_t ac_b = al256(static_cast<size_t>(m_chunk) * K);
  const size_t as_b = al256(static_cast<size_t>(m_chunk) * nb * sizeof(float));
  if (slab.bytes <= ac_b + as_b + min_w + 512ull) return false;
  const size_t wy_avail = slab.bytes - ac_b - as_b - 512ull;
  const size_t b_per_wrow = row_b + (need_y_tmp ? (static_cast<size_t>(m_chunk) * sizeof(float)) : 0ull);
  const int max_w_rows = static_cast<int>(std::min<size_t>(wy_avail / b_per_wrow, static_cast<size_t>(kMaxGridStrip)));
  int strip_rows = (max_w_rows / align_strip) * align_strip;
  strip_rows = std::min(strip_rows, std::min(std::max(min_strip, target_strip), kMaxGridStrip));
  if (strip_rows < min_strip) return false;

  const size_t wc_max_b = al256(static_cast<size_t>(strip_rows) * K);
  const size_t ws_max_b = al256(static_cast<size_t>(strip_rows) * nb * sizeof(float));
  const size_t y_max_b = need_y_tmp ? al256(static_cast<size_t>(m_chunk) * static_cast<size_t>(strip_rows) * sizeof(float)) : 0ull;
  if (ac_b + as_b + wc_max_b + ws_max_b + y_max_b > slab.bytes) return false;

  uint8_t* d_a_codes = slab.ptr;
  float* d_a_scales = reinterpret_cast<float*>(d_a_codes + ac_b);
  uint8_t* d_w_codes = d_a_codes + ac_b + as_b;
  float* d_y_raw = need_y_tmp ? reinterpret_cast<float*>(d_w_codes + wc_max_b + ws_max_b) : nullptr;

  const int NT_total = N >> 4;
  const Fitq2AdaOutSeg4 ada_segs = Fitq2AdaOutSeg4::from(segs);

  auto quant_act = [&](int m0, int mc) -> bool {
    const int q_grid = std::min(2048, (mc * nb + 7) / 8);
    fitq2_quant_x_a8_to_ada_fp8_sm89_kernel<<<static_cast<unsigned>(q_grid), 256, 0, s>>>(
        x_i8 + static_cast<int64_t>(m0) * K,
        x_scale + static_cast<int64_t>(m0) * nb,
        mc, K, d_a_codes, d_a_scales);
    return cudaGetLastError() == cudaSuccess;
  };

  auto run_strip_gemm = [&](int m0, int mc, int row_off, int n_strip, const float* d_w_scales) -> bool {
    if (need_y_tmp) {
      const Fitq2AdaOutSeg4 tmp_seg = Fitq2AdaOutSeg4::single(d_y_raw, n_strip, n_strip);
      if (!vx::arch::ada::launch_ada_fp8_block128_gemm<Fitq2AdaOutSeg4>(
              s, d_w_codes, d_w_scales, n_strip, K, 0,
              d_a_codes, d_a_scales, mc, tmp_seg, /*accumulate=*/false, tel, env, /*m_offset=*/0)) {
        return false;
      }
      const dim3 ep_grid(static_cast<unsigned>(n_strip >> 7), static_cast<unsigned>((mc + 7) >> 3));
      fitq2_ada_fp8_rot128_epilogue_kernel<<<ep_grid, 256, 0, s>>>(
          d_y_raw, out_signs, m0, mc, row_off, n_strip, segs, /*add_to_y=*/true);
      return cudaGetLastError() == cudaSuccess;
    }
    return vx::arch::ada::launch_ada_fp8_block128_gemm<Fitq2AdaOutSeg4>(
        s, d_w_codes, d_w_scales, n_strip, K, row_off,
        d_a_codes, d_a_scales, mc, ada_segs, add_to_y, tel, env, m0);
  };

  if (N <= strip_rows) {
    const int nt_strip = N >> 4;
    const size_t wc_b = al256(static_cast<size_t>(N) * K);
    float* d_w_scales = reinterpret_cast<float*>(d_w_codes + wc_b);
    const dim3 up_grid(static_cast<unsigned>((nt_strip + 1) >> 1), static_cast<unsigned>(nb));
    fitq2_unpack_strip_ada_fp8_sm89_kernel<CODE_U8><<<up_grid, 256, 0, s>>>(
        streams, s_row, unit, NT_total, 0, nt_strip, N, K, d_w_codes, d_w_scales);
    if (cudaGetLastError() != cudaSuccess) return false;
    vx::arch::ada::AdaL2PersistGuard l2_guard(
        s, tel, env, vx::arch::ada::AdaWorkloadKind::Prefill,
        d_w_codes, wc_b + static_cast<size_t>(N) * nb * sizeof(float));
    for (int m0 = 0; m0 < R; m0 += m_chunk) {
      const int mc = std::min(m_chunk, R - m0);
      if (!quant_act(m0, mc) || !run_strip_gemm(m0, mc, 0, N, d_w_scales)) {
        if (m0 == 0) return false;
        vx::fail("gpu_fitq2: Ada FP8 prefill GEMM failed mid-chunk (m0={})", m0);
      }
    }
  } else {
    for (int m0 = 0; m0 < R; m0 += m_chunk) {
      const int mc = std::min(m_chunk, R - m0);
      if (!quant_act(m0, mc)) {
        if (m0 == 0) return false;
        vx::fail("gpu_fitq2: Ada FP8 activation quant failed mid-chunk (m0={})", m0);
      }
      for (int row_off = 0; row_off < N; row_off += strip_rows) {
        const int n_strip = std::min(strip_rows, N - row_off);
        const int nt_off = row_off >> 4;
        const int nt_strip = n_strip >> 4;
        const size_t wc_b = al256(static_cast<size_t>(n_strip) * K);
        float* d_w_scales = reinterpret_cast<float*>(d_w_codes + wc_b);
        const dim3 up_grid(static_cast<unsigned>((nt_strip + 1) >> 1), static_cast<unsigned>(nb));
        fitq2_unpack_strip_ada_fp8_sm89_kernel<CODE_U8><<<up_grid, 256, 0, s>>>(
            streams, s_row, unit, NT_total, nt_off, nt_strip, n_strip, K, d_w_codes, d_w_scales);
        if (cudaGetLastError() != cudaSuccess) {
          if (m0 == 0 && row_off == 0) return false;
          vx::fail("gpu_fitq2: Ada FP8 weight unpack failed mid-strip (m0={}, row_off={})", m0, row_off);
        }
        vx::arch::ada::AdaL2PersistGuard l2_guard(
            s, tel, env, vx::arch::ada::AdaWorkloadKind::Prefill,
            d_w_codes, wc_b + static_cast<size_t>(n_strip) * nb * sizeof(float));
        if (!run_strip_gemm(m0, mc, row_off, n_strip, d_w_scales)) {
          if (m0 == 0 && row_off == 0) return false;
          vx::fail("gpu_fitq2: Ada FP8 prefill GEMM failed mid-strip (m0={}, row_off={})", m0, row_off);
        }
      }
    }
  }
  if (out_fused_rot) *out_fused_rot = need_y_tmp;
  return true;
}
#endif  // defined(CX_ARCH_PACK_ADA)

template <uint8_t CODE_U8>
bool launch_fitq2_strip_cublas_prefill(
    const uint32_t* streams,
    const float* s_row,
    const uint32_t* out_signs,
    float unit,
    bool fuse_rot128,
    const int8_t* x_i8,
    const float* x_scale,
    int R,
    int N,
    int K,
    const Fitq2OutSeg4& segs,
    bool add_to_y,
    cudaStream_t s) {
  if (!streams || !s_row || !x_i8 || !x_scale || R < 65 || N <= 0 || K <= 0 ||
      (K & 127) != 0 || (N & 15) != 0) {
    return false;
  }
  if (fuse_rot128 && (N & 127) != 0) return false;
  if (fitq2_stream_is_capturing(s)) return false;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
  if (!axd::kern::gpu::dynamic_cublas().warmup(dev)) return false;

  const Fitq2StripSlab slab = get_fitq2_strip_slab(s);
  if (!slab.ptr || slab.bytes < (16ull << 20)) return false;

  const auto al256 = [](size_t n) -> size_t { return (n + 255ull) & ~size_t(255ull); };
  const auto align_down = [](int v, int a) -> int { return (v / a) * a; };
  constexpr int kMaxGridY = 65408;  // Largest 128-aligned value <= CUDA grid.y hardware ceiling (65,535)
  const int n_align_base = fuse_rot128 ? 128 : 16;
  auto pick_n_strip = [&](size_t raw_rows) -> int {
    const int cap_n = std::min(N, kMaxGridY);
    if (raw_rows >= static_cast<size_t>(cap_n)) return cap_n;
    const int r_i = static_cast<int>(std::min<size_t>(raw_rows, static_cast<size_t>(cap_n)));
    if (r_i >= 128) return align_down(r_i, 128);
    return align_down(r_i, n_align_base);
  };

  const size_t rmax_bytes = al256(static_cast<size_t>(R) * sizeof(float));
  if (slab.bytes <= rmax_bytes + 4096u) return false;
  const size_t rem_total = slab.bytes - rmax_bytes;
  const size_t x_full_bytes = al256(static_cast<size_t>(R) * static_cast<size_t>(K) * sizeof(__half));
  const int min_good_ns = std::min(N, std::max(n_align_base, 256));

  bool full_x_mode = false;
  int n_strip_max = 0;
  int r_chunk_max = R;

  if (x_full_bytes + 4096u < rem_total) {
    const size_t wy_budget = rem_total - x_full_bytes;
    const size_t b_per_row_full = static_cast<size_t>(K) * sizeof(__half) +
                                  static_cast<size_t>(R) * sizeof(float);
    const int ns_full = pick_n_strip((wy_budget - 512u) / b_per_row_full);
    if (ns_full >= min_good_ns) {
      full_x_mode = true;
      n_strip_max = ns_full;
      r_chunk_max = R;
    } else {
      const int target_ry = std::min(R, std::max(256, align_down(R / 2, 64)));
      const size_t b_per_row_chunk = static_cast<size_t>(K) * sizeof(__half) +
                                     static_cast<size_t>(target_ry) * sizeof(float);
      const int ns_chunk = pick_n_strip((wy_budget - 512u) / b_per_row_chunk);
      if (ns_chunk >= min_good_ns) {
        const size_t w_b_try = al256(static_cast<size_t>(ns_chunk) * static_cast<size_t>(K) * sizeof(__half));
        const size_t y_avail = (wy_budget > w_b_try + 256u) ? (wy_budget - w_b_try - 256u) : 0u;
        const int max_ry = static_cast<int>(y_avail / (static_cast<size_t>(ns_chunk) * sizeof(float)));
        const int rc_try = std::min(R, (max_ry >= 64) ? align_down(max_ry, 64) : max_ry);
        if (rc_try >= 64) {
          full_x_mode = true;
          n_strip_max = ns_chunk;
          r_chunk_max = rc_try;
        }
      }
    }
  }

  if (!full_x_mode) {
    const size_t w_all_bytes = al256(static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(__half));
    const size_t w_target = std::min(w_all_bytes, (rem_total * 2u) / 5u);
    int ns = pick_n_strip(w_target / (static_cast<size_t>(K) * sizeof(__half)));
    if (ns < n_align_base) ns = std::min(N, n_align_base);
    if (ns <= 0) return false;
    const size_t w_b_try = al256(static_cast<size_t>(ns) * static_cast<size_t>(K) * sizeof(__half));
    if (rem_total <= w_b_try + 512u) return false;
    const size_t xy_avail = rem_total - w_b_try - 512u;
    const size_t b_per_mrow = static_cast<size_t>(K) * sizeof(__half) +
                              static_cast<size_t>(ns) * sizeof(float);
    const int raw_rc = static_cast<int>(xy_avail / b_per_mrow);
    const int rc = std::min(R, (raw_rc >= 64) ? align_down(raw_rc, 64) : raw_rc);
    if (rc < 64) return false;
    n_strip_max = ns;
    r_chunk_max = rc;
  }

  const size_t x_rows_alloc = static_cast<size_t>(full_x_mode ? R : r_chunk_max);
  const size_t x_bytes = al256(x_rows_alloc * static_cast<size_t>(K) * sizeof(__half));
  const size_t w_bytes = al256(static_cast<size_t>(n_strip_max) * static_cast<size_t>(K) * sizeof(__half));
  const size_t y_bytes = al256(static_cast<size_t>(r_chunk_max) * static_cast<size_t>(n_strip_max) * sizeof(float));
  if (rmax_bytes + x_bytes + w_bytes + y_bytes > slab.bytes) return false;

  uint8_t* p_cur = slab.ptr;
  float* d_x_rmax = reinterpret_cast<float*>(p_cur);
  p_cur += rmax_bytes;
  __half* d_x_f16 = reinterpret_cast<__half*>(p_cur);
  p_cur += x_bytes;
  __half* d_w_f16 = reinterpret_cast<__half*>(p_cur);
  p_cur += w_bytes;
  float* d_y_raw = reinterpret_cast<float*>(p_cur);

  if (full_x_mode) {
    fitq2_dequant_x_a8_to_f16_kernel<<<static_cast<unsigned>(R), 256, 0, s>>>(
        x_i8, x_scale, R, K, d_x_f16, d_x_rmax);
  }

  const int NT_total = N >> 4;
  const int KT = K >> 4;
  const int n_blks_k = K >> 7;
  auto& cublas = axd::kern::gpu::dynamic_cublas();

  for (int row_off = 0; row_off < N; row_off += n_strip_max) {
    const int n_strip = std::min(n_strip_max, N - row_off);
    const int nt_off = row_off >> 4;
    const int nt_strip = n_strip >> 4;
    const dim3 unpack_grid(static_cast<unsigned>((nt_strip + 7) >> 3),
                           static_cast<unsigned>(KT >> 1));
    fitq2_unpack_strip_f16_kernel<CODE_U8><<<unpack_grid, 256, 0, s>>>(
        streams, NT_total, nt_off, nt_strip, K, d_w_f16);

    for (int m0 = 0; m0 < R; m0 += r_chunk_max) {
      const int r_here = std::min(r_chunk_max, R - m0);
      if (!full_x_mode) {
        fitq2_dequant_x_a8_to_f16_kernel<<<static_cast<unsigned>(r_here), 256, 0, s>>>(
            x_i8 + static_cast<int64_t>(m0) * K,
            x_scale + static_cast<int64_t>(m0) * n_blks_k,
            r_here, K, d_x_f16, d_x_rmax);
      }
      const __half* d_x_ptr = full_x_mode ? (d_x_f16 + static_cast<int64_t>(m0) * K) : d_x_f16;
      const float* d_rmax_ptr = full_x_mode ? (d_x_rmax + m0) : d_x_rmax;

      if (!cublas.gemm_f16_tn_f32(s, n_strip, r_here, K, 1.0f,
                                  d_w_f16, K, d_x_ptr, K, 0.0f,
                                  d_y_raw, n_strip)) {
        if (row_off == 0 && m0 == 0) return false;
        vx::fail("gpu_fitq2: cuBLAS gemm_f16_tn_f32 failed mid-strip (row_off={}, m0={})", row_off, m0);
      }

      if (fuse_rot128) {
        const dim3 ep_grid(static_cast<unsigned>(n_strip >> 7),
                           static_cast<unsigned>((r_here + 7) >> 3));
        fitq2_strip_epilogue_kernel<true><<<ep_grid, 256, 0, s>>>(
            d_y_raw, d_rmax_ptr, s_row, out_signs, unit, m0, r_here, row_off, n_strip, segs, add_to_y);
      } else {
        const dim3 ep_grid(static_cast<unsigned>((n_strip + 255) >> 8),
                           static_cast<unsigned>(r_here));
        fitq2_strip_epilogue_kernel<false><<<ep_grid, 256, 0, s>>>(
            d_y_raw, d_rmax_ptr, s_row, out_signs, unit, m0, r_here, row_off, n_strip, segs, add_to_y);
      }
    }
  }
  return true;
}

bool launch_fitq2_plain8_strip_cublas_prefill(
    const uint8_t* u8_w,
    const float* s_row,
    const uint32_t* out_signs,
    bool fuse_rot128,
    const int8_t* x_i8,
    const float* x_scale,
    int R,
    int N,
    int K,
    int ld_y,
    bool add_to_y,
    float* y_out,
    cudaStream_t s) {
  if (!u8_w || !s_row || !x_i8 || !x_scale || !y_out || R < 65 || N <= 0 || K <= 0 ||
      (K & 127) != 0 || (N & 15) != 0) {
    return false;
  }
  if (fuse_rot128 && (N & 127) != 0) return false;
  if (fitq2_stream_is_capturing(s)) return false;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
  if (!axd::kern::gpu::dynamic_cublas().warmup(dev)) return false;

  const Fitq2StripSlab slab = get_fitq2_strip_slab(s);
  if (!slab.ptr || slab.bytes < (16ull << 20)) return false;

  const auto al256 = [](size_t n) -> size_t { return (n + 255ull) & ~size_t(255ull); };
  const auto align_down = [](int v, int a) -> int { return (v / a) * a; };
  constexpr int kMaxGridY = 65408;  // Largest 128-aligned value <= CUDA grid.y hardware ceiling (65,535)
  const int n_align_base = fuse_rot128 ? 128 : 16;
  auto pick_n_strip = [&](size_t raw_rows) -> int {
    const int cap_n = std::min(N, kMaxGridY);
    if (raw_rows >= static_cast<size_t>(cap_n)) return cap_n;
    const int r_i = static_cast<int>(std::min<size_t>(raw_rows, static_cast<size_t>(cap_n)));
    if (r_i >= 128) return align_down(r_i, 128);
    return align_down(r_i, n_align_base);
  };

  const size_t rmax_bytes = al256(static_cast<size_t>(R) * sizeof(float));
  if (slab.bytes <= rmax_bytes + 4096u) return false;
  const size_t rem_total = slab.bytes - rmax_bytes;
  const size_t x_full_bytes = al256(static_cast<size_t>(R) * static_cast<size_t>(K) * sizeof(__half));
  const int min_good_ns = std::min(N, std::max(n_align_base, 256));

  bool full_x_mode = false;
  int n_strip_max = 0;
  int r_chunk_max = R;

  if (x_full_bytes + 4096u < rem_total) {
    const size_t wy_budget = rem_total - x_full_bytes;
    const size_t b_per_row_full = static_cast<size_t>(K) * sizeof(__half) +
                                  static_cast<size_t>(R) * sizeof(float);
    const int ns_full = pick_n_strip((wy_budget - 512u) / b_per_row_full);
    if (ns_full >= min_good_ns) {
      full_x_mode = true;
      n_strip_max = ns_full;
      r_chunk_max = R;
    } else {
      const int target_ry = std::min(R, std::max(256, align_down(R / 2, 64)));
      const size_t b_per_row_chunk = static_cast<size_t>(K) * sizeof(__half) +
                                     static_cast<size_t>(target_ry) * sizeof(float);
      const int ns_chunk = pick_n_strip((wy_budget - 512u) / b_per_row_chunk);
      if (ns_chunk >= min_good_ns) {
        const size_t w_b_try = al256(static_cast<size_t>(ns_chunk) * static_cast<size_t>(K) * sizeof(__half));
        const size_t y_avail = (wy_budget > w_b_try + 256u) ? (wy_budget - w_b_try - 256u) : 0u;
        const int max_ry = static_cast<int>(y_avail / (static_cast<size_t>(ns_chunk) * sizeof(float)));
        const int rc_try = std::min(R, (max_ry >= 64) ? align_down(max_ry, 64) : max_ry);
        if (rc_try >= 64) {
          full_x_mode = true;
          n_strip_max = ns_chunk;
          r_chunk_max = rc_try;
        }
      }
    }
  }

  if (!full_x_mode) {
    const size_t w_all_bytes = al256(static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(__half));
    const size_t w_target = std::min(w_all_bytes, (rem_total * 2u) / 5u);
    int ns = pick_n_strip(w_target / (static_cast<size_t>(K) * sizeof(__half)));
    if (ns < n_align_base) ns = std::min(N, n_align_base);
    if (ns <= 0) return false;
    const size_t w_b_try = al256(static_cast<size_t>(ns) * static_cast<size_t>(K) * sizeof(__half));
    if (rem_total <= w_b_try + 512u) return false;
    const size_t xy_avail = rem_total - w_b_try - 512u;
    const size_t b_per_mrow = static_cast<size_t>(K) * sizeof(__half) +
                              static_cast<size_t>(ns) * sizeof(float);
    const int raw_rc = static_cast<int>(xy_avail / b_per_mrow);
    const int rc = std::min(R, (raw_rc >= 64) ? align_down(raw_rc, 64) : raw_rc);
    if (rc < 64) return false;
    n_strip_max = ns;
    r_chunk_max = rc;
  }

  const int r_chunk_cap = std::min(R, kMaxGridY);
  if (r_chunk_max > r_chunk_cap) r_chunk_max = r_chunk_cap;
  const size_t x_rows_alloc = static_cast<size_t>(full_x_mode ? R : r_chunk_max);
  const size_t x_bytes = al256(x_rows_alloc * static_cast<size_t>(K) * sizeof(__half));
  const size_t w_bytes = al256(static_cast<size_t>(n_strip_max) * static_cast<size_t>(K) * sizeof(__half));
  const size_t y_bytes = al256(static_cast<size_t>(r_chunk_max) * static_cast<size_t>(n_strip_max) * sizeof(float));
  if (rmax_bytes + x_bytes + w_bytes + y_bytes > slab.bytes) return false;

  uint8_t* p_cur = slab.ptr;
  float* d_x_rmax = reinterpret_cast<float*>(p_cur);
  p_cur += rmax_bytes;
  __half* d_x_f16 = reinterpret_cast<__half*>(p_cur);
  p_cur += x_bytes;
  __half* d_w_f16 = reinterpret_cast<__half*>(p_cur);
  p_cur += w_bytes;
  float* d_y_raw = reinterpret_cast<float*>(p_cur);

  if (full_x_mode) {
    fitq2_dequant_x_a8_to_f16_kernel<<<static_cast<unsigned>(R), 256, 0, s>>>(
        x_i8, x_scale, R, K, d_x_f16, d_x_rmax);
  }

  const int n_blks_k = K >> 7;
  auto& cublas = axd::kern::gpu::dynamic_cublas();
  Fitq2OutSeg4 seg{};
  seg.nseg = 1;
  seg.end_row[0] = N;
  seg.ldy[0] = ld_y;
  seg.y[0] = y_out;

  const unsigned unpack_bx = static_cast<unsigned>(((K >> 2) + 255) >> 8);
  for (int row_off = 0; row_off < N; row_off += n_strip_max) {
    const int n_strip = std::min(n_strip_max, N - row_off);
    const dim3 unpack_grid(unpack_bx, static_cast<unsigned>(n_strip));
    fitq2_unpack_plain8_strip_f16_kernel<<<unpack_grid, 256, 0, s>>>(
        u8_w, row_off, n_strip, K, d_w_f16);
    const cudaError_t unpack_err = cudaGetLastError();
    if (unpack_err != cudaSuccess) {
      if (row_off == 0) return false;
      vx::fail("gpu_fitq2: plain8 unpack kernel launch failed (row_off={}, n_strip={}): {}",
               row_off, n_strip, cudaGetErrorString(unpack_err));
    }

    for (int m0 = 0; m0 < R; m0 += r_chunk_max) {
      const int r_here = std::min(r_chunk_max, R - m0);
      if (!full_x_mode) {
        fitq2_dequant_x_a8_to_f16_kernel<<<static_cast<unsigned>(r_here), 256, 0, s>>>(
            x_i8 + static_cast<int64_t>(m0) * K,
            x_scale + static_cast<int64_t>(m0) * n_blks_k,
            r_here, K, d_x_f16, d_x_rmax);
      }
      const __half* d_x_ptr = full_x_mode ? (d_x_f16 + static_cast<int64_t>(m0) * K) : d_x_f16;
      const float* d_rmax_ptr = full_x_mode ? (d_x_rmax + m0) : d_x_rmax;

      if (!cublas.gemm_f16_tn_f32(s, n_strip, r_here, K, 1.0f,
                                  d_w_f16, K, d_x_ptr, K, 0.0f,
                                  d_y_raw, n_strip)) {
        if (row_off == 0 && m0 == 0) return false;
        vx::fail("gpu_fitq2: plain8 cuBLAS gemm_f16_tn_f32 failed mid-strip (row_off={}, m0={})", row_off, m0);
      }

      if (fuse_rot128) {
        const dim3 ep_grid(static_cast<unsigned>(n_strip >> 7),
                           static_cast<unsigned>((r_here + 7) >> 3));
        fitq2_strip_epilogue_kernel<true><<<ep_grid, 256, 0, s>>>(
            d_y_raw, d_rmax_ptr, s_row, out_signs, 1.0f, m0, r_here, row_off, n_strip, seg, add_to_y);
      } else {
        const dim3 ep_grid(static_cast<unsigned>((n_strip + 255) >> 8),
                           static_cast<unsigned>(r_here));
        fitq2_strip_epilogue_kernel<false><<<ep_grid, 256, 0, s>>>(
            d_y_raw, d_rmax_ptr, s_row, nullptr, 1.0f, m0, r_here, row_off, n_strip, seg, add_to_y);
      }
    }
  }
  return true;
}

int current_device_cc() {
  static std::array<int, 16> cache{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 70;
  if (cache[static_cast<size_t>(dev)] > 0) return cache[static_cast<size_t>(dev)];
  int maj = 7, minr = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return 70;
  if (cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return 70;
  const int cc = maj * 10 + minr;
  cache[static_cast<size_t>(dev)] = cc;
  return cc;
}

// Verify that both the active GPU and the compiled cubin/PTX for this TU actually contain sm_75+ IMMA code
// (prevents dispatching __CUDA_ARCH__ >= 750 IMMA kernels as no-ops when JIT-running compute_70 PTX on sm_75+).
template <typename KernelPtr>
bool fitq2_kernel_sm75_imma_ok(KernelPtr fn, std::atomic<int> (&cache)[vx::gpu::kMaxDeviceContexts]) {
  if (current_device_cc() < 75) return false;
  const int dev = vx::gpu::current_device_ordinal();
  const int cached = cache[dev].load(std::memory_order_acquire);
  if (cached != 0) return cached > 0;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, fn) != cudaSuccess) {
    (void)cudaGetLastError();
    cache[dev].store(-1, std::memory_order_release);
    return false;
  }
  const bool ok = (fa.binaryVersion >= 75) && (fa.ptxVersion == 0 || fa.ptxVersion >= 75) &&
                  (fa.sharedSizeBytes >= 1024u);
  cache[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
}

bool fitq2_sm80_imma_available() {
  static std::atomic<int> s_sm75_ok[vx::gpu::kMaxDeviceContexts]{};
  return fitq2_kernel_sm75_imma_ok(
      fitq2_packed_gemm_imma_r16_splitk_kernel<static_cast<uint8_t>(Fitq2Code::FQ2)>, s_sm75_ok);
}

#if defined(CX_ARCH_PACK_HOPPER)
bool fitq2_sm90a_wgmma_available() {
  if (current_device_cc() != 90) return false;
  static std::atomic<int> s_sm90a_ok[vx::gpu::kMaxDeviceContexts]{};
  const int dev = vx::gpu::current_device_ordinal();
  const int cached = s_sm90a_ok[dev].load(std::memory_order_acquire);
  if (cached != 0) return cached > 0;
  cudaFuncAttributes fa{};
  const bool ok =
      (cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(k_probe_fitq2_wgmma_sm90a)) == cudaSuccess) &&
      (fa.binaryVersion >= 90) &&
      (fa.ptxVersion == 0 || fa.ptxVersion >= 90) &&
      (fa.sharedSizeBytes >= 2048u);
  if (!ok) (void)cudaGetLastError();
  s_sm90a_ok[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
}
#endif

// Runtime A/B override for Hopper M=1 256-thread in-CTA Split-K GEMV:
//   0 = off, 1 (default) = active on Hopper cc==90, 2 = force-enable on any cc>=70 (for cross-GPU unit tests).
int hopper_fitq2_m1_v2_mode() {
  static const int kMode = []() {
    const char* e = std::getenv("VX_HOPPER_FITQ2_M1_V2");
    if (!e || !*e) return 1;
    return std::atoi(e);
  }();
  return kMode;
}

bool hopper_fitq2_tma_reduce_enabled() {
  static const bool kOn = []() {
    const char* e = std::getenv("VX_HOPPER_FITQ2_TMA_REDUCE");
    if (!e || !*e) return false;  // Default deterministic L2 Split-K (0 cudaMemsetAsync); opt-in 1 for TMA A/B
    return std::atoi(e) != 0;
  }();
  return kOn;
}

int current_device_sm_count() {
  static std::array<int, 16> cache{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 80;
  if (cache[static_cast<size_t>(dev)] > 0) return cache[static_cast<size_t>(dev)];
  int sms = 80;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) sms = 80;
  cache[static_cast<size_t>(dev)] = sms;
  return sms;
}

int choose_fitq2_splitk(int n_blk128, int m_blks, int n_blks, int r_blk,
                        int ctas_per_sm, const Fitq2SplitKScratch& sk, int min_blks_override = 0) {
  if (!sk.d_ws || !sk.d_cnt || n_blks < 4 || n_blk128 <= 0 || m_blks <= 0) return 1;
  const size_t n_slots = static_cast<size_t>(n_blk128) * static_cast<size_t>(m_blks);
  if (n_slots > Fitq2SplitKScratch::kMaxCnt) return 1;
  const int sm_cnt = current_device_sm_count();
  const int wave = sm_cnt * std::max(1, ctas_per_sm);
  const int base_ctas = n_blk128 * m_blks;
  if (base_ctas >= wave) return 1;
  const int min_blks_per_sk = (min_blks_override > 0) ? min_blks_override : ((n_blks >= 48) ? 4 : 2);
  const int max_by_k = std::max(1, n_blks / min_blks_per_sk);
  const size_t per_sk_elems = n_slots * static_cast<size_t>(r_blk) * 128u;
  const int max_by_ws = (per_sk_elems > 0) ? static_cast<int>(sk.ws_elems / per_sk_elems) : 1;
  const int hard_cap = (sm_cnt >= 100) ? 26 : 16;
  const int max_sk = std::min({max_by_k, max_by_ws, hard_cap});
  if (max_sk <= 1) return 1;

  // Hopper `sm_90a` physics busiest-SM zero-tail Split-K (`VX_HOPPER_FITQ2_DEC_V2 != 0`) for R > 1 (`r_blk > 1`):
  // Eliminates multi-wave over-splitting on C=4..16 (`312x5` = 3 waves + 25.6 MB WS -> `312x1` = 1 wave + 0 MB WS!),
  // while keeping `R == 1` (`r_blk == 1`) on the wave-aware multi-wave path (Cycle 10 H100 CUPTI proved
  // `312x13` beats `312x3` by -21.6 ms on M=1 due to 1% vs 14.3% SM load imbalance!).
  if (current_device_cc() == 90 && r_blk > 1 && hopper_fitq2_dec_v2_enabled()) {
    // At R=16 (BK=128 WGMMA, 8-14 KB/CTA in flight), `>= 2 CTAs/SM` already exceeds 2x Little's Law!
    if (r_blk >= 16 && base_ctas >= 2 * sm_cnt) return 1;
    const double occ_target = static_cast<double>(std::max(1, ctas_per_sm)) * 0.72;
    int best_sk = 1;
    double best_score = 1e30;
    for (int sk_try = 1; sk_try <= max_sk; ++sk_try) {
      const int tot_ctas = base_ctas * sk_try;
      const int n_waves = (tot_ctas + wave - 1) / wave;
      if (n_waves > 1 && sk_try > 1) continue;
      const int max_ctas_sm = (tot_ctas + sm_cnt - 1) / sm_cnt;
      const double avg_ctas_sm = static_cast<double>(tot_ctas) / static_cast<double>(sm_cnt);
      const double occ_eff = (avg_ctas_sm >= occ_target)
                                 ? 1.0
                                 : (0.48 + 0.52 * (avg_ctas_sm / std::max(1.0, occ_target)));
      const int max_slice = (n_blks + sk_try - 1) / sk_try;
      const double busy_work = static_cast<double>(max_ctas_sm) * static_cast<double>(max_slice);
      const double bar_pen = (sk_try > 1)
                                 ? (0.015 + 0.08 / std::max(1.0, static_cast<double>(max_slice)))
                                 : 0.0;
      const double score = (busy_work / occ_eff) * (1.0 + bar_pen);
      if (score < best_score) {
        best_score = score;
        best_sk = sk_try;
      }
    }
    return best_sk;
  }

  // Wave-aware zero-tail Split-K with exact worst-case slice balance (`ceil(n_blks / sk)`).
  int best_sk = 1;
  double best_score = 1e30;
  const double target_hi = static_cast<double>(std::max(1, ctas_per_sm)) * 0.75;
  const double target_lo = static_cast<double>(std::max(1, ctas_per_sm)) * 0.50;
  for (int sk_try = 1; sk_try <= max_sk; ++sk_try) {
    const int tot_ctas = base_ctas * sk_try;
    const int n_waves = (tot_ctas + wave - 1) / wave;
    const double ctas_sm = static_cast<double>(tot_ctas) / static_cast<double>(n_waves * sm_cnt);
    const double occ_pen = (ctas_sm >= target_hi) ? 1.0
                         : (ctas_sm >= target_lo) ? (1.0 + 0.04 * (target_hi - ctas_sm))
                         : (1.0 + 0.04 * (target_hi - target_lo) + 0.12 * (target_lo - ctas_sm));
    const int max_slice = (n_blks + sk_try - 1) / sk_try;
    const double work_frac = static_cast<double>(max_slice) / static_cast<double>(n_blks);
    const double bar_pen = (sk_try > 1)
                               ? (0.015 + 0.08 / std::max(1.0, static_cast<double>(max_slice)))
                               : 0.0;
    const double score = static_cast<double>(n_waves) * work_frac * occ_pen * (1.0 + bar_pen);
    if (score < best_score) {
      best_score = score;
      best_sk = sk_try;
    }
  }
  return best_sk;
}

bool can_fuse_rot128_segs(int rot_out, int N, const Fitq2OutSeg4& segs) {
  if (rot_out != 128 || (N & 127) != 0) return false;
  for (int i = 0; i < segs.nseg; ++i) {
    if ((segs.end_row[i] & 127) != 0) return false;
  }
  return true;
}

template <uint8_t CODE_U8>
void dispatch_packed_code(
    const uint32_t* streams, const float* s_row, const uint32_t* out_signs,
    float unit, int rot_out, int a8_block_size,
    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum, const float* x_wsum,
    const float* x_rot_f32, int R, int N, int K, const Fitq2OutSeg4& segs,
    bool add_to_y, bool exact_mode, bool det_mode, bool* out_fused_rot, cudaStream_t s) {
  using Tr = CodeTraits2<CODE_U8>;
  if (out_fused_rot) *out_fused_rot = false;
  const int NT = N >> 4;
  if (exact_mode) {
    const dim3 grid(static_cast<unsigned>((NT + 3) >> 2), static_cast<unsigned>(std::min(R, 64)));
    fitq2_packed_exact_kernel<CODE_U8><<<grid, 128, 0, s>>>(
        streams, s_row, unit, x_rot_f32, R, N, K, segs, add_to_y);
    return;
  }

  const int b_a8 = resolve_fitq2_a8_block_size(K, a8_block_size);
  const bool vec_aligned =
      (((Tr::kW & 3) == 0) ? ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u)
                           : ((reinterpret_cast<uintptr_t>(streams) & 7u) == 0u)) &&
      ((reinterpret_cast<uintptr_t>(x_i8) & 15u) == 0u) && ((K & 15) == 0);

  const int cc = current_device_cc();
  const bool tc_aligned = ((b_a8 & 31) == 0) && ((K & 31) == 0) &&
                          ((reinterpret_cast<uintptr_t>(x_i8) & 15u) == 0u) &&
                          (((Tr::kW & 3) != 0) || ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u));

  // `sm_90a` Hopper Strip-Unpack + 3-WG `BM=128, BN=128, BK=128` INT8 WGMMA (`1,979 TOPS`!) for `R >= 65`
  // Supports ALL 15 codes, multi-segment `Fitq2OutSeg4`, AND fused `inv_rot128` + `out_signs`!
#if defined(CX_ARCH_PACK_HOPPER)
  if (cc == 90 && !det_mode && b_a8 == 128 && (K & 127) == 0 && (N & 15) == 0 && R >= 65) {
    const bool fuse_rot = can_fuse_rot128_segs(rot_out, N, segs);
    if (rot_out <= 1 || fuse_rot) {
      vx::arch::hopper::HopperOutSeg4 hseg{};
      hseg.nseg = segs.nseg;
      for (int sg = 0; sg < 4; ++sg) {
        hseg.y[sg] = segs.y[sg];
        hseg.end_row[sg] = segs.end_row[sg];
        hseg.ldy[sg] = segs.ldy[sg];
        hseg.scale[sg] = 1.0f;
      }
      if (vx::arch::hopper::hopper_launch_fitq2_prefill_wgmma_ex(
              CODE_U8, streams, s_row, out_signs, unit, fuse_rot,
              x_i8, x_scale, x_sum, x_wsum, hseg, R, N, K, add_to_y, s)) {
        if (out_fused_rot) *out_fused_rot = fuse_rot;
        return;
      }
    }
  }
#endif

#if defined(CX_ARCH_PACK_ADA)
  // Ada `sm_89` (`L4`, `L40S`, `RTX 4090`) 2x Full-Rate Block-128 FP8 E4M3 Prefill (`R >= 65`):
  if (cc == 89 && !det_mode && b_a8 == 128 && (K & 127) == 0 && (N & 15) == 0 && R >= 65 &&
      fitq2_strip_prefill_enabled()) {
    const bool fuse_rot = can_fuse_rot128_segs(rot_out, N, segs);
    if (rot_out <= 1 || fuse_rot || !add_to_y) {
      bool ada_fused_rot = false;
      if (launch_fitq2_strip_ada_fp8_prefill<CODE_U8>(
              streams, s_row, out_signs, unit, fuse_rot,
              x_i8, x_scale, R, N, K, segs, add_to_y, &ada_fused_rot, s)) {
        if (out_fused_rot) *out_fused_rot = ada_fused_rot;
        return;
      }
    }
  }
#endif

  // Universal `sm_70/75/80/86/89/100/120a` 1x Strip-Unpack + cuBLAS FP16 Tensor Core Prefill (`R >= 65`):
  // Unpacks FITQ 2.0 trellis streams ONCE per strip instead of `ceil(R/64)` times (3.5-4.0x faster 4K prefill!),
  // with per-row dynamic X scaling (0 overflow/underflow), bit-exact centered FP16 weights, and fused `inv_rot128`!
  if (cc >= 70 && !det_mode && b_a8 == 128 && (K & 127) == 0 && (N & 15) == 0 && R >= 65 &&
      fitq2_strip_prefill_enabled()) {
    const bool fuse_rot = can_fuse_rot128_segs(rot_out, N, segs);
    if (rot_out <= 1 || fuse_rot || !add_to_y) {
      if (launch_fitq2_strip_cublas_prefill<CODE_U8>(
              streams, s_row, out_signs, unit, fuse_rot,
              x_i8, x_scale, R, N, K, segs, add_to_y, s)) {
        if (out_fused_rot) *out_fused_rot = fuse_rot;
        return;
      }
    }
  }

  // `sm_90a` Hopper Native 2-WG `BM=16, BN=128, BK=128` INT8 WGMMA (`m64n16k32.s32.s8.s8`) + PDL for `R = 3..32`!
  // 4x fewer barriers & 4x more HBM3 bytes in flight (`33-57 KB/SM` = 4-7x Little's Law!) vs `BK=32` IMMA!
#if defined(CX_ARCH_PACK_HOPPER)
  if (cc == 90 && !det_mode && tc_aligned && b_a8 == 128 && (K & 127) == 0 && R >= 3 && R <= 32 &&
      hopper_fitq2_dec_v2_enabled() && fitq2_sm90a_wgmma_available()) {
    const int n_blk128 = (N + 127) >> 7;
    const int m_blks = (R + 15) >> 4;
    const int n_blks = K >> 7;
    const bool fuse_rot = can_fuse_rot128_segs(rot_out, N, segs);
    const Fitq2SplitKScratch sk_buf = get_fitq2_scratch(s);
    const int dev_id = vx::gpu::current_device_ordinal();
    const bool use_pdl_r16 = fq2_hopper_pdl_active(cc, dev_id);
    static vx::gpu::PerDeviceOnce carved_wgmma_r16;
    if (carved_wgmma_r16.needs_init(dev_id, s)) {
      (void)cudaFuncSetAttribute(fitq2_packed_gemm_wgmma_r16_sm90_kernel<CODE_U8, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
      carved_wgmma_r16.mark_done(dev_id);
    }
    const int sk_total = choose_fitq2_splitk(n_blk128, m_blks, n_blks, 16, /*ctas_per_sm=*/4, sk_buf);
    const dim3 grid(static_cast<unsigned>(n_blk128), static_cast<unsigned>(sk_total),
                    static_cast<unsigned>(m_blks));
    const bool allow_tma = hopper_fitq2_tma_reduce_enabled();
    const auto tma_plan = vx::arch::blackwell::plan_blackwell_splitk_tma_reduce(
        cc, vx::arch::blackwell::compiled_binary_has_tma_reduce_add(), det_mode, sk_total,
        segs.nseg, static_cast<int>(sizeof(float)),
        reinterpret_cast<uintptr_t>(segs.y[0]), R, N, static_cast<int64_t>(segs.ldy[0]),
        add_to_y, /*linear_epilogue=*/true, allow_tma);
    bool launched_tma_wgmma = false;
    if (tma_plan.use_tma_reduce) {
      if (!tma_plan.need_zero_dst ||
          cudaMemsetAsync(segs.y[0], 0,
                          static_cast<size_t>(R) * static_cast<size_t>(N) * sizeof(float), s) == cudaSuccess) {
        static vx::gpu::PerDeviceOnce carved_wgmma_r16_tma;
        if (carved_wgmma_r16_tma.needs_init(dev_id, s)) {
          (void)cudaFuncSetAttribute(fitq2_packed_gemm_wgmma_r16_sm90_kernel<CODE_U8, true>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
          carved_wgmma_r16_tma.mark_done(dev_id);
        }
        fq2_launch_pdl(fitq2_packed_gemm_wgmma_r16_sm90_kernel<CODE_U8, true>, grid, dim3(256u), s, use_pdl_r16,
                       streams, s_row, out_signs, unit, x_i8, x_scale, x_sum, x_wsum,
                       R, N, K, sk_total, fuse_rot, segs, add_to_y, sk_buf.d_ws, sk_buf.d_cnt);
        launched_tma_wgmma = true;
      } else {
        (void)cudaGetLastError();
      }
    }
    if (!launched_tma_wgmma) {
      fq2_launch_pdl(fitq2_packed_gemm_wgmma_r16_sm90_kernel<CODE_U8, false>, grid, dim3(256u), s, use_pdl_r16,
                     streams, s_row, out_signs, unit, x_i8, x_scale, x_sum, x_wsum,
                     R, N, K, sk_total, fuse_rot, segs, add_to_y, sk_buf.d_ws, sk_buf.d_cnt);
    }
    if (out_fused_rot) *out_fused_rot = fuse_rot;
    return;
  }
#endif

  // `sm_80+` Zero-Spill Double-Buffered `cp.async` 256-Thread Split-K `BM=16, BN=128` INT8 Tensor Core for `R = 3..32`!
  // 4 CTAs/SM = 32 warps/SM (0 B spills across all 15 codes!), halves global Split-K vs 128-thread kernel!
  const bool sm80_imma_ok = fitq2_sm80_imma_available();
  if (sm80_imma_ok && !det_mode && tc_aligned && R >= 3 && R <= 32) {
    const int n_blk128 = (N + 127) >> 7;
    const int m_blks = (R + 15) >> 4;
    const int n_blks = K / b_a8;
    const bool fuse_rot = can_fuse_rot128_segs(rot_out, N, segs);
    const Fitq2SplitKScratch sk_buf = get_fitq2_scratch(s);
    const int dev_id = vx::gpu::current_device_ordinal();
    static vx::gpu::PerDeviceOnce carved_r16;
    if (carved_r16.needs_init(dev_id, s)) {
      (void)cudaFuncSetAttribute(fitq2_packed_gemm_imma_r16_splitk_kernel<CODE_U8>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
      carved_r16.mark_done(dev_id);
    }
    const int sk_total = choose_fitq2_splitk(n_blk128, m_blks, n_blks, 16, /*ctas_per_sm=*/4, sk_buf);
    const dim3 grid(static_cast<unsigned>(n_blk128), static_cast<unsigned>(sk_total),
                    static_cast<unsigned>(m_blks));
    const bool allow_tma = (cc == 90) ? hopper_fitq2_tma_reduce_enabled()
                                      : vx::arch::blackwell::bw_tma_reduce_env_enabled();
    const auto tma_plan = vx::arch::blackwell::plan_blackwell_splitk_tma_reduce(
        cc, vx::arch::blackwell::compiled_binary_has_tma_reduce_add(), det_mode, sk_total,
        segs.nseg, static_cast<int>(sizeof(float)),
        reinterpret_cast<uintptr_t>(segs.y[0]), R, N, static_cast<int64_t>(segs.ldy[0]),
        add_to_y, /*linear_epilogue=*/true, allow_tma);
    bool launched_tma_r16 = false;
    if (tma_plan.use_tma_reduce) {
      if (!tma_plan.need_zero_dst ||
          cudaMemsetAsync(segs.y[0], 0,
                          static_cast<size_t>(R) * static_cast<size_t>(N) * sizeof(float), s) == cudaSuccess) {
        static vx::gpu::PerDeviceOnce carved_r16_tma;
        if (carved_r16_tma.needs_init(dev_id, s)) {
          (void)cudaFuncSetAttribute(fitq2_packed_gemm_imma_r16_splitk_kernel<CODE_U8, true>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
          carved_r16_tma.mark_done(dev_id);
        }
        fitq2_packed_gemm_imma_r16_splitk_kernel<CODE_U8, true><<<grid, 256, 0, s>>>(
            streams, s_row, out_signs, unit, x_i8, x_scale, x_sum, x_wsum,
            R, N, K, b_a8, sk_total, fuse_rot, segs, add_to_y, sk_buf.d_ws, sk_buf.d_cnt);
        launched_tma_r16 = true;
      } else {
        (void)cudaGetLastError();
      }
    }
    if (!launched_tma_r16) {
      fitq2_packed_gemm_imma_r16_splitk_kernel<CODE_U8, false><<<grid, 256, 0, s>>>(
          streams, s_row, out_signs, unit, x_i8, x_scale, x_sum, x_wsum,
          R, N, K, b_a8, sk_total, fuse_rot, segs, add_to_y, sk_buf.d_ws, sk_buf.d_cnt);
    }
    if (out_fused_rot) *out_fused_rot = fuse_rot;
    return;
  }

  // `sm_80+` Ampere/Ada/Blackwell INT8 Tensor Core (`BM=64, BN=128, BK=32`) for `R >= 33` (padded-M16 IMMA + fused inv_rot128!)
  if (sm80_imma_ok && !det_mode && tc_aligned && R >= 33) {
    const bool fuse_rot = can_fuse_rot128_segs(rot_out, N, segs);
    const int dev_id = vx::gpu::current_device_ordinal();
    static vx::gpu::PerDeviceOnce carved_80;
    if (carved_80.needs_init(dev_id, s)) {
      (void)cudaFuncSetAttribute(fitq2_packed_gemm_imma_sm80_kernel<CODE_U8>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
      carved_80.mark_done(dev_id);
    }
    const dim3 grid(static_cast<unsigned>((N + 127) >> 7), static_cast<unsigned>((R + 63) >> 6));
    fitq2_packed_gemm_imma_sm80_kernel<CODE_U8><<<grid, 256, 0, s>>>(
        streams, s_row, out_signs, unit, x_i8, x_scale, x_sum, x_wsum,
        R, N, K, b_a8, fuse_rot, segs, add_to_y);
    if (out_fused_rot) *out_fused_rot = fuse_rot;
    return;
  }

  // Unified Roofline GEMV for Decode (`R == 1`) AND Small-Batch Concurrent / Spec (`R = 2..15` on `sm_70..75`, `R = 2..8` on `sm_80+`)!
  if (vec_aligned && R <= 15) {
    const int n_blk128 = (N + 127) >> 7;
    const int n_blks = K / b_a8;
    const bool fuse_rot = can_fuse_rot128_segs(rot_out, N, segs);
    const Fitq2SplitKScratch sk_buf = get_fitq2_scratch(s);
    if (R == 1) {
      const int dev_id = vx::gpu::current_device_ordinal();
      const bool use_pdl_m1 = fq2_hopper_pdl_active(cc, dev_id);
      const bool allow_tma = (cc == 90) ? hopper_fitq2_tma_reduce_enabled()
                                        : vx::arch::blackwell::bw_tma_reduce_env_enabled();
      // Hopper `sm_90a` 256-thread (2-way in-CTA Split-K) fast path for narrow-N projections (`O_proj`, `QKVG`, `FFN Down`):
      // halves global Split-K (`16->8`, `20->10`, `15->7`) at identical 32 warps/SM & 0 bank conflicts!
      constexpr bool kU4PairOk = ((Tr::kW & 3) == 0) && (Tr::kW <= 48);
      if constexpr (kU4PairOk) {
        const int m1_v2 = hopper_fitq2_m1_v2_mode();
        const bool use_m1_256 = (m1_v2 >= 2) || (cc == 90 && m1_v2 == 1);
        if (use_m1_256 && b_a8 == 128 && n_blk128 <= 160 && n_blks >= 8) {
          static vx::gpu::PerDeviceOnce carved_m1_256;
          if (carved_m1_256.needs_init(dev_id, s)) {
            (void)cudaFuncSetAttribute(fitq2_packed_gemv_m1_256_sm90_kernel<CODE_U8, false>,
                                       cudaFuncAttributePreferredSharedMemoryCarveout,
                                       cudaSharedmemCarveoutMaxShared);
            carved_m1_256.mark_done(dev_id);
          }
          // Keep 4 blocks/CTA floor on Hopper so narrow-K projections (N=5120 -> 52 blks) still fill >=4 CTAs/SM.
          const int sk_total = choose_fitq2_splitk(n_blk128, 1, n_blks, 1, /*ctas_per_sm=*/4, sk_buf, /*min_blks_override=*/4);
          const dim3 grid(static_cast<unsigned>(n_blk128), static_cast<unsigned>(sk_total), 1u);
          const auto tma_plan = vx::arch::blackwell::plan_blackwell_splitk_tma_reduce(
              cc, vx::arch::blackwell::compiled_binary_has_tma_reduce_add(), det_mode, sk_total,
              segs.nseg, static_cast<int>(sizeof(float)),
              reinterpret_cast<uintptr_t>(segs.y[0]), 1, N, static_cast<int64_t>(segs.ldy[0]),
              add_to_y, /*linear_epilogue=*/true, allow_tma);
          bool launched_tma_256 = false;
          if (tma_plan.use_tma_reduce) {
            if (!tma_plan.need_zero_dst ||
                cudaMemsetAsync(segs.y[0], 0, static_cast<size_t>(N) * sizeof(float), s) == cudaSuccess) {
              static vx::gpu::PerDeviceOnce carved_m1_256_tma;
              if (carved_m1_256_tma.needs_init(dev_id, s)) {
                (void)cudaFuncSetAttribute(fitq2_packed_gemv_m1_256_sm90_kernel<CODE_U8, true>,
                                           cudaFuncAttributePreferredSharedMemoryCarveout,
                                           cudaSharedmemCarveoutMaxShared);
                carved_m1_256_tma.mark_done(dev_id);
              }
              fq2_launch_pdl(fitq2_packed_gemv_m1_256_sm90_kernel<CODE_U8, true>, grid, dim3(256u), s, use_pdl_m1,
                             streams, s_row, out_signs, unit, x_i8, x_scale, x_sum, x_wsum,
                             N, n_blks, sk_total, fuse_rot, segs, add_to_y, sk_buf.d_ws, sk_buf.d_cnt);
              launched_tma_256 = true;
            } else {
              (void)cudaGetLastError();
            }
          }
          if (!launched_tma_256) {
            fq2_launch_pdl(fitq2_packed_gemv_m1_256_sm90_kernel<CODE_U8, false>, grid, dim3(256u), s, use_pdl_m1,
                           streams, s_row, out_signs, unit, x_i8, x_scale, x_sum, x_wsum,
                           N, n_blks, sk_total, fuse_rot, segs, add_to_y, sk_buf.d_ws, sk_buf.d_cnt);
          }
          if (out_fused_rot) *out_fused_rot = fuse_rot;
          return;
        }
      }
      static vx::gpu::PerDeviceOnce carved_m1;
      if (carved_m1.needs_init(dev_id, s)) {
        (void)cudaFuncSetAttribute(fitq2_packed_gemv_m1_roofl_kernel<CODE_U8, true>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        carved_m1.mark_done(dev_id);
      }
      const int sk_total = choose_fitq2_splitk(n_blk128, 1, n_blks, 1, /*ctas_per_sm=*/8, sk_buf);
      const dim3 grid(static_cast<unsigned>(n_blk128), static_cast<unsigned>(sk_total), 1u);
      if (b_a8 == 128) {
        const auto tma_plan = vx::arch::blackwell::plan_blackwell_splitk_tma_reduce(
            cc, vx::arch::blackwell::compiled_binary_has_tma_reduce_add(), det_mode, sk_total,
            segs.nseg, static_cast<int>(sizeof(float)),
            reinterpret_cast<uintptr_t>(segs.y[0]), 1, N, static_cast<int64_t>(segs.ldy[0]),
            add_to_y, /*linear_epilogue=*/true, allow_tma);
        bool launched_tma_m1 = false;
        if (tma_plan.use_tma_reduce) {
          if (!tma_plan.need_zero_dst ||
              cudaMemsetAsync(segs.y[0], 0, static_cast<size_t>(N) * sizeof(float), s) == cudaSuccess) {
            static vx::gpu::PerDeviceOnce carved_m1_tma;
            if (carved_m1_tma.needs_init(dev_id, s)) {
              (void)cudaFuncSetAttribute(fitq2_packed_gemv_m1_roofl_kernel<CODE_U8, true, true>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared);
              carved_m1_tma.mark_done(dev_id);
            }
            fq2_launch_pdl(fitq2_packed_gemv_m1_roofl_kernel<CODE_U8, true, true>, grid, dim3(128u), s, use_pdl_m1,
                           streams, s_row, out_signs, unit, x_i8, x_scale, x_sum, x_wsum,
                           N, n_blks, 8, sk_total, fuse_rot, segs, add_to_y, sk_buf.d_ws, sk_buf.d_cnt);
            launched_tma_m1 = true;
          } else {
            (void)cudaGetLastError();
          }
        }
        if (!launched_tma_m1) {
          fq2_launch_pdl(fitq2_packed_gemv_m1_roofl_kernel<CODE_U8, true, false>, grid, dim3(128u), s, use_pdl_m1,
                         streams, s_row, out_signs, unit, x_i8, x_scale, x_sum, x_wsum,
                         N, n_blks, 8, sk_total, fuse_rot, segs, add_to_y, sk_buf.d_ws, sk_buf.d_cnt);
        }
      } else {
        fq2_launch_pdl(fitq2_packed_gemv_m1_roofl_kernel<CODE_U8, false, false>, grid, dim3(128u), s, use_pdl_m1,
                       streams, s_row, out_signs, unit, x_i8, x_scale, x_sum, x_wsum,
                       N, n_blks, b_a8 >> 4, sk_total, fuse_rot, segs, add_to_y, sk_buf.d_ws, sk_buf.d_cnt);
      }
      if (out_fused_rot) *out_fused_rot = fuse_rot;
      return;
    }
    auto launch_rblk = [&]<int R_BLK>() {
      const int m_blks = (R + R_BLK - 1) / R_BLK;
      const int ctas_sm = (R_BLK <= 4) ? 6 : 4;
      const int sk_total = choose_fitq2_splitk(n_blk128, m_blks, n_blks, R_BLK, ctas_sm, sk_buf);
      const dim3 grid(static_cast<unsigned>(n_blk128), static_cast<unsigned>(sk_total),
                      static_cast<unsigned>(m_blks));
      fitq2_packed_gemv_roofl_kernel<CODE_U8, R_BLK><<<grid, 128, 0, s>>>(
          streams, s_row, out_signs, unit, x_i8, x_scale, x_sum, x_wsum,
          R, N, K, b_a8, sk_total, fuse_rot, segs, add_to_y, sk_buf.d_ws, sk_buf.d_cnt);
    };
    if (R == 2) {
      launch_rblk.template operator()<2>();
    } else if (R <= 4) {
      launch_rblk.template operator()<4>();
    } else {
      launch_rblk.template operator()<8>();
    }
    if (out_fused_rot) *out_fused_rot = fuse_rot;
    return;
  }

  if (R == 1) {
    if (NT <= 256 && (K / b_a8) >= 4) {
      fitq2_packed_gemv_m1_splitk_kernel<CODE_U8><<<static_cast<unsigned>(NT), 128, 0, s>>>(
          streams, s_row, unit, x_i8, x_scale, x_sum, x_wsum, N, K, b_a8, segs, add_to_y);
    } else {
      fitq2_packed_gemv_m1_wide_kernel<CODE_U8><<<static_cast<unsigned>((NT + 3) >> 2), 128, 0, s>>>(
          streams, s_row, unit, x_i8, x_scale, x_sum, x_wsum, N, K, b_a8, segs, add_to_y);
    }
    return;
  }

  // Volta `sm_70` FP16 Tensor Core (`HMMA.884`):
  //   - `BM=64, BN=128, BK=32`, 256 threads, 96 KiB SMEM carveout = 2 CTAs/SM (overlapping Phase A decode + Phase B HMMA!)
  //   - Register-prefetched `raw` overlapped with software-pipelined 32x `HMMA.884` + 100% fused `inv_rot128`!
  if (cc == 70 && !det_mode && tc_aligned && R >= 16) {
    const bool fuse_rot = can_fuse_rot128_segs(rot_out, N, segs);
    int dev_id = 0;
    (void)cudaGetDevice(&dev_id);
    const uint32_t dbit = (dev_id >= 0 && dev_id < 32) ? (1u << dev_id) : 0u;
    static std::atomic<uint32_t> carved_64{0u};
    if (dbit && (carved_64.load(std::memory_order_relaxed) & dbit) == 0u) {
      (void)cudaFuncSetAttribute(fitq2_packed_gemm_hmma_sm70_kernel<CODE_U8>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
      carved_64.fetch_or(dbit, std::memory_order_relaxed);
    }
    const dim3 grid(static_cast<unsigned>((N + 127) >> 7), static_cast<unsigned>((R + 63) >> 6));
    fitq2_packed_gemm_hmma_sm70_kernel<CODE_U8><<<grid, 256, 0, s>>>(
        streams, s_row, out_signs, unit, x_i8, x_scale, x_sum, x_wsum,
        R, N, K, b_a8, fuse_rot, segs, add_to_y);
    if (out_fused_rot) *out_fused_rot = fuse_rot;
    return;
  }

  if (R <= 16) {
    const dim3 grid(static_cast<unsigned>((NT + 3) >> 2), static_cast<unsigned>((R + 15) >> 4));
    fitq2_packed_gemm_dp4a_kernel<CODE_U8, 16><<<grid, 256, 0, s>>>(
        streams, s_row, unit, x_i8, x_scale, x_sum, x_wsum, R, N, K, b_a8, segs, add_to_y);
  } else {
    const dim3 grid(static_cast<unsigned>((NT + 3) >> 2), static_cast<unsigned>((R + 31) >> 5));
    fitq2_packed_gemm_dp4a_kernel<CODE_U8, 32><<<grid, 256, 0, s>>>(
        streams, s_row, unit, x_i8, x_scale, x_sum, x_wsum, R, N, K, b_a8, segs, add_to_y);
  }
}

template <uint8_t CODE_U8>
void dispatch_packed_lm_argmax_code(
    const uint32_t* streams, const float* s_row, float unit, int b_a8,
    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum, const float* x_wsum,
    int R, int V, int v0_offset, int K,
    float output_multiplier, float final_logit_softcap,
    float* d_blk_val, int32_t* d_blk_idx, cudaStream_t s) {
  const int n_vblks = (V + 127) >> 7;
  auto launch_r = [&]<int R_BLK>() {
    const dim3 grid(static_cast<unsigned>(n_vblks), static_cast<unsigned>((R + R_BLK - 1) / R_BLK));
    fitq2_packed_lm_argmax_s1_kernel<CODE_U8, R_BLK><<<grid, 128, 0, s>>>(
        streams, s_row, unit, x_i8, x_scale, x_sum, x_wsum,
        R, V, v0_offset, K, b_a8, n_vblks, output_multiplier, final_logit_softcap,
        d_blk_val, d_blk_idx);
  };
  if (R == 1) {
    const int dev_id = vx::gpu::current_device_ordinal();
    static vx::gpu::PerDeviceOnce carved_lm1;
    if (carved_lm1.needs_init(dev_id, s)) {
      (void)cudaFuncSetAttribute(fitq2_packed_lm_argmax_s1_kernel<CODE_U8, 1>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
      carved_lm1.mark_done(dev_id);
    }
    launch_r.template operator()<1>();
  } else if (R == 2) {
    launch_r.template operator()<2>();
  } else if (R <= 4) {
    launch_r.template operator()<4>();
  } else {
    launch_r.template operator()<8>();
  }
}

template <uint8_t CODE_U8>
void dispatch_packedrow_code(
    const uint32_t* streams, const uint16_t* scales_f16, float unit,
    const int32_t* token_ids, int M, int d, float* out_f32, float embd_scale, cudaStream_t s) {
  fitq2_packedrow_lookup_kernel<CODE_U8><<<static_cast<unsigned>(M), 256, 0, s>>>(
      streams, scales_f16, unit, token_ids, M, d, out_f32, embd_scale);
}

#define VX_FQ2_SWITCH_CODE(CODE_VAR, FN, ...)                                         \
  switch (static_cast<Fitq2Code>(CODE_VAR)) {                                         \
    case Fitq2Code::FQ0P5:  FN<static_cast<uint8_t>(Fitq2Code::FQ0P5)>(__VA_ARGS__);  break; \
    case Fitq2Code::FQ0P75: FN<static_cast<uint8_t>(Fitq2Code::FQ0P75)>(__VA_ARGS__); break; \
    case Fitq2Code::FQ1:    FN<static_cast<uint8_t>(Fitq2Code::FQ1)>(__VA_ARGS__);    break; \
    case Fitq2Code::FQ1P25: FN<static_cast<uint8_t>(Fitq2Code::FQ1P25)>(__VA_ARGS__); break; \
    case Fitq2Code::FQ1P5:  FN<static_cast<uint8_t>(Fitq2Code::FQ1P5)>(__VA_ARGS__);  break; \
    case Fitq2Code::FQ1P75: FN<static_cast<uint8_t>(Fitq2Code::FQ1P75)>(__VA_ARGS__); break; \
    case Fitq2Code::FQ2:    FN<static_cast<uint8_t>(Fitq2Code::FQ2)>(__VA_ARGS__);    break; \
    case Fitq2Code::FQ2P5:  FN<static_cast<uint8_t>(Fitq2Code::FQ2P5)>(__VA_ARGS__);  break; \
    case Fitq2Code::FQ3:    FN<static_cast<uint8_t>(Fitq2Code::FQ3)>(__VA_ARGS__);    break; \
    case Fitq2Code::FQ3P5:  FN<static_cast<uint8_t>(Fitq2Code::FQ3P5)>(__VA_ARGS__);  break; \
    case Fitq2Code::FQ4:    FN<static_cast<uint8_t>(Fitq2Code::FQ4)>(__VA_ARGS__);    break; \
    case Fitq2Code::FQ4P5:  FN<static_cast<uint8_t>(Fitq2Code::FQ4P5)>(__VA_ARGS__);  break; \
    case Fitq2Code::FQ5:    FN<static_cast<uint8_t>(Fitq2Code::FQ5)>(__VA_ARGS__);    break; \
    case Fitq2Code::FQ5P5:  FN<static_cast<uint8_t>(Fitq2Code::FQ5P5)>(__VA_ARGS__);  break; \
    case Fitq2Code::FQ6:    FN<static_cast<uint8_t>(Fitq2Code::FQ6)>(__VA_ARGS__);    break; \
    default:                                                                          \
      vx::fail("gpu_fitq2: unsupported FITQ 2.0 code {}", static_cast<int>(CODE_VAR)); \
  }

void launch_rot_a8_impl(
    const float* x_or_gate, const float* up_opt, bool fuse_glu, bool is_geglu,
    const uint32_t* sign_in, int R, int K, int rot_in, int a8_block_size,
    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out, float* x_wsum_out,
    float* f32_tmp, cudaStream_t s) {
  if (R <= 0 || K <= 0) return;
  const int b_a8 = resolve_fitq2_a8_block_size(K, a8_block_size);

  if (b_a8 == 128 && (K & 127) == 0) {
    if (rot_in == 128) {
      const int n_blks = K >> 7;
      if (R <= Fitq2SplitKScratch::kRotMaxRows && R <= 32 && n_blks >= 32) {
        const Fitq2SplitKScratch sk_buf = get_fitq2_scratch(s);
        if (!x_wsum_out || (sk_buf.d_rot_ws && sk_buf.d_rot_cnt)) {
          const int sm_cnt = current_device_sm_count();
          const int max_per_row = std::max(1, std::min(32, (sm_cnt * 2 + R - 1) / R));
          const int n_ctas = std::min(max_per_row, (n_blks + 3) >> 2);
          const dim3 grid(static_cast<unsigned>(n_ctas), static_cast<unsigned>(R));
          const int cc_rot = current_device_cc();
          const int dev_rot = vx::gpu::current_device_ordinal();
          const bool use_pdl_rot = (R > 1) && hopper_fitq2_dec_v2_enabled() && fq2_hopper_pdl_active(cc_rot, dev_rot);
          if (fuse_glu) {
            fq2_launch_pdl(fitq2_rot128_blk128_a8_mcta_kernel<true>, grid, dim3(128u), s, use_pdl_rot,
                           x_or_gate, up_opt, sign_in, R, K, is_geglu,
                           x_i8_out, x_scale_out, x_sum_out, x_wsum_out, sk_buf.d_rot_ws, sk_buf.d_rot_cnt);
          } else {
            fq2_launch_pdl(fitq2_rot128_blk128_a8_mcta_kernel<false>, grid, dim3(128u), s, use_pdl_rot,
                           x_or_gate, nullptr, sign_in, R, K, false,
                           x_i8_out, x_scale_out, x_sum_out, x_wsum_out, sk_buf.d_rot_ws, sk_buf.d_rot_cnt);
          }
          return;
        }
      }
      if (fuse_glu) {
        fitq2_rot128_blk128_a8_kernel<true><<<static_cast<unsigned>(R), 256, 0, s>>>(
            x_or_gate, up_opt, sign_in, R, K, is_geglu, x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
      } else {
        fitq2_rot128_blk128_a8_kernel<false><<<static_cast<unsigned>(R), 256, 0, s>>>(
            x_or_gate, nullptr, sign_in, R, K, false, x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
      }
      return;
    }
    if (rot_in == 256 && (K & 255) == 0) {
      if (fuse_glu) {
        fitq2_rot256_blk128_a8_kernel<true><<<static_cast<unsigned>(R), 256, 0, s>>>(
            x_or_gate, up_opt, sign_in, R, K, is_geglu, x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
      } else {
        fitq2_rot256_blk128_a8_kernel<false><<<static_cast<unsigned>(R), 256, 0, s>>>(
            x_or_gate, nullptr, sign_in, R, K, false, x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
      }
      return;
    }
    if (rot_in == 512 && (K & 511) == 0) {
      if (fuse_glu) {
        fitq2_rot512_blk128_a8_kernel<true><<<static_cast<unsigned>(R), 256, 0, s>>>(
            x_or_gate, up_opt, sign_in, R, K, is_geglu, x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
      } else {
        fitq2_rot512_blk128_a8_kernel<false><<<static_cast<unsigned>(R), 256, 0, s>>>(
            x_or_gate, nullptr, sign_in, R, K, false, x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
      }
      return;
    }
  }

  // General path: rotate (and optional GLU) into f32_tmp, then quantize Block-`b_a8` A8.
  if (!f32_tmp) {
    vx::fail("gpu_fitq2: non-null f32_tmp required for general rot_in={} b_a8={}", rot_in, b_a8);
  }
  const int eff_rot = (rot_in > 1) ? rot_in : 1;
  if (eff_rot <= 1) {
    const int64_t total = static_cast<int64_t>(R) * static_cast<int64_t>(K);
    const unsigned grid = static_cast<unsigned>((total + 255) / 256);
    if (fuse_glu) {
      fitq2_norot_f32_kernel<true><<<grid, 256, 0, s>>>(
          x_or_gate, up_opt, sign_in, R, K, is_geglu, f32_tmp);
    } else {
      fitq2_norot_f32_kernel<false><<<grid, 256, 0, s>>>(
          x_or_gate, nullptr, sign_in, R, K, false, f32_tmp);
    }
  } else {
    if (eff_rot > 4096) {
      vx::fail("gpu_fitq2: rot_in={} > 4096 not supported in single-CTA SMEM", eff_rot);
    }
    const int n_rblks = K / eff_rot;
    const size_t smem = static_cast<size_t>(std::max(eff_rot, 256)) * sizeof(float);
    if (fuse_glu) {
      fitq2_rot_f32_gen_kernel<true><<<static_cast<unsigned>(R * n_rblks), 256, smem, s>>>(
          x_or_gate, up_opt, sign_in, R, K, eff_rot, is_geglu, f32_tmp);
    } else {
      fitq2_rot_f32_gen_kernel<false><<<static_cast<unsigned>(R * n_rblks), 256, smem, s>>>(
          x_or_gate, nullptr, sign_in, R, K, eff_rot, false, f32_tmp);
    }
  }
  fitq2_quant_a8_blocks_kernel<<<static_cast<unsigned>(R), 256, 0, s>>>(
      f32_tmp, R, K, b_a8, x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
}

uint16_t host_f32_to_f16(float x) {
  __half h = __float2half_rn(x);
  uint16_t u = 0;
  std::memcpy(&u, &h, sizeof(u));
  return u;
}

}  // namespace

int resolve_fitq2_a8_block_size(int K, int manifest_block_size) noexcept {
  if (K <= 0) return 128;
  const int64_t b = vx::fitq2::effective_a8_block_size(static_cast<int64_t>(K), manifest_block_size);
  return static_cast<int>(b > 0 ? b : K);
}

int count_fitq2_a8_blocks(int K, int manifest_block_size) noexcept {
  if (K <= 0) return 1;
  const int b = resolve_fitq2_a8_block_size(K, manifest_block_size);
  return std::max(1, K / b);
}

void launch_fitq2_rot_a8(
    const float* x, const uint32_t* sign_in,
    int R, int K, int rot_in, int a8_block_size,
    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out, float* x_wsum_out,
    float* f32_tmp, cudaStream_t s) {
  launch_rot_a8_impl(x, nullptr, false, false, sign_in, R, K, rot_in, a8_block_size,
                     x_i8_out, x_scale_out, x_sum_out, x_wsum_out, f32_tmp, s);
}

void launch_fitq2_glu_rot_a8(
    const float* gate, const float* up, const uint32_t* sign_in,
    int R, int K, int rot_in, int a8_block_size, bool is_geglu,
    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out, float* x_wsum_out,
    float* f32_tmp, cudaStream_t s) {
  launch_rot_a8_impl(gate, up, true, is_geglu, sign_in, R, K, rot_in, a8_block_size,
                     x_i8_out, x_scale_out, x_sum_out, x_wsum_out, f32_tmp, s);
}

void prealloc_fitq2_scratch(cudaStream_t s) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return;
  if (fitq2_stream_is_capturing(s)) return;
  auto& reg = fitq2_scratch_registry();
  std::lock_guard<std::mutex> lk(reg.mu);
  const Fitq2StreamScratchKey key{dev, reinterpret_cast<uintptr_t>(s)};
  (void)alloc_fitq2_scratch_for_entry(reg.map[key], s);
}

void release_fitq2_scratch(cudaStream_t s) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return;
  auto& reg = fitq2_scratch_registry();
  Fitq2SplitKScratch sk{};
  {
    std::lock_guard<std::mutex> lk(reg.mu);
    const Fitq2StreamScratchKey key{dev, reinterpret_cast<uintptr_t>(s)};
    auto it = reg.map.find(key);
    if (it == reg.map.end()) return;
    sk = it->second;
    reg.map.erase(it);
  }
  if (sk.d_ws) (void)cudaFree(sk.d_ws);
  if (sk.d_cnt) (void)cudaFree(sk.d_cnt);
  if (sk.d_rot_ws) (void)cudaFree(sk.d_rot_ws);
  if (sk.d_rot_cnt) (void)cudaFree(sk.d_rot_cnt);
  if (sk.d_strip_slab) (void)cudaFree(sk.d_strip_slab);
}

bool launch_fitq2_rmsnorm_rot_a8(
    const float* x, const float* norm_w, float rms_eps, bool add_unit_offset,
    const uint32_t* sign_in, int R, int K, int rot_in, int a8_block_size,
    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out, float* x_wsum_out,
    float* x_norm_out, cudaStream_t s) {
  if (R <= 0 || K <= 0) return true;
  if (resolve_fitq2_a8_block_size(K, a8_block_size) != 128 || K > 8192) return false;
  const int cc = current_device_cc();
  const int dev_id = vx::gpu::current_device_ordinal();
  const bool use_pdl = (R > 1) && hopper_fitq2_dec_v2_enabled() && fq2_hopper_pdl_active(cc, dev_id);
  const dim3 grid_r(static_cast<unsigned>(R));
  if (rot_in == 128 && (K & 127) == 0) {
    if (K <= 4096) {
      fq2_launch_pdl(fitq2_rmsnorm_rot_blk128_a8_kernel<128, 512, 2>, grid_r, dim3(512u), s, use_pdl,
                     x, norm_w, rms_eps, add_unit_offset, sign_in, R, K,
                     x_i8_out, x_scale_out, x_sum_out, x_wsum_out, x_norm_out);
    } else {
      fq2_launch_pdl(fitq2_rmsnorm_rot_blk128_a8_kernel<128, 1024, 2>, grid_r, dim3(1024u), s, use_pdl,
                     x, norm_w, rms_eps, add_unit_offset, sign_in, R, K,
                     x_i8_out, x_scale_out, x_sum_out, x_wsum_out, x_norm_out);
    }
    return true;
  }
  if (rot_in == 256 && (K & 255) == 0) {
    if (K <= 4096) {
      fq2_launch_pdl(fitq2_rmsnorm_rot_blk128_a8_kernel<256, 512, 1>, grid_r, dim3(512u), s, use_pdl,
                     x, norm_w, rms_eps, add_unit_offset, sign_in, R, K,
                     x_i8_out, x_scale_out, x_sum_out, x_wsum_out, x_norm_out);
    } else {
      fq2_launch_pdl(fitq2_rmsnorm_rot_blk128_a8_kernel<256, 1024, 1>, grid_r, dim3(1024u), s, use_pdl,
                     x, norm_w, rms_eps, add_unit_offset, sign_in, R, K,
                     x_i8_out, x_scale_out, x_sum_out, x_wsum_out, x_norm_out);
    }
    return true;
  }
  if (rot_in == 512 && (K & 511) == 0) {
    fq2_launch_pdl(fitq2_rmsnorm_rot_blk128_a8_kernel<512, 512, 1>, grid_r, dim3(512u), s, use_pdl,
                   x, norm_w, rms_eps, add_unit_offset, sign_in, R, K,
                   x_i8_out, x_scale_out, x_sum_out, x_wsum_out, x_norm_out);
    return true;
  }
  return false;
}

bool launch_fitq2_sigmoid_gate_rot_a8(
    const float* x, const float* gate, const uint32_t* sign_in,
    int R, int K, int rot_in, int a8_block_size,
    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out, float* x_wsum_out,
    cudaStream_t s) {
  if (R <= 0 || K <= 0 || !gate) return false;
  if (resolve_fitq2_a8_block_size(K, a8_block_size) != 128 || K > 8192) return false;
  if (rot_in == 128 && (K & 127) == 0) {
    const int nt = (K <= 4096) ? 512 : 1024;
    if (nt == 512) {
      fitq2_sigmoid_gate_rot_blk128_a8_kernel<128, 512><<<static_cast<unsigned>(R), 512, 0, s>>>(
          x, gate, sign_in, R, K, x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
    } else {
      fitq2_sigmoid_gate_rot_blk128_a8_kernel<128, 1024><<<static_cast<unsigned>(R), 1024, 0, s>>>(
          x, gate, sign_in, R, K, x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
    }
    return true;
  }
  if (rot_in == 256 && (K & 255) == 0) {
    if (K <= 4096) {
      fitq2_sigmoid_gate_rot_blk128_a8_kernel<256, 512><<<static_cast<unsigned>(R), 512, 0, s>>>(
          x, gate, sign_in, R, K, x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
    } else {
      fitq2_sigmoid_gate_rot_blk128_a8_kernel<256, 1024><<<static_cast<unsigned>(R), 1024, 0, s>>>(
          x, gate, sign_in, R, K, x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
    }
    return true;
  }
  if (rot_in == 512 && (K & 511) == 0) {
    fitq2_sigmoid_gate_rot_blk128_a8_kernel<512, 512><<<static_cast<unsigned>(R), 512, 0, s>>>(
        x, gate, sign_in, R, K, x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
    return true;
  }
  return false;
}

bool launch_fitq2_postnorm_res_rmsnorm_rot_a8(
    float* x_res, const float* proj_a, const float* proj_b,
    const float* post_norm_w, const float* layer_scalar_ptr, float post_eps,
    const float* next_norm_w, float next_eps, bool add_unit_offset,
    const uint32_t* sign_in, int R, int K, int rot_in, int a8_block_size,
    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out, float* x_wsum_out,
    cudaStream_t s) {
  if (R <= 0 || K <= 0 || !x_res || !proj_a) return false;
  if (resolve_fitq2_a8_block_size(K, a8_block_size) != 128 || K > 8192) return false;
  const int cc = current_device_cc();
  const int dev_id = vx::gpu::current_device_ordinal();
  const bool use_pdl = fq2_hopper_pdl_active(cc, dev_id);
  const dim3 grid_r(static_cast<unsigned>(R));
  if (rot_in == 128 && (K & 127) == 0) {
    if (K <= 4096) {
      fq2_launch_pdl(fitq2_postnorm_res_rmsnorm_rot_blk128_a8_kernel<128, 512, 2>, grid_r, dim3(512u), s, use_pdl,
                     x_res, proj_a, proj_b, post_norm_w, layer_scalar_ptr, post_eps,
                     next_norm_w, next_eps, add_unit_offset, sign_in, R, K,
                     x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
    } else if (K <= 6144) {
      fq2_launch_pdl(fitq2_postnorm_res_rmsnorm_rot_blk128_a8_kernel<128, 512, 3>, grid_r, dim3(512u), s, use_pdl,
                     x_res, proj_a, proj_b, post_norm_w, layer_scalar_ptr, post_eps,
                     next_norm_w, next_eps, add_unit_offset, sign_in, R, K,
                     x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
    } else {
      fq2_launch_pdl(fitq2_postnorm_res_rmsnorm_rot_blk128_a8_kernel<128, 1024, 2>, grid_r, dim3(1024u), s, use_pdl,
                     x_res, proj_a, proj_b, post_norm_w, layer_scalar_ptr, post_eps,
                     next_norm_w, next_eps, add_unit_offset, sign_in, R, K,
                     x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
    }
    return true;
  }
  if (rot_in == 256 && (K & 255) == 0) {
    if (K <= 4096) {
      fq2_launch_pdl(fitq2_postnorm_res_rmsnorm_rot_blk128_a8_kernel<256, 512, 1>, grid_r, dim3(512u), s, use_pdl,
                     x_res, proj_a, proj_b, post_norm_w, layer_scalar_ptr, post_eps,
                     next_norm_w, next_eps, add_unit_offset, sign_in, R, K,
                     x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
    } else {
      fq2_launch_pdl(fitq2_postnorm_res_rmsnorm_rot_blk128_a8_kernel<256, 1024, 1>, grid_r, dim3(1024u), s, use_pdl,
                     x_res, proj_a, proj_b, post_norm_w, layer_scalar_ptr, post_eps,
                     next_norm_w, next_eps, add_unit_offset, sign_in, R, K,
                     x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
    }
    return true;
  }
  if (rot_in == 512 && (K & 511) == 0) {
    fq2_launch_pdl(fitq2_postnorm_res_rmsnorm_rot_blk128_a8_kernel<512, 512, 1>, grid_r, dim3(512u), s, use_pdl,
                   x_res, proj_a, proj_b, post_norm_w, layer_scalar_ptr, post_eps,
                   next_norm_w, next_eps, add_unit_offset, sign_in, R, K,
                   x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
    return true;
  }
  return false;
}

bool launch_fitq2_flash_combine_rot_a8(
    const float* part_o, const float* part_m, const float* part_l, int n_splits,
    int n_head, int head_dim, const float* gate, const uint32_t* sign_in,
    int R, int K, int rot_in, int a8_block_size,
    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out, float* x_wsum_out,
    cudaStream_t s) {
  if (R <= 0 || K <= 0 || n_head <= 0 || n_head > 64 || n_splits <= 1 || n_splits > 64 ||
      !part_o || !part_m || !part_l || n_head * head_dim != K) {
    return false;
  }
  if (resolve_fitq2_a8_block_size(K, a8_block_size) != 128 || K > 8192) return false;
  if (head_dim != 128 && head_dim != 256 && head_dim != 512) return false;
  if (rot_in == 128 && (K & 127) == 0) {
    if (R <= 16 && R <= Fitq2SplitKScratch::kRotMaxRows) {
      const Fitq2SplitKScratch sk_buf = get_fitq2_scratch(s);
      if (!x_wsum_out || (sk_buf.d_rot_ws && sk_buf.d_rot_cnt)) {
        const int n_rblks = K >> 7;
        const int sm_cnt = current_device_sm_count();
        const int max_per_row = std::max(1, std::min(32, (sm_cnt * 2 + R - 1) / R));
        const int n_ctas = std::min(max_per_row, std::max(1, (n_rblks + 3) >> 2));
        const dim3 grid(static_cast<unsigned>(n_ctas), static_cast<unsigned>(R));
        const int cc_fc = current_device_cc();
        const int dev_fc = vx::gpu::current_device_ordinal();
        const bool use_pdl_fc = (R > 1) && hopper_fitq2_dec_v2_enabled() && fq2_hopper_pdl_active(cc_fc, dev_fc);
        fq2_launch_pdl(fitq2_flash_combine_rot128_mcta_kernel, grid, dim3(128u), s, use_pdl_fc,
                       part_o, part_m, part_l, n_splits, n_head, head_dim, gate, sign_in, R, K,
                       x_i8_out, x_scale_out, x_sum_out, x_wsum_out, sk_buf.d_rot_ws, sk_buf.d_rot_cnt);
        return true;
      }
    }
    fitq2_flash_combine_rot_blk128_a8_kernel<128, 1024><<<static_cast<unsigned>(R), 1024, 0, s>>>(
        part_o, part_m, part_l, n_splits, n_head, head_dim, gate, sign_in, R, K,
        x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
    return true;
  }
  if (rot_in == 256 && (K & 255) == 0) {
    if (K <= 4096) {
      fitq2_flash_combine_rot_blk128_a8_kernel<256, 512><<<static_cast<unsigned>(R), 512, 0, s>>>(
          part_o, part_m, part_l, n_splits, n_head, head_dim, gate, sign_in, R, K,
          x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
    } else {
      fitq2_flash_combine_rot_blk128_a8_kernel<256, 1024><<<static_cast<unsigned>(R), 1024, 0, s>>>(
          part_o, part_m, part_l, n_splits, n_head, head_dim, gate, sign_in, R, K,
          x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
    }
    return true;
  }
  if (rot_in == 512 && (K & 511) == 0) {
    fitq2_flash_combine_rot_blk128_a8_kernel<512, 512><<<static_cast<unsigned>(R), 512, 0, s>>>(
        part_o, part_m, part_l, n_splits, n_head, head_dim, gate, sign_in, R, K,
        x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
    return true;
  }
  return false;
}

void launch_fitq2_rot_f32(
    const float* x, const uint32_t* sign_in,
    int R, int K, int rot_in,
    float* x_rot_out, cudaStream_t s) {
  if (R <= 0 || K <= 0) return;
  if (rot_in <= 1 && !sign_in) {
    if (x_rot_out != x) {
      VX_FQ2_CK(cudaMemcpyAsync(x_rot_out, x, static_cast<size_t>(R) * static_cast<size_t>(K) * sizeof(float),
                                cudaMemcpyDeviceToDevice, s));
    }
    return;
  }
  const int eff_rot = (rot_in > 1) ? rot_in : 1;
  if (eff_rot <= 1) {
    const int64_t total = static_cast<int64_t>(R) * static_cast<int64_t>(K);
    fitq2_norot_f32_kernel<false><<<static_cast<unsigned>((total + 255) / 256), 256, 0, s>>>(
        x, nullptr, sign_in, R, K, false, x_rot_out);
    return;
  }
  if (eff_rot > 4096) vx::fail("gpu_fitq2: rot_in={} > 4096 unsupported", eff_rot);
  const int n_rblks = K / eff_rot;
  const size_t smem = static_cast<size_t>(std::max(eff_rot, 256)) * sizeof(float);
  fitq2_rot_f32_gen_kernel<false><<<static_cast<unsigned>(R * n_rblks), 256, smem, s>>>(
      x, nullptr, sign_in, R, K, eff_rot, false, x_rot_out);
}

void launch_fitq2_inv_rot_out(
    const float* y_tilde, const uint32_t* out_signs,
    int R, int N, int ld_in, int ld_out, int rot_out,
    bool add_to_y, float* y_out, cudaStream_t s) {
  if (R <= 0 || N <= 0 || rot_out <= 1) return;
  if (rot_out == 128 && (N & 127) == 0) {
    const int n_warps = R * (N >> 7);
    const int grid = (n_warps + 3) >> 2;
    fitq2_inv_rot128_kernel<<<static_cast<unsigned>(grid), 128, 0, s>>>(
        y_tilde, out_signs, R, N, ld_in, ld_out, add_to_y, y_out);
    return;
  }
  if (rot_out > 4096) vx::fail("gpu_fitq2: rot_out={} > 4096 unsupported", rot_out);
  const int grid = R * (N / rot_out);
  const size_t smem = static_cast<size_t>(std::max(rot_out, 256)) * sizeof(float);
  fitq2_inv_rot_gen_kernel<<<static_cast<unsigned>(grid), 256, smem, s>>>(
      y_tilde, out_signs, R, N, ld_in, ld_out, rot_out, add_to_y, y_out);
}

void launch_fitq2_packed_linear_segs(
    uint8_t code_v2, const uint32_t* streams, const float* s_row,
    const uint32_t* out_signs, float unit, int rot_out, int a8_block_size,
    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum, const float* x_wsum,
    const float* x_rot_f32,
    int R, int N, int K, const Fitq2OutSeg4& segs,
    bool add_to_y, bool exact_mode, bool det_mode,
    cudaStream_t s) {
  if (R <= 0 || N <= 0 || K <= 0 || segs.nseg <= 0) return;
  const int cc = current_device_cc();
  const bool sm80_ok = fitq2_sm80_imma_available();
  const int b_a8 = resolve_fitq2_a8_block_size(K, a8_block_size);
  const bool tc_fusable = !det_mode && ((cc == 70 && R >= 16) || (sm80_ok && R >= 3)) &&
                          ((b_a8 & 31) == 0) && ((K & 31) == 0);
  const bool can_fuse = !exact_mode && ((R <= 15) || tc_fusable) && can_fuse_rot128_segs(rot_out, N, segs) &&
                        ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(x_i8) & 15u) == 0u) && ((K & 15) == 0);
  if (rot_out > 1 && add_to_y && !can_fuse) {
    vx::fail("gpu_fitq2: packed_linear_segs cannot fuse rot_out={} with add_to_y=true directly", rot_out);
  }
  bool did_fuse_rot = false;
  VX_FQ2_SWITCH_CODE(code_v2, dispatch_packed_code,
                     streams, s_row, out_signs, unit, rot_out, a8_block_size,
                     x_i8, x_scale, x_sum, x_wsum, x_rot_f32,
                     R, N, K, segs, add_to_y, exact_mode, det_mode, &did_fuse_rot, s);
  if (rot_out > 1 && !did_fuse_rot) {
    int start_r = 0;
    for (int i = 0; i < segs.nseg; ++i) {
      const int seg_rows = segs.end_row[i] - start_r;
      if (seg_rows > 0) {
        const uint32_t* seg_os = out_signs ? (out_signs + (start_r >> 5)) : nullptr;
        launch_fitq2_inv_rot_out(segs.y[i], seg_os, R, seg_rows, segs.ldy[i], segs.ldy[i],
                                 rot_out, /*add_to_y=*/false, segs.y[i], s);
      }
      start_r = segs.end_row[i];
    }
  }
}

void launch_fitq2_packed_linear(
    uint8_t code_v2, const uint32_t* streams, const float* s_row,
    const uint32_t* out_signs, float unit, int rot_out, int a8_block_size,
    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum, const float* x_wsum,
    const float* x_rot_f32,
    int R, int N, int K, int ld_y, bool add_to_y,
    bool exact_mode, bool det_mode,
    float* y_out, float* y_tmp, cudaStream_t s) {
  if (R <= 0 || N <= 0 || K <= 0) return;
  Fitq2OutSeg4 seg{};
  seg.y[0] = y_out;
  seg.end_row[0] = N;
  seg.ldy[0] = ld_y;
  seg.nseg = 1;

  // Fused `inv_rot128` handles `add_to_y == true` directly in-place with zero `y_tmp` DRAM traffic!
  if (rot_out > 1 && add_to_y) {
    const int cc = current_device_cc();
    const bool sm80_ok = fitq2_sm80_imma_available();
    const int b_a8 = resolve_fitq2_a8_block_size(K, a8_block_size);
    const bool tc_fusable = !det_mode && ((cc == 70 && R >= 16) || (sm80_ok && R >= 3)) &&
                            ((b_a8 & 31) == 0) && ((K & 31) == 0);
    if (!exact_mode && ((R <= 15) || tc_fusable) && can_fuse_rot128_segs(rot_out, N, seg) &&
        ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x_i8) & 15u) == 0u) && ((K & 15) == 0)) {
      bool did_fuse = false;
      VX_FQ2_SWITCH_CODE(code_v2, dispatch_packed_code,
                         streams, s_row, out_signs, unit, rot_out, a8_block_size,
                         x_i8, x_scale, x_sum, x_wsum, x_rot_f32,
                         R, N, K, seg, /*add_to_y=*/true, exact_mode, det_mode, &did_fuse, s);
      if (did_fuse) return;
    }
    if (!y_tmp) {
      vx::fail("gpu_fitq2: non-null y_tmp required when add_to_y=true and rot_out > 1");
    }
    Fitq2OutSeg4 tmp_seg{};
    tmp_seg.y[0] = y_tmp;
    tmp_seg.end_row[0] = N;
    tmp_seg.ldy[0] = N;
    tmp_seg.nseg = 1;
    bool did_fuse = false;
    VX_FQ2_SWITCH_CODE(code_v2, dispatch_packed_code,
                       streams, s_row, out_signs, unit, /*rot_out=*/1, a8_block_size,
                       x_i8, x_scale, x_sum, x_wsum, x_rot_f32,
                       R, N, K, tmp_seg, /*add_to_y=*/false, exact_mode, det_mode, &did_fuse, s);
    launch_fitq2_inv_rot_out(y_tmp, out_signs, R, N, N, ld_y, rot_out, /*add_to_y=*/true, y_out, s);
    return;
  }

  launch_fitq2_packed_linear_segs(code_v2, streams, s_row, out_signs, unit, rot_out, a8_block_size,
                                  x_i8, x_scale, x_sum, x_wsum, x_rot_f32,
                                  R, N, K, seg, add_to_y, exact_mode, det_mode, s);
}

void launch_fitq2_plain8_linear(
    const uint8_t* u8_w, const float* s_row,
    const uint32_t* out_signs, int rot_out, int a8_block_size,
    const int8_t* x_i8, const float* x_scale, const float* x_rot_f32,
    int R, int N, int K, int ld_y, bool add_to_y,
    bool exact_mode, bool det_mode,
    float* y_out, float* y_tmp, cudaStream_t s) {
  if (R <= 0 || N <= 0 || K <= 0) return;
  const bool need_rot_out = (rot_out > 1);
  if (need_rot_out && add_to_y && !y_tmp) {
    vx::fail("gpu_fitq2: plain8_linear requires y_tmp when add_to_y && rot_out > 1");
  }
  float* raw_dst = (need_rot_out && add_to_y) ? y_tmp : y_out;
  const int raw_ld = (need_rot_out && add_to_y) ? N : ld_y;
  const bool raw_add = (!need_rot_out) && add_to_y;

  if (exact_mode) {
    const dim3 grid(static_cast<unsigned>((N + 3) >> 2), static_cast<unsigned>(std::min(R, 64)));
    fitq2_plain8_exact_kernel<<<grid, 128, 0, s>>>(
        u8_w, s_row, x_rot_f32, R, N, K, raw_ld, raw_add, raw_dst);
  } else {
    const int b_a8 = resolve_fitq2_a8_block_size(K, a8_block_size);
    const int cc = current_device_cc();
    // Universal `sm_70..sm_120a` Plain8 Strip-Unpack + cuBLAS FP16 Tensor Core Prefill (`R >= 65`):
    // Avoids ALU dp4a bottleneck on `plain8` matrices (e.g. Muse-Glimmer `layers.39..51.self_attn.o_proj`),
    // reusing the shared `Fitq2StripSlab` with 0 extra VRAM and fused `inv_rot128` epilogue.
    if (!det_mode && cc >= 70 && b_a8 == 128 && (K & 127) == 0 && (N & 15) == 0 && R >= 65 &&
        fitq2_strip_prefill_enabled()) {
      const bool fuse_rot = (rot_out == 128 && (N & 127) == 0);
      if (fuse_rot) {
        if (launch_fitq2_plain8_strip_cublas_prefill(
                u8_w, s_row, out_signs, /*fuse_rot128=*/true,
                x_i8, x_scale, R, N, K, ld_y, add_to_y, y_out, s)) {
          return;
        }
      } else if (!need_rot_out || !add_to_y || y_tmp) {
        if (launch_fitq2_plain8_strip_cublas_prefill(
                u8_w, s_row, nullptr, /*fuse_rot128=*/false,
                x_i8, x_scale, R, N, K, raw_ld, raw_add, raw_dst, s)) {
          if (need_rot_out) {
            launch_fitq2_inv_rot_out(raw_dst, out_signs, R, N, raw_ld, ld_y, rot_out, add_to_y, y_out, s);
          }
          return;
        }
      }
    }

    if (R == 1) {
      fitq2_plain8_gemv_kernel<1><<<static_cast<unsigned>((N + 3) >> 2), 128, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, R, N, K, b_a8, raw_ld, raw_add, raw_dst);
    } else if (R <= 4 || (K & 15) != 0) {
      const dim3 grid(static_cast<unsigned>((N + 3) >> 2), static_cast<unsigned>((R + 3) >> 2));
      fitq2_plain8_gemv_kernel<4><<<grid, 128, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, R, N, K, b_a8, raw_ld, raw_add, raw_dst);
    } else {
      const dim3 grid(static_cast<unsigned>((N + 63) >> 6), static_cast<unsigned>((R + 31) >> 5));
      fitq2_plain8_gemm_dp4a_kernel<<<grid, 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, R, N, K, b_a8, raw_ld, raw_add, raw_dst);
    }
  }

  if (need_rot_out) {
    launch_fitq2_inv_rot_out(raw_dst, out_signs, R, N, raw_ld, ld_y, rot_out, add_to_y, y_out, s);
  }
}

void launch_fitq2_plain8_lm_head_argmax(
    const uint8_t* u8_w, const float* s_row, int a8_block_size,
    const int8_t* x_i8, const float* x_scale,
    int R, int V, int K,
    float* d_blk_val, int32_t* d_blk_idx,
    int32_t* d_argmax_out, float* d_maxval_out,
    cudaStream_t s) {
  if (R <= 0 || V <= 0 || K <= 0) return;
  const int b_a8 = resolve_fitq2_a8_block_size(K, a8_block_size);
  const int n_vblks = (V + 127) >> 7;
  const dim3 g1(static_cast<unsigned>(n_vblks), static_cast<unsigned>(R));
  fitq2_plain8_lm_argmax_s1_kernel<<<g1, 256, 0, s>>>(
      u8_w, s_row, x_i8, x_scale, R, V, K, b_a8, n_vblks, d_blk_val, d_blk_idx);
  fitq2_plain8_lm_argmax_s2_kernel<<<static_cast<unsigned>(R), 256, 0, s>>>(
      d_blk_val, d_blk_idx, R, n_vblks, d_argmax_out, d_maxval_out);
}

void launch_fitq2_packed_lm_head_argmax(
    uint8_t code_v2, const uint32_t* streams, const float* s_row, float unit, int a8_block_size,
    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum, const float* x_wsum,
    int R, int V, int v0_offset, int K,
    float output_multiplier, float final_logit_softcap,
    float* d_blk_val, int32_t* d_blk_idx,
    int32_t* d_argmax_out, float* d_maxval_out,
    cudaStream_t s) {
  if (R <= 0 || V <= 0 || K <= 0) return;
  const int b_a8 = resolve_fitq2_a8_block_size(K, a8_block_size);
  const int n_vblks = (V + 127) >> 7;
  VX_FQ2_SWITCH_CODE(code_v2, dispatch_packed_lm_argmax_code,
                     streams, s_row, unit, b_a8, x_i8, x_scale, x_sum, x_wsum,
                     R, V, v0_offset, K, output_multiplier, final_logit_softcap,
                     d_blk_val, d_blk_idx, s);
  fitq2_plain8_lm_argmax_s2_kernel<<<static_cast<unsigned>(R), 256, 0, s>>>(
      d_blk_val, d_blk_idx, R, n_vblks, d_argmax_out, d_maxval_out);
}

void launch_fitq2_packedrow_lookup(
    uint8_t code_v2, const uint32_t* streams, const uint16_t* scales_f16, float unit,
    const int32_t* token_ids, int M, int d,
    float* out_f32, float embd_scale, cudaStream_t s) {
  if (M <= 0 || d <= 0) return;
  VX_FQ2_SWITCH_CODE(code_v2, dispatch_packedrow_code,
                     streams, scales_f16, unit, token_ids, M, d, out_f32, embd_scale, s);
}

void launch_fitq2_int8row_lookup(
    const uint8_t* u8, const uint16_t* scales_f16,
    const int32_t* token_ids, int M, int d,
    float* out_f32, float embd_scale, cudaStream_t s) {
  if (M <= 0 || d <= 0) return;
  const dim3 grid(static_cast<unsigned>((d + 255) >> 8), static_cast<unsigned>(M));
  fitq2_int8row_lookup_kernel<<<grid, 256, 0, s>>>(
      u8, scales_f16, token_ids, M, d, out_f32, embd_scale);
}

// ============================================================================
// 6. Comprehensive Synthetic GPU Verification (`vx dense kcheck`)
//    Tests ALL 15 `fq0p5..fq6` codes + `plain8` + `packedrow` + `int8row` +
//    Block-128 `A8` + `rot_in=128`/`rot_out=128` + Decode (`M=1`) & Prefill (`M=16`)
// ============================================================================

static void host_fwht_rows_f64(double* data, int64_t m, int64_t n, int b) {
  if (b <= 1) return;
  const double denom = std::sqrt(static_cast<double>(b));
  for (int64_t r = 0; r < m; ++r) {
    double* row = data + r * n;
    for (int64_t blk = 0; blk < n; blk += b) {
      double* p = row + blk;
      for (int h = 1; h < b; h <<= 1) {
        const int step = h << 1;
        for (int i = 0; i < b; i += step) {
          for (int j = 0; j < h; ++j) {
            const double a = p[i + j];
            const double c = p[i + j + h];
            p[i + j] = a + c;
            p[i + j + h] = a - c;
          }
        }
      }
      for (int j = 0; j < b; ++j) p[j] /= denom;
    }
  }
}

int run_fitq2_synthetic_kcheck(int device) {
  VX_FQ2_CK(cudaSetDevice(device));
  int fails = 0;

  std::printf("\n[FITQ 2.0 CUDA Kernel Verification Suite — All 15 Codes + Plain8 + Lookup + Block-128 A8]\n");

  constexpr int kN = 256;
  constexpr int kK = 512;
  constexpr int kRotIn = 128;
  constexpr int kRotOut = 128;
  constexpr int kA8Blk = 128;
  constexpr int kNBlks = kK / kA8Blk;
  constexpr int kMaxR = 141;  // Tests M=16, M=77 (64x128) AND M=141 (128x64 non-multiple!) on HMMA sm_70 & IMMA sm_80+!

  std::mt19937 rng(20261227u);
  std::uniform_real_distribution<float> dist_x(-1.5f, 1.5f);
  std::uniform_real_distribution<float> dist_sr(0.15f, 0.45f);

  std::vector<float> h_x(static_cast<size_t>(kMaxR) * kK);
  for (auto& v : h_x) v = dist_x(rng);
  std::vector<uint32_t> h_sign_in(kK / 32);
  std::vector<uint32_t> h_sign_out(kN / 32);
  for (auto& w : h_sign_in) w = rng();
  for (auto& w : h_sign_out) w = rng();
  std::vector<float> h_srow(kN);
  for (auto& v : h_srow) v = dist_sr(rng);

  // Reference FP64 input rotation + normative FP32 Block-128 A8 quantization
  std::vector<double> x_rot_f64(static_cast<size_t>(kMaxR) * kK);
  for (int r = 0; r < kMaxR; ++r) {
    for (int c = 0; c < kK; ++c) {
      double v = static_cast<double>(h_x[static_cast<size_t>(r) * kK + c]);
      if ((h_sign_in[c >> 5] >> (c & 31)) & 1u) v = -v;
      x_rot_f64[static_cast<size_t>(r) * kK + c] = v;
    }
  }
  host_fwht_rows_f64(x_rot_f64.data(), kMaxR, kK, kRotIn);
  std::vector<float> h_xrot_ref(static_cast<size_t>(kMaxR) * kK);
  for (size_t i = 0; i < h_xrot_ref.size(); ++i) h_xrot_ref[i] = static_cast<float>(x_rot_f64[i]);

  std::vector<int8_t> h_xi8_ref(static_cast<size_t>(kMaxR) * kK);
  std::vector<float> h_xsc_ref(static_cast<size_t>(kMaxR) * kNBlks);
  std::vector<int32_t> h_xsum_ref(static_cast<size_t>(kMaxR) * kNBlks);
  std::vector<double> h_xwsum_ref(kMaxR, 0.0);
  for (int r = 0; r < kMaxR; ++r) {
    vx::fitq2::quantize_a8_block128(
        h_xrot_ref.data() + static_cast<size_t>(r) * kK, kK,
        h_xi8_ref.data() + static_cast<size_t>(r) * kK,
        h_xsc_ref.data() + static_cast<size_t>(r) * kNBlks,
        h_xsum_ref.data() + static_cast<size_t>(r) * kNBlks);
    h_xwsum_ref[r] = vx::fitq2::compute_weighted_sum_a_f64(
        h_xsc_ref.data() + static_cast<size_t>(r) * kNBlks,
        h_xsum_ref.data() + static_cast<size_t>(r) * kNBlks,
        kNBlks);
  }

  // Allocate device buffers
  float *d_x = nullptr, *d_xrot = nullptr, *d_srow = nullptr, *d_xsc = nullptr, *d_xwsum = nullptr;
  float *d_y = nullptr, *d_ytmp = nullptr;
  uint32_t *d_sin = nullptr, *d_sout = nullptr;
  int8_t* d_xi8 = nullptr;
  int32_t* d_xsum = nullptr;

  VX_FQ2_CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
  VX_FQ2_CK(cudaMalloc(&d_xrot, h_x.size() * sizeof(float)));
  VX_FQ2_CK(cudaMalloc(&d_srow, h_srow.size() * sizeof(float)));
  VX_FQ2_CK(cudaMalloc(&d_sin, h_sign_in.size() * sizeof(uint32_t)));
  VX_FQ2_CK(cudaMalloc(&d_sout, h_sign_out.size() * sizeof(uint32_t)));
  VX_FQ2_CK(cudaMalloc(&d_xi8, h_xi8_ref.size() * sizeof(int8_t)));
  VX_FQ2_CK(cudaMalloc(&d_xsc, h_xsc_ref.size() * sizeof(float)));
  VX_FQ2_CK(cudaMalloc(&d_xsum, h_xsum_ref.size() * sizeof(int32_t)));
  VX_FQ2_CK(cudaMalloc(&d_xwsum, kMaxR * sizeof(float)));
  VX_FQ2_CK(cudaMalloc(&d_y, static_cast<size_t>(kMaxR) * kN * sizeof(float)));
  VX_FQ2_CK(cudaMalloc(&d_ytmp, static_cast<size_t>(kMaxR) * kN * sizeof(float)));

  VX_FQ2_CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
  VX_FQ2_CK(cudaMemcpy(d_srow, h_srow.data(), h_srow.size() * sizeof(float), cudaMemcpyHostToDevice));
  VX_FQ2_CK(cudaMemcpy(d_sin, h_sign_in.data(), h_sign_in.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
  VX_FQ2_CK(cudaMemcpy(d_sout, h_sign_out.data(), h_sign_out.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

  // 1) Verify GPU rot_in=128 + Block-128 A8 quantization (also test rot_in=256 and rot_in=512!)
  {
    launch_fitq2_rot_a8(d_x, d_sin, kMaxR, kK, kRotIn, kA8Blk, d_xi8, d_xsc, d_xsum, d_xwsum, d_xrot, nullptr);
    VX_FQ2_CK(cudaDeviceSynchronize());
    std::vector<int8_t> got_i8(h_xi8_ref.size());
    std::vector<float> got_sc(h_xsc_ref.size());
    std::vector<float> got_ws(kMaxR);
    VX_FQ2_CK(cudaMemcpy(got_i8.data(), d_xi8, got_i8.size(), cudaMemcpyDeviceToHost));
    VX_FQ2_CK(cudaMemcpy(got_sc.data(), d_xsc, got_sc.size() * sizeof(float), cudaMemcpyDeviceToHost));
    VX_FQ2_CK(cudaMemcpy(got_ws.data(), d_xwsum, got_ws.size() * sizeof(float), cudaMemcpyDeviceToHost));
    int max_qdiff = 0;
    double max_sc_diff = 0.0, max_ws_diff = 0.0;
    for (size_t i = 0; i < got_i8.size(); ++i) {
      max_qdiff = std::max(max_qdiff, std::abs(static_cast<int>(got_i8[i]) - static_cast<int>(h_xi8_ref[i])));
    }
    for (size_t i = 0; i < got_sc.size(); ++i) {
      max_sc_diff = std::max(max_sc_diff, std::fabs(static_cast<double>(got_sc[i]) - static_cast<double>(h_xsc_ref[i])));
    }
    for (int r = 0; r < kMaxR; ++r) {
      max_ws_diff = std::max(max_ws_diff, std::fabs(static_cast<double>(got_ws[r]) - h_xwsum_ref[r]));
    }
    const bool ok = (max_qdiff <= 1) && (max_sc_diff < 1e-5) && (max_ws_diff < 5e-2);
    if (!ok) ++fails;
    std::printf("  fitq2 rot_in=128 + Block-128 A8 (M=%d K=%d): max_qdiff=%d max_sc=%.1e max_ws=%.1e [%s]\n",
                kMaxR, kK, max_qdiff, max_sc_diff, max_ws_diff, ok ? "PASS" : "FAIL");
  }

  // Upload exact reference A8 arrays so linear tests isolate kernel math against FP64 reference cleanly
  VX_FQ2_CK(cudaMemcpy(d_xi8, h_xi8_ref.data(), h_xi8_ref.size(), cudaMemcpyHostToDevice));
  VX_FQ2_CK(cudaMemcpy(d_xsc, h_xsc_ref.data(), h_xsc_ref.size() * sizeof(float), cudaMemcpyHostToDevice));
  VX_FQ2_CK(cudaMemcpy(d_xsum, h_xsum_ref.data(), h_xsum_ref.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  std::vector<float> h_xwsum_f32(kMaxR);
  for (int r = 0; r < kMaxR; ++r) h_xwsum_f32[r] = static_cast<float>(h_xwsum_ref[r]);
  VX_FQ2_CK(cudaMemcpy(d_xwsum, h_xwsum_f32.data(), kMaxR * sizeof(float), cudaMemcpyHostToDevice));
  VX_FQ2_CK(cudaMemcpy(d_xrot, h_xrot_ref.data(), h_xrot_ref.size() * sizeof(float), cudaMemcpyHostToDevice));

  // Helper: FP64 output inverse rotation reference (`FWHT(rot_out)` then `out_signs`)
  auto apply_inv_rot_out_f64 = [&](std::vector<double>& mat, int R_rows) {
    host_fwht_rows_f64(mat.data(), R_rows, kN, kRotOut);
    for (int m = 0; m < R_rows; ++m) {
      for (int r = 0; r < kN; ++r) {
        if ((h_sign_out[r >> 5] >> (r & 31)) & 1u) {
          mat[static_cast<size_t>(m) * kN + r] = -mat[static_cast<size_t>(m) * kN + r];
        }
      }
    }
  };

  // 2) Verify ALL 15 FITQ 2.0 codes (`fq0p5..fq6`) for Decode (`M=1`) AND Prefill (`M=16`) + `rot_out=128` + Exact A16!
  const bool kcheck_ada_fp8 =
#if defined(CX_ARCH_PACK_ADA)
      (current_device_cc() == 89) && fitq2_strip_prefill_enabled() &&
      vx::arch::ada::query_ada_telemetry(device, nullptr).compiled_has_fp8 &&
      (vx::arch::ada::cached_ada_env_config().enable_ada_pack != vx::arch::ada::AdaTriState::Off);
#else
      false;
#endif
  const double kPfRelL2Lim = kcheck_ada_fp8 ? 6.5e-2 : 2e-3;
  constexpr float kUnit = 0.025f;
  for (uint8_t ci = 1; ci <= 15; ++ci) {
    const Fitq2Code code = static_cast<Fitq2Code>(ci);
    const Fitq2CodeSpec sp = vx::fitq2::fitq2_code_spec_value(code);
    const int NT = kN / 16;
    const int KT = kK / 16;
    std::vector<uint32_t> h_streams(static_cast<size_t>(KT) * NT * sp.W);
    for (auto& w : h_streams) w = rng();

    // Decode reference q[N, K] from input_major [K/16, N/16, W]
    std::vector<uint8_t> h_q(static_cast<size_t>(kN) * kK);
    uint8_t tile_q[256];
    for (int kt = 0; kt < KT; ++kt) {
      for (int nt = 0; nt < NT; ++nt) {
        vx::fitq2::decode_ring(h_streams.data() + (static_cast<size_t>(kt) * NT + nt) * sp.W, 256, sp, tile_q);
        for (int lr = 0; lr < 16; ++lr) {
          std::memcpy(h_q.data() + static_cast<size_t>(nt * 16 + lr) * kK + kt * 16, tile_q + lr * 16, 16);
        }
      }
    }

    // Compute exact FP64 reference for A8 + factored-centre epilogue + rot_out=128
    std::vector<double> ref_a8(static_cast<size_t>(kMaxR) * kN, 0.0);
    std::vector<double> ref_a16(static_cast<size_t>(kMaxR) * kN, 0.0);
    const bool xor128 = vx::fitq2::needs_xor_128(sp);
    const double eff_c = vx::fitq2::effective_centre_s8_f64(sp);
    for (int m = 0; m < kMaxR; ++m) {
      for (int r = 0; r < kN; ++r) {
        int32_t blk_acc[kNBlks];
        double a16_acc = 0.0;
        for (int b = 0; b < kNBlks; ++b) {
          int32_t acc = 0;
          const int c0 = b * kA8Blk;
          for (int i = 0; i < kA8Blk; ++i) {
            const uint8_t qv = h_q[static_cast<size_t>(r) * kK + c0 + i];
            const int8_t qs = vx::fitq2::q_to_s8(qv, xor128);
            acc += static_cast<int32_t>(qs) * static_cast<int32_t>(h_xi8_ref[static_cast<size_t>(m) * kK + c0 + i]);
            a16_acc += (static_cast<double>(qv) - static_cast<double>(sp.centre)) *
                       static_cast<double>(h_xrot_ref[static_cast<size_t>(m) * kK + c0 + i]);
          }
          blk_acc[b] = acc;
        }
        ref_a8[static_cast<size_t>(m) * kN + r] = static_cast<double>(
            vx::fitq2::factored_centre_epilogue_precomputed_f64_to_f32(
                blk_acc, h_xsc_ref.data() + static_cast<size_t>(m) * kNBlks,
                h_xwsum_ref[m], kNBlks, h_srow[r], kUnit, eff_c));
        ref_a16[static_cast<size_t>(m) * kN + r] =
            static_cast<double>(h_srow[r]) * static_cast<double>(kUnit) * a16_acc;
      }
    }
    apply_inv_rot_out_f64(ref_a8, kMaxR);
    apply_inv_rot_out_f64(ref_a16, kMaxR);

    uint32_t* d_st = nullptr;
    VX_FQ2_CK(cudaMalloc(&d_st, h_streams.size() * sizeof(uint32_t)));
    VX_FQ2_CK(cudaMemcpy(d_st, h_streams.data(), h_streams.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    // Decode M=1 (A8 + fused inv_rot128)
    launch_fitq2_packed_linear(ci, d_st, d_srow, d_sout, kUnit, kRotOut, kA8Blk,
                               d_xi8, d_xsc, d_xsum, d_xwsum, nullptr,
                               1, kN, kK, kN, false, false, false, d_y, d_ytmp, nullptr);
    VX_FQ2_CK(cudaDeviceSynchronize());
    std::vector<float> got_m1(kN);
    VX_FQ2_CK(cudaMemcpy(got_m1.data(), d_y, kN * sizeof(float), cudaMemcpyDeviceToHost));
    double err_m1 = 0.0;
    for (int r = 0; r < kN; ++r) {
      err_m1 = std::max(err_m1, std::fabs(static_cast<double>(got_m1[r]) - ref_a8[r]));
    }

    // Small-Batch Multi-Row Roofline GEMV: M=2, M=4 (+add_to_y + fused inv_rot128), M=8!
    double err_mr = 0.0;
    for (int mr : {2, 4, 8}) {
      const bool do_add = (mr == 4);
      if (do_add) {
        std::vector<float> h_b(static_cast<size_t>(mr) * kN, 0.25f);
        VX_FQ2_CK(cudaMemcpy(d_y, h_b.data(), h_b.size() * sizeof(float), cudaMemcpyHostToDevice));
      }
      launch_fitq2_packed_linear(ci, d_st, d_srow, d_sout, kUnit, kRotOut, kA8Blk,
                                 d_xi8, d_xsc, d_xsum, d_xwsum, nullptr,
                                 mr, kN, kK, kN, do_add, false, false, d_y, d_ytmp, nullptr);
      VX_FQ2_CK(cudaDeviceSynchronize());
      std::vector<float> got_mr(static_cast<size_t>(mr) * kN);
      VX_FQ2_CK(cudaMemcpy(got_mr.data(), d_y, got_mr.size() * sizeof(float), cudaMemcpyDeviceToHost));
      const double add_off = do_add ? 0.25 : 0.0;
      for (size_t i = 0; i < got_mr.size(); ++i) {
        err_mr = std::max(err_mr, std::fabs(static_cast<double>(got_mr[i]) - (ref_a8[i] + add_off)));
      }
    }

    // Prefill M=16 (HMMA sm_70 / IMMA sm_80+) AND M=77, M=128, M=141 (Strip-Unpack + cuBLAS FP16 / Hopper WGMMA!)
    double err_m16 = 0.0;
    double rel_pf = 0.0;
    for (int mr_pf : {16, 77, 128, kMaxR}) {
      const bool do_add_pf = (mr_pf != kMaxR);
      if (do_add_pf) {
        std::vector<float> h_bias(static_cast<size_t>(mr_pf) * kN, 0.5f);
        VX_FQ2_CK(cudaMemcpy(d_y, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice));
      }
      launch_fitq2_packed_linear(ci, d_st, d_srow, d_sout, kUnit, kRotOut, kA8Blk,
                                 d_xi8, d_xsc, d_xsum, d_xwsum, nullptr,
                                 mr_pf, kN, kK, kN, do_add_pf, false, false, d_y, d_ytmp, nullptr);
      VX_FQ2_CK(cudaDeviceSynchronize());
      std::vector<float> got_pf(static_cast<size_t>(mr_pf) * kN);
      VX_FQ2_CK(cudaMemcpy(got_pf.data(), d_y, got_pf.size() * sizeof(float), cudaMemcpyDeviceToHost));
      const double add_off = do_add_pf ? 0.5 : 0.0;
      double sq_err = 0.0;
      double sq_ref = 0.0;
      for (size_t i = 0; i < got_pf.size(); ++i) {
        const double rval = ref_a8[i] + add_off;
        const double diff = static_cast<double>(got_pf[i]) - rval;
        if (mr_pf == 16) err_m16 = std::max(err_m16, std::fabs(diff));
        sq_err += diff * diff;
        sq_ref += rval * rval;
      }
      if (mr_pf >= 65) {
        rel_pf = std::max(rel_pf, std::sqrt(sq_err / std::max(1e-12, sq_ref)));
      }
    }

    // Exact A16 M=1 (rot_out=128)
    launch_fitq2_packed_linear(ci, d_st, d_srow, d_sout, kUnit, kRotOut, kA8Blk,
                               nullptr, nullptr, nullptr, nullptr, d_xrot,
                               1, kN, kK, kN, false, /*exact=*/true, false, d_y, d_ytmp, nullptr);
    VX_FQ2_CK(cudaDeviceSynchronize());
    VX_FQ2_CK(cudaMemcpy(got_m1.data(), d_y, kN * sizeof(float), cudaMemcpyDeviceToHost));
    double err_a16 = 0.0;
    for (int r = 0; r < kN; ++r) {
      err_a16 = std::max(err_a16, std::fabs(static_cast<double>(got_m1[r]) - ref_a16[r]));
    }

    const bool ok = (err_m1 < 1e-3) && (err_mr < 1e-3) && (err_m16 < 1e-3) && (rel_pf < kPfRelL2Lim) && (err_a16 < 1e-3);
    if (!ok) ++fails;
    std::printf("  fitq2 %-6s (W=%2d, xor=%d): M=1 err=%.2e | M=2/4/8 err=%.2e | M=16 err=%.2e | M=77/128/141 rel_l2=%.2e | A16 err=%.2e [%s]\n",
                sp.name, sp.W, xor128 ? 1 : 0, err_m1, err_mr, err_m16, rel_pf, err_a16, ok ? "PASS" : "FAIL");
    cudaFree(d_st);
  }

  // 2a) Verify Strip-Unpack + cuBLAS FP16 Prefill with non-128 N=320 (rot_out=1) & multi-segment OutSeg4 (R=128, FQ5P5/FQ3)
  {
    constexpr int kSP_N = 320;  // 20 N-tiles (non-128 multiple!), split into 3 segments: 128 + 128 + 64
    constexpr int kSP_K = 512;
    constexpr int kSP_R = 128;
    constexpr int kSP_Blks = kSP_K / kA8Blk;
    std::vector<float> h_sr_sp(kSP_N);
    for (auto& v : h_sr_sp) v = dist_sr(rng);

    float *d_sr_sp = nullptr, *d_s0 = nullptr, *d_s1 = nullptr, *d_s2 = nullptr;
    VX_FQ2_CK(cudaMalloc(&d_sr_sp, h_sr_sp.size() * sizeof(float)));
    VX_FQ2_CK(cudaMalloc(&d_s0, static_cast<size_t>(kSP_R) * 128 * sizeof(float)));
    VX_FQ2_CK(cudaMalloc(&d_s1, static_cast<size_t>(kSP_R) * 128 * sizeof(float)));
    VX_FQ2_CK(cudaMalloc(&d_s2, static_cast<size_t>(kSP_R) * 64 * sizeof(float)));
    VX_FQ2_CK(cudaMemcpy(d_sr_sp, h_sr_sp.data(), h_sr_sp.size() * sizeof(float), cudaMemcpyHostToDevice));

    for (Fitq2Code pc : {Fitq2Code::FQ3, Fitq2Code::FQ5P5}) {
      const Fitq2CodeSpec sp = vx::fitq2::fitq2_code_spec_value(pc);
      const int NT_sp = kSP_N / 16;
      const int KT_sp = kSP_K / 16;
      std::vector<uint32_t> h_st(static_cast<size_t>(KT_sp) * NT_sp * sp.W);
      for (auto& w : h_st) w = rng();
      std::vector<uint8_t> h_q(static_cast<size_t>(kSP_N) * kSP_K);
      uint8_t tq[256];
      for (int kt = 0; kt < KT_sp; ++kt) {
        for (int nt = 0; nt < NT_sp; ++nt) {
          vx::fitq2::decode_ring(h_st.data() + (static_cast<size_t>(kt) * NT_sp + nt) * sp.W, 256, sp, tq);
          for (int lr = 0; lr < 16; ++lr) {
            std::memcpy(h_q.data() + static_cast<size_t>(nt * 16 + lr) * kSP_K + kt * 16, tq + lr * 16, 16);
          }
        }
      }
      const bool x128 = vx::fitq2::needs_xor_128(sp);
      const double ec = vx::fitq2::effective_centre_s8_f64(sp);
      std::vector<double> ref_sp(static_cast<size_t>(kSP_R) * kSP_N, 0.0);
      for (int m = 0; m < kSP_R; ++m) {
        for (int r = 0; r < kSP_N; ++r) {
          int32_t ba[kSP_Blks];
          for (int b = 0; b < kSP_Blks; ++b) {
            int32_t acc = 0;
            for (int i = 0; i < kA8Blk; ++i) {
              acc += static_cast<int32_t>(vx::fitq2::q_to_s8(h_q[static_cast<size_t>(r) * kSP_K + b * kA8Blk + i], x128)) *
                     static_cast<int32_t>(h_xi8_ref[static_cast<size_t>(m) * kSP_K + b * kA8Blk + i]);
            }
            ba[b] = acc;
          }
          ref_sp[static_cast<size_t>(m) * kSP_N + r] = static_cast<double>(
              vx::fitq2::factored_centre_epilogue_precomputed_f64_to_f32(
                  ba, h_xsc_ref.data() + static_cast<size_t>(m) * kSP_Blks,
                  h_xwsum_ref[m], kSP_Blks, h_sr_sp[r], kUnit, ec));
        }
      }

      uint32_t* d_st_sp = nullptr;
      VX_FQ2_CK(cudaMalloc(&d_st_sp, h_st.size() * sizeof(uint32_t)));
      VX_FQ2_CK(cudaMemcpy(d_st_sp, h_st.data(), h_st.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

      Fitq2OutSeg4 seg3{};
      seg3.y[0] = d_s0; seg3.end_row[0] = 128; seg3.ldy[0] = 128;
      seg3.y[1] = d_s1; seg3.end_row[1] = 256; seg3.ldy[1] = 128;
      seg3.y[2] = d_s2; seg3.end_row[2] = 320; seg3.ldy[2] = 64;
      seg3.nseg = 3;

      launch_fitq2_packed_linear_segs(static_cast<uint8_t>(pc), d_st_sp, d_sr_sp, nullptr, kUnit, 1, kA8Blk,
                                      d_xi8, d_xsc, d_xsum, d_xwsum, nullptr,
                                      kSP_R, kSP_N, kSP_K, seg3, false, false, false, nullptr);
      VX_FQ2_CK(cudaDeviceSynchronize());

      std::vector<float> g0(static_cast<size_t>(kSP_R) * 128);
      std::vector<float> g1(static_cast<size_t>(kSP_R) * 128);
      std::vector<float> g2(static_cast<size_t>(kSP_R) * 64);
      VX_FQ2_CK(cudaMemcpy(g0.data(), d_s0, g0.size() * sizeof(float), cudaMemcpyDeviceToHost));
      VX_FQ2_CK(cudaMemcpy(g1.data(), d_s1, g1.size() * sizeof(float), cudaMemcpyDeviceToHost));
      VX_FQ2_CK(cudaMemcpy(g2.data(), d_s2, g2.size() * sizeof(float), cudaMemcpyDeviceToHost));

      double sq_err = 0.0, sq_ref = 0.0;
      for (int m = 0; m < kSP_R; ++m) {
        for (int r = 0; r < kSP_N; ++r) {
          const float gv = (r < 128) ? g0[static_cast<size_t>(m) * 128 + r]
                         : (r < 256) ? g1[static_cast<size_t>(m) * 128 + (r - 128)]
                                     : g2[static_cast<size_t>(m) * 64 + (r - 256)];
          const double rv = ref_sp[static_cast<size_t>(m) * kSP_N + r];
          const double df = static_cast<double>(gv) - rv;
          sq_err += df * df;
          sq_ref += rv * rv;
        }
      }
      const double rel_l2 = std::sqrt(sq_err / std::max(1e-12, sq_ref));
      const bool ok_sp = (rel_l2 < kPfRelL2Lim);
      if (!ok_sp) ++fails;
      std::printf("  fitq2 %-6s StripPrefill OutSeg3(R=128,N=320,rot=1): rel_l2=%.2e [%s]\n",
                  sp.name, rel_l2, ok_sp ? "PASS" : "FAIL");
      cudaFree(d_st_sp);
    }
    cudaFree(d_sr_sp); cudaFree(d_s0); cudaFree(d_s1); cudaFree(d_s2);
  }

  // 2b) Verify Deterministic Split-K (K=2048 -> 16 A8 blocks, N=256 -> 2 CTAs -> SK=4!) + Fused Packed LM-Head Argmax (V=320 non-128!)
  {
    constexpr int kSK_N = 320;
    constexpr int kSK_K = 2048;
    constexpr int kSK_Blks = kSK_K / kA8Blk;
    constexpr int kSK_R = 4;
    std::vector<int8_t> h_xi(static_cast<size_t>(kSK_R) * kSK_K);
    std::vector<float> h_xs(static_cast<size_t>(kSK_R) * kSK_Blks);
    std::vector<int32_t> h_xsu(static_cast<size_t>(kSK_R) * kSK_Blks, 0);
    std::vector<float> h_xws(kSK_R, 0.0f);
    std::vector<float> h_sr(kSK_N);
    for (auto& v : h_sr) v = dist_sr(rng);
    for (int m = 0; m < kSK_R; ++m) {
      double ws = 0.0;
      for (int b = 0; b < kSK_Blks; ++b) {
        const float sc = 0.01f + 0.005f * static_cast<float>((m + b) & 7);
        h_xs[static_cast<size_t>(m) * kSK_Blks + b] = sc;
        int32_t bs = 0;
        for (int i = 0; i < kA8Blk; ++i) {
          const int8_t qv = static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127);
          h_xi[static_cast<size_t>(m) * kSK_K + b * kA8Blk + i] = qv;
          bs += static_cast<int32_t>(qv);
        }
        h_xsu[static_cast<size_t>(m) * kSK_Blks + b] = bs;
        ws += static_cast<double>(sc) * static_cast<double>(bs);
      }
      h_xws[m] = static_cast<float>(ws);
    }

    int8_t* d_xi_s = nullptr;
    float *d_xs_s = nullptr, *d_xws_s = nullptr, *d_sr_s = nullptr, *d_y_s = nullptr;
    float *d_bv_s = nullptr, *d_mv_s = nullptr;
    int32_t *d_xsu_s = nullptr, *d_bi_s = nullptr, *d_am_s = nullptr;
    VX_FQ2_CK(cudaMalloc(&d_xi_s, h_xi.size()));
    VX_FQ2_CK(cudaMalloc(&d_xs_s, h_xs.size() * sizeof(float)));
    VX_FQ2_CK(cudaMalloc(&d_xsu_s, h_xsu.size() * sizeof(int32_t)));
    VX_FQ2_CK(cudaMalloc(&d_xws_s, h_xws.size() * sizeof(float)));
    VX_FQ2_CK(cudaMalloc(&d_sr_s, h_sr.size() * sizeof(float)));
    VX_FQ2_CK(cudaMalloc(&d_y_s, static_cast<size_t>(kSK_R) * kSK_N * sizeof(float)));
    VX_FQ2_CK(cudaMalloc(&d_bv_s, kSK_R * 16 * sizeof(float)));
    VX_FQ2_CK(cudaMalloc(&d_bi_s, kSK_R * 16 * sizeof(int32_t)));
    VX_FQ2_CK(cudaMalloc(&d_am_s, kSK_R * sizeof(int32_t)));
    VX_FQ2_CK(cudaMalloc(&d_mv_s, kSK_R * sizeof(float)));
    VX_FQ2_CK(cudaMemcpy(d_xi_s, h_xi.data(), h_xi.size(), cudaMemcpyHostToDevice));
    VX_FQ2_CK(cudaMemcpy(d_xs_s, h_xs.data(), h_xs.size() * sizeof(float), cudaMemcpyHostToDevice));
    VX_FQ2_CK(cudaMemcpy(d_xsu_s, h_xsu.data(), h_xsu.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    VX_FQ2_CK(cudaMemcpy(d_xws_s, h_xws.data(), h_xws.size() * sizeof(float), cudaMemcpyHostToDevice));
    VX_FQ2_CK(cudaMemcpy(d_sr_s, h_sr.data(), h_sr.size() * sizeof(float), cudaMemcpyHostToDevice));

    for (Fitq2Code pc : {Fitq2Code::FQ3, Fitq2Code::FQ6}) {
      const Fitq2CodeSpec sp = vx::fitq2::fitq2_code_spec_value(pc);
      const int NT_s = kSK_N / 16;
      const int KT_s = kSK_K / 16;
      std::vector<uint32_t> h_st(static_cast<size_t>(KT_s) * NT_s * sp.W);
      for (auto& w : h_st) w = rng();
      std::vector<uint8_t> h_q(static_cast<size_t>(kSK_N) * kSK_K);
      uint8_t tq[256];
      for (int kt = 0; kt < KT_s; ++kt) {
        for (int nt = 0; nt < NT_s; ++nt) {
          vx::fitq2::decode_ring(h_st.data() + (static_cast<size_t>(kt) * NT_s + nt) * sp.W, 256, sp, tq);
          for (int lr = 0; lr < 16; ++lr) {
            std::memcpy(h_q.data() + static_cast<size_t>(nt * 16 + lr) * kSK_K + kt * 16, tq + lr * 16, 16);
          }
        }
      }
      const bool x128 = vx::fitq2::needs_xor_128(sp);
      const double ec = vx::fitq2::effective_centre_s8_f64(sp);
      std::vector<double> ref_y(static_cast<size_t>(kSK_R) * kSK_N, 0.0);
      int32_t ref_arg[kSK_R];
      double ref_mv[kSK_R];
      constexpr int kV0 = 1000;
      constexpr float kMult = 1.25f;
      constexpr float kCap = 30.0f;
      for (int m = 0; m < kSK_R; ++m) {
        ref_arg[m] = kV0;
        ref_mv[m] = -1e38;
        for (int r = 0; r < kSK_N; ++r) {
          int32_t ba[kSK_Blks];
          for (int b = 0; b < kSK_Blks; ++b) {
            int32_t a = 0;
            for (int i = 0; i < kA8Blk; ++i) {
              a += static_cast<int32_t>(vx::fitq2::q_to_s8(h_q[static_cast<size_t>(r) * kSK_K + b * kA8Blk + i], x128)) *
                   static_cast<int32_t>(h_xi[static_cast<size_t>(m) * kSK_K + b * kA8Blk + i]);
            }
            ba[b] = a;
          }
          const double v = static_cast<double>(vx::fitq2::factored_centre_epilogue_precomputed_f64_to_f32(
              ba, h_xs.data() + static_cast<size_t>(m) * kSK_Blks, h_xws[m], kSK_Blks, h_sr[r], kUnit, ec));
          ref_y[static_cast<size_t>(m) * kSK_N + r] = v;
          const double sv = static_cast<double>(kCap) * std::tanh(v * static_cast<double>(kMult) / static_cast<double>(kCap));
          if (sv > ref_mv[m]) { ref_mv[m] = sv; ref_arg[m] = kV0 + r; }
        }
      }

      uint32_t* d_st_s = nullptr;
      VX_FQ2_CK(cudaMalloc(&d_st_s, h_st.size() * sizeof(uint32_t)));
      VX_FQ2_CK(cudaMemcpy(d_st_s, h_st.data(), h_st.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

      // Split-K packed linear (R=4, N=320 non-128, K=2048)
      launch_fitq2_packed_linear(static_cast<uint8_t>(pc), d_st_s, d_sr_s, nullptr, kUnit, 1, kA8Blk,
                                 d_xi_s, d_xs_s, d_xsu_s, d_xws_s, nullptr,
                                 kSK_R, kSK_N, kSK_K, kSK_N, false, false, false, d_y_s, nullptr, nullptr);
      // Fused Packed LM-Head Argmax (R=4, V=320, v0=1000, mult=1.25, softcap=30.0)
      launch_fitq2_packed_lm_head_argmax(static_cast<uint8_t>(pc), d_st_s, d_sr_s, kUnit, kA8Blk,
                                         d_xi_s, d_xs_s, d_xsu_s, d_xws_s,
                                         kSK_R, kSK_N, kV0, kSK_K, kMult, kCap,
                                         d_bv_s, d_bi_s, d_am_s, d_mv_s, nullptr);
      VX_FQ2_CK(cudaDeviceSynchronize());

      std::vector<float> got_y(static_cast<size_t>(kSK_R) * kSK_N);
      int32_t got_arg[kSK_R];
      float got_mv[kSK_R];
      VX_FQ2_CK(cudaMemcpy(got_y.data(), d_y_s, got_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
      VX_FQ2_CK(cudaMemcpy(got_arg, d_am_s, sizeof(got_arg), cudaMemcpyDeviceToHost));
      VX_FQ2_CK(cudaMemcpy(got_mv, d_mv_s, sizeof(got_mv), cudaMemcpyDeviceToHost));
      double max_e = 0.0;
      for (size_t i = 0; i < got_y.size(); ++i) max_e = std::max(max_e, std::fabs(static_cast<double>(got_y[i]) - ref_y[i]));
      bool arg_ok = true;
      for (int m = 0; m < kSK_R; ++m) {
        if (got_arg[m] != ref_arg[m] || std::fabs(static_cast<double>(got_mv[m]) - ref_mv[m]) > 1e-3) arg_ok = false;
      }
      const bool ok_s = (max_e < 2e-3) && arg_ok;
      if (!ok_s) ++fails;
      std::printf("  fitq2 %-6s Split-K(K=2048,N=320,R=4) err=%.2e | PackedLM-Argmax(v0=1000,cap=30) [%s]\n",
                  sp.name, max_e, ok_s ? "PASS" : "FAIL");
      cudaFree(d_st_s);
    }
    cudaFree(d_xi_s); cudaFree(d_xs_s); cudaFree(d_xsu_s); cudaFree(d_xws_s);
    cudaFree(d_sr_s); cudaFree(d_y_s); cudaFree(d_bv_s); cudaFree(d_bi_s); cudaFree(d_am_s); cudaFree(d_mv_s);
  }

  // 2c) Verify Fused Activation/Norm Kernels: Multi-CTA GLU+rot128, rmsnorm+rot128, postnorm+res+rmsnorm+rot128, flash_combine+sigmoid+rot128!
  {
    constexpr int kFK = 4096;
    constexpr int kFB = kFK / 128;
    std::vector<float> h_a(kFK), h_b(kFK), h_nw1(kFK), h_nw2(kFK);
    for (int i = 0; i < kFK; ++i) {
      h_a[i] = dist_x(rng);
      h_b[i] = dist_x(rng);
      h_nw1[i] = 0.5f + dist_sr(rng);
      h_nw2[i] = 0.5f + dist_sr(rng);
    }
    std::vector<uint32_t> h_si(kFK / 32);
    for (auto& w : h_si) w = rng();

    float *d_a = nullptr, *d_b = nullptr, *d_nw1 = nullptr, *d_nw2 = nullptr, *d_sc = nullptr, *d_ws = nullptr;
    uint32_t* d_si = nullptr;
    int8_t* d_i8 = nullptr;
    int32_t* d_su = nullptr;
    VX_FQ2_CK(cudaMalloc(&d_a, kFK * sizeof(float)));
    VX_FQ2_CK(cudaMalloc(&d_b, kFK * sizeof(float)));
    VX_FQ2_CK(cudaMalloc(&d_nw1, kFK * sizeof(float)));
    VX_FQ2_CK(cudaMalloc(&d_nw2, kFK * sizeof(float)));
    VX_FQ2_CK(cudaMalloc(&d_si, h_si.size() * sizeof(uint32_t)));
    VX_FQ2_CK(cudaMalloc(&d_i8, kFK * sizeof(int8_t)));
    VX_FQ2_CK(cudaMalloc(&d_sc, kFB * sizeof(float)));
    VX_FQ2_CK(cudaMalloc(&d_su, kFB * sizeof(int32_t)));
    VX_FQ2_CK(cudaMalloc(&d_ws, sizeof(float)));
    VX_FQ2_CK(cudaMemcpy(d_a, h_a.data(), kFK * sizeof(float), cudaMemcpyHostToDevice));
    VX_FQ2_CK(cudaMemcpy(d_b, h_b.data(), kFK * sizeof(float), cudaMemcpyHostToDevice));
    VX_FQ2_CK(cudaMemcpy(d_nw1, h_nw1.data(), kFK * sizeof(float), cudaMemcpyHostToDevice));
    VX_FQ2_CK(cudaMemcpy(d_nw2, h_nw2.data(), kFK * sizeof(float), cudaMemcpyHostToDevice));
    VX_FQ2_CK(cudaMemcpy(d_si, h_si.data(), h_si.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    auto check_rot_a8_vs_ref = [&](const std::vector<double>& ref_in) -> bool {
      std::vector<double> rr = ref_in;
      for (int c = 0; c < kFK; ++c) {
        if ((h_si[c >> 5] >> (c & 31)) & 1u) rr[c] = -rr[c];
      }
      host_fwht_rows_f64(rr.data(), 1, kFK, 128);
      std::vector<float> rf(kFK);
      for (int c = 0; c < kFK; ++c) rf[c] = static_cast<float>(rr[c]);
      std::vector<int8_t> ri8(kFK);
      std::vector<float> rsc(kFB);
      std::vector<int32_t> rsu(kFB);
      vx::fitq2::quantize_a8_block128(rf.data(), kFK, ri8.data(), rsc.data(), rsu.data());
      const double rws = vx::fitq2::compute_weighted_sum_a_f64(rsc.data(), rsu.data(), kFB);
      std::vector<int8_t> gi8(kFK);
      std::vector<float> gsc(kFB);
      float gws = 0.0f;
      VX_FQ2_CK(cudaMemcpy(gi8.data(), d_i8, kFK, cudaMemcpyDeviceToHost));
      VX_FQ2_CK(cudaMemcpy(gsc.data(), d_sc, kFB * sizeof(float), cudaMemcpyDeviceToHost));
      VX_FQ2_CK(cudaMemcpy(&gws, d_ws, sizeof(float), cudaMemcpyDeviceToHost));
      int mq = 0;
      double msc = 0.0;
      for (int c = 0; c < kFK; ++c) mq = std::max(mq, std::abs(static_cast<int>(gi8[c]) - static_cast<int>(ri8[c])));
      for (int b = 0; b < kFB; ++b) msc = std::max(msc, std::fabs(static_cast<double>(gsc[b]) - static_cast<double>(rsc[b])));
      return (mq <= 1) && (msc < 1e-4) && (std::fabs(static_cast<double>(gws) - rws) < 2e-1);
    };

    // Multi-CTA SwiGLU + rot128 + A8 (K=4096 -> 32 blocks -> multi-CTA!)
    launch_fitq2_glu_rot_a8(d_a, d_b, d_si, 1, kFK, 128, 128, false, d_i8, d_sc, d_su, d_ws, nullptr, nullptr);
    VX_FQ2_CK(cudaDeviceSynchronize());
    std::vector<double> ref_glu(kFK);
    for (int c = 0; c < kFK; ++c) {
      const double g = h_a[c];
      ref_glu[c] = (g / (1.0 + std::exp(-g))) * static_cast<double>(h_b[c]);
    }
    const bool ok_glu = check_rot_a8_vs_ref(ref_glu);

    // Fused RMSNorm + rot128 + A8
    const bool ran_nr = launch_fitq2_rmsnorm_rot_a8(
        d_a, d_nw1, 1e-6f, false, d_si, 1, kFK, 128, 128, d_i8, d_sc, d_su, d_ws, nullptr, nullptr);
    VX_FQ2_CK(cudaDeviceSynchronize());
    double sq = 0.0;
    for (int c = 0; c < kFK; ++c) sq += static_cast<double>(h_a[c]) * static_cast<double>(h_a[c]);
    const double inv_r = 1.0 / std::sqrt(sq / kFK + 1e-6);
    std::vector<double> ref_nr(kFK);
    for (int c = 0; c < kFK; ++c) ref_nr[c] = static_cast<double>(h_a[c]) * inv_r * static_cast<double>(h_nw1[c]);
    const bool ok_nr = ran_nr && check_rot_a8_vs_ref(ref_nr);

    // Fused PostNorm + Res + Next RMSNorm + rot128 + A8
    const bool ran_pn = launch_fitq2_postnorm_res_rmsnorm_rot_a8(
        d_a, d_b, nullptr, d_nw1, nullptr, 1e-6f, d_nw2, 1e-6f, false,
        d_si, 1, kFK, 128, 128, d_i8, d_sc, d_su, d_ws, nullptr);
    VX_FQ2_CK(cudaDeviceSynchronize());
    double sqp = 0.0;
    for (int c = 0; c < kFK; ++c) sqp += static_cast<double>(h_b[c]) * static_cast<double>(h_b[c]);
    const double inv_p = 1.0 / std::sqrt(sqp / kFK + 1e-6);
    std::vector<double> ref_xnew(kFK);
    double sqx = 0.0;
    for (int c = 0; c < kFK; ++c) {
      ref_xnew[c] = static_cast<double>(h_a[c]) + static_cast<double>(h_b[c]) * inv_p * static_cast<double>(h_nw1[c]);
      sqx += ref_xnew[c] * ref_xnew[c];
    }
    const double inv_x = 1.0 / std::sqrt(sqx / kFK + 1e-6);
    std::vector<double> ref_pn(kFK);
    for (int c = 0; c < kFK; ++c) ref_pn[c] = ref_xnew[c] * inv_x * static_cast<double>(h_nw2[c]);
    const bool ok_pn = ran_pn && check_rot_a8_vs_ref(ref_pn);

    // Fused Sigmoid Gate + rot128 + A8
    VX_FQ2_CK(cudaMemcpy(d_a, h_a.data(), kFK * sizeof(float), cudaMemcpyHostToDevice));
    const bool ran_sg = launch_fitq2_sigmoid_gate_rot_a8(
        d_a, d_b, d_si, 1, kFK, 128, 128, d_i8, d_sc, d_su, d_ws, nullptr);
    VX_FQ2_CK(cudaDeviceSynchronize());
    std::vector<double> ref_sg(kFK);
    for (int c = 0; c < kFK; ++c) ref_sg[c] = static_cast<double>(h_a[c]) / (1.0 + std::exp(-static_cast<double>(h_b[c])));
    const bool ok_sg = ran_sg && check_rot_a8_vs_ref(ref_sg);

    // Fused Split-KV FlashAttention Combine (64 splits with sparse active splits!) + Sigmoid Gate + rot128 + A8
    constexpr int kSpN = 64;
    constexpr int kSpHeads = 32;
    constexpr int kSpD = 128;
    std::vector<float> h_po(static_cast<size_t>(kSpHeads) * kSpN * kSpD, 0.0f);
    std::vector<float> h_pm(static_cast<size_t>(kSpHeads) * kSpN, -1e30f);
    std::vector<float> h_pl(static_cast<size_t>(kSpHeads) * kSpN, 0.0f);
    std::vector<double> ref_fc(kFK, 0.0);
    for (int h = 0; h < kSpHeads; ++h) {
      const int act_splits[4] = {0, 3, 17, 63};
      double gmax = -1e30;
      for (int sp : act_splits) {
        const float pm = -1.0f + 0.5f * static_cast<float>((h + sp) & 7);
        const float pl = 0.5f + 0.25f * static_cast<float>((h * 3 + sp) & 3);
        h_pm[static_cast<size_t>(h) * kSpN + sp] = pm;
        h_pl[static_cast<size_t>(h) * kSpN + sp] = pl;
        if (pm > gmax) gmax = pm;
        for (int d = 0; d < kSpD; ++d) {
          h_po[(static_cast<size_t>(h) * kSpN + sp) * kSpD + d] = dist_x(rng);
        }
      }
      double gsum = 0.0;
      for (int sp : act_splits) {
        gsum += static_cast<double>(h_pl[static_cast<size_t>(h) * kSpN + sp]) *
                std::exp(static_cast<double>(h_pm[static_cast<size_t>(h) * kSpN + sp]) - gmax);
      }
      for (int d = 0; d < kSpD; ++d) {
        double acc = 0.0;
        for (int sp : act_splits) {
          const double w = std::exp(static_cast<double>(h_pm[static_cast<size_t>(h) * kSpN + sp]) - gmax) / gsum;
          acc += static_cast<double>(h_po[(static_cast<size_t>(h) * kSpN + sp) * kSpD + d]) * w;
        }
        const int c = h * kSpD + d;
        ref_fc[c] = acc / (1.0 + std::exp(-static_cast<double>(h_b[c])));
      }
    }
    float *d_po = nullptr, *d_pm = nullptr, *d_pl = nullptr;
    VX_FQ2_CK(cudaMalloc(&d_po, h_po.size() * sizeof(float)));
    VX_FQ2_CK(cudaMalloc(&d_pm, h_pm.size() * sizeof(float)));
    VX_FQ2_CK(cudaMalloc(&d_pl, h_pl.size() * sizeof(float)));
    VX_FQ2_CK(cudaMemcpy(d_po, h_po.data(), h_po.size() * sizeof(float), cudaMemcpyHostToDevice));
    VX_FQ2_CK(cudaMemcpy(d_pm, h_pm.data(), h_pm.size() * sizeof(float), cudaMemcpyHostToDevice));
    VX_FQ2_CK(cudaMemcpy(d_pl, h_pl.data(), h_pl.size() * sizeof(float), cudaMemcpyHostToDevice));
    const bool ran_fc = launch_fitq2_flash_combine_rot_a8(
        d_po, d_pm, d_pl, kSpN, kSpHeads, kSpD, d_b, d_si, 1, kFK, 128, 128,
        d_i8, d_sc, d_su, d_ws, nullptr);
    VX_FQ2_CK(cudaDeviceSynchronize());
    const bool ok_fc = ran_fc && check_rot_a8_vs_ref(ref_fc);
    cudaFree(d_po); cudaFree(d_pm); cudaFree(d_pl);

    const bool ok_fused = ok_glu && ok_nr && ok_pn && ok_sg && ok_fc;
    if (!ok_fused) ++fails;
    std::printf("  fitq2 fused act/norm (K=4096, rot=128): mcta_glu=%s rmsnorm=%s postnorm_res=%s sig_gate=%s flash_comb64=%s [%s]\n",
                ok_glu ? "ok" : "FAIL", ok_nr ? "ok" : "FAIL", ok_pn ? "ok" : "FAIL", ok_sg ? "ok" : "FAIL",
                ok_fc ? "ok" : "FAIL", ok_fused ? "PASS" : "FAIL");
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_nw1); cudaFree(d_nw2);
    cudaFree(d_si); cudaFree(d_i8); cudaFree(d_sc); cudaFree(d_su); cudaFree(d_ws);
  }

  // 3) Verify Plain8 (Decode M=1, Prefill M=16, Exact A16, and Fused LM-Head Argmax!)
  {
    std::vector<uint8_t> h_u8(static_cast<size_t>(kN) * kK);
    for (auto& b : h_u8) b = static_cast<uint8_t>(rng() & 0xFFu);
    std::vector<double> ref_p8(static_cast<size_t>(kMaxR) * kN, 0.0);
    for (int m = 0; m < kMaxR; ++m) {
      for (int r = 0; r < kN; ++r) {
        double acc = 0.0;
        for (int b = 0; b < kNBlks; ++b) {
          int32_t ba = 0;
          const int c0 = b * kA8Blk;
          for (int i = 0; i < kA8Blk; ++i) {
            const int8_t ws = static_cast<int8_t>(h_u8[static_cast<size_t>(r) * kK + c0 + i] ^ 0x80u);
            ba += static_cast<int32_t>(ws) * static_cast<int32_t>(h_xi8_ref[static_cast<size_t>(m) * kK + c0 + i]);
          }
          acc += static_cast<double>(h_xsc_ref[static_cast<size_t>(m) * kNBlks + b]) * static_cast<double>(ba);
        }
        ref_p8[static_cast<size_t>(m) * kN + r] = acc * static_cast<double>(h_srow[r]);
      }
    }
    int32_t ref_arg0 = 0;
    double ref_max0 = ref_p8[0];
    for (int r = 1; r < kN; ++r) {
      if (ref_p8[r] > ref_max0) { ref_max0 = ref_p8[r]; ref_arg0 = r; }
    }
    std::vector<double> ref_p8_rot = ref_p8;
    apply_inv_rot_out_f64(ref_p8_rot, kMaxR);

    uint8_t* d_u8 = nullptr;
    float *d_bv = nullptr, *d_mv = nullptr;
    int32_t *d_bi = nullptr, *d_am = nullptr;
    VX_FQ2_CK(cudaMalloc(&d_u8, h_u8.size()));
    VX_FQ2_CK(cudaMalloc(&d_bv, kMaxR * 16 * sizeof(float)));
    VX_FQ2_CK(cudaMalloc(&d_bi, kMaxR * 16 * sizeof(int32_t)));
    VX_FQ2_CK(cudaMalloc(&d_am, kMaxR * sizeof(int32_t)));
    VX_FQ2_CK(cudaMalloc(&d_mv, kMaxR * sizeof(float)));
    VX_FQ2_CK(cudaMemcpy(d_u8, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice));

    launch_fitq2_plain8_linear(d_u8, d_srow, d_sout, kRotOut, kA8Blk,
                               d_xi8, d_xsc, nullptr, 1, kN, kK, kN, false, false, false, d_y, d_ytmp, nullptr);
    VX_FQ2_CK(cudaDeviceSynchronize());
    std::vector<float> got1(kN);
    VX_FQ2_CK(cudaMemcpy(got1.data(), d_y, kN * sizeof(float), cudaMemcpyDeviceToHost));
    double e1 = 0.0;
    for (int r = 0; r < kN; ++r) e1 = std::max(e1, std::fabs(static_cast<double>(got1[r]) - ref_p8_rot[r]));

    launch_fitq2_plain8_linear(d_u8, d_srow, d_sout, kRotOut, kA8Blk,
                               d_xi8, d_xsc, nullptr, 16, kN, kK, kN, false, false, false, d_y, d_ytmp, nullptr);
    VX_FQ2_CK(cudaDeviceSynchronize());
    std::vector<float> got16(static_cast<size_t>(16) * kN);
    VX_FQ2_CK(cudaMemcpy(got16.data(), d_y, got16.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double e16 = 0.0;
    for (size_t i = 0; i < got16.size(); ++i) e16 = std::max(e16, std::fabs(static_cast<double>(got16[i]) - ref_p8_rot[i]));

    launch_fitq2_plain8_lm_head_argmax(d_u8, d_srow, kA8Blk, d_xi8, d_xsc, 1, kN, kK, d_bv, d_bi, d_am, d_mv, nullptr);
    VX_FQ2_CK(cudaDeviceSynchronize());
    int32_t got_arg = -1;
    float got_mv = 0.0f;
    VX_FQ2_CK(cudaMemcpy(&got_arg, d_am, sizeof(int32_t), cudaMemcpyDeviceToHost));
    VX_FQ2_CK(cudaMemcpy(&got_mv, d_mv, sizeof(float), cudaMemcpyDeviceToHost));

    // Verify Plain8 Strip-Unpack cuBLAS FP16 Tensor Core prefill (`R = 96, 141 >= 65`, fused rot128 + add_to_y & rot_out=1)
    // and deterministic dp4a fallback (`det_mode = true` at `R = 141`).
    auto calc_rel_l2 = [](const std::vector<float>& got, const std::vector<double>& ref, double scale) -> double {
      double sq_err = 0.0, sq_ref = 0.0;
      for (size_t i = 0; i < got.size(); ++i) {
        const double rv = ref[i] * scale;
        const double d = static_cast<double>(got[i]) - rv;
        sq_err += d * d;
        sq_ref += rv * rv;
      }
      return std::sqrt(sq_err / std::max(1e-12, sq_ref));
    };
    double rel_rot = 0.0, rel_add = 0.0, rel_nr = 0.0;
    for (int mr_pf : {96, kMaxR}) {
      const size_t n_el = static_cast<size_t>(mr_pf) * kN;
      std::vector<float> got_pf(n_el);
      // (a) Fused rot128, add_to_y=false
      launch_fitq2_plain8_linear(d_u8, d_srow, d_sout, kRotOut, kA8Blk,
                                 d_xi8, d_xsc, nullptr, mr_pf, kN, kK, kN, false, false, false, d_y, d_ytmp, nullptr);
      VX_FQ2_CK(cudaDeviceSynchronize());
      VX_FQ2_CK(cudaMemcpy(got_pf.data(), d_y, n_el * sizeof(float), cudaMemcpyDeviceToHost));
      rel_rot = std::max(rel_rot, calc_rel_l2(got_pf, ref_p8_rot, 1.0));
      // (b) Fused rot128, add_to_y=true (accumulates onto got_pf -> 2x ref_p8_rot)
      launch_fitq2_plain8_linear(d_u8, d_srow, d_sout, kRotOut, kA8Blk,
                                 d_xi8, d_xsc, nullptr, mr_pf, kN, kK, kN, true, false, false, d_y, d_ytmp, nullptr);
      VX_FQ2_CK(cudaDeviceSynchronize());
      VX_FQ2_CK(cudaMemcpy(got_pf.data(), d_y, n_el * sizeof(float), cudaMemcpyDeviceToHost));
      rel_add = std::max(rel_add, calc_rel_l2(got_pf, ref_p8_rot, 2.0));
      // (c) Unrotated (rot_out=1), add_to_y=false
      launch_fitq2_plain8_linear(d_u8, d_srow, nullptr, 1, kA8Blk,
                                 d_xi8, d_xsc, nullptr, mr_pf, kN, kK, kN, false, false, false, d_y, nullptr, nullptr);
      VX_FQ2_CK(cudaDeviceSynchronize());
      VX_FQ2_CK(cudaMemcpy(got_pf.data(), d_y, n_el * sizeof(float), cudaMemcpyDeviceToHost));
      rel_nr = std::max(rel_nr, calc_rel_l2(got_pf, ref_p8, 1.0));
    }
    // (d) Deterministic dp4a fallback at R=kMaxR (det_mode=true)
    launch_fitq2_plain8_linear(d_u8, d_srow, d_sout, kRotOut, kA8Blk,
                               d_xi8, d_xsc, nullptr, kMaxR, kN, kK, kN, false, false, true, d_y, d_ytmp, nullptr);
    VX_FQ2_CK(cudaDeviceSynchronize());
    std::vector<float> got_det(static_cast<size_t>(kMaxR) * kN);
    VX_FQ2_CK(cudaMemcpy(got_det.data(), d_y, got_det.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double e_det = 0.0;
    for (size_t i = 0; i < got_det.size(); ++i) e_det = std::max(e_det, std::fabs(static_cast<double>(got_det[i]) - ref_p8_rot[i]));

    const bool ok = (e1 < 1e-3) && (e16 < 1e-3) && (e_det < 1e-3) &&
                    (rel_rot < 2e-3) && (rel_add < 2e-3) && (rel_nr < 2e-3) &&
                    (got_arg == ref_arg0) && (std::fabs(got_mv - ref_max0) < 1e-3);
    if (!ok) ++fails;
    std::printf("  fitq2 plain8 (s8 xor): M=1 err=%.2e | M=16 err=%.2e | M=141 det=%.2e | M=96/141 TC rel_l2(rot=%.2e add=%.2e nr=%.2e) | argmax=%d/%d [%s]\n",
                e1, e16, e_det, rel_rot, rel_add, rel_nr, got_arg, ref_arg0, ok ? "PASS" : "FAIL");
    cudaFree(d_u8); cudaFree(d_bv); cudaFree(d_bi); cudaFree(d_am); cudaFree(d_mv);
  }

  // 4) Verify Lookup Decoders: `packedrow` (with short tail ring d = 320 = 256 + 64!) + `int8row`
  {
    constexpr int kRows = 16;
    constexpr int kDim = 320;  // 1 full 256-piece + 64-element tail ring!
    constexpr int kM = 4;
    const int32_t h_tids[kM] = {0, 5, 11, 15};
    std::vector<uint16_t> h_sc16(kRows);
    for (int r = 0; r < kRows; ++r) h_sc16[r] = host_f32_to_f16(0.05f + 0.01f * r);

    int32_t* d_tids = nullptr;
    uint16_t* d_sc16 = nullptr;
    float* d_out_lk = nullptr;
    VX_FQ2_CK(cudaMalloc(&d_tids, kM * sizeof(int32_t)));
    VX_FQ2_CK(cudaMalloc(&d_sc16, kRows * sizeof(uint16_t)));
    VX_FQ2_CK(cudaMalloc(&d_out_lk, static_cast<size_t>(kM) * kDim * sizeof(float)));
    VX_FQ2_CK(cudaMemcpy(d_tids, h_tids, kM * sizeof(int32_t), cudaMemcpyHostToDevice));
    VX_FQ2_CK(cudaMemcpy(d_sc16, h_sc16.data(), kRows * sizeof(uint16_t), cudaMemcpyHostToDevice));

    // 4a. int8row
    std::vector<uint8_t> h_iu8(static_cast<size_t>(kRows) * kDim);
    for (auto& b : h_iu8) b = static_cast<uint8_t>(rng() & 0xFFu);
    uint8_t* d_iu8 = nullptr;
    VX_FQ2_CK(cudaMalloc(&d_iu8, h_iu8.size()));
    VX_FQ2_CK(cudaMemcpy(d_iu8, h_iu8.data(), h_iu8.size(), cudaMemcpyHostToDevice));
    launch_fitq2_int8row_lookup(d_iu8, d_sc16, d_tids, kM, kDim, d_out_lk, 1.5f, nullptr);
    VX_FQ2_CK(cudaDeviceSynchronize());
    std::vector<float> got_i8r(static_cast<size_t>(kM) * kDim);
    VX_FQ2_CK(cudaMemcpy(got_i8r.data(), d_out_lk, got_i8r.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double err_i8r = 0.0;
    for (int m = 0; m < kM; ++m) {
      const int tok = h_tids[m];
      __half hh; std::memcpy(&hh, &h_sc16[tok], 2);
      const float sc = __half2float(hh) * 1.5f;
      for (int c = 0; c < kDim; ++c) {
        const double ref = (static_cast<double>(h_iu8[static_cast<size_t>(tok) * kDim + c]) - 128.0) * sc;
        err_i8r = std::max(err_i8r, std::fabs(static_cast<double>(got_i8r[static_cast<size_t>(m) * kDim + c]) - ref));
      }
    }
    const bool ok_i8r = (err_i8r < 1e-5);
    if (!ok_i8r) ++fails;
    std::printf("  fitq2 int8row lookup (M=%d d=%d): max_err=%.2e [%s]\n", kM, kDim, err_i8r, ok_i8r ? "PASS" : "FAIL");
    cudaFree(d_iu8);

    // 4b. packedrow (test fq0p75 V=16, fq1p5 V=8, fq4 V=4, fq6 V=4+4f with d=320 tail ring!)
    for (Fitq2Code pc : {Fitq2Code::FQ0P75, Fitq2Code::FQ1P5, Fitq2Code::FQ4, Fitq2Code::FQ6}) {
      const Fitq2CodeSpec sp = vx::fitq2::fitq2_code_spec_value(pc);
      const int rw = vx::fitq2::row_words(kDim, sp);
      std::vector<uint32_t> h_pw(static_cast<size_t>(kRows) * rw);
      for (auto& w : h_pw) w = rng();
      uint32_t* d_pw = nullptr;
      VX_FQ2_CK(cudaMalloc(&d_pw, h_pw.size() * sizeof(uint32_t)));
      VX_FQ2_CK(cudaMemcpy(d_pw, h_pw.data(), h_pw.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
      launch_fitq2_packedrow_lookup(static_cast<uint8_t>(pc), d_pw, d_sc16, kUnit, d_tids, kM, kDim,
                                    d_out_lk, 1.5f, nullptr);
      VX_FQ2_CK(cudaDeviceSynchronize());
      std::vector<float> got_pr(static_cast<size_t>(kM) * kDim);
      VX_FQ2_CK(cudaMemcpy(got_pr.data(), d_out_lk, got_pr.size() * sizeof(float), cudaMemcpyDeviceToHost));
      double err_pr = 0.0;
      std::vector<uint8_t> rq(kDim);
      for (int m = 0; m < kM; ++m) {
        const int tok = h_tids[m];
        const uint32_t* rptr = h_pw.data() + static_cast<size_t>(tok) * rw;
        vx::fitq2::decode_ring(rptr, 256, sp, rq.data());
        vx::fitq2::decode_ring(rptr + sp.W, kDim - 256, sp, rq.data() + 256);
        __half hh; std::memcpy(&hh, &h_sc16[tok], 2);
        const float sc = __half2float(hh) * kUnit * 1.5f;
        for (int c = 0; c < kDim; ++c) {
          const double ref = (static_cast<double>(rq[c]) - static_cast<double>(sp.centre)) * sc;
          err_pr = std::max(err_pr, std::fabs(static_cast<double>(got_pr[static_cast<size_t>(m) * kDim + c]) - ref));
        }
      }
      const bool ok_pr = (err_pr < 1e-5);
      if (!ok_pr) ++fails;
      std::printf("  fitq2 packedrow %-6s lookup (M=%d d=%d): max_err=%.2e [%s]\n",
                  sp.name, kM, kDim, err_pr, ok_pr ? "PASS" : "FAIL");
      cudaFree(d_pw);
    }
    cudaFree(d_tids); cudaFree(d_sc16); cudaFree(d_out_lk);
  }

  cudaFree(d_x); cudaFree(d_xrot); cudaFree(d_srow); cudaFree(d_sin); cudaFree(d_sout);
  cudaFree(d_xi8); cudaFree(d_xsc); cudaFree(d_xsum); cudaFree(d_xwsum);
  cudaFree(d_y); cudaFree(d_ytmp);
  return fails;
}

}  // namespace vx::dense_fitq2
