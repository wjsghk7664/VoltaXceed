#pragma once
// Lightweight SMEM-direct 4-step vectorized FITQ-128 weight decoder (GGUF types 58-63: FITQ_T2 .. FITQ_T5).
// Shared by decode/expert kernels (src/kern/fitq_kernels.cuh) and Volta S4 prefill TC hooks
// (src/arch/volta/arch_pf_gemm_hook.cuh) to avoid duplicating bit-unpacking logic or pulling extra __global__ symbols.

#include <cstdint>

#include "kern/kcommon.cuh"
#include "quant/fitq.h"

namespace vx::kern::fitq_k {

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
// Bit-identical to quant::fitq::Traits<FTYPE>::decode_step across all 6 formats.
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

}  // namespace vx::kern::fitq_k
