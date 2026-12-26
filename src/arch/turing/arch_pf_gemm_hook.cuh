// SPDX-License-Identifier: MIT
#pragma once
// src/arch/turing/arch_pf_gemm_hook.cuh
// TuringXceed (sm_75 TU102/TU104/TU106/TU116: Quadro RTX 8000/6000, Titan RTX, RTX 2080 Ti, T4)
// Native zero-shuffle S4 Prefill Tensor-Core GEMM hooks (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32):
//
//   1. Eliminates all ~150 Volta-to-Ampere fragment warp shuffles per 32-element group:
//      - B-fragments load directly from pf_x4 layout via single coalesced 128-byte LDG.E.32 per 8-token block (0 shuffles).
//      - A-fragments transpose through warp-private 0-bank-conflict sm_a_lo/sm_a_hi (sts.128 -> lds.32, 0 shuffles).
//      - D-accumulators stay in native m16n8k16 lane layout through scale fold and epilogue (0 shuffles).
//   2. T64 + Dynamic-NB (NB=1..4) MoE prefill across:
//      - All 6 FITQ-128 formats (T_FITQ_T2..T5) with pre-rotated xh/xl/xsum (pf_fitq_gather_x + pf_fitq_silu_mul_prep)
//        and register-saving SMEM-direct decode_4steps_smem<FTYPE>.
//      - All 15 non-min GGML MoE formats (Q8_0, Q6_K, Q5_0, IQ4_NL, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS,
//        IQ2_S, Q2_0, BF16, F16, MXFP4, NVFP4).
//   3. Dual-mode 64-row CTA (2 row-groups x 2 sub-warps):
//      - ntok <= 32: sk2 (Split-K=2 across sub-warps, zero __syncthreads() in K-loop, NB=1..4).
//      - 33..64: shared (2-stage cp.async.ca.4B double-buffering sharing staged weights across sub-warps = 2x less weight BW).
//   4. Runtime toggle: VX_PF_TURING_T64 (default 1 on sm_80+, 0 to fall back to generic pf_gemm_kernel for A/B).

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>

#include "gpu/arch_policy.cuh"
#include "kern/pf_gemm.cuh"

namespace vx::gpu {
bool pf_tpep_is_bucketed_ntiles(const int32_t* n_tiles);
bool pf_tpep_is_t64_ntiles(const int32_t* n_tiles);
}  // namespace vx::gpu

namespace vx::arch::turing_pf {
using namespace vx::kern;

namespace turing_pf_detail {

inline int pf_env_int(const char* name, int def_val) {
  const char* s = std::getenv(name);
  return (s && *s) ? std::atoi(s) : def_val;
}

inline bool pf_turing_t64_enabled() {
  static const bool on = (pf_env_int("VX_PF_TURING_T64", 1) != 0);
  return on;
}

// 2 row-groups x 4 NB x 2 row-halves x 4 floats x 32 lanes = 8192 bytes (reuses pf_wsm after K-loop in sk2 mode)
inline constexpr size_t kSk2RedBytes = static_cast<size_t>(2) * 4 * 2 * 4 * 32 * sizeof(float);

template <int FTYPE>
__host__ __device__ inline constexpr int pf_fitq_wstride() {
  return ((quant::fitq::Traits<FTYPE>::kBlockBytes + 7) / 4) | 1;
}

template <int FTYPE>
__host__ __device__ inline constexpr size_t pf_fitq_turing_dyn_smem() {
  // Single-buffered Turing sm_75 layout: 2 row-groups x 2 sub-warps x 32 rows x W_STRIDE (<= 11.8 KiB -> 3 CTAs/SM)
  constexpr size_t kWBytes = static_cast<size_t>(2) * 2 * 32 * pf_fitq_wstride<FTYPE>() * sizeof(uint32_t);
  return kWBytes > kSk2RedBytes ? kWBytes : kSk2RedBytes;
}

template <int T>
__host__ __device__ inline constexpr size_t pf_ggml_turing_dyn_smem() {
  return PfStage<T>::SMEM > kSk2RedBytes ? PfStage<T>::SMEM : kSk2RedBytes;
}

__device__ __forceinline__ void pf_turing_store_one(
    const PfGemmArgs& a, int row, int col, int ntok, float acc_val,
    const int (&s_o)[64], const float (&s_w)[64], const float (&s_s)[64]) {
  if (col >= ntok || row >= a.M) return;
  const float v = acc_val * s_s[col];
  const int orow = s_o[col];
  if (a.mode == PF_OUT_STORE) {
    a.y[static_cast<int64_t>(orow) * a.ldy + row] = epilogue(a.epi, v);
  } else {
    const float t = v * s_w[col];
    if (!(fabsf(t) < kPfFxLimit) && a.flags) atomicOr(a.flags, 1u);
    const long long f = __float2ll_rn(t * 68719476736.f);
    atomicAdd(a.yfx + static_cast<int64_t>(orow) * a.M + row, static_cast<unsigned long long>(f));
  }
}

// =================================================================================================
// 1. Native Zero-Shuffle Ampere FITQ-128 T64 / Dynamic-NB Prefill Kernel
// =================================================================================================

__device__ __forceinline__ float pf_fitq_smem_d(const uint32_t* sm_u32, int base_w, bool odd) {
  const uint32_t w0 = sm_u32[base_w];
  return f16f(odd ? (w0 >> 16) : (w0 & 0xFFFFu));
}

__device__ __forceinline__ uint32_t pf_fitq_smem_w(const uint32_t* sm_u32, int base_w, bool odd, int i) {
  const uint32_t w0 = sm_u32[base_w + i];
  const uint32_t w1 = sm_u32[base_w + i + 1];
  return __byte_perm(w0, w1, odd ? 0x7654u : 0x5432u);
}

__device__ __forceinline__ void pf_fitq_smem_w2(
    const uint32_t* sm_u32, int base_w, bool odd, int wi0, int wi1, uint32_t& c0, uint32_t& c1) {
  const uint32_t sel = odd ? 0x7654u : 0x5432u;
  const uint32_t a0 = sm_u32[base_w + wi0];
  const uint32_t a1 = sm_u32[base_w + wi0 + 1];
  const uint32_t b0 = (wi1 == wi0 + 1) ? a1 : sm_u32[base_w + wi1];
  const uint32_t b1 = sm_u32[base_w + wi1 + 1];
  c0 = __byte_perm(a0, a1, sel);
  c1 = __byte_perm(b0, b1, sel);
}

__device__ __forceinline__ void pf_fitq_smem_w3(
    const uint32_t* sm_u32, int base_w, bool odd, int wi0, int wi1, int wi2,
    uint32_t& c0, uint32_t& c1, uint32_t& c2) {
  const uint32_t sel = odd ? 0x7654u : 0x5432u;
  const uint32_t a0 = sm_u32[base_w + wi0];
  const uint32_t a1 = sm_u32[base_w + wi0 + 1];
  const uint32_t b0 = (wi1 == wi0 + 1) ? a1 : sm_u32[base_w + wi1];
  const uint32_t b1 = sm_u32[base_w + wi1 + 1];
  const uint32_t d0 = (wi2 == wi1 + 1) ? b1 : sm_u32[base_w + wi2];
  const uint32_t d1 = sm_u32[base_w + wi2 + 1];
  c0 = __byte_perm(a0, a1, sel);
  c1 = __byte_perm(b0, b1, sel);
  c2 = __byte_perm(d0, d1, sel);
}

template <int FTYPE>
__device__ __forceinline__ void pf_fitq_decode_4steps_smem(
    const uint32_t* sm_u32, int base_w, bool odd, int sub, uint32_t (&q)[4]) {
  using namespace quant::fitq;
  if constexpr (FTYPE == T_FITQ_T2) {
    uint32_t w_prev, w_cur;
    pf_fitq_smem_w2(sm_u32, base_w, odd, (sub + 7) & 7, sub, w_prev, w_cur);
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
    uint32_t c0, c1, c2;
    pf_fitq_smem_w3(sm_u32, base_w, odd, wi0, wi1, wi2, c0, c1, c2);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const int bit = bo0 + 10 * st;
      uint32_t x;
      if (bit < 32) x = __funnelshift_l(c1, c0, static_cast<unsigned>(bit));
      else if (bit == 32) x = c1;
      else x = __funnelshift_l(c2, c1, static_cast<unsigned>(bit - 32));
      const uint32_t r1 = x * k_syav(st);
      q[st] = (r1 & 0x87878787u) * 0x11u + r1;
    }
  } else if constexpr (FTYPE == T_FITQ_T3) {
    const int b_base = (sub == 0) ? 364 : (sub * 48 - 20);
    const int wi0 = b_base >> 5;
    const int wi1 = (wi0 + 1 == 12) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 12) ? 0 : (wi1 + 1);
    uint32_t c0, c1, c2;
    pf_fitq_smem_w3(sm_u32, base_w, odd, wi0, wi1, wi2, c0, c1, c2);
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
    uint32_t c0, c1, c2;
    pf_fitq_smem_w3(sm_u32, base_w, odd, wi0, wi1, wi2, c0, c1, c2);
    const uint32_t fw = pf_fitq_smem_w(sm_u32, base_w, odd, 6 + sub);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const int bit = bo0 + 6 * st;
      uint32_t x;
      if (bit < 32) x = __funnelshift_l(c1, c0, static_cast<unsigned>(bit));
      else if (bit == 32) x = c1;
      else x = __funnelshift_l(c2, c1, static_cast<unsigned>(bit - 32));
      x >>= 8;
      const uint32_t A = x * k_fitq0(st);
      const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
      const uint32_t fv = (fw >> (2 * st)) & 0x03030303u;
      q[st] = cv + (fv << 2);
    }
  } else if constexpr (FTYPE == T_FITQ_T4) {
    uint32_t w_prev, w_cur;
    pf_fitq_smem_w2(sm_u32, base_w, odd, (sub + 7) & 7, sub, w_prev, w_cur);
    const uint32_t fw = pf_fitq_smem_w(sm_u32, base_w, odd, 8 + sub);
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
    uint32_t w_prev, w_cur;
    pf_fitq_smem_w2(sm_u32, base_w, odd, (sub + 7) & 7, sub, w_prev, w_cur);
    const int wf0 = 8 + 3 * (sub >> 1);
    uint32_t f0, f1;
    pf_fitq_smem_w2(sm_u32, base_w, odd, wf0 + 0, wf0 + 1, f0, f1);
    uint32_t fv[4];
    if ((sub & 1) == 0) {
      fv[0] = f0 & 0x07070707u;
      fv[1] = (f0 >> 3) & 0x07070707u;
      fv[2] = f1 & 0x07070707u;
      fv[3] = (f1 >> 3) & 0x07070707u;
    } else {
      const uint32_t f2 = pf_fitq_smem_w(sm_u32, base_w, odd, wf0 + 2);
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

template <int BB>
__device__ __forceinline__ void pf_fitq_stage_row_blk_async_16l(
    const uint8_t* src, int wi, uint32_t* dst, uint8_t* odd_out, bool safe_head, bool safe_tail) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  const int lead = static_cast<int>(addr & 3u);
  const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
  const int total = lead + BB;
  const int nw_full = total >> 2;
  const bool has_tail = (total & 2) != 0;
  const int nw_words = nw_full + (has_tail ? 1 : 0);
  if (wi == 0) *odd_out = static_cast<uint8_t>(lead != 0);
  // Pure asynchronous cp.async.ca.4B across the full aligned span whenever the adjacent
  // 2 bytes lie inside the weight matrix slab; eliminates synchronous __ldg(u16) pipeline stalls
  // that previously serialized every single staged row of FITQ_T3 (50B) / FITQ_T3P5 (58B).
  const bool async_head = (lead == 0) || safe_head;
  const bool async_tail = !has_tail || safe_tail;
  if (async_head && async_tail) {
    if (wi < nw_words) vx::gpu::cp_async_ca_4B(dst + wi, s4 + wi);
    if constexpr ((BB + 2 + 3) / 4 > 16) {
      const int i2 = wi + 16;
      if (i2 < nw_words) vx::gpu::cp_async_ca_4B(dst + i2, s4 + i2);
    }
    return;
  }
  const int first_full = (lead != 0 && !safe_head) ? 1 : 0;
  const int last_async = (has_tail && !safe_tail) ? nw_full : nw_words;
  if (wi == 0) {
    if (lead != 0 && !safe_head) {
      dst[0] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(src))) << 16;
    }
    if (has_tail && !safe_tail) {
      dst[nw_full] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s4 + nw_full)));
    }
  }
  if (wi >= first_full && wi < last_async) {
    vx::gpu::cp_async_ca_4B(dst + wi, s4 + wi);
  }
  if constexpr ((BB + 2 + 3) / 4 > 16) {
    const int i2 = wi + 16;
    if (i2 < last_async) {
      vx::gpu::cp_async_ca_4B(dst + i2, s4 + i2);
    }
  }
}

template <int BB, int W_STRIDE>
__device__ __forceinline__ void pf_fitq_stage16_async(
    const uint8_t* wrow0, int blk, int B128, int wr0, int M, int64_t row_bytes, int nrows, int r_start, int lane,
    uint32_t* sw_buf, uint8_t* odd_buf) {
  const int sub_r = lane >> 4;  // 0..1 (2 rows in parallel per warp)
  const int wi = lane & 15;     // 0..15 (16 lanes/row = 64B coalesced)
#pragma unroll 1
  for (int pr = 0; pr < 8; ++pr) {
    const int r = r_start + pr * 2 + sub_r;
    const int rc = (r < nrows) ? r : 0;
    const uint8_t* src = wrow0 + static_cast<int64_t>(rc) * row_bytes + static_cast<int64_t>(blk) * BB;
    if (nrows > 0) {
      const int gr = wr0 + rc;
      const bool safe_head = (gr > 0) || (blk > 0);
      const bool safe_tail = (gr + 1 < M) || (blk + 1 < B128);
      pf_fitq_stage_row_blk_async_16l<BB>(src, wi, sw_buf + r * W_STRIDE, odd_buf + r, safe_head, safe_tail);
    } else if (wi == 0) {
      odd_buf[r] = 0u;
      sw_buf[r * W_STRIDE] = 0u;
    }
  }
}

template <int FTYPE, bool HILO, int NB>
__device__ __forceinline__ void pf_fitq_compute_blk_mma(
    const PfGemmArgs& a, int b, int B128, int wr0, int ntok, int t_base,
    const uint32_t* sw_cur, const uint8_t* odd_cur,
    uint32_t* sm_a_lo_w, uint32_t* sm_a_hi_w, float* sm_s_w,
    const int (&xr_col)[NB],
    const int (&s_x)[64], float (&acc)[NB][2][4]) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int W_STRIDE = pf_fitq_wstride<FTYPE>();
  constexpr uint32_t kBiasH2 =
      (static_cast<uint32_t>(Tr::kBiasHalfBits) << 16) | static_cast<uint32_t>(Tr::kBiasHalfBits);

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g_id = lane >> 2;
  const int t4 = lane & 3;
  const bool rv = (wr0 + lane) < a.M;
  (void)B128;
  (void)ntok;
  (void)t_base;
  (void)s_x;

  const uint32_t* w_dec = sw_cur + lane * W_STRIDE;
  const bool odd_dec = odd_cur[lane] != 0;
  sm_s_w[lane] = rv ? (pf_fitq_smem_d(w_dec, 0, odd_dec) * 16.0f) : 0.0f;

  float sub[NB][2][4];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb)
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
      for (int i = 0; i < 4; ++i) sub[nb][p][i] = 0.0f;

  const uint32_t* const xh_base = reinterpret_cast<const uint32_t*>(a.xh);
  const uint32_t* const xl_base = HILO ? reinterpret_cast<const uint32_t*>(a.xl) : nullptr;

#pragma unroll 1
  for (int st4 = 0; st4 < 8; ++st4) {
    uint32_t q[4];
    pf_fitq_decode_4steps_smem<FTYPE>(w_dec, 0, odd_dec, st4, q);
    uint32_t c0, c1, c2, c3, c4, c5, c6, c7;
    pf_bytes_h2(q[0], kBiasH2, c0, c1);
    pf_bytes_h2(q[1], kBiasH2, c2, c3);
    pf_bytes_h2(q[2], kBiasH2, c4, c5);
    pf_bytes_h2(q[3], kBiasH2, c6, c7);
    reinterpret_cast<uint4*>(sm_a_lo_w)[lane] = make_uint4(c0, c1, c2, c3);
    reinterpret_cast<uint4*>(sm_a_hi_w)[lane] = make_uint4(c4, c5, c6, c7);
    __syncwarp();

    const uint32_t a0_0 = sm_a_lo_w[lane];
    const uint32_t a1_0 = sm_a_lo_w[32 + lane];
    const uint32_t a2_0 = sm_a_hi_w[lane];
    const uint32_t a3_0 = sm_a_hi_w[32 + lane];
    const uint32_t a0_1 = sm_a_lo_w[64 + lane];
    const uint32_t a1_1 = sm_a_lo_w[96 + lane];
    const uint32_t a2_1 = sm_a_hi_w[64 + lane];
    const uint32_t a3_1 = sm_a_hi_w[96 + lane];

    const int64_t xoff = static_cast<int64_t>(512) * b + static_cast<int64_t>(64) * st4 + t4;
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      const int64_t off = 4 * pf_x4(xr_col[nb], a.K) + xoff;
      const uint32_t bh0 = __ldg(xh_base + off);
      const uint32_t bh1 = __ldg(xh_base + off + 32);
      vx::gpu::mma_m16n8k16_f32_f16(sub[nb][0][0], sub[nb][0][1], sub[nb][0][2], sub[nb][0][3],
                                    a0_0, a1_0, a2_0, a3_0, bh0, bh1);
      vx::gpu::mma_m16n8k16_f32_f16(sub[nb][1][0], sub[nb][1][1], sub[nb][1][2], sub[nb][1][3],
                                    a0_1, a1_1, a2_1, a3_1, bh0, bh1);
      if constexpr (HILO) {
        const uint32_t bl0 = __ldg(xl_base + off);
        const uint32_t bl1 = __ldg(xl_base + off + 32);
        vx::gpu::mma_m16n8k16_f32_f16(sub[nb][0][0], sub[nb][0][1], sub[nb][0][2], sub[nb][0][3],
                                      a0_0, a1_0, a2_0, a3_0, bl0, bl1);
        vx::gpu::mma_m16n8k16_f32_f16(sub[nb][1][0], sub[nb][1][1], sub[nb][1][2], sub[nb][1][3],
                                      a0_1, a1_1, a2_1, a3_1, bl0, bl1);
      }
    }
    __syncwarp();
  }

  const float sc0_lo = sm_s_w[g_id];
  const float sc0_hi = sm_s_w[g_id + 8];
  const float sc1_lo = sm_s_w[16 + g_id];
  const float sc1_hi = sm_s_w[24 + g_id];

#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    float xs0 = 0.0f, xs1 = 0.0f;
    if constexpr (Tr::kCentreRem != 0.0f) {
      const int c0 = t_base + 8 * nb + 2 * t4;
      const int c1 = c0 + 1;
      const int xr0 = (c0 < ntok) ? s_x[c0] : -1;
      const int xr1 = (c1 < ntok) ? s_x[c1] : -1;
      xs0 = (xr0 >= 0) ? __ldg(a.xsum + static_cast<int64_t>(xr0) * B128 + b) : 0.0f;
      xs1 = (xr1 >= 0) ? __ldg(a.xsum + static_cast<int64_t>(xr1) * B128 + b) : 0.0f;
    }
    auto fold = [&](int p, float sc_lo, float sc_hi) {
      float s00 = sub[nb][p][0], s01 = sub[nb][p][1], s10 = sub[nb][p][2], s11 = sub[nb][p][3];
      if constexpr (Tr::kCentreRem != 0.0f) {
        s00 = fmaf(-Tr::kCentreRem, xs0, s00);
        s01 = fmaf(-Tr::kCentreRem, xs1, s01);
        s10 = fmaf(-Tr::kCentreRem, xs0, s10);
        s11 = fmaf(-Tr::kCentreRem, xs1, s11);
      }
      acc[nb][p][0] = fmaf(sc_lo, s00, acc[nb][p][0]);
      acc[nb][p][1] = fmaf(sc_lo, s01, acc[nb][p][1]);
      acc[nb][p][2] = fmaf(sc_hi, s10, acc[nb][p][2]);
      acc[nb][p][3] = fmaf(sc_hi, s11, acc[nb][p][3]);
    };
    fold(0, sc0_lo, sc0_hi);
    fold(1, sc1_lo, sc1_hi);
  }
}

template <int FTYPE, bool HILO, int NB>
__device__ __forceinline__ void pf_fitq_turing_run_sk2(
    const PfGemmArgs& a, const uint8_t* wbase, uint32_t* pf_wsm,
    uint8_t (&sm_odd)[2][2][32], uint32_t* sm_a_lo_w, uint32_t* sm_a_hi_w, float* sm_s_w,
    int rg, int subw, int wr0, int ntok,
    const int (&s_x)[64], const int (&s_o)[64], const float (&s_w)[64], const float (&s_s)[64]) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int W_STRIDE = pf_fitq_wstride<FTYPE>();
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g_id = lane >> 2;
  const int t4 = lane & 3;

  int xr_col[NB];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int xr = s_x[8 * nb + g_id];
    xr_col[nb] = (xr >= 0) ? xr : s_x[0];
  }

  float acc[NB][2][4];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb)
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[nb][p][i] = 0.0f;

  const int B128 = a.K >> 7;
  const int nrows = (wr0 < a.M) ? min(32, a.M - wr0) : 0;
  const uint8_t* wrow0 = wbase + static_cast<int64_t>(wr0 < a.M ? wr0 : 0) * a.row_bytes;
  uint32_t* sw_cur = pf_wsm + (rg * 2 + subw) * 32 * W_STRIDE;

  // Single-buffered warp-private synchronous staging on Turing sm_75 (zero __syncthreads() in K-loop).
#pragma unroll 1
  for (int b = subw; b < B128; b += 2) {
    pf_fitq_stage16_async<BB, W_STRIDE>(wrow0, b, B128, wr0, a.M, a.row_bytes, nrows, 0, lane, sw_cur, sm_odd[rg][subw]);
    pf_fitq_stage16_async<BB, W_STRIDE>(wrow0, b, B128, wr0, a.M, a.row_bytes, nrows, 16, lane, sw_cur, sm_odd[rg][subw]);
    vx::gpu::cp_async_commit();
    vx::gpu::cp_async_wait<0>();
    __syncwarp();
    pf_fitq_compute_blk_mma<FTYPE, HILO, NB>(
        a, b, B128, wr0, ntok, 0, sw_cur, sm_odd[rg][subw], sm_a_lo_w, sm_a_hi_w, sm_s_w, xr_col, s_x, acc);
    __syncwarp();
  }

  __syncthreads();
  float* sm_red = reinterpret_cast<float*>(pf_wsm);
  if (subw == 1) {
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
      for (int p = 0; p < 2; ++p)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          sm_red[(((rg * 4 + nb) * 2 + p) * 4 + i) * 32 + lane] = acc[nb][p][i];
        }
  }
  __syncthreads();
  if (subw == 0) {
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      const int c0 = 8 * nb + 2 * t4;
      const int c1 = c0 + 1;
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r_lo = wr0 + 16 * p + g_id;
        const int r_hi = r_lo + 8;
        const float v0 = acc[nb][p][0] + sm_red[(((rg * 4 + nb) * 2 + p) * 4 + 0) * 32 + lane];
        const float v1 = acc[nb][p][1] + sm_red[(((rg * 4 + nb) * 2 + p) * 4 + 1) * 32 + lane];
        const float v2 = acc[nb][p][2] + sm_red[(((rg * 4 + nb) * 2 + p) * 4 + 2) * 32 + lane];
        const float v3 = acc[nb][p][3] + sm_red[(((rg * 4 + nb) * 2 + p) * 4 + 3) * 32 + lane];
        pf_turing_store_one(a, r_lo, c0, ntok, v0, s_o, s_w, s_s);
        pf_turing_store_one(a, r_lo, c1, ntok, v1, s_o, s_w, s_s);
        pf_turing_store_one(a, r_hi, c0, ntok, v2, s_o, s_w, s_s);
        pf_turing_store_one(a, r_hi, c1, ntok, v3, s_o, s_w, s_s);
      }
    }
  }
}

template <int FTYPE, bool HILO, int NB>
__device__ __forceinline__ void pf_fitq_turing_run_shared(
    const PfGemmArgs& a, const uint8_t* wbase, uint32_t* pf_wsm,
    uint8_t (&sm_odd)[2][2][32], uint32_t* sm_a_lo_w, uint32_t* sm_a_hi_w, float* sm_s_w,
    int rg, int subw, int wr0, int ntok,
    const int (&s_x)[64], const int (&s_o)[64], const float (&s_w)[64], const float (&s_s)[64]) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int W_STRIDE = pf_fitq_wstride<FTYPE>();
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g_id = lane >> 2;
  const int t4 = lane & 3;
  const int t_base = subw * (NB * 8);

  int xr_col[NB];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int idx = t_base + 8 * nb + g_id;
    const int xr = (idx < 64) ? s_x[idx] : -1;
    xr_col[nb] = (xr >= 0) ? xr : s_x[0];
  }

  float acc[NB][2][4];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb)
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[nb][p][i] = 0.0f;

  const int B128 = a.K >> 7;
  if (B128 <= 0) return;
  const int nrows = (wr0 < a.M) ? min(32, a.M - wr0) : 0;
  const uint8_t* wrow0 = wbase + static_cast<int64_t>(wr0 < a.M ? wr0 : 0) * a.row_bytes;

  // Single-buffered cooperative staging on Turing sm_75: subw=0 stages rows 0..15, subw=1 stages rows 16..31.
  // Row-group-scoped bar.sync (64 threads) decouples rg=0 from rg=1 across K iterations.
  uint32_t* sw_cur = pf_wsm + (rg * 2) * 32 * W_STRIDE;
  const int bar_id = rg + 1;

#pragma unroll 1
  for (int b = 0; b < B128; ++b) {
    pf_fitq_stage16_async<BB, W_STRIDE>(
        wrow0, b, B128, wr0, a.M, a.row_bytes, nrows, subw * 16, lane, sw_cur, sm_odd[rg][0]);
    vx::gpu::cp_async_commit();
    vx::gpu::cp_async_wait<0>();
    asm volatile("bar.sync %0, 64;" :: "r"(bar_id) : "memory");

    pf_fitq_compute_blk_mma<FTYPE, HILO, NB>(
        a, b, B128, wr0, ntok, t_base, sw_cur, sm_odd[rg][0], sm_a_lo_w, sm_a_hi_w, sm_s_w, xr_col, s_x, acc);
    asm volatile("bar.sync %0, 64;" :: "r"(bar_id) : "memory");
  }

#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int c0 = t_base + 8 * nb + 2 * t4;
    const int c1 = c0 + 1;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int r_lo = wr0 + 16 * p + g_id;
      const int r_hi = r_lo + 8;
      pf_turing_store_one(a, r_lo, c0, ntok, acc[nb][p][0], s_o, s_w, s_s);
      pf_turing_store_one(a, r_lo, c1, ntok, acc[nb][p][1], s_o, s_w, s_s);
      pf_turing_store_one(a, r_hi, c0, ntok, acc[nb][p][2], s_o, s_w, s_s);
      pf_turing_store_one(a, r_hi, c1, ntok, acc[nb][p][3], s_o, s_w, s_s);
    }
  }
}

template <int FTYPE, bool HILO>
__global__ void __launch_bounds__(kPfThreads, 3)
pf_gemm_fitq_turing_t64_kernel(const PfGemmArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  extern __shared__ __align__(16) uint32_t pf_wsm[];
  __shared__ int s_x[64], s_o[64];
  __shared__ float s_w[64], s_s[64];
  __shared__ uint8_t sm_odd[2][2][32];
  __shared__ __align__(16) uint32_t sm_a_lo[4][128];
  __shared__ __align__(16) uint32_t sm_a_hi[4][128];
  __shared__ float sm_s[4][32];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int rg = warp >> 1;
  const int subw = warp & 1;

  int ntok = 0;
  const uint8_t* wbase = nullptr;
  if (a.tiles) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= a.n_tiles[0]) return;
    const PfTile tl = a.tiles[tile_idx];
    if (tl.w == 0) {
      if (tid == 0 && a.flags) atomicOr(a.flags, 2u);
      return;
    }
    ntok = tl.n;
    if (ntok <= 0) return;
    wbase = reinterpret_cast<const uint8_t*>(tl.w) + a.w_off;
    if (tid < 64) {
      if (tid < ntok) {
        const int pos = tl.first + tid;
        const int cell = a.order[pos];
        s_x[tid] = a.pos_x ? pos : cell / a.x_div;
        s_o[tid] = a.pos_o ? pos : cell / a.o_div;
        s_w[tid] = a.wts ? a.wts[cell] : 1.0f;
        s_s[tid] = a.xs[s_x[tid]];
      } else {
        s_x[tid] = -1;
        s_o[tid] = -1;
        s_w[tid] = 0.0f;
        s_s[tid] = 0.0f;
      }
    }
  } else {
    const int t0 = static_cast<int>(blockIdx.y) * 64;
    ntok = min(64, a.n_tok - t0);
    if (ntok <= 0) return;
    wbase = a.w;
    if (tid < 64) {
      const int xr = (tid < ntok) ? (t0 + tid) : -1;
      s_x[tid] = xr;
      s_o[tid] = xr;
      s_w[tid] = 1.0f;
      s_s[tid] = (xr >= 0) ? a.xs[xr] : 0.0f;
    }
  }
  __syncthreads();

  const int wr0 = static_cast<int>(blockIdx.x) * 64 + rg * 32;
  const int n_nb = (ntok + 7) >> 3;
  // Collapse 6 branches -> 3 (sk2<2>, sk2<4>, shared<4>) to shrink SASS ~6x (450 KB -> ~75 KB, fits A100 L1 I-Cache).
  // Under HILO (reproducible / pf-kcheck batch-invariance), always use sequential-K shared<4> so K-reduction order
  // is bitwise identical across all ntok in [1, 64] (avoids sk2 vs shared 1-ULP split-K divergence).
  if constexpr (!HILO) {
    if (n_nb <= 2)
      pf_fitq_turing_run_sk2<FTYPE, HILO, 2>(a, wbase, pf_wsm, sm_odd, sm_a_lo[warp], sm_a_hi[warp], sm_s[warp], rg, subw, wr0, ntok, s_x, s_o, s_w, s_s);
    else if (n_nb <= 4)
      pf_fitq_turing_run_sk2<FTYPE, HILO, 4>(a, wbase, pf_wsm, sm_odd, sm_a_lo[warp], sm_a_hi[warp], sm_s[warp], rg, subw, wr0, ntok, s_x, s_o, s_w, s_s);
    else
      pf_fitq_turing_run_shared<FTYPE, HILO, 4>(a, wbase, pf_wsm, sm_odd, sm_a_lo[warp], sm_a_hi[warp], sm_s[warp], rg, subw, wr0, ntok, s_x, s_o, s_w, s_s);
  } else {
    pf_fitq_turing_run_shared<FTYPE, HILO, 4>(a, wbase, pf_wsm, sm_odd, sm_a_lo[warp], sm_a_hi[warp], sm_s[warp], rg, subw, wr0, ntok, s_x, s_o, s_w, s_s);
  }
#else
  (void)a;
#endif
}

// =================================================================================================
// 2. Native Zero-Shuffle Ampere GGML Dense + MoE T64 / Dynamic-NB Prefill Kernel (incl. K-quant MIN/MIN16)
// =================================================================================================

template <int T>
__device__ __forceinline__ void pf_ggml_stage_rows_async(
    const uint8_t* wrow0, int ch, int cb, int64_t row_bytes, int nrows, int r_start, int r_end, int lane,
    uint32_t* sw_buf) {
  using ST = PfStage<T>;
  constexpr int NI = (ST::NW0 + 31) / 32;
  const uint8_t* src0 = wrow0 + static_cast<int64_t>(ch) * ST::CB;
#pragma unroll 1
  for (int r0 = r_start; r0 < r_end; ++r0) {
    const uint8_t* src = src0 + static_cast<int64_t>(r0 < nrows ? r0 : 0) * row_bytes;
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(src) & ~uintptr_t(3));
    const int nw = (r0 < nrows) ? ((static_cast<int>(reinterpret_cast<uintptr_t>(src) & 3) + cb + 3) >> 2) : 0;
#pragma unroll
    for (int i = 0; i < NI; ++i) {
      const int wd = lane + 32 * i;
      if (wd < ST::NW0) {
        vx::gpu::cp_async_ca_4B_pred(sw_buf + r0 * ST::NWS + wd, s4 + wd, wd < nw);
      }
    }
  }
}

template <int T, bool HILO, int NB>
__device__ __forceinline__ void pf_ggml_compute_chunk_mma(
    const PfGemmArgs& a, int ch, int gn, int wr0, const uint8_t* wrow0,
    const uint32_t* sw_cur, const PfTab& tb,
    uint32_t* sm_a_lo_w, uint32_t* sm_a_hi_w, float* sm_s_w,
    const uint32_t* const (&xh_col)[NB], const uint32_t* const (&xl_col)[NB],
    int t_base, int ntok, const int (&s_x)[64],
    float (&acc)[NB][2][4]) {
  using ST = PfStage<T>;
  constexpr bool S16 = PfFmt<T>::split16;
  constexpr bool MIN = PfFmt<T>::has_min;
  constexpr bool MIN16 = PfFmt<T>::has_min16;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g_id = lane >> 2;
  const int t4 = lane & 3;
  const bool rv = (wr0 + lane) < a.M;
  (void)xl_col;
  (void)t_base;
  (void)ntok;
  (void)s_x;
  (void)t4;
  const int r_clamped = rv ? lane : 0;
  const uintptr_t my_src0 = reinterpret_cast<uintptr_t>(wrow0 + static_cast<int64_t>(r_clamped) * a.row_bytes);
  const uint8_t* mine0 = reinterpret_cast<const uint8_t*>(sw_cur + r_clamped * ST::NWS) +
                         ((my_src0 + static_cast<uintptr_t>(ch) * ST::CB) & 3);

#pragma unroll 1
  for (int gi = 0; gi < gn; ++gi) {
    const int g = ch * ST::CG + gi;
    uint32_t c[16];
    float s0 = 0.0f, s1 = 0.0f, mm = 0.0f, mm1 = 0.0f;
    pf_codes<T, PfMemS>(mine0 + (gi * 32 / Fmt<T>::BE) * Fmt<T>::BB, (gi * 32 % Fmt<T>::BE) / 32,
                        c, s0, s1, mm, mm1, tb);
    if (!rv) {
      s0 = 0.0f;
      s1 = 0.0f;
      mm = 0.0f;
      mm1 = 0.0f;
    }

    if constexpr (S16) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        sm_s_w[lane] = (hh == 0) ? s0 : s1;
        reinterpret_cast<uint4*>(sm_a_lo_w)[lane] = make_uint4(c[8 * hh + 0], c[8 * hh + 1], c[8 * hh + 2], c[8 * hh + 3]);
        reinterpret_cast<uint4*>(sm_a_hi_w)[lane] = make_uint4(c[8 * hh + 4], c[8 * hh + 5], c[8 * hh + 6], c[8 * hh + 7]);
        __syncwarp();

        const uint32_t a0_0 = sm_a_lo_w[lane];
        const uint32_t a1_0 = sm_a_lo_w[32 + lane];
        const uint32_t a2_0 = sm_a_hi_w[lane];
        const uint32_t a3_0 = sm_a_hi_w[32 + lane];
        const uint32_t a0_1 = sm_a_lo_w[64 + lane];
        const uint32_t a1_1 = sm_a_lo_w[96 + lane];
        const uint32_t a2_1 = sm_a_hi_w[64 + lane];
        const uint32_t a3_1 = sm_a_hi_w[96 + lane];
        const float sc0_lo = sm_s_w[g_id];
        const float sc0_hi = sm_s_w[g_id + 8];
        const float sc1_lo = sm_s_w[16 + g_id];
        const float sc1_hi = sm_s_w[24 + g_id];
        float m0_lo = 0.0f, m0_hi = 0.0f, m1_lo = 0.0f, m1_hi = 0.0f;
        if constexpr (MIN16) {
          __syncwarp();
          sm_s_w[lane] = (hh == 0) ? mm : mm1;
          __syncwarp();
          m0_lo = sm_s_w[g_id];
          m0_hi = sm_s_w[g_id + 8];
          m1_lo = sm_s_w[16 + g_id];
          m1_hi = sm_s_w[24 + g_id];
        }

        const int64_t xoff = static_cast<int64_t>(128) * g + static_cast<int64_t>(64) * hh;
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          float sub0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          float sub1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          const uint32_t bh0 = __ldg(xh_col[nb] + xoff);
          const uint32_t bh1 = __ldg(xh_col[nb] + xoff + 32);
          vx::gpu::mma_m16n8k16_f32_f16(sub0[0], sub0[1], sub0[2], sub0[3], a0_0, a1_0, a2_0, a3_0, bh0, bh1);
          vx::gpu::mma_m16n8k16_f32_f16(sub1[0], sub1[1], sub1[2], sub1[3], a0_1, a1_1, a2_1, a3_1, bh0, bh1);
          uint32_t bl0 = 0u, bl1 = 0u;
          if constexpr (HILO) {
            bl0 = __ldg(xl_col[nb] + xoff);
            bl1 = __ldg(xl_col[nb] + xoff + 32);
            vx::gpu::mma_m16n8k16_f32_f16(sub0[0], sub0[1], sub0[2], sub0[3], a0_0, a1_0, a2_0, a3_0, bl0, bl1);
            vx::gpu::mma_m16n8k16_f32_f16(sub1[0], sub1[1], sub1[2], sub1[3], a0_1, a1_1, a2_1, a3_1, bl0, bl1);
          }
          acc[nb][0][0] = fmaf(sc0_lo, sub0[0], acc[nb][0][0]);
          acc[nb][0][1] = fmaf(sc0_lo, sub0[1], acc[nb][0][1]);
          acc[nb][0][2] = fmaf(sc0_hi, sub0[2], acc[nb][0][2]);
          acc[nb][0][3] = fmaf(sc0_hi, sub0[3], acc[nb][0][3]);
          acc[nb][1][0] = fmaf(sc1_lo, sub1[0], acc[nb][1][0]);
          acc[nb][1][1] = fmaf(sc1_lo, sub1[1], acc[nb][1][1]);
          acc[nb][1][2] = fmaf(sc1_hi, sub1[2], acc[nb][1][2]);
          acc[nb][1][3] = fmaf(sc1_hi, sub1[3], acc[nb][1][3]);
          if constexpr (MIN16) {
            constexpr uint32_t kOnesH2 = 0x3c003c00u;
            float ms[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            vx::gpu::mma_m16n8k16_f32_f16(ms[0], ms[1], ms[2], ms[3], kOnesH2, kOnesH2, kOnesH2, kOnesH2, bh0, bh1);
            if constexpr (HILO) {
              vx::gpu::mma_m16n8k16_f32_f16(ms[0], ms[1], ms[2], ms[3], kOnesH2, kOnesH2, kOnesH2, kOnesH2, bl0, bl1);
            }
            acc[nb][0][0] = fmaf(-m0_lo, ms[0], acc[nb][0][0]);
            acc[nb][0][1] = fmaf(-m0_lo, ms[1], acc[nb][0][1]);
            acc[nb][0][2] = fmaf(-m0_hi, ms[2], acc[nb][0][2]);
            acc[nb][0][3] = fmaf(-m0_hi, ms[3], acc[nb][0][3]);
            acc[nb][1][0] = fmaf(-m1_lo, ms[0], acc[nb][1][0]);
            acc[nb][1][1] = fmaf(-m1_lo, ms[1], acc[nb][1][1]);
            acc[nb][1][2] = fmaf(-m1_hi, ms[2], acc[nb][1][2]);
            acc[nb][1][3] = fmaf(-m1_hi, ms[3], acc[nb][1][3]);
          }
        }
        __syncwarp();
      }
    } else {
      sm_s_w[lane] = s0;
      float sub[NB][2][4];
#pragma unroll
      for (int nb = 0; nb < NB; ++nb)
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
          for (int i = 0; i < 4; ++i) sub[nb][p][i] = 0.0f;

#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        reinterpret_cast<uint4*>(sm_a_lo_w)[lane] = make_uint4(c[8 * hh + 0], c[8 * hh + 1], c[8 * hh + 2], c[8 * hh + 3]);
        reinterpret_cast<uint4*>(sm_a_hi_w)[lane] = make_uint4(c[8 * hh + 4], c[8 * hh + 5], c[8 * hh + 6], c[8 * hh + 7]);
        __syncwarp();

        const uint32_t a0_0 = sm_a_lo_w[lane];
        const uint32_t a1_0 = sm_a_lo_w[32 + lane];
        const uint32_t a2_0 = sm_a_hi_w[lane];
        const uint32_t a3_0 = sm_a_hi_w[32 + lane];
        const uint32_t a0_1 = sm_a_lo_w[64 + lane];
        const uint32_t a1_1 = sm_a_lo_w[96 + lane];
        const uint32_t a2_1 = sm_a_hi_w[64 + lane];
        const uint32_t a3_1 = sm_a_hi_w[96 + lane];

        const int64_t xoff = static_cast<int64_t>(128) * g + static_cast<int64_t>(64) * hh;
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          const uint32_t bh0 = __ldg(xh_col[nb] + xoff);
          const uint32_t bh1 = __ldg(xh_col[nb] + xoff + 32);
          vx::gpu::mma_m16n8k16_f32_f16(sub[nb][0][0], sub[nb][0][1], sub[nb][0][2], sub[nb][0][3],
                                        a0_0, a1_0, a2_0, a3_0, bh0, bh1);
          vx::gpu::mma_m16n8k16_f32_f16(sub[nb][1][0], sub[nb][1][1], sub[nb][1][2], sub[nb][1][3],
                                        a0_1, a1_1, a2_1, a3_1, bh0, bh1);
          if constexpr (HILO) {
            const uint32_t bl0 = __ldg(xl_col[nb] + xoff);
            const uint32_t bl1 = __ldg(xl_col[nb] + xoff + 32);
            vx::gpu::mma_m16n8k16_f32_f16(sub[nb][0][0], sub[nb][0][1], sub[nb][0][2], sub[nb][0][3],
                                          a0_0, a1_0, a2_0, a3_0, bl0, bl1);
            vx::gpu::mma_m16n8k16_f32_f16(sub[nb][1][0], sub[nb][1][1], sub[nb][1][2], sub[nb][1][3],
                                          a0_1, a1_1, a2_1, a3_1, bl0, bl1);
          }
        }
        __syncwarp();
      }
      const float sc0_lo = sm_s_w[g_id];
      const float sc0_hi = sm_s_w[g_id + 8];
      const float sc1_lo = sm_s_w[16 + g_id];
      const float sc1_hi = sm_s_w[24 + g_id];
#pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        acc[nb][0][0] = fmaf(sc0_lo, sub[nb][0][0], acc[nb][0][0]);
        acc[nb][0][1] = fmaf(sc0_lo, sub[nb][0][1], acc[nb][0][1]);
        acc[nb][0][2] = fmaf(sc0_hi, sub[nb][0][2], acc[nb][0][2]);
        acc[nb][0][3] = fmaf(sc0_hi, sub[nb][0][3], acc[nb][0][3]);
        acc[nb][1][0] = fmaf(sc1_lo, sub[nb][1][0], acc[nb][1][0]);
        acc[nb][1][1] = fmaf(sc1_lo, sub[nb][1][1], acc[nb][1][1]);
        acc[nb][1][2] = fmaf(sc1_hi, sub[nb][1][2], acc[nb][1][2]);
        acc[nb][1][3] = fmaf(sc1_hi, sub[nb][1][3], acc[nb][1][3]);
      }
      if constexpr (MIN) {
        __syncwarp();
        sm_s_w[lane] = mm;
        __syncwarp();
        const float m0_lo = sm_s_w[g_id];
        const float m0_hi = sm_s_w[g_id + 8];
        const float m1_lo = sm_s_w[16 + g_id];
        const float m1_hi = sm_s_w[24 + g_id];
        const int G_tot = a.K >> 5;
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          const int c0 = t_base + 8 * nb + 2 * t4;
          const int c1 = c0 + 1;
          const int xr0 = (c0 < ntok) ? s_x[c0] : -1;
          const int xr1 = (c1 < ntok) ? s_x[c1] : -1;
          const float xsm0 = (xr0 >= 0) ? __ldg(a.xsum + static_cast<int64_t>(xr0) * G_tot + g) : 0.0f;
          const float xsm1 = (xr1 >= 0) ? __ldg(a.xsum + static_cast<int64_t>(xr1) * G_tot + g) : 0.0f;
          acc[nb][0][0] = fmaf(-m0_lo, xsm0, acc[nb][0][0]);
          acc[nb][0][1] = fmaf(-m0_lo, xsm1, acc[nb][0][1]);
          acc[nb][0][2] = fmaf(-m0_hi, xsm0, acc[nb][0][2]);
          acc[nb][0][3] = fmaf(-m0_hi, xsm1, acc[nb][0][3]);
          acc[nb][1][0] = fmaf(-m1_lo, xsm0, acc[nb][1][0]);
          acc[nb][1][1] = fmaf(-m1_lo, xsm1, acc[nb][1][1]);
          acc[nb][1][2] = fmaf(-m1_hi, xsm0, acc[nb][1][2]);
          acc[nb][1][3] = fmaf(-m1_hi, xsm1, acc[nb][1][3]);
        }
        __syncwarp();
      }
    }
  }
}

template <int T, bool HILO, int NB>
__device__ __forceinline__ void pf_ggml_turing_run_sk2(
    const PfGemmArgs& a, const uint8_t* wbase, uint32_t* pf_wsm, const PfTab& tb,
    uint32_t* sm_a_lo_w, uint32_t* sm_a_hi_w, float* sm_s_w,
    int rg, int subw, int wr0, int ntok,
    const int (&s_x)[64], const int (&s_o)[64], const float (&s_w)[64], const float (&s_s)[64]) {
  using ST = PfStage<T>;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g_id = lane >> 2;
  const int t4 = lane & 3;

  const uint32_t* xh_col[NB];
  const uint32_t* xl_col[NB];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int xr = s_x[8 * nb + g_id];
    const int64_t off4 = 4 * pf_x4(xr >= 0 ? xr : s_x[0], a.K) + t4;
    xh_col[nb] = reinterpret_cast<const uint32_t*>(a.xh) + off4;
    xl_col[nb] = HILO ? (reinterpret_cast<const uint32_t*>(a.xl) + off4) : nullptr;
  }

  float acc[NB][2][4];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb)
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[nb][p][i] = 0.0f;

  const int G = a.K / 32;
  const int NC = (G + ST::CG - 1) / ST::CG;
  const int nrows = (wr0 < a.M) ? min(32, a.M - wr0) : 0;
  const uint8_t* wrow0 = wbase + static_cast<int64_t>(wr0 < a.M ? wr0 : 0) * a.row_bytes;
  uint32_t* sw_cur = pf_wsm + (rg * 2 + subw) * 32 * ST::NWS;

#pragma unroll 1
  for (int ch = subw; ch < NC; ch += 2) {
    const int gn = min(ST::CG, G - ch * ST::CG);
    const int cb = (gn * 32 / Fmt<T>::BE) * Fmt<T>::BB;
    pf_ggml_stage_rows_async<T>(wrow0, ch, cb, a.row_bytes, nrows, 0, 32, lane, sw_cur);
    vx::gpu::cp_async_commit();
    vx::gpu::cp_async_wait<0>();
    __syncwarp();
    pf_ggml_compute_chunk_mma<T, HILO, NB>(
        a, ch, gn, wr0, wrow0, sw_cur, tb, sm_a_lo_w, sm_a_hi_w, sm_s_w, xh_col, xl_col, 0, ntok, s_x, acc);
    __syncwarp();
  }

  __syncthreads();
  float* sm_red = reinterpret_cast<float*>(pf_wsm);
  if (subw == 1) {
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
      for (int p = 0; p < 2; ++p)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          sm_red[(((rg * 4 + nb) * 2 + p) * 4 + i) * 32 + lane] = acc[nb][p][i];
        }
  }
  __syncthreads();
  if (subw == 0) {
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      const int c0 = 8 * nb + 2 * t4;
      const int c1 = c0 + 1;
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r_lo = wr0 + 16 * p + g_id;
        const int r_hi = r_lo + 8;
        const float v0 = acc[nb][p][0] + sm_red[(((rg * 4 + nb) * 2 + p) * 4 + 0) * 32 + lane];
        const float v1 = acc[nb][p][1] + sm_red[(((rg * 4 + nb) * 2 + p) * 4 + 1) * 32 + lane];
        const float v2 = acc[nb][p][2] + sm_red[(((rg * 4 + nb) * 2 + p) * 4 + 2) * 32 + lane];
        const float v3 = acc[nb][p][3] + sm_red[(((rg * 4 + nb) * 2 + p) * 4 + 3) * 32 + lane];
        pf_turing_store_one(a, r_lo, c0, ntok, v0, s_o, s_w, s_s);
        pf_turing_store_one(a, r_lo, c1, ntok, v1, s_o, s_w, s_s);
        pf_turing_store_one(a, r_hi, c0, ntok, v2, s_o, s_w, s_s);
        pf_turing_store_one(a, r_hi, c1, ntok, v3, s_o, s_w, s_s);
      }
    }
  }
}

template <int T, bool HILO, int NB>
__device__ __forceinline__ void pf_ggml_turing_run_shared(
    const PfGemmArgs& a, const uint8_t* wbase, uint32_t* pf_wsm, const PfTab& tb,
    uint32_t* sm_a_lo_w, uint32_t* sm_a_hi_w, float* sm_s_w,
    int rg, int subw, int wr0, int ntok,
    const int (&s_x)[64], const int (&s_o)[64], const float (&s_w)[64], const float (&s_s)[64]) {
  using ST = PfStage<T>;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g_id = lane >> 2;
  const int t4 = lane & 3;
  const int t_base = subw * (NB * 8);

  const uint32_t* xh_col[NB];
  const uint32_t* xl_col[NB];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int idx = t_base + 8 * nb + g_id;
    const int xr = (idx < 64) ? s_x[idx] : -1;
    const int64_t off4 = 4 * pf_x4(xr >= 0 ? xr : s_x[0], a.K) + t4;
    xh_col[nb] = reinterpret_cast<const uint32_t*>(a.xh) + off4;
    xl_col[nb] = HILO ? (reinterpret_cast<const uint32_t*>(a.xl) + off4) : nullptr;
  }

  float acc[NB][2][4];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb)
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[nb][p][i] = 0.0f;

  const int G = a.K / 32;
  const int NC = (G + ST::CG - 1) / ST::CG;
  if (NC <= 0) return;
  const int nrows = (wr0 < a.M) ? min(32, a.M - wr0) : 0;
  const uint8_t* wrow0 = wbase + static_cast<int64_t>(wr0 < a.M ? wr0 : 0) * a.row_bytes;

  uint32_t* sw_cur = pf_wsm + (rg * 2) * 32 * ST::NWS;
#pragma unroll 1
  for (int ch = 0; ch < NC; ++ch) {
    const int gn = min(ST::CG, G - ch * ST::CG);
    const int cb = (gn * 32 / Fmt<T>::BE) * Fmt<T>::BB;
    pf_ggml_stage_rows_async<T>(
        wrow0, ch, cb, a.row_bytes, nrows, subw * 16, subw * 16 + 16, lane, sw_cur);
    vx::gpu::cp_async_commit();
    vx::gpu::cp_async_wait<0>();
    __syncthreads();

    pf_ggml_compute_chunk_mma<T, HILO, NB>(
        a, ch, gn, wr0, wrow0, sw_cur, tb, sm_a_lo_w, sm_a_hi_w, sm_s_w, xh_col, xl_col, t_base, ntok, s_x, acc);
    __syncthreads();
  }

#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int c0 = t_base + 8 * nb + 2 * t4;
    const int c1 = c0 + 1;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int r_lo = wr0 + 16 * p + g_id;
      const int r_hi = r_lo + 8;
      pf_turing_store_one(a, r_lo, c0, ntok, acc[nb][p][0], s_o, s_w, s_s);
      pf_turing_store_one(a, r_lo, c1, ntok, acc[nb][p][1], s_o, s_w, s_s);
      pf_turing_store_one(a, r_hi, c0, ntok, acc[nb][p][2], s_o, s_w, s_s);
      pf_turing_store_one(a, r_hi, c1, ntok, acc[nb][p][3], s_o, s_w, s_s);
    }
  }
}

template <int T, bool HILO>
__global__ void __launch_bounds__(kPfThreads, (HILO || T == T_Q2_K || T == T_Q3_K || T == T_Q4_K || T == T_Q5_K) ? 2 : 3)
pf_gemm_ggml_turing_t64_kernel(const PfGemmArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  using ST = PfStage<T>;
  extern __shared__ __align__(16) uint32_t pf_wsm[];
  __shared__ int s_x[64], s_o[64];
  __shared__ float s_w[64], s_s[64];
  __shared__ __align__(16) uint32_t sm_a_lo[4][128];
  __shared__ __align__(16) uint32_t sm_a_hi[4][128];
  __shared__ float sm_s[4][32];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int rg = warp >> 1;
  const int subw = warp & 1;

  int ntok = 0;
  const uint8_t* wbase = nullptr;
  if (a.tiles) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= a.n_tiles[0]) return;
    const PfTile tl = a.tiles[tile_idx];
    if (tl.w == 0) {
      if (tid == 0 && a.flags) atomicOr(a.flags, 2u);
      return;
    }
    ntok = tl.n;
    if (ntok <= 0) return;
    wbase = reinterpret_cast<const uint8_t*>(tl.w) + a.w_off;
    if (tid < 64) {
      if (tid < ntok) {
        const int pos = tl.first + tid;
        const int cell = a.order[pos];
        s_x[tid] = a.pos_x ? pos : cell / a.x_div;
        s_o[tid] = a.pos_o ? pos : cell / a.o_div;
        s_w[tid] = a.wts ? a.wts[cell] : 1.0f;
        s_s[tid] = a.xs[s_x[tid]];
      } else {
        s_x[tid] = -1;
        s_o[tid] = -1;
        s_w[tid] = 0.0f;
        s_s[tid] = 0.0f;
      }
    }
  } else {
    const int t0 = static_cast<int>(blockIdx.y) * 64;
    ntok = min(64, a.n_tok - t0);
    if (ntok <= 0) return;
    wbase = a.w;
    if (tid < 64) {
      const int xr = (tid < ntok) ? (t0 + tid) : -1;
      s_x[tid] = xr;
      s_o[tid] = xr;
      s_w[tid] = 1.0f;
      s_s[tid] = (xr >= 0) ? a.xs[xr] : 0.0f;
    }
  }

  PfTab tb{};
  {
    uint8_t* tab = reinterpret_cast<uint8_t*>(pf_wsm + kPfWarps * 32 * ST::NWS);
    if constexpr (T == T_IQ2_S) {
      for (int i = tid; i < 1024; i += kPfThreads) reinterpret_cast<uint64_t*>(tab)[i] = d_iq2s_grid[i];
      tb.iq2s = reinterpret_cast<const uint64_t*>(tab);
    } else if constexpr (T == T_IQ2_XS) {
      for (int i = tid; i < 512; i += kPfThreads) reinterpret_cast<uint64_t*>(tab)[i] = d_iq2xs_grid[i];
      if (tid < 128) tab[4096 + tid] = d_ksigns_iq2xs[tid];
      tb.iq2xs = reinterpret_cast<const uint64_t*>(tab);
      tb.ksigns = tab + 4096;
    } else if constexpr (T == T_IQ2_XXS) {
      for (int i = tid; i < 256; i += kPfThreads) reinterpret_cast<uint64_t*>(tab)[i] = d_iq2xxs_grid[i];
      if (tid < 128) tab[2048 + tid] = d_ksigns_iq2xs[tid];
      tb.iq2xxs = reinterpret_cast<const uint64_t*>(tab);
      tb.ksigns = tab + 2048;
    } else if constexpr (T == T_IQ3_S) {
      for (int i = tid; i < 512; i += kPfThreads) reinterpret_cast<uint32_t*>(tab)[i] = d_iq3s_grid[i];
      tb.iq3s = reinterpret_cast<const uint32_t*>(tab);
    } else if constexpr (T == T_IQ3_XXS) {
      for (int i = tid; i < 256; i += kPfThreads) reinterpret_cast<uint32_t*>(tab)[i] = d_iq3xxs_grid[i];
      if (tid < 128) tab[1024 + tid] = d_ksigns_iq2xs[tid];
      tb.iq3xxs = reinterpret_cast<const uint32_t*>(tab);
      tb.ksigns = tab + 1024;
    } else if constexpr (T == T_IQ4_NL || T == T_IQ4_XS) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        tb.kv4[i] = static_cast<uint8_t>(d_kvalues_iq4nl[4 * i]) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(d_kvalues_iq4nl[4 * i + 1])) << 8) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(d_kvalues_iq4nl[4 * i + 2])) << 16) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(d_kvalues_iq4nl[4 * i + 3])) << 24);
    }
  }
  __syncthreads();

  const int wr0 = static_cast<int>(blockIdx.x) * 64 + rg * 32;
  const int n_nb = (ntok + 7) >> 3;
  // Under HILO (reproducible / pf-kcheck batch-invariance), always use sequential-K shared<4> so K-reduction order
  // is bitwise identical across all ntok in [1, 64] (avoids sk2 vs shared 1-ULP split-K divergence).
  if constexpr (!HILO) {
    if (n_nb == 1)
      pf_ggml_turing_run_sk2<T, HILO, 1>(a, wbase, pf_wsm, tb, sm_a_lo[warp], sm_a_hi[warp], sm_s[warp], rg, subw, wr0, ntok, s_x, s_o, s_w, s_s);
    else if (n_nb == 2)
      pf_ggml_turing_run_sk2<T, HILO, 2>(a, wbase, pf_wsm, tb, sm_a_lo[warp], sm_a_hi[warp], sm_s[warp], rg, subw, wr0, ntok, s_x, s_o, s_w, s_s);
    else if (n_nb == 3)
      pf_ggml_turing_run_sk2<T, HILO, 3>(a, wbase, pf_wsm, tb, sm_a_lo[warp], sm_a_hi[warp], sm_s[warp], rg, subw, wr0, ntok, s_x, s_o, s_w, s_s);
    else if (n_nb == 4)
      pf_ggml_turing_run_sk2<T, HILO, 4>(a, wbase, pf_wsm, tb, sm_a_lo[warp], sm_a_hi[warp], sm_s[warp], rg, subw, wr0, ntok, s_x, s_o, s_w, s_s);
    else if (n_nb <= 6)
      pf_ggml_turing_run_shared<T, HILO, 3>(a, wbase, pf_wsm, tb, sm_a_lo[warp], sm_a_hi[warp], sm_s[warp], rg, subw, wr0, ntok, s_x, s_o, s_w, s_s);
    else
      pf_ggml_turing_run_shared<T, HILO, 4>(a, wbase, pf_wsm, tb, sm_a_lo[warp], sm_a_hi[warp], sm_s[warp], rg, subw, wr0, ntok, s_x, s_o, s_w, s_s);
  } else {
    pf_ggml_turing_run_shared<T, HILO, 4>(a, wbase, pf_wsm, tb, sm_a_lo[warp], sm_a_hi[warp], sm_s[warp], rg, subw, wr0, ntok, s_x, s_o, s_w, s_s);
  }
#else
  (void)a;
#endif
}

inline bool compiled_turing_pf_sm75() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  static std::atomic<int> s_ok[64] = {};
  const int cached = s_ok[dev].load(std::memory_order_relaxed);
  if (cached != 0) return cached > 0;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, pf_gemm_fitq_turing_t64_kernel<T_FITQ_T4, false>) != cudaSuccess) {
    (void)cudaGetLastError();
    s_ok[dev].store(-1, std::memory_order_relaxed);
    return false;
  }
  const bool ok = fa.binaryVersion >= 75 && fa.ptxVersion >= 75;
  s_ok[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
  return ok;
}


// =================================================================================================
// 3. Cycle 3 Native Turing sm_75 HMMA.1688 4-Way Weight-Sharing VTQ 1.0 Prefill Kernels (T2..T5)
//    - Eliminates 102.9s scalar deq32_vtq_rt fallback on Qwen4-35B-A3B-VTQ prefill (~50x speedup!)
//    - 4 sub-warps decode 4 disjoint 8x128 tiles (= 32 rows) into 0-bank-conflict SMEM, then all 4
//      sub-warps share ALL 32 rows via native mma.m16n8k16 (2x m16n8k8) across NB*8 tokens!
//    - Fused Gate+Up+SiLU computes 16 rows of Gate & Up in the SAME lane -> zero SMEM staging!
// =================================================================================================
template <int VTYPE, bool IS_QP, bool STREAM_CS>
__device__ __forceinline__ void pf_vtq_turing_load_decode(
    const PfGemmArgs& a, const uint8_t* wbase, int r0_tile, int b, int B128,
    int lane, int q, int j, const quant::vtq::VtqSmemLut<VTYPE>& sm_lut,
    float& d_row_j, uint32_t (&mw)[8]) {
  if constexpr (IS_QP) {
    constexpr int TB = quant::vtq::Traits<VTYPE>::kTileBytes;
    const uint8_t* tile_ptr = wbase + static_cast<int64_t>((r0_tile >> 3) * B128 + b) * TB;
    quant::vtq::vtq_load_decode_lane_qp_lut<VTYPE, STREAM_CS>(tile_ptr, lane, sm_lut, d_row_j, mw);
  } else {
    constexpr int BB = quant::vtq::Traits<VTYPE>::kBlockBytes;
    const int row_j = r0_tile + j;
    const bool row_ok = (row_j < a.M);
    const uint8_t* blk = wbase + static_cast<int64_t>(row_ok ? row_j : (a.M - 1)) * a.row_bytes +
                         static_cast<int64_t>(b) * BB;
    d_row_j = row_ok ? quant::vtq::f16_to_f32(quant::vtq::rd_u16_le(blk)) : 0.f;
    quant::vtq::decode_slice_canonical_smem<VTYPE>(blk + 2, q, lane, sm_lut, mw);
  }
}

struct VtqTuringShA8 {
  uint32_t h[8][64];  // 2,048 B: 8 rows x 64 half2 (= 128 halfs), XOR-swizzled [row][col ^ row]
  float d[8];         //    32 B: pre-multiplied d_row * 16.0f
};

template <int VTYPE, bool IS_QP>
__device__ __forceinline__ void pf_vtq_turing_decode_to_smem(
    const PfGemmArgs& a, const uint8_t* wbase, int r0_tile, int b, int B128,
    int lane, int q, int j, const quant::vtq::VtqSmemLut<VTYPE>& sm_lut, VtqTuringShA8& out) {
  float d_row_j;
  uint32_t mw[8];
  pf_vtq_turing_load_decode<VTYPE, IS_QP, true>(a, wbase, r0_tile, b, B128, lane, q, j, sm_lut, d_row_j, mw);
  if (q == 0) out.d[j] = d_row_j * 16.0f;
  // VTQ 2x64 layout: mw[0..3] = half-0 [16*q .. 16*q+15] (half2 cols 8*q..8*q+7),
  //                  mw[4..7] = half-1 [64+16*q .. 64+16*q+15] (half2 cols 32+8*q..32+8*q+7).
  const int col_lo = q * 8;
  const int col_hi = 32 + q * 8;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    uint32_t h01, h23;
    quant::vtq::bytes4_to_half2x2_0x6000(mw[w], h01, h23);
    const int c0 = col_lo + w * 2;
    out.h[j][c0 ^ j] = h01;
    out.h[j][(c0 + 1) ^ j] = h23;
  }
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    uint32_t h01, h23;
    quant::vtq::bytes4_to_half2x2_0x6000(mw[4 + w], h01, h23);
    const int c0 = col_hi + w * 2;
    out.h[j][c0 ^ j] = h01;
    out.h[j][(c0 + 1) ^ j] = h23;
  }
}

template <int VTYPE, bool HILO, int NB, bool IS_QP>
__device__ __forceinline__ void pf_vtq_turing_4way_body(
    const PfGemmArgs& a, const uint8_t* wbase,
    VtqTuringShA8 (&sm_a)[4], const quant::vtq::VtqSmemLut<VTYPE>& sm_lut,
    int subw, int wr0, int ntok,
    const int (&s_x)[64], const int (&s_o)[64], const float (&s_w)[64], const float (&s_s)[64]) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int q = (lane >> 2) & 3;
  const int j = (lane & 3) + 4 * (lane >> 4);
  const int g_id = lane >> 2;
  const int t4 = lane & 3;
  const int t_base = subw * (NB * 8);
  const bool active_t = (t_base < ntok);

  int xr_col[NB];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int idx = t_base + 8 * nb + g_id;
    const int xr = (idx < ntok) ? s_x[idx] : -1;
    xr_col[nb] = (xr >= 0) ? xr : s_x[0];
  }

  const uint32_t* const xh_base = reinterpret_cast<const uint32_t*>(a.xh);
  const uint32_t* const xl_base = HILO ? reinterpret_cast<const uint32_t*>(a.xl) : nullptr;
  const int B128 = a.K >> 7;

  float acc[2][NB][4];
#pragma unroll
  for (int m16 = 0; m16 < 2; ++m16)
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      acc[m16][nb][0] = 0.0f; acc[m16][nb][1] = 0.0f; acc[m16][nb][2] = 0.0f; acc[m16][nb][3] = 0.0f;
    }

  const int my_r0 = wr0 + subw * 8;
#pragma unroll 1
  for (int b = 0; b < B128; ++b) {
    if (my_r0 < a.M) {
      pf_vtq_turing_decode_to_smem<VTYPE, IS_QP>(a, wbase, my_r0, b, B128, lane, q, j, sm_lut, sm_a[subw]);
    }
    __syncthreads();

    if (active_t) {
#pragma unroll
      for (int m16 = 0; m16 < 2; ++m16) {
        if (wr0 + m16 * 16 >= a.M) break;
        const VtqTuringShA8& wa0 = sm_a[m16 * 2 + 0];
        const VtqTuringShA8& wa1 = sm_a[m16 * 2 + 1];
        const bool has_hi = (wr0 + m16 * 16 + 8 < a.M);
        float sub[NB][4];
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          sub[nb][0] = 0.0f; sub[nb][1] = 0.0f; sub[nb][2] = 0.0f; sub[nb][3] = 0.0f;
        }
#pragma unroll
        for (int st4 = 0; st4 < 8; ++st4) {
          const int c0 = st4 * 8 + t4;
          const int c1 = c0 + 4;
          const uint32_t a0 = wa0.h[g_id][c0 ^ g_id];
          const uint32_t a2 = wa0.h[g_id][c1 ^ g_id];
          const uint32_t a1 = has_hi ? wa1.h[g_id][c0 ^ g_id] : 0u;
          const uint32_t a3 = has_hi ? wa1.h[g_id][c1 ^ g_id] : 0u;
          const int64_t xoff = static_cast<int64_t>(512) * b + static_cast<int64_t>(64) * st4 + t4;
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            const int64_t off = 4 * pf_x4(xr_col[nb], a.K) + xoff;
            const uint32_t bh0 = __ldg(xh_base + off);
            const uint32_t bh1 = __ldg(xh_base + off + 32);
            vx::gpu::mma_m16n8k16_f32_f16(sub[nb][0], sub[nb][1], sub[nb][2], sub[nb][3], a0, a1, a2, a3, bh0, bh1);
            if constexpr (HILO) {
              const uint32_t bl0 = __ldg(xl_base + off);
              const uint32_t bl1 = __ldg(xl_base + off + 32);
              vx::gpu::mma_m16n8k16_f32_f16(sub[nb][0], sub[nb][1], sub[nb][2], sub[nb][3], a0, a1, a2, a3, bl0, bl1);
            }
          }
        }
        const float sc_lo = wa0.d[g_id];
        const float sc_hi = has_hi ? wa1.d[g_id] : 0.0f;
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          acc[m16][nb][0] = fmaf(sc_lo, sub[nb][0], acc[m16][nb][0]);
          acc[m16][nb][1] = fmaf(sc_lo, sub[nb][1], acc[m16][nb][1]);
          acc[m16][nb][2] = fmaf(sc_hi, sub[nb][2], acc[m16][nb][2]);
          acc[m16][nb][3] = fmaf(sc_hi, sub[nb][3], acc[m16][nb][3]);
        }
      }
    }
    __syncthreads();
  }

  if (!active_t) return;
#pragma unroll
  for (int m16 = 0; m16 < 2; ++m16) {
    const int r_lo = wr0 + m16 * 16 + g_id;
    const int r_hi = r_lo + 8;
    if (wr0 + m16 * 16 >= a.M) break;
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      const int c0 = t_base + 8 * nb + 2 * t4;
      const int c1 = c0 + 1;
      pf_turing_store_one(a, r_lo, c0, ntok, acc[m16][nb][0], s_o, s_w, s_s);
      pf_turing_store_one(a, r_lo, c1, ntok, acc[m16][nb][1], s_o, s_w, s_s);
      pf_turing_store_one(a, r_hi, c0, ntok, acc[m16][nb][2], s_o, s_w, s_s);
      pf_turing_store_one(a, r_hi, c1, ntok, acc[m16][nb][3], s_o, s_w, s_s);
    }
  }
}

template <int VTYPE, bool HILO, bool IS_QP>
__global__ void __launch_bounds__(256, 2)
pf_gemm_vtq_turing_t64_kernel(const PfGemmArgs a) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  const bool tiled = (a.tiles != nullptr);
  if (tiled && tile_idx >= a.n_tiles[0]) return;
  __shared__ VtqTuringShA8 sm_a[2][4];  // 16,640 B -> 3 CTAs/SM on Turing 64 KiB!
  __shared__ quant::vtq::VtqSmemLut<VTYPE> sm_lut;
  __shared__ int s_x[64], s_o[64];
  __shared__ float s_w[64], s_s[64];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int rg = warp >> 2;
  const int subw = warp & 3;
  int ntok = 0;
  const uint8_t* wbase = nullptr;
  if (tiled) {
    const PfTile tl = a.tiles[tile_idx];
    if (tl.w == 0) {
      if (tid == 0 && a.flags) atomicOr(a.flags, 2u);
      return;
    }
    ntok = tl.n;
    if (ntok <= 0) return;
    wbase = reinterpret_cast<const uint8_t*>(tl.w) + a.w_off;
    if (tid < 64) {
      if (tid < ntok) {
        const int pos = tl.first + tid;
        const int cell = a.order[pos];
        s_x[tid] = a.pos_x ? pos : cell / a.x_div;
        s_o[tid] = a.pos_o ? pos : cell / a.o_div;
        s_w[tid] = a.wts ? a.wts[cell] : 1.f;
        s_s[tid] = a.xs[s_x[tid]];
      } else {
        s_x[tid] = -1; s_o[tid] = -1; s_w[tid] = 0.f; s_s[tid] = 0.f;
      }
    }
  } else {
    const int t0 = tile_idx * 64;
    if (t0 >= a.n_tok) return;
    ntok = min(64, a.n_tok - t0);
    wbase = reinterpret_cast<const uint8_t*>(a.w) + a.w_off;
    if (tid < 64) {
      if (tid < ntok) {
        const int tok = t0 + tid;
        s_x[tid] = tok; s_o[tid] = tok; s_w[tid] = 1.f; s_s[tid] = a.xs[tok];
      } else {
        s_x[tid] = -1; s_o[tid] = -1; s_w[tid] = 0.f; s_s[tid] = 0.f;
      }
    }
  }
  quant::vtq::init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  __syncthreads();
  const int wr0 = static_cast<int>(blockIdx.x) * 64 + rg * 32;
  if (ntok <= 32) pf_vtq_turing_4way_body<VTYPE, HILO, 1, IS_QP>(a, wbase, sm_a[rg], sm_lut, subw, wr0, ntok, s_x, s_o, s_w, s_s);
  else            pf_vtq_turing_4way_body<VTYPE, HILO, 2, IS_QP>(a, wbase, sm_a[rg], sm_lut, subw, wr0, ntok, s_x, s_o, s_w, s_s);
}

template <int VTYPE, int NB, bool IS_QP>
__device__ __forceinline__ void pf_vtq_turing_gu_silu_body(
    const PfGemmArgs& a, const uint8_t* wbase_my,
    VtqTuringShA8 (&sm_a)[4], const quant::vtq::VtqSmemLut<VTYPE>& sm_lut,
    int subw, int wr0, int ntok,
    const int (&s_x)[64], const int (&s_o)[64], const float (&s_s)[64]) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int q = (lane >> 2) & 3;
  const int j = (lane & 3) + 4 * (lane >> 4);
  const int g_id = lane >> 2;
  const int t4 = lane & 3;
  const int t_base = subw * (NB * 8);
  const bool active_t = (t_base < ntok);

  int xr_col[NB];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int idx = t_base + 8 * nb + g_id;
    const int xr = (idx < ntok) ? s_x[idx] : -1;
    xr_col[nb] = (xr >= 0) ? xr : s_x[0];
  }

  const uint32_t* const xh_base = reinterpret_cast<const uint32_t*>(a.xh);
  const int B128 = a.K >> 7;

  // subw 0,2 -> Gate rows [wr0..wr0+7] & [wr0+8..wr0+15]; subw 1,3 -> Up rows [wr0..wr0+7] & [wr0+8..wr0+15]
  float acc_g[NB][4], acc_u[NB][4];
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    acc_g[nb][0] = 0.0f; acc_g[nb][1] = 0.0f; acc_g[nb][2] = 0.0f; acc_g[nb][3] = 0.0f;
    acc_u[nb][0] = 0.0f; acc_u[nb][1] = 0.0f; acc_u[nb][2] = 0.0f; acc_u[nb][3] = 0.0f;
  }

  const int my_r0 = wr0 + (subw >> 1) * 8;
  const bool has_hi = (wr0 + 8 < a.M);
#pragma unroll 1
  for (int b = 0; b < B128; ++b) {
    if (my_r0 < a.M) {
      pf_vtq_turing_decode_to_smem<VTYPE, IS_QP>(a, wbase_my, my_r0, b, B128, lane, q, j, sm_lut, sm_a[subw]);
    }
    __syncthreads();

    if (active_t && wr0 < a.M) {
      float sub_g[NB][4], sub_u[NB][4];
#pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        sub_g[nb][0] = 0.0f; sub_g[nb][1] = 0.0f; sub_g[nb][2] = 0.0f; sub_g[nb][3] = 0.0f;
        sub_u[nb][0] = 0.0f; sub_u[nb][1] = 0.0f; sub_u[nb][2] = 0.0f; sub_u[nb][3] = 0.0f;
      }
#pragma unroll
      for (int st4 = 0; st4 < 8; ++st4) {
        const int c0 = st4 * 8 + t4;
        const int c1 = c0 + 4;
        const uint32_t ga0 = sm_a[0].h[g_id][c0 ^ g_id];
        const uint32_t ga2 = sm_a[0].h[g_id][c1 ^ g_id];
        const uint32_t ga1 = has_hi ? sm_a[2].h[g_id][c0 ^ g_id] : 0u;
        const uint32_t ga3 = has_hi ? sm_a[2].h[g_id][c1 ^ g_id] : 0u;

        const uint32_t ua0 = sm_a[1].h[g_id][c0 ^ g_id];
        const uint32_t ua2 = sm_a[1].h[g_id][c1 ^ g_id];
        const uint32_t ua1 = has_hi ? sm_a[3].h[g_id][c0 ^ g_id] : 0u;
        const uint32_t ua3 = has_hi ? sm_a[3].h[g_id][c1 ^ g_id] : 0u;

        const int64_t xoff = static_cast<int64_t>(512) * b + static_cast<int64_t>(64) * st4 + t4;
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          const int64_t off = 4 * pf_x4(xr_col[nb], a.K) + xoff;
          const uint32_t bh0 = __ldg(xh_base + off);
          const uint32_t bh1 = __ldg(xh_base + off + 32);
          vx::gpu::mma_m16n8k16_f32_f16(sub_g[nb][0], sub_g[nb][1], sub_g[nb][2], sub_g[nb][3], ga0, ga1, ga2, ga3, bh0, bh1);
          vx::gpu::mma_m16n8k16_f32_f16(sub_u[nb][0], sub_u[nb][1], sub_u[nb][2], sub_u[nb][3], ua0, ua1, ua2, ua3, bh0, bh1);
        }
      }
      const float sg_lo = sm_a[0].d[g_id], sg_hi = has_hi ? sm_a[2].d[g_id] : 0.0f;
      const float su_lo = sm_a[1].d[g_id], su_hi = has_hi ? sm_a[3].d[g_id] : 0.0f;
#pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        acc_g[nb][0] = fmaf(sg_lo, sub_g[nb][0], acc_g[nb][0]);
        acc_g[nb][1] = fmaf(sg_lo, sub_g[nb][1], acc_g[nb][1]);
        acc_g[nb][2] = fmaf(sg_hi, sub_g[nb][2], acc_g[nb][2]);
        acc_g[nb][3] = fmaf(sg_hi, sub_g[nb][3], acc_g[nb][3]);
        acc_u[nb][0] = fmaf(su_lo, sub_u[nb][0], acc_u[nb][0]);
        acc_u[nb][1] = fmaf(su_lo, sub_u[nb][1], acc_u[nb][1]);
        acc_u[nb][2] = fmaf(su_hi, sub_u[nb][2], acc_u[nb][2]);
        acc_u[nb][3] = fmaf(su_hi, sub_u[nb][3], acc_u[nb][3]);
      }
    }
    __syncthreads();
  }

  if (!active_t || wr0 >= a.M) return;
  const int r_lo = wr0 + g_id;
  const int r_hi = r_lo + 8;
  auto emit = [&](int row, int col, float gv, float uv) {
    if (col >= ntok || row >= a.M) return;
    const float sc = s_s[col];
    const float g = gv * sc;
    const float u = uv * sc;
    a.y[static_cast<int64_t>(s_o[col]) * a.ldy + row] = (g / (1.0f + __expf(-g))) * u;
  };
#pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    const int c0 = t_base + 8 * nb + 2 * t4;
    const int c1 = c0 + 1;
    emit(r_lo, c0, acc_g[nb][0], acc_u[nb][0]);
    emit(r_lo, c1, acc_g[nb][1], acc_u[nb][1]);
    emit(r_hi, c0, acc_g[nb][2], acc_u[nb][2]);
    emit(r_hi, c1, acc_g[nb][3], acc_u[nb][3]);
  }
}

template <int VTYPE, bool IS_QP>
__global__ void __launch_bounds__(256, 2)
pf_gemm_vtq_turing_gu_silu_kernel(const PfGemmArgs a) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= a.n_tiles[0]) return;
  __shared__ VtqTuringShA8 sm_a[2][4];
  __shared__ quant::vtq::VtqSmemLut<VTYPE> sm_lut;
  __shared__ int s_x[64], s_o[64];
  __shared__ float s_s[64];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int rg = warp >> 2;
  const int subw = warp & 3;
  const PfTile tl = a.tiles[tile_idx];
  if (tl.w == 0) {
    if (tid == 0 && a.flags) atomicOr(a.flags, 2u);
    return;
  }
  const int ntok = tl.n;
  if (ntok <= 0) return;
  quant::vtq::init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  const uint8_t* wbase_my = reinterpret_cast<const uint8_t*>(tl.w) + ((subw & 1) ? a.w_off : 0);
  if (tid < 64) {
    if (tid < ntok) {
      const int pos = tl.first + tid;
      const int cell = a.order[pos];
      s_x[tid] = a.pos_x ? pos : cell / a.x_div;
      s_o[tid] = a.pos_o ? pos : cell / a.o_div;
      s_s[tid] = a.xs[s_x[tid]];
    } else {
      s_x[tid] = -1; s_o[tid] = -1; s_s[tid] = 0.f;
    }
  }
  __syncthreads();
  const int wr0 = static_cast<int>(blockIdx.x) * 32 + rg * 16;
  if (ntok <= 32) pf_vtq_turing_gu_silu_body<VTYPE, 1, IS_QP>(a, wbase_my, sm_a[rg], sm_lut, subw, wr0, ntok, s_x, s_o, s_s);
  else            pf_vtq_turing_gu_silu_body<VTYPE, 2, IS_QP>(a, wbase_my, sm_a[rg], sm_lut, subw, wr0, ntok, s_x, s_o, s_s);
}

}  // namespace turing_pf_detail

template <int T, bool HILO, bool L4>
inline bool try_launch_pf_ggml(vx::kern::PfGemmArgs& a, dim3& grid, cudaStream_t s, int cc) {
  constexpr bool kTuringT64Ok =
      !L4 && (T == T_IQ2_S || T == T_IQ4_NL || T == T_Q2_0 || T == T_IQ4_XS ||
              T == T_IQ3_XXS || T == T_IQ3_S || T == T_IQ2_XXS || T == T_IQ2_XS ||
              T == T_Q5_0 || T == T_Q2_K || T == T_Q3_K || T == T_Q4_K || T == T_Q5_K ||
              T == T_Q6_K || T == T_Q8_0 || T == T_BF16 || T == T_F16 ||
              T == T_MXFP4 || T == T_NVFP4);
  if constexpr (kTuringT64Ok) {
    if (turing_pf_detail::pf_turing_t64_enabled() && (cc == 75 || cc == 750) &&
        (!vx::kern::PfFmt<T>::has_min || a.xsum != nullptr) &&
        turing_pf_detail::compiled_turing_pf_sm75()) {
      int dev = 0;
      if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
      static std::atomic<bool> s_carved[64]{};
      if (!s_carved[dev].exchange(true, std::memory_order_relaxed)) {
        (void)cudaFuncSetAttribute(
            reinterpret_cast<const void*>(turing_pf_detail::pf_gemm_ggml_turing_t64_kernel<T, HILO>),
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        (void)cudaGetLastError();
      }
      if (a.tiles && a.n_tiles &&
          (vx::gpu::pf_tpep_is_t64_ntiles(a.n_tiles) || vx::gpu::pf_tpep_is_bucketed_ntiles(a.n_tiles))) {
        const dim3 g64(static_cast<unsigned>((a.M + 63) / 64), grid.y);
        turing_pf_detail::pf_gemm_ggml_turing_t64_kernel<T, HILO>
            <<<g64, kPfThreads, turing_pf_detail::pf_ggml_turing_dyn_smem<T>(), s>>>(a);
        return true;
      }
      if (!a.tiles && a.w && a.n_tok > 0 && a.M >= 64) {
        const dim3 g64(static_cast<unsigned>((a.M + 63) / 64), static_cast<unsigned>((a.n_tok + 63) / 64));
        turing_pf_detail::pf_gemm_ggml_turing_t64_kernel<T, HILO>
            <<<g64, kPfThreads, turing_pf_detail::pf_ggml_turing_dyn_smem<T>(), s>>>(a);
        return true;
      }
    }
  } else {
    (void)a;
    (void)grid;
    (void)s;
    (void)cc;
  }
  return false;
}

template <int NT, bool HILO>
inline bool try_launch_pf_nl3(vx::kern::PfGemmArgs& /*a*/, dim3& /*grid*/, cudaStream_t /*s*/, int /*cc*/) {
  return false;
}

inline bool pf_fitq_t64_supported(int cc) {
  return (cc == 75 || cc == 750) && turing_pf_detail::pf_turing_t64_enabled() && turing_pf_detail::compiled_turing_pf_sm75();
}

template <int FTYPE, bool HILO>
inline bool try_launch_pf_fitq(vx::kern::PfGemmArgs& a, dim3& grid, cudaStream_t s, int cc) {
  if (turing_pf_detail::pf_turing_t64_enabled() && (cc == 75 || cc == 750) && a.fitq_prerot != 0 && a.xsum &&
      turing_pf_detail::compiled_turing_pf_sm75()) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
    static std::atomic<bool> s_carved[64]{};
    if (!s_carved[dev].exchange(true, std::memory_order_relaxed)) {
      (void)cudaFuncSetAttribute(
          reinterpret_cast<const void*>(turing_pf_detail::pf_gemm_fitq_turing_t64_kernel<FTYPE, HILO>),
          cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
      (void)cudaGetLastError();
    }
    if (a.tiles && a.n_tiles && vx::gpu::pf_tpep_is_t64_ntiles(a.n_tiles)) {
      const dim3 g64(static_cast<unsigned>((a.M + 63) / 64), grid.y);
      turing_pf_detail::pf_gemm_fitq_turing_t64_kernel<FTYPE, HILO>
          <<<g64, kPfThreads, turing_pf_detail::pf_fitq_turing_dyn_smem<FTYPE>(), s>>>(a);
      return true;
    }
    if (!a.tiles && a.w && a.n_tok > 0 && a.M >= 64) {
      const dim3 g64(static_cast<unsigned>((a.M + 63) / 64), static_cast<unsigned>((a.n_tok + 63) / 64));
      turing_pf_detail::pf_gemm_fitq_turing_t64_kernel<FTYPE, HILO>
          <<<g64, kPfThreads, turing_pf_detail::pf_fitq_turing_dyn_smem<FTYPE>(), s>>>(a);
      return true;
    }
  }
  return false;
}

template <int VTYPE, bool HILO>
inline bool try_launch_pf_vtq(vx::kern::PfGemmArgs& a, dim3& grid, cudaStream_t s, int cc) {
  const bool is_qp = (a.fitq_sp != 0);
  if (turing_pf_detail::pf_turing_t64_enabled() && (cc == 75 || cc == 750) &&
      a.fitq_prerot != 0 && (!is_qp || (a.M % 8) == 0) &&
      (a.row_bytes & 1) == 0 && (a.w_off & 1) == 0 &&
      turing_pf_detail::compiled_turing_pf_sm75()) {
    if (a.tiles && a.n_tiles && vx::gpu::pf_tpep_is_t64_ntiles(a.n_tiles)) {
      const dim3 g64(static_cast<unsigned>((a.M + 63) / 64), grid.y);
      if (is_qp) turing_pf_detail::pf_gemm_vtq_turing_t64_kernel<VTYPE, HILO, true><<<g64, 256, 0, s>>>(a);
      else       turing_pf_detail::pf_gemm_vtq_turing_t64_kernel<VTYPE, HILO, false><<<g64, 256, 0, s>>>(a);
      return true;
    }
    if (!a.tiles && a.w && a.n_tok > 0 && a.M >= 64) {
      const dim3 g64(static_cast<unsigned>((a.M + 63) / 64), static_cast<unsigned>((a.n_tok + 63) / 64));
      if (is_qp) turing_pf_detail::pf_gemm_vtq_turing_t64_kernel<VTYPE, HILO, true><<<g64, 256, 0, s>>>(a);
      else       turing_pf_detail::pf_gemm_vtq_turing_t64_kernel<VTYPE, HILO, false><<<g64, 256, 0, s>>>(a);
      return true;
    }
  }
  return false;
}

template <int VTYPE>
inline bool try_launch_pf_vtq_gu_silu(const vx::kern::PfGemmArgs& a, int64_t slab_gu, float* hbuf,
                                      dim3 grid, cudaStream_t s, int cc) {
  const bool is_qp = (a.fitq_sp != 0);
  if (turing_pf_detail::pf_turing_t64_enabled() && (cc == 75 || cc == 750) &&
      !a.hilo && a.fitq_prerot != 0 && (!is_qp || (a.M % 8) == 0) &&
      a.tiles && a.n_tiles && (a.row_bytes & 1) == 0 && (slab_gu & 1) == 0 &&
      a.mode == vx::kern::PF_OUT_STORE && a.epi == vx::kern::EPI_NONE && hbuf != nullptr &&
      vx::gpu::pf_tpep_is_t64_ntiles(a.n_tiles) &&
      turing_pf_detail::compiled_turing_pf_sm75()) {
    vx::kern::PfGemmArgs af = a;
    af.w_off = slab_gu;
    af.y = hbuf;
    const dim3 g32(static_cast<unsigned>((a.M + 31) / 32), grid.y);
    if (is_qp) turing_pf_detail::pf_gemm_vtq_turing_gu_silu_kernel<VTYPE, true><<<g32, 256, 0, s>>>(af);
    else       turing_pf_detail::pf_gemm_vtq_turing_gu_silu_kernel<VTYPE, false><<<g32, 256, 0, s>>>(af);
    return true;
  }
  return false;
}

// Direct kcheck launcher bypassing pf_tpep_is_t64_ntiles registration for standalone gpu-kcheck verification.
inline bool try_launch_pf_kcheck_t64(uint32_t type, vx::kern::PfGemmArgs a, dim3 grid, cudaStream_t s, int cc) {
  if (!turing_pf_detail::pf_turing_t64_enabled() || (cc != 75 && cc != 750) || !a.tiles || !a.n_tiles ||
      !turing_pf_detail::compiled_turing_pf_sm75()) {
    return false;
  }
  const dim3 g64(static_cast<unsigned>((a.M + 63) / 64), grid.y);
  const bool hilo = (a.hilo != 0) && (a.xl != nullptr);
  if (quant::vtq::is_vtq(static_cast<int>(type))) {
    const bool is_qp = (a.fitq_sp != 0);
    if (a.fitq_prerot == 0 || (is_qp && (a.M % 8) != 0)) return false;
    switch (static_cast<int>(type)) {
#define XPK_VQ(V)                                                                                                     \
  case V:                                                                                                             \
    if (hilo) {                                                                                                       \
      if (is_qp) turing_pf_detail::pf_gemm_vtq_turing_t64_kernel<V, true, true><<<g64, 256, 0, s>>>(a);               \
      else       turing_pf_detail::pf_gemm_vtq_turing_t64_kernel<V, true, false><<<g64, 256, 0, s>>>(a);              \
    } else {                                                                                                          \
      if (is_qp) turing_pf_detail::pf_gemm_vtq_turing_t64_kernel<V, false, true><<<g64, 256, 0, s>>>(a);              \
      else       turing_pf_detail::pf_gemm_vtq_turing_t64_kernel<V, false, false><<<g64, 256, 0, s>>>(a);             \
    }                                                                                                                 \
    return true;
      XPK_VQ(quant::vtq::kVTQ_T2) XPK_VQ(quant::vtq::kVTQ_T2P5) XPK_VQ(quant::vtq::kVTQ_T3)
      XPK_VQ(quant::vtq::kVTQ_T3P5) XPK_VQ(quant::vtq::kVTQ_T4) XPK_VQ(quant::vtq::kVTQ_T5)
#undef XPK_VQ
      default: return false;
    }
  }
  if (quant::fitq::is_fitq(static_cast<int>(type))) {
    if (a.fitq_prerot == 0 || !a.xsum) return false;
    switch (type) {
#define XPK_FQ(T)                                                                                                     \
  case T:                                                                                                             \
    if (hilo)                                                                                                         \
      turing_pf_detail::pf_gemm_fitq_turing_t64_kernel<T, true>                                                       \
          <<<g64, kPfThreads, turing_pf_detail::pf_fitq_turing_dyn_smem<T>(), s>>>(a);                                \
    else                                                                                                              \
      turing_pf_detail::pf_gemm_fitq_turing_t64_kernel<T, false>                                                      \
          <<<g64, kPfThreads, turing_pf_detail::pf_fitq_turing_dyn_smem<T>(), s>>>(a);                                \
    return true;
      XPK_FQ(T_FITQ_T2) XPK_FQ(T_FITQ_T2P5) XPK_FQ(T_FITQ_T3) XPK_FQ(T_FITQ_T3P5) XPK_FQ(T_FITQ_T4) XPK_FQ(T_FITQ_T5)
#undef XPK_FQ
      default: return false;
    }
  }
  switch (type) {
#define XPK_GG(T)                                                                                                     \
  case T:                                                                                                             \
    if (hilo)                                                                                                         \
      turing_pf_detail::pf_gemm_ggml_turing_t64_kernel<T, true>                                                       \
          <<<g64, kPfThreads, turing_pf_detail::pf_ggml_turing_dyn_smem<T>(), s>>>(a);                                \
    else                                                                                                              \
      turing_pf_detail::pf_gemm_ggml_turing_t64_kernel<T, false>                                                      \
          <<<g64, kPfThreads, turing_pf_detail::pf_ggml_turing_dyn_smem<T>(), s>>>(a);                                \
    return true;
    XPK_GG(T_IQ2_S) XPK_GG(T_IQ4_NL) XPK_GG(T_Q2_0) XPK_GG(T_IQ4_XS) XPK_GG(T_IQ3_XXS) XPK_GG(T_IQ3_S)
    XPK_GG(T_IQ2_XXS) XPK_GG(T_IQ2_XS) XPK_GG(T_Q5_0) XPK_GG(T_Q2_K) XPK_GG(T_Q3_K) XPK_GG(T_Q4_K) XPK_GG(T_Q5_K)
    XPK_GG(T_Q6_K) XPK_GG(T_Q8_0) XPK_GG(T_BF16) XPK_GG(T_F16) XPK_GG(T_MXFP4) XPK_GG(T_NVFP4)
#undef XPK_GG
    default: return false;
  }
}

}  // namespace vx::arch::turing_pf
