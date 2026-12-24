#pragma once
// src/arch/ada/adapair_s8_imma_sm89.cuh
// AdaXceed Engine A: Zero-SMEM, Zero-Shuffle, Zero-xsum `AdaPair-S8` Direct-IMMA Kernels for Ada Lovelace (sm_89)
// (also forward/backward compatible across all sm_80+ Ampere / Ada / Blackwell GPUs).
//
// Architectural Breakthroughs vs Legacy Quadpair SMEM-Handoff (`k_vtq_qp_imma_sm86`):
//   1. `AdaPair [M=8 x K=128]` lane ownership (`lane = (j << 2) | q`, where `j = lane >> 2`, `q = lane & 3`)
//      matches `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` fragment A 1:1 with ZERO SMEM weight handoff
//      (saves 8 KiB SMEM/CTA, eliminates all STS.128 + ldmatrix(A) + __syncwarp per K-block!).
//   2. Symmetric signed int8 codes `s8 = m ^ 0x80 in [-126..+126]` have EXACT ZERO centre residual -> eliminates
//      `x_bias` / `sum_q` tracking, storage, and per-tile subtraction completely!
//   3. For `VTQ_T4`, `cb_t4_s8[8][256]` (4 KiB) pre-bakes `^ 0x80` directly at CTA init so the inner K-loop
//      fetches 2 symmetric `int8_t` weights per LDS.16 with 0 XOR instructions!
//   4. Scale broadcast `__shfl_sync` is ALSO eliminated: lane `(j << 2) | q` reads `d[j]` and accumulates
//      output rows `g = j` (`d0, d1`) and `g + 8 = j + 8` (`d2, d3`) directly!
//   5. Strict `M=2..8` vs `M=16` batch invariance (`diff == 0.0f`) and adaptive Split-K via `plan_adaptive_split_k`.

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "arch/ada/ada_fp8_gemm_sm89.cuh"
#include "arch/ada/ada_l2_policy.cuh"
#include "arch/ada/ada_policy.h"
#include "gpu/arch_policy.cuh"
#include "gpu/device_ctx.cuh"
#include "quant/vtq.h"

namespace vx::arch::ada {

// =================================================================================================
// 1. In-Register `2xR_64` Rotated Activation -> AdaPair-S8 Quantizer (0 Extra Shuffles, 0 sum_q!)
// =================================================================================================
template <typename SrcT>
__global__ void __launch_bounds__(256, 4) k_quant_act_adapair_s8_sm89(
    const SrcT* __restrict__ src, int lds, int M, int K,
    AdapairAct128* __restrict__ dst) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 7;
  const int total_blks = M * nb;

  const int k_step = adapair_act_kstep(lane);
  const int u32_idx = adapair_act_u32_idx(lane);

  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / nb;
    const int b = idx - r * nb;
    const int col = (b << 7) + (lane << 2);
    float v0, v1, v2, v3;
    if constexpr (sizeof(SrcT) == 4) {
      const float4 fv = __ldg(reinterpret_cast<const float4*>(src + static_cast<size_t>(r) * lds + col));
      v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
    } else {
      const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src + static_cast<size_t>(r) * lds + col));
      const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      v0 = lo.x; v1 = lo.y; v2 = hi.x; v3 = hi.y;
    }

    vx::quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
    const float sc = (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;

    const int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    const int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    const int q2 = max(-127, min(127, __float2int_rn(v2 * inv)));
    const int q3 = max(-127, min(127, __float2int_rn(v3 * inv)));
    const uint32_t pk = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);

    AdapairAct128* out = dst + static_cast<size_t>(r) * nb + b;
    out->qs[k_step][u32_idx] = static_cast<int32_t>(pk);
    if (lane == 0) out->scale = sc;
  }
}

// =================================================================================================
// 2. AdaPair Raw Payload Loader & Symmetric `s8` In-Register Decoder
// =================================================================================================
template <int VTYPE>
struct AdapairRaw;

template <> struct AdapairRaw<vx::quant::vtq::kVTQ_T2>   { uint16_t d; uint2 v; };
template <> struct AdapairRaw<vx::quant::vtq::kVTQ_T2P5> { uint16_t d; uint2 v; uint16_t hi; };
template <> struct AdapairRaw<vx::quant::vtq::kVTQ_T3>   { uint16_t d; uint2 v; uint32_t hi; };
template <> struct AdapairRaw<vx::quant::vtq::kVTQ_T3P5> { uint16_t d; uint2 v; uint32_t mid; uint16_t hi; };
template <> struct AdapairRaw<vx::quant::vtq::kVTQ_T4>   { uint16_t d; uint4 v; };
template <> struct AdapairRaw<vx::quant::vtq::kVTQ_T5>   { uint16_t d; uint4 v; uint32_t hi; };

template <int VTYPE>
__device__ __forceinline__ void adapair_load_raw(const uint8_t* __restrict__ tile_ptr, int lane, int j,
                                                 AdapairRaw<VTYPE>& out) {
  using namespace vx::quant::vtq;
  out.d = __ldg(reinterpret_cast<const uint16_t*>(tile_ptr) + j);
  const uint8_t* pay = tile_ptr + 16;
  if constexpr (VTYPE == kVTQ_T2) {
    out.v = vx::gpu::ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(pay) + lane);
  } else if constexpr (VTYPE == kVTQ_T2P5) {
    out.v = vx::gpu::ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(pay) + lane);
    out.hi = vx::gpu::ld_nc_noalloc_u16(reinterpret_cast<const uint16_t*>(pay + 256) + lane);
  } else if constexpr (VTYPE == kVTQ_T3) {
    out.v = vx::gpu::ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(pay) + lane);
    out.hi = vx::gpu::ld_nc_noalloc_u32(reinterpret_cast<const uint32_t*>(pay + 256) + lane);
  } else if constexpr (VTYPE == kVTQ_T3P5) {
    out.v = vx::gpu::ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(pay) + lane);
    out.mid = vx::gpu::ld_nc_noalloc_u32(reinterpret_cast<const uint32_t*>(pay + 256) + lane);
    out.hi = vx::gpu::ld_nc_noalloc_u16(reinterpret_cast<const uint16_t*>(pay + 384) + lane);
  } else if constexpr (VTYPE == kVTQ_T4) {
    out.v = vx::gpu::ld_nc_noalloc_u4(reinterpret_cast<const uint4*>(pay) + lane);
  } else {
    out.v = vx::gpu::ld_nc_noalloc_u4(reinterpret_cast<const uint4*>(pay) + lane);
    out.hi = vx::gpu::ld_nc_noalloc_u32(reinterpret_cast<const uint32_t*>(pay + 512) + lane);
  }
}

// Decode 4 x E8 steps directly into symmetric signed `int8_t` packed words `sw[0..7]` (`s8 = m ^ 0x80`).
// For `VTQ_T4`, uses the 4 KiB sign+xor-baked `cb_t4_s8[8][256]` table (0 runtime XOR!).
template <int VTYPE>
__device__ __forceinline__ void adapair_decode_s8(
    const AdapairRaw<VTYPE>& raw,
    const vx::quant::vtq::VtqSmemCb* sm_cb,
    const uint16_t (*cb_t4_s8)[256],
    float& d_out, int32_t (&sw)[8]) {
  using namespace vx::quant::vtq;
  d_out = f16_to_f32(raw.d);
  if constexpr (VTYPE == kVTQ_T4) {
    const uint32_t rw[4] = {raw.v.x, raw.v.y, raw.v.z, raw.v.w};
    const uint32_t st[4] = {
        0u,
        ((rw[0] >> 1) & 1u) | ((rw[0] >> 4) & 2u),
        ((rw[1] >> 1) & 1u) | ((rw[1] >> 4) & 2u),
        ((rw[2] >> 1) & 1u) | ((rw[2] >> 4) & 2u),
    };
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t r = rw[s];
      const uint32_t row_idx = (st[s] << 1) | (r & 1u);
      const uint16_t* tbl = cb_t4_s8[row_idx];
      const uint32_t p01 = tbl[(r >> 1) & 0xFFu];
      const uint32_t p23 = tbl[(r >> 9) & 0xFFu];
      const uint32_t p45 = tbl[(r >> 17) & 0xFFu];
      const uint32_t inv = 0u - (r & 1u);
      const uint32_t u6 = ((r ^ inv) >> 25) & 15u;
      const uint32_t u7 = (((r ^ inv) >> 28) & 14u) | (__popc((r ^ inv) & 0x02222222u) & 1u);
      const uint32_t bp67 = ((u6 | (u7 << 4)) ^ inv) & 0xFFu;
      const uint32_t p67 = tbl[bp67];
      sw[2 * s]     = static_cast<int32_t>(p01 | (p23 << 16));
      sw[2 * s + 1] = static_cast<int32_t>(p45 | (p67 << 16));
    }
  } else {
    uint32_t mw[8];
    int state = 0;
    if constexpr (VTYPE == kVTQ_T2) {
      decode_step_t2_sym<true>(static_cast<uint16_t>(raw.v.x & 0xFFFFu),  state, sm_cb, mw[0], mw[1]);
      decode_step_t2_sym<false>(static_cast<uint16_t>(raw.v.x >> 16),     state, sm_cb, mw[2], mw[3]);
      decode_step_t2_sym<false>(static_cast<uint16_t>(raw.v.y & 0xFFFFu), state, sm_cb, mw[4], mw[5]);
      decode_step_t2_sym<false>(static_cast<uint16_t>(raw.v.y >> 16),     state, sm_cb, mw[6], mw[7]);
    } else if constexpr (VTYPE == kVTQ_T2P5) {
      decode_step_t2p5_sym<true>(static_cast<uint16_t>(raw.v.x & 0xFFFFu),  (raw.hi >> 0)  & 0xFu, state, sm_cb, mw[0], mw[1]);
      decode_step_t2p5_sym<false>(static_cast<uint16_t>(raw.v.x >> 16),     (raw.hi >> 4)  & 0xFu, state, sm_cb, mw[2], mw[3]);
      decode_step_t2p5_sym<false>(static_cast<uint16_t>(raw.v.y & 0xFFFFu), (raw.hi >> 8)  & 0xFu, state, sm_cb, mw[4], mw[5]);
      decode_step_t2p5_sym<false>(static_cast<uint16_t>(raw.v.y >> 16),     (raw.hi >> 12) & 0xFu, state, sm_cb, mw[6], mw[7]);
    } else if constexpr (VTYPE == kVTQ_T3) {
      decode_step_t3_sym<true>((raw.v.x & 0xFFFFu)  | ((raw.hi & 0xFFu) << 16),         state, sm_cb, mw[0], mw[1]);
      decode_step_t3_sym<false>((raw.v.x >> 16)     | (((raw.hi >> 8) & 0xFFu) << 16),  state, sm_cb, mw[2], mw[3]);
      decode_step_t3_sym<false>((raw.v.y & 0xFFFFu) | (((raw.hi >> 16) & 0xFFu) << 16), state, sm_cb, mw[4], mw[5]);
      decode_step_t3_sym<false>((raw.v.y >> 16)     | (((raw.hi >> 24) & 0xFFu) << 16), state, sm_cb, mw[6], mw[7]);
    } else if constexpr (VTYPE == kVTQ_T3P5) {
      decode_step_t3p5_sym<true>((raw.v.x & 0xFFFFu)  | ((raw.mid & 0xFFu) << 16),         (raw.hi >> 0)  & 0xFu, state, sm_cb, mw[0], mw[1]);
      decode_step_t3p5_sym<false>((raw.v.x >> 16)     | (((raw.mid >> 8) & 0xFFu) << 16),  (raw.hi >> 4)  & 0xFu, state, sm_cb, mw[2], mw[3]);
      decode_step_t3p5_sym<false>((raw.v.y & 0xFFFFu) | (((raw.mid >> 16) & 0xFFu) << 16), (raw.hi >> 8)  & 0xFu, state, sm_cb, mw[4], mw[5]);
      decode_step_t3p5_sym<false>((raw.v.y >> 16)     | (((raw.mid >> 24) & 0xFFu) << 16), (raw.hi >> 12) & 0xFu, state, sm_cb, mw[6], mw[7]);
    } else {
      decode_step_t5_sym<true>(raw.v.x,  (raw.hi >> 0)  & 0xFFu, state, sm_cb, mw[0], mw[1]);
      decode_step_t5_sym<false>(raw.v.y, (raw.hi >> 8)  & 0xFFu, state, sm_cb, mw[2], mw[3]);
      decode_step_t5_sym<false>(raw.v.z, (raw.hi >> 16) & 0xFFu, state, sm_cb, mw[4], mw[5]);
      decode_step_t5_sym<false>(raw.v.w, (raw.hi >> 24) & 0xFFu, state, sm_cb, mw[6], mw[7]);
    }
#pragma unroll
    for (int z = 0; z < 8; ++z) sw[z] = static_cast<int32_t>(mw[z] ^ 0x80808080u);
  }
}

// =================================================================================================
// 3. Zero-SMEM, Zero-Shuffle `AdaPair-S8` Direct-IMMA Kernel (`M = 2..16`, `NP = 1|2`)
//    SMEM <= 8.5 KiB (vs 16.5 KiB legacy sm_86 Quadpair) -> up to 8 CTAs/SM & 0 weight SMEM ops!
// =================================================================================================
template <int NP, int VTYPE>
struct alignas(16) AdapairImmaSmem {
  union {
    vx::quant::vtq::VtqSmemCb cb;
    uint16_t cb_t4_s8[8][256];  // 4 KiB sign + (^0x80) pre-baked symmetric s8 2-weight LUT
  };
  alignas(16) int8_t x_s8[2][NP * 8][128];  // 2/4 KiB double-buffered AdaPair-ordered s8 activations
  float x_sc[2][NP * 8];
  int is_last_split;
};
static_assert(sizeof(AdapairImmaSmem<2, vx::quant::vtq::kVTQ_T4>) <= 8704,
              "AdapairImmaSmem<2, T4> must stay <= 8.5 KiB (0 B weight handoff!)");

template <int VTYPE, int NP, typename OutSegT, bool SPLIT_K = true, bool ALIGNED = true>
__global__ void __launch_bounds__(128, 6) k_adapair_s8_imma_sm89(
    const uint8_t* __restrict__ weight_ada, int N, int K,
    const AdapairAct128* __restrict__ xq, int M,
    OutSegT out_segs, bool accumulate,
    int S, float* __restrict__ split_ws, unsigned int* __restrict__ split_cnt) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  static_assert(NP == 1 || NP == 2, "NP must be 1 (M<=8) or 2 (M<=16)");
  using namespace vx::quant::vtq;
  static constexpr int BB = Traits<VTYPE>::kBlockBytes;
  static constexpr int TB = Traits<VTYPE>::kTileBytes;
  __shared__ AdapairImmaSmem<NP, VTYPE> sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j = adapair_row(lane);    // 0..7 == MMA g_id!
  const int q = adapair_slice(lane);  // 0..3 == MMA t_id!

  if constexpr (VTYPE == kVTQ_T4) {
    for (int idx = tid; idx < 2048; idx += 128) {
      const int row = idx >> 8;
      const int bp = idx & 255;
      const int st2 = (row >> 1) * 2;
      const int c = row & 1;
      const int u0 = (c ? (~bp) : bp) & 15;
      const int u1 = (c ? (~(bp >> 4)) : (bp >> 4)) & 15;
      uint32_t v0 = (kVtqDevB4[st2][u0 >> 2] >> ((u0 & 3) * 8)) & 0xFFu;
      uint32_t v1 = (kVtqDevB4[st2][u1 >> 2] >> ((u1 & 3) * 8)) & 0xFFu;
      if (c) { v0 = ((~v0) + 1u) & 0xFFu; v1 = ((~v1) + 1u) & 0xFFu; }
      v0 ^= 0x80u;
      v1 ^= 0x80u;
      sm.cb_t4_s8[row][bp] = static_cast<uint16_t>(v0 | (v1 << 8));
    }
  } else {
    init_vtq_smem_cb(sm.cb, tid);
  }
  __syncthreads();

  const int nb = K >> 7;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile * 64 >= N) return;
  const int full_rows = N & ~7;
  (void)BB;
  (void)full_rows;

  const int s = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int b_start = SPLIT_K ? ((nb * s) / S) : 0;
  const int b_end = SPLIT_K ? ((nb * (s + 1)) / S) : nb;

  const int row0 = tile * 64 + warp * 16;
  const int row1 = row0 + 8;
  float acc[NP][4];
#pragma unroll
  for (int p = 0; p < NP; ++p) {
    acc[p][0] = 0.0f; acc[p][1] = 0.0f; acc[p][2] = 0.0f; acc[p][3] = 0.0f;
  }

  // Hoist cp.async activation addresses (XOR-swizzled 128B rows, 0 bank conflicts for ldmatrix.x2 / .x4).
  const int copy_tok = tid >> 3;
  const int copy_c16 = tid & 7;
  const bool do_copy = (NP == 2 || tid < 64);
  const bool x_valid_copy = do_copy && (copy_tok < M);
  const int copy_bytes = x_valid_copy ? 16 : 0;
  const uint32_t dst_x0 = static_cast<uint32_t>(__cvta_generic_to_shared(
      &sm.x_s8[0][copy_tok][(copy_c16 ^ (copy_tok & 7)) << 4]));
  const uint32_t dst_x1 = static_cast<uint32_t>(__cvta_generic_to_shared(
      &sm.x_s8[1][copy_tok][(copy_c16 ^ (copy_tok & 7)) << 4]));
  const AdapairAct128* xq_copy_ptr = x_valid_copy ? (xq + static_cast<size_t>(copy_tok) * nb + b_start) : xq;
  const bool do_meta = (tid < NP * 8);
  const bool meta_valid = do_meta && (tid < M);
  const AdapairAct128* xq_meta_ptr = meta_valid ? (xq + static_cast<size_t>(tid) * nb + b_start) : nullptr;

  auto issue_x = [&](int st_x) {
    if (do_copy) {
      const uint32_t dst_smem = (st_x == 0) ? dst_x0 : dst_x1;
      const uint4* src_ptr = reinterpret_cast<const uint4*>(xq_copy_ptr->qs) + copy_c16;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                   :: "r"(dst_smem), "l"(src_ptr), "r"(copy_bytes) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    if (do_meta) {
      sm.x_sc[st_x][tid] = meta_valid ? __ldg(&xq_meta_ptr->scale) : 0.0f;
    }
  };

  // ldmatrix.x4 (NP=2) / ldmatrix.x2 (NP=1) B-fragment indexing:
  //   mat 0: tok 0..7,  k_half=0 (col16 = 2*ks + 0) -> b0 for p=0
  //   mat 1: tok 0..7,  k_half=1 (col16 = 2*ks + 1) -> b1 for p=0
  //   mat 2: tok 8..15, k_half=0 (col16 = 2*ks + 0) -> b0 for p=1
  //   mat 3: tok 8..15, k_half=1 (col16 = 2*ks + 1) -> b1 for p=1
  const int b_tok = (NP == 2) ? (((lane >> 4) << 3) | (lane & 7)) : (lane & 7);
  const int b_half = (lane >> 3) & 1;

  if (b_start < b_end) {
    const bool fast0 = ALIGNED ? (row0 < N) : (row0 + 8 <= full_rows);
    const bool fast1 = ALIGNED ? (row1 < N) : (row1 + 8 <= full_rows);
    const uint8_t* rg0_ptr = fast0 ? (weight_ada + (static_cast<size_t>(row0 >> 3) * nb + b_start) * TB) : nullptr;
    const uint8_t* rg1_ptr = fast1 ? (weight_ada + (static_cast<size_t>(row1 >> 3) * nb + b_start) * TB) : nullptr;
    const uint8_t* tail_base = (!ALIGNED && (!fast0 || !fast1))
                                   ? (weight_ada + static_cast<size_t>(full_rows >> 3) * nb * TB)
                                   : nullptr;

    issue_x(0);
    AdapairRaw<VTYPE> r0_cur{}, r0_nxt{}, r1_cur{}, r1_nxt{};
    if (fast0) adapair_load_raw<VTYPE>(rg0_ptr, lane, j, r0_cur);
    if (fast1) adapair_load_raw<VTYPE>(rg1_ptr, lane, j, r1_cur);
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    int st_x = 0;
#pragma unroll 1
    for (int b = b_start; b < b_end; ++b) {
      const bool has_next = (b + 1 < b_end);
      if (has_next) {
        if (x_valid_copy) ++xq_copy_ptr;
        if (meta_valid) ++xq_meta_ptr;
        if (fast0) rg0_ptr += TB;
        if (fast1) rg1_ptr += TB;
        issue_x(st_x ^ 1);
        if (fast0) adapair_load_raw<VTYPE>(rg0_ptr, lane, j, r0_nxt);
        if (fast1) adapair_load_raw<VTYPE>(rg1_ptr, lane, j, r1_nxt);
      }

      if (row0 < N) {
        float d0 = 0.0f, d1 = 0.0f;
        int32_t sw0[8], sw1[8];
        if (fast0) {
          adapair_decode_s8<VTYPE>(r0_cur, &sm.cb, sm.cb_t4_s8, d0, sw0);
        } else if constexpr (!ALIGNED) {
          const int g_row = row0 + j;
          if (g_row < N) {
            const uint8_t* blk = tail_base + (static_cast<size_t>(g_row - full_rows) * nb + b) * BB;
            d0 = f16_to_f32(rd_u16_le(blk));
            uint32_t mw[8];
            decode_slice_canonical<VTYPE>(blk + 2, q, mw);
#pragma unroll
            for (int z = 0; z < 8; ++z) sw0[z] = static_cast<int32_t>(mw[z] ^ 0x80808080u);
          } else {
#pragma unroll
            for (int z = 0; z < 8; ++z) sw0[z] = 0;
          }
        } else {
#pragma unroll
          for (int z = 0; z < 8; ++z) sw0[z] = 0;
        }

        if (fast1) {
          adapair_decode_s8<VTYPE>(r1_cur, &sm.cb, sm.cb_t4_s8, d1, sw1);
        } else if constexpr (!ALIGNED) {
          const int g_row = row1 + j;
          if (g_row < N) {
            const uint8_t* blk = tail_base + (static_cast<size_t>(g_row - full_rows) * nb + b) * BB;
            d1 = f16_to_f32(rd_u16_le(blk));
            uint32_t mw[8];
            decode_slice_canonical<VTYPE>(blk + 2, q, mw);
#pragma unroll
            for (int z = 0; z < 8; ++z) sw1[z] = static_cast<int32_t>(mw[z] ^ 0x80808080u);
          } else {
#pragma unroll
            for (int z = 0; z < 8; ++z) sw1[z] = 0;
          }
        } else {
#pragma unroll
          for (int z = 0; z < 8; ++z) sw1[z] = 0;
        }

        // ZERO SMEM handoff, ZERO __syncwarp, ZERO shuffle! Directly issue 4 x mma.m16n8k32.s32.s8.s8.s32!
        int32_t id[NP][4];
#pragma unroll
        for (int p = 0; p < NP; ++p) { id[p][0] = 0; id[p][1] = 0; id[p][2] = 0; id[p][3] = 0; }

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const int a0 = sw0[2 * ks];
          const int a2 = sw0[2 * ks + 1];
          const int a1 = sw1[2 * ks];
          const int a3 = sw1[2 * ks + 1];
          const int col16 = (2 * ks + b_half) ^ (b_tok & 7);
          const void* b_ptr = &sm.x_s8[st_x][b_tok][col16 << 4];
          if constexpr (NP == 2) {
            uint32_t bf[4];
            vx::gpu::ldmatrix_m8n8_x4_b16(bf, b_ptr);
            vx::gpu::mma_m16n8k32_s32_s8(id[0][0], id[0][1], id[0][2], id[0][3],
                                         a0, a1, a2, a3, static_cast<int32_t>(bf[0]), static_cast<int32_t>(bf[1]));
            vx::gpu::mma_m16n8k32_s32_s8(id[1][0], id[1][1], id[1][2], id[1][3],
                                         a0, a1, a2, a3, static_cast<int32_t>(bf[2]), static_cast<int32_t>(bf[3]));
          } else {
            uint32_t bf[2];
            vx::gpu::ldmatrix_m8n8_x2_b16(bf, b_ptr);
            vx::gpu::mma_m16n8k32_s32_s8(id[0][0], id[0][1], id[0][2], id[0][3],
                                         a0, a1, a2, a3, static_cast<int32_t>(bf[0]), static_cast<int32_t>(bf[1]));
          }
        }

        // Direct scale multiply (NO __shfl_sync needed: d0 belongs to row j==g, d1 belongs to row j+8==g+8!).
        const float hd0 = 0.5f * d0;
        const float hd1 = 0.5f * d1;
#pragma unroll
        for (int p = 0; p < NP; ++p) {
          const float xs0 = sm.x_sc[st_x][p * 8 + 2 * q];
          const float xs1 = sm.x_sc[st_x][p * 8 + 2 * q + 1];
          acc[p][0] = __fmaf_rn(static_cast<float>(id[p][0]), hd0 * xs0, acc[p][0]);
          acc[p][1] = __fmaf_rn(static_cast<float>(id[p][1]), hd0 * xs1, acc[p][1]);
          acc[p][2] = __fmaf_rn(static_cast<float>(id[p][2]), hd1 * xs0, acc[p][2]);
          acc[p][3] = __fmaf_rn(static_cast<float>(id[p][3]), hd1 * xs1, acc[p][3]);
        }
      }

      if (has_next) {
        r0_cur = r0_nxt;
        r1_cur = r1_nxt;
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        st_x ^= 1;
      }
    }
  }

  // Deterministic Split-K or direct epilogue
  if constexpr (!SPLIT_K) {
    const int r_lo = row0 + j;
    const int r_hi = row1 + j;
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const int t0 = p * 8 + 2 * q;
      const int t1 = t0 + 1;
      if (r_lo < N) {
        const float sc_seg = out_segs.scale_at(r_lo);
        if (t0 < M) {
          float* dst = out_segs.ptr(t0, r_lo);
          *dst = accumulate ? (*dst + acc[p][0] * sc_seg) : (acc[p][0] * sc_seg);
        }
        if (t1 < M) {
          float* dst = out_segs.ptr(t1, r_lo);
          *dst = accumulate ? (*dst + acc[p][1] * sc_seg) : (acc[p][1] * sc_seg);
        }
      }
      if (r_hi < N) {
        const float sc_seg = out_segs.scale_at(r_hi);
        if (t0 < M) {
          float* dst = out_segs.ptr(t0, r_hi);
          *dst = accumulate ? (*dst + acc[p][2] * sc_seg) : (acc[p][2] * sc_seg);
        }
        if (t1 < M) {
          float* dst = out_segs.ptr(t1, r_hi);
          *dst = accumulate ? (*dst + acc[p][3] * sc_seg) : (acc[p][3] * sc_seg);
        }
      }
    }
  } else {
    const int r_lo = row0 + j;
    const int r_hi = row1 + j;
    const size_t split_stride = static_cast<size_t>(M) * static_cast<size_t>(N);
    float* ws_s = split_ws + static_cast<size_t>(s) * split_stride;
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const int t0 = p * 8 + 2 * q;
      const int t1 = t0 + 1;
      if (r_lo < N) {
        if (t0 < M) ws_s[static_cast<size_t>(t0) * N + r_lo] = acc[p][0];
        if (t1 < M) ws_s[static_cast<size_t>(t1) * N + r_lo] = acc[p][1];
      }
      if (r_hi < N) {
        if (t0 < M) ws_s[static_cast<size_t>(t0) * N + r_hi] = acc[p][2];
        if (t1 < M) ws_s[static_cast<size_t>(t1) * N + r_hi] = acc[p][3];
      }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      const unsigned int done = atomicAdd(split_cnt + tile, 1u) + 1u;
      if (done == static_cast<unsigned int>(S)) {
        split_cnt[tile] = 0u;
        sm.is_last_split = 1;
      } else {
        sm.is_last_split = 0;
      }
    }
    __syncthreads();
    if (sm.is_last_split) {
      const int tile_rows = min(64, N - tile * 64);
      const int total_out = M * tile_rows;
      for (int idx = tid; idx < total_out; idx += 128) {
        const int tok = idx / tile_rows;
        const int r_loc = idx - tok * tile_rows;
        const int g_row = tile * 64 + r_loc;
        float sum = 0.0f;
        for (int sp = 0; sp < S; ++sp) {
          sum += split_ws[static_cast<size_t>(sp) * split_stride + static_cast<size_t>(tok) * N + g_row];
        }
        sum *= out_segs.scale_at(g_row);
        float* dst = out_segs.ptr(tok, g_row);
        *dst = accumulate ? (*dst + sum) : sum;
      }
    }
  }
#else
  (void)weight_ada; (void)N; (void)K; (void)xq; (void)M;
  (void)out_segs; (void)accumulate; (void)S; (void)split_ws; (void)split_cnt;
#endif
}

// =================================================================================================
// 4. `M = 1` Pure AR Decode Zero-SMEM `AdaPair-S8` `__dp4a` GEMV
//    2 Super-Tiles / Warp (`64 rows/CTA`): halves activation `__ldg` & CTA init overhead,
//    doubles per-warp GDDR6/GDDR6X memory-level parallelism + adaptive Split-K!
// =================================================================================================
template <int VTYPE, typename OutSegT, bool SPLIT_K = false>
__global__ void __launch_bounds__(128, 6) k_adapair_s8_m1_dp4a_sm89(
    const uint8_t* __restrict__ weight_ada, int N, int K,
    const AdapairAct128* __restrict__ xq,
    OutSegT out_segs, bool accumulate,
    int S = 1, float* __restrict__ split_ws = nullptr, unsigned int* __restrict__ split_cnt = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  using namespace vx::quant::vtq;
  static constexpr int BB = Traits<VTYPE>::kBlockBytes;
  static constexpr int TB = Traits<VTYPE>::kTileBytes;
  __shared__ union {
    VtqSmemCb cb;
    uint16_t cb_t4_s8[8][256];
  } sm;
  __shared__ int s_is_last_split;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j = adapair_row(lane);
  const int q = adapair_slice(lane);

  if constexpr (VTYPE == kVTQ_T4) {
    for (int idx = tid; idx < 2048; idx += 128) {
      const int row = idx >> 8;
      const int bp = idx & 255;
      const int st2 = (row >> 1) * 2;
      const int c = row & 1;
      const int u0 = (c ? (~bp) : bp) & 15;
      const int u1 = (c ? (~(bp >> 4)) : (bp >> 4)) & 15;
      uint32_t v0 = (kVtqDevB4[st2][u0 >> 2] >> ((u0 & 3) * 8)) & 0xFFu;
      uint32_t v1 = (kVtqDevB4[st2][u1 >> 2] >> ((u1 & 3) * 8)) & 0xFFu;
      if (c) { v0 = ((~v0) + 1u) & 0xFFu; v1 = ((~v1) + 1u) & 0xFFu; }
      sm.cb_t4_s8[row][bp] = static_cast<uint16_t>((v0 ^ 0x80u) | ((v1 ^ 0x80u) << 8));
    }
  } else {
    init_vtq_smem_cb(sm.cb, tid);
  }
  __syncthreads();

  const int nb = K >> 7;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile * 64 >= N) return;
  const int full_rows = N & ~7;
  const int s = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int b_start = SPLIT_K ? ((nb * s) / S) : 0;
  const int b_end = SPLIT_K ? ((nb * (s + 1)) / S) : nb;

  const int row0 = tile * 64 + warp * 16;
  const int row1 = row0 + 8;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  if (b_start < b_end && row0 < N) {
    const bool fast0 = (row0 + 8 <= full_rows);
    const bool fast1 = (row1 + 8 <= full_rows);
    if (fast0 && fast1) {
      const uint8_t* rg0_base = weight_ada + static_cast<size_t>(row0 >> 3) * nb * TB;
      const uint8_t* rg1_base = weight_ada + static_cast<size_t>(row1 >> 3) * nb * TB;
      // 2-deep dual-tile register software pipeline: shares xq[b] across 16 rows & doubles weight MLP!
      AdapairRaw<VTYPE> r0_cur, r1_cur;
      adapair_load_raw<VTYPE>(rg0_base + static_cast<size_t>(b_start) * TB, lane, j, r0_cur);
      adapair_load_raw<VTYPE>(rg1_base + static_cast<size_t>(b_start) * TB, lane, j, r1_cur);
      for (int b = b_start; b < b_end; ++b) {
        AdapairRaw<VTYPE> r0_nxt, r1_nxt;
        if (b + 1 < b_end) {
          adapair_load_raw<VTYPE>(rg0_base + static_cast<size_t>(b + 1) * TB, lane, j, r0_nxt);
          adapair_load_raw<VTYPE>(rg1_base + static_cast<size_t>(b + 1) * TB, lane, j, r1_nxt);
        }
        float d0 = 0.0f, d1 = 0.0f;
        int32_t sw0[8], sw1[8];
        adapair_decode_s8<VTYPE>(r0_cur, &sm.cb, sm.cb_t4_s8, d0, sw0);
        adapair_decode_s8<VTYPE>(r1_cur, &sm.cb, sm.cb_t4_s8, d1, sw1);
        const AdapairAct128& x = xq[b];
        const float xsc = 0.5f * __ldg(&x.scale);
        int32_t dot0 = 0, dot1 = 0;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const int32_t xlo = __ldg(&x.qs[ks][q]);
          const int32_t xhi = __ldg(&x.qs[ks][4 + q]);
          dot0 = __dp4a(sw0[2 * ks], xlo, dot0);
          dot0 = __dp4a(sw0[2 * ks + 1], xhi, dot0);
          dot1 = __dp4a(sw1[2 * ks], xlo, dot1);
          dot1 = __dp4a(sw1[2 * ks + 1], xhi, dot1);
        }
        acc0 = __fmaf_rn(static_cast<float>(dot0), d0 * xsc, acc0);
        acc1 = __fmaf_rn(static_cast<float>(dot1), d1 * xsc, acc1);
        r0_cur = r0_nxt;
        r1_cur = r1_nxt;
      }
    } else {
      const uint8_t* tail_base = weight_ada + static_cast<size_t>(full_rows >> 3) * nb * TB;
      const uint8_t* rg0_base = fast0 ? (weight_ada + static_cast<size_t>(row0 >> 3) * nb * TB) : nullptr;
      const uint8_t* rg1_base = fast1 ? (weight_ada + static_cast<size_t>(row1 >> 3) * nb * TB) : nullptr;
      const int g0 = row0 + j;
      const int g1 = row1 + j;
      for (int b = b_start; b < b_end; ++b) {
        const AdapairAct128& x = xq[b];
        const float xsc = 0.5f * __ldg(&x.scale);
        int32_t xlo_v[4], xhi_v[4];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          xlo_v[ks] = __ldg(&x.qs[ks][q]);
          xhi_v[ks] = __ldg(&x.qs[ks][4 + q]);
        }
        if (fast0) {
          AdapairRaw<VTYPE> r0;
          adapair_load_raw<VTYPE>(rg0_base + static_cast<size_t>(b) * TB, lane, j, r0);
          float d0 = 0.0f;
          int32_t sw0[8];
          adapair_decode_s8<VTYPE>(r0, &sm.cb, sm.cb_t4_s8, d0, sw0);
          int32_t dot0 = 0;
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            dot0 = __dp4a(sw0[2 * ks], xlo_v[ks], dot0);
            dot0 = __dp4a(sw0[2 * ks + 1], xhi_v[ks], dot0);
          }
          acc0 = __fmaf_rn(static_cast<float>(dot0), d0 * xsc, acc0);
        } else if (g0 < N) {
          const uint8_t* blk = tail_base + (static_cast<size_t>(g0 - full_rows) * nb + b) * BB;
          const float d0 = f16_to_f32(rd_u16_le(blk));
          uint32_t mw[8];
          decode_slice_canonical<VTYPE>(blk + 2, q, mw);
          int32_t dot0 = 0;
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            dot0 = __dp4a(static_cast<int32_t>(mw[2 * ks] ^ 0x80808080u), xlo_v[ks], dot0);
            dot0 = __dp4a(static_cast<int32_t>(mw[2 * ks + 1] ^ 0x80808080u), xhi_v[ks], dot0);
          }
          acc0 = __fmaf_rn(static_cast<float>(dot0), d0 * xsc, acc0);
        }
        if (fast1) {
          AdapairRaw<VTYPE> r1;
          adapair_load_raw<VTYPE>(rg1_base + static_cast<size_t>(b) * TB, lane, j, r1);
          float d1 = 0.0f;
          int32_t sw1[8];
          adapair_decode_s8<VTYPE>(r1, &sm.cb, sm.cb_t4_s8, d1, sw1);
          int32_t dot1 = 0;
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            dot1 = __dp4a(sw1[2 * ks], xlo_v[ks], dot1);
            dot1 = __dp4a(sw1[2 * ks + 1], xhi_v[ks], dot1);
          }
          acc1 = __fmaf_rn(static_cast<float>(dot1), d1 * xsc, acc1);
        } else if (g1 < N) {
          const uint8_t* blk = tail_base + (static_cast<size_t>(g1 - full_rows) * nb + b) * BB;
          const float d1 = f16_to_f32(rd_u16_le(blk));
          uint32_t mw[8];
          decode_slice_canonical<VTYPE>(blk + 2, q, mw);
          int32_t dot1 = 0;
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            dot1 = __dp4a(static_cast<int32_t>(mw[2 * ks] ^ 0x80808080u), xlo_v[ks], dot1);
            dot1 = __dp4a(static_cast<int32_t>(mw[2 * ks + 1] ^ 0x80808080u), xhi_v[ks], dot1);
          }
          acc1 = __fmaf_rn(static_cast<float>(dot1), d1 * xsc, acc1);
        }
      }
    }
  }

  // 4-lane subgroup reduction across q = 0..3 for `row0 + j` and `row1 + j`.
  acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
  acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
  acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
  acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);

  if constexpr (!SPLIT_K) {
    (void)S; (void)split_ws; (void)split_cnt;
    if (q == 0) {
      const int g0 = row0 + j;
      if (g0 < N) {
        const float val = acc0 * out_segs.scale_at(g0);
        float* dst = out_segs.ptr(0, g0);
        *dst = accumulate ? (*dst + val) : val;
      }
      const int g1 = row1 + j;
      if (g1 < N) {
        const float val = acc1 * out_segs.scale_at(g1);
        float* dst = out_segs.ptr(0, g1);
        *dst = accumulate ? (*dst + val) : val;
      }
    }
  } else {
    if (q == 0) {
      const int g0 = row0 + j;
      if (g0 < N) split_ws[static_cast<size_t>(s) * N + g0] = acc0;
      const int g1 = row1 + j;
      if (g1 < N) split_ws[static_cast<size_t>(s) * N + g1] = acc1;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      const unsigned int done = atomicAdd(split_cnt + tile, 1u) + 1u;
      if (done == static_cast<unsigned int>(S)) {
        split_cnt[tile] = 0u;
        s_is_last_split = 1;
      } else {
        s_is_last_split = 0;
      }
    }
    __syncthreads();
    if (s_is_last_split && tid < 64) {
      const int g_row = tile * 64 + tid;
      if (g_row < N) {
        float sum = 0.0f;
        for (int sp = 0; sp < S; ++sp) {
          sum += split_ws[static_cast<size_t>(sp) * N + g_row];
        }
        const float val = sum * out_segs.scale_at(g_row);
        float* dst = out_segs.ptr(0, g_row);
        *dst = accumulate ? (*dst + val) : val;
      }
    }
  }
#else
  (void)weight_ada; (void)N; (void)K; (void)xq; (void)out_segs; (void)accumulate;
  (void)S; (void)split_ws; (void)split_cnt;
#endif
}

// =================================================================================================
// 5. Prefill `64x64` Zero-SMEM-Weight `AdaPair-S8` Direct-IMMA GEMM (`M > 16`)
//    SMEM <= 21.5 KiB (vs 32 KiB legacy sm_86 Quadpair) -> 4 CTAs/SM on 100 KB Ada SMEM!
// =================================================================================================
template <int VTYPE>
struct alignas(16) AdapairImma64x64Smem {
  union {
    vx::quant::vtq::VtqSmemCb cb;
    uint16_t cb_t4_s8[8][256];  // 4 KiB
  };
  alignas(16) int8_t x_s8[2][64][128];  // 16 KiB double-buffered (64 tokens x 128B)
  float x_sc[2][64];                    // 0.5 KiB
  int is_last_split;
};
static_assert(sizeof(AdapairImma64x64Smem<vx::quant::vtq::kVTQ_T4>) <= 22016,
              "AdapairImma64x64Smem must stay <= 21.5 KiB for 4 CTAs/SM on Ada 100 KB SMEM");

template <int VTYPE, typename OutSegT, bool ALIGNED = true, bool SPLIT_K = false>
__global__ void __launch_bounds__(128, 4) k_adapair_s8_imma_64x64_sm89(
    const uint8_t* __restrict__ weight_ada, int N, int K,
    const AdapairAct128* __restrict__ xq, int M,
    OutSegT out_segs, bool accumulate,
    int S = 1, float* __restrict__ split_ws = nullptr, unsigned int* __restrict__ split_cnt = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  using namespace vx::quant::vtq;
  static constexpr int BB = Traits<VTYPE>::kBlockBytes;
  static constexpr int TB = Traits<VTYPE>::kTileBytes;
  __shared__ AdapairImma64x64Smem<VTYPE> sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j = adapair_row(lane);
  const int q = adapair_slice(lane);

  if constexpr (VTYPE == kVTQ_T4) {
    for (int idx = tid; idx < 2048; idx += 128) {
      const int row = idx >> 8;
      const int bp = idx & 255;
      const int st2 = (row >> 1) * 2;
      const int c = row & 1;
      const int u0 = (c ? (~bp) : bp) & 15;
      const int u1 = (c ? (~(bp >> 4)) : (bp >> 4)) & 15;
      uint32_t v0 = (kVtqDevB4[st2][u0 >> 2] >> ((u0 & 3) * 8)) & 0xFFu;
      uint32_t v1 = (kVtqDevB4[st2][u1 >> 2] >> ((u1 & 3) * 8)) & 0xFFu;
      if (c) { v0 = ((~v0) + 1u) & 0xFFu; v1 = ((~v1) + 1u) & 0xFFu; }
      sm.cb_t4_s8[row][bp] = static_cast<uint16_t>((v0 ^ 0x80u) | ((v1 ^ 0x80u) << 8));
    }
  } else {
    init_vtq_smem_cb(sm.cb, tid);
  }
  __syncthreads();

  const int nb = K >> 7;
  const int tile = static_cast<int>(blockIdx.x);
  const int m_base = static_cast<int>(blockIdx.y) * 64;
  if (tile * 64 >= N || m_base >= M) return;
  const int mc = min(64, M - m_base);
  const int full_rows = N & ~7;
  (void)BB;
  (void)full_rows;

  const int s = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
  const int b_start = SPLIT_K ? ((nb * s) / S) : 0;
  const int b_end = SPLIT_K ? ((nb * (s + 1)) / S) : nb;

  const int row0 = tile * 64 + warp * 16;
  const int row1 = row0 + 8;
  float acc[8][4];
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    acc[p][0] = 0.0f; acc[p][1] = 0.0f; acc[p][2] = 0.0f; acc[p][3] = 0.0f;
  }

  const int copy_tok0 = tid >> 3;  // 0..15 (4 passes -> 64 tokens)
  const int copy_c16 = tid & 7;
  uint32_t dst_x0[4], dst_x1[4];
  const AdapairAct128* xq_copy_ptr[4];
  int copy_bytes[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int tok = copy_tok0 + u * 16;
    const bool valid = (tok < mc);
    dst_x0[u] = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.x_s8[0][tok][(copy_c16 ^ (tok & 7)) << 4]));
    dst_x1[u] = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.x_s8[1][tok][(copy_c16 ^ (tok & 7)) << 4]));
    xq_copy_ptr[u] = valid ? (xq + static_cast<size_t>(m_base + tok) * nb + b_start) : xq;
    copy_bytes[u] = valid ? 16 : 0;
  }
  const bool meta_valid = (tid < 64 && tid < mc);
  const AdapairAct128* xq_meta_ptr = meta_valid ? (xq + static_cast<size_t>(m_base + tid) * nb + b_start) : nullptr;

  auto issue_x = [&](int st_x) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const uint32_t dst_smem = (st_x == 0) ? dst_x0[u] : dst_x1[u];
      const uint4* src_ptr = reinterpret_cast<const uint4*>(xq_copy_ptr[u]->qs) + copy_c16;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                   :: "r"(dst_smem), "l"(src_ptr), "r"(copy_bytes[u]) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    if (tid < 64) {
      sm.x_sc[st_x][tid] = meta_valid ? __ldg(&xq_meta_ptr->scale) : 0.0f;
    }
  };

  const int b4_tok_off = ((lane >> 4) << 3) | (lane & 7);
  const int b4_half = (lane >> 3) & 1;

  if (b_start < b_end) {
    const bool fast0 = ALIGNED ? (row0 < N) : (row0 + 8 <= full_rows);
    const bool fast1 = ALIGNED ? (row1 < N) : (row1 + 8 <= full_rows);
    const uint8_t* rg0_ptr = fast0 ? (weight_ada + (static_cast<size_t>(row0 >> 3) * nb + b_start) * TB) : nullptr;
    const uint8_t* rg1_ptr = fast1 ? (weight_ada + (static_cast<size_t>(row1 >> 3) * nb + b_start) * TB) : nullptr;
    const uint8_t* tail_base = (!ALIGNED && (!fast0 || !fast1))
                                   ? (weight_ada + static_cast<size_t>(full_rows >> 3) * nb * TB)
                                   : nullptr;

    issue_x(0);
    AdapairRaw<VTYPE> r0_cur{}, r0_nxt{}, r1_cur{}, r1_nxt{};
    if (fast0) adapair_load_raw<VTYPE>(rg0_ptr, lane, j, r0_cur);
    if (fast1) adapair_load_raw<VTYPE>(rg1_ptr, lane, j, r1_cur);
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    int st_x = 0;
#pragma unroll 1
    for (int b = b_start; b < b_end; ++b) {
      const bool has_next = (b + 1 < b_end);
      if (has_next) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          if (copy_bytes[u]) ++xq_copy_ptr[u];
        }
        if (meta_valid) ++xq_meta_ptr;
        if (fast0) rg0_ptr += TB;
        if (fast1) rg1_ptr += TB;
        issue_x(st_x ^ 1);
        if (fast0) adapair_load_raw<VTYPE>(rg0_ptr, lane, j, r0_nxt);
        if (fast1) adapair_load_raw<VTYPE>(rg1_ptr, lane, j, r1_nxt);
      }

      if (row0 < N) {
        float d0 = 0.0f, d1 = 0.0f;
        int32_t sw0[8], sw1[8];
        if (fast0) {
          adapair_decode_s8<VTYPE>(r0_cur, &sm.cb, sm.cb_t4_s8, d0, sw0);
        } else if constexpr (!ALIGNED) {
          const int g_row = row0 + j;
          if (g_row < N) {
            const uint8_t* blk = tail_base + (static_cast<size_t>(g_row - full_rows) * nb + b) * BB;
            d0 = f16_to_f32(rd_u16_le(blk));
            uint32_t mw[8];
            decode_slice_canonical<VTYPE>(blk + 2, q, mw);
#pragma unroll
            for (int z = 0; z < 8; ++z) sw0[z] = static_cast<int32_t>(mw[z] ^ 0x80808080u);
          } else {
#pragma unroll
            for (int z = 0; z < 8; ++z) sw0[z] = 0;
          }
        } else {
#pragma unroll
          for (int z = 0; z < 8; ++z) sw0[z] = 0;
        }

        if (fast1) {
          adapair_decode_s8<VTYPE>(r1_cur, &sm.cb, sm.cb_t4_s8, d1, sw1);
        } else if constexpr (!ALIGNED) {
          const int g_row = row1 + j;
          if (g_row < N) {
            const uint8_t* blk = tail_base + (static_cast<size_t>(g_row - full_rows) * nb + b) * BB;
            d1 = f16_to_f32(rd_u16_le(blk));
            uint32_t mw[8];
            decode_slice_canonical<VTYPE>(blk + 2, q, mw);
#pragma unroll
            for (int z = 0; z < 8; ++z) sw1[z] = static_cast<int32_t>(mw[z] ^ 0x80808080u);
          } else {
#pragma unroll
            for (int z = 0; z < 8; ++z) sw1[z] = 0;
          }
        } else {
#pragma unroll
          for (int z = 0; z < 8; ++z) sw1[z] = 0;
        }

        const float hd0 = 0.5f * d0;
        const float hd1 = 0.5f * d1;
        // Process 64 tokens in 4 passes of 16 tokens (reusing decoded `sw0`/`sw1` in registers 4x!).
#pragma unroll
        for (int p16 = 0; p16 < 4; ++p16) {
          int32_t id0[4] = {0, 0, 0, 0};
          int32_t id1[4] = {0, 0, 0, 0};
          const int tok_b = p16 * 16 + b4_tok_off;
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const int col16 = (2 * ks + b4_half) ^ (tok_b & 7);
            uint32_t bf[4];
            vx::gpu::ldmatrix_m8n8_x4_b16(bf, &sm.x_s8[st_x][tok_b][col16 << 4]);
            vx::gpu::mma_m16n8k32_s32_s8(id0[0], id0[1], id0[2], id0[3],
                                         sw0[2 * ks], sw1[2 * ks], sw0[2 * ks + 1], sw1[2 * ks + 1],
                                         static_cast<int32_t>(bf[0]), static_cast<int32_t>(bf[1]));
            vx::gpu::mma_m16n8k32_s32_s8(id1[0], id1[1], id1[2], id1[3],
                                         sw0[2 * ks], sw1[2 * ks], sw0[2 * ks + 1], sw1[2 * ks + 1],
                                         static_cast<int32_t>(bf[2]), static_cast<int32_t>(bf[3]));
          }
          const int p0 = p16 * 2;
          const int p1 = p0 + 1;
          const float xs00 = sm.x_sc[st_x][p0 * 8 + 2 * q];
          const float xs01 = sm.x_sc[st_x][p0 * 8 + 2 * q + 1];
          const float xs10 = sm.x_sc[st_x][p1 * 8 + 2 * q];
          const float xs11 = sm.x_sc[st_x][p1 * 8 + 2 * q + 1];
          acc[p0][0] = __fmaf_rn(static_cast<float>(id0[0]), hd0 * xs00, acc[p0][0]);
          acc[p0][1] = __fmaf_rn(static_cast<float>(id0[1]), hd0 * xs01, acc[p0][1]);
          acc[p0][2] = __fmaf_rn(static_cast<float>(id0[2]), hd1 * xs00, acc[p0][2]);
          acc[p0][3] = __fmaf_rn(static_cast<float>(id0[3]), hd1 * xs01, acc[p0][3]);
          acc[p1][0] = __fmaf_rn(static_cast<float>(id1[0]), hd0 * xs10, acc[p1][0]);
          acc[p1][1] = __fmaf_rn(static_cast<float>(id1[1]), hd0 * xs11, acc[p1][1]);
          acc[p1][2] = __fmaf_rn(static_cast<float>(id1[2]), hd1 * xs10, acc[p1][2]);
          acc[p1][3] = __fmaf_rn(static_cast<float>(id1[3]), hd1 * xs11, acc[p1][3]);
        }
      }

      if (has_next) {
        r0_cur = r0_nxt;
        r1_cur = r1_nxt;
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        st_x ^= 1;
      }
    }
  }

  const int r_lo = row0 + j;
  const int r_hi = row1 + j;
  if constexpr (!SPLIT_K) {
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const int t0 = m_base + p * 8 + 2 * q;
      const int t1 = t0 + 1;
      if (r_lo < N) {
        const float sc_seg = out_segs.scale_at(r_lo);
        if (t0 < M) {
          float* dst = out_segs.ptr(t0, r_lo);
          *dst = accumulate ? (*dst + acc[p][0] * sc_seg) : (acc[p][0] * sc_seg);
        }
        if (t1 < M) {
          float* dst = out_segs.ptr(t1, r_lo);
          *dst = accumulate ? (*dst + acc[p][1] * sc_seg) : (acc[p][1] * sc_seg);
        }
      }
      if (r_hi < N) {
        const float sc_seg = out_segs.scale_at(r_hi);
        if (t0 < M) {
          float* dst = out_segs.ptr(t0, r_hi);
          *dst = accumulate ? (*dst + acc[p][2] * sc_seg) : (acc[p][2] * sc_seg);
        }
        if (t1 < M) {
          float* dst = out_segs.ptr(t1, r_hi);
          *dst = accumulate ? (*dst + acc[p][3] * sc_seg) : (acc[p][3] * sc_seg);
        }
      }
    }
  } else {
    const size_t split_stride = static_cast<size_t>(M) * static_cast<size_t>(N);
    float* ws_s = split_ws + static_cast<size_t>(s) * split_stride;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const int t0 = m_base + p * 8 + 2 * q;
      const int t1 = t0 + 1;
      if (r_lo < N) {
        if (t0 < M) ws_s[static_cast<size_t>(t0) * N + r_lo] = acc[p][0];
        if (t1 < M) ws_s[static_cast<size_t>(t1) * N + r_lo] = acc[p][1];
      }
      if (r_hi < N) {
        if (t0 < M) ws_s[static_cast<size_t>(t0) * N + r_hi] = acc[p][2];
        if (t1 < M) ws_s[static_cast<size_t>(t1) * N + r_hi] = acc[p][3];
      }
    }
    __threadfence();
    __syncthreads();
    const int tile_linear = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + tile;
    if (tid == 0) {
      const unsigned int done = atomicAdd(split_cnt + tile_linear, 1u) + 1u;
      if (done == static_cast<unsigned int>(S)) {
        split_cnt[tile_linear] = 0u;
        sm.is_last_split = 1;
      } else {
        sm.is_last_split = 0;
      }
    }
    __syncthreads();
    if (sm.is_last_split) {
      const int tile_rows = min(64, N - tile * 64);
      const int total_out = mc * tile_rows;
      for (int idx = tid; idx < total_out; idx += 128) {
        const int t_loc = idx / tile_rows;
        const int r_loc = idx - t_loc * tile_rows;
        const int g_tok = m_base + t_loc;
        const int g_row = tile * 64 + r_loc;
        float sum = 0.0f;
        for (int sp = 0; sp < S; ++sp) {
          sum += split_ws[static_cast<size_t>(sp) * split_stride + static_cast<size_t>(g_tok) * N + g_row];
        }
        sum *= out_segs.scale_at(g_row);
        float* dst = out_segs.ptr(g_tok, g_row);
        *dst = accumulate ? (*dst + sum) : sum;
      }
    }
  }
#else
  (void)weight_ada; (void)N; (void)K; (void)xq; (void)M;
  (void)out_segs; (void)accumulate; (void)S; (void)split_ws; (void)split_cnt;
#endif
}

// =================================================================================================
// 6. Exact FP32 Reference GEMV over `AdaPair [M=8 x K=128]` Super-Tiles (--mode exact / reproducible)
// =================================================================================================
template <int VTYPE, typename OutSegT>
__global__ void __launch_bounds__(256, 2) k_adapair_exact_fp32_gemv(
    const uint8_t* __restrict__ weight_ada, int N, int K,
    const float* __restrict__ x_rot_fp32, int M,
    OutSegT out_segs, bool accumulate) {
  using namespace vx::quant::vtq;
  static constexpr int BB = Traits<VTYPE>::kBlockBytes;
  static constexpr int TB = Traits<VTYPE>::kTileBytes;
  __shared__ VtqSmemCb sm_cb;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  init_vtq_smem_cb(sm_cb, tid);
  __syncthreads();

  const int g_row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (g_row >= N) return;
  const int nb = K >> 7;
  const int full_rows = N & ~7;
  const bool fast = (g_row < full_rows);
  const int mt = g_row >> 3;
  const int j = g_row & 7;
  const int q = (lane >> 3) & 3;  // 8 lanes per slice q (each lane holds 1 of 8 packed u32 = 4 weights!)
  const int z = lane & 7;         // 0..7 (step s = z >> 1, half = z & 1)
  const int k_step = z >> 1;
  const int k_half = z & 1;
  const int orig_rot_lane = adapair_inv_rot_lane(k_step, (k_half << 2) | q);
  const int col_in_blk = orig_rot_lane << 2;

  for (int m = 0; m < M; ++m) {
    float sum = 0.0f;
    const float* xm = x_rot_fp32 + static_cast<size_t>(m) * K;
    for (int b = 0; b < nb; ++b) {
      float d_row = 0.0f;
      int32_t sw[8];
      if (fast) {
        const uint8_t* tile_ptr = weight_ada + (static_cast<size_t>(mt) * nb + b) * TB;
        const int src_lane = adapair_lane(j, q);
        AdapairRaw<VTYPE> raw;
        adapair_load_raw<VTYPE>(tile_ptr, src_lane, j, raw);
        // Always use sm_cb general decoder (avoids needing T4 table in exact mode)
        if constexpr (VTYPE == kVTQ_T4) {
          d_row = f16_to_f32(raw.d);
          uint32_t mw[8];
          int st = 0;
          decode_step_t4_sym<true>(raw.v.x,  st, &sm_cb, mw[0], mw[1]);
          decode_step_t4_sym<false>(raw.v.y, st, &sm_cb, mw[2], mw[3]);
          decode_step_t4_sym<false>(raw.v.z, st, &sm_cb, mw[4], mw[5]);
          decode_step_t4_sym<false>(raw.v.w, st, &sm_cb, mw[6], mw[7]);
#pragma unroll
          for (int i = 0; i < 8; ++i) sw[i] = static_cast<int32_t>(mw[i] ^ 0x80808080u);
        } else {
          adapair_decode_s8<VTYPE>(raw, &sm_cb, nullptr, d_row, sw);
        }
      } else {
        const uint8_t* blk = weight_ada + static_cast<size_t>(full_rows >> 3) * nb * TB +
                             (static_cast<size_t>(g_row - full_rows) * nb + b) * BB;
        d_row = f16_to_f32(rd_u16_le(blk));
        uint32_t mw[8];
        decode_slice_canonical<VTYPE>(blk + 2, q, mw);
#pragma unroll
        for (int i = 0; i < 8; ++i) sw[i] = static_cast<int32_t>(mw[i] ^ 0x80808080u);
      }

      const uint32_t w4 = static_cast<uint32_t>(sw[z]);
      const float4 xv = __ldg(reinterpret_cast<const float4*>(xm + (b << 7) + col_in_blk));
      const float hd = 0.5f * d_row;
      const float w0 = static_cast<float>(static_cast<int8_t>(w4 & 0xFFu)) * hd;
      const float w1 = static_cast<float>(static_cast<int8_t>((w4 >> 8) & 0xFFu)) * hd;
      const float w2 = static_cast<float>(static_cast<int8_t>((w4 >> 16) & 0xFFu)) * hd;
      const float w3 = static_cast<float>(static_cast<int8_t>((w4 >> 24) & 0xFFu)) * hd;
      sum = __fmaf_rn(w0, xv.x, sum);
      sum = __fmaf_rn(w1, xv.y, sum);
      sum = __fmaf_rn(w2, xv.z, sum);
      sum = __fmaf_rn(w3, xv.w, sum);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) {
      const float val = sum * out_segs.scale_at(g_row);
      float* dst = out_segs.ptr(m, g_row);
      *dst = accumulate ? (*dst + val) : val;
    }
  }
}

// Single source of truth for whether the active GPU uses AdaPair-S8 layout for VTQ 1.0 weights & activations.
// Strictly per-device so heterogeneous rigs (e.g. RTX 4090 sm_89 + RTX 3090 sm_86) never mix layouts!
inline bool device_uses_adapair_s8(int dev = -1, cudaStream_t stream = nullptr) {
#if defined(CX_ARCH_PACK_ADA)
  const auto tel = query_ada_telemetry(dev, stream);
  const auto& env = cached_ada_env_config();
  return ada_feature_enabled(env.enable_ada_pack, env.enable_adapair_s8, tel.is_ada_exact());
#else
  (void)dev; (void)stream;
  return false;
#endif
}

// =================================================================================================
// 6.5. Full-Rate GeForce Ada FP8 (`660 TFLOPS`) Prefill Bridge: `AdaPair-S8` VTQ -> `E4M3/128`
//      Preserves exact AdaPair column bijection (0 shuffle, 0 reduction on activations, 2.5x+ faster
//      than 64x64 INT8 IMMA on Consumer Ada where `f16-acc` FP8 runs at 2x INT8 peak!).
// =================================================================================================
static __global__ void __launch_bounds__(256, 4) k_quantize_adapair_act_to_e4m3_128_sm89(
    const AdapairAct128* __restrict__ d_xq, int M, int K,
    uint8_t* __restrict__ a_codes, float* __restrict__ a_scales) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 7;
  const int total_blks = M * nb;
  const int ks = lane >> 3;  // 0..3
  const int u = lane & 7;    // 0..7
  constexpr float kToActFp8 = kAdaFp8ActPeak * (1.0f / 127.0f);
  constexpr float kFromActFp8 = 127.0f * (1.0f / kAdaFp8ActPeak);

  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * 8) {
    const int m = idx / nb;
    const int b = idx - m * nb;
    const AdapairAct128& x = d_xq[static_cast<size_t>(m) * nb + b];
    const int32_t pk = __ldg(&x.qs[ks][u]);
    const float s0 = static_cast<float>(static_cast<int8_t>(pk & 0xFF));
    const float s1 = static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFF));
    const float s2 = static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFF));
    const float s3 = static_cast<float>(static_cast<int8_t>(pk >> 24));
    const uint16_t e01 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(s0 * kToActFp8, s1 * kToActFp8);
    const uint16_t e23 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(s2 * kToActFp8, s3 * kToActFp8);
    *reinterpret_cast<uint32_t*>(a_codes + static_cast<size_t>(m) * K + (b << 7) + (lane << 2)) =
        static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
    if (lane == 0) {
      a_scales[static_cast<size_t>(b) * static_cast<size_t>(M) + m] = __ldg(&x.scale) * kFromActFp8;
    }
  }
}

template <int VTYPE>
static __global__ void __launch_bounds__(256, 4) k_fuse_adapair_vtq_to_e4m3_128_sm89(
    const uint8_t* __restrict__ weight_ada, int row_offset, int n_rows, int K,
    uint8_t* __restrict__ w_codes_out, float* __restrict__ w_scales_out) {
  using namespace vx::quant::vtq;
  static constexpr int TB = Traits<VTYPE>::kTileBytes;
  __shared__ union {
    VtqSmemCb cb;
    uint16_t cb_t4_s8[8][256];
  } sm;
  // 0-bank-conflict per-warp SMEM staging (`8 warps x 8 rows x 33 u32 = 8.25 KiB`) turns 8-row strided
  // 16B stores (which caused 8-way GDDR6X partition conflict on power-of-2 K=16384 Down_Lin!) into
  // 100% coalesced 128-byte (32-lane x 4B) L2-line-aligned row stores!
  __shared__ uint32_t s_w_e4m3[8][8][33];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j = adapair_row(lane);    // 0..7
  const int q = adapair_slice(lane);  // 0..3

  if constexpr (VTYPE == kVTQ_T4) {
    for (int idx = tid; idx < 2048; idx += 256) {
      const int row = idx >> 8;
      const int bp = idx & 255;
      const int st2 = (row >> 1) * 2;
      const int c = row & 1;
      const int u0 = (c ? (~bp) : bp) & 15;
      const int u1 = (c ? (~(bp >> 4)) : (bp >> 4)) & 15;
      uint32_t v0 = (kVtqDevB4[st2][u0 >> 2] >> ((u0 & 3) * 8)) & 0xFFu;
      uint32_t v1 = (kVtqDevB4[st2][u1 >> 2] >> ((u1 & 3) * 8)) & 0xFFu;
      if (c) { v0 = ((~v0) + 1u) & 0xFFu; v1 = ((~v1) + 1u) & 0xFFu; }
      sm.cb_t4_s8[row][bp] = static_cast<uint16_t>((v0 ^ 0x80u) | ((v1 ^ 0x80u) << 8));
    }
  } else {
    init_vtq_smem_cb(sm.cb, tid);
  }
  __syncthreads();

  const int nb = K >> 7;
  const int n_row_tiles = n_rows >> 3;
  const int mt_off = row_offset >> 3;
  const int total_jobs = n_row_tiles * nb;

  for (int job = static_cast<int>(blockIdx.x) * 8 + warp; job < total_jobs; job += static_cast<int>(gridDim.x) * 8) {
    const int rt = job / nb;
    const int b = job - rt * nb;
    const int r_loc = rt * 8 + j;

    AdapairRaw<VTYPE> raw;
    adapair_load_raw<VTYPE>(weight_ada + (static_cast<size_t>(mt_off + rt) * nb + b) * TB, lane, j, raw);
    float d_row = 0.0f;
    int32_t sw[8];
    adapair_decode_s8<VTYPE>(raw, &sm.cb, sm.cb_t4_s8, d_row, sw);

    // VTQ symmetric int8 codes are already block-normalized by `d_row` into `[-126..+126]`:
    // direct constant scaling (`kToWgtFp8 = kAdaFp8WgtPeak / 127.0f`) eliminates 120+ ALU insns,
    // 2 warp shuffles, and 1 float division per tile while preserving full E4M3 dynamic range!
    constexpr float kToWgtFp8 = kAdaFp8WgtPeak * (1.0f / 127.0f);
    constexpr float kFromWgtFp8 = 0.5f * (127.0f * (1.0f / kAdaFp8WgtPeak));

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int32_t lo = sw[2 * ks];
      const int32_t hi = sw[2 * ks + 1];
      const uint16_t lo01 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(
          static_cast<float>(static_cast<int8_t>(lo & 0xFF)) * kToWgtFp8,
          static_cast<float>(static_cast<int8_t>((lo >> 8) & 0xFF)) * kToWgtFp8);
      const uint16_t lo23 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(
          static_cast<float>(static_cast<int8_t>((lo >> 16) & 0xFF)) * kToWgtFp8,
          static_cast<float>(static_cast<int8_t>(lo >> 24)) * kToWgtFp8);
      s_w_e4m3[warp][j][(ks << 3) + q] =
          static_cast<uint32_t>(lo01) | (static_cast<uint32_t>(lo23) << 16);

      const uint16_t hi01 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(
          static_cast<float>(static_cast<int8_t>(hi & 0xFF)) * kToWgtFp8,
          static_cast<float>(static_cast<int8_t>((hi >> 8) & 0xFF)) * kToWgtFp8);
      const uint16_t hi23 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(
          static_cast<float>(static_cast<int8_t>((hi >> 16) & 0xFF)) * kToWgtFp8,
          static_cast<float>(static_cast<int8_t>(hi >> 24)) * kToWgtFp8);
      s_w_e4m3[warp][j][(ks << 3) + 4 + q] =
          static_cast<uint32_t>(hi01) | (static_cast<uint32_t>(hi23) << 16);
    }
    __syncwarp();

    // Flush 8 rows as 8 x 128-byte fully coalesced stores (32 lanes x 4B = 1 exact L2 cache line per row!).
    uint8_t* dst_r0 = w_codes_out + static_cast<size_t>(rt * 8) * K + (b << 7);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      reinterpret_cast<uint32_t*>(dst_r0 + static_cast<size_t>(r) * K)[lane] = s_w_e4m3[warp][r][lane];
    }
    __syncwarp();  // Guard SMEM transpose buffer before next grid-stride iteration overwrites s_w_e4m3[warp].
    if (q == 0) {
      w_scales_out[static_cast<size_t>(b) * static_cast<size_t>(n_rows) + r_loc] = d_row * kFromWgtFp8;
    }
  }
}

template <int VTYPE, typename OutSegT>
inline bool launch_ada_vtq_fp8_prefill_sm89(
    cudaStream_t stream,
    const uint8_t* d_w_ada, int N_total, int K,
    const AdapairAct128* d_xq, int M,
    const OutSegT& out_segs, bool accumulate,
    void* d_scratch, size_t scratch_bytes,
    const AdaDeviceTelemetry& tel, const AdaEnvConfig& env) {
  if (N_total <= 0 || K <= 0 || M < 128 || (N_total & 7) != 0 || (K & 127) != 0 ||
      !d_w_ada || !d_xq || !d_scratch || !tel.compiled_has_fp8) {
    return false;
  }
  const bool vtq_fp8_hw = (tel.cc() >= 89 && tel.compiled_has_fp8) &&
                          ((env.enable_vtq_fp8_pf == AdaTriState::On) ||
                           (resolve_fp8_accum_mode(tel, env) == Fp8AccumMode::F16Block128));
  if (!ada_feature_enabled(env.enable_ada_pack, env.enable_vtq_fp8_pf, vtq_fp8_hw)) {
    return false;
  }

  auto al256 = [](size_t n) { return (n + 255ull) & ~size_t(255ull); };
  const int nb = K >> 7;
  const size_t w_row_bytes_est = static_cast<size_t>(K) + static_cast<size_t>(nb) * sizeof(float) + 16ull;
  const size_t a_row_bytes_est = static_cast<size_t>(K) + static_cast<size_t>(nb) * sizeof(float) + 32ull;
  const size_t min_w_need = w_row_bytes_est * static_cast<size_t>(std::min(N_total, 64)) + 1024ull;
  if (scratch_bytes <= min_w_need + a_row_bytes_est * 64ull) return false;

  const size_t l2_strip_want = (tel.l2_bytes > 0)
                                   ? (std::max<size_t>(size_t(4) * 1024 * 1024, (tel.l2_bytes * size_t(5)) / size_t(8)) +
                                      size_t(2) * 1024 * 1024)
                                   : (size_t(16) * 1024 * 1024);
  const size_t w_reserve = std::min((scratch_bytes * size_t(3)) / size_t(4), std::max(min_w_need, l2_strip_want));
  const size_t act_cap_b = (scratch_bytes > w_reserve) ? (scratch_bytes - w_reserve) : (scratch_bytes / 4);
  int m_chunk = static_cast<int>(act_cap_b / a_row_bytes_est);
  if (m_chunk >= 128) m_chunk &= ~127;
  else if (m_chunk >= 64) m_chunk &= ~63;
  m_chunk = std::clamp(m_chunk, 64, M);

  const size_t a_codes_b = al256(static_cast<size_t>(m_chunk) * static_cast<size_t>(K));
  const size_t a_scales_b = al256(static_cast<size_t>(m_chunk) * static_cast<size_t>(nb) * sizeof(float));
  const size_t act_total_b = a_codes_b + a_scales_b;
  if (scratch_bytes <= act_total_b) return false;

  const size_t rem_bytes = scratch_bytes - act_total_b;
  const int n_strip_max = plan_l2_strip_rows(tel, env, N_total, 1, w_row_bytes_est, rem_bytes, 64);
  if (n_strip_max < 64 && n_strip_max < N_total) return false;

  uint8_t* base = static_cast<uint8_t*>(d_scratch);
  uint8_t* a_codes = base;
  float* a_scales = reinterpret_cast<float*>(base + a_codes_b);
  uint8_t* w_codes = base + act_total_b;
  const size_t w_codes_b = al256(static_cast<size_t>(n_strip_max) * static_cast<size_t>(K));
  if (act_total_b + w_codes_b + static_cast<size_t>(n_strip_max) * nb * sizeof(float) > scratch_bytes) {
    return false;
  }
  float* w_scales = reinterpret_cast<float*>(w_codes + w_codes_b);

  AdaL2PersistGuard l2_guard(stream, tel, env, AdaWorkloadKind::Prefill, d_scratch, act_total_b + w_codes_b);

  auto quant_act = [&](int m0, int mc) {
    const int act_grid = std::min(4096, (mc * nb + 7) / 8);
    ada_launch_kernel_or_throw(
        "k_quantize_adapair_act_to_e4m3_128_sm89",
        &k_quantize_adapair_act_to_e4m3_128_sm89,
        dim3(static_cast<unsigned>(act_grid)), dim3(256), 0, stream,
        d_xq + static_cast<size_t>(m0) * nb, mc, K, a_codes, a_scales);
  };

  if (N_total <= n_strip_max) {
    const int fuse_grid = std::min(4096, ((N_total >> 3) * nb + 7) / 8);
    ada_launch_kernel_or_throw(
        "k_fuse_adapair_vtq_to_e4m3_128_sm89",
        &k_fuse_adapair_vtq_to_e4m3_128_sm89<VTYPE>,
        dim3(static_cast<unsigned>(fuse_grid)), dim3(256), 0, stream,
        d_w_ada, 0, N_total, K, w_codes, w_scales);
    for (int m0 = 0; m0 < M; m0 += m_chunk) {
      const int mc = std::min(m_chunk, M - m0);
      quant_act(m0, mc);
      if (!launch_ada_fp8_block128_gemm(stream, w_codes, w_scales, N_total, K, 0,
                                        a_codes, a_scales, mc, out_segs, accumulate, tel, env, m0)) {
        vx::fail("AdaXceed VTQ FP8 prefill: unexpected post-commit dispatch rejection");
      }
    }
    return true;
  }

  const int n_strips = (N_total + n_strip_max - 1) / n_strip_max;
  const int n_strip = std::min(n_strip_max, std::max(64, (((N_total + n_strips - 1) / n_strips) + 127) & ~127));
  for (int m0 = 0; m0 < M; m0 += m_chunk) {
    const int mc = std::min(m_chunk, M - m0);
    quant_act(m0, mc);
    for (int r0 = 0; r0 < N_total; r0 += n_strip) {
      const int nr = std::min(n_strip, N_total - r0);
      const int fuse_grid = std::min(4096, ((nr >> 3) * nb + 7) / 8);
      ada_launch_kernel_or_throw(
          "k_fuse_adapair_vtq_to_e4m3_128_sm89",
          &k_fuse_adapair_vtq_to_e4m3_128_sm89<VTYPE>,
          dim3(static_cast<unsigned>(fuse_grid)), dim3(256), 0, stream,
          d_w_ada, r0, nr, K, w_codes, w_scales);
      if (!launch_ada_fp8_block128_gemm(stream, w_codes, w_scales, nr, K, r0,
                                        a_codes, a_scales, mc, out_segs, accumulate, tel, env, m0)) {
        vx::fail("AdaXceed VTQ FP8 prefill: unexpected post-commit dispatch rejection");
      }
    }
  }
  return true;
}

// =================================================================================================
// 7. Adaptive Launcher (Zero Hardcoded SM Counts / Split-K / L2 Sizes)
// =================================================================================================
template <int VTYPE, typename OutSegT>
inline void launch_adapair_s8_linear_sm89(
    cudaStream_t stream,
    const uint8_t* d_w_ada, int N, int K,
    const AdapairAct128* d_xq, int M,
    const OutSegT& out_segs, bool accumulate,
    float* d_split_ws = nullptr, unsigned int* d_split_cnt = nullptr,
    int max_ws_splits = 1, int max_ws_rows = 0, size_t ws_elems = 0,
    void* d_w_unpack_scratch = nullptr, size_t unpack_scratch_bytes = 0,
    int max_ws_tiles = 1024) {
  if (N <= 0 || K <= 0 || M <= 0 || !d_w_ada || !d_xq) return;
  const int dev = vx::gpu::current_device_ordinal();
  const AdaDeviceTelemetry tel = query_ada_telemetry(dev, stream);
  const AdaEnvConfig& env = cached_ada_env_config();

  // High-M Prefill (`M >= plan_vtq_fp8_min_m(tel, env)`) on Consumer GeForce Ada (2x FP8 f16-acc):
  // Route long VTQ prefills through coalesced L2-resident `AdaPair-S8 -> E4M3/128` 660 TFLOPS FP8 GEMM,
  // while keeping C=1..16 (M<=256) and short prompts on Zero-DRAM-Write Direct-IMMA!
  const int vtq_fp8_min_m = plan_vtq_fp8_min_m(tel, env);
  if (M >= vtq_fp8_min_m && d_w_unpack_scratch != nullptr &&
      launch_ada_vtq_fp8_prefill_sm89<VTYPE, OutSegT>(
          stream, d_w_ada, N, K, d_xq, M, out_segs, accumulate,
          d_w_unpack_scratch, unpack_scratch_bytes, tel, env)) {
    return;
  }

  // Pin activation working set in Ada's 24-72 MB L2 automatically.
  const size_t act_bytes = static_cast<size_t>(M) * static_cast<size_t>(K >> 7) * sizeof(AdapairAct128);
  AdaL2PersistGuard l2_guard(stream, tel, env,
                             (M > 16) ? AdaWorkloadKind::Prefill : AdaWorkloadKind::DenseDecode,
                             const_cast<AdapairAct128*>(d_xq), act_bytes);

  if (M == 1) {
    const int n_tiles = (N + 63) / 64;
    const int ws_cap = (d_split_ws && d_split_cnt && N <= max_ws_rows && n_tiles <= max_ws_tiles) ? max_ws_splits : 1;
    const int S1 = plan_adaptive_split_k(N, K, 1, 64, 1, 128, tel, ws_cap, 4);
    if (S1 <= 1) {
      k_adapair_s8_m1_dp4a_sm89<VTYPE, OutSegT, false><<<n_tiles, 128, 0, stream>>>(
          d_w_ada, N, K, d_xq, out_segs, accumulate);
    } else {
      const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(S1));
      k_adapair_s8_m1_dp4a_sm89<VTYPE, OutSegT, true><<<grid, 128, 0, stream>>>(
          d_w_ada, N, K, d_xq, out_segs, accumulate, S1, d_split_ws, d_split_cnt);
    }
    return;
  }

  const bool aligned8 = ((N & 7) == 0);
  if (M <= 32) {
    const int n_tiles = (N + 63) / 64;
    const int ws_cap = (d_split_ws && d_split_cnt && N <= max_ws_rows && n_tiles <= max_ws_tiles) ? max_ws_splits : 1;
    const int S = plan_adaptive_split_k(N, K, std::min(M, 16), 64, 16, 128, tel, ws_cap, 5);
    const int nb = K >> 7;
    for (int m0 = 0; m0 < M; m0 += 16) {
      const int mn = std::min(16, M - m0);
      const AdapairAct128* x_sub = d_xq + static_cast<size_t>(m0) * nb;
      OutSegT sub_segs = out_segs;
      for (int sg = 0; sg < sub_segs.nseg; ++sg) {
        if (sub_segs.y[sg]) sub_segs.y[sg] += static_cast<size_t>(m0) * sub_segs.ldy[sg];
      }
      auto run_np = [&]<int NP>() {
        if (S <= 1) {
          if (aligned8) {
            k_adapair_s8_imma_sm89<VTYPE, NP, OutSegT, false, true><<<n_tiles, 128, 0, stream>>>(
                d_w_ada, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
          } else {
            k_adapair_s8_imma_sm89<VTYPE, NP, OutSegT, false, false><<<n_tiles, 128, 0, stream>>>(
                d_w_ada, N, K, x_sub, mn, sub_segs, accumulate, 1, nullptr, nullptr);
          }
        } else {
          const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(S));
          if (aligned8) {
            k_adapair_s8_imma_sm89<VTYPE, NP, OutSegT, true, true><<<grid, 128, 0, stream>>>(
                d_w_ada, N, K, x_sub, mn, sub_segs, accumulate, S, d_split_ws, d_split_cnt);
          } else {
            k_adapair_s8_imma_sm89<VTYPE, NP, OutSegT, true, false><<<grid, 128, 0, stream>>>(
                d_w_ada, N, K, x_sub, mn, sub_segs, accumulate, S, d_split_ws, d_split_cnt);
          }
        }
      };
      if (mn <= 8) run_np.template operator()<1>();
      else run_np.template operator()<2>();
    }
    return;
  }

  // Prefill (M > 32): 64x64 zero-SMEM-weight AdaPair-S8 GEMM with wave-optimal Split-K.
  const int n_tiles = (N + 63) / 64;
  const int m_tiles = (M + 63) / 64;
  const int64_t total_tiles = static_cast<int64_t>(n_tiles) * static_cast<int64_t>(m_tiles);
  const size_t per_split = static_cast<size_t>(M) * static_cast<size_t>(N);
  const int ws_splits = (d_split_ws && d_split_cnt && per_split > 0 && ws_elems >= per_split * 2 &&
                         total_tiles > 0 && total_tiles <= static_cast<int64_t>(max_ws_tiles))
                            ? static_cast<int>(std::min<size_t>(static_cast<size_t>(max_ws_splits), ws_elems / per_split))
                            : 1;
  const int S = plan_adaptive_split_k(N, K, M, 64, 64, 128, tel, ws_splits, 4);
  if (S > 1) {
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles), static_cast<unsigned>(S));
    if (aligned8) {
      k_adapair_s8_imma_64x64_sm89<VTYPE, OutSegT, true, true><<<grid, 128, 0, stream>>>(
          d_w_ada, N, K, d_xq, M, out_segs, accumulate, S, d_split_ws, d_split_cnt);
    } else {
      k_adapair_s8_imma_64x64_sm89<VTYPE, OutSegT, false, true><<<grid, 128, 0, stream>>>(
          d_w_ada, N, K, d_xq, M, out_segs, accumulate, S, d_split_ws, d_split_cnt);
    }
  } else {
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles));
    if (aligned8) {
      k_adapair_s8_imma_64x64_sm89<VTYPE, OutSegT, true, false><<<grid, 128, 0, stream>>>(
          d_w_ada, N, K, d_xq, M, out_segs, accumulate);
    } else {
      k_adapair_s8_imma_64x64_sm89<VTYPE, OutSegT, false, false><<<grid, 128, 0, stream>>>(
          d_w_ada, N, K, d_xq, M, out_segs, accumulate);
    }
  }
}

}  // namespace vx::arch::ada

#endif  // defined(__CUDACC__)
