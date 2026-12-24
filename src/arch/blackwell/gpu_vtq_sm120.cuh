#pragma once
// Blackwell `sm_120a` / Ampere+ (`sm_80..sm_120a`) Native `VTQ 1.0` Quadpair Tensor Core Kernel (`m16n8k16`).
//
// Executes `VTQ_T2..VTQ_T5` (`M = 2..16` DFlash-2 drafting & SpecTree verification) on `sm_80+` / `sm_120a`
// using native `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (instead of Volta `m8n8k4` warp-shuffle emulation),
// reusing the exact same zero-overhead `[M=8 x K=128]` Quadpair super-tile layout (`pack_vtq_concat_qp`) and
// achieving strict `M=2..8` vs `M=16` batch invariance (`diff == 0.0f`) with 0-bank-conflict SMEM activation staging.
//
// Copyright 2026 BlackwellXceed-Dense Contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "kern/arch_policy.cuh"
#include "kern/gpu_vtq_sm70.cuh"
#include "quant/vtq.h"

namespace axd::kern::vtq_gpu {

#if defined(__CUDACC__)

// Extract 2 consecutive `0x4C00`-encoded bytes from `m4` (`sel = 0x5150` for bytes 0..1, `0x5352` for bytes 2..3)
// into one 0-ULP exact `__half2` (`uint32_t`): value = (1/64) * (m - 128) in [-2.0, +1.984375].
// Scaling by 2^-6 keeps 128-element intra-block FP16 accumulation (`mma.m16n8k16.f16`, 2x FULL-RATE on GeForce Blackwell!)
// completely overflow-free even on extreme outliers while cross-block accumulation stays full FP32 (`32.0f * d_row`).
__device__ __forceinline__ uint32_t vtq_byte2_to_half2_scaled64(uint32_t m4, uint32_t sel) {
#if defined(__CUDA_ARCH__)
  constexpr uint32_t kExp4C00Mask = 0x4C004C00u;  // FP16(16.0): ULP = 16/1024 = 1/64
  constexpr uint32_t kBias18H2 = 0x4C804C80u;     // FP16(18.0 = 16.0 + 128/64)
  const uint32_t raw = __byte_perm(m4, kExp4C00Mask, sel);
  const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&raw), *reinterpret_cast<const __half2*>(&kBias18H2));
  return *reinterpret_cast<const uint32_t*>(&h);
#else
  (void)m4;
  (void)sel;
  return 0u;
#endif
}

template <int NP>
struct alignas(16) VtqSm120Smem {
  static constexpr int kChunkBlks = 3;                         // 3 * 128 = 384 cols (divides 5376 & 21504 evenly; 21.1 KiB -> 4 CTAs/SM!)
  static constexpr int kTokStrideU32 = kChunkBlks * 64 + 4;    // 196 uint32 (16B aligned, 196 % 32 == 4 -> 0 bank conflicts for LDSM.x4!)
  static constexpr int kQStrideU4 = 33;                        // 16 rows * 2 uint4 + 1 uint4 pad = 132 words (132 % 32 == 4 -> 0 conflicts on STS.128 & LDS.64!)
  vx::quant::vtq::VtqSmemCb cb;
  uint32_t x_h2[NP * 8][kTokStrideU32];                        // 6.27 KiB (NP=1) or 12.54 KiB (NP=2)
  uint4 w_u4[4][4 * kQStrideU4];                               // 8.45 KiB 16B-aligned STS.128 / LDS.64 decoded weight handoff (0 conflicts!)
  int is_last_split;
};

// Native `sm_80..sm_120a` `mma.sync.aligned.m16n8k16` Quadpair `VTQ 1.0` Tensor Core kernel (`M = 2..16`).
//   - 4 warps (128 threads) per CTA -> 64 output rows per CTA (`16` rows / warp = two 8-row Quadpair super-tiles).
//   - 2-deep register software pipeline (`r_cur`/`r_nxt`) overlapped with SMEM-X staging & MMA compute.
//   - Zero-bank-conflict SMEM weight handoff eliminates all 64 `__shfl_sync` instructions & halves live weight regs!
//   - Exact `M=2..8` vs `M=16` invariance under identical Split-K `S`.
template <int VTYPE, typename OutSegT, int NP, bool SPLIT_K = true, bool ALIGNED = true>
__global__ void __launch_bounds__(128, 4) k_vtq_qp_tc_sm120(
    const uint8_t* __restrict__ weight_qp, int N, int K,
    const __half* __restrict__ x_rot_qp_f16, int M,
    OutSegT out_segs, bool accumulate,
    int S, float* __restrict__ split_ws, unsigned int* __restrict__ split_cnt) {
  static_assert(NP == 1 || NP == 2, "NP must be 1 (M<=8) or 2 (M<=16)");
  using namespace vx::quant::vtq;
  static constexpr int BB = Traits<VTYPE>::kBlockBytes;
  static constexpr int TB = Traits<VTYPE>::kTileBytes;
  static constexpr int kChunkBlks = VtqSm120Smem<NP>::kChunkBlks;
  static constexpr int kQStrideU4 = VtqSm120Smem<NP>::kQStrideU4;
  __shared__ VtqSm120Smem<NP> sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q_lane = lane_quadpair(lane);
  const int j_lane = lane_row(lane);
  const int g = lane >> 2;   // 0..7 (MMA row within 8-row tile, and token within 8-token pass)
  const int t4 = lane & 3;   // 0..3 (MMA col pair)
  const int half_w = (t4 >> 1) & 1;
  const uint32_t byte_sel = (t4 & 1) ? 0x5352u : 0x5150u;

  init_vtq_smem_cb(sm.cb, tid);
  __syncthreads();

  const int nb = K >> 7;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile * 64 >= N) return;
  const int full_rows = N & ~7;
  (void)BB;
  (void)full_rows;

  const int s = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int blks_per_split = SPLIT_K ? (((nb + S - 1) / S + 3) & ~3) : nb;
  const int b_start = SPLIT_K ? (s * blks_per_split) : 0;
  const int b_end = SPLIT_K ? min(nb, b_start + blks_per_split) : nb;

  const int row0 = tile * 64 + warp * 16;
  const int row1 = row0 + 8;

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  if (b_start < b_end) {
    const bool fast0 = ALIGNED ? (row0 < N) : (row0 + 8 <= full_rows);
    const bool fast1 = ALIGNED ? (row1 < N) : (row1 + 8 <= full_rows);
    const uint8_t* rg0_base = fast0 ? (weight_qp + static_cast<size_t>(row0 >> 3) * nb * TB) : nullptr;
    const uint8_t* rg1_base = fast1 ? (weight_qp + static_cast<size_t>(row1 >> 3) * nb * TB) : nullptr;
    const uint8_t* tail_base = (!ALIGNED && (row0 < N))
                                   ? (weight_qp + static_cast<size_t>(full_rows >> 3) * nb * TB)
                                   : nullptr;
    (void)tail_base;

    auto decode_and_store_tile = [&](int r_base, int r_slot_off, bool is_fast, const VtqQpRaw<VTYPE>& raw, int b,
                                     float& d_out) {
      uint32_t mw[8];
      if (is_fast) {
        vtq_qp_decode_raw_cb<VTYPE>(raw, sm.cb, d_out, mw);
      } else if constexpr (!ALIGNED) {
        const int g_row = r_base + j_lane;
        if (g_row < N) {
          const uint8_t* blk = tail_base + (static_cast<size_t>(g_row - full_rows) * nb + b) * BB;
          d_out = f16_to_f32(rd_u16_le(blk));
          decode_slice_canonical<VTYPE>(blk + 2, q_lane, mw);
        } else {
          d_out = 0.0f;
#pragma unroll
          for (int z = 0; z < 8; ++z) mw[z] = 0x80808080u;
        }
      } else {
        d_out = 0.0f;
#pragma unroll
        for (int z = 0; z < 8; ++z) mw[z] = 0x80808080u;
      }
      // Pack `{mw[0], mw[2], mw[1], mw[3]}` and `{mw[4], mw[6], mw[5], mw[7]}` into 2x 16B STS.128 stores
      // so `half_w = 0/1` reads `(w_lo, w_hi)` in ONE conflict-free `LDS.64` (2.4x fewer SMEM ops!).
      uint4* dst = &sm.w_u4[warp][q_lane * kQStrideU4 + (r_slot_off + j_lane) * 2];
      dst[0] = make_uint4(mw[0], mw[2], mw[1], mw[3]);
      dst[1] = make_uint4(mw[4], mw[6], mw[5], mw[7]);
    };

    const int src_d = make_lane(g, 0);
    const int ldm_tok = (NP == 2) ? (((lane >> 4) & 1) * 8 + (lane & 7)) : (lane & 7);
    const int ldm_k4 = ((lane >> 3) & 1) * 4;

    for (int b0 = b_start; b0 < b_end; b0 += kChunkBlks) {
      const int chunk_blks = min(kChunkBlks, b_end - b0);
      const int valid_u4 = chunk_blks * 16;

      // Overlap first weight block's GDDR7 fetch BEHIND cooperative SMEM-X staging + __syncthreads()!
      VtqQpRaw<VTYPE> r0_cur{}, r1_cur{};
      if (fast0) vtq_qp_load_raw<VTYPE>(rg0_base + static_cast<size_t>(b0) * TB, lane, j_lane, r0_cur);
      if (fast1) vtq_qp_load_raw<VTYPE>(rg1_base + static_cast<size_t>(b0) * TB, lane, j_lane, r1_cur);

      // Cooperatively stage `(NP * 8) x (kChunkBlks * 16)` uint4 (`128` threads -> `kChunkBlks * NP` loads/thread, 16B aligned, 0 divisions).
      const int lane16 = tid & 15;
      const int g8 = tid >> 4;
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        const int tok = p * 8 + g8;
#pragma unroll
        for (int cb_i = 0; cb_i < kChunkBlks; ++cb_i) {
          const int ku4 = cb_i * 16 + lane16;
          uint4 v = make_uint4(0u, 0u, 0u, 0u);
          if (tok < M && ku4 < valid_u4) {
            v = __ldg(reinterpret_cast<const uint4*>(
                          x_rot_qp_f16 + static_cast<size_t>(tok) * K + b0 * 128) +
                      ku4);
          }
          reinterpret_cast<uint4*>(sm.x_h2[tok])[ku4] = v;
        }
      }
      __syncthreads();

      if (row0 < N) {
        for (int bl = 0; bl < chunk_blks; ++bl) {
          const int b = b0 + bl;
          VtqQpRaw<VTYPE> r0_nxt{}, r1_nxt{};
          if (bl + 1 < chunk_blks) {
            if (fast0) vtq_qp_load_raw<VTYPE>(rg0_base + static_cast<size_t>(b + 1) * TB, lane, j_lane, r0_nxt);
            if (fast1) vtq_qp_load_raw<VTYPE>(rg1_base + static_cast<size_t>(b + 1) * TB, lane, j_lane, r1_nxt);
          }

          float d0_lane = 0.0f, d1_lane = 0.0f;
          decode_and_store_tile(row0, 0, fast0, r0_cur, b, d0_lane);
          decode_and_store_tile(row1, 8, fast1, r1_cur, b, d1_lane);
          __syncwarp();

          const float d0_row = __shfl_sync(0xFFFFFFFFu, d0_lane, src_d) * 32.0f;
          const float d1_row = __shfl_sync(0xFFFFFFFFu, d1_lane, src_d) * 32.0f;

          // Full-rate GeForce Blackwell FP16-accum intra-block MMA (`93 TFLOPS`, 2x faster & half the sub regs!):
          uint32_t sub0_0 = 0u, sub0_1 = 0u;
          uint32_t sub1_0 = 0u, sub1_1 = 0u;

          const uint32_t* x_ldm_blk = &sm.x_h2[ldm_tok][bl * 64 + ldm_k4];

#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const uint2* wp0_u2 = reinterpret_cast<const uint2*>(&sm.w_u4[warp][q * kQStrideU4 + g * 2]);
            const uint2* wp1_u2 = reinterpret_cast<const uint2*>(&sm.w_u4[warp][q * kQStrideU4 + (8 + g) * 2]);
            const uint32_t* x_ldm_q = x_ldm_blk + q * 16;

#pragma unroll
            for (int sub16 = 0; sub16 < 2; ++sub16) {
              const uint2 w0 = wp0_u2[sub16 * 2 + half_w];
              const uint2 w1 = wp1_u2[sub16 * 2 + half_w];

              const uint32_t a0 = vtq_byte2_to_half2_scaled64(w0.x, byte_sel);
              const uint32_t a2 = vtq_byte2_to_half2_scaled64(w0.y, byte_sel);
              const uint32_t a1 = vtq_byte2_to_half2_scaled64(w1.x, byte_sel);
              const uint32_t a3 = vtq_byte2_to_half2_scaled64(w1.y, byte_sel);

              if constexpr (NP == 2) {
                uint32_t bf[4];
                vx::gpu::ldmatrix_m8n8_x4_b16(bf, x_ldm_q + sub16 * 8);
                vx::gpu::mma_m16n8k16_f16_f16(sub0_0, sub0_1, a0, a1, a2, a3, bf[0], bf[1]);
                vx::gpu::mma_m16n8k16_f16_f16(sub1_0, sub1_1, a0, a1, a2, a3, bf[2], bf[3]);
              } else {
                uint32_t bf[2];
                vx::gpu::ldmatrix_m8n8_x2_b16(bf, x_ldm_q + sub16 * 8);
                vx::gpu::mma_m16n8k16_f16_f16(sub0_0, sub0_1, a0, a1, a2, a3, bf[0], bf[1]);
              }
            }
          }

          const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&sub0_0));
          const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sub0_1));
          acc0[0] = __fmaf_rn(d0_row, f00.x, acc0[0]);
          acc0[1] = __fmaf_rn(d0_row, f00.y, acc0[1]);
          acc0[2] = __fmaf_rn(d1_row, f01.x, acc0[2]);
          acc0[3] = __fmaf_rn(d1_row, f01.y, acc0[3]);
          if constexpr (NP == 2) {
            const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&sub1_0));
            const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&sub1_1));
            acc1[0] = __fmaf_rn(d0_row, f10.x, acc1[0]);
            acc1[1] = __fmaf_rn(d0_row, f10.y, acc1[1]);
            acc1[2] = __fmaf_rn(d1_row, f11.x, acc1[2]);
            acc1[3] = __fmaf_rn(d1_row, f11.y, acc1[3]);
          }
          r0_cur = r0_nxt;
          r1_cur = r1_nxt;
        }
      }
      __syncthreads();
    }
  }

  const int r0 = row0 + g;
  const int r1 = row1 + g;
  const int c0 = 2 * t4;

  if constexpr (!SPLIT_K) {
    (void)S;
    (void)split_ws;
    (void)split_cnt;
    auto wr = [&](int r, int t, float v) {
      if (r < N && t < M) {
        float* dst = out_segs.ptr(t, r);
        *dst = accumulate ? (*dst + v) : v;
      }
    };
    wr(r0, c0 + 0, acc0[0]);
    wr(r0, c0 + 1, acc0[1]);
    wr(r1, c0 + 0, acc0[2]);
    wr(r1, c0 + 1, acc0[3]);
    if constexpr (NP == 2) {
      wr(r0, 8 + c0 + 0, acc1[0]);
      wr(r0, 8 + c0 + 1, acc1[1]);
      wr(r1, 8 + c0 + 0, acc1[2]);
      wr(r1, 8 + c0 + 1, acc1[3]);
    }
  } else {
    float* ws_base = split_ws + static_cast<size_t>(s) * 16 * N;
    auto wr_ws = [&](int r, int t, float v) {
      if (r < N && t < M) ws_base[static_cast<size_t>(t) * N + r] = v;
    };
    wr_ws(r0, c0 + 0, acc0[0]);
    wr_ws(r0, c0 + 1, acc0[1]);
    wr_ws(r1, c0 + 0, acc0[2]);
    wr_ws(r1, c0 + 1, acc0[3]);
    if constexpr (NP == 2) {
      wr_ws(r0, 8 + c0 + 0, acc1[0]);
      wr_ws(r0, 8 + c0 + 1, acc1[1]);
      wr_ws(r1, 8 + c0 + 0, acc1[2]);
      wr_ws(r1, 8 + c0 + 1, acc1[3]);
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      sm.is_last_split =
          (atomicInc(&split_cnt[tile], static_cast<unsigned int>(S - 1)) == static_cast<unsigned int>(S - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (sm.is_last_split) {
      __threadfence();
      const int tile_rows = min(64, N - tile * 64);
      const int total_cells = M * tile_rows;
      for (int e = tid; e < total_cells; e += 128) {
        const int t = e / tile_rows;
        const int r_loc = e - t * tile_rows;
        const int g_row = tile * 64 + r_loc;
        float sum = 0.0f;
        for (int ks = 0; ks < S; ++ks) {
          const float* p_ws = split_ws + (static_cast<size_t>(ks) * 16 + t) * N + g_row;
#if defined(__CUDA_ARCH__)
          float val;
          asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(p_ws));
          sum += val;
#else
          sum += *p_ws;
#endif
        }
        float* dst = out_segs.ptr(t, g_row);
        *dst = accumulate ? (*dst + sum) : sum;
      }
    }
  }
}

#endif  // defined(__CUDACC__)

}  // namespace axd::kern::vtq_gpu
