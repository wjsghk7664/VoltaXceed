#pragma once
// src/arch/ada/ada_xq_fp8_sm89.cuh
// Ada Lovelace (sm_89: RTX 4060 Ti..4090, RTX 6000 Ada, L40S, L4) Full-Rate FP8 E4M3 Block-128 Prefill
// Bridge for ALL 32 XQ v2.2 formats (13 VXQ v2.1 + 13 ATXQ v2 + 6 TXQ v1).
//
// Silicon Atlas Engineering Basis (40-GPU Atlas Verified):
//   - GeForce Ada (RTX 4090..4060 Ti): FP8 E4M3 accF16 = 2,015 F/SM/c (648.9 TFLOPS on RTX 4090 = 2.00x
//     vs accF32 330.2 TFLOPS!), with provably overflow-free per-K=128 FP32 promotion (`peak_w=4.0`, `peak_x=16.0`).
//   - Workstation/DC Ada (RTX 6000 Ada, L40S, 5000 Ada, L4): FP8 E4M3 accF32 = 2,047 F/SM/c (1.00x).
//   - Unpacks XQ strips directly to compact 1 B/elem Block-128 E4M3 + block-major scales `[nb][n_rows]`,
//     pinned inside Ada's 32-96 MiB L2 via `AdaL2PersistGuard`, feeding `launch_ada_fp8_block128_gemm`.
//
// Copyright 2026 CUDAXceed Contributors
// SPDX-License-Identifier: Apache-2.0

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
#include "quant/xq/atxq.h"
#include "quant/xq/txq.h"
#include "quant/xq/vxq.h"

namespace vx::arch::ada {

// Zero-extra-VRAM quantizer directly from rotated linear-R128 INT8 `ActT` (`FitqAct128`) -> Block-128 FP8 E4M3.
// Layout: `a_codes[M, K]` row-major E4M3, `a_scales[K/128, M]` block-major FP32 (`amax / kAdaFp8ActPeak`).
template <typename ActT>
__global__ void __launch_bounds__(256, 4) k_quantize_xq_act128_e4m3_sm89(
    const ActT* __restrict__ xq, int M, int K,
    uint8_t* __restrict__ a_codes, float* __restrict__ a_scales) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 7;
  const int total_blks = M * nb;

  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / nb;
    const int b = idx - r * nb;
    const ActT* xb = xq + static_cast<size_t>(r) * nb + b;
    const float sc_in = __ldg(&xb->scale);
    const uint32_t q4 = static_cast<uint32_t>(__ldg(&xb->qs[lane]));
    const int i0 = static_cast<int>(static_cast<int8_t>(q4 & 0xFFu));
    const int i1 = static_cast<int>(static_cast<int8_t>((q4 >> 8) & 0xFFu));
    const int i2 = static_cast<int>(static_cast<int8_t>((q4 >> 16) & 0xFFu));
    const int i3 = static_cast<int>(static_cast<int8_t>((q4 >> 24) & 0xFFu));
    int qmax = max(max(abs(i0), abs(i1)), max(abs(i2), abs(i3)));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, m));

    const float amax = fabsf(sc_in) * static_cast<float>(qmax);
    const bool valid = (amax > 0.0f) && isfinite(amax);
    const float blk_sc = valid ? (amax * (1.0f / kAdaFp8ActPeak)) : 0.0f;
    const float mult = valid ? (sc_in * (kAdaFp8ActPeak / amax)) : 0.0f;

    const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(static_cast<float>(i0) * mult, static_cast<float>(i1) * mult);
    const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(static_cast<float>(i2) * mult, static_cast<float>(i3) * mult);
    *reinterpret_cast<uint32_t*>(a_codes + static_cast<size_t>(r) * K + (b << 7) + (lane << 2)) =
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    if (lane == 0) {
      a_scales[static_cast<size_t>(b) * static_cast<size_t>(M) + r] = blk_sc;
    }
  }
#else
  (void)xq; (void)M; (void)K; (void)a_codes; (void)a_scales;
#endif
}

// VXQ v2.1 (IDs 80..92, 128B-Aligned Separate-Scale Quadpair) -> Block-128 FP8 E4M3 Strip Unpacker (0 SMEM!).
// Each lane (j, q) owns cols [16*q..+15] and [64+16*q..+15] -> 2 XOR shuffles for 128-elem max + 2x coalesced uint4 writes!
template <int TIER_IDX>
__global__ void __launch_bounds__(256, 4) k_unpack_vxq2_strip_ada_fp8_sm89(
    const uint8_t* __restrict__ W_qp, int N_total, int r_start, int n_strip, int K,
    uint8_t* __restrict__ w_codes_out, float* __restrict__ w_scales_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890)
  constexpr int PB = 32 * xq::trellis_tier_spec(TIER_IDX).qtr_bytes;
  const int nb = K >> 7;
  const int m_tiles_total = N_total >> 3;
  const int m_tiles = n_strip >> 3;
  const int total_tiles = m_tiles * nb;
  const int warp = (static_cast<int>(blockIdx.x) * 8) + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int j = xq::vxq::lane_row(lane);
  const int q = xq::vxq::lane_quadpair(lane);
  const int mt0 = r_start >> 3;
  const uint16_t* sc_plane = reinterpret_cast<const uint16_t*>(W_qp + static_cast<size_t>(m_tiles_total) * nb * PB);

  for (int ti = warp; ti < total_tiles; ti += static_cast<int>(gridDim.x) * 8) {
    const int mt_loc = ti / nb;
    const int b = ti - mt_loc * nb;
    const int mt_g = mt0 + mt_loc;
    uint32_t qw[8];
    xq::decode_tile32_lane_soa_u8<TIER_IDX, true>(
        W_qp + (static_cast<size_t>(mt_g) * nb + b) * PB, lane, xq::vxq::prev_chain_lane(lane), q == 0, qw);
    uint32_t max4 = 0u;
#pragma unroll
    for (int st = 0; st < 8; ++st) {
      qw[st] = xq::u8x4_to_s8x4(TIER_IDX, qw[st]);
      // Exact |s8| via u8 absdiff from 0x80 after XOR 0x80
      const uint32_t ad = __vabsdiffu4(qw[st] ^ 0x80808080u, 0x80808080u);
      max4 = __vmaxu4(max4, ad);
    }
    const uint32_t m01 = max(max4 & 0xFFu, (max4 >> 8) & 0xFFu);
    const uint32_t m23 = max((max4 >> 16) & 0xFFu, (max4 >> 24) & 0xFFu);
    uint32_t qmax = max(m01, m23);
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 4));
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 8));

    const float d = xq::f16_to_f32(__ldg(sc_plane + (static_cast<size_t>(mt_g) * nb + b) * 8 + j));
    const float amax = fabsf(d) * static_cast<float>(qmax);
    const bool valid = (amax > 0.0f) && isfinite(amax);
    const float blk_sc = valid ? (amax * (1.0f / kAdaFp8WgtPeak)) : 0.0f;
    const float mult = valid ? (d * (kAdaFp8WgtPeak / amax)) : 0.0f;

    uint32_t e8[8];
#pragma unroll
    for (int st = 0; st < 8; ++st) {
      const uint32_t s4 = qw[st];
      const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(
          static_cast<float>(static_cast<int8_t>(s4 & 0xFFu)) * mult,
          static_cast<float>(static_cast<int8_t>((s4 >> 8) & 0xFFu)) * mult);
      const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(
          static_cast<float>(static_cast<int8_t>((s4 >> 16) & 0xFFu)) * mult,
          static_cast<float>(static_cast<int8_t>((s4 >> 24) & 0xFFu)) * mult);
      e8[st] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    }
    const int r_loc = mt_loc * 8 + j;
    uint8_t* dst = w_codes_out + static_cast<size_t>(r_loc) * K + (b << 7);
    *reinterpret_cast<uint4*>(dst + 16 * q)      = make_uint4(e8[0], e8[1], e8[2], e8[3]);
    *reinterpret_cast<uint4*>(dst + 64 + 16 * q) = make_uint4(e8[4], e8[5], e8[6], e8[7]);
    if (q == 0) {
      w_scales_out[static_cast<size_t>(b) * static_cast<size_t>(n_strip) + r_loc] = blk_sc;
    }
  }
#else
  (void)W_qp; (void)N_total; (void)r_start; (void)n_strip; (void)K; (void)w_codes_out; (void)w_scales_out;
#endif
}

// ATXQ v2 (IDs 96..108, 128B-Aligned Separate-Scale AdaPair-S8) -> Block-128 FP8 E4M3 Strip Unpacker.
// Uses 8 KiB warp SMEM transpose for 100% coalesced 128B full-sector burst stores!
template <int TIER_IDX>
__global__ void __launch_bounds__(256, 4) k_unpack_atxq_strip_ada_fp8_sm89(
    const uint8_t* __restrict__ W_aligned, int N_total, int r_start, int n_strip, int K,
    uint8_t* __restrict__ w_codes_out, float* __restrict__ w_scales_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890)
  constexpr int PB = 32 * xq::trellis_tier_spec(TIER_IDX).qtr_bytes;
  __shared__ uint32_t sm_out[8][8][32];  // 8 warps x 8 rows x 128 B = 8.0 KiB
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j = xq::atxq::adapair_row(lane);
  const int q = xq::atxq::adapair_slice(lane);
  const int nb = K >> 7;
  const int m_tiles_total = N_total >> 3;
  const int m_tiles = n_strip >> 3;
  const int total_tiles = m_tiles * nb;
  const int mt0 = r_start >> 3;
  const uint16_t* sc_plane = reinterpret_cast<const uint16_t*>(W_aligned + static_cast<size_t>(m_tiles_total) * nb * PB);
  const int r_quarter = lane >> 3;  // 0..3
  const int u4_col = lane & 7;      // 0..7 (8 uint4 = 128 B/row)

  for (int ti = static_cast<int>(blockIdx.x) * 8 + warp; ti < total_tiles; ti += static_cast<int>(gridDim.x) * 8) {
    const int mt_loc = ti / nb;
    const int b = ti - mt_loc * nb;
    const int mt_g = mt0 + mt_loc;
    uint32_t qw[8];
    xq::decode_tile32_lane_soa_u8<TIER_IDX, true>(
        W_aligned + (static_cast<size_t>(mt_g) * nb + b) * PB, lane, xq::atxq::prev_chain_lane(lane), q == 0, qw);
    uint32_t max4 = 0u;
#pragma unroll
    for (int st = 0; st < 8; ++st) {
      qw[st] = xq::u8x4_to_s8x4(TIER_IDX, qw[st]);
      const uint32_t ad = __vabsdiffu4(qw[st] ^ 0x80808080u, 0x80808080u);
      max4 = __vmaxu4(max4, ad);
    }
    const uint32_t m01 = max(max4 & 0xFFu, (max4 >> 8) & 0xFFu);
    const uint32_t m23 = max((max4 >> 16) & 0xFFu, (max4 >> 24) & 0xFFu);
    uint32_t qmax = max(m01, m23);
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 1));
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 2));

    const float d = xq::f16_to_f32(__ldg(sc_plane + (static_cast<size_t>(mt_g) * nb + b) * 8 + j));
    const float amax = fabsf(d) * static_cast<float>(qmax);
    const bool valid = (amax > 0.0f) && isfinite(amax);
    const float blk_sc = valid ? (amax * (1.0f / kAdaFp8WgtPeak)) : 0.0f;
    const float mult = valid ? (d * (kAdaFp8WgtPeak / amax)) : 0.0f;

#pragma unroll
    for (int st = 0; st < 8; ++st) {
      const uint32_t s4 = qw[st];
      const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(
          static_cast<float>(static_cast<int8_t>(s4 & 0xFFu)) * mult,
          static_cast<float>(static_cast<int8_t>((s4 >> 8) & 0xFFu)) * mult);
      const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(
          static_cast<float>(static_cast<int8_t>((s4 >> 16) & 0xFFu)) * mult,
          static_cast<float>(static_cast<int8_t>((s4 >> 24) & 0xFFu)) * mult);
      const int col32 = xq::atxq::adapair_step_col128(q, st) >> 2;
      sm_out[warp][j][col32] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    }
    if (q == 0) {
      w_scales_out[static_cast<size_t>(b) * static_cast<size_t>(n_strip) + (mt_loc * 8 + j)] = blk_sc;
    }
    __syncwarp();
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int r_sub = p * 4 + r_quarter;
      const int r_loc = mt_loc * 8 + r_sub;
      reinterpret_cast<uint4*>(w_codes_out + static_cast<size_t>(r_loc) * K + (b << 7))[u4_col] =
          reinterpret_cast<const uint4*>(sm_out[warp][r_sub])[u4_col];
    }
    __syncwarp();
  }
#else
  (void)W_aligned; (void)N_total; (void)r_start; (void)n_strip; (void)K; (void)w_codes_out; (void)w_scales_out;
#endif
}

// TXQ v1 (IDs 112..117, [16x16] Pure-INT8 IH4 + RowF32 row_scales) -> Block-128 FP8 E4M3 Strip Unpacker.
// 1 warp processes 1 [16 x 128] super-block (8 x [16x16] tiles): exact 128-elem max via 2 XOR shuffles, 0 SMEM spill!
template <int KS>
__global__ void __launch_bounds__(256, 4) k_unpack_txq_strip_ada_fp8_sm89(
    const uint32_t* __restrict__ W_tiles,
    const float* __restrict__ row_scales,
    int r_start, int n_strip, int K,
    uint8_t* __restrict__ w_codes_out, float* __restrict__ w_scales_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890)
  constexpr int N_WORDS = 4 * KS;
  constexpr int BLK_WORDS = 8 * N_WORDS;
  constexpr int BLK_U4 = 8 * KS;
  __shared__ alignas(16) uint32_t sm_w[8][BLK_WORDS];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int nb = K >> 7;
  const int s_start = r_start >> 4;
  const int n_strips = n_strip >> 4;
  const int total_jobs = n_strips * nb;

  const int bs_a = (126 - (g * 8 + t * 2)) * KS;
  const int w0_a = bs_a >> 5;
  const int sh_a = bs_a & 31;
  const int w1_a = (w0_a + 1 == N_WORDS) ? 0 : (w0_a + 1);
  const bool need1_a = (sh_a > 16 - KS);

  const int bs_b = (126 - ((g + 8) * 8 + t * 2)) * KS;
  const int w0_b = bs_b >> 5;
  const int sh_b = bs_b & 31;
  const int w1_b = (w0_b + 1 == N_WORDS) ? 0 : (w0_b + 1);
  const bool need1_b = (sh_b > 16 - KS);

  for (int job = static_cast<int>(blockIdx.x) * 8 + warp; job < total_jobs; job += static_cast<int>(gridDim.x) * 8) {
    const int s_loc = job / nb;
    const int b = job - s_loc * nb;
    const int s_g = s_start + s_loc;
    const uint4* src4 = reinterpret_cast<const uint4*>(
        W_tiles + (static_cast<size_t>(s_g) * nb + b) * BLK_WORDS);
    uint4* dst4 = reinterpret_cast<uint4*>(sm_w[warp]);
    if (lane < BLK_U4) dst4[lane] = __ldcs(src4 + lane);
    if constexpr (BLK_U4 > 32) {
      if (lane + 32 < BLK_U4) dst4[32 + lane] = __ldcs(src4 + 32 + lane);
    }
    __syncwarp();

    uint32_t a0[8], a1[8];
    uint32_t max4_0 = 0u, max4_1 = 0u;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      const uint32_t* tp = sm_w[warp] + kt * N_WORDS;
      const uint32_t bits_a = __funnelshift_r(tp[w0_a], need1_a ? tp[w1_a] : 0u, sh_a);
      a0[kt] = xq::txq::decode_4wt_s8((bits_a >> KS) & 0xFFFFu, bits_a & 0xFFFFu);
      max4_0 = __vmaxu4(max4_0, __vabsdiffu4(a0[kt] ^ 0x80808080u, 0x80808080u));

      const uint32_t bits_b = __funnelshift_r(tp[w0_b], need1_b ? tp[w1_b] : 0u, sh_b);
      a1[kt] = xq::txq::decode_4wt_s8((bits_b >> KS) & 0xFFFFu, bits_b & 0xFFFFu);
      max4_1 = __vmaxu4(max4_1, __vabsdiffu4(a1[kt] ^ 0x80808080u, 0x80808080u));
    }
    __syncwarp();

    auto finish_row = [&](int r_loc, int r_g, const uint32_t (&arr)[8], uint32_t max4) {
      uint32_t qmax = max(max(max4 & 0xFFu, (max4 >> 8) & 0xFFu),
                          max((max4 >> 16) & 0xFFu, (max4 >> 24) & 0xFFu));
      qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 1));
      qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 2));
      const float rs = row_scales ? __ldg(row_scales + r_g) : 1.0f;
      const float amax = fabsf(rs) * static_cast<float>(qmax);
      const bool valid = (amax > 0.0f) && isfinite(amax);
      const float blk_sc = valid ? (amax * (1.0f / kAdaFp8WgtPeak)) : 0.0f;
      const float mult = valid ? (rs * (kAdaFp8WgtPeak / amax)) : 0.0f;
      uint8_t* dst = w_codes_out + static_cast<size_t>(r_loc) * K + (b << 7);
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        const uint32_t s4 = arr[kt];
        const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(
            static_cast<float>(static_cast<int8_t>(s4 & 0xFFu)) * mult,
            static_cast<float>(static_cast<int8_t>((s4 >> 8) & 0xFFu)) * mult);
        const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(
            static_cast<float>(static_cast<int8_t>((s4 >> 16) & 0xFFu)) * mult,
            static_cast<float>(static_cast<int8_t>((s4 >> 24) & 0xFFu)) * mult);
        *reinterpret_cast<uint32_t*>(dst + kt * 16 + t * 4) =
            static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
      }
      if (t == 0) {
        w_scales_out[static_cast<size_t>(b) * static_cast<size_t>(n_strip) + r_loc] = blk_sc;
      }
    };

    finish_row(s_loc * 16 + g,     s_g * 16 + g,     a0, max4_0);
    finish_row(s_loc * 16 + g + 8, s_g * 16 + g + 8, a1, max4_1);
  }
#else
  (void)W_tiles; (void)row_scales; (void)r_start; (void)n_strip; (void)K; (void)w_codes_out; (void)w_scales_out;
#endif
}

// Generic Ada sm_89 L2-Resident Block-128 FP8 Prefill Driver for XQ v2.2 (`VXQ`, `ATXQ`, `TXQ`).
// `unpack_strip_fn(int r0, int n_strip, uint8_t* w_codes, float* w_scales)` emits one strip.
template <typename ActT, typename OutSegT, typename UnpackStripFn>
inline bool launch_xq_ada_fp8_prefill_sm89(
    cudaStream_t stream,
    int N_total, int K, int row_align,
    const __half* d_x_rot_f16, const ActT* d_xq, int M,
    const OutSegT& out_segs, bool accumulate,
    void* d_scratch, size_t scratch_bytes,
    UnpackStripFn&& unpack_strip_fn) {
  const auto tel = query_ada_telemetry(-1, stream);
  const auto& env = cached_ada_env_config();
  if (!tel.is_ada_exact() || !tel.compiled_has_fp8) return false;
  if (!d_scratch || N_total <= 0 || K <= 0 || M <= 0 || (K & 127) != 0 || (N_total % row_align) != 0) return false;
  if (!d_x_rot_f16 && !d_xq) return false;

  auto al256 = [](size_t n) { return (n + 255ull) & ~size_t(255ull); };
  const int nb = K >> 7;
  const size_t row_bytes_fp8 = static_cast<size_t>(K) + static_cast<size_t>(nb) * sizeof(float);
  const size_t min_w_bytes = al256(128ull * K) + al256(128ull * nb * sizeof(float)) + 512ull;
  if (scratch_bytes <= min_w_bytes + 4096ull) return false;

  const int align_strip_init = std::max(128, row_align);
  const int planned_strip = plan_l2_strip_rows(tel, env, N_total, K, /*elem_bytes=*/1, scratch_bytes / 2ull, align_strip_init);
  const int target_strip = std::max(align_strip_init, planned_strip);
  const size_t want_w_bytes = std::max<size_t>(
      min_w_bytes,
      std::min<size_t>(scratch_bytes / 2ull,
                       al256(static_cast<size_t>(target_strip) * K) +
                           al256(static_cast<size_t>(target_strip) * nb * sizeof(float)) + 512ull));

  const size_t all_ac_b = al256(static_cast<size_t>(M) * K);
  const size_t all_as_b = al256(static_cast<size_t>(M) * nb * sizeof(float));
  int m_chunk = M;
  if (all_ac_b + all_as_b + want_w_bytes > scratch_bytes) {
    const size_t act_budget = (scratch_bytes > want_w_bytes + 512ull) ? (scratch_bytes - want_w_bytes - 512ull) : 0ull;
    m_chunk = static_cast<int>(act_budget / row_bytes_fp8);
    if (m_chunk >= 128) m_chunk &= ~127;
    else if (m_chunk >= 64) m_chunk &= ~63;
    else m_chunk &= ~31;
    if (m_chunk < 32 || M < 32) return false;
    m_chunk = std::min(m_chunk, M);
  }
  const size_t ac_b = al256(static_cast<size_t>(m_chunk) * K);
  const size_t as_b = al256(static_cast<size_t>(m_chunk) * nb * sizeof(float));
  const size_t act_total = ac_b + as_b;
  if (scratch_bytes <= act_total + min_w_bytes) return false;

  const size_t w_avail = scratch_bytes - act_total;
  const int align_strip = std::max(128, row_align);
  int strip_rows = static_cast<int>((w_avail - 512ull) / row_bytes_fp8) & ~(align_strip - 1);
  if (strip_rows < align_strip) return false;
  strip_rows = std::min(strip_rows, std::max(align_strip, target_strip));
  if (N_total > strip_rows && ((M + m_chunk - 1) / m_chunk) > 2) return false;

  uint8_t* d_a_codes = static_cast<uint8_t*>(d_scratch);
  float* d_a_scales = reinterpret_cast<float*>(d_a_codes + ac_b);
  uint8_t* d_w_base = d_a_codes + act_total;

  auto quant_act = [&](int m0, int mc) {
    const int q_grid = std::min(2048, (mc * nb + 7) / 8);
    if (d_x_rot_f16) {
      k_quantize_act_e4m3_128_sm89<__half><<<static_cast<unsigned>(q_grid), 256, 0, stream>>>(
          d_x_rot_f16 + static_cast<size_t>(m0) * K, K, mc, K, d_a_codes, d_a_scales);
    } else {
      k_quantize_xq_act128_e4m3_sm89<ActT><<<static_cast<unsigned>(q_grid), 256, 0, stream>>>(
          d_xq + static_cast<size_t>(m0) * nb, mc, K, d_a_codes, d_a_scales);
    }
  };

  if (N_total <= strip_rows) {
    const size_t wc_b = al256(static_cast<size_t>(N_total) * K);
    uint8_t* d_w_codes = d_w_base;
    float* d_w_scales = reinterpret_cast<float*>(d_w_base + wc_b);
    unpack_strip_fn(0, N_total, d_w_codes, d_w_scales);
    AdaL2PersistGuard l2_guard(stream, tel, env, AdaWorkloadKind::Prefill,
                               d_w_codes, wc_b + static_cast<size_t>(N_total) * nb * sizeof(float));
    for (int m0 = 0; m0 < M; m0 += m_chunk) {
      const int mc = std::min(m_chunk, M - m0);
      quant_act(m0, mc);
      launch_ada_fp8_block128_gemm<OutSegT>(
          stream, d_w_codes, d_w_scales, N_total, K, 0,
          d_a_codes, d_a_scales, mc, out_segs, accumulate, tel, env, m0);
    }
  } else {
    for (int m0 = 0; m0 < M; m0 += m_chunk) {
      const int mc = std::min(m_chunk, M - m0);
      quant_act(m0, mc);
      for (int r0 = 0; r0 < N_total; r0 += strip_rows) {
        const int n_strip = std::min(strip_rows, N_total - r0);
        const size_t wc_b = al256(static_cast<size_t>(n_strip) * K);
        uint8_t* d_w_codes = d_w_base;
        float* d_w_scales = reinterpret_cast<float*>(d_w_base + wc_b);
        unpack_strip_fn(r0, n_strip, d_w_codes, d_w_scales);
        AdaL2PersistGuard l2_guard(stream, tel, env, AdaWorkloadKind::Prefill,
                                   d_w_codes, wc_b + static_cast<size_t>(n_strip) * nb * sizeof(float));
        launch_ada_fp8_block128_gemm<OutSegT>(
            stream, d_w_codes, d_w_scales, n_strip, K, r0,
            d_a_codes, d_a_scales, mc, out_segs, accumulate, tel, env, m0);
      }
    }
  }
  return true;
}

}  // namespace vx::arch::ada

#endif  // defined(__CUDACC__)
