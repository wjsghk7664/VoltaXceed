#pragma once
// Blackwell `sm_120a` Native `GGML_NVFP4` (`NVFP4-SP` Super-Tile), `MXFP4`, and `MXFP8` Dense Linear Kernels
// for BlackwellXceed-Dense (`bxd`).
//
// Zero-Extra-VRAM `NVFP4-SP` Super-Tile (`[M=8 x K=64] = 288 B`, 100% 32B-aligned, exact same size as 8 x 36 B):
//   - Bytes [0 .. 31]:   uint8_t d[8][4]    — 32 contiguous FP8 UE4M3 scales (lane = 4*r + sb -> 1 single 32B sector!)
//   - Bytes [32 .. 287]: uint8_t qs[8][32]  — 32 lanes x 8 B (`uint2`) packed FP4 E2M1 nibbles (2 exact 128B sectors!)
//   - Tail rows `>= (N & ~7)` are stored in canonical row-major `36 B` blocks immediately after `(N >> 3) * nb * 288 B`.
//
// Kernel Tiers:
//   1. `k_nvfp4_sp_m1_sm120`: M = 1 GDDR7-saturated GEMV using 1-cycle HW `cvt.rn.f16x2.e2m1x2` + Split-K + per-segment `scale2`.
//   2. `k_nvfp4_sp_tc_sm120`: M = 2..32 batch-invariant (`M=2..8` vs `M=16` vs `M=32` diff == `0.0f`) W4A16 Tensor Core kernel
//      (`NP = 1, 2, 4`) using 1-cycle HW `cvt.rn.f16x2.e2m1x2` + `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (0 weight SMEM, 0 bank conflicts!).
//   3. `k_unpack_nvfp4_strip_f16_sm120`: Bit-exact `__half(e2m1 * ue4m3)` strip unpack (0 ULP error across all 2,032 combos!)
//      for overlapped cuBLAS FP16 Tensor Core prefill (`alpha = out_segs.scale[s]` = exact FP32 `weight_scale_2`!).
//   4. `k_unpack_mxfp4_strip_f16_sm120` & `k_unpack_mxfp8_strip_f16_sm120` + exact GEMV for `MXFP4` and 50L QAT `MXFP8` Vision!
//   5. `k_dequant_nvfp4_rows_f32`: Fast GPU batch canonical `GGML_NVFP4` embedding lookup (4K-32K Prefill & CUDA Graph Decode).
//
// Copyright 2026 BlackwellXceed-Dense Contributors
// SPDX-License-Identifier: Apache-2.0

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "kern/arch_policy.cuh"
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>

#include "quant/nvfp4.h"

namespace axd::kern::nvfp4_gpu {

inline constexpr int kNvfp4BlockBytes = 36;
inline constexpr int kNvfp4TileBytes = 288;  // 8 * 36 = 32 (scales) + 256 (payload)

// Pack concatenated canonical `GGML_NVFP4` segments (`[total_rows, nb * 64]`) into zero-overhead
// `[8 rows x 64 cols] = 288 B` `NVFP4-SP` super-tiles (tail rows `>= (total_rows & ~7)` stay canonical).
inline void pack_nvfp4_concat_sp(std::span<const std::pair<const uint8_t*, int>> segs,
                                 size_t src_rb, uint8_t* dst, int nb) {
  int total_rows = 0;
  for (const auto& sg : segs) total_rows += sg.second;
  if (total_rows <= 0 || nb <= 0) return;

  auto row_ptr = [&](int g_row) -> const uint8_t* {
    int rem = g_row;
    for (const auto& sg : segs) {
      if (rem < sg.second) return sg.first + static_cast<size_t>(rem) * src_rb;
      rem -= sg.second;
    }
    return segs.back().first;
  };

  const int m_tiles = total_rows >> 3;
  const size_t tile_row_bytes = static_cast<size_t>(nb) * kNvfp4TileBytes;
  for (int mt = 0; mt < m_tiles; ++mt) {
    const uint8_t* rows8[8];
    for (int r = 0; r < 8; ++r) rows8[r] = row_ptr(mt * 8 + r);
    for (int b = 0; b < nb; ++b) {
      uint8_t* td = dst + static_cast<size_t>(mt) * tile_row_bytes + static_cast<size_t>(b) * kNvfp4TileBytes;
      uint8_t* sc_dst = td;
      uint8_t* qs_dst = td + 32;
      for (int r = 0; r < 8; ++r) {
        const uint8_t* blk = rows8[r] + static_cast<size_t>(b) * kNvfp4BlockBytes;
        std::memcpy(sc_dst + r * 4, blk, 4);
        std::memcpy(qs_dst + r * 32, blk + 4, 32);
      }
    }
  }

  const int r_tail = m_tiles * 8;
  if (r_tail < total_rows) {
    const size_t row_b = static_cast<size_t>(nb) * kNvfp4BlockBytes;
    uint8_t* tail_dst = dst + static_cast<size_t>(m_tiles) * tile_row_bytes;
    for (int r = r_tail; r < total_rows; ++r) {
      std::memcpy(tail_dst + static_cast<size_t>(r - r_tail) * row_b, row_ptr(r), row_b);
    }
  }
}

inline void pack_nvfp4_sp(const uint8_t* src, int nrows, size_t src_rb, uint8_t* dst, int nb) {
  const std::pair<const uint8_t*, int> one{src, nrows};
  pack_nvfp4_concat_sp(std::span<const std::pair<const uint8_t*, int>>(&one, 1), src_rb, dst, nb);
}

#if defined(__CUDACC__)

// Branch-free bit-exact device `UE4M3` -> FP32 scale (`sm_89+/sm_120a` HW `cvt.rn.f16x2.e4m3x2` + `max.f16x2 0`).
__device__ __forceinline__ float ue4m3_to_f32_dev(uint8_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const uint32_t u = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(static_cast<uint16_t>(b));
  return __low2float(*reinterpret_cast<const __half2*>(&u));
#else
  const uint8_t u = b & 0x7Fu;
  if (u == 0x7Fu) return 0.0f;
  return vx::quant::nvfp4::ue4m3_to_f32(u);
#endif
}

// Branch-free bit-exact device `UE4M3` -> `__half2` duplicated scale `(d, d)` on `sm_89+/sm_120a`.
__device__ __forceinline__ __half2 ue4m3_to_half2_dev(uint8_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const uint16_t dup = static_cast<uint16_t>(b) | (static_cast<uint16_t>(b) << 8);
  const uint32_t u = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(dup);
  return *reinterpret_cast<const __half2*>(&u);
#else
  const uint8_t u = b & 0x7Fu;
  if (u == 0x7Fu) return __float2half2_rn(0.0f);
  return __float2half2_rn(vx::quant::nvfp4::ue4m3_to_f32(u));
#endif
}

// 1-cycle HW FP4 E2M1x2 -> `__half2` (via `arch_policy.cuh` `cvt.rn.f16x2.e2m1x2` on `sm_120a`).
__device__ __forceinline__ __half2 fp4x2_to_half2(uint8_t packed2) {
  const uint32_t u = vx::gpu::cvt_e2m1x2_to_f16x2_u32(packed2);
  return *reinterpret_cast<const __half2*>(&u);
}

// Fast coalesced FP32 `[M, ldx]` -> FP16 `[M, K]` row cast for unrotated Blackwell FP4/FP8 activations.
static __global__ void __launch_bounds__(256, 4) k_cast_f32_to_f16_rows(
    const float* __restrict__ src, int ldx, int M, int K, __half* __restrict__ dst) {
  const size_t total = static_cast<size_t>(M) * static_cast<size_t>(K);
  const size_t idx0 = (static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x) * 2;
  if (idx0 + 1 < total && ldx == K && (K & 1) == 0) {
    const float2 v = *reinterpret_cast<const float2*>(src + idx0);
    const float x0 = isfinite(v.x) ? fminf(65504.0f, fmaxf(-65504.0f, v.x)) : 0.0f;
    const float x1 = isfinite(v.y) ? fminf(65504.0f, fmaxf(-65504.0f, v.y)) : 0.0f;
    *reinterpret_cast<__half2*>(dst + idx0) = __floats2half2_rn(x0, x1);
    return;
  }
  for (size_t i = idx0; i < idx0 + 2 && i < total; ++i) {
    const size_t m = i / static_cast<size_t>(K);
    const size_t k = i - m * static_cast<size_t>(K);
    float v = src[m * static_cast<size_t>(ldx) + k];
    v = isfinite(v) ? fminf(65504.0f, fmaxf(-65504.0f, v)) : 0.0f;
    dst[i] = __float2half_rn(v);
  }
}

inline void launch_cast_f32_to_f16_rows(cudaStream_t stream, const float* d_src, int ldx, int M, int K, __half* d_dst) {
  const size_t total = static_cast<size_t>(M) * static_cast<size_t>(K);
  if (total == 0 || !d_src || !d_dst) return;
  const unsigned grid = static_cast<unsigned>((total + 511) / 512);
  k_cast_f32_to_f16_rows<<<grid, 256, 0, stream>>>(d_src, ldx, M, K, d_dst);
}

// Fast GPU-side batch canonical `GGML_NVFP4` embedding row dequantizer -> FP32 `[M, K]` (scaled by `scale2 * embd_scale`).
static __global__ void __launch_bounds__(256, 4) k_dequant_nvfp4_rows_f32(
    const uint8_t* __restrict__ raw_rows, int M, int K, float total_scale, float* __restrict__ dst_f32) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 6;
  const int total_blks = M * nb;
  const int sb = lane >> 3;       // 0..3 (16-elem sub-block)
  const int byte_in_sb = lane & 7;  // 0..7 (2 elems per lane -> 32 lanes = 64 elems!)

  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * 8) {
    const uint8_t* blk = raw_rows + static_cast<size_t>(idx) * kNvfp4BlockBytes;
    const float sc = ue4m3_to_f32_dev(blk[sb]) * total_scale;
    const uint8_t qbyte = blk[4 + lane];
    const float2 fv = __half22float2(fp4x2_to_half2(qbyte));
    float* out = dst_f32 + static_cast<size_t>(idx) * 64 + sb * 16 + byte_in_sb * 2;
    out[0] = fv.x * sc;
    out[1] = fv.y * sc;
  }
}

inline bool launch_dequant_nvfp4_rows_f32(cudaStream_t stream, const uint8_t* d_raw_rows, int M, int K,
                                          float scale2, float embd_scale, float* d_dst_f32) {
  if (!d_raw_rows || !d_dst_f32 || M <= 0 || K <= 0 || (K & 63) != 0) return false;
  const int total_blks = M * (K >> 6);
  const int grid = std::min(2048, (total_blks + 7) / 8);
  k_dequant_nvfp4_rows_f32<<<grid, 256, 0, stream>>>(d_raw_rows, M, K, scale2 * embd_scale, d_dst_f32);
  return true;
}

// Unified-Memory / Full-VRAM Zero-Copy GPU Token-ID Gather + `NVFP4` Dequant (+ optional Fused Weightless Embed-RMSNorm):
// Eliminates per-step CPU row gather, `h_embd_raw_pin` H2D DMA, `cudaEventRecord` spin-wait, and 2nd `k_rmsnorm_rows` pass,
// and executes 100% inside CUDA Graphs on both `HybridDenseEngine` (`d_step_meta->tokens`) and `DFlashDrafter` (`&d_step_meta->root_token`)!
template <bool FUSE_RMSNORM>
static __global__ void __launch_bounds__(256, 4) k_gather_dequant_nvfp4_embd_f32(
    const uint8_t* __restrict__ embd_table, int n_vocab,
    const int32_t* __restrict__ token_ids, int M, int K,
    float pre_scale, float post_scale, float rms_eps, float* __restrict__ dst_f32) {
  __shared__ float s_wsum[8];
  __shared__ float s_row_f32[FUSE_RMSNORM ? 8192 : 1];

  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 6;
  const int sb = lane >> 3;         // 0..3
  const int byte_in_sb = lane & 7;  // 0..7

  int32_t tok = token_ids[m];
  if (tok < 0 || tok >= n_vocab) tok = 0;
  const uint8_t* row_raw = embd_table + static_cast<size_t>(tok) * static_cast<size_t>(nb) * kNvfp4BlockBytes;
  float* out_row = dst_f32 + static_cast<size_t>(m) * K;

  if constexpr (!FUSE_RMSNORM) {
    (void)s_wsum;
    (void)s_row_f32;
    (void)post_scale;
    (void)rms_eps;
    for (int b = warp; b < nb; b += 8) {
      const uint8_t* blk = row_raw + static_cast<size_t>(b) * kNvfp4BlockBytes;
      const float sc = ue4m3_to_f32_dev(blk[sb]) * pre_scale;
      const float2 fv = __half22float2(fp4x2_to_half2(blk[4 + lane]));
      const int col = b * 64 + sb * 16 + byte_in_sb * 2;
      out_row[col + 0] = fv.x * sc;
      out_row[col + 1] = fv.y * sc;
    }
  } else {
    const bool use_smem = (K <= 8192);
    float* buf = use_smem ? s_row_f32 : out_row;
    float sum_sq = 0.0f;
    for (int b = warp; b < nb; b += 8) {
      const uint8_t* blk = row_raw + static_cast<size_t>(b) * kNvfp4BlockBytes;
      const float sc = ue4m3_to_f32_dev(blk[sb]) * pre_scale;
      const float2 fv = __half22float2(fp4x2_to_half2(blk[4 + lane]));
      const float v0 = fv.x * sc;
      const float v1 = fv.y * sc;
      const int col = b * 64 + sb * 16 + byte_in_sb * 2;
      buf[col + 0] = v0;
      buf[col + 1] = v1;
      sum_sq = __fmaf_rn(v0, v0, sum_sq);
      sum_sq = __fmaf_rn(v1, v1, sum_sq);
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, mask);
    }
    if (lane == 0) s_wsum[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < 8) ? s_wsum[lane] : 0.0f;
#pragma unroll
      for (int mask = 4; mask > 0; mask >>= 1) {
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, mask);
      }
      if (lane == 0) s_wsum[0] = rsqrtf(tot / static_cast<float>(K) + rms_eps) * post_scale;
    }
    __syncthreads();
    const float inv_rms = s_wsum[0];
    for (int i = tid * 2; i < K; i += 512) {
      const float2 v = *reinterpret_cast<const float2*>(buf + i);
      *reinterpret_cast<float2*>(out_row + i) = make_float2(v.x * inv_rms, v.y * inv_rms);
    }
  }
}

inline bool launch_gather_dequant_nvfp4_embd_f32(cudaStream_t stream,
                                                 const uint8_t* d_embd_table, int n_vocab,
                                                 const int32_t* d_token_ids, int M, int K,
                                                 float scale2, float embd_scale,
                                                 bool fuse_weightless_rmsnorm, float rms_eps,
                                                 float* d_dst_f32) {
  if (!d_embd_table || !d_token_ids || !d_dst_f32 || n_vocab <= 0 || M <= 0 || K <= 0 || (K & 63) != 0) {
    return false;
  }
  const unsigned grid = static_cast<unsigned>(M);
  if (fuse_weightless_rmsnorm) {
    k_gather_dequant_nvfp4_embd_f32<true><<<grid, 256, 0, stream>>>(
        d_embd_table, n_vocab, d_token_ids, M, K, scale2, embd_scale, rms_eps, d_dst_f32);
  } else {
    k_gather_dequant_nvfp4_embd_f32<false><<<grid, 256, 0, stream>>>(
        d_embd_table, n_vocab, d_token_ids, M, K, scale2 * embd_scale, 1.0f, 0.0f, d_dst_f32);
  }
  return true;
}

// ---- Tier 1: `M = 1` Blackwell `NVFP4-SP` GDDR7-Saturated Decode GEMV ----
// 4 warps (128 threads) = 32 output rows / CTA; each warp computes 8 rows via 100% coalesced 32B scale + 256B weight loads.
template <typename OutSegT, bool SPLIT_K = true, bool ALIGNED = true>
__global__ void __launch_bounds__(128, 6) k_nvfp4_sp_m1_sm120(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const __half* __restrict__ x_f16,
    OutSegT out_segs, bool accumulate,
    int S, float* __restrict__ split_ws, unsigned int* __restrict__ split_cnt) {
  __shared__ int s_is_last_split;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r_loc = lane >> 2;  // 0..7
  const int sb = lane & 3;      // 0..3 (16-elem sub-block)

  const int nb = K >> 6;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile * 32 >= N) return;
  const int full_rows = N & ~7;
  const int s = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int b_start = SPLIT_K ? ((s * nb) / S) : 0;
  const int b_end = SPLIT_K ? (((s + 1) * nb) / S) : nb;

  const int row0 = tile * 32 + warp * 8;
  const int g_row = row0 + r_loc;
  float acc = 0.0f;

  if (b_start < b_end && row0 < N) {
    const bool fast_sp = ALIGNED ? true : (row0 + 8 <= full_rows);
    const uint4* x_u4_base = reinterpret_cast<const uint4*>(x_f16);
    if (fast_sp) {
      const uint8_t* rg_base = weight_sp + static_cast<size_t>(row0 >> 3) * nb * kNvfp4TileBytes;
      // 2-deep register software pipeline with streaming `L1::no_allocate` weight loads (zero L1 activation eviction!):
      const uint8_t* tp0 = rg_base + static_cast<size_t>(b_start) * kNvfp4TileBytes;
      uint8_t sc_cur = vx::gpu::ld_nc_noalloc_u8(tp0 + lane);
      uint2 q2_cur = vx::gpu::ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(tp0 + 32) + lane);
      for (int b = b_start; b < b_end; ++b) {
        uint8_t sc_nxt = 0u;
        uint2 q2_nxt = make_uint2(0u, 0u);
        if (b + 1 < b_end) {
          const uint8_t* tp_n = rg_base + static_cast<size_t>(b + 1) * kNvfp4TileBytes;
          sc_nxt = vx::gpu::ld_nc_noalloc_u8(tp_n + lane);
          q2_nxt = vx::gpu::ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(tp_n + 32) + lane);
        }
        const float sc = ue4m3_to_f32_dev(sc_cur);
        const uint4 x0 = __ldg(x_u4_base + static_cast<size_t>(b) * 8 + sb * 2 + 0);
        const uint4 x1 = __ldg(x_u4_base + static_cast<size_t>(b) * 8 + sb * 2 + 1);

        uint32_t w0_u, w1_u, w2_u, w3_u, w4_u, w5_u, w6_u, w7_u;
        vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(q2_cur.x & 0xFFFFu), w0_u, w1_u);
        vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(q2_cur.x >> 16), w2_u, w3_u);
        vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(q2_cur.y & 0xFFFFu), w4_u, w5_u);
        vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(q2_cur.y >> 16), w6_u, w7_u);
        const __half2 w0 = *reinterpret_cast<const __half2*>(&w0_u);
        const __half2 w1 = *reinterpret_cast<const __half2*>(&w1_u);
        const __half2 w2 = *reinterpret_cast<const __half2*>(&w2_u);
        const __half2 w3 = *reinterpret_cast<const __half2*>(&w3_u);
        const __half2 w4 = *reinterpret_cast<const __half2*>(&w4_u);
        const __half2 w5 = *reinterpret_cast<const __half2*>(&w5_u);
        const __half2 w6 = *reinterpret_cast<const __half2*>(&w6_u);
        const __half2 w7 = *reinterpret_cast<const __half2*>(&w7_u);

        __half2 h0 = __hmul2(w0, *reinterpret_cast<const __half2*>(&x0.x));
        __half2 h1 = __hmul2(w1, *reinterpret_cast<const __half2*>(&x0.y));
        h0 = __hfma2(w2, *reinterpret_cast<const __half2*>(&x0.z), h0);
        h1 = __hfma2(w3, *reinterpret_cast<const __half2*>(&x0.w), h1);
        h0 = __hfma2(w4, *reinterpret_cast<const __half2*>(&x1.x), h0);
        h1 = __hfma2(w5, *reinterpret_cast<const __half2*>(&x1.y), h1);
        h0 = __hfma2(w6, *reinterpret_cast<const __half2*>(&x1.z), h0);
        h1 = __hfma2(w7, *reinterpret_cast<const __half2*>(&x1.w), h1);

        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        acc = __fmaf_rn(sc, (f0.x + f0.y) + (f1.x + f1.y), acc);
        sc_cur = sc_nxt;
        q2_cur = q2_nxt;
      }
    } else if constexpr (!ALIGNED) {
      if (g_row < N) {
        const uint8_t* tail_base = weight_sp + static_cast<size_t>(full_rows >> 3) * nb * kNvfp4TileBytes;
        const uint8_t* row_p = tail_base + static_cast<size_t>(g_row - full_rows) * nb * kNvfp4BlockBytes;
        for (int b = b_start; b < b_end; ++b) {
          const uint8_t* blk = row_p + static_cast<size_t>(b) * kNvfp4BlockBytes;
          const float sc = ue4m3_to_f32_dev(__ldg(blk + sb));
          const uint8_t* q8 = blk + 4 + sb * 8;
          const uint4 x0 = __ldg(x_u4_base + static_cast<size_t>(b) * 8 + sb * 2 + 0);
          const uint4 x1 = __ldg(x_u4_base + static_cast<size_t>(b) * 8 + sb * 2 + 1);
          __half2 h0 = __hmul2(fp4x2_to_half2(q8[0]), *reinterpret_cast<const __half2*>(&x0.x));
          __half2 h1 = __hmul2(fp4x2_to_half2(q8[1]), *reinterpret_cast<const __half2*>(&x0.y));
          h0 = __hfma2(fp4x2_to_half2(q8[2]), *reinterpret_cast<const __half2*>(&x0.z), h0);
          h1 = __hfma2(fp4x2_to_half2(q8[3]), *reinterpret_cast<const __half2*>(&x0.w), h1);
          h0 = __hfma2(fp4x2_to_half2(q8[4]), *reinterpret_cast<const __half2*>(&x1.x), h0);
          h1 = __hfma2(fp4x2_to_half2(q8[5]), *reinterpret_cast<const __half2*>(&x1.y), h1);
          h0 = __hfma2(fp4x2_to_half2(q8[6]), *reinterpret_cast<const __half2*>(&x1.z), h0);
          h1 = __hfma2(fp4x2_to_half2(q8[7]), *reinterpret_cast<const __half2*>(&x1.w), h1);
          const float2 f0 = __half22float2(h0);
          const float2 f1 = __half22float2(h1);
          acc = __fmaf_rn(sc, (f0.x + f0.y) + (f1.x + f1.y), acc);
        }
      }
    }
  }

  acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
  acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);

  if constexpr (!SPLIT_K) {
    (void)S;
    (void)split_ws;
    (void)split_cnt;
    if (sb == 0 && g_row < N) {
      const float val = acc * out_segs.scale_at(g_row);
      float* dst = out_segs.ptr(0, g_row);
      *dst = accumulate ? (*dst + val) : val;
    }
  } else {
    if (sb == 0 && g_row < N) {
      split_ws[static_cast<size_t>(s) * N + g_row] = acc;
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      s_is_last_split =
          (atomicInc(&split_cnt[tile], static_cast<unsigned int>(S - 1)) == static_cast<unsigned int>(S - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last_split) {
      __threadfence();
      const int tile_rows = min(32, N - tile * 32);
      if (tid < tile_rows) {
        const int r = tile * 32 + tid;
        float sum = 0.0f;
#pragma unroll 1
        for (int ks = 0; ks < S; ++ks) {
          const float* p_ws = split_ws + static_cast<size_t>(ks) * static_cast<size_t>(N) + r;
#if defined(__CUDA_ARCH__)
          float val;
          asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(p_ws));
          sum += val;
#else
          sum += *p_ws;
#endif
        }
        sum *= out_segs.scale_at(r);
        float* dst = out_segs.ptr(0, r);
        *dst = accumulate ? (*dst + sum) : sum;
      }
    }
  }
}

// ---- Tier 2: `M = 2..32` Blackwell `NVFP4-SP` W4A16 Tensor Core (`mma_m16n8k16_f32_f16`, `NP = 1, 2, 4`) ----
// 4 warps (128 threads) = 64 output rows / CTA; each warp owns 16 rows (`mt0` = rows 0..7, `mt1` = rows 8..15).
// Notice `NVFP4-SP` lane row `r = lane >> 2` MATCHES `mma_m16n8k16` row `g = lane >> 2` identically!
// `NP = 4` (`M = 17..32`) stages `32 x 256` FP16 activations (`16.5 KiB` SMEM, 0 bank conflicts) and evaluates all
// 32 speculative tree nodes in ONE single weight read across LPDDR5X / GDDR7 (cutting `M=17..32` latency in half on GB10!).
template <int NP, bool kHalfChunk = (NP == 4)>
struct alignas(16) Nvfp4TcSmem {
  static constexpr int kChunkBlks = kHalfChunk ? 4 : 8;         // 256 cols (half-chunk) or 512 cols (full-chunk) per barrier
  static constexpr int kTokStrideU32 = kChunkBlks * 32 + 4;     // 132 or 260 uint32 (16B aligned, 0 bank conflicts!)
  uint32_t x_h2[NP * 8][kTokStrideU32];                         // 8.3 KiB (NP=1), 8.4/16.6 KiB (NP=2), or 16.5 KiB (NP=4)
  int is_last_split;
};

template <typename OutSegT, int NP, bool SPLIT_K = true, bool ALIGNED = true>
__global__ void __launch_bounds__(128, (NP == 4) ? 5 : 6) k_nvfp4_sp_tc_sm120(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const __half* __restrict__ x_f16, int M,
    OutSegT out_segs, bool accumulate,
    int S, float* __restrict__ split_ws, unsigned int* __restrict__ split_cnt) {
  static_assert(NP == 1 || NP == 2 || NP == 4, "NP must be 1 (M<=8), 2 (M<=16), or 4 (M<=32)");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
  // On Ada sm_89, halving NP=2 SMEM (16.6 -> 8.4 KiB) unlocks 6+ CTAs/SM (+8.5% DFlash);
  // on Blackwell sm_120a (170 SMs), full 8-block chunks avoid 2x barrier overhead (+4-8% at M=16!).
  static constexpr bool kHalfChunk = (NP >= 2);
#else
  static constexpr bool kHalfChunk = (NP == 4);
#endif
  static constexpr int kChunkBlks = Nvfp4TcSmem<NP, kHalfChunk>::kChunkBlks;
  static constexpr int kChunkU4 = kChunkBlks * 8;
  static constexpr int kChunkU4Shift = kHalfChunk ? 5 : 6;
  static constexpr int kStageIters = (NP * 8 * kChunkU4) / 128;
  __shared__ Nvfp4TcSmem<NP, kHalfChunk> sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;   // 0..7 (both weight row within 8-row tile AND MMA token within 8-token pass!)
  const int t4 = lane & 3;   // 0..3 (both NVFP4 sub-block on load AND MMA col pair on compute!)

  const int nb = K >> 6;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile * 64 >= N) return;
  const int full_rows = N & ~7;
  (void)full_rows;

  const int s = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
  const int n_chunks = (nb + kChunkBlks - 1) / kChunkBlks;
  const int b_start = SPLIT_K ? (((s * n_chunks) / S) * kChunkBlks) : 0;
  const int b_end = SPLIT_K ? min(nb, (((s + 1) * n_chunks) / S) * kChunkBlks) : nb;
#else
  const int blks_per_split = SPLIT_K ? (((nb + S - 1) / S + 7) & ~7) : nb;
  const int b_start = SPLIT_K ? (s * blks_per_split) : 0;
  const int b_end = SPLIT_K ? min(nb, b_start + blks_per_split) : nb;
#endif

  const int row0 = tile * 64 + warp * 16;
  const int row1 = row0 + 8;

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if constexpr (NP < 4) {
    (void)acc2;
    (void)acc3;
  }

  if (b_start < b_end) {
    const bool fast0 = ALIGNED ? (row0 < N) : (row0 + 8 <= full_rows);
    const bool fast1 = ALIGNED ? (row1 < N) : (row1 + 8 <= full_rows);
    const uint8_t* rg0_base = fast0 ? (weight_sp + static_cast<size_t>(row0 >> 3) * nb * kNvfp4TileBytes) : nullptr;
    const uint8_t* rg1_base = fast1 ? (weight_sp + static_cast<size_t>(row1 >> 3) * nb * kNvfp4TileBytes) : nullptr;
    const uint8_t* tail_base = (!ALIGNED && (row0 < N))
                                   ? (weight_sp + static_cast<size_t>(full_rows >> 3) * nb * kNvfp4TileBytes)
                                   : nullptr;
    (void)tail_base;

    auto load_nvfp4_lane_raw = [&](int r_base, bool is_fast, const uint8_t* rg_base, int b,
                                   uint8_t& sc_u8_out, uint2& q2_out) {
      if (is_fast) {
        const uint8_t* tp = rg_base + static_cast<size_t>(b) * kNvfp4TileBytes;
        sc_u8_out = vx::gpu::ld_nc_noalloc_u8(tp + lane);
        q2_out = vx::gpu::ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(tp + 32) + lane);
      } else if constexpr (!ALIGNED) {
        const int g_row = r_base + g;
        if (g_row < N) {
          const uint8_t* blk = tail_base + (static_cast<size_t>(g_row - full_rows) * nb + b) * kNvfp4BlockBytes;
          sc_u8_out = vx::gpu::ld_nc_noalloc_u8(blk + t4);
          const uint8_t* p = blk + 4 + t4 * 8;
          q2_out.x = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                     (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
          q2_out.y = static_cast<uint32_t>(p[4]) | (static_cast<uint32_t>(p[5]) << 8) |
                     (static_cast<uint32_t>(p[6]) << 16) | (static_cast<uint32_t>(p[7]) << 24);
        } else {
          sc_u8_out = 0u;
          q2_out = make_uint2(0u, 0u);
        }
      } else {
        sc_u8_out = 0u;
        q2_out = make_uint2(0u, 0u);
      }
    };

    const int shift_t4 = t4 * 8;
    const int ldm_tok = (NP >= 2) ? (((lane >> 4) & 1) * 8 + (lane & 7)) : (lane & 7);
    const int ldm_k4 = ((lane >> 3) & 1) * 4;

    for (int b0 = b_start; b0 < b_end; b0 += kChunkBlks) {
      const int chunk_blks = min(kChunkBlks, b_end - b0);
      const int valid_u4 = chunk_blks * 8;

      // Overlap first weight block's GDDR7/LPDDR5X fetch BEHIND cooperative SMEM-X staging + __syncthreads()!
      uint8_t sc0_cur = 0u, sc1_cur = 0u;
      uint2 q0_cur = make_uint2(0u, 0u), q1_cur = make_uint2(0u, 0u);
      if (row0 < N) {
        load_nvfp4_lane_raw(row0, fast0, rg0_base, b0, sc0_cur, q0_cur);
        load_nvfp4_lane_raw(row1, fast1, rg1_base, b0, sc1_cur, q1_cur);
      }

      // Cooperatively stage `(NP * 8) x kChunkU4` uint4 (`128` threads -> `kStageIters` coalesced loads/thread),
      // pre-scaling `x` by 0.25 (`2^-2`) so intra-subblock full-rate `mma_m16n8k16_f16_f16` (2x TC rate!)
      // cannot overflow even on extreme activation outliers (`|x| <= 1000`) while cross-subblock scaling stays FP32!
      const __half2 h_quarter = __float2half2_rn(0.25f);
#pragma unroll
      for (int st = 0; st < kStageIters; ++st) {
        const int idx = st * 128 + tid;
        const int tok = idx >> kChunkU4Shift;
        const int ku4 = idx & (kChunkU4 - 1);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (tok < M && ku4 < valid_u4) {
          v = __ldg(reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(tok) * K + b0 * 64) +
                    ku4);
          __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&v.x), h_quarter);
          __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&v.y), h_quarter);
          __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&v.z), h_quarter);
          __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&v.w), h_quarter);
          v.x = *reinterpret_cast<const uint32_t*>(&h0);
          v.y = *reinterpret_cast<const uint32_t*>(&h1);
          v.z = *reinterpret_cast<const uint32_t*>(&h2);
          v.w = *reinterpret_cast<const uint32_t*>(&h3);
        }
        reinterpret_cast<uint4*>(sm.x_h2[tok])[ku4] = v;
      }
      __syncthreads();

      if (row0 < N) {
        for (int bl = 0; bl < chunk_blks; ++bl) {
          uint8_t sc0_nxt = 0u, sc1_nxt = 0u;
          uint2 q0_nxt = make_uint2(0u, 0u), q1_nxt = make_uint2(0u, 0u);
          if (bl + 1 < chunk_blks) {
            const int bn = b0 + bl + 1;
            load_nvfp4_lane_raw(row0, fast0, rg0_base, bn, sc0_nxt, q0_nxt);
            load_nvfp4_lane_raw(row1, fast1, rg1_base, bn, sc1_nxt, q1_nxt);
          }

          // Sprint C Full-Rate `mma_m16n8k16_f16_f16` (104 TFLOPS on 5060 Ti / 419 TFLOPS on 5090 — 2x faster!):
          // Pure E2M1 in [-6,+6] feeds directly into `mma_m16n8k16_f16_f16` (0 `__hmul2` weight scaling!),
          // then exact `4.0f * ue4m3` scale is applied in FP32 (`0` overflow even when `ue4m3 == 448.0`!).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && (__CUDA_ARCH__ < 1000)
          const uint32_t sc01_h2 = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(
              static_cast<uint16_t>(sc0_cur) | (static_cast<uint16_t>(sc1_cur) << 8));
          const float2 sc01_f = __half22float2(*reinterpret_cast<const __half2*>(&sc01_h2));
          const float sc0_f32_lane = sc01_f.x * 4.0f;
          const float sc1_f32_lane = sc01_f.y * 4.0f;
#else
          const float sc0_f32_lane = ue4m3_to_f32_dev(sc0_cur) * 4.0f;
          const float sc1_f32_lane = ue4m3_to_f32_dev(sc1_cur) * 4.0f;
#endif

          const uint32_t* x_ldm_blk = &sm.x_h2[ldm_tok][bl * 32 + ldm_k4];

#pragma unroll
          for (int sb = 0; sb < 4; ++sb) {
            const int src = (g << 2) | sb;
            const float sc0_f = __shfl_sync(0xFFFFFFFFu, sc0_f32_lane, src);
            const float sc1_f = __shfl_sync(0xFFFFFFFFu, sc1_f32_lane, src);
            const uint32_t q0_lo = __shfl_sync(0xFFFFFFFFu, q0_cur.x, src);
            const uint32_t q0_hi = __shfl_sync(0xFFFFFFFFu, q0_cur.y, src);
            const uint32_t q1_lo = __shfl_sync(0xFFFFFFFFu, q1_cur.x, src);
            const uint32_t q1_hi = __shfl_sync(0xFFFFFFFFu, q1_cur.y, src);

            uint32_t a0, a1, a2, a3;
            const uint16_t p02 = static_cast<uint16_t>(((q0_lo >> shift_t4) & 0xFFu) |
                                                       (((q0_hi >> shift_t4) & 0xFFu) << 8));
            const uint16_t p13 = static_cast<uint16_t>(((q1_lo >> shift_t4) & 0xFFu) |
                                                       (((q1_hi >> shift_t4) & 0xFFu) << 8));
            vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(p02, a0, a2);
            vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(p13, a1, a3);

            if constexpr (NP >= 2) {
              uint32_t bf[4];
              vx::gpu::ldmatrix_m8n8_x4_b16(bf, x_ldm_blk + sb * 8);
              uint32_t sub0_0 = 0u, sub0_1 = 0u;
              uint32_t sub1_0 = 0u, sub1_1 = 0u;
              vx::gpu::mma_m16n8k16_f16_f16(sub0_0, sub0_1, a0, a1, a2, a3, bf[0], bf[1]);
              vx::gpu::mma_m16n8k16_f16_f16(sub1_0, sub1_1, a0, a1, a2, a3, bf[2], bf[3]);
              const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&sub0_0));
              const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sub0_1));
              acc0[0] = __fmaf_rn(sc0_f, f00.x, acc0[0]);
              acc0[1] = __fmaf_rn(sc0_f, f00.y, acc0[1]);
              acc0[2] = __fmaf_rn(sc1_f, f01.x, acc0[2]);
              acc0[3] = __fmaf_rn(sc1_f, f01.y, acc0[3]);
              const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&sub1_0));
              const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&sub1_1));
              acc1[0] = __fmaf_rn(sc0_f, f10.x, acc1[0]);
              acc1[1] = __fmaf_rn(sc0_f, f10.y, acc1[1]);
              acc1[2] = __fmaf_rn(sc1_f, f11.x, acc1[2]);
              acc1[3] = __fmaf_rn(sc1_f, f11.y, acc1[3]);
              if constexpr (NP == 4) {
                const uint32_t* x_ldm_blk_hi = &sm.x_h2[16 + ldm_tok][bl * 32 + ldm_k4];
                vx::gpu::ldmatrix_m8n8_x4_b16(bf, x_ldm_blk_hi + sb * 8);
                uint32_t sub2_0 = 0u, sub2_1 = 0u;
                uint32_t sub3_0 = 0u, sub3_1 = 0u;
                vx::gpu::mma_m16n8k16_f16_f16(sub2_0, sub2_1, a0, a1, a2, a3, bf[0], bf[1]);
                vx::gpu::mma_m16n8k16_f16_f16(sub3_0, sub3_1, a0, a1, a2, a3, bf[2], bf[3]);
                const float2 f20 = __half22float2(*reinterpret_cast<const __half2*>(&sub2_0));
                const float2 f21 = __half22float2(*reinterpret_cast<const __half2*>(&sub2_1));
                acc2[0] = __fmaf_rn(sc0_f, f20.x, acc2[0]);
                acc2[1] = __fmaf_rn(sc0_f, f20.y, acc2[1]);
                acc2[2] = __fmaf_rn(sc1_f, f21.x, acc2[2]);
                acc2[3] = __fmaf_rn(sc1_f, f21.y, acc2[3]);
                const float2 f30 = __half22float2(*reinterpret_cast<const __half2*>(&sub3_0));
                const float2 f31 = __half22float2(*reinterpret_cast<const __half2*>(&sub3_1));
                acc3[0] = __fmaf_rn(sc0_f, f30.x, acc3[0]);
                acc3[1] = __fmaf_rn(sc0_f, f30.y, acc3[1]);
                acc3[2] = __fmaf_rn(sc1_f, f31.x, acc3[2]);
                acc3[3] = __fmaf_rn(sc1_f, f31.y, acc3[3]);
              }
            } else {
              uint32_t bf[2];
              vx::gpu::ldmatrix_m8n8_x2_b16(bf, x_ldm_blk + sb * 8);
              uint32_t sub0_0 = 0u, sub0_1 = 0u;
              vx::gpu::mma_m16n8k16_f16_f16(sub0_0, sub0_1, a0, a1, a2, a3, bf[0], bf[1]);
              const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&sub0_0));
              const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sub0_1));
              acc0[0] = __fmaf_rn(sc0_f, f00.x, acc0[0]);
              acc0[1] = __fmaf_rn(sc0_f, f00.y, acc0[1]);
              acc0[2] = __fmaf_rn(sc1_f, f01.x, acc0[2]);
              acc0[3] = __fmaf_rn(sc1_f, f01.y, acc0[3]);
            }
          }
          sc0_cur = sc0_nxt; sc1_cur = sc1_nxt;
          q0_cur = q0_nxt;   q1_cur = q1_nxt;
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
    const float s0 = (r0 < N) ? out_segs.scale_at(r0) : 1.0f;
    const float s1 = (r1 < N) ? out_segs.scale_at(r1) : 1.0f;
    auto wr = [&](int r, int t, float v) {
      if (r < N && t < M) {
        float* dst = out_segs.ptr(t, r);
        *dst = accumulate ? (*dst + v) : v;
      }
    };
    wr(r0, c0 + 0, acc0[0] * s0);
    wr(r0, c0 + 1, acc0[1] * s0);
    wr(r1, c0 + 0, acc0[2] * s1);
    wr(r1, c0 + 1, acc0[3] * s1);
    if constexpr (NP >= 2) {
      wr(r0, 8 + c0 + 0, acc1[0] * s0);
      wr(r0, 8 + c0 + 1, acc1[1] * s0);
      wr(r1, 8 + c0 + 0, acc1[2] * s1);
      wr(r1, 8 + c0 + 1, acc1[3] * s1);
    }
    if constexpr (NP == 4) {
      wr(r0, 16 + c0 + 0, acc2[0] * s0);
      wr(r0, 16 + c0 + 1, acc2[1] * s0);
      wr(r1, 16 + c0 + 0, acc2[2] * s1);
      wr(r1, 16 + c0 + 1, acc2[3] * s1);
      wr(r0, 24 + c0 + 0, acc3[0] * s0);
      wr(r0, 24 + c0 + 1, acc3[1] * s0);
      wr(r1, 24 + c0 + 0, acc3[2] * s1);
      wr(r1, 24 + c0 + 1, acc3[3] * s1);
    }
  } else {
    static constexpr size_t kSplitTokStride = static_cast<size_t>(8 * NP);
    float* ws_base = split_ws + static_cast<size_t>(s) * kSplitTokStride * N;
    auto wr_ws = [&](int r, int t, float v) {
      if (r < N && t < M) ws_base[static_cast<size_t>(t) * N + r] = v;
    };
    wr_ws(r0, c0 + 0, acc0[0]);
    wr_ws(r0, c0 + 1, acc0[1]);
    wr_ws(r1, c0 + 0, acc0[2]);
    wr_ws(r1, c0 + 1, acc0[3]);
    if constexpr (NP >= 2) {
      wr_ws(r0, 8 + c0 + 0, acc1[0]);
      wr_ws(r0, 8 + c0 + 1, acc1[1]);
      wr_ws(r1, 8 + c0 + 0, acc1[2]);
      wr_ws(r1, 8 + c0 + 1, acc1[3]);
    }
    if constexpr (NP == 4) {
      wr_ws(r0, 16 + c0 + 0, acc2[0]);
      wr_ws(r0, 16 + c0 + 1, acc2[1]);
      wr_ws(r1, 16 + c0 + 0, acc2[2]);
      wr_ws(r1, 16 + c0 + 1, acc2[3]);
      wr_ws(r0, 24 + c0 + 0, acc3[0]);
      wr_ws(r0, 24 + c0 + 1, acc3[1]);
      wr_ws(r1, 24 + c0 + 0, acc3[2]);
      wr_ws(r1, 24 + c0 + 1, acc3[3]);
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
          const float* p_ws = split_ws + (static_cast<size_t>(ks) * kSplitTokStride + t) * static_cast<size_t>(N) + g_row;
#if defined(__CUDA_ARCH__)
          float val;
          asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(p_ws));
          sum += val;
#else
          sum += *p_ws;
#endif
        }
        sum *= out_segs.scale_at(g_row);
        float* dst = out_segs.ptr(t, g_row);
        *dst = accumulate ? (*dst + sum) : sum;
      }
    }
  }
}

// ---- Tier 2b: Zero-cuBLAS Native `GGML_F16` (`M = 2..32`) Coalesced Split-K Tensor Core (`Conv_Proj` & `SelHidden` in DFlash-2!) ----
// Eliminates 11 per-round cuBLAS small-M dispatch calls on `DFlash-2` (`1.94 ms -> ~0.30 ms` on GB10!), cooperatively loading
// row-major `F16` `[16, 16]` tiles via 100%-coalesced `uint4` (16B/lane) into 48B-strided zero-bank-conflict SMEM + `ldmatrix.x4`.
template <typename OutSegT, int NP, bool SPLIT_K = true>
__global__ void __launch_bounds__(128, 5) k_f16_tc_sm120(
    const __half* __restrict__ weight_f16, int N, int K,
    const __half* __restrict__ x_f16, int M,
    OutSegT out_segs, bool accumulate,
    int S, float* __restrict__ split_ws, unsigned int* __restrict__ split_cnt) {
  static_assert(NP == 1 || NP == 2 || NP == 4, "NP must be 1, 2, or 4");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
  static constexpr bool kHalfChunk = (NP >= 2);
#else
  static constexpr bool kHalfChunk = (NP == 4);
#endif
  static constexpr int kChunkBlks = Nvfp4TcSmem<NP, kHalfChunk>::kChunkBlks;
  static constexpr int kChunkU4 = kChunkBlks * 8;
  static constexpr int kChunkU4Shift = kHalfChunk ? 5 : 6;
  static constexpr int kStageIters = (NP * 8 * kChunkU4) / 128;
  __shared__ Nvfp4TcSmem<NP, kHalfChunk> sm;
  __shared__ alignas(16) __half w_sm[4][16][24];  // 3,072 B, stride 48B (12 banks -> gcd(12,32)=4 -> 0 bank conflicts!)

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;   // 0..7
  const int t4 = lane & 3;   // 0..3

  const int nb = K >> 6;  // K % 64 == 0
  const int tile = static_cast<int>(blockIdx.x);
  if (tile * 64 >= N) return;

  const int s = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
  const int n_chunks = (nb + kChunkBlks - 1) / kChunkBlks;
  const int b_start = SPLIT_K ? (((s * n_chunks) / S) * kChunkBlks) : 0;
  const int b_end = SPLIT_K ? min(nb, (((s + 1) * n_chunks) / S) * kChunkBlks) : nb;
#else
  const int blks_per_split = SPLIT_K ? (((nb + S - 1) / S + 3) & ~3) : nb;
  const int b_start = SPLIT_K ? (s * blks_per_split) : 0;
  const int b_end = SPLIT_K ? min(nb, b_start + blks_per_split) : nb;
#endif

  const int row0 = tile * 64 + warp * 16;
  const int row1 = row0 + 8;

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if constexpr (NP < 4) { (void)acc2; (void)acc3; }

  if (b_start < b_end) {
    const int ldm_tok = (NP >= 2) ? (((lane >> 4) & 1) * 8 + (lane & 7)) : (lane & 7);
    const int ldm_k4 = ((lane >> 3) & 1) * 4;
    const int r_ld = lane >> 1;          // 0..15 (2 lanes = 32B contiguous per row!)
    const int c_ld = (lane & 1) * 8;     // 0 or 8 `__half` (16B `uint4` per lane)
    const bool r_ld_ok = (row0 + r_ld < N);
    const __half* w_row_ptr = r_ld_ok ? (weight_f16 + static_cast<size_t>(row0 + r_ld) * K + c_ld) : nullptr;
    const int wa_mat = lane >> 3;
    const int wa_row = (lane & 7) + ((wa_mat & 1) << 3);
    const int wa_col = (wa_mat >> 1) * 8;

    for (int b0 = b_start; b0 < b_end; b0 += kChunkBlks) {
      const int chunk_blks = min(kChunkBlks, b_end - b0);
      const int valid_u4 = chunk_blks * 8;

#pragma unroll
      for (int st = 0; st < kStageIters; ++st) {
        const int idx = st * 128 + tid;
        const int tok = idx >> kChunkU4Shift;
        const int ku4 = idx & (kChunkU4 - 1);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (tok < M && ku4 < valid_u4) {
          v = __ldg(reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(tok) * K + b0 * 64) +
                    ku4);
        }
        reinterpret_cast<uint4*>(sm.x_h2[tok])[ku4] = v;
      }
      __syncthreads();

      if (row0 < N) {
        for (int bl = 0; bl < chunk_blks; ++bl) {
          const int col_base = (b0 + bl) * 64;
          const uint32_t* x_ldm_blk = &sm.x_h2[ldm_tok][bl * 32 + ldm_k4];

#pragma unroll
          for (int sb = 0; sb < 4; ++sb) {
            const int c_sb = col_base + sb * 16;
            const uint4 wv = r_ld_ok ? __ldg(reinterpret_cast<const uint4*>(w_row_ptr + c_sb))
                                     : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&w_sm[warp][r_ld][c_ld]) = wv;
            __syncwarp();

            uint32_t wa[4];
            vx::gpu::ldmatrix_m8n8_x4_b16(wa, &w_sm[warp][wa_row][wa_col]);

            if constexpr (NP >= 2) {
              uint32_t bf[4];
              vx::gpu::ldmatrix_m8n8_x4_b16(bf, x_ldm_blk + sb * 8);
              vx::gpu::mma_m16n8k16_f32_f16(acc0[0], acc0[1], acc0[2], acc0[3], wa[0], wa[1], wa[2], wa[3], bf[0], bf[1]);
              vx::gpu::mma_m16n8k16_f32_f16(acc1[0], acc1[1], acc1[2], acc1[3], wa[0], wa[1], wa[2], wa[3], bf[2], bf[3]);
              if constexpr (NP == 4) {
                const uint32_t* x_ldm_blk_hi = &sm.x_h2[16 + ldm_tok][bl * 32 + ldm_k4];
                vx::gpu::ldmatrix_m8n8_x4_b16(bf, x_ldm_blk_hi + sb * 8);
                vx::gpu::mma_m16n8k16_f32_f16(acc2[0], acc2[1], acc2[2], acc2[3], wa[0], wa[1], wa[2], wa[3], bf[0], bf[1]);
                vx::gpu::mma_m16n8k16_f32_f16(acc3[0], acc3[1], acc3[2], acc3[3], wa[0], wa[1], wa[2], wa[3], bf[2], bf[3]);
              }
            } else {
              uint32_t bf[2];
              vx::gpu::ldmatrix_m8n8_x2_b16(bf, x_ldm_blk + sb * 8);
              vx::gpu::mma_m16n8k16_f32_f16(acc0[0], acc0[1], acc0[2], acc0[3], wa[0], wa[1], wa[2], wa[3], bf[0], bf[1]);
            }
            __syncwarp();
          }
        }
      }
      __syncthreads();
    }
  }

  const int r0 = row0 + g;
  const int r1 = row1 + g;
  const int c0 = 2 * t4;

  if constexpr (!SPLIT_K) {
    (void)S; (void)split_ws; (void)split_cnt;
    const float s0 = (r0 < N) ? out_segs.scale_at(r0) : 1.0f;
    const float s1 = (r1 < N) ? out_segs.scale_at(r1) : 1.0f;
    auto wr = [&](int r, int t, float v) {
      if (r < N && t < M) {
        float* dst = out_segs.ptr(t, r);
        *dst = accumulate ? (*dst + v) : v;
      }
    };
    wr(r0, c0 + 0, acc0[0] * s0); wr(r0, c0 + 1, acc0[1] * s0);
    wr(r1, c0 + 0, acc0[2] * s1); wr(r1, c0 + 1, acc0[3] * s1);
    if constexpr (NP >= 2) {
      wr(r0, 8 + c0 + 0, acc1[0] * s0); wr(r0, 8 + c0 + 1, acc1[1] * s0);
      wr(r1, 8 + c0 + 0, acc1[2] * s1); wr(r1, 8 + c0 + 1, acc1[3] * s1);
    }
    if constexpr (NP == 4) {
      wr(r0, 16 + c0 + 0, acc2[0] * s0); wr(r0, 16 + c0 + 1, acc2[1] * s0);
      wr(r1, 16 + c0 + 0, acc2[2] * s1); wr(r1, 16 + c0 + 1, acc2[3] * s1);
      wr(r0, 24 + c0 + 0, acc3[0] * s0); wr(r0, 24 + c0 + 1, acc3[1] * s0);
      wr(r1, 24 + c0 + 0, acc3[2] * s1); wr(r1, 24 + c0 + 1, acc3[3] * s1);
    }
  } else {
    static constexpr size_t kSplitTokStride = static_cast<size_t>(8 * NP);
    float* ws_base = split_ws + static_cast<size_t>(s) * kSplitTokStride * N;
    auto wr_ws = [&](int r, int t, float v) {
      if (r < N && t < M) ws_base[static_cast<size_t>(t) * N + r] = v;
    };
    wr_ws(r0, c0 + 0, acc0[0]); wr_ws(r0, c0 + 1, acc0[1]);
    wr_ws(r1, c0 + 0, acc0[2]); wr_ws(r1, c0 + 1, acc0[3]);
    if constexpr (NP >= 2) {
      wr_ws(r0, 8 + c0 + 0, acc1[0]); wr_ws(r0, 8 + c0 + 1, acc1[1]);
      wr_ws(r1, 8 + c0 + 0, acc1[2]); wr_ws(r1, 8 + c0 + 1, acc1[3]);
    }
    if constexpr (NP == 4) {
      wr_ws(r0, 16 + c0 + 0, acc2[0]); wr_ws(r0, 16 + c0 + 1, acc2[1]);
      wr_ws(r1, 16 + c0 + 0, acc2[2]); wr_ws(r1, 16 + c0 + 1, acc2[3]);
      wr_ws(r0, 24 + c0 + 0, acc3[0]); wr_ws(r0, 24 + c0 + 1, acc3[1]);
      wr_ws(r1, 24 + c0 + 0, acc3[2]); wr_ws(r1, 24 + c0 + 1, acc3[3]);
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
          const float* p_ws = split_ws + (static_cast<size_t>(ks) * kSplitTokStride + t) * static_cast<size_t>(N) + g_row;
#if defined(__CUDA_ARCH__)
          float val;
          asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(p_ws));
          sum += val;
#else
          sum += *p_ws;
#endif
        }
        sum *= out_segs.scale_at(g_row);
        float* dst = out_segs.ptr(t, g_row);
        *dst = accumulate ? (*dst + sum) : sum;
      }
    }
  }
}

// ---- Tier 3: Bit-Exact `NVFP4-SP` / Canonical Strip-Unpacker -> FP16 `[n_rows, K]` for cuBLAS Prefill & Vision ----
// Unpacks `e2m1 * ue4m3` directly into FP16 (0 ULP error across all 2,032 combinations!); cuBLAS applies `alpha = scale2`.
static __global__ void __launch_bounds__(256, 4) k_unpack_nvfp4_strip_f16_sm120(
    const uint8_t* __restrict__ weight, int N_total, int row_offset, int n_rows, int K,
    __half* __restrict__ w_f16_out, bool is_sp) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r_loc8 = lane >> 2;  // 0..7
  const int sb = lane & 3;       // 0..3
  const int nb = K >> 6;
  const int full_rows = N_total & ~7;
  const int n_rg = (n_rows + 7) >> 3;
  const int total_tiles = n_rg * nb;
  const bool fast_sp = is_sp && ((row_offset & 7) == 0) && ((row_offset + n_rows) <= full_rows);
  const int base_rg = row_offset >> 3;

  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_tiles; idx += static_cast<int>(gridDim.x) * 8) {
    const int rg_loc = idx / nb;
    const int b = idx - rg_loc * nb;
    const int r_out = rg_loc * 8 + r_loc8;
    if (r_out >= n_rows) continue;

    __half2 sc_h2;
    uint2 q2;
    if (fast_sp) {
      const uint8_t* tp = weight + (static_cast<size_t>(base_rg + rg_loc) * nb + b) * kNvfp4TileBytes;
      sc_h2 = ue4m3_to_half2_dev(vx::gpu::ld_nc_noalloc_u8(tp + lane));
      q2 = vx::gpu::ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(tp + 32) + lane);
    } else {
      const int g_row = row_offset + r_out;
      if (is_sp && g_row < full_rows) {
        const int mt = g_row >> 3;
        const int rj = g_row & 7;
        const int sl = (rj << 2) | sb;
        const uint8_t* tp = weight + (static_cast<size_t>(mt) * nb + b) * kNvfp4TileBytes;
        sc_h2 = ue4m3_to_half2_dev(vx::gpu::ld_nc_noalloc_u8(tp + sl));
        q2 = vx::gpu::ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(tp + 32) + sl);
      } else {
        const uint8_t* blk = is_sp
            ? (weight + static_cast<size_t>(full_rows >> 3) * nb * kNvfp4TileBytes +
               (static_cast<size_t>(g_row - full_rows) * nb + b) * kNvfp4BlockBytes)
            : (weight + (static_cast<size_t>(g_row) * nb + b) * kNvfp4BlockBytes);
        sc_h2 = ue4m3_to_half2_dev(vx::gpu::ld_nc_noalloc_u8(blk + sb));
        const uint8_t* p = blk + 4 + sb * 8;
        q2.x = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
        q2.y = static_cast<uint32_t>(p[4]) | (static_cast<uint32_t>(p[5]) << 8) |
               (static_cast<uint32_t>(p[6]) << 16) | (static_cast<uint32_t>(p[7]) << 24);
      }
    }

    union { uint4 u4; __half2 h2[4]; } pkt0, pkt1;
    pkt0.h2[0] = __hmul2(fp4x2_to_half2(static_cast<uint8_t>(q2.x & 0xFFu)), sc_h2);
    pkt0.h2[1] = __hmul2(fp4x2_to_half2(static_cast<uint8_t>((q2.x >> 8) & 0xFFu)), sc_h2);
    pkt0.h2[2] = __hmul2(fp4x2_to_half2(static_cast<uint8_t>((q2.x >> 16) & 0xFFu)), sc_h2);
    pkt0.h2[3] = __hmul2(fp4x2_to_half2(static_cast<uint8_t>(q2.x >> 24)), sc_h2);
    pkt1.h2[0] = __hmul2(fp4x2_to_half2(static_cast<uint8_t>(q2.y & 0xFFu)), sc_h2);
    pkt1.h2[1] = __hmul2(fp4x2_to_half2(static_cast<uint8_t>((q2.y >> 8) & 0xFFu)), sc_h2);
    pkt1.h2[2] = __hmul2(fp4x2_to_half2(static_cast<uint8_t>((q2.y >> 16) & 0xFFu)), sc_h2);
    pkt1.h2[3] = __hmul2(fp4x2_to_half2(static_cast<uint8_t>(q2.y >> 24)), sc_h2);

    uint4* dst_u4 = reinterpret_cast<uint4*>(w_f16_out + static_cast<size_t>(r_out) * K + b * 64 + sb * 16);
    dst_u4[0] = pkt0.u4;
    dst_u4[1] = pkt1.u4;
  }
}

// ---- Exact FP32 `GGML_NVFP4` GEMV (handles both `NVFP4-SP` and canonical layouts, exact FP32 reference!) ----
template <typename OutSegT>
__global__ void __launch_bounds__(256, 4) k_nvfp4_exact_fp32_gemv(
    const uint8_t* __restrict__ weight, int N, int K,
    const float* __restrict__ x, int ldx, int M,
    OutSegT out_segs, bool accumulate, bool is_sp) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= N) return;

  const int nb = K >> 6;
  const int full_rows = N & ~7;
  const int sb = lane >> 3;         // 0..3
  const int b_in_sb = lane & 7;     // 0..7 (2 elements per lane -> 64 elements per block!)
  const float scale2 = out_segs.scale_at(row);

  for (int m0 = 0; m0 < M; m0 += 4) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; ++b) {
      uint8_t sc_u8 = 0;
      uint8_t qbyte = 0;
      if (is_sp && row < full_rows) {
        const int mt = row >> 3;
        const int rj = row & 7;
        const uint8_t* tp = weight + (static_cast<size_t>(mt) * nb + b) * kNvfp4TileBytes;
        sc_u8 = __ldg(tp + rj * 4 + sb);
        qbyte = __ldg(tp + 32 + rj * 32 + lane);
      } else {
        const uint8_t* blk = is_sp
            ? (weight + static_cast<size_t>(full_rows >> 3) * nb * kNvfp4TileBytes +
               (static_cast<size_t>(row - full_rows) * nb + b) * kNvfp4BlockBytes)
            : (weight + (static_cast<size_t>(row) * nb + b) * kNvfp4BlockBytes);
        sc_u8 = __ldg(blk + sb);
        qbyte = __ldg(blk + 4 + lane);
      }
      const float d = vx::quant::nvfp4::ue4m3_to_f32(sc_u8);
      const float w0 = vx::quant::nvfp4::e2m1_to_f32(qbyte & 0xFu) * d;
      const float w1 = vx::quant::nvfp4::e2m1_to_f32(qbyte >> 4) * d;
      const int col = b * 64 + sb * 16 + b_in_sb * 2;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (m0 + r < M) {
          const float* xm = x + static_cast<size_t>(m0 + r) * ldx + col;
          acc[r] = __fmaf_rn(w0, xm[0], acc[r]);
          acc[r] = __fmaf_rn(w1, xm[1], acc[r]);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      if (m0 + r < M) {
        float v = acc[r];
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
        if (lane == 0) {
          v *= scale2;
          float* dst = out_segs.ptr(m0 + r, row);
          *dst = accumulate ? (*dst + v) : v;
        }
      }
    }
  }
}

// ---- MXFP4 (`32` elems / `17 B`) Strip-Unpacker + Exact GEMV ----
static __global__ void __launch_bounds__(256, 4) k_unpack_mxfp4_strip_f16_sm120(
    const uint8_t* __restrict__ weight, size_t rb, int n_rows, int K, __half* __restrict__ w_f16_out) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 5;
  const int half_warp = lane >> 4;  // 0 or 1 (2 blocks per warp!)
  const int b_lane = lane & 15;     // 0..15 (1 byte = 2 FP4 elems)
  const int total_pairs = n_rows * ((nb + 1) >> 1);
  const int pairs_per_row = (nb + 1) >> 1;

  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_pairs; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / pairs_per_row;
    const int b = (idx - r * pairs_per_row) * 2 + half_warp;
    if (b >= nb) continue;
    const uint8_t* blk = weight + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * 17;
    const float sc = vx::quant::nvfp4::ue8m0_to_f32(__ldg(blk));
    const float2 fv = __half22float2(fp4x2_to_half2(__ldg(blk + 1 + b_lane)));
    const float y0 = fminf(65504.0f, fmaxf(-65504.0f, fv.x * sc));
    const float y1 = fminf(65504.0f, fmaxf(-65504.0f, fv.y * sc));
    __half* dst_blk = w_f16_out + static_cast<size_t>(r) * K + b * 32;
    dst_blk[b_lane]      = __float2half_rn(y0);
    dst_blk[b_lane + 16] = __float2half_rn(y1);
  }
}

template <typename OutSegT>
__global__ void __launch_bounds__(256, 4) k_mxfp4_gemv_sm120(
    const uint8_t* __restrict__ weight, size_t rb, int N, int K,
    const float* __restrict__ x, int ldx, int M, OutSegT out_segs, bool accumulate) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= N) return;
  const uint8_t* w_row = weight + static_cast<size_t>(row) * rb;
  const int nb = K >> 5;
  const int b_half = lane >> 4;  // 0 or 1
  const int b_byte = lane & 15;  // 0..15

  for (int m0 = 0; m0 < M; m0 += 4) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b0 = 0; b0 < nb; b0 += 2) {
      const int b = b0 + b_half;
      if (b < nb) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * 17;
        const float sc = vx::quant::nvfp4::ue8m0_to_f32(__ldg(blk));
        const float2 fv = __half22float2(fp4x2_to_half2(__ldg(blk + 1 + b_byte)));
        const float w0 = fv.x * sc;
        const float w1 = fv.y * sc;
        const int col0 = b * 32 + b_byte;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          if (m0 + r < M) {
            const float* xm = x + static_cast<size_t>(m0 + r) * ldx + col0;
            acc[r] = __fmaf_rn(w0, xm[0], acc[r]);
            acc[r] = __fmaf_rn(w1, xm[16], acc[r]);
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      if (m0 + r < M) {
        float v = acc[r];
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
        if (lane == 0) {
          v *= out_segs.scale_at(row);
          float* dst = out_segs.ptr(m0 + r, row);
          *dst = accumulate ? (*dst + v) : v;
        }
      }
    }
  }
}

// ---- MXFP8 (`32` elems / `33 B`, 50L QAT Vision Tower!) Strip-Unpacker + Exact GEMV ----
static __global__ void __launch_bounds__(256, 4) k_unpack_mxfp8_strip_f16_sm120(
    const uint8_t* __restrict__ weight, size_t rb, int n_rows, int K, __half* __restrict__ w_f16_out) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 5;
  const int half_warp = lane >> 4;  // 0 or 1 (2 blocks per warp!)
  const int pair = lane & 15;       // 0..15 (2 FP8 bytes per lane = 32 elems!)
  const int pairs_per_row = (nb + 1) >> 1;
  const int total_pairs = n_rows * pairs_per_row;

  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_pairs; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / pairs_per_row;
    const int b = (idx - r * pairs_per_row) * 2 + half_warp;
    if (b >= nb) continue;
    const uint8_t* blk = weight + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * 33;
    const float sc = vx::quant::nvfp4::ue8m0_to_f32(__ldg(blk));
    const uint16_t raw2 = static_cast<uint16_t>(__ldg(blk + 1 + pair * 2)) |
                          (static_cast<uint16_t>(__ldg(blk + 2 + pair * 2)) << 8);
    const float2 fv = __half22float2(vx::quant::nvfp4::e4m3x2_to_half2_dev(raw2));
    const float y0 = fminf(65504.0f, fmaxf(-65504.0f, fv.x * sc));
    const float y1 = fminf(65504.0f, fmaxf(-65504.0f, fv.y * sc));
    *reinterpret_cast<__half2*>(w_f16_out + static_cast<size_t>(r) * K + b * 32 + pair * 2) =
        __floats2half2_rn(y0, y1);
  }
}

template <typename OutSegT>
__global__ void __launch_bounds__(256, 4) k_mxfp8_gemv_sm120(
    const uint8_t* __restrict__ weight, size_t rb, int N, int K,
    const float* __restrict__ x, int ldx, int M, OutSegT out_segs, bool accumulate) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= N) return;
  const uint8_t* w_row = weight + static_cast<size_t>(row) * rb;
  const int nb = K >> 5;

  for (int m0 = 0; m0 < M; m0 += 4) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; ++b) {
      const uint8_t* blk = w_row + static_cast<size_t>(b) * 33;
      const float sc = vx::quant::nvfp4::ue8m0_to_f32(__ldg(blk));
      const float w = vx::quant::nvfp4::fp8_e4m3fn_to_f32(__ldg(blk + 1 + lane)) * sc;
      const int col = b * 32 + lane;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (m0 + r < M) {
          acc[r] = __fmaf_rn(w, x[static_cast<size_t>(m0 + r) * ldx + col], acc[r]);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      if (m0 + r < M) {
        float v = acc[r];
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
        if (lane == 0) {
          v *= out_segs.scale_at(row);
          float* dst = out_segs.ptr(m0 + r, row);
          *dst = accumulate ? (*dst + v) : v;
        }
      }
    }
  }
}

// Wave 3B (Pillar 2): Zero-Spill NVFP4 DirectPush LL16 Epilogue (`world in {2, 3, 4}`).
// Publishes payload words with `st.relaxed.sys.global.u32` then sequence with `st.release.sys.global.u32`.
__device__ __forceinline__ void nvfp4_ll16_st_rel(uint4* p, uint4 v) {
  uint32_t* u = reinterpret_cast<uint32_t*>(p);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(u + 0), "r"(v.x) : "memory");
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(u + 1), "r"(v.y) : "memory");
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(u + 2), "r"(v.z) : "memory");
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(u + 3), "r"(v.w) : "memory");
#else
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(u + 0), "r"(v.x) : "memory");
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(u + 1), "r"(v.y) : "memory");
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(u + 2), "r"(v.z) : "memory");
  __threadfence_system();
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(u + 3), "r"(v.w) : "memory");
#endif
}

template <bool USE_F16, int N_PEERS>
static __global__ void __launch_bounds__(128) k_nvfp4_direct_push_ll16_epilogue(
    const float* __restrict__ d_proj,
    int D, int C,
    uint4* peer0, uint4* peer1, uint4* peer2,
    const uint32_t* __restrict__ d_epoch_ptr,
    int sync_id) {
  constexpr int kPktsPerBlk = USE_F16 ? 22 : 43;
  const int m = static_cast<int>(blockIdx.y);
  const int cta_id = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int nb = D >> 7;
  const int b0 = (cta_id * nb) / C;
  const int b1 = ((cta_id + 1) * nb) / C;
  const int n_blk = b1 - b0;
  if (n_blk <= 0) return;

  const int col0 = b0 << 7;
  const uint32_t seq = (((*d_epoch_ptr) & 0x3FFFFFu) << 10) | static_cast<uint32_t>((sync_id + 1) & 0x3FF);
  const size_t pkt_base = (static_cast<size_t>(m) * static_cast<size_t>(nb) + static_cast<size_t>(b0)) * kPktsPerBlk;
  const float* src = d_proj + static_cast<size_t>(m) * D + col0;
  uint4* peers[3] = {peer0, peer1, peer2};
  const int n_pkts = n_blk * kPktsPerBlk;

  if constexpr (USE_F16) {
    for (int p = tid; p < n_pkts; p += 128) {
      const int bl_loc = p / kPktsPerBlk;
      const int p_blk = p - bl_loc * kPktsPerBlk;
      const int loc = p_blk * 6;
      const float* sb = src + (bl_loc << 7);
      auto sat = [](float v) { return fminf(fmaxf(v, -65504.0f), 65504.0f); };
      const __half2 h01 = __floats2half2_rn(sat(sb[loc]), sat((loc + 1 < 128) ? sb[loc + 1] : 0.0f));
      const __half2 h23 = __floats2half2_rn(sat((loc + 2 < 128) ? sb[loc + 2] : 0.0f),
                                            sat((loc + 3 < 128) ? sb[loc + 3] : 0.0f));
      const __half2 h45 = __floats2half2_rn(sat((loc + 4 < 128) ? sb[loc + 4] : 0.0f),
                                            sat((loc + 5 < 128) ? sb[loc + 5] : 0.0f));
      const uint4 pkt = make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                                   *reinterpret_cast<const uint32_t*>(&h23),
                                   *reinterpret_cast<const uint32_t*>(&h45), seq);
#pragma unroll
      for (int k = 0; k < N_PEERS; ++k) {
        nvfp4_ll16_st_rel(peers[k] + pkt_base + p, pkt);
      }
    }
  } else {
    for (int p = tid; p < n_pkts; p += 128) {
      const int bl_loc = p / kPktsPerBlk;
      const int p_blk = p - bl_loc * kPktsPerBlk;
      const int loc = p_blk * 3;
      const float* sb = src + (bl_loc << 7);
      const uint4 pkt = make_uint4(__float_as_uint(sb[loc]),
                                   __float_as_uint((loc + 1 < 128) ? sb[loc + 1] : 0.0f),
                                   __float_as_uint((loc + 2 < 128) ? sb[loc + 2] : 0.0f), seq);
#pragma unroll
      for (int k = 0; k < N_PEERS; ++k) {
        nvfp4_ll16_st_rel(peers[k] + pkt_base + p, pkt);
      }
    }
  }
}

inline void launch_nvfp4_direct_push_ll16_epilogue(
    cudaStream_t stream, bool use_f16, int world,
    const float* d_proj, int M, int D, int cta_per_row,
    uint4* peer0, uint4* peer1, uint4* peer2,
    const uint32_t* d_epoch_ptr, int sync_id) {
  if (M <= 0 || D <= 0 || world < 2 || world > 4) return;
  const int C = (cta_per_row < 1) ? 1 : ((cta_per_row > 16) ? 16 : cta_per_row);
  const dim3 grid(static_cast<unsigned>(C), static_cast<unsigned>(M));
  if (world == 2) {
    if (use_f16) k_nvfp4_direct_push_ll16_epilogue<true, 1><<<grid, 128, 0, stream>>>(d_proj, D, C, peer0, peer1, peer2, d_epoch_ptr, sync_id);
    else k_nvfp4_direct_push_ll16_epilogue<false, 1><<<grid, 128, 0, stream>>>(d_proj, D, C, peer0, peer1, peer2, d_epoch_ptr, sync_id);
  } else if (world == 3) {
    if (use_f16) k_nvfp4_direct_push_ll16_epilogue<true, 2><<<grid, 128, 0, stream>>>(d_proj, D, C, peer0, peer1, peer2, d_epoch_ptr, sync_id);
    else k_nvfp4_direct_push_ll16_epilogue<false, 2><<<grid, 128, 0, stream>>>(d_proj, D, C, peer0, peer1, peer2, d_epoch_ptr, sync_id);
  } else {
    if (use_f16) k_nvfp4_direct_push_ll16_epilogue<true, 3><<<grid, 128, 0, stream>>>(d_proj, D, C, peer0, peer1, peer2, d_epoch_ptr, sync_id);
    else k_nvfp4_direct_push_ll16_epilogue<false, 3><<<grid, 128, 0, stream>>>(d_proj, D, C, peer0, peer1, peer2, d_epoch_ptr, sync_id);
  }
}

#endif  // defined(__CUDACC__)

}  // namespace axd::kern::nvfp4_gpu
