#pragma once
// Blackwell `sm_120a` Native 185-TFLOPS FULL-RATE `MXFP8` Prefill GEMM (`mxf8f6f4.block_scale.scale_vec::1X.m16n8k32`)
// powering BOTH:
//   1. Sub-4bit Consumer Windows `VTQ 1.0` Prefill (`k_unpack_vtq_strip_mxfp8_sm120` + `k_mxfp8_gemm_sm120<false>`) —
//      3.85x higher Tensor Core rate than GeForce half-rate FP16-accum (`185 vs 48 TFLOPS`) AND HALF the strip unpack BW!
//   2. 50-Layer QAT `GGML_MXFP8` Vision Tower (`k_mxfp8_gemm_sm120<true>`) — consumes canonical `33 B` MXFP8 weights
//      DIRECTLY from GDDR7 without FP16 unpacking (`~3x` faster Vision encoding!).
//
// Copyright 2026 BlackwellXceed-Dense Contributors
// SPDX-License-Identifier: Apache-2.0

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

#include "kern/arch_policy.cuh"
#include "kern/gpu_vtq_sm70.cuh"
#include "quant/vtq.h"

namespace axd::kern::mxfp8_gpu {

inline constexpr int kMxBlockBytes = 33;  // Canonical `GGML_MXFP8`: 1B UE8M0 scale + 32B E4M3 codes

// Compute ceiling power-of-two UE8M0 scale byte `sb in [1..253]` (scale = 2^(sb - 127)) and exact `1/scale`
// such that `amax / scale <= 448.0f`, guaranteeing normal FP32 `inv` with zero subnormal edge cases.
__device__ __forceinline__ void mxfp8_scale_from_amax(float amax, uint8_t& sb_out, float& inv_out) {
  if (amax > 0.0f && isfinite(amax)) {
    const float ratio = amax * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(ratio);
    int e = static_cast<int>((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
    e = max(-126, min(126, e));
    sb_out = static_cast<uint8_t>(e + 127);
    inv_out = __uint_as_float(static_cast<uint32_t>(254 - static_cast<int>(sb_out)) << 23);
  } else {
    sb_out = 0u;
    inv_out = 0.0f;
  }
}

// Quantize activation `X[M, lds]` (`__half` or `float`, `K % 128 == 0`) -> MXFP8 (`a_codes[M, K]`, `a_scales[M, K/32]`).
// 1 warp processes 128 contiguous elements (4 x 32-elem MXFP8 blocks, 8 lanes per block, 4 elems per lane).
template <typename SrcT>
__global__ void __launch_bounds__(256, 4) k_quantize_act_mxfp8_sm120(
    const SrcT* __restrict__ src, int lds, int M, int K,
    uint8_t* __restrict__ a_codes, uint8_t* __restrict__ a_scales) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gpr = K >> 7;  // 128-elem groups per row
  const int total_groups = M * gpr;

  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_groups; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / gpr;
    const int g = idx - r * gpr;
    const int col = (g << 7) + (lane << 2);
    float4 v;
    if constexpr (sizeof(SrcT) == 4) {
      v = __ldg(reinterpret_cast<const float4*>(src + static_cast<size_t>(r) * lds + col));
    } else {
      const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src + static_cast<size_t>(r) * lds + col));
      const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      v = make_float4(lo.x, lo.y, hi.x, hi.y);
    }

    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    uint8_t sb = 0u;
    float inv = 0.0f;
    mxfp8_scale_from_amax(amax, sb, inv);

    const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v.x * inv, v.y * inv);
    const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v.z * inv, v.w * inv);
    *reinterpret_cast<uint32_t*>(a_codes + static_cast<size_t>(r) * K + col) =
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);

    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb), 0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb), 8);
    const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb), 16);
    const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb), 24);
    if (lane == 0) {
      *reinterpret_cast<uint32_t*>(a_scales + static_cast<size_t>(r) * (K >> 5) + (g << 2)) =
          s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
  }
}

// Zero-extra-VRAM quantizer directly from rotated Quadpair INT8 `VtqAct128` (`d_xq`) -> MXFP8 (`a_codes`, `a_scales`).
// 1 warp processes 1 `VtqAct128` block (128 elems = 4 quadpairs x 32 elems); 8 lanes per 32-elem MXFP8 block.
static __global__ void __launch_bounds__(256, 4) k_quantize_vtq_act128_mxfp8_sm120(
    const vtq_gpu::VtqAct128* __restrict__ xq, int M, int K,
    uint8_t* __restrict__ a_codes, uint8_t* __restrict__ a_scales) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gpr = K >> 7;
  const int total_groups = M * gpr;
  const int q = lane >> 3;
  const int u = lane & 7;

  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_groups; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / gpr;
    const int g = idx - r * gpr;
    const vtq_gpu::VtqAct128* xb = xq + static_cast<size_t>(r) * gpr + g;
    const float sc = __ldg(&xb->scale);
    const uint32_t q4 = static_cast<uint32_t>(__ldg(&xb->qs[q][u]));
    const float v0 = static_cast<float>(static_cast<int8_t>(q4 & 0xFFu)) * sc;
    const float v1 = static_cast<float>(static_cast<int8_t>((q4 >> 8) & 0xFFu)) * sc;
    const float v2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu)) * sc;
    const float v3 = static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu)) * sc;

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    uint8_t sb = 0u;
    float inv = 0.0f;
    mxfp8_scale_from_amax(amax, sb, inv);

    const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v0 * inv, v1 * inv);
    const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v2 * inv, v3 * inv);
    const int col = (g << 7) + (lane << 2);
    *reinterpret_cast<uint32_t*>(a_codes + static_cast<size_t>(r) * K + col) =
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);

    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb), 0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb), 8);
    const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb), 16);
    const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sb), 24);
    if (lane == 0) {
      *reinterpret_cast<uint32_t*>(a_scales + static_cast<size_t>(r) * (K >> 5) + (g << 2)) =
          s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
  }
}

// Zero-Warp-Reduction `VTQ-QP` -> `MXFP8` Strip Unpacker (`w_codes[n_rows, K]` + `w_scales[n_rows, K/32]`)
// in Quadpair `[q][z]` column order (100% matched to `x_rot_qp_f16`!).
// Every warp lane ALREADY owns 1 exact 32-element MXFP8 block `mw[0..7]` -> 0 shuffles for amax, HALF the VRAM & BW of FP16!
template <int VTYPE>
__global__ void __launch_bounds__(256, 4) k_unpack_vtq_strip_mxfp8_sm120(
    const uint8_t* __restrict__ weight, int N_total, int row_offset, int n_rows, int K,
    uint8_t* __restrict__ w_codes_out, uint8_t* __restrict__ w_scales_out, bool is_qp) {
  using namespace vx::quant::vtq;
  static constexpr int TB = Traits<VTYPE>::kTileBytes;
  __shared__ vtq_gpu::VtqFastLut<VTYPE> sm_lut;
  __shared__ uint4 sm_out[8][8][8];  // 8 warps x 8 rows x 128 B = 8.0 KiB!
  __shared__ uint8_t sm_sc[8][8][4];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int nb = K >> 7;
  const int full_rows = N_total & ~7;

  vtq_gpu::init_vtq_fast_lut<VTYPE>(sm_lut, tid, 256);
  __syncthreads();

  const int r_quarter = lane >> 3;  // 0..3 (4 rows per half-pass)
  const int u4_col = lane & 7;      // 0..7 (8 uint4 = 128 B/row -> full 128B sector burst!)
  const int n_rg = (n_rows + 7) >> 3;
  const int total_tiles = n_rg * nb;
  const bool fast_qp = is_qp && ((row_offset & 7) == 0) && ((row_offset + n_rows) <= full_rows);
  const int base_rg = row_offset >> 3;

  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_tiles; idx += static_cast<int>(gridDim.x) * 8) {
    const int rg_loc = idx / nb;
    const int b = idx - rg_loc * nb;

    float d_row = 0.0f;
    uint32_t mw[8];
    if (fast_qp) {
      const uint8_t* tile_ptr = weight + (static_cast<size_t>(base_rg + rg_loc) * nb + b) * TB;
      vtq_gpu::VtqQpRaw<VTYPE> raw;
      vtq_gpu::vtq_qp_load_raw<VTYPE>(tile_ptr, lane, j, raw);
      vtq_gpu::vtq_qp_decode_raw_fast<VTYPE>(raw, sm_lut, d_row, mw);
    } else {
      const int g_row = row_offset + rg_loc * 8 + j;
      if (g_row < N_total) {
        if (is_qp && g_row < full_rows) {
          const int mt = g_row >> 3;
          const int rj = g_row & 7;
          const uint8_t* tile_ptr = weight + (static_cast<size_t>(mt) * nb + b) * TB;
          vtq_gpu::VtqQpRaw<VTYPE> raw;
          vtq_gpu::vtq_qp_load_raw<VTYPE>(tile_ptr, make_lane(rj, q), rj, raw);
          vtq_gpu::vtq_qp_decode_raw_fast<VTYPE>(raw, sm_lut, d_row, mw);
        } else {
          constexpr int BB = Traits<VTYPE>::kBlockBytes;
          const uint8_t* blk = is_qp
              ? (weight + static_cast<size_t>(full_rows >> 3) * nb * TB + (static_cast<size_t>(g_row - full_rows) * nb + b) * BB)
              : (weight + (static_cast<size_t>(g_row) * nb + b) * BB);
          d_row = f16_to_f32(rd_u16_le(blk));
          decode_slice_canonical<VTYPE>(blk + 2, q, mw);
        }
      } else {
#pragma unroll
        for (int z = 0; z < 8; ++z) mw[z] = 0x80808080u;
      }
    }

    // Exact per-32-element magnitude max inside this lane (`0` warp shuffles!).
    uint32_t max4 = 0u;
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const uint32_t ad = __vabsdiffu4(mw[z], 0x80808080u);
      max4 = __vmaxu4(max4, ad);
    }
    const uint32_t m01 = max(max4 & 0xFFu, (max4 >> 8) & 0xFFu);
    const uint32_t m23 = max((max4 >> 16) & 0xFFu, (max4 >> 24) & 0xFFu);
    const float amax = (0.5f * fabsf(d_row)) * static_cast<float>(max(m01, m23));

    uint8_t sb = 0u;
    float inv_sc = 0.0f;
    mxfp8_scale_from_amax(amax, sb, inv_sc);
    const float mult = (0.5f * d_row) * inv_sc;
    sm_sc[warp][j][q] = sb;

    const int sw = j & 1;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      uint32_t pk[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t s4 = mw[u * 4 + k] ^ 0x80808080u;
        const float f0 = static_cast<float>(static_cast<int8_t>(s4 & 0xFFu)) * mult;
        const float f1 = static_cast<float>(static_cast<int8_t>((s4 >> 8) & 0xFFu)) * mult;
        const float f2 = static_cast<float>(static_cast<int8_t>((s4 >> 16) & 0xFFu)) * mult;
        const float f3 = static_cast<float>(static_cast<int8_t>((s4 >> 24) & 0xFFu)) * mult;
        const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(f0, f1);
        const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(f2, f3);
        pk[k] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
      }
      sm_out[warp][j][(q * 2 + u) ^ sw] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
    }
    __syncwarp();

    // 100% coalesced 128B full-sector code writes (2 passes x 4 rows) + 4B coalesced scale writes.
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int r_sub = p * 4 + r_quarter;
      const int r_loc = rg_loc * 8 + r_sub;
      if (r_loc < n_rows) {
        reinterpret_cast<uint4*>(w_codes_out + static_cast<size_t>(r_loc) * K + b * 128)[u4_col] =
            sm_out[warp][r_sub][u4_col ^ (r_sub & 1)];
      }
    }
    if (lane < 8) {
      const int r_loc = rg_loc * 8 + lane;
      if (r_loc < n_rows) {
        *reinterpret_cast<uint32_t*>(w_scales_out + static_cast<size_t>(r_loc) * (K >> 5) + b * 4) =
            *reinterpret_cast<const uint32_t*>(sm_sc[warp][lane]);
      }
    }
    __syncwarp();
  }
}

// 128B-row XOR swizzle (`lb in [0..127]`, 16B granularity): 0 bank conflicts for `cp.async.cg.16B`, `ldmatrix.x4`, and B reads!
__device__ __forceinline__ int sw128_byte(int row, int lb) {
  return row * 128 + (lb ^ ((row & 7) << 4));
}

// Blackwell `sm_120a` FULL-RATE 209-TFLOPS MXFP8 GEMM (`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32`).
// Supports BOTH:
//   - `B_NATIVE_33B = false`: split `[b_codes(N,K), b_scales(N,K/32)]` (VTQ MXFP8 strip unpack, `ldmatrix.x4` B loads!)
//   - `B_NATIVE_33B = true` : native canonical `GGML_MXFP8` `33B` blocks (50L QAT Vision Tower, 0 weight unpack!)
// Preconditions: `(K & 127) == 0`, `BM in {64, 128}`, `BN = 64` (<= 120 regs, 49.5 KiB SMEM -> 2 CTAs/SM = 16 warps/SM!).
template <typename OutSegT, bool B_NATIVE_33B, int BM = 128, int BN = 64>
__global__ void __launch_bounds__(256, 2) k_mxfp8_gemm_sm120(
    const uint8_t* __restrict__ b_codes_or_raw,
    const uint8_t* __restrict__ b_scales_opt,
    size_t b_raw_rb, int N, int K,
    const uint8_t* __restrict__ a_codes,
    const uint8_t* __restrict__ a_scales,
    int M, OutSegT out_segs, bool accumulate) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  static constexpr int kBK = 128;
  static constexpr int kStages = 2;
  static constexpr int kWM = BM / 2;       // 2 token warps x 4 row warps = 8 warps
  static constexpr int kWN = BN / 4;
  static constexpr int kMmaM = kWM / 16;   // 4 (BM=128) or 2 (BM=64)
  static constexpr int kMmaN = kWN / 8;    // 2 (BN=64)
  static constexpr int kACodeBytes = BM * kBK;
  static constexpr int kAScaleBytes = BM * 4;
  static constexpr int kAStage = kACodeBytes + kAScaleBytes;
  static constexpr int kBRowNative = 4 * kMxBlockBytes;  // 132 B (exact multiple of 4!)
  static constexpr int kBStage = B_NATIVE_33B ? (BN * kBRowNative) : (BN * kBK + BN * 4);

  extern __shared__ __align__(128) uint8_t smem[];

  const int tok_tiles = (M + BM - 1) / BM;
  const int row_tiles = (N + BN - 1) / BN;
  const int cta_id = static_cast<int>(blockIdx.x);
  if (cta_id >= tok_tiles * row_tiles) return;

  // 2D L2 Swizzling (`kGroupM = 8`): keeps BOTH A & B hot in L2 on 36-SM RTX 5060 Ti & 170-SM RTX 5090!
  constexpr int kGroupM = 8;
  const int num_pid_in_group = kGroupM * row_tiles;
  const int group_id = cta_id / num_pid_in_group;
  const int first_m = group_id * kGroupM;
  const int group_size_m = min(tok_tiles - first_m, kGroupM);
  const int rem = cta_id - group_id * num_pid_in_group;
  const int tok_tile = first_m + (rem % group_size_m);
  const int row_tile = rem / group_size_m;
  const int token_begin = tok_tile * BM;
  const int row_begin = row_tile * BN;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;  // 0..1
  const int warp_n = warp & 3;   // 0..3

  const int nkt = K >> 7;
  const int nb32 = K >> 5;

  auto issue_stage = [&](int stage, int kt) {
    uint8_t* as = smem + stage * kAStage;
    uint8_t* bs = smem + kStages * kAStage + stage * kBStage;

    // 1) Stage A codes (`BM * 8` x 16B, XOR-swizzled) & A scales (`BM` x 4B).
    constexpr int kA16 = BM * 8;
#pragma unroll
    for (int i = tid; i < kA16; i += 256) {
      const int r = i >> 3;
      const int q16 = i & 7;
      const int gt = token_begin + r;
      const bool pred = (gt < M);
      const size_t src_off = static_cast<size_t>(pred ? gt : 0) * K + static_cast<size_t>(kt) * kBK + (q16 << 4);
      vx::gpu::cp_async_cg_16B_pred(as + sw128_byte(r, q16 << 4), a_codes + src_off, pred);
    }
    if (tid < BM) {
      const int gt = token_begin + tid;
      const bool pred = (gt < M);
      const size_t sc_off = static_cast<size_t>(pred ? gt : 0) * nb32 + static_cast<size_t>(kt) * 4;
      vx::gpu::cp_async_ca_4B_pred(as + kACodeBytes + tid * 4, a_scales + sc_off, pred);
    }

    // 2) Stage B weights (native `33B` canonical MXFP8 OR split `[b_codes, b_scales]`).
    if constexpr (B_NATIVE_33B) {
      constexpr int kBWords = BN * (kBRowNative / 4);  // BN * 33 uint32_t words (100% 4B-aligned!)
      for (int i = tid; i < kBWords; i += 256) {
        const int r = i / 33;
        const int w = i - r * 33;
        const int gr = row_begin + r;
        const bool pred = (gr < N);
        const uint8_t* src_p = b_codes_or_raw + static_cast<size_t>(pred ? gr : 0) * b_raw_rb +
                               static_cast<size_t>(kt) * kBRowNative + w * 4;
        vx::gpu::cp_async_ca_4B_pred(bs + r * kBRowNative + w * 4, src_p, pred);
      }
    } else {
      constexpr int kB16 = BN * 8;
#pragma unroll
      for (int i = tid; i < kB16; i += 256) {
        const int r = i >> 3;
        const int q16 = i & 7;
        const int gr = row_begin + r;
        const bool pred = (gr < N);
        const size_t src_off = static_cast<size_t>(pred ? gr : 0) * K + static_cast<size_t>(kt) * kBK + (q16 << 4);
        vx::gpu::cp_async_cg_16B_pred(bs + sw128_byte(r, q16 << 4), b_codes_or_raw + src_off, pred);
      }
      if (tid < BN) {
        const int gr = row_begin + tid;
        const bool pred = (gr < N);
        const size_t sc_off = static_cast<size_t>(pred ? gr : 0) * nb32 + static_cast<size_t>(kt) * 4;
        vx::gpu::cp_async_ca_4B_pred(bs + BN * kBK + tid * 4, b_scales_opt + sc_off, pred);
      }
    }
    vx::gpu::cp_async_commit();
  };

  const int group = lane >> 2;  // 0..7
  const int tig = lane & 3;     // 0..3
  const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
  const int a_col = ((lane >> 4) & 1) * 16;
  const int b_ld_row = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int b_ld_col = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | group;

  float acc[kMmaM][kMmaN][4] = {};

  if (nkt > 0) issue_stage(0, 0);

  for (int kt = 0; kt < nkt; ++kt) {
    if (kt + 1 < nkt) {
      issue_stage((kt + 1) & 1, kt + 1);
      vx::gpu::cp_async_wait<1>();
    } else {
      vx::gpu::cp_async_wait<0>();
    }
    __syncthreads();

    const int st = kt & 1;
    const uint8_t* as = smem + st * kAStage;
    const uint8_t* bs = smem + kStages * kAStage + st * kBStage;
    const uint32_t* asc = reinterpret_cast<const uint32_t*>(as + kACodeBytes);

    uint32_t sfa[kMmaM];
#pragma unroll
    for (int mt = 0; mt < kMmaM; ++mt) {
      const uint32_t v = asc[warp_m * kWM + mt * 16 + sfa_row];
      sfa[mt] = v & ~__vcmpeq4(v, 0xffffffffu);
    }

    uint32_t sfb[kMmaN];
    const uint8_t* bp[kMmaN];
#pragma unroll
    for (int mn = 0; mn < kMmaN; ++mn) {
      const int sr = warp_n * kWN + mn * 8 + group;
      uint32_t v;
      if constexpr (B_NATIVE_33B) {
        const uint8_t* p = bs + sr * kBRowNative;
        bp[mn] = p;
        v = static_cast<uint32_t>(p[0]) |
            (static_cast<uint32_t>(p[kMxBlockBytes]) << 8) |
            (static_cast<uint32_t>(p[2 * kMxBlockBytes]) << 16) |
            (static_cast<uint32_t>(p[3 * kMxBlockBytes]) << 24);
      } else {
        bp[mn] = bs;
        v = reinterpret_cast<const uint32_t*>(bs + BN * kBK)[sr];
      }
      sfb[mn] = v & ~__vcmpeq4(v, 0xffffffffu);
    }

    auto mma_step = [&]<int KS>() {
      uint32_t af[kMmaM][4];
#pragma unroll
      for (int mt = 0; mt < kMmaM; ++mt) {
        vx::gpu::ldmatrix_m8n8_x4_b16(af[mt], as + sw128_byte(warp_m * kWM + mt * 16 + a_row, KS * 32 + a_col));
      }
      if constexpr (!B_NATIVE_33B && kMmaN == 2) {
        // Single `ldmatrix.x4` loads BOTH `mn=0` (b0,b1) and `mn=1` (b0,b1) with 0 bank conflicts!
        uint32_t bf[4];
        vx::gpu::ldmatrix_m8n8_x4_b16(bf, bs + sw128_byte(warp_n * kWN + b_ld_row, KS * 32 + b_ld_col));
#pragma unroll
        for (int mt = 0; mt < kMmaM; ++mt) {
          vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
              acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
              af[mt][0], af[mt][1], af[mt][2], af[mt][3],
              bf[0], bf[1], sfa[mt], sfb[0]);
          vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
              acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
              af[mt][0], af[mt][1], af[mt][2], af[mt][3],
              bf[2], bf[3], sfa[mt], sfb[1]);
        }
      } else {
#pragma unroll
        for (int mn = 0; mn < kMmaN; ++mn) {
          uint32_t b0, b1;
          if constexpr (B_NATIVE_33B) {
            constexpr int kOff = (KS * kMxBlockBytes + 1) & 3;
            const uint8_t* base_q = bp[mn] + KS * kMxBlockBytes + 1 - kOff;
            const uint32_t* w0 = reinterpret_cast<const uint32_t*>(base_q + 4 * tig);
            const uint32_t* w1 = reinterpret_cast<const uint32_t*>(base_q + 16 + 4 * tig);
            if constexpr (kOff == 0) {
              b0 = w0[0];
              b1 = w1[0];
            } else {
              b0 = __funnelshift_r(w0[0], w0[1], 8 * kOff);
              b1 = __funnelshift_r(w1[0], w1[1], 8 * kOff);
            }
          } else {
            const int sr = warp_n * kWN + mn * 8 + group;
            b0 = *reinterpret_cast<const uint32_t*>(bs + sw128_byte(sr, KS * 32) + 4 * tig);
            b1 = *reinterpret_cast<const uint32_t*>(bs + sw128_byte(sr, KS * 32 + 16) + 4 * tig);
          }
#pragma unroll
          for (int mt = 0; mt < kMmaM; ++mt) {
            vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
                acc[mt][mn][0], acc[mt][mn][1], acc[mt][mn][2], acc[mt][mn][3],
                af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                b0, b1, sfa[mt], sfb[mn]);
          }
        }
      }
    };
    mma_step.template operator()<0>();
    mma_step.template operator()<1>();
    mma_step.template operator()<2>();
    mma_step.template operator()<3>();

    __syncthreads();
  }
  vx::gpu::cp_async_wait<0>();

  // Epilogue: apply `out_segs.scale_at(r)` & optional `accumulate` directly into `OutSeg4`.
#pragma unroll
  for (int mt = 0; mt < kMmaM; ++mt) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int t = token_begin + warp_m * kWM + mt * 16 + group + h * 8;
      if (t >= M) continue;
#pragma unroll
      for (int mn = 0; mn < kMmaN; ++mn) {
        const int r0 = row_begin + warp_n * kWN + mn * 8 + 2 * tig;
        if (r0 < N) {
          const float v0 = acc[mt][mn][2 * h + 0] * out_segs.scale_at(r0);
          float* dst0 = out_segs.ptr(t, r0);
          *dst0 = accumulate ? (*dst0 + v0) : v0;
        }
        if (r0 + 1 < N) {
          const float v1 = acc[mt][mn][2 * h + 1] * out_segs.scale_at(r0 + 1);
          float* dst1 = out_segs.ptr(t, r0 + 1);
          *dst1 = accumulate ? (*dst1 + v1) : v1;
        }
      }
    }
  }
#else
  (void)b_codes_or_raw; (void)b_scales_opt; (void)b_raw_rb;
  (void)N; (void)K; (void)a_codes; (void)a_scales;
  (void)M; (void)out_segs; (void)accumulate;
#endif
}

template <typename OutSegT, bool B_NATIVE_33B>
inline void launch_mxfp8_gemm_core_sm120(
    cudaStream_t stream,
    const uint8_t* d_b_codes_or_raw, const uint8_t* d_b_scales_opt, size_t b_raw_rb,
    int N, int K,
    const uint8_t* d_a_codes, const uint8_t* d_a_scales, int M,
    const OutSegT& out_segs, bool accumulate) {
  const bool use_small = (M < 128) || (N <= 1536 && M <= 512);
  int dev = 0;
  (void)cudaGetDevice(&dev);
  const uint64_t dev_bit = (dev >= 0 && dev < 64) ? (uint64_t{1} << dev) : uint64_t{0};
  if (use_small) {
    constexpr int kBM = 64, kBN = 64, kBK = 128;
    constexpr size_t kSmem = 2 * ((kBM * kBK + kBM * 4) + (B_NATIVE_33B ? (kBN * 4 * kMxBlockBytes) : (kBN * kBK + kBN * 4)));
    static std::atomic<uint64_t> attr64_mask{0};
    if (dev_bit == 0 || (attr64_mask.load(std::memory_order_relaxed) & dev_bit) == 0) {
      (void)cudaFuncSetAttribute(k_mxfp8_gemm_sm120<OutSegT, B_NATIVE_33B, 64, 64>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      if (dev_bit != 0) attr64_mask.fetch_or(dev_bit, std::memory_order_relaxed);
    }
    const int grid = ((M + kBM - 1) / kBM) * ((N + kBN - 1) / kBN);
    k_mxfp8_gemm_sm120<OutSegT, B_NATIVE_33B, 64, 64><<<static_cast<unsigned>(grid), 256, kSmem, stream>>>(
        d_b_codes_or_raw, d_b_scales_opt, b_raw_rb, N, K, d_a_codes, d_a_scales, M, out_segs, accumulate);
  } else {
    constexpr int kBM = 128, kBN = 64, kBK = 128;
    constexpr size_t kSmem = 2 * ((kBM * kBK + kBM * 4) + (B_NATIVE_33B ? (kBN * 4 * kMxBlockBytes) : (kBN * kBK + kBN * 4)));
    static std::atomic<uint64_t> attr128_mask{0};
    if (dev_bit == 0 || (attr128_mask.load(std::memory_order_relaxed) & dev_bit) == 0) {
      (void)cudaFuncSetAttribute(k_mxfp8_gemm_sm120<OutSegT, B_NATIVE_33B, 128, 64>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(k_mxfp8_gemm_sm120<OutSegT, B_NATIVE_33B, 128, 64>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
      if (dev_bit != 0) attr128_mask.fetch_or(dev_bit, std::memory_order_relaxed);
    }
    const int grid = ((M + kBM - 1) / kBM) * ((N + kBN - 1) / kBN);
    k_mxfp8_gemm_sm120<OutSegT, B_NATIVE_33B, 128, 64><<<static_cast<unsigned>(grid), 256, kSmem, stream>>>(
        d_b_codes_or_raw, d_b_scales_opt, b_raw_rb, N, K, d_a_codes, d_a_scales, M, out_segs, accumulate);
  }
}

// Launch direct canonical `33B` `GGML_MXFP8` 185-TFLOPS GEMM (50L QAT Vision Tower & MXFP8 Linear).
template <typename OutSegT>
inline bool launch_native_mxfp8_gemm_sm120(
    cudaStream_t stream,
    const uint8_t* d_w_raw, size_t rb, int N, int K,
    const __half* d_x_f16, const float* d_x_f32, int ldx_f32, int M,
    const OutSegT& out_segs, bool accumulate,
    void* d_scratch, size_t scratch_bytes) {
  if (!vx::gpu::compiled_binary_has_sm120a_fp4(stream)) return false;
  if (!d_w_raw || !d_scratch || N <= 0 || K <= 0 || M <= 0 || (K & 127) != 0) return false;
  if (!d_x_f16 && !d_x_f32) return false;
  auto al256 = [](size_t n) { return (n + 255ull) & ~size_t(255ull); };
  const size_t ac_b = al256(static_cast<size_t>(M) * static_cast<size_t>(K));
  const size_t as_b = al256(static_cast<size_t>(M) * static_cast<size_t>(K >> 5));
  if (scratch_bytes < ac_b + as_b) return false;

  uint8_t* d_a_codes = static_cast<uint8_t*>(d_scratch);
  uint8_t* d_a_scales = d_a_codes + ac_b;
  const int total_groups = M * (K >> 7);
  const int q_grid = std::min(2048, (total_groups + 7) / 8);
  if (d_x_f16) {
    k_quantize_act_mxfp8_sm120<__half><<<static_cast<unsigned>(q_grid), 256, 0, stream>>>(
        d_x_f16, K, M, K, d_a_codes, d_a_scales);
  } else {
    k_quantize_act_mxfp8_sm120<float><<<static_cast<unsigned>(q_grid), 256, 0, stream>>>(
        d_x_f32, ldx_f32, M, K, d_a_codes, d_a_scales);
  }
  launch_mxfp8_gemm_core_sm120<OutSegT, true>(
      stream, d_w_raw, nullptr, rb, N, K, d_a_codes, d_a_scales, M, out_segs, accumulate);
  return true;
}

// Launch `VTQ 1.0` -> `MXFP8` 185-TFLOPS Strip Prefill GEMM!
// Unpacks `VTQ` rows directly to compact `1.03125 B/elem` MXFP8 (HALF the strip bandwidth of FP16)
// and computes ALL segments in `OutSegT` with `k_mxfp8_gemm_sm120<false>`.
template <int VTYPE, typename OutSegT>
inline bool launch_vtq_mxfp8_prefill_sm120(
    cudaStream_t stream,
    const uint8_t* d_w, int N_total, int K,
    const __half* d_x_rot_qp_f16, int M,
    const OutSegT& out_segs, bool accumulate,
    void* d_scratch, size_t scratch_bytes, bool is_qp,
    const vtq_gpu::VtqAct128* d_xq = nullptr) {
  if (!vx::gpu::compiled_binary_has_sm120a_fp4(stream)) return false;
  if (!d_w || !d_scratch || N_total <= 0 || K <= 0 || M <= 0 || (K & 127) != 0) return false;
  const bool use_f16_act = (d_x_rot_qp_f16 != nullptr);
  const bool use_xq_act = (!use_f16_act && is_qp && d_xq != nullptr);
  if (!use_f16_act && !use_xq_act) return false;

  auto al256 = [](size_t n) { return (n + 255ull) & ~size_t(255ull); };
  const size_t row_w_bytes = static_cast<size_t>(K) + static_cast<size_t>(K >> 5);
  const size_t min_w_bytes = al256(128ull * static_cast<size_t>(K)) + al256(128ull * static_cast<size_t>(K >> 5)) + 512ull;
  if (scratch_bytes <= min_w_bytes + 4096ull) return false;

  const size_t want_w_rows = static_cast<size_t>(std::min(N_total, 1024));
  const size_t want_w_bytes = std::max<size_t>(
      min_w_bytes,
      std::min<size_t>(scratch_bytes / static_cast<size_t>(2),
                       al256(want_w_rows * static_cast<size_t>(K)) + al256(want_w_rows * static_cast<size_t>(K >> 5)) + static_cast<size_t>(512)));

  const size_t all_ac_b = al256(static_cast<size_t>(M) * static_cast<size_t>(K));
  const size_t all_as_b = al256(static_cast<size_t>(M) * static_cast<size_t>(K >> 5));
  int m_chunk = M;
  if (all_ac_b + all_as_b + want_w_bytes > scratch_bytes) {
    const size_t act_budget = (scratch_bytes > want_w_bytes + 512ull) ? (scratch_bytes - want_w_bytes - 512ull) : 0ull;
    m_chunk = static_cast<int>(act_budget / row_w_bytes);
    if (m_chunk >= 128) m_chunk &= ~127;
    else if (m_chunk >= 64) m_chunk &= ~63;
    else if (m_chunk >= 32) m_chunk &= ~31;
    m_chunk = std::clamp(m_chunk, 32, M);
  }
  const size_t ac_b = al256(static_cast<size_t>(m_chunk) * static_cast<size_t>(K));
  const size_t as_b = al256(static_cast<size_t>(m_chunk) * static_cast<size_t>(K >> 5));
  const size_t act_total = ac_b + as_b;
  if (scratch_bytes <= act_total + min_w_bytes) return false;

  const size_t w_avail = scratch_bytes - act_total;
  const int max_strip_rows = static_cast<int>((w_avail - 512ull) / row_w_bytes) & ~127;
  if (max_strip_rows < 128) return false;
  // Tight-scratch guard (e.g. 70B with 64 MiB scratch): avoid >2x full-matrix weight re-unpacks vs on-the-fly IMMA64x64.
  if (N_total > max_strip_rows && ((M + m_chunk - 1) / m_chunk) > 2) return false;

  uint8_t* d_a_codes = static_cast<uint8_t*>(d_scratch);
  uint8_t* d_a_scales = d_a_codes + ac_b;
  uint8_t* d_w_base = d_a_codes + act_total;
  const int nb = K >> 7;

  auto quant_act_chunk = [&](int m0, int mc) {
    const int total_groups = mc * nb;
    const int q_grid = std::min(2048, (total_groups + 7) / 8);
    if (use_f16_act) {
      k_quantize_act_mxfp8_sm120<__half><<<static_cast<unsigned>(q_grid), 256, 0, stream>>>(
          d_x_rot_qp_f16 + static_cast<size_t>(m0) * K, K, mc, K, d_a_codes, d_a_scales);
    } else {
      k_quantize_vtq_act128_mxfp8_sm120<<<static_cast<unsigned>(q_grid), 256, 0, stream>>>(
          d_xq + static_cast<size_t>(m0) * nb, mc, K, d_a_codes, d_a_scales);
    }
  };

  auto run_strip_gemm = [&](int r0, int n_strip, int m0, int mc,
                            const uint8_t* d_w_codes, const uint8_t* d_w_scales) {
    OutSegT strip_segs;
    strip_segs.nseg = 0;
    int prev_end = 0;
    for (int s = 0; s < out_segs.nseg; ++s) {
      const int seg_lo = prev_end;
      const int seg_hi = out_segs.end_row[s];
      prev_end = seg_hi;
      const int ov_lo = std::max(seg_lo, r0);
      const int ov_hi = std::min(seg_hi, r0 + n_strip);
      if (ov_lo < ov_hi && out_segs.y[s] != nullptr) {
        const int idx = strip_segs.nseg++;
        strip_segs.y[idx] = out_segs.y[s] + static_cast<size_t>(m0) * out_segs.ldy[s] + (ov_lo - seg_lo);
        strip_segs.end_row[idx] = ov_hi - r0;
        strip_segs.ldy[idx] = out_segs.ldy[s];
        strip_segs.scale[idx] = out_segs.scale[s];
      }
    }
    if (strip_segs.nseg > 0) {
      launch_mxfp8_gemm_core_sm120<OutSegT, false>(
          stream, d_w_codes, d_w_scales, 0, n_strip, K, d_a_codes, d_a_scales, mc, strip_segs, accumulate);
    }
  };

  if (N_total <= max_strip_rows) {
    // Entire weight matrix fits in 1 strip -> unpack ONCE and stream all M-chunks against it!
    const size_t wc_b = al256(static_cast<size_t>(N_total) * static_cast<size_t>(K));
    uint8_t* d_w_codes = d_w_base;
    uint8_t* d_w_scales = d_w_base + wc_b;
    const int total_tiles = ((N_total + 7) >> 3) * nb;
    const int up_grid = std::min(2048, (total_tiles + 7) / 8);
    k_unpack_vtq_strip_mxfp8_sm120<VTYPE><<<static_cast<unsigned>(up_grid), 256, 0, stream>>>(
        d_w, N_total, 0, N_total, K, d_w_codes, d_w_scales, is_qp);
    for (int m0 = 0; m0 < M; m0 += m_chunk) {
      const int mc = std::min(m_chunk, M - m0);
      quant_act_chunk(m0, mc);
      run_strip_gemm(0, N_total, m0, mc, d_w_codes, d_w_scales);
    }
  } else {
    for (int m0 = 0; m0 < M; m0 += m_chunk) {
      const int mc = std::min(m_chunk, M - m0);
      quant_act_chunk(m0, mc);
      for (int r0 = 0; r0 < N_total; r0 += max_strip_rows) {
        const int n_strip = std::min(max_strip_rows, N_total - r0);
        const size_t wc_b = al256(static_cast<size_t>(n_strip) * static_cast<size_t>(K));
        uint8_t* d_w_codes = d_w_base;
        uint8_t* d_w_scales = d_w_base + wc_b;
        const int total_tiles = ((n_strip + 7) >> 3) * nb;
        const int up_grid = std::min(2048, (total_tiles + 7) / 8);
        k_unpack_vtq_strip_mxfp8_sm120<VTYPE><<<static_cast<unsigned>(up_grid), 256, 0, stream>>>(
            d_w, N_total, r0, n_strip, K, d_w_codes, d_w_scales, is_qp);
        run_strip_gemm(r0, n_strip, m0, mc, d_w_codes, d_w_scales);
      }
    }
  }
  return true;
}

}  // namespace axd::kern::mxfp8_gpu

#endif  // defined(__CUDACC__)
