// src/arch/blackwell/bw_mistral5_sm120.cu
// BlackwellXceed sm_120a / sm_121a Native 5th-Gen FP4 (NVFP4/MXFP4) & MXFP8 Engine for
// Mistral 5 Nano (95B, D_lat=768, uniform exp_ff) & Mistral 5 Flash (422B, D_lat=1536, ragged ffn_exp_ff).
//
// Features:
//   1. Dense / Shared / Attention / Latent Linear (`bw_m5_try_linear`):
//      - Prefill (R >= 16): 5th-gen `mma.m16n8k64.kind::mxf4nvf4` (1-Term fast / 2-Term Exact) & `m16n8k32.mxf8f6f4`!
//      - Decode / Spec (R = 1..15): 1-cycle `cvt.rn.f16x2.e2m1x2` + `ld.global.nc.L1::no_allocate` single-weight-read GEMV!
//   2. Grouped Latent MoE Up & Down (`bw_m5_try_moe_up`, `bw_m5_try_moe_down`):
//      - Supports BOTH uniform `exp_ff` (Nano-95B) AND ragged per-expert `exp_ff_opt[g]` (Flash-422B)!
//      - Decode / SpecTree (`R_hint < 32` or `exact_mode`): 1-cycle `cvt.rn.f16x2.e2m1x2` warp GEMV saturating GDDR7 / UMA.
//      - Prefill (`R_hint >= 32`, `!exact_mode`): 5th-gen `mma.m16n8k64.kind::mxf4nvf4` in-CTA FP4 Tensor Core tiles
//        (7 KiB SMEM, 0 global scratch, 100% CUDA-Graph safe, uniform & ragged Flash-422B native!).

#include "arch/blackwell/bw_mistral5_sm120.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "arch/blackwell/bw_common_sm120.cuh"
#include "arch/blackwell/bw_fp4_moe_sm120.cuh"
#include "arch/blackwell/bw_mxfp8_vtq_moe_sm120.cuh"
#include "core/ggml_types.h"
#include "quant/nvfp4.h"
#include "quant/vtq.h"

namespace vx::arch::blackwell {
namespace {

BW_HD inline int64_t fp4_row_bytes(Fp4WeightLayout wlay, int K) {
  switch (wlay) {
    case Fp4WeightLayout::GgmlNvfp4: return static_cast<int64_t>(K / 64) * 36;
    case Fp4WeightLayout::GgmlMxfp4: return static_cast<int64_t>(K / 32) * 17;
    case Fp4WeightLayout::VxNvfp4:   return static_cast<int64_t>(K / 32) * 18;
    default:                         return static_cast<int64_t>(K / 2);
  }
}

// High-speed 1-cycle `cvt.rn.f16x2.e2m1x2` zero-spill FP4 decode/SpecTree dense GEMV (`R = 1..15`).
template <Fp4WeightLayout WLAY>
__global__ void __launch_bounds__(256, 3) k_bw_m5_fp4_gemv_sm120(
    const uint8_t* __restrict__ W, int64_t row_bytes,
    const float* __restrict__ X, int ld_x,
    float* __restrict__ Y, int ld_y,
    int R, int M, int K, bool add_to_y) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= M) return;

  const uint8_t* w_row = W + static_cast<int64_t>(row) * row_bytes;
  const int nb64 = K >> 6;

  for (int rb = 0; rb < R; rb += 4) {
    const int cnt = min(4, R - rb);
    if (cnt == 1) {
      float acc[1] = {0.0f};
      const float* x0 = X + static_cast<int64_t>(rb) * ld_x;
      for (int b64 = lane; b64 < nb64; b64 += 32) {
        const float* xb[1] = {x0 + static_cast<int64_t>(b64) * 64};
        bw_fp4_dot_block64_stream<WLAY, float, 1>(w_row, nullptr, b64, xb, 1, acc);
      }
      float v = acc[0];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
      if (lane == 0) {
        float* dst = Y + static_cast<int64_t>(rb) * ld_y + row;
        *dst = add_to_y ? (*dst + v) : v;
      }
    } else {
      float acc[4] = {};
      const float* xrow[4] = {
          X + static_cast<int64_t>(rb + 0) * ld_x,
          X + static_cast<int64_t>(min(rb + 1, R - 1)) * ld_x,
          X + static_cast<int64_t>(min(rb + 2, R - 1)) * ld_x,
          X + static_cast<int64_t>(min(rb + 3, R - 1)) * ld_x};
      for (int b64 = lane; b64 < nb64; b64 += 32) {
        const int64_t off = static_cast<int64_t>(b64) * 64;
        const float* xb[4] = {xrow[0] + off, xrow[1] + off, xrow[2] + off, xrow[3] + off};
        bw_fp4_dot_block64_stream<WLAY, float, 4>(w_row, nullptr, b64, xb, cnt, acc);
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t >= cnt) break;
        float v = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
        if (lane == 0) {
          float* dst = Y + static_cast<int64_t>(rb + t) * ld_y + row;
          *dst = add_to_y ? (*dst + v) : v;
        }
      }
    }
  }
}

// Grouped Latent MoE Up kernel (`[R, D_lat] -> [cells, exp_ff]`) supporting uniform Nano & ragged Flash `exp_ff_opt[g]`.
template <Fp4WeightLayout WLAY>
__global__ void __launch_bounds__(256, 2) k_bw_m5_moe_fp4_up_sm120(
    int ng_max, int K, int M_max,
    const uint64_t* __restrict__ ptr_up,
    const int* __restrict__ starts,
    const int* __restrict__ cell_row,
    const int* __restrict__ exp_ff_opt,
    const float* __restrict__ x_f32,
    float* __restrict__ h_out, int h_stride,
    const int* __restrict__ d_counts) {
  const int ng = d_counts ? min(ng_max, d_counts[0]) : ng_max;
  if (ng <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= M_max) return;

  const int64_t rb = fp4_row_bytes(WLAY, K);
  const int nb64 = K >> 6;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int eff_m = exp_ff_opt ? exp_ff_opt[g] : M_max;
    if (row >= eff_m) continue;
    const uint64_t waddr = ptr_up[g];
    if (waddr == 0ull) continue;
    const uint8_t* w_row = reinterpret_cast<const uint8_t*>(waddr) + static_cast<int64_t>(row) * rb;

    const int e0 = starts[g];
    const int e1 = starts[g + 1];
    for (int eb = e0; eb < e1; eb += 4) {
      const int cnt = min(4, e1 - eb);
      int rows_in[4] = {0, 0, 0, 0};
#pragma unroll
      for (int t = 0; t < 4; ++t) if (t < cnt) rows_in[t] = cell_row[eb + t];

      if (cnt == 1) {
        float acc[1] = {0.0f};
        const float* x0 = x_f32 + static_cast<int64_t>(rows_in[0]) * K;
        for (int b64 = lane; b64 < nb64; b64 += 32) {
          const float* xb[1] = {x0 + static_cast<int64_t>(b64) * 64};
          bw_fp4_dot_block64_stream<WLAY, float, 1>(w_row, nullptr, b64, xb, 1, acc);
        }
        float v = acc[0];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
        if (lane == 0) h_out[static_cast<int64_t>(eb) * h_stride + row] = v;
      } else {
        float acc[4] = {};
        const float* xrow[4] = {
            x_f32 + static_cast<int64_t>(rows_in[0]) * K,
            x_f32 + static_cast<int64_t>(rows_in[1]) * K,
            x_f32 + static_cast<int64_t>(rows_in[2]) * K,
            x_f32 + static_cast<int64_t>(rows_in[3]) * K};
        for (int b64 = lane; b64 < nb64; b64 += 32) {
          const int64_t off = static_cast<int64_t>(b64) * 64;
          const float* xb[4] = {xrow[0] + off, xrow[1] + off, xrow[2] + off, xrow[3] + off};
          bw_fp4_dot_block64_stream<WLAY, float, 4>(w_row, nullptr, b64, xb, cnt, acc);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          if (t >= cnt) break;
          float v = acc[t];
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
          if (lane == 0) h_out[static_cast<int64_t>(eb + t) * h_stride + row] = v;
        }
      }
    }
  }
}

// Grouped Latent MoE Down kernel (`[cells, exp_ff] -> [R, D_lat]`) supporting uniform Nano & ragged Flash `exp_ff_opt[g]`.
template <Fp4WeightLayout WLAY, bool ATOMIC_OUT>
__global__ void __launch_bounds__(256, 2) k_bw_m5_moe_fp4_down_sm120(
    int ng_max, int K_max, int M,
    const uint64_t* __restrict__ ptr_down,
    const int* __restrict__ starts,
    const int* __restrict__ cell_row,
    const float* __restrict__ cell_w,
    const int* __restrict__ exp_ff_opt,
    const float* __restrict__ h_f32, int h_stride,
    float* __restrict__ z_out,
    const int* __restrict__ d_counts) {
  const int ng = d_counts ? min(ng_max, d_counts[0]) : ng_max;
  if (ng <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= M) return;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int eff_k = exp_ff_opt ? exp_ff_opt[g] : K_max;
    if (eff_k <= 0) continue;
    const uint64_t waddr = ptr_down[g];
    if (waddr == 0ull) continue;
    const int64_t rb = fp4_row_bytes(WLAY, eff_k);
    const uint8_t* w_row = reinterpret_cast<const uint8_t*>(waddr) + static_cast<int64_t>(row) * rb;
    const int nb64 = eff_k >> 6;

    const int e0 = starts[g];
    const int e1 = starts[g + 1];
    for (int eb = e0; eb < e1; eb += 4) {
      const int cnt = min(4, e1 - eb);
      if (cnt == 1) {
        float acc[1] = {0.0f};
        const float* h0 = h_f32 + static_cast<int64_t>(eb) * h_stride;
        for (int b64 = lane; b64 < nb64; b64 += 32) {
          const float* hb[1] = {h0 + static_cast<int64_t>(b64) * 64};
          bw_fp4_dot_block64_stream<WLAY, float, 1>(w_row, nullptr, b64, hb, 1, acc);
        }
        float v = acc[0];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
        if (lane == 0) {
          const float wv = v * (cell_w ? cell_w[eb] : 1.0f);
          if constexpr (ATOMIC_OUT) {
            atomicAdd(z_out + static_cast<int64_t>(cell_row[eb]) * M + row, wv);
          } else {
            z_out[static_cast<int64_t>(eb) * M + row] = wv;
          }
        }
      } else {
        float acc[4] = {};
        const float* hrow[4] = {
            h_f32 + static_cast<int64_t>(eb + 0) * h_stride,
            h_f32 + static_cast<int64_t>(min(eb + 1, e1 - 1)) * h_stride,
            h_f32 + static_cast<int64_t>(min(eb + 2, e1 - 1)) * h_stride,
            h_f32 + static_cast<int64_t>(min(eb + 3, e1 - 1)) * h_stride};
        for (int b64 = lane; b64 < nb64; b64 += 32) {
          const int64_t off = static_cast<int64_t>(b64) * 64;
          const float* hb[4] = {hrow[0] + off, hrow[1] + off, hrow[2] + off, hrow[3] + off};
          bw_fp4_dot_block64_stream<WLAY, float, 4>(w_row, nullptr, b64, hb, cnt, acc);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          if (t >= cnt) break;
          float v = acc[t];
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
          if (lane == 0) {
            const float wv = v * (cell_w ? cell_w[eb + t] : 1.0f);
            if constexpr (ATOMIC_OUT) {
              atomicAdd(z_out + static_cast<int64_t>(cell_row[eb + t]) * M + row, wv);
            } else {
              z_out[static_cast<int64_t>(eb + t) * M + row] = wv;
            }
          }
        }
      }
    }
  }
}

// Helper: stage a 64-element half-tile (kt = eff_k >> 7 when (eff_k & 64) != 0) into sm_b_codes/sm_b_scales.
template <Fp4WeightLayout WLAY, int BN, int NTHREADS>
__device__ __forceinline__ void bw_stage_fp4_b_half64_tile(
    int tid, int kt, int row_begin, int N,
    const uint8_t* __restrict__ w_raw, int64_t row_bytes,
    uint8_t* __restrict__ sm_b_codes, uint32_t (*sm_b_scales)[BN]) {
  if constexpr (WLAY == Fp4WeightLayout::GgmlMxfp4) {
    constexpr int kWork = BN * 2;  // 2 x 32-elem blocks = 64 elems per row
#pragma unroll
    for (int i = tid; i < kWork; i += NTHREADS) {
      const int r = i >> 1;
      const int b32 = i & 1;
      const int gr = row_begin + r;
      uint4 qv = make_uint4(0u, 0u, 0u, 0u);
      uint8_t sb = 0u;
      if (gr < N) {
        const uint8_t* bp = w_raw + static_cast<int64_t>(gr) * row_bytes +
                            static_cast<int64_t>(kt * 4 + b32) * 17;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(bp);
        const unsigned off = static_cast<unsigned>(addr & 3u);
        const uint32_t* base = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
        const uint32_t w0 = __ldg(base + 0);
        const uint32_t w1 = __ldg(base + 1);
        const uint32_t w2 = __ldg(base + 2);
        const uint32_t w3 = __ldg(base + 3);
        const uint32_t w4 = __ldg(base + 4);
        sb = static_cast<uint8_t>((w0 >> (off * 8u)) & 0xFFu);
        if (sb == 0xFFu) sb = 0u;
        if (off == 3u) {
          qv = make_uint4(w1, w2, w3, w4);
        } else {
          const unsigned sh = (off + 1u) * 8u;
          qv = make_uint4(__funnelshift_r(w0, w1, sh), __funnelshift_r(w1, w2, sh),
                          __funnelshift_r(w2, w3, sh), __funnelshift_r(w3, w4, sh));
        }
      }
      *reinterpret_cast<uint4*>(sm_b_codes + sw64_byte(r, b32 * 16)) = qv;
      if (b32 == 0) sm_b_scales[0][r] = static_cast<uint32_t>(sb);
      else reinterpret_cast<uint8_t*>(&sm_b_scales[0][r])[1] = sb;
    }
  } else if constexpr (WLAY == Fp4WeightLayout::GgmlNvfp4) {
    constexpr int kWork = BN * 2;
#pragma unroll
    for (int i = tid; i < kWork; i += NTHREADS) {
      const int r = i >> 1;
      const int h16 = i & 1;
      const int gr = row_begin + r;
      uint4 qv = make_uint4(0u, 0u, 0u, 0u);
      uint32_t sc = 0u;
      if (gr < N) {
        const uint8_t* bp = w_raw + static_cast<int64_t>(gr) * row_bytes + static_cast<int64_t>(kt * 2) * 36;
        if (h16 == 0) sc = sanitize_ue4m3x4(ld_u32_fast_aligned4(bp));
        const uint8_t* qp = bp + 4 + h16 * 16;
        qv = make_uint4(ld_u32_fast_aligned4(qp + 0), ld_u32_fast_aligned4(qp + 4),
                        ld_u32_fast_aligned4(qp + 8), ld_u32_fast_aligned4(qp + 12));
      }
      *reinterpret_cast<uint4*>(sm_b_codes + sw64_byte(r, h16 * 16)) = qv;
      if (h16 == 0) sm_b_scales[0][r] = sc;
    }
  } else if constexpr (WLAY == Fp4WeightLayout::VxNvfp4) {
    constexpr int kWork = BN * 2;
#pragma unroll
    for (int i = tid; i < kWork; i += NTHREADS) {
      const int r = i >> 1;
      const int h32 = i & 1;
      const int gr = row_begin + r;
      uint4 qv = make_uint4(0u, 0u, 0u, 0u);
      uint16_t sc2 = 0u;
      if (gr < N) {
        const uint8_t* bp = w_raw + static_cast<int64_t>(gr) * row_bytes + static_cast<int64_t>(kt * 4 + h32) * 18;
        const uint8_t s0 = __ldg(bp + 0) & 0x7Fu;
        const uint8_t s1 = __ldg(bp + 1) & 0x7Fu;
        sc2 = static_cast<uint16_t>((s0 == 0x7Fu ? 0u : s0) | ((s1 == 0x7Fu ? 0u : s1) << 8));
        const uint8_t* qp = bp + 2;
        qv = make_uint4(ld_unaligned_u32(qp + 0), ld_unaligned_u32(qp + 4),
                        ld_unaligned_u32(qp + 8), ld_unaligned_u32(qp + 12));
      }
      *reinterpret_cast<uint4*>(sm_b_codes + sw64_byte(r, h32 * 16)) = qv;
      reinterpret_cast<uint16_t*>(&sm_b_scales[0][r])[h32] = sc2;
    }
  }
}

// Exact FP32 reference kernel for ragged MXFP4 MoE (`--mode exact` / `pf-kcheck` on Mistral 5 Flash 422B).
template <bool IS_DOWN, bool ATOMIC_OUT>
__global__ void __launch_bounds__(256, 2) k_bw_m5_moe_mxfp4_exact_sm120(
    int ng_max, int K_max, int M_max,
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const int* __restrict__ exp_ff_opt,
    const float* __restrict__ act_f32, int act_stride,
    float* __restrict__ out_f32, int out_stride,
    const int* __restrict__ d_counts) {
  const int ng = d_counts ? min(ng_max, d_counts[0]) : ng_max;
  if (ng <= 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= M_max) return;

  constexpr int8_t kVal2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int eff_k = IS_DOWN ? (exp_ff_opt ? exp_ff_opt[g] : K_max) : K_max;
    const int eff_m = IS_DOWN ? M_max : (exp_ff_opt ? exp_ff_opt[g] : M_max);
    if (eff_k <= 0 || row >= eff_m) continue;
    const uint64_t waddr = ptrs[g];
    if (waddr == 0ull) continue;
    const int nb32 = eff_k >> 5;
    const int64_t rb = static_cast<int64_t>(nb32) * 17;
    const uint8_t* w_row = reinterpret_cast<const uint8_t*>(waddr) + static_cast<int64_t>(row) * rb;
    const int e0 = starts[g];
    const int e1 = starts[g + 1];
    for (int e = e0; e < e1; ++e) {
      const int src_row = IS_DOWN ? e : cell_row[e];
      const float* xp = act_f32 + static_cast<int64_t>(src_row) * act_stride;
      float acc = 0.0f;
      for (int b = lane; b < nb32; b += 32) {
        const uint8_t* bp = w_row + static_cast<int64_t>(b) * 17;
        const float sc = vx::quant::nvfp::ue8m0_to_f32_half(__ldg(bp));
        const float* xb = xp + static_cast<int64_t>(b) * 32;
        float bsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const uint8_t q = __ldg(bp + 1 + j);
          bsum = fmaf(static_cast<float>(kVal2[q & 0x0Fu]), __ldg(xb + j), bsum);
          bsum = fmaf(static_cast<float>(kVal2[q >> 4]), __ldg(xb + j + 16), bsum);
        }
        acc = fmaf(sc, bsum, acc);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, o);
      if (lane == 0) {
        if constexpr (!IS_DOWN) {
          out_f32[static_cast<int64_t>(e) * out_stride + row] = acc;
        } else {
          const float wv = acc * (cell_w ? cell_w[e] : 1.0f);
          if constexpr (ATOMIC_OUT) atomicAdd(out_f32 + static_cast<int64_t>(cell_row[e]) * out_stride + row, wv);
          else out_f32[static_cast<int64_t>(e) * out_stride + row] = wv;
        }
      }
    }
  }
}

// =================================================================================================
// 5th-Gen `mma.m16n8k64.kind::mxf4nvf4` Grouped Latent MoE Prefill Kernel (`BM=32, BN=64, BK=128`)
// 7 KiB SMEM, 128 threads (4 warps), 0 global scratch, supports uniform Nano-95B & ragged Flash-422B!
//   IS_DOWN=false: Up   (`[R, D_lat]` -> `[cells, exp_ff]`, gathers `x_f32[cell_row[e], :]`)
//   IS_DOWN=true : Down (`[cells, exp_ff]` -> `[R, D_lat]` or `[cells, D_lat]`, reads `h_f32[e, :]`)
// =================================================================================================
template <Fp4WeightLayout WLAY, bool IS_DOWN, bool ATOMIC_OUT>
__global__ void __launch_bounds__(128, 4) k_bw_m5_moe_fp4_tc_sm120(
    int ng_max, int K_max, int M_max,
    const uint64_t* __restrict__ ptrs,
    const int* __restrict__ starts,
    const int* __restrict__ cell_row,
    const float* __restrict__ cell_w,
    const int* __restrict__ exp_ff_opt,
    const float* __restrict__ act_f32, int act_stride,
    float* __restrict__ out_f32, int out_stride,
    const int* __restrict__ d_counts) {
  constexpr bool kIsMx = fp4_layout_is_mxfp4(WLAY);
  constexpr Fp4ActOrder kActOrd = act_order_for_weight(WLAY);
  constexpr int BM = 32;
  constexpr int BN = 64;

  const int ng = d_counts ? min(ng_max, d_counts[0]) : ng_max;
  if (ng <= 0) return;

  __shared__ struct {
    alignas(16) uint8_t a_codes[BM * 64];
    alignas(16) uint8_t a_scales_u8[BM][8];
    alignas(16) uint8_t b_codes[BN * 64];
    alignas(16) uint32_t b_scales[2][BN];
  } sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 1;  // 0..1 -> 16 rows each
  const int warp_n = warp & 1;   // 0..1 -> 32 cols each
  const int row_begin = static_cast<int>(blockIdx.x) * BN;
  if (row_begin >= M_max) return;

  const int a_row_off = lane & 15;
  const int a_col_byte = (lane >> 4) << 4;
  const int b4_row_off = (lane & 7) | ((lane & 16) >> 1);
  const int b4_col_byte = ((lane >> 3) & 1) << 4;
  const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
  const int sfb_row = lane >> 2;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int eff_k = IS_DOWN ? (exp_ff_opt ? exp_ff_opt[g] : K_max) : K_max;
    const int eff_m = IS_DOWN ? M_max : (exp_ff_opt ? exp_ff_opt[g] : M_max);
    if (eff_k <= 0 || row_begin >= eff_m) continue;
    const uint64_t waddr = ptrs[g];
    if (waddr == 0ull) continue;

    const uint8_t* wbase = reinterpret_cast<const uint8_t*>(waddr);
    const int64_t rb = fp4_row_bytes(WLAY, eff_k);
    const int nkt = eff_k >> 7;
    const int e0 = starts[g];
    const int e1 = starts[g + 1];

    for (int eb = e0 + static_cast<int>(blockIdx.z) * BM; eb < e1; eb += static_cast<int>(gridDim.z) * BM) {
      const int cnt = min(BM, e1 - eb);
      float acc[4][4] = {};  // 1 M-tile (16) x 4 N-tiles (32) = 16 acc regs/thread!

      for (int kt = 0; kt < nkt; ++kt) {
        const int k_base = kt * 128;

        // 1) In-CTA FP4 activation quantization directly from FP32 `act_f32` into SMEM.
        if constexpr (kIsMx) {
          // 32 rows x 4 segs32 = 128 segments -> 1 segment per thread!
          const int m_loc = tid >> 2;
          const int seg = tid & 3;
          float vals[32];
          if (m_loc < cnt) {
            const int src_row = IS_DOWN ? (eb + m_loc) : cell_row[eb + m_loc];
            const float* xp = act_f32 + static_cast<int64_t>(src_row) * act_stride + k_base + seg * 32;
#pragma unroll
            for (int i = 0; i < 32; ++i) vals[i] = __ldg(xp + i);
          } else {
#pragma unroll
            for (int i = 0; i < 32; ++i) vals[i] = 0.0f;
          }
          uint4 q16;
          uint8_t sc = 127u;
          bw_quant32_mxfp4_regs<kActOrd>(vals, q16, sc);
          *reinterpret_cast<uint4*>(sm.a_codes + sw64_byte(m_loc, seg * 16)) = q16;
          sm.a_scales_u8[m_loc][seg] = sc;
        } else {
          // 32 rows x 8 segs16 = 256 segments -> 2 segments per thread!
#pragma unroll
          for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 128;
            const int m_loc = idx >> 3;
            const int seg = idx & 7;
            float vals[16];
            if (m_loc < cnt) {
              const int src_row = IS_DOWN ? (eb + m_loc) : cell_row[eb + m_loc];
              const float* xp = act_f32 + static_cast<int64_t>(src_row) * act_stride + k_base + seg * 16;
#pragma unroll
              for (int i = 0; i < 16; ++i) vals[i] = __ldg(xp + i);
            } else {
#pragma unroll
              for (int i = 0; i < 16; ++i) vals[i] = 0.0f;
            }
            uint2 q8;
            uint8_t sc = 0x38u;
            bw_quant16_nvfp4_regs<kActOrd>(vals, q8, sc);
            *reinterpret_cast<uint2*>(sm.a_codes + sw64_byte(m_loc, seg * 8)) = q8;
            sm.a_scales_u8[m_loc][seg] = sc;
          }
        }

        // 2) Stage 64 x 128 FP4 weights + scales into SMEM (explicit NTHREADS=128!).
        bw_stage_fp4_b_tile<WLAY, BN, 128>(tid, kt, row_begin, eff_m, eff_k, wbase, nullptr, rb,
                                           sm.b_codes, sm.b_scales);
        __syncthreads();

        // 3) 5th-gen mma.m16n8k64 (K64 = 0, 1).
        auto run_k64 = [&]<int K64>() {
          constexpr int kScSlot = kIsMx ? 0 : K64;
          const int m_base = warp_m * 16;
          uint32_t af[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(af, sm.a_codes + sw64_byte(m_base + a_row_off, K64 * 32 + a_col_byte));
          const uint32_t raw_sa = *reinterpret_cast<const uint32_t*>(&sm.a_scales_u8[m_base + sfa_row][kScSlot * 4]);
          const uint32_t asc = kIsMx ? sanitize_ue8m0x4(raw_sa) : sanitize_ue4m3x4(raw_sa);

#pragma unroll
          for (int p = 0; p < 2; ++p) {
            const int r_base = warp_n * 32 + p * 16;
            uint32_t bf[4];
            vx::gpu::ldmatrix_m8n8_x4_b16(bf, sm.b_codes + sw64_byte(r_base + b4_row_off, K64 * 32 + b4_col_byte));
            const uint32_t bsc0 = sm.b_scales[kScSlot][r_base + sfb_row];
            const uint32_t bsc1 = sm.b_scales[kScSlot][r_base + 8 + sfb_row];
            if constexpr (kIsMx) {
              constexpr int kMxBid = (K64 == 0) ? 0 : 2;
              mma_m16n8k64_mxfp4_ue8m0_sel<kMxBid>(
                  acc[p * 2 + 0][0], acc[p * 2 + 0][1], acc[p * 2 + 0][2], acc[p * 2 + 0][3],
                  af[0], af[1], af[2], af[3], bf[0], bf[1], asc, bsc0);
              mma_m16n8k64_mxfp4_ue8m0_sel<kMxBid>(
                  acc[p * 2 + 1][0], acc[p * 2 + 1][1], acc[p * 2 + 1][2], acc[p * 2 + 1][3],
                  af[0], af[1], af[2], af[3], bf[2], bf[3], asc, bsc1);
            } else {
              vx::gpu::mma_m16n8k64_nvfp4_ue4m3(
                  acc[p * 2 + 0][0], acc[p * 2 + 0][1], acc[p * 2 + 0][2], acc[p * 2 + 0][3],
                  af[0], af[1], af[2], af[3], bf[0], bf[1], asc, bsc0);
              vx::gpu::mma_m16n8k64_nvfp4_ue4m3(
                  acc[p * 2 + 1][0], acc[p * 2 + 1][1], acc[p * 2 + 1][2], acc[p * 2 + 1][3],
                  af[0], af[1], af[2], af[3], bf[2], bf[3], asc, bsc1);
            }
          }
        };
        run_k64.template operator()<0>();
        run_k64.template operator()<1>();
        __syncthreads();
      }

      // Safe 64-element tail for ragged experts where eff_k % 128 == 64!
      if ((eff_k & 64) != 0) {
        const int k_base = nkt * 128;
        if constexpr (kIsMx) {
          const int m_loc = tid >> 2;
          const int seg = tid & 3;
          if (seg < 2) {
            float vals[32];
            if (m_loc < cnt) {
              const int src_row = IS_DOWN ? (eb + m_loc) : cell_row[eb + m_loc];
              const float* xp = act_f32 + static_cast<int64_t>(src_row) * act_stride + k_base + seg * 32;
#pragma unroll
              for (int i = 0; i < 32; ++i) vals[i] = __ldg(xp + i);
            } else {
#pragma unroll
              for (int i = 0; i < 32; ++i) vals[i] = 0.0f;
            }
            uint4 q16;
            uint8_t sc = 127u;
            bw_quant32_mxfp4_regs<kActOrd>(vals, q16, sc);
            *reinterpret_cast<uint4*>(sm.a_codes + sw64_byte(m_loc, seg * 16)) = q16;
            sm.a_scales_u8[m_loc][seg] = sc;
          } else {
            sm.a_scales_u8[m_loc][seg] = 0u;
          }
        } else {
          const int m_loc = tid >> 2;
          const int seg = tid & 3;
          float vals[16];
          if (m_loc < cnt) {
            const int src_row = IS_DOWN ? (eb + m_loc) : cell_row[eb + m_loc];
            const float* xp = act_f32 + static_cast<int64_t>(src_row) * act_stride + k_base + seg * 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) vals[i] = __ldg(xp + i);
          } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) vals[i] = 0.0f;
          }
          uint2 q8;
          uint8_t sc = 0x38u;
          bw_quant16_nvfp4_regs<kActOrd>(vals, q8, sc);
          *reinterpret_cast<uint2*>(sm.a_codes + sw64_byte(m_loc, seg * 8)) = q8;
          sm.a_scales_u8[m_loc][seg] = sc;
        }
        bw_stage_fp4_b_half64_tile<WLAY, BN, 128>(tid, nkt, row_begin, eff_m, wbase, rb, sm.b_codes, sm.b_scales);
        __syncthreads();
        const int m_base = warp_m * 16;
        uint32_t af[4];
        vx::gpu::ldmatrix_m8n8_x4_b16(af, sm.a_codes + sw64_byte(m_base + a_row_off, a_col_byte));
        const uint32_t raw_sa = *reinterpret_cast<const uint32_t*>(&sm.a_scales_u8[m_base + sfa_row][0]);
        const uint32_t asc = kIsMx ? sanitize_ue8m0x4(raw_sa) : sanitize_ue4m3x4(raw_sa);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int r_base = warp_n * 32 + p * 16;
          uint32_t bf[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(bf, sm.b_codes + sw64_byte(r_base + b4_row_off, b4_col_byte));
          const uint32_t bsc0 = sm.b_scales[0][r_base + sfb_row];
          const uint32_t bsc1 = sm.b_scales[0][r_base + 8 + sfb_row];
          if constexpr (kIsMx) {
            mma_m16n8k64_mxfp4_ue8m0_sel<0>(
                acc[p * 2 + 0][0], acc[p * 2 + 0][1], acc[p * 2 + 0][2], acc[p * 2 + 0][3],
                af[0], af[1], af[2], af[3], bf[0], bf[1], asc, bsc0);
            mma_m16n8k64_mxfp4_ue8m0_sel<0>(
                acc[p * 2 + 1][0], acc[p * 2 + 1][1], acc[p * 2 + 1][2], acc[p * 2 + 1][3],
                af[0], af[1], af[2], af[3], bf[2], bf[3], asc, bsc1);
          } else {
            vx::gpu::mma_m16n8k64_nvfp4_ue4m3(
                acc[p * 2 + 0][0], acc[p * 2 + 0][1], acc[p * 2 + 0][2], acc[p * 2 + 0][3],
                af[0], af[1], af[2], af[3], bf[0], bf[1], asc, bsc0);
            vx::gpu::mma_m16n8k64_nvfp4_ue4m3(
                acc[p * 2 + 1][0], acc[p * 2 + 1][1], acc[p * 2 + 1][2], acc[p * 2 + 1][3],
                af[0], af[1], af[2], af[3], bf[2], bf[3], asc, bsc1);
          }
        }
        __syncthreads();
      }

      // Epilogue: store/accumulate 16x32 warp tile.
      const int g_tid = lane >> 2;
      const int c_tid = (lane & 3) << 1;
      const int m0 = warp_m * 16 + g_tid;
      const int m1 = m0 + 8;
      auto emit = [&](int m_loc, int n_abs, float v) {
        if (m_loc >= cnt || n_abs >= eff_m) return;
        const int e = eb + m_loc;
        if constexpr (!IS_DOWN) {
          out_f32[static_cast<int64_t>(e) * out_stride + n_abs] = v;
        } else {
          const float wv = v * (cell_w ? cell_w[e] : 1.0f);
          if constexpr (ATOMIC_OUT) {
            atomicAdd(out_f32 + static_cast<int64_t>(cell_row[e]) * out_stride + n_abs, wv);
          } else {
            out_f32[static_cast<int64_t>(e) * out_stride + n_abs] = wv;
          }
        }
      };
#pragma unroll
      for (int nn = 0; nn < 4; ++nn) {
        const int n_base = row_begin + warp_n * 32 + nn * 8 + c_tid;
        emit(m0, n_base + 0, acc[nn][0]);
        emit(m0, n_base + 1, acc[nn][1]);
        emit(m1, n_base + 0, acc[nn][2]);
        emit(m1, n_base + 1, acc[nn][3]);
      }
    }
  }
}

// =================================================================================================
// Pack #5B: Pre-Quantized L2-Resident MXFP4 5th-Gen FP4 TC MoE Kernels (`BM=64, BN=64, BK=128`, 256t)
// Eliminates 24x-128x redundant in-CTA activation quantizations on Mistral 5 Flash 422B MXFP4 prefill,
// doubles tile size (BM=64 vs 32), overlaps cp.async L2 loads with weight unpack, and handles ragged eff_k!
// =================================================================================================
__global__ void __launch_bounds__(256, 3) k_bw_m5_moe_mxfp4_up_l2_sm120(
    int ng_max, int K, int M_max,
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts,
    const int* __restrict__ cell_row, const int* __restrict__ exp_ff_opt,
    const uint8_t* __restrict__ x_codes, const uint8_t* __restrict__ x_scales,
    float* __restrict__ out_f32, int out_stride,
    const int* __restrict__ d_counts) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  constexpr int BM = 64;
  constexpr int BN = 64;
  const int ng = d_counts ? min(ng_max, d_counts[0]) : ng_max;
  if (ng <= 0) return;

  __shared__ struct {
    alignas(128) uint8_t a_codes[BM * 64];
    alignas(16) uint32_t a_scales[BM];
    alignas(128) uint8_t b_codes[BN * 64];
    alignas(16) uint32_t b_scales[2][BN];
    int s_row[BM];
  } sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;  // 0..1 -> 32 rows each (2 x 16)
  const int warp_n = warp & 3;   // 0..3 -> 16 cols each (2 x 8)
  const int row_begin = static_cast<int>(blockIdx.x) * BN;
  if (row_begin >= M_max) return;

  const int a_row_off = lane & 15;
  const int a_col_byte = (lane >> 4) << 4;
  const int b4_row_off = (lane & 7) | ((lane & 16) >> 1);
  const int b4_col_byte = ((lane >> 3) & 1) << 4;
  const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
  const int sfb_row = lane >> 2;
  const int g_tid = lane >> 2;
  const int c_tid = (lane & 3) << 1;

  const int nkt = K >> 7;
  const int k_half = K >> 1;
  const int nb32 = K >> 5;
  const int64_t rb = static_cast<int64_t>(nb32) * 17;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int eff_m = exp_ff_opt ? exp_ff_opt[g] : M_max;
    if (row_begin >= eff_m) continue;
    const uint64_t waddr = ptrs[g];
    if (waddr == 0ull) continue;

    const uint8_t* wbase = reinterpret_cast<const uint8_t*>(waddr);
    const int e0 = starts[g];
    const int e1 = starts[g + 1];

    for (int eb = e0 + static_cast<int>(blockIdx.z) * BM; eb < e1; eb += static_cast<int>(gridDim.z) * BM) {
      const int cnt = min(BM, e1 - eb);
      if (tid < BM) sm.s_row[tid] = (tid < cnt) ? cell_row[eb + tid] : -1;
      __syncthreads();

      float acc[2][2][4] = {};
      for (int kt = 0; kt < nkt; ++kt) {
        // 1) Async L2 gather of 64x128 MXFP4 codes (256 x 16B = 1/thread) + scales (64 x 4B).
        {
          const int r = tid >> 2;
          const int q16 = tid & 3;
          const int gt = sm.s_row[r];
          const bool pred = (gt >= 0);
          const size_t src_off = static_cast<size_t>(pred ? gt : 0) * k_half + static_cast<size_t>(kt) * 64 + (q16 << 4);
          vx::gpu::cp_async_cg_16B_pred(sm.a_codes + sw64_byte(r, q16 << 4), x_codes + src_off, pred);
        }
        if (tid < BM) {
          const int gt = sm.s_row[tid];
          const bool pred = (gt >= 0);
          const size_t sc_off = static_cast<size_t>(pred ? gt : 0) * nb32 + static_cast<size_t>(kt) * 4;
          vx::gpu::cp_async_ca_4B_pred(&sm.a_scales[tid], x_scales + sc_off, pred);
        }
        vx::gpu::cp_async_commit();

        // 2) Overlap GGUF MXFP4 weight unpack into SMEM while cp.async drains!
        bw_stage_fp4_b_tile<Fp4WeightLayout::GgmlMxfp4, BN, 256>(
            tid, kt, row_begin, eff_m, K, wbase, nullptr, rb, sm.b_codes, sm.b_scales);
        vx::gpu::cp_async_wait<0>();
        __syncthreads();

        const uint32_t asc0 = sanitize_ue8m0x4(sm.a_scales[warp_m * 32 + 0  + sfa_row]);
        const uint32_t asc1 = sanitize_ue8m0x4(sm.a_scales[warp_m * 32 + 16 + sfa_row]);
        const uint32_t bsc0 = sm.b_scales[0][warp_n * 16 + 0 + sfb_row];
        const uint32_t bsc1 = sm.b_scales[0][warp_n * 16 + 8 + sfb_row];

        auto mma_k64 = [&]<int K64>() {
          constexpr int kMxBid = (K64 == 0) ? 0 : 2;
          uint32_t af0[4], af1[4], bf[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(af0, sm.a_codes + sw64_byte(warp_m * 32 + 0  + a_row_off, K64 * 32 + a_col_byte));
          vx::gpu::ldmatrix_m8n8_x4_b16(af1, sm.a_codes + sw64_byte(warp_m * 32 + 16 + a_row_off, K64 * 32 + a_col_byte));
          vx::gpu::ldmatrix_m8n8_x4_b16(bf,  sm.b_codes + sw64_byte(warp_n * 16 + b4_row_off,     K64 * 32 + b4_col_byte));
          mma_m16n8k64_mxfp4_ue8m0_sel<kMxBid>(
              acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], af0[0], af0[1], af0[2], af0[3], bf[0], bf[1], asc0, bsc0);
          mma_m16n8k64_mxfp4_ue8m0_sel<kMxBid>(
              acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], af0[0], af0[1], af0[2], af0[3], bf[2], bf[3], asc0, bsc1);
          mma_m16n8k64_mxfp4_ue8m0_sel<kMxBid>(
              acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], af1[0], af1[1], af1[2], af1[3], bf[0], bf[1], asc1, bsc0);
          mma_m16n8k64_mxfp4_ue8m0_sel<kMxBid>(
              acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], af1[0], af1[1], af1[2], af1[3], bf[2], bf[3], asc1, bsc1);
        };
        mma_k64.template operator()<0>();
        mma_k64.template operator()<1>();
        __syncthreads();
      }

#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int m0 = warp_m * 32 + mt * 16 + g_tid;
        const int m1 = m0 + 8;
#pragma unroll
        for (int mn = 0; mn < 2; ++mn) {
          const int n_base = row_begin + warp_n * 16 + mn * 8 + c_tid;
          if (m0 < cnt && n_base < eff_m)     out_f32[static_cast<int64_t>(eb + m0) * out_stride + n_base + 0] = acc[mt][mn][0];
          if (m0 < cnt && n_base + 1 < eff_m) out_f32[static_cast<int64_t>(eb + m0) * out_stride + n_base + 1] = acc[mt][mn][1];
          if (m1 < cnt && n_base < eff_m)     out_f32[static_cast<int64_t>(eb + m1) * out_stride + n_base + 0] = acc[mt][mn][2];
          if (m1 < cnt && n_base + 1 < eff_m) out_f32[static_cast<int64_t>(eb + m1) * out_stride + n_base + 1] = acc[mt][mn][3];
        }
      }
      __syncthreads();
    }
  }
#else
  (void)ng_max; (void)K; (void)M_max; (void)ptrs; (void)starts; (void)cell_row; (void)exp_ff_opt;
  (void)x_codes; (void)x_scales; (void)out_f32; (void)out_stride; (void)d_counts;
#endif
}

template <bool ATOMIC_OUT>
__global__ void __launch_bounds__(256, 3) k_bw_m5_moe_mxfp4_down_l2_sm120(
    int ng_max, int K_max, int M,
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const int* __restrict__ exp_ff_opt,
    const uint8_t* __restrict__ h_codes, const uint8_t* __restrict__ h_scales, int sc_stride,
    float* __restrict__ z_out, const int* __restrict__ d_counts) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  constexpr int BM = 64;
  constexpr int BN = 64;
  const int ng = d_counts ? min(ng_max, d_counts[0]) : ng_max;
  if (ng <= 0) return;

  __shared__ struct {
    alignas(128) uint8_t a_codes[BM * 64];
    alignas(16) uint32_t a_scales[BM];
    alignas(128) uint8_t b_codes[BN * 64];
    alignas(16) uint32_t b_scales[2][BN];
  } sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;
  const int warp_n = warp & 3;
  const int row_begin = static_cast<int>(blockIdx.x) * BN;
  if (row_begin >= M) return;

  const int a_row_off = lane & 15;
  const int a_col_byte = (lane >> 4) << 4;
  const int b4_row_off = (lane & 7) | ((lane & 16) >> 1);
  const int b4_col_byte = ((lane >> 3) & 1) << 4;
  const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
  const int sfb_row = lane >> 2;
  const int g_tid = lane >> 2;
  const int c_tid = (lane & 3) << 1;

  const int k_max_half = K_max >> 1;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int eff_k = exp_ff_opt ? exp_ff_opt[g] : K_max;
    if (eff_k <= 0) continue;
    const uint64_t waddr = ptrs[g];
    if (waddr == 0ull) continue;

    const uint8_t* wbase = reinterpret_cast<const uint8_t*>(waddr);
    const int nkt = eff_k >> 7;
    const int64_t rb = static_cast<int64_t>(eff_k >> 5) * 17;
    const int e0 = starts[g];
    const int e1 = starts[g + 1];

    for (int eb = e0 + static_cast<int>(blockIdx.z) * BM; eb < e1; eb += static_cast<int>(gridDim.z) * BM) {
      const int cnt = min(BM, e1 - eb);
      float acc[2][2][4] = {};

      for (int kt = 0; kt < nkt; ++kt) {
        {
          const int r = tid >> 2;
          const int q16 = tid & 3;
          const bool pred = (r < cnt);
          const size_t src_off = static_cast<size_t>(pred ? (eb + r) : 0) * k_max_half +
                                 static_cast<size_t>(kt) * 64 + (q16 << 4);
          vx::gpu::cp_async_cg_16B_pred(sm.a_codes + sw64_byte(r, q16 << 4), h_codes + src_off, pred);
        }
        if (tid < BM) {
          const bool pred = (tid < cnt);
          const size_t sc_off = static_cast<size_t>(pred ? (eb + tid) : 0) * sc_stride + static_cast<size_t>(kt) * 4;
          vx::gpu::cp_async_ca_4B_pred(&sm.a_scales[tid], h_scales + sc_off, pred);
        }
        vx::gpu::cp_async_commit();

        bw_stage_fp4_b_tile<Fp4WeightLayout::GgmlMxfp4, BN, 256>(
            tid, kt, row_begin, M, eff_k, wbase, nullptr, rb, sm.b_codes, sm.b_scales);
        vx::gpu::cp_async_wait<0>();
        __syncthreads();

        const uint32_t asc0 = sanitize_ue8m0x4(sm.a_scales[warp_m * 32 + 0  + sfa_row]);
        const uint32_t asc1 = sanitize_ue8m0x4(sm.a_scales[warp_m * 32 + 16 + sfa_row]);
        const uint32_t bsc0 = sm.b_scales[0][warp_n * 16 + 0 + sfb_row];
        const uint32_t bsc1 = sm.b_scales[0][warp_n * 16 + 8 + sfb_row];

        auto mma_k64 = [&]<int K64>() {
          constexpr int kMxBid = (K64 == 0) ? 0 : 2;
          uint32_t af0[4], af1[4], bf[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(af0, sm.a_codes + sw64_byte(warp_m * 32 + 0  + a_row_off, K64 * 32 + a_col_byte));
          vx::gpu::ldmatrix_m8n8_x4_b16(af1, sm.a_codes + sw64_byte(warp_m * 32 + 16 + a_row_off, K64 * 32 + a_col_byte));
          vx::gpu::ldmatrix_m8n8_x4_b16(bf,  sm.b_codes + sw64_byte(warp_n * 16 + b4_row_off,     K64 * 32 + b4_col_byte));
          mma_m16n8k64_mxfp4_ue8m0_sel<kMxBid>(
              acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], af0[0], af0[1], af0[2], af0[3], bf[0], bf[1], asc0, bsc0);
          mma_m16n8k64_mxfp4_ue8m0_sel<kMxBid>(
              acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], af0[0], af0[1], af0[2], af0[3], bf[2], bf[3], asc0, bsc1);
          mma_m16n8k64_mxfp4_ue8m0_sel<kMxBid>(
              acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], af1[0], af1[1], af1[2], af1[3], bf[0], bf[1], asc1, bsc0);
          mma_m16n8k64_mxfp4_ue8m0_sel<kMxBid>(
              acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], af1[0], af1[1], af1[2], af1[3], bf[2], bf[3], asc1, bsc1);
        };
        mma_k64.template operator()<0>();
        mma_k64.template operator()<1>();
        __syncthreads();
      }

      // Safe 64-element tail for ragged Flash-422B experts where eff_k % 128 == 64!
      if ((eff_k & 64) != 0) {
        {
          const int r = tid >> 2;
          const int q16 = tid & 3;
          const bool pred = (r < cnt) && (q16 < 2);
          const size_t src_off = static_cast<size_t>(pred ? (eb + r) : 0) * k_max_half +
                                 static_cast<size_t>(nkt) * 64 + (q16 << 4);
          vx::gpu::cp_async_cg_16B_pred(sm.a_codes + sw64_byte(r, q16 << 4), h_codes + src_off, pred);
        }
        vx::gpu::cp_async_commit();
        if (tid < BM) {
          uint32_t s2 = 0u;
          if (tid < cnt) {
            const size_t sc_off = static_cast<size_t>(eb + tid) * sc_stride + static_cast<size_t>(nkt) * 4;
            s2 = static_cast<uint32_t>(__ldg(h_scales + sc_off)) |
                 (static_cast<uint32_t>(__ldg(h_scales + sc_off + 1)) << 8);
          }
          sm.a_scales[tid] = s2;
        }
        bw_stage_fp4_b_half64_tile<Fp4WeightLayout::GgmlMxfp4, BN, 256>(
            tid, nkt, row_begin, M, wbase, rb, sm.b_codes, sm.b_scales);
        vx::gpu::cp_async_wait<0>();
        __syncthreads();

        const uint32_t asc0 = sanitize_ue8m0x4(sm.a_scales[warp_m * 32 + 0  + sfa_row]);
        const uint32_t asc1 = sanitize_ue8m0x4(sm.a_scales[warp_m * 32 + 16 + sfa_row]);
        const uint32_t bsc0 = sm.b_scales[0][warp_n * 16 + 0 + sfb_row];
        const uint32_t bsc1 = sm.b_scales[0][warp_n * 16 + 8 + sfb_row];
        uint32_t af0[4], af1[4], bf[4];
        vx::gpu::ldmatrix_m8n8_x4_b16(af0, sm.a_codes + sw64_byte(warp_m * 32 + 0  + a_row_off, a_col_byte));
        vx::gpu::ldmatrix_m8n8_x4_b16(af1, sm.a_codes + sw64_byte(warp_m * 32 + 16 + a_row_off, a_col_byte));
        vx::gpu::ldmatrix_m8n8_x4_b16(bf,  sm.b_codes + sw64_byte(warp_n * 16 + b4_row_off,     b4_col_byte));
        mma_m16n8k64_mxfp4_ue8m0_sel<0>(
            acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], af0[0], af0[1], af0[2], af0[3], bf[0], bf[1], asc0, bsc0);
        mma_m16n8k64_mxfp4_ue8m0_sel<0>(
            acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], af0[0], af0[1], af0[2], af0[3], bf[2], bf[3], asc0, bsc1);
        mma_m16n8k64_mxfp4_ue8m0_sel<0>(
            acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], af1[0], af1[1], af1[2], af1[3], bf[0], bf[1], asc1, bsc0);
        mma_m16n8k64_mxfp4_ue8m0_sel<0>(
            acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], af1[0], af1[1], af1[2], af1[3], bf[2], bf[3], asc1, bsc1);
        __syncthreads();
      }

      auto emit = [&](int m_loc, int n_abs, float v) {
        if (m_loc >= cnt || n_abs >= M) return;
        const int e = eb + m_loc;
        const float wv = v * (cell_w ? cell_w[e] : 1.0f);
        if constexpr (ATOMIC_OUT) {
          atomicAdd(z_out + static_cast<int64_t>(cell_row[e]) * M + n_abs, wv);
        } else {
          z_out[static_cast<int64_t>(e) * M + n_abs] = wv;
        }
      };
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int m0 = warp_m * 32 + mt * 16 + g_tid;
        const int m1 = m0 + 8;
#pragma unroll
        for (int mn = 0; mn < 2; ++mn) {
          const int n_base = row_begin + warp_n * 16 + mn * 8 + c_tid;
          emit(m0, n_base + 0, acc[mt][mn][0]);
          emit(m0, n_base + 1, acc[mt][mn][1]);
          emit(m1, n_base + 0, acc[mt][mn][2]);
          emit(m1, n_base + 1, acc[mt][mn][3]);
        }
      }
      __syncthreads();
    }
  }
#else
  (void)ng_max; (void)K_max; (void)M; (void)ptrs; (void)starts; (void)cell_row; (void)cell_w;
  (void)exp_ff_opt; (void)h_codes; (void)h_scales; (void)sc_stride; (void)z_out; (void)d_counts;
#endif
}

// =================================================================================================
// 4. Blackwell Native Coalesced Canonical-VTQ 1.0 (`VTQ_T2..T5`) Kernels for Mistral 5 Nano-95B & Flash-422B
//    - Decode / SpecTree: 128 threads = 4 warps = 8 rows/CTA (16 lanes/row, 4 blocks/iter = 100% coalesced GDDR7!)
//    - Dense/Latent Prefill (`R >= 32`): L2-resident MXFP8 `k_bw_vtq_mxfp8_linear_l2_sm120` (838 TFLOPS!)
//    - MoE Prefill (`R_hint >= 32`): `BM=64, BN=64` coalesced `sm_raw` + fast `0x4C00->e4m3x2` MXFP8 TC!
// =================================================================================================
template <int VTYPE, bool SINGLE_TOK>
__global__ void __launch_bounds__(128, SINGLE_TOK ? 6 : 4) k_bw_m5_vtq_gemv_sm120(
    const uint8_t* __restrict__ W, int64_t rb,
    const float* __restrict__ X, int ld_x,
    float* __restrict__ Y, int ld_y,
    int R, int M, int K, bool add_to_y) {
  using namespace vx::quant::vtq;
  static constexpr int kBB = Traits<VTYPE>::kBlockBytes;
  static constexpr int kWStride = 4 * kBB + 8;

  __shared__ VtqSmemLut<VTYPE> sm_lut;
  __shared__ alignas(16) __half sm_xrot[SINGLE_TOK ? 1 : 8][4][128];
  __shared__ float sm_xinv[SINGLE_TOK ? 1 : 8][4];
  __shared__ alignas(16) uint8_t sm_w[8][kWStride];

  const int tid = static_cast<int>(threadIdx.x);
  init_vtq_smem_lut<VTYPE>(sm_lut, tid, 128);
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r_sub = lane >> 4;
  const int l16 = lane & 15;
  const int bi = l16 >> 2;
  const int q = l16 & 3;
  const int r_slot = warp * 2 + r_sub;
  const int row = static_cast<int>(blockIdx.x) * 8 + r_slot;
  const bool valid_row = (row < M);
  const int nb = K >> 7;
  const int lo_off = 16 * q;
  const int hi_off = 64 + 16 * q;
  const uint8_t* w_row = W + static_cast<int64_t>(valid_row ? row : 0) * rb;

  for (int r0 = 0; r0 < R; r0 += (SINGLE_TOK ? 1 : 8)) {
    const int cnt = SINGLE_TOK ? 1 : min(8, R - r0);
    if (SINGLE_TOK || cnt == 1) {
      const float* x0 = X + static_cast<int64_t>(r0) * ld_x;
      float acc0 = 0.0f;
      for (int b0 = 0; b0 < nb; b0 += 4) {
        const int rem = min(4, nb - b0);
        if (warp < rem) {
          bw_vtq_stage_xrot_h16(x0 + static_cast<int64_t>(b0 + warp) * 128, lane, sm_xrot[0][warp], &sm_xinv[0][warp]);
        }
        __syncthreads();
        bw_vtq_halfwarp_load_4blks<VTYPE>(w_row, b0, rem, l16, valid_row, sm_w[r_slot]);
        if (valid_row && bi < rem) {
          const uint8_t* blk = sm_w[r_slot] + bi * kBB;
          const float dw = f16_to_f32(bw_smem_u16(blk)) * sm_xinv[0][bi];
          uint32_t mw[8];
          __half2 hw[16];
          bw_vtq_decode_slice_smem<VTYPE, false>(blk + 2, q, lane, sm_lut, mw);
          bw_vtq_mw8_to_h2x16(mw, hw);
          acc0 = fmaf(dw, bw_vtq_dot32_h2_smem(hw, &sm_xrot[0][bi][lo_off], &sm_xrot[0][bi][hi_off]), acc0);
        }
        if (b0 + 4 < nb) __syncthreads();
      }
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, o);
      if (l16 == 0 && valid_row) {
        float* dst = Y + static_cast<int64_t>(r0) * ld_y + row;
        *dst = add_to_y ? (*dst + acc0) : acc0;
      }
    } else if constexpr (!SINGLE_TOK) {
      float acc[8] = {};
      for (int b0 = 0; b0 < nb; b0 += 4) {
        const int rem = min(4, nb - b0);
        const int total_st = cnt * rem;
        for (int idx = warp; idx < total_st; idx += 4) {
          const int t = idx / rem;
          const int bi_s = idx - t * rem;
          bw_vtq_stage_xrot_h16(X + static_cast<int64_t>(r0 + t) * ld_x + static_cast<int64_t>(b0 + bi_s) * 128,
                                lane, sm_xrot[t][bi_s], &sm_xinv[t][bi_s]);
        }
        __syncthreads();
        bw_vtq_halfwarp_load_4blks<VTYPE>(w_row, b0, rem, l16, valid_row, sm_w[r_slot]);
        if (valid_row && bi < rem) {
          const uint8_t* blk = sm_w[r_slot] + bi * kBB;
          const float dw = f16_to_f32(bw_smem_u16(blk));
          uint32_t mw[8];
          __half2 hw[16];
          bw_vtq_decode_slice_smem<VTYPE, false>(blk + 2, q, lane, sm_lut, mw);
          bw_vtq_mw8_to_h2x16(mw, hw);
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            if (t < cnt) {
              acc[t] = fmaf(dw * sm_xinv[t][bi],
                            bw_vtq_dot32_h2_smem(hw, &sm_xrot[t][bi][lo_off], &sm_xrot[t][bi][hi_off]), acc[t]);
            }
          }
        }
        __syncthreads();
      }
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t >= cnt) break;
        float v = acc[t];
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
        if (l16 == 0 && valid_row) {
          float* dst = Y + static_cast<int64_t>(r0 + t) * ld_y + row;
          *dst = add_to_y ? (*dst + v) : v;
        }
      }
    }
  }
}

template <int VTYPE, bool IS_DOWN, bool ATOMIC_OUT, bool SINGLE_TOK = false>
__global__ void __launch_bounds__(128, SINGLE_TOK ? 6 : 4) k_bw_m5_moe_vtq_decode_sm120(
    int ng_max, int K_max, int M_max,
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const int* __restrict__ exp_ff_opt,
    const float* __restrict__ act_f32, int act_stride,
    float* __restrict__ out_f32, int out_stride,
    const int* __restrict__ d_counts) {
  using namespace vx::quant::vtq;
  static constexpr int kBB = Traits<VTYPE>::kBlockBytes;
  static constexpr int kWStride = 4 * kBB + 8;

  __shared__ VtqSmemLut<VTYPE> sm_lut;
  __shared__ alignas(16) __half sm_xrot[SINGLE_TOK ? 1 : 8][4][128];
  __shared__ float sm_xinv[SINGLE_TOK ? 1 : 8][4];
  __shared__ alignas(16) uint8_t sm_w[8][kWStride];

  const int tid = static_cast<int>(threadIdx.x);
  init_vtq_smem_lut<VTYPE>(sm_lut, tid, 128);
  __syncthreads();

  const int ng = d_counts ? min(ng_max, d_counts[0]) : ng_max;
  if (ng <= 0) return;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r_sub = lane >> 4;
  const int l16 = lane & 15;
  const int bi = l16 >> 2;
  const int q = l16 & 3;
  const int r_slot = warp * 2 + r_sub;
  const int row = static_cast<int>(blockIdx.x) * 8 + r_slot;
  const int lo_off = 16 * q;
  const int hi_off = 64 + 16 * q;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int eff_k = IS_DOWN ? (exp_ff_opt ? exp_ff_opt[g] : K_max) : K_max;
    const int eff_m = IS_DOWN ? M_max : (exp_ff_opt ? exp_ff_opt[g] : M_max);
    if (eff_k <= 0 || static_cast<int>(blockIdx.x) * 8 >= eff_m) continue;
    const uint64_t waddr = ptrs[g];
    if (waddr == 0ull) continue;

    const bool valid_row = (row < eff_m);
    const int nb = eff_k >> 7;
    const int64_t rb = static_cast<int64_t>(nb) * kBB;
    const uint8_t* w_row = reinterpret_cast<const uint8_t*>(waddr) +
                           static_cast<int64_t>(valid_row ? row : 0) * rb;
    const int e0 = starts[g];
    const int e1 = starts[g + 1];

    for (int eb = e0; eb < e1; eb += (SINGLE_TOK ? 1 : 8)) {
      const int cnt = SINGLE_TOK ? 1 : min(8, e1 - eb);
      if (SINGLE_TOK || cnt == 1) {
        const int src0 = IS_DOWN ? eb : cell_row[eb];
        const float* x0 = act_f32 + static_cast<int64_t>(src0) * act_stride;
        float acc0 = 0.0f;
        for (int b0 = 0; b0 < nb; b0 += 4) {
          const int rem = min(4, nb - b0);
          if (warp < rem) {
            bw_vtq_stage_xrot_h16(x0 + static_cast<int64_t>(b0 + warp) * 128, lane, sm_xrot[0][warp], &sm_xinv[0][warp]);
          }
          __syncthreads();
          bw_vtq_halfwarp_load_4blks<VTYPE>(w_row, b0, rem, l16, valid_row, sm_w[r_slot]);
          if (valid_row && bi < rem) {
            const uint8_t* blk = sm_w[r_slot] + bi * kBB;
            const float dw = f16_to_f32(bw_smem_u16(blk)) * sm_xinv[0][bi];
            uint32_t mw[8];
            __half2 hw[16];
            bw_vtq_decode_slice_smem<VTYPE, false>(blk + 2, q, lane, sm_lut, mw);
            bw_vtq_mw8_to_h2x16(mw, hw);
            acc0 = fmaf(dw, bw_vtq_dot32_h2_smem(hw, &sm_xrot[0][bi][lo_off], &sm_xrot[0][bi][hi_off]), acc0);
          }
          if (b0 + 4 < nb) __syncthreads();
        }
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, o);
        if (l16 == 0 && valid_row) {
          if constexpr (!IS_DOWN) {
            out_f32[static_cast<int64_t>(eb) * out_stride + row] = acc0;
          } else {
            const float wv = acc0 * (cell_w ? cell_w[eb] : 1.0f);
            if constexpr (ATOMIC_OUT) {
              atomicAdd(out_f32 + static_cast<int64_t>(cell_row[eb]) * out_stride + row, wv);
            } else {
              out_f32[static_cast<int64_t>(eb) * out_stride + row] = wv;
            }
          }
        }
      } else if constexpr (!SINGLE_TOK) {
        float acc[8] = {};
        for (int b0 = 0; b0 < nb; b0 += 4) {
          const int rem = min(4, nb - b0);
          const int total_st = cnt * rem;
          for (int idx = warp; idx < total_st; idx += 4) {
            const int t = idx / rem;
            const int bi_s = idx - t * rem;
            const int src_row = IS_DOWN ? (eb + t) : cell_row[eb + t];
            bw_vtq_stage_xrot_h16(act_f32 + static_cast<int64_t>(src_row) * act_stride + static_cast<int64_t>(b0 + bi_s) * 128,
                                  lane, sm_xrot[t][bi_s], &sm_xinv[t][bi_s]);
          }
          __syncthreads();
          bw_vtq_halfwarp_load_4blks<VTYPE>(w_row, b0, rem, l16, valid_row, sm_w[r_slot]);
          if (valid_row && bi < rem) {
            const uint8_t* blk = sm_w[r_slot] + bi * kBB;
            const float dw = f16_to_f32(bw_smem_u16(blk));
            uint32_t mw[8];
            __half2 hw[16];
            bw_vtq_decode_slice_smem<VTYPE, false>(blk + 2, q, lane, sm_lut, mw);
            bw_vtq_mw8_to_h2x16(mw, hw);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
              if (t < cnt) {
                acc[t] = fmaf(dw * sm_xinv[t][bi],
                              bw_vtq_dot32_h2_smem(hw, &sm_xrot[t][bi][lo_off], &sm_xrot[t][bi][hi_off]), acc[t]);
              }
            }
          }
          __syncthreads();
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          if (t >= cnt) break;
          float v = acc[t];
#pragma unroll
          for (int o = 1; o < 16; o <<= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
          if (l16 == 0 && valid_row) {
            const int e = eb + t;
            if constexpr (!IS_DOWN) {
              out_f32[static_cast<int64_t>(e) * out_stride + row] = v;
            } else {
              const float wv = v * (cell_w ? cell_w[e] : 1.0f);
              if constexpr (ATOMIC_OUT) {
                atomicAdd(out_f32 + static_cast<int64_t>(cell_row[e]) * out_stride + row, wv);
              } else {
                out_f32[static_cast<int64_t>(e) * out_stride + row] = wv;
              }
            }
          }
        }
      }
    }
  }
}

template <int VTYPE, bool IS_DOWN, bool ATOMIC_OUT>
__global__ void __launch_bounds__(256, 2) k_bw_m5_moe_vtq_mxfp8_tc_sm120(
    int ng_max, int K_max, int M_max,
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const int* __restrict__ exp_ff_opt,
    const float* __restrict__ act_f32, int act_stride,
    float* __restrict__ out_f32, int out_stride,
    const int* __restrict__ d_counts) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  using namespace vx::quant::vtq;
  static constexpr int kBB = Traits<VTYPE>::kBlockBytes;
  static constexpr int BM = 64;
  static constexpr int BN = 64;

  __shared__ VtqSmemLut<VTYPE> sm_lut;
  __shared__ struct {
    alignas(128) uint8_t a_codes[BM * 128];
    alignas(16) uint32_t a_scales[BM];
    alignas(128) uint8_t b_codes[BN * 128];
    alignas(16) uint32_t b_scales[BN];
    alignas(16) uint8_t raw_w[64][84];
  } sm;

  const int tid = static_cast<int>(threadIdx.x);
  init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  __syncthreads();

  const int ng = d_counts ? min(ng_max, d_counts[0]) : ng_max;
  if (ng <= 0) return;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;  // 0..1 -> 32 rows each (2 x 16)
  const int warp_n = warp & 3;   // 0..3 -> 16 cols each (2 x 8)
  const int row_begin = static_cast<int>(blockIdx.x) * BN;
  if (row_begin >= M_max) return;

  const int group = lane >> 2;
  const int tig = lane & 3;
  const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
  const int a_col = ((lane >> 4) & 1) * 16;
  const int b_ld_row = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int b_ld_col = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | group;

  const int q_a = (lane >> 2) & 3;
  const int h64_a = (lane >> 4) & 1;
  const int sub4_a = lane & 3;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int eff_k = IS_DOWN ? (exp_ff_opt ? exp_ff_opt[g] : K_max) : K_max;
    const int eff_m = IS_DOWN ? M_max : (exp_ff_opt ? exp_ff_opt[g] : M_max);
    if (eff_k <= 0 || row_begin >= eff_m) continue;
    const uint64_t waddr = ptrs[g];
    if (waddr == 0ull) continue;

    const uint8_t* wbase = reinterpret_cast<const uint8_t*>(waddr);
    const int nkt = eff_k >> 7;
    const int64_t rb = static_cast<int64_t>(nkt) * kBB;
    const int e0 = starts[g];
    const int e1 = starts[g + 1];

    for (int eb = e0 + static_cast<int>(blockIdx.z) * BM; eb < e1; eb += static_cast<int>(gridDim.z) * BM) {
      const int cnt = min(BM, e1 - eb);
      float acc[2][2][4] = {};

      for (int kt = 0; kt < nkt; ++kt) {
#pragma unroll
        for (int r_pass = 0; r_pass < BM; r_pass += 8) {
          const int r = r_pass + warp;
          if (r < cnt) {
            const int src_row = IS_DOWN ? (eb + r) : cell_row[eb + r];
            const float4 xv = __ldg(reinterpret_cast<const float4*>(
                act_f32 + static_cast<int64_t>(src_row) * act_stride + static_cast<int64_t>(kt) * 128 + lane * 4));
            float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
            rot128_2x64_in_reg(v0, v1, v2, v3, lane);
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            uint8_t sb = 0u;
            float inv_s = 0.0f;
            ue8m0_scale_from_amax<448>(amax, sb, inv_s);
            if (h64_a == 0 && sub4_a == 0) reinterpret_cast<uint8_t*>(&sm.a_scales[r])[q_a] = sb;
            const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v0 * inv_s, v1 * inv_s);
            const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v2 * inv_s, v3 * inv_s);
            *reinterpret_cast<uint32_t*>(sm.a_codes + sw128_byte(r, q_a * 32 + h64_a * 16) + sub4_a * 4) =
                static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
          } else {
            if (h64_a == 0 && sub4_a == 0) reinterpret_cast<uint8_t*>(&sm.a_scales[r])[q_a] = 0u;
            *reinterpret_cast<uint32_t*>(sm.a_codes + sw128_byte(r, q_a * 32 + h64_a * 16) + sub4_a * 4) = 0u;
          }
        }

        bw_vtq_warp_load_pack_8rows_mxfp8<VTYPE>(
            wbase, rb, kt, row_begin, eff_m, warp, lane, sm_lut, sm.raw_w, sm.b_codes, sm.b_scales);
        __syncthreads();

        uint32_t sfa[2];
        sfa[0] = sm.a_scales[warp_m * 32 + 0  + sfa_row];
        sfa[1] = sm.a_scales[warp_m * 32 + 16 + sfa_row];
        const uint32_t sfb0 = sm.b_scales[warp_n * 16 + group];
        const uint32_t sfb1 = sm.b_scales[warp_n * 16 + 8 + group];

        auto mma_step = [&]<int KS>() {
          uint32_t af0[4], af1[4], bf[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(af0, sm.a_codes + sw128_byte(warp_m * 32 + 0  + a_row, KS * 32 + a_col));
          vx::gpu::ldmatrix_m8n8_x4_b16(af1, sm.a_codes + sw128_byte(warp_m * 32 + 16 + a_row, KS * 32 + a_col));
          vx::gpu::ldmatrix_m8n8_x4_b16(bf,  sm.b_codes + sw128_byte(warp_n * 16 + b_ld_row,   KS * 32 + b_ld_col));
          vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
              acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], af0[0], af0[1], af0[2], af0[3], bf[0], bf[1], sfa[0], sfb0);
          vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
              acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], af0[0], af0[1], af0[2], af0[3], bf[2], bf[3], sfa[0], sfb1);
          vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
              acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], af1[0], af1[1], af1[2], af1[3], bf[0], bf[1], sfa[1], sfb0);
          vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
              acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], af1[0], af1[1], af1[2], af1[3], bf[2], bf[3], sfa[1], sfb1);
        };
        mma_step.template operator()<0>();
        mma_step.template operator()<1>();
        mma_step.template operator()<2>();
        mma_step.template operator()<3>();
        __syncthreads();
      }

      auto emit = [&](int m_loc, int n_abs, float v) {
        if (m_loc >= cnt || n_abs >= eff_m) return;
        const int e = eb + m_loc;
        if constexpr (!IS_DOWN) {
          out_f32[static_cast<int64_t>(e) * out_stride + n_abs] = v;
        } else {
          const float wv = v * (cell_w ? cell_w[e] : 1.0f);
          if constexpr (ATOMIC_OUT) {
            atomicAdd(out_f32 + static_cast<int64_t>(cell_row[e]) * out_stride + n_abs, wv);
          } else {
            out_f32[static_cast<int64_t>(e) * out_stride + n_abs] = wv;
          }
        }
      };
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int m0 = warp_m * 32 + mt * 16 + group;
        const int m1 = m0 + 8;
#pragma unroll
        for (int mn = 0; mn < 2; ++mn) {
          const int n_base = row_begin + warp_n * 16 + mn * 8 + tig * 2;
          emit(m0, n_base + 0, acc[mt][mn][0]);
          emit(m0, n_base + 1, acc[mt][mn][1]);
          emit(m1, n_base + 0, acc[mt][mn][2]);
          emit(m1, n_base + 1, acc[mt][mn][3]);
        }
      }
    }
  }
#else
  (void)ng_max; (void)K_max; (void)M_max; (void)ptrs; (void)starts;
  (void)cell_row; (void)cell_w; (void)exp_ff_opt;
  (void)act_f32; (void)act_stride; (void)out_f32; (void)out_stride; (void)d_counts;
#endif
}

// Pack #3B: Pre-quantized L2-resident MXFP8 Up kernel for Mistral 5 Nano MoE Prefill!
// Eliminates 64x redundant R_64 rotations across all (4096/64 = 64) N-tiles per expert!
template <int VTYPE>
__global__ void __launch_bounds__(256, 2) k_bw_m5_moe_vtq_mxfp8_up_l2_sm120(
    int ng_max, int K, int M_max,
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts,
    const int* __restrict__ cell_row, const int* __restrict__ exp_ff_opt,
    const uint8_t* __restrict__ x_codes, const uint8_t* __restrict__ x_scales,
    float* __restrict__ out_f32, int out_stride,
    const int* __restrict__ d_counts) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  using namespace vx::quant::vtq;
  static constexpr int kBB = Traits<VTYPE>::kBlockBytes;
  static constexpr int BM_SUB = 64;
  static constexpr int BM = 128;
  static constexpr int BN = 64;

  __shared__ VtqSmemLut<VTYPE> sm_lut;
  __shared__ struct {
    alignas(128) uint8_t a_codes[2][BM_SUB * 128];
    alignas(16) uint32_t a_scales[2][BM_SUB];
    alignas(128) uint8_t b_codes[BN * 128];
    alignas(16) uint32_t b_scales[BN];
    alignas(16) uint8_t raw_w[64][84];
    int s_row[BM];
  } sm;

  const int tid = static_cast<int>(threadIdx.x);
  init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  __syncthreads();

  const int ng = d_counts ? min(ng_max, d_counts[0]) : ng_max;
  if (ng <= 0) return;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;
  const int warp_n = warp & 3;
  const int row_begin = static_cast<int>(blockIdx.x) * BN;
  if (row_begin >= M_max) return;

  const int group = lane >> 2;
  const int tig = lane & 3;
  const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
  const int a_col = ((lane >> 4) & 1) * 16;
  const int b_ld_row = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int b_ld_col = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | group;
  const int nkt = K >> 7;
  const int nb32 = K >> 5;
  const int64_t rb = static_cast<int64_t>(nkt) * kBB;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int eff_m = exp_ff_opt ? exp_ff_opt[g] : M_max;
    if (row_begin >= eff_m) continue;
    const uint64_t waddr = ptrs[g];
    if (waddr == 0ull) continue;

    const uint8_t* wbase = reinterpret_cast<const uint8_t*>(waddr);
    const int e0 = starts[g];
    const int e1 = starts[g + 1];

    for (int eb = e0 + static_cast<int>(blockIdx.z) * BM; eb < e1; eb += static_cast<int>(gridDim.z) * BM) {
      const int cnt = min(BM, e1 - eb);
      const bool has_hi = (cnt > BM_SUB);
      if (tid < BM) sm.s_row[tid] = (tid < cnt) ? cell_row[eb + tid] : -1;
      __syncthreads();

      float acc0[2][2][4] = {};
      float acc1[2][2][4] = {};
      for (int kt = 0; kt < nkt; ++kt) {
        auto issue_a = [&](int buf, int row_off) {
#pragma unroll
          for (int i = tid; i < BM_SUB * 8; i += 256) {
            const int r = i >> 3;
            const int q16 = i & 7;
            const int gt = sm.s_row[row_off + r];
            const bool pred = (gt >= 0);
            const size_t src_off = static_cast<size_t>(pred ? gt : 0) * K + static_cast<size_t>(kt) * 128 + (q16 << 4);
            vx::gpu::cp_async_cg_16B_pred(sm.a_codes[buf] + sw128_byte(r, q16 << 4), x_codes + src_off, pred);
          }
          if (tid < BM_SUB) {
            const int gt = sm.s_row[row_off + tid];
            const bool pred = (gt >= 0);
            const size_t sc_off = static_cast<size_t>(pred ? gt : 0) * nb32 + static_cast<size_t>(kt) * 4;
            vx::gpu::cp_async_ca_4B_pred(&sm.a_scales[buf][tid], x_scales + sc_off, pred);
          }
          vx::gpu::cp_async_commit();
        };

        issue_a(0, 0);
        bw_vtq_warp_load_pack_8rows_mxfp8<VTYPE>(
            wbase, rb, kt, row_begin, eff_m, warp, lane, sm_lut, sm.raw_w, sm.b_codes, sm.b_scales);
        vx::gpu::cp_async_wait<0>();
        __syncthreads();

        // Pack #5E: Overlap 2nd 64-token A tile cp.async with 1st A tile MMA, reusing unpacked VTQ B weights 2x!
        if (has_hi) issue_a(1, BM_SUB);

        const uint32_t sfb0 = sm.b_scales[warp_n * 16 + group];
        const uint32_t sfb1 = sm.b_scales[warp_n * 16 + 8 + group];

        auto run_sub_mma = [&](int buf, float (&acc)[2][2][4]) {
          const uint32_t sfa0 = sm.a_scales[buf][warp_m * 32 + 0  + sfa_row];
          const uint32_t sfa1 = sm.a_scales[buf][warp_m * 32 + 16 + sfa_row];
          auto mma_step = [&]<int KS>() {
            uint32_t af0[4], af1[4], bf[4];
            vx::gpu::ldmatrix_m8n8_x4_b16(af0, sm.a_codes[buf] + sw128_byte(warp_m * 32 + 0  + a_row, KS * 32 + a_col));
            vx::gpu::ldmatrix_m8n8_x4_b16(af1, sm.a_codes[buf] + sw128_byte(warp_m * 32 + 16 + a_row, KS * 32 + a_col));
            vx::gpu::ldmatrix_m8n8_x4_b16(bf,  sm.b_codes      + sw128_byte(warp_n * 16 + b_ld_row,   KS * 32 + b_ld_col));
            vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
                acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], af0[0], af0[1], af0[2], af0[3], bf[0], bf[1], sfa0, sfb0);
            vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
                acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], af0[0], af0[1], af0[2], af0[3], bf[2], bf[3], sfa0, sfb1);
            vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
                acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], af1[0], af1[1], af1[2], af1[3], bf[0], bf[1], sfa1, sfb0);
            vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
                acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], af1[0], af1[1], af1[2], af1[3], bf[2], bf[3], sfa1, sfb1);
          };
          mma_step.template operator()<0>();
          mma_step.template operator()<1>();
          mma_step.template operator()<2>();
          mma_step.template operator()<3>();
        };

        run_sub_mma(0, acc0);
        if (has_hi) {
          vx::gpu::cp_async_wait<0>();
          __syncthreads();
          run_sub_mma(1, acc1);
        }
        __syncthreads();
      }

      auto store_sub = [&](int row_off, const float (&acc)[2][2][4]) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          const int m0 = row_off + warp_m * 32 + mt * 16 + group;
          const int m1 = m0 + 8;
#pragma unroll
          for (int mn = 0; mn < 2; ++mn) {
            const int n_base = row_begin + warp_n * 16 + mn * 8 + tig * 2;
            if (m0 < cnt && n_base < eff_m)     out_f32[static_cast<int64_t>(eb + m0) * out_stride + n_base + 0] = acc[mt][mn][0];
            if (m0 < cnt && n_base + 1 < eff_m) out_f32[static_cast<int64_t>(eb + m0) * out_stride + n_base + 1] = acc[mt][mn][1];
            if (m1 < cnt && n_base < eff_m)     out_f32[static_cast<int64_t>(eb + m1) * out_stride + n_base + 0] = acc[mt][mn][2];
            if (m1 < cnt && n_base + 1 < eff_m) out_f32[static_cast<int64_t>(eb + m1) * out_stride + n_base + 1] = acc[mt][mn][3];
          }
        }
      };
      store_sub(0, acc0);
      if (has_hi) store_sub(BM_SUB, acc1);
      __syncthreads();
    }
  }
#else
  (void)ng_max; (void)K; (void)M_max; (void)ptrs; (void)starts; (void)cell_row; (void)exp_ff_opt;
  (void)x_codes; (void)x_scales; (void)out_f32; (void)out_stride; (void)d_counts;
#endif
}

// Pack #4D: Pre-quantized L2-resident MXFP8 Down kernel for Mistral 5 Nano/Flash MoE Prefill!
// Eliminates 12x..24x redundant R_64 rotations across all (D_lat/64) N-tiles per expert and
// overlaps contiguous cp.async L2 h_codes loads with VTQ weight unpack!
template <int VTYPE, bool ATOMIC_OUT>
__global__ void __launch_bounds__(256, 2) k_bw_m5_moe_vtq_mxfp8_down_l2_sm120(
    int ng_max, int K_max, int M,
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const int* __restrict__ exp_ff_opt,
    const uint8_t* __restrict__ h_codes, const uint8_t* __restrict__ h_scales,
    float* __restrict__ z_out, const int* __restrict__ d_counts) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  using namespace vx::quant::vtq;
  static constexpr int kBB = Traits<VTYPE>::kBlockBytes;
  static constexpr int BM_SUB = 64;
  static constexpr int BM = 128;
  static constexpr int BN = 64;

  __shared__ VtqSmemLut<VTYPE> sm_lut;
  __shared__ struct {
    alignas(128) uint8_t a_codes[2][BM_SUB * 128];
    alignas(16) uint32_t a_scales[2][BM_SUB];
    alignas(128) uint8_t b_codes[BN * 128];
    alignas(16) uint32_t b_scales[BN];
    alignas(16) uint8_t raw_w[64][84];
  } sm;

  const int tid = static_cast<int>(threadIdx.x);
  init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  __syncthreads();

  const int ng = d_counts ? min(ng_max, d_counts[0]) : ng_max;
  if (ng <= 0) return;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;
  const int warp_n = warp & 3;
  const int row_begin = static_cast<int>(blockIdx.x) * BN;
  if (row_begin >= M) return;

  const int group = lane >> 2;
  const int tig = lane & 3;
  const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
  const int a_col = ((lane >> 4) & 1) * 16;
  const int b_ld_row = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int b_ld_col = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | group;
  const int nb32_a = K_max >> 5;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int eff_k = exp_ff_opt ? exp_ff_opt[g] : K_max;
    if (eff_k <= 0) continue;
    const uint64_t waddr = ptrs[g];
    if (waddr == 0ull) continue;

    const uint8_t* wbase = reinterpret_cast<const uint8_t*>(waddr);
    const int nkt = eff_k >> 7;
    const int64_t rb = static_cast<int64_t>(nkt) * kBB;
    const int e0 = starts[g];
    const int e1 = starts[g + 1];

    for (int eb = e0 + static_cast<int>(blockIdx.z) * BM; eb < e1; eb += static_cast<int>(gridDim.z) * BM) {
      const int cnt = min(BM, e1 - eb);
      const bool has_hi = (cnt > BM_SUB);
      float acc0[2][2][4] = {};
      float acc1[2][2][4] = {};

      for (int kt = 0; kt < nkt; ++kt) {
        auto issue_a = [&](int buf, int row_off) {
#pragma unroll
          for (int i = tid; i < BM_SUB * 8; i += 256) {
            const int r = i >> 3;
            const int q16 = i & 7;
            const bool pred = (row_off + r < cnt);
            const size_t src_off = static_cast<size_t>(pred ? (eb + row_off + r) : 0) * K_max +
                                   static_cast<size_t>(kt) * 128 + (q16 << 4);
            vx::gpu::cp_async_cg_16B_pred(sm.a_codes[buf] + sw128_byte(r, q16 << 4), h_codes + src_off, pred);
          }
          if (tid < BM_SUB) {
            const bool pred = (row_off + tid < cnt);
            const size_t sc_off = static_cast<size_t>(pred ? (eb + row_off + tid) : 0) * nb32_a + static_cast<size_t>(kt) * 4;
            vx::gpu::cp_async_ca_4B_pred(&sm.a_scales[buf][tid], h_scales + sc_off, pred);
          }
          vx::gpu::cp_async_commit();
        };

        issue_a(0, 0);
        bw_vtq_warp_load_pack_8rows_mxfp8<VTYPE>(
            wbase, rb, kt, row_begin, M, warp, lane, sm_lut, sm.raw_w, sm.b_codes, sm.b_scales);
        vx::gpu::cp_async_wait<0>();
        __syncthreads();

        // Pack #5E: Overlap 2nd 64-token A tile cp.async with 1st A tile MMA, reusing unpacked VTQ B weights 2x!
        if (has_hi) issue_a(1, BM_SUB);

        const uint32_t sfb0 = sm.b_scales[warp_n * 16 + group];
        const uint32_t sfb1 = sm.b_scales[warp_n * 16 + 8 + group];

        auto run_sub_mma = [&](int buf, float (&acc)[2][2][4]) {
          const uint32_t sfa0 = sm.a_scales[buf][warp_m * 32 + 0  + sfa_row];
          const uint32_t sfa1 = sm.a_scales[buf][warp_m * 32 + 16 + sfa_row];
          auto mma_step = [&]<int KS>() {
            uint32_t af0[4], af1[4], bf[4];
            vx::gpu::ldmatrix_m8n8_x4_b16(af0, sm.a_codes[buf] + sw128_byte(warp_m * 32 + 0  + a_row, KS * 32 + a_col));
            vx::gpu::ldmatrix_m8n8_x4_b16(af1, sm.a_codes[buf] + sw128_byte(warp_m * 32 + 16 + a_row, KS * 32 + a_col));
            vx::gpu::ldmatrix_m8n8_x4_b16(bf,  sm.b_codes      + sw128_byte(warp_n * 16 + b_ld_row,   KS * 32 + b_ld_col));
            vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
                acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], af0[0], af0[1], af0[2], af0[3], bf[0], bf[1], sfa0, sfb0);
            vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
                acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], af0[0], af0[1], af0[2], af0[3], bf[2], bf[3], sfa0, sfb1);
            vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
                acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], af1[0], af1[1], af1[2], af1[3], bf[0], bf[1], sfa1, sfb0);
            vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
                acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], af1[0], af1[1], af1[2], af1[3], bf[2], bf[3], sfa1, sfb1);
          };
          mma_step.template operator()<0>();
          mma_step.template operator()<1>();
          mma_step.template operator()<2>();
          mma_step.template operator()<3>();
        };

        run_sub_mma(0, acc0);
        if (has_hi) {
          vx::gpu::cp_async_wait<0>();
          __syncthreads();
          run_sub_mma(1, acc1);
        }
        if (kt + 1 < nkt) __syncthreads();
      }

      auto emit = [&](int m_loc, int n_abs, float v) {
        if (m_loc >= cnt || n_abs >= M) return;
        const int e = eb + m_loc;
        const float wv = v * (cell_w ? cell_w[e] : 1.0f);
        if constexpr (ATOMIC_OUT) {
          atomicAdd(z_out + static_cast<int64_t>(cell_row[e]) * M + n_abs, wv);
        } else {
          z_out[static_cast<int64_t>(e) * M + n_abs] = wv;
        }
      };
      auto emit_sub = [&](int row_off, const float (&acc)[2][2][4]) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          const int m0 = row_off + warp_m * 32 + mt * 16 + group;
          const int m1 = m0 + 8;
#pragma unroll
          for (int mn = 0; mn < 2; ++mn) {
            const int n_base = row_begin + warp_n * 16 + mn * 8 + tig * 2;
            emit(m0, n_base + 0, acc[mt][mn][0]);
            emit(m0, n_base + 1, acc[mt][mn][1]);
            emit(m1, n_base + 0, acc[mt][mn][2]);
            emit(m1, n_base + 1, acc[mt][mn][3]);
          }
        }
      };
      emit_sub(0, acc0);
      if (has_hi) emit_sub(BM_SUB, acc1);
      __syncthreads();
    }
  }
#else
  (void)ng_max; (void)K_max; (void)M; (void)ptrs; (void)starts; (void)cell_row; (void)cell_w;
  (void)exp_ff_opt; (void)h_codes; (void)h_scales; (void)z_out; (void)d_counts;
#endif
}

// =================================================================================================
// 5. Pack #5F: Blackwell Q8_0 -> MXFP8 Dense/GDP TC Path, Fused clamped_relu2+Rot+MXFP8 Quantizer,
//    and Batched Cached 2-Stage cp.async BM=128xBN=64 838 TFLOPS MXFP8 MoE Prefill Kernels!
// =================================================================================================
__global__ void __launch_bounds__(256, 4) k_bw_dequant_q8_0_to_mxfp8_sm120(
    const uint8_t* __restrict__ w_q8, int m0, int mb, int K,
    uint8_t* __restrict__ out_codes, uint8_t* __restrict__ out_scales) {
  const int tid = static_cast<int>(threadIdx.x);
  const int sub_w = tid >> 3;  // 0..31 blocks per CTA
  const int sub_l = tid & 7;   // 0..7 lanes per 32-elem block (4 elems/lane)
  const int nb32 = K >> 5;
  const int64_t rb = static_cast<int64_t>(nb32) * 34;
  const int64_t total_blks = static_cast<int64_t>(mb) * nb32;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 32;

  for (int64_t bi = static_cast<int64_t>(blockIdx.x) * 32 + sub_w; bi < total_blks; bi += stride) {
    const int r = static_cast<int>(bi / nb32);
    const int b = static_cast<int>(bi - static_cast<int64_t>(r) * nb32);
    const uint8_t* blk = w_q8 + static_cast<int64_t>(m0 + r) * rb + static_cast<int64_t>(b) * 34;
    const float d_raw = vx::quant::vtq::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(blk)));
    const float d = isfinite(d_raw) ? d_raw : 0.0f;
    const uint16_t u01 = __ldg(reinterpret_cast<const uint16_t*>(blk + 2 + sub_l * 4));
    const uint16_t u23 = __ldg(reinterpret_cast<const uint16_t*>(blk + 4 + sub_l * 4));
    const int q0 = static_cast<int>(static_cast<int8_t>(u01 & 0xFFu));
    const int q1 = static_cast<int>(static_cast<int8_t>(u01 >> 8));
    const int q2 = static_cast<int>(static_cast<int8_t>(u23 & 0xFFu));
    const int q3 = static_cast<int>(static_cast<int8_t>(u23 >> 8));

    int qmax = max(max(abs(q0), abs(q1)), max(abs(q2), abs(q3)));
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 4));
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 2));
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 1));

    const float amax = fabsf(d) * static_cast<float>(qmax);
    uint8_t sb = 0u;
    float inv_s = 0.0f;
    ue8m0_scale_from_amax<448>(amax, sb, inv_s);
    const float s = d * inv_s;

    const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(static_cast<float>(q0) * s, static_cast<float>(q1) * s);
    const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(static_cast<float>(q2) * s, static_cast<float>(q3) * s);
    reinterpret_cast<uint32_t*>(out_codes)[bi * 8 + sub_l] =
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    if (sub_l == 0) out_scales[bi] = sb;
  }
}

__device__ __forceinline__ float bw_m5_clamped_relu2(float x, float clamp_c) {
  if (x <= 0.0f) return 0.0f;
  if (clamp_c > 0.0f) {
    const float y = clamp_c * tanhf(x / clamp_c);
    return y * y;
  }
  return x * x;
}

__global__ void __launch_bounds__(256, 4) k_bw_vtq_rot_quant_mxfp8_f32_relu2_sm120(
    const float* __restrict__ src, int64_t ldx, int M, int K, float clamp_c,
    uint8_t* __restrict__ a_codes, uint8_t* __restrict__ a_scales) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q_a = (lane >> 2) & 3;
  const int h64_a = (lane >> 4) & 1;
  const int sub4_a = lane & 3;
  const int nb128 = K >> 7;
  const int nb32 = K >> 5;
  const int64_t total_blks = static_cast<int64_t>(M) * nb128;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;

  for (int64_t bi = static_cast<int64_t>(blockIdx.x) * 8 + warp; bi < total_blks; bi += stride) {
    const int r = static_cast<int>(bi / nb128);
    const int b = static_cast<int>(bi - static_cast<int64_t>(r) * nb128);
    const float4 xv = __ldg(reinterpret_cast<const float4*>(
        src + static_cast<int64_t>(r) * ldx + static_cast<int64_t>(b) * 128 + lane * 4));
    float v0 = bw_m5_clamped_relu2(xv.x, clamp_c);
    float v1 = bw_m5_clamped_relu2(xv.y, clamp_c);
    float v2 = bw_m5_clamped_relu2(xv.z, clamp_c);
    float v3 = bw_m5_clamped_relu2(xv.w, clamp_c);
    vx::quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    uint8_t sb = 0u;
    float inv_s = 0.0f;
    ue8m0_scale_from_amax<448>(amax, sb, inv_s);
    if (h64_a == 0 && sub4_a == 0) {
      a_scales[static_cast<int64_t>(r) * nb32 + b * 4 + q_a] = sb;
    }
    const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v0 * inv_s, v1 * inv_s);
    const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v2 * inv_s, v3 * inv_s);
    const int64_t dst_off = static_cast<int64_t>(r) * K + static_cast<int64_t>(b) * 128 + q_a * 32 + h64_a * 16 + sub4_a * 4;
    *reinterpret_cast<uint32_t*>(a_codes + dst_off) = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
  }
}

// Pack #5F-Mxfp4Relu2: Fused clamped_relu2 + SplitHalf32 MXFP4 quantizer (4B-aligned sc_stride for pad64 safety!).
template <bool FUSE_RELU2>
__global__ void __launch_bounds__(256, 4) k_bw_m5_quant_act_mxfp4_uniform_sm120(
    const float* __restrict__ x, int64_t ldx, int n_rows, int K, float clamp_c,
    uint8_t* __restrict__ a1_codes, uint8_t* __restrict__ a1_scales, int sc_stride) {
  const int tid = static_cast<int>(threadIdx.x);
  const int sub_w = tid >> 3;  // 0..31 blocks per CTA
  const int sub_l = tid & 7;   // 0..7 lanes per 32-elem block (SplitHalf32 pairs)
  const int nb32 = K >> 5;
  const int64_t k_half_u16 = static_cast<int64_t>(K >> 2);
  const int64_t total_blks = static_cast<int64_t>(n_rows) * nb32;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 32;
  const int j0 = sub_l * 2;

  for (int64_t bi = static_cast<int64_t>(blockIdx.x) * 32 + sub_w; bi < total_blks; bi += stride) {
    const int r = static_cast<int>(bi / nb32);
    const int b = static_cast<int>(bi - static_cast<int64_t>(r) * nb32);
    const float* bp = x + static_cast<int64_t>(r) * ldx + static_cast<int64_t>(b) * 32;
    float v0 = __ldg(bp + j0);
    float v1 = __ldg(bp + 16 + j0);
    float v2 = __ldg(bp + j0 + 1);
    float v3 = __ldg(bp + 16 + j0 + 1);
    if constexpr (FUSE_RELU2) {
      v0 = bw_m5_clamped_relu2(v0, clamp_c);
      v1 = bw_m5_clamped_relu2(v1, clamp_c);
      v2 = bw_m5_clamped_relu2(v2, clamp_c);
      v3 = bw_m5_clamped_relu2(v3, clamp_c);
    }

    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));

    uint8_t s1_b = 0u;
    float inv_s1 = 0.0f;
    ue8m0_scale_from_amax<6>(mx, s1_b, inv_s1);

    const uint8_t b0 = vx::gpu::cvt_f32x2_to_e2m1x2_u8(v0 * inv_s1, v1 * inv_s1);
    const uint8_t b1 = vx::gpu::cvt_f32x2_to_e2m1x2_u8(v2 * inv_s1, v3 * inv_s1);
    reinterpret_cast<uint16_t*>(a1_codes)[static_cast<int64_t>(r) * k_half_u16 + static_cast<int64_t>(b) * 8 + sub_l] =
        static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
    if (sub_l == 0) a1_scales[static_cast<int64_t>(r) * sc_stride + b] = s1_b;
  }
}

// Pack #5F-Mxfp4Relu2 Ragged: Quantizes ONLY active [0..exp_ff_opt[g]) per expert group (skips 20-76% dead padding!).
template <bool FUSE_RELU2>
__global__ void __launch_bounds__(256, 4) k_bw_m5_quant_act_mxfp4_ragged_sm120(
    int ng_max, int K_max,
    const int* __restrict__ starts, const int* __restrict__ exp_ff_opt,
    const float* __restrict__ x, int64_t ldx, float clamp_c,
    uint8_t* __restrict__ a1_codes, uint8_t* __restrict__ a1_scales, int sc_stride) {
  const int tid = static_cast<int>(threadIdx.x);
  const int sub_w = tid >> 3;
  const int sub_l = tid & 7;
  const int64_t k_max_half_u16 = static_cast<int64_t>(K_max >> 2);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 32;
  const int j0 = sub_l * 2;

  for (int g = static_cast<int>(blockIdx.y); g < ng_max; g += static_cast<int>(gridDim.y)) {
    const int eff_k = exp_ff_opt[g];
    if (eff_k <= 0) continue;
    const int e0 = starts[g];
    const int e1 = starts[g + 1];
    const int cnt = e1 - e0;
    if (cnt <= 0) continue;
    const int nb32_e = eff_k >> 5;
    const int64_t total_blks = static_cast<int64_t>(cnt) * nb32_e;

    for (int64_t bi = static_cast<int64_t>(blockIdx.x) * 32 + sub_w; bi < total_blks; bi += stride) {
      const int loc_r = static_cast<int>(bi / nb32_e);
      const int b = static_cast<int>(bi - static_cast<int64_t>(loc_r) * nb32_e);
      const int r = e0 + loc_r;
      const float* bp = x + static_cast<int64_t>(r) * ldx + static_cast<int64_t>(b) * 32;
      float v0 = __ldg(bp + j0);
      float v1 = __ldg(bp + 16 + j0);
      float v2 = __ldg(bp + j0 + 1);
      float v3 = __ldg(bp + 16 + j0 + 1);
      if constexpr (FUSE_RELU2) {
        v0 = bw_m5_clamped_relu2(v0, clamp_c);
        v1 = bw_m5_clamped_relu2(v1, clamp_c);
        v2 = bw_m5_clamped_relu2(v2, clamp_c);
        v3 = bw_m5_clamped_relu2(v3, clamp_c);
      }

      float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));

      uint8_t s1_b = 0u;
      float inv_s1 = 0.0f;
      ue8m0_scale_from_amax<6>(mx, s1_b, inv_s1);

      const uint8_t b0 = vx::gpu::cvt_f32x2_to_e2m1x2_u8(v0 * inv_s1, v1 * inv_s1);
      const uint8_t b1 = vx::gpu::cvt_f32x2_to_e2m1x2_u8(v2 * inv_s1, v3 * inv_s1);
      reinterpret_cast<uint16_t*>(a1_codes)[static_cast<int64_t>(r) * k_max_half_u16 + static_cast<int64_t>(b) * 8 + sub_l] =
          static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
      if (sub_l == 0) a1_scales[static_cast<int64_t>(r) * sc_stride + b] = s1_b;
    }
  }
}

template <int VTYPE>
__global__ void __launch_bounds__(128, 6) k_bw_m5_vtq_dequant_mxfp8_exp_batch_sm120(
    const uint64_t* __restrict__ ptrs, int ng, int N, int K,
    uint8_t* __restrict__ out_codes, uint8_t* __restrict__ out_scales,
    size_t slot_c_stride, size_t slot_s_stride) {
  using namespace vx::quant::vtq;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const uint64_t waddr = ptrs[g];
  if (waddr == 0ull) return;

  __shared__ VtqSmemLut<VTYPE> sm_lut;
  __shared__ alignas(16) uint8_t sm_raw[32][84];
  const int tid = static_cast<int>(threadIdx.x);
  init_vtq_smem_lut<VTYPE>(sm_lut, tid, 128);
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row_begin = static_cast<int>(blockIdx.x) * 32;
  if (row_begin >= N) return;
  const int nkt = K >> 7;
  const int n_splits = static_cast<int>(gridDim.z);
  const int split_id = static_cast<int>(blockIdx.z);
  const int kt_per = (nkt + n_splits - 1) / n_splits;
  const int kt0 = split_id * kt_per;
  const int kt1 = min(nkt, kt0 + kt_per);
  if (kt0 >= kt1) return;
  const int64_t rb = static_cast<int64_t>(nkt) * Traits<VTYPE>::kBlockBytes;
  bw_vtq_dequant_matrix_range_sm120<VTYPE>(
      reinterpret_cast<const uint8_t*>(waddr), rb, N, K, row_begin, kt0, kt1,
      warp, lane, sm_lut, sm_raw,
      out_codes + static_cast<size_t>(g) * slot_c_stride,
      out_scales + static_cast<size_t>(g) * slot_s_stride);
}

// Pure 2-stage cp.async.cg.16B BM=128, BN=64 838 TFLOPS MXFP8 Cached MoE Kernel (49.5 KiB SMEM -> 2 CTAs/SM!).
template <bool IS_DOWN, bool ATOMIC_OUT>
__global__ void __launch_bounds__(256, 2) k_bw_m5_moe_mxfp8_cached_sm120(
    int ng, int K, int M,
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const uint8_t* __restrict__ a_codes, const uint8_t* __restrict__ a_scales,
    const uint8_t* __restrict__ b_codes, const uint8_t* __restrict__ b_scales,
    size_t slot_c_stride, size_t slot_s_stride,
    float* __restrict__ out_f32, int out_stride) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  static constexpr int kBM = 128;
  static constexpr int kBN = 64;
  static constexpr int kBK = 128;
  static constexpr int kStages = 2;
  static constexpr int kACodeBytes = kBM * kBK;
  static constexpr int kAScaleBytes = kBM * 4;
  static constexpr int kAStage = kACodeBytes + kAScaleBytes;
  static constexpr int kBCodeBytes = kBN * kBK;
  static constexpr int kBScaleBytes = kBN * 4;
  static constexpr int kBStage = kBCodeBytes + kBScaleBytes;

  extern __shared__ __align__(128) uint8_t smem[];

  const int row_begin = static_cast<int>(blockIdx.x) * kBN;
  if (row_begin >= M) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;  // 0..1 -> 64 rows each (4 x 16)
  const int warp_n = warp & 3;   // 0..3 -> 16 cols each (2 x 8)
  const int group = lane >> 2;
  const int tig = lane & 3;
  const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
  const int a_col = ((lane >> 4) & 1) * 16;
  const int b_ld_row = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int b_ld_col = ((lane >> 3) & 1) * 16;
  const int sfa_row = ((lane & 1) << 3) | group;
  const int nkt = K >> 7;
  const int nb32 = K >> 5;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    if (ptrs[g] == 0ull) continue;
    const int e0 = starts[g];
    const int e1 = starts[g + 1];
    if (e0 >= e1) continue;

    const uint8_t* bc = b_codes + static_cast<size_t>(g) * slot_c_stride;
    const uint8_t* bs_g = b_scales + static_cast<size_t>(g) * slot_s_stride;

    for (int eb = e0 + static_cast<int>(blockIdx.z) * kBM; eb < e1; eb += static_cast<int>(gridDim.z) * kBM) {
      const int cnt = min(kBM, e1 - eb);

      auto issue_stage = [&](int stage, int kt) {
        uint8_t* as = smem + stage * kAStage;
        uint8_t* bs = smem + kStages * kAStage + stage * kBStage;

#pragma unroll
        for (int i = tid; i < kBM * 8; i += 256) {
          const int r = i >> 3;
          const int q16 = i & 7;
          const bool pred = (r < cnt);
          const int src_row = pred ? (IS_DOWN ? (eb + r) : __ldg(cell_row + eb + r)) : 0;
          const size_t src_off = static_cast<size_t>(src_row) * K + static_cast<size_t>(kt) * kBK + (q16 << 4);
          vx::gpu::cp_async_cg_16B_pred(as + sw128_byte(r, q16 << 4), a_codes + src_off, pred);
        }
        if (tid < kBM) {
          const bool pred = (tid < cnt);
          const int src_row = pred ? (IS_DOWN ? (eb + tid) : __ldg(cell_row + eb + tid)) : 0;
          const size_t sc_off = static_cast<size_t>(src_row) * nb32 + static_cast<size_t>(kt) * 4;
          vx::gpu::cp_async_ca_4B_pred(as + kACodeBytes + tid * 4, a_scales + sc_off, pred);
        }
#pragma unroll
        for (int i = tid; i < kBN * 8; i += 256) {
          const int r = i >> 3;
          const int q16 = i & 7;
          const int gr = row_begin + r;
          const bool pred = (gr < M);
          const size_t src_off = static_cast<size_t>(pred ? gr : 0) * K + static_cast<size_t>(kt) * kBK + (q16 << 4);
          vx::gpu::cp_async_cg_16B_pred(bs + sw128_byte(r, q16 << 4), bc + src_off, pred);
        }
        if (tid < kBN) {
          const int gr = row_begin + tid;
          const bool pred = (gr < M);
          const size_t sc_off = static_cast<size_t>(pred ? gr : 0) * nb32 + static_cast<size_t>(kt) * 4;
          vx::gpu::cp_async_ca_4B_pred(bs + kBCodeBytes + tid * 4, bs_g + sc_off, pred);
        }
        vx::gpu::cp_async_commit();
      };

      float acc[4][2][4] = {};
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
        const uint32_t* bsc = reinterpret_cast<const uint32_t*>(bs + kBCodeBytes);

        uint32_t sfa[4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
          sfa[mt] = sanitize_ue8m0x4(asc[warp_m * 64 + mt * 16 + sfa_row]);
        }
        const uint32_t sfb0 = sanitize_ue8m0x4(bsc[warp_n * 16 + group]);
        const uint32_t sfb1 = sanitize_ue8m0x4(bsc[warp_n * 16 + 8 + group]);

        auto mma_step = [&]<int KS>() {
          uint32_t af[4][4];
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) {
            vx::gpu::ldmatrix_m8n8_x4_b16(af[mt], as + sw128_byte(warp_m * 64 + mt * 16 + a_row, KS * 32 + a_col));
          }
          uint32_t bf[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(bf, bs + sw128_byte(warp_n * 16 + b_ld_row, KS * 32 + b_ld_col));
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) {
            vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
                acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[0], bf[1], sfa[mt], sfb0);
            vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
                acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[2], bf[3], sfa[mt], sfb1);
          }
        };
        mma_step.template operator()<0>();
        mma_step.template operator()<1>();
        mma_step.template operator()<2>();
        mma_step.template operator()<3>();
        __syncthreads();
      }

#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const int m0 = warp_m * 64 + mt * 16 + group;
        const int m1 = m0 + 8;
        const bool v0 = (m0 < cnt);
        const bool v1 = (m1 < cnt);
        const int e_0 = eb + m0;
        const int e_1 = eb + m1;
        if constexpr (!IS_DOWN) {
#pragma unroll
          for (int mn = 0; mn < 2; ++mn) {
            const int n_base = row_begin + warp_n * 16 + mn * 8 + tig * 2;
            if (v0 && n_base < M)     out_f32[static_cast<int64_t>(e_0) * out_stride + n_base + 0] = acc[mt][mn][0];
            if (v0 && n_base + 1 < M) out_f32[static_cast<int64_t>(e_0) * out_stride + n_base + 1] = acc[mt][mn][1];
            if (v1 && n_base < M)     out_f32[static_cast<int64_t>(e_1) * out_stride + n_base + 0] = acc[mt][mn][2];
            if (v1 && n_base + 1 < M) out_f32[static_cast<int64_t>(e_1) * out_stride + n_base + 1] = acc[mt][mn][3];
          }
        } else {
          const float w0 = (v0 && cell_w) ? __ldg(cell_w + e_0) : 1.0f;
          const float w1 = (v1 && cell_w) ? __ldg(cell_w + e_1) : 1.0f;
          const int dr0 = v0 ? (ATOMIC_OUT ? __ldg(cell_row + e_0) : e_0) : 0;
          const int dr1 = v1 ? (ATOMIC_OUT ? __ldg(cell_row + e_1) : e_1) : 0;
#pragma unroll
          for (int mn = 0; mn < 2; ++mn) {
            const int n_base = row_begin + warp_n * 16 + mn * 8 + tig * 2;
            if constexpr (ATOMIC_OUT) {
              if (v0 && n_base < M)     atomicAdd(out_f32 + static_cast<int64_t>(dr0) * out_stride + n_base + 0, acc[mt][mn][0] * w0);
              if (v0 && n_base + 1 < M) atomicAdd(out_f32 + static_cast<int64_t>(dr0) * out_stride + n_base + 1, acc[mt][mn][1] * w0);
              if (v1 && n_base < M)     atomicAdd(out_f32 + static_cast<int64_t>(dr1) * out_stride + n_base + 0, acc[mt][mn][2] * w1);
              if (v1 && n_base + 1 < M) atomicAdd(out_f32 + static_cast<int64_t>(dr1) * out_stride + n_base + 1, acc[mt][mn][3] * w1);
            } else {
              if (v0 && n_base < M)     out_f32[static_cast<int64_t>(dr0) * out_stride + n_base + 0] = acc[mt][mn][0] * w0;
              if (v0 && n_base + 1 < M) out_f32[static_cast<int64_t>(dr0) * out_stride + n_base + 1] = acc[mt][mn][1] * w0;
              if (v1 && n_base < M)     out_f32[static_cast<int64_t>(dr1) * out_stride + n_base + 0] = acc[mt][mn][2] * w1;
              if (v1 && n_base + 1 < M) out_f32[static_cast<int64_t>(dr1) * out_stride + n_base + 1] = acc[mt][mn][3] * w1;
            }
          }
        }
      }
      __syncthreads();
    }
  }
#else
  (void)ng; (void)K; (void)M; (void)ptrs; (void)starts; (void)cell_row; (void)cell_w;
  (void)a_codes; (void)a_scales; (void)b_codes; (void)b_scales; (void)slot_c_stride; (void)slot_s_stride;
  (void)out_f32; (void)out_stride;
#endif
}

inline int m5_fp4_layout_of(uint32_t w_type) {
  if (w_type == static_cast<uint32_t>(vx::GgmlType::GGML_NVFP4)) return static_cast<int>(Fp4WeightLayout::GgmlNvfp4);
  if (w_type == static_cast<uint32_t>(vx::GgmlType::MXFP4))      return static_cast<int>(Fp4WeightLayout::GgmlMxfp4);
  if (w_type == static_cast<uint32_t>(vx::GgmlType::NVFP4))      return static_cast<int>(Fp4WeightLayout::VxNvfp4);
  return -1;
}

}  // namespace

bool bw_m5_fp4_native_active(uint32_t w_type) {
  static const int env_on = bw_env_int("VX_BW_M5_FP4", 1);
  if (env_on == 0) return false;
  if (m5_fp4_layout_of(w_type) < 0 && !vx::quant::vtq::is_vtq(static_cast<int>(w_type))) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  return is_blackwell_sm12x(query_device_traits(dev).cc);
}

bool bw_m5_q8_mxfp8_prefill_active(uint32_t w_type, int R, int K, bool det) {
  if (det || R < 64 || K <= 0 || (K & 127) != 0) return false;
  if (w_type != static_cast<uint32_t>(vx::GgmlType::Q8_0)) return false;
  static const int env_on = bw_env_int("VX_BW_M5_FP4", 1);
  static const int q8_on = bw_env_int("VX_BW_M5_Q8_MXFP8", 1);
  if (env_on == 0 || q8_on == 0) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  const DeviceTraits dt = query_device_traits(dev);
  return is_blackwell_sm12x(dt.cc) && dt.has_fp4_tc;
}

bool bw_m5_try_linear(uint32_t w_type, const void* W, const float* X, float* Y,
                      int R, int M, int K, int ld_x, int ld_y,
                      bool add_to_y, bool exact_mode, bool det_mode, cudaStream_t s) {
  if (R <= 0 || M <= 0 || K <= 0 || (K & 63) != 0) return false;
  static const int env_on = bw_env_int("VX_BW_M5_FP4", 1);
  if (env_on == 0) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  const DeviceTraits dt = query_device_traits(dev, s);
  if (!is_blackwell_sm12x(dt.cc)) return false;

  auto ensure_m5_lin_smem = [&]() -> size_t {
    constexpr int kBM = 128, kBN = 64;
    constexpr size_t kSmem = 2u * (kBM * 128u + kBM * 4u + kBN * 128u + kBN * 4u);
    static std::atomic<bool> s_m5_lin_smem[64]{};
    if (!s_m5_lin_smem[dev].exchange(true, std::memory_order_relaxed)) {
      (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(k_bw_mxfp8_linear_sm120<0, kBM, kBN>),
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
      (void)cudaGetLastError();
    }
    return kSmem;
  };

  // Full-rate MXFP8 (id 70, 33 B / 32 elems) for Mistral 5 dense/latent projections on Blackwell:
  if (w_type == static_cast<uint32_t>(vx::GgmlType::MXFP8) && (K & 127) == 0 && !exact_mode && !det_mode) {
    return launch_bw_mxfp8_linear<2, float>(
        static_cast<const uint8_t*>(W), nullptr, static_cast<int64_t>(K / 32) * 33,
        M, K, X, ld_x, R, Y, ld_y, add_to_y, vx::kern::EPI_NONE, s);
  }

  // Pack #5F: Full-rate Blackwell 838 TFLOPS MXFP8 Tensor Core path for Q8_0 dense/GDP/shared prefill (R >= 64)!
  // Replaces 60-TOPS Ampere m5_gemm_q8_0_imma_kernel using <=32 MiB L2-hot M-strips (zero VRAM bloat!).
  if (w_type == static_cast<uint32_t>(vx::GgmlType::Q8_0) && R >= 64 && (K & 127) == 0 &&
      !exact_mode && !det_mode && dt.has_fp4_tc) {
    static const int q8_on = bw_env_int("VX_BW_M5_Q8_MXFP8", 1);
    if (q8_on != 0) {
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      const bool capturing = (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);
      if (!capturing) {
        auto& sc = bw_mxfp8_scratch(dev);
        std::lock_guard<std::mutex> lk(sc.mu);
        const size_t need_codes = static_cast<size_t>(R) * static_cast<size_t>(K);
        const size_t need_scales = static_cast<size_t>(R) * static_cast<size_t>(K >> 5);
        const size_t kMaxBStripBytes = (dt.sms >= 100 ? 96u : 32u) * 1024u * 1024u;
        const int m_strip = std::max(64, static_cast<int>((kMaxBStripBytes / static_cast<size_t>(K)) & ~size_t(63)));
        const int eff_strip = std::min(M, m_strip);
        const size_t need_bc = static_cast<size_t>(eff_strip) * static_cast<size_t>(K);
        const size_t need_bs = static_cast<size_t>(eff_strip) * static_cast<size_t>(K >> 5);
        if (sc.ensure(need_codes, need_scales) && sc.ensure_b(need_bc, need_bs)) {
          const int64_t total_x_blks = static_cast<int64_t>(R) * (K >> 5);
          const unsigned qg = static_cast<unsigned>(std::clamp<int64_t>((total_x_blks + 31) / 32, 1, 65535));
          k_bw_quant_act_mxfp8_sm120<float><<<qg, 256, 0, s>>>(X, ld_x, R, K, sc.a_codes, sc.a_scales);
          const size_t kSmem = ensure_m5_lin_smem();
          const int gm = select_bw_w4a4_group_m(dt, R, K, false, false);
          const auto* wp = static_cast<const uint8_t*>(W);
          for (int m0 = 0; m0 < M; m0 += m_strip) {
            const int mb = std::min(m_strip, M - m0);
            const int64_t w_blks = static_cast<int64_t>(mb) * (K >> 5);
            const unsigned wg = static_cast<unsigned>(std::clamp<int64_t>((w_blks + 31) / 32, 1, 65535));
            k_bw_dequant_q8_0_to_mxfp8_sm120<<<wg, 256, 0, s>>>(wp, m0, mb, K, sc.b_codes, sc.b_scales);
            const unsigned grid = static_cast<unsigned>(((R + 127) / 128) * ((mb + 63) / 64));
            k_bw_mxfp8_linear_sm120<0, 128, 64><<<grid, 256, kSmem, s>>>(
                sc.b_codes, sc.b_scales, 0, mb, K, sc.a_codes, sc.a_scales, R,
                Y + m0, ld_y, add_to_y, vx::kern::EPI_NONE, gm);
          }
          return true;
        }
      }
    }
    return false;
  }

  // Native canonical VTQ 1.0 (`VTQ_T2..T5`, ids 64..69) for Mistral 5 dense/latent projections on Blackwell:
  if (vx::quant::vtq::is_vtq(static_cast<int>(w_type)) && (K & 127) == 0) {
    const int64_t rb = static_cast<int64_t>(K >> 7) * vx::quant::vtq::block_bytes(static_cast<int>(w_type));
    const auto* wp = static_cast<const uint8_t*>(W);
    if (R >= 32 && !exact_mode && !det_mode && dt.has_fp4_tc) {
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      const bool capturing = (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);
      if (!capturing) {
        auto& sc = bw_mxfp8_scratch(dev);
        std::lock_guard<std::mutex> lk(sc.mu);
        const size_t need_codes = static_cast<size_t>(R) * static_cast<size_t>(K);
        const size_t need_scales = static_cast<size_t>(R) * static_cast<size_t>(K >> 5);
        if (sc.ensure(need_codes, need_scales)) {
          const int64_t nblks = static_cast<int64_t>(R) * (K >> 7);
          const unsigned gq = static_cast<unsigned>(std::clamp<int64_t>((nblks + 7) / 8, 1, 65535));
          k_bw_vtq_rot_quant_mxfp8_f32_sm120<<<gq, 256, 0, s>>>(X, ld_x, R, K, sc.a_codes, sc.a_scales);
          // Pack #3B + #5F: M-strip chunked L2-hot VTQ->MXFP8 dequant + 838 TFLOPS TC GEMM (96 MiB on >=100 SM Blackwell).
          const size_t kMaxBStripBytes = (dt.sms >= 100 ? 96u : 32u) * 1024u * 1024u;
          const int m_strip = std::max(64, static_cast<int>((kMaxBStripBytes / static_cast<size_t>(K)) & ~size_t(63)));
          const int eff_strip = std::min(M, m_strip);
          const size_t need_bc = static_cast<size_t>(eff_strip) * static_cast<size_t>(K);
          const size_t need_bs = static_cast<size_t>(eff_strip) * static_cast<size_t>(K >> 5);
          if (R >= 64 && sc.ensure_b(need_bc, need_bs)) {
            const size_t kSmem = ensure_m5_lin_smem();
            const int gm = select_bw_w4a4_group_m(dt, R, K, false, false);
            const unsigned k_splits = static_cast<unsigned>(std::min(4, K >> 7));
            bool deq_ok = true;
            for (int m0 = 0; m0 < M && deq_ok; m0 += m_strip) {
              const int mb = std::min(m_strip, M - m0);
              const dim3 g_dq(static_cast<unsigned>((mb + 31) / 32), k_splits);
              const uint8_t* wp_strip = wp + static_cast<int64_t>(m0) * rb;
              switch (static_cast<int>(w_type)) {
#define XBW_M5_VDQ(V)                                                                                               \
  case V:                                                                                                           \
    k_bw_vtq_dequant_mxfp8_dense_sm120<V><<<g_dq, 128, 0, s>>>(wp_strip, rb, mb, K, sc.b_codes, sc.b_scales);       \
    break;
                XBW_M5_VDQ(vx::quant::vtq::kVTQ_T2)
                XBW_M5_VDQ(vx::quant::vtq::kVTQ_T2P5)
                XBW_M5_VDQ(vx::quant::vtq::kVTQ_T3)
                XBW_M5_VDQ(vx::quant::vtq::kVTQ_T3P5)
                XBW_M5_VDQ(vx::quant::vtq::kVTQ_T4)
                XBW_M5_VDQ(vx::quant::vtq::kVTQ_T5)
#undef XBW_M5_VDQ
                default: deq_ok = false; break;
              }
              if (deq_ok) {
                const unsigned grid = static_cast<unsigned>(((R + 127) / 128) * ((mb + 63) / 64));
                k_bw_mxfp8_linear_sm120<0, 128, 64><<<grid, 256, kSmem, s>>>(
                    sc.b_codes, sc.b_scales, 0, mb, K, sc.a_codes, sc.a_scales, R,
                    Y + m0, ld_y, add_to_y, vx::kern::EPI_NONE, gm);
              }
            }
            if (deq_ok) return true;
          }
          const dim3 g_lin(static_cast<unsigned>((M + 63) / 64), static_cast<unsigned>((R + 63) / 64));
          switch (static_cast<int>(w_type)) {
#define XBW_M5_VLPF(V)                                                                                              \
  case V:                                                                                                           \
    k_bw_vtq_mxfp8_linear_l2_sm120<V><<<g_lin, 256, 0, s>>>(                                                        \
        wp, rb, M, K, sc.a_codes, sc.a_scales, R, Y, ld_y, add_to_y);                                               \
    return true;
            XBW_M5_VLPF(vx::quant::vtq::kVTQ_T2)
            XBW_M5_VLPF(vx::quant::vtq::kVTQ_T2P5)
            XBW_M5_VLPF(vx::quant::vtq::kVTQ_T3)
            XBW_M5_VLPF(vx::quant::vtq::kVTQ_T3P5)
            XBW_M5_VLPF(vx::quant::vtq::kVTQ_T4)
            XBW_M5_VLPF(vx::quant::vtq::kVTQ_T5)
#undef XBW_M5_VLPF
            default: break;
          }
        }
      }
    }
    const unsigned gx = static_cast<unsigned>((M + 7) / 8);
    const bool single_tok = (R == 1);
    switch (static_cast<int>(w_type)) {
#define XBW_M5_VL(V)                                                                                                \
  case V:                                                                                                           \
    if (single_tok) k_bw_m5_vtq_gemv_sm120<V, true><<<gx, 128, 0, s>>>(wp, rb, X, ld_x, Y, ld_y, R, M, K, add_to_y); \
    else            k_bw_m5_vtq_gemv_sm120<V, false><<<gx, 128, 0, s>>>(wp, rb, X, ld_x, Y, ld_y, R, M, K, add_to_y); \
    return true;
      XBW_M5_VL(vx::quant::vtq::kVTQ_T2)
      XBW_M5_VL(vx::quant::vtq::kVTQ_T2P5)
      XBW_M5_VL(vx::quant::vtq::kVTQ_T3)
      XBW_M5_VL(vx::quant::vtq::kVTQ_T3P5)
      XBW_M5_VL(vx::quant::vtq::kVTQ_T4)
      XBW_M5_VL(vx::quant::vtq::kVTQ_T5)
#undef XBW_M5_VL
      default: return false;
    }
  }

  const int wlay_i = m5_fp4_layout_of(w_type);
  if (wlay_i < 0) return false;
  // Exact mode (`--mode exact` / kcheck exact-vs-CPU) needs FP32 accumulation (default mode uses Blackwell FP4 fast paths).
  if (exact_mode) return false;

  // Prefill (R >= 16, !add_to_y, K % 128 == 0, !det_mode): 5th-gen m16n8k64 Tensor Cores!
  if (R >= 16 && !add_to_y && (K & 127) == 0 && !det_mode && dt.has_fp4_tc) {
    vx::kern::PfGemmArgs a{};
    a.w = static_cast<const uint8_t*>(W);
    a.row_bytes = fp4_row_bytes(static_cast<Fp4WeightLayout>(wlay_i), K);
    a.M = M;
    a.K = K;
    a.raw_x = X;
    a.raw_ldx = ld_x;
    a.n_tok = R;
    a.mode = vx::kern::PF_OUT_STORE;
    a.y = Y;
    a.ldy = ld_y;
    a.epi = vx::kern::EPI_NONE;
    const dim3 g(1, 1);
    if (wlay_i == static_cast<int>(Fp4WeightLayout::GgmlNvfp4)) {
      return exact_mode ? launch_bw_pf_fp4_gguf<Fp4WeightLayout::GgmlNvfp4, true>(a, g, s, dt.cc, false)
                        : launch_bw_pf_fp4_gguf<Fp4WeightLayout::GgmlNvfp4, false>(a, g, s, dt.cc, false);
    }
    if (wlay_i == static_cast<int>(Fp4WeightLayout::GgmlMxfp4)) {
      return exact_mode ? launch_bw_pf_fp4_gguf<Fp4WeightLayout::GgmlMxfp4, true>(a, g, s, dt.cc, false)
                        : launch_bw_pf_fp4_gguf<Fp4WeightLayout::GgmlMxfp4, false>(a, g, s, dt.cc, false);
    }
    return exact_mode ? launch_bw_pf_fp4_gguf<Fp4WeightLayout::VxNvfp4, true>(a, g, s, dt.cc, false)
                      : launch_bw_pf_fp4_gguf<Fp4WeightLayout::VxNvfp4, false>(a, g, s, dt.cc, false);
  }

  // Decode / SpecTree / add_to_y / det_mode: 1-cycle cvt.rn.f16x2.e2m1x2 GDDR7-saturated GEMV!
  const unsigned gx = static_cast<unsigned>((M + 7) / 8);
  const auto* wp = static_cast<const uint8_t*>(W);
  if (wlay_i == static_cast<int>(Fp4WeightLayout::GgmlNvfp4)) {
    k_bw_m5_fp4_gemv_sm120<Fp4WeightLayout::GgmlNvfp4><<<gx, 256, 0, s>>>(
        wp, fp4_row_bytes(Fp4WeightLayout::GgmlNvfp4, K), X, ld_x, Y, ld_y, R, M, K, add_to_y);
    return true;
  }
  if (wlay_i == static_cast<int>(Fp4WeightLayout::GgmlMxfp4)) {
    k_bw_m5_fp4_gemv_sm120<Fp4WeightLayout::GgmlMxfp4><<<gx, 256, 0, s>>>(
        wp, fp4_row_bytes(Fp4WeightLayout::GgmlMxfp4, K), X, ld_x, Y, ld_y, R, M, K, add_to_y);
    return true;
  }
  k_bw_m5_fp4_gemv_sm120<Fp4WeightLayout::VxNvfp4><<<gx, 256, 0, s>>>(
      wp, fp4_row_bytes(Fp4WeightLayout::VxNvfp4, K), X, ld_x, Y, ld_y, R, M, K, add_to_y);
  return true;
}

bool bw_m5_try_moe_up(uint32_t w_type, int ng_max, int K, int M_max, bool exact_mode,
                      const uint64_t* ptr_up, const int* starts, const int* cell_row,
                      const int* exp_ff_opt, const float* x_f32, float* h_out, int h_stride,
                      cudaStream_t s, const int* d_counts, int R_hint, int n_cells_hint) {
  if (ng_max <= 0 || K <= 0 || (K & 63) != 0 || M_max <= 0) return false;
  static const int env_on = bw_env_int("VX_BW_M5_FP4", 1);
  if (env_on == 0) return false;
  const int wlay_i = m5_fp4_layout_of(w_type);
  const bool is_vtq = vx::quant::vtq::is_vtq(static_cast<int>(w_type));
  if (wlay_i < 0 && !is_vtq) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  const DeviceTraits dt = query_device_traits(dev, s);
  if (!is_blackwell_sm12x(dt.cc)) return false;

  auto pick_eb_splits = [&](unsigned gx, unsigned gy, int max_rows_hint, int bm_tile = 64) -> unsigned {
    if (d_counts != nullptr || max_rows_hint < bm_tile * 2) return 1u;
    const unsigned base_ctas = gx * gy;
    const unsigned target_ctas = static_cast<unsigned>(std::max(1, dt.sms)) * 3u;
    const unsigned max_tiles = static_cast<unsigned>(std::max(1, (max_rows_hint + bm_tile - 1) / bm_tile));
    unsigned need = (base_ctas < target_ctas) ? ((target_ctas + base_ctas - 1u) / std::max(1u, base_ctas)) : 1u;
    // Pack #5G: Prevent tail stragglers on skewed Flash-422B MoE routing (e.g. 1 hot expert with 10K cells
    // alongside 11 cold experts with 100 cells) by guaranteeing >= 4 z-splits whenever rows are large!
    if (max_rows_hint >= bm_tile * 8 && gy <= 32u) need = std::max(need, 4u);
    return std::clamp(std::min(need, max_tiles), 1u, 32u);
  };

  if (is_vtq) {
    if ((K & 127) != 0) return false;
    const unsigned gy = static_cast<unsigned>(std::min(ng_max, 128));
    if (!exact_mode && R_hint >= 32 && dt.has_fp4_tc) {
      const unsigned gx = static_cast<unsigned>((M_max + 63) / 64);
      const int max_r_up = std::max(n_cells_hint, R_hint);
      const dim3 grid_l2(gx, gy, pick_eb_splits(gx, gy, max_r_up, 128));
      const dim3 grid(gx, gy, pick_eb_splits(gx, gy, max_r_up, 64));
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      const bool capturing = (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);
      if (!capturing) {
        auto& sc = bw_mxfp8_scratch(dev);
        std::lock_guard<std::mutex> lk(sc.mu);
        const uint8_t* xc = nullptr;
        const uint8_t* xs = nullptr;
        if (sc.up_matches(x_f32, R_hint, K, w_type)) {
          xc = sc.up_codes;
          xs = sc.up_scales;
        } else {
          const size_t need_c = static_cast<size_t>(R_hint) * static_cast<size_t>(K);
          const size_t need_s = static_cast<size_t>(R_hint) * static_cast<size_t>(K >> 5);
          if (sc.ensure(need_c, need_s)) {
            const int64_t nblks = static_cast<int64_t>(R_hint) * (K >> 7);
            const unsigned gq = static_cast<unsigned>(std::clamp<int64_t>((nblks + 7) / 8, 1, 65535));
            k_bw_vtq_rot_quant_mxfp8_f32_sm120<<<gq, 256, 0, s>>>(x_f32, K, R_hint, K, sc.a_codes, sc.a_scales);
            xc = sc.a_codes;
            xs = sc.a_scales;
          }
        }
        if (xc && xs) {
          // Pack #5F: For hot/dense uniform batches (avg >= 192 cells/exp, total <= 32 MiB L2-hot),
          // dequant VTQ experts ONCE into sc.b_codes and launch pure 2-stage cp.async 838 TFLOPS MXFP8 GEMM!
          static const int cached_on = bw_env_int("VX_BW_M5_MOE_CACHED", 1);
          const size_t slot_c = static_cast<size_t>(M_max) * static_cast<size_t>(K);
          const size_t slot_s = static_cast<size_t>(M_max) * static_cast<size_t>(K >> 5);
          const int eff_cells = (n_cells_hint > 0) ? n_cells_hint : R_hint;
          if (cached_on != 0 && d_counts == nullptr && exp_ff_opt == nullptr &&
              ng_max >= 1 && ng_max <= 10 && eff_cells >= ng_max * 192 &&
              slot_c * static_cast<size_t>(ng_max) <= (32u * 1024u * 1024u) &&
              sc.ensure_b(slot_c * static_cast<size_t>(ng_max), slot_s * static_cast<size_t>(ng_max))) {
            const unsigned k_splits = (ng_max <= 2) ? static_cast<unsigned>(std::min(4, K >> 7)) : 1u;
            const dim3 g_dq(static_cast<unsigned>((M_max + 31) / 32), static_cast<unsigned>(ng_max), k_splits);
            bool dq_ok = true;
            switch (static_cast<int>(w_type)) {
#define XBW_M5_VDEQ_U(V)                                                                                               \
  case V:                                                                                                              \
    k_bw_m5_vtq_dequant_mxfp8_exp_batch_sm120<V><<<g_dq, 128, 0, s>>>(                                                 \
        ptr_up, ng_max, M_max, K, sc.b_codes, sc.b_scales, slot_c, slot_s);                                            \
    break;
              XBW_M5_VDEQ_U(vx::quant::vtq::kVTQ_T2)   XBW_M5_VDEQ_U(vx::quant::vtq::kVTQ_T2P5)
              XBW_M5_VDEQ_U(vx::quant::vtq::kVTQ_T3)   XBW_M5_VDEQ_U(vx::quant::vtq::kVTQ_T3P5)
              XBW_M5_VDEQ_U(vx::quant::vtq::kVTQ_T4)   XBW_M5_VDEQ_U(vx::quant::vtq::kVTQ_T5)
#undef XBW_M5_VDEQ_U
              default: dq_ok = false; break;
            }
            if (dq_ok) {
              constexpr size_t kSmem = 2u * (128u * 128u + 128u * 4u + 64u * 128u + 64u * 4u);
              static std::atomic<bool> s_cached_up_smem[64]{};
              if (!s_cached_up_smem[dev].exchange(true, std::memory_order_relaxed)) {
                (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(k_bw_m5_moe_mxfp8_cached_sm120<false, false>),
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
                (void)cudaGetLastError();
              }
              k_bw_m5_moe_mxfp8_cached_sm120<false, false><<<grid_l2, 256, kSmem, s>>>(
                  ng_max, K, M_max, ptr_up, starts, cell_row, nullptr,
                  xc, xs, sc.b_codes, sc.b_scales, slot_c, slot_s, h_out, h_stride);
              return true;
            }
          }
          switch (static_cast<int>(w_type)) {
#define XBW_M5_VTUL2(V)                                                                                                \
  case V:                                                                                                              \
    k_bw_m5_moe_vtq_mxfp8_up_l2_sm120<V><<<grid_l2, 256, 0, s>>>(                                                      \
        ng_max, K, M_max, ptr_up, starts, cell_row, exp_ff_opt, xc, xs, h_out, h_stride, d_counts);                    \
    return true;
            XBW_M5_VTUL2(vx::quant::vtq::kVTQ_T2)   XBW_M5_VTUL2(vx::quant::vtq::kVTQ_T2P5)
            XBW_M5_VTUL2(vx::quant::vtq::kVTQ_T3)   XBW_M5_VTUL2(vx::quant::vtq::kVTQ_T3P5)
            XBW_M5_VTUL2(vx::quant::vtq::kVTQ_T4)   XBW_M5_VTUL2(vx::quant::vtq::kVTQ_T5)
#undef XBW_M5_VTUL2
            default: break;
          }
        }
      }
      switch (static_cast<int>(w_type)) {
#define XBW_M5_VTU(V)                                                                                                  \
  case V:                                                                                                              \
    k_bw_m5_moe_vtq_mxfp8_tc_sm120<V, false, false><<<grid, 256, 0, s>>>(                                              \
        ng_max, K, M_max, ptr_up, starts, cell_row, nullptr, exp_ff_opt, x_f32, K, h_out, h_stride, d_counts);         \
    return true;
        XBW_M5_VTU(vx::quant::vtq::kVTQ_T2)   XBW_M5_VTU(vx::quant::vtq::kVTQ_T2P5)
        XBW_M5_VTU(vx::quant::vtq::kVTQ_T3)   XBW_M5_VTU(vx::quant::vtq::kVTQ_T3P5)
        XBW_M5_VTU(vx::quant::vtq::kVTQ_T4)   XBW_M5_VTU(vx::quant::vtq::kVTQ_T5)
#undef XBW_M5_VTU
        default: return false;
      }
    }
    const dim3 grid(static_cast<unsigned>((M_max + 7) / 8), gy);
    const bool single_tok = (R_hint <= 1);
    switch (static_cast<int>(w_type)) {
#define XBW_M5_VDU(V)                                                                                                  \
  case V:                                                                                                              \
    if (single_tok) {                                                                                                  \
      k_bw_m5_moe_vtq_decode_sm120<V, false, false, true><<<grid, 128, 0, s>>>(                                        \
          ng_max, K, M_max, ptr_up, starts, cell_row, nullptr, exp_ff_opt, x_f32, K, h_out, h_stride, d_counts);       \
    } else {                                                                                                           \
      k_bw_m5_moe_vtq_decode_sm120<V, false, false, false><<<grid, 128, 0, s>>>(                                       \
          ng_max, K, M_max, ptr_up, starts, cell_row, nullptr, exp_ff_opt, x_f32, K, h_out, h_stride, d_counts);       \
    }                                                                                                                  \
    return true;
      XBW_M5_VDU(vx::quant::vtq::kVTQ_T2)   XBW_M5_VDU(vx::quant::vtq::kVTQ_T2P5)
      XBW_M5_VDU(vx::quant::vtq::kVTQ_T3)   XBW_M5_VDU(vx::quant::vtq::kVTQ_T3P5)
      XBW_M5_VDU(vx::quant::vtq::kVTQ_T4)   XBW_M5_VDU(vx::quant::vtq::kVTQ_T5)
#undef XBW_M5_VDU
      default: return false;
    }
  }

  // Exact mode (`--mode exact` / kcheck exact-vs-CPU) needs FP32 accumulation (default mode uses FP16x2 fast path).
  if (exact_mode) {
    if (exp_ff_opt != nullptr && wlay_i == static_cast<int>(Fp4WeightLayout::GgmlMxfp4)) {
      const unsigned gy = static_cast<unsigned>(std::min(ng_max, 128));
      const dim3 grid(static_cast<unsigned>((M_max + 7) / 8), gy);
      k_bw_m5_moe_mxfp4_exact_sm120<false, false><<<grid, 256, 0, s>>>(
          ng_max, K, M_max, ptr_up, starts, cell_row, nullptr, exp_ff_opt, x_f32, K, h_out, h_stride, d_counts);
      return true;
    }
    return false;
  }

  // Prefill (R_hint >= 32, !exact_mode, K % 128 == 0): 5th-gen mma.m16n8k64 Tensor Core MoE Up!
  if (!exact_mode && R_hint >= 32 && (K & 127) == 0 && dt.has_fp4_tc) {
    const unsigned gx = static_cast<unsigned>((M_max + 63) / 64);
    const unsigned gy = static_cast<unsigned>(std::min(ng_max, 128));
    const dim3 grid(gx, gy, pick_eb_splits(gx, gy, R_hint));
    if (wlay_i == static_cast<int>(Fp4WeightLayout::GgmlMxfp4)) {
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      const bool capturing = (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);
      if (!capturing) {
        auto& sc = bw_fp4_scratch(dev);
        std::lock_guard<std::mutex> lk(sc.mu);
        const uint8_t* xc = nullptr;
        const uint8_t* xs = nullptr;
        if (sc.up_matches(x_f32, R_hint, K, w_type)) {
          xc = sc.up_codes;
          xs = sc.up_scales;
        } else {
          const size_t need_c = static_cast<size_t>(R_hint) * static_cast<size_t>(K >> 1);
          const size_t need_s = static_cast<size_t>(R_hint) * static_cast<size_t>(K >> 5);
          if (sc.ensure(need_c, need_s, false)) {
            const int64_t nblks = static_cast<int64_t>(R_hint) * (K >> 5);
            const unsigned gq = static_cast<unsigned>(std::clamp<int64_t>((nblks + 31) / 32, 1, 65535));
            k_bw_quant_act_mxfp4<float, Fp4ActOrder::SplitHalf32, false><<<gq, 256, 0, s>>>(
                x_f32, K, R_hint, K, sc.a1_codes, sc.a1_scales, nullptr, nullptr);
            sc.invalidate();
            xc = sc.a1_codes;
            xs = sc.a1_scales;
          }
        }
        if (xc && xs) {
          k_bw_m5_moe_mxfp4_up_l2_sm120<<<grid, 256, 0, s>>>(
              ng_max, K, M_max, ptr_up, starts, cell_row, exp_ff_opt, xc, xs, h_out, h_stride, d_counts);
          return true;
        }
      }
      k_bw_m5_moe_fp4_tc_sm120<Fp4WeightLayout::GgmlMxfp4, false, false><<<grid, 128, 0, s>>>(
          ng_max, K, M_max, ptr_up, starts, cell_row, nullptr, exp_ff_opt, x_f32, K, h_out, h_stride, d_counts);
    } else if (wlay_i == static_cast<int>(Fp4WeightLayout::GgmlNvfp4)) {
      k_bw_m5_moe_fp4_tc_sm120<Fp4WeightLayout::GgmlNvfp4, false, false><<<grid, 128, 0, s>>>(
          ng_max, K, M_max, ptr_up, starts, cell_row, nullptr, exp_ff_opt, x_f32, K, h_out, h_stride, d_counts);
    } else {
      k_bw_m5_moe_fp4_tc_sm120<Fp4WeightLayout::VxNvfp4, false, false><<<grid, 128, 0, s>>>(
          ng_max, K, M_max, ptr_up, starts, cell_row, nullptr, exp_ff_opt, x_f32, K, h_out, h_stride, d_counts);
    }
    return true;
  }

  const unsigned gy = static_cast<unsigned>(std::min(ng_max, 128));
  const dim3 grid(static_cast<unsigned>((M_max + 7) / 8), gy);
  if (wlay_i == static_cast<int>(Fp4WeightLayout::GgmlNvfp4)) {
    k_bw_m5_moe_fp4_up_sm120<Fp4WeightLayout::GgmlNvfp4><<<grid, 256, 0, s>>>(
        ng_max, K, M_max, ptr_up, starts, cell_row, exp_ff_opt, x_f32, h_out, h_stride, d_counts);
  } else if (wlay_i == static_cast<int>(Fp4WeightLayout::GgmlMxfp4)) {
    k_bw_m5_moe_fp4_up_sm120<Fp4WeightLayout::GgmlMxfp4><<<grid, 256, 0, s>>>(
        ng_max, K, M_max, ptr_up, starts, cell_row, exp_ff_opt, x_f32, h_out, h_stride, d_counts);
  } else {
    k_bw_m5_moe_fp4_up_sm120<Fp4WeightLayout::VxNvfp4><<<grid, 256, 0, s>>>(
        ng_max, K, M_max, ptr_up, starts, cell_row, exp_ff_opt, x_f32, h_out, h_stride, d_counts);
  }
  return true;
}

bool bw_m5_try_moe_down(uint32_t w_type, int ng_max, int K_max, int M, bool exact_mode, bool atomic_out,
                        const uint64_t* ptr_down, const int* starts,
                        const int* cell_row, const float* cell_w,
                        const int* exp_ff_opt, const float* h_f32, int h_stride, float* z_out,
                        cudaStream_t s, const int* d_counts, int R_hint, int n_cells_hint,
                        bool fuse_relu2, float clamp_c) {
  if (ng_max <= 0 || K_max <= 0 || (K_max & 63) != 0 || M <= 0) return false;
  static const int env_on = bw_env_int("VX_BW_M5_FP4", 1);
  if (env_on == 0) return false;
  const int wlay_i = m5_fp4_layout_of(w_type);
  const bool is_vtq = vx::quant::vtq::is_vtq(static_cast<int>(w_type));
  if (wlay_i < 0 && !is_vtq) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  const DeviceTraits dt = query_device_traits(dev, s);
  if (!is_blackwell_sm12x(dt.cc)) return false;

  auto pick_eb_splits = [&](unsigned gx, unsigned gy, int max_rows_hint, int bm_tile = 64) -> unsigned {
    if (d_counts != nullptr || max_rows_hint < bm_tile * 2) return 1u;
    const unsigned base_ctas = gx * gy;
    const unsigned target_ctas = static_cast<unsigned>(std::max(1, dt.sms)) * 3u;
    const unsigned max_tiles = static_cast<unsigned>(std::max(1, (max_rows_hint + bm_tile - 1) / bm_tile));
    unsigned need = (base_ctas < target_ctas) ? ((target_ctas + base_ctas - 1u) / std::max(1u, base_ctas)) : 1u;
    // Pack #5G: Prevent tail stragglers on skewed Flash-422B MoE routing (e.g. 1 hot expert with 10K cells
    // alongside 11 cold experts with 100 cells) by guaranteeing >= 4 z-splits whenever rows are large!
    if (max_rows_hint >= bm_tile * 8 && gy <= 32u) need = std::max(need, 4u);
    return std::clamp(std::min(need, max_tiles), 1u, 32u);
  };

  if (is_vtq) {
    if ((K_max & 127) != 0) return false;
    const unsigned gy = static_cast<unsigned>(std::min(ng_max, 128));
    if (!exact_mode && R_hint >= 32 && dt.has_fp4_tc) {
      const unsigned gx = static_cast<unsigned>((M + 63) / 64);
      const int max_r_dn = std::max(n_cells_hint, R_hint);
      const dim3 grid_l2(gx, gy, pick_eb_splits(gx, gy, max_r_dn, 128));
      const dim3 grid(gx, gy, pick_eb_splits(gx, gy, max_r_dn, 64));
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      const bool capturing = (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);
      if (!capturing && n_cells_hint > 0 && d_counts == nullptr) {
        auto& sc = bw_mxfp8_scratch(dev);
        std::lock_guard<std::mutex> lk(sc.mu);
        const size_t need_c = static_cast<size_t>(n_cells_hint) * static_cast<size_t>(K_max);
        const size_t need_s = static_cast<size_t>(n_cells_hint) * static_cast<size_t>(K_max >> 5);
        if (sc.ensure(need_c, need_s)) {
          const int64_t nblks = static_cast<int64_t>(n_cells_hint) * (K_max >> 7);
          const unsigned gq = static_cast<unsigned>(std::clamp<int64_t>((nblks + 7) / 8, 1, 65535));
          if (fuse_relu2) {
            k_bw_vtq_rot_quant_mxfp8_f32_relu2_sm120<<<gq, 256, 0, s>>>(
                h_f32, h_stride, n_cells_hint, K_max, clamp_c, sc.a_codes, sc.a_scales);
          } else {
            k_bw_vtq_rot_quant_mxfp8_f32_sm120<<<gq, 256, 0, s>>>(
                h_f32, h_stride, n_cells_hint, K_max, sc.a_codes, sc.a_scales);
          }
          // Pack #5F: For hot/dense uniform batches (avg >= 192 cells/exp, total <= 32 MiB L2-hot),
          // dequant VTQ experts ONCE into sc.b_codes and launch pure 2-stage cp.async 838 TFLOPS MXFP8 GEMM!
          static const int cached_on = bw_env_int("VX_BW_M5_MOE_CACHED", 1);
          const size_t slot_c = static_cast<size_t>(M) * static_cast<size_t>(K_max);
          const size_t slot_s = static_cast<size_t>(M) * static_cast<size_t>(K_max >> 5);
          if (cached_on != 0 && exp_ff_opt == nullptr &&
              ng_max >= 1 && ng_max <= 10 && n_cells_hint >= ng_max * 192 &&
              slot_c * static_cast<size_t>(ng_max) <= (32u * 1024u * 1024u) &&
              sc.ensure_b(slot_c * static_cast<size_t>(ng_max), slot_s * static_cast<size_t>(ng_max))) {
            const unsigned k_splits = (ng_max <= 2) ? static_cast<unsigned>(std::min(4, K_max >> 7)) : 1u;
            const dim3 g_dq(static_cast<unsigned>((M + 31) / 32), static_cast<unsigned>(ng_max), k_splits);
            bool dq_ok = true;
            switch (static_cast<int>(w_type)) {
#define XBW_M5_VDEQ_D(V)                                                                                               \
  case V:                                                                                                              \
    k_bw_m5_vtq_dequant_mxfp8_exp_batch_sm120<V><<<g_dq, 128, 0, s>>>(                                                 \
        ptr_down, ng_max, M, K_max, sc.b_codes, sc.b_scales, slot_c, slot_s);                                          \
    break;
              XBW_M5_VDEQ_D(vx::quant::vtq::kVTQ_T2)   XBW_M5_VDEQ_D(vx::quant::vtq::kVTQ_T2P5)
              XBW_M5_VDEQ_D(vx::quant::vtq::kVTQ_T3)   XBW_M5_VDEQ_D(vx::quant::vtq::kVTQ_T3P5)
              XBW_M5_VDEQ_D(vx::quant::vtq::kVTQ_T4)   XBW_M5_VDEQ_D(vx::quant::vtq::kVTQ_T5)
#undef XBW_M5_VDEQ_D
              default: dq_ok = false; break;
            }
            if (dq_ok) {
              constexpr size_t kSmem = 2u * (128u * 128u + 128u * 4u + 64u * 128u + 64u * 4u);
              if (atomic_out) {
                static std::atomic<bool> s_cached_dn_at_smem[64]{};
                if (!s_cached_dn_at_smem[dev].exchange(true, std::memory_order_relaxed)) {
                  (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(k_bw_m5_moe_mxfp8_cached_sm120<true, true>),
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
                  (void)cudaGetLastError();
                }
                k_bw_m5_moe_mxfp8_cached_sm120<true, true><<<grid_l2, 256, kSmem, s>>>(
                    ng_max, K_max, M, ptr_down, starts, cell_row, cell_w,
                    sc.a_codes, sc.a_scales, sc.b_codes, sc.b_scales, slot_c, slot_s, z_out, M);
              } else {
                static std::atomic<bool> s_cached_dn_na_smem[64]{};
                if (!s_cached_dn_na_smem[dev].exchange(true, std::memory_order_relaxed)) {
                  (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(k_bw_m5_moe_mxfp8_cached_sm120<true, false>),
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
                  (void)cudaGetLastError();
                }
                k_bw_m5_moe_mxfp8_cached_sm120<true, false><<<grid_l2, 256, kSmem, s>>>(
                    ng_max, K_max, M, ptr_down, starts, cell_row, cell_w,
                    sc.a_codes, sc.a_scales, sc.b_codes, sc.b_scales, slot_c, slot_s, z_out, M);
              }
              return true;
            }
          }
          switch (static_cast<int>(w_type)) {
#define XBW_M5_VTDL2(V)                                                                                                \
  case V:                                                                                                              \
    if (atomic_out) {                                                                                                  \
      k_bw_m5_moe_vtq_mxfp8_down_l2_sm120<V, true><<<grid_l2, 256, 0, s>>>(                                            \
          ng_max, K_max, M, ptr_down, starts, cell_row, cell_w, exp_ff_opt, sc.a_codes, sc.a_scales, z_out, d_counts); \
    } else {                                                                                                           \
      k_bw_m5_moe_vtq_mxfp8_down_l2_sm120<V, false><<<grid_l2, 256, 0, s>>>(                                           \
          ng_max, K_max, M, ptr_down, starts, cell_row, cell_w, exp_ff_opt, sc.a_codes, sc.a_scales, z_out, d_counts); \
    }                                                                                                                  \
    return true;
            XBW_M5_VTDL2(vx::quant::vtq::kVTQ_T2)   XBW_M5_VTDL2(vx::quant::vtq::kVTQ_T2P5)
            XBW_M5_VTDL2(vx::quant::vtq::kVTQ_T3)   XBW_M5_VTDL2(vx::quant::vtq::kVTQ_T3P5)
            XBW_M5_VTDL2(vx::quant::vtq::kVTQ_T4)   XBW_M5_VTDL2(vx::quant::vtq::kVTQ_T5)
#undef XBW_M5_VTDL2
            default: break;
          }
        }
      }
      if (fuse_relu2) return false;
      switch (static_cast<int>(w_type)) {
#define XBW_M5_VTD(V)                                                                                                  \
  case V:                                                                                                              \
    if (atomic_out) {                                                                                                  \
      k_bw_m5_moe_vtq_mxfp8_tc_sm120<V, true, true><<<grid, 256, 0, s>>>(                                              \
          ng_max, K_max, M, ptr_down, starts, cell_row, cell_w, exp_ff_opt, h_f32, h_stride, z_out, M, d_counts);      \
    } else {                                                                                                           \
      k_bw_m5_moe_vtq_mxfp8_tc_sm120<V, true, false><<<grid, 256, 0, s>>>(                                             \
          ng_max, K_max, M, ptr_down, starts, cell_row, cell_w, exp_ff_opt, h_f32, h_stride, z_out, M, d_counts);      \
    }                                                                                                                  \
    return true;
        XBW_M5_VTD(vx::quant::vtq::kVTQ_T2)   XBW_M5_VTD(vx::quant::vtq::kVTQ_T2P5)
        XBW_M5_VTD(vx::quant::vtq::kVTQ_T3)   XBW_M5_VTD(vx::quant::vtq::kVTQ_T3P5)
        XBW_M5_VTD(vx::quant::vtq::kVTQ_T4)   XBW_M5_VTD(vx::quant::vtq::kVTQ_T5)
#undef XBW_M5_VTD
        default: return false;
      }
    }
    if (fuse_relu2) return false;
    const dim3 grid(static_cast<unsigned>((M + 7) / 8), gy);
    const bool single_tok = (R_hint <= 1);
    switch (static_cast<int>(w_type)) {
#define XBW_M5_VDD(V)                                                                                                  \
  case V:                                                                                                              \
    if (atomic_out) {                                                                                                  \
      if (single_tok)                                                                                                  \
        k_bw_m5_moe_vtq_decode_sm120<V, true, true, true><<<grid, 128, 0, s>>>(                                        \
            ng_max, K_max, M, ptr_down, starts, cell_row, cell_w, exp_ff_opt, h_f32, h_stride, z_out, M, d_counts);    \
      else                                                                                                             \
        k_bw_m5_moe_vtq_decode_sm120<V, true, true, false><<<grid, 128, 0, s>>>(                                       \
            ng_max, K_max, M, ptr_down, starts, cell_row, cell_w, exp_ff_opt, h_f32, h_stride, z_out, M, d_counts);    \
    } else {                                                                                                           \
      if (single_tok)                                                                                                  \
        k_bw_m5_moe_vtq_decode_sm120<V, true, false, true><<<grid, 128, 0, s>>>(                                       \
            ng_max, K_max, M, ptr_down, starts, cell_row, cell_w, exp_ff_opt, h_f32, h_stride, z_out, M, d_counts);    \
      else                                                                                                             \
        k_bw_m5_moe_vtq_decode_sm120<V, true, false, false><<<grid, 128, 0, s>>>(                                      \
            ng_max, K_max, M, ptr_down, starts, cell_row, cell_w, exp_ff_opt, h_f32, h_stride, z_out, M, d_counts);    \
    }                                                                                                                  \
    return true;
      XBW_M5_VDD(vx::quant::vtq::kVTQ_T2)   XBW_M5_VDD(vx::quant::vtq::kVTQ_T2P5)
      XBW_M5_VDD(vx::quant::vtq::kVTQ_T3)   XBW_M5_VDD(vx::quant::vtq::kVTQ_T3P5)
      XBW_M5_VDD(vx::quant::vtq::kVTQ_T4)   XBW_M5_VDD(vx::quant::vtq::kVTQ_T5)
#undef XBW_M5_VDD
      default: return false;
    }
  }

  // Exact mode (`--mode exact` / kcheck exact-vs-CPU) needs FP32 accumulation (default mode uses FP16x2 fast path).
  if (exact_mode) {
    if (fuse_relu2) return false;
    if (exp_ff_opt != nullptr && wlay_i == static_cast<int>(Fp4WeightLayout::GgmlMxfp4)) {
      const unsigned gy = static_cast<unsigned>(std::min(ng_max, 128));
      const dim3 grid(static_cast<unsigned>((M + 7) / 8), gy);
      if (atomic_out) {
        k_bw_m5_moe_mxfp4_exact_sm120<true, true><<<grid, 256, 0, s>>>(
            ng_max, K_max, M, ptr_down, starts, cell_row, cell_w, exp_ff_opt, h_f32, h_stride, z_out, M, d_counts);
      } else {
        k_bw_m5_moe_mxfp4_exact_sm120<true, false><<<grid, 256, 0, s>>>(
            ng_max, K_max, M, ptr_down, starts, cell_row, cell_w, exp_ff_opt, h_f32, h_stride, z_out, M, d_counts);
      }
      return true;
    }
    return false;
  }

  // Prefill (R_hint >= 32, !exact_mode, K_max % 64 == 0): 5th-gen mma.m16n8k64 Tensor Core MoE Down!
  // Pack #5F-Mxfp4Relu2: Fuses clamped_relu2 + ragged-aware SplitHalf32 MXFP4 quant + 4B-aligned sc_stride (pad64 safe!).
  if (!exact_mode && R_hint >= 32 && (K_max & 63) == 0 && dt.has_fp4_tc) {
    const unsigned gx = static_cast<unsigned>((M + 63) / 64);
    const unsigned gy = static_cast<unsigned>(std::min(ng_max, 128));
    const dim3 grid(gx, gy, pick_eb_splits(gx, gy, std::max(n_cells_hint, R_hint)));
    if (wlay_i == static_cast<int>(Fp4WeightLayout::GgmlMxfp4)) {
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      const bool capturing = (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);
      if (!capturing && n_cells_hint > 0 && d_counts == nullptr) {
        auto& sc = bw_fp4_scratch(dev);
        std::lock_guard<std::mutex> lk(sc.mu);
        const int sc_stride = ((K_max >> 5) + 3) & ~3;  // 4-byte aligned for cp.async.ca.4B even when K_max % 128 == 64!
        const size_t need_c = static_cast<size_t>(n_cells_hint) * static_cast<size_t>(K_max >> 1);
        const size_t need_s = static_cast<size_t>(n_cells_hint) * static_cast<size_t>(sc_stride);
        if (sc.ensure(need_c, need_s, false)) {
          if (exp_ff_opt != nullptr) {
            const unsigned qy = static_cast<unsigned>(std::min(ng_max, 128));
            const unsigned target_ctas = static_cast<unsigned>(std::max(1, dt.sms)) * 4u;
            const int64_t max_blks = static_cast<int64_t>(n_cells_hint) * (K_max >> 5);
            const unsigned max_qx = static_cast<unsigned>(std::clamp<int64_t>((max_blks + 31) / 32, 1, 65535));
            const unsigned qx = std::clamp<unsigned>((target_ctas + qy - 1u) / qy, 1u, max_qx);
            const dim3 gq(qx, qy);
            if (fuse_relu2) {
              k_bw_m5_quant_act_mxfp4_ragged_sm120<true><<<gq, 256, 0, s>>>(
                  ng_max, K_max, starts, exp_ff_opt, h_f32, h_stride, clamp_c, sc.a1_codes, sc.a1_scales, sc_stride);
            } else {
              k_bw_m5_quant_act_mxfp4_ragged_sm120<false><<<gq, 256, 0, s>>>(
                  ng_max, K_max, starts, exp_ff_opt, h_f32, h_stride, 0.0f, sc.a1_codes, sc.a1_scales, sc_stride);
            }
          } else {
            const int64_t nblks = static_cast<int64_t>(n_cells_hint) * (K_max >> 5);
            const unsigned gq = static_cast<unsigned>(std::clamp<int64_t>((nblks + 31) / 32, 1, 65535));
            if (fuse_relu2) {
              k_bw_m5_quant_act_mxfp4_uniform_sm120<true><<<gq, 256, 0, s>>>(
                  h_f32, h_stride, n_cells_hint, K_max, clamp_c, sc.a1_codes, sc.a1_scales, sc_stride);
            } else {
              k_bw_m5_quant_act_mxfp4_uniform_sm120<false><<<gq, 256, 0, s>>>(
                  h_f32, h_stride, n_cells_hint, K_max, 0.0f, sc.a1_codes, sc.a1_scales, sc_stride);
            }
          }
          sc.invalidate();
          if (atomic_out) {
            k_bw_m5_moe_mxfp4_down_l2_sm120<true><<<grid, 256, 0, s>>>(
                ng_max, K_max, M, ptr_down, starts, cell_row, cell_w, exp_ff_opt,
                sc.a1_codes, sc.a1_scales, sc_stride, z_out, d_counts);
          } else {
            k_bw_m5_moe_mxfp4_down_l2_sm120<false><<<grid, 256, 0, s>>>(
                ng_max, K_max, M, ptr_down, starts, cell_row, cell_w, exp_ff_opt,
                sc.a1_codes, sc.a1_scales, sc_stride, z_out, d_counts);
          }
          return true;
        }
      }
    }
    if (fuse_relu2) return false;
#define XBW_M5_TC_DN(WLAY)                                                                                        \
  if (atomic_out) {                                                                                               \
    k_bw_m5_moe_fp4_tc_sm120<WLAY, true, true><<<grid, 128, 0, s>>>(                                              \
        ng_max, K_max, M, ptr_down, starts, cell_row, cell_w, exp_ff_opt, h_f32, h_stride, z_out, M, d_counts);   \
  } else {                                                                                                        \
    k_bw_m5_moe_fp4_tc_sm120<WLAY, true, false><<<grid, 128, 0, s>>>(                                             \
        ng_max, K_max, M, ptr_down, starts, cell_row, cell_w, exp_ff_opt, h_f32, h_stride, z_out, M, d_counts);   \
  }
    if (wlay_i == static_cast<int>(Fp4WeightLayout::GgmlNvfp4)) { XBW_M5_TC_DN(Fp4WeightLayout::GgmlNvfp4); }
    else if (wlay_i == static_cast<int>(Fp4WeightLayout::GgmlMxfp4)) { XBW_M5_TC_DN(Fp4WeightLayout::GgmlMxfp4); }
    else { XBW_M5_TC_DN(Fp4WeightLayout::VxNvfp4); }
#undef XBW_M5_TC_DN
    return true;
  }

  if (fuse_relu2) return false;

  const unsigned gy = static_cast<unsigned>(std::min(ng_max, 128));
  const dim3 grid(static_cast<unsigned>((M + 7) / 8), gy);
#define XBW_M5_DN(WLAY)                                                                                           \
  if (atomic_out) {                                                                                               \
    k_bw_m5_moe_fp4_down_sm120<WLAY, true><<<grid, 256, 0, s>>>(                                                  \
        ng_max, K_max, M, ptr_down, starts, cell_row, cell_w, exp_ff_opt, h_f32, h_stride, z_out, d_counts);      \
  } else {                                                                                                        \
    k_bw_m5_moe_fp4_down_sm120<WLAY, false><<<grid, 256, 0, s>>>(                                                 \
        ng_max, K_max, M, ptr_down, starts, cell_row, cell_w, exp_ff_opt, h_f32, h_stride, z_out, d_counts);      \
  }
  if (wlay_i == static_cast<int>(Fp4WeightLayout::GgmlNvfp4)) { XBW_M5_DN(Fp4WeightLayout::GgmlNvfp4); }
  else if (wlay_i == static_cast<int>(Fp4WeightLayout::GgmlMxfp4)) { XBW_M5_DN(Fp4WeightLayout::GgmlMxfp4); }
  else { XBW_M5_DN(Fp4WeightLayout::VxNvfp4); }
#undef XBW_M5_DN
  return true;
}

void bw_m5_prequant_moe_up_x(uint32_t w_type, const float* x_f32, int R, int K, cudaStream_t s) {
  if (!x_f32 || R < 32 || K <= 0 || (K & 127) != 0) return;
  static const int env_on = bw_env_int("VX_BW_M5_FP4", 1);
  if (env_on == 0) return;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
  const DeviceTraits dt = query_device_traits(dev, s);
  if (!is_blackwell_sm12x(dt.cc) || !dt.has_fp4_tc) return;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return;

  if (vx::quant::vtq::is_vtq(static_cast<int>(w_type))) {
    auto& sc = bw_mxfp8_scratch(dev);
    std::lock_guard<std::mutex> lk(sc.mu);
    const size_t need_c = static_cast<size_t>(R) * static_cast<size_t>(K);
    const size_t need_s = static_cast<size_t>(R) * static_cast<size_t>(K >> 5);
    if (sc.ensure_up(need_c, need_s)) {
      const int64_t nblks = static_cast<int64_t>(R) * (K >> 7);
      const unsigned gq = static_cast<unsigned>(std::clamp<int64_t>((nblks + 7) / 8, 1, 65535));
      k_bw_vtq_rot_quant_mxfp8_f32_sm120<<<gq, 256, 0, s>>>(x_f32, K, R, K, sc.up_codes, sc.up_scales);
      sc.up_src = x_f32;
      sc.up_R = R;
      sc.up_K = K;
      sc.up_wtype = w_type;
    } else {
      sc.clear_up();
    }
    return;
  }

  if (w_type == static_cast<uint32_t>(vx::GgmlType::MXFP4)) {
    auto& sc = bw_fp4_scratch(dev);
    std::lock_guard<std::mutex> lk(sc.mu);
    const size_t need_c = static_cast<size_t>(R) * static_cast<size_t>(K >> 1);
    const size_t need_s = static_cast<size_t>(R) * static_cast<size_t>(K >> 5);
    if (sc.ensure_up(need_c, need_s)) {
      const int64_t nblks = static_cast<int64_t>(R) * (K >> 5);
      const unsigned gq = static_cast<unsigned>(std::clamp<int64_t>((nblks + 31) / 32, 1, 65535));
      k_bw_quant_act_mxfp4<float, Fp4ActOrder::SplitHalf32, false><<<gq, 256, 0, s>>>(
          x_f32, K, R, K, sc.up_codes, sc.up_scales, nullptr, nullptr);
      sc.up_src = x_f32;
      sc.up_R = R;
      sc.up_K = K;
      sc.up_wtype = w_type;
    } else {
      sc.clear_up();
    }
  }
}

void bw_m5_clear_moe_up_x() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
  {
    auto& sc = bw_mxfp8_scratch(dev);
    std::lock_guard<std::mutex> lk(sc.mu);
    sc.clear_up();
  }
  {
    auto& sc = bw_fp4_scratch(dev);
    std::lock_guard<std::mutex> lk(sc.mu);
    sc.clear_up();
  }
}

// =================================================================================================
// Pack #5J-A / #5J-B: Fast Blackwell On-GPU MXFP4 <-> Neuron-Major Transpose & VTQ + Q2opt Converter
// =================================================================================================
namespace {

__device__ __forceinline__ float bw_ue8m0_full(uint8_t e) {
  return (e == 0u || e == 0xFFu) ? 0.0f : __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Pack #5K-Live (Zero-Stack PTX sm_120a): 4 warps/CTA = 4 independent 32x32 MXFP4 tiles per CTA.
// Uses 1-cycle hardware `cvt.rn.f16x2.e2m1x2` + `cvt.rn.satfinite.e2m1x2.f32` (0B stack, 28 regs, 4x faster!).
__global__ void __launch_bounds__(128)
k_bw_m5_mxfp4_transpose_nm_sm120(const uint8_t* __restrict__ src, int rows, int cols,
                                 uint8_t* __restrict__ dst, float* __restrict__ out_col_ss) {
  const int nb_c = cols >> 5;
  const int nb_r = rows >> 5;
  const int64_t total_tiles = static_cast<int64_t>(nb_r) * nb_c;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t tile = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  if (tile >= total_tiles) return;

  const int r_blk = static_cast<int>(tile / nb_c);
  const int c_blk = static_cast<int>(tile - static_cast<int64_t>(r_blk) * nb_c);

  __shared__ float sm[4][32][33];
  __shared__ uint8_t sm_out[4][32][20];

  const int64_t src_row_stride = static_cast<int64_t>(nb_c) * 17;
  const uint8_t* src_tile_base = src + (static_cast<int64_t>(r_blk) * 32 * nb_c + c_blk) * 17;
#pragma unroll 4
  for (int rr = 0; rr < 32; ++rr) {
    const uint8_t* bp = src_tile_base + static_cast<int64_t>(rr) * src_row_stride;
    const uint32_t b = (lane < 17) ? static_cast<uint32_t>(__ldg(bp + lane)) : 0u;
    const uint32_t e = __shfl_sync(0xFFFFFFFFu, b, 0);
    const uint32_t q = __shfl_sync(0xFFFFFFFFu, b, 1 + (lane & 15));
    if (lane < 16) {
      const float sc = bw_ue8m0_full(static_cast<uint8_t>(e));
      const float2 f2 = __half22float2(fp4x2_to_half2_dev(static_cast<uint8_t>(q)));
      sm[warp][rr][lane]      = f2.x * sc;
      sm[warp][rr][lane + 16] = f2.y * sc;
    }
  }
  __syncwarp();

  float amax = 0.0f;
  float ss = 0.0f;
#pragma unroll 8
  for (int k = 0; k < 32; ++k) {
    const float v = sm[warp][k][lane];
    const float av = fabsf(v);
    if (av > amax) amax = av;
    if (out_col_ss) ss = fmaf(v, v, ss);
  }

  if (out_col_ss) {
    const int c = c_blk * 32 + lane;
    atomicAdd(out_col_ss + c, ss);
  }

  uint8_t e = 0u;
  float inv_sc = 0.0f;
  ue8m0_scale_from_amax<6>(amax, e, inv_sc);
  sm_out[warp][lane][0] = e;
  if (e == 0u) {
#pragma unroll
    for (int j = 0; j < 16; ++j) sm_out[warp][lane][1 + j] = 0u;
  } else {
#pragma unroll 8
    for (int j = 0; j < 16; ++j) {
      sm_out[warp][lane][1 + j] =
          vx::gpu::cvt_f32x2_to_e2m1x2_u8(sm[warp][j][lane] * inv_sc, sm[warp][j + 16][lane] * inv_sc);
    }
  }
  __syncwarp();

  const int64_t dst_row_stride = static_cast<int64_t>(nb_r) * 17;
  uint8_t* dst_tile_base = dst + (static_cast<int64_t>(c_blk) * 32 * nb_r + r_blk) * 17;
#pragma unroll 4
  for (int cc = 0; cc < 32; ++cc) {
    if (lane < 17) {
      dst_tile_base[static_cast<int64_t>(cc) * dst_row_stride + lane] = sm_out[warp][cc][lane];
    }
  }
}

// 4x4 Macro-Tile (128x128) Zero-Stack PTX MXFP4 Transpose with 100% Coalesced 68B (17 x uint32_t) Stores!
// Measured 4.9x faster than scalar-LUT kernel on RTX 5090 (25.8 us vs 125.6 us for 4096x1536).
// Requires (rows & 127) == 0 && (cols & 127) == 0 && ((uintptr_t)dst & 3) == 0.
__global__ void __launch_bounds__(128)
k_bw_m5_mxfp4_transpose_nm_vec68_sm120(const uint8_t* __restrict__ src, int rows, int cols,
                                       uint8_t* __restrict__ dst, float* __restrict__ out_col_ss) {
  const int nb_c = cols >> 5;
  const int nb_r = rows >> 5;
  const int ncb4 = nb_c >> 2;
  const int nrb4 = nb_r >> 2;
  const int bid = static_cast<int>(blockIdx.x);
  const int cb4 = bid % ncb4;
  const int rb4 = bid / ncb4;
  if (rb4 >= nrb4) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ float sm[4][32][33];
  __shared__ uint8_t sm_out[32][68];

  const int64_t src_row_stride = static_cast<int64_t>(nb_c) * 17;
  const int64_t dst_row_stride = static_cast<int64_t>(nb_r) * 17;

  for (int ci = 0; ci < 4; ++ci) {
    const int c_blk = cb4 * 4 + ci;
    const int r_blk = rb4 * 4 + warp;
    const uint8_t* src_tile_base = src + (static_cast<int64_t>(r_blk) * 32 * nb_c + c_blk) * 17;
#pragma unroll 4
    for (int rr = 0; rr < 32; ++rr) {
      const uint8_t* bp = src_tile_base + static_cast<int64_t>(rr) * src_row_stride;
      const uint32_t b = (lane < 17) ? static_cast<uint32_t>(__ldg(bp + lane)) : 0u;
      const uint32_t e = __shfl_sync(0xFFFFFFFFu, b, 0);
      const uint32_t q = __shfl_sync(0xFFFFFFFFu, b, 1 + (lane & 15));
      if (lane < 16) {
        const float sc = bw_ue8m0_full(static_cast<uint8_t>(e));
        const float2 f2 = __half22float2(fp4x2_to_half2_dev(static_cast<uint8_t>(q)));
        sm[warp][rr][lane]      = f2.x * sc;
        sm[warp][rr][lane + 16] = f2.y * sc;
      }
    }
    __syncwarp();

    float amax = 0.0f;
    float ss = 0.0f;
#pragma unroll 8
    for (int k = 0; k < 32; ++k) {
      const float v = sm[warp][k][lane];
      const float av = fabsf(v);
      if (av > amax) amax = av;
      if (out_col_ss) ss = fmaf(v, v, ss);
    }
    if (out_col_ss) {
      atomicAdd(out_col_ss + (c_blk * 32 + lane), ss);
    }

    uint8_t e = 0u;
    float inv_sc = 0.0f;
    ue8m0_scale_from_amax<6>(amax, e, inv_sc);
    uint8_t* dst_s = sm_out[lane] + warp * 17;
    dst_s[0] = e;
    if (e == 0u) {
#pragma unroll
      for (int j = 0; j < 16; ++j) dst_s[1 + j] = 0u;
    } else {
#pragma unroll 8
      for (int j = 0; j < 16; ++j) {
        dst_s[1 + j] =
            vx::gpu::cvt_f32x2_to_e2m1x2_u8(sm[warp][j][lane] * inv_sc, sm[warp][j + 16][lane] * inv_sc);
      }
    }
    __syncthreads();

    uint8_t* dst_base = dst + (static_cast<int64_t>(c_blk) * 32 * nb_r + rb4 * 4) * 17;
    for (int idx = tid; idx < 32 * 17; idx += 128) {
      const int cc = idx / 17;
      const int w = idx - cc * 17;
      reinterpret_cast<uint32_t*>(dst_base + static_cast<int64_t>(cc) * dst_row_stride)[w] =
          reinterpret_cast<const uint32_t*>(sm_out[cc])[w];
    }
    __syncthreads();
  }
}

// Clean-Room Direct Neuron-Major MXFP4 [eff_ff, D_lat] GPU Down Projection with Fused ReLU^2 + Warp-Ballot ZeroSkip!
// 1-cycle PTX `cvt.rn.f16x2.e2m1x2` (0B stack spill!), only used for R_hint <= 4 (small cell count!).
template <bool FUSE_RELU2>
__global__ void __launch_bounds__(128, 6)
k_bw_m5_moe_mxfp4_nm_down_sm120(
    int ng_max, int K_max, int M,
    const uint64_t* __restrict__ ptr_down_nm, const int* __restrict__ starts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const int* __restrict__ exp_ff_opt, const float* __restrict__ h_f32, int h_stride,
    float* __restrict__ z_out, float clamp_c) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int blk_d = static_cast<int>(blockIdx.x) * 4 + warp;
  const int d = blk_d * 32 + lane;
  if (d >= M) return;

  const int nb_d = M >> 5;
  const int64_t row_bytes = static_cast<int64_t>(nb_d) * 17;

  for (int g = static_cast<int>(blockIdx.y); g < ng_max; g += static_cast<int>(gridDim.y)) {
    const int c0 = starts[g];
    const int c1 = starts[g + 1];
    if (c1 <= c0) continue;
    const int eff_k = exp_ff_opt ? exp_ff_opt[g] : K_max;
    if (eff_k <= 0) continue;
    const uint8_t* W_nm = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptr_down_nm[g]));
    if (!W_nm) continue;
    const uint8_t* W_col = W_nm + static_cast<int64_t>(blk_d) * 17;

    for (int c = c0; c < c1; ++c) {
      const float* hc = h_f32 + static_cast<int64_t>(c) * h_stride;
      const float cw = cell_w[c];
      const int row = cell_row[c];
      float acc = 0.0f;

      for (int j0 = 0; j0 < eff_k; j0 += 32) {
        const float h_raw = (j0 + lane < eff_k) ? __ldg(hc + j0 + lane) : 0.0f;
        const float h = FUSE_RELU2 ? bw_m5_clamped_relu2(h_raw, clamp_c) : h_raw;
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, h > 0.0f);
        while (mask != 0u) {
          const int bit = __ffs(static_cast<int>(mask)) - 1;
          mask &= (mask - 1u);
          const float hw = __shfl_sync(0xFFFFFFFFu, h, bit) * cw;
          const uint8_t* bp = W_col + static_cast<int64_t>(j0 + bit) * row_bytes;
          const uint32_t b = (lane < 17) ? static_cast<uint32_t>(__ldg(bp + lane)) : 0u;
          const uint32_t e = __shfl_sync(0xFFFFFFFFu, b, 0);
          const float hsc = hw * bw_ue8m0_full(static_cast<uint8_t>(e));
          const uint32_t q = __shfl_sync(0xFFFFFFFFu, b, 1 + (lane & 15));
          const float2 f2 = __half22float2(fp4x2_to_half2_dev(static_cast<uint8_t>(q)));
          const float wv = (lane < 16) ? f2.x : f2.y;
          acc = fmaf(wv, hsc, acc);
        }
      }
      if (acc != 0.0f) {
        atomicAdd(z_out + static_cast<int64_t>(row) * M + d, acc);
      }
    }
  }
}

__device__ __forceinline__ uint16_t bw_f32_to_f16_subnormal_safe(float v) {
  if (isnan(v) || v == 0.0f) return 0u;
  constexpr float kF16MinSubnormal = 5.9604644775390625e-8f;
  if (fabsf(v) < kF16MinSubnormal) v = copysignf(kF16MinSubnormal, v);
  if (fabsf(v) > 65504.0f) v = copysignf(65504.0f, v);
  const __half h = __float2half_rn(v);
  return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ void bw_rot128_2x64_inv_in_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
  const int sub16 = lane & 15;
  const float a0 = __fadd_rn(v0, v1), a1 = __fsub_rn(v0, v1);
  const float a2 = __fadd_rn(v2, v3), a3 = __fsub_rn(v2, v3);
  v0 = __fadd_rn(a0, a2);
  v1 = __fadd_rn(a1, a3);
  v2 = __fsub_rn(a0, a2);
  v3 = __fsub_rn(a1, a3);
#pragma unroll
  for (int mask = 1; mask <= 8; mask <<= 1) {
    const bool hi = (sub16 & mask) != 0;
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
    v0 = hi ? __fsub_rn(p0, v0) : __fadd_rn(v0, p0);
    v1 = hi ? __fsub_rn(p1, v1) : __fadd_rn(v1, p1);
    v2 = hi ? __fsub_rn(p2, v2) : __fadd_rn(v2, p2);
    v3 = hi ? __fsub_rn(p3, v3) : __fadd_rn(v3, p3);
  }
  v0 *= vx::quant::vtq::kInvSqrt64;
  v1 *= vx::quant::vtq::kInvSqrt64;
  v2 *= vx::quant::vtq::kInvSqrt64;
  v3 *= vx::quant::vtq::kInvSqrt64;
  const uint32_t sm = (vx::quant::vtq::sign64_word(sub16 >> 3) >> ((sub16 & 7) * 4)) & 0xFu;
  if (sm & 1u) v0 = -v0;
  if (sm & 2u) v1 = -v1;
  if (sm & 4u) v2 = -v2;
  if (sm & 8u) v3 = -v3;
}

// Step 1 of Pack #5J-B converter: dequant GGUF MXFP4 (17B/32) -> w_f32 [n_blocks*128] + R_64 w_rot [n_blocks*128]
__global__ void __launch_bounds__(256)
k_bw_m5_mxfp4_to_f32_rot128(const uint8_t* __restrict__ src_mxfp4, float* __restrict__ w_f32,
                            float* __restrict__ w_rot, int64_t n_blocks) {
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (blk >= n_blocks) return;
  const int lane = threadIdx.x & 31;
  const int qb = lane >> 3;        // 0..3 MXFP4 sub-block inside 128 elems
  const int qoff = (lane & 7) * 4; // 0,4,8,12,16,20,24,28 inside 32 elems
  const uint8_t* bp = src_mxfp4 + (blk * 4 + qb) * 17;
  const float sc = bw_ue8m0_full(__ldg(bp));
  float v[4];
  if (qoff < 16) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = __half22float2(fp4x2_to_half2_dev(__ldg(bp + 1 + qoff + i))).x * sc;
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = __half22float2(fp4x2_to_half2_dev(__ldg(bp + 1 + (qoff - 16) + i))).y * sc;
    }
  }
  float* df = w_f32 + blk * 128 + lane * 4;
  df[0] = v[0]; df[1] = v[1]; df[2] = v[2]; df[3] = v[3];
  vx::quant::vtq::rot128_2x64_in_reg(v[0], v[1], v[2], v[3], lane);
  float* dr = w_rot + blk * 128 + lane * 4;
  dr[0] = v[0]; dr[1] = v[1]; dr[2] = v[2]; dr[3] = v[3];
}

__constant__ uint8_t c_bw_vtq_b2[8][4] = {
    {0x46, 0x6C, 0x87, 0xA4}, {0x5C, 0x79, 0x94, 0xBA}, {0x3F, 0x69, 0x87, 0xA9}, {0x57, 0x79, 0x97, 0xC1},
    {0x37, 0x66, 0x88, 0xAE}, {0x52, 0x78, 0x9A, 0xC9}, {0x2F, 0x63, 0x89, 0xB3}, {0x4D, 0x77, 0x9D, 0xD1},
};
__constant__ uint8_t c_bw_vtq_b3[8][8] = {
    {0x35, 0x53, 0x66, 0x75, 0x84, 0x92, 0xA3, 0xB9}, {0x47, 0x5D, 0x6E, 0x7C, 0x8B, 0x9A, 0xAD, 0xCB},
    {0x2D, 0x4E, 0x63, 0x74, 0x84, 0x94, 0xA7, 0xC0}, {0x40, 0x59, 0x6C, 0x7C, 0x8C, 0x9D, 0xB2, 0xD3},
    {0x24, 0x49, 0x60, 0x73, 0x84, 0x97, 0xAB, 0xC6}, {0x3A, 0x55, 0x69, 0x7C, 0x8D, 0xA0, 0xB7, 0xDC},
    {0x1A, 0x43, 0x5C, 0x71, 0x85, 0x99, 0xAF, 0xCE}, {0x32, 0x51, 0x67, 0x7B, 0x8F, 0xA4, 0xBD, 0xE6},
};

template <int B>
__device__ __forceinline__ float bw_vtq_level(int bank, int idx) {
  const uint8_t m = (B == 2) ? c_bw_vtq_b2[bank & 7][idx & 3] : c_bw_vtq_b3[bank & 7][idx & 7];
  return 0.5f * static_cast<float>(static_cast<int>(m) - 128);
}

template <int B>
__device__ __forceinline__ void bw_vtq_best_eo(float x, int bank, uint8_t& ie, float& de, uint8_t& io, float& od) {
  constexpr int HALF_M = 1 << (B - 1);
  const float t2m = 4.0f * x + 256.0f;
  const uint8_t* row = (B == 2) ? c_bw_vtq_b2[bank & 7] : c_bw_vtq_b3[bank & 7];
  int ke = 0, ko = 0;
#pragma unroll
  for (int step = HALF_M >> 1; step > 0; step >>= 1) {
    const int ce = ke + step;
    if (t2m > static_cast<float>(static_cast<int>(row[2 * (ce - 1)]) + static_cast<int>(row[2 * ce]))) ke = ce;
    const int co = ko + step;
    if (t2m > static_cast<float>(static_cast<int>(row[2 * (co - 1) + 1]) + static_cast<int>(row[2 * co + 1]))) ko = co;
  }
  ie = static_cast<uint8_t>(2 * ke);
  io = static_cast<uint8_t>(2 * ko + 1);
  const float ve = 0.5f * static_cast<float>(static_cast<int>(row[ie]) - 128);
  const float vo = 0.5f * static_cast<float>(static_cast<int>(row[io]) - 128);
  de = (x - ve) * (x - ve);
  od = (x - vo) * (x - vo);
}

template <int B_HI, int B_LO>
__device__ __forceinline__ void bw_vtq_solve_step(const float (&x)[8], int bank, float (&out_err)[4], uint8_t (&out_u)[4][8]) {
  uint8_t ie[8], io[8];
  float de[8], od[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) bw_vtq_best_eo<B_HI>(x[i], bank, ie[i], de[i], io[i], od[i]);
#pragma unroll
  for (int i = 4; i < 8; ++i) bw_vtq_best_eo<B_LO>(x[i], bank, ie[i], de[i], io[i], od[i]);
  uint8_t u_tb[6], u_ta[6];
  float tail_sum = 0.0f;
  int tail_par = 0;
  float min_pen = 1e30f;
  int fix_col = 0;
#pragma unroll
  for (int t = 0; t < 6; ++t) {
    const int i = t + 2;
    const bool pick_o = od[i] < de[i];
    u_tb[t] = pick_o ? io[i] : ie[i];
    u_ta[t] = pick_o ? ie[i] : io[i];
    const float db = pick_o ? od[i] : de[i];
    const float da = pick_o ? de[i] : od[i];
    tail_sum += db;
    tail_par ^= static_cast<int>(u_tb[t] & 1u);
    const float pen = da - db;
    if (pen < min_pen) { min_pen = pen; fix_col = t; }
  }
#pragma unroll
  for (int os = 0; os < 4; ++os) {
    const int p0 = os & 1, p1 = (os >> 1) & 1;
    out_u[os][0] = p0 ? io[0] : ie[0];
    out_u[os][1] = p1 ? io[1] : ie[1];
    const float d01 = (p0 ? od[0] : de[0]) + (p1 ? od[1] : de[1]);
    const bool mismatch = (tail_par != (p0 ^ p1));
    out_err[os] = d01 + tail_sum + (mismatch ? min_pen : 0.0f);
#pragma unroll
    for (int t = 0; t < 6; ++t) out_u[os][t + 2] = (mismatch && t == fix_col) ? u_ta[t] : u_tb[t];
  }
}

template <int B_HI, int B_LO>
__device__ __forceinline__ void bw_vtq_viterbi32(
    const float (&raw_x)[4][8], float inv_d, uint8_t (&best_c)[4], uint8_t (&best_u)[4][8], float (&best_y)[4][8]) {
  float dp[4] = {0.0f, 1e30f, 1e30f, 1e30f};
  uint8_t bp_prev[4][4] = {};
  uint8_t bp_c[4][4] = {};
  uint8_t bp_u[4][4][8] = {};
  for (int st = 0; st < 4; ++st) {
    float xs[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) xs[i] = raw_x[st][i] * inv_d;
    float next_dp[4] = {1e30f, 1e30f, 1e30f, 1e30f};
    for (int s = 0; s < 4; ++s) {
      if (dp[s] >= 1e29f) continue;
      float e0[4], e1[4];
      uint8_t u0[4][8], u1[4][8];
      bw_vtq_solve_step<B_HI, B_LO>(xs, 2 * s + 0, e0, u0);
      bw_vtq_solve_step<B_HI, B_LO>(xs, 2 * s + 1, e1, u1);
#pragma unroll
      for (int os = 0; os < 4; ++os) {
        const bool win1 = e1[os] < e0[os];
        const float cand = dp[s] + (win1 ? e1[os] : e0[os]);
        if (cand < next_dp[os]) {
          next_dp[os] = cand;
          bp_prev[st][os] = static_cast<uint8_t>(s);
          bp_c[st][os] = win1 ? 1u : 0u;
#pragma unroll
          for (int i = 0; i < 8; ++i) bp_u[st][os][i] = win1 ? u1[os][i] : u0[os][i];
        }
      }
    }
#pragma unroll
    for (int os = 0; os < 4; ++os) dp[os] = next_dp[os];
  }
  int cur_s = 0;
  float best_final = dp[0];
  for (int s = 1; s < 4; ++s) { if (dp[s] < best_final) { best_final = dp[s]; cur_s = s; } }
  for (int st = 3; st >= 0; --st) {
    best_c[st] = bp_c[st][cur_s];
#pragma unroll
    for (int i = 0; i < 8; ++i) best_u[st][i] = bp_u[st][cur_s][i];
    cur_s = bp_prev[st][cur_s] & 3u;
  }
  int st_fwd = 0;
  for (int st = 0; st < 4; ++st) {
    const int bank = (st_fwd << 1) | static_cast<int>(best_c[st]);
#pragma unroll
    for (int i = 0; i < 4; ++i) best_y[st][i] = bw_vtq_level<B_HI>(bank, best_u[st][i]);
#pragma unroll
    for (int i = 4; i < 8; ++i) best_y[st][i] = bw_vtq_level<B_LO>(bank, best_u[st][i]);
    st_fwd = static_cast<int>((best_u[st][0] & 1u) | ((best_u[st][1] & 1u) << 1));
  }
}

// Step 2 of Pack #5J-B converter: encode VTQ_T2 / VTQ_T2P5 & write reconstructed rotated weights back in-place to w_rot!
template <int TYPE>
__global__ void __launch_bounds__(128, 3)
k_bw_m5_encode_vtq_inplace(float* __restrict__ w_rot, uint8_t* __restrict__ out_vtq, int64_t n_blocks) {
  constexpr int BB = vx::quant::vtq::Traits<TYPE>::kBlockBytes;
  constexpr int B_HI = (TYPE == vx::quant::vtq::kVTQ_T2) ? 2 : 3;
  constexpr int B_LO = 2;
  constexpr float kVmax = (TYPE == vx::quant::vtq::kVTQ_T2) ? 40.5f : 45.5f;

  const int tid = threadIdx.x;
  const int q = tid & 3;
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 32 + (tid >> 2);
  if (blk >= n_blocks) return;
  const uint32_t qmask = 0xFu << (tid & 28);

  float* wb = w_rot + blk * 128;
  float rx[4][8];
  float ss = 0.0f, amax = 0.0f;
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    const int col = (st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2));
    const float4 v0 = *reinterpret_cast<const float4*>(wb + col);
    const float4 v1 = *reinterpret_cast<const float4*>(wb + col + 4);
    rx[st][0] = v0.x; rx[st][1] = v0.y; rx[st][2] = v0.z; rx[st][3] = v0.w;
    rx[st][4] = v1.x; rx[st][5] = v1.y; rx[st][6] = v1.z; rx[st][7] = v1.w;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float av = fabsf(rx[st][i]);
      ss += av * av;
      if (av > amax) amax = av;
    }
  }
  ss += __shfl_xor_sync(qmask, ss, 1);
  ss += __shfl_xor_sync(qmask, ss, 2);
  amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));

  uint8_t* dst = out_vtq + blk * BB;
  if (!(amax > 0.0f)) {
    if (q == 0) { for (int i = 0; i < BB; ++i) dst[i] = 0u; }
    for (int st = 0; st < 4; ++st) {
      const int col = (st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2));
      for (int i = 0; i < 8; ++i) wb[col + i] = 0.0f;
    }
    return;
  }

  const float rms = sqrtf(ss * (1.0f / 128.0f));
  const uint16_t init_bits[6] = {
      bw_f32_to_f16_subnormal_safe(rms * (0.82f / 16.0f)),
      bw_f32_to_f16_subnormal_safe(rms * (0.90f / 16.0f)),
      bw_f32_to_f16_subnormal_safe(rms * (0.96f / 16.0f)),
      bw_f32_to_f16_subnormal_safe(rms * (1.04f / 16.0f)),
      bw_f32_to_f16_subnormal_safe(rms * (1.16f / 16.0f)),
      bw_f32_to_f16_subnormal_safe(amax * (1.0f / kVmax)),
  };

  float best_err2 = 1e38f;
  uint16_t best_d_bits = init_bits[2];
  uint8_t best_c[4] = {};
  uint8_t best_u[4][8] = {};
  float best_y[4][8] = {};

  for (int ci = 0; ci < 6; ++ci) {
    uint16_t d_bits = init_bits[ci];
    if (ci > 0 && d_bits == init_bits[ci - 1]) continue;
    float d_val = vx::quant::vtq::f16_to_f32(d_bits);
    for (int pass = 0; pass < 2; ++pass) {
      uint8_t cur_c[4] = {}, cur_u[4][8] = {};
      float cur_y[4][8] = {};
      const float inv_d = (d_val > 0.0f) ? (1.0f / d_val) : 0.0f;
      bw_vtq_viterbi32<B_HI, B_LO>(rx, inv_d, cur_c, cur_u, cur_y);
      float num = 0.0f, den = 0.0f;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          num += rx[st][i] * cur_y[st][i];
          den += cur_y[st][i] * cur_y[st][i];
        }
      }
      num += __shfl_xor_sync(qmask, num, 1);
      num += __shfl_xor_sync(qmask, num, 2);
      den += __shfl_xor_sync(qmask, den, 1);
      den += __shfl_xor_sync(qmask, den, 2);
      d_bits = (den > 0.0f) ? bw_f32_to_f16_subnormal_safe(num / den) : 0u;
      d_val = vx::quant::vtq::f16_to_f32(d_bits);
      float err2 = 0.0f;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float df = rx[st][i] - cur_y[st][i] * d_val;
          err2 += df * df;
        }
      }
      err2 += __shfl_xor_sync(qmask, err2, 1);
      err2 += __shfl_xor_sync(qmask, err2, 2);
      if (err2 < best_err2) {
        best_err2 = err2;
        best_d_bits = d_bits;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          best_c[st] = cur_c[st];
#pragma unroll
          for (int i = 0; i < 8; ++i) { best_u[st][i] = cur_u[st][i]; best_y[st][i] = cur_y[st][i]; }
        }
      }
    }
  }

  if (q == 0) {
    dst[0] = static_cast<uint8_t>(best_d_bits & 0xFFu);
    dst[1] = static_cast<uint8_t>(best_d_bits >> 8);
  }
  uint8_t* pay = dst + 2;
  if constexpr (TYPE == vx::quant::vtq::kVTQ_T2) {
    for (int st = 0; st < 4; ++st) {
      const uint16_t w16 = static_cast<uint16_t>(
          (best_c[st] & 1u) | ((best_u[st][0] & 3u) << 1) | ((best_u[st][1] & 3u) << 3) |
          ((best_u[st][2] & 3u) << 5) | ((best_u[st][3] & 3u) << 7) | ((best_u[st][4] & 3u) << 9) |
          ((best_u[st][5] & 3u) << 11) | ((best_u[st][6] & 3u) << 13) | (((best_u[st][7] >> 1) & 1u) << 15));
      pay[q * 8 + 2 * st + 0] = static_cast<uint8_t>(w16 & 0xFFu);
      pay[q * 8 + 2 * st + 1] = static_cast<uint8_t>(w16 >> 8);
    }
  } else {
    uint16_t hi16 = 0u;
    for (int st = 0; st < 4; ++st) {
      const uint16_t w16 = static_cast<uint16_t>(
          (best_c[st] & 1u) | ((best_u[st][0] & 3u) << 1) | ((best_u[st][1] & 3u) << 3) |
          ((best_u[st][2] & 3u) << 5) | ((best_u[st][3] & 3u) << 7) | ((best_u[st][4] & 3u) << 9) |
          ((best_u[st][5] & 3u) << 11) | ((best_u[st][6] & 3u) << 13) | (((best_u[st][7] >> 1) & 1u) << 15));
      pay[q * 8 + 2 * st + 0] = static_cast<uint8_t>(w16 & 0xFFu);
      pay[q * 8 + 2 * st + 1] = static_cast<uint8_t>(w16 >> 8);
      const uint16_t nib = static_cast<uint16_t>(
          ((best_u[st][0] >> 2) & 1u) | (((best_u[st][1] >> 2) & 1u) << 1) |
          (((best_u[st][2] >> 2) & 1u) << 2) | (((best_u[st][3] >> 2) & 1u) << 3));
      hi16 |= static_cast<uint16_t>(nib << (4 * st));
    }
    pay[32 + q * 2 + 0] = static_cast<uint8_t>(hi16 & 0xFFu);
    pay[32 + q * 2 + 1] = static_cast<uint8_t>(hi16 >> 8);
  }

  // Overwrite w_rot in-place with exact reconstructed rotated weights so Step 3 inverse-rotates into Q2opt!
  const float d_final = vx::quant::vtq::f16_to_f32(best_d_bits);
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    const int col = (st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2));
#pragma unroll
    for (int i = 0; i < 8; ++i) wb[col + i] = best_y[st][i] * d_final;
  }
}

// Step 3 of Pack #5J-B converter: inverse R_64 on reconstructed w_rot -> residual r = w_f32 - w_hat -> Q2opt_g128!
__global__ void __launch_bounds__(256)
k_bw_m5_res_to_q2opt_g128(const float* __restrict__ w_f32, const float* __restrict__ w_hat_rot,
                          uint8_t* __restrict__ dst_q2opt, int64_t n_blocks) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 8 + warp;
  if (blk >= n_blocks) return;

  const float4 hr = *reinterpret_cast<const float4*>(w_hat_rot + blk * 128 + lane * 4);
  float h0 = hr.x, h1 = hr.y, h2 = hr.z, h3 = hr.w;
  bw_rot128_2x64_inv_in_reg(h0, h1, h2, h3, lane);

  const float4 wf = *reinterpret_cast<const float4*>(w_f32 + blk * 128 + lane * 4);
  const float r[4] = {wf.x - h0, wf.y - h1, wf.z - h2, wf.w - h3};

  float ss = r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3];
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, mask);
  const float rms = sqrtf(ss * (1.0f / 128.0f));
  const uint16_t rms_h = bw_f32_to_f16_subnormal_safe(rms);
  const float rms_q = vx::quant::vtq::f16_to_f32(rms_h);

  uint8_t* out = dst_q2opt + blk * 34;
  if (!(rms_q > 0.0f)) {
    if (lane < 17) { out[2 * lane] = 0u; out[2 * lane + 1] = 0u; }
    return;
  }

  const float th = 0.9816f * rms_q;
  constexpr float kLut[4] = {-10.0f, -3.0f, 3.0f, 10.0f};
  __shared__ uint8_t sm_c[8][128];
  float num = 0.0f, den = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float v = r[i];
    const uint8_t c = (v >= 0.0f) ? ((v >= th) ? 3u : 2u) : ((-v >= th) ? 0u : 1u);
    sm_c[warp][lane * 4 + i] = c;
    const float qv = kLut[c];
    num += v * qv;
    den += qv * qv;
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    num += __shfl_xor_sync(0xFFFFFFFFu, num, mask);
    den += __shfl_xor_sync(0xFFFFFFFFu, den, mask);
  }
  __syncwarp();

  if (lane == 0) {
    const uint16_t dh = (den > 0.0f) ? bw_f32_to_f16_subnormal_safe(num / den) : 0u;
    out[0] = static_cast<uint8_t>(dh & 0xFFu);
    out[1] = static_cast<uint8_t>(dh >> 8);
  }
  // 32 lanes directly write all 32 byte-planar payload bytes (4 sub-blocks x 8 bytes)!
  const int s = lane >> 3;
  const int i = lane & 7;
  const uint8_t* cs = &sm_c[warp][s * 32];
  out[2 + lane] = static_cast<uint8_t>(
      (cs[0 + i] & 3u) | ((cs[8 + i] & 3u) << 2) | ((cs[16 + i] & 3u) << 4) | ((cs[24 + i] & 3u) << 6));
}

}  // namespace

bool bw_m5_try_moe_nm_down(int ng_max, int K_max, int M, bool exact_mode, bool atomic_out,
                           const uint64_t* ptr_down_nm, const int* starts,
                           const int* cell_row, const float* cell_w,
                           const int* exp_ff_opt, const float* h_f32, int h_stride, float* z_out,
                           cudaStream_t s, int R_hint, bool fuse_relu2, float clamp_c) {
  if (exact_mode || !atomic_out || R_hint > 4 || ng_max <= 0 || K_max <= 0 || M <= 0 ||
      (M & 31) != 0 || (K_max & 31) != 0) {
    return false;
  }
  static const int env_on = bw_env_int("VX_BW_M5_NM_GPU_DOWN", 1);
  if (env_on == 0) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  const DeviceTraits dt = query_device_traits(dev, s);
  if (!is_blackwell_sm12x(dt.cc)) return false;

  const unsigned gx = static_cast<unsigned>((M + 127) / 128);
  const unsigned gy = static_cast<unsigned>(std::min(ng_max, 128));
  const dim3 grid(gx, gy);
  if (fuse_relu2) {
    k_bw_m5_moe_mxfp4_nm_down_sm120<true><<<grid, 128, 0, s>>>(
        ng_max, K_max, M, ptr_down_nm, starts, cell_row, cell_w, exp_ff_opt, h_f32, h_stride, z_out, clamp_c);
  } else {
    k_bw_m5_moe_mxfp4_nm_down_sm120<false><<<grid, 128, 0, s>>>(
        ng_max, K_max, M, ptr_down_nm, starts, cell_row, cell_w, exp_ff_opt, h_f32, h_stride, z_out, 0.0f);
  }
  return true;
}

void bw_m5_mxfp4_transpose_nm(const uint8_t* d_src, int rows, int cols, uint8_t* d_dst,
                              float* d_out_col_ss, cudaStream_t s) {
  if (!d_src || !d_dst || rows <= 0 || cols <= 0 || (rows & 31) != 0 || (cols & 31) != 0) return;
  if ((rows & 127) == 0 && (cols & 127) == 0 && ((reinterpret_cast<uintptr_t>(d_dst) & 3u) == 0u)) {
    const unsigned grid = static_cast<unsigned>((rows >> 7) * (cols >> 7));
    k_bw_m5_mxfp4_transpose_nm_vec68_sm120<<<grid, 128, 0, s>>>(d_src, rows, cols, d_dst, d_out_col_ss);
    return;
  }
  const int64_t total_tiles = static_cast<int64_t>(rows >> 5) * (cols >> 5);
  const unsigned grid = static_cast<unsigned>((total_tiles + 3) / 4);
  k_bw_m5_mxfp4_transpose_nm_sm120<<<grid, 128, 0, s>>>(d_src, rows, cols, d_dst, d_out_col_ss);
}

void bw_m5_mxfp4_to_vtq_q2opt(const uint8_t* d_src_mxfp4, int rows, int cols, int vtq_type,
                              uint8_t* d_dst_vtq, uint8_t* d_dst_q2opt,
                              float* d_w_f32, float* d_w_rot, cudaStream_t s) {
  if (!d_src_mxfp4 || !d_dst_vtq || !d_dst_q2opt || !d_w_f32 || !d_w_rot ||
      rows <= 0 || cols <= 0 || (cols & 127) != 0) return;
  const int64_t n_blocks = static_cast<int64_t>(rows) * (cols >> 7);
  const unsigned g8 = static_cast<unsigned>((n_blocks + 7) / 8);
  const unsigned g32 = static_cast<unsigned>((n_blocks + 31) / 32);
  k_bw_m5_mxfp4_to_f32_rot128<<<g8, 256, 0, s>>>(d_src_mxfp4, d_w_f32, d_w_rot, n_blocks);
  if (vtq_type == vx::quant::vtq::kVTQ_T2P5) {
    k_bw_m5_encode_vtq_inplace<vx::quant::vtq::kVTQ_T2P5><<<g32, 128, 0, s>>>(d_w_rot, d_dst_vtq, n_blocks);
  } else {
    k_bw_m5_encode_vtq_inplace<vx::quant::vtq::kVTQ_T2><<<g32, 128, 0, s>>>(d_w_rot, d_dst_vtq, n_blocks);
  }
  k_bw_m5_res_to_q2opt_g128<<<g8, 256, 0, s>>>(d_w_f32, d_w_rot, d_dst_q2opt, n_blocks);
}

}  // namespace vx::arch::blackwell
