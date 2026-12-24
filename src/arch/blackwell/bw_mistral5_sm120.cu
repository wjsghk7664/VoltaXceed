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

    for (int eb = e0; eb < e1; eb += BM) {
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

        // 2) Stage 64 x 128 FP4 weights + scales into SMEM.
        bw_stage_fp4_b_tile<WLAY, BN>(tid, kt, row_begin, eff_m, eff_k, wbase, nullptr, rb,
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
// 4. Blackwell Native Canonical-VTQ 1.0 (`VTQ_T2..T5`) Kernels for Mistral 5 Nano-95B & Flash-422B
//    - Decode / SpecTree: 128 threads (4 warps x 8 rows = 32 rows/CTA, 4 tokens/batch), 0 bank conflicts!
//    - Prefill (`R_hint >= 32`): full-rate 5th-gen MXFP8 (`m16n8k32.mxf8f6f4`) TC with ragged `exp_ff_opt`!
// =================================================================================================
template <int VTYPE>
__global__ void __launch_bounds__(128, 4) k_bw_m5_vtq_gemv_sm120(
    const uint8_t* __restrict__ W, int64_t rb,
    const float* __restrict__ X, int ld_x,
    float* __restrict__ Y, int ld_y,
    int R, int M, int K, bool add_to_y) {
  using namespace vx::quant::vtq;
  static constexpr int kBB = Traits<VTYPE>::kBlockBytes;

  __shared__ VtqSmemLut<VTYPE> sm_lut;
  __shared__ alignas(16) __half sm_xrot[8][128];
  __shared__ float sm_xinv[8];

  const int tid = static_cast<int>(threadIdx.x);
  init_vtq_smem_lut<VTYPE>(sm_lut, tid, 128);
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j = lane >> 2;
  const int q = lane & 3;
  const int row = static_cast<int>(blockIdx.x) * 32 + warp * 8 + j;
  const bool valid_row = (row < M);
  const int nb = K >> 7;
  const int lo_off = 16 * q;
  const int hi_off = 64 + 16 * q;
  const uint8_t* w_row = W + static_cast<int64_t>(valid_row ? row : 0) * rb;

  for (int r0 = 0; r0 < R; r0 += 8) {
    const int cnt = min(8, R - r0);
    if (cnt == 1) {
      float acc0 = 0.0f;
      for (int b = 0; b < nb; ++b) {
        if (warp == 0) {
          bw_vtq_stage_xrot_h16(X + static_cast<int64_t>(r0) * ld_x + static_cast<int64_t>(b) * 128,
                                lane, sm_xrot[0], &sm_xinv[0]);
        }
        __syncthreads();
        if (valid_row) {
          const uint8_t* blk = w_row + static_cast<int64_t>(b) * kBB;
          const float dw = f16_to_f32(rd_u16_le(blk)) * sm_xinv[0];
          uint32_t mw[8];
          __half2 hw[16];
          decode_slice_canonical_smem<VTYPE>(blk + 2, q, lane, sm_lut, mw);
          bw_vtq_mw8_to_h2x16(mw, hw);
          acc0 = fmaf(dw, bw_vtq_dot32_h2_smem(hw, &sm_xrot[0][lo_off], &sm_xrot[0][hi_off]), acc0);
        }
        __syncthreads();
      }
      acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
      acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
      if (q == 0 && valid_row) {
        float* dst = Y + static_cast<int64_t>(r0) * ld_y + row;
        *dst = add_to_y ? (*dst + acc0) : acc0;
      }
    } else {
      float acc[8] = {};
      for (int b = 0; b < nb; ++b) {
        for (int t = warp; t < cnt; t += 4) {
          bw_vtq_stage_xrot_h16(X + static_cast<int64_t>(r0 + t) * ld_x + static_cast<int64_t>(b) * 128,
                                lane, sm_xrot[t], &sm_xinv[t]);
        }
        __syncthreads();
        if (valid_row) {
          const uint8_t* blk = w_row + static_cast<int64_t>(b) * kBB;
          const float dw = f16_to_f32(rd_u16_le(blk));
          uint32_t mw[8];
          __half2 hw[16];
          decode_slice_canonical_smem<VTYPE>(blk + 2, q, lane, sm_lut, mw);
          bw_vtq_mw8_to_h2x16(mw, hw);
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            if (t < cnt) {
              acc[t] = fmaf(dw * sm_xinv[t], bw_vtq_dot32_h2_smem(hw, &sm_xrot[t][lo_off], &sm_xrot[t][hi_off]), acc[t]);
            }
          }
        }
        __syncthreads();
      }
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t >= cnt) break;
        float v = acc[t];
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        if (q == 0 && valid_row) {
          float* dst = Y + static_cast<int64_t>(r0 + t) * ld_y + row;
          *dst = add_to_y ? (*dst + v) : v;
        }
      }
    }
  }
}

template <int VTYPE, bool IS_DOWN, bool ATOMIC_OUT>
__global__ void __launch_bounds__(128, 4) k_bw_m5_moe_vtq_decode_sm120(
    int ng_max, int K_max, int M_max,
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const int* __restrict__ exp_ff_opt,
    const float* __restrict__ act_f32, int act_stride,
    float* __restrict__ out_f32, int out_stride,
    const int* __restrict__ d_counts) {
  using namespace vx::quant::vtq;
  static constexpr int kBB = Traits<VTYPE>::kBlockBytes;

  __shared__ VtqSmemLut<VTYPE> sm_lut;
  __shared__ alignas(16) __half sm_xrot[8][128];
  __shared__ float sm_xinv[8];

  const int tid = static_cast<int>(threadIdx.x);
  init_vtq_smem_lut<VTYPE>(sm_lut, tid, 128);
  __syncthreads();

  const int ng = d_counts ? min(ng_max, d_counts[0]) : ng_max;
  if (ng <= 0) return;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j = lane >> 2;
  const int q = lane & 3;
  const int row = static_cast<int>(blockIdx.x) * 32 + warp * 8 + j;
  const int lo_off = 16 * q;
  const int hi_off = 64 + 16 * q;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int eff_k = IS_DOWN ? (exp_ff_opt ? exp_ff_opt[g] : K_max) : K_max;
    const int eff_m = IS_DOWN ? M_max : (exp_ff_opt ? exp_ff_opt[g] : M_max);
    if (eff_k <= 0 || static_cast<int>(blockIdx.x) * 32 >= eff_m) continue;
    const uint64_t waddr = ptrs[g];
    if (waddr == 0ull) continue;

    const bool valid_row = (row < eff_m);
    const int nb = eff_k >> 7;
    const int64_t rb = static_cast<int64_t>(nb) * kBB;
    const uint8_t* w_row = reinterpret_cast<const uint8_t*>(waddr) +
                           static_cast<int64_t>(valid_row ? row : 0) * rb;
    const int e0 = starts[g];
    const int e1 = starts[g + 1];

    for (int eb = e0; eb < e1; eb += 8) {
      const int cnt = min(8, e1 - eb);
      if (cnt == 1) {
        const int src0 = IS_DOWN ? eb : cell_row[eb];
        float acc0 = 0.0f;
        for (int b = 0; b < nb; ++b) {
          if (warp == 0) {
            bw_vtq_stage_xrot_h16(act_f32 + static_cast<int64_t>(src0) * act_stride + static_cast<int64_t>(b) * 128,
                                  lane, sm_xrot[0], &sm_xinv[0]);
          }
          __syncthreads();
          if (valid_row) {
            const uint8_t* blk = w_row + static_cast<int64_t>(b) * kBB;
            const float dw = f16_to_f32(rd_u16_le(blk)) * sm_xinv[0];
            uint32_t mw[8];
            __half2 hw[16];
            decode_slice_canonical_smem<VTYPE>(blk + 2, q, lane, sm_lut, mw);
            bw_vtq_mw8_to_h2x16(mw, hw);
            acc0 = fmaf(dw, bw_vtq_dot32_h2_smem(hw, &sm_xrot[0][lo_off], &sm_xrot[0][hi_off]), acc0);
          }
          __syncthreads();
        }
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
        if (q == 0 && valid_row) {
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
      } else {
        float acc[8] = {};
        for (int b = 0; b < nb; ++b) {
          for (int t = warp; t < cnt; t += 4) {
            const int src_row = IS_DOWN ? (eb + t) : cell_row[eb + t];
            bw_vtq_stage_xrot_h16(act_f32 + static_cast<int64_t>(src_row) * act_stride + static_cast<int64_t>(b) * 128,
                                  lane, sm_xrot[t], &sm_xinv[t]);
          }
          __syncthreads();
          if (valid_row) {
            const uint8_t* blk = w_row + static_cast<int64_t>(b) * kBB;
            const float dw = f16_to_f32(rd_u16_le(blk));
            uint32_t mw[8];
            __half2 hw[16];
            decode_slice_canonical_smem<VTYPE>(blk + 2, q, lane, sm_lut, mw);
            bw_vtq_mw8_to_h2x16(mw, hw);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
              if (t < cnt) {
                acc[t] = fmaf(dw * sm_xinv[t], bw_vtq_dot32_h2_smem(hw, &sm_xrot[t][lo_off], &sm_xrot[t][hi_off]), acc[t]);
              }
            }
          }
          __syncthreads();
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          if (t >= cnt) break;
          float v = acc[t];
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
          if (q == 0 && valid_row) {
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
  static constexpr int BM = 32;
  static constexpr int BN = 64;

  __shared__ VtqSmemLut<VTYPE> sm_lut;
  __shared__ struct {
    alignas(128) uint8_t a_codes[BM * 128];
    alignas(16) uint32_t a_scales[BM];
    alignas(128) uint8_t b_codes[BN * 128];
    alignas(16) uint32_t b_scales[BN];
  } sm;

  const int tid = static_cast<int>(threadIdx.x);
  init_vtq_smem_lut<VTYPE>(sm_lut, tid, 256);
  __syncthreads();

  const int ng = d_counts ? min(ng_max, d_counts[0]) : ng_max;
  if (ng <= 0) return;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;  // 0..1 -> 16 rows each
  const int warp_n = warp & 3;   // 0..3 -> 16 cols each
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

    for (int eb = e0; eb < e1; eb += BM) {
      const int cnt = min(BM, e1 - eb);
      float acc[2][4] = {};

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

        {
          const int r = tid >> 2;
          const int q = tid & 3;
          const int gr = row_begin + r;
          if (gr < eff_m) {
            const uint8_t* blk = wbase + static_cast<int64_t>(gr) * rb + static_cast<int64_t>(kt) * kBB;
            const float d_row = f16_to_f32(rd_u16_le(blk));
            uint32_t mw[8];
            bw_vtq_decode_slice_canon_lut<VTYPE>(blk + 2, q, lane, sm_lut, mw);
            bw_vtq_pack_slice_mxfp8(d_row, mw, r, q, sm.b_codes, sm.b_scales);
          } else {
            reinterpret_cast<uint8_t*>(&sm.b_scales[r])[q] = 0u;
            *reinterpret_cast<uint4*>(sm.b_codes + sw128_byte(r, q * 32 + 0))  = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sm.b_codes + sw128_byte(r, q * 32 + 16)) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        __syncthreads();

        const uint32_t sfa = sm.a_scales[warp_m * 16 + sfa_row];
        const uint32_t sfb0 = sm.b_scales[warp_n * 16 + group];
        const uint32_t sfb1 = sm.b_scales[warp_n * 16 + 8 + group];

        auto mma_step = [&]<int KS>() {
          uint32_t af[4], bf[4];
          vx::gpu::ldmatrix_m8n8_x4_b16(af, sm.a_codes + sw128_byte(warp_m * 16 + a_row, KS * 32 + a_col));
          vx::gpu::ldmatrix_m8n8_x4_b16(bf, sm.b_codes + sw128_byte(warp_n * 16 + b_ld_row, KS * 32 + b_ld_col));
          vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
              acc[0][0], acc[0][1], acc[0][2], acc[0][3], af[0], af[1], af[2], af[3], bf[0], bf[1], sfa, sfb0);
          vx::gpu::mma_m16n8k32_mxfp8_ue8m0_sel<KS>(
              acc[1][0], acc[1][1], acc[1][2], acc[1][3], af[0], af[1], af[2], af[3], bf[2], bf[3], sfa, sfb1);
        };
        mma_step.template operator()<0>();
        mma_step.template operator()<1>();
        mma_step.template operator()<2>();
        mma_step.template operator()<3>();
        __syncthreads();
      }

      const int m0 = warp_m * 16 + group;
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
      for (int mn = 0; mn < 2; ++mn) {
        const int n_base = row_begin + warp_n * 16 + mn * 8 + tig * 2;
        emit(m0, n_base + 0, acc[mn][0]);
        emit(m0, n_base + 1, acc[mn][1]);
        emit(m1, n_base + 0, acc[mn][2]);
        emit(m1, n_base + 1, acc[mn][3]);
      }
    }
  }
#else
  (void)ng_max; (void)K_max; (void)M_max; (void)ptrs; (void)starts;
  (void)cell_row; (void)cell_w; (void)exp_ff_opt;
  (void)act_f32; (void)act_stride; (void)out_f32; (void)out_stride; (void)d_counts;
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

  // Full-rate MXFP8 (id 70, 33 B / 32 elems) for Mistral 5 dense/latent projections on Blackwell:
  if (w_type == static_cast<uint32_t>(vx::GgmlType::MXFP8) && (K & 127) == 0 && !exact_mode && !det_mode) {
    return launch_bw_mxfp8_linear<2, float>(
        static_cast<const uint8_t*>(W), nullptr, static_cast<int64_t>(K / 32) * 33,
        M, K, X, ld_x, R, Y, ld_y, add_to_y, vx::kern::EPI_NONE, s);
  }

  // Native canonical VTQ 1.0 (`VTQ_T2..T5`, ids 64..69) for Mistral 5 dense/latent projections on Blackwell:
  if (vx::quant::vtq::is_vtq(static_cast<int>(w_type)) && (K & 127) == 0) {
    const int64_t rb = static_cast<int64_t>(K >> 7) * vx::quant::vtq::block_bytes(static_cast<int>(w_type));
    const unsigned gx = static_cast<unsigned>((M + 31) / 32);
    const auto* wp = static_cast<const uint8_t*>(W);
    switch (static_cast<int>(w_type)) {
#define XBW_M5_VL(V) case V: k_bw_m5_vtq_gemv_sm120<V><<<gx, 128, 0, s>>>(wp, rb, X, ld_x, Y, ld_y, R, M, K, add_to_y); return true;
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
                      cudaStream_t s, const int* d_counts, int R_hint) {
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

  if (is_vtq) {
    if ((K & 127) != 0) return false;
    const unsigned gy = static_cast<unsigned>(std::min(ng_max, 128));
    if (!exact_mode && R_hint >= 32 && dt.has_fp4_tc) {
      const dim3 grid(static_cast<unsigned>((M_max + 63) / 64), gy);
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
    const dim3 grid(static_cast<unsigned>((M_max + 31) / 32), gy);
    switch (static_cast<int>(w_type)) {
#define XBW_M5_VDU(V)                                                                                                  \
  case V:                                                                                                              \
    k_bw_m5_moe_vtq_decode_sm120<V, false, false><<<grid, 128, 0, s>>>(                                                \
        ng_max, K, M_max, ptr_up, starts, cell_row, nullptr, exp_ff_opt, x_f32, K, h_out, h_stride, d_counts);         \
    return true;
      XBW_M5_VDU(vx::quant::vtq::kVTQ_T2)   XBW_M5_VDU(vx::quant::vtq::kVTQ_T2P5)
      XBW_M5_VDU(vx::quant::vtq::kVTQ_T3)   XBW_M5_VDU(vx::quant::vtq::kVTQ_T3P5)
      XBW_M5_VDU(vx::quant::vtq::kVTQ_T4)   XBW_M5_VDU(vx::quant::vtq::kVTQ_T5)
#undef XBW_M5_VDU
      default: return false;
    }
  }

  // Exact mode (`--mode exact` / kcheck exact-vs-CPU) needs FP32 accumulation (default mode uses FP16x2 fast path).
  if (exact_mode) return false;

  // Prefill (R_hint >= 32, !exact_mode, K % 128 == 0): 5th-gen mma.m16n8k64 Tensor Core MoE Up!
  if (!exact_mode && R_hint >= 32 && (K & 127) == 0 && dt.has_fp4_tc) {
    const unsigned gy = static_cast<unsigned>(std::min(ng_max, 128));
    const dim3 grid(static_cast<unsigned>((M_max + 63) / 64), gy);
    if (wlay_i == static_cast<int>(Fp4WeightLayout::GgmlNvfp4)) {
      k_bw_m5_moe_fp4_tc_sm120<Fp4WeightLayout::GgmlNvfp4, false, false><<<grid, 128, 0, s>>>(
          ng_max, K, M_max, ptr_up, starts, cell_row, nullptr, exp_ff_opt, x_f32, K, h_out, h_stride, d_counts);
    } else if (wlay_i == static_cast<int>(Fp4WeightLayout::GgmlMxfp4)) {
      k_bw_m5_moe_fp4_tc_sm120<Fp4WeightLayout::GgmlMxfp4, false, false><<<grid, 128, 0, s>>>(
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
                        cudaStream_t s, const int* d_counts, int R_hint) {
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

  if (is_vtq) {
    if ((K_max & 127) != 0) return false;
    const unsigned gy = static_cast<unsigned>(std::min(ng_max, 128));
    if (!exact_mode && R_hint >= 32 && dt.has_fp4_tc) {
      const dim3 grid(static_cast<unsigned>((M + 63) / 64), gy);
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
    const dim3 grid(static_cast<unsigned>((M + 31) / 32), gy);
    switch (static_cast<int>(w_type)) {
#define XBW_M5_VDD(V)                                                                                                  \
  case V:                                                                                                              \
    if (atomic_out) {                                                                                                  \
      k_bw_m5_moe_vtq_decode_sm120<V, true, true><<<grid, 128, 0, s>>>(                                                \
          ng_max, K_max, M, ptr_down, starts, cell_row, cell_w, exp_ff_opt, h_f32, h_stride, z_out, M, d_counts);      \
    } else {                                                                                                           \
      k_bw_m5_moe_vtq_decode_sm120<V, true, false><<<grid, 128, 0, s>>>(                                               \
          ng_max, K_max, M, ptr_down, starts, cell_row, cell_w, exp_ff_opt, h_f32, h_stride, z_out, M, d_counts);      \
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
  if (exact_mode) return false;

  // Prefill (R_hint >= 32, !exact_mode, K_max % 128 == 0): 5th-gen mma.m16n8k64 Tensor Core MoE Down!
  if (!exact_mode && R_hint >= 32 && (K_max & 127) == 0 && dt.has_fp4_tc) {
    const unsigned gy = static_cast<unsigned>(std::min(ng_max, 128));
    const dim3 grid(static_cast<unsigned>((M + 63) / 64), gy);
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

}  // namespace vx::arch::blackwell
