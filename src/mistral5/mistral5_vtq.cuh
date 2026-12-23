#pragma once
// Volta sm_70 native ungated VTQ 1.0 (GGUF types 64..69: VTQ_T2..VTQ_T5) MoE kernels for Mistral 5 / NemoChonk.
//
// Mistral 5 routed experts are ungated 2-matrix MLPs in a 768-dim latent space:
//   up   : [M = 4096, K = 768]   (512 Quadpair 8-row super-tiles x 6 128-elem blocks)
//   act  : clamped_relu2(h, 16.0f) fused with in-register R_64 rotation + VtqAct128 quantization
//   down : [M = 768,  K = 4096]  (96 Quadpair 8-row super-tiles x 32 128-elem blocks)
//
// Reuses vx::quant::vtq Quadpair swizzling & codebook constants and vx::kern::vtq_k DirectRegBook /
// direct_decode_reg / direct_dot / vtq_mma_m8n8k4 (zero SMEM, zero local stack, register codebook).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "core/error.h"
#include "core/ggml_types.h"
#include "kern/vtq_direct.cuh"
#include "quant/vtq.h"

namespace vx::mistral5::vtq {

using vx::kern::vtq_k::DirectRegBook;
using vx::kern::vtq_k::VtqAct128;
using vx::kern::vtq_k::direct_decode_reg;
using vx::kern::vtq_k::direct_dot;
using vx::kern::vtq_k::quant_vtq_act128_in_reg;
using vx::kern::vtq_k::s8x4_to_half2x2;
using vx::kern::vtq_k::vtq_mma_m8n8k4;

// Host-side load-time Quadpair super-tile swizzler for an [M x K] canonical VTQ matrix (K % 128 == 0).
inline void swizzle_vtq_matrix_qp(int type, const uint8_t* src, uint8_t* dst, int M, int K) {
  if (M == 0 || K == 0) return;
  const int nb = K >> 7;
  const int64_t row_stride = static_cast<int64_t>(nb) * vx::quant::vtq::block_bytes(type);
  vx::quant::vtq::pack_vtq_matrix_qp(type, src, row_stride, dst, M, nb);
}

__device__ __forceinline__ float clamped_relu2(float x, float clamp_c) {
  if (x <= 0.0f) return 0.0f;
  if (clamp_c > 0.0f) {
    const float y = clamp_c * tanhf(x / clamp_c);
    return y * y;
  }
  return x * x;
}

// Quantize FP32 [n_rows, K] -> Quadpair-ordered VtqAct128 [n_rows, K/128] (1 warp per 128-elem block).
static __global__ void __launch_bounds__(128) m5_vtq_quant_act128_kernel(
    const float* __restrict__ x, VtqAct128* __restrict__ dst, int n_rows, int K) {
  const int nb = K >> 7;
  const int total_blks = n_rows * nb;
  const int blk_id = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (blk_id >= total_blks) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const float4 v = *reinterpret_cast<const float4*>(x + static_cast<int64_t>(blk_id) * 128 + lane * 4);
  quant_vtq_act128_in_reg(v.x, v.y, v.z, v.w, lane, dst + blk_id);
}

// Direct FP16 input -> Quadpair-ordered VtqAct128 [n_rows, K/128] (used by RemoteAux worker: zero CPU f16->f32 + 2x less H2D!).
static __global__ void __launch_bounds__(128) m5_vtq_quant_act128_from_f16_kernel(
    const __half* __restrict__ x_f16, VtqAct128* __restrict__ dst, int n_rows, int K) {
  const int nb = K >> 7;
  const int total_blks = n_rows * nb;
  const int blk_id = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (blk_id >= total_blks) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const uint2 raw = *reinterpret_cast<const uint2*>(x_f16 + static_cast<int64_t>(blk_id) * 128 + lane * 4);
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  quant_vtq_act128_in_reg(f0.x, f0.y, f1.x, f1.y, lane, dst + blk_id);
}

// Fused clamped_relu2(h, clamp_c) + R_64 rotation + VtqAct128 quantization for [n_cells, K].
// When d_counts != nullptr, reads n_cells = d_counts[1] from device memory (CUDA-Graph safe!).
// When cell_nb != nullptr, skips tail blocks >= cell_nb[cell] (ragged per-expert pad128 compression).
static __global__ void __launch_bounds__(128) m5_vtq_relu2_quant_act128_kernel(
    const float* __restrict__ h, VtqAct128* __restrict__ dst, int n_cells, const int* __restrict__ d_counts,
    int K, float clamp_c, const int32_t* __restrict__ cell_nb) {
  const int eff_cells = d_counts ? d_counts[1] : n_cells;
  const int nb = K >> 7;
  const int total_blks = eff_cells * nb;
  const int blk_id = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (blk_id >= total_blks) return;
  if (cell_nb) {
    const int cell = blk_id / nb;
    if (blk_id - cell * nb >= __ldg(cell_nb + cell)) return;
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const float4 v = *reinterpret_cast<const float4*>(h + static_cast<int64_t>(blk_id) * 128 + lane * 4);
  quant_vtq_act128_in_reg(clamped_relu2(v.x, clamp_c), clamped_relu2(v.y, clamp_c),
                          clamped_relu2(v.z, clamp_c), clamped_relu2(v.w, clamp_c),
                          lane, dst + blk_id);
}

// Exact-mode FP32 R_64 rotation into Quadpair layout [blk][q][w][4] (no int8 activation quantization).
static __global__ void __launch_bounds__(128) m5_vtq_rot_f32_kernel(
    const float* __restrict__ x, float* __restrict__ dst_qp, int n_rows, const int* __restrict__ d_counts,
    int K, bool apply_relu2, float clamp_c, const int32_t* __restrict__ cell_nb) {
  const int eff_rows = d_counts ? d_counts[1] : n_rows;
  const int nb = K >> 7;
  const int total_blks = eff_rows * nb;
  const int blk_id = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (blk_id >= total_blks) return;
  if (cell_nb) {
    const int cell = blk_id / nb;
    if (blk_id - cell * nb >= __ldg(cell_nb + cell)) return;
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const float4 raw = *reinterpret_cast<const float4*>(x + static_cast<int64_t>(blk_id) * 128 + lane * 4);
  float v0 = apply_relu2 ? clamped_relu2(raw.x, clamp_c) : raw.x;
  float v1 = apply_relu2 ? clamped_relu2(raw.y, clamp_c) : raw.y;
  float v2 = apply_relu2 ? clamped_relu2(raw.z, clamp_c) : raw.z;
  float v3 = apply_relu2 ? clamped_relu2(raw.w, clamp_c) : raw.w;
  vx::quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
  const int q_dst = (lane >> 2) & 3;
  const int w_dst = ((lane >> 4) << 2) | (lane & 3);
  reinterpret_cast<float4*>(dst_qp)[static_cast<int64_t>(blk_id) * 32 + q_dst * 8 + w_dst] =
      make_float4(v0, v1, v2, v3);
}

// Prefill FP16 R_64 rotation into Quadpair layout [blk][q][w][4] (__half) for 32-cell HMMA VTQ (ZERO int8 quant error!).
static __global__ void __launch_bounds__(128) m5_vtq_rot_f16_kernel(
    const float* __restrict__ x, __half* __restrict__ dst_qp_f16, int n_rows, const int* __restrict__ d_counts,
    int K, bool apply_relu2, float clamp_c, const int32_t* __restrict__ cell_nb) {
  const int eff_rows = d_counts ? d_counts[1] : n_rows;
  const int nb = K >> 7;
  const int total_blks = eff_rows * nb;
  const int blk_id = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (blk_id >= total_blks) return;
  if (cell_nb) {
    const int cell = blk_id / nb;
    if (blk_id - cell * nb >= __ldg(cell_nb + cell)) return;
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const float4 raw = *reinterpret_cast<const float4*>(x + static_cast<int64_t>(blk_id) * 128 + lane * 4);
  float v0 = apply_relu2 ? clamped_relu2(raw.x, clamp_c) : raw.x;
  float v1 = apply_relu2 ? clamped_relu2(raw.y, clamp_c) : raw.y;
  float v2 = apply_relu2 ? clamped_relu2(raw.z, clamp_c) : raw.z;
  float v3 = apply_relu2 ? clamped_relu2(raw.w, clamp_c) : raw.w;
  vx::quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
  const __half2 h0 = __floats2half2_rn(v0, v1);
  const __half2 h1 = __floats2half2_rn(v2, v3);
  const int q_dst = (lane >> 2) & 3;
  const int w_dst = ((lane >> 4) << 2) | (lane & 3);
  reinterpret_cast<uint2*>(dst_qp_f16)[static_cast<int64_t>(blk_id) * 32 + q_dst * 8 + w_dst] =
      make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

// Direct FP16 input -> Quadpair FP16 R_64 rotated activations (used by RemoteAux worker prefill: zero CPU conv + 2x less H2D!).
static __global__ void __launch_bounds__(128) m5_vtq_rot_f16_from_f16_kernel(
    const __half* __restrict__ x_f16, __half* __restrict__ dst_qp_f16, int n_rows, int K) {
  const int nb = K >> 7;
  const int total_blks = n_rows * nb;
  const int blk_id = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (blk_id >= total_blks) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const uint2 raw = *reinterpret_cast<const uint2*>(x_f16 + static_cast<int64_t>(blk_id) * 128 + lane * 4);
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  float v0 = f0.x, v1 = f0.y, v2 = f1.x, v3 = f1.y;
  vx::quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
  const __half2 h0 = __floats2half2_rn(v0, v1);
  const __half2 h1 = __floats2half2_rn(v2, v3);
  const int q_dst = (lane >> 2) & 3;
  const int w_dst = ((lane >> 4) << 2) | (lane & 3);
  reinterpret_cast<uint2*>(dst_qp_f16)[static_cast<int64_t>(blk_id) * 32 + q_dst * 8 + w_dst] =
      make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

template <bool IsDown, bool AtomicOut>
__device__ __forceinline__ void m5_vtq_emit(
    float* __restrict__ out, const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    int M, int cell_idx, int out_col, float val) {
  if constexpr (IsDown) {
    const float wv = val * __ldg(cell_w + cell_idx);
    if constexpr (AtomicOut) {
      const int r_dst = __ldg(cell_row + cell_idx);
      atomicAdd(out + static_cast<int64_t>(r_dst) * M + out_col, wv);
    } else {
      out[static_cast<int64_t>(cell_idx) * M + out_col] = wv;
    }
  } else {
    (void)cell_row;
    (void)cell_w;
    out[static_cast<int64_t>(cell_idx) * M + out_col] = val;
  }
}

// Dedicated register-lean Volta dp4a Decode/Verify VTQ kernel (R <= 8, ~56 regs -> 2.3x higher SM occupancy!).
// Handles arbitrary nc via 2-cell pairs (95%+ of Decode/Verify experts have nc <= 2) and supports Split-K KS=4
// on Down projection (M=768, K=4096 -> 96 CTAs/expert instead of 24, saturating all 80 V100 SMs!).
template <int VTYPE, bool IsDown, bool AtomicOut, int KS>
__global__ void __launch_bounds__(128, 6) m5_vtq_decode_kernel(
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts, int ng_host,
    const int* __restrict__ d_counts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const VtqAct128* __restrict__ xq, int K, int M, float* __restrict__ out,
    const int32_t* __restrict__ g_ff) {
  using namespace vx::quant::vtq;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  const int ng = d_counts ? d_counts[0] : ng_host;
  if (static_cast<int>(blockIdx.y) >= ng) return;

  const int stride_NB = K >> 7;
  const int m_tiles = M >> 3;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int tile = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  const int ks = (KS > 1) ? static_cast<int>(blockIdx.z) : 0;

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);
  if (tile >= m_tiles) return;

  const int row = tile * 8;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    int NB_g = stride_NB;
    if constexpr (!IsDown) {
      if (g_ff) {
        const int ff_g = __ldg(g_ff + g);
        if (tile >= (ff_g >> 3)) continue;
      }
    } else {
      if (g_ff) {
        NB_g = __ldg(g_ff + g) >> 7;
      }
      if constexpr (AtomicOut) {
        if (ks >= NB_g) continue;
      }
    }
    const int64_t tile_offs = static_cast<int64_t>(tile) * NB_g * TB;
    const uint8_t* w = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptrs[g])) + tile_offs;
    const int end = starts[g + 1];
    for (int ec = starts[g]; ec < end; ec += 2) {
      const bool two = (ec + 1 < end);
      const int i0 = IsDown ? ec : __ldg(cell_row + ec);
      const int i1 = two ? (IsDown ? (ec + 1) : __ldg(cell_row + ec + 1)) : i0;
      const VtqAct128* a0_base = xq + static_cast<int64_t>(i0) * stride_NB;
      const VtqAct128* a1_base = xq + static_cast<int64_t>(i1) * stride_NB;
      float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
      for (int b = ks; b < NB_g; b += KS) {
        float d;
        uint32_t mw[8];
        direct_decode_reg<VTYPE>(w + static_cast<int64_t>(b) * TB, lane, rbook, d, mw);
        const VtqAct128* a0 = a0_base + b;
        const int diff0 = direct_dot(mw, a0, q);
        acc0 += static_cast<float>(diff0) * (0.5f * d * __ldg(&a0->scale));
        if (two) {
          const VtqAct128* a1 = a1_base + b;
          const int diff1 = direct_dot(mw, a1, q);
          acc1 += static_cast<float>(diff1) * (0.5f * d * __ldg(&a1->scale));
        }
      }
      if (q == 0) {
        m5_vtq_emit<IsDown, AtomicOut>(out, cell_row, cell_w, M, ec, row + j, acc0);
        if (two) m5_vtq_emit<IsDown, AtomicOut>(out, cell_row, cell_w, M, ec + 1, row + j, acc1);
      }
    }
  }
}

// Ungated grouped VTQ projection kernel (Zero-SMEM, Zero-Barrier async warps, register-lean 2-tile HMMA):
//   IsDown == false (Up):   reads xq[cell_row[c]], writes out[c * M + row]
//   IsDown == true  (Down): reads xq[c], multiplies by cell_w[c], writes either
//                           atomicAdd(out[cell_row[c] * M + row], val) [AtomicOut=true]
//                           or out[c * M + row] = val                  [AtomicOut=false]
template <int VTYPE, bool IsDown, bool AtomicOut>
__global__ void __launch_bounds__(128, 4) m5_vtq_grouped_kernel(
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts, int ng_host,
    const int* __restrict__ d_counts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const VtqAct128* __restrict__ xq, int K, int M, float* __restrict__ out,
    const int32_t* __restrict__ g_ff) {
  using namespace vx::quant::vtq;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  const int ng = d_counts ? d_counts[0] : ng_host;
  if (static_cast<int>(blockIdx.y) >= ng) return;

  const int stride_NB = K >> 7;
  const int m_tiles = M >> 3;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int tile = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);
  if (tile >= m_tiles) return;

  const int row = tile * 8;
  const int ra = (lane & 1) + 4 * (lane >> 4);
  const int ca = 4 * q + (lane & 2);
  const int rr = 4 * q + (lane & 1) + (lane & 16);

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    int NB_g = stride_NB;
    if constexpr (!IsDown) {
      if (g_ff) {
        const int ff_g = __ldg(g_ff + g);
        if (tile >= (ff_g >> 3)) continue;
      }
    } else {
      if (g_ff) {
        NB_g = __ldg(g_ff + g) >> 7;
      }
      if constexpr (AtomicOut) {
        if (NB_g <= 0) continue;
      }
    }
    const int64_t tile_offs = static_cast<int64_t>(tile) * NB_g * TB;
    const uint8_t* w = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptrs[g])) + tile_offs;
    const int end = starts[g + 1];
    for (int ec = starts[g]; ec < end;) {
      const int rem = end - ec;
      const int nc = min(rem, 16);
      const int next_ec = ec + nc;
      if (nc <= 2) {
        const int i0 = IsDown ? ec : __ldg(cell_row + ec);
        const int i1 = (nc == 2) ? (IsDown ? (ec + 1) : __ldg(cell_row + ec + 1)) : i0;
        const VtqAct128* a0_base = xq + static_cast<int64_t>(i0) * stride_NB;
        const VtqAct128* a1_base = xq + static_cast<int64_t>(i1) * stride_NB;
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
        for (int b = 0; b < NB_g; ++b) {
          float d;
          uint32_t mw[8];
          direct_decode_reg<VTYPE>(w + static_cast<int64_t>(b) * TB, lane, rbook, d, mw);
          const VtqAct128* a0 = a0_base + b;
          const int diff0 = direct_dot(mw, a0, q);
          acc0 += static_cast<float>(diff0) * (0.5f * d * __ldg(&a0->scale));
          if (nc == 2) {
            const VtqAct128* a1 = a1_base + b;
            const int diff1 = direct_dot(mw, a1, q);
            acc1 += static_cast<float>(diff1) * (0.5f * d * __ldg(&a1->scale));
          }
        }
        if (q == 0) {
          m5_vtq_emit<IsDown, AtomicOut>(out, cell_row, cell_w, M, ec, row + j, acc0);
          if (nc == 2) m5_vtq_emit<IsDown, AtomicOut>(out, cell_row, cell_w, M, ec + 1, row + j, acc1);
        }
      } else if (nc <= 8) {
        const int src = ec + (j < nc ? j : 0);
        const int id = IsDown ? src : __ldg(cell_row + src);
        const VtqAct128* ax_base = xq + static_cast<int64_t>(id) * stride_NB;
        float acc[8] = {};
#pragma unroll 1
        for (int b = 0; b < NB_g; ++b) {
          const VtqAct128* ax = ax_base + b;
          const int4 p = __ldg(reinterpret_cast<const int4*>(ax->qs[q]));
          const int4 t = __ldg(reinterpret_cast<const int4*>(ax->qs[q]) + 1);
          const int32_t packed[8] = {p.x, p.y, p.z, p.w, t.x, t.y, t.z, t.w};
          const float sx = __ldg(&ax->scale);
          float d;
          uint32_t mw[8];
          direct_decode_reg<VTYPE>(w + static_cast<int64_t>(b) * TB, lane, rbook, d, mw);
          float sub[8] = {};
#pragma unroll
          for (int z = 0; z < 8; ++z) {
            uint32_t a0, a1, b0, b1;
            bytes4_to_half2x2_0x6000(mw[z], a0, a1);
            s8x4_to_half2x2(packed[z], b0, b1);
            vtq_mma_m8n8k4(sub, a0, a1, b0, b1);
          }
          const float sa = __shfl_sync(0xffffffffu, d, rr);
          const float sb = __shfl_sync(0xffffffffu, d, rr + 2);
#pragma unroll
          for (int z = 0; z < 4; ++z) {
            const int i = (z & 1) + 2 * (z & 2);
            const float scale = __shfl_sync(0xffffffffu, sx, ca + (z & 1) + 8 * (z & 2));
            acc[i]     = fmaf(sa * scale, sub[i],     acc[i]);
            acc[i + 2] = fmaf(sb * scale, sub[i + 2], acc[i + 2]);
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
          acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
          const int c = (lane & 2) + (i & 1) + (i & 4);
          if (q == 0 && c < nc) {
            m5_vtq_emit<IsDown, AtomicOut>(out, cell_row, cell_w, M, ec + c, row + ra + (i & 2), acc[i]);
          }
        }
      } else {
        const int nc1 = nc - 8;
        const int src0 = ec + j;
        const int src1 = ec + 8 + (j < nc1 ? j : 0);
        const int id0 = IsDown ? src0 : __ldg(cell_row + src0);
        const int id1 = IsDown ? src1 : __ldg(cell_row + src1);
        const VtqAct128* ax0_base = xq + static_cast<int64_t>(id0) * stride_NB;
        const VtqAct128* ax1_base = xq + static_cast<int64_t>(id1) * stride_NB;
        float acc0[8] = {}, acc1[8] = {};
#pragma unroll 1
        for (int b = 0; b < NB_g; ++b) {
          float d;
          uint32_t mw[8];
          direct_decode_reg<VTYPE>(w + static_cast<int64_t>(b) * TB, lane, rbook, d, mw);
          const float sa = __shfl_sync(0xffffffffu, d, rr);
          const float sb = __shfl_sync(0xffffffffu, d, rr + 2);
          // Half 0 (cells 0..7): reuse single sub[8] & pk[8] -> cuts register pressure without barriers!
          {
            const VtqAct128* ax0 = ax0_base + b;
            const int4 p0 = __ldg(reinterpret_cast<const int4*>(ax0->qs[q]));
            const int4 t0 = __ldg(reinterpret_cast<const int4*>(ax0->qs[q]) + 1);
            const int32_t pk0[8] = {p0.x, p0.y, p0.z, p0.w, t0.x, t0.y, t0.z, t0.w};
            const float sx0 = __ldg(&ax0->scale);
            float sub[8] = {};
#pragma unroll
            for (int z = 0; z < 8; ++z) {
              uint32_t a0, a1, b0, b1;
              bytes4_to_half2x2_0x6000(mw[z], a0, a1);
              s8x4_to_half2x2(pk0[z], b0, b1);
              vtq_mma_m8n8k4(sub, a0, a1, b0, b1);
            }
#pragma unroll
            for (int z = 0; z < 4; ++z) {
              const int i = (z & 1) + 2 * (z & 2);
              const int sl = ca + (z & 1) + 8 * (z & 2);
              const float sc0 = __shfl_sync(0xffffffffu, sx0, sl);
              acc0[i]     = fmaf(sa * sc0, sub[i],     acc0[i]);
              acc0[i + 2] = fmaf(sb * sc0, sub[i + 2], acc0[i + 2]);
            }
          }
          // Half 1 (cells 8..nc-1): reuses mw[8] already in registers + same sub[8] regs!
          {
            const VtqAct128* ax1 = ax1_base + b;
            const int4 p1 = __ldg(reinterpret_cast<const int4*>(ax1->qs[q]));
            const int4 t1 = __ldg(reinterpret_cast<const int4*>(ax1->qs[q]) + 1);
            const int32_t pk1[8] = {p1.x, p1.y, p1.z, p1.w, t1.x, t1.y, t1.z, t1.w};
            const float sx1 = __ldg(&ax1->scale);
            float sub[8] = {};
#pragma unroll
            for (int z = 0; z < 8; ++z) {
              uint32_t a0, a1, b0, b1;
              bytes4_to_half2x2_0x6000(mw[z], a0, a1);
              s8x4_to_half2x2(pk1[z], b0, b1);
              vtq_mma_m8n8k4(sub, a0, a1, b0, b1);
            }
#pragma unroll
            for (int z = 0; z < 4; ++z) {
              const int i = (z & 1) + 2 * (z & 2);
              const int sl = ca + (z & 1) + 8 * (z & 2);
              const float sc1 = __shfl_sync(0xffffffffu, sx1, sl);
              acc1[i]     = fmaf(sa * sc1, sub[i],     acc1[i]);
              acc1[i + 2] = fmaf(sb * sc1, sub[i + 2], acc1[i + 2]);
            }
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 4);
          acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 8);
          acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 4);
          acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 8);
          const int c = (lane & 2) + (i & 1) + (i & 4);
          if (q == 0) {
            m5_vtq_emit<IsDown, AtomicOut>(out, cell_row, cell_w, M, ec + c, row + ra + (i & 2), acc0[i]);
            if (c < nc1) m5_vtq_emit<IsDown, AtomicOut>(out, cell_row, cell_w, M, ec + 8 + c, row + ra + (i & 2), acc1[i]);
          }
        }
      }
      ec = next_ec;
    }
  }
}

// Helper for 1..4 HMMA 8-cell tiles (up to 32 cells per single VTQ weight load!) reading activations from
// 2-stage double-buffered cooperative 256-thread coalesced SMEM tile x_sm[2][32][17] (17 KB, ZERO bank conflicts!).
// Halves __syncthreads() per K-block and overlaps K-block b+1 HBM2 fetch with K-block b VTQ decode + HMMA!
template <int VTYPE, bool IsDown, bool AtomicOut, int NTILES>
__device__ __forceinline__ void m5_vtq_f16_smem_tile_pass(
    const uint8_t* __restrict__ w, bool valid_tile, const DirectRegBook<VTYPE>& rbook,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const uint4* __restrict__ x_qp_u4, uint4 (&x_sm)[2][32][17], int (&sh_ids)[32],
    int ec, int nc, int NB_g, int stride_NB, int M, int row,
    int tid, int lane, int q, int j, int ra, float* __restrict__ out) {
  using namespace vx::quant::vtq;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  if (tid < nc) {
    sh_ids[tid] = IsDown ? (ec + tid) : __ldg(cell_row + ec + tid);
  }
  __syncthreads();

  float acc[NTILES][8];
#pragma unroll
  for (int t = 0; t < NTILES; ++t) {
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;
  }

  const int total_u4 = nc << 4;  // nc * 16 uint4s = nc * 256 B
  if (NB_g > 0) {
    // Stage 0 preload (b = 0) into x_sm[0]
    for (int idx = tid; idx < total_u4; idx += 256) {
      const int c_loc = idx >> 4;
      const int u4_i = idx & 15;
      const int id = sh_ids[c_loc];
      x_sm[0][c_loc][u4_i] = __ldg(x_qp_u4 + static_cast<int64_t>(id) * stride_NB * 16 + u4_i);
    }
    __syncthreads();

#pragma unroll 1
    for (int b = 0; b < NB_g; ++b) {
      const int cur_s = b & 1;
      const int nxt_s = cur_s ^ 1;
      // 1. Issue coalesced loads for K-block b+1 into the alternate SMEM stage (overlaps with HMMA on cur_s!).
      if (b + 1 < NB_g) {
        const int bn = b + 1;
        for (int idx = tid; idx < total_u4; idx += 256) {
          const int c_loc = idx >> 4;
          const int u4_i = idx & 15;
          const int id = sh_ids[c_loc];
          x_sm[nxt_s][c_loc][u4_i] = __ldg(x_qp_u4 + (static_cast<int64_t>(id) * stride_NB + bn) * 16 + u4_i);
        }
      }

      // 2. All 8 warps decode their 8-row VTQ weight super-tile ONCE and run NTILES x 8 HMMA ops from x_sm[cur_s]!
      if (valid_tile) {
        float d;
        uint32_t mw[8];
        direct_decode_reg<VTYPE>(w + static_cast<int64_t>(b) * TB, lane, rbook, d, mw);
        const __half2 d_h2 = __float2half2_rn(d * 8.0f);
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          uint32_t a0_u, a1_u;
          bytes4_to_half2x2_0x6000(mw[z], a0_u, a1_u);
          const __half2 ha0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
          const __half2 ha1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
          const int u2_off = q * 8 + z;
#pragma unroll
          for (int t = 0; t < NTILES; ++t) {
            const int c_idx = min(t * 8 + j, nc - 1);
            const uint2 bv = reinterpret_cast<const uint2*>(x_sm[cur_s][c_idx])[u2_off];
            vtq_mma_m8n8k4(acc[t], a0, a1, bv.x, bv.y);
          }
        }
      }
      if (b + 1 < NB_g) __syncthreads();
    }
  }

  if (valid_tile) {
#pragma unroll
    for (int t = 0; t < NTILES; ++t) {
      const int rem_t = nc - t * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[t][i] += __shfl_xor_sync(0xffffffffu, acc[t][i], 4);
        acc[t][i] += __shfl_xor_sync(0xffffffffu, acc[t][i], 8);
        const int c = (lane & 2) + (i & 1) + (i & 4);
        if (q == 0 && c < rem_t) {
          m5_vtq_emit<IsDown, AtomicOut>(out, cell_row, cell_w, M, ec + t * 8 + c,
                                         row + ra + (i & 2), acc[t][i] * 0.125f);
        }
      }
    }
  }
}

// High-throughput Prefill VTQ HMMA kernel: 8 warps (64 rows) share ONE double-buffered 17 KB SMEM activation tile
// for up to 32 cells/pass in ONE single compressed VTQ weight read!
template <int VTYPE, bool IsDown, bool AtomicOut>
__global__ void __launch_bounds__(256, 2) m5_vtq_prefill_f16_kernel(
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts, int ng_host,
    const int* __restrict__ d_counts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const __half* __restrict__ x_rot_f16, int K, int M, float* __restrict__ out,
    const int32_t* __restrict__ g_ff) {
  using namespace vx::quant::vtq;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  __shared__ alignas(16) uint4 x_sm[2][32][17];  // 17 KB double-buffered (+16B stride pad -> 0 bank conflicts!)
  __shared__ int sh_ids[32];

  const int ng = d_counts ? d_counts[0] : ng_host;
  if (static_cast<int>(blockIdx.y) >= ng) return;

  const int stride_NB = K >> 7;
  const int m_tiles = M >> 3;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int cta_tile0 = static_cast<int>(blockIdx.x) * 8;
  const int tile = cta_tile0 + (tid >> 5);
  const bool valid_tile_base = (tile < m_tiles);

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);

  const int row = tile * 8;
  const int ra = (lane & 1) + 4 * (lane >> 4);
  const uint4* x_qp_u4 = reinterpret_cast<const uint4*>(x_rot_f16);

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    int NB_g = stride_NB;
    bool valid_tile = valid_tile_base;
    if constexpr (!IsDown) {
      if (g_ff) {
        const int m_tiles_g = __ldg(g_ff + g) >> 3;
        // CTA-uniform skip (ff_g % 128 == 0 => m_tiles_g % 16 == 0, divisible by 8 tiles/CTA).
        if (cta_tile0 >= m_tiles_g) continue;
        valid_tile = valid_tile_base && (tile < m_tiles_g);
      }
    } else {
      if (g_ff) {
        NB_g = __ldg(g_ff + g) >> 7;
      }
      if constexpr (AtomicOut) {
        if (NB_g <= 0) continue;
      }
    }
    const int64_t tile_offs = valid_tile ? (static_cast<int64_t>(tile) * NB_g * TB) : 0;
    const uint8_t* w = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptrs[g])) + tile_offs;
    const int end = starts[g + 1];
    for (int ec = starts[g]; ec < end;) {
      const int rem = end - ec;
      const int nc = min(rem, 32);
      if (nc <= 8) {
        m5_vtq_f16_smem_tile_pass<VTYPE, IsDown, AtomicOut, 1>(
            w, valid_tile, rbook, cell_row, cell_w, x_qp_u4, x_sm, sh_ids,
            ec, nc, NB_g, stride_NB, M, row, tid, lane, q, j, ra, out);
      } else if (nc <= 16) {
        m5_vtq_f16_smem_tile_pass<VTYPE, IsDown, AtomicOut, 2>(
            w, valid_tile, rbook, cell_row, cell_w, x_qp_u4, x_sm, sh_ids,
            ec, nc, NB_g, stride_NB, M, row, tid, lane, q, j, ra, out);
      } else if (nc <= 24) {
        m5_vtq_f16_smem_tile_pass<VTYPE, IsDown, AtomicOut, 3>(
            w, valid_tile, rbook, cell_row, cell_w, x_qp_u4, x_sm, sh_ids,
            ec, nc, NB_g, stride_NB, M, row, tid, lane, q, j, ra, out);
      } else {
        m5_vtq_f16_smem_tile_pass<VTYPE, IsDown, AtomicOut, 4>(
            w, valid_tile, rbook, cell_row, cell_w, x_qp_u4, x_sm, sh_ids,
            ec, nc, NB_g, stride_NB, M, row, tid, lane, q, j, ra, out);
      }
      ec += nc;
      if (ec < end) __syncthreads();
    }
    if (g + static_cast<int>(gridDim.y) < ng) __syncthreads();
  }
}

// Exact FP32 grouped VTQ kernel operating directly on Quadpair super-tiles + FP32 rotated activations.
template <int VTYPE, bool IsDown, bool AtomicOut>
__global__ void __launch_bounds__(128, 4) m5_vtq_exact_f32_kernel(
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts, int ng_host,
    const int* __restrict__ d_counts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const float* __restrict__ x_rot_qp, int K, int M, float* __restrict__ out,
    const int32_t* __restrict__ g_ff) {
  using namespace vx::quant::vtq;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  const int ng = d_counts ? d_counts[0] : ng_host;
  if (static_cast<int>(blockIdx.y) >= ng) return;

  const int stride_NB = K >> 7;
  const int m_tiles = M >> 3;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int tile = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);
  if (tile >= m_tiles) return;

  const int row = tile * 8;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    int NB_g = stride_NB;
    if constexpr (!IsDown) {
      if (g_ff) {
        const int ff_g = __ldg(g_ff + g);
        if (tile >= (ff_g >> 3)) continue;
      }
    } else {
      if (g_ff) {
        NB_g = __ldg(g_ff + g) >> 7;
      }
      if constexpr (AtomicOut) {
        if (NB_g <= 0) continue;
      }
    }
    const int64_t tile_offs = static_cast<int64_t>(tile) * NB_g * TB;
    const uint8_t* w = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptrs[g])) + tile_offs;
    const int end = starts[g + 1];
    for (int ec = starts[g]; ec < end; ++ec) {
      const int src_id = IsDown ? ec : __ldg(cell_row + ec);
      const float4* x4_base = reinterpret_cast<const float4*>(x_rot_qp) + static_cast<int64_t>(src_id) * stride_NB * 32;
      float acc = 0.0f;
#pragma unroll 1
      for (int b = 0; b < NB_g; ++b) {
        float d;
        uint32_t mw[8];
        direct_decode_reg<VTYPE>(w + static_cast<int64_t>(b) * TB, lane, rbook, d, mw);
        float blk_dot = 0.0f;
        const float4* bx = x4_base + static_cast<int64_t>(b) * 32 + q * 8;
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          float fw[4];
          bytes4_to_f32x4(mw[z], fw);
          const float4 xv = __ldg(bx + z);
          blk_dot += fw[0] * xv.x + fw[1] * xv.y + fw[2] * xv.z + fw[3] * xv.w;
        }
        blk_dot += __shfl_xor_sync(0xffffffffu, blk_dot, 4);
        blk_dot += __shfl_xor_sync(0xffffffffu, blk_dot, 8);
        acc += blk_dot * d;
      }
      if (q == 0) {
        if constexpr (IsDown) {
          const float wv = acc * __ldg(cell_w + ec);
          if constexpr (AtomicOut) {
            const int r_dst = __ldg(cell_row + ec);
            atomicAdd(out + static_cast<int64_t>(r_dst) * M + row + j, wv);
          } else {
            out[static_cast<int64_t>(ec) * M + row + j] = wv;
          }
        } else {
          out[static_cast<int64_t>(ec) * M + row + j] = acc;
        }
      }
    }
  }
}

inline void launch_m5_vtq_quant_act128(const float* x, VtqAct128* dst, int n_rows, int K, cudaStream_t s) {
  const int total_blks = n_rows * (K >> 7);
  if (total_blks <= 0) return;
  const int grid = (total_blks + 3) >> 2;
  m5_vtq_quant_act128_kernel<<<grid, 128, 0, s>>>(x, dst, n_rows, K);
}

inline void launch_m5_vtq_quant_act128_from_f16(const __half* x_f16, VtqAct128* dst, int n_rows, int K, cudaStream_t s) {
  const int total_blks = n_rows * (K >> 7);
  if (total_blks <= 0) return;
  const int grid = (total_blks + 3) >> 2;
  m5_vtq_quant_act128_from_f16_kernel<<<grid, 128, 0, s>>>(x_f16, dst, n_rows, K);
}

inline void launch_m5_vtq_relu2_quant_act128(const float* h, VtqAct128* dst, int n_cells, int K,
                                             float clamp_c, cudaStream_t s, const int* d_counts = nullptr,
                                             const int32_t* cell_nb = nullptr) {
  const int total_blks = n_cells * (K >> 7);
  if (total_blks <= 0) return;
  const int grid = (total_blks + 3) >> 2;
  m5_vtq_relu2_quant_act128_kernel<<<grid, 128, 0, s>>>(h, dst, n_cells, d_counts, K, clamp_c, cell_nb);
}

inline void launch_m5_vtq_rot_f32(const float* x, float* dst_qp, int n_rows, int K,
                                  bool apply_relu2, float clamp_c, cudaStream_t s,
                                  const int* d_counts = nullptr, const int32_t* cell_nb = nullptr) {
  const int total_blks = n_rows * (K >> 7);
  if (total_blks <= 0) return;
  const int grid = (total_blks + 3) >> 2;
  m5_vtq_rot_f32_kernel<<<grid, 128, 0, s>>>(x, dst_qp, n_rows, d_counts, K, apply_relu2, clamp_c, cell_nb);
}

inline void launch_m5_vtq_rot_f16(const float* x, __half* dst_qp_f16, int n_rows, int K,
                                  bool apply_relu2, float clamp_c, cudaStream_t s,
                                  const int* d_counts = nullptr, const int32_t* cell_nb = nullptr) {
  const int total_blks = n_rows * (K >> 7);
  if (total_blks <= 0) return;
  const int grid = (total_blks + 3) >> 2;
  m5_vtq_rot_f16_kernel<<<grid, 128, 0, s>>>(x, dst_qp_f16, n_rows, d_counts, K, apply_relu2, clamp_c, cell_nb);
}

inline void launch_m5_vtq_rot_f16_from_f16(const __half* x_f16, __half* dst_qp_f16, int n_rows, int K, cudaStream_t s) {
  const int total_blks = n_rows * (K >> 7);
  if (total_blks <= 0) return;
  const int grid = (total_blks + 3) >> 2;
  m5_vtq_rot_f16_from_f16_kernel<<<grid, 128, 0, s>>>(x_f16, dst_qp_f16, n_rows, K);
}

// ============================================================================================================
// Volta Tensor Core cuBLAS VTQ Prefill Helpers (Zero Extra Weight VRAM, 100% Ragged pad128 Native!)
// ============================================================================================================
// Decodes a Quadpair VTQ matrix [n_rows, nb_128 * 128] into FP16 scaled by 8.0f in the EXACT same
// (b, q, z, elem) quadpair K-order as `d_z_rot_f16` / `d_exp_h_rot_f16`, so `cublasGemmEx(..., alpha=0.125f)`
// matches `m5_vtq_prefill_f16_kernel` numerically while executing at full Volta Tensor Core throughput!
template <int VTYPE>
static __global__ void __launch_bounds__(256, 4) m5_vtq_dequant_qp_to_f16_kernel(
    const uint8_t* __restrict__ w_qp, __half* __restrict__ dst_f16, int n_rows, int nb_128) {
  using namespace vx::quant::vtq;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  const int warp_global = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int total_tiles = (n_rows >> 3) * nb_128;
  if (warp_global >= total_tiles) return;

  const int mt = warp_global / nb_128;
  const int b = warp_global - mt * nb_128;
  const int row = mt * 8 + lane_row(lane);
  const int q = lane_quadpair(lane);

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);
  float d_cur = 0.0f;
  uint32_t mw[8];
  direct_decode_reg<VTYPE>(w_qp + static_cast<size_t>(warp_global) * TB, lane, rbook, d_cur, mw);

  const __half2 d_h2 = __float2half2_rn(d_cur * 8.0f);
  uint2* dst_u2 = reinterpret_cast<uint2*>(dst_f16) +
                  (static_cast<size_t>(row) * static_cast<size_t>(nb_128) + static_cast<size_t>(b)) * 32ULL +
                  static_cast<size_t>(q) * 8ULL;
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    uint32_t a0_u, a1_u;
    bytes4_to_half2x2_0x6000(mw[z], a0_u, a1_u);
    const __half2 ha0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
    const __half2 ha1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
    dst_u2[z] = make_uint2(*reinterpret_cast<const uint32_t*>(&ha0),
                           *reinterpret_cast<const uint32_t*>(&ha1));
  }
}

static __global__ void __launch_bounds__(256, 4) m5_vtq_gather_f16_rows_vec8_kernel(
    const __half* __restrict__ src_f16, const int32_t* __restrict__ cell_rows,
    __half* __restrict__ dst_f16, int nc, int K) {
  const int row = static_cast<int>(blockIdx.y);
  if (row >= nc) return;
  const int id = __ldg(cell_rows + row);
  const int vec_cols = K >> 3;  // 8 FP16 per uint4
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (c >= vec_cols) return;
  const uint4* s = reinterpret_cast<const uint4*>(src_f16 + static_cast<size_t>(id) * static_cast<size_t>(K));
  uint4* d = reinterpret_cast<uint4*>(dst_f16 + static_cast<size_t>(row) * static_cast<size_t>(K));
  d[c] = __ldg(s + c);
}

static __global__ void __launch_bounds__(256, 4) m5_vtq_scatter_weighted_add_f32_kernel(
    const float* __restrict__ src_f32, const int32_t* __restrict__ cell_rows,
    const float* __restrict__ cell_w, float* __restrict__ z_out, int nc, int D_lat) {
  const int row = static_cast<int>(blockIdx.y);
  if (row >= nc) return;
  const int id = __ldg(cell_rows + row);
  const float w = __ldg(cell_w + row);
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (c >= D_lat) return;
  const float v = src_f32[static_cast<size_t>(row) * static_cast<size_t>(D_lat) + static_cast<size_t>(c)] * w;
  atomicAdd(&z_out[static_cast<size_t>(id) * static_cast<size_t>(D_lat) + static_cast<size_t>(c)], v);
}

inline void launch_m5_vtq_dequant_qp_to_f16(int vtype, const uint8_t* w_qp, __half* dst_f16,
                                            int n_rows, int K, cudaStream_t s) {
  using namespace vx::quant::vtq;
  if (n_rows <= 0 || K <= 0) return;
  const int nb_128 = K >> 7;
  const int total_tiles = (n_rows >> 3) * nb_128;
  const unsigned grd = static_cast<unsigned>((total_tiles + 7) >> 3);
  switch (vtype) {
    case kVTQ_T2:   m5_vtq_dequant_qp_to_f16_kernel<kVTQ_T2><<<grd, 256, 0, s>>>(w_qp, dst_f16, n_rows, nb_128); break;
    case kVTQ_T2P5: m5_vtq_dequant_qp_to_f16_kernel<kVTQ_T2P5><<<grd, 256, 0, s>>>(w_qp, dst_f16, n_rows, nb_128); break;
    case kVTQ_T3:   m5_vtq_dequant_qp_to_f16_kernel<kVTQ_T3><<<grd, 256, 0, s>>>(w_qp, dst_f16, n_rows, nb_128); break;
    case kVTQ_T3P5: m5_vtq_dequant_qp_to_f16_kernel<kVTQ_T3P5><<<grd, 256, 0, s>>>(w_qp, dst_f16, n_rows, nb_128); break;
    case kVTQ_T4:   m5_vtq_dequant_qp_to_f16_kernel<kVTQ_T4><<<grd, 256, 0, s>>>(w_qp, dst_f16, n_rows, nb_128); break;
    case kVTQ_T5:   m5_vtq_dequant_qp_to_f16_kernel<kVTQ_T5><<<grd, 256, 0, s>>>(w_qp, dst_f16, n_rows, nb_128); break;
    default:
      ::vx::fail("mistral5: unsupported VTQ type {} in dequant_qp_to_f16", vtype);
  }
}

inline void launch_m5_vtq_gather_f16_rows(const __half* src_f16, const int32_t* cell_rows,
                                          __half* dst_f16, int nc, int K, cudaStream_t s) {
  if (nc <= 0 || K <= 0) return;
  const dim3 grd(static_cast<unsigned>(((K >> 3) + 255) / 256), static_cast<unsigned>(nc));
  m5_vtq_gather_f16_rows_vec8_kernel<<<grd, 256, 0, s>>>(src_f16, cell_rows, dst_f16, nc, K);
}

inline void launch_m5_vtq_scatter_weighted_add_f32(const float* src_f32, const int32_t* cell_rows,
                                                   const float* cell_w, float* z_out, int nc, int D_lat,
                                                   cudaStream_t s) {
  if (nc <= 0 || D_lat <= 0) return;
  const dim3 grd(static_cast<unsigned>((D_lat + 255) / 256), static_cast<unsigned>(nc));
  m5_vtq_scatter_weighted_add_f32_kernel<<<grd, 256, 0, s>>>(src_f32, cell_rows, cell_w, z_out, nc, D_lat);
}

template <bool IsDown, bool AtomicOut>
inline void launch_m5_vtq_prefill_f16_dispatch(int vtype, int ng_max, int K, int M, cudaStream_t s,
                                               const uint64_t* ptrs, const int* starts, const int* d_counts,
                                               const int* cell_row, const float* cell_w,
                                               const __half* x_rot_f16, float* out,
                                               const int32_t* g_ff = nullptr) {
  if (ng_max <= 0 || M <= 0 || K <= 0) return;
  const int m_tiles = M >> 3;
  const int gx = (m_tiles + 7) >> 3;  // 8 warps = 64 output rows per CTA sharing 8.5 KB coalesced SMEM tile!
  const int gy = std::min(ng_max, 128);
  const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
  switch (vtype) {
    case vx::quant::vtq::kVTQ_T2:
      m5_vtq_prefill_f16_kernel<vx::quant::vtq::kVTQ_T2, IsDown, AtomicOut><<<grid, 256, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_f16, K, M, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T2P5:
      m5_vtq_prefill_f16_kernel<vx::quant::vtq::kVTQ_T2P5, IsDown, AtomicOut><<<grid, 256, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_f16, K, M, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T3:
      m5_vtq_prefill_f16_kernel<vx::quant::vtq::kVTQ_T3, IsDown, AtomicOut><<<grid, 256, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_f16, K, M, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T3P5:
      m5_vtq_prefill_f16_kernel<vx::quant::vtq::kVTQ_T3P5, IsDown, AtomicOut><<<grid, 256, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_f16, K, M, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T4:
      m5_vtq_prefill_f16_kernel<vx::quant::vtq::kVTQ_T4, IsDown, AtomicOut><<<grid, 256, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_f16, K, M, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T5:
      m5_vtq_prefill_f16_kernel<vx::quant::vtq::kVTQ_T5, IsDown, AtomicOut><<<grid, 256, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_f16, K, M, out, g_ff);
      break;
    default:
      ::vx::fail("mistral5: unsupported VTQ routed expert type {} ({})",
                 ::vx::ggml_type_name(static_cast<uint32_t>(vtype)), vtype);
  }
}

template <bool IsDown, bool AtomicOut>
inline void launch_m5_vtq_grouped_dispatch(int vtype, int ng_max, int K, int M, cudaStream_t s,
                                           const uint64_t* ptrs, const int* starts, const int* d_counts,
                                           const int* cell_row, const float* cell_w,
                                           const VtqAct128* xq, float* out,
                                           const int32_t* g_ff = nullptr) {
  if (ng_max <= 0 || M <= 0 || K <= 0) return;
  const int m_tiles = M >> 3;
  const int gx = (m_tiles + 3) >> 2;
  const int gy = std::min(ng_max, 128);
  const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
  switch (vtype) {
    case vx::quant::vtq::kVTQ_T2:
      m5_vtq_grouped_kernel<vx::quant::vtq::kVTQ_T2, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T2P5:
      m5_vtq_grouped_kernel<vx::quant::vtq::kVTQ_T2P5, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T3:
      m5_vtq_grouped_kernel<vx::quant::vtq::kVTQ_T3, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T3P5:
      m5_vtq_grouped_kernel<vx::quant::vtq::kVTQ_T3P5, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T4:
      m5_vtq_grouped_kernel<vx::quant::vtq::kVTQ_T4, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T5:
      m5_vtq_grouped_kernel<vx::quant::vtq::kVTQ_T5, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out, g_ff);
      break;
    default:
      ::vx::fail("mistral5: unsupported VTQ routed expert type {} ({})",
                 ::vx::ggml_type_name(static_cast<uint32_t>(vtype)), vtype);
  }
}

template <bool IsDown, bool AtomicOut>
inline void launch_m5_vtq_exact_dispatch(int vtype, int ng_max, int K, int M, cudaStream_t s,
                                         const uint64_t* ptrs, const int* starts, const int* d_counts,
                                         const int* cell_row, const float* cell_w,
                                         const float* x_rot_qp, float* out,
                                         const int32_t* g_ff = nullptr) {
  if (ng_max <= 0 || M <= 0 || K <= 0) return;
  const int m_tiles = M >> 3;
  const int gx = (m_tiles + 3) >> 2;
  const int gy = std::min(ng_max, 128);
  const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
  switch (vtype) {
    case vx::quant::vtq::kVTQ_T2:
      m5_vtq_exact_f32_kernel<vx::quant::vtq::kVTQ_T2, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_qp, K, M, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T2P5:
      m5_vtq_exact_f32_kernel<vx::quant::vtq::kVTQ_T2P5, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_qp, K, M, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T3:
      m5_vtq_exact_f32_kernel<vx::quant::vtq::kVTQ_T3, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_qp, K, M, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T3P5:
      m5_vtq_exact_f32_kernel<vx::quant::vtq::kVTQ_T3P5, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_qp, K, M, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T4:
      m5_vtq_exact_f32_kernel<vx::quant::vtq::kVTQ_T4, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_qp, K, M, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T5:
      m5_vtq_exact_f32_kernel<vx::quant::vtq::kVTQ_T5, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_qp, K, M, out, g_ff);
      break;
    default:
      ::vx::fail("mistral5: unsupported VTQ routed expert type {} ({})",
                 ::vx::ggml_type_name(static_cast<uint32_t>(vtype)), vtype);
  }
}

template <bool IsDown, bool AtomicOut, int KS>
inline void launch_m5_vtq_decode_dispatch(int vtype, int ng_max, int K, int M, cudaStream_t s,
                                          const uint64_t* ptrs, const int* starts, const int* d_counts,
                                          const int* cell_row, const float* cell_w,
                                          const VtqAct128* xq, float* out,
                                          const int32_t* g_ff = nullptr) {
  if (ng_max <= 0 || M <= 0 || K <= 0) return;
  const int m_tiles = M >> 3;
  const int gx = (m_tiles + 3) >> 2;
  const int gy = std::min(ng_max, 128);
  const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy), static_cast<unsigned>(KS));
  switch (vtype) {
    case vx::quant::vtq::kVTQ_T2:
      m5_vtq_decode_kernel<vx::quant::vtq::kVTQ_T2, IsDown, AtomicOut, KS><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T2P5:
      m5_vtq_decode_kernel<vx::quant::vtq::kVTQ_T2P5, IsDown, AtomicOut, KS><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T3:
      m5_vtq_decode_kernel<vx::quant::vtq::kVTQ_T3, IsDown, AtomicOut, KS><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T3P5:
      m5_vtq_decode_kernel<vx::quant::vtq::kVTQ_T3P5, IsDown, AtomicOut, KS><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T4:
      m5_vtq_decode_kernel<vx::quant::vtq::kVTQ_T4, IsDown, AtomicOut, KS><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T5:
      m5_vtq_decode_kernel<vx::quant::vtq::kVTQ_T5, IsDown, AtomicOut, KS><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out, g_ff);
      break;
    default:
      ::vx::fail("mistral5: unsupported VTQ routed expert type {} ({})",
                 ::vx::ggml_type_name(static_cast<uint32_t>(vtype)), vtype);
  }
}

inline void launch_m5_vtq_up(int vtype, int ng_max, int K, int M, cudaStream_t s,
                             const uint64_t* ptr_up, const int* starts, const int* cell_row,
                             const VtqAct128* xq, float* h_out, const int* d_counts = nullptr,
                             bool decode_fast = false, const int32_t* g_ff = nullptr) {
  if (decode_fast) {
    launch_m5_vtq_decode_dispatch<false, false, 1>(vtype, ng_max, K, M, s, ptr_up, starts, d_counts,
                                                   cell_row, nullptr, xq, h_out, g_ff);
  } else {
    launch_m5_vtq_grouped_dispatch<false, false>(vtype, ng_max, K, M, s, ptr_up, starts, d_counts,
                                                 cell_row, nullptr, xq, h_out, g_ff);
  }
}

inline void launch_m5_vtq_down(int vtype, int ng_max, int K, int M, bool atomic_out, cudaStream_t s,
                               const uint64_t* ptr_down, const int* starts,
                               const int* cell_row, const float* cell_w,
                               const VtqAct128* hq, float* z_out, const int* d_counts = nullptr,
                               bool decode_fast = false, const int32_t* g_ff = nullptr) {
  if (decode_fast) {
    if (atomic_out) {
      // Split-K KS=4 on M=768/1536, K>=2048 turns 24..48 CTAs into 96..192 CTAs/expert -> saturates all 80 V100 SMs!
      if ((K >> 7) >= 16) {
        launch_m5_vtq_decode_dispatch<true, true, 4>(vtype, ng_max, K, M, s, ptr_down, starts, d_counts,
                                                     cell_row, cell_w, hq, z_out, g_ff);
      } else {
        launch_m5_vtq_decode_dispatch<true, true, 1>(vtype, ng_max, K, M, s, ptr_down, starts, d_counts,
                                                     cell_row, cell_w, hq, z_out, g_ff);
      }
    } else {
      launch_m5_vtq_decode_dispatch<true, false, 1>(vtype, ng_max, K, M, s, ptr_down, starts, d_counts,
                                                    cell_row, cell_w, hq, z_out, g_ff);
    }
    return;
  }
  if (atomic_out) {
    launch_m5_vtq_grouped_dispatch<true, true>(vtype, ng_max, K, M, s, ptr_down, starts, d_counts,
                                               cell_row, cell_w, hq, z_out, g_ff);
  } else {
    launch_m5_vtq_grouped_dispatch<true, false>(vtype, ng_max, K, M, s, ptr_down, starts, d_counts,
                                                cell_row, cell_w, hq, z_out, g_ff);
  }
}

inline void launch_m5_vtq_up_exact(int vtype, int ng_max, int K, int M, cudaStream_t s,
                                   const uint64_t* ptr_up, const int* starts, const int* cell_row,
                                   const float* x_rot_qp, float* h_out, const int* d_counts = nullptr,
                                   const int32_t* g_ff = nullptr) {
  launch_m5_vtq_exact_dispatch<false, false>(vtype, ng_max, K, M, s, ptr_up, starts, d_counts,
                                             cell_row, nullptr, x_rot_qp, h_out, g_ff);
}

inline void launch_m5_vtq_down_exact(int vtype, int ng_max, int K, int M, bool atomic_out, cudaStream_t s,
                                     const uint64_t* ptr_down, const int* starts,
                                     const int* cell_row, const float* cell_w,
                                     const float* h_rot_qp, float* z_out, const int* d_counts = nullptr,
                                     const int32_t* g_ff = nullptr) {
  if (atomic_out) {
    launch_m5_vtq_exact_dispatch<true, true>(vtype, ng_max, K, M, s, ptr_down, starts, d_counts,
                                             cell_row, cell_w, h_rot_qp, z_out, g_ff);
  } else {
    launch_m5_vtq_exact_dispatch<true, false>(vtype, ng_max, K, M, s, ptr_down, starts, d_counts,
                                              cell_row, cell_w, h_rot_qp, z_out, g_ff);
  }
}

inline void launch_m5_vtq_up_f16(int vtype, int ng_max, int K, int M, cudaStream_t s,
                                 const uint64_t* ptr_up, const int* starts, const int* cell_row,
                                 const __half* x_rot_f16, float* h_out, const int* d_counts = nullptr,
                                 const int32_t* g_ff = nullptr) {
  launch_m5_vtq_prefill_f16_dispatch<false, false>(vtype, ng_max, K, M, s, ptr_up, starts, d_counts,
                                                   cell_row, nullptr, x_rot_f16, h_out, g_ff);
}

inline void launch_m5_vtq_down_f16(int vtype, int ng_max, int K, int M, bool atomic_out, cudaStream_t s,
                                   const uint64_t* ptr_down, const int* starts,
                                   const int* cell_row, const float* cell_w,
                                   const __half* h_rot_f16, float* z_out, const int* d_counts = nullptr,
                                   const int32_t* g_ff = nullptr) {
  if (atomic_out) {
    launch_m5_vtq_prefill_f16_dispatch<true, true>(vtype, ng_max, K, M, s, ptr_down, starts, d_counts,
                                                   cell_row, cell_w, h_rot_f16, z_out, g_ff);
  } else {
    launch_m5_vtq_prefill_f16_dispatch<true, false>(vtype, ng_max, K, M, s, ptr_down, starts, d_counts,
                                                    cell_row, cell_w, h_rot_f16, z_out, g_ff);
  }
}

// Fast GPU canonical-raw -> Quadpair super-tile swizzler (1 warp per [8 x 128] super-tile, ~4 us per expert!).
// Used for async S3 hot-expert VRAM cache promotions & S3 prefill streaming (keeps host RAM in contiguous raw VTQ!).
template <int TYPE>
static __global__ void __launch_bounds__(256) m5_vtq_swizzle_raw_to_qp_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int M, int nb) {
  using namespace vx::quant::vtq;
  constexpr int BB = Traits<TYPE>::kBlockBytes;
  constexpr int TB = Traits<TYPE>::kTileBytes;
  const int m_tiles = M >> 3;
  const int warp_g = (static_cast<int>(blockIdx.x) << 3) + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int total_tiles = m_tiles * nb;
  if (warp_g >= total_tiles) return;

  const int mt = warp_g / nb;
  const int b = warp_g - mt * nb;
  const int64_t src_row_stride = static_cast<int64_t>(nb) * BB;
  uint8_t* td = dst + static_cast<int64_t>(warp_g) * TB;

  // 1) 16B scale plane: 8 x fp16 d[j]
  if (lane < 8) {
    const uint8_t* sb = src + static_cast<int64_t>(mt * 8 + lane) * src_row_stride + static_cast<int64_t>(b) * BB;
    reinterpret_cast<uint16_t*>(td)[lane] = *reinterpret_cast<const uint16_t*>(sb);
  }

  // 2) Coalesced payload planes indexed by Volta mma.m8n8k4 lane 0..31 (2B-safe unaligned reads from raw VTQ)
  const int j = lane_row(lane);
  const int q = lane_quadpair(lane);
  const uint8_t* pay_s = src + static_cast<int64_t>(mt * 8 + j) * src_row_stride + static_cast<int64_t>(b) * BB + 2;
  uint8_t* pay_d = td + 16;

  auto ld_u32_2b = [](const uint8_t* p) -> uint32_t {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
  };
  auto ld_u64_2b = [&](const uint8_t* p) -> uint2 {
    return make_uint2(ld_u32_2b(p), ld_u32_2b(p + 4));
  };

  if constexpr (TYPE == kVTQ_T2) {
    reinterpret_cast<uint2*>(pay_d)[lane] = ld_u64_2b(pay_s + q * 8);
  } else if constexpr (TYPE == kVTQ_T2P5) {
    reinterpret_cast<uint2*>(pay_d)[lane] = ld_u64_2b(pay_s + q * 8);
    reinterpret_cast<uint16_t*>(pay_d + 256)[lane] = *reinterpret_cast<const uint16_t*>(pay_s + 32 + q * 2);
  } else if constexpr (TYPE == kVTQ_T3) {
    reinterpret_cast<uint2*>(pay_d)[lane] = ld_u64_2b(pay_s + q * 8);
    reinterpret_cast<uint32_t*>(pay_d + 256)[lane] = ld_u32_2b(pay_s + 32 + q * 4);
  } else if constexpr (TYPE == kVTQ_T3P5) {
    reinterpret_cast<uint2*>(pay_d)[lane] = ld_u64_2b(pay_s + q * 8);
    reinterpret_cast<uint32_t*>(pay_d + 256)[lane] = ld_u32_2b(pay_s + 32 + q * 4);
    reinterpret_cast<uint16_t*>(pay_d + 384)[lane] = *reinterpret_cast<const uint16_t*>(pay_s + 48 + q * 2);
  } else if constexpr (TYPE == kVTQ_T4) {
    const uint2 lo = ld_u64_2b(pay_s + q * 16);
    const uint2 hi = ld_u64_2b(pay_s + q * 16 + 8);
    reinterpret_cast<uint4*>(pay_d)[lane] = make_uint4(lo.x, lo.y, hi.x, hi.y);
  } else {
    const uint2 lo = ld_u64_2b(pay_s + q * 16);
    const uint2 hi = ld_u64_2b(pay_s + q * 16 + 8);
    reinterpret_cast<uint4*>(pay_d)[lane] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    reinterpret_cast<uint32_t*>(pay_d + 512)[lane] = ld_u32_2b(pay_s + 64 + q * 4);
  }
}

inline void launch_m5_vtq_swizzle_raw_to_qp(int vtype, const uint8_t* d_raw, uint8_t* d_qp,
                                            int M, int K, cudaStream_t s) {
  using namespace vx::quant::vtq;
  if (M == 0 || K == 0) return;
  if (M < 0 || K < 0 || (M & 7) != 0 || (K & 127) != 0) {
    fail("mistral5: invalid GPU VTQ swizzle shape M={} K={}", M, K);
  }
  const int nb = K >> 7;
  const int total_tiles = (M >> 3) * nb;
  const int grid = (total_tiles + 7) >> 3;
  switch (vtype) {
    case kVTQ_T2:   m5_vtq_swizzle_raw_to_qp_kernel<kVTQ_T2><<<grid, 256, 0, s>>>(d_raw, d_qp, M, nb); break;
    case kVTQ_T2P5: m5_vtq_swizzle_raw_to_qp_kernel<kVTQ_T2P5><<<grid, 256, 0, s>>>(d_raw, d_qp, M, nb); break;
    case kVTQ_T3:   m5_vtq_swizzle_raw_to_qp_kernel<kVTQ_T3><<<grid, 256, 0, s>>>(d_raw, d_qp, M, nb); break;
    case kVTQ_T3P5: m5_vtq_swizzle_raw_to_qp_kernel<kVTQ_T3P5><<<grid, 256, 0, s>>>(d_raw, d_qp, M, nb); break;
    case kVTQ_T4:   m5_vtq_swizzle_raw_to_qp_kernel<kVTQ_T4><<<grid, 256, 0, s>>>(d_raw, d_qp, M, nb); break;
    case kVTQ_T5:   m5_vtq_swizzle_raw_to_qp_kernel<kVTQ_T5><<<grid, 256, 0, s>>>(d_raw, d_qp, M, nb); break;
    default: fail("mistral5: unsupported VTQ type {} in GPU swizzle", vtype);
  }
}

// ============================================================================================================
// Wave 6C-2: Neuron-Major VTQ_NM W_dn (ReLU^2 50% Zero-Skip, ZERO Extra VRAM, ZERO Stack Spill on sm_70!)
//   - W_dn is stored as [F_exp, D_lat/128] canonical Layer-1 VTQ blocks rotated along D_lat (NOT F_exp).
//   - Fuses clamped_relu2(h, clamp_c) + cooperative warp-ballot active-neuron compaction + 8-neuron-parallel
//     32-lane VtqSmemLut<VTYPE> decoding + WHT-domain FP32 accumulation + ONE in-register rot128_2x64_inv_in_reg
//     epilogue per 128-dim output block!
//   - Eliminates activation quantization/rotation pass on d_exp_h AND cuts W_dn HBM2 traffic by ~50%!
// ============================================================================================================

__device__ __forceinline__ void m5_rot128_2x64_inv_in_reg(
    float& v0, float& v1, float& v2, float& v3, int lane) {
#if defined(__CUDA_ARCH__)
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
  v0 = __fmul_rn(v0, vx::quant::vtq::kInvSqrt64);
  v1 = __fmul_rn(v1, vx::quant::vtq::kInvSqrt64);
  v2 = __fmul_rn(v2, vx::quant::vtq::kInvSqrt64);
  v3 = __fmul_rn(v3, vx::quant::vtq::kInvSqrt64);

  const uint32_t sm = (vx::quant::vtq::sign64_word(sub16 >> 3) >> ((sub16 & 7) * 4)) & 0xFu;
  if (sm & 1u) v0 = -v0;
  if (sm & 2u) v1 = -v1;
  if (sm & 4u) v2 = -v2;
  if (sm & 8u) v3 = -v3;
#else
  (void)v0; (void)v1; (void)v2; (void)v3; (void)lane;
#endif
}

__device__ __forceinline__ uint16_t m5_nm_ld_u16(const uint8_t* p) {
  return __ldg(reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ uint32_t m5_nm_ld_u32_2b(const uint8_t* p) {
  const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
  return static_cast<uint32_t>(__ldg(h)) | (static_cast<uint32_t>(__ldg(h + 1)) << 16);
}

// 0-I2F exact magic-float unpack of 4 VTQ codebook bytes `0.5 * (m - 128)` -> FP32 FMA into float4.
__device__ __forceinline__ void m5_nm_fma4(uint32_t m4, float a_s, float4& acc) {
#if defined(__CUDA_ARCH__)
  constexpr float kBias = -4194368.0f;  // -(2^22 + 0.5 * 128)
  const float w0 = __fadd_rn(__uint_as_float(__byte_perm(m4, 0x4A80u, 0x5460u)), kBias);
  const float w1 = __fadd_rn(__uint_as_float(__byte_perm(m4, 0x4A80u, 0x5461u)), kBias);
  const float w2 = __fadd_rn(__uint_as_float(__byte_perm(m4, 0x4A80u, 0x5462u)), kBias);
  const float w3 = __fadd_rn(__uint_as_float(__byte_perm(m4, 0x4A80u, 0x5463u)), kBias);
  acc.x = __fmaf_rn(a_s, w0, acc.x);
  acc.y = __fmaf_rn(a_s, w1, acc.y);
  acc.z = __fmaf_rn(a_s, w2, acc.z);
  acc.w = __fmaf_rn(a_s, w3, acc.w);
#else
  float fw[4];
  vx::quant::vtq::bytes4_to_f32x4(m4, fw);
  acc.x += a_s * fw[0];
  acc.y += a_s * fw[1];
  acc.z += a_s * fw[2];
  acc.w += a_s * fw[3];
#endif
}

__device__ __forceinline__ float4 m5_nm_bytes4_to_f4(uint32_t m4) {
#if defined(__CUDA_ARCH__)
  constexpr float kBias = -4194368.0f;
  return make_float4(
      __fadd_rn(__uint_as_float(__byte_perm(m4, 0x4A80u, 0x5460u)), kBias),
      __fadd_rn(__uint_as_float(__byte_perm(m4, 0x4A80u, 0x5461u)), kBias),
      __fadd_rn(__uint_as_float(__byte_perm(m4, 0x4A80u, 0x5462u)), kBias),
      __fadd_rn(__uint_as_float(__byte_perm(m4, 0x4A80u, 0x5463u)), kBias));
#else
  float fw[4];
  vx::quant::vtq::bytes4_to_f32x4(m4, fw);
  return make_float4(fw[0], fw[1], fw[2], fw[3]);
#endif
}

template <int VTYPE>
__device__ __forceinline__ void m5_nm_load_canon_slice_raw(
    const uint8_t* blk, int q, float& d_out,
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t& h_pk) {
  using namespace vx::quant::vtq;
  d_out = f16_to_f32(m5_nm_ld_u16(blk));
  const uint8_t* pay = blk + 2;
  h_pk = 0u;
  if constexpr (VTYPE == kVTQ_T2) {
    const uint32_t w01 = m5_nm_ld_u32_2b(pay + q * 8);
    const uint32_t w23 = m5_nm_ld_u32_2b(pay + q * 8 + 4);
    r0 = w01 & 0xFFFFu; r1 = w01 >> 16; r2 = w23 & 0xFFFFu; r3 = w23 >> 16;
  } else if constexpr (VTYPE == kVTQ_T2P5) {
    const uint32_t w01 = m5_nm_ld_u32_2b(pay + q * 8);
    const uint32_t w23 = m5_nm_ld_u32_2b(pay + q * 8 + 4);
    h_pk = static_cast<uint32_t>(m5_nm_ld_u16(pay + 32 + q * 2));
    r0 = w01 & 0xFFFFu; r1 = w01 >> 16; r2 = w23 & 0xFFFFu; r3 = w23 >> 16;
  } else if constexpr (VTYPE == kVTQ_T3) {
    const uint32_t w01 = m5_nm_ld_u32_2b(pay + q * 8);
    const uint32_t w23 = m5_nm_ld_u32_2b(pay + q * 8 + 4);
    const uint32_t hi32 = m5_nm_ld_u32_2b(pay + 32 + q * 4);
    r0 = (w01 & 0xFFFFu) | ((hi32 & 0xFFu) << 16);
    r1 = (w01 >> 16)     | (((hi32 >> 8) & 0xFFu) << 16);
    r2 = (w23 & 0xFFFFu) | (((hi32 >> 16) & 0xFFu) << 16);
    r3 = (w23 >> 16)     | (((hi32 >> 24) & 0xFFu) << 16);
  } else if constexpr (VTYPE == kVTQ_T3P5) {
    const uint32_t w01 = m5_nm_ld_u32_2b(pay + q * 8);
    const uint32_t w23 = m5_nm_ld_u32_2b(pay + q * 8 + 4);
    const uint32_t mid32 = m5_nm_ld_u32_2b(pay + 32 + q * 4);
    h_pk = static_cast<uint32_t>(m5_nm_ld_u16(pay + 48 + q * 2));
    r0 = (w01 & 0xFFFFu) | ((mid32 & 0xFFu) << 16);
    r1 = (w01 >> 16)     | (((mid32 >> 8) & 0xFFu) << 16);
    r2 = (w23 & 0xFFFFu) | (((mid32 >> 16) & 0xFFu) << 16);
    r3 = (w23 >> 16)     | (((mid32 >> 24) & 0xFFu) << 16);
  } else if constexpr (VTYPE == kVTQ_T4) {
    r0 = m5_nm_ld_u32_2b(pay + q * 16);
    r1 = m5_nm_ld_u32_2b(pay + q * 16 + 4);
    r2 = m5_nm_ld_u32_2b(pay + q * 16 + 8);
    r3 = m5_nm_ld_u32_2b(pay + q * 16 + 12);
  } else {
    r0 = m5_nm_ld_u32_2b(pay + q * 16);
    r1 = m5_nm_ld_u32_2b(pay + q * 16 + 4);
    r2 = m5_nm_ld_u32_2b(pay + q * 16 + 8);
    r3 = m5_nm_ld_u32_2b(pay + q * 16 + 12);
    h_pk = m5_nm_ld_u32_2b(pay + 64 + q * 4);
  }
}

template <int VTYPE, bool STEP0>
__device__ __forceinline__ void m5_nm_decode_step_lut(
    uint32_t r, uint32_t h_ex, int& state, int lane,
    const vx::quant::vtq::VtqSmemLut<VTYPE>& sm, uint32_t& lo, uint32_t& hi) {
  using namespace vx::quant::vtq;
  (void)h_ex;
  const uint32_t sp = STEP0 ? 0x4040u : (0x4040u + static_cast<uint32_t>(state) * 0x1111u);
  if constexpr (VTYPE == kVTQ_T2) {
    const bool c = (r & 1u) != 0u;
    const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 3) & 1u) << 1));
    const uint32_t w = c ? ~r : r;
    const uint32_t u0 = (w >> 1) & 3u, u1 = (w >> 3) & 3u, u2 = (w >> 5) & 3u, u3 = (w >> 7) & 3u;
    const uint32_t u4 = (w >> 9) & 3u, u5 = (w >> 11) & 3u, u6 = (w >> 13) & 3u;
    const uint32_t u7 = (((w >> 15) & 1u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
    lo = lut4_smem_pk(sm.b2, lane, sp, u0, u1, u2, u3);
    hi = lut4_smem_pk(sm.b2, lane, sp, u4, u5, u6, u7);
    if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
    state = next_st;
  } else if constexpr (VTYPE == kVTQ_T2P5) {
    const bool c = (r & 1u) != 0u;
    const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 3) & 1u) << 1));
    const uint32_t b = c ? ~r : r, h = c ? ~h_ex : h_ex;
    const uint32_t u0 = ((b >> 1) & 3u) | ((h & 1u) << 2);
    const uint32_t u1 = ((b >> 3) & 3u) | (((h >> 1) & 1u) << 2);
    const uint32_t u2 = ((b >> 5) & 3u) | (((h >> 2) & 1u) << 2);
    const uint32_t u3 = ((b >> 7) & 3u) | (((h >> 3) & 1u) << 2);
    const uint32_t u4 = (b >> 9) & 3u, u5 = (b >> 11) & 3u, u6 = (b >> 13) & 3u;
    const uint32_t u7 = (((b >> 15) & 1u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
    lo = lut4_smem_pk(sm.b3, lane, sp, u0, u1, u2, u3);
    hi = lut4_smem_pk(sm.b2, lane, sp, u4, u5, u6, u7);
    if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
    state = next_st;
  } else if constexpr (VTYPE == kVTQ_T3) {
    const bool c = (r & 1u) != 0u;
    const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 4) & 1u) << 1));
    const uint32_t w = c ? ~r : r;
    const uint32_t u0 = (w >> 1) & 7u,  u1 = (w >> 4) & 7u,  u2 = (w >> 7) & 7u,  u3 = (w >> 10) & 7u;
    const uint32_t u4 = (w >> 13) & 7u, u5 = (w >> 16) & 7u, u6 = (w >> 19) & 7u;
    const uint32_t u7 = (((w >> 22) & 3u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
    lo = lut4_smem_pk(sm.b3, lane, sp, u0, u1, u2, u3);
    hi = lut4_smem_pk(sm.b3, lane, sp, u4, u5, u6, u7);
    if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
    state = next_st;
  } else if constexpr (VTYPE == kVTQ_T3P5) {
    const bool c = (r & 1u) != 0u;
    const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 4) & 1u) << 1));
    const uint32_t b = c ? ~r : r, h = c ? ~h_ex : h_ex;
    const uint32_t u0 = ((b >> 1) & 7u)  | ((h & 1u) << 3);
    const uint32_t u1 = ((b >> 4) & 7u)  | (((h >> 1) & 1u) << 3);
    const uint32_t u2 = ((b >> 7) & 7u)  | (((h >> 2) & 1u) << 3);
    const uint32_t u3 = ((b >> 10) & 7u) | (((h >> 3) & 1u) << 3);
    const uint32_t u4 = (b >> 13) & 7u, u5 = (b >> 16) & 7u, u6 = (b >> 19) & 7u;
    const uint32_t u7 = (((b >> 22) & 3u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
    lo = lut4_smem_pk(sm.b4, lane, sp, u0, u1, u2, u3);
    hi = lut4_smem_pk(sm.b3, lane, sp, u4, u5, u6, u7);
    if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
    state = next_st;
  } else if constexpr (VTYPE == kVTQ_T4) {
    const bool c = (r & 1u) != 0u;
    const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 5) & 1u) << 1));
    const uint32_t w = c ? ~r : r;
    const uint32_t u0 = (w >> 1) & 15u,  u1 = (w >> 5) & 15u,  u2 = (w >> 9) & 15u,  u3 = (w >> 13) & 15u;
    const uint32_t u4 = (w >> 17) & 15u, u5 = (w >> 21) & 15u, u6 = (w >> 25) & 15u;
    const uint32_t u7 = (((w >> 29) & 7u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
    lo = lut4_smem_pk(sm.b4, lane, sp, u0, u1, u2, u3);
    hi = lut4_smem_pk(sm.b4, lane, sp, u4, u5, u6, u7);
    if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
    state = next_st;
  } else {
    const bool c = (r & 1u) != 0u;
    const int next_st = static_cast<int>(((r >> 1) & 1u) | (((r >> 6) & 1u) << 1));
    const uint32_t lw = c ? ~r : r, hw = c ? ~h_ex : h_ex;
    const uint32_t u0 = (lw >> 1)  & 31u;
    const uint32_t u1 = (lw >> 6)  & 31u;
    const uint32_t u2 = (lw >> 11) & 31u;
    const uint32_t u3 = (lw >> 16) & 31u;
    const uint32_t u4 = (lw >> 21) & 31u;
    const uint32_t u5 = (lw >> 26) & 31u;
    const uint32_t u6 = ((lw >> 31) | (hw << 1)) & 31u;
    const uint32_t u7 = (((hw >> 4) & 15u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);
    lo = lut4_smem_pk(sm.b5, lane, sp, u0, u1, u2, u3);
    hi = lut4_smem_pk(sm.b5, lane, sp, u4, u5, u6, u7);
    if (c) { lo = (~lo) + 0x01010101u; hi = (~hi) + 0x01010101u; }
    state = next_st;
  }
}

__device__ __forceinline__ float m5_nm_reduce_ni8(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
  return v;
}

__device__ __forceinline__ void m5_nm_reduce_f4_ni8(float4& v) {
  v.x = m5_nm_reduce_ni8(v.x);
  v.y = m5_nm_reduce_ni8(v.y);
  v.z = m5_nm_reduce_ni8(v.z);
  v.w = m5_nm_reduce_ni8(v.w);
}

__device__ __forceinline__ void m5_nm_accum_step_multi(
    uint32_t lo, uint32_t hi, int col_base, int ni, int nc_blk,
    float as0, float as1, float as2, float as3, float* sy0, float* sy1, float* sy2, float* sy3) {
  const float4 wl = m5_nm_bytes4_to_f4(lo);
  const float4 wh = m5_nm_bytes4_to_f4(hi);
  // Cell 0 & Cell 1 always active in multi-cell path (nc_blk >= 2):
  {
    const float r0 = m5_nm_reduce_ni8(as0 * wl.x);
    const float r1 = m5_nm_reduce_ni8(as0 * wl.y);
    const float r2 = m5_nm_reduce_ni8(as0 * wl.z);
    const float r3 = m5_nm_reduce_ni8(as0 * wl.w);
    const float r4 = m5_nm_reduce_ni8(as0 * wh.x);
    const float r5 = m5_nm_reduce_ni8(as0 * wh.y);
    const float r6 = m5_nm_reduce_ni8(as0 * wh.z);
    const float r7 = m5_nm_reduce_ni8(as0 * wh.w);
    if (ni == 0) {
      sy0[col_base + 0] += r0; sy0[col_base + 1] += r1; sy0[col_base + 2] += r2; sy0[col_base + 3] += r3;
      sy0[col_base + 4] += r4; sy0[col_base + 5] += r5; sy0[col_base + 6] += r6; sy0[col_base + 7] += r7;
    }
  }
  {
    const float r0 = m5_nm_reduce_ni8(as1 * wl.x);
    const float r1 = m5_nm_reduce_ni8(as1 * wl.y);
    const float r2 = m5_nm_reduce_ni8(as1 * wl.z);
    const float r3 = m5_nm_reduce_ni8(as1 * wl.w);
    const float r4 = m5_nm_reduce_ni8(as1 * wh.x);
    const float r5 = m5_nm_reduce_ni8(as1 * wh.y);
    const float r6 = m5_nm_reduce_ni8(as1 * wh.z);
    const float r7 = m5_nm_reduce_ni8(as1 * wh.w);
    if (ni == 0) {
      sy1[col_base + 0] += r0; sy1[col_base + 1] += r1; sy1[col_base + 2] += r2; sy1[col_base + 3] += r3;
      sy1[col_base + 4] += r4; sy1[col_base + 5] += r5; sy1[col_base + 6] += r6; sy1[col_base + 7] += r7;
    }
  }
  if (nc_blk >= 3) {
    const float r0 = m5_nm_reduce_ni8(as2 * wl.x);
    const float r1 = m5_nm_reduce_ni8(as2 * wl.y);
    const float r2 = m5_nm_reduce_ni8(as2 * wl.z);
    const float r3 = m5_nm_reduce_ni8(as2 * wl.w);
    const float r4 = m5_nm_reduce_ni8(as2 * wh.x);
    const float r5 = m5_nm_reduce_ni8(as2 * wh.y);
    const float r6 = m5_nm_reduce_ni8(as2 * wh.z);
    const float r7 = m5_nm_reduce_ni8(as2 * wh.w);
    if (ni == 0) {
      sy2[col_base + 0] += r0; sy2[col_base + 1] += r1; sy2[col_base + 2] += r2; sy2[col_base + 3] += r3;
      sy2[col_base + 4] += r4; sy2[col_base + 5] += r5; sy2[col_base + 6] += r6; sy2[col_base + 7] += r7;
    }
  }
  if (nc_blk >= 4) {
    const float r0 = m5_nm_reduce_ni8(as3 * wl.x);
    const float r1 = m5_nm_reduce_ni8(as3 * wl.y);
    const float r2 = m5_nm_reduce_ni8(as3 * wl.z);
    const float r3 = m5_nm_reduce_ni8(as3 * wl.w);
    const float r4 = m5_nm_reduce_ni8(as3 * wh.x);
    const float r5 = m5_nm_reduce_ni8(as3 * wh.y);
    const float r6 = m5_nm_reduce_ni8(as3 * wh.z);
    const float r7 = m5_nm_reduce_ni8(as3 * wh.w);
    if (ni == 0) {
      sy3[col_base + 0] += r0; sy3[col_base + 1] += r1; sy3[col_base + 2] += r2; sy3[col_base + 3] += r3;
      sy3[col_base + 4] += r4; sy3[col_base + 5] += r5; sy3[col_base + 6] += r6; sy3[col_base + 7] += r7;
    }
  }
}

template <bool AtomicOut>
__device__ __forceinline__ void m5_nm_epilogue_emit_128(
    const float* sy, int lane, int ec, int b_out, int M,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w, float* __restrict__ out) {
  const float4 sv = *reinterpret_cast<const float4*>(sy + lane * 4);
  float v0 = sv.x, v1 = sv.y, v2 = sv.z, v3 = sv.w;
  m5_rot128_2x64_inv_in_reg(v0, v1, v2, v3, lane);
  const float cw = __ldg(cell_w + ec);
  v0 *= cw; v1 *= cw; v2 *= cw; v3 *= cw;
  const int col0 = b_out * 128 + lane * 4;
  if constexpr (AtomicOut) {
    const int r_dst = __ldg(cell_row + ec);
    float* dst = out + static_cast<int64_t>(r_dst) * M + col0;
    atomicAdd(dst + 0, v0);
    atomicAdd(dst + 1, v1);
    atomicAdd(dst + 2, v2);
    atomicAdd(dst + 3, v3);
  } else {
    (void)cell_row;
    *reinterpret_cast<float4*>(out + static_cast<int64_t>(ec) * M + col0) = make_float4(v0, v1, v2, v3);
  }
}

// Fused ReLU^2 active-neuron compaction + Neuron-Major VTQ_NM sparse Down kernel (128 threads = 4 warps/CTA).
//   - grid.x = (D_lat/128 + 3) / 4 (3 CTAs for D_lat=1536); grid.y = min(ng_max, 128); grid.z = KS (1, 2, or 4).
//   - cnt == 1 fast path (92.5% of R=4 decode experts): pure-register float4 a0..a7 accumulators (ZERO SMEM writes
//     in inner loop, ZERO local stack, 50% ReLU^2 zero-skip -> ~2x less HBM2 traffic!).
//   - cnt >= 2 union path: loads each union-active neuron row ONCE across up to 4 cells per tile!
template <int VTYPE, bool AtomicOut>
__global__ void __launch_bounds__(128, 4) m5_vtq_nm_down_sparse_kernel(
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts, int ng_host,
    const int* __restrict__ d_counts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const float* __restrict__ h_in, int K, int M, float clamp_c, float* __restrict__ out,
    const int32_t* __restrict__ g_ff) {
  using namespace vx::quant::vtq;
  constexpr int BB = Traits<VTYPE>::kBlockBytes;
  const int ng = d_counts ? d_counts[0] : ng_host;
  if (static_cast<int>(blockIdx.y) >= ng) return;

  __shared__ VtqSmemLut<VTYPE> s_lut;
  __shared__ alignas(16) uint16_t s_nz_idx[512];
  __shared__ alignas(16) float s_nz_val[1024];  // cnt==1: [512]; cnt>=2: [256 * 4]
  __shared__ alignas(16) int s_warp_cnt[4];
  __shared__ alignas(16) float s_y[4][4][128];  // 8 KB: [warp][cell 0..3][128 rotated output elems]

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int ni = lane >> 2;  // 0..7: 8 active neurons decoded in parallel per warp!
  const int q  = lane & 3;   // 0..3: 4 canonical slices per 128-elem block!

  init_vtq_smem_lut<VTYPE>(s_lut, tid, 128);
  __syncthreads();

  const int nb_out = M >> 7;
  const int b_out = static_cast<int>(blockIdx.x) * 4 + warp;
  const bool valid_b = (b_out < nb_out);
  const int64_t nm_row_bytes = static_cast<int64_t>(nb_out) * BB;
  const int64_t b_out_byte_off = static_cast<int64_t>(b_out) * BB;
  const int ks = static_cast<int>(blockIdx.z);
  const int ks_dim = static_cast<int>(gridDim.z);

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int c_beg = starts[g];
    const int c_end = starts[g + 1];
    const int cnt = c_end - c_beg;
    if (cnt <= 0) continue;

    const int ff_g = g_ff ? __ldg(g_ff + g) : K;
    if (ff_g <= 0) {
      if constexpr (!AtomicOut) {
        if (valid_b) {
          for (int ec = c_beg; ec < c_end; ++ec) {
            *reinterpret_cast<float4*>(out + static_cast<int64_t>(ec) * M + b_out * 128 + lane * 4) =
                make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          }
        }
      }
      continue;
    }

    const uint8_t* w_base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptrs[g]));

    if (cnt == 1) {
      const float* h_row = h_in + static_cast<int64_t>(c_beg) * K;
      float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 a2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 a3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 a4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 a5 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 a6 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 a7 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      bool has_any = false;

#pragma unroll 1
      for (int n0 = ks * 512; n0 < ff_g; n0 += ks_dim * 512) {
        const int n_rem = min(512, ff_g - n0);
        int nnz = 0;
#pragma unroll 1
        for (int base = 0; base < n_rem; base += 128) {
          const int off = base + tid;
          const float act_v = (off < n_rem) ? clamped_relu2(__ldg(h_row + n0 + off), clamp_c) : 0.0f;
          const bool act = (act_v > 0.0f);
          const uint32_t bmask = __ballot_sync(0xFFFFFFFFu, act);
          if (lane == 0) s_warp_cnt[warp] = __popc(bmask);
          __syncthreads();
          int w_off = nnz;
          if (warp >= 1) w_off += s_warp_cnt[0];
          if (warp >= 2) w_off += s_warp_cnt[1];
          if (warp >= 3) w_off += s_warp_cnt[2];
          const int step_tot = s_warp_cnt[0] + s_warp_cnt[1] + s_warp_cnt[2] + s_warp_cnt[3];
          if (act) {
            const int pos = w_off + __popc(bmask & ((1u << lane) - 1u));
            s_nz_idx[pos] = static_cast<uint16_t>(off);
            s_nz_val[pos] = act_v;
          }
          nnz += step_tot;
          __syncthreads();
        }
        if (nnz == 0) continue;
        has_any = true;

        if (valid_b) {
#pragma unroll 1
          for (int k = 0; k < nnz; k += 8) {
            const int ki = k + ni;
            if (ki < nnz) {
              const int n = n0 + static_cast<int>(s_nz_idx[ki]);
              const uint8_t* blk = w_base + static_cast<int64_t>(n) * nm_row_bytes + b_out_byte_off;
              float d_w = 0.0f;
              uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u, h_pk = 0u;
              m5_nm_load_canon_slice_raw<VTYPE>(blk, q, d_w, r0, r1, r2, r3, h_pk);
              const float a_s = s_nz_val[ki] * d_w;
              int st = 0;
              uint32_t lo = 0u, hi = 0u;
              m5_nm_decode_step_lut<VTYPE, true>(r0, (VTYPE == kVTQ_T5) ? (h_pk & 0xFFu) : (h_pk & 0xFu),
                                                 st, lane, s_lut, lo, hi);
              m5_nm_fma4(lo, a_s, a0);
              m5_nm_fma4(hi, a_s, a1);
              m5_nm_decode_step_lut<VTYPE, false>(r1, (VTYPE == kVTQ_T5) ? ((h_pk >> 8) & 0xFFu) : ((h_pk >> 4) & 0xFu),
                                                  st, lane, s_lut, lo, hi);
              m5_nm_fma4(lo, a_s, a2);
              m5_nm_fma4(hi, a_s, a3);
              m5_nm_decode_step_lut<VTYPE, false>(r2, (VTYPE == kVTQ_T5) ? ((h_pk >> 16) & 0xFFu) : ((h_pk >> 8) & 0xFu),
                                                  st, lane, s_lut, lo, hi);
              m5_nm_fma4(lo, a_s, a4);
              m5_nm_fma4(hi, a_s, a5);
              m5_nm_decode_step_lut<VTYPE, false>(r3, (VTYPE == kVTQ_T5) ? ((h_pk >> 24) & 0xFFu) : ((h_pk >> 12) & 0xFu),
                                                  st, lane, s_lut, lo, hi);
              m5_nm_fma4(lo, a_s, a6);
              m5_nm_fma4(hi, a_s, a7);
            }
          }
        }
        __syncthreads();
      }

      if (has_any) {
        if (valid_b) {
          m5_nm_reduce_f4_ni8(a0); m5_nm_reduce_f4_ni8(a1);
          m5_nm_reduce_f4_ni8(a2); m5_nm_reduce_f4_ni8(a3);
          m5_nm_reduce_f4_ni8(a4); m5_nm_reduce_f4_ni8(a5);
          m5_nm_reduce_f4_ni8(a6); m5_nm_reduce_f4_ni8(a7);
          float* sy = &s_y[warp][0][0];
          if (ni == 0) {
            const int b0 = 16 * q;
            const int b1 = 64 + 16 * q;
            *reinterpret_cast<float4*>(sy + b0 + 0)  = a0;
            *reinterpret_cast<float4*>(sy + b0 + 4)  = a1;
            *reinterpret_cast<float4*>(sy + b0 + 8)  = a2;
            *reinterpret_cast<float4*>(sy + b0 + 12) = a3;
            *reinterpret_cast<float4*>(sy + b1 + 0)  = a4;
            *reinterpret_cast<float4*>(sy + b1 + 4)  = a5;
            *reinterpret_cast<float4*>(sy + b1 + 8)  = a6;
            *reinterpret_cast<float4*>(sy + b1 + 12) = a7;
          }
          __syncwarp();
          m5_nm_epilogue_emit_128<AtomicOut>(sy, lane, c_beg, b_out, M, cell_row, cell_w, out);
        }
      } else if constexpr (!AtomicOut) {
        if (valid_b) {
          *reinterpret_cast<float4*>(out + static_cast<int64_t>(c_beg) * M + b_out * 128 + lane * 4) =
              make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      }
      __syncthreads();
    } else {
      // Multi-cell union path (cnt >= 2): tiles of up to 4 cells share 1 HBM2 read per union-active neuron row!
      for (int c0 = c_beg; c0 < c_end; c0 += 4) {
        const int nc_blk = min(4, c_end - c0);
        // Zero s_y[warp][0..nc_blk-1][0..127]
        if (valid_b) {
          for (int c = 0; c < nc_blk; ++c) {
            *reinterpret_cast<float4*>(&s_y[warp][c][lane * 4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          }
          __syncwarp();
        }
        bool has_any = false;
        const float* hr0 = h_in + static_cast<int64_t>(c0 + 0) * K;
        const float* hr1 = h_in + static_cast<int64_t>(c0 + (nc_blk > 1 ? 1 : 0)) * K;
        const float* hr2 = h_in + static_cast<int64_t>(c0 + (nc_blk > 2 ? 2 : 0)) * K;
        const float* hr3 = h_in + static_cast<int64_t>(c0 + (nc_blk > 3 ? 3 : 0)) * K;

#pragma unroll 1
        for (int n0 = ks * 256; n0 < ff_g; n0 += ks_dim * 256) {
          const int n_rem = min(256, ff_g - n0);
          int nnz = 0;
#pragma unroll 1
          for (int base = 0; base < n_rem; base += 128) {
            const int off = base + tid;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (off < n_rem) {
              v0 = clamped_relu2(__ldg(hr0 + n0 + off), clamp_c);
              if (nc_blk >= 2) v1 = clamped_relu2(__ldg(hr1 + n0 + off), clamp_c);
              if (nc_blk >= 3) v2 = clamped_relu2(__ldg(hr2 + n0 + off), clamp_c);
              if (nc_blk >= 4) v3 = clamped_relu2(__ldg(hr3 + n0 + off), clamp_c);
            }
            const bool act = (v0 > 0.0f) || (v1 > 0.0f) || (v2 > 0.0f) || (v3 > 0.0f);
            const uint32_t bmask = __ballot_sync(0xFFFFFFFFu, act);
            if (lane == 0) s_warp_cnt[warp] = __popc(bmask);
            __syncthreads();
            int w_off = nnz;
            if (warp >= 1) w_off += s_warp_cnt[0];
            if (warp >= 2) w_off += s_warp_cnt[1];
            if (warp >= 3) w_off += s_warp_cnt[2];
            const int step_tot = s_warp_cnt[0] + s_warp_cnt[1] + s_warp_cnt[2] + s_warp_cnt[3];
            if (act) {
              const int pos = w_off + __popc(bmask & ((1u << lane) - 1u));
              s_nz_idx[pos] = static_cast<uint16_t>(off);
              *reinterpret_cast<float4*>(s_nz_val + pos * 4) = make_float4(v0, v1, v2, v3);
            }
            nnz += step_tot;
            __syncthreads();
          }
          if (nnz == 0) continue;
          has_any = true;

          if (valid_b) {
            float* sy0 = &s_y[warp][0][0];
            float* sy1 = &s_y[warp][1][0];
            float* sy2 = &s_y[warp][2][0];
            float* sy3 = &s_y[warp][3][0];
            const int b0 = 16 * q;
            const int b1 = 64 + 16 * q;
            if (nc_blk == 1) {
              // Tail singleton cell in multi-cell group: reuse fast SMEM lane-0 write.
#pragma unroll 1
              for (int k = 0; k < nnz; k += 8) {
                const int ki = k + ni;
                float as0 = 0.0f;
                uint32_t lo0 = 0x80808080u, hi0 = 0x80808080u;
                uint32_t lo1 = 0x80808080u, hi1 = 0x80808080u;
                uint32_t lo2 = 0x80808080u, hi2 = 0x80808080u;
                uint32_t lo3 = 0x80808080u, hi3 = 0x80808080u;
                if (ki < nnz) {
                  const int n = n0 + static_cast<int>(s_nz_idx[ki]);
                  const uint8_t* blk = w_base + static_cast<int64_t>(n) * nm_row_bytes + b_out_byte_off;
                  float d_w = 0.0f;
                  uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u, h_pk = 0u;
                  m5_nm_load_canon_slice_raw<VTYPE>(blk, q, d_w, r0, r1, r2, r3, h_pk);
                  as0 = s_nz_val[ki * 4] * d_w;
                  int st = 0;
                  m5_nm_decode_step_lut<VTYPE, true>(r0, (VTYPE == kVTQ_T5) ? (h_pk & 0xFFu) : (h_pk & 0xFu),
                                                     st, lane, s_lut, lo0, hi0);
                  m5_nm_decode_step_lut<VTYPE, false>(r1, (VTYPE == kVTQ_T5) ? ((h_pk >> 8) & 0xFFu) : ((h_pk >> 4) & 0xFu),
                                                      st, lane, s_lut, lo1, hi1);
                  m5_nm_decode_step_lut<VTYPE, false>(r2, (VTYPE == kVTQ_T5) ? ((h_pk >> 16) & 0xFFu) : ((h_pk >> 8) & 0xFu),
                                                      st, lane, s_lut, lo2, hi2);
                  m5_nm_decode_step_lut<VTYPE, false>(r3, (VTYPE == kVTQ_T5) ? ((h_pk >> 24) & 0xFFu) : ((h_pk >> 12) & 0xFu),
                                                      st, lane, s_lut, lo3, hi3);
                }
                const float4 w0l = m5_nm_bytes4_to_f4(lo0), w0h = m5_nm_bytes4_to_f4(hi0);
                const float4 w1l = m5_nm_bytes4_to_f4(lo1), w1h = m5_nm_bytes4_to_f4(hi1);
                const float4 w2l = m5_nm_bytes4_to_f4(lo2), w2h = m5_nm_bytes4_to_f4(hi2);
                const float4 w3l = m5_nm_bytes4_to_f4(lo3), w3h = m5_nm_bytes4_to_f4(hi3);
                float4 s0 = make_float4(as0 * w0l.x, as0 * w0l.y, as0 * w0l.z, as0 * w0l.w);
                float4 s1 = make_float4(as0 * w0h.x, as0 * w0h.y, as0 * w0h.z, as0 * w0h.w);
                float4 s2 = make_float4(as0 * w1l.x, as0 * w1l.y, as0 * w1l.z, as0 * w1l.w);
                float4 s3 = make_float4(as0 * w1h.x, as0 * w1h.y, as0 * w1h.z, as0 * w1h.w);
                float4 s4 = make_float4(as0 * w2l.x, as0 * w2l.y, as0 * w2l.z, as0 * w2l.w);
                float4 s5 = make_float4(as0 * w2h.x, as0 * w2h.y, as0 * w2h.z, as0 * w2h.w);
                float4 s6 = make_float4(as0 * w3l.x, as0 * w3l.y, as0 * w3l.z, as0 * w3l.w);
                float4 s7 = make_float4(as0 * w3h.x, as0 * w3h.y, as0 * w3h.z, as0 * w3h.w);
                m5_nm_reduce_f4_ni8(s0); m5_nm_reduce_f4_ni8(s1);
                m5_nm_reduce_f4_ni8(s2); m5_nm_reduce_f4_ni8(s3);
                m5_nm_reduce_f4_ni8(s4); m5_nm_reduce_f4_ni8(s5);
                m5_nm_reduce_f4_ni8(s6); m5_nm_reduce_f4_ni8(s7);
                if (ni == 0) {
                  sy0[b0 + 0] += s0.x; sy0[b0 + 1] += s0.y; sy0[b0 + 2] += s0.z; sy0[b0 + 3] += s0.w;
                  sy0[b0 + 4] += s1.x; sy0[b0 + 5] += s1.y; sy0[b0 + 6] += s1.z; sy0[b0 + 7] += s1.w;
                  sy0[b0 + 8] += s2.x; sy0[b0 + 9] += s2.y; sy0[b0 + 10] += s2.z; sy0[b0 + 11] += s2.w;
                  sy0[b0 + 12] += s3.x; sy0[b0 + 13] += s3.y; sy0[b0 + 14] += s3.z; sy0[b0 + 15] += s3.w;
                  sy0[b1 + 0] += s4.x; sy0[b1 + 1] += s4.y; sy0[b1 + 2] += s4.z; sy0[b1 + 3] += s4.w;
                  sy0[b1 + 4] += s5.x; sy0[b1 + 5] += s5.y; sy0[b1 + 6] += s5.z; sy0[b1 + 7] += s5.w;
                  sy0[b1 + 8] += s6.x; sy0[b1 + 9] += s6.y; sy0[b1 + 10] += s6.z; sy0[b1 + 11] += s6.w;
                  sy0[b1 + 12] += s7.x; sy0[b1 + 13] += s7.y; sy0[b1 + 14] += s7.z; sy0[b1 + 15] += s7.w;
                }
              }
            } else {
#pragma unroll 1
              for (int k = 0; k < nnz; k += 8) {
                const int ki = k + ni;
                float as0 = 0.0f, as1 = 0.0f, as2 = 0.0f, as3 = 0.0f;
                uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u, h_pk = 0u;
                const bool active_lane = (ki < nnz);
                if (active_lane) {
                  const int n = n0 + static_cast<int>(s_nz_idx[ki]);
                  const uint8_t* blk = w_base + static_cast<int64_t>(n) * nm_row_bytes + b_out_byte_off;
                  float d_w = 0.0f;
                  m5_nm_load_canon_slice_raw<VTYPE>(blk, q, d_w, r0, r1, r2, r3, h_pk);
                  const float4 av = *reinterpret_cast<const float4*>(s_nz_val + ki * 4);
                  as0 = av.x * d_w;
                  as1 = av.y * d_w;
                  as2 = av.z * d_w;
                  as3 = av.w * d_w;
                }
                int st = 0;
                uint32_t lo = 0x80808080u, hi = 0x80808080u;
                if (active_lane) {
                  m5_nm_decode_step_lut<VTYPE, true>(r0, (VTYPE == kVTQ_T5) ? (h_pk & 0xFFu) : (h_pk & 0xFu),
                                                     st, lane, s_lut, lo, hi);
                }
                m5_nm_accum_step_multi(lo, hi, b0 + 0, ni, nc_blk, as0, as1, as2, as3, sy0, sy1, sy2, sy3);
                lo = 0x80808080u; hi = 0x80808080u;
                if (active_lane) {
                  m5_nm_decode_step_lut<VTYPE, false>(r1, (VTYPE == kVTQ_T5) ? ((h_pk >> 8) & 0xFFu) : ((h_pk >> 4) & 0xFu),
                                                      st, lane, s_lut, lo, hi);
                }
                m5_nm_accum_step_multi(lo, hi, b0 + 8, ni, nc_blk, as0, as1, as2, as3, sy0, sy1, sy2, sy3);
                lo = 0x80808080u; hi = 0x80808080u;
                if (active_lane) {
                  m5_nm_decode_step_lut<VTYPE, false>(r2, (VTYPE == kVTQ_T5) ? ((h_pk >> 16) & 0xFFu) : ((h_pk >> 8) & 0xFu),
                                                      st, lane, s_lut, lo, hi);
                }
                m5_nm_accum_step_multi(lo, hi, b1 + 0, ni, nc_blk, as0, as1, as2, as3, sy0, sy1, sy2, sy3);
                lo = 0x80808080u; hi = 0x80808080u;
                if (active_lane) {
                  m5_nm_decode_step_lut<VTYPE, false>(r3, (VTYPE == kVTQ_T5) ? ((h_pk >> 24) & 0xFFu) : ((h_pk >> 12) & 0xFu),
                                                      st, lane, s_lut, lo, hi);
                }
                m5_nm_accum_step_multi(lo, hi, b1 + 8, ni, nc_blk, as0, as1, as2, as3, sy0, sy1, sy2, sy3);
              }
            }
          }
          __syncthreads();
        }

        if (has_any) {
          if (valid_b) {
            __syncwarp();
            for (int c = 0; c < nc_blk; ++c) {
              m5_nm_epilogue_emit_128<AtomicOut>(&s_y[warp][c][0], lane, c0 + c, b_out, M, cell_row, cell_w, out);
            }
          }
        } else if constexpr (!AtomicOut) {
          if (valid_b) {
            for (int c = 0; c < nc_blk; ++c) {
              *reinterpret_cast<float4*>(out + static_cast<int64_t>(c0 + c) * M + b_out * 128 + lane * 4) =
                  make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
          }
        }
        __syncthreads();
      }
    }
  }
}

template <bool AtomicOut>
inline void launch_m5_vtq_nm_down_dispatch(int vtype, int ng_max, int K, int M, float clamp_c, int ks,
                                           cudaStream_t s,
                                           const uint64_t* ptrs, const int* starts, const int* d_counts,
                                           const int* cell_row, const float* cell_w,
                                           const float* h_in, float* out, const int32_t* g_ff = nullptr) {
  if (ng_max <= 0 || M <= 0 || K <= 0) return;
  const int nb_out = M >> 7;
  const int gx = (nb_out + 3) >> 2;
  const int gy = std::min(ng_max, 128);
  const int gz = AtomicOut ? std::max(1, ks) : 1;
  const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy), static_cast<unsigned>(gz));
  switch (vtype) {
    case vx::quant::vtq::kVTQ_T2:
      m5_vtq_nm_down_sparse_kernel<vx::quant::vtq::kVTQ_T2, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, h_in, K, M, clamp_c, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T2P5:
      m5_vtq_nm_down_sparse_kernel<vx::quant::vtq::kVTQ_T2P5, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, h_in, K, M, clamp_c, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T3:
      m5_vtq_nm_down_sparse_kernel<vx::quant::vtq::kVTQ_T3, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, h_in, K, M, clamp_c, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T3P5:
      m5_vtq_nm_down_sparse_kernel<vx::quant::vtq::kVTQ_T3P5, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, h_in, K, M, clamp_c, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T4:
      m5_vtq_nm_down_sparse_kernel<vx::quant::vtq::kVTQ_T4, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, h_in, K, M, clamp_c, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T5:
      m5_vtq_nm_down_sparse_kernel<vx::quant::vtq::kVTQ_T5, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, h_in, K, M, clamp_c, out, g_ff);
      break;
    default:
      ::vx::fail("mistral5: unsupported VTQ_NM routed expert type {} ({})",
                 ::vx::ggml_type_name(static_cast<uint32_t>(vtype)), vtype);
  }
}

inline void launch_m5_vtq_nm_down(int vtype, int ng_max, int K, int M, float clamp_c, bool atomic_out,
                                  cudaStream_t s, const uint64_t* ptr_down, const int* starts,
                                  const int* cell_row, const float* cell_w,
                                  const float* h_in, float* z_out, const int* d_counts = nullptr,
                                  bool decode_fast = false, const int32_t* g_ff = nullptr) {
  int ks = 1;
  if (atomic_out && K >= 1024) {
    if (decode_fast) ks = (K >= 2048) ? 4 : 2;
    else if (K >= 2048 && ng_max <= 64) ks = 2;
  }
  if (atomic_out) {
    launch_m5_vtq_nm_down_dispatch<true>(vtype, ng_max, K, M, clamp_c, ks, s,
                                         ptr_down, starts, d_counts, cell_row, cell_w, h_in, z_out, g_ff);
  } else {
    launch_m5_vtq_nm_down_dispatch<false>(vtype, ng_max, K, M, clamp_c, 1, s,
                                          ptr_down, starts, d_counts, cell_row, cell_w, h_in, z_out, g_ff);
  }
}

// Prefill cuBLAS helper #1: Dequantize canonical Neuron-Major W_dn_nm [n_rows, nb_out*128] into rotated FP16
// scaled by 8.0f in canonical block order [0..127] (ready for cublasGemmEx OP_N/OP_N alpha=0.125f!).
template <int VTYPE>
static __global__ void __launch_bounds__(256, 4) m5_vtq_dequant_nm_to_f16_kernel(
    const uint8_t* __restrict__ w_nm, __half* __restrict__ dst_f16, int n_rows, int nb_out) {
  using namespace vx::quant::vtq;
  constexpr int BB = Traits<VTYPE>::kBlockBytes;
  __shared__ VtqSmemLut<VTYPE> s_lut;
  const int tid = static_cast<int>(threadIdx.x);
  init_vtq_smem_lut<VTYPE>(s_lut, tid, 256);
  __syncthreads();

  const int lane = tid & 31;
  const int ni = lane >> 2;  // 8 blocks per warp
  const int q  = lane & 3;   // 4 slices per block
  const int warp_g = static_cast<int>(blockIdx.x) * 8 + (tid >> 5);
  const int blk_g = warp_g * 8 + ni;
  const int total_blks = n_rows * nb_out;
  if (blk_g >= total_blks) return;

  const uint8_t* blk = w_nm + static_cast<size_t>(blk_g) * BB;
  float d_w = 0.0f;
  uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u, h_pk = 0u;
  m5_nm_load_canon_slice_raw<VTYPE>(blk, q, d_w, r0, r1, r2, r3, h_pk);

  const __half2 d_h2 = __float2half2_rn(d_w * 8.0f);
  __half* dst_blk = dst_f16 + static_cast<size_t>(blk_g) * 128ULL;
  int st = 0;
  uint32_t lo = 0u, hi = 0u;
  uint32_t a0_u, a1_u, a2_u, a3_u;
  // Step 0 -> col = 16*q
  m5_nm_decode_step_lut<VTYPE, true>(r0, (VTYPE == kVTQ_T5) ? (h_pk & 0xFFu) : (h_pk & 0xFu), st, lane, s_lut, lo, hi);
  bytes4_to_half2x2_0x6000(lo, a0_u, a1_u);
  bytes4_to_half2x2_0x6000(hi, a2_u, a3_u);
  {
    const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
    const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
    const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&a2_u), d_h2);
    const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&a3_u), d_h2);
    *reinterpret_cast<uint4*>(dst_blk + 16 * q) = make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  }
  // Step 1 -> col = 16*q + 8
  m5_nm_decode_step_lut<VTYPE, false>(r1, (VTYPE == kVTQ_T5) ? ((h_pk >> 8) & 0xFFu) : ((h_pk >> 4) & 0xFu), st, lane, s_lut, lo, hi);
  bytes4_to_half2x2_0x6000(lo, a0_u, a1_u);
  bytes4_to_half2x2_0x6000(hi, a2_u, a3_u);
  {
    const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
    const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
    const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&a2_u), d_h2);
    const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&a3_u), d_h2);
    *reinterpret_cast<uint4*>(dst_blk + 16 * q + 8) = make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  }
  // Step 2 -> col = 64 + 16*q
  m5_nm_decode_step_lut<VTYPE, false>(r2, (VTYPE == kVTQ_T5) ? ((h_pk >> 16) & 0xFFu) : ((h_pk >> 8) & 0xFu), st, lane, s_lut, lo, hi);
  bytes4_to_half2x2_0x6000(lo, a0_u, a1_u);
  bytes4_to_half2x2_0x6000(hi, a2_u, a3_u);
  {
    const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
    const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
    const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&a2_u), d_h2);
    const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&a3_u), d_h2);
    *reinterpret_cast<uint4*>(dst_blk + 64 + 16 * q) = make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  }
  // Step 3 -> col = 64 + 16*q + 8
  m5_nm_decode_step_lut<VTYPE, false>(r3, (VTYPE == kVTQ_T5) ? ((h_pk >> 24) & 0xFFu) : ((h_pk >> 12) & 0xFu), st, lane, s_lut, lo, hi);
  bytes4_to_half2x2_0x6000(lo, a0_u, a1_u);
  bytes4_to_half2x2_0x6000(hi, a2_u, a3_u);
  {
    const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
    const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
    const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&a2_u), d_h2);
    const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&a3_u), d_h2);
    *reinterpret_cast<uint4*>(dst_blk + 64 + 16 * q + 8) = make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
  }
}

inline void launch_m5_vtq_dequant_nm_to_f16(int vtype, const uint8_t* w_nm, __half* dst_f16,
                                            int n_rows, int D_lat, cudaStream_t s) {
  using namespace vx::quant::vtq;
  if (n_rows <= 0 || D_lat <= 0) return;
  const int nb_out = D_lat >> 7;
  const int total_blks = n_rows * nb_out;
  const unsigned grd = static_cast<unsigned>((total_blks + 63) >> 6);  // 8 warps x 8 blks = 64 blks/CTA
  switch (vtype) {
    case kVTQ_T2:   m5_vtq_dequant_nm_to_f16_kernel<kVTQ_T2><<<grd, 256, 0, s>>>(w_nm, dst_f16, n_rows, nb_out); break;
    case kVTQ_T2P5: m5_vtq_dequant_nm_to_f16_kernel<kVTQ_T2P5><<<grd, 256, 0, s>>>(w_nm, dst_f16, n_rows, nb_out); break;
    case kVTQ_T3:   m5_vtq_dequant_nm_to_f16_kernel<kVTQ_T3><<<grd, 256, 0, s>>>(w_nm, dst_f16, n_rows, nb_out); break;
    case kVTQ_T3P5: m5_vtq_dequant_nm_to_f16_kernel<kVTQ_T3P5><<<grd, 256, 0, s>>>(w_nm, dst_f16, n_rows, nb_out); break;
    case kVTQ_T4:   m5_vtq_dequant_nm_to_f16_kernel<kVTQ_T4><<<grd, 256, 0, s>>>(w_nm, dst_f16, n_rows, nb_out); break;
    case kVTQ_T5:   m5_vtq_dequant_nm_to_f16_kernel<kVTQ_T5><<<grd, 256, 0, s>>>(w_nm, dst_f16, n_rows, nb_out); break;
    default:
      ::vx::fail("mistral5: unsupported VTQ type {} in dequant_nm_to_f16", vtype);
  }
}

// Prefill cuBLAS helper #2: Fused clamped_relu2(h_f32[row, 0..ff_e)) -> contiguous FP16 dst[row, 0..ff_e).
static __global__ void __launch_bounds__(256, 4) m5_vtq_relu2_to_f16_kernel(
    const float* __restrict__ h_f32, int ld_h, __half* __restrict__ dst_f16,
    int nc, int ff_e, float clamp_c) {
  const int row = static_cast<int>(blockIdx.y);
  if (row >= nc) return;
  const int c4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (c4 >= (ff_e >> 2)) return;
  const float4 v = __ldg(reinterpret_cast<const float4*>(h_f32 + static_cast<size_t>(row) * ld_h) + c4);
  const float r0 = fminf(clamped_relu2(v.x, clamp_c), 65504.0f);
  const float r1 = fminf(clamped_relu2(v.y, clamp_c), 65504.0f);
  const float r2 = fminf(clamped_relu2(v.z, clamp_c), 65504.0f);
  const float r3 = fminf(clamped_relu2(v.w, clamp_c), 65504.0f);
  const __half2 h0 = __floats2half2_rn(r0, r1);
  const __half2 h1 = __floats2half2_rn(r2, r3);
  reinterpret_cast<uint2*>(dst_f16 + static_cast<size_t>(row) * ff_e)[c4] =
      make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

inline void launch_m5_vtq_relu2_to_f16(const float* h_f32, int ld_h, __half* dst_f16,
                                       int nc, int ff_e, float clamp_c, cudaStream_t s) {
  if (nc <= 0 || ff_e <= 0) return;
  const dim3 grd(static_cast<unsigned>(((ff_e >> 2) + 255) >> 8), static_cast<unsigned>(nc));
  m5_vtq_relu2_to_f16_kernel<<<grd, 256, 0, s>>>(h_f32, ld_h, dst_f16, nc, ff_e, clamp_c);
}

// Prefill cuBLAS helper #3: Fused rot128_2x64_inv_in_reg + weighted atomicAdd scatter [nc, D_lat] -> z_out.
static __global__ void __launch_bounds__(128, 4) m5_vtq_nm_inv_rot_scatter_weighted_add_f32_kernel(
    const float* __restrict__ src_rot_f32, const int32_t* __restrict__ cell_rows,
    const float* __restrict__ cell_w, float* __restrict__ z_out, int nc, int D_lat) {
  const int row = static_cast<int>(blockIdx.y);
  if (row >= nc) return;
  const int nb_out = D_lat >> 7;
  const int b_out = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (b_out >= nb_out) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int col0 = b_out * 128 + lane * 4;
  const float4 sv = *reinterpret_cast<const float4*>(
      src_rot_f32 + static_cast<size_t>(row) * static_cast<size_t>(D_lat) + col0);
  float v0 = sv.x, v1 = sv.y, v2 = sv.z, v3 = sv.w;
  m5_rot128_2x64_inv_in_reg(v0, v1, v2, v3, lane);
  const float w = __ldg(cell_w + row);
  const int id = __ldg(cell_rows + row);
  float* dst = z_out + static_cast<size_t>(id) * static_cast<size_t>(D_lat) + col0;
  atomicAdd(dst + 0, v0 * w);
  atomicAdd(dst + 1, v1 * w);
  atomicAdd(dst + 2, v2 * w);
  atomicAdd(dst + 3, v3 * w);
}

inline void launch_m5_vtq_nm_inv_rot_scatter_weighted_add_f32(
    const float* src_rot_f32, const int32_t* cell_rows, const float* cell_w,
    float* z_out, int nc, int D_lat, cudaStream_t s) {
  if (nc <= 0 || D_lat <= 0) return;
  const int nb_out = D_lat >> 7;
  const dim3 grd(static_cast<unsigned>((nb_out + 3) >> 2), static_cast<unsigned>(nc));
  m5_vtq_nm_inv_rot_scatter_weighted_add_f32_kernel<<<grd, 128, 0, s>>>(
      src_rot_f32, cell_rows, cell_w, z_out, nc, D_lat);
}

}  // namespace vx::mistral5::vtq
