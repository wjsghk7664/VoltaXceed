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

// Fused clamped_relu2(h, clamp_c) + R_64 rotation + VtqAct128 quantization for [n_cells, K].
// When d_counts != nullptr, reads n_cells = d_counts[1] from device memory (CUDA-Graph safe!).
static __global__ void __launch_bounds__(128) m5_vtq_relu2_quant_act128_kernel(
    const float* __restrict__ h, VtqAct128* __restrict__ dst, int n_cells, const int* __restrict__ d_counts,
    int K, float clamp_c) {
  const int eff_cells = d_counts ? d_counts[1] : n_cells;
  const int nb = K >> 7;
  const int total_blks = eff_cells * nb;
  const int blk_id = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (blk_id >= total_blks) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const float4 v = *reinterpret_cast<const float4*>(h + static_cast<int64_t>(blk_id) * 128 + lane * 4);
  quant_vtq_act128_in_reg(clamped_relu2(v.x, clamp_c), clamped_relu2(v.y, clamp_c),
                          clamped_relu2(v.z, clamp_c), clamped_relu2(v.w, clamp_c),
                          lane, dst + blk_id);
}

// Exact-mode FP32 R_64 rotation into Quadpair layout [blk][q][w][4] (no int8 activation quantization).
static __global__ void __launch_bounds__(128) m5_vtq_rot_f32_kernel(
    const float* __restrict__ x, float* __restrict__ dst_qp, int n_rows, const int* __restrict__ d_counts,
    int K, bool apply_relu2, float clamp_c) {
  const int eff_rows = d_counts ? d_counts[1] : n_rows;
  const int nb = K >> 7;
  const int total_blks = eff_rows * nb;
  const int blk_id = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (blk_id >= total_blks) return;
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
    const VtqAct128* __restrict__ xq, int K, int M, float* __restrict__ out) {
  using namespace vx::quant::vtq;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  const int ng = d_counts ? d_counts[0] : ng_host;
  if (static_cast<int>(blockIdx.y) >= ng) return;

  const int NB = K >> 7;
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
  const int64_t tile_offs = static_cast<int64_t>(tile) * NB * TB;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const uint8_t* w = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptrs[g])) + tile_offs;
    const int end = starts[g + 1];
    for (int ec = starts[g]; ec < end; ec += 2) {
      const bool two = (ec + 1 < end);
      const int i0 = IsDown ? ec : __ldg(cell_row + ec);
      const int i1 = two ? (IsDown ? (ec + 1) : __ldg(cell_row + ec + 1)) : i0;
      const VtqAct128* a0_base = xq + static_cast<int64_t>(i0) * NB;
      const VtqAct128* a1_base = xq + static_cast<int64_t>(i1) * NB;
      float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
      for (int b = ks; b < NB; b += KS) {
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
    const VtqAct128* __restrict__ xq, int K, int M, float* __restrict__ out) {
  using namespace vx::quant::vtq;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  const int ng = d_counts ? d_counts[0] : ng_host;
  if (static_cast<int>(blockIdx.y) >= ng) return;

  const int NB = K >> 7;
  const int m_tiles = M >> 3;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int tile = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);
  if (tile >= m_tiles) return;

  const int row = tile * 8;
  const int64_t tile_offs = static_cast<int64_t>(tile) * NB * TB;
  const int ra = (lane & 1) + 4 * (lane >> 4);
  const int ca = 4 * q + (lane & 2);
  const int rr = 4 * q + (lane & 1) + (lane & 16);

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const uint8_t* w = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptrs[g])) + tile_offs;
    const int end = starts[g + 1];
    for (int ec = starts[g]; ec < end;) {
      const int rem = end - ec;
      const int nc = min(rem, 16);
      const int next_ec = ec + nc;
      if (nc <= 2) {
        const int i0 = IsDown ? ec : __ldg(cell_row + ec);
        const int i1 = (nc == 2) ? (IsDown ? (ec + 1) : __ldg(cell_row + ec + 1)) : i0;
        const VtqAct128* a0_base = xq + static_cast<int64_t>(i0) * NB;
        const VtqAct128* a1_base = xq + static_cast<int64_t>(i1) * NB;
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
        for (int b = 0; b < NB; ++b) {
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
        const VtqAct128* ax_base = xq + static_cast<int64_t>(id) * NB;
        float acc[8] = {};
#pragma unroll 1
        for (int b = 0; b < NB; ++b) {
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
        const VtqAct128* ax0_base = xq + static_cast<int64_t>(id0) * NB;
        const VtqAct128* ax1_base = xq + static_cast<int64_t>(id1) * NB;
        float acc0[8] = {}, acc1[8] = {};
#pragma unroll 1
        for (int b = 0; b < NB; ++b) {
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

// Exact FP32 grouped VTQ kernel operating directly on Quadpair super-tiles + FP32 rotated activations.
template <int VTYPE, bool IsDown, bool AtomicOut>
__global__ void __launch_bounds__(128, 4) m5_vtq_exact_f32_kernel(
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts, int ng_host,
    const int* __restrict__ d_counts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const float* __restrict__ x_rot_qp, int K, int M, float* __restrict__ out) {
  using namespace vx::quant::vtq;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  const int ng = d_counts ? d_counts[0] : ng_host;
  if (static_cast<int>(blockIdx.y) >= ng) return;

  const int NB = K >> 7;
  const int m_tiles = M >> 3;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int tile = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);
  if (tile >= m_tiles) return;

  const int row = tile * 8;
  const int64_t tile_offs = static_cast<int64_t>(tile) * NB * TB;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const uint8_t* w = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptrs[g])) + tile_offs;
    const int end = starts[g + 1];
    for (int ec = starts[g]; ec < end; ++ec) {
      const int src_id = IsDown ? ec : __ldg(cell_row + ec);
      const float4* x4_base = reinterpret_cast<const float4*>(x_rot_qp) + static_cast<int64_t>(src_id) * NB * 32;
      float acc = 0.0f;
#pragma unroll 1
      for (int b = 0; b < NB; ++b) {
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

inline void launch_m5_vtq_relu2_quant_act128(const float* h, VtqAct128* dst, int n_cells, int K,
                                             float clamp_c, cudaStream_t s, const int* d_counts = nullptr) {
  const int total_blks = n_cells * (K >> 7);
  if (total_blks <= 0) return;
  const int grid = (total_blks + 3) >> 2;
  m5_vtq_relu2_quant_act128_kernel<<<grid, 128, 0, s>>>(h, dst, n_cells, d_counts, K, clamp_c);
}

inline void launch_m5_vtq_rot_f32(const float* x, float* dst_qp, int n_rows, int K,
                                  bool apply_relu2, float clamp_c, cudaStream_t s,
                                  const int* d_counts = nullptr) {
  const int total_blks = n_rows * (K >> 7);
  if (total_blks <= 0) return;
  const int grid = (total_blks + 3) >> 2;
  m5_vtq_rot_f32_kernel<<<grid, 128, 0, s>>>(x, dst_qp, n_rows, d_counts, K, apply_relu2, clamp_c);
}

template <bool IsDown, bool AtomicOut>
inline void launch_m5_vtq_grouped_dispatch(int vtype, int ng_max, int K, int M, cudaStream_t s,
                                           const uint64_t* ptrs, const int* starts, const int* d_counts,
                                           const int* cell_row, const float* cell_w,
                                           const VtqAct128* xq, float* out) {
  if (ng_max <= 0 || M <= 0 || K <= 0) return;
  const int m_tiles = M >> 3;
  const int gx = (m_tiles + 3) >> 2;
  const int gy = std::min(ng_max, 128);
  const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
  switch (vtype) {
    case vx::quant::vtq::kVTQ_T2:
      m5_vtq_grouped_kernel<vx::quant::vtq::kVTQ_T2, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out);
      break;
    case vx::quant::vtq::kVTQ_T2P5:
      m5_vtq_grouped_kernel<vx::quant::vtq::kVTQ_T2P5, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out);
      break;
    case vx::quant::vtq::kVTQ_T3:
      m5_vtq_grouped_kernel<vx::quant::vtq::kVTQ_T3, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out);
      break;
    case vx::quant::vtq::kVTQ_T3P5:
      m5_vtq_grouped_kernel<vx::quant::vtq::kVTQ_T3P5, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out);
      break;
    case vx::quant::vtq::kVTQ_T4:
      m5_vtq_grouped_kernel<vx::quant::vtq::kVTQ_T4, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out);
      break;
    case vx::quant::vtq::kVTQ_T5:
      m5_vtq_grouped_kernel<vx::quant::vtq::kVTQ_T5, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out);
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
                                         const float* x_rot_qp, float* out) {
  if (ng_max <= 0 || M <= 0 || K <= 0) return;
  const int m_tiles = M >> 3;
  const int gx = (m_tiles + 3) >> 2;
  const int gy = std::min(ng_max, 128);
  const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
  switch (vtype) {
    case vx::quant::vtq::kVTQ_T2:
      m5_vtq_exact_f32_kernel<vx::quant::vtq::kVTQ_T2, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_qp, K, M, out);
      break;
    case vx::quant::vtq::kVTQ_T2P5:
      m5_vtq_exact_f32_kernel<vx::quant::vtq::kVTQ_T2P5, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_qp, K, M, out);
      break;
    case vx::quant::vtq::kVTQ_T3:
      m5_vtq_exact_f32_kernel<vx::quant::vtq::kVTQ_T3, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_qp, K, M, out);
      break;
    case vx::quant::vtq::kVTQ_T3P5:
      m5_vtq_exact_f32_kernel<vx::quant::vtq::kVTQ_T3P5, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_qp, K, M, out);
      break;
    case vx::quant::vtq::kVTQ_T4:
      m5_vtq_exact_f32_kernel<vx::quant::vtq::kVTQ_T4, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_qp, K, M, out);
      break;
    case vx::quant::vtq::kVTQ_T5:
      m5_vtq_exact_f32_kernel<vx::quant::vtq::kVTQ_T5, IsDown, AtomicOut><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_qp, K, M, out);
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
                                          const VtqAct128* xq, float* out) {
  if (ng_max <= 0 || M <= 0 || K <= 0) return;
  const int m_tiles = M >> 3;
  const int gx = (m_tiles + 3) >> 2;
  const int gy = std::min(ng_max, 128);
  const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy), static_cast<unsigned>(KS));
  switch (vtype) {
    case vx::quant::vtq::kVTQ_T2:
      m5_vtq_decode_kernel<vx::quant::vtq::kVTQ_T2, IsDown, AtomicOut, KS><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out);
      break;
    case vx::quant::vtq::kVTQ_T2P5:
      m5_vtq_decode_kernel<vx::quant::vtq::kVTQ_T2P5, IsDown, AtomicOut, KS><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out);
      break;
    case vx::quant::vtq::kVTQ_T3:
      m5_vtq_decode_kernel<vx::quant::vtq::kVTQ_T3, IsDown, AtomicOut, KS><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out);
      break;
    case vx::quant::vtq::kVTQ_T3P5:
      m5_vtq_decode_kernel<vx::quant::vtq::kVTQ_T3P5, IsDown, AtomicOut, KS><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out);
      break;
    case vx::quant::vtq::kVTQ_T4:
      m5_vtq_decode_kernel<vx::quant::vtq::kVTQ_T4, IsDown, AtomicOut, KS><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out);
      break;
    case vx::quant::vtq::kVTQ_T5:
      m5_vtq_decode_kernel<vx::quant::vtq::kVTQ_T5, IsDown, AtomicOut, KS><<<grid, 128, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, xq, K, M, out);
      break;
    default:
      ::vx::fail("mistral5: unsupported VTQ routed expert type {} ({})",
                 ::vx::ggml_type_name(static_cast<uint32_t>(vtype)), vtype);
  }
}

inline void launch_m5_vtq_up(int vtype, int ng_max, int K, int M, cudaStream_t s,
                             const uint64_t* ptr_up, const int* starts, const int* cell_row,
                             const VtqAct128* xq, float* h_out, const int* d_counts = nullptr,
                             bool decode_fast = false) {
  if (decode_fast) {
    launch_m5_vtq_decode_dispatch<false, false, 1>(vtype, ng_max, K, M, s, ptr_up, starts, d_counts,
                                                   cell_row, nullptr, xq, h_out);
  } else {
    launch_m5_vtq_grouped_dispatch<false, false>(vtype, ng_max, K, M, s, ptr_up, starts, d_counts,
                                                 cell_row, nullptr, xq, h_out);
  }
}

inline void launch_m5_vtq_down(int vtype, int ng_max, int K, int M, bool atomic_out, cudaStream_t s,
                               const uint64_t* ptr_down, const int* starts,
                               const int* cell_row, const float* cell_w,
                               const VtqAct128* hq, float* z_out, const int* d_counts = nullptr,
                               bool decode_fast = false) {
  if (decode_fast) {
    if (atomic_out) {
      // Split-K KS=4 on M=768, K=4096 (NB=32) turns 24 CTAs into 96 CTAs/expert -> saturates all 80 V100 SMs!
      if ((K >> 7) >= 16) {
        launch_m5_vtq_decode_dispatch<true, true, 4>(vtype, ng_max, K, M, s, ptr_down, starts, d_counts,
                                                     cell_row, cell_w, hq, z_out);
      } else {
        launch_m5_vtq_decode_dispatch<true, true, 1>(vtype, ng_max, K, M, s, ptr_down, starts, d_counts,
                                                     cell_row, cell_w, hq, z_out);
      }
    } else {
      launch_m5_vtq_decode_dispatch<true, false, 1>(vtype, ng_max, K, M, s, ptr_down, starts, d_counts,
                                                    cell_row, cell_w, hq, z_out);
    }
    return;
  }
  if (atomic_out) {
    launch_m5_vtq_grouped_dispatch<true, true>(vtype, ng_max, K, M, s, ptr_down, starts, d_counts,
                                               cell_row, cell_w, hq, z_out);
  } else {
    launch_m5_vtq_grouped_dispatch<true, false>(vtype, ng_max, K, M, s, ptr_down, starts, d_counts,
                                                cell_row, cell_w, hq, z_out);
  }
}

inline void launch_m5_vtq_up_exact(int vtype, int ng_max, int K, int M, cudaStream_t s,
                                   const uint64_t* ptr_up, const int* starts, const int* cell_row,
                                   const float* x_rot_qp, float* h_out, const int* d_counts = nullptr) {
  launch_m5_vtq_exact_dispatch<false, false>(vtype, ng_max, K, M, s, ptr_up, starts, d_counts,
                                             cell_row, nullptr, x_rot_qp, h_out);
}

inline void launch_m5_vtq_down_exact(int vtype, int ng_max, int K, int M, bool atomic_out, cudaStream_t s,
                                     const uint64_t* ptr_down, const int* starts,
                                     const int* cell_row, const float* cell_w,
                                     const float* h_rot_qp, float* z_out, const int* d_counts = nullptr) {
  if (atomic_out) {
    launch_m5_vtq_exact_dispatch<true, true>(vtype, ng_max, K, M, s, ptr_down, starts, d_counts,
                                             cell_row, cell_w, h_rot_qp, z_out);
  } else {
    launch_m5_vtq_exact_dispatch<true, false>(vtype, ng_max, K, M, s, ptr_down, starts, d_counts,
                                              cell_row, cell_w, h_rot_qp, z_out);
  }
}

}  // namespace vx::mistral5::vtq
