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
#include "mistral5/mistral5_wave6_helpers.h"
#include "quant/vtq.h"

namespace vx::mistral5::vtq_mod::vtq {

using vx::kern::vtq_k::DirectRegBook;
using vx::kern::vtq_k::VtqAct128;
using vx::kern::vtq_k::direct_decode_reg;
using vx::kern::vtq_k::direct_dot;
using vx::kern::vtq_k::direct_lookup;
using vx::kern::vtq_k::quant_vtq_act128_in_reg;
using vx::kern::vtq_k::s8x4_to_half2x2;
using vx::kern::vtq_k::vtq_mma_m8n8k4;
using vx::kern::vtq_k::vtq_mma_m16n8k8_f32_f16;
using vx::kern::vtq_k::vtq_accum_block_imma8816_sm75;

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
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750))
  const int ra = (lane & 1) + 4 * (lane >> 4);
  const int ca = 4 * q + (lane & 2);
  const int rr = 4 * q + (lane & 1) + (lane & 16);
#endif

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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        // Native Ampere sm_80+ direct mma.m16n8k16 (clean-room MIT): 1 bijection permute on packed mw[z], 0 epilogue shuffles!
        const int gid = lane >> 2;
        const int tid4 = lane & 3;
        const int w_src = (tid4 << 2) | (gid & 3) | ((gid >> 2) << 4);
        const int src = ec + (gid < nc ? gid : 0);
        const int id = IsDown ? src : __ldg(cell_row + src);
        const VtqAct128* ax_base = xq + static_cast<int64_t>(id) * stride_NB;
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
        for (int b = 0; b < NB_g; ++b) {
          const VtqAct128* ax = ax_base + b;
          const int4 p = __ldg(reinterpret_cast<const int4*>(ax->qs[tid4]));
          const int4 t = __ldg(reinterpret_cast<const int4*>(ax->qs[tid4]) + 1);
          const int32_t packed[8] = {p.x, p.y, p.z, p.w, t.x, t.y, t.z, t.w};
          const float sx = __ldg(&ax->scale);
          const float sc0 = __shfl_sync(0xffffffffu, sx, tid4 * 8);
          const float sc1 = __shfl_sync(0xffffffffu, sx, tid4 * 8 + 4);
          float d;
          uint32_t mw[8];
          direct_decode_reg<VTYPE>(w + static_cast<int64_t>(b) * TB, lane, rbook, d, mw);
          const float d_s = __shfl_sync(0xffffffffu, d, w_src);
          float sub0 = 0.0f, sub1 = 0.0f, dead2 = 0.0f, dead3 = 0.0f;
#pragma unroll
          for (int z = 0; z < 8; ++z) {
            const uint32_t mw_s = __shfl_sync(0xffffffffu, mw[z], w_src);
            uint32_t a0, a2, b0, b1;
            bytes4_to_half2x2_0x6000(mw_s, a0, a2);
            s8x4_to_half2x2(packed[z], b0, b1);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(sub0), "+f"(sub1), "+f"(dead2), "+f"(dead3)
                : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
          }
          acc0 = fmaf(d_s * sc0, sub0, acc0);
          acc1 = fmaf(d_s * sc1, sub1, acc1);
        }
        const int c0 = tid4 * 2;
        if (c0 < nc) m5_vtq_emit<IsDown, AtomicOut>(out, cell_row, cell_w, M, ec + c0, row + gid, acc0);
        if (c0 + 1 < nc) m5_vtq_emit<IsDown, AtomicOut>(out, cell_row, cell_w, M, ec + c0 + 1, row + gid, acc1);
#else
        const int src = ec + (j < nc ? j : 0);
        const int id = IsDown ? src : __ldg(cell_row + src);
        const VtqAct128* ax_base = xq + static_cast<int64_t>(id) * stride_NB;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
        for (int b = 0; b < NB_g; ++b) {
          float d;
          uint32_t mw[8];
          direct_decode_reg<VTYPE>(w + static_cast<int64_t>(b) * TB, lane, rbook, d, mw);
          vtq_accum_block_imma8816_sm75(acc0, acc1, mw, d, ax_base + b, lane, q);
        }
        const int r_out = lane >> 2;
        const int c0_out = (lane & 3) * 2;
        if (c0_out < nc) m5_vtq_emit<IsDown, AtomicOut>(out, cell_row, cell_w, M, ec + c0_out, row + r_out, acc0);
        if (c0_out + 1 < nc) m5_vtq_emit<IsDown, AtomicOut>(out, cell_row, cell_w, M, ec + c0_out + 1, row + r_out, acc1);
#else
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
#endif
#endif
      } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        // Native Ampere sm_80+ direct mma.m16n8k16 for nc in 9..16: reuses shuffled mw[8] across both 8-token halves!
        const int gid = lane >> 2;
        const int tid4 = lane & 3;
        const int w_src = (tid4 << 2) | (gid & 3) | ((gid >> 2) << 4);
        const int nc1 = nc - 8;
        const int src0 = ec + gid;
        const int src1 = ec + 8 + (gid < nc1 ? gid : 0);
        const int id0 = IsDown ? src0 : __ldg(cell_row + src0);
        const int id1 = IsDown ? src1 : __ldg(cell_row + src1);
        const VtqAct128* ax0_base = xq + static_cast<int64_t>(id0) * stride_NB;
        const VtqAct128* ax1_base = xq + static_cast<int64_t>(id1) * stride_NB;
        float acc0_0 = 0.0f, acc0_1 = 0.0f, acc1_0 = 0.0f, acc1_1 = 0.0f;
#pragma unroll 1
        for (int b = 0; b < NB_g; ++b) {
          float d;
          uint32_t mw[8];
          direct_decode_reg<VTYPE>(w + static_cast<int64_t>(b) * TB, lane, rbook, d, mw);
          const float d_s = __shfl_sync(0xffffffffu, d, w_src);
#pragma unroll
          for (int z = 0; z < 8; ++z) {
            mw[z] = __shfl_sync(0xffffffffu, mw[z], w_src);
          }
          {
            const VtqAct128* ax0 = ax0_base + b;
            const int4 p0 = __ldg(reinterpret_cast<const int4*>(ax0->qs[tid4]));
            const int4 t0 = __ldg(reinterpret_cast<const int4*>(ax0->qs[tid4]) + 1);
            const int32_t pk0[8] = {p0.x, p0.y, p0.z, p0.w, t0.x, t0.y, t0.z, t0.w};
            const float sx0 = __ldg(&ax0->scale);
            const float sc0 = __shfl_sync(0xffffffffu, sx0, tid4 * 8);
            const float sc1 = __shfl_sync(0xffffffffu, sx0, tid4 * 8 + 4);
            float sub0 = 0.0f, sub1 = 0.0f, dead2 = 0.0f, dead3 = 0.0f;
#pragma unroll
            for (int z = 0; z < 8; ++z) {
              uint32_t a0, a2, b0, b1;
              bytes4_to_half2x2_0x6000(mw[z], a0, a2);
              s8x4_to_half2x2(pk0[z], b0, b1);
              asm volatile(
                  "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                  "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                  : "+f"(sub0), "+f"(sub1), "+f"(dead2), "+f"(dead3)
                  : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
            }
            acc0_0 = fmaf(d_s * sc0, sub0, acc0_0);
            acc0_1 = fmaf(d_s * sc1, sub1, acc0_1);
          }
          {
            const VtqAct128* ax1 = ax1_base + b;
            const int4 p1 = __ldg(reinterpret_cast<const int4*>(ax1->qs[tid4]));
            const int4 t1 = __ldg(reinterpret_cast<const int4*>(ax1->qs[tid4]) + 1);
            const int32_t pk1[8] = {p1.x, p1.y, p1.z, p1.w, t1.x, t1.y, t1.z, t1.w};
            const float sx1 = __ldg(&ax1->scale);
            const float sc0 = __shfl_sync(0xffffffffu, sx1, tid4 * 8);
            const float sc1 = __shfl_sync(0xffffffffu, sx1, tid4 * 8 + 4);
            float sub0 = 0.0f, sub1 = 0.0f, dead2 = 0.0f, dead3 = 0.0f;
#pragma unroll
            for (int z = 0; z < 8; ++z) {
              uint32_t a0, a2, b0, b1;
              bytes4_to_half2x2_0x6000(mw[z], a0, a2);
              s8x4_to_half2x2(pk1[z], b0, b1);
              asm volatile(
                  "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                  "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                  : "+f"(sub0), "+f"(sub1), "+f"(dead2), "+f"(dead3)
                  : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
            }
            acc1_0 = fmaf(d_s * sc0, sub0, acc1_0);
            acc1_1 = fmaf(d_s * sc1, sub1, acc1_1);
          }
        }
        const int c0 = tid4 * 2;
        m5_vtq_emit<IsDown, AtomicOut>(out, cell_row, cell_w, M, ec + c0, row + gid, acc0_0);
        m5_vtq_emit<IsDown, AtomicOut>(out, cell_row, cell_w, M, ec + c0 + 1, row + gid, acc0_1);
        if (c0 < nc1) m5_vtq_emit<IsDown, AtomicOut>(out, cell_row, cell_w, M, ec + 8 + c0, row + gid, acc1_0);
        if (c0 + 1 < nc1) m5_vtq_emit<IsDown, AtomicOut>(out, cell_row, cell_w, M, ec + 8 + c0 + 1, row + gid, acc1_1);
#else
        const int nc1 = nc - 8;
        const int src0 = ec + j;
        const int src1 = ec + 8 + (j < nc1 ? j : 0);
        const int id0 = IsDown ? src0 : __ldg(cell_row + src0);
        const int id1 = IsDown ? src1 : __ldg(cell_row + src1);
        const VtqAct128* ax0_base = xq + static_cast<int64_t>(id0) * stride_NB;
        const VtqAct128* ax1_base = xq + static_cast<int64_t>(id1) * stride_NB;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        float acc0_0 = 0.0f, acc0_1 = 0.0f, acc1_0 = 0.0f, acc1_1 = 0.0f;
#pragma unroll 1
        for (int b = 0; b < NB_g; ++b) {
          float d;
          uint32_t mw[8];
          direct_decode_reg<VTYPE>(w + static_cast<int64_t>(b) * TB, lane, rbook, d, mw);
          vtq_accum_block_imma8816_sm75(acc0_0, acc0_1, mw, d, ax0_base + b, lane, q);
          vtq_accum_block_imma8816_sm75(acc1_0, acc1_1, mw, d, ax1_base + b, lane, q);
        }
        const int r_out = lane >> 2;
        const int c0_out = (lane & 3) * 2;
        m5_vtq_emit<IsDown, AtomicOut>(out, cell_row, cell_w, M, ec + c0_out, row + r_out, acc0_0);
        m5_vtq_emit<IsDown, AtomicOut>(out, cell_row, cell_w, M, ec + c0_out + 1, row + r_out, acc0_1);
        if (c0_out < nc1) m5_vtq_emit<IsDown, AtomicOut>(out, cell_row, cell_w, M, ec + 8 + c0_out, row + r_out, acc1_0);
        if (c0_out + 1 < nc1) m5_vtq_emit<IsDown, AtomicOut>(out, cell_row, cell_w, M, ec + 8 + c0_out + 1, row + r_out, acc1_1);
#else
        float acc0[8] = {}, acc1[8] = {};
#pragma unroll 1
        for (int b = 0; b < NB_g; ++b) {
          float d;
          uint32_t mw[8];
          direct_decode_reg<VTYPE>(w + static_cast<int64_t>(b) * TB, lane, rbook, d, mw);
          const float sa = __shfl_sync(0xffffffffu, d, rr);
          const float sb = __shfl_sync(0xffffffffu, d, rr + 2);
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
#endif
#endif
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

// Runtime toggle for BM=64 x BN=64 Prefill VTQ HMMA kernel + Fused Up+ReLU2+Rot128 epilogue (default ON).
inline bool m5_vtq_bm64_enabled() {
  static const bool kOn = []() -> bool {
    const char* e = std::getenv("VX_M5_VTQ_BM64");
    return !(e && *e == '0' && e[1] == '\0');
  }();
  return kOn;
}

// High-throughput BM=64 x BN=64 Volta HMMA.884 Prefill VTQ kernel (34.3 KB SMEM -> 2 CTAs/SM, 0 B spill!):
//   - Adaptive 3-shape warp tiling (8x1 for nc<=16, 4x2 for nc<=32, 2x4 for nc=33..64): 100% active warps,
//     reading every VTQ expert weight ONCE per 64 cells (2x less weight traffic & VTQ decode than nc<=32!).
//   - All 8 warps decode 8 super-tiles (64 rows) in parallel into bank-conflict-free w_sm[8][8][32] (16 KB).
//   - Aliased y_sm[64][65] epilogue supports:
//     * FusedRelu2Rot=true (Up): clamped_relu2 + rot128_2x64_in_reg + Quadpair FP16 store directly to d_exp_h_rot_f16
//       (eliminates 100% of d_exp_h HBM traffic and separate m5_vtq_rot_f16 launch!).
//     * IsDown=true, AtomicOut=true (Down): 64-column contiguous coalesced atomicAdd (32x fewer L2 atomic txns!).
template <int VTYPE, bool IsDown, bool AtomicOut, int EpilogueMode>
__global__ void __launch_bounds__(256, 2) m5_vtq_prefill_bm64_kernel(
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts, int ng_host,
    const int* __restrict__ d_counts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const __half* __restrict__ x_rot_f16, int K, int M, float clamp_c,
    void* __restrict__ out_raw, const int32_t* __restrict__ g_ff) {
  using namespace vx::quant::vtq;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  __shared__ alignas(16) union {
    struct {
      uint4 x_sm[64][17];     // 17,408 B: [c_loc][u4_i] (stride 17 -> 0 bank conflicts!)
      uint2 w_sm[8][8][32];   // 16,384 B: [m_sub][z][lane] (100% 0 bank conflicts!)
    } k;
    float y_sm[64][65];       // 16,640 B: [c_loc][m_loc] (stride 65 -> 0 bank conflicts!)
  } sm;                       // Total union: 33,792 B + 512 B meta = 34,304 B -> 2 CTAs/SM on V100!
  __shared__ int sh_ids[64];
  __shared__ float sh_w[64];

  const int ng = d_counts ? d_counts[0] : ng_host;
  if (static_cast<int>(blockIdx.y) >= ng) return;

  const int stride_NB = K >> 7;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800))
  const int q = lane_quadpair(lane);
  const int j = lane_row(lane);
  const int ra = (lane & 1) + 4 * (lane >> 4);
#endif
  const int cta_tile0 = static_cast<int>(blockIdx.x) * 8;
  const int cta_row0 = cta_tile0 * 8;
  const int my_tile = cta_tile0 + warp;

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);

  const uint4* x_qp_u4 = reinterpret_cast<const uint4*>(x_rot_f16);
  const int half_idx = static_cast<int>(blockIdx.x) & 1;
  const int blk_m = static_cast<int>(blockIdx.x) >> 1;
  const int nb_out = M >> 7;
  const int ks_z = (IsDown && AtomicOut && EpilogueMode == 0) ? static_cast<int>(blockIdx.z) : 0;
  const int ks_stride = (IsDown && AtomicOut && EpilogueMode == 0) ? static_cast<int>(gridDim.z) : 1;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    int NB_g = stride_NB;
    if constexpr (!IsDown) {
      if (g_ff) {
        const int m_tiles_g = __ldg(g_ff + g) >> 3;
        if (cta_tile0 >= m_tiles_g) continue;
      }
    } else {
      if (g_ff) {
        NB_g = __ldg(g_ff + g) >> 7;
      }
      if constexpr (AtomicOut) {
        if (NB_g <= 0 || ks_z >= NB_g) continue;
      }
    }

    const int64_t tile_offs = static_cast<int64_t>(my_tile) * NB_g * TB;
    const uint8_t* w_my = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptrs[g])) + tile_offs;
    const int end = starts[g + 1];

    for (int ec = starts[g]; ec < end;) {
      const int nc = min(end - ec, 64);
      if (tid < nc) {
        sh_ids[tid] = IsDown ? (ec + tid) : __ldg(cell_row + ec + tid);
      }
      __syncthreads();

      const int mode = (nc > 32) ? 2 : ((nc > 16) ? 1 : 0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      // Native Ampere sm_80+ direct zero-shuffle mma.m16n8k16 (clean-room MIT):
      // 100% 16x8x16 Tensor Core fill, 0 shuffles, 4x fewer accumulator regs, 0 final quadpair reduction!
      const int gid = lane >> 2;
      const int tid4 = lane & 3;
      const int w_lane = (tid4 << 2) | (gid & 3) | ((gid >> 2) << 4);
      const int mp_start = (mode == 2) ? ((warp >> 2) * 2) : (warp >> 1);
      const int mp_cnt = (mode == 2) ? 2 : 1;
      const int n_start = (mode == 2) ? ((warp & 3) * 16) : ((mode == 1) ? ((warp & 1) * 16) : ((warp & 1) * 8));
      const bool has_n0 = (n_start < nc);
      const bool has_n1 = (mode >= 1) && (n_start + 8 < nc);

      float acc[2][2][4];
#pragma unroll
      for (int mp = 0; mp < 2; ++mp) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[mp][nt][i] = 0.0f;
        }
      }

      const int total_u4 = nc << 4;
      const int c0_idx = has_n0 ? min(n_start + gid, nc - 1) : 0;
      const int c1_idx = has_n1 ? min(n_start + 8 + gid, nc - 1) : 0;

#pragma unroll 1
      for (int b = ks_z; b < NB_g; b += ks_stride) {
        // 1a. Cooperative coalesced 128-bit load of x_sm[0..nc-1][0..15]
        for (int idx = tid; idx < total_u4; idx += 256) {
          const int c_loc = idx >> 4;
          const int u4_i = idx & 15;
          const int id = sh_ids[c_loc];
          sm.k.x_sm[c_loc][u4_i] = __ldg(x_qp_u4 + (static_cast<int64_t>(id) * stride_NB + b) * 16 + u4_i);
        }

        // 1b. Parallel 8-warp VTQ decode (each warp decodes 1 of the 8 super-tiles -> w_sm[warp][z][lane]!)
        {
          float d;
          uint32_t mw[8];
          direct_decode_reg<VTYPE>(w_my + static_cast<int64_t>(b) * TB, lane, rbook, d, mw);
          const __half2 d_h2 = __float2half2_rn(d * 8.0f);
#pragma unroll
          for (int z = 0; z < 8; ++z) {
            uint32_t a0_u, a1_u;
            bytes4_to_half2x2_0x6000(mw[z], a0_u, a1_u);
            const __half2 ha0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
            const __half2 ha1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
            sm.k.w_sm[warp][z][lane] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&ha0),
                *reinterpret_cast<const uint32_t*>(&ha1));
          }
        }
        __syncthreads();

        // 2. Direct Ampere mma.m16n8k16 outer-product loop (0 shuffles, 0 bank conflicts on w_sm!)
        if (has_n0) {
#pragma unroll
          for (int z = 0; z < 8; ++z) {
            const int u2_off = tid4 * 8 + z;
            const uint2 b0 = reinterpret_cast<const uint2*>(sm.k.x_sm[c0_idx])[u2_off];
            const uint2 b1 = has_n1 ? reinterpret_cast<const uint2*>(sm.k.x_sm[c1_idx])[u2_off] : b0;

            const uint2 wa0 = sm.k.w_sm[mp_start * 2 + 0][z][w_lane];
            const uint2 wa1 = sm.k.w_sm[mp_start * 2 + 1][z][w_lane];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc[0][0][0]), "+f"(acc[0][0][1]), "+f"(acc[0][0][2]), "+f"(acc[0][0][3])
                : "r"(wa0.x), "r"(wa1.x), "r"(wa0.y), "r"(wa1.y), "r"(b0.x), "r"(b0.y));
            if (has_n1) {
              asm volatile(
                  "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                  "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                  : "+f"(acc[0][1][0]), "+f"(acc[0][1][1]), "+f"(acc[0][1][2]), "+f"(acc[0][1][3])
                  : "r"(wa0.x), "r"(wa1.x), "r"(wa0.y), "r"(wa1.y), "r"(b1.x), "r"(b1.y));
            }
            if (mp_cnt == 2) {
              const uint2 wa2 = sm.k.w_sm[mp_start * 2 + 2][z][w_lane];
              const uint2 wa3 = sm.k.w_sm[mp_start * 2 + 3][z][w_lane];
              asm volatile(
                  "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                  "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                  : "+f"(acc[1][0][0]), "+f"(acc[1][0][1]), "+f"(acc[1][0][2]), "+f"(acc[1][0][3])
                  : "r"(wa2.x), "r"(wa3.x), "r"(wa2.y), "r"(wa3.y), "r"(b0.x), "r"(b0.y));
              if (has_n1) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[1][1][0]), "+f"(acc[1][1][1]), "+f"(acc[1][1][2]), "+f"(acc[1][1][3])
                    : "r"(wa2.x), "r"(wa3.x), "r"(wa2.y), "r"(wa3.y), "r"(b1.x), "r"(b1.y));
              }
            }
          }
        }
        __syncthreads();  // Done reading x_sm/w_sm before next b or aliasing y_sm!
      }

      // 3. Direct scatter into aliased y_sm[64][65] (ZERO quadpair shuffles!)
      if constexpr (IsDown) {
        if (tid < nc) {
          sh_w[tid] = __ldg(cell_w + ec + tid);
          if constexpr (AtomicOut) {
            sh_ids[tid] = __ldg(cell_row + ec + tid);
          }
        }
      }
      auto store_acc_tile_s80 = [&](const float (&a)[4], int mp, int n_off) {
        const int c0 = n_off + tid4 * 2;
        const int c1 = c0 + 1;
        const int r0 = mp * 16 + gid;
        const int r1 = r0 + 8;
        if (c0 < nc) {
          sm.y_sm[c0][r0] = a[0] * 0.125f;
          sm.y_sm[c0][r1] = a[2] * 0.125f;
        }
        if (c1 < nc) {
          sm.y_sm[c1][r0] = a[1] * 0.125f;
          sm.y_sm[c1][r1] = a[3] * 0.125f;
        }
      };
      if (has_n0) {
        store_acc_tile_s80(acc[0][0], mp_start, n_start);
        if (has_n1) store_acc_tile_s80(acc[0][1], mp_start, n_start + 8);
        if (mp_cnt == 2) {
          store_acc_tile_s80(acc[1][0], mp_start + 1, n_start);
          if (has_n1) store_acc_tile_s80(acc[1][1], mp_start + 1, n_start + 8);
        }
      }
#else
      const int m_start = (mode == 2) ? ((warp >> 2) * 4) : ((mode == 1) ? ((warp >> 1) * 2) : warp);
      const int m_cnt = (mode == 2) ? 4 : ((mode == 1) ? 2 : 1);
      const int n_start = (mode == 2) ? ((warp & 3) * 16) : ((mode == 1) ? ((warp & 1) * 16) : 0);
      const bool has_n0 = (n_start < nc);
      const bool has_n1 = (n_start + 8 < nc);

      (void)ra;
      const int total_u4 = nc << 4;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
      const int gid = lane >> 2;
      const int t4 = lane & 3;
      const int c0_idx = has_n0 ? min(n_start + gid, nc - 1) : 0;
      const int c1_idx = has_n1 ? min(n_start + 8 + gid, nc - 1) : 0;
      uint32_t (*w_sm_u32)[16][32] = reinterpret_cast<uint32_t (*)[16][32]>(sm.k.w_sm);
      float acc[2][2][4];
#pragma unroll
      for (int mp = 0; mp < 2; ++mp)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[mp][nt][i] = 0.0f;

#pragma unroll 1
      for (int b = ks_z; b < NB_g; b += ks_stride) {
        for (int idx = tid; idx < total_u4; idx += 256) {
          const int c_loc = idx >> 4;
          const int u4_i = idx & 15;
          const int id = sh_ids[c_loc];
          sm.k.x_sm[c_loc][u4_i] = __ldg(x_qp_u4 + (static_cast<int64_t>(id) * stride_NB + b) * 16 + u4_i);
        }
        {
          float d;
          uint32_t mw[8];
          direct_decode_reg<VTYPE>(w_my + static_cast<int64_t>(b) * TB, lane, rbook, d, mw);
          const __half2 d_h2 = __float2half2_rn(d * 8.0f);
#pragma unroll
          for (int z = 0; z < 8; ++z) {
            uint32_t a0_u, a1_u;
            bytes4_to_half2x2_0x6000(mw[z], a0_u, a1_u);
            const __half2 ha0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
            const __half2 ha1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
            const int k16 = q * 4 + (z >> 1);
            const int t4_lo = (z & 1) * 2;
            *reinterpret_cast<uint2*>(&w_sm_u32[warp][k16][j * 4 + t4_lo]) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&ha0),
                *reinterpret_cast<const uint32_t*>(&ha1));
          }
        }
        __syncthreads();

        if (has_n0) {
          const uint32_t* xb0 = reinterpret_cast<const uint32_t*>(sm.k.x_sm[c0_idx]);
          const uint32_t* xb1 = reinterpret_cast<const uint32_t*>(sm.k.x_sm[c1_idx]);
#pragma unroll 4
          for (int k16 = 0; k16 < 16; ++k16) {
            const uint32_t b0 = xb0[k16 * 4 + t4];
            const uint32_t b1 = has_n1 ? xb1[k16 * 4 + t4] : b0;
            const uint32_t a0_top = w_sm_u32[m_start][k16][lane];
            const uint32_t a0_bot = (m_cnt >= 2) ? w_sm_u32[m_start + 1][k16][lane] : 0u;
            vtq_mma_m16n8k8_f32_f16(acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], a0_top, a0_bot, b0);
            if (has_n1) {
              vtq_mma_m16n8k8_f32_f16(acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], a0_top, a0_bot, b1);
            }
            if (m_cnt == 4) {
              const uint32_t a1_top = w_sm_u32[m_start + 2][k16][lane];
              const uint32_t a1_bot = w_sm_u32[m_start + 3][k16][lane];
              vtq_mma_m16n8k8_f32_f16(acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], a1_top, a1_bot, b0);
              if (has_n1) {
                vtq_mma_m16n8k8_f32_f16(acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], a1_top, a1_bot, b1);
              }
            }
          }
        }
        __syncthreads();
      }

      if constexpr (IsDown) {
        if (tid < nc) {
          sh_w[tid] = __ldg(cell_w + ec + tid);
          if constexpr (AtomicOut) {
            sh_ids[tid] = __ldg(cell_row + ec + tid);
          }
        }
      }
      auto store_acc_pair = [&](const float (&a)[4], int m_sub0, bool has_sub1, int n_off) {
        const int c_lo = n_off + 2 * t4;
        const int c_hi = c_lo + 1;
        if (c_lo < nc) {
          sm.y_sm[c_lo][m_sub0 * 8 + gid] = a[0] * 0.125f;
          if (has_sub1) sm.y_sm[c_lo][(m_sub0 + 1) * 8 + gid] = a[2] * 0.125f;
        }
        if (c_hi < nc) {
          sm.y_sm[c_hi][m_sub0 * 8 + gid] = a[1] * 0.125f;
          if (has_sub1) sm.y_sm[c_hi][(m_sub0 + 1) * 8 + gid] = a[3] * 0.125f;
        }
      };
      if (has_n0) {
        store_acc_pair(acc[0][0], m_start, m_cnt >= 2, n_start);
        if (has_n1) store_acc_pair(acc[0][1], m_start, m_cnt >= 2, n_start + 8);
        if (m_cnt == 4) {
          store_acc_pair(acc[1][0], m_start + 2, true, n_start);
          if (has_n1) store_acc_pair(acc[1][1], m_start + 2, true, n_start + 8);
        }
      }
#else
      float acc[4][2][8];
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[mt][nt][i] = 0.0f;
        }
      }

      const int c0_idx = has_n0 ? min(n_start + j, nc - 1) : 0;
      const int c1_idx = has_n1 ? min(n_start + 8 + j, nc - 1) : 0;

#pragma unroll 1
      for (int b = ks_z; b < NB_g; b += ks_stride) {
        // 1a. Cooperative coalesced 128-bit load of x_sm[0..nc-1][0..15]
        for (int idx = tid; idx < total_u4; idx += 256) {
          const int c_loc = idx >> 4;
          const int u4_i = idx & 15;
          const int id = sh_ids[c_loc];
          sm.k.x_sm[c_loc][u4_i] = __ldg(x_qp_u4 + (static_cast<int64_t>(id) * stride_NB + b) * 16 + u4_i);
        }
        {
          float d;
          uint32_t mw[8];
          direct_decode_reg<VTYPE>(w_my + static_cast<int64_t>(b) * TB, lane, rbook, d, mw);
          const __half2 d_h2 = __float2half2_rn(d * 8.0f);
#pragma unroll
          for (int z = 0; z < 8; ++z) {
            uint32_t a0_u, a1_u;
            bytes4_to_half2x2_0x6000(mw[z], a0_u, a1_u);
            const __half2 ha0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
            const __half2 ha1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
            sm.k.w_sm[warp][z][lane] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&ha0),
                *reinterpret_cast<const uint32_t*>(&ha1));
          }
        }
        __syncthreads();

        if (has_n0) {
#pragma unroll
          for (int z = 0; z < 8; ++z) {
            const int u2_off = q * 8 + z;
            const uint2 b0 = reinterpret_cast<const uint2*>(sm.k.x_sm[c0_idx])[u2_off];
            const uint2 b1 = has_n1 ? reinterpret_cast<const uint2*>(sm.k.x_sm[c1_idx])[u2_off] : b0;

            const uint2 a0 = sm.k.w_sm[m_start][z][lane];
            vtq_mma_m8n8k4(acc[0][0], a0.x, a0.y, b0.x, b0.y);
            if (has_n1) vtq_mma_m8n8k4(acc[0][1], a0.x, a0.y, b1.x, b1.y);

            if (m_cnt >= 2) {
              const uint2 a1 = sm.k.w_sm[m_start + 1][z][lane];
              vtq_mma_m8n8k4(acc[1][0], a1.x, a1.y, b0.x, b0.y);
              if (has_n1) vtq_mma_m8n8k4(acc[1][1], a1.x, a1.y, b1.x, b1.y);
            }
            if (m_cnt == 4) {
              const uint2 a2 = sm.k.w_sm[m_start + 2][z][lane];
              vtq_mma_m8n8k4(acc[2][0], a2.x, a2.y, b0.x, b0.y);
              if (has_n1) vtq_mma_m8n8k4(acc[2][1], a2.x, a2.y, b1.x, b1.y);
              const uint2 a3 = sm.k.w_sm[m_start + 3][z][lane];
              vtq_mma_m8n8k4(acc[3][0], a3.x, a3.y, b0.x, b0.y);
              if (has_n1) vtq_mma_m8n8k4(acc[3][1], a3.x, a3.y, b1.x, b1.y);
            }
          }
        }
        __syncthreads();
      }

      if constexpr (IsDown) {
        if (tid < nc) {
          sh_w[tid] = __ldg(cell_w + ec + tid);
          if constexpr (AtomicOut) {
            sh_ids[tid] = __ldg(cell_row + ec + tid);
          }
        }
      }
      auto store_acc_tile = [&](float (&a)[8], int m_sub, int n_off) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          a[i] += __shfl_xor_sync(0xffffffffu, a[i], 4);
          a[i] += __shfl_xor_sync(0xffffffffu, a[i], 8);
          const int c_loc = n_off + (lane & 2) + (i & 1) + (i & 4);
          if (q == 0 && c_loc < nc) {
            sm.y_sm[c_loc][m_sub * 8 + ra + (i & 2)] = a[i] * 0.125f;
          }
        }
      };
      if (has_n0) {
        store_acc_tile(acc[0][0], m_start, n_start);
        if (has_n1) store_acc_tile(acc[0][1], m_start, n_start + 8);
        if (m_cnt >= 2) {
          store_acc_tile(acc[1][0], m_start + 1, n_start);
          if (has_n1) store_acc_tile(acc[1][1], m_start + 1, n_start + 8);
        }
        if (m_cnt == 4) {
          store_acc_tile(acc[2][0], m_start + 2, n_start);
          if (has_n1) store_acc_tile(acc[2][1], m_start + 2, n_start + 8);
          store_acc_tile(acc[3][0], m_start + 3, n_start);
          if (has_n1) store_acc_tile(acc[3][1], m_start + 3, n_start + 8);
        }
      }
#endif
#endif
      __syncthreads();

      // 4. Coalesced epilogue from y_sm[0..nc-1][0..63]
      if constexpr (EpilogueMode == 1) {
        uint2* dst_qp = reinterpret_cast<uint2*>(out_raw);
        const int half_warp = lane >> 4;
        const int sub16 = lane & 15;
        const int q_dst = (sub16 >> 2) & 3;
        const int w_dst = (half_idx << 2) | (sub16 & 3);
        const int lane_off = q_dst * 8 + w_dst;
        // Loop uniformly across all 32 lanes of every warp so rot128_2x64_in_reg shuffles never diverge!
        for (int c_base = 0; c_base < nc; c_base += 16) {
          const int c_loc = c_base + warp * 2 + half_warp;
          float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
          if (c_loc < nc) {
            const float* row_y = sm.y_sm[c_loc] + sub16 * 4;
            v0 = clamped_relu2(row_y[0], clamp_c);
            v1 = clamped_relu2(row_y[1], clamp_c);
            v2 = clamped_relu2(row_y[2], clamp_c);
            v3 = clamped_relu2(row_y[3], clamp_c);
          }
          rot128_2x64_in_reg(v0, v1, v2, v3, lane);
          if (c_loc < nc) {
            const __half2 h0 = __floats2half2_rn(v0, v1);
            const __half2 h1 = __floats2half2_rn(v2, v3);
            const int64_t blk_id = static_cast<int64_t>(ec + c_loc) * nb_out + blk_m;
            dst_qp[blk_id * 32 + lane_off] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h0),
                *reinterpret_cast<const uint32_t*>(&h1));
          }
        }
      } else if constexpr (EpilogueMode == 2) {
        // Fused clamped_relu2 + FP16 clamp directly into contiguous __half[nc, M] for VTQ_NM W_dn:
        // halves d_exp_h HBM writes (and 6x HBM reads in NM HMMA down) AND halves d_exp_h VRAM!
        __half2* out_h2 = reinterpret_cast<__half2*>(out_raw);
        const int total_out2 = nc << 5;
        const int M2 = M >> 1;
        const int cta_row0_2 = cta_row0 >> 1;
        for (int idx = tid; idx < total_out2; idx += 256) {
          const int c_loc = idx >> 5;
          const int m2 = idx & 31;
          const float v0 = fminf(clamped_relu2(sm.y_sm[c_loc][m2 * 2 + 0], clamp_c), 65504.0f);
          const float v1 = fminf(clamped_relu2(sm.y_sm[c_loc][m2 * 2 + 1], clamp_c), 65504.0f);
          out_h2[static_cast<int64_t>(ec + c_loc) * M2 + cta_row0_2 + m2] = __floats2half2_rn(v0, v1);
        }
      } else {
        float* out = reinterpret_cast<float*>(out_raw);
        const int total_out = nc << 6;
        for (int idx = tid; idx < total_out; idx += 256) {
          const int c_loc = idx >> 6;
          const int m_loc = idx & 63;
          const float val = sm.y_sm[c_loc][m_loc];
          if constexpr (IsDown) {
            const float wv = val * sh_w[c_loc];
            if constexpr (AtomicOut) {
              atomicAdd(out + static_cast<int64_t>(sh_ids[c_loc]) * M + cta_row0 + m_loc, wv);
            } else {
              out[static_cast<int64_t>(ec + c_loc) * M + cta_row0 + m_loc] = wv;
            }
          } else {
            out[static_cast<int64_t>(ec + c_loc) * M + cta_row0 + m_loc] = val;
          }
        }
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
  __shared__ alignas(16) uint2 s_tile[8][8][33];  // 16,896 B: [warp][row_in_8][u2_col], stride 33 -> 0 bank conflicts!
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int warp_global = static_cast<int>(blockIdx.x) * 8 + warp;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int total_tiles = (n_rows >> 3) * nb_128;
  if (warp_global >= total_tiles) return;

  const int mt = warp_global / nb_128;
  const int b = warp_global - mt * nb_128;
  const int r_loc = lane_row(lane);
  const int q = lane_quadpair(lane);

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);
  float d_cur = 0.0f;
  uint32_t mw[8];
  direct_decode_reg<VTYPE>(w_qp + static_cast<size_t>(warp_global) * TB, lane, rbook, d_cur, mw);

  const __half2 d_h2 = __float2half2_rn(d_cur * 8.0f);
  const int q_base = q * 8;
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    uint32_t a0_u, a1_u;
    bytes4_to_half2x2_0x6000(mw[z], a0_u, a1_u);
    const __half2 ha0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
    const __half2 ha1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
    s_tile[warp][r_loc][q_base + z] = make_uint2(*reinterpret_cast<const uint32_t*>(&ha0),
                                                 *reinterpret_cast<const uint32_t*>(&ha1));
  }
  __syncwarp();

  // 100% coalesced 128-bit uint4 stores: 2 rows/iter x 16 lanes = 32 lanes writing two 256B row segments in parallel!
  const int r_sub = lane >> 4;    // 0..1
  const int u4_i = lane & 15;     // 0..15 (16 uint4s = 128 halfs = 256 B!)
  uint4* dst_u4 = reinterpret_cast<uint4*>(dst_f16);
  const size_t row_u4_stride = static_cast<size_t>(nb_128) * 16ULL;
  const size_t b_u4_off = static_cast<size_t>(b) * 16ULL + static_cast<size_t>(u4_i);
#pragma unroll
  for (int r0 = 0; r0 < 8; r0 += 2) {
    const int rr = r0 + r_sub;
    const uint2 v0 = s_tile[warp][rr][u4_i * 2 + 0];
    const uint2 v1 = s_tile[warp][rr][u4_i * 2 + 1];
    dst_u4[static_cast<size_t>(mt * 8 + rr) * row_u4_stride + b_u4_off] = make_uint4(v0.x, v0.y, v1.x, v1.y);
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

// ---- Wave 1C-1 + Wave 3B: Zero-H2D Sorted-Bucket Batched VTQ cuBLAS Helpers (up to 8 experts in 1 launch!) ----
struct M5VtqBatchDesc8 {
  int g_cnt;
  int n_pad;
  uint64_t w_ptr[8];
  int32_t c_off[8];
  int32_t nc[8];
  int32_t ff[8];  // 0 => full n_rows/ff_e; >0 (mult of 128) => live rows/cols (zero-pads tail)
};

template <int VTYPE>
static __global__ void __launch_bounds__(256, 4) m5_vtq_dequant_qp_batched_to_f16_kernel(
    M5VtqBatchDesc8 desc, __half* __restrict__ dst_base, int n_rows, int nb_128) {
  using namespace vx::quant::vtq;
  constexpr int TB = Traits<VTYPE>::kTileBytes;
  __shared__ alignas(16) uint2 s_tile[8][8][33];
  const int g = static_cast<int>(blockIdx.y);
  if (g >= desc.g_cnt) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int warp_global = static_cast<int>(blockIdx.x) * 8 + warp;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int total_tiles = (n_rows >> 3) * nb_128;
  if (warp_global >= total_tiles) return;

  const uint8_t* w_qp = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(desc.w_ptr[g]));
  __half* dst_f16 = dst_base + static_cast<size_t>(g) * static_cast<size_t>(n_rows) * static_cast<size_t>(nb_128) * 128ULL;

  const int mt = warp_global / nb_128;
  const int b = warp_global - mt * nb_128;
  const int ff_g = desc.ff[g];
  if (ff_g > 0 && mt * 8 >= ff_g) {
    const int r_sub = lane >> 4;
    const int u4_i = lane & 15;
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_f16);
    const size_t row_u4_stride = static_cast<size_t>(nb_128) * 16ULL;
    const size_t b_u4_off = static_cast<size_t>(b) * 16ULL + static_cast<size_t>(u4_i);
#pragma unroll
    for (int r0 = 0; r0 < 8; r0 += 2) {
      dst_u4[static_cast<size_t>(mt * 8 + r0 + r_sub) * row_u4_stride + b_u4_off] = make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }
  const int r_loc = lane_row(lane);
  const int q = lane_quadpair(lane);

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);
  float d_cur = 0.0f;
  uint32_t mw[8];
  direct_decode_reg<VTYPE>(w_qp + static_cast<size_t>(warp_global) * TB, lane, rbook, d_cur, mw);

  const __half2 d_h2 = __float2half2_rn(d_cur * 8.0f);
  const int q_base = q * 8;
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    uint32_t a0_u, a1_u;
    bytes4_to_half2x2_0x6000(mw[z], a0_u, a1_u);
    const __half2 ha0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
    const __half2 ha1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
    s_tile[warp][r_loc][q_base + z] = make_uint2(*reinterpret_cast<const uint32_t*>(&ha0),
                                                 *reinterpret_cast<const uint32_t*>(&ha1));
  }
  __syncwarp();

  const int r_sub = lane >> 4;
  const int u4_i = lane & 15;
  uint4* dst_u4 = reinterpret_cast<uint4*>(dst_f16);
  const size_t row_u4_stride = static_cast<size_t>(nb_128) * 16ULL;
  const size_t b_u4_off = static_cast<size_t>(b) * 16ULL + static_cast<size_t>(u4_i);
#pragma unroll
  for (int r0 = 0; r0 < 8; r0 += 2) {
    const int rr = r0 + r_sub;
    const uint2 v0 = s_tile[warp][rr][u4_i * 2 + 0];
    const uint2 v1 = s_tile[warp][rr][u4_i * 2 + 1];
    dst_u4[static_cast<size_t>(mt * 8 + rr) * row_u4_stride + b_u4_off] = make_uint4(v0.x, v0.y, v1.x, v1.y);
  }
}

inline void launch_m5_vtq_dequant_qp_batched_to_f16(int vtype, const M5VtqBatchDesc8& desc,
                                                    __half* dst_base, int n_rows, int K, cudaStream_t s) {
  using namespace vx::quant::vtq;
  if (desc.g_cnt <= 0 || n_rows <= 0 || K <= 0) return;
  const int nb_128 = K >> 7;
  const int total_tiles = (n_rows >> 3) * nb_128;
  const dim3 grd(static_cast<unsigned>((total_tiles + 7) >> 3), static_cast<unsigned>(desc.g_cnt));
  switch (vtype) {
    case kVTQ_T2:   m5_vtq_dequant_qp_batched_to_f16_kernel<kVTQ_T2><<<grd, 256, 0, s>>>(desc, dst_base, n_rows, nb_128); break;
    case kVTQ_T2P5: m5_vtq_dequant_qp_batched_to_f16_kernel<kVTQ_T2P5><<<grd, 256, 0, s>>>(desc, dst_base, n_rows, nb_128); break;
    case kVTQ_T3:   m5_vtq_dequant_qp_batched_to_f16_kernel<kVTQ_T3><<<grd, 256, 0, s>>>(desc, dst_base, n_rows, nb_128); break;
    case kVTQ_T3P5: m5_vtq_dequant_qp_batched_to_f16_kernel<kVTQ_T3P5><<<grd, 256, 0, s>>>(desc, dst_base, n_rows, nb_128); break;
    case kVTQ_T4:   m5_vtq_dequant_qp_batched_to_f16_kernel<kVTQ_T4><<<grd, 256, 0, s>>>(desc, dst_base, n_rows, nb_128); break;
    case kVTQ_T5:   m5_vtq_dequant_qp_batched_to_f16_kernel<kVTQ_T5><<<grd, 256, 0, s>>>(desc, dst_base, n_rows, nb_128); break;
    default: ::vx::fail("mistral5: unsupported VTQ type {} in dequant_qp_batched_to_f16", vtype);
  }
}

static __global__ void __launch_bounds__(256, 4) m5_vtq_gather_batched_f16_kernel(
    const __half* __restrict__ src_f16, const int32_t* __restrict__ cell_rows,
    M5VtqBatchDesc8 desc, __half* __restrict__ dst_base, int K) {
  const int g = static_cast<int>(blockIdx.z);
  const int row = static_cast<int>(blockIdx.y);
  if (g >= desc.g_cnt || row >= desc.nc[g]) return;
  const int id = __ldg(cell_rows + desc.c_off[g] + row);
  const int vec_cols = K >> 3;
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (c >= vec_cols) return;
  const uint4* s = reinterpret_cast<const uint4*>(src_f16 + static_cast<size_t>(id) * static_cast<size_t>(K));
  uint4* d = reinterpret_cast<uint4*>(
      dst_base + (static_cast<size_t>(g) * static_cast<size_t>(desc.n_pad) + static_cast<size_t>(row)) * static_cast<size_t>(K));
  d[c] = __ldg(s + c);
}

inline void launch_m5_vtq_gather_batched_f16(const __half* src_f16, const int32_t* cell_rows,
                                             const M5VtqBatchDesc8& desc, __half* dst_base, int K, cudaStream_t s) {
  if (desc.g_cnt <= 0 || desc.n_pad <= 0 || K <= 0) return;
  const dim3 grd(static_cast<unsigned>(((K >> 3) + 255) >> 8),
                 static_cast<unsigned>(desc.n_pad),
                 static_cast<unsigned>(desc.g_cnt));
  m5_vtq_gather_batched_f16_kernel<<<grd, 256, 0, s>>>(src_f16, cell_rows, desc, dst_base, K);
}

static __global__ void __launch_bounds__(128) m5_vtq_rot_batched_f16_kernel(
    const float* __restrict__ src_f32, __half* __restrict__ dst_qp_f16,
    M5VtqBatchDesc8 desc, int K, float clamp_c) {
  const int g = static_cast<int>(blockIdx.y);
  if (g >= desc.g_cnt) return;
  const int nc_g = desc.nc[g];
  const int nb = K >> 7;
  const int blk_id = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (blk_id >= nc_g * nb) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t g_blk_off = static_cast<int64_t>(g) * static_cast<int64_t>(desc.n_pad) * static_cast<int64_t>(nb) + blk_id;
  const float4 raw = *reinterpret_cast<const float4*>(src_f32 + g_blk_off * 128 + lane * 4);
  float v0 = clamped_relu2(raw.x, clamp_c);
  float v1 = clamped_relu2(raw.y, clamp_c);
  float v2 = clamped_relu2(raw.z, clamp_c);
  float v3 = clamped_relu2(raw.w, clamp_c);
  vx::quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
  const __half2 h0 = __floats2half2_rn(v0, v1);
  const __half2 h1 = __floats2half2_rn(v2, v3);
  const int q_dst = (lane >> 2) & 3;
  const int w_dst = ((lane >> 4) << 2) | (lane & 3);
  reinterpret_cast<uint2*>(dst_qp_f16)[g_blk_off * 32 + q_dst * 8 + w_dst] =
      make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

inline void launch_m5_vtq_rot_batched_f16(const float* src_f32, __half* dst_qp_f16,
                                          const M5VtqBatchDesc8& desc, int K, float clamp_c, cudaStream_t s) {
  if (desc.g_cnt <= 0 || desc.n_pad <= 0 || K <= 0) return;
  const int nb = K >> 7;
  const dim3 grd(static_cast<unsigned>((desc.n_pad * nb + 3) >> 2), static_cast<unsigned>(desc.g_cnt));
  m5_vtq_rot_batched_f16_kernel<<<grd, 128, 0, s>>>(src_f32, dst_qp_f16, desc, K, clamp_c);
}

static __global__ void __launch_bounds__(256, 4) m5_vtq_scatter_batched_weighted_add_f32_kernel(
    const float* __restrict__ src_f32, const int32_t* __restrict__ cell_rows,
    const float* __restrict__ cell_w, M5VtqBatchDesc8 desc, float* __restrict__ z_out, int D_lat) {
  const int g = static_cast<int>(blockIdx.z);
  const int row = static_cast<int>(blockIdx.y);
  if (g >= desc.g_cnt || row >= desc.nc[g]) return;
  const int cell = desc.c_off[g] + row;
  const int id = __ldg(cell_rows + cell);
  const float w = __ldg(cell_w + cell);
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (c >= D_lat) return;
  const size_t src_row = static_cast<size_t>(g) * static_cast<size_t>(desc.n_pad) + static_cast<size_t>(row);
  const float v = src_f32[src_row * static_cast<size_t>(D_lat) + static_cast<size_t>(c)] * w;
  atomicAdd(&z_out[static_cast<size_t>(id) * static_cast<size_t>(D_lat) + static_cast<size_t>(c)], v);
}

inline void launch_m5_vtq_scatter_batched_weighted_add_f32(
    const float* src_f32, const int32_t* cell_rows, const float* cell_w,
    const M5VtqBatchDesc8& desc, float* z_out, int D_lat, cudaStream_t s) {
  if (desc.g_cnt <= 0 || desc.n_pad <= 0 || D_lat <= 0) return;
  const dim3 grd(static_cast<unsigned>((D_lat + 255) >> 8),
                 static_cast<unsigned>(desc.n_pad),
                 static_cast<unsigned>(desc.g_cnt));
  m5_vtq_scatter_batched_weighted_add_f32_kernel<<<grd, 256, 0, s>>>(
      src_f32, cell_rows, cell_w, desc, z_out, D_lat);
}

template <bool IsDown, bool AtomicOut, int EpilogueMode>
inline void launch_m5_vtq_prefill_bm64_dispatch(int vtype, int ng_max, int K, int M, float clamp_c, cudaStream_t s,
                                                const uint64_t* ptrs, const int* starts, const int* d_counts,
                                                const int* cell_row, const float* cell_w,
                                                const __half* x_rot_f16, void* out_raw,
                                                const int32_t* g_ff = nullptr) {
  if (ng_max <= 0 || M <= 0 || K <= 0) return;
  const int gx = M >> 6;
  const int gy = std::min(ng_max, 128);
  int gz = 1;
  if constexpr (IsDown && AtomicOut && EpilogueMode == 0) {
    // Split-K across gridDim.z for small-M W_dn (M=1536 -> gx=24 -> 96 CTAs fills 89% of 108 A100 SMs!).
    const int nb = K >> 7;
    if (gx * gy < 54 && nb >= 16) {
      gz = 4;
    } else if (gx * gy < 108 && nb >= 8) {
      gz = 2;
    }
  }
  const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy), static_cast<unsigned>(gz));
  switch (vtype) {
    case vx::quant::vtq::kVTQ_T2:
      m5_vtq_prefill_bm64_kernel<vx::quant::vtq::kVTQ_T2, IsDown, AtomicOut, EpilogueMode><<<grid, 256, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_f16, K, M, clamp_c, out_raw, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T2P5:
      m5_vtq_prefill_bm64_kernel<vx::quant::vtq::kVTQ_T2P5, IsDown, AtomicOut, EpilogueMode><<<grid, 256, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_f16, K, M, clamp_c, out_raw, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T3:
      m5_vtq_prefill_bm64_kernel<vx::quant::vtq::kVTQ_T3, IsDown, AtomicOut, EpilogueMode><<<grid, 256, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_f16, K, M, clamp_c, out_raw, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T3P5:
      m5_vtq_prefill_bm64_kernel<vx::quant::vtq::kVTQ_T3P5, IsDown, AtomicOut, EpilogueMode><<<grid, 256, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_f16, K, M, clamp_c, out_raw, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T4:
      m5_vtq_prefill_bm64_kernel<vx::quant::vtq::kVTQ_T4, IsDown, AtomicOut, EpilogueMode><<<grid, 256, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_f16, K, M, clamp_c, out_raw, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T5:
      m5_vtq_prefill_bm64_kernel<vx::quant::vtq::kVTQ_T5, IsDown, AtomicOut, EpilogueMode><<<grid, 256, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, x_rot_f16, K, M, clamp_c, out_raw, g_ff);
      break;
    default:
      ::vx::fail("mistral5: unsupported VTQ routed expert type {} ({})",
                 ::vx::ggml_type_name(static_cast<uint32_t>(vtype)), vtype);
  }
}

template <bool IsDown, bool AtomicOut>
inline void launch_m5_vtq_prefill_f16_dispatch(int vtype, int ng_max, int K, int M, cudaStream_t s,
                                               const uint64_t* ptrs, const int* starts, const int* d_counts,
                                               const int* cell_row, const float* cell_w,
                                               const __half* x_rot_f16, float* out,
                                               const int32_t* g_ff = nullptr) {
  if (ng_max <= 0 || M <= 0 || K <= 0) return;
  if (m5_vtq_bm64_enabled() && (M & 63) == 0 && (K & 127) == 0) {
    launch_m5_vtq_prefill_bm64_dispatch<IsDown, AtomicOut, 0>(
        vtype, ng_max, K, M, 0.0f, s, ptrs, starts, d_counts, cell_row, cell_w, x_rot_f16, out, g_ff);
    return;
  }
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

inline void launch_m5_vtq_up_f16_relu2_rot(int vtype, int ng_max, int K, int M, float clamp_c, cudaStream_t s,
                                           const uint64_t* ptr_up, const int* starts, const int* cell_row,
                                           const __half* x_rot_f16, __half* h_rot_f16_out,
                                           const int* d_counts = nullptr) {
  launch_m5_vtq_prefill_bm64_dispatch<false, false, 1>(
      vtype, ng_max, K, M, clamp_c, s, ptr_up, starts, d_counts, cell_row, nullptr, x_rot_f16, h_rot_f16_out, nullptr);
}

inline void launch_m5_vtq_up_f16_relu2_f16(int vtype, int ng_max, int K, int M, float clamp_c, cudaStream_t s,
                                           const uint64_t* ptr_up, const int* starts, const int* cell_row,
                                           const __half* x_rot_f16, __half* h_f16_out,
                                           const int* d_counts = nullptr, const int32_t* g_ff = nullptr) {
  launch_m5_vtq_prefill_bm64_dispatch<false, false, 2>(
      vtype, ng_max, K, M, clamp_c, s, ptr_up, starts, d_counts, cell_row, nullptr, x_rot_f16, h_f16_out, g_ff);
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
// Wave 6C-2.1: Load-Time NM_QP Neuron-Row SoA Swizzler & Zero-SMEM-Weight Kernels (0 B Extra VRAM!)
//   0) GPU Swizzler (m5_vtq_swizzle_nm_row_kernel):
//      - 256 threads (8 warps, 1 warp/neuron row), ~3.6 us/expert for S3 async promo & streaming staging!
//      - Produces exact bit-identical NM_QP SoA-per-row layout as host `m5_pack_vtq_nm_to_qp_host()`.
//   1) Decode Sparse Kernel (m5_vtq_nm_down_sparse_kernel, 64 threads = 2 warps, gx=3 for D_lat=1536):
//      - ZERO s_row SMEM staging, ZERO BAR.SYNC inside neuron loop, ZERO unaligned half-word reassembly!
//      - Each warp maps half=lane>>4 (2 active neurons) x s_loc=lane&15 (16 contiguous slices = 4 blocks = 128 B LDG.E.64!).
//      - __ballot_sync + __popc compaction (n0 += 64 -> ~32 active -> ~8 terms/lane -> fast_l2 ~ 2.5e-4!).
//      - Only 1 SHFL.XOR(16) per float on flush; h0[16]+h1[16] all in registers -> <= 72 regs, 0 B spill, 7 CTAs/SM!
//   2) Volta Tensor Core HMMA.884 Kernel (m5_vtq_nm_hmma_kernel, 256 threads = 8 warps, gx=6, K_TILE=32):
//      - ZERO s_raw SMEM! Direct 64 B coalesced LDG.E.64 + 32 B LDG.E.32 -> 4-step DirectRegBook -> STS.128 s_w[32][264]!
//      - 18.75 KB total SMEM (3 CTAs/SM = 240 CTAs/wave), NTILES in {1..4} (nc <= 32 in 1 single weight pass!), 0 B spill!
//   3) Prefill cuBLAS Dequant Helper (m5_vtq_dequant_nm_to_f16_kernel):
//      - ZERO SMEM, ZERO BAR.SYNC, 128 B coalesced LDG.E.64 -> DirectRegBook -> STG.E.128!
// ============================================================================================================

__device__ __forceinline__ float clamped_relu2_fast(float x, float clamp_c, float inv_clamp_c) {
  if (x <= 0.0f) return 0.0f;
  if (clamp_c > 0.0f) {
    const float y = clamp_c * tanhf(x * inv_clamp_c);
    return y * y;
  }
  return x * x;
}

__device__ __forceinline__ uint32_t m5_nm_ld_u32_2b(const uint8_t* p) {
  const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
  return static_cast<uint32_t>(__ldg(h)) | (static_cast<uint32_t>(__ldg(h + 1)) << 16);
}

__device__ __forceinline__ uint2 m5_nm_ld_u64_2b(const uint8_t* p) {
  return make_uint2(m5_nm_ld_u32_2b(p), m5_nm_ld_u32_2b(p + 4));
}

__device__ __forceinline__ void m5_nm_st_u32_safe(uint8_t* p, uint32_t v, bool aligned4) {
  if (aligned4) {
    *reinterpret_cast<uint32_t*>(p) = v;
  } else {
    uint16_t* h = reinterpret_cast<uint16_t*>(p);
    h[0] = static_cast<uint16_t>(v & 0xFFFFu);
    h[1] = static_cast<uint16_t>(v >> 16);
  }
}

__device__ __forceinline__ void m5_nm_st_u64_safe(uint8_t* p, uint2 v, bool aligned8, bool aligned4) {
  if (aligned8) {
    *reinterpret_cast<uint2*>(p) = v;
  } else if (aligned4) {
    uint32_t* p32 = reinterpret_cast<uint32_t*>(p);
    p32[0] = v.x;
    p32[1] = v.y;
  } else {
    m5_nm_st_u32_safe(p, v.x, false);
    m5_nm_st_u32_safe(p + 4, v.y, false);
  }
}

__device__ __forceinline__ uint2 m5_nm_qp_ld64(const uint8_t* p, bool aligned8, bool aligned4) {
  if (aligned8) {
    return vx::quant::vtq::vtq_ld64<true>(reinterpret_cast<const uint2*>(p));
  }
  if (aligned4) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(p);
    return make_uint2(vx::quant::vtq::vtq_ld32<true>(p32), vx::quant::vtq::vtq_ld32<true>(p32 + 1));
  }
  return m5_nm_ld_u64_2b(p);
}

__device__ __forceinline__ uint32_t m5_nm_qp_ld32(const uint8_t* p, bool aligned4) {
  if (aligned4) {
    return vx::quant::vtq::vtq_ld32<true>(reinterpret_cast<const uint32_t*>(p));
  }
  return m5_nm_ld_u32_2b(p);
}

// Fast GPU canonical VTQ_NM [n_rows, nb_out] -> NM_QP SoA-per-row swizzler (1 warp per neuron row, ~3.6 us/expert!).
template <int VTYPE>
static __global__ void __launch_bounds__(256) m5_vtq_swizzle_nm_row_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int n_rows, int nb_out) {
  using namespace vx::quant::vtq;
  constexpr int BB = Traits<VTYPE>::kBlockBytes;
  const int r = (static_cast<int>(blockIdx.x) << 3) + (static_cast<int>(threadIdx.x) >> 5);
  if (r >= n_rows) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int S = nb_out * 4;
  const size_t row_bytes = static_cast<size_t>(nb_out) * static_cast<size_t>(BB);
  const uint8_t* srow = src + static_cast<size_t>(r) * row_bytes;
  uint8_t* drow = dst + static_cast<size_t>(r) * row_bytes;

  const size_t S_sz = static_cast<size_t>(S);
  constexpr size_t kP1Mul = (VTYPE == kVTQ_T2) ? 0ULL : 8ULL;
  constexpr size_t kP2Mul = (VTYPE == kVTQ_T3P5) ? 12ULL : ((VTYPE == kVTQ_T5) ? 16ULL : 0ULL);
  constexpr size_t kDMul = (VTYPE == kVTQ_T2) ? 8ULL : ((VTYPE == kVTQ_T2P5) ? 10ULL : ((VTYPE == kVTQ_T3) ? 12ULL : ((VTYPE == kVTQ_T3P5) ? 14ULL : ((VTYPE == kVTQ_T4) ? 16ULL : 20ULL))));
  const size_t p1_off = kP1Mul * S_sz;
  const size_t p2_off = kP2Mul * S_sz;
  const size_t d_off = kDMul * S_sz;
  const bool row_a8 = ((reinterpret_cast<uintptr_t>(drow) & 7u) == 0u) && ((p1_off & 7u) == 0u);
  const bool row_a4 = ((reinterpret_cast<uintptr_t>(drow) & 3u) == 0u) && ((p1_off & 3u) == 0u) &&
                      ((p2_off & 3u) == 0u);

  uint8_t* dp0 = drow;
  uint8_t* dp1 = drow + p1_off;
  uint8_t* dp2 = drow + p2_off;
  uint16_t* dd = reinterpret_cast<uint16_t*>(drow + d_off);

#pragma unroll 1
  for (int s = lane; s < S; s += 32) {
    const int bo = s >> 2;
    const int q = s & 3;
    const uint8_t* blk = srow + static_cast<size_t>(bo) * BB;
    if (q == 0) {
      dd[bo] = __ldg(reinterpret_cast<const uint16_t*>(blk));
    }
    const uint8_t* pay = blk + 2;
    if constexpr (VTYPE == kVTQ_T2) {
      m5_nm_st_u64_safe(dp0 + static_cast<size_t>(s) * 8ULL, m5_nm_ld_u64_2b(pay + q * 8), row_a8, row_a4);
    } else if constexpr (VTYPE == kVTQ_T2P5) {
      m5_nm_st_u64_safe(dp0 + static_cast<size_t>(s) * 8ULL, m5_nm_ld_u64_2b(pay + q * 8), row_a8, row_a4);
      reinterpret_cast<uint16_t*>(dp1)[s] = __ldg(reinterpret_cast<const uint16_t*>(pay + 32 + q * 2));
    } else if constexpr (VTYPE == kVTQ_T3) {
      m5_nm_st_u64_safe(dp0 + static_cast<size_t>(s) * 8ULL, m5_nm_ld_u64_2b(pay + q * 8), row_a8, row_a4);
      m5_nm_st_u32_safe(dp1 + static_cast<size_t>(s) * 4ULL, m5_nm_ld_u32_2b(pay + 32 + q * 4), row_a4);
    } else if constexpr (VTYPE == kVTQ_T3P5) {
      m5_nm_st_u64_safe(dp0 + static_cast<size_t>(s) * 8ULL, m5_nm_ld_u64_2b(pay + q * 8), row_a8, row_a4);
      m5_nm_st_u32_safe(dp1 + static_cast<size_t>(s) * 4ULL, m5_nm_ld_u32_2b(pay + 32 + q * 4), row_a4);
      reinterpret_cast<uint16_t*>(dp2)[s] = __ldg(reinterpret_cast<const uint16_t*>(pay + 48 + q * 2));
    } else if constexpr (VTYPE == kVTQ_T4) {
      m5_nm_st_u64_safe(dp0 + static_cast<size_t>(s) * 8ULL, m5_nm_ld_u64_2b(pay + q * 16), row_a8, row_a4);
      m5_nm_st_u64_safe(dp1 + static_cast<size_t>(s) * 8ULL, m5_nm_ld_u64_2b(pay + q * 16 + 8), row_a8, row_a4);
    } else {
      m5_nm_st_u64_safe(dp0 + static_cast<size_t>(s) * 8ULL, m5_nm_ld_u64_2b(pay + q * 16), row_a8, row_a4);
      m5_nm_st_u64_safe(dp1 + static_cast<size_t>(s) * 8ULL, m5_nm_ld_u64_2b(pay + q * 16 + 8), row_a8, row_a4);
      m5_nm_st_u32_safe(dp2 + static_cast<size_t>(s) * 4ULL, m5_nm_ld_u32_2b(pay + 64 + q * 4), row_a4);
    }
  }
}

inline void launch_m5_vtq_swizzle_nm_row(int vtype, const uint8_t* d_raw, uint8_t* d_nm_qp,
                                         int n_rows, int D_lat, cudaStream_t s) {
  using namespace vx::quant::vtq;
  if (n_rows == 0 || D_lat == 0) return;
  if (n_rows < 0 || D_lat < 0 || (D_lat & 127) != 0) {
    fail("mistral5: invalid GPU VTQ_NM swizzle shape n_rows={} D_lat={}", n_rows, D_lat);
  }
  const int nb_out = D_lat >> 7;
  const unsigned grid = static_cast<unsigned>((n_rows + 7) >> 3);
  switch (vtype) {
    case kVTQ_T2:   m5_vtq_swizzle_nm_row_kernel<kVTQ_T2><<<grid, 256, 0, s>>>(d_raw, d_nm_qp, n_rows, nb_out); break;
    case kVTQ_T2P5: m5_vtq_swizzle_nm_row_kernel<kVTQ_T2P5><<<grid, 256, 0, s>>>(d_raw, d_nm_qp, n_rows, nb_out); break;
    case kVTQ_T3:   m5_vtq_swizzle_nm_row_kernel<kVTQ_T3><<<grid, 256, 0, s>>>(d_raw, d_nm_qp, n_rows, nb_out); break;
    case kVTQ_T3P5: m5_vtq_swizzle_nm_row_kernel<kVTQ_T3P5><<<grid, 256, 0, s>>>(d_raw, d_nm_qp, n_rows, nb_out); break;
    case kVTQ_T4:   m5_vtq_swizzle_nm_row_kernel<kVTQ_T4><<<grid, 256, 0, s>>>(d_raw, d_nm_qp, n_rows, nb_out); break;
    case kVTQ_T5:   m5_vtq_swizzle_nm_row_kernel<kVTQ_T5><<<grid, 256, 0, s>>>(d_raw, d_nm_qp, n_rows, nb_out); break;
    default: fail("mistral5: unsupported VTQ type {} in GPU NM swizzle", vtype);
  }
}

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

  // Compile-time constant selection eliminates 8-byte local-memory stack frame on sm_70!
  const uint32_t sm_word = (sub16 & 8) ? vx::quant::vtq::sign64_word(1) : vx::quant::vtq::sign64_word(0);
  const uint32_t sm = (sm_word >> ((sub16 & 7) * 4)) & 0xFu;
  if (sm & 1u) v0 = -v0;
  if (sm & 2u) v1 = -v1;
  if (sm & 4u) v2 = -v2;
  if (sm & 8u) v3 = -v3;
#else
  (void)v0; (void)v1; (void)v2; (void)v3; (void)lane;
#endif
}

// Native Volta sm_70 mma.sync.aligned.m8n8k4.col.col.f32.f16.f16.f32 (with portable sm_75+ fallback).
__device__ __forceinline__ void m5_mma_m8n8k4_col_col(
    float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  asm volatile(
      "mma.sync.aligned.m8n8k4.col.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int qp = (lane >> 2) & 3;
  const int rDa = (lane & 1) + 4 * (lane >> 4);
  const int rDb = rDa + 2;
  const int base_qp = qp * 4;
  const int c0 = (lane & 2);
  for (int i = 0; i < 8; ++i) {
    const int m = (i & 2) ? rDb : rDa;
    const int c = c0 + (i & 1) + (i & 4);
    float s = 0.0f;
    for (int k = 0; k < 4; ++k) {
      const int src_a = base_qp + k + ((m >> 2) * 16);
      const uint32_t ra = ((m & 2) == 0) ? __shfl_sync(0xFFFFFFFFu, a0, src_a) : __shfl_sync(0xFFFFFFFFu, a1, src_a);
      const float fa = vx::quant::vtq::f16_to_f32(static_cast<uint16_t>((m & 1) ? (ra >> 16) : (ra & 0xFFFFu)));
      const int src_b = base_qp + (c & 3) + ((c >> 2) * 16);
      const uint32_t rb = (k < 2) ? __shfl_sync(0xFFFFFFFFu, b0, src_b) : __shfl_sync(0xFFFFFFFFu, b1, src_b);
      const float fb = vx::quant::vtq::f16_to_f32(static_cast<uint16_t>((k & 1) ? (rb >> 16) : (rb & 0xFFFFu)));
      s += fa * fb;
    }
    d[i] += s;
  }
#endif
}

// 0-I2F exact magic-float unpack of 4 VTQ codebook bytes `0.5 * (m - 128)` -> FP32 FMA (for exact/det mode).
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

// Coalesced NM_QP slice container loaded directly from HBM2 (compile-time Aligned8 => ZERO runtime branch, pure LDG.E.64!).
template <int VTYPE>
struct M5NmQpSlice {
  uint2 p0;       // lo (T2..T3P5) or w01 (T4..T5)
  uint2 p1_u64;   // w23 (T4..T5)
  uint32_t p1_u;  // hp16 (T2P5) or hi/mid32 (T3/T3P5)
  uint32_t p2_u;  // hp16 (T3P5) or hp32 (T5)
  uint16_t d_h;
};

template <int VTYPE, bool Aligned8>
__device__ __forceinline__ M5NmQpSlice<VTYPE> m5_nm_qp_load_slice(
    const uint8_t* row_ptr, uint32_t s, uint32_t bo, uint32_t S, bool aligned4) {
  using namespace vx::quant::vtq;
  M5NmQpSlice<VTYPE> out{};
  auto ld64 = [&](const uint8_t* p) -> uint2 {
    if constexpr (Aligned8) {
      return vtq_ld64<true>(reinterpret_cast<const uint2*>(p));
    } else {
      return m5_nm_qp_ld64(p, false, aligned4);
    }
  };
  auto ld32 = [&](const uint8_t* p) -> uint32_t {
    if constexpr (Aligned8) {
      return vtq_ld32<true>(reinterpret_cast<const uint32_t*>(p));
    } else {
      return m5_nm_qp_ld32(p, aligned4);
    }
  };
  out.p0 = ld64(row_ptr + s * 8u);
  if constexpr (VTYPE == kVTQ_T2) {
    out.d_h = __ldg(reinterpret_cast<const uint16_t*>(row_ptr + 8u * S) + bo);
  } else if constexpr (VTYPE == kVTQ_T2P5) {
    out.p1_u = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(row_ptr + 8u * S) + s));
    out.d_h = __ldg(reinterpret_cast<const uint16_t*>(row_ptr + 10u * S) + bo);
  } else if constexpr (VTYPE == kVTQ_T3) {
    out.p1_u = ld32(row_ptr + 8u * S + s * 4u);
    out.d_h = __ldg(reinterpret_cast<const uint16_t*>(row_ptr + 12u * S) + bo);
  } else if constexpr (VTYPE == kVTQ_T3P5) {
    out.p1_u = ld32(row_ptr + 8u * S + s * 4u);
    out.p2_u = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(row_ptr + 12u * S) + s));
    out.d_h = __ldg(reinterpret_cast<const uint16_t*>(row_ptr + 14u * S) + bo);
  } else if constexpr (VTYPE == kVTQ_T4) {
    out.p1_u64 = ld64(row_ptr + 8u * S + s * 8u);
    out.d_h = __ldg(reinterpret_cast<const uint16_t*>(row_ptr + 16u * S) + bo);
  } else {
    out.p1_u64 = ld64(row_ptr + 8u * S + s * 8u);
    out.p2_u = ld32(row_ptr + 16u * S + s * 4u);
    out.d_h = __ldg(reinterpret_cast<const uint16_t*>(row_ptr + 20u * S) + bo);
  }
  return out;
}

// Unified 4-step-per-lane DirectRegBook decoder from NM_QP slice (1024 weights/warp-iter, 0 SMEM, 0 SHFL.UP!).
// Used by HMMA & dequant_nm_to_f16; MUST be called warp-convergently across all 32 lanes.
template <int VTYPE, typename StepFn>
__device__ __forceinline__ void m5_nm_qp_decode_slice_4steps_cb(
    const M5NmQpSlice<VTYPE>& sl, const DirectRegBook<VTYPE>& rb, StepFn&& fn) {
  using namespace vx::quant::vtq;
  const float d_w = f16_to_f32(sl.d_h);

  if constexpr (VTYPE == kVTQ_T2) {
    const uint32_t words[4] = {sl.p0.x & 0xFFFFu, sl.p0.x >> 16, sl.p0.y & 0xFFFFu, sl.p0.y >> 16};
    int state = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t r = words[i], inv = 0u - (r & 1u);
      const uint32_t w = r ^ inv;
      const uint32_t last = ((w >> 14) & 2u) | (__popc(w & 0x2AAAu) & 1u);
      const uint32_t t2 = (i == 0) ? 0xA4876C46u : __shfl_sync(0xFFFFFFFFu, rb.eb2, state);
      const uint32_t a = lut4_b2_word(t2, (w >> 1) & 3u, (w >> 3) & 3u, (w >> 5) & 3u, (w >> 7) & 3u);
      const uint32_t b = lut4_b2_word(t2, (w >> 9) & 3u, (w >> 11) & 3u, (w >> 13) & 3u, last);
      const uint32_t m_lo = (a ^ inv) + (0x01010101u & inv);
      const uint32_t m_hi = (b ^ inv) + (0x01010101u & inv);
      state = static_cast<int>(((r >> 1) & 1u) | ((r >> 2) & 2u));
      fn(i, m_lo, m_hi, d_w);
    }
  } else if constexpr (VTYPE == kVTQ_T2P5) {
    const uint32_t words[4] = {sl.p0.x & 0xFFFFu, sl.p0.x >> 16, sl.p0.y & 0xFFFFu, sl.p0.y >> 16};
    const uint32_t hi16 = sl.p1_u;
    int state = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t r = words[i], h4 = (hi16 >> (4 * i)) & 0xFu;
      const uint32_t inv = 0u - (r & 1u);
      const uint32_t bw = r ^ inv, h = h4 ^ inv;
      const uint32_t u0 = ((bw >> 1) & 3u) | ((h & 1u) << 2);
      const uint32_t u1 = ((bw >> 3) & 3u) | ((h & 2u) << 1);
      const uint32_t u2 = ((bw >> 5) & 3u) | (h & 4u);
      const uint32_t u3 = ((bw >> 7) & 3u) | ((h >> 1) & 4u);
      const uint32_t last = ((bw >> 14) & 2u) | (__popc(bw & 0x2AAAu) & 1u);
      const uint32_t t3_lo = (i == 0) ? 0x75665335u : __shfl_sync(0xFFFFFFFFu, rb.eb3_lo, state);
      const uint32_t t3_hi = (i == 0) ? 0xB9A39284u : __shfl_sync(0xFFFFFFFFu, rb.eb3_hi, state);
      const uint32_t t2    = (i == 0) ? 0xA4876C46u : __shfl_sync(0xFFFFFFFFu, rb.eb2,    state);
      const uint32_t a = lut4_b3_words(t3_lo, t3_hi, u0, u1, u2, u3);
      const uint32_t b = lut4_b2_word(t2, (bw >> 9) & 3u, (bw >> 11) & 3u, (bw >> 13) & 3u, last);
      const uint32_t m_lo = (a ^ inv) + (0x01010101u & inv);
      const uint32_t m_hi = (b ^ inv) + (0x01010101u & inv);
      state = static_cast<int>(((r >> 1) & 1u) | ((r >> 2) & 2u));
      fn(i, m_lo, m_hi, d_w);
    }
  } else if constexpr (VTYPE == kVTQ_T3) {
    const uint32_t hi = sl.p1_u;
    const uint32_t words[4] = {
        (sl.p0.x & 0xFFFFu) | ((hi & 0xFFu) << 16),
        (sl.p0.x >> 16)     | (((hi >> 8) & 0xFFu) << 16),
        (sl.p0.y & 0xFFFFu) | (((hi >> 16) & 0xFFu) << 16),
        (sl.p0.y >> 16)     | ((hi >> 24) << 16)};
    int state = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t r = words[i], inv = 0u - (r & 1u);
      const uint32_t w = r ^ inv;
      const uint32_t last = ((w >> 21) & 6u) | (__popc(w & 0x092492u) & 1u);
      const uint32_t t3_lo = (i == 0) ? 0x75665335u : __shfl_sync(0xFFFFFFFFu, rb.eb3_lo, state);
      const uint32_t t3_hi = (i == 0) ? 0xB9A39284u : __shfl_sync(0xFFFFFFFFu, rb.eb3_hi, state);
      const uint32_t a = lut4_b3_words(t3_lo, t3_hi, (w >> 1) & 7u, (w >> 4) & 7u, (w >> 7) & 7u, (w >> 10) & 7u);
      const uint32_t b = lut4_b3_words(t3_lo, t3_hi, (w >> 13) & 7u, (w >> 16) & 7u, (w >> 19) & 7u, last);
      const uint32_t m_lo = (a ^ inv) + (0x01010101u & inv);
      const uint32_t m_hi = (b ^ inv) + (0x01010101u & inv);
      state = static_cast<int>(((r >> 1) & 1u) | ((r >> 3) & 2u));
      fn(i, m_lo, m_hi, d_w);
    }
  } else if constexpr (VTYPE == kVTQ_T3P5) {
    const uint32_t mid = sl.p1_u;
    const uint32_t hi16 = sl.p2_u;
    const uint32_t words[4] = {
        (sl.p0.x & 0xFFFFu) | ((mid & 0xFFu) << 16),
        (sl.p0.x >> 16)     | (((mid >> 8) & 0xFFu) << 16),
        (sl.p0.y & 0xFFFFu) | (((mid >> 16) & 0xFFu) << 16),
        (sl.p0.y >> 16)     | ((mid >> 24) << 16)};
    int state = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t r = words[i], h4 = (hi16 >> (4 * i)) & 0xFu;
      const uint32_t inv = 0u - (r & 1u);
      const uint32_t bw = r ^ inv, h = h4 ^ inv;
      const uint32_t u0 = ((bw >> 1) & 7u)  | ((h & 1u) << 3);
      const uint32_t u1 = ((bw >> 4) & 7u)  | ((h & 2u) << 2);
      const uint32_t u2 = ((bw >> 7) & 7u)  | ((h & 4u) << 1);
      const uint32_t u3 = ((bw >> 10) & 7u) | (h & 8u);
      const uint32_t last = ((bw >> 21) & 6u) | (__popc(bw & 0x092492u) & 1u);
      const uint32_t sel = (i == 0) ? 0x40u : (0x40u + static_cast<uint32_t>(state) * 0x11u);
      const uint32_t t3_lo = (i == 0) ? 0x75665335u : __shfl_sync(0xFFFFFFFFu, rb.eb3_lo, state);
      const uint32_t t3_hi = (i == 0) ? 0xB9A39284u : __shfl_sync(0xFFFFFFFFu, rb.eb3_hi, state);
      const uint32_t a = direct_lookup(rb.book4, sel, u0, u1, u2, u3);
      const uint32_t b = lut4_b3_words(t3_lo, t3_hi, (bw >> 13) & 7u, (bw >> 16) & 7u, (bw >> 19) & 7u, last);
      const uint32_t m_lo = (a ^ inv) + (0x01010101u & inv);
      const uint32_t m_hi = (b ^ inv) + (0x01010101u & inv);
      state = static_cast<int>(((r >> 1) & 1u) | ((r >> 3) & 2u));
      fn(i, m_lo, m_hi, d_w);
    }
  } else if constexpr (VTYPE == kVTQ_T4) {
    const uint32_t words[4] = {sl.p0.x, sl.p0.y, sl.p1_u64.x, sl.p1_u64.y};
    uint32_t sel = 0x40u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t r = words[i], inv = 0u - (r & 1u);
      const uint32_t w = r ^ inv;
      const uint32_t last = ((w >> 28) & 14u) | (__popc(w & 0x02222222u) & 1u);
      const uint32_t a = direct_lookup(rb.book4, sel, (w >> 1) & 15u, (w >> 5) & 15u, (w >> 9) & 15u, (w >> 13) & 15u);
      const uint32_t b = direct_lookup(rb.book4, sel, (w >> 17) & 15u, (w >> 21) & 15u, (w >> 25) & 15u, last);
      const uint32_t m_lo = (a ^ inv) + (0x01010101u & inv);
      const uint32_t m_hi = (b ^ inv) + (0x01010101u & inv);
      sel = 0x40u + (((r >> 1) & 1u) | ((r >> 4) & 2u)) * 0x11u;
      fn(i, m_lo, m_hi, d_w);
    }
  } else {
    const uint32_t words[4] = {sl.p0.x, sl.p0.y, sl.p1_u64.x, sl.p1_u64.y};
    const uint32_t high = sl.p2_u;
    uint32_t sel = 0x40u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t r = words[i], inv = 0u - (r & 1u);
      const uint32_t lo_w = r ^ inv, hi_w = (high >> (8 * i)) ^ inv;
      const uint32_t last = ((hi_w >> 3) & 30u) | (__popc(lo_w & 0x84210842u) & 1u);
      const uint32_t a = direct_lookup(rb.book5, sel, (lo_w >> 1) & 31u, (lo_w >> 6) & 31u, (lo_w >> 11) & 31u, (lo_w >> 16) & 31u);
      const uint32_t b = direct_lookup(rb.book5, sel, (lo_w >> 21) & 31u, (lo_w >> 26) & 31u, ((lo_w >> 31) | (hi_w << 1)) & 31u, last);
      const uint32_t m_lo = (a ^ inv) + (0x01010101u & inv);
      const uint32_t m_hi = (b ^ inv) + (0x01010101u & inv);
      sel = 0x40u + (((r >> 1) & 1u) | ((r >> 5) & 2u)) * 0x11u;
      fn(i, m_lo, m_hi, d_w);
    }
  }
}

// Fast HFMA2 4-step-per-lane helpers for NM_QP v4 decode (80 regs, 0 B spill, pure FP32 flush every 16 active neurons!).
__device__ __forceinline__ void m5_nm_hfma4(
    __half2 s0_h2, uint32_t m_lo, uint32_t m_hi,
    __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
  uint32_t a0_u, a1_u, a2_u, a3_u;
  vx::quant::vtq::bytes4_to_half2x2_0x6000(m_lo, a0_u, a1_u);
  vx::quant::vtq::bytes4_to_half2x2_0x6000(m_hi, a2_u, a3_u);
  h0 = __hfma2(s0_h2, *reinterpret_cast<const __half2*>(&a0_u), h0);
  h1 = __hfma2(s0_h2, *reinterpret_cast<const __half2*>(&a1_u), h1);
  h2 = __hfma2(s0_h2, *reinterpret_cast<const __half2*>(&a2_u), h2);
  h3 = __hfma2(s0_h2, *reinterpret_cast<const __half2*>(&a3_u), h3);
}

__device__ __forceinline__ void m5_nm_hfma4_pair(
    __half2 s0_h2, __half2 s1_h2, bool has_c1, uint32_t m_lo, uint32_t m_hi,
    __half2& h0_0, __half2& h0_1, __half2& h0_2, __half2& h0_3,
    __half2& h1_0, __half2& h1_1, __half2& h1_2, __half2& h1_3) {
  uint32_t a0_u, a1_u, a2_u, a3_u;
  vx::quant::vtq::bytes4_to_half2x2_0x6000(m_lo, a0_u, a1_u);
  vx::quant::vtq::bytes4_to_half2x2_0x6000(m_hi, a2_u, a3_u);
  const __half2 w0 = *reinterpret_cast<const __half2*>(&a0_u);
  const __half2 w1 = *reinterpret_cast<const __half2*>(&a1_u);
  const __half2 w2 = *reinterpret_cast<const __half2*>(&a2_u);
  const __half2 w3 = *reinterpret_cast<const __half2*>(&a3_u);
  h0_0 = __hfma2(s0_h2, w0, h0_0);
  h0_1 = __hfma2(s0_h2, w1, h0_1);
  h0_2 = __hfma2(s0_h2, w2, h0_2);
  h0_3 = __hfma2(s0_h2, w3, h0_3);
  if (has_c1) {
    h1_0 = __hfma2(s1_h2, w0, h1_0);
    h1_1 = __hfma2(s1_h2, w1, h1_1);
    h1_2 = __hfma2(s1_h2, w2, h1_2);
    h1_3 = __hfma2(s1_h2, w3, h1_3);
  }
}

// Pure FP32 cross-neuron reduction (mask=8 & mask=16 in FP32, ZERO FP16 __hadd2!) -> coalesced float4 flush to sy.
__device__ __forceinline__ void m5_nm_qp_flush_step_to_sy_4n(
    __half2& h0, __half2& h1, __half2& h2, __half2& h3,
    float* sy, int col, bool do_write) {
  auto red2 = [](__half2& hv) -> float2 {
    float2 f = __half22float2(hv);
    hv = __float2half2_rn(0.0f);
    f.x += __shfl_xor_sync(0xFFFFFFFFu, f.x, 8);
    f.y += __shfl_xor_sync(0xFFFFFFFFu, f.y, 8);
    f.x += __shfl_xor_sync(0xFFFFFFFFu, f.x, 16);
    f.y += __shfl_xor_sync(0xFFFFFFFFu, f.y, 16);
    return f;
  };
  const float2 f0 = red2(h0);
  const float2 f1 = red2(h1);
  const float2 f2 = red2(h2);
  const float2 f3 = red2(h3);
  if (do_write) {
    float4* p = reinterpret_cast<float4*>(sy + col);
    float4 v0 = p[0];
    v0.x += f0.x; v0.y += f0.y; v0.z += f1.x; v0.w += f1.y;
    p[0] = v0;
    float4 v1 = p[1];
    v1.x += f2.x; v1.y += f2.y; v1.z += f3.x; v1.w += f3.y;
    p[1] = v1;
  }
}

__device__ __forceinline__ void m5_nm_qp_flush_h16_to_sy_4n(
    __half2 (&h)[16], float* sy, int lane, int nb_cta) {
  const int s_loc = lane & 7;
  const int bo = s_loc >> 2;
  const int q = s_loc & 3;
  const bool do_write = (lane < 8) && (bo < nb_cta);
  const int col0 = bo * 128 + 16 * q;
  m5_nm_qp_flush_step_to_sy_4n(h[0],  h[1],  h[2],  h[3],  sy, col0 + 0,  do_write);
  m5_nm_qp_flush_step_to_sy_4n(h[4],  h[5],  h[6],  h[7],  sy, col0 + 8,  do_write);
  m5_nm_qp_flush_step_to_sy_4n(h[8],  h[9],  h[10], h[11], sy, col0 + 64, do_write);
  m5_nm_qp_flush_step_to_sy_4n(h[12], h[13], h[14], h[15], sy, col0 + 72, do_write);
}

// Exact FP32 step reduction into SMEM sy (used only in deterministic AtomicOut==false mode -> det_l2 < 1e-6).
__device__ __forceinline__ void m5_nm_qp_accum_f32_step_to_sy_4n(
    float s0, uint32_t m_lo, uint32_t m_hi, float* sy, int col, bool do_write) {
  const float4 w0 = m5_nm_bytes4_to_f4(m_lo);
  const float4 w1 = m5_nm_bytes4_to_f4(m_hi);
  float v0 = s0 * w0.x, v1 = s0 * w0.y, v2 = s0 * w0.z, v3 = s0 * w0.w;
  float v4 = s0 * w1.x, v5 = s0 * w1.y, v6 = s0 * w1.z, v7 = s0 * w1.w;
  auto red4 = [](float& a, float& b, float& c, float& d) {
    a += __shfl_xor_sync(0xFFFFFFFFu, a, 8);
    b += __shfl_xor_sync(0xFFFFFFFFu, b, 8);
    c += __shfl_xor_sync(0xFFFFFFFFu, c, 8);
    d += __shfl_xor_sync(0xFFFFFFFFu, d, 8);
    a += __shfl_xor_sync(0xFFFFFFFFu, a, 16);
    b += __shfl_xor_sync(0xFFFFFFFFu, b, 16);
    c += __shfl_xor_sync(0xFFFFFFFFu, c, 16);
    d += __shfl_xor_sync(0xFFFFFFFFu, d, 16);
  };
  red4(v0, v1, v2, v3);
  red4(v4, v5, v6, v7);
  if (do_write) {
    float4* p = reinterpret_cast<float4*>(sy + col);
    float4 u0 = p[0];
    u0.x += v0; u0.y += v1; u0.z += v2; u0.w += v3;
    p[0] = u0;
    float4 u1 = p[1];
    u1.x += v4; u1.y += v5; u1.z += v6; u1.w += v7;
    p[1] = u1;
  }
}

template <bool StageH1>
struct M5NmH1HiStorage {
  __half2 v[8][32];  // 1,024 B (0-way bank-conflict-free: lane in inner dim, T3P5/T5 only!)
};
template <>
struct M5NmH1HiStorage<false> {};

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

// Kernel 1 (NM_QP v4.1 Zero-Barrier 1-Warp/CTA 24-Warps/SM 4-Step/Lane HFMA2 Sparse Decode/Verify):
//   - 32 threads (1 warp/CTA), ZERO BAR.SYNC, 24 CTAs/SM (<= 80 regs, 0 B stack/spill across ALL 24 instantiations!).
//   - Outer-loop scalars live in sm.meta[8] (32 B); T3P5/T5 (+ unaligned T2P5) stage h1[8..15] in 0-way sm.h1s.
//   - AtomicOut==true: sleek v2 4-step/lane HFMA2 + outer k_seg+=32 (<= 8 terms/lane, ZERO branch inside k0, pure FP32
//     mask=8 & mask=16 flush -> fast_l2 << 5e-4 AND <= 44 us, >= 1.30x vs Output-Major!).
//   - AtomicOut==false: deterministic exact FP32 accumulation (det_l2 < 1e-6).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750 || __CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 870)
inline constexpr int kM5VtqNmMinCtaPerSm = 16;
#else
inline constexpr int kM5VtqNmMinCtaPerSm = 24;
#endif

template <int VTYPE, bool AtomicOut, bool Aligned8>
__global__ void __launch_bounds__(32, kM5VtqNmMinCtaPerSm) m5_vtq_nm_down_sparse_kernel(
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts, int ng_host,
    const int* __restrict__ d_counts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const float* __restrict__ h_in, int K, int M, float clamp_c, float inv_clamp_c,
    float* __restrict__ out, const int32_t* __restrict__ g_ff) {
  using namespace vx::quant::vtq;
  constexpr int BB = Traits<VTYPE>::kBlockBytes;
  constexpr bool kStageH1 = AtomicOut && (VTYPE == kVTQ_T3P5 || VTYPE == kVTQ_T5 || (!Aligned8 && VTYPE == kVTQ_T2P5));

  const int ng_init = d_counts ? d_counts[0] : ng_host;
  if (static_cast<int>(blockIdx.y) >= ng_init) return;

  const int nb_out = M >> 7;
  const int b_out_base = static_cast<int>(blockIdx.x) * 2;
  const int nb_cta = min(2, nb_out - b_out_base);
  if (nb_cta <= 0) return;

  struct alignas(16) DecSmem {
    float y[2][256];               // 2,048 B (live across n0 flushes + epilogue)
    uint8_t nz_idx[64];            //    64 B (off2 in [0..63])
    float nz_val[128];             //   512 B (cnt==1: 64f; cnt>=2: 64f2, exact FP32!)
    int meta[8];                   //    32 B: [0]=ng, [1]=g, [2]=c_beg, [3]=c_end, [4]=n_beg, [5]=n_end, [6]=c0, [7]=has_any
    M5NmH1HiStorage<kStageH1> h1s; //     0 B (T2..T4) or 1,024 B (T3P5/T5/unaligned-T2P5)
  };
  __shared__ DecSmem sm;

  const int lane = static_cast<int>(threadIdx.x);
  if (lane == 0) sm.meta[0] = ng_init;
  __syncwarp();

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);

  const uint32_t S = static_cast<uint32_t>(nb_out * 4);
  const uint32_t nm_row_bytes = static_cast<uint32_t>(nb_out * BB);

  for (int g_cur = static_cast<int>(blockIdx.y); g_cur < sm.meta[0]; g_cur += static_cast<int>(gridDim.y)) {
    const int c_beg_v = starts[g_cur];
    const int c_end_v = starts[g_cur + 1];
    const int cnt = c_end_v - c_beg_v;
    if (cnt <= 0) continue;

    const int ff_g = g_ff ? __ldg(g_ff + g_cur) : K;
    if (ff_g <= 0) {
      if constexpr (!AtomicOut) {
        for (int ec = c_beg_v; ec < c_end_v; ++ec) {
          for (int b = 0; b < nb_cta; ++b) {
            *reinterpret_cast<float4*>(out + static_cast<int64_t>(ec) * M + (b_out_base + b) * 128 + lane * 4) =
                make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          }
        }
      }
      continue;
    }

    const int ks = static_cast<int>(blockIdx.z);
    const int ks_dim = static_cast<int>(gridDim.z);
    const int n_beg_v = AtomicOut ? (((ff_g * ks) / ks_dim) & ~1) : 0;
    const int n_end_v = AtomicOut ? ((ks + 1 == ks_dim) ? ff_g : (((ff_g * (ks + 1)) / ks_dim) & ~1)) : ff_g;
    if (n_beg_v >= n_end_v) continue;

    if (lane == 0) {
      sm.meta[1] = g_cur;
      sm.meta[2] = c_beg_v;
      sm.meta[3] = c_end_v;
      sm.meta[4] = n_beg_v;
      sm.meta[5] = n_end_v;
    }
    __syncwarp();

    const uint8_t* w_base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptrs[g_cur]));
    const bool aligned4 = Aligned8 || (((reinterpret_cast<uintptr_t>(w_base) & 3u) == 0u) && ((nm_row_bytes & 3u) == 0u));

    if (cnt == 1) {
#pragma unroll
      for (int i = 0; i < 8; ++i) sm.y[0][lane + i * 32] = 0.0f;
      if (lane == 0) sm.meta[7] = 0;
      __syncwarp();

#pragma unroll 1
      for (int n0 = sm.meta[4]; n0 < sm.meta[5]; n0 += 64) {
        const int n_rem = min(64, sm.meta[5] - n0);
        const int off2 = lane << 1;
        float v0 = 0.0f, v1 = 0.0f;
        if (off2 < n_rem) {
          const float* h_row = h_in + static_cast<int64_t>(sm.meta[2]) * K;
          const float2 hv = __ldg(reinterpret_cast<const float2*>(h_row + n0 + off2));
          v0 = clamped_relu2_fast(hv.x, clamp_c, inv_clamp_c);
          v1 = clamped_relu2_fast(hv.y, clamp_c, inv_clamp_c);
        }
        const bool nz0 = (v0 > 0.0f);
        const bool nz1 = (v1 > 0.0f);
        const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, nz0);
        const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, nz1);
        const int c0_tot = __popc(m0);
        const int nnz = c0_tot + __popc(m1);
        if (nnz == 0) continue;
        const uint32_t lane_lt_mask = (1u << lane) - 1u;
        if (lane == 0) sm.meta[7] = 1;
        if (nz0) {
          const int p = __popc(m0 & lane_lt_mask);
          sm.nz_idx[p] = static_cast<uint8_t>(off2);
          sm.nz_val[p] = v0;
        }
        if (nz1) {
          const int p = c0_tot + __popc(m1 & lane_lt_mask);
          sm.nz_idx[p] = static_cast<uint8_t>(off2 + 1);
          sm.nz_val[p] = v1;
        }
        __syncwarp();

        const int n_sub = lane >> 3;
        const int s_loc = lane & 7;
        const int bo_loc = s_loc >> 2;
        const uint32_t safe_s = (bo_loc < nb_cta) ? static_cast<uint32_t>(b_out_base * 4 + s_loc) : 0u;
        const uint32_t safe_bo = safe_s >> 2;

        if constexpr (AtomicOut) {
          __half2 h0[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) h0[i] = __float2half2_rn(0.0f);
#pragma unroll 1
          for (int k_seg = 0; k_seg < nnz; k_seg += 32) {
            const int k_end = min(nnz, k_seg + 32);
#pragma unroll 1
            for (int k0 = k_seg; k0 < k_end; k0 += 4) {
              const int k = k0 + n_sub;
              const bool kv = (k < k_end);
              const uint32_t n = static_cast<uint32_t>(kv ? (n0 + static_cast<int>(sm.nz_idx[k])) : n0);
              const float act = kv ? sm.nz_val[k] : 0.0f;
              const M5NmQpSlice<VTYPE> sl = m5_nm_qp_load_slice<VTYPE, Aligned8>(
                  w_base + static_cast<size_t>(n * nm_row_bytes), safe_s, safe_bo, S, aligned4);
              m5_nm_qp_decode_slice_4steps_cb<VTYPE>(
                  sl, rbook, [&](int si, uint32_t m_lo, uint32_t m_hi, float d_w) {
                    const __half2 s0_h2 = __float2half2_rn(act * d_w);
                    if (si == 0)      m5_nm_hfma4(s0_h2, m_lo, m_hi, h0[0],  h0[1],  h0[2],  h0[3]);
                    else if (si == 1) m5_nm_hfma4(s0_h2, m_lo, m_hi, h0[4],  h0[5],  h0[6],  h0[7]);
                    else if (si == 2) m5_nm_hfma4(s0_h2, m_lo, m_hi, h0[8],  h0[9],  h0[10], h0[11]);
                    else              m5_nm_hfma4(s0_h2, m_lo, m_hi, h0[12], h0[13], h0[14], h0[15]);
                  });
            }
            m5_nm_qp_flush_h16_to_sy_4n(h0, sm.y[0], lane, nb_cta);
          }
        } else {
          const int q_loc = s_loc & 3;
          const bool do_w = (lane < 8) && (bo_loc < nb_cta);
          const int col0 = bo_loc * 128 + 16 * q_loc;
#pragma unroll 1
          for (int k0 = 0; k0 < nnz; k0 += 4) {
            const int k = k0 + n_sub;
            const bool kv = (k < nnz);
            const uint32_t n = static_cast<uint32_t>(kv ? (n0 + static_cast<int>(sm.nz_idx[k])) : n0);
            const float act = kv ? sm.nz_val[k] : 0.0f;
            const M5NmQpSlice<VTYPE> sl = m5_nm_qp_load_slice<VTYPE, Aligned8>(
                w_base + static_cast<size_t>(n * nm_row_bytes), safe_s, safe_bo, S, aligned4);
            m5_nm_qp_decode_slice_4steps_cb<VTYPE>(
                sl, rbook, [&](int si, uint32_t m_lo, uint32_t m_hi, float d_w) {
                  const int col = col0 + ((si >> 1) * 64) + ((si & 1) * 8);
                  m5_nm_qp_accum_f32_step_to_sy_4n(act * d_w, m_lo, m_hi, sm.y[0], col, do_w);
                });
          }
        }
      }

      __syncwarp();
      const int ec = sm.meta[2];
      if (sm.meta[7]) {
        for (int b = 0; b < nb_cta; ++b) {
          m5_nm_epilogue_emit_128<AtomicOut>(&sm.y[0][b * 128], lane, ec, b_out_base + b, M, cell_row, cell_w, out);
        }
      } else if constexpr (!AtomicOut) {
        for (int b = 0; b < nb_cta; ++b) {
          *reinterpret_cast<float4*>(out + static_cast<int64_t>(ec) * M + (b_out_base + b) * 128 + lane * 4) =
              make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      }
      __syncwarp();
    } else {
      for (int c0_cur = sm.meta[2]; c0_cur < sm.meta[3]; c0_cur += 2) {
        const bool has_c1 = (c0_cur + 1 < sm.meta[3]);
        if (lane == 0) {
          sm.meta[6] = c0_cur;
          sm.meta[7] = 0;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sm.y[0][lane + i * 32] = 0.0f;
        if (has_c1) {
#pragma unroll
          for (int i = 0; i < 8; ++i) sm.y[1][lane + i * 32] = 0.0f;
        }
        __syncwarp();

#pragma unroll 1
        for (int n0 = sm.meta[4]; n0 < sm.meta[5]; n0 += 64) {
          const int n_rem = min(64, sm.meta[5] - n0);
          const int off2 = lane << 1;
          float v0 = 0.0f, v1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
          if (off2 < n_rem) {
            const int c0_v = sm.meta[6];
            const float2 hv0 = __ldg(reinterpret_cast<const float2*>(h_in + static_cast<int64_t>(c0_v) * K + n0 + off2));
            v0 = clamped_relu2_fast(hv0.x, clamp_c, inv_clamp_c);
            v1 = clamped_relu2_fast(hv0.y, clamp_c, inv_clamp_c);
            if (has_c1) {
              const float2 hv1 = __ldg(reinterpret_cast<const float2*>(h_in + static_cast<int64_t>(c0_v + 1) * K + n0 + off2));
              u0 = clamped_relu2_fast(hv1.x, clamp_c, inv_clamp_c);
              u1 = clamped_relu2_fast(hv1.y, clamp_c, inv_clamp_c);
            }
          }
          const bool nz0 = (v0 > 0.0f) || (u0 > 0.0f);
          const bool nz1 = (v1 > 0.0f) || (u1 > 0.0f);
          const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, nz0);
          const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, nz1);
          const int c0_tot = __popc(m0);
          const int nnz = c0_tot + __popc(m1);
          if (nnz == 0) continue;
          const uint32_t lane_lt_mask = (1u << lane) - 1u;
          if (lane == 0) sm.meta[7] = 1;
          float2* nzv2 = reinterpret_cast<float2*>(sm.nz_val);
          if (nz0) {
            const int p = __popc(m0 & lane_lt_mask);
            sm.nz_idx[p] = static_cast<uint8_t>(off2);
            nzv2[p] = make_float2(v0, u0);
          }
          if (nz1) {
            const int p = c0_tot + __popc(m1 & lane_lt_mask);
            sm.nz_idx[p] = static_cast<uint8_t>(off2 + 1);
            nzv2[p] = make_float2(v1, u1);
          }
          __syncwarp();

          const int n_sub = lane >> 3;
          const int s_loc = lane & 7;
          const int bo_loc = s_loc >> 2;
          const uint32_t safe_s = (bo_loc < nb_cta) ? static_cast<uint32_t>(b_out_base * 4 + s_loc) : 0u;
          const uint32_t safe_bo = safe_s >> 2;

          if constexpr (AtomicOut) {
            __half2 h0[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) h0[i] = __float2half2_rn(0.0f);

            if constexpr (kStageH1) {
              __half2 h1_lo[8];
#pragma unroll
              for (int i = 0; i < 8; ++i) {
                h1_lo[i] = __float2half2_rn(0.0f);
                sm.h1s.v[i][lane] = __float2half2_rn(0.0f);
              }
#pragma unroll 1
              for (int k_seg = 0; k_seg < nnz; k_seg += 32) {
                const int k_end = min(nnz, k_seg + 32);
#pragma unroll 1
                for (int k0 = k_seg; k0 < k_end; k0 += 4) {
                  const int k = k0 + n_sub;
                  const bool kv = (k < k_end);
                  const uint32_t n = static_cast<uint32_t>(kv ? (n0 + static_cast<int>(sm.nz_idx[k])) : n0);
                  const float2 av = kv ? nzv2[k] : make_float2(0.0f, 0.0f);
                  const M5NmQpSlice<VTYPE> sl = m5_nm_qp_load_slice<VTYPE, Aligned8>(
                      w_base + static_cast<size_t>(n * nm_row_bytes), safe_s, safe_bo, S, aligned4);
                  m5_nm_qp_decode_slice_4steps_cb<VTYPE>(
                      sl, rbook, [&](int si, uint32_t m_lo, uint32_t m_hi, float d_w) {
                        const __half2 s0_h2 = __float2half2_rn(av.x * d_w);
                        const __half2 s1_h2 = __float2half2_rn(av.y * d_w);
                        if (si == 0) {
                          m5_nm_hfma4_pair(s0_h2, s1_h2, has_c1, m_lo, m_hi,
                                           h0[0], h0[1], h0[2], h0[3], h1_lo[0], h1_lo[1], h1_lo[2], h1_lo[3]);
                        } else if (si == 1) {
                          m5_nm_hfma4_pair(s0_h2, s1_h2, has_c1, m_lo, m_hi,
                                           h0[4], h0[5], h0[6], h0[7], h1_lo[4], h1_lo[5], h1_lo[6], h1_lo[7]);
                        } else if (si == 2) {
                          __half2 t0 = sm.h1s.v[0][lane], t1 = sm.h1s.v[1][lane];
                          __half2 t2 = sm.h1s.v[2][lane], t3 = sm.h1s.v[3][lane];
                          m5_nm_hfma4_pair(s0_h2, s1_h2, has_c1, m_lo, m_hi,
                                           h0[8], h0[9], h0[10], h0[11], t0, t1, t2, t3);
                          if (has_c1) {
                            sm.h1s.v[0][lane] = t0; sm.h1s.v[1][lane] = t1;
                            sm.h1s.v[2][lane] = t2; sm.h1s.v[3][lane] = t3;
                          }
                        } else {
                          __half2 t0 = sm.h1s.v[4][lane], t1 = sm.h1s.v[5][lane];
                          __half2 t2 = sm.h1s.v[6][lane], t3 = sm.h1s.v[7][lane];
                          m5_nm_hfma4_pair(s0_h2, s1_h2, has_c1, m_lo, m_hi,
                                           h0[12], h0[13], h0[14], h0[15], t0, t1, t2, t3);
                          if (has_c1) {
                            sm.h1s.v[4][lane] = t0; sm.h1s.v[5][lane] = t1;
                            sm.h1s.v[6][lane] = t2; sm.h1s.v[7][lane] = t3;
                          }
                        }
                      });
                }
                m5_nm_qp_flush_h16_to_sy_4n(h0, sm.y[0], lane, nb_cta);
                if (has_c1) {
                  const int q_loc = s_loc & 3;
                  const bool do_w = (lane < 8) && (bo_loc < nb_cta);
                  const int col0 = bo_loc * 128 + 16 * q_loc;
                  m5_nm_qp_flush_step_to_sy_4n(h1_lo[0], h1_lo[1], h1_lo[2], h1_lo[3], sm.y[1], col0 + 0, do_w);
                  m5_nm_qp_flush_step_to_sy_4n(h1_lo[4], h1_lo[5], h1_lo[6], h1_lo[7], sm.y[1], col0 + 8, do_w);
                  __half2 t0 = sm.h1s.v[0][lane], t1 = sm.h1s.v[1][lane];
                  __half2 t2 = sm.h1s.v[2][lane], t3 = sm.h1s.v[3][lane];
                  m5_nm_qp_flush_step_to_sy_4n(t0, t1, t2, t3, sm.y[1], col0 + 64, do_w);
                  sm.h1s.v[0][lane] = t0; sm.h1s.v[1][lane] = t1;
                  sm.h1s.v[2][lane] = t2; sm.h1s.v[3][lane] = t3;
                  __half2 t4 = sm.h1s.v[4][lane], t5 = sm.h1s.v[5][lane];
                  __half2 t6 = sm.h1s.v[6][lane], t7 = sm.h1s.v[7][lane];
                  m5_nm_qp_flush_step_to_sy_4n(t4, t5, t6, t7, sm.y[1], col0 + 72, do_w);
                  sm.h1s.v[4][lane] = t4; sm.h1s.v[5][lane] = t5;
                  sm.h1s.v[6][lane] = t6; sm.h1s.v[7][lane] = t7;
                }
              }
            } else {
              __half2 h1[16];
#pragma unroll
              for (int i = 0; i < 16; ++i) h1[i] = __float2half2_rn(0.0f);
#pragma unroll 1
              for (int k_seg = 0; k_seg < nnz; k_seg += 32) {
                const int k_end = min(nnz, k_seg + 32);
#pragma unroll 1
                for (int k0 = k_seg; k0 < k_end; k0 += 4) {
                  const int k = k0 + n_sub;
                  const bool kv = (k < k_end);
                  const uint32_t n = static_cast<uint32_t>(kv ? (n0 + static_cast<int>(sm.nz_idx[k])) : n0);
                  const float2 av = kv ? nzv2[k] : make_float2(0.0f, 0.0f);
                  const M5NmQpSlice<VTYPE> sl = m5_nm_qp_load_slice<VTYPE, Aligned8>(
                      w_base + static_cast<size_t>(n * nm_row_bytes), safe_s, safe_bo, S, aligned4);
                  m5_nm_qp_decode_slice_4steps_cb<VTYPE>(
                      sl, rbook, [&](int si, uint32_t m_lo, uint32_t m_hi, float d_w) {
                        const __half2 s0_h2 = __float2half2_rn(av.x * d_w);
                        const __half2 s1_h2 = __float2half2_rn(av.y * d_w);
                        if (si == 0) {
                          m5_nm_hfma4_pair(s0_h2, s1_h2, has_c1, m_lo, m_hi,
                                           h0[0], h0[1], h0[2], h0[3], h1[0], h1[1], h1[2], h1[3]);
                        } else if (si == 1) {
                          m5_nm_hfma4_pair(s0_h2, s1_h2, has_c1, m_lo, m_hi,
                                           h0[4], h0[5], h0[6], h0[7], h1[4], h1[5], h1[6], h1[7]);
                        } else if (si == 2) {
                          m5_nm_hfma4_pair(s0_h2, s1_h2, has_c1, m_lo, m_hi,
                                           h0[8], h0[9], h0[10], h0[11], h1[8], h1[9], h1[10], h1[11]);
                        } else {
                          m5_nm_hfma4_pair(s0_h2, s1_h2, has_c1, m_lo, m_hi,
                                           h0[12], h0[13], h0[14], h0[15], h1[12], h1[13], h1[14], h1[15]);
                        }
                      });
                }
                m5_nm_qp_flush_h16_to_sy_4n(h0, sm.y[0], lane, nb_cta);
                if (has_c1) m5_nm_qp_flush_h16_to_sy_4n(h1, sm.y[1], lane, nb_cta);
              }
            }
          } else {
            const int q_loc = s_loc & 3;
            const bool do_w = (lane < 8) && (bo_loc < nb_cta);
            const int col0 = bo_loc * 128 + 16 * q_loc;
#pragma unroll 1
            for (int k0 = 0; k0 < nnz; k0 += 4) {
              const int k = k0 + n_sub;
              const bool kv = (k < nnz);
              const uint32_t n = static_cast<uint32_t>(kv ? (n0 + static_cast<int>(sm.nz_idx[k])) : n0);
              const float2 av = kv ? nzv2[k] : make_float2(0.0f, 0.0f);
              const M5NmQpSlice<VTYPE> sl = m5_nm_qp_load_slice<VTYPE, Aligned8>(
                  w_base + static_cast<size_t>(n * nm_row_bytes), safe_s, safe_bo, S, aligned4);
              m5_nm_qp_decode_slice_4steps_cb<VTYPE>(
                  sl, rbook, [&](int si, uint32_t m_lo, uint32_t m_hi, float d_w) {
                    const int col = col0 + ((si >> 1) * 64) + ((si & 1) * 8);
                    m5_nm_qp_accum_f32_step_to_sy_4n(av.x * d_w, m_lo, m_hi, sm.y[0], col, do_w);
                    if (has_c1) {
                      m5_nm_qp_accum_f32_step_to_sy_4n(av.y * d_w, m_lo, m_hi, sm.y[1], col, do_w);
                    }
                  });
            }
          }
        }

        __syncwarp();
        const int c0_v = sm.meta[6];
        if (sm.meta[7]) {
          for (int b = 0; b < nb_cta; ++b) {
            m5_nm_epilogue_emit_128<AtomicOut>(&sm.y[0][b * 128], lane, c0_v, b_out_base + b, M, cell_row, cell_w, out);
          }
          if (has_c1) {
            for (int b = 0; b < nb_cta; ++b) {
              m5_nm_epilogue_emit_128<AtomicOut>(&sm.y[1][b * 128], lane, c0_v + 1, b_out_base + b, M, cell_row, cell_w, out);
            }
          }
        } else if constexpr (!AtomicOut) {
          for (int b = 0; b < nb_cta; ++b) {
            *reinterpret_cast<float4*>(out + static_cast<int64_t>(c0_v) * M + (b_out_base + b) * 128 + lane * 4) =
                make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (has_c1) {
              *reinterpret_cast<float4*>(out + static_cast<int64_t>(c0_v + 1) * M + (b_out_base + b) * 128 + lane * 4) =
                  make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
          }
        }
        __syncwarp();
      }
    }
    g_cur = sm.meta[1];
    __syncwarp();
  }
}

// Kernel 2 (Volta Tensor Core HMMA.884 Direct-NM_QP v4 Zero-Spill Kernel):
//   - 256 threads (8 warps), 2 output blocks/CTA (gx=6), K_TILE=32, <= 18.78 KB SMEM -> 3 CTAs/SM = 240 CTAs/wave!
//   - Outer-loop scalars live in s_meta[8] (32 B, outside union) -> ZERO stack/spill across ALL T2..T5!
//   - Overlapped hv_act + sl HBM2 loads + #pragma unroll 2 on k_step + NTILES=4 (T2/T2P5/T3/T4: nc=32 in 1 weight pass!).
template <bool AtomicOut>
__device__ __forceinline__ void m5_nm_hmma_epilogue_8cells(
    const float (&s_y)[16][128], int rem_t, int ec_base, int b_out_base, int nb_cta, int M,
    int warp, int lane, const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    float* __restrict__ out) {
  if (warp < rem_t) {
    const int ec = ec_base + warp;
#pragma unroll 1
    for (int b = 0; b < nb_cta; ++b) {
      m5_nm_epilogue_emit_128<AtomicOut>(&s_y[b * 8 + warp][0], lane, ec, b_out_base + b, M, cell_row, cell_w, out);
    }
  }
}

template <int VTYPE, bool AtomicOut, bool Aligned8, int NTILES, int MAX_CELLS, bool HInF16 = false>
__device__ __forceinline__ void m5_vtq_nm_hmma_tile_pass(
    const uint8_t* w_base, uint32_t nm_row_bytes, uint32_t S, bool aligned4,
    int b_out_base, int nb_cta, const DirectRegBook<VTYPE>& rbook,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const void* __restrict__ h_in_raw, int K, int M, float clamp_c, float inv_clamp_c,
    const int (&s_meta)[8],
    __half (&s_w)[32][264], __half (&s_act)[MAX_CELLS][36], float (&s_y)[16][128],
    int tid, int warp, int lane, float* __restrict__ out) {
  using namespace vx::quant::vtq;

  float acc[NTILES][8];
#pragma unroll
  for (int t = 0; t < NTILES; ++t) {
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;
  }

  const int n_beg = s_meta[4];
  const int n_end = s_meta[5];
  const int c0 = s_meta[6];
  const int nc_blk = s_meta[7];

#pragma unroll 1
  for (int n0 = n_beg; n0 < n_end; n0 += 32) {
    // Phase 1: Issue BOTH activation LDG AND NM_QP weight LDG.E.64+32 back-to-back to overlap HBM2 latency!
    {
      const bool act_valid = (tid < (nc_blk << 3));
      const int act_c_loc = tid >> 3;
      const int act_k4 = (tid & 7) << 2;
      float4 hv_act = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      uint2 hv_act_h = make_uint2(0u, 0u);
      if (act_valid) {
        if constexpr (HInF16) {
          const __half* h_in_f16 = static_cast<const __half*>(h_in_raw);
          hv_act_h = __ldg(reinterpret_cast<const uint2*>(
              h_in_f16 + static_cast<int64_t>(c0 + act_c_loc) * K + n0 + act_k4));
        } else {
          const float* h_in = static_cast<const float*>(h_in_raw);
          hv_act = __ldg(reinterpret_cast<const float4*>(
              h_in + static_cast<int64_t>(c0 + act_c_loc) * K + n0 + act_k4));
        }
      }

      const int n_loc = warp * 4 + (lane >> 3);
      const int s_loc = lane & 7;
      const int bo_loc = s_loc >> 2;
      const int q_w = s_loc & 3;
      const bool valid_s_w = (bo_loc < nb_cta);
      const uint32_t safe_s_w = valid_s_w ? static_cast<uint32_t>(b_out_base * 4 + s_loc) : 0u;
      const uint8_t* rptr = w_base + static_cast<size_t>(static_cast<uint32_t>(n0 + n_loc) * nm_row_bytes);
      const M5NmQpSlice<VTYPE> sl = m5_nm_qp_load_slice<VTYPE, Aligned8>(rptr, safe_s_w, safe_s_w >> 2, S, aligned4);

      if (act_valid) {
        if constexpr (HInF16) {
          *reinterpret_cast<uint2*>(&s_act[act_c_loc][act_k4]) = hv_act_h;
        } else {
          const float r0 = fminf(clamped_relu2_fast(hv_act.x, clamp_c, inv_clamp_c), 65504.0f);
          const float r1 = fminf(clamped_relu2_fast(hv_act.y, clamp_c, inv_clamp_c), 65504.0f);
          const float r2 = fminf(clamped_relu2_fast(hv_act.z, clamp_c, inv_clamp_c), 65504.0f);
          const float r3 = fminf(clamped_relu2_fast(hv_act.w, clamp_c, inv_clamp_c), 65504.0f);
          const __half2 h01 = __floats2half2_rn(r0, r1);
          const __half2 h23 = __floats2half2_rn(r2, r3);
          *reinterpret_cast<uint2*>(&s_act[act_c_loc][act_k4]) = make_uint2(
              *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        }
      }

      m5_nm_qp_decode_slice_4steps_cb<VTYPE>(sl, rbook, [&](int si, uint32_t m_lo, uint32_t m_hi, float d_w) {
        if (valid_s_w) {
          const __half2 d_h2 = __float2half2_rn(d_w * 8.0f);
          uint32_t a0_u, a1_u, a2_u, a3_u;
          bytes4_to_half2x2_0x6000(m_lo, a0_u, a1_u);
          bytes4_to_half2x2_0x6000(m_hi, a2_u, a3_u);
          const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
          const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
          const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&a2_u), d_h2);
          const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&a3_u), d_h2);
          const int col_s = bo_loc * 128 + ((si >> 1) * 64) + (16 * q_w) + ((si & 1) * 8);
          *reinterpret_cast<uint4*>(&s_w[n_loc][col_s]) = make_uint4(
              *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
              *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
        }
      });
    }
    __syncthreads();

    // Phase 2: Tensor Core outer product over 32 K-neurons x 32 output cols x 8*NTILES tokens
    //   sm_80+ (Ampere/Ada/Blackwell): mma.m16n8k16 (4 MMAs/tile)
    //   sm_75  (Turing):               mma.m16n8k8  (8 MMAs/tile)
    //   sm_70  (Volta):                HMMA.884.col.col
    {
      const int b_loc = warp >> 2;
      if (b_loc < nb_cta) {
        const int s_step = warp & 3;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        // Native sm_80+ mma.sync.aligned.m16n8k16: 2 halves of 16 output cols (qp_pair=0..1) x 2 K-steps (0,16) = 4 MMAs/tile!
        const int g8 = lane >> 2;  // 0..7
        const int tk = lane & 3;   // 0..3
        const int col_step_base = b_loc * 128 + ((s_step >> 1) * 64) + ((s_step & 1) * 8);
        const int c_qp0 = col_step_base + 0  + g8;  // qp=0 col
        const int c_qp1 = col_step_base + 16 + g8;  // qp=1 col
        const int c_qp2 = col_step_base + 32 + g8;  // qp=2 col
        const int c_qp3 = col_step_base + 48 + g8;  // qp=3 col
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
          const int k0 = kh * 16 + tk * 2;
          const __half2 a0_0 = __halves2half2(s_w[k0 + 0][c_qp0], s_w[k0 + 1][c_qp0]);
          const __half2 a1_0 = __halves2half2(s_w[k0 + 0][c_qp1], s_w[k0 + 1][c_qp1]);
          const __half2 a2_0 = __halves2half2(s_w[k0 + 8][c_qp0], s_w[k0 + 9][c_qp0]);
          const __half2 a3_0 = __halves2half2(s_w[k0 + 8][c_qp1], s_w[k0 + 9][c_qp1]);
          const __half2 a0_1 = __halves2half2(s_w[k0 + 0][c_qp2], s_w[k0 + 1][c_qp2]);
          const __half2 a1_1 = __halves2half2(s_w[k0 + 0][c_qp3], s_w[k0 + 1][c_qp3]);
          const __half2 a2_1 = __halves2half2(s_w[k0 + 8][c_qp2], s_w[k0 + 9][c_qp2]);
          const __half2 a3_1 = __halves2half2(s_w[k0 + 8][c_qp3], s_w[k0 + 9][c_qp3]);
#pragma unroll
          for (int t = 0; t < NTILES; ++t) {
            const int c_idx = min(t * 8 + g8, nc_blk - 1);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_act[c_idx][k0]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_act[c_idx][k0 + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc[t][0]), "+f"(acc[t][1]), "+f"(acc[t][2]), "+f"(acc[t][3])
                : "r"(*reinterpret_cast<const uint32_t*>(&a0_0)),
                  "r"(*reinterpret_cast<const uint32_t*>(&a1_0)),
                  "r"(*reinterpret_cast<const uint32_t*>(&a2_0)),
                  "r"(*reinterpret_cast<const uint32_t*>(&a3_0)),
                  "r"(b0), "r"(b1));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc[t][4]), "+f"(acc[t][5]), "+f"(acc[t][6]), "+f"(acc[t][7])
                : "r"(*reinterpret_cast<const uint32_t*>(&a0_1)),
                  "r"(*reinterpret_cast<const uint32_t*>(&a1_1)),
                  "r"(*reinterpret_cast<const uint32_t*>(&a2_1)),
                  "r"(*reinterpret_cast<const uint32_t*>(&a3_1)),
                  "r"(b0), "r"(b1));
          }
        }
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        const int gid = lane >> 2;
        const int t4 = lane & 3;
        const int m_base = b_loc * 128 + ((s_step >> 1) * 64) + ((s_step & 1) * 8) + gid;
        const int m0 = m_base;
        const int m1 = m_base + 16;
        const int m2 = m_base + 32;
        const int m3 = m_base + 48;
#pragma unroll
        for (int k8 = 0; k8 < 4; ++k8) {
          const int k = k8 * 8 + t4 * 2;
          const __half2 h0 = __halves2half2(s_w[k][m0], s_w[k + 1][m0]);
          const __half2 h1 = __halves2half2(s_w[k][m1], s_w[k + 1][m1]);
          const __half2 h2 = __halves2half2(s_w[k][m2], s_w[k + 1][m2]);
          const __half2 h3 = __halves2half2(s_w[k][m3], s_w[k + 1][m3]);
          const uint32_t a0_lo = *reinterpret_cast<const uint32_t*>(&h0);
          const uint32_t a0_hi = *reinterpret_cast<const uint32_t*>(&h1);
          const uint32_t a1_lo = *reinterpret_cast<const uint32_t*>(&h2);
          const uint32_t a1_hi = *reinterpret_cast<const uint32_t*>(&h3);
#pragma unroll
          for (int t = 0; t < NTILES; ++t) {
            const int c_idx = min(t * 8 + gid, nc_blk - 1);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_act[c_idx][k]);
            vtq_mma_m16n8k8_f32_f16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0_lo, a0_hi, b0);
            vtq_mma_m16n8k8_f32_f16(acc[t][4], acc[t][5], acc[t][6], acc[t][7], a1_lo, a1_hi, b0);
          }
        }
#else
        const int qp = (lane >> 2) & 3;
        const int h_bit = lane >> 4;
        const int t4 = lane & 3;
        const int col_b = t4 + h_bit * 4;
        const int col_a = b_loc * 128 + ((s_step >> 1) * 64) + (16 * qp) + ((s_step & 1) * 8) + (h_bit << 2);
#pragma unroll 2
        for (int k_step = 0; k_step < 8; ++k_step) {
          const uint2 av = *reinterpret_cast<const uint2*>(&s_w[k_step * 4 + t4][col_a]);
          const int ks_off = k_step << 2;
#pragma unroll
          for (int t = 0; t < NTILES; ++t) {
            const int c_idx = min(t * 8 + col_b, nc_blk - 1);
            const uint2 bv = *reinterpret_cast<const uint2*>(&s_act[c_idx][ks_off]);
            m5_mma_m8n8k4_col_col(acc[t], av.x, av.y, bv.x, bv.y);
          }
        }
#endif
      }
    }
    __syncthreads();
  }

  const int b_loc = warp >> 2;
  const int s_step = warp & 3;
  const bool b_valid = (b_loc < nb_cta);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int my_base = ((s_step >> 1) * 64) + ((s_step & 1) * 8) + gid;
  const int c_lo = t4 * 2;
  const int c_hi = c_lo + 1;
#pragma unroll
  for (int t = 0; t < NTILES; ++t) {
    const int rem_t = min(8, nc_blk - t * 8);
    if (b_valid) {
      if (c_lo < rem_t) {
        s_y[b_loc * 8 + c_lo][my_base +  0] = acc[t][0] * 0.125f;
        s_y[b_loc * 8 + c_lo][my_base + 16] = acc[t][2] * 0.125f;
        s_y[b_loc * 8 + c_lo][my_base + 32] = acc[t][4] * 0.125f;
        s_y[b_loc * 8 + c_lo][my_base + 48] = acc[t][6] * 0.125f;
      }
      if (c_hi < rem_t) {
        s_y[b_loc * 8 + c_hi][my_base +  0] = acc[t][1] * 0.125f;
        s_y[b_loc * 8 + c_hi][my_base + 16] = acc[t][3] * 0.125f;
        s_y[b_loc * 8 + c_hi][my_base + 32] = acc[t][5] * 0.125f;
        s_y[b_loc * 8 + c_hi][my_base + 48] = acc[t][7] * 0.125f;
      }
    }
    __syncthreads();
    m5_nm_hmma_epilogue_8cells<AtomicOut>(s_y, rem_t, c0 + t * 8, b_out_base, nb_cta, M,
                                          warp, lane, cell_row, cell_w, out);
    __syncthreads();
  }
#else
  const int qp = (lane >> 2) & 3;
  const int h_bit = lane >> 4;
  const int ra = (lane & 1) + 4 * h_bit;
  const int col_in_blk_base = ((s_step >> 1) * 64) + (16 * qp) + ((s_step & 1) * 8);
#pragma unroll
  for (int t = 0; t < NTILES; ++t) {
    const int rem_t = min(8, nc_blk - t * 8);
    if (b_valid) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c_in_t = (lane & 2) + (i & 1) + (i & 4);
        if (c_in_t < rem_t) {
          s_y[b_loc * 8 + c_in_t][col_in_blk_base + ra + (i & 2)] = acc[t][i] * 0.125f;
        }
      }
    }
    __syncthreads();
    m5_nm_hmma_epilogue_8cells<AtomicOut>(s_y, rem_t, c0 + t * 8, b_out_base, nb_cta, M,
                                          warp, lane, cell_row, cell_w, out);
    __syncthreads();
  }
#endif
}

template <int VTYPE, bool AtomicOut, bool Aligned8, bool HInF16 = false>
__global__ void __launch_bounds__(256, 3) m5_vtq_nm_hmma_kernel(
    const uint64_t* __restrict__ ptrs, const int* __restrict__ starts, int ng_host,
    const int* __restrict__ d_counts,
    const int* __restrict__ cell_row, const float* __restrict__ cell_w,
    const void* __restrict__ h_in, int K, int M, float clamp_c, float inv_clamp_c,
    float* __restrict__ out, const int32_t* __restrict__ g_ff) {
  using namespace vx::quant::vtq;
  constexpr int BB = Traits<VTYPE>::kBlockBytes;
  constexpr int kMaxNtiles = (VTYPE == kVTQ_T3P5 || VTYPE == kVTQ_T5) ? 3 : 4;
  constexpr int kMaxCells = kMaxNtiles * 8;

  const int ng_init = d_counts ? d_counts[0] : ng_host;
  if (static_cast<int>(blockIdx.y) >= ng_init) return;

  const int nb_out = M >> 7;
  const int b_out_base = static_cast<int>(blockIdx.x) * 2;
  const int nb_cta = min(2, nb_out - b_out_base);
  if (nb_cta <= 0) return;

  union alignas(16) HmmaSmem {
    struct {
      __half w[32][264];            // 16,896 B (16B aligned STS.128)
      __half act[kMaxCells][36];    //  2,304 B (T2..T4) or 1,728 B (T3P5/T5)
    } main;                         // Total <= 19,200 B (+ 32 B s_meta = 18.78 KB -> 3 CTAs/SM <= 64 KB!)
    float y_f32[16][128];           //  8,192 B epilogue staging (overlaid!)
  };
  __shared__ HmmaSmem sm;
  __shared__ int s_meta[8];         // [0]=ng, [1]=g, [2]=c_beg, [3]=c_end, [4]=n_beg, [5]=n_end, [6]=c0, [7]=nc_blk

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) s_meta[0] = ng_init;
  __syncthreads();

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);

  const uint32_t S = static_cast<uint32_t>(nb_out * 4);
  const uint32_t nm_row_bytes = static_cast<uint32_t>(nb_out * BB);

  for (int g_cur = static_cast<int>(blockIdx.y); g_cur < s_meta[0]; g_cur += static_cast<int>(gridDim.y)) {
    const int c_beg_v = starts[g_cur];
    const int c_end_v = starts[g_cur + 1];
    if (c_beg_v >= c_end_v) continue;

    const int ff_g = g_ff ? __ldg(g_ff + g_cur) : K;
    if (ff_g <= 0) {
      if constexpr (!AtomicOut) {
        for (int ec = c_beg_v; ec < c_end_v; ++ec) {
          if (warp < nb_cta) {
            *reinterpret_cast<float4*>(out + static_cast<int64_t>(ec) * M + (b_out_base + warp) * 128 + lane * 4) =
                make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          }
        }
      }
      continue;
    }

    const int ks = static_cast<int>(blockIdx.z);
    const int ks_dim = static_cast<int>(gridDim.z);
    const int n_beg_v = AtomicOut ? (((ff_g * ks) / ks_dim) & ~31) : 0;
    const int n_end_v = AtomicOut ? ((ks + 1 == ks_dim) ? ff_g : (((ff_g * (ks + 1)) / ks_dim) & ~31)) : ff_g;
    if (n_beg_v >= n_end_v) continue;

    if (tid == 0) {
      s_meta[1] = g_cur;
      s_meta[2] = c_beg_v;
      s_meta[3] = c_end_v;
      s_meta[4] = n_beg_v;
      s_meta[5] = n_end_v;
    }
    __syncthreads();

    const uint8_t* w_base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptrs[g_cur]));
    const bool aligned4 = Aligned8 || (((reinterpret_cast<uintptr_t>(w_base) & 3u) == 0u) && ((nm_row_bytes & 3u) == 0u));

    for (int c0_cur = s_meta[2]; c0_cur < s_meta[3];) {
      const int c_rem = s_meta[3] - c0_cur;
      const int nc_blk = (kMaxNtiles == 4)
                             ? ((c_rem <= 32) ? c_rem : ((c_rem <= 48) ? 24 : 32))
                             : ((c_rem <= 24) ? c_rem : ((c_rem <= 32) ? 16 : 24));
      if (tid == 0) {
        s_meta[6] = c0_cur;
        s_meta[7] = nc_blk;
      }
      __syncthreads();
      if (nc_blk <= 8) {
        m5_vtq_nm_hmma_tile_pass<VTYPE, AtomicOut, Aligned8, 1, kMaxCells, HInF16>(
            w_base, nm_row_bytes, S, aligned4, b_out_base, nb_cta, rbook,
            cell_row, cell_w, h_in, K, M, clamp_c, inv_clamp_c, s_meta,
            sm.main.w, sm.main.act, sm.y_f32, tid, warp, lane, out);
      } else if (nc_blk <= 16) {
        m5_vtq_nm_hmma_tile_pass<VTYPE, AtomicOut, Aligned8, 2, kMaxCells, HInF16>(
            w_base, nm_row_bytes, S, aligned4, b_out_base, nb_cta, rbook,
            cell_row, cell_w, h_in, K, M, clamp_c, inv_clamp_c, s_meta,
            sm.main.w, sm.main.act, sm.y_f32, tid, warp, lane, out);
      } else if (kMaxNtiles == 3 || nc_blk <= 24) {
        m5_vtq_nm_hmma_tile_pass<VTYPE, AtomicOut, Aligned8, 3, kMaxCells, HInF16>(
            w_base, nm_row_bytes, S, aligned4, b_out_base, nb_cta, rbook,
            cell_row, cell_w, h_in, K, M, clamp_c, inv_clamp_c, s_meta,
            sm.main.w, sm.main.act, sm.y_f32, tid, warp, lane, out);
      } else {
        if constexpr (kMaxNtiles == 4) {
          m5_vtq_nm_hmma_tile_pass<VTYPE, AtomicOut, Aligned8, 4, kMaxCells, HInF16>(
              w_base, nm_row_bytes, S, aligned4, b_out_base, nb_cta, rbook,
              cell_row, cell_w, h_in, K, M, clamp_c, inv_clamp_c, s_meta,
              sm.main.w, sm.main.act, sm.y_f32, tid, warp, lane, out);
        }
      }
      c0_cur = s_meta[6] + s_meta[7];
      __syncthreads();
    }
    g_cur = s_meta[1];
    __syncthreads();
  }
}

template <bool AtomicOut, bool Aligned8>
inline void launch_m5_vtq_nm_down_dispatch_impl(int vtype, int ng_max, int K, int M, float clamp_c, int ks,
                                                cudaStream_t s,
                                                const uint64_t* ptrs, const int* starts, const int* d_counts,
                                                const int* cell_row, const float* cell_w,
                                                const float* h_in, float* out, const int32_t* g_ff) {
  const float inv_clamp_c = (clamp_c > 0.0f) ? (1.0f / clamp_c) : 0.0f;
  const int nb_out = M >> 7;
  const int gx = (nb_out + 1) >> 1;
  // Wave 6C-2.3: In small CUDA-Graph decode/verify (`d_counts != nullptr && ng_max <= 64`), cap gy <= 16
  // to eliminate dead CTAs when active experts/GPU is ~4..8. For prefill (`ng_max > 64`, e.g. 128..512),
  // launch up to gy = 128 so 6 x 128 = 768 CTAs saturate all 80 Volta SMs at 3 CTAs/SM!
  const int gy = (d_counts && ng_max <= 64) ? std::min(ng_max, 16) : std::min(ng_max, 128);
  const int gz = AtomicOut ? std::max(1, ks) : 1;
  const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy), static_cast<unsigned>(gz));
  switch (vtype) {
    case vx::quant::vtq::kVTQ_T2:
      m5_vtq_nm_down_sparse_kernel<vx::quant::vtq::kVTQ_T2, AtomicOut, Aligned8><<<grid, 32, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, h_in, K, M, clamp_c, inv_clamp_c, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T2P5:
      m5_vtq_nm_down_sparse_kernel<vx::quant::vtq::kVTQ_T2P5, AtomicOut, Aligned8><<<grid, 32, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, h_in, K, M, clamp_c, inv_clamp_c, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T3:
      m5_vtq_nm_down_sparse_kernel<vx::quant::vtq::kVTQ_T3, AtomicOut, Aligned8><<<grid, 32, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, h_in, K, M, clamp_c, inv_clamp_c, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T3P5:
      m5_vtq_nm_down_sparse_kernel<vx::quant::vtq::kVTQ_T3P5, AtomicOut, Aligned8><<<grid, 32, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, h_in, K, M, clamp_c, inv_clamp_c, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T4:
      m5_vtq_nm_down_sparse_kernel<vx::quant::vtq::kVTQ_T4, AtomicOut, Aligned8><<<grid, 32, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, h_in, K, M, clamp_c, inv_clamp_c, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T5:
      m5_vtq_nm_down_sparse_kernel<vx::quant::vtq::kVTQ_T5, AtomicOut, Aligned8><<<grid, 32, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, h_in, K, M, clamp_c, inv_clamp_c, out, g_ff);
      break;
    default:
      ::vx::fail("mistral5: unsupported VTQ_NM routed expert type {} ({})",
                 ::vx::ggml_type_name(static_cast<uint32_t>(vtype)), vtype);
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
  if ((nb_out & 3) == 0) {
    launch_m5_vtq_nm_down_dispatch_impl<AtomicOut, true>(
        vtype, ng_max, K, M, clamp_c, ks, s, ptrs, starts, d_counts, cell_row, cell_w, h_in, out, g_ff);
  } else {
    launch_m5_vtq_nm_down_dispatch_impl<AtomicOut, false>(
        vtype, ng_max, K, M, clamp_c, ks, s, ptrs, starts, d_counts, cell_row, cell_w, h_in, out, g_ff);
  }
}

template <bool AtomicOut, bool Aligned8, bool HInF16 = false>
inline void launch_m5_vtq_nm_hmma_dispatch_impl(int vtype, int ng_max, int K, int M, float clamp_c, int ks,
                                                cudaStream_t s,
                                                const uint64_t* ptrs, const int* starts, const int* d_counts,
                                                const int* cell_row, const float* cell_w,
                                                const void* h_in, float* out, const int32_t* g_ff) {
  const float inv_clamp_c = (clamp_c > 0.0f) ? (1.0f / clamp_c) : 0.0f;
  const int nb_out = M >> 7;
  const int gx = (nb_out + 1) >> 1;
  // Wave 6C-2.3: In small CUDA-Graph decode/verify (`d_counts != nullptr && ng_max <= 64`), cap gy <= 16
  // to eliminate dead CTAs when active experts/GPU is ~4..8. For prefill (`ng_max > 64`, e.g. 128..512),
  // launch up to gy = 128 so 6 x 128 = 768 CTAs saturate all 80 Volta SMs at 3 CTAs/SM!
  const int gy = (d_counts && ng_max <= 64) ? std::min(ng_max, 16) : std::min(ng_max, 128);
  const int gz = AtomicOut ? std::max(1, ks) : 1;
  const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy), static_cast<unsigned>(gz));
  switch (vtype) {
    case vx::quant::vtq::kVTQ_T2:
      m5_vtq_nm_hmma_kernel<vx::quant::vtq::kVTQ_T2, AtomicOut, Aligned8, HInF16><<<grid, 256, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, h_in, K, M, clamp_c, inv_clamp_c, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T2P5:
      m5_vtq_nm_hmma_kernel<vx::quant::vtq::kVTQ_T2P5, AtomicOut, Aligned8, HInF16><<<grid, 256, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, h_in, K, M, clamp_c, inv_clamp_c, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T3:
      m5_vtq_nm_hmma_kernel<vx::quant::vtq::kVTQ_T3, AtomicOut, Aligned8, HInF16><<<grid, 256, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, h_in, K, M, clamp_c, inv_clamp_c, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T3P5:
      m5_vtq_nm_hmma_kernel<vx::quant::vtq::kVTQ_T3P5, AtomicOut, Aligned8, HInF16><<<grid, 256, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, h_in, K, M, clamp_c, inv_clamp_c, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T4:
      m5_vtq_nm_hmma_kernel<vx::quant::vtq::kVTQ_T4, AtomicOut, Aligned8, HInF16><<<grid, 256, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, h_in, K, M, clamp_c, inv_clamp_c, out, g_ff);
      break;
    case vx::quant::vtq::kVTQ_T5:
      m5_vtq_nm_hmma_kernel<vx::quant::vtq::kVTQ_T5, AtomicOut, Aligned8, HInF16><<<grid, 256, 0, s>>>(
          ptrs, starts, ng_max, d_counts, cell_row, cell_w, h_in, K, M, clamp_c, inv_clamp_c, out, g_ff);
      break;
    default:
      ::vx::fail("mistral5: unsupported VTQ_NM HMMA routed expert type {} ({})",
                 ::vx::ggml_type_name(static_cast<uint32_t>(vtype)), vtype);
  }
}

template <bool AtomicOut, bool HInF16 = false>
inline void launch_m5_vtq_nm_hmma_dispatch(int vtype, int ng_max, int K, int M, float clamp_c, int ks,
                                           cudaStream_t s,
                                           const uint64_t* ptrs, const int* starts, const int* d_counts,
                                           const int* cell_row, const float* cell_w,
                                           const void* h_in, float* out, const int32_t* g_ff = nullptr) {
  if (ng_max <= 0 || M <= 0 || K <= 0) return;
  const int nb_out = M >> 7;
  if ((nb_out & 3) == 0) {
    launch_m5_vtq_nm_hmma_dispatch_impl<AtomicOut, true, HInF16>(
        vtype, ng_max, K, M, clamp_c, ks, s, ptrs, starts, d_counts, cell_row, cell_w, h_in, out, g_ff);
  } else {
    launch_m5_vtq_nm_hmma_dispatch_impl<AtomicOut, false, HInF16>(
        vtype, ng_max, K, M, clamp_c, ks, s, ptrs, starts, d_counts, cell_row, cell_w, h_in, out, g_ff);
  }
}

inline int m5_vtq_nm_prefill_ks_override(int base_ks) {
  static const int kEnvKs = []() -> int {
    const char* e = std::getenv("VX_M5_VTQ_NM_KS");
    if (!e || !*e) return 0;
    return std::clamp(std::atoi(e), 0, 64);
  }();
  return (kEnvKs > 0) ? kEnvKs : base_ks;
}

inline void launch_m5_vtq_nm_down(int vtype, int ng_max, int K, int M, float clamp_c, bool atomic_out,
                                  cudaStream_t s, const uint64_t* ptr_down, const int* starts,
                                  const int* cell_row, const float* cell_w,
                                  const float* h_in, float* z_out, const int* d_counts = nullptr,
                                  bool decode_fast = false, const int32_t* g_ff = nullptr) {
  const int base_ks = vx::mistral5::m5_vtq_nm_choose_ks(K, ng_max, atomic_out, decode_fast, d_counts != nullptr);
  const int ks = (!decode_fast && atomic_out) ? m5_vtq_nm_prefill_ks_override(base_ks) : base_ks;
  if (atomic_out) {
    if (decode_fast) {
      launch_m5_vtq_nm_down_dispatch<true>(vtype, ng_max, K, M, clamp_c, ks, s,
                                           ptr_down, starts, d_counts, cell_row, cell_w, h_in, z_out, g_ff);
    } else {
      launch_m5_vtq_nm_hmma_dispatch<true, false>(vtype, ng_max, K, M, clamp_c, ks, s,
                                                  ptr_down, starts, d_counts, cell_row, cell_w, h_in, z_out, g_ff);
    }
  } else {
    launch_m5_vtq_nm_down_dispatch<false>(vtype, ng_max, K, M, clamp_c, 1, s,
                                          ptr_down, starts, d_counts, cell_row, cell_w, h_in, z_out, g_ff);
  }
}

inline void launch_m5_vtq_nm_down_f16(int vtype, int ng_max, int K, int M, cudaStream_t s,
                                      const uint64_t* ptr_down, const int* starts,
                                      const int* cell_row, const float* cell_w,
                                      const __half* h_in_f16, float* z_out, const int* d_counts = nullptr,
                                      const int32_t* g_ff = nullptr) {
  const int base_ks = vx::mistral5::m5_vtq_nm_choose_ks(K, ng_max, true, false, d_counts != nullptr);
  const int ks = m5_vtq_nm_prefill_ks_override(base_ks);
  launch_m5_vtq_nm_hmma_dispatch<true, true>(vtype, ng_max, K, M, 0.0f, ks, s,
                                             ptr_down, starts, d_counts, cell_row, cell_w, h_in_f16, z_out, g_ff);
}

// Prefill cuBLAS helper #1 (NM_QP): ZERO-SMEM, ZERO-BARRIER coalesced LDG.E.64 -> DirectRegBook -> STG.E.128!
// Decodes 16 neuron rows per 256-thread CTA (8 warps x 2 rows/warp) directly from NM_QP into rotated FP16 (* 8.0f).
template <int VTYPE>
static __global__ void __launch_bounds__(256, 4) m5_vtq_dequant_nm_to_f16_kernel(
    const uint8_t* __restrict__ w_nm, __half* __restrict__ dst_f16, int n_rows, int nb_out) {
  using namespace vx::quant::vtq;
  constexpr int BB = Traits<VTYPE>::kBlockBytes;

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int half = lane >> 4;
  const int s_loc = lane & 15;
  const int r = (static_cast<int>(blockIdx.x) * 8 + warp) * 2 + half;
  if ((static_cast<int>(blockIdx.x) * 8 + warp) * 2 >= n_rows) return;
  const bool valid_r = (r < n_rows);
  const int safe_r = valid_r ? r : 0;

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);

  const uint32_t S = static_cast<uint32_t>(nb_out * 4);
  const uint32_t nm_row_bytes = static_cast<uint32_t>(nb_out * BB);
  const bool aligned8 = ((reinterpret_cast<uintptr_t>(w_nm) & 7u) == 0u) && ((nm_row_bytes & 7u) == 0u);
  const bool aligned4 = ((reinterpret_cast<uintptr_t>(w_nm) & 3u) == 0u) && ((nm_row_bytes & 3u) == 0u);
  const uint8_t* rptr = w_nm + static_cast<size_t>(static_cast<uint32_t>(safe_r) * nm_row_bytes);
  __half* dst_row = dst_f16 + static_cast<size_t>(safe_r) * static_cast<size_t>(nb_out) * 128ULL;

#pragma unroll 1
  for (uint32_t s_base = 0u; s_base < S; s_base += 16u) {
    const uint32_t s = s_base + static_cast<uint32_t>(s_loc);
    const bool valid_s = valid_r && (s < S);
    const uint32_t safe_s = (s < S) ? s : 0u;
    const uint32_t bo = safe_s >> 2;
    const uint32_t q = safe_s & 3u;
    const M5NmQpSlice<VTYPE> sl = aligned8 ? m5_nm_qp_load_slice<VTYPE, true>(rptr, safe_s, bo, S, true)
                                           : m5_nm_qp_load_slice<VTYPE, false>(rptr, safe_s, bo, S, aligned4);
    m5_nm_qp_decode_slice_4steps_cb<VTYPE>(sl, rbook, [&](int si, uint32_t m_lo, uint32_t m_hi, float d_w) {
      if (valid_s) {
        const __half2 d_h2 = __float2half2_rn(d_w * 8.0f);
        uint32_t a0_u, a1_u, a2_u, a3_u;
        bytes4_to_half2x2_0x6000(m_lo, a0_u, a1_u);
        bytes4_to_half2x2_0x6000(m_hi, a2_u, a3_u);
        const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
        const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
        const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&a2_u), d_h2);
        const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&a3_u), d_h2);
        const int col_s = static_cast<int>(bo) * 128 + ((si >> 1) * 64) + (16 * static_cast<int>(q)) + ((si & 1) * 8);
        *reinterpret_cast<uint4*>(dst_row + col_s) = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
      }
    });
  }
}

inline void launch_m5_vtq_dequant_nm_to_f16(int vtype, const uint8_t* w_nm, __half* dst_f16,
                                            int n_rows, int D_lat, cudaStream_t s) {
  using namespace vx::quant::vtq;
  if (n_rows <= 0 || D_lat <= 0) return;
  const int nb_out = D_lat >> 7;
  const unsigned grd = static_cast<unsigned>((n_rows + 15) >> 4);  // 8 warps x 2 rows = 16 rows/CTA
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

template <int VTYPE>
static __global__ void __launch_bounds__(256, 4) m5_vtq_dequant_nm_batched_to_f16_kernel(
    M5VtqBatchDesc8 desc, __half* __restrict__ dst_base, int n_rows, int nb_out) {
  using namespace vx::quant::vtq;
  constexpr int BB = Traits<VTYPE>::kBlockBytes;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= desc.g_cnt) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int half = lane >> 4;
  const int s_loc = lane & 15;
  const int r_base = (static_cast<int>(blockIdx.x) * 8 + warp) * 2;
  if (r_base >= n_rows) return;
  const int r = r_base + half;
  __half* dst_f16 = dst_base + static_cast<size_t>(g) * static_cast<size_t>(n_rows) * static_cast<size_t>(nb_out) * 128ULL;
  const int ff_g = desc.ff[g];
  const int r_lim = (ff_g > 0 && ff_g < n_rows) ? ff_g : n_rows;
  if (r_base >= r_lim) {
    if (r < n_rows) {
      uint4* dst_u4 = reinterpret_cast<uint4*>(dst_f16 + static_cast<size_t>(r) * static_cast<size_t>(nb_out) * 128ULL);
#pragma unroll 1
      for (int bo = 0; bo < nb_out; ++bo) {
        dst_u4[static_cast<size_t>(bo) * 16ULL + static_cast<size_t>(s_loc)] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    return;
  }
  const bool valid_r = (r < r_lim);
  const int safe_r = valid_r ? r : 0;

  DirectRegBook<VTYPE> rbook{};
  rbook.init(lane);

  const uint8_t* w_nm = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(desc.w_ptr[g]));

  const uint32_t S = static_cast<uint32_t>(nb_out * 4);
  const uint32_t nm_row_bytes = static_cast<uint32_t>(nb_out * BB);
  const bool aligned8 = ((reinterpret_cast<uintptr_t>(w_nm) & 7u) == 0u) && ((nm_row_bytes & 7u) == 0u);
  const bool aligned4 = ((reinterpret_cast<uintptr_t>(w_nm) & 3u) == 0u) && ((nm_row_bytes & 3u) == 0u);
  const uint8_t* rptr = w_nm + static_cast<size_t>(static_cast<uint32_t>(safe_r) * nm_row_bytes);
  __half* dst_row = dst_f16 + static_cast<size_t>(safe_r) * static_cast<size_t>(nb_out) * 128ULL;

#pragma unroll 1
  for (uint32_t s_base = 0u; s_base < S; s_base += 16u) {
    const uint32_t s = s_base + static_cast<uint32_t>(s_loc);
    const bool valid_s = valid_r && (s < S);
    const uint32_t safe_s = (s < S) ? s : 0u;
    const uint32_t bo = safe_s >> 2;
    const uint32_t q = safe_s & 3u;
    const M5NmQpSlice<VTYPE> sl = aligned8 ? m5_nm_qp_load_slice<VTYPE, true>(rptr, safe_s, bo, S, true)
                                           : m5_nm_qp_load_slice<VTYPE, false>(rptr, safe_s, bo, S, aligned4);
    m5_nm_qp_decode_slice_4steps_cb<VTYPE>(sl, rbook, [&](int si, uint32_t m_lo, uint32_t m_hi, float d_w) {
      if (valid_s) {
        const __half2 d_h2 = __float2half2_rn(d_w * 8.0f);
        uint32_t a0_u, a1_u, a2_u, a3_u;
        bytes4_to_half2x2_0x6000(m_lo, a0_u, a1_u);
        bytes4_to_half2x2_0x6000(m_hi, a2_u, a3_u);
        const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&a0_u), d_h2);
        const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&a1_u), d_h2);
        const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&a2_u), d_h2);
        const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&a3_u), d_h2);
        const int col_s = static_cast<int>(bo) * 128 + ((si >> 1) * 64) + (16 * static_cast<int>(q)) + ((si & 1) * 8);
        *reinterpret_cast<uint4*>(dst_row + col_s) = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
      }
    });
  }
}

inline void launch_m5_vtq_dequant_nm_batched_to_f16(int vtype, const M5VtqBatchDesc8& desc,
                                                    __half* dst_base, int n_rows, int D_lat, cudaStream_t s) {
  using namespace vx::quant::vtq;
  if (desc.g_cnt <= 0 || n_rows <= 0 || D_lat <= 0) return;
  const int nb_out = D_lat >> 7;
  const dim3 grd(static_cast<unsigned>((n_rows + 15) >> 4), static_cast<unsigned>(desc.g_cnt));
  switch (vtype) {
    case kVTQ_T2:   m5_vtq_dequant_nm_batched_to_f16_kernel<kVTQ_T2><<<grd, 256, 0, s>>>(desc, dst_base, n_rows, nb_out); break;
    case kVTQ_T2P5: m5_vtq_dequant_nm_batched_to_f16_kernel<kVTQ_T2P5><<<grd, 256, 0, s>>>(desc, dst_base, n_rows, nb_out); break;
    case kVTQ_T3:   m5_vtq_dequant_nm_batched_to_f16_kernel<kVTQ_T3><<<grd, 256, 0, s>>>(desc, dst_base, n_rows, nb_out); break;
    case kVTQ_T3P5: m5_vtq_dequant_nm_batched_to_f16_kernel<kVTQ_T3P5><<<grd, 256, 0, s>>>(desc, dst_base, n_rows, nb_out); break;
    case kVTQ_T4:   m5_vtq_dequant_nm_batched_to_f16_kernel<kVTQ_T4><<<grd, 256, 0, s>>>(desc, dst_base, n_rows, nb_out); break;
    case kVTQ_T5:   m5_vtq_dequant_nm_batched_to_f16_kernel<kVTQ_T5><<<grd, 256, 0, s>>>(desc, dst_base, n_rows, nb_out); break;
    default: ::vx::fail("mistral5: unsupported VTQ type {} in dequant_nm_batched_to_f16", vtype);
  }
}

static __global__ void __launch_bounds__(256, 4) m5_vtq_relu2_batched_to_f16_kernel(
    const float* __restrict__ h_f32, __half* __restrict__ dst_f16,
    M5VtqBatchDesc8 desc, int ff_e, float clamp_c) {
  const int g = static_cast<int>(blockIdx.z);
  const int row = static_cast<int>(blockIdx.y);
  if (g >= desc.g_cnt || row >= desc.nc[g]) return;
  const int c4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (c4 >= (ff_e >> 2)) return;
  const size_t r_off = (static_cast<size_t>(g) * static_cast<size_t>(desc.n_pad) + static_cast<size_t>(row)) *
                       static_cast<size_t>(ff_e);
  const int ff_g = (desc.ff[g] > 0) ? desc.ff[g] : ff_e;
  if ((c4 << 2) >= ff_g) {
    reinterpret_cast<uint2*>(dst_f16 + r_off)[c4] = make_uint2(0u, 0u);
    return;
  }
  const float4 v = __ldg(reinterpret_cast<const float4*>(h_f32 + r_off) + c4);
  const float r0 = fminf(clamped_relu2(v.x, clamp_c), 65504.0f);
  const float r1 = fminf(clamped_relu2(v.y, clamp_c), 65504.0f);
  const float r2 = fminf(clamped_relu2(v.z, clamp_c), 65504.0f);
  const float r3 = fminf(clamped_relu2(v.w, clamp_c), 65504.0f);
  const __half2 h0 = __floats2half2_rn(r0, r1);
  const __half2 h1 = __floats2half2_rn(r2, r3);
  reinterpret_cast<uint2*>(dst_f16 + r_off)[c4] =
      make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

inline void launch_m5_vtq_relu2_batched_to_f16(const float* h_f32, __half* dst_f16,
                                               const M5VtqBatchDesc8& desc, int ff_e, float clamp_c, cudaStream_t s) {
  if (desc.g_cnt <= 0 || desc.n_pad <= 0 || ff_e <= 0) return;
  const dim3 grd(static_cast<unsigned>(((ff_e >> 2) + 255) >> 8),
                 static_cast<unsigned>(desc.n_pad),
                 static_cast<unsigned>(desc.g_cnt));
  m5_vtq_relu2_batched_to_f16_kernel<<<grd, 256, 0, s>>>(h_f32, dst_f16, desc, ff_e, clamp_c);
}

static __global__ void __launch_bounds__(128, 4) m5_vtq_nm_inv_rot_scatter_batched_f32_kernel(
    const float* __restrict__ src_rot_f32, const int32_t* __restrict__ cell_rows,
    const float* __restrict__ cell_w, M5VtqBatchDesc8 desc, float* __restrict__ z_out, int D_lat) {
  const int g = static_cast<int>(blockIdx.z);
  const int row = static_cast<int>(blockIdx.y);
  if (g >= desc.g_cnt || row >= desc.nc[g]) return;
  const int nb_out = D_lat >> 7;
  const int b_out = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  if (b_out >= nb_out) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int col0 = b_out * 128 + lane * 4;
  const size_t r_off = (static_cast<size_t>(g) * static_cast<size_t>(desc.n_pad) + static_cast<size_t>(row)) *
                       static_cast<size_t>(D_lat);
  const float4 sv = *reinterpret_cast<const float4*>(src_rot_f32 + r_off + col0);
  float v0 = sv.x, v1 = sv.y, v2 = sv.z, v3 = sv.w;
  m5_rot128_2x64_inv_in_reg(v0, v1, v2, v3, lane);
  const int cell = desc.c_off[g] + row;
  const float w = __ldg(cell_w + cell);
  const int id = __ldg(cell_rows + cell);
  float* dst = z_out + static_cast<size_t>(id) * static_cast<size_t>(D_lat) + col0;
  atomicAdd(dst + 0, v0 * w);
  atomicAdd(dst + 1, v1 * w);
  atomicAdd(dst + 2, v2 * w);
  atomicAdd(dst + 3, v3 * w);
}

inline void launch_m5_vtq_nm_inv_rot_scatter_batched_f32(
    const float* src_rot_f32, const int32_t* cell_rows, const float* cell_w,
    const M5VtqBatchDesc8& desc, float* z_out, int D_lat, cudaStream_t s) {
  if (desc.g_cnt <= 0 || desc.n_pad <= 0 || D_lat <= 0) return;
  const int nb_out = D_lat >> 7;
  const dim3 grd(static_cast<unsigned>((nb_out + 3) >> 2),
                 static_cast<unsigned>(desc.n_pad),
                 static_cast<unsigned>(desc.g_cnt));
  m5_vtq_nm_inv_rot_scatter_batched_f32_kernel<<<grd, 128, 0, s>>>(
      src_rot_f32, cell_rows, cell_w, desc, z_out, D_lat);
}

}  // namespace vx::mistral5::vtq_mod::vtq
