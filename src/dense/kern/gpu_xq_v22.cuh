#pragma once
// Production XQ v2.2 (VXQ v2.1 IDs 80..92, ATXQ v2 IDs 96..108, TXQ v1 IDs 112..117)
// Roofline-Optimized Multi-Architecture CUDA Inference Kernels for CUDAXceed Dense Engine:
//   1. VXQ v2.1 (`sm_70` Volta Quadpair, Blk128F16, R_128):
//        - `k_vxq2_dp4a_gemv` (M=1..7, 0-xsum symmetric s8 dp4a, 2 warps/CTA = 16 rows/CTA)
//        - `k_vxq2_hmma_sm70` (M=2..32 Volta 0x6000 direct FP16 m8n8k4 HMMA, 0 B weight SMEM)
//        - `k_unpack_vxq2_strip_f16` + cuBLAS `gemm_f16_tn_f32` (M>=32 Prefill, 100+ TFLOPS on V100)
//   2. ATXQ v2 (`sm_75..sm_120a`, 128B-Aligned Separate-Scale AdaPair-S8, Blk128F16, R_128):
//        - `k_atxq_dp4a_gemv` (M=1..7, 128B-aligned payload + separate FP16 scale plane, 0 B weight SMEM, 0 xsum)
//        - `k_atxq_imma_gemm` (M=2..4096 sm_80+ Direct INT8 `mma.m16n8k32.s8.s8`, XOR-swizzled double-buffered SMEM-X, 0 B weight SMEM, 0 xsum)
//        - `k_unpack_atxq_strip_f16` + cuBLAS `gemm_f16_tn_f32` (sm_70 Prefill fallback)
//   3. TXQ v1 (`sm_70..sm_120a`, [16x16] 1D R_128 pure-INT8 IH4 + RowF32 row_scales, 0 2D Output Hadamard):
//        - `k_txq_dp4a_gemv` (M=1..7, 4-warp cooperative split-K per 16-row strip, software-pipelined, 0 B weight SMEM, 0 FP16 ALU)
//        - `k_txq_imma_gemm` (M=2..4096 sm_80+ Direct INT8 `mma.m16n8k32.s8.s8`, XOR-swizzled double-buffered SMEM-X, 0 B weight SMEM, 0 FP16 ALU)
//        - `k_unpack_txq_strip_f16` + cuBLAS `gemm_f16_tn_f32` (sm_70 Prefill, 100+ TFLOPS on V100)
//   4. Exact FP32 Reference Kernels (`k_vxq2_exact_fp32_gemv`, `k_atxq_exact_fp32_gemv`, `k_txq_exact_fp32_gemv`).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

#include "core/ggml_types.h"
#include "quant/xq/atxq.h"
#include "quant/xq/txq.h"
#include "quant/xq/vxq.h"

namespace axd::kern::xq_gpu {

// ============================================================================================================
// Host Layer-2 Upload Packers (+0 B total footprint for VXQ v2.1 Quadpair & ATXQ v2 128B-Aligned AdaPair-S8)
// ============================================================================================================

// VXQ v2.1 Layer-2 Upload Packer: +0 B 128B-Aligned Separate-Scale-Plane Quadpair (`pay_plane` + `sc_plane`, 0 cache-line straddle!)
inline void pack_vxq2_concat_qp(uint32_t type,
                                std::span<const std::pair<const uint8_t*, int>> segs,
                                size_t src_rb, uint8_t* dst, int nb) {
  const int tier_idx = static_cast<int>(type) - 80;
  const xq::TrellisTierSpec sp = xq::trellis_tier_spec(tier_idx);
  const int qb = sp.qtr_bytes;
  const int bb = xq::vxq::block_bytes_128(tier_idx, xq::ScaleMode::Blk128F16);
  const int pb = 32 * qb;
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
  const size_t pay_total = static_cast<size_t>(m_tiles) * static_cast<size_t>(nb) * static_cast<size_t>(pb);
  uint16_t* sc_plane = reinterpret_cast<uint16_t*>(dst + pay_total);
  const size_t row_b = static_cast<size_t>(nb) * static_cast<size_t>(bb);
  for (int mt = 0; mt < m_tiles; ++mt) {
    const uint8_t* rows8[8];
    for (int j = 0; j < 8; ++j) rows8[j] = row_ptr(mt * 8 + j);
    for (int b = 0; b < nb; ++b) {
      uint16_t* sc_d = sc_plane + (static_cast<size_t>(mt) * nb + b) * 8;
      uint8_t* pay_d = dst + (static_cast<size_t>(mt) * nb + b) * pb;
      for (int j = 0; j < 8; ++j) {
        sc_d[j] = xq::rd_u16_le(rows8[j] + static_cast<size_t>(b) * bb);
      }
      for (int lane = 0; lane < 32; ++lane) {
        const int j = xq::vxq::lane_row(lane);
        const int q = xq::vxq::lane_quadpair(lane);
        const uint8_t* pay_s = rows8[j] + static_cast<size_t>(b) * bb + 2;
        xq::pack_tile32_lane_soa(tier_idx, pay_d, lane, pay_s + q * qb);
      }
    }
  }
  const int r_tail = m_tiles * 8;
  if (r_tail < total_rows) {
    uint8_t* tail_dst = dst + pay_total + static_cast<size_t>(m_tiles) * static_cast<size_t>(nb) * 16;
    for (int r = r_tail; r < total_rows; ++r) {
      std::memcpy(tail_dst + static_cast<size_t>(r - r_tail) * row_b, row_ptr(r), row_b);
    }
  }
}

inline void pack_atxq_concat_aligned(uint32_t type,
                                     std::span<const std::pair<const uint8_t*, int>> segs,
                                     size_t src_rb, uint8_t* dst, int nb) {
  const int tier_idx = static_cast<int>(type) - 96;
  const xq::TrellisTierSpec sp = xq::trellis_tier_spec(tier_idx);
  const int bb = xq::atxq::block_bytes_128(tier_idx, xq::ScaleMode::Blk128F16);
  const int pb = 32 * sp.qtr_bytes;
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
  const size_t pay_total = static_cast<size_t>(m_tiles) * static_cast<size_t>(nb) * static_cast<size_t>(pb);
  uint16_t* sc_plane = reinterpret_cast<uint16_t*>(dst + pay_total);
  const size_t row_b = static_cast<size_t>(nb) * static_cast<size_t>(bb);
  std::vector<uint8_t> tmp8(8 * row_b);
  const size_t single_pay = static_cast<size_t>(nb) * static_cast<size_t>(pb);
  for (int mt = 0; mt < m_tiles; ++mt) {
    for (int j = 0; j < 8; ++j) {
      std::memcpy(tmp8.data() + static_cast<size_t>(j) * row_b, row_ptr(mt * 8 + j), row_b);
    }
    xq::atxq::pack_atxq_matrix_adapair_aligned(
        tier_idx, tmp8.data(), static_cast<int64_t>(row_b),
        dst + static_cast<size_t>(mt) * single_pay,
        sc_plane + static_cast<size_t>(mt) * static_cast<size_t>(nb) * 8,
        8, nb);
  }
  const int r_tail = m_tiles * 8;
  if (r_tail < total_rows) {
    uint8_t* tail_dst = dst + pay_total + static_cast<size_t>(m_tiles) * static_cast<size_t>(nb) * 16;
    for (int r = r_tail; r < total_rows; ++r) {
      std::memcpy(tail_dst + static_cast<size_t>(r - r_tail) * row_b, row_ptr(r), row_b);
    }
  }
}

#if defined(__CUDACC__)

__device__ __forceinline__ int xq_swz_u32(int tok, int c) { return c ^ ((tok & 7) << 2); }
__device__ __forceinline__ int xq_swz_u4(int tok, int v4) { return v4 ^ (tok & 7); }

__device__ __forceinline__ void xq_cp_async_ca_16(uint32_t dst_smem, const void* src_gmem, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst_smem), "l"(src_gmem), "r"(src_bytes) : "memory");
#else
  (void)dst_smem; (void)src_gmem; (void)src_bytes;
#endif
}

__device__ __forceinline__ void xq_cp_async_ca_4(uint32_t dst_smem, const void* src_gmem, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
               :: "r"(dst_smem), "l"(src_gmem), "r"(src_bytes) : "memory");
#else
  (void)dst_smem; (void)src_gmem; (void)src_bytes;
#endif
}

__device__ __forceinline__ void xq_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
#else
  (void)smem_ptr; r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void xq_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1) : "r"(saddr));
#else
  (void)smem_ptr; r0 = r1 = 0u;
#endif
}

__device__ __forceinline__ void xq_mma_m16n8k32_s8s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  // Native Turing sm_75 IMMA.8816 (1.00x full-rate 1,392 F/SM/c on RTX 2080 Ti / T4 / Quadro RTX 8000,
  // bit-identical fragment & lane layout to m16n8k32!).
  asm volatile(
      "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%4}, {%8}, {%0,%1};\n"
      "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%2,%3}, {%5}, {%8}, {%2,%3};\n"
      "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%6}, {%9}, {%0,%1};\n"
      "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%2,%3}, {%7}, {%9}, {%2,%3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void xq_hmma_m8n8k4_f32(
    float& c0, float& c1, float& c2, float& c3,
    float& c4, float& c5, float& c6, float& c7,
    uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6), "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int q = (lane >> 2) & 3;
  const int rDa = (lane & 1) + 4 * (lane >> 4);
  const int rDb = rDa + 2;
  const int src_r0 = 4 * q + (rDa & 3) + 16 * (rDa >> 2);
  const int src_r1 = 4 * q + (rDb & 3) + 16 * (rDb >> 2);
  const uint32_t ar0_0 = __shfl_sync(0xFFFFFFFFu, a0, src_r0);
  const uint32_t ar0_1 = __shfl_sync(0xFFFFFFFFu, a1, src_r0);
  const uint32_t ar1_0 = __shfl_sync(0xFFFFFFFFu, a0, src_r1);
  const uint32_t ar1_1 = __shfl_sync(0xFFFFFFFFu, a1, src_r1);
  const float2 fa0_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_0));
  const float2 fa0_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_1));
  const float2 fa1_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_0));
  const float2 fa1_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_1));
  float* d[8] = {&c0, &c1, &c2, &c3, &c4, &c5, &c6, &c7};
#pragma unroll
  for (int ci = 0; ci < 4; ++ci) {
    const int cD = (lane & 2) + (ci & 1) + 4 * (ci >> 1);
    const int src_c = 4 * q + (cD & 3) + 16 * (cD >> 2);
    const uint32_t bc0 = __shfl_sync(0xFFFFFFFFu, b0, src_c);
    const uint32_t bc1 = __shfl_sync(0xFFFFFFFFu, b1, src_c);
    const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&bc0));
    const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&bc1));
    const int idx0 = (ci & 1) + ((ci & 2) << 1);
    const int idx1 = idx0 + 2;
    *d[idx0] += fa0_0.x * fb0.x + fa0_0.y * fb0.y + fa0_1.x * fb1.x + fa0_1.y * fb1.y;
    *d[idx1] += fa1_0.x * fb0.x + fa1_0.y * fb0.y + fa1_1.x * fb1.x + fa1_1.y * fb1.y;
  }
#endif
}

// ============================================================================================================
// 1. VXQ v2.1 Kernels (IDs 80..92, 128B-Aligned Separate-Scale Quadpair [8x128], Blk128F16, R_128)
// ============================================================================================================

template <int TIER_IDX, typename OutSegT>
__global__ void __launch_bounds__(128) k_vxq2_exact_fp32_gemv(
    const uint8_t* __restrict__ W, int N, int K,
    const float* __restrict__ x_rot, int M,
    OutSegT out_segs, bool accumulate, bool is_qp) {
  constexpr int BB = xq::vxq::block_bytes_128(TIER_IDX, xq::ScaleMode::Blk128F16);
  constexpr int PB = 32 * xq::trellis_tier_spec(TIER_IDX).qtr_bytes;
  constexpr float CTR = static_cast<float>(xq::trellis_tier_spec(TIER_IDX).center_u8);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int nb = K >> 7;
  const int m_tiles = N >> 3;
  const int full_rows = m_tiles * 8;

  if (is_qp) {
    const int mt = static_cast<int>(blockIdx.x) * 4 + warp;
    if (mt < m_tiles) {
      const int j = xq::vxq::lane_row(lane);
      const int q = xq::vxq::lane_quadpair(lane);
      const int row = mt * 8 + j;
      const uint8_t* pay_row = W + static_cast<size_t>(mt) * nb * PB;
      const uint16_t* sc_row = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(m_tiles) * nb * PB)
                             + static_cast<size_t>(mt) * nb * 8;
      for (int m = 0; m < M; ++m) {
        const float* xr = x_rot + static_cast<size_t>(m) * K;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
          uint32_t qw[8];
          xq::decode_tile32_lane_soa_u8<TIER_IDX, false>(
              pay_row + static_cast<size_t>(b) * PB, lane, xq::vxq::prev_chain_lane(lane), q == 0, qw);
          const float d = xq::f16_to_f32(__ldg(sc_row + b * 8 + j));
          float bsum = 0.0f;
#pragma unroll
          for (int st = 0; st < 8; ++st) {
            const int col = b * 128 + xq::vxq::slice_step_col128(q, st);
            const uint32_t u = qw[st];
            bsum = fmaf(static_cast<float>(u & 0xFFu) - CTR, xr[col + 0], bsum);
            bsum = fmaf(static_cast<float>((u >> 8) & 0xFFu) - CTR, xr[col + 1], bsum);
            bsum = fmaf(static_cast<float>((u >> 16) & 0xFFu) - CTR, xr[col + 2], bsum);
            bsum = fmaf(static_cast<float>((u >> 24) & 0xFFu) - CTR, xr[col + 3], bsum);
          }
          acc = fmaf(bsum, d, acc);
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
        if (q == 0) {
          float* dst = out_segs.ptr(m, row);
          const float val = acc * out_segs.scale_at(row);
          *dst = accumulate ? (*dst + val) : val;
        }
      }
      return;
    }
    const int tail_idx = static_cast<int>(blockIdx.x) * 4 + warp - m_tiles;
    const int row = full_rows + tail_idx;
    if (row >= N) return;
    if (lane == 0) {
      const uint8_t* row_ptr = W + static_cast<size_t>(m_tiles) * nb * (PB + 16) + static_cast<size_t>(tail_idx) * nb * BB;
      float wblk[128];
      for (int m = 0; m < M; ++m) {
        const float* xr = x_rot + static_cast<size_t>(m) * K;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
          xq::vxq::decode_block128_rot(TIER_IDX, row_ptr + static_cast<size_t>(b) * BB, xq::ScaleMode::Blk128F16, 1.0f, wblk);
          for (int k = 0; k < 128; ++k) acc = fmaf(wblk[k], xr[b * 128 + k], acc);
        }
        float* dst = out_segs.ptr(m, row);
        const float val = acc * out_segs.scale_at(row);
        *dst = accumulate ? (*dst + val) : val;
      }
    }
    return;
  }

  const int row = static_cast<int>(blockIdx.x) * 4 + warp;
  if (row >= N || lane != 0) return;
  const uint8_t* row_ptr = W + static_cast<size_t>(row) * nb * BB;
  float wblk[128];
  for (int m = 0; m < M; ++m) {
    const float* xr = x_rot + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
      xq::vxq::decode_block128_rot(TIER_IDX, row_ptr + static_cast<size_t>(b) * BB, xq::ScaleMode::Blk128F16, 1.0f, wblk);
      for (int k = 0; k < 128; ++k) acc = fmaf(wblk[k], xr[b * 128 + k], acc);
    }
    float* dst = out_segs.ptr(m, row);
    const float val = acc * out_segs.scale_at(row);
    *dst = accumulate ? (*dst + val) : val;
  }
}

// Volta/Turing (sm_70/sm_75) M=1 Native u8x4 dp4a.u32.s32 + precomputed sum_a Cooperative Split-K
// (0x6000-free, hoisted shuffles out of K-loop, 2x LDG.128 act->qs loads -> +7-8% on Wo/QKV/Down!)
template <int TIER_IDX, int NWARPS, typename ActT, typename OutSegT>
__global__ void __launch_bounds__(NWARPS * 32) k_vxq2_dp4a_m1_splitk_sm70(
    const uint8_t* __restrict__ W_qp, int N, int nb,
    const ActT* __restrict__ Xq,
    OutSegT out_segs, bool accumulate) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  constexpr int PB = 32 * xq::trellis_tier_spec(TIER_IDX).qtr_bytes;
  constexpr float kCtrF = static_cast<float>(xq::trellis_tier_spec(TIER_IDX).center_u8);
  const int m_tiles = N >> 3;
  const int mt = static_cast<int>(blockIdx.x);
  if (mt >= m_tiles) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int j = xq::vxq::lane_row(lane);
  const int q = xq::vxq::lane_quadpair(lane);
  const uint8_t* pay_row = W_qp + static_cast<size_t>(mt) * nb * PB;
  const uint16_t* sc_row = reinterpret_cast<const uint16_t*>(W_qp + static_cast<size_t>(m_tiles) * nb * PB)
                         + static_cast<size_t>(mt) * nb * 8;

  float acc = 0.0f;
  if (warp < nb) {
    xq::Tile32SoaRaw w_cur, w_nxt;
    uint16_t sc_cur = 0u, sc_nxt = 0u;
    xq::load_tile32_lane_soa<TIER_IDX, true>(pay_row + static_cast<size_t>(warp) * PB, lane, w_cur);
    sc_cur = __ldg(sc_row + warp * 8 + j);
    for (int b = warp; b < nb; b += NWARPS) {
      if (b + NWARPS < nb) {
        xq::load_tile32_lane_soa<TIER_IDX, true>(pay_row + static_cast<size_t>(b + NWARPS) * PB, lane, w_nxt);
        sc_nxt = __ldg(sc_row + (b + NWARPS) * 8 + j);
      }
      uint32_t qw[8];
      xq::decode_tile32_lane_soa_raw_u8<TIER_IDX>(w_cur, xq::vxq::prev_chain_lane(lane), q == 0, qw);
      const ActT* act = Xq + b;
      const int4* x4 = reinterpret_cast<const int4*>(act->qs);
      const int4 x_lo = __ldg(x4 + q);
      const int4 x_hi = __ldg(x4 + 4 + q);
      int32_t idot = 0;
      asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[0]), "r"(x_lo.x));
      asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[1]), "r"(x_lo.y));
      asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[2]), "r"(x_lo.z));
      asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[3]), "r"(x_lo.w));
      asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[4]), "r"(x_hi.x));
      asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[5]), "r"(x_hi.y));
      asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[6]), "r"(x_hi.z));
      asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[7]), "r"(x_hi.w));
      const float d_xs = xq::f16_to_f32(sc_cur) * __ldg(&act->scale);
      acc = fmaf(static_cast<float>(idot), d_xs, acc);
      if (q == 0) acc = fmaf(-kCtrF * __ldg(&act->sum_a), d_xs, acc);
      w_cur = w_nxt;
      sc_cur = sc_nxt;
    }
  }
  acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
  acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);

  __shared__ float sm_red[NWARPS][8];
  if (q == 0) sm_red[warp][j] = acc;
  __syncthreads();
  if (threadIdx.x < 8) {
    const int r = static_cast<int>(threadIdx.x);
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < NWARPS; ++w) tot += sm_red[w][r];
    const int row = mt * 8 + r;
    float* dst = out_segs.ptr(0, row);
    const float val = tot * out_segs.scale_at(row);
    *dst = accumulate ? (*dst + val) : val;
  }
#else
  (void)W_qp; (void)N; (void)nb; (void)Xq; (void)out_segs; (void)accumulate;
#endif
}

// Volta/Turing (sm_70/sm_75) M=1 Zero-Barrier 4-Warp/4-Tile dp4a.u32.s32 GEMV for Large N (> 8192):
//   - 0 __syncthreads(), 0 B SMEM, hoisted shuffles, 2x LDG.128 act->qs -> 96.8% HBM2 on V100 GateUp!
template <int TIER_IDX, typename ActT, typename OutSegT>
__global__ void __launch_bounds__(128) k_vxq2_dp4a_m1_4warp_sm70(
    const uint8_t* __restrict__ W_qp, int N, int nb,
    const ActT* __restrict__ Xq,
    OutSegT out_segs, bool accumulate) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  constexpr int PB = 32 * xq::trellis_tier_spec(TIER_IDX).qtr_bytes;
  constexpr float kCtrF = static_cast<float>(xq::trellis_tier_spec(TIER_IDX).center_u8);
  const int m_tiles = N >> 3;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int mt = static_cast<int>(blockIdx.x) * 4 + warp;
  if (mt >= m_tiles) return;
  const int j = xq::vxq::lane_row(lane);
  const int q = xq::vxq::lane_quadpair(lane);
  const uint8_t* pay_row = W_qp + static_cast<size_t>(mt) * nb * PB;
  const uint16_t* sc_row = reinterpret_cast<const uint16_t*>(W_qp + static_cast<size_t>(m_tiles) * nb * PB)
                         + static_cast<size_t>(mt) * nb * 8;

  float acc = 0.0f;
  if (nb > 0) {
    xq::Tile32SoaRaw w_cur, w_nxt;
    uint16_t sc_cur = 0u, sc_nxt = 0u;
    xq::load_tile32_lane_soa<TIER_IDX, true>(pay_row, lane, w_cur);
    sc_cur = __ldg(sc_row + j);
    for (int b = 0; b < nb; ++b) {
      if (b + 1 < nb) {
        xq::load_tile32_lane_soa<TIER_IDX, true>(pay_row + static_cast<size_t>(b + 1) * PB, lane, w_nxt);
        sc_nxt = __ldg(sc_row + (b + 1) * 8 + j);
      }
      uint32_t qw[8];
      xq::decode_tile32_lane_soa_raw_u8<TIER_IDX>(w_cur, xq::vxq::prev_chain_lane(lane), q == 0, qw);
      const ActT* act = Xq + b;
      const int4* x4 = reinterpret_cast<const int4*>(act->qs);
      const int4 x_lo = __ldg(x4 + q);
      const int4 x_hi = __ldg(x4 + 4 + q);
      int32_t idot = 0;
      asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[0]), "r"(x_lo.x));
      asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[1]), "r"(x_lo.y));
      asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[2]), "r"(x_lo.z));
      asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[3]), "r"(x_lo.w));
      asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[4]), "r"(x_hi.x));
      asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[5]), "r"(x_hi.y));
      asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[6]), "r"(x_hi.z));
      asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[7]), "r"(x_hi.w));
      const float d_xs = xq::f16_to_f32(sc_cur) * __ldg(&act->scale);
      acc = fmaf(static_cast<float>(idot), d_xs, acc);
      if (q == 0) acc = fmaf(-kCtrF * __ldg(&act->sum_a), d_xs, acc);
      w_cur = w_nxt;
      sc_cur = sc_nxt;
    }
  }
  acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
  acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
  if (q == 0) {
    const int row = mt * 8 + j;
    float* dst = out_segs.ptr(0, row);
    const float val = acc * out_segs.scale_at(row);
    *dst = accumulate ? (*dst + val) : val;
  }
#else
  (void)W_qp; (void)N; (void)nb; (void)Xq; (void)out_segs; (void)accumulate;
#endif
}

// Volta sm_70 M=1 Native 0x6000 HFMA2 + 128B-Aligned Separate-Scale + Streaming 36-Reg Cooperative Split-K (0 B Stack!)
template <int TIER_IDX, int NWARPS, typename OutSegT>
__global__ void __launch_bounds__(NWARPS * 32) k_vxq2_f16dot_m1_sm70(
    const uint8_t* __restrict__ W_qp, int N, int nb,
    const __half* __restrict__ X_f16,
    OutSegT out_segs, bool accumulate) {
  constexpr int PB = 32 * xq::trellis_tier_spec(TIER_IDX).qtr_bytes;
  const int m_tiles = N >> 3;
  const int mt = static_cast<int>(blockIdx.x);
  if (mt >= m_tiles) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int j = xq::vxq::lane_row(lane);
  const int q = xq::vxq::lane_quadpair(lane);
  const uint8_t* pay_row = W_qp + static_cast<size_t>(mt) * nb * PB;
  const uint16_t* sc_row = reinterpret_cast<const uint16_t*>(W_qp + static_cast<size_t>(m_tiles) * nb * PB)
                         + static_cast<size_t>(mt) * nb * 8;

  float acc = 0.0f;
  if (warp < nb) {
    xq::Tile32SoaRaw w_cur, w_nxt;
    uint16_t sc_cur = 0u, sc_nxt = 0u;
    xq::load_tile32_lane_soa<TIER_IDX, true>(pay_row + static_cast<size_t>(warp) * PB, lane, w_cur);
    sc_cur = __ldg(sc_row + warp * 8 + j);
    for (int b = warp; b < nb; b += NWARPS) {
      if (b + NWARPS < nb) {
        xq::load_tile32_lane_soa<TIER_IDX, true>(pay_row + static_cast<size_t>(b + NWARPS) * PB, lane, w_nxt);
        sc_nxt = __ldg(sc_row + (b + NWARPS) * 8 + j);
      }
      uint32_t qw[8];
      xq::decode_tile32_lane_soa_raw_u8<TIER_IDX>(w_cur, xq::vxq::prev_chain_lane(lane), q == 0, qw);
      const float d = xq::f16_to_f32(sc_cur);
      const uint4* xb_u4 = reinterpret_cast<const uint4*>(X_f16 + static_cast<size_t>(b) * 128);
      __half2 s0 = __float2half2_rn(0.0f);
      __half2 s1 = __float2half2_rn(0.0f);
#pragma unroll
      for (int grp = 0; grp < 4; ++grp) {
        const uint4 xv = __ldg(xb_u4 + ((grp >= 2) ? (8 + 2 * q + (grp - 2)) : (2 * q + grp)));
        uint32_t a0, a1, a2, a3;
        xq::u8x4_to_half2x2_0x6000<TIER_IDX>(qw[2 * grp + 0], a0, a1);
        xq::u8x4_to_half2x2_0x6000<TIER_IDX>(qw[2 * grp + 1], a2, a3);
        s0 = __hfma2(*reinterpret_cast<const __half2*>(&a0), *reinterpret_cast<const __half2*>(&xv.x), s0);
        s1 = __hfma2(*reinterpret_cast<const __half2*>(&a1), *reinterpret_cast<const __half2*>(&xv.y), s1);
        s0 = __hfma2(*reinterpret_cast<const __half2*>(&a2), *reinterpret_cast<const __half2*>(&xv.z), s0);
        s1 = __hfma2(*reinterpret_cast<const __half2*>(&a3), *reinterpret_cast<const __half2*>(&xv.w), s1);
      }
      const float2 f = __half22float2(__hadd2(s0, s1));
      acc = fmaf(f.x + f.y, 2.0f * d, acc);
      w_cur = w_nxt;
      sc_cur = sc_nxt;
    }
  }
  acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
  acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);

  __shared__ float sm_red[NWARPS][8];
  if (q == 0) sm_red[warp][j] = acc;
  __syncthreads();
  if (threadIdx.x < 8) {
    const int r = static_cast<int>(threadIdx.x);
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < NWARPS; ++w) tot += sm_red[w][r];
    const int row = mt * 8 + r;
    float* dst = out_segs.ptr(0, row);
    const float val = tot * out_segs.scale_at(row);
    *dst = accumulate ? (*dst + val) : val;
  }
}

template <int TIER_IDX, int MAX_M, typename ActT, typename OutSegT>
__global__ void __launch_bounds__(64) k_vxq2_dp4a_gemv(
    const uint8_t* __restrict__ W_qp, int N, int nb,
    const ActT* __restrict__ Xq, int M,
    OutSegT out_segs, bool accumulate) {
  constexpr int PB = 32 * xq::trellis_tier_spec(TIER_IDX).qtr_bytes;
  const int m_tiles = N >> 3;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int mt = static_cast<int>(blockIdx.x) * 2 + warp;
  if (mt >= m_tiles) return;

  const int j = xq::vxq::lane_row(lane);
  const int q = xq::vxq::lane_quadpair(lane);
  const int row = mt * 8 + j;
  const uint8_t* pay_row = W_qp + static_cast<size_t>(mt) * nb * PB;
  const uint16_t* sc_row = reinterpret_cast<const uint16_t*>(W_qp + static_cast<size_t>(m_tiles) * nb * PB)
                         + static_cast<size_t>(mt) * nb * 8;

  if constexpr (MAX_M == 1) {
    float acc0 = 0.0f;
    for (int b = 0; b < nb; ++b) {
      uint32_t qw[8];
      xq::decode_tile32_lane_soa_u8<TIER_IDX, true>(
          pay_row + static_cast<size_t>(b) * PB, lane, xq::vxq::prev_chain_lane(lane), q == 0, qw);
#pragma unroll
      for (int st = 0; st < 8; ++st) qw[st] = xq::u8x4_to_s8x4(TIER_IDX, qw[st]);
      const float d = xq::f16_to_f32(__ldg(sc_row + b * 8 + j));
      const ActT* act = Xq + b;
      int32_t idot = 0;
#pragma unroll
      for (int st = 0; st < 8; ++st) {
        const int idx32 = (st < 4) ? (4 * q + st) : (16 + 4 * q + (st - 4));
        const int32_t xv = __ldg(act->qs + idx32);
        asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[st]), "r"(xv));
      }
      acc0 = fmaf(static_cast<float>(idot), d * __ldg(&act->scale), acc0);
    }
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 4);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 8);
    if (q == 0) {
      float* dst = out_segs.ptr(0, row);
      const float val = acc0 * out_segs.scale_at(row);
      *dst = accumulate ? (*dst + val) : val;
    }
  } else {
  float acc_f[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc_f[m] = 0.0f;

  for (int b = 0; b < nb; ++b) {
    uint32_t qw[8];
    xq::decode_tile32_lane_soa_u8<TIER_IDX, true>(
        pay_row + static_cast<size_t>(b) * PB, lane, xq::vxq::prev_chain_lane(lane), q == 0, qw);
#pragma unroll
    for (int st = 0; st < 8; ++st) qw[st] = xq::u8x4_to_s8x4(TIER_IDX, qw[st]);
    const float d = xq::f16_to_f32(__ldg(sc_row + b * 8 + j));

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        const ActT* act = Xq + static_cast<size_t>(m) * nb + b;
        int32_t idot = 0;
#pragma unroll
        for (int st = 0; st < 8; ++st) {
          const int idx32 = (st < 4) ? (4 * q + st) : (16 + 4 * q + (st - 4));
          const int32_t xv = __ldg(act->qs + idx32);
          asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[st]), "r"(xv));
        }
        acc_f[m] = fmaf(static_cast<float>(idot), d * __ldg(&act->scale), acc_f[m]);
      }
    }
  }
  const float sc = out_segs.scale_at(row);
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      acc_f[m] += __shfl_xor_sync(0xFFFFFFFFu, acc_f[m], 4);
      acc_f[m] += __shfl_xor_sync(0xFFFFFFFFu, acc_f[m], 8);
      if (q == 0) {
        float* dst = out_segs.ptr(m, row);
        const float val = acc_f[m] * sc;
        *dst = accumulate ? (*dst + val) : val;
      }
    }
  }
  }
}

// Volta sm_70 Batched Direct-0x6000 HMMA with Cooperative 4-Block Bank-Conflict-Free SMEM-X Staging (0 B Stack!):
//   - IS_ATXQ == false (VXQ v2.1): native Volta quadpair load `w_lane = lane`, uint4 SMEM-X
//   - IS_ATXQ == true  (ATXQ v2) : zero-shuffle bijective `w_lane = make_adapair_lane(j, q)` + `prev_chain_lane(lane)`, uint2 SMEM-X
//   - NWARPS_K == 1: 4 independent warps/CTA = 32 rows/CTA (0 reduction, 4x X-reuse) for large N (GateUp N=24576!)
//   - NWARPS_K == 2: 2 row-tiles/CTA x 2 split-K warps = 16 rows/CTA (2x occupancy on Wo/Down/QKV, union-shared reduction SMEM!)
template <int TIER_IDX, int NTILES, int NWARPS_K, typename OutSegT, bool IS_ATXQ = false>
__global__ void __launch_bounds__(128) k_vxq2_hmma_sm70(
    const uint8_t* __restrict__ W_qp, int N, int nb,
    const __half* __restrict__ X_f16, int M,
    OutSegT out_segs, bool accumulate) {
  static_assert(NTILES == 1 || NTILES == 2, "NTILES must be 1 or 2 for 0-spill Volta register allocation");
  static_assert(NWARPS_K == 1 || NWARPS_K == 2, "NWARPS_K must be 1 or 2");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  constexpr int PB = 32 * xq::trellis_tier_spec(TIER_IDX).qtr_bytes;
  constexpr int kChunkBlks = 4;
  constexpr int kToksMax = NTILES * 8;
  constexpr int kTokStrideU4 = kChunkBlks * 16 + 1;  // 65 uint4 -> 0 bank conflicts on LDS.128!
  constexpr int kTilesPerCta = 4 / NWARPS_K;

  union SmemUnion {
    uint4 x_u4[kToksMax][kTokStrideU4];              // 8.1 KiB (NTILES=1) or 16.25 KiB (NTILES=2)
    float out_red[kTilesPerCta][NWARPS_K][8][kToksMax];
  };
  __shared__ SmemUnion sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int mt_loc = (NWARPS_K == 1) ? warp : (warp >> 1);
  const int k_grp  = (NWARPS_K == 1) ? 0    : (warp & 1);
  const int m_tiles = N >> 3;
  const int mt = static_cast<int>(blockIdx.x) * kTilesPerCta + mt_loc;
  const bool valid_mt = (mt < m_tiles);

  const int j = xq::vxq::lane_row(lane);
  const int q = xq::vxq::lane_quadpair(lane);
  const int w_lane = IS_ATXQ ? xq::atxq::make_adapair_lane(j, q) : lane;
  const int hi = lane >> 4;
  const int sub4 = lane & 3;
  const int K = nb * 128;
  const uint8_t* pay_row = valid_mt ? (W_qp + static_cast<size_t>(mt) * nb * PB) : W_qp;
  const uint16_t* sc_row = valid_mt
      ? (reinterpret_cast<const uint16_t*>(W_qp + static_cast<size_t>(m_tiles) * nb * PB) + static_cast<size_t>(mt) * nb * 8)
      : nullptr;

  float out_acc[NTILES][8];
#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
    for (int i = 0; i < 8; ++i) out_acc[nt][i] = 0.0f;

  const int base_l = (hi << 4) | (sub4 & 1);
  constexpr int kLoadPasses = (kToksMax * 64) / 128;  // 4 (NTILES=1) or 8 (NTILES=2)

  for (int b0 = 0; b0 < nb; b0 += kChunkBlks) {
    const int chunk_blks = min(kChunkBlks, nb - b0);
    const int valid_u4 = chunk_blks * 16;

#pragma unroll
    for (int st = 0; st < kLoadPasses; ++st) {
      const int idx = st * 128 + tid;
      const int tok = idx >> 6;
      const int ku4 = idx & 63;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (tok < M && ku4 < valid_u4) {
        v = __ldg(reinterpret_cast<const uint4*>(X_f16 + static_cast<size_t>(tok) * K + b0 * 128) + ku4);
      }
      sm.x_u4[tok][ku4] = v;
    }
    __syncthreads();

    if (valid_mt) {
      for (int bl = k_grp; bl < chunk_blks; bl += NWARPS_K) {
        const int b = b0 + bl;
        uint32_t qw[8];
        xq::decode_tile32_lane_soa_u8<TIER_IDX, true>(
            pay_row + static_cast<size_t>(b) * PB, w_lane, xq::vxq::prev_chain_lane(lane), q == 0, qw);
        const float d = xq::f16_to_f32(__ldg(sc_row + b * 8 + j));
        const float s0 = 2.0f * __shfl_sync(0xFFFFFFFFu, d, base_l + 0);
        const float s1 = 2.0f * __shfl_sync(0xFFFFFFFFu, d, base_l + 2);

        float c[NTILES][8];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
          for (int i = 0; i < 8; ++i) c[nt][i] = 0.0f;

#pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
          uint32_t a0, a1, a2, a3;
          xq::u8x4_to_half2x2_0x6000<TIER_IDX>(qw[2 * grp + 0], a0, a1);
          xq::u8x4_to_half2x2_0x6000<TIER_IDX>(qw[2 * grp + 1], a2, a3);
          if constexpr (IS_ATXQ) {
            const int u2_0 = bl * 32 + grp * 8 + q;
            const int u2_1 = u2_0 + 4;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
              const uint2* x_u2 = reinterpret_cast<const uint2*>(sm.x_u4[nt * 8 + j]);
              const uint2 xv0 = x_u2[u2_0];
              const uint2 xv1 = x_u2[u2_1];
              xq_hmma_m8n8k4_f32(c[nt][0], c[nt][1], c[nt][2], c[nt][3], c[nt][4], c[nt][5], c[nt][6], c[nt][7], a0, a1, xv0.x, xv0.y);
              xq_hmma_m8n8k4_f32(c[nt][0], c[nt][1], c[nt][2], c[nt][3], c[nt][4], c[nt][5], c[nt][6], c[nt][7], a2, a3, xv1.x, xv1.y);
            }
          } else {
            const int u4_off = bl * 16 + ((grp >= 2) ? (8 + 2 * q + (grp - 2)) : (2 * q + grp));
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
              const uint4 xv = sm.x_u4[nt * 8 + j][u4_off];
              xq_hmma_m8n8k4_f32(c[nt][0], c[nt][1], c[nt][2], c[nt][3], c[nt][4], c[nt][5], c[nt][6], c[nt][7], a0, a1, xv.x, xv.y);
              xq_hmma_m8n8k4_f32(c[nt][0], c[nt][1], c[nt][2], c[nt][3], c[nt][4], c[nt][5], c[nt][6], c[nt][7], a2, a3, xv.z, xv.w);
            }
          }
        }
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
          out_acc[nt][0] = fmaf(c[nt][0], s0, out_acc[nt][0]);
          out_acc[nt][1] = fmaf(c[nt][1], s0, out_acc[nt][1]);
          out_acc[nt][2] = fmaf(c[nt][2], s1, out_acc[nt][2]);
          out_acc[nt][3] = fmaf(c[nt][3], s1, out_acc[nt][3]);
          out_acc[nt][4] = fmaf(c[nt][4], s0, out_acc[nt][4]);
          out_acc[nt][5] = fmaf(c[nt][5], s0, out_acc[nt][5]);
          out_acc[nt][6] = fmaf(c[nt][6], s1, out_acc[nt][6]);
          out_acc[nt][7] = fmaf(c[nt][7], s1, out_acc[nt][7]);
        }
      }
    }
    __syncthreads();
  }

  const int r_lo_loc = 4 * hi + (sub4 & 1);
  const int r_hi_loc = r_lo_loc + 2;
  const int c_off = (sub4 & 2);

  if constexpr (NWARPS_K == 1) {
    if (!valid_mt) return;
    const int r_lo = mt * 8 + r_lo_loc;
    const int r_hi = mt * 8 + r_hi_loc;
    const float sc_lo = out_segs.scale_at(r_lo);
    const float sc_hi = out_segs.scale_at(r_hi);
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        out_acc[nt][i] += __shfl_xor_sync(0xFFFFFFFFu, out_acc[nt][i], 4);
        out_acc[nt][i] += __shfl_xor_sync(0xFFFFFFFFu, out_acc[nt][i], 8);
      }
      if (q == 0) {
        const int tb = nt * 8 + c_off;
        auto emit = [&](int tok, int r, float v, float sc) {
          if (tok < M) {
            float* dst = out_segs.ptr(tok, r);
            const float val = v * sc;
            *dst = accumulate ? (*dst + val) : val;
          }
        };
        emit(tb + 0, r_lo, out_acc[nt][0], sc_lo);
        emit(tb + 1, r_lo, out_acc[nt][1], sc_lo);
        emit(tb + 0, r_hi, out_acc[nt][2], sc_hi);
        emit(tb + 1, r_hi, out_acc[nt][3], sc_hi);
        emit(tb + 4, r_lo, out_acc[nt][4], sc_lo);
        emit(tb + 5, r_lo, out_acc[nt][5], sc_lo);
        emit(tb + 4, r_hi, out_acc[nt][6], sc_hi);
        emit(tb + 5, r_hi, out_acc[nt][7], sc_hi);
      }
    }
  } else {
    if (valid_mt) {
#pragma unroll
      for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          out_acc[nt][i] += __shfl_xor_sync(0xFFFFFFFFu, out_acc[nt][i], 4);
          out_acc[nt][i] += __shfl_xor_sync(0xFFFFFFFFu, out_acc[nt][i], 8);
        }
        if (q == 0) {
          const int tb = nt * 8 + c_off;
          sm.out_red[mt_loc][k_grp][r_lo_loc][tb + 0] = out_acc[nt][0];
          sm.out_red[mt_loc][k_grp][r_lo_loc][tb + 1] = out_acc[nt][1];
          sm.out_red[mt_loc][k_grp][r_hi_loc][tb + 0] = out_acc[nt][2];
          sm.out_red[mt_loc][k_grp][r_hi_loc][tb + 1] = out_acc[nt][3];
          sm.out_red[mt_loc][k_grp][r_lo_loc][tb + 4] = out_acc[nt][4];
          sm.out_red[mt_loc][k_grp][r_lo_loc][tb + 5] = out_acc[nt][5];
          sm.out_red[mt_loc][k_grp][r_hi_loc][tb + 4] = out_acc[nt][6];
          sm.out_red[mt_loc][k_grp][r_hi_loc][tb + 5] = out_acc[nt][7];
        }
      }
    }
    __syncthreads();
    constexpr int TOTAL_OUT = kTilesPerCta * 8 * kToksMax;
    for (int idx = tid; idx < TOTAL_OUT; idx += 128) {
      const int tok = idx & (kToksMax - 1);
      const int r_all = idx >> (NTILES == 1 ? 3 : 4);
      const int m_loc = r_all >> 3;
      const int r_loc = r_all & 7;
      const int g_mt = static_cast<int>(blockIdx.x) * kTilesPerCta + m_loc;
      if (g_mt < m_tiles && tok < M) {
        const float tot = sm.out_red[m_loc][0][r_loc][tok] + sm.out_red[m_loc][1][r_loc][tok];
        const int row = g_mt * 8 + r_loc;
        float* dst = out_segs.ptr(tok, row);
        const float val = tot * out_segs.scale_at(row);
        *dst = accumulate ? (*dst + val) : val;
      }
    }
  }
#else
  (void)W_qp; (void)N; (void)nb; (void)X_f16; (void)M; (void)out_segs; (void)accumulate;
#endif
}

template <int TIER_IDX>
__global__ void __launch_bounds__(256) k_unpack_vxq2_strip_f16(
    const uint8_t* __restrict__ W_qp, int N_total, int r_start, int n_strip, int K,
    __half* __restrict__ dst_f16) {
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
    const float d = xq::f16_to_f32(__ldg(sc_plane + (static_cast<size_t>(mt_g) * nb + b) * 8 + j));
    const __half2 sc2 = __float2half2_rn(2.0f * d);
    uint32_t o[16];
#pragma unroll
    for (int st = 0; st < 8; ++st) {
      uint32_t h_lo, h_hi;
      xq::u8x4_to_half2x2_0x6000<TIER_IDX>(qw[st], h_lo, h_hi);
      const __half2 v0 = __hmul2(*reinterpret_cast<const __half2*>(&h_lo), sc2);
      const __half2 v1 = __hmul2(*reinterpret_cast<const __half2*>(&h_hi), sc2);
      o[2 * st + 0] = *reinterpret_cast<const uint32_t*>(&v0);
      o[2 * st + 1] = *reinterpret_cast<const uint32_t*>(&v1);
    }
    uint4* row_u4 = reinterpret_cast<uint4*>(dst_f16 + static_cast<size_t>(mt_loc * 8 + j) * K + b * 128);
    row_u4[2 * q + 0]     = make_uint4(o[0],  o[1],  o[2],  o[3]);
    row_u4[2 * q + 1]     = make_uint4(o[4],  o[5],  o[6],  o[7]);
    row_u4[8 + 2 * q + 0] = make_uint4(o[8],  o[9],  o[10], o[11]);
    row_u4[8 + 2 * q + 1] = make_uint4(o[12], o[13], o[14], o[15]);
  }
}

// ============================================================================================================
// 2. ATXQ v2 Kernels (IDs 96..108, 128B-Aligned Separate-Scale AdaPair-S8, Blk128F16, R_128)
// ============================================================================================================

template <int TIER_IDX, typename OutSegT>
__global__ void __launch_bounds__(128) k_atxq_exact_fp32_gemv(
    const uint8_t* __restrict__ W, int N, int K,
    const float* __restrict__ x_rot, int M,
    OutSegT out_segs, bool accumulate, bool is_aligned) {
  constexpr int BB = xq::atxq::block_bytes_128(TIER_IDX, xq::ScaleMode::Blk128F16);
  constexpr int PB = 32 * xq::trellis_tier_spec(TIER_IDX).qtr_bytes;
  constexpr float CTR = static_cast<float>(xq::trellis_tier_spec(TIER_IDX).center_u8);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int nb = K >> 7;
  const int m_tiles = N >> 3;

  if (is_aligned) {
    const int mt = static_cast<int>(blockIdx.x) * 4 + warp;
    if (mt < m_tiles) {
      const int j = xq::atxq::adapair_row(lane);
      const int q = xq::atxq::adapair_slice(lane);
      const int row = mt * 8 + j;
      const uint8_t* pay_row = W + static_cast<size_t>(mt) * nb * PB;
      const uint16_t* sc_row = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(m_tiles) * nb * PB)
                             + static_cast<size_t>(mt) * nb * 8;
      for (int m = 0; m < M; ++m) {
        const float* xr = x_rot + static_cast<size_t>(m) * K;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
          uint32_t qw[8];
          xq::decode_tile32_lane_soa_u8<TIER_IDX, false>(
              pay_row + static_cast<size_t>(b) * PB, lane, xq::atxq::prev_chain_lane(lane), q == 0, qw);
          const float d = xq::f16_to_f32(__ldg(sc_row + b * 8 + j));
          float bsum = 0.0f;
#pragma unroll
          for (int st = 0; st < 8; ++st) {
            const int col = b * 128 + xq::atxq::adapair_step_col128(q, st);
            const uint32_t u = qw[st];
            bsum = fmaf(static_cast<float>(u & 0xFFu) - CTR, xr[col + 0], bsum);
            bsum = fmaf(static_cast<float>((u >> 8) & 0xFFu) - CTR, xr[col + 1], bsum);
            bsum = fmaf(static_cast<float>((u >> 16) & 0xFFu) - CTR, xr[col + 2], bsum);
            bsum = fmaf(static_cast<float>((u >> 24) & 0xFFu) - CTR, xr[col + 3], bsum);
          }
          acc = fmaf(bsum, d, acc);
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        if (q == 0) {
          float* dst = out_segs.ptr(m, row);
          const float val = acc * out_segs.scale_at(row);
          *dst = accumulate ? (*dst + val) : val;
        }
      }
      return;
    }
    const int tail_idx = static_cast<int>(blockIdx.x) * 4 + warp - m_tiles;
    const int row = m_tiles * 8 + tail_idx;
    if (row >= N || lane != 0) return;
    const uint8_t* tail_base = W + static_cast<size_t>(m_tiles) * nb * (PB + 16);
    const uint8_t* row_ptr = tail_base + static_cast<size_t>(tail_idx) * nb * BB;
    float wblk[128];
    for (int m = 0; m < M; ++m) {
      const float* xr = x_rot + static_cast<size_t>(m) * K;
      float acc = 0.0f;
      for (int b = 0; b < nb; ++b) {
        xq::atxq::decode_block128_rot(TIER_IDX, row_ptr + static_cast<size_t>(b) * BB, xq::ScaleMode::Blk128F16, 1.0f, wblk);
        for (int k = 0; k < 128; ++k) acc = fmaf(wblk[k], xr[b * 128 + k], acc);
      }
      float* dst = out_segs.ptr(m, row);
      const float val = acc * out_segs.scale_at(row);
      *dst = accumulate ? (*dst + val) : val;
    }
    return;
  }

  const int row = static_cast<int>(blockIdx.x) * 4 + warp;
  if (row >= N || lane != 0) return;
  const uint8_t* row_ptr = W + static_cast<size_t>(row) * nb * BB;
  float wblk[128];
  for (int m = 0; m < M; ++m) {
    const float* xr = x_rot + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
      xq::atxq::decode_block128_rot(TIER_IDX, row_ptr + static_cast<size_t>(b) * BB, xq::ScaleMode::Blk128F16, 1.0f, wblk);
      for (int k = 0; k < 128; ++k) acc = fmaf(wblk[k], xr[b * 128 + k], acc);
    }
    float* dst = out_segs.ptr(m, row);
    const float val = acc * out_segs.scale_at(row);
    *dst = accumulate ? (*dst + val) : val;
  }
}

// ATXQ v2 M=2..32 Single-Weight-Read Batched dp4a GEMM for sm_70 (0 B FP16 scratch write, 1x weight read for M<=16!)
template <int TIER_IDX, int BM_TOK, typename ActT, typename OutSegT>
__global__ void __launch_bounds__(128) k_atxq_dp4a_batch_sm70(
    const uint8_t* __restrict__ W_aligned, int N, int nb,
    const ActT* __restrict__ Xq, int M,
    OutSegT out_segs, bool accumulate) {
  constexpr int PB = 32 * xq::trellis_tier_spec(TIER_IDX).qtr_bytes;
  const int m_tiles = N >> 3;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int mt = static_cast<int>(blockIdx.x) * 4 + warp;
  const int tok_base = static_cast<int>(blockIdx.y) * BM_TOK;
  const bool valid_m = (mt < m_tiles);

  const int j = xq::atxq::adapair_row(lane);
  const int q = xq::atxq::adapair_slice(lane);
  const int row = mt * 8 + j;
  const uint8_t* pay_row = valid_m ? (W_aligned + static_cast<size_t>(mt) * nb * PB) : W_aligned;
  const uint16_t* sc_row = valid_m
      ? (reinterpret_cast<const uint16_t*>(W_aligned + static_cast<size_t>(m_tiles) * nb * PB) + static_cast<size_t>(mt) * nb * 8)
      : nullptr;

  __shared__ int32_t sm_xq[BM_TOK][32];
  __shared__ float sm_xsc[BM_TOK];

  float acc[BM_TOK];
#pragma unroll
  for (int t = 0; t < BM_TOK; ++t) acc[t] = 0.0f;

  for (int b = 0; b < nb; ++b) {
    constexpr int TOT_U4 = BM_TOK * 8;
#pragma unroll
    for (int idx = tid; idx < TOT_U4; idx += 128) {
      const int lt = idx >> 3;
      const int v4 = idx & 7;
      const int gt = tok_base + lt;
      int4 v = make_int4(0, 0, 0, 0);
      if (gt < M) {
        const ActT* act = Xq + static_cast<size_t>(gt) * nb + b;
        v = __ldg(reinterpret_cast<const int4*>(act->qs) + v4);
        if (v4 == 0) sm_xsc[lt] = __ldg(&act->scale);
      } else if (v4 == 0) {
        sm_xsc[lt] = 0.0f;
      }
      reinterpret_cast<int4*>(sm_xq[lt])[v4] = v;
    }
    __syncthreads();

    if (valid_m) {
      uint32_t qw[8];
      xq::decode_tile32_lane_soa_u8<TIER_IDX, true>(
          pay_row + static_cast<size_t>(b) * PB, lane, xq::atxq::prev_chain_lane(lane), q == 0, qw);
#pragma unroll
      for (int st = 0; st < 8; ++st) qw[st] = xq::u8x4_to_s8x4(TIER_IDX, qw[st]);
      const float d = xq::f16_to_f32(__ldg(sc_row + b * 8 + j));

#pragma unroll
      for (int t = 0; t < BM_TOK; ++t) {
        int32_t idot = 0;
#pragma unroll
        for (int st = 0; st < 8; ++st) {
          const int idx32 = ((st >> 1) << 3) + ((st & 1) << 2) + q;
          asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[st]), "r"(sm_xq[t][idx32]));
        }
        acc[t] = fmaf(static_cast<float>(idot), d * sm_xsc[t], acc[t]);
      }
    }
    __syncthreads();
  }

  if (valid_m) {
    const float sc = out_segs.scale_at(row);
#pragma unroll
    for (int t = 0; t < BM_TOK; ++t) {
      acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], 1);
      acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], 2);
      if (q == 0) {
        const int gt = tok_base + t;
        if (gt < M) {
          float* dst = out_segs.ptr(gt, row);
          const float val = acc[t] * sc;
          *dst = accumulate ? (*dst + val) : val;
        }
      }
    }
  }
}

// ATXQ v2 M=1 Cooperative Split-K dp4a.u32.s32 GEMV (0 u8->s8 ops, 0 shuffles inside K-loop, 0 B Stack!)
template <int TIER_IDX, int NWARPS, typename ActT, typename OutSegT>
__global__ void __launch_bounds__(NWARPS * 32) k_atxq_dp4a_m1_splitk(
    const uint8_t* __restrict__ W_aligned, int N, int nb,
    const ActT* __restrict__ Xq,
    OutSegT out_segs, bool accumulate) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  constexpr int PB = 32 * xq::trellis_tier_spec(TIER_IDX).qtr_bytes;
  constexpr float kCtrF = static_cast<float>(xq::trellis_tier_spec(TIER_IDX).center_u8);
  const int m_tiles = N >> 3;
  const int mt = static_cast<int>(blockIdx.x);
  if (mt >= m_tiles) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int j = xq::atxq::adapair_row(lane);
  const int q = xq::atxq::adapair_slice(lane);
  const uint8_t* pay_row = W_aligned + static_cast<size_t>(mt) * nb * PB;
  const uint16_t* sc_row = reinterpret_cast<const uint16_t*>(W_aligned + static_cast<size_t>(m_tiles) * nb * PB)
                         + static_cast<size_t>(mt) * nb * 8;

  float acc0 = 0.0f;
  if (warp < nb) {
    xq::Tile32SoaRaw w_cur, w_nxt;
    uint16_t sc_cur = 0u, sc_nxt = 0u;
    xq::load_tile32_lane_soa<TIER_IDX, true>(pay_row + static_cast<size_t>(warp) * PB, lane, w_cur);
    sc_cur = __ldg(sc_row + warp * 8 + j);
    for (int b = warp; b < nb; b += NWARPS) {
      if (b + NWARPS < nb) {
        xq::load_tile32_lane_soa<TIER_IDX, true>(pay_row + static_cast<size_t>(b + NWARPS) * PB, lane, w_nxt);
        sc_nxt = __ldg(sc_row + (b + NWARPS) * 8 + j);
      }
      uint32_t qw[8];
      xq::decode_tile32_lane_soa_raw_u8<TIER_IDX>(w_cur, xq::atxq::prev_chain_lane(lane), q == 0, qw);
      const ActT* act = Xq + b;
      int32_t idot = 0;
#pragma unroll
      for (int st = 0; st < 8; ++st) {
        const int idx32 = ((st >> 1) << 3) + ((st & 1) << 2) + q;
        const int32_t xv = __ldg(act->qs + idx32);
        asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[st]), "r"(xv));
      }
      const float d_xs = xq::f16_to_f32(sc_cur) * __ldg(&act->scale);
      acc0 = fmaf(static_cast<float>(idot), d_xs, acc0);
      if (q == 0) acc0 = fmaf(-kCtrF * __ldg(&act->sum_a), d_xs, acc0);
      w_cur = w_nxt;
      sc_cur = sc_nxt;
    }
  }
  acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
  acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);

  __shared__ float sm_red[NWARPS][8];
  if (q == 0) sm_red[warp][j] = acc0;
  __syncthreads();
  if (threadIdx.x < 8) {
    const int r = static_cast<int>(threadIdx.x);
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < NWARPS; ++w) tot += sm_red[w][r];
    const int row = mt * 8 + r;
    float* dst = out_segs.ptr(0, row);
    const float val = tot * out_segs.scale_at(row);
    *dst = accumulate ? (*dst + val) : val;
  }
#else
  (void)W_aligned; (void)N; (void)nb; (void)Xq; (void)out_segs; (void)accumulate;
#endif
}

// ATXQ v2 M=1 Zero-Barrier 4-Warp/4-Tile dp4a.u32.s32 GEMV for Large N (> 8192):
//   - 0 __syncthreads(), 0 B SMEM, 0 u8->s8 ops, hoisted shuffles -> saturates GDDR6/HBM on GateUp & LMHead!
template <int TIER_IDX, typename ActT, typename OutSegT>
__global__ void __launch_bounds__(128) k_atxq_dp4a_m1_4warp(
    const uint8_t* __restrict__ W_aligned, int N, int nb,
    const ActT* __restrict__ Xq,
    OutSegT out_segs, bool accumulate) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  constexpr int PB = 32 * xq::trellis_tier_spec(TIER_IDX).qtr_bytes;
  constexpr float kCtrF = static_cast<float>(xq::trellis_tier_spec(TIER_IDX).center_u8);
  const int m_tiles = N >> 3;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int mt = static_cast<int>(blockIdx.x) * 4 + warp;
  if (mt >= m_tiles) return;
  const int j = xq::atxq::adapair_row(lane);
  const int q = xq::atxq::adapair_slice(lane);
  const uint8_t* pay_row = W_aligned + static_cast<size_t>(mt) * nb * PB;
  const uint16_t* sc_row = reinterpret_cast<const uint16_t*>(W_aligned + static_cast<size_t>(m_tiles) * nb * PB)
                         + static_cast<size_t>(mt) * nb * 8;

  float acc0 = 0.0f;
  if (nb > 0) {
    xq::Tile32SoaRaw w_cur, w_nxt;
    uint16_t sc_cur = 0u, sc_nxt = 0u;
    xq::load_tile32_lane_soa<TIER_IDX, true>(pay_row, lane, w_cur);
    sc_cur = __ldg(sc_row + j);
    for (int b = 0; b < nb; ++b) {
      if (b + 1 < nb) {
        xq::load_tile32_lane_soa<TIER_IDX, true>(pay_row + static_cast<size_t>(b + 1) * PB, lane, w_nxt);
        sc_nxt = __ldg(sc_row + (b + 1) * 8 + j);
      }
      uint32_t qw[8];
      xq::decode_tile32_lane_soa_raw_u8<TIER_IDX>(w_cur, xq::atxq::prev_chain_lane(lane), q == 0, qw);
      const ActT* act = Xq + b;
      int32_t idot = 0;
#pragma unroll
      for (int st = 0; st < 8; ++st) {
        const int idx32 = ((st >> 1) << 3) + ((st & 1) << 2) + q;
        const int32_t xv = __ldg(act->qs + idx32);
        asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[st]), "r"(xv));
      }
      const float d_xs = xq::f16_to_f32(sc_cur) * __ldg(&act->scale);
      acc0 = fmaf(static_cast<float>(idot), d_xs, acc0);
      if (q == 0) acc0 = fmaf(-kCtrF * __ldg(&act->sum_a), d_xs, acc0);
      w_cur = w_nxt;
      sc_cur = sc_nxt;
    }
  }
  acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
  acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
  if (q == 0) {
    const int row = mt * 8 + j;
    float* dst = out_segs.ptr(0, row);
    const float val = acc0 * out_segs.scale_at(row);
    *dst = accumulate ? (*dst + val) : val;
  }
#else
  (void)W_aligned; (void)N; (void)nb; (void)Xq; (void)out_segs; (void)accumulate;
#endif
}

template <int TIER_IDX, int MAX_M, typename ActT, typename OutSegT>
__global__ void __launch_bounds__(64) k_atxq_dp4a_gemv(
    const uint8_t* __restrict__ W_aligned, int N, int nb,
    const ActT* __restrict__ Xq, int M,
    OutSegT out_segs, bool accumulate) {
  constexpr int PB = 32 * xq::trellis_tier_spec(TIER_IDX).qtr_bytes;
  const int m_tiles = N >> 3;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int mt = static_cast<int>(blockIdx.x) * 2 + warp;
  if (mt >= m_tiles) return;

  const int j = xq::atxq::adapair_row(lane);
  const int q = xq::atxq::adapair_slice(lane);
  const int row = mt * 8 + j;
  const uint8_t* pay_row = W_aligned + static_cast<size_t>(mt) * nb * PB;
  const uint16_t* sc_row = reinterpret_cast<const uint16_t*>(W_aligned + static_cast<size_t>(m_tiles) * nb * PB)
                         + static_cast<size_t>(mt) * nb * 8;

  if constexpr (MAX_M == 1) {
    float acc0 = 0.0f;
    for (int b = 0; b < nb; ++b) {
      uint32_t qw[8];
      xq::decode_tile32_lane_soa_u8<TIER_IDX, true>(
          pay_row + static_cast<size_t>(b) * PB, lane, xq::atxq::prev_chain_lane(lane), q == 0, qw);
#pragma unroll
      for (int st = 0; st < 8; ++st) qw[st] = xq::u8x4_to_s8x4(TIER_IDX, qw[st]);
      const float d = xq::f16_to_f32(__ldg(sc_row + b * 8 + j));
      const ActT* act = Xq + b;
      int32_t idot = 0;
#pragma unroll
      for (int st = 0; st < 8; ++st) {
        const int idx32 = ((st >> 1) << 3) + ((st & 1) << 2) + q;
        const int32_t xv = __ldg(act->qs + idx32);
        asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[st]), "r"(xv));
      }
      acc0 = fmaf(static_cast<float>(idot), d * __ldg(&act->scale), acc0);
    }
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    if (q == 0) {
      float* dst = out_segs.ptr(0, row);
      const float val = acc0 * out_segs.scale_at(row);
      *dst = accumulate ? (*dst + val) : val;
    }
  } else {
  float acc_f[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc_f[m] = 0.0f;

  for (int b = 0; b < nb; ++b) {
    uint32_t qw[8];
    xq::decode_tile32_lane_soa_u8<TIER_IDX, true>(
        pay_row + static_cast<size_t>(b) * PB, lane, xq::atxq::prev_chain_lane(lane), q == 0, qw);
#pragma unroll
    for (int st = 0; st < 8; ++st) qw[st] = xq::u8x4_to_s8x4(TIER_IDX, qw[st]);
    const float d = xq::f16_to_f32(__ldg(sc_row + b * 8 + j));

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        const ActT* act = Xq + static_cast<size_t>(m) * nb + b;
        int32_t idot = 0;
#pragma unroll
        for (int st = 0; st < 8; ++st) {
          const int idx32 = ((st >> 1) << 3) + ((st & 1) << 2) + q;
          const int32_t xv = __ldg(act->qs + idx32);
          asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(idot) : "r"(qw[st]), "r"(xv));
        }
        acc_f[m] = fmaf(static_cast<float>(idot), d * __ldg(&act->scale), acc_f[m]);
      }
    }
  }
  const float sc = out_segs.scale_at(row);
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      acc_f[m] += __shfl_xor_sync(0xFFFFFFFFu, acc_f[m], 1);
      acc_f[m] += __shfl_xor_sync(0xFFFFFFFFu, acc_f[m], 2);
      if (q == 0) {
        float* dst = out_segs.ptr(m, row);
        const float val = acc_f[m] * sc;
        *dst = accumulate ? (*dst + val) : val;
      }
    }
  }
  }
}

// Roofline-Optimized Turing/Ampere/Ada/Hopper/Blackwell (`sm_75..sm_120a`) Direct INT8 IMMA ATXQ v2 / VXQ v2.1 Kernel:
//   - 0 B Weight SMEM, 0 xsum, 0 redundant weight decoding (`WARPS_N == 1`, every warp owns distinct 16 output rows!)
//   - `IS_VXQ=false` (`ATXQ`): `cp.async.ca.shared.global` double-buffered XOR-swizzled `X` on `sm_80+` + `ldmatrix` + `m16n8k32`
//   - `IS_VXQ=true`  (`VXQ`) : ZERO-SHUFFLE bijective `make_lane(g_id, t_id)` load + 2-stage `cp.async.ca.4`
//                              0-bank-conflict 4x4 K-word transpose into SMEM `X` on `sm_80+` (0.00 bit-exact!)
//   - `sm_75` : single-buffered synchronous `uint4` XOR-swizzled `X` (<=8.5 KiB SMEM -> 6-7 CTAs/SM in 64 KiB!) + `ldmatrix` + 4x `m8n8k16`
//   - `WARPS_K == 1`: 64 rows/CTA (`64x64` Prefill w/ L2 Tile Swizzle GROUP_M=4)
//   - `WARPS_K == 2` (`NT_W <= 2`, `M <= 16`): 32 rows/CTA x 2 split-K warps (2x CTAs on Wo/Down/QKV, 0 global atomics!)
//   - `WARPS_K == 4` (`NT_W <= 2`, `M <= 16`, high-SM): 16 rows/CTA x 4 split-K warps (4x CTAs on A100/H100, 0 global atomics!)
template <int TIER_IDX, int NT_W, int WARPS_K, typename ActT, typename OutSegT, bool IS_VXQ = false>
__global__ void __launch_bounds__(128, (NT_W <= 2 ? 5 : 3)) k_atxq_imma_gemm(
    const uint8_t* __restrict__ W_aligned, int N, int nb,
    const ActT* __restrict__ Xq, int M,
    OutSegT out_segs, bool accumulate) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  static_assert(WARPS_K == 1 || ((WARPS_K == 2 || WARPS_K == 4) && NT_W <= 2),
                "WARPS_K=2/4 only supported for NT_W<=2");
  constexpr bool kHasCpAsync = (__CUDA_ARCH__ >= 800);
  constexpr int kXStages = kHasCpAsync ? 2 : 1;
  constexpr int PB = 32 * xq::trellis_tier_spec(TIER_IDX).qtr_bytes;
  constexpr int N_CTA = 8 * NT_W;
  constexpr int WARPS_M = 4 / WARPS_K;
  constexpr int M_CTA = WARPS_M * 16;

  static constexpr int kEpiW = (WARPS_K == 1 && NT_W >= 4) ? 4 : 1;
  static constexpr int kEpiT = (WARPS_K == 1 && NT_W >= 4) ? 16 : 1;
  union SmemUnion {
    struct {
      alignas(16) int8_t x[kXStages][WARPS_K][N_CTA][128];
      float xsc[kXStages][WARPS_K][N_CTA];
    } kloop;
    float red[WARPS_M][WARPS_K][16][N_CTA];
    alignas(16) float epi[kEpiW][kEpiT][16];
  };
  __shared__ SmemUnion sm;
  [[maybe_unused]] constexpr uint32_t kStageXBytes = static_cast<uint32_t>(sizeof(sm.kloop.x[0]));
  [[maybe_unused]] constexpr uint32_t kKGrpXBytes = static_cast<uint32_t>(sizeof(sm.kloop.x[0][0]));

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = (WARPS_K == 1) ? warp : ((WARPS_K == 2) ? (warp >> 1) : 0);
  const int k_grp = (WARPS_K == 1) ? 0 : ((WARPS_K == 2) ? (warp & 1) : warp);

  int tile_m = static_cast<int>(blockIdx.x);
  int tile_n = static_cast<int>(blockIdx.y);
  if constexpr (WARPS_K == 1 && NT_W == 8) {
    // L2 Tile Swizzle (`GROUP_M = 4`): hold 4 M-tiles x 64-tok X resident in L2 (2.25..96 MiB)!
    const int grid_m = static_cast<int>(gridDim.x);
    const int grid_n = static_cast<int>(gridDim.y);
    constexpr int kGrpM = 4;
    const int bid = tile_n * grid_m + tile_m;
    const int blk_per_grp = kGrpM * grid_n;
    const int grp_id = bid / blk_per_grp;
    const int first_m = grp_id * kGrpM;
    const int grp_m = min(kGrpM, grid_m - first_m);
    const int in_grp = bid - grp_id * blk_per_grp;
    tile_m = first_m + (in_grp % grp_m);
    tile_n = in_grp / grp_m;
  }

  const int m_tiles = N >> 3;
  const int mt0 = (tile_m * WARPS_M + wm) * 2;
  const int n_cta_base = tile_n * N_CTA;
  if (tile_m * M_CTA >= N || n_cta_base >= M) return;
  const int mc = min(N_CTA, M - n_cta_base);
  const bool valid_m = (mt0 + 1 < m_tiles);

  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int w_lane = IS_VXQ ? xq::vxq::make_lane(g_id, t_id) : lane;
  [[maybe_unused]] const int b4_r_off = ((lane >> 4) << 3) | (lane & 7);
  [[maybe_unused]] const int b4_k16 = (lane >> 3) & 1;
  [[maybe_unused]] const int b2_r_off = lane & 7;
  [[maybe_unused]] const int b2_k16 = (lane >> 3) & 1;

  // Hoist minimal SMEM stage-0 addresses (0 B Stack Spill across sm_75..sm_90a!):
  //   - ATXQ + cp.async: hoisted uint4 copy pointers + XOR-swizzled SMEM addrs (16B `cp.async.ca.16`)
  //   - VXQ  + cp.async: 2 hoisted SMEM base addrs (even/odd pass) + warp-coalesced 128B-line 4B `cp.async.ca.4`
  //   - sm_75 (!kHasCpAsync): inline address computation (eliminates 12 live array regs across K-loop -> 0 B spill!)
  constexpr int kCopyPasses = (N_CTA + 15) / 16;  // 1 (N=8,16), 2 (N=32), 4 (N=64)
  [[maybe_unused]] const int copy_tok0 = tid >> 3;  // 0..15
  [[maybe_unused]] const int copy_c16 = tid & 7;    // 0..7
  constexpr int kAtqArrN = (kHasCpAsync && !IS_VXQ) ? kCopyPasses : 1;
  [[maybe_unused]] uint32_t dst_x0[kAtqArrN] = {};
  [[maybe_unused]] const ActT* xq_copy_ptr[kAtqArrN] = {};
  [[maybe_unused]] int copy_bytes[kAtqArrN] = {};
  if constexpr (kHasCpAsync && !IS_VXQ) {
#pragma unroll
    for (int u = 0; u < kCopyPasses; ++u) {
      const int tok = copy_tok0 + u * 16;
      const bool ok = (tok < mc);
      const int c16_swz = copy_c16 ^ (tok & 7);
      dst_x0[u] = (tok < N_CTA)
          ? static_cast<uint32_t>(__cvta_generic_to_shared(&sm.kloop.x[0][0][tok][c16_swz << 4]))
          : 0u;
      xq_copy_ptr[u] = ok ? (Xq + static_cast<size_t>(n_cta_base + tok) * nb) : Xq;
      copy_bytes[u] = ok ? 16 : 0;
    }
  }
  [[maybe_unused]] uint32_t vxq_swz_even = 0u;
  [[maybe_unused]] uint32_t vxq_swz_odd = 0u;
  if constexpr (kHasCpAsync && IS_VXQ) {
    // Bijective 4x4 K-word transpose `c32 = (half<<4)|(q<<2)|s -> c16_slot = (half*4 + s) ^ (tok&7), word = q`:
    //   all 32 lanes of warp `w` read 1 coalesced 128B line (`qs[0..31]`) of token `tok = w + u*4`
    //   and write 32 distinct SMEM banks (0 bank conflicts!) asynchronously via `cp.async.ca.4`!
    const uint32_t base_smem = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.kloop.x[0][0][0][0]));
    const int vxq_c16 = ((lane >> 4) << 2) | (lane & 3);
    const uint32_t q_bytes = static_cast<uint32_t>(lane & 12);
    const uint32_t warp_off = static_cast<uint32_t>(warp << 7);
    vxq_swz_even = base_smem + warp_off + static_cast<uint32_t>((vxq_c16 ^ warp) << 4) + q_bytes;
    vxq_swz_odd  = base_smem + warp_off + static_cast<uint32_t>((vxq_c16 ^ (warp | 4)) << 4) + q_bytes;
  }
  const bool do_meta = (tid < N_CTA);
  const bool meta_valid = do_meta && (tid < mc);
  const ActT* xq_meta_ptr = meta_valid ? (Xq + static_cast<size_t>(n_cta_base + tid) * nb) : nullptr;

  auto issue_x = [&](int st, int b0) {
    if constexpr (!IS_VXQ && kHasCpAsync) {
      const uint32_t st_off = st ? kStageXBytes : 0u;
#pragma unroll
      for (int kk = 0; kk < WARPS_K; ++kk) {
        const int b_idx = b0 + kk;
        const bool b_ok = (b_idx < nb);
        const uint32_t kk_off = static_cast<uint32_t>(kk) * kKGrpXBytes;
#pragma unroll
        for (int u = 0; u < kCopyPasses; ++u) {
          const int tok = copy_tok0 + u * 16;
          if (tok < N_CTA) {
            const int cb = b_ok ? copy_bytes[u] : 0;
            const uint4* sp = reinterpret_cast<const uint4*>((xq_copy_ptr[u] + (cb ? b_idx : 0))->qs) + copy_c16;
            xq_cp_async_ca_16(dst_x0[u] + st_off + kk_off, sp, cb);
          }
        }
        if (do_meta) {
          sm.kloop.xsc[st][kk][tid] = (meta_valid && b_ok) ? __ldg(&(xq_meta_ptr + b_idx)->scale) : 0.0f;
        }
      }
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    } else if constexpr (IS_VXQ && kHasCpAsync) {
      constexpr int kVxqCopyPasses = (N_CTA + 3) / 4;  // 2 (N=8), 4 (N=16), 8 (N=32), 16 (N=64)
      const uint32_t st_off = st ? kStageXBytes : 0u;
      const size_t row_bytes = static_cast<size_t>(nb) * sizeof(ActT);
      const size_t step4_bytes = row_bytes << 2;
      const uintptr_t base_addr = reinterpret_cast<uintptr_t>(&Xq->qs[lane]) +
                                  static_cast<size_t>(n_cta_base + warp) * row_bytes;
#pragma unroll
      for (int kk = 0; kk < WARPS_K; ++kk) {
        const int b_idx = b0 + kk;
        const bool b_ok = (b_idx < nb);
        const uint32_t kk_off = static_cast<uint32_t>(kk) * kKGrpXBytes;
        const uint32_t sm_even = vxq_swz_even + st_off + kk_off;
        const uint32_t sm_odd  = vxq_swz_odd  + st_off + kk_off;
        uintptr_t cur_addr = base_addr + static_cast<size_t>(b_idx) * sizeof(ActT);
#pragma unroll
        for (int u = 0; u < kVxqCopyPasses; ++u) {
          const int tok = warp + u * 4;
          const bool ok = b_ok && (tok < mc);
          const int cb = ok ? 4 : 0;
          const void* sp = ok ? reinterpret_cast<const void*>(cur_addr) : static_cast<const void*>(&Xq->qs[0]);
          const uint32_t sm_dst = ((u & 1) ? sm_odd : sm_even) + static_cast<uint32_t>(u * 512);
          xq_cp_async_ca_4(sm_dst, sp, cb);
          cur_addr += step4_bytes;
        }
        if (do_meta) {
          sm.kloop.xsc[st][kk][tid] = (meta_valid && b_ok) ? __ldg(&(xq_meta_ptr + b_idx)->scale) : 0.0f;
        }
      }
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    } else {
      (void)st;
      const size_t nb_sz = static_cast<size_t>(nb);
      const size_t step16_nb = nb_sz << 4;
      const size_t base_row_off = static_cast<size_t>(n_cta_base + copy_tok0) * nb_sz;
#pragma unroll
      for (int kk = 0; kk < WARPS_K; ++kk) {
        const int b_idx = b0 + kk;
        const bool b_ok = (b_idx < nb);
        size_t elem_off = base_row_off + static_cast<size_t>(b_idx);
#pragma unroll
        for (int u = 0; u < kCopyPasses; ++u) {
          const int tok = copy_tok0 + u * 16;
          if (tok < N_CTA) {
            const bool valid_x = b_ok && (tok < mc);
            const uint4 v = valid_x
                ? __ldg(reinterpret_cast<const uint4*>((Xq + elem_off)->qs) + copy_c16)
                : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (IS_VXQ) {
              const int half = copy_c16 >> 2;
              const int q = copy_c16 & 3;
              uint32_t* row_u32 = reinterpret_cast<uint32_t*>(&sm.kloop.x[0][kk][tok][0]);
              const int t_swz = tok & 7;
              row_u32[(((half * 4 + 0) ^ t_swz) << 2) + q] = v.x;
              row_u32[(((half * 4 + 1) ^ t_swz) << 2) + q] = v.y;
              row_u32[(((half * 4 + 2) ^ t_swz) << 2) + q] = v.z;
              row_u32[(((half * 4 + 3) ^ t_swz) << 2) + q] = v.w;
            } else {
              const int c16_swz = copy_c16 ^ (tok & 7);
              *reinterpret_cast<uint4*>(&sm.kloop.x[0][kk][tok][c16_swz << 4]) = v;
            }
          }
          elem_off += step16_nb;
        }
        if (do_meta) {
          sm.kloop.xsc[0][kk][tid] = (meta_valid && b_ok) ? __ldg(&(xq_meta_ptr + b_idx)->scale) : 0.0f;
        }
      }
    }
  };

  const uint8_t* p0_base = valid_m ? (W_aligned + static_cast<size_t>(mt0) * nb * PB) : W_aligned;
  const uint8_t* p1_base = valid_m ? (W_aligned + static_cast<size_t>(mt0 + 1) * nb * PB) : W_aligned;
  const uint16_t* sc_base = reinterpret_cast<const uint16_t*>(W_aligned + static_cast<size_t>(m_tiles) * nb * PB);
  const uint16_t* sc0_row = valid_m ? (sc_base + static_cast<size_t>(mt0) * nb * 8) : nullptr;
  const uint16_t* sc1_row = valid_m ? (sc_base + static_cast<size_t>(mt0 + 1) * nb * 8) : nullptr;

  float f_acc[NT_W][4];
#pragma unroll
  for (int nt = 0; nt < NT_W; ++nt) {
    f_acc[nt][0] = 0.0f; f_acc[nt][1] = 0.0f; f_acc[nt][2] = 0.0f; f_acc[nt][3] = 0.0f;
  }

  issue_x(0, 0);
  // 2-Deep Register Weight Prefetch: hide 100% of GDDR/HBM latency behind IMMA Tensor Core execution!
  // Crucial Roofline Law: use L2-cached `__ldg` (kStreamW=false) for Prefill (NT_W>=4, L2 tile swizzle!)
  // and streaming `__ldcs` (kStreamW=true) only for single-pass decode/small-batch (NT_W<=2, grid_n==1).
  constexpr bool kStreamW = (NT_W <= 2);
  xq::Tile32SoaRaw w0_cur, w1_cur, w0_nxt, w1_nxt;
  uint16_t sc0_cur = 0u, sc1_cur = 0u, sc0_nxt = 0u, sc1_nxt = 0u;
  if (valid_m && k_grp < nb) {
    xq::load_tile32_lane_soa<TIER_IDX, kStreamW>(p0_base + static_cast<size_t>(k_grp) * PB, w_lane, w0_cur);
    xq::load_tile32_lane_soa<TIER_IDX, kStreamW>(p1_base + static_cast<size_t>(k_grp) * PB, w_lane, w1_cur);
    sc0_cur = __ldg(sc0_row + k_grp * 8 + g_id);
    sc1_cur = __ldg(sc1_row + k_grp * 8 + g_id);
  }
  if constexpr (kHasCpAsync) {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  }
  __syncthreads();

  int st = 0;
#pragma unroll 1
  for (int b0 = 0; b0 < nb; b0 += WARPS_K) {
    const bool has_next = (b0 + WARPS_K < nb);
    const int b = b0 + k_grp;
    if (has_next) {
      if constexpr (kHasCpAsync) issue_x(st ^ 1, b0 + WARPS_K);
      if (valid_m && b + WARPS_K < nb) {
        xq::load_tile32_lane_soa<TIER_IDX, kStreamW>(p0_base + static_cast<size_t>(b + WARPS_K) * PB, w_lane, w0_nxt);
        xq::load_tile32_lane_soa<TIER_IDX, kStreamW>(p1_base + static_cast<size_t>(b + WARPS_K) * PB, w_lane, w1_nxt);
        sc0_nxt = __ldg(sc0_row + (b + WARPS_K) * 8 + g_id);
        sc1_nxt = __ldg(sc1_row + (b + WARPS_K) * 8 + g_id);
      }
    }

    if (valid_m && b < nb) {
      uint32_t qw0[8], qw1[8];
      xq::decode_tile32_lane_soa_raw_u8<TIER_IDX>(w0_cur, xq::atxq::prev_chain_lane(lane), t_id == 0, qw0);
      xq::decode_tile32_lane_soa_raw_u8<TIER_IDX>(w1_cur, xq::atxq::prev_chain_lane(lane), t_id == 0, qw1);
#pragma unroll
      for (int s8 = 0; s8 < 8; ++s8) {
        qw0[s8] = xq::u8x4_to_s8x4(TIER_IDX, qw0[s8]);
        qw1[s8] = xq::u8x4_to_s8x4(TIER_IDX, qw1[s8]);
      }
      const float d0 = xq::f16_to_f32(sc0_cur);
      const float d1 = xq::f16_to_f32(sc1_cur);

      int32_t c[NT_W][4];
#pragma unroll
      for (int nt = 0; nt < NT_W; ++nt) { c[nt][0] = 0; c[nt][1] = 0; c[nt][2] = 0; c[nt][3] = 0; }

#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t a0 = qw0[2 * ks];
        const uint32_t a1 = qw1[2 * ks];
        const uint32_t a2 = qw0[2 * ks + 1];
        const uint32_t a3 = qw1[2 * ks + 1];
        if constexpr (NT_W == 1) {
          uint32_t xb0, xb1;
          const int c16_swz = (ks * 2 + b2_k16) ^ (b2_r_off & 7);
          xq_ldmatrix_x2(xb0, xb1, &sm.kloop.x[st][k_grp][b2_r_off][c16_swz << 4]);
          xq_mma_m16n8k32_s8s8(c[0][0], c[0][1], c[0][2], c[0][3], a0, a1, a2, a3, xb0, xb1);
        } else {
          constexpr int kNP = NT_W / 2;
#pragma unroll
          for (int tp = 0; tp < kNP; ++tp) {
            const int r = tp * 16 + b4_r_off;
            const int c16_swz = (ks * 2 + b4_k16) ^ (r & 7);
            uint32_t xb0, xb1, xb2, xb3;
            xq_ldmatrix_x4(xb0, xb1, xb2, xb3, &sm.kloop.x[st][k_grp][r][c16_swz << 4]);
            xq_mma_m16n8k32_s8s8(c[2 * tp][0], c[2 * tp][1], c[2 * tp][2], c[2 * tp][3], a0, a1, a2, a3, xb0, xb1);
            xq_mma_m16n8k32_s8s8(c[2 * tp + 1][0], c[2 * tp + 1][1], c[2 * tp + 1][2], c[2 * tp + 1][3], a0, a1, a2, a3, xb2, xb3);
          }
        }
      }
#pragma unroll
      for (int nt = 0; nt < NT_W; ++nt) {
        const int lc0 = nt * 8 + 2 * t_id;
        const float xs0 = sm.kloop.xsc[st][k_grp][lc0];
        const float xs1 = sm.kloop.xsc[st][k_grp][lc0 + 1];
        f_acc[nt][0] = fmaf(static_cast<float>(c[nt][0]), d0 * xs0, f_acc[nt][0]);
        f_acc[nt][1] = fmaf(static_cast<float>(c[nt][1]), d0 * xs1, f_acc[nt][1]);
        f_acc[nt][2] = fmaf(static_cast<float>(c[nt][2]), d1 * xs0, f_acc[nt][2]);
        f_acc[nt][3] = fmaf(static_cast<float>(c[nt][3]), d1 * xs1, f_acc[nt][3]);
      }
    }

    if (has_next) {
      w0_cur = w0_nxt; w1_cur = w1_nxt;
      sc0_cur = sc0_nxt; sc1_cur = sc1_nxt;
      if constexpr (kHasCpAsync) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        st ^= 1;
      } else {
        __syncthreads();
        issue_x(0, b0 + WARPS_K);
        __syncthreads();
      }
    }
  }

  if constexpr (WARPS_K == 1) {
    if constexpr (NT_W >= 4) {
      __syncthreads();
    }
    if (valid_m) {
      const int row_base = mt0 * 8;
      const int row0 = row_base + g_id;
      const int row1 = row0 + 8;
      const float s_row0 = out_segs.scale_at(row0);
      const float s_row1 = out_segs.scale_at(row1);
      if constexpr (NT_W >= 4) {
        float* seg_y = nullptr;
        int seg_ldy = 0, seg_col = 0;
        if (out_segs.nseg <= 1 || row_base + 16 <= out_segs.end_row[0]) {
          seg_y = out_segs.y[0]; seg_ldy = out_segs.ldy[0]; seg_col = row_base;
        } else if (row_base >= out_segs.end_row[0] && row_base + 16 <= out_segs.end_row[1]) {
          seg_y = out_segs.y[1]; seg_ldy = out_segs.ldy[1]; seg_col = row_base - out_segs.end_row[0];
        } else if (out_segs.nseg > 2 && row_base >= out_segs.end_row[1] && row_base + 16 <= out_segs.end_row[2]) {
          seg_y = out_segs.y[2]; seg_ldy = out_segs.ldy[2]; seg_col = row_base - out_segs.end_row[1];
        } else if (out_segs.nseg > 3 && row_base >= out_segs.end_row[2]) {
          seg_y = out_segs.y[3]; seg_ldy = out_segs.ldy[3]; seg_col = row_base - out_segs.end_row[2];
        }
        const bool can_vec4 = (seg_y != nullptr) && ((seg_ldy & 3) == 0) && ((seg_col & 3) == 0) &&
                              ((reinterpret_cast<uintptr_t>(seg_y) & 15u) == 0u);
        if (can_vec4) {
          const int col4 = lane & 3;
          const int lt0 = lane >> 2;
#pragma unroll
          for (int tp = 0; tp < NT_W / 2; ++tp) {
            sm.epi[warp][2 * t_id][g_id]             = f_acc[2 * tp][0]     * s_row0;
            sm.epi[warp][2 * t_id + 1][g_id]         = f_acc[2 * tp][1]     * s_row0;
            sm.epi[warp][2 * t_id][g_id + 8]         = f_acc[2 * tp][2]     * s_row1;
            sm.epi[warp][2 * t_id + 1][g_id + 8]     = f_acc[2 * tp][3]     * s_row1;
            sm.epi[warp][8 + 2 * t_id][g_id]         = f_acc[2 * tp + 1][0] * s_row0;
            sm.epi[warp][8 + 2 * t_id + 1][g_id]     = f_acc[2 * tp + 1][1] * s_row0;
            sm.epi[warp][8 + 2 * t_id][g_id + 8]     = f_acc[2 * tp + 1][2] * s_row1;
            sm.epi[warp][8 + 2 * t_id + 1][g_id + 8] = f_acc[2 * tp + 1][3] * s_row1;
            __syncwarp();
            const float4 v0 = *reinterpret_cast<const float4*>(&sm.epi[warp][lt0][col4 * 4]);
            const float4 v1 = *reinterpret_cast<const float4*>(&sm.epi[warp][lt0 + 8][col4 * 4]);
            const int gt0 = n_cta_base + tp * 16 + lt0;
            const int gt1 = gt0 + 8;
            float4* dst0 = (gt0 < M) ? reinterpret_cast<float4*>(seg_y + static_cast<size_t>(gt0) * seg_ldy + seg_col + col4 * 4) : nullptr;
            float4* dst1 = (gt1 < M) ? reinterpret_cast<float4*>(seg_y + static_cast<size_t>(gt1) * seg_ldy + seg_col + col4 * 4) : nullptr;
            if (accumulate) {
              const float4 o0 = dst0 ? *dst0 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
              const float4 o1 = dst1 ? *dst1 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
              if (dst0) *dst0 = make_float4(o0.x + v0.x, o0.y + v0.y, o0.z + v0.z, o0.w + v0.w);
              if (dst1) *dst1 = make_float4(o1.x + v1.x, o1.y + v1.y, o1.z + v1.z, o1.w + v1.w);
            } else {
              if (dst0) *dst0 = v0;
              if (dst1) *dst1 = v1;
            }
            __syncwarp();
          }
          return;
        }
      }
#pragma unroll
      for (int nt = 0; nt < NT_W; ++nt) {
        const int tok0 = n_cta_base + nt * 8 + 2 * t_id;
        const int tok1 = tok0 + 1;
        if (tok0 < M) {
          float* y0 = out_segs.ptr(tok0, row0);
          float* y1 = out_segs.ptr(tok0, row1);
          const float v0 = f_acc[nt][0] * s_row0;
          const float v1 = f_acc[nt][2] * s_row1;
          *y0 = accumulate ? (*y0 + v0) : v0;
          *y1 = accumulate ? (*y1 + v1) : v1;
        }
        if (tok1 < M) {
          float* y0 = out_segs.ptr(tok1, row0);
          float* y1 = out_segs.ptr(tok1, row1);
          const float v0 = f_acc[nt][1] * s_row0;
          const float v1 = f_acc[nt][3] * s_row1;
          *y0 = accumulate ? (*y0 + v0) : v0;
          *y1 = accumulate ? (*y1 + v1) : v1;
        }
      }
    }
  } else {
    __syncthreads();
    if (valid_m) {
#pragma unroll
      for (int nt = 0; nt < NT_W; ++nt) {
        const int lc0 = nt * 8 + 2 * t_id;
        sm.red[wm][k_grp][g_id][lc0]     = f_acc[nt][0];
        sm.red[wm][k_grp][g_id][lc0 + 1] = f_acc[nt][1];
        sm.red[wm][k_grp][g_id + 8][lc0]     = f_acc[nt][2];
        sm.red[wm][k_grp][g_id + 8][lc0 + 1] = f_acc[nt][3];
      }
    }
    __syncthreads();
    constexpr int TOT_OUT = WARPS_M * 16 * N_CTA;
    for (int idx = tid; idx < TOT_OUT; idx += 128) {
      const int lt = idx & (N_CTA - 1);
      const int r_all = idx >> (NT_W == 1 ? 3 : 4);
      const int w_loc = r_all >> 4;
      const int r_loc = r_all & 15;
      const int g_row = (tile_m * WARPS_M + w_loc) * 16 + r_loc;
      const int g_tok = n_cta_base + lt;
      if (g_row < N && g_tok < M) {
        float tot = 0.0f;
#pragma unroll
        for (int kk = 0; kk < WARPS_K; ++kk) tot += sm.red[w_loc][kk][r_loc][lt];
        float* dst = out_segs.ptr(g_tok, g_row);
        const float val = tot * out_segs.scale_at(g_row);
        *dst = accumulate ? (*dst + val) : val;
      }
    }
  }
#else
  (void)W_aligned; (void)N; (void)nb; (void)Xq; (void)M; (void)out_segs; (void)accumulate;
#endif
}

template <int TIER_IDX>
__global__ void __launch_bounds__(256) k_unpack_atxq_strip_f16(
    const uint8_t* __restrict__ W_aligned, int N_total, int r_start, int n_strip, int K,
    __half* __restrict__ dst_f16) {
  constexpr int PB = 32 * xq::trellis_tier_spec(TIER_IDX).qtr_bytes;
  const int nb = K >> 7;
  const int m_tiles_total = N_total >> 3;
  const int m_tiles = n_strip >> 3;
  const int total_tiles = m_tiles * nb;
  const int warp = (static_cast<int>(blockIdx.x) * 8) + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int j = xq::atxq::adapair_row(lane);
  const int q = xq::atxq::adapair_slice(lane);
  const int mt0 = r_start >> 3;
  const uint16_t* sc_plane = reinterpret_cast<const uint16_t*>(W_aligned + static_cast<size_t>(m_tiles_total) * nb * PB);

  for (int ti = warp; ti < total_tiles; ti += static_cast<int>(gridDim.x) * 8) {
    const int mt_loc = ti / nb;
    const int b = ti - mt_loc * nb;
    const int mt_g = mt0 + mt_loc;
    uint32_t qw[8];
    xq::decode_tile32_lane_soa_u8<TIER_IDX, true>(
        W_aligned + (static_cast<size_t>(mt_g) * nb + b) * PB, lane, xq::atxq::prev_chain_lane(lane), q == 0, qw);
    const float d = xq::f16_to_f32(__ldg(sc_plane + (static_cast<size_t>(mt_g) * nb + b) * 8 + j));
    const __half2 sc2 = __float2half2_rn(2.0f * d);
    __half* row_out = dst_f16 + static_cast<size_t>(mt_loc * 8 + j) * K + b * 128;
#pragma unroll
    for (int st = 0; st < 8; ++st) {
      uint32_t h_lo, h_hi;
      xq::u8x4_to_half2x2_0x6000<TIER_IDX>(qw[st], h_lo, h_hi);
      const __half2 v0 = __hmul2(*reinterpret_cast<const __half2*>(&h_lo), sc2);
      const __half2 v1 = __hmul2(*reinterpret_cast<const __half2*>(&h_hi), sc2);
      const int col = xq::atxq::adapair_step_col128(q, st);
      *reinterpret_cast<uint2*>(row_out + col) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&v0), *reinterpret_cast<const uint32_t*>(&v1));
    }
  }
}

// ============================================================================================================
// 3. TXQ v1 Kernels (IDs 112..117, [16x16] 1D R_128 Pure-INT8 IH4 + RowF32 row_scales, 0 2D OutHad)
// ============================================================================================================

template <int KS>
__device__ __forceinline__ void txq_warp_decode_16x32_regs(
    uint32_t v0, uint32_t v1, int g, int t,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  constexpr int N_WORDS = 4 * KS;
  auto fetch_word = [&](int idx) -> uint32_t {
    if constexpr (2 * N_WORDS <= 32) {
      (void)v1;
      return __shfl_sync(0xFFFFFFFFu, v0, idx);
    } else {
      const uint32_t from0 = __shfl_sync(0xFFFFFFFFu, v0, idx & 31);
      const uint32_t from1 = __shfl_sync(0xFFFFFFFFu, v1, idx & 31);
      return (idx < 32) ? from0 : from1;
    }
  };
  auto dec_pair = [&](int tile_off, int pair_idx) -> uint32_t {
    const int bs = (126 - pair_idx) * KS;
    const int w0 = bs >> 5;
    const int sh = bs & 31;
    const int w1 = (w0 + 1 == N_WORDS) ? 0 : (w0 + 1);
    const uint32_t bits = __funnelshift_r(fetch_word(tile_off + w0), fetch_word(tile_off + w1), sh);
    return xq::txq::decode_4wt_s8((bits >> KS) & 0xFFFFu, bits & 0xFFFFu);
  };
  a0 = dec_pair(0,       g * 8 + t * 2);
  a1 = dec_pair(0,       (g + 8) * 8 + t * 2);
  a2 = dec_pair(N_WORDS, g * 8 + t * 2);
  a3 = dec_pair(N_WORDS, (g + 8) * 8 + t * 2);
}

template <int KS, typename OutSegT>
__global__ void __launch_bounds__(128) k_txq_exact_fp32_gemv(
    const uint32_t* __restrict__ W_tiles, int N, int K,
    const float* __restrict__ x_rot, int M,
    OutSegT out_segs, bool accumulate) {
  constexpr int N_WORDS = 4 * KS;
  const int strip = static_cast<int>(blockIdx.x);
  if (strip * 16 >= N) return;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int n_k32 = K >> 5;
  const uint32_t* strip_ptr = W_tiles + static_cast<size_t>(strip) * (K >> 4) * N_WORDS;

  __shared__ float sm_red[4][16];
  for (int m = 0; m < M; ++m) {
    const float* xr = x_rot + static_cast<size_t>(m) * K;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int k32 = warp; k32 < n_k32; k32 += 4) {
      const uint32_t* p = strip_ptr + static_cast<size_t>(k32 * 2) * N_WORDS;
      uint32_t v0 = 0u;
      [[maybe_unused]] uint32_t v1 = 0u;
      if (lane < 2 * N_WORDS) v0 = __ldg(p + lane);
      if constexpr (2 * N_WORDS > 32) {
        if (lane < (2 * N_WORDS - 32)) v1 = __ldg(p + 32 + lane);
      }
      uint32_t a0, a1, a2, a3;
      txq_warp_decode_16x32_regs<KS>(v0, v1, g, t, a0, a1, a2, a3);
      auto dot4 = [&](uint32_t s4, int col) -> float {
        const float w0 = static_cast<float>(static_cast<int8_t>(s4 & 0xFFu));
        const float w1 = static_cast<float>(static_cast<int8_t>((s4 >> 8) & 0xFFu));
        const float w2 = static_cast<float>(static_cast<int8_t>((s4 >> 16) & 0xFFu));
        const float w3 = static_cast<float>(static_cast<int8_t>((s4 >> 24) & 0xFFu));
        return fmaf(w0, xr[col + 0], fmaf(w1, xr[col + 1], fmaf(w2, xr[col + 2], w3 * xr[col + 3])));
      };
      acc0 += dot4(a0, k32 * 32 + t * 4) + dot4(a2, k32 * 32 + 16 + t * 4);
      acc1 += dot4(a1, k32 * 32 + t * 4) + dot4(a3, k32 * 32 + 16 + t * 4);
    }
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
    if (t == 0) {
      sm_red[warp][g] = acc0;
      sm_red[warp][g + 8] = acc1;
    }
    __syncthreads();
    if (threadIdx.x < 16) {
      const int r = static_cast<int>(threadIdx.x);
      const int row = strip * 16 + r;
      if (row < N) {
        const float tot = sm_red[0][r] + sm_red[1][r] + sm_red[2][r] + sm_red[3][r];
        const float rs = out_segs.row_scales ? __ldg(out_segs.row_scales + row) : 1.0f;
        const float val = tot * rs * out_segs.scale_at(row);
        float* dst = out_segs.ptr(m, row);
        *dst = accumulate ? (*dst + val) : val;
      }
    }
    __syncthreads();
  }
}

// TXQ v1 Zero-SHFL SMEM-W 16x16 Decoder (reads 1..2 words from warp-private SMEM loaded via 100%-coalesced LDG.128!)
template <int KS>
__device__ __forceinline__ void txq_smem_decode_16x16_regs(
    const uint32_t* __restrict__ tp,
    int w0_a, int w1_a, int sh_a, bool need1_a,
    int w0_b, int w1_b, int sh_b, bool need1_b,
    uint32_t& a0, uint32_t& a1) {
  const uint32_t lo_a = tp[w0_a];
  const uint32_t hi_a = need1_a ? tp[w1_a] : 0u;
  const uint32_t bits_a = __funnelshift_r(lo_a, hi_a, sh_a);
  a0 = xq::txq::decode_4wt_s8((bits_a >> KS) & 0xFFFFu, bits_a & 0xFFFFu);

  const uint32_t lo_b = tp[w0_b];
  const uint32_t hi_b = need1_b ? tp[w1_b] : 0u;
  const uint32_t bits_b = __funnelshift_r(lo_b, hi_b, sh_b);
  a1 = xq::txq::decode_4wt_s8((bits_b >> KS) & 0xFFFFu, bits_b & 0xFFFFu);
}

// TXQ v1 Zero-SHFL SMEM-W 16x16 Decoder (unsigned u8x4 in [0..60] for dp4a.u32.s32 + precomputed sum_a bias!)
template <int KS>
__device__ __forceinline__ void txq_smem_decode_16x16_u8_regs(
    const uint32_t* __restrict__ tp,
    int w0_a, int w1_a, int sh_a, bool need1_a,
    int w0_b, int w1_b, int sh_b, bool need1_b,
    uint32_t& u0, uint32_t& u1) {
  const uint32_t lo_a = tp[w0_a];
  const uint32_t hi_a = need1_a ? tp[w1_a] : 0u;
  const uint32_t bits_a = __funnelshift_r(lo_a, hi_a, sh_a);
  u0 = xq::txq::decode_4wt_u8(bits_a >> KS, bits_a);

  const uint32_t lo_b = tp[w0_b];
  const uint32_t hi_b = need1_b ? tp[w1_b] : 0u;
  const uint32_t bits_b = __funnelshift_r(lo_b, hi_b, sh_b);
  u1 = xq::txq::decode_4wt_u8(bits_b >> KS, bits_b);
}

// TXQ v1 R=1..16 Coalesced LDG.128 + 2-Deep Reg-Prefetched SMEM-W Zero-SHFL Split-K dp4a GEMV (0 B Stack!)
template <int KS, int MAX_M, int NWARPS, typename ActT, typename OutSegT, int SK = 1>
__global__ void __launch_bounds__(NWARPS * 32) k_txq_dp4a_gemv(
    const uint32_t* __restrict__ W_tiles, int N, int nb,
    const ActT* __restrict__ Xq, int M,
    OutSegT out_segs, bool accumulate) {
  constexpr int N_WORDS = 4 * KS;
  constexpr int BLK_WORDS = 8 * N_WORDS;  // 96..256 u32 words (384..1024 B = exact 3..8 cache lines!)
  constexpr int BLK_U4 = 8 * KS;          // 24..64 uint4 -> 1..2 coalesced LDG.128 per blk128!
  const int strip = static_cast<int>(blockIdx.x);
  if (strip * 16 >= N) return;
  const int sk_id = (SK > 1) ? static_cast<int>(blockIdx.y) : 0;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int n_kt = nb << 3;
  const uint32_t* strip_ptr = W_tiles + static_cast<size_t>(strip) * n_kt * N_WORDS;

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

  __shared__ alignas(16) uint32_t sm_w[NWARPS][BLK_WORDS];
  __shared__ float sm_red[NWARPS][16];

  auto load_blk_u4 = [&](const uint32_t* bp, uint4& r0, uint4& r1) {
    const uint4* src4 = reinterpret_cast<const uint4*>(bp);
    if (lane < BLK_U4) r0 = __ldcs(src4 + lane);
    if constexpr (BLK_U4 > 32) {
      if (lane + 32 < BLK_U4) r1 = __ldcs(src4 + 32 + lane);
    }
  };
  auto store_blk_u4 = [&](const uint4& r0, const uint4& r1) {
    uint4* dst4 = reinterpret_cast<uint4*>(sm_w[warp]);
    if (lane < BLK_U4) dst4[lane] = r0;
    if constexpr (BLK_U4 > 32) {
      if (lane + 32 < BLK_U4) dst4[32 + lane] = r1;
    }
    __syncwarp();
  };

  if constexpr (MAX_M == 1) {
    const int b_start = sk_id * NWARPS + warp;
    const int b_stride = SK * NWARPS;
    float facc0 = 0.0f, facc1 = 0.0f, bias_acc = 0.0f;
    if (b_start < nb) {
      uint4 r0 = make_uint4(0u, 0u, 0u, 0u), r1 = make_uint4(0u, 0u, 0u, 0u);
      load_blk_u4(strip_ptr + static_cast<size_t>(b_start) * BLK_WORDS, r0, r1);
      for (int b = b_start; b < nb; b += b_stride) {
        store_blk_u4(r0, r1);
        if (b + b_stride < nb) {
          load_blk_u4(strip_ptr + static_cast<size_t>(b + b_stride) * BLK_WORDS, r0, r1);
        }
        int32_t id0 = 0, id1 = 0;
        const int32_t* x32 = Xq[b].qs;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
          uint32_t u0, u1;
          txq_smem_decode_16x16_u8_regs<KS>(
              sm_w[warp] + kt * N_WORDS, w0_a, w1_a, sh_a, need1_a, w0_b, w1_b, sh_b, need1_b, u0, u1);
          const int32_t xv = __ldg(x32 + kt * 4 + t);
          asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(id0) : "r"(u0), "r"(xv));
          asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(id1) : "r"(u1), "r"(xv));
        }
        __syncwarp();
        const float xs = __ldg(&Xq[b].scale);
        facc0 = fmaf(static_cast<float>(id0), xs, facc0);
        facc1 = fmaf(static_cast<float>(id1), xs, facc1);
        if (t == 0) bias_acc = fmaf(__ldg(&Xq[b].sum_a), xs, bias_acc);
      }
    }
    facc0 += __shfl_xor_sync(0xFFFFFFFFu, facc0, 1);
    facc0 += __shfl_xor_sync(0xFFFFFFFFu, facc0, 2);
    facc1 += __shfl_xor_sync(0xFFFFFFFFu, facc1, 1);
    facc1 += __shfl_xor_sync(0xFFFFFFFFu, facc1, 2);
    if (t == 0) {
      const float b30 = static_cast<float>(xq::txq::kTxqCenterU8) * bias_acc;
      sm_red[warp][g] = facc0 - b30;
      sm_red[warp][g + 8] = facc1 - b30;
    }
    __syncthreads();
    if (threadIdx.x < 16) {
      const int r = static_cast<int>(threadIdx.x);
      const int row = strip * 16 + r;
      if (row < N) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) tot += sm_red[w][r];
        const float rs = out_segs.row_scales ? __ldg(out_segs.row_scales + row) : 1.0f;
        const float val = tot * rs * out_segs.scale_at(row);
        float* dst = out_segs.ptr(0, row);
        if constexpr (SK > 1) {
          atomicAdd(dst, val);
        } else {
          *dst = accumulate ? (*dst + val) : val;
        }
      }
    }
  } else {
  float facc0[MAX_M], facc1[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) { facc0[m] = 0.0f; facc1[m] = 0.0f; }

  if (warp < nb) {
    uint4 r0 = make_uint4(0u, 0u, 0u, 0u), r1 = make_uint4(0u, 0u, 0u, 0u);
    load_blk_u4(strip_ptr + static_cast<size_t>(warp) * BLK_WORDS, r0, r1);
    for (int b = warp; b < nb; b += NWARPS) {
      store_blk_u4(r0, r1);
      if (b + NWARPS < nb) {
        load_blk_u4(strip_ptr + static_cast<size_t>(b + NWARPS) * BLK_WORDS, r0, r1);
      }
      int32_t id0[MAX_M], id1[MAX_M];
#pragma unroll
      for (int m = 0; m < MAX_M; ++m) { id0[m] = 0; id1[m] = 0; }

#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        uint32_t a0, a1;
        txq_smem_decode_16x16_regs<KS>(
            sm_w[warp] + kt * N_WORDS, w0_a, w1_a, sh_a, need1_a, w0_b, w1_b, sh_b, need1_b, a0, a1);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
          if (m < M) {
            const int32_t xv = __ldg(Xq[static_cast<size_t>(m) * nb + b].qs + kt * 4 + t);
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(id0[m]) : "r"(a0), "r"(xv));
            asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(id1[m]) : "r"(a1), "r"(xv));
          }
        }
      }
      __syncwarp();
#pragma unroll
      for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
          const float xs = __ldg(&Xq[static_cast<size_t>(m) * nb + b].scale);
          facc0[m] = fmaf(static_cast<float>(id0[m]), xs, facc0[m]);
          facc1[m] = fmaf(static_cast<float>(id1[m]), xs, facc1[m]);
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      facc0[m] += __shfl_xor_sync(0xFFFFFFFFu, facc0[m], 1);
      facc0[m] += __shfl_xor_sync(0xFFFFFFFFu, facc0[m], 2);
      facc1[m] += __shfl_xor_sync(0xFFFFFFFFu, facc1[m], 1);
      facc1[m] += __shfl_xor_sync(0xFFFFFFFFu, facc1[m], 2);
      if (t == 0) {
        sm_red[warp][g] = facc0[m];
        sm_red[warp][g + 8] = facc1[m];
      }
      __syncthreads();
      if (threadIdx.x < 16) {
        const int r = static_cast<int>(threadIdx.x);
        const int row = strip * 16 + r;
        if (row < N) {
          float tot = 0.0f;
#pragma unroll
          for (int w = 0; w < NWARPS; ++w) tot += sm_red[w][r];
          const float rs = out_segs.row_scales ? __ldg(out_segs.row_scales + row) : 1.0f;
          const float val = tot * rs * out_segs.scale_at(row);
          float* dst = out_segs.ptr(m, row);
          *dst = accumulate ? (*dst + val) : val;
        }
      }
      if (m + 1 < M) __syncthreads();
    }
  }
  }
}

// TXQ v1 M=1 Zero-Barrier 4-Warp/4-Strip Streaming dp4a.u32.s32 GEMV for Large N (> 8192):
//   - 4 strips (64 rows)/CTA, 128 threads (4 warps), 0 __syncthreads(), 0 sm_red, half SMEM vs 8-warp!
//   - Matches k_vxq2_dp4a_m1_4warp_sm70 / k_atxq_dp4a_m1_4warp for GateUp & LMHead!
template <int KS, typename ActT, typename OutSegT>
__global__ void __launch_bounds__(128) k_txq_dp4a_m1_4warp(
    const uint32_t* __restrict__ W_tiles, int N, int nb,
    const ActT* __restrict__ Xq,
    OutSegT out_segs, bool accumulate) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  constexpr int N_WORDS = 4 * KS;
  constexpr int BLK_WORDS = 8 * N_WORDS;
  constexpr int BLK_U4 = 8 * KS;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int strip = static_cast<int>(blockIdx.x) * 4 + warp;
  if (strip * 16 >= N) return;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int n_kt = nb << 3;
  const uint32_t* strip_ptr = W_tiles + static_cast<size_t>(strip) * n_kt * N_WORDS;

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

  __shared__ alignas(16) uint32_t sm_w[4][BLK_WORDS];

  auto load_blk_u4 = [&](const uint32_t* bp, uint4& r0, uint4& r1) {
    const uint4* src4 = reinterpret_cast<const uint4*>(bp);
    if (lane < BLK_U4) r0 = __ldcs(src4 + lane);
    if constexpr (BLK_U4 > 32) {
      if (lane + 32 < BLK_U4) r1 = __ldcs(src4 + 32 + lane);
    }
  };
  auto store_blk_u4 = [&](const uint4& r0, const uint4& r1) {
    uint4* dst4 = reinterpret_cast<uint4*>(sm_w[warp]);
    if (lane < BLK_U4) dst4[lane] = r0;
    if constexpr (BLK_U4 > 32) {
      if (lane + 32 < BLK_U4) dst4[32 + lane] = r1;
    }
    __syncwarp();
  };

  float facc0 = 0.0f, facc1 = 0.0f, bias_acc = 0.0f;
  if (nb > 0) {
    uint4 r0 = make_uint4(0u, 0u, 0u, 0u), r1 = make_uint4(0u, 0u, 0u, 0u);
    load_blk_u4(strip_ptr, r0, r1);
    for (int b = 0; b < nb; ++b) {
      store_blk_u4(r0, r1);
      if (b + 1 < nb) {
        load_blk_u4(strip_ptr + static_cast<size_t>(b + 1) * BLK_WORDS, r0, r1);
      }
      int32_t id0 = 0, id1 = 0;
      const int32_t* x32 = Xq[b].qs;
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        uint32_t u0, u1;
        txq_smem_decode_16x16_u8_regs<KS>(
            sm_w[warp] + kt * N_WORDS, w0_a, w1_a, sh_a, need1_a, w0_b, w1_b, sh_b, need1_b, u0, u1);
        const int32_t xv = __ldg(x32 + kt * 4 + t);
        asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(id0) : "r"(u0), "r"(xv));
        asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(id1) : "r"(u1), "r"(xv));
      }
      __syncwarp();
      const float xs = __ldg(&Xq[b].scale);
      facc0 = fmaf(static_cast<float>(id0), xs, facc0);
      facc1 = fmaf(static_cast<float>(id1), xs, facc1);
      if (t == 0) bias_acc = fmaf(__ldg(&Xq[b].sum_a), xs, bias_acc);
    }
  }
  facc0 += __shfl_xor_sync(0xFFFFFFFFu, facc0, 1);
  facc0 += __shfl_xor_sync(0xFFFFFFFFu, facc0, 2);
  facc1 += __shfl_xor_sync(0xFFFFFFFFu, facc1, 1);
  facc1 += __shfl_xor_sync(0xFFFFFFFFu, facc1, 2);
  if (t == 0) {
    const float b30 = static_cast<float>(xq::txq::kTxqCenterU8) * bias_acc;
    const int row0 = strip * 16 + g;
    if (row0 < N) {
      const float rs0 = out_segs.row_scales ? __ldg(out_segs.row_scales + row0) : 1.0f;
      const float val0 = (facc0 - b30) * rs0 * out_segs.scale_at(row0);
      float* dst0 = out_segs.ptr(0, row0);
      *dst0 = accumulate ? (*dst0 + val0) : val0;
    }
    const int row1 = row0 + 8;
    if (row1 < N) {
      const float rs1 = out_segs.row_scales ? __ldg(out_segs.row_scales + row1) : 1.0f;
      const float val1 = (facc1 - b30) * rs1 * out_segs.scale_at(row1);
      float* dst1 = out_segs.ptr(0, row1);
      *dst1 = accumulate ? (*dst1 + val1) : val1;
    }
  }
#else
  (void)W_tiles; (void)N; (void)nb; (void)Xq; (void)out_segs; (void)accumulate;
#endif
}

// Volta sm_70 Batched Direct-0x6000 HMMA.884 for TXQ v1 (`M=2..47`, 2-Warp-Per-Strip Coalesced SMEM-W, 0 Per-Block Scale, 0 B Stack!)
//   - NWARPS_K == 1: 2 strips (32 rows)/CTA, 2 warps per strip (`rh=0,1`) share 1 coalesced SMEM-W load!
//   - NWARPS_K == 2: 1 strip  (16 rows)/CTA x 2 split-K groups (256 CTAs on N=4096 Down/Wo = 3.2 CTAs/SM saturation!)
template <int KS, int NTILES, int NWARPS_K, typename OutSegT>
__global__ void __launch_bounds__(128) k_txq_hmma_sm70(
    const uint32_t* __restrict__ W_tiles, int N, int nb,
    const __half* __restrict__ X_f16, int M,
    OutSegT out_segs, bool accumulate) {
  static_assert(NTILES == 1 || NTILES == 2, "NTILES must be 1 or 2 for 0-spill Volta HMMA");
  static_assert(NWARPS_K == 1 || NWARPS_K == 2, "NWARPS_K must be 1 or 2");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  constexpr int N_WORDS = 4 * KS;
  constexpr int BLK_WORDS = 8 * N_WORDS;  // 96..256 u32
  constexpr int BLK_U4 = 8 * KS;          // 24..64 uint4 -> 1 single coalesced LDG.128 pass across 64 threads!
  constexpr int kChunkBlks = 4;
  constexpr int kToksMax = NTILES * 8;
  constexpr int kTokStrideU4 = kChunkBlks * 16 + 1;  // 65 uint4 -> 0-conflict LDS.128, 2x fewer syncthreads!
  constexpr uint32_t kTxqBiasH = 0x6000u + static_cast<uint32_t>(xq::txq::kTxqCenterU8);  // 0x601E -> exact 0.5*(q-30)!
  constexpr uint32_t kTxqBiasU = kTxqBiasH | (kTxqBiasH << 16);

  union SmemUnion {
    struct {
      alignas(16) uint4 x_u4[kToksMax][kTokStrideU4];  // 8.1 KiB (NT=1) or 16.25 KiB (NT=2)
      alignas(16) uint32_t w[2][BLK_WORDS];            // <= 2.0 KiB -> total <= 18.25 KiB (5 CTAs/SM!)
    } kloop;
    float out_red[2][16][kToksMax];                    // <= 2.0 KiB (NWARPS_K == 2 reduction)
  };
  __shared__ SmemUnion sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int pair_id = warp >> 1;      // 0 or 1: s_loc (SK=1) or k_grp (SK=2)
  const int rh = warp & 1;            // 0 (rows 0..7) or 1 (rows 8..15) inside the 16-row TXQ strip
  const int tid64 = (rh << 5) | lane; // 0..63 cooperative loader within each 2-warp pair

  const int n_strips = N >> 4;
  const int strip = (NWARPS_K == 1) ? (static_cast<int>(blockIdx.x) * 2 + pair_id) : static_cast<int>(blockIdx.x);
  const bool valid_strip = (strip < n_strips);

  const int j = xq::vxq::lane_row(lane);
  const int q = xq::vxq::lane_quadpair(lane);
  const int hi = lane >> 4;
  const int sub4 = lane & 3;
  const int K = nb * 128;
  const int n_kt = nb << 3;
  const uint32_t* strip_ptr = valid_strip ? (W_tiles + static_cast<size_t>(strip) * n_kt * N_WORDS) : W_tiles;

  // Hoist loop-invariant TXQ ring bit offset ONCE per thread (row `rh*8 + j`, quadpair `q` = cols `4*q..4*q+3`!)
  const int pair_idx = (rh * 8 + j) * 8 + q * 2;
  const int bs = (126 - pair_idx) * KS;
  const int w0 = bs >> 5;
  const int sh = bs & 31;
  const int w1 = (w0 + 1 == N_WORDS) ? 0 : (w0 + 1);

  float out_acc[NTILES][8];
#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
    for (int i = 0; i < 8; ++i) out_acc[nt][i] = 0.0f;

  constexpr int kLoadPasses = (kToksMax * 64) / 128;
  for (int b0 = 0; b0 < nb; b0 += kChunkBlks) {
    const int chunk_blks = min(kChunkBlks, nb - b0);
    const int valid_u4 = chunk_blks * 16;

#pragma unroll
    for (int st = 0; st < kLoadPasses; ++st) {
      const int idx = st * 128 + tid;
      const int tok = idx >> 6;
      const int ku4 = idx & 63;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (tok < M && ku4 < valid_u4) {
        v = __ldg(reinterpret_cast<const uint4*>(X_f16 + static_cast<size_t>(tok) * K + b0 * 128) + ku4);
      }
      sm.kloop.x_u4[tok][ku4] = v;
    }

    const int n_iters = (NWARPS_K == 1) ? chunk_blks : ((chunk_blks + 1) >> 1);
    for (int it = 0; it < n_iters; ++it) {
      const int bl = (NWARPS_K == 1) ? it : (it * 2 + pair_id);
      const bool do_bl = valid_strip && (bl < chunk_blks);
      if (do_bl && tid64 < BLK_U4) {
        const uint4* src4 = reinterpret_cast<const uint4*>(strip_ptr + static_cast<size_t>(b0 + bl) * BLK_WORDS);
        reinterpret_cast<uint4*>(sm.kloop.w[pair_id])[tid64] = __ldcs(src4 + tid64);
      }
      __syncthreads();

      if (do_bl) {
        const int bl_u4 = bl * 16;
        const int q_hi = q >> 1;
        const bool q_odd = (q & 1) != 0;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
          const uint32_t* tp = sm.kloop.w[pair_id] + kt * N_WORDS;
          const uint32_t bits = __funnelshift_r(tp[w0], tp[w1], sh);
          const uint32_t u4 = xq::txq::decode_4wt_u8(bits >> KS, bits);
          const uint32_t r01 = __byte_perm(u4, 0x60006000u, 0x5150u);
          const uint32_t r23 = __byte_perm(u4, 0x60006000u, 0x5352u);
          uint32_t a0, a1;
          asm("sub.f16x2 %0, %1, %2;" : "=r"(a0) : "r"(r01), "r"(kTxqBiasU));
          asm("sub.f16x2 %0, %1, %2;" : "=r"(a1) : "r"(r23), "r"(kTxqBiasU));
          const int u4_off = bl_u4 + kt * 2 + q_hi;
#pragma unroll
          for (int nt = 0; nt < NTILES; ++nt) {
            const uint4 xv = sm.kloop.x_u4[nt * 8 + j][u4_off];
            const uint32_t b0_f16 = q_odd ? xv.z : xv.x;
            const uint32_t b1_f16 = q_odd ? xv.w : xv.y;
            xq_hmma_m8n8k4_f32(out_acc[nt][0], out_acc[nt][1], out_acc[nt][2], out_acc[nt][3],
                               out_acc[nt][4], out_acc[nt][5], out_acc[nt][6], out_acc[nt][7],
                               a0, a1, b0_f16, b1_f16);
          }
        }
      }
      __syncthreads();
    }
  }

  const int r_lo_loc = rh * 8 + 4 * hi + (sub4 & 1);
  const int r_hi_loc = r_lo_loc + 2;
  const int c_off = (sub4 & 2);

  if constexpr (NWARPS_K == 1) {
    if (!valid_strip) return;
    const int r_lo = strip * 16 + r_lo_loc;
    const int r_hi = strip * 16 + r_hi_loc;
    const float sc_lo = 2.0f * (out_segs.row_scales ? __ldg(out_segs.row_scales + r_lo) : 1.0f) * out_segs.scale_at(r_lo);
    const float sc_hi = 2.0f * (out_segs.row_scales ? __ldg(out_segs.row_scales + r_hi) : 1.0f) * out_segs.scale_at(r_hi);
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        out_acc[nt][i] += __shfl_xor_sync(0xFFFFFFFFu, out_acc[nt][i], 4);
        out_acc[nt][i] += __shfl_xor_sync(0xFFFFFFFFu, out_acc[nt][i], 8);
      }
      if (q == 0) {
        const int tb = nt * 8 + c_off;
        auto emit = [&](int tok, int r, float v, float sc) {
          if (tok < M) {
            float* dst = out_segs.ptr(tok, r);
            const float val = v * sc;
            *dst = accumulate ? (*dst + val) : val;
          }
        };
        emit(tb + 0, r_lo, out_acc[nt][0], sc_lo);
        emit(tb + 1, r_lo, out_acc[nt][1], sc_lo);
        emit(tb + 0, r_hi, out_acc[nt][2], sc_hi);
        emit(tb + 1, r_hi, out_acc[nt][3], sc_hi);
        emit(tb + 4, r_lo, out_acc[nt][4], sc_lo);
        emit(tb + 5, r_lo, out_acc[nt][5], sc_lo);
        emit(tb + 4, r_hi, out_acc[nt][6], sc_hi);
        emit(tb + 5, r_hi, out_acc[nt][7], sc_hi);
      }
    }
  } else {
    if (valid_strip) {
#pragma unroll
      for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          out_acc[nt][i] += __shfl_xor_sync(0xFFFFFFFFu, out_acc[nt][i], 4);
          out_acc[nt][i] += __shfl_xor_sync(0xFFFFFFFFu, out_acc[nt][i], 8);
        }
        if (q == 0) {
          const int tb = nt * 8 + c_off;
          sm.out_red[pair_id][r_lo_loc][tb + 0] = out_acc[nt][0];
          sm.out_red[pair_id][r_lo_loc][tb + 1] = out_acc[nt][1];
          sm.out_red[pair_id][r_hi_loc][tb + 0] = out_acc[nt][2];
          sm.out_red[pair_id][r_hi_loc][tb + 1] = out_acc[nt][3];
          sm.out_red[pair_id][r_lo_loc][tb + 4] = out_acc[nt][4];
          sm.out_red[pair_id][r_lo_loc][tb + 5] = out_acc[nt][5];
          sm.out_red[pair_id][r_hi_loc][tb + 4] = out_acc[nt][6];
          sm.out_red[pair_id][r_hi_loc][tb + 5] = out_acc[nt][7];
        }
      }
    }
    __syncthreads();
    if (!valid_strip) return;
    constexpr int TOTAL_OUT = 16 * kToksMax;
    for (int idx = tid; idx < TOTAL_OUT; idx += 128) {
      const int tok = idx & (kToksMax - 1);
      const int r_loc = idx >> (NTILES == 1 ? 3 : 4);
      if (tok < M) {
        const float tot = sm.out_red[0][r_loc][tok] + sm.out_red[1][r_loc][tok];
        const int row = strip * 16 + r_loc;
        const float sc = 2.0f * (out_segs.row_scales ? __ldg(out_segs.row_scales + row) : 1.0f) * out_segs.scale_at(row);
        float* dst = out_segs.ptr(tok, row);
        const float val = tot * sc;
        *dst = accumulate ? (*dst + val) : val;
      }
    }
  }
#else
  (void)W_tiles; (void)N; (void)nb; (void)X_f16; (void)M; (void)out_segs; (void)accumulate;
#endif
}

// TXQ v1 M=2..47 Single-Weight-Read Coalesced LDG.128 Zero-SHFL Batched dp4a GEMM for sm_70 (1x weight read for M<=16!)
template <int KS, int BM_TOK, typename ActT, typename OutSegT>
__global__ void __launch_bounds__(128) k_txq_dp4a_batch_sm70(
    const uint32_t* __restrict__ W_tiles, int N, int nb,
    const ActT* __restrict__ Xq, int M,
    OutSegT out_segs, bool accumulate) {
  constexpr int N_WORDS = 4 * KS;
  constexpr int BLK_WORDS = 8 * N_WORDS;
  constexpr int BLK_U4 = 8 * KS;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int strip = static_cast<int>(blockIdx.x) * 4 + warp;
  const int tok_base = static_cast<int>(blockIdx.y) * BM_TOK;
  const bool valid_m = (strip * 16 < N);

  const int g = lane >> 2;
  const int t = lane & 3;
  const int n_kt = nb << 3;
  const uint32_t* strip_ptr = valid_m ? (W_tiles + static_cast<size_t>(strip) * n_kt * N_WORDS) : W_tiles;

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

  __shared__ alignas(16) uint32_t sm_w[4][BLK_WORDS];
  __shared__ int32_t sm_xq[BM_TOK][32];
  __shared__ float sm_xsc[BM_TOK];

  float facc0[BM_TOK], facc1[BM_TOK];
#pragma unroll
  for (int m = 0; m < BM_TOK; ++m) { facc0[m] = 0.0f; facc1[m] = 0.0f; }

  for (int b = 0; b < nb; ++b) {
    constexpr int TOT_U4 = BM_TOK * 8;
#pragma unroll
    for (int idx = tid; idx < TOT_U4; idx += 128) {
      const int lt = idx >> 3;
      const int v4 = idx & 7;
      const int gt = tok_base + lt;
      int4 v = make_int4(0, 0, 0, 0);
      if (gt < M) {
        const ActT* act = Xq + static_cast<size_t>(gt) * nb + b;
        v = __ldg(reinterpret_cast<const int4*>(act->qs) + v4);
        if (v4 == 0) sm_xsc[lt] = __ldg(&act->scale);
      } else if (v4 == 0) {
        sm_xsc[lt] = 0.0f;
      }
      reinterpret_cast<int4*>(sm_xq[lt])[v4] = v;
    }
    if (valid_m) {
      const uint4* src4 = reinterpret_cast<const uint4*>(strip_ptr + static_cast<size_t>(b) * BLK_WORDS);
      uint4* dst4 = reinterpret_cast<uint4*>(sm_w[warp]);
      if (lane < BLK_U4) dst4[lane] = __ldcs(src4 + lane);
      if constexpr (BLK_U4 > 32) {
        if (lane + 32 < BLK_U4) dst4[32 + lane] = __ldcs(src4 + 32 + lane);
      }
    }
    __syncthreads();

    if (valid_m) {
      int32_t id0[BM_TOK], id1[BM_TOK];
#pragma unroll
      for (int m = 0; m < BM_TOK; ++m) { id0[m] = 0; id1[m] = 0; }
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        uint32_t a0, a1;
        txq_smem_decode_16x16_regs<KS>(
            sm_w[warp] + kt * N_WORDS, w0_a, w1_a, sh_a, need1_a, w0_b, w1_b, sh_b, need1_b, a0, a1);
#pragma unroll
        for (int m = 0; m < BM_TOK; ++m) {
          const int32_t xv = sm_xq[m][kt * 4 + t];
          asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(id0[m]) : "r"(a0), "r"(xv));
          asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(id1[m]) : "r"(a1), "r"(xv));
        }
      }
#pragma unroll
      for (int m = 0; m < BM_TOK; ++m) {
        const float xs = sm_xsc[m];
        facc0[m] = fmaf(static_cast<float>(id0[m]), xs, facc0[m]);
        facc1[m] = fmaf(static_cast<float>(id1[m]), xs, facc1[m]);
      }
    }
    __syncthreads();
  }

  if (valid_m) {
    const int r0 = strip * 16 + g;
    const int r1 = r0 + 8;
    const float sc0 = (out_segs.row_scales ? __ldg(out_segs.row_scales + r0) : 1.0f) * out_segs.scale_at(r0);
    const float sc1 = (out_segs.row_scales ? __ldg(out_segs.row_scales + r1) : 1.0f) * out_segs.scale_at(r1);
#pragma unroll
    for (int m = 0; m < BM_TOK; ++m) {
      facc0[m] += __shfl_xor_sync(0xFFFFFFFFu, facc0[m], 1);
      facc0[m] += __shfl_xor_sync(0xFFFFFFFFu, facc0[m], 2);
      facc1[m] += __shfl_xor_sync(0xFFFFFFFFu, facc1[m], 1);
      facc1[m] += __shfl_xor_sync(0xFFFFFFFFu, facc1[m], 2);
      if (t == 0) {
        const int gt = tok_base + m;
        if (gt < M) {
          float* y0 = out_segs.ptr(gt, r0);
          float* y1 = out_segs.ptr(gt, r1);
          const float v0 = facc0[m] * sc0;
          const float v1 = facc1[m] * sc1;
          *y0 = accumulate ? (*y0 + v0) : v0;
          *y1 = accumulate ? (*y1 + v1) : v1;
        }
      }
    }
  }
}

// Roofline-Optimized TXQ v1 Direct INT8 IMMA (`sm_75..sm_120a`, Zero-SHFL LDG.128 SMEM-W + cp.async/sync + ldmatrix.x4!):
//   - Eliminates ALL 32..64 SHFL.SYNC per blk128 & all v1 branches & all 8B stack spills!
//   - `sm_75` Turing uses 1-stage synchronous X SMEM (<=12.5 KiB -> 4-5 CTAs/SM in 64 KiB!) + 4x `mma.m8n8k16.s8.s8`!
//   - `WARPS_K == 1`: 64 rows/CTA (`64x64` Prefill w/ L2 Tile Swizzle GROUP_M=4)
//   - `WARPS_K == 2` (`NT_W <= 2`, `M <= 16`): 32 rows/CTA x 2 split-K warps (2x CTAs on Wo/Down/QKV, 0 global atomics!)
//   - `WARPS_K == 4` (`NT_W <= 2`, `M <= 16`, high-SM): 16 rows/CTA x 4 split-K warps (4x CTAs on A100/H100, 0 global atomics!)
template <int KS, int NT_W, int WARPS_K, typename ActT, typename OutSegT>
__global__ void __launch_bounds__(128, (NT_W <= 2 ? 5 : 3)) k_txq_imma_gemm(
    const uint32_t* __restrict__ W_tiles, int N, int nb,
    const ActT* __restrict__ Xq, int M,
    OutSegT out_segs, bool accumulate) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  static_assert(WARPS_K == 1 || ((WARPS_K == 2 || WARPS_K == 4) && NT_W <= 2),
                "WARPS_K=2/4 only supported for NT_W<=2");
  constexpr bool kHasCpAsync = (__CUDA_ARCH__ >= 800);
  constexpr int kXStages = kHasCpAsync ? 2 : 1;
  constexpr int N_WORDS = 4 * KS;
  constexpr int BLK_WORDS = 8 * N_WORDS;
  constexpr int BLK_U4 = 8 * KS;
  constexpr int N_CTA = 8 * NT_W;
  constexpr int WARPS_M = 4 / WARPS_K;
  constexpr int M_CTA = WARPS_M * 16;

  static constexpr int kEpiW = (WARPS_K == 1 && NT_W >= 4) ? 4 : 1;
  static constexpr int kEpiT = (WARPS_K == 1 && NT_W >= 4) ? 16 : 1;
  union SmemUnion {
    struct {
      alignas(16) int8_t x[kXStages][WARPS_K][N_CTA][128];
      float xsc[kXStages][WARPS_K][N_CTA];
      alignas(16) uint32_t w[4][BLK_WORDS];
    } kloop;
    float red[WARPS_M][WARPS_K][16][N_CTA];
    alignas(16) float epi[kEpiW][kEpiT][16];
  };
  __shared__ SmemUnion sm;
  [[maybe_unused]] constexpr uint32_t kStageXBytes = static_cast<uint32_t>(sizeof(sm.kloop.x[0]));
  [[maybe_unused]] constexpr uint32_t kKGrpXBytes = static_cast<uint32_t>(sizeof(sm.kloop.x[0][0]));

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = (WARPS_K == 1) ? warp : ((WARPS_K == 2) ? (warp >> 1) : 0);
  const int k_grp = (WARPS_K == 1) ? 0 : ((WARPS_K == 2) ? (warp & 1) : warp);

  int tile_m = static_cast<int>(blockIdx.x);
  int tile_n = static_cast<int>(blockIdx.y);
  if constexpr (WARPS_K == 1 && NT_W == 8) {
    const int grid_m = static_cast<int>(gridDim.x);
    const int grid_n = static_cast<int>(gridDim.y);
    constexpr int kGrpM = 4;
    const int bid = tile_n * grid_m + tile_m;
    const int blk_per_grp = kGrpM * grid_n;
    const int grp_id = bid / blk_per_grp;
    const int first_m = grp_id * kGrpM;
    const int grp_m = min(kGrpM, grid_m - first_m);
    const int in_grp = bid - grp_id * blk_per_grp;
    tile_m = first_m + (in_grp % grp_m);
    tile_n = in_grp / grp_m;
  }

  const int n_strips = N >> 4;
  const int strip = tile_m * WARPS_M + wm;
  const int n_cta_base = tile_n * N_CTA;
  if (tile_m * M_CTA >= N || n_cta_base >= M) return;
  const int mc = min(N_CTA, M - n_cta_base);
  const bool valid_m = (strip < n_strips);

  const int g = lane >> 2;
  const int t = lane & 3;
  [[maybe_unused]] const int b4_r_off = ((lane >> 4) << 3) | (lane & 7);
  [[maybe_unused]] const int b4_k16 = (lane >> 3) & 1;
  [[maybe_unused]] const int b2_r_off = lane & 7;
  [[maybe_unused]] const int b2_k16 = (lane >> 3) & 1;

  // Hoist loop-invariant ring bit offsets ONCE per thread!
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

  constexpr int kCopyPasses = (N_CTA + 15) / 16;
  const int copy_tok0 = tid >> 3;
  const int copy_c16 = tid & 7;
  [[maybe_unused]] uint32_t dst_x0[kCopyPasses];
  const ActT* xq_copy_ptr[kCopyPasses];
  int copy_bytes[kCopyPasses];
#pragma unroll
  for (int u = 0; u < kCopyPasses; ++u) {
    const int tok = copy_tok0 + u * 16;
    const bool ok = (tok < mc);
    if constexpr (kHasCpAsync) {
      const int c16_swz = copy_c16 ^ (tok & 7);
      dst_x0[u] = (tok < N_CTA)
          ? static_cast<uint32_t>(__cvta_generic_to_shared(&sm.kloop.x[0][0][tok][c16_swz << 4]))
          : 0u;
    }
    xq_copy_ptr[u] = ok ? (Xq + static_cast<size_t>(n_cta_base + tok) * nb) : Xq;
    copy_bytes[u] = ok ? 16 : 0;
  }
  const bool do_meta = (tid < N_CTA);
  const bool meta_valid = do_meta && (tid < mc);
  const ActT* xq_meta_ptr = meta_valid ? (Xq + static_cast<size_t>(n_cta_base + tid) * nb) : nullptr;

  auto issue_x = [&](int st, int b0) {
    if constexpr (kHasCpAsync) {
      const uint32_t st_off = st ? kStageXBytes : 0u;
#pragma unroll
      for (int kk = 0; kk < WARPS_K; ++kk) {
        const int b_idx = b0 + kk;
        const bool b_ok = (b_idx < nb);
        const uint32_t kk_off = static_cast<uint32_t>(kk) * kKGrpXBytes;
#pragma unroll
        for (int u = 0; u < kCopyPasses; ++u) {
          const int tok = copy_tok0 + u * 16;
          if (tok < N_CTA) {
            const int cb = b_ok ? copy_bytes[u] : 0;
            const uint4* sp = reinterpret_cast<const uint4*>((xq_copy_ptr[u] + (cb ? b_idx : 0))->qs) + copy_c16;
            xq_cp_async_ca_16(dst_x0[u] + st_off + kk_off, sp, cb);
          }
        }
        if (do_meta) {
          sm.kloop.xsc[st][kk][tid] = (meta_valid && b_ok) ? __ldg(&(xq_meta_ptr + b_idx)->scale) : 0.0f;
        }
      }
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    } else {
      (void)st;
#pragma unroll
      for (int kk = 0; kk < WARPS_K; ++kk) {
        const int b_idx = b0 + kk;
        const bool b_ok = (b_idx < nb);
#pragma unroll
        for (int u = 0; u < kCopyPasses; ++u) {
          const int tok = copy_tok0 + u * 16;
          if (tok < N_CTA) {
            const int c16_swz = copy_c16 ^ (tok & 7);
            const bool valid_x = b_ok && (copy_bytes[u] != 0);
            const uint4 v = valid_x
                ? __ldg(reinterpret_cast<const uint4*>((xq_copy_ptr[u] + b_idx)->qs) + copy_c16)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.kloop.x[0][kk][tok][c16_swz << 4]) = v;
          }
        }
        if (do_meta) {
          sm.kloop.xsc[0][kk][tid] = (meta_valid && b_ok) ? __ldg(&(xq_meta_ptr + b_idx)->scale) : 0.0f;
        }
      }
    }
  };

  const uint32_t* strip_ptr = valid_m ? (W_tiles + static_cast<size_t>(strip) * static_cast<size_t>(nb) * BLK_WORDS) : W_tiles;

  constexpr bool kStreamW = (NT_W <= 2);
  auto load_blk_u4 = [&](const uint32_t* bp, uint4& r0, uint4& r1) {
    const uint4* src4 = reinterpret_cast<const uint4*>(bp);
    if (lane < BLK_U4) r0 = kStreamW ? __ldcs(src4 + lane) : __ldg(src4 + lane);
    if constexpr (BLK_U4 > 32) {
      if (lane + 32 < BLK_U4) r1 = kStreamW ? __ldcs(src4 + 32 + lane) : __ldg(src4 + 32 + lane);
    }
  };
  auto store_blk_u4 = [&](const uint4& r0, const uint4& r1) {
    uint4* dst4 = reinterpret_cast<uint4*>(sm.kloop.w[warp]);
    if (lane < BLK_U4) dst4[lane] = r0;
    if constexpr (BLK_U4 > 32) {
      if (lane + 32 < BLK_U4) dst4[32 + lane] = r1;
    }
    __syncwarp();
  };

  float f_acc[NT_W][4];
#pragma unroll
  for (int nt = 0; nt < NT_W; ++nt) {
    f_acc[nt][0] = 0.0f; f_acc[nt][1] = 0.0f; f_acc[nt][2] = 0.0f; f_acc[nt][3] = 0.0f;
  }

  issue_x(0, 0);
  uint4 r0 = make_uint4(0u, 0u, 0u, 0u), r1 = make_uint4(0u, 0u, 0u, 0u);
  if (valid_m && k_grp < nb) load_blk_u4(strip_ptr + static_cast<size_t>(k_grp) * BLK_WORDS, r0, r1);
  if constexpr (kHasCpAsync) {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  }
  __syncthreads();

  int st = 0;
#pragma unroll 1
  for (int b0 = 0; b0 < nb; b0 += WARPS_K) {
    const bool has_next = (b0 + WARPS_K < nb);
    const int b = b0 + k_grp;
    if (valid_m && b < nb) store_blk_u4(r0, r1);
    if (has_next) {
      if constexpr (kHasCpAsync) issue_x(st ^ 1, b0 + WARPS_K);
      if (valid_m && b + WARPS_K < nb) {
        load_blk_u4(strip_ptr + static_cast<size_t>(b + WARPS_K) * BLK_WORDS, r0, r1);
      }
    }

    if (valid_m && b < nb) {
      int32_t c[NT_W][4];
#pragma unroll
      for (int nt = 0; nt < NT_W; ++nt) { c[nt][0] = 0; c[nt][1] = 0; c[nt][2] = 0; c[nt][3] = 0; }

#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t a0, a1, a2, a3;
        txq_smem_decode_16x16_regs<KS>(
            sm.kloop.w[warp] + (2 * ks) * N_WORDS, w0_a, w1_a, sh_a, need1_a, w0_b, w1_b, sh_b, need1_b, a0, a1);
        txq_smem_decode_16x16_regs<KS>(
            sm.kloop.w[warp] + (2 * ks + 1) * N_WORDS, w0_a, w1_a, sh_a, need1_a, w0_b, w1_b, sh_b, need1_b, a2, a3);
        if constexpr (NT_W == 1) {
          uint32_t xb0, xb1;
          const int c16_swz = (ks * 2 + b2_k16) ^ (b2_r_off & 7);
          xq_ldmatrix_x2(xb0, xb1, &sm.kloop.x[st][k_grp][b2_r_off][c16_swz << 4]);
          xq_mma_m16n8k32_s8s8(c[0][0], c[0][1], c[0][2], c[0][3], a0, a1, a2, a3, xb0, xb1);
        } else {
          constexpr int kNP = NT_W / 2;
#pragma unroll
          for (int tp = 0; tp < kNP; ++tp) {
            const int r = tp * 16 + b4_r_off;
            const int c16_swz = (ks * 2 + b4_k16) ^ (r & 7);
            uint32_t xb0, xb1, xb2, xb3;
            xq_ldmatrix_x4(xb0, xb1, xb2, xb3, &sm.kloop.x[st][k_grp][r][c16_swz << 4]);
            xq_mma_m16n8k32_s8s8(c[2 * tp][0], c[2 * tp][1], c[2 * tp][2], c[2 * tp][3], a0, a1, a2, a3, xb0, xb1);
            xq_mma_m16n8k32_s8s8(c[2 * tp + 1][0], c[2 * tp + 1][1], c[2 * tp + 1][2], c[2 * tp + 1][3], a0, a1, a2, a3, xb2, xb3);
          }
        }
      }
      __syncwarp();
#pragma unroll
      for (int nt = 0; nt < NT_W; ++nt) {
        const int lc0 = nt * 8 + 2 * t;
        const float xs0 = sm.kloop.xsc[st][k_grp][lc0];
        const float xs1 = sm.kloop.xsc[st][k_grp][lc0 + 1];
        f_acc[nt][0] = fmaf(static_cast<float>(c[nt][0]), xs0, f_acc[nt][0]);
        f_acc[nt][1] = fmaf(static_cast<float>(c[nt][1]), xs1, f_acc[nt][1]);
        f_acc[nt][2] = fmaf(static_cast<float>(c[nt][2]), xs0, f_acc[nt][2]);
        f_acc[nt][3] = fmaf(static_cast<float>(c[nt][3]), xs1, f_acc[nt][3]);
      }
    }

    if (has_next) {
      if constexpr (kHasCpAsync) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        st ^= 1;
      } else {
        __syncthreads();
        issue_x(0, b0 + WARPS_K);
        __syncthreads();
      }
    }
  }

  if constexpr (WARPS_K == 1) {
    if constexpr (NT_W >= 4) {
      __syncthreads();
    }
    if (valid_m) {
      const int row_base = strip * 16;
      const int row0 = row_base + g;
      const int row1 = row0 + 8;
      const float rs0 = (out_segs.row_scales ? __ldg(out_segs.row_scales + row0) : 1.0f) * out_segs.scale_at(row0);
      const float rs1 = (out_segs.row_scales ? __ldg(out_segs.row_scales + row1) : 1.0f) * out_segs.scale_at(row1);
      if constexpr (NT_W >= 4) {
        float* seg_y = nullptr;
        int seg_ldy = 0, seg_col = 0;
        if (out_segs.nseg <= 1 || row_base + 16 <= out_segs.end_row[0]) {
          seg_y = out_segs.y[0]; seg_ldy = out_segs.ldy[0]; seg_col = row_base;
        } else if (row_base >= out_segs.end_row[0] && row_base + 16 <= out_segs.end_row[1]) {
          seg_y = out_segs.y[1]; seg_ldy = out_segs.ldy[1]; seg_col = row_base - out_segs.end_row[0];
        } else if (out_segs.nseg > 2 && row_base >= out_segs.end_row[1] && row_base + 16 <= out_segs.end_row[2]) {
          seg_y = out_segs.y[2]; seg_ldy = out_segs.ldy[2]; seg_col = row_base - out_segs.end_row[1];
        } else if (out_segs.nseg > 3 && row_base >= out_segs.end_row[2]) {
          seg_y = out_segs.y[3]; seg_ldy = out_segs.ldy[3]; seg_col = row_base - out_segs.end_row[2];
        }
        const bool can_vec4 = (seg_y != nullptr) && ((seg_ldy & 3) == 0) && ((seg_col & 3) == 0) &&
                              ((reinterpret_cast<uintptr_t>(seg_y) & 15u) == 0u);
        if (can_vec4) {
          const int col4 = lane & 3;
          const int lt0 = lane >> 2;
#pragma unroll
          for (int tp = 0; tp < NT_W / 2; ++tp) {
            sm.epi[warp][2 * t][g]             = f_acc[2 * tp][0]     * rs0;
            sm.epi[warp][2 * t + 1][g]         = f_acc[2 * tp][1]     * rs0;
            sm.epi[warp][2 * t][g + 8]         = f_acc[2 * tp][2]     * rs1;
            sm.epi[warp][2 * t + 1][g + 8]     = f_acc[2 * tp][3]     * rs1;
            sm.epi[warp][8 + 2 * t][g]         = f_acc[2 * tp + 1][0] * rs0;
            sm.epi[warp][8 + 2 * t + 1][g]     = f_acc[2 * tp + 1][1] * rs0;
            sm.epi[warp][8 + 2 * t][g + 8]     = f_acc[2 * tp + 1][2] * rs1;
            sm.epi[warp][8 + 2 * t + 1][g + 8] = f_acc[2 * tp + 1][3] * rs1;
            __syncwarp();
            const float4 v0 = *reinterpret_cast<const float4*>(&sm.epi[warp][lt0][col4 * 4]);
            const float4 v1 = *reinterpret_cast<const float4*>(&sm.epi[warp][lt0 + 8][col4 * 4]);
            const int gt0 = n_cta_base + tp * 16 + lt0;
            const int gt1 = gt0 + 8;
            float4* dst0 = (gt0 < M) ? reinterpret_cast<float4*>(seg_y + static_cast<size_t>(gt0) * seg_ldy + seg_col + col4 * 4) : nullptr;
            float4* dst1 = (gt1 < M) ? reinterpret_cast<float4*>(seg_y + static_cast<size_t>(gt1) * seg_ldy + seg_col + col4 * 4) : nullptr;
            if (accumulate) {
              const float4 o0 = dst0 ? *dst0 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
              const float4 o1 = dst1 ? *dst1 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
              if (dst0) *dst0 = make_float4(o0.x + v0.x, o0.y + v0.y, o0.z + v0.z, o0.w + v0.w);
              if (dst1) *dst1 = make_float4(o1.x + v1.x, o1.y + v1.y, o1.z + v1.z, o1.w + v1.w);
            } else {
              if (dst0) *dst0 = v0;
              if (dst1) *dst1 = v1;
            }
            __syncwarp();
          }
          return;
        }
      }
#pragma unroll
      for (int nt = 0; nt < NT_W; ++nt) {
        const int col0 = n_cta_base + nt * 8 + t * 2;
        const int col1 = col0 + 1;
        if (col0 < M) {
          float* y0 = out_segs.ptr(col0, row0);
          float* y1 = out_segs.ptr(col0, row1);
          const float v0 = f_acc[nt][0] * rs0;
          const float v1 = f_acc[nt][2] * rs1;
          *y0 = accumulate ? (*y0 + v0) : v0;
          *y1 = accumulate ? (*y1 + v1) : v1;
        }
        if (col1 < M) {
          float* y0 = out_segs.ptr(col1, row0);
          float* y1 = out_segs.ptr(col1, row1);
          const float v0 = f_acc[nt][1] * rs0;
          const float v1 = f_acc[nt][3] * rs1;
          *y0 = accumulate ? (*y0 + v0) : v0;
          *y1 = accumulate ? (*y1 + v1) : v1;
        }
      }
    }
  } else {
    __syncthreads();
    if (valid_m) {
#pragma unroll
      for (int nt = 0; nt < NT_W; ++nt) {
        const int lc0 = nt * 8 + 2 * t;
        sm.red[wm][k_grp][g][lc0]     = f_acc[nt][0];
        sm.red[wm][k_grp][g][lc0 + 1] = f_acc[nt][1];
        sm.red[wm][k_grp][g + 8][lc0]     = f_acc[nt][2];
        sm.red[wm][k_grp][g + 8][lc0 + 1] = f_acc[nt][3];
      }
    }
    __syncthreads();
    constexpr int TOT_OUT = WARPS_M * 16 * N_CTA;
    for (int idx = tid; idx < TOT_OUT; idx += 128) {
      const int lt = idx & (N_CTA - 1);
      const int r_all = idx >> (NT_W == 1 ? 3 : 4);
      const int w_loc = r_all >> 4;
      const int r_loc = r_all & 15;
      const int g_row = (tile_m * WARPS_M + w_loc) * 16 + r_loc;
      const int g_tok = n_cta_base + lt;
      if (g_row < N && g_tok < M) {
        float tot = 0.0f;
#pragma unroll
        for (int kk = 0; kk < WARPS_K; ++kk) tot += sm.red[w_loc][kk][r_loc][lt];
        const float rs = (out_segs.row_scales ? __ldg(out_segs.row_scales + g_row) : 1.0f) * out_segs.scale_at(g_row);
        float* dst = out_segs.ptr(g_tok, g_row);
        const float val = tot * rs;
        *dst = accumulate ? (*dst + val) : val;
      }
    }
  }
#else
  (void)W_tiles; (void)N; (void)nb; (void)Xq; (void)M; (void)out_segs; (void)accumulate;
#endif
}

template <int KS>
__global__ void __launch_bounds__(256) k_unpack_txq_strip_f16(
    const uint32_t* __restrict__ W_tiles,
    const float* __restrict__ row_scales,
    int r_start, int n_strip, int K,
    __half* __restrict__ dst_f16) {
  constexpr int N_WORDS = 4 * KS;
  const int n_k32 = K >> 5;
  const int n_kt = K >> 4;
  const int s_start = r_start >> 4;
  const int n_strips = n_strip >> 4;
  const int total_st = n_strips * n_k32;
  const int warp = (static_cast<int>(blockIdx.x) * 8) + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  for (int idx = warp; idx < total_st; idx += static_cast<int>(gridDim.x) * 8) {
    const int s_loc = idx / n_k32;
    const int k32 = idx - s_loc * n_k32;
    const int s_g = s_start + s_loc;
    const uint32_t* sp = W_tiles + static_cast<size_t>(s_g) * n_kt * N_WORDS + static_cast<size_t>(k32 * 2) * N_WORDS;
    uint32_t v0 = 0u;
    [[maybe_unused]] uint32_t v1 = 0u;
    if (lane < 2 * N_WORDS) v0 = __ldcs(sp + lane);
    if constexpr (2 * N_WORDS > 32) {
      if (lane < (2 * N_WORDS - 32)) v1 = __ldcs(sp + 32 + lane);
    }
    uint32_t a0, a1, a2, a3;
    txq_warp_decode_16x32_regs<KS>(v0, v1, g, t, a0, a1, a2, a3);

    const int r0_g = s_g * 16 + g;
    const int r1_g = r0_g + 8;
    const float rs0 = row_scales ? __ldg(row_scales + r0_g) : 1.0f;
    const float rs1 = row_scales ? __ldg(row_scales + r1_g) : 1.0f;

    auto write4 = [&](int r_loc, int col, uint32_t s4, float rs) {
      const float f0 = static_cast<float>(static_cast<int8_t>(s4 & 0xFFu)) * rs;
      const float f1 = static_cast<float>(static_cast<int8_t>((s4 >> 8) & 0xFFu)) * rs;
      const float f2 = static_cast<float>(static_cast<int8_t>((s4 >> 16) & 0xFFu)) * rs;
      const float f3 = static_cast<float>(static_cast<int8_t>((s4 >> 24) & 0xFFu)) * rs;
      const __half2 h0 = __floats2half2_rn(f0, f1);
      const __half2 h1 = __floats2half2_rn(f2, f3);
      __half* p = dst_f16 + static_cast<size_t>(r_loc) * K + col;
      *reinterpret_cast<uint2*>(p) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    };
    const int r0_loc = s_loc * 16 + g;
    const int r1_loc = r0_loc + 8;
    write4(r0_loc, k32 * 32 + t * 4,      a0, rs0);
    write4(r1_loc, k32 * 32 + t * 4,      a1, rs1);
    write4(r0_loc, k32 * 32 + 16 + t * 4, a2, rs0);
    write4(r1_loc, k32 * 32 + 16 + t * 4, a3, rs1);
  }
}

#endif  // __CUDACC__

}  // namespace axd::kern::xq_gpu
