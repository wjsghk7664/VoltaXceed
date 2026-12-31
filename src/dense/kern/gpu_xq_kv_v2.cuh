#pragma once
// Native CUDA XQ-KV v2 Kernels (Online Per-Head Mean-Centered + Orthonormal R_128 Spherical Lloyd-Max
// + Unbiased 1-Bit Rademacher QJL Residual Keys for head_dim == 128, bits in {2, 3, 4}).
//
// Wire-format bit-exact with `src/quant/xq/xq_kv.h` (Apache-2.0):
//   - Key  (`TQ{b}+QJL-Centered`): `32/48/64 B` packed spherical codes + `20 B` `qjl5[5]` = `52/68/84 B` per head
//   - Value (`V{b}-Centered`):     `32/48/64 B` packed spherical codes + `2 B` FP16 unit  = `34/50/66 B` per head
//   - Total K+V per 128-dim head:  `86 / 118 / 150 B` vs `512 B` FP16 (`-83.2% / -77.0% / -70.7%` KV VRAM!)
//   - Exact attention identities (frozen per-slot `mu_k` / `mu_v` computed from initial prompt prefill):
//       q . k_t       = (q . mu_k) + q_rot . (k_rot_c) + rn_c * (sq . qjl_sign)
//       sum_t p_t v_t = mu_v + R_128^T(sum_t p_t * v_rot_c_t)    [exact since sum_t p_t == 1]
//   - Zero-spill warp-register FWHT-128 (`H_4 x H_32`); compatible with sm_70 .. sm_121a.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(__CUDACC__)
#include <mma.h>
#endif

#include <cstdint>
#include <cstdlib>

#include "quant/xq/xq_kv.h"

namespace axd::kern::gpu {

// Byte counts per 128-dim head (matches `xq::kv::sphere_lloyd_bytes_128` exactly).
__host__ __device__ inline constexpr int xq_kv2_code_bytes_128(int bits) noexcept {
  return (bits == 2) ? 32 : ((bits == 3) ? 48 : ((bits == 4) ? 64 : 0));
}
__host__ __device__ inline constexpr int xq_kv2_k_bytes_per_head(int bits) noexcept {
  return xq_kv2_code_bytes_128(bits) + 20;  // + 5 * uint32_t (qjl5)
}
__host__ __device__ inline constexpr int xq_kv2_v_bytes_per_head(int bits) noexcept {
  return xq_kv2_code_bytes_128(bits) + 2;   // + 1 * uint16_t (FP16 unit)
}
__host__ __device__ inline constexpr double xq_kv2_avg_bytes_per_elem(int bits) noexcept {
  // Average over K and V (2 * 128 = 256 elements per KV head):
  return static_cast<double>(xq_kv2_k_bytes_per_head(bits) + xq_kv2_v_bytes_per_head(bits)) / 256.0;
}

// Warp-register 128-point orthonormal FWHT (32 lanes x 4 elems/lane: v[w] = element `w * 32 + lane`).
// Exact tensor factorization H_128 = H_4 x H_32 scaled by 1/sqrt(128).
__device__ __forceinline__ void xq_kv2_fwht128_warp(float v[4], int lane) {
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    float x = v[w];
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
      const float o = __shfl_xor_sync(0xFFFFFFFFu, x, s);
      x = ((lane & s) == 0) ? (x + o) : (o - x);
    }
    v[w] = x;
  }
  // Stage 5 (stride 32): pairs (0,1) and (2,3)
  const float a0 = v[0] + v[1];
  const float a1 = v[0] - v[1];
  const float a2 = v[2] + v[3];
  const float a3 = v[2] - v[3];
  // Stage 6 (stride 64): pairs (0,2) and (1,3)
  constexpr float kInv = xq::kInvSqrt128;
  v[0] = (a0 + a2) * kInv;
  v[1] = (a1 + a3) * kInv;
  v[2] = (a0 - a2) * kInv;
  v[3] = (a1 - a3) * kInv;
}

__device__ __forceinline__ void xq_kv2_rot128_fwd_warp(float v[4], int lane) {
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    if ((xq::sign128_word(w) >> lane) & 1u) v[w] = -v[w];
  }
  xq_kv2_fwht128_warp(v, lane);
}

__device__ __forceinline__ void xq_kv2_rot128_inv_warp(float v[4], int lane) {
  xq_kv2_fwht128_warp(v, lane);
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    if ((xq::sign128_word(w) >> lane) & 1u) v[w] = -v[w];
  }
}

template <int BITS>
__device__ __forceinline__ uint8_t xq_kv2_nearest_centroid_shfl(float z, float c_lut) {
  int idx = 0;
  if constexpr (BITS == 2) {
    const float m12 = 0.5f * (__shfl_sync(0xFFFFFFFFu, c_lut, 1) + __shfl_sync(0xFFFFFFFFu, c_lut, 2));
    idx = (z > m12) ? 2 : 0;
    const float m_leaf = 0.5f * (__shfl_sync(0xFFFFFFFFu, c_lut, idx) + __shfl_sync(0xFFFFFFFFu, c_lut, idx + 1));
    if (z > m_leaf) idx += 1;
  } else if constexpr (BITS == 3) {
    const float m34 = 0.5f * (__shfl_sync(0xFFFFFFFFu, c_lut, 3) + __shfl_sync(0xFFFFFFFFu, c_lut, 4));
    idx = (z > m34) ? 4 : 0;
    const float m2 = 0.5f * (__shfl_sync(0xFFFFFFFFu, c_lut, idx + 1) + __shfl_sync(0xFFFFFFFFu, c_lut, idx + 2));
    if (z > m2) idx += 2;
    const float m1 = 0.5f * (__shfl_sync(0xFFFFFFFFu, c_lut, idx) + __shfl_sync(0xFFFFFFFFu, c_lut, idx + 1));
    if (z > m1) idx += 1;
  } else {
    const float m78 = 0.5f * (__shfl_sync(0xFFFFFFFFu, c_lut, 7) + __shfl_sync(0xFFFFFFFFu, c_lut, 8));
    idx = (z > m78) ? 8 : 0;
    const float m4 = 0.5f * (__shfl_sync(0xFFFFFFFFu, c_lut, idx + 3) + __shfl_sync(0xFFFFFFFFu, c_lut, idx + 4));
    if (z > m4) idx += 4;
    const float m2 = 0.5f * (__shfl_sync(0xFFFFFFFFu, c_lut, idx + 1) + __shfl_sync(0xFFFFFFFFu, c_lut, idx + 2));
    if (z > m2) idx += 2;
    const float m1 = 0.5f * (__shfl_sync(0xFFFFFFFFu, c_lut, idx) + __shfl_sync(0xFFFFFFFFu, c_lut, idx + 1));
    if (z > m1) idx += 1;
  }
  return static_cast<uint8_t>(idx);
}

// Coalesced warp-wide load + shuffle unpack for 128-dim spherical codes (1 cacheline transaction per head!):
template <int BITS>
__device__ __forceinline__ void xq_kv2_load_unpack_4(const uint8_t* codes, int lane, uint8_t out4[4]) {
  if constexpr (BITS == 2) {
    const uint32_t b = static_cast<uint32_t>(__ldg(&codes[lane]));
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int idx = w * 32 + lane;
      const uint32_t bw = __shfl_sync(0xFFFFFFFFu, b, idx >> 2);
      out4[w] = static_cast<uint8_t>((bw >> ((idx & 3) * 2)) & 3u);
    }
  } else if constexpr (BITS == 3) {
    const uint32_t* wptr = reinterpret_cast<const uint32_t*>(codes);
    const uint32_t w32 = (lane < 12) ? __ldg(&wptr[lane]) : 0u;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int bit = (w * 32 + lane) * 3;
      const int wi = bit >> 5;
      const int sh = bit & 31;
      const uint32_t v0 = __shfl_sync(0xFFFFFFFFu, w32, wi);
      const uint32_t v1 = __shfl_sync(0xFFFFFFFFu, w32, (wi + 1 < 12) ? (wi + 1) : 0);
      const uint32_t raw = (sh <= 29) ? (v0 >> sh) : ((v0 >> sh) | (v1 << (32 - sh)));
      out4[w] = static_cast<uint8_t>(raw & 7u);
    }
  } else {
    const uint16_t* hptr = reinterpret_cast<const uint16_t*>(codes);
    const uint32_t h16 = static_cast<uint32_t>(__ldg(&hptr[lane]));
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int idx = w * 32 + lane;
      const uint32_t hw = __shfl_sync(0xFFFFFFFFu, h16, idx >> 2);
      out4[w] = static_cast<uint8_t>((hw >> ((idx & 3) * 4)) & 15u);
    }
  }
}

// Fast Roofline Per-KV-Head Mean (`8` CTAs/head x `16` M-stripes x `16` contiguous dims, deterministic FP32 tree reduction).
// Eliminates the 8-CTA serial FP64 loop (`665 us -> ~12 us` on H100 5K prefill, 100% coalesced 32B sectors!).
static __global__ void __launch_bounds__(256) k_xq_kv2_compute_head_means_fast(
    const __half* __restrict__ d_k_f16_tmp,
    const __half* __restrict__ d_v_f16_tmp,
    int M, int n_head_kv,
    float* __restrict__ d_mu_k,
    float* __restrict__ d_mu_v) {
  const int blk = static_cast<int>(blockIdx.x);
  const int hkv = blk >> 3;
  const int d_grp = blk & 7;
  const int tid = static_cast<int>(threadIdx.x);
  const int m_lane = tid >> 4;  // 0..15
  const int d_loc = tid & 15;   // 0..15
  const int d = (d_grp << 4) + d_loc;
  if (hkv >= n_head_kv) return;
  const size_t out_off = static_cast<size_t>(hkv) * 128 + d;
  if (M < 4) {
    if (m_lane == 0) {
      d_mu_k[out_off] = 0.0f;
      d_mu_v[out_off] = 0.0f;
    }
    return;
  }
  const size_t stride = static_cast<size_t>(n_head_kv) * 128ull;
  const size_t base = static_cast<size_t>(hkv) * 128ull + d;
  float sk = 0.0f, sv = 0.0f;
  for (int m = m_lane; m < M; m += 16) {
    const size_t off = static_cast<size_t>(m) * stride + base;
    sk += __half2float(__ldg(d_k_f16_tmp + off));
    sv += __half2float(__ldg(d_v_f16_tmp + off));
  }
  __shared__ float sm_k[16][16];
  __shared__ float sm_v[16][16];
  sm_k[m_lane][d_loc] = sk;
  sm_v[m_lane][d_loc] = sv;
  __syncthreads();
  if (m_lane == 0) {
    float tk = 0.0f, tv = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      tk += sm_k[i][d_loc];
      tv += sm_v[i][d_loc];
    }
    const float inv = 1.0f / static_cast<float>(M);
    d_mu_k[out_off] = tk * inv;
    d_mu_v[out_off] = tv * inv;
  }
}

static __global__ void __launch_bounds__(256) k_xq_kv2_compute_head_means_batch_fast(
    const __half* __restrict__ d_k_f16_tmp,
    const __half* __restrict__ d_v_f16_tmp,
    const BatchSeqDesc* __restrict__ d_seqs,
    int n_seqs, int n_head_kv, int kv_slot_stride, bool use_paged,
    float* __restrict__ d_mu_k,
    float* __restrict__ d_mu_v) {
  const int blk = static_cast<int>(blockIdx.x);
  const int hkv = blk >> 3;
  const int d_grp = blk & 7;
  const int s = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int m_lane = tid >> 4;
  const int d_loc = tid & 15;
  const int d = (d_grp << 4) + d_loc;
  if (hkv >= n_head_kv || s >= n_seqs) return;
  const BatchSeqDesc sd = d_seqs[s];
  if (sd.prefix_len != 0) return;
  const int sid = use_paged ? sd.kv_base : (kv_slot_stride > 0 ? (sd.kv_base / kv_slot_stride) : 0);
  const size_t out_off = (static_cast<size_t>(sid) * n_head_kv + hkv) * 128 + d;
  if (sd.tok_count < 4) {
    if (m_lane == 0) {
      d_mu_k[out_off] = 0.0f;
      d_mu_v[out_off] = 0.0f;
    }
    return;
  }
  const size_t stride = static_cast<size_t>(n_head_kv) * 128ull;
  const size_t base = static_cast<size_t>(hkv) * 128ull + d;
  float sk = 0.0f, sv = 0.0f;
  for (int j = m_lane; j < sd.tok_count; j += 16) {
    const size_t off = static_cast<size_t>(sd.tok_offset + j) * stride + base;
    sk += __half2float(__ldg(d_k_f16_tmp + off));
    sv += __half2float(__ldg(d_v_f16_tmp + off));
  }
  __shared__ float sm_k[16][16];
  __shared__ float sm_v[16][16];
  sm_k[m_lane][d_loc] = sk;
  sm_v[m_lane][d_loc] = sv;
  __syncthreads();
  if (m_lane == 0) {
    float tk = 0.0f, tv = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      tk += sm_k[i][d_loc];
      tv += sm_v[i][d_loc];
    }
    const float inv = 1.0f / static_cast<float>(sd.tok_count);
    d_mu_k[out_off] = tk * inv;
    d_mu_v[out_off] = tv * inv;
  }
}

inline void launch_xq_kv2_compute_head_means(
    cudaStream_t stream,
    const __half* d_k_f16_tmp, const __half* d_v_f16_tmp,
    int M, int n_head_kv, float* d_mu_k, float* d_mu_v) {
  if (n_head_kv <= 0) return;
  k_xq_kv2_compute_head_means_fast<<<static_cast<unsigned>(n_head_kv * 8), 256, 0, stream>>>(
      d_k_f16_tmp, d_v_f16_tmp, M, n_head_kv, d_mu_k, d_mu_v);
}

inline void launch_xq_kv2_compute_head_means_batch(
    cudaStream_t stream,
    const __half* d_k_f16_tmp, const __half* d_v_f16_tmp,
    const BatchSeqDesc* d_seqs, int n_seqs, int n_head_kv, int kv_slot_stride, bool use_paged,
    float* d_mu_k, float* d_mu_v) {
  if (n_head_kv <= 0 || n_seqs <= 0) return;
  k_xq_kv2_compute_head_means_batch_fast<<<
      dim3(static_cast<unsigned>(n_head_kv * 8), static_cast<unsigned>(n_seqs)),
      256, 0, stream>>>(
      d_k_f16_tmp, d_v_f16_tmp, d_seqs, n_seqs, n_head_kv, kv_slot_stride, use_paged, d_mu_k, d_mu_v);
}

// Computes frozen per-KV-head mean `mu_k` / `mu_v` `[n_head_kv, 128]` from an initial prompt prefill chunk (`M >= 4`).
// When `M < 4`, zeroes `mu_k` / `mu_v` so single-token cold starts never overfit the center to 1 token.
static __global__ void __launch_bounds__(128) k_xq_kv2_compute_head_means(
    const __half* __restrict__ d_k_f16_tmp,
    const __half* __restrict__ d_v_f16_tmp,
    int M, int n_head_kv,
    float* __restrict__ d_mu_k,
    float* __restrict__ d_mu_v) {
  const int hkv = static_cast<int>(blockIdx.x);
  const int d = static_cast<int>(threadIdx.x);
  if (hkv >= n_head_kv || d >= 128) return;
  const size_t out_off = static_cast<size_t>(hkv) * 128 + d;
  if (M < 4) {
    d_mu_k[out_off] = 0.0f;
    d_mu_v[out_off] = 0.0f;
    return;
  }
  double sk = 0.0, sv = 0.0;
  for (int m = 0; m < M; ++m) {
    const size_t off = (static_cast<size_t>(m) * n_head_kv + hkv) * 128 + d;
    sk += static_cast<double>(__half2float(d_k_f16_tmp[off]));
    sv += static_cast<double>(__half2float(d_v_f16_tmp[off]));
  }
  const double inv = 1.0 / static_cast<double>(M);
  d_mu_k[out_off] = static_cast<float>(sk * inv);
  d_mu_v[out_off] = static_cast<float>(sv * inv);
}

// Batched variant of `k_xq_kv2_compute_head_means` for `prefill_batch`:
// Initializes per-slot `mu_k` / `mu_v` ONLY for sequences with `sd.prefix_len == 0`, preserving
// already-frozen means on continuing chunked-prefill slots. Bit-identical to single-slot init.
static __global__ void __launch_bounds__(128) k_xq_kv2_compute_head_means_batch(
    const __half* __restrict__ d_k_f16_tmp,
    const __half* __restrict__ d_v_f16_tmp,
    const BatchSeqDesc* __restrict__ d_seqs,
    int n_seqs, int n_head_kv, int kv_slot_stride, bool use_paged,
    float* __restrict__ d_mu_k,
    float* __restrict__ d_mu_v) {
  const int hkv = static_cast<int>(blockIdx.x);
  const int s = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  if (hkv >= n_head_kv || s >= n_seqs || d >= 128) return;
  const BatchSeqDesc sd = d_seqs[s];
  if (sd.prefix_len != 0) return;
  const int sid = use_paged ? sd.kv_base : (kv_slot_stride > 0 ? (sd.kv_base / kv_slot_stride) : 0);
  const size_t out_off = (static_cast<size_t>(sid) * n_head_kv + hkv) * 128 + d;
  if (sd.tok_count < 4) {
    d_mu_k[out_off] = 0.0f;
    d_mu_v[out_off] = 0.0f;
    return;
  }
  double sk = 0.0, sv = 0.0;
  for (int j = 0; j < sd.tok_count; ++j) {
    const size_t off = (static_cast<size_t>(sd.tok_offset + j) * n_head_kv + hkv) * 128 + d;
    sk += static_cast<double>(__half2float(d_k_f16_tmp[off]));
    sv += static_cast<double>(__half2float(d_v_f16_tmp[off]));
  }
  const double inv = 1.0 / static_cast<double>(sd.tok_count);
  d_mu_k[out_off] = static_cast<float>(sk * inv);
  d_mu_v[out_off] = static_cast<float>(sv * inv);
}

// Encodes FP16 KV tmp rows into bit-exact XQ-KV v2 cache (`k_codes`, `k_qjl5`, `v_codes`, `v_unit`).
// Supports any `head_dim = 128 * B` (`B in {1, 2, 4}`) by passing `n_sub_kv = n_head_kv * B`.
// Layout per row (`slot`):
//   - `d_k_codes`: `[rows, n_sub_kv, code_bytes]` uint8_t
//   - `d_k_qjl5`:  `[rows, n_sub_kv, 5]`          uint32_t  (`qjl5[0..3]` signs, `qjl5[4] = f16(unit) | f16(rn_c)<<16`)
//   - `d_v_codes`: `[rows, n_sub_kv, code_bytes]` uint8_t
//   - `d_v_unit`:  `[rows, n_sub_kv]`             uint16_t  (`f16(unit)`)
// One warp (32 lanes) encodes one `(m, sh)` 128-dim sub-head pair; 8 warps/CTA -> 1 KiB SMEM for exact byte packing.
template <int BITS>
static __global__ void __launch_bounds__(256) k_xq_kv2_quantize_write(
    const __half* __restrict__ d_k_f16_tmp,
    const __half* __restrict__ d_v_f16_tmp,
    const float* __restrict__ d_mu_k,   // [max_slots, n_sub_kv, 128] or nullptr
    const float* __restrict__ d_mu_v,   // [max_slots, n_sub_kv, 128] or nullptr
    int M, int n_head_kv,
    bool is_sliding, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    uint8_t* __restrict__ d_k_codes,
    uint32_t* __restrict__ d_k_qjl5,
    uint8_t* __restrict__ d_v_codes,
    uint16_t* __restrict__ d_v_unit,
    const BatchSeqDesc* __restrict__ seqs = nullptr,
    const int32_t* __restrict__ tok_seq_id = nullptr,
    int kv_slot_stride = 0,
    bool use_paged = false,
    const int32_t* __restrict__ block_tables = nullptr,
    int block_table_stride = 0,
    const int32_t* __restrict__ batch_slot_ids = nullptr,
    int single_slot_id = 0) {
  constexpr int kCodeB = xq_kv2_code_bytes_128(BITS);
  __shared__ uint8_t sm_q[8][128];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float c_lut = (lane < (1 << BITS)) ? xq::kv::sphere_lloyd_centroid(BITS, static_cast<uint8_t>(lane)) : 0.0f;
  const int total_items = M * n_head_kv;

  auto pack_smem = [&](uint8_t* dst_codes) {
    __syncwarp();
    if constexpr (BITS == 2) {
      const int i = lane;
      dst_codes[i] = static_cast<uint8_t>((sm_q[warp][4 * i + 0] & 3u) |
                                          ((sm_q[warp][4 * i + 1] & 3u) << 2) |
                                          ((sm_q[warp][4 * i + 2] & 3u) << 4) |
                                          ((sm_q[warp][4 * i + 3] & 3u) << 6));
    } else if constexpr (BITS == 3) {
      if (lane < 16) {
        const int g = lane;
        uint32_t w24 = 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) w24 |= (static_cast<uint32_t>(sm_q[warp][8 * g + j] & 7u) << (3 * j));
        dst_codes[3 * g + 0] = static_cast<uint8_t>(w24 & 0xFFu);
        dst_codes[3 * g + 1] = static_cast<uint8_t>((w24 >> 8) & 0xFFu);
        dst_codes[3 * g + 2] = static_cast<uint8_t>((w24 >> 16) & 0xFFu);
      }
    } else {
      // BITS == 4: 64 bytes -> 2 bytes per lane
      const int i0 = lane;
      const int i1 = lane + 32;
      dst_codes[i0] = static_cast<uint8_t>((sm_q[warp][2 * i0] & 0xFu) | ((sm_q[warp][2 * i0 + 1] & 0xFu) << 4));
      dst_codes[i1] = static_cast<uint8_t>((sm_q[warp][2 * i1] & 0xFu) | ((sm_q[warp][2 * i1 + 1] & 0xFu) << 4));
    }
    __syncwarp();
  };

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < total_items; item += static_cast<int>(gridDim.x) * 8) {
    const int m = item / n_head_kv;
    const int hkv = item - m * n_head_kv;
    const int pos = positions[m];
    int dst_slot = 0;
    int mu_slot = single_slot_id;
    if (batch_slot_ids != nullptr) {
      const int sid = batch_slot_ids[m];
      mu_slot = sid;
      if (block_tables != nullptr && block_table_stride > 0) {
        const int bid = block_tables[sid * block_table_stride + (pos >> 4)];
        if (bid < 0) continue;
        dst_slot = (bid << 4) + (pos & 15);
      } else {
        dst_slot = sid * kv_slot_stride + (is_sliding ? (pos % kv_ring_cap) : pos);
      }
    } else {
      if (kv_slots != nullptr) {
        dst_slot = kv_slots[m];
      } else if (block_tables != nullptr && block_table_stride > 0) {
        const int bid = block_tables[single_slot_id * block_table_stride + (pos >> 4)];
        if (bid < 0) continue;
        dst_slot = (bid << 4) + (pos & 15);
      } else {
        dst_slot = is_sliding ? (pos % kv_ring_cap) : pos;
      }
      if (seqs != nullptr && tok_seq_id != nullptr) {
        mu_slot = use_paged
                      ? seqs[tok_seq_id[m]].kv_base
                      : (kv_slot_stride > 0 ? (seqs[tok_seq_id[m]].kv_base / kv_slot_stride) : 0);
      }
    }
    const size_t head_idx = static_cast<size_t>(dst_slot) * n_head_kv + hkv;

    const __half* kh_in = d_k_f16_tmp + (static_cast<size_t>(m) * n_head_kv + hkv) * 128;
    const __half* vh_in = d_v_f16_tmp + (static_cast<size_t>(m) * n_head_kv + hkv) * 128;
    const float* muk = d_mu_k ? (d_mu_k + (static_cast<size_t>(mu_slot) * n_head_kv + hkv) * 128) : nullptr;
    const float* muv = d_mu_v ? (d_mu_v + (static_cast<size_t>(mu_slot) * n_head_kv + hkv) * 128) : nullptr;

    uint8_t* kc_dst = d_k_codes + head_idx * kCodeB;
    uint32_t* kq_dst = d_k_qjl5 + head_idx * 5;
    uint8_t* vc_dst = d_v_codes + head_idx * kCodeB;
    uint16_t* vu_dst = d_v_unit + head_idx;

    // --- 1. Key: Mean-Centered + R_128 + Spherical Lloyd-Max + Unbiased 1-Bit Rademacher QJL ---
    float kr[4];
    float n2_k = 0.0f;
    bool ok_k = true;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int idx = w * 32 + lane;
      const float val = __half2float(kh_in[idx]) - (muk ? muk[idx] : 0.0f);
      if (!isfinite(val)) ok_k = false;
      kr[w] = val;
      n2_k += val * val;
    }
    ok_k = (__all_sync(0xFFFFFFFFu, ok_k) != 0);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) n2_k += __shfl_xor_sync(0xFFFFFFFFu, n2_k, s);
    const float k_unit_raw = sqrtf(n2_k) * xq::kInvSqrt128;
    const uint16_t h_kunit = (ok_k && isfinite(k_unit_raw) && k_unit_raw > 1e-12f) ? xq::f32_to_f16(k_unit_raw) : 0u;
    const float eff_kunit = xq::f16_to_f32(h_kunit);

    if (!ok_k || !(eff_kunit > 0.0f)) {
      if (lane < kCodeB) kc_dst[lane] = 0u;
      if constexpr (BITS == 3) {
        if (lane < 16) kc_dst[32 + lane] = 0u;
      } else if constexpr (BITS == 4) {
        kc_dst[32 + lane] = 0u;
      }
      if (lane < 5) kq_dst[lane] = 0u;
    } else {
      xq_kv2_rot128_fwd_warp(kr, lane);
      const float inv_ku = 1.0f / eff_kunit;
      float r[4];
      float r2 = 0.0f;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const uint8_t qi = xq_kv2_nearest_centroid_shfl<BITS>(kr[w] * inv_ku, c_lut);
        sm_q[warp][w * 32 + lane] = qi;
        const float rv = kr[w] - __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(qi)) * eff_kunit;
        r[w] = rv;
        r2 += rv * rv;
      }
      pack_smem(kc_dst);
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) r2 += __shfl_xor_sync(0xFFFFFFFFu, r2, s);
#pragma unroll
      for (int w = 0; w < 4; ++w) r[w] *= xq::kv::qjl_rademacher(w * 32 + lane);
      xq_kv2_fwht128_warp(r, lane);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, r[w] >= 0.0f);
        if (lane == 0) kq_dst[w] = mask;
      }
      if (lane == 0) {
        const float rn_c = xq::kv::kQjlConst128 * sqrtf(r2);
        const uint16_t h_rn = isfinite(rn_c) ? xq::f32_to_f16(rn_c) : 0u;
        kq_dst[4] = static_cast<uint32_t>(h_kunit) | (static_cast<uint32_t>(h_rn) << 16);
      }
    }

    // --- 2. Value: Mean-Centered + R_128 + Spherical Lloyd-Max ---
    float vr[4];
    float n2_v = 0.0f;
    bool ok_v = true;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int idx = w * 32 + lane;
      const float val = __half2float(vh_in[idx]) - (muv ? muv[idx] : 0.0f);
      if (!isfinite(val)) ok_v = false;
      vr[w] = val;
      n2_v += val * val;
    }
    ok_v = (__all_sync(0xFFFFFFFFu, ok_v) != 0);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) n2_v += __shfl_xor_sync(0xFFFFFFFFu, n2_v, s);
    const float v_unit_raw = sqrtf(n2_v) * xq::kInvSqrt128;
    const uint16_t h_vunit = (ok_v && isfinite(v_unit_raw) && v_unit_raw > 1e-12f) ? xq::f32_to_f16(v_unit_raw) : 0u;
    const float eff_vunit = xq::f16_to_f32(h_vunit);

    if (!ok_v || !(eff_vunit > 0.0f)) {
      if (lane < kCodeB) vc_dst[lane] = 0u;
      if constexpr (BITS == 3) {
        if (lane < 16) vc_dst[32 + lane] = 0u;
      } else if constexpr (BITS == 4) {
        vc_dst[32 + lane] = 0u;
      }
      if (lane == 0) *vu_dst = 0u;
    } else {
      xq_kv2_rot128_fwd_warp(vr, lane);
      const float inv_vu = 1.0f / eff_vunit;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        sm_q[warp][w * 32 + lane] = xq_kv2_nearest_centroid_shfl<BITS>(vr[w] * inv_vu, c_lut);
      }
      pack_smem(vc_dst);
      if (lane == 0) *vu_dst = h_vunit;
    }
  }
}

// Universal XQ-KV v2 FlashAttention (`head_dim == 128`, `BITS in {2, 3, 4}`):
// Supports single-seq decode/prefill/tree AND multi-seq batched/paged KV.
// Register-pinned `qr[4]`, `sq[4]`, `or_acc[4]` -> 0 inner-loop SMEM reads!
template <int BITS>
static __global__ void __launch_bounds__(256) k_flash_attention_xq_kv2(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_codes,
    const uint32_t* __restrict__ k_qjl5,
    const uint8_t* __restrict__ v_codes,
    const uint16_t* __restrict__ v_unit,
    const float* __restrict__ mu_k,    // [n_head_kv, 128] or nullptr
    const float* __restrict__ mu_v,    // [n_head_kv, 128] or nullptr
    const BatchSeqDesc* __restrict__ seqs,
    const int32_t* __restrict__ tok_seq_id,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const int32_t* __restrict__ block_tables = nullptr,
    int block_table_stride = 0,
    const int32_t* __restrict__ prefix_len_ptr = nullptr,
    const int32_t* __restrict__ vision_block_id = nullptr,
    int kv_slot_stride = 0,
    const int32_t* __restrict__ batch_slot_ids = nullptr,
    int single_slot_id = 0) {
  constexpr int kWarps = 8;
  constexpr int kCodeB = xq_kv2_code_bytes_128(BITS);
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ float s_out[kWarps][128];
  __shared__ float s_qr[128];
  __shared__ float s_sq[128];
  __shared__ float s_qmu;

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;
  // 1-cycle warp-register centroid LUT (`SHFL.IDX`): O(1) for 2/3/4-bit, zero SMEM/local spills!
  const float c_lut = (lane < (1 << BITS)) ? xq::kv::sphere_lloyd_centroid(BITS, static_cast<uint8_t>(lane)) : 0.0f;

  const int eff_pref = (seqs == nullptr && batch_slot_ids == nullptr && prefix_len_ptr != nullptr)
                           ? prefix_len_ptr[0]
                           : prefix_len;
  BatchSeqDesc sd;
  int mu_slot = single_slot_id;
  if (batch_slot_ids != nullptr) {
    const int sid = batch_slot_ids[m];
    const int p_m = positions[m];
    mu_slot = sid;
    const int kv_b = (block_table_stride > 0 && block_tables != nullptr) ? sid : (sid * kv_slot_stride);
    sd = BatchSeqDesc{m, 1, kv_b, p_m};
  } else if (seqs != nullptr) {
    sd = seqs[tok_seq_id[m]];
    mu_slot = (block_table_stride > 0 && block_tables != nullptr)
                  ? sd.kv_base
                  : (kv_slot_stride > 0 ? (sd.kv_base / kv_slot_stride) : 0);
  } else {
    const int kv_b = (block_table_stride > 0 && block_tables != nullptr) ? single_slot_id : 0;
    sd = BatchSeqDesc{0, M, kv_b, eff_pref};
  }
  const int m_local = m - sd.tok_offset;

  const float* q_src = q + (static_cast<size_t>(m) * n_head + h) * 128;
  const float* muk = mu_k ? (mu_k + (static_cast<size_t>(mu_slot) * n_head_kv + hkv) * 128) : nullptr;
  const float* muv = mu_v ? (mu_v + (static_cast<size_t>(mu_slot) * n_head_kv + hkv) * 128) : nullptr;

  // Hoist q_mu = q . mu_k (only needed when softcap > 0; exact softmax shift-invariance cancels q_mu when softcap <= 0),
  // q_rot = R_128(q), and sq = FWHT_128(q_rot * rademacher) to warp 0 ONCE per CTA!
  float qr[4];
  float sq[4];
  if (warp == 0) {
    const bool need_qmu = (softcap > 0.0f && muk != nullptr);
    float q_mu0 = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int idx = w * 32 + lane;
      const float qv = __ldg(&q_src[idx]);
      qr[w] = qv;
      if (need_qmu) q_mu0 = __fmaf_rn(qv, __ldg(&muk[idx]), q_mu0);
    }
    if (need_qmu) {
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) q_mu0 += __shfl_xor_sync(0xFFFFFFFFu, q_mu0, s);
    }
    if (lane == 0) s_qmu = q_mu0;
    xq_kv2_rot128_fwd_warp(qr, lane);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      s_qr[w * 32 + lane] = qr[w];
      sq[w] = qr[w] * xq::kv::qjl_rademacher(w * 32 + lane);
    }
    xq_kv2_fwht128_warp(sq, lane);
#pragma unroll
    for (int w = 0; w < 4; ++w) s_sq[w * 32 + lane] = sq[w];
  }
  __syncthreads();
  const float q_mu = s_qmu;
  if (warp != 0) {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      qr[w] = s_qr[w * 32 + lane];
      sq[w] = s_sq[w * 32 + lane];
    }
  }

  const int pos_m = positions ? positions[m] : (sd.prefix_len + m_local);
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(sd.prefix_len, pos_m + 1);

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float or_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  auto attend_slot = [&](int slot) {
    const size_t h_off = static_cast<size_t>(slot) * n_head_kv + hkv;
    const uint8_t* kc = k_codes + h_off * kCodeB;
    const uint32_t* kq = k_qjl5 + h_off * 5;
    const uint8_t* vc = v_codes + h_off * kCodeB;
    const uint16_t vu_h = __ldg(&v_unit[h_off]);

    // Coalesced 20 B QJL header load (lanes 0..4) + 1-cycle warp broadcast
    const uint32_t qjl_lane = (lane < 5) ? __ldg(&kq[lane]) : 0u;
    const uint32_t meta = __shfl_sync(0xFFFFFFFFu, qjl_lane, 4);
    const float eff_ku = xq::f16_to_f32(static_cast<uint16_t>(meta & 0xFFFFu));
    const float rn_c = xq::f16_to_f32(static_cast<uint16_t>(meta >> 16));

    float dot_base = 0.0f;
    float dot_qjl = 0.0f;
    if (eff_ku > 0.0f || rn_c > 0.0f) {
      uint8_t kq4[4];
      xq_kv2_load_unpack_4<BITS>(kc, lane, kq4);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float ck = __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(kq4[w]));
        dot_base = __fmaf_rn(qr[w], ck, dot_base);
        const uint32_t bits_w = __shfl_sync(0xFFFFFFFFu, qjl_lane, w);
        dot_qjl += ((bits_w >> lane) & 1u) ? sq[w] : -sq[w];
      }
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
        dot_base += __shfl_xor_sync(0xFFFFFFFFu, dot_base, s);
        dot_qjl += __shfl_xor_sync(0xFFFFFFFFu, dot_qjl, s);
      }
    }
    float dot = (q_mu + eff_ku * dot_base + rn_c * dot_qjl) * attn_scale;
    if (softcap > 0.0f) dot = softcap * fast_tanhf(dot / softcap);
    const float m_new = fmaxf(m_max, dot);
    const float alpha = __expf(m_max - m_new);
    const float beta = __expf(dot - m_new);
    l_sum = l_sum * alpha + beta;

    const float eff_vu = xq::f16_to_f32(vu_h);
    const float bv = beta * eff_vu;
    uint8_t vq4[4];
    xq_kv2_load_unpack_4<BITS>(vc, lane, vq4);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float cv = __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(vq4[w]));
      or_acc[w] = __fmaf_rn(bv, cv, or_acc[w] * alpha);
    }
    m_max = m_new;
  };

  for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
    int slot = sd.kv_base + (is_sliding ? (t % kv_ring_cap) : t);
    if (block_table_stride > 0 && block_tables != nullptr) {
      const int bid = block_tables[sd.kv_base * block_table_stride + (t >> 4)];
      if (bid < 0) continue;
      slot = (bid << 4) + (t & 15);
    }
    attend_slot(slot);
  }

  const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
  const int vb_m = (vision_block_id != nullptr && tree_mask == nullptr && seqs == nullptr) ? vision_block_id[m] : -1;
  for (int j = warp; j < sd.tok_count; j += kWarps) {
    const int pos_j = positions ? positions[sd.tok_offset + j] : (sd.prefix_len + j);
    bool visible = false;
    if (tree_mask) {
      visible = (((mask_m >> j) & 1u) != 0u) && (pos_j >= min_pos);
    } else if (vision_block_id != nullptr && seqs == nullptr) {
      const int vb_j = vision_block_id[j];
      visible = model::gemma4_flash_prefill_mask_allows(
          pos_j, pos_m, min_pos, pos_j + 1, vb_m, vb_j, is_sliding, sliding_window);
    } else {
      visible = (j <= m_local) && (pos_j >= min_pos);
    }
    if (visible) {
      int slot;
      if (kv_slots) {
        slot = kv_slots[sd.tok_offset + j];
      } else if (block_table_stride > 0 && block_tables != nullptr) {
        const int bid = block_tables[sd.kv_base * block_table_stride + (pos_j >> 4)];
        if (bid < 0) continue;
        slot = (bid << 4) + (pos_j & 15);
      } else {
        slot = sd.kv_base + (is_sliding ? (pos_j % kv_ring_cap) : pos_j);
      }
      attend_slot(slot);
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
#pragma unroll
  for (int w = 0; w < 4; ++w) s_out[warp][w * 32 + lane] = or_acc[w];
  __syncthreads();

  if (warp == 0) {
    float g_max = -1e30f;
#pragma unroll
    for (int wp = 0; wp < kWarps; ++wp) if (s_sum[wp] > 0.0f) g_max = fmaxf(g_max, s_max[wp]);
    float g_sum = 0.0f;
    float w_scale[kWarps];
#pragma unroll
    for (int wp = 0; wp < kWarps; ++wp) {
      w_scale[wp] = (s_sum[wp] > 0.0f) ? __expf(s_max[wp] - g_max) : 0.0f;
      g_sum += s_sum[wp] * w_scale[wp];
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float val[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      float acc = 0.0f;
#pragma unroll
      for (int wp = 0; wp < kWarps; ++wp) acc = __fmaf_rn(s_out[wp][w * 32 + lane], w_scale[wp], acc);
      val[w] = acc * inv_sum;
    }
    xq_kv2_rot128_inv_warp(val, lane);
    float* dst = attn_out + (static_cast<size_t>(m) * n_head + h) * 128;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int idx = w * 32 + lane;
      dst[idx] = val[w] + ((g_sum > 0.0f && muv) ? __ldg(&muv[idx]) : 0.0f);
    }
  }
}

// Multi-block XQ-KV v2 FlashAttention for `head_dim = 128 * B` (`B = 2` -> D=256, `B = 4` -> D=512, Gemma-4).
// Uses exact blockwise R_128 + spherical Lloyd-Max + QJL with SMEM staging (`10.1 KiB` D=256, `20.1 KiB` D=512; 0 spills!).
template <int BITS, int B>
static __global__ void __launch_bounds__(256) k_flash_attention_xq_kv2_multi(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_codes,
    const uint32_t* __restrict__ k_qjl5,
    const uint8_t* __restrict__ v_codes,
    const uint16_t* __restrict__ v_unit,
    const float* __restrict__ mu_k,    // [max_slots, n_head_kv * B, 128] or nullptr
    const float* __restrict__ mu_v,    // [max_slots, n_head_kv * B, 128] or nullptr
    const BatchSeqDesc* __restrict__ seqs,
    const int32_t* __restrict__ tok_seq_id,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const int32_t* __restrict__ block_tables = nullptr,
    int block_table_stride = 0,
    const int32_t* __restrict__ prefix_len_ptr = nullptr,
    const int32_t* __restrict__ vision_block_id = nullptr,
    int kv_slot_stride = 0,
    const int32_t* __restrict__ batch_slot_ids = nullptr,
    int single_slot_id = 0) {
  constexpr int kWarps = 8;
  constexpr int kD = B * 128;
  constexpr int kCodeB = xq_kv2_code_bytes_128(BITS);
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ float s_out[kWarps][kD];
  __shared__ float s_qr[kD];
  __shared__ float s_sq[kD];
  __shared__ float s_qmu;

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;
  const int n_sub_kv = n_head_kv * B;
  const float c_lut = (lane < (1 << BITS)) ? xq::kv::sphere_lloyd_centroid(BITS, static_cast<uint8_t>(lane)) : 0.0f;

  const int eff_pref = (seqs == nullptr && batch_slot_ids == nullptr && prefix_len_ptr != nullptr)
                           ? prefix_len_ptr[0]
                           : prefix_len;
  BatchSeqDesc sd;
  int mu_slot = single_slot_id;
  if (batch_slot_ids != nullptr) {
    const int sid = batch_slot_ids[m];
    const int p_m = positions[m];
    mu_slot = sid;
    const int kv_b = (block_table_stride > 0 && block_tables != nullptr) ? sid : (sid * kv_slot_stride);
    sd = BatchSeqDesc{m, 1, kv_b, p_m};
  } else if (seqs != nullptr) {
    sd = seqs[tok_seq_id[m]];
    mu_slot = (block_table_stride > 0 && block_tables != nullptr)
                  ? sd.kv_base
                  : (kv_slot_stride > 0 ? (sd.kv_base / kv_slot_stride) : 0);
  } else {
    const int kv_b = (block_table_stride > 0 && block_tables != nullptr) ? single_slot_id : 0;
    sd = BatchSeqDesc{0, M, kv_b, eff_pref};
  }
  const int m_local = m - sd.tok_offset;

  const float* q_src = q + (static_cast<size_t>(m) * n_head + h) * kD;
  const float* muk = mu_k ? (mu_k + (static_cast<size_t>(mu_slot) * n_sub_kv + static_cast<size_t>(hkv) * B) * 128) : nullptr;
  const float* muv = mu_v ? (mu_v + (static_cast<size_t>(mu_slot) * n_sub_kv + static_cast<size_t>(hkv) * B) * 128) : nullptr;

  if (warp == 0) {
    const bool need_qmu = (softcap > 0.0f && muk != nullptr);
    float q_mu0 = 0.0f;
#pragma unroll
    for (int b = 0; b < B; ++b) {
      float qr[4];
      float sq[4];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = w * 32 + lane;
        const float qv = __ldg(&q_src[b * 128 + idx]);
        qr[w] = qv;
        if (need_qmu) q_mu0 = __fmaf_rn(qv, __ldg(&muk[b * 128 + idx]), q_mu0);
      }
      xq_kv2_rot128_fwd_warp(qr, lane);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        s_qr[b * 128 + w * 32 + lane] = qr[w];
        sq[w] = qr[w] * xq::kv::qjl_rademacher(w * 32 + lane);
      }
      xq_kv2_fwht128_warp(sq, lane);
#pragma unroll
      for (int w = 0; w < 4; ++w) s_sq[b * 128 + w * 32 + lane] = sq[w];
    }
    if (need_qmu) {
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) q_mu0 += __shfl_xor_sync(0xFFFFFFFFu, q_mu0, s);
    }
    if (lane == 0) s_qmu = q_mu0;
  }
  for (int idx = lane; idx < kD; idx += 32) s_out[warp][idx] = 0.0f;
  __syncthreads();
  const float q_mu = s_qmu;

  const int pos_m = positions ? positions[m] : (sd.prefix_len + m_local);
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(sd.prefix_len, pos_m + 1);

  float m_max = -1e30f;
  float l_sum = 0.0f;

  auto attend_slot = [&](int slot) {
    const size_t base_sh = static_cast<size_t>(slot) * n_sub_kv + static_cast<size_t>(hkv) * B;
    float dot_lane = 0.0f;
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const size_t h_off = base_sh + b;
      const uint32_t* kq = k_qjl5 + h_off * 5;
      const uint32_t qjl_lane = (lane < 5) ? __ldg(&kq[lane]) : 0u;
      const uint32_t meta = __shfl_sync(0xFFFFFFFFu, qjl_lane, 4);
      const float eff_ku = xq::f16_to_f32(static_cast<uint16_t>(meta & 0xFFFFu));
      const float rn_c = xq::f16_to_f32(static_cast<uint16_t>(meta >> 16));
      if (eff_ku > 0.0f || rn_c > 0.0f) {
        uint8_t kq4[4];
        xq_kv2_load_unpack_4<BITS>(k_codes + h_off * kCodeB, lane, kq4);
        float db = 0.0f;
        float dq = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const int idx = b * 128 + w * 32 + lane;
          const float ck = __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(kq4[w]));
          db = __fmaf_rn(s_qr[idx], ck, db);
          const uint32_t bits_w = __shfl_sync(0xFFFFFFFFu, qjl_lane, w);
          const float sqv = s_sq[idx];
          dq += ((bits_w >> lane) & 1u) ? sqv : -sqv;
        }
        dot_lane = __fmaf_rn(eff_ku, db, __fmaf_rn(rn_c, dq, dot_lane));
      }
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) dot_lane += __shfl_xor_sync(0xFFFFFFFFu, dot_lane, s);

    float dot = (q_mu + dot_lane) * attn_scale;
    if (softcap > 0.0f) dot = softcap * fast_tanhf(dot / softcap);
    const float m_new = fmaxf(m_max, dot);
    const float alpha = __expf(m_max - m_new);
    const float beta = __expf(dot - m_new);
    l_sum = l_sum * alpha + beta;

#pragma unroll
    for (int b = 0; b < B; ++b) {
      const size_t h_off = base_sh + b;
      const float eff_vu = xq::f16_to_f32(__ldg(&v_unit[h_off]));
      const float bv = beta * eff_vu;
      uint8_t vq4[4];
      xq_kv2_load_unpack_4<BITS>(v_codes + h_off * kCodeB, lane, vq4);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = b * 128 + w * 32 + lane;
        const float cv = __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(vq4[w]));
        s_out[warp][idx] = __fmaf_rn(bv, cv, s_out[warp][idx] * alpha);
      }
    }
    m_max = m_new;
  };

  for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
    int slot = sd.kv_base + (is_sliding ? (t % kv_ring_cap) : t);
    if (block_table_stride > 0 && block_tables != nullptr) {
      const int bid = block_tables[sd.kv_base * block_table_stride + (t >> 4)];
      if (bid < 0) continue;
      slot = (bid << 4) + (t & 15);
    }
    attend_slot(slot);
  }

  const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
  const int vb_m = (vision_block_id != nullptr && tree_mask == nullptr && seqs == nullptr && batch_slot_ids == nullptr)
                       ? vision_block_id[m]
                       : -1;
  for (int j = warp; j < sd.tok_count; j += kWarps) {
    const int pos_j = positions ? positions[sd.tok_offset + j] : (sd.prefix_len + j);
    bool visible = false;
    if (tree_mask) {
      visible = (((mask_m >> j) & 1u) != 0u) && (pos_j >= min_pos);
    } else if (vision_block_id != nullptr && seqs == nullptr && batch_slot_ids == nullptr) {
      const int vb_j = vision_block_id[j];
      visible = model::gemma4_flash_prefill_mask_allows(
          pos_j, pos_m, min_pos, pos_j + 1, vb_m, vb_j, is_sliding, sliding_window);
    } else {
      visible = (j <= m_local) && (pos_j >= min_pos);
    }
    if (visible) {
      int slot;
      if (kv_slots) {
        slot = kv_slots[sd.tok_offset + j];
      } else if (block_table_stride > 0 && block_tables != nullptr) {
        const int bid = block_tables[sd.kv_base * block_table_stride + (pos_j >> 4)];
        if (bid < 0) continue;
        slot = (bid << 4) + (pos_j & 15);
      } else {
        slot = sd.kv_base + (is_sliding ? (pos_j % kv_ring_cap) : pos_j);
      }
      attend_slot(slot);
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
  __syncthreads();

  if (warp == 0) {
    float g_max = -1e30f;
#pragma unroll
    for (int wp = 0; wp < kWarps; ++wp) if (s_sum[wp] > 0.0f) g_max = fmaxf(g_max, s_max[wp]);
    float g_sum = 0.0f;
    float w_scale[kWarps];
#pragma unroll
    for (int wp = 0; wp < kWarps; ++wp) {
      w_scale[wp] = (s_sum[wp] > 0.0f) ? __expf(s_max[wp] - g_max) : 0.0f;
      g_sum += s_sum[wp] * w_scale[wp];
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float* dst = attn_out + (static_cast<size_t>(m) * n_head + h) * kD;
    const bool has_muv = (g_sum > 0.0f && muv != nullptr);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      float val[4];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = b * 128 + w * 32 + lane;
        float acc = 0.0f;
#pragma unroll
        for (int wp = 0; wp < kWarps; ++wp) acc = __fmaf_rn(s_out[wp][idx], w_scale[wp], acc);
        val[w] = acc * inv_sum;
      }
      xq_kv2_rot128_inv_warp(val, lane);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = b * 128 + w * 32 + lane;
        dst[idx] = val[w] + (has_muv ? __ldg(&muv[idx]) : 0.0f);
      }
    }
  }
}

inline void launch_xq_kv2_quantize_write(
    cudaStream_t stream, int bits,
    const __half* d_k_f16_tmp, const __half* d_v_f16_tmp,
    const float* d_mu_k, const float* d_mu_v,
    int M, int n_head_kv, bool is_sliding, int kv_ring_cap,
    const int32_t* d_positions, const int32_t* d_kv_slots,
    uint8_t* d_k_codes, uint32_t* d_k_qjl5,
    uint8_t* d_v_codes, uint16_t* d_v_unit,
    const BatchSeqDesc* d_seqs = nullptr,
    const int32_t* d_tok_seq_id = nullptr,
    int kv_slot_stride = 0,
    bool use_paged = false,
    int head_dim = 128,
    const int32_t* d_block_tables = nullptr,
    int block_table_stride = 0,
    const int32_t* d_batch_slot_ids = nullptr,
    int single_slot_id = 0) {
  const int n_sub_kv = n_head_kv * (head_dim / 128);
  const int items = M * n_sub_kv;
  if (items <= 0) return;
  const int grid = (items + 7) / 8 < 1024 ? ((items + 7) / 8) : 1024;
  if (bits == 2) {
    k_xq_kv2_quantize_write<2><<<grid, 256, 0, stream>>>(
        d_k_f16_tmp, d_v_f16_tmp, d_mu_k, d_mu_v, M, n_sub_kv, is_sliding, kv_ring_cap,
        d_positions, d_kv_slots, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit,
        d_seqs, d_tok_seq_id, kv_slot_stride, use_paged,
        d_block_tables, block_table_stride, d_batch_slot_ids, single_slot_id);
  } else if (bits == 3) {
    k_xq_kv2_quantize_write<3><<<grid, 256, 0, stream>>>(
        d_k_f16_tmp, d_v_f16_tmp, d_mu_k, d_mu_v, M, n_sub_kv, is_sliding, kv_ring_cap,
        d_positions, d_kv_slots, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit,
        d_seqs, d_tok_seq_id, kv_slot_stride, use_paged,
        d_block_tables, block_table_stride, d_batch_slot_ids, single_slot_id);
  } else {
    k_xq_kv2_quantize_write<4><<<grid, 256, 0, stream>>>(
        d_k_f16_tmp, d_v_f16_tmp, d_mu_k, d_mu_v, M, n_sub_kv, is_sliding, kv_ring_cap,
        d_positions, d_kv_slots, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit,
        d_seqs, d_tok_seq_id, kv_slot_stride, use_paged,
        d_block_tables, block_table_stride, d_batch_slot_ids, single_slot_id);
  }
}

// Tensor-Core WMMA FlashPrefill for XQ-KV v2 (`head_dim == 128`, `BITS in {2, 3, 4}`, `sm_70..sm_120a`).
// Uses the exact symmetric-orthogonal QJL adjoint identity:
//   `sq^T s_k = (H D q_rot)^T s_k = q_rot^T (D (H s_k))`
// so each `BK=16` KV tile is decoded ONCE in rotated space into FP16 SMEM and shared across `BQ=64`
// query rows via `wmma::mma_sync(16x16x16)` (16x-64x less KV decode work vs per-query scalar attention!),
// while keeping `mu_k` / `mu_v` in full FP32 and aliasing `sm.q` for the inverse-rotation epilogue (`29.25 KiB` SMEM -> 2 CTAs/SM).
struct alignas(16) XqKv2WmmaSmem {
  static constexpr int kBQ = 64;
  static constexpr int kBK = 16;
  static constexpr int kPadD = 136;
  __half q[kBQ][kPadD];       // 17,408 B (`>= 4*8*128*4 = 16,384 B` reused in epilogue!)
  __half kv[kBK][kPadD];      //  4,352 B
  float scores[4][16][16];    //  4,096 B
  __half p[4][16][16];        //  2,048 B
  float q_mu[kBQ];            //    256 B
  float row_m[4][16];         //    256 B
  float row_l[4][16];         //    256 B
  float row_alpha[4][16];     //    256 B
  float mu_k[128];            //    512 B
  float mu_v[128];            //    512 B
};

template <int BITS>
static __global__ void __launch_bounds__(128, 2) k_flash_prefill_xq_kv2_wmma(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_codes,
    const uint32_t* __restrict__ k_qjl5,
    const uint8_t* __restrict__ v_codes,
    const uint16_t* __restrict__ v_unit,
    const float* __restrict__ mu_k,    // [n_head_kv, 128] or nullptr
    const float* __restrict__ mu_v,    // [n_head_kv, 128] or nullptr
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const int32_t* __restrict__ block_table = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  namespace wmma = nvcuda::wmma;
  constexpr int kCodeB = xq_kv2_code_bytes_128(BITS);
  __shared__ XqKv2WmmaSmem sm;

  const int hkv = static_cast<int>(blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  const int base_flat_q = static_cast<int>(blockIdx.y) * XqKv2WmmaSmem::kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float c_lut = (lane < (1 << BITS)) ? xq::kv::sphere_lloyd_centroid(BITS, static_cast<uint8_t>(lane)) : 0.0f;

  // Stage `mu_k` / `mu_v` for this KV head ONCE into SMEM
  sm.mu_k[tid] = mu_k ? __ldg(&mu_k[static_cast<size_t>(hkv) * 128 + tid]) : 0.0f;
  sm.mu_v[tid] = mu_v ? __ldg(&mu_v[static_cast<size_t>(hkv) * 128 + tid]) : 0.0f;
  __syncthreads();

  // Stage 64 `(query_token, gqa_head)` vectors: compute FP32 `q . mu_k` + `R_128(q)` -> FP16 `sm.q`
  for (int r = 0; r < 16; ++r) {
    const int rq = warp * 16 + r;
    const int flat_q = base_flat_q + rq;
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float* q_src = q + (static_cast<size_t>(q_m) * n_head + q_h) * 128;
      float qr[4];
      float q_mu0 = 0.0f;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = w * 32 + lane;
        const float qv = __ldg(&q_src[idx]);
        qr[w] = qv;
        if (mu_k) q_mu0 = __fmaf_rn(qv, sm.mu_k[idx], q_mu0);
      }
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) q_mu0 += __shfl_xor_sync(0xFFFFFFFFu, q_mu0, s);
      if (lane == 0) sm.q_mu[rq] = q_mu0;
      xq_kv2_rot128_fwd_warp(qr, lane);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        sm.q[rq][w * 32 + lane] = __float2half_rn(qr[w]);
      }
    } else {
      if (lane == 0) sm.q_mu[rq] = 0.0f;
#pragma unroll
      for (int w = 0; w < 4; ++w) sm.q[rq][w * 32 + lane] = __float2half_rn(0.0f);
    }
  }
  if (lane < 16) {
    sm.row_m[warp][lane] = -1e30f;
    sm.row_l[warp][lane] = 0.0f;
    sm.row_alpha[warp][lane] = 1.0f;
  }
  __syncthreads();

  const int first_qm = base_flat_q / gqa;
  const int last_qm = min(total_q - 1, base_flat_q + XqKv2WmmaSmem::kBQ - 1) / gqa;
  const int cta_pos_min = prefix_len + first_qm;
  const int cta_pos_max = prefix_len + last_qm;
  const int cta_t_begin = is_sliding ? max(0, cta_pos_min - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, cta_pos_max + 1);

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) wmma::fill_fragment(o_frag[c], 0.0f);

  for (int t0 = cta_t_begin; t0 < cta_t_end; t0 += XqKv2WmmaSmem::kBK) {
    __syncthreads();
    // Decode 16 Keys in rotated space using exact QJL adjoint `eff_ku * c_k + rn_c * D * H(s_k)`
    for (int k = warp; k < XqKv2WmmaSmem::kBK; k += 4) {
      const int t = t0 + k;
      bool valid_t = (t < cta_t_end);
      int slot = 0;
      if (valid_t) {
        if (block_table != nullptr) {
          const int bid = block_table[t >> 4];
          if (bid < 0) valid_t = false;
          else slot = (bid << 4) + (t & 15);
        } else {
          slot = is_sliding ? (t % kv_ring_cap) : t;
        }
      }
      if (!valid_t) {
#pragma unroll
        for (int w = 0; w < 4; ++w) sm.kv[k][w * 32 + lane] = __float2half_rn(0.0f);
        continue;
      }
      const size_t h_off = static_cast<size_t>(slot) * n_head_kv + hkv;
      const uint32_t* kq = k_qjl5 + h_off * 5;
      const uint32_t qjl_lane = (lane < 5) ? __ldg(&kq[lane]) : 0u;
      const uint32_t meta = __shfl_sync(0xFFFFFFFFu, qjl_lane, 4);
      const float eff_ku = xq::f16_to_f32(static_cast<uint16_t>(meta & 0xFFFFu));
      const float rn_c = xq::f16_to_f32(static_cast<uint16_t>(meta >> 16));
      if (!(eff_ku > 0.0f || rn_c > 0.0f)) {
#pragma unroll
        for (int w = 0; w < 4; ++w) sm.kv[k][w * 32 + lane] = __float2half_rn(0.0f);
        continue;
      }
      uint8_t kq4[4];
      xq_kv2_load_unpack_4<BITS>(k_codes + h_off * kCodeB, lane, kq4);
      float ks[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (rn_c > 0.0f) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const uint32_t bits_w = __shfl_sync(0xFFFFFFFFu, qjl_lane, w);
          ks[w] = ((bits_w >> lane) & 1u) ? 1.0f : -1.0f;
        }
        xq_kv2_fwht128_warp(ks, lane);
      }
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = w * 32 + lane;
        const float ck = __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(kq4[w]));
        const float qjl_val = (rn_c > 0.0f) ? (ks[w] * xq::kv::qjl_rademacher(idx)) : 0.0f;
        sm.kv[k][idx] = __float2half_rn(__fmaf_rn(eff_ku, ck, rn_c * qjl_val));
      }
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
    wmma::fill_fragment(s_frag, 0.0f);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
      wmma::load_matrix_sync(qa, &sm.q[warp * 16][c * 16], XqKv2WmmaSmem::kPadD);
      wmma::load_matrix_sync(kb, &sm.kv[0][c * 16], XqKv2WmmaSmem::kPadD);
      wmma::mma_sync(s_frag, qa, kb, s_frag);
    }
    wmma::store_matrix_sync(&sm.scores[warp][0][0], s_frag, 16, wmma::mem_row_major);
    __syncwarp();

    bool need_row_rescale = false;
    if (lane < 16) {
      const int rq = warp * 16 + lane;
      const int flat_q = base_flat_q + rq;
      const bool valid_q = (flat_q < total_q);
      const int pos_q = valid_q ? (prefix_len + (flat_q / gqa)) : -1;
      const int min_p = is_sliding ? max(0, pos_q - sliding_window + 1) : 0;
      const float q_mu_r = sm.q_mu[rq];

      const float old_m = sm.row_m[warp][lane];
      const float old_l = sm.row_l[warp][lane];
      float new_m = old_m;
      float sc[16];
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const int t = t0 + k;
        if (valid_q && t < cta_t_end && t >= min_p && t <= pos_q) {
          float v = (sm.scores[warp][lane][k] + q_mu_r) * attn_scale;
          if (softcap > 0.0f) v = softcap * fast_tanhf(v / softcap);
          sc[k] = v;
          new_m = fmaxf(new_m, v);
        } else {
          sc[k] = -1e30f;
        }
      }

      float alpha = 1.0f;
      if (new_m > old_m) {
        if (old_l > 0.0f) {
          alpha = __expf(old_m - new_m);
          need_row_rescale = true;
        }
        sm.row_m[warp][lane] = new_m;
      }

      float p_sum = 0.0f;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const float pv = (sc[k] > -1e29f && new_m > -1e29f) ? __expf(sc[k] - new_m) : 0.0f;
        p_sum += pv;
        sm.p[warp][lane][k] = __float2half_rn(pv);
      }
      sm.row_l[warp][lane] = old_l * alpha + p_sum;
      sm.row_alpha[warp][lane] = alpha;
    }
    const bool any_rescale = (__ballot_sync(0xFFFFFFFFu, need_row_rescale) != 0u);
    __syncwarp();

    if (any_rescale) {
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        wmma::store_matrix_sync(&sm.scores[warp][0][0], o_frag[c], 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
          const int r = idx >> 4;
          const int col = idx & 15;
          sm.scores[warp][r][col] *= sm.row_alpha[warp][r];
        }
        __syncwarp();
        wmma::load_matrix_sync(o_frag[c], &sm.scores[warp][0][0], 16, wmma::mem_row_major);
        __syncwarp();
      }
    }

    __syncthreads();
    // Decode 16 Values in rotated space (`eff_vu * c_v`) -> FP16 SMEM
    for (int k = warp; k < XqKv2WmmaSmem::kBK; k += 4) {
      const int t = t0 + k;
      bool valid_t = (t < cta_t_end);
      int slot = 0;
      if (valid_t) {
        if (block_table != nullptr) {
          const int bid = block_table[t >> 4];
          if (bid < 0) valid_t = false;
          else slot = (bid << 4) + (t & 15);
        } else {
          slot = is_sliding ? (t % kv_ring_cap) : t;
        }
      }
      if (!valid_t) {
#pragma unroll
        for (int w = 0; w < 4; ++w) sm.kv[k][w * 32 + lane] = __float2half_rn(0.0f);
        continue;
      }
      const size_t h_off = static_cast<size_t>(slot) * n_head_kv + hkv;
      const float eff_vu = xq::f16_to_f32(__ldg(&v_unit[h_off]));
      if (!(eff_vu > 0.0f)) {
#pragma unroll
        for (int w = 0; w < 4; ++w) sm.kv[k][w * 32 + lane] = __float2half_rn(0.0f);
        continue;
      }
      uint8_t vq4[4];
      xq_kv2_load_unpack_4<BITS>(v_codes + h_off * kCodeB, lane, vq4);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float cv = __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(vq4[w]));
        sm.kv[k][w * 32 + lane] = __float2half_rn(eff_vu * cv);
      }
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
    wmma::load_matrix_sync(pa, &sm.p[warp][0][0], 16);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
      wmma::load_matrix_sync(vb, &sm.kv[0][c * 16], XqKv2WmmaSmem::kPadD);
      wmma::mma_sync(o_frag[c], pa, vb, o_frag[c]);
    }
  }

  // Epilogue: reuse `sm.q` (17,408 B >= 16,384 B) for 8 rows/warp at a time -> `R_128^T(o / l) + mu_v`
  __syncthreads();
  float (*sm_out8)[8][128] = reinterpret_cast<float (*)[8][128]>(sm.q);
  for (int half = 0; half < 2; ++half) {
    const int r_base = half * 8;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      wmma::store_matrix_sync(&sm.scores[warp][0][0], o_frag[c], 16, wmma::mem_row_major);
      __syncwarp();
      for (int idx = lane; idx < 128; idx += 32) {
        const int r_sub = idx >> 4;
        const int col = idx & 15;
        sm_out8[warp][r_sub][c * 16 + col] = sm.scores[warp][r_base + r_sub][col];
      }
      __syncwarp();
    }
    for (int r_sub = 0; r_sub < 8; ++r_sub) {
      const int r = r_base + r_sub;
      const int rq = warp * 16 + r;
      const int flat_q = base_flat_q + rq;
      if (flat_q < total_q) {
        const float l_val = sm.row_l[warp][r];
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        float val[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) val[w] = sm_out8[warp][r_sub][w * 32 + lane] * inv_l;
        xq_kv2_rot128_inv_warp(val, lane);
        const int q_m = flat_q / gqa;
        const int q_h = hkv * gqa + (flat_q - q_m * gqa);
        float* dst = attn_out + (static_cast<size_t>(q_m) * n_head + q_h) * 128;
        const bool has_muv = (l_val > 0.0f && mu_v != nullptr);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const int idx = w * 32 + lane;
          dst[idx] = val[w] + (has_muv ? sm.mu_v[idx] : 0.0f);
        }
      }
    }
  }
#else
  (void)q; (void)k_codes; (void)k_qjl5; (void)v_codes; (void)v_unit;
  (void)mu_k; (void)mu_v; (void)M; (void)prefix_len; (void)n_head; (void)n_head_kv;
  (void)attn_scale; (void)softcap; (void)is_sliding; (void)sliding_window;
  (void)kv_ring_cap; (void)attn_out; (void)block_table;
#endif
}

// ---- Roofline Native Volta sm_70 XQ-KV v2 FlashPrefill (`kBQ=128, kBK=32, 8 warps, 48.0 KiB = 2 CTAs/SM`) ----
// Uses exact `FlashPrefillSm70D128Smem` (48.0 KiB XOR-swizzled, 0 bank conflicts), reverse causal scheduling,
// native `mma.m8n8k4` with register-only `o_acc` rescaling (0 SMEM rescale), and 2x fewer KV/QJL decodes vs WMMA!
template <int BITS>
static __global__ void __launch_bounds__(256, 2) k_flash_prefill_xq_kv2_m8n8k4_sm70(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_codes,
    const uint32_t* __restrict__ k_qjl5,
    const uint8_t* __restrict__ v_codes,
    const uint16_t* __restrict__ v_unit,
    const float* __restrict__ mu_k,
    const float* __restrict__ mu_v,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* __restrict__ attn_out,
    const int32_t* __restrict__ block_table = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  static constexpr int kBQ = 128;
  static constexpr int kBK = 32;
  static constexpr int kD = 128;
  constexpr int kCodeB = xq_kv2_code_bytes_128(BITS);

  __shared__ FlashPrefillSm70D128Smem sm;

  const int hkv = static_cast<int>(blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  const int rev_by = static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y);
  const int base_flat_q = rev_by * kBQ;
  if (base_flat_q >= total_q) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float c_lut = (lane < (1 << BITS)) ? xq::kv::sphere_lloyd_centroid(BITS, static_cast<uint8_t>(lane)) : 0.0f;
  const bool no_softcap = (softcap <= 0.0f);
  const bool need_qmu = (!no_softcap && mu_k != nullptr);
  const float* muk_ptr = need_qmu ? (mu_k + static_cast<size_t>(hkv) * kD) : nullptr;
  const float* muv_ptr = mu_v ? (mu_v + static_cast<size_t>(hkv) * kD) : nullptr;

  // Stage Q[128][128] rotated into XOR-swizzled sm.q (16 rows/warp); temporarily stash q_mu[128] in sm.p when needed.
  float* sm_qmu = reinterpret_cast<float*>(sm.p);
  for (int r = 0; r < 16; ++r) {
    const int rq = warp * 16 + r;
    const int flat_q = base_flat_q + rq;
    if (flat_q < total_q) {
      const int q_m = flat_q / gqa;
      const int q_h = hkv * gqa + (flat_q - q_m * gqa);
      const float* q_src = q + (static_cast<size_t>(q_m) * n_head + q_h) * kD;
      float qr[4];
      float q_mu0 = 0.0f;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = w * 32 + lane;
        const float qv = __ldg(&q_src[idx]);
        qr[w] = qv;
        if (need_qmu) q_mu0 = __fmaf_rn(qv, __ldg(&muk_ptr[idx]), q_mu0);
      }
      if (need_qmu) {
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) q_mu0 += __shfl_xor_sync(0xFFFFFFFFu, q_mu0, s);
        if (lane == 0) sm_qmu[rq] = q_mu0;
      }
      xq_kv2_rot128_fwd_warp(qr, lane);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        sm.q[fa_a128(rq, w * 32 + lane)] = __float2half_rn(qr[w]);
      }
    } else {
      if (need_qmu && lane == 0) sm_qmu[rq] = 0.0f;
#pragma unroll
      for (int w = 0; w < 4; ++w) sm.q[fa_a128(rq, w * 32 + lane)] = __float2half_rn(0.0f);
    }
  }
  __syncthreads();

  const int qp = (lane >> 2) & 3;
  const int j_row = (lane & 3) + 4 * (lane >> 4);
  const int ra = (lane & 1) + 4 * (lane >> 4);
  const int p_c0 = qp * 8 + (lane & 2);
  float q_mu_a[2] = {0.0f, 0.0f};
  float q_mu_b[2] = {0.0f, 0.0f};
  if (need_qmu) {
#pragma unroll
    for (int qh = 0; qh < 2; ++qh) {
      q_mu_a[qh] = sm_qmu[warp * 16 + qh * 8 + ra];
      q_mu_b[qh] = sm_qmu[warp * 16 + qh * 8 + ra + 2];
    }
    __syncthreads();
  }

  const int first_pos = prefix_len + (base_flat_q / gqa);
  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int last_pos = prefix_len + (last_flat_q / gqa);
  const int cta_t_start = is_sliding ? max(0, first_pos - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, last_pos + 1);
  const int cta_full_min_t = is_sliding ? max(0, last_pos - sliding_window + 1) : 0;
  const int warp_flat_base = base_flat_q + warp * 16;
  const bool all_valid_warp = (warp_flat_base + 15 < total_q);

  float o_acc[2][4][8];
#pragma unroll
  for (int qh = 0; qh < 2; ++qh)
#pragma unroll
    for (int g = 0; g < 4; ++g)
#pragma unroll
      for (int i = 0; i < 8; ++i) o_acc[qh][g][i] = 0.0f;

  float row_ma[2] = {-1e30f, -1e30f};
  float row_la[2] = {0.0f, 0.0f};
  float row_mb[2] = {-1e30f, -1e30f};
  float row_lb[2] = {0.0f, 0.0f};

  const int t_begin = (cta_t_start / kBK) * kBK;

  for (int t0 = t_begin; t0 < cta_t_end; t0 += kBK) {
    // 1. Decode 32 Keys (4 Keys/warp) in rotated space + exact QJL adjoint -> XOR-swizzled sm.kv
    for (int k = warp; k < kBK; k += 8) {
      const int t = t0 + k;
      int slot = -1;
      if (t < cta_t_end) {
        if (block_table != nullptr) {
          const int bid = block_table[t >> 4];
          if (bid >= 0) slot = (bid << 4) + (t & 15);
        } else {
          slot = is_sliding ? (t % kv_ring_cap) : t;
        }
      }
      if (slot < 0) {
#pragma unroll
        for (int w = 0; w < 4; ++w) sm.kv[fa_a128(k, w * 32 + lane)] = __float2half_rn(0.0f);
        continue;
      }
      const size_t h_off = static_cast<size_t>(slot) * n_head_kv + hkv;
      const uint32_t* kq = k_qjl5 + h_off * 5;
      const uint32_t qjl_lane = (lane < 5) ? __ldg(&kq[lane]) : 0u;
      const uint32_t meta = __shfl_sync(0xFFFFFFFFu, qjl_lane, 4);
      const float eff_ku = xq::f16_to_f32(static_cast<uint16_t>(meta & 0xFFFFu));
      const float rn_c = xq::f16_to_f32(static_cast<uint16_t>(meta >> 16));
      if (!(eff_ku > 0.0f || rn_c > 0.0f)) {
#pragma unroll
        for (int w = 0; w < 4; ++w) sm.kv[fa_a128(k, w * 32 + lane)] = __float2half_rn(0.0f);
        continue;
      }
      uint8_t kq4[4];
      xq_kv2_load_unpack_4<BITS>(k_codes + h_off * kCodeB, lane, kq4);
      float ks[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (rn_c > 0.0f) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const uint32_t bits_w = __shfl_sync(0xFFFFFFFFu, qjl_lane, w);
          ks[w] = ((bits_w >> lane) & 1u) ? 1.0f : -1.0f;
        }
        xq_kv2_fwht128_warp(ks, lane);
      }
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = w * 32 + lane;
        const float ck = __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(kq4[w]));
        const float qjl_val = (rn_c > 0.0f) ? (ks[w] * xq::kv::qjl_rademacher(idx)) : 0.0f;
        sm.kv[fa_a128(k, idx)] = __float2half_rn(__fmaf_rn(eff_ku, ck, rn_c * qjl_val));
      }
    }
    __syncthreads();

    // 2. Q * K^T (native Volta m8n8k4, 2x1 K-reuse across qh=0,1; 0 bank conflicts)
    float s_acc[2][8] = {};
#pragma unroll 8
    for (int ks = 0; ks < kD / 4; ++ks) {
      const int kk = ks * 4;
      const uint2 kb  = fa_l128(sm.kv, qp * 8 + j_row, kk);
      const uint2 qa0 = fa_l128(sm.q, warp * 16 + j_row, kk);
      const uint2 qa1 = fa_l128(sm.q, warp * 16 + 8 + j_row, kk);
      fa_mma_m8n8k4_rc(s_acc[0], qa0.x, qa0.y, kb.x, kb.y);
      fa_mma_m8n8k4_rc(s_acc[1], qa1.x, qa1.y, kb.x, kb.y);
    }
    __syncthreads();

    // 3. Decode 32 Values (4 Values/warp) in rotated space -> sm.kv
    for (int k = warp; k < kBK; k += 8) {
      const int t = t0 + k;
      int slot = -1;
      if (t < cta_t_end) {
        if (block_table != nullptr) {
          const int bid = block_table[t >> 4];
          if (bid >= 0) slot = (bid << 4) + (t & 15);
        } else {
          slot = is_sliding ? (t % kv_ring_cap) : t;
        }
      }
      if (slot < 0) {
#pragma unroll
        for (int w = 0; w < 4; ++w) sm.kv[fa_a128(k, w * 32 + lane)] = __float2half_rn(0.0f);
        continue;
      }
      const size_t h_off = static_cast<size_t>(slot) * n_head_kv + hkv;
      const float eff_vu = xq::f16_to_f32(__ldg(&v_unit[h_off]));
      if (!(eff_vu > 0.0f)) {
#pragma unroll
        for (int w = 0; w < 4; ++w) sm.kv[fa_a128(k, w * 32 + lane)] = __float2half_rn(0.0f);
        continue;
      }
      uint8_t vq4[4];
      xq_kv2_load_unpack_4<BITS>(v_codes + h_off * kCodeB, lane, vq4);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float cv = __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(vq4[w]));
        sm.kv[fa_a128(k, w * 32 + lane)] = __float2half_rn(eff_vu * cv);
      }
    }

    // 4. Online Softmax + register-only o_acc rescale + write XOR-swizzled sm.p[128][32]
    const bool all_in_win = no_softcap && (t0 >= cta_full_min_t) && (t0 + kBK <= first_pos) && all_valid_warp;
#pragma unroll
    for (int qh = 0; qh < 2; ++qh) {
      float sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3;
      float lma, lmb;
      if (all_in_win) {
        sa0 = s_acc[qh][0] * attn_scale; sa1 = s_acc[qh][1] * attn_scale;
        sa2 = s_acc[qh][4] * attn_scale; sa3 = s_acc[qh][5] * attn_scale;
        sb0 = s_acc[qh][2] * attn_scale; sb1 = s_acc[qh][3] * attn_scale;
        sb2 = s_acc[qh][6] * attn_scale; sb3 = s_acc[qh][7] * attn_scale;
        lma = fmaxf(fmaxf(sa0, sa1), fmaxf(sa2, sa3));
        lmb = fmaxf(fmaxf(sb0, sb1), fmaxf(sb2, sb3));
      } else {
        const int fqa = warp_flat_base + qh * 8 + ra;
        const int fqb = fqa + 2;
        const bool vqa = (fqa < total_q);
        const bool vqb = (fqb < total_q);
        const int pqa = vqa ? (prefix_len + (fqa / gqa)) : -1;
        const int pqb = vqb ? (prefix_len + (fqb / gqa)) : -1;
        const int mpa = is_sliding ? max(0, pqa - sliding_window + 1) : 0;
        const int mpb = is_sliding ? max(0, pqb - sliding_window + 1) : 0;
        const int c_base = t0 + p_c0;
        const int c_off[4] = {0, 1, 4, 5};
        float sa_t[4], sb_t[4];
        lma = -1e30f; lmb = -1e30f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int idx_a = (k < 2) ? k : (k + 2);
          const int t = c_base + c_off[k];
          if (vqa && t < cta_t_end && t >= mpa && t <= pqa) {
            float v = (s_acc[qh][idx_a] + q_mu_a[qh]) * attn_scale;
            if (!no_softcap) v = softcap * fast_tanhf(v / softcap);
            sa_t[k] = v; lma = fmaxf(lma, v);
          } else { sa_t[k] = -1e30f; }
          if (vqb && t < cta_t_end && t >= mpb && t <= pqb) {
            float v = (s_acc[qh][idx_a + 2] + q_mu_b[qh]) * attn_scale;
            if (!no_softcap) v = softcap * fast_tanhf(v / softcap);
            sb_t[k] = v; lmb = fmaxf(lmb, v);
          } else { sb_t[k] = -1e30f; }
        }
        sa0 = sa_t[0]; sa1 = sa_t[1]; sa2 = sa_t[2]; sa3 = sa_t[3];
        sb0 = sb_t[0]; sb1 = sb_t[1]; sb2 = sb_t[2]; sb3 = sb_t[3];
      }
      lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 2));
      lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 4));
      lma = fmaxf(lma, __shfl_xor_sync(0xFFFFFFFFu, lma, 8));
      lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 2));
      lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 4));
      lmb = fmaxf(lmb, __shfl_xor_sync(0xFFFFFFFFu, lmb, 8));

      const float new_ma = fmaxf(row_ma[qh], lma);
      const float new_mb = fmaxf(row_mb[qh], lmb);
      const float alpha_a = (new_ma > row_ma[qh] && row_la[qh] > 0.0f) ? __expf(row_ma[qh] - new_ma) : 1.0f;
      const float alpha_b = (new_mb > row_mb[qh] && row_lb[qh] > 0.0f) ? __expf(row_mb[qh] - new_mb) : 1.0f;
      if (alpha_a != 1.0f || alpha_b != 1.0f) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          o_acc[qh][g][0] *= alpha_a; o_acc[qh][g][1] *= alpha_a; o_acc[qh][g][4] *= alpha_a; o_acc[qh][g][5] *= alpha_a;
          o_acc[qh][g][2] *= alpha_b; o_acc[qh][g][3] *= alpha_b; o_acc[qh][g][6] *= alpha_b; o_acc[qh][g][7] *= alpha_b;
        }
      }
      float pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3;
      if (all_in_win) {
        pa0 = __expf(sa0 - new_ma); pa1 = __expf(sa1 - new_ma);
        pa2 = __expf(sa2 - new_ma); pa3 = __expf(sa3 - new_ma);
        pb0 = __expf(sb0 - new_mb); pb1 = __expf(sb1 - new_mb);
        pb2 = __expf(sb2 - new_mb); pb3 = __expf(sb3 - new_mb);
      } else {
        pa0 = (sa0 > -1e29f && new_ma > -1e29f) ? __expf(sa0 - new_ma) : 0.0f;
        pa1 = (sa1 > -1e29f && new_ma > -1e29f) ? __expf(sa1 - new_ma) : 0.0f;
        pa2 = (sa2 > -1e29f && new_ma > -1e29f) ? __expf(sa2 - new_ma) : 0.0f;
        pa3 = (sa3 > -1e29f && new_ma > -1e29f) ? __expf(sa3 - new_ma) : 0.0f;
        pb0 = (sb0 > -1e29f && new_mb > -1e29f) ? __expf(sb0 - new_mb) : 0.0f;
        pb1 = (sb1 > -1e29f && new_mb > -1e29f) ? __expf(sb1 - new_mb) : 0.0f;
        pb2 = (sb2 > -1e29f && new_mb > -1e29f) ? __expf(sb2 - new_mb) : 0.0f;
        pb3 = (sb3 > -1e29f && new_mb > -1e29f) ? __expf(sb3 - new_mb) : 0.0f;
      }
      const int pr_a = warp * 16 + qh * 8 + ra;
      const int pr_b = pr_a + 2;
      *reinterpret_cast<__half2*>(sm.p + fa_a32(pr_a, p_c0))     = __floats2half2_rn(pa0, pa1);
      *reinterpret_cast<__half2*>(sm.p + fa_a32(pr_a, p_c0 + 4)) = __floats2half2_rn(pa2, pa3);
      *reinterpret_cast<__half2*>(sm.p + fa_a32(pr_b, p_c0))     = __floats2half2_rn(pb0, pb1);
      *reinterpret_cast<__half2*>(sm.p + fa_a32(pr_b, p_c0 + 4)) = __floats2half2_rn(pb2, pb3);

      float pa_sum = (pa0 + pa1) + (pa2 + pa3);
      float pb_sum = (pb0 + pb1) + (pb2 + pb3);
      pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 2);
      pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 4);
      pa_sum += __shfl_xor_sync(0xFFFFFFFFu, pa_sum, 8);
      pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 2);
      pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 4);
      pb_sum += __shfl_xor_sync(0xFFFFFFFFu, pb_sum, 8);
      row_ma[qh] = new_ma; row_la[qh] = row_la[qh] * alpha_a + pa_sum;
      row_mb[qh] = new_mb; row_lb[qh] = row_lb[qh] * alpha_b + pb_sum;
    }
    __syncthreads();

    // 5. P * V (native Volta m8n8k4, 2x4 V-reuse across qh=0,1; 0 bank conflicts)
    const int bk_row = lane & 3;
    const int bn_off = 4 * (lane >> 4);
#pragma unroll
    for (int ks = 0; ks < kBK / 4; ++ks) {
      const int kk = ks * 4;
      const uint2 pa0 = fa_l32(sm.p, warp * 16 + j_row, kk);
      const uint2 pa1 = fa_l32(sm.p, warp * 16 + 8 + j_row, kk);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int d_col = g * 32 + qp * 8 + bn_off;
        const uint2 vb = fa_l128(sm.kv, kk + bk_row, d_col);
        fa_mma_m8n8k4_rr(o_acc[0][g], pa0.x, pa0.y, vb.x, vb.y);
        fa_mma_m8n8k4_rr(o_acc[1][g], pa1.x, pa1.y, vb.x, vb.y);
      }
    }
    __syncthreads();
  }

  // Epilogue: reuse sm.q (32,768 B == 8 warps x 8 rows x 128 floats) in 2 halves -> R_128^T(o / l) + mu_v
  float (*sm_out8)[8][128] = reinterpret_cast<float (*)[8][128]>(sm.q);
  float (*sm_valid)[8] = reinterpret_cast<float (*)[8]>(sm.kv);
#pragma unroll
  for (int qh = 0; qh < 2; ++qh) {
    const float inv_la = (row_la[qh] > 0.0f) ? (1.0f / row_la[qh]) : 0.0f;
    const float inv_lb = (row_lb[qh] > 0.0f) ? (1.0f / row_lb[qh]) : 0.0f;
    if (qp == 0 && (lane & 2) == 0) {
      sm_valid[warp][ra]     = (row_la[qh] > 0.0f) ? 1.0f : 0.0f;
      sm_valid[warp][ra + 2] = (row_lb[qh] > 0.0f) ? 1.0f : 0.0f;
    }
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const int c0 = g * 32 + p_c0;
      sm_out8[warp][ra][c0 + 0]     = o_acc[qh][g][0] * inv_la;
      sm_out8[warp][ra][c0 + 1]     = o_acc[qh][g][1] * inv_la;
      sm_out8[warp][ra][c0 + 4]     = o_acc[qh][g][4] * inv_la;
      sm_out8[warp][ra][c0 + 5]     = o_acc[qh][g][5] * inv_la;
      sm_out8[warp][ra + 2][c0 + 0] = o_acc[qh][g][2] * inv_lb;
      sm_out8[warp][ra + 2][c0 + 1] = o_acc[qh][g][3] * inv_lb;
      sm_out8[warp][ra + 2][c0 + 4] = o_acc[qh][g][6] * inv_lb;
      sm_out8[warp][ra + 2][c0 + 5] = o_acc[qh][g][7] * inv_lb;
    }
    __syncwarp();
    for (int r = 0; r < 8; ++r) {
      const int fq = warp_flat_base + qh * 8 + r;
      if (fq < total_q) {
        float val[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) val[w] = sm_out8[warp][r][w * 32 + lane];
        xq_kv2_rot128_inv_warp(val, lane);
        const int q_m = fq / gqa;
        const int q_h = hkv * gqa + (fq - q_m * gqa);
        float* dst = attn_out + (static_cast<size_t>(q_m) * n_head + q_h) * kD;
        const bool has_muv = (muv_ptr != nullptr && sm_valid[warp][r] > 0.0f);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const int idx = w * 32 + lane;
          dst[idx] = val[w] + (has_muv ? __ldg(&muv_ptr[idx]) : 0.0f);
        }
      }
    }
    __syncwarp();
  }
#else
  (void)q; (void)k_codes; (void)k_qjl5; (void)v_codes; (void)v_unit;
  (void)mu_k; (void)mu_v; (void)M; (void)prefix_len; (void)n_head; (void)n_head_kv;
  (void)attn_scale; (void)softcap; (void)is_sliding; (void)sliding_window;
  (void)kv_ring_cap; (void)attn_out; (void)block_table;
#endif
}

// ---- Zero-VRAM-Overhead O(N) XQ-KV v2 Decompress into FP16 Scratch + Existing 0-Spill FP16 FlashPrefill ----
// Decompresses K and V ONCE in O(N) (`256x-512x` fewer FWHTs than O(N^2) tile-loop decoding!) into unrotated
// FP16 space (`mu + R_128^T(k_rot_c)` / `mu + R_128^T(v_rot_c)`), then invokes the existing 0-spill arch-optimal
// `launch_flash_attention<false>` (`m8n8k4_sm70`, `m16n8k16_d128/d256/d512_sm86` with `FAST_F16_ACC`).
// Supports `head_dim in {128, 256, 512}`, `softcap > 0`, `is_sliding` (exact `t % kv_len` bijection), `Paged KV`,
// and `vision_block_id` with ZERO extra VRAM (reuses caller's idle FFN `d_gate_buf` scratch slab)!
template <int BITS>
static __global__ void __launch_bounds__(256) k_xq_kv2_decompress_to_f16(
    const uint8_t* __restrict__ k_codes,
    const uint32_t* __restrict__ k_qjl5,
    const uint8_t* __restrict__ v_codes,
    const uint16_t* __restrict__ v_unit,
    const float* __restrict__ mu_k,    // [n_head_kv_total * B, 128] or nullptr
    const float* __restrict__ mu_v,    // [n_head_kv_total * B, 128] or nullptr
    int t_begin, int kv_len,
    int n_sub_total, int sh_start, int n_sub_chunk,
    bool is_sliding, int kv_ring_cap,
    const int32_t* __restrict__ block_table,
    __half* __restrict__ d_k_f16_dst,  // [kv_len, n_sub_chunk, 128]
    __half* __restrict__ d_v_f16_dst) {
  constexpr int kCodeB = xq_kv2_code_bytes_128(BITS);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float c_lut = (lane < (1 << BITS)) ? xq::kv::sphere_lloyd_centroid(BITS, static_cast<uint8_t>(lane)) : 0.0f;
  const int total_items = kv_len * n_sub_chunk;

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < total_items; item += static_cast<int>(gridDim.x) * 8) {
    const int t_idx = item / n_sub_chunk;
    const int sh_loc = item - t_idx * n_sub_chunk;
    const int t = t_begin + t_idx;
    const int dst_t = is_sliding ? (t % kv_len) : t;
    const int sh_glob = sh_start + sh_loc;

    int src_slot = -1;
    if (block_table != nullptr) {
      const int bid = block_table[t >> 4];
      if (bid >= 0) src_slot = (bid << 4) + (t & 15);
    } else {
      src_slot = is_sliding ? (t % kv_ring_cap) : t;
    }

    __half* kd = d_k_f16_dst + (static_cast<size_t>(dst_t) * n_sub_chunk + sh_loc) * 128;
    __half* vd = d_v_f16_dst + (static_cast<size_t>(dst_t) * n_sub_chunk + sh_loc) * 128;

    if (src_slot < 0) {
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = w * 32 + lane;
        kd[idx] = __float2half_rn(0.0f);
        vd[idx] = __float2half_rn(0.0f);
      }
      continue;
    }

    const size_t h_off = static_cast<size_t>(src_slot) * n_sub_total + sh_glob;
    const float* muk = mu_k ? (mu_k + static_cast<size_t>(sh_glob) * 128) : nullptr;
    const float* muv = mu_v ? (mu_v + static_cast<size_t>(sh_glob) * 128) : nullptr;

    // 1. Key: `mu_k + R_128^T(eff_ku * c_k + rn_c * D_qjl * H(s_k))`
    const uint32_t* kq = k_qjl5 + h_off * 5;
    const uint32_t qjl_lane = (lane < 5) ? __ldg(&kq[lane]) : 0u;
    const uint32_t meta = __shfl_sync(0xFFFFFFFFu, qjl_lane, 4);
    const float eff_ku = xq::f16_to_f32(static_cast<uint16_t>(meta & 0xFFFFu));
    const float rn_c = xq::f16_to_f32(static_cast<uint16_t>(meta >> 16));
    if (eff_ku > 0.0f || rn_c > 0.0f) {
      uint8_t kq4[4];
      xq_kv2_load_unpack_4<BITS>(k_codes + h_off * kCodeB, lane, kq4);
      float ks[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (rn_c > 0.0f) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const uint32_t bits_w = __shfl_sync(0xFFFFFFFFu, qjl_lane, w);
          ks[w] = ((bits_w >> lane) & 1u) ? 1.0f : -1.0f;
        }
        xq_kv2_fwht128_warp(ks, lane);
      }
      float kr[4];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = w * 32 + lane;
        const float ck = __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(kq4[w]));
        const float qv = (rn_c > 0.0f) ? (ks[w] * xq::kv::qjl_rademacher(idx)) : 0.0f;
        kr[w] = __fmaf_rn(eff_ku, ck, rn_c * qv);
      }
      xq_kv2_rot128_inv_warp(kr, lane);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = w * 32 + lane;
        kd[idx] = __float2half_rn(kr[w] + (muk ? __ldg(&muk[idx]) : 0.0f));
      }
    } else {
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = w * 32 + lane;
        kd[idx] = __float2half_rn(muk ? __ldg(&muk[idx]) : 0.0f);
      }
    }

    // 2. Value: `mu_v + R_128^T(eff_vu * c_v)`
    const float eff_vu = xq::f16_to_f32(__ldg(&v_unit[h_off]));
    if (eff_vu > 0.0f) {
      uint8_t vq4[4];
      xq_kv2_load_unpack_4<BITS>(v_codes + h_off * kCodeB, lane, vq4);
      float vr[4];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        vr[w] = eff_vu * __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(vq4[w]));
      }
      xq_kv2_rot128_inv_warp(vr, lane);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = w * 32 + lane;
        vd[idx] = __float2half_rn(vr[w] + (muv ? __ldg(&muv[idx]) : 0.0f));
      }
    } else {
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = w * 32 + lane;
        vd[idx] = __float2half_rn(muv ? __ldg(&muv[idx]) : 0.0f);
      }
    }
  }
}

static __global__ void __launch_bounds__(256) k_xq_kv2_gather_q_heads(
    const float* __restrict__ q_full,  // [M, full_dim]
    float* __restrict__ q_sub,         // [M, sub_dim]
    int M, int full_dim, int sub_off, int sub_dim) {
  const int sub_v4 = sub_dim >> 2;
  const int full_v4 = full_dim >> 2;
  const int off_v4 = sub_off >> 2;
  const int total_v4 = M * sub_v4;
  const float4* src = reinterpret_cast<const float4*>(q_full);
  float4* dst = reinterpret_cast<float4*>(q_sub);
  for (int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x); i < total_v4;
       i += static_cast<int>(gridDim.x) * 256) {
    const int m = i / sub_v4;
    const int c = i - m * sub_v4;
    dst[i] = src[static_cast<size_t>(m) * full_v4 + off_v4 + c];
  }
}

static __global__ void __launch_bounds__(256) k_xq_kv2_scatter_attn_heads(
    const float* __restrict__ o_sub,   // [M, sub_dim]
    float* __restrict__ o_full,        // [M, full_dim]
    int M, int full_dim, int sub_off, int sub_dim) {
  const int sub_v4 = sub_dim >> 2;
  const int full_v4 = full_dim >> 2;
  const int off_v4 = sub_off >> 2;
  const int total_v4 = M * sub_v4;
  const float4* src = reinterpret_cast<const float4*>(o_sub);
  float4* dst = reinterpret_cast<float4*>(o_full);
  for (int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x); i < total_v4;
       i += static_cast<int>(gridDim.x) * 256) {
    const int m = i / sub_v4;
    const int c = i - m * sub_v4;
    dst[static_cast<size_t>(m) * full_v4 + off_v4 + c] = src[i];
  }
}

// Single-launch Batched Multi-Sequence XQ-KV v2 -> Contiguous FP16 Decompressor (`head_dim == 128`, `!is_sliding`).
// Eliminates the `2 * n_seqs` per-sequence kernel launch storm on `C=16/64` batched prefill!
static __global__ void __launch_bounds__(128) k_xq_kv2_pack_batch_seqs(
    const BatchSeqDesc* __restrict__ src_seqs,
    int n_seqs,
    BatchSeqDesc* __restrict__ dst_packed_seqs) {
  if (threadIdx.x != 0) return;
  int running_kv = 0;
  for (int s = 0; s < n_seqs; ++s) {
    BatchSeqDesc sd = src_seqs[s];
    const int seq_kv = sd.prefix_len + sd.tok_count;
    sd.kv_base = running_kv;
    dst_packed_seqs[s] = sd;
    running_kv += seq_kv;
  }
}

template <int BITS>
static __global__ void __launch_bounds__(256) k_xq_kv2_decompress_batch_to_f16(
    const uint8_t* __restrict__ k_codes,
    const uint32_t* __restrict__ k_qjl5,
    const uint8_t* __restrict__ v_codes,
    const uint16_t* __restrict__ v_unit,
    const float* __restrict__ mu_k,
    const float* __restrict__ mu_v,
    const BatchSeqDesc* __restrict__ src_seqs,
    const BatchSeqDesc* __restrict__ packed_seqs,
    int n_seqs, int n_head_kv, int kv_slot_stride,
    const int32_t* __restrict__ block_tables, int block_table_stride,
    __half* __restrict__ d_k_f16_dst,
    __half* __restrict__ d_v_f16_dst) {
  constexpr int kCodeB = xq_kv2_code_bytes_128(BITS);
  const int s = static_cast<int>(blockIdx.y);
  if (s >= n_seqs) return;
  const BatchSeqDesc sd_src = src_seqs[s];
  const BatchSeqDesc sd_dst = packed_seqs[s];
  const int seq_kv = sd_src.prefix_len + sd_src.tok_count;
  if (seq_kv <= 0) return;

  const bool use_paged = (block_tables != nullptr && block_table_stride > 0);
  const int slot_id = use_paged ? sd_src.kv_base : (kv_slot_stride > 0 ? (sd_src.kv_base / kv_slot_stride) : 0);
  const int32_t* bt_row = use_paged ? (block_tables + static_cast<size_t>(slot_id) * block_table_stride) : nullptr;
  const float* mu_k_s = mu_k ? (mu_k + static_cast<size_t>(slot_id) * n_head_kv * 128ull) : nullptr;
  const float* mu_v_s = mu_v ? (mu_v + static_cast<size_t>(slot_id) * n_head_kv * 128ull) : nullptr;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float c_lut = (lane < (1 << BITS)) ? xq::kv::sphere_lloyd_centroid(BITS, static_cast<uint8_t>(lane)) : 0.0f;
  const int total_items = seq_kv * n_head_kv;

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < total_items; item += static_cast<int>(gridDim.x) * 8) {
    const int t = item / n_head_kv;
    const int hkv = item - t * n_head_kv;
    const int dst_row = sd_dst.kv_base + t;

    int src_slot = -1;
    if (use_paged) {
      const int bid = bt_row[t >> 4];
      if (bid >= 0) src_slot = (bid << 4) + (t & 15);
    } else {
      src_slot = sd_src.kv_base + t;
    }

    __half* kd = d_k_f16_dst + (static_cast<size_t>(dst_row) * n_head_kv + hkv) * 128ull;
    __half* vd = d_v_f16_dst + (static_cast<size_t>(dst_row) * n_head_kv + hkv) * 128ull;

    if (src_slot < 0) {
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = w * 32 + lane;
        kd[idx] = __float2half_rn(0.0f);
        vd[idx] = __float2half_rn(0.0f);
      }
      continue;
    }

    const size_t h_off = static_cast<size_t>(src_slot) * n_head_kv + hkv;
    const float* muk = mu_k_s ? (mu_k_s + static_cast<size_t>(hkv) * 128ull) : nullptr;
    const float* muv = mu_v_s ? (mu_v_s + static_cast<size_t>(hkv) * 128ull) : nullptr;

    const uint32_t* kq = k_qjl5 + h_off * 5ull;
    const uint32_t qjl_lane = (lane < 5) ? __ldg(&kq[lane]) : 0u;
    const uint32_t meta = __shfl_sync(0xFFFFFFFFu, qjl_lane, 4);
    const float eff_ku = xq::f16_to_f32(static_cast<uint16_t>(meta & 0xFFFFu));
    const float rn_c = xq::f16_to_f32(static_cast<uint16_t>(meta >> 16));
    if (eff_ku > 0.0f || rn_c > 0.0f) {
      uint8_t kq4[4];
      xq_kv2_load_unpack_4<BITS>(k_codes + h_off * kCodeB, lane, kq4);
      float ks[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (rn_c > 0.0f) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const uint32_t bits_w = __shfl_sync(0xFFFFFFFFu, qjl_lane, w);
          ks[w] = ((bits_w >> lane) & 1u) ? 1.0f : -1.0f;
        }
        xq_kv2_fwht128_warp(ks, lane);
      }
      float kr[4];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = w * 32 + lane;
        const float ck = __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(kq4[w]));
        const float qv = (rn_c > 0.0f) ? (ks[w] * xq::kv::qjl_rademacher(idx)) : 0.0f;
        kr[w] = __fmaf_rn(eff_ku, ck, rn_c * qv);
      }
      xq_kv2_rot128_inv_warp(kr, lane);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = w * 32 + lane;
        kd[idx] = __float2half_rn(kr[w] + (muk ? __ldg(&muk[idx]) : 0.0f));
      }
    } else {
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = w * 32 + lane;
        kd[idx] = __float2half_rn(muk ? __ldg(&muk[idx]) : 0.0f);
      }
    }

    const float vu = xq::f16_to_f32(__ldg(&v_unit[h_off]));
    if (vu > 0.0f) {
      uint8_t vq4[4];
      xq_kv2_load_unpack_4<BITS>(v_codes + h_off * kCodeB, lane, vq4);
      float vr[4];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        vr[w] = vu * __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(vq4[w]));
      }
      xq_kv2_rot128_inv_warp(vr, lane);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = w * 32 + lane;
        vd[idx] = __float2half_rn(vr[w] + (muv ? __ldg(&muv[idx]) : 0.0f));
      }
    } else {
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = w * 32 + lane;
        vd[idx] = __float2half_rn(muv ? __ldg(&muv[idx]) : 0.0f);
      }
    }
  }
}

inline bool launch_flash_prefill_xq_kv2_via_f16_scratch(
    cudaStream_t stream, int bits,
    const float* d_q,
    const uint8_t* d_k_codes, const uint32_t* d_k_qjl5,
    const uint8_t* d_v_codes, const uint16_t* d_v_unit,
    const float* d_mu_k, const float* d_mu_v,
    int M, int prefix_len, int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* d_positions, float* d_attn_out,
    const int32_t* d_block_table, const int32_t* d_vision_block_id,
    void* scratch, size_t scratch_bytes) {
  static const bool disable_decomp_env = []() {
    const char* s = std::getenv("VX_XQ_KV2_NO_DECOMP_PREFILL");
    return (s != nullptr && s[0] == '1');
  }();
  if (disable_decomp_env || scratch == nullptr || scratch_bytes == 0 ||
      n_head_kv <= 0 || n_head <= 0 || (n_head % n_head_kv) != 0 ||
      (head_dim != 128 && head_dim != 256 && head_dim != 512)) {
    return false;
  }
  const int B = head_dim / 128;
  const int gqa = n_head / n_head_kv;
  const int t_begin = (is_sliding && sliding_window > 0) ? ((prefix_len - sliding_window + 1) > 0 ? (prefix_len - sliding_window + 1) : 0) : 0;
  const int kv_len = (prefix_len + M) - t_begin;
  if (kv_len <= 0) return false;

  auto align256 = [](size_t n) -> size_t { return (n + 255ull) & ~size_t(255); };
  const size_t k_per_hkv = static_cast<size_t>(kv_len) * static_cast<size_t>(head_dim) * sizeof(__half);
  const size_t full_k_bytes = align256(static_cast<size_t>(n_head_kv) * k_per_hkv);
  const size_t full_kv_bytes = full_k_bytes * 2ull;

  auto launch_decomp = [&](int hkv0, int hc, __half* dk_dst, __half* dv_dst) {
    const int n_sub_total = n_head_kv * B;
    const int n_sub_chunk = hc * B;
    const int items = kv_len * n_sub_chunk;
    const int grid = ((items + 7) / 8 < 2048) ? ((items + 7) / 8) : 2048;
    if (bits == 2) {
      k_xq_kv2_decompress_to_f16<2><<<grid, 256, 0, stream>>>(
          d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
          t_begin, kv_len, n_sub_total, hkv0 * B, n_sub_chunk,
          is_sliding, kv_ring_cap, d_block_table, dk_dst, dv_dst);
    } else if (bits == 3) {
      k_xq_kv2_decompress_to_f16<3><<<grid, 256, 0, stream>>>(
          d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
          t_begin, kv_len, n_sub_total, hkv0 * B, n_sub_chunk,
          is_sliding, kv_ring_cap, d_block_table, dk_dst, dv_dst);
    } else {
      k_xq_kv2_decompress_to_f16<4><<<grid, 256, 0, stream>>>(
          d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
          t_begin, kv_len, n_sub_total, hkv0 * B, n_sub_chunk,
          is_sliding, kv_ring_cap, d_block_table, dk_dst, dv_dst);
    }
  };

  uint8_t* base = static_cast<uint8_t*>(scratch);
  // Fast Path 1: All KV heads fit simultaneously -> 1 decompress + 1 FlashPrefill, ZERO Q/O gather-scatter!
  if (full_kv_bytes <= scratch_bytes) {
    __half* dk_tmp = reinterpret_cast<__half*>(base);
    __half* dv_tmp = reinterpret_cast<__half*>(base + full_k_bytes);
    launch_decomp(0, n_head_kv, dk_tmp, dv_tmp);
    launch_flash_attention<false>(
        stream, d_q, dk_tmp, dv_tmp,
        M, prefix_len, n_head, n_head_kv, head_dim,
        attn_scale, softcap, is_sliding, sliding_window, kv_len,
        d_positions, nullptr, nullptr, d_attn_out,
        nullptr, nullptr, nullptr, nullptr, nullptr, d_vision_block_id);
    return true;
  }

  // Fast Path 2: Chunk over KV heads (e.g., 16K/32K/64K in 2/4/8 passes with 0 B extra VRAM!)
  int hkv_chunk = 0;
  for (int hc = n_head_kv - 1; hc >= 1; --hc) {
    const size_t kb = align256(static_cast<size_t>(hc) * k_per_hkv);
    const size_t qb = align256(static_cast<size_t>(M) * static_cast<size_t>(hc * gqa) * static_cast<size_t>(head_dim) * sizeof(float));
    if (2ull * kb + 2ull * qb <= scratch_bytes) {
      hkv_chunk = hc;
      break;
    }
  }
  if (hkv_chunk <= 0) return false;

  const int full_q_dim = n_head * head_dim;
  for (int hkv0 = 0; hkv0 < n_head_kv; hkv0 += hkv_chunk) {
    const int hc = (hkv0 + hkv_chunk <= n_head_kv) ? hkv_chunk : (n_head_kv - hkv0);
    const int nh_sub = hc * gqa;
    const int sub_q_dim = nh_sub * head_dim;
    const size_t kb = align256(static_cast<size_t>(hc) * k_per_hkv);
    const size_t qb = align256(static_cast<size_t>(M) * static_cast<size_t>(sub_q_dim) * sizeof(float));
    __half* dk_tmp = reinterpret_cast<__half*>(base);
    __half* dv_tmp = reinterpret_cast<__half*>(base + kb);
    float* dq_sub = reinterpret_cast<float*>(base + 2ull * kb);
    float* do_sub = reinterpret_cast<float*>(base + 2ull * kb + qb);

    launch_decomp(hkv0, hc, dk_tmp, dv_tmp);
    const int sub_v4 = M * (sub_q_dim >> 2);
    const int cpy_grid = ((sub_v4 + 255) / 256 < 1024) ? ((sub_v4 + 255) / 256) : 1024;
    const int sub_off = hkv0 * gqa * head_dim;
    k_xq_kv2_gather_q_heads<<<cpy_grid, 256, 0, stream>>>(d_q, dq_sub, M, full_q_dim, sub_off, sub_q_dim);
    launch_flash_attention<false>(
        stream, dq_sub, dk_tmp, dv_tmp,
        M, prefix_len, nh_sub, hc, head_dim,
        attn_scale, softcap, is_sliding, sliding_window, kv_len,
        d_positions, nullptr, nullptr, do_sub,
        nullptr, nullptr, nullptr, nullptr, nullptr, d_vision_block_id);
    k_xq_kv2_scatter_attn_heads<<<cpy_grid, 256, 0, stream>>>(do_sub, d_attn_out, M, full_q_dim, sub_off, sub_q_dim);
  }
  return true;
}

// ---- Roofline 32-Warp M=1 Fused XQ-KV v2 Decode + R_128 + FitqAct128 Epilogue (4x SM occupancy, 0 extra launches!) ----
template <int BITS>
static __global__ void __launch_bounds__(1024, 1) k_flash_attention_xq_kv2_rot128_m1(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_codes,
    const uint32_t* __restrict__ k_qjl5,
    const uint8_t* __restrict__ v_codes,
    const uint16_t* __restrict__ v_unit,
    const float* __restrict__ mu_k,
    const float* __restrict__ mu_v,
    int prefix_len, int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    float* __restrict__ attn_out,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ prefix_len_ptr,
    FitqAct128* __restrict__ xq_out,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64,
    bool vtq_adapair) {
  constexpr int kWarps = 32;
  constexpr int kCodeB = xq_kv2_code_bytes_128(BITS);
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ float s_out[kWarps][128];
  __shared__ float s_qr[128];
  __shared__ float s_sq[128];
  __shared__ float s_qmu;

  const int h = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;
  const float c_lut = (lane < (1 << BITS)) ? xq::kv::sphere_lloyd_centroid(BITS, static_cast<uint8_t>(lane)) : 0.0f;

  const int eff_pref = (prefix_len_ptr != nullptr) ? prefix_len_ptr[0] : prefix_len;
  const float* q_src = q + static_cast<size_t>(h) * 128;
  const float* muk = mu_k ? (mu_k + static_cast<size_t>(hkv) * 128) : nullptr;
  const float* muv = mu_v ? (mu_v + static_cast<size_t>(hkv) * 128) : nullptr;

  float qr[4];
  float sq[4];
  if (warp == 0) {
    const bool need_qmu = (softcap > 0.0f && muk != nullptr);
    float q_mu0 = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int idx = w * 32 + lane;
      const float qv = __ldg(&q_src[idx]);
      qr[w] = qv;
      if (need_qmu) q_mu0 = __fmaf_rn(qv, __ldg(&muk[idx]), q_mu0);
    }
    if (need_qmu) {
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) q_mu0 += __shfl_xor_sync(0xFFFFFFFFu, q_mu0, s);
    }
    if (lane == 0) s_qmu = q_mu0;
    xq_kv2_rot128_fwd_warp(qr, lane);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      s_qr[w * 32 + lane] = qr[w];
      sq[w] = qr[w] * xq::kv::qjl_rademacher(w * 32 + lane);
    }
    xq_kv2_fwht128_warp(sq, lane);
#pragma unroll
    for (int w = 0; w < 4; ++w) s_sq[w * 32 + lane] = sq[w];
  }
  __syncthreads();
  const float q_mu = s_qmu;
  if (warp != 0) {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      qr[w] = s_qr[w * 32 + lane];
      sq[w] = s_sq[w * 32 + lane];
    }
  }

  const int pos_m = positions ? positions[0] : eff_pref;
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(eff_pref, pos_m + 1);

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float or_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  auto attend_slot = [&](int slot) {
    const size_t h_off = static_cast<size_t>(slot) * n_head_kv + hkv;
    const uint8_t* kc = k_codes + h_off * kCodeB;
    const uint32_t* kq = k_qjl5 + h_off * 5;
    const uint8_t* vc = v_codes + h_off * kCodeB;
    const uint16_t vu_h = __ldg(&v_unit[h_off]);

    const uint32_t qjl_lane = (lane < 5) ? __ldg(&kq[lane]) : 0u;
    const uint32_t meta = __shfl_sync(0xFFFFFFFFu, qjl_lane, 4);
    const float eff_ku = xq::f16_to_f32(static_cast<uint16_t>(meta & 0xFFFFu));
    const float rn_c = xq::f16_to_f32(static_cast<uint16_t>(meta >> 16));

    float dot_base = 0.0f;
    float dot_qjl = 0.0f;
    if (eff_ku > 0.0f || rn_c > 0.0f) {
      uint8_t kq4[4];
      xq_kv2_load_unpack_4<BITS>(kc, lane, kq4);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float ck = __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(kq4[w]));
        dot_base = __fmaf_rn(qr[w], ck, dot_base);
        const uint32_t bits_w = __shfl_sync(0xFFFFFFFFu, qjl_lane, w);
        dot_qjl += ((bits_w >> lane) & 1u) ? sq[w] : -sq[w];
      }
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
        dot_base += __shfl_xor_sync(0xFFFFFFFFu, dot_base, s);
        dot_qjl += __shfl_xor_sync(0xFFFFFFFFu, dot_qjl, s);
      }
    }
    float dot = (q_mu + eff_ku * dot_base + rn_c * dot_qjl) * attn_scale;
    if (softcap > 0.0f) dot = softcap * fast_tanhf(dot / softcap);
    const float m_new = fmaxf(m_max, dot);
    const float alpha = __expf(m_max - m_new);
    const float beta = __expf(dot - m_new);
    l_sum = l_sum * alpha + beta;

    const float eff_vu = xq::f16_to_f32(vu_h);
    const float bv = beta * eff_vu;
    uint8_t vq4[4];
    xq_kv2_load_unpack_4<BITS>(vc, lane, vq4);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float cv = __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(vq4[w]));
      or_acc[w] = __fmaf_rn(bv, cv, or_acc[w] * alpha);
    }
    m_max = m_new;
  };

  for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
    int slot = is_sliding ? (t % kv_ring_cap) : t;
    if (block_table != nullptr) {
      const int bid = block_table[t >> 4];
      if (bid < 0) continue;
      slot = (bid << 4) + (t & 15);
    }
    attend_slot(slot);
  }

  if (warp == 0) {
    const bool visible = tree_mask ? ((tree_mask[0] & 1u) != 0u) : true;
    const int pj = positions ? positions[0] : eff_pref;
    if (visible && pj >= min_pos) {
      int slot = -1;
      if (kv_slots) {
        slot = kv_slots[0];
      } else if (block_table) {
        const int bid = block_table[pj >> 4];
        if (bid >= 0) slot = (bid << 4) + (pj & 15);
      } else {
        slot = is_sliding ? (pj % kv_ring_cap) : pj;
      }
      if (slot >= 0) attend_slot(slot);
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
#pragma unroll
  for (int w = 0; w < 4; ++w) s_out[warp][w * 32 + lane] = or_acc[w];
  __syncthreads();

  if (warp == 0) {
    const float w_sm = s_sum[lane];
    const float w_mx = (w_sm > 0.0f) ? s_max[lane] : -1e30f;
    float g_max = w_mx;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) g_max = fmaxf(g_max, __shfl_xor_sync(0xFFFFFFFFu, g_max, off));
    const float ws_raw = (w_sm > 0.0f) ? __expf(w_mx - g_max) : 0.0f;
    float g_sum = w_sm * ws_raw;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) g_sum += __shfl_xor_sync(0xFFFFFFFFu, g_sum, off);
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    s_max[lane] = ws_raw * inv_sum;
    __syncwarp();

    float val[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      float acc = 0.0f;
#pragma unroll
      for (int wp = 0; wp < kWarps; ++wp) acc = __fmaf_rn(s_out[wp][w * 32 + lane], s_max[wp], acc);
      val[w] = acc;
    }
    xq_kv2_rot128_inv_warp(val, lane);
    const bool has_muv = (g_sum > 0.0f && muv != nullptr);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int idx = w * 32 + lane;
      s_out[0][idx] = val[w] + (has_muv ? __ldg(&muv[idx]) : 0.0f);
    }
    __syncwarp();

    const float v0 = s_out[0][lane * 4 + 0];
    const float v1 = s_out[0][lane * 4 + 1];
    const float v2 = s_out[0][lane * 4 + 2];
    const float v3 = s_out[0][lane * 4 + 3];
    if (attn_out != nullptr) {
      float* dst = attn_out + static_cast<size_t>(h) * 128 + lane * 4;
      dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
    }
    if (xq_out != nullptr || x_rot_fp32 != nullptr || x_rot_f16 != nullptr) {
      store_rot128_outputs(v0, v1, v2, v3, /*r=*/0, /*b=*/h, /*nb=*/n_head, lane,
                           xq_out, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, nullptr, vtq_adapair);
    }
  }
}

// ---- Roofline 0-Spill GQA4-Shared + Split-KV XQ-KV v2 Decode, SpecTree & Continuous-Batch Kernel (`head_dim == 128`) ----
// Eliminates BOTH bottlenecks of per-head single-CTA decode across single-seq AND C>1 continuous batching:
//   1. GQA4-Shared: 1 warp decodes K/QJL/V ONCE for up to 4 Q-heads (`4x` fewer HBM loads, unpacks, and LUT shuffles),
//      plus fuses `eff_ku * dot_base + rn_c * dot_qjl` before warp-reduce (`2x` fewer butterfly shuffles).
//   2. Split-KV: partitions history `[hist_begin, hist_end)` across `n_splits <= 32` CTAs to saturate 100% of SMs
//      (on both 1x GPU and TP=2/4) for `M=1` AR decode, `M=2..16` SpecDecode tree verification, AND `C>1`
//      continuous batching (`d_seqs` / `d_batch_slot_ids`, linear or paged KV), using caller's idle FFN scratch
//      (`0 B` extra VRAM), keeping partials in rotated space so `R_128^T + mu_v + store_rot128_outputs` runs ONCE
//      per `(m, h)` inside `k_xq_kv2_split_combine`!
template <int BITS>
static __global__ void __launch_bounds__(256, 2) k_flash_attention_xq_kv2_gqa4_split(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_codes,
    const uint32_t* __restrict__ k_qjl5,
    const uint8_t* __restrict__ v_codes,
    const uint16_t* __restrict__ v_unit,
    const float* __restrict__ mu_k,
    const float* __restrict__ mu_v,
    int M, int prefix_len,
    int n_head, int n_head_kv, int n_splits,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ prefix_len_ptr,
    float* __restrict__ d_part_out,
    float2* __restrict__ d_part_ml,
    float* __restrict__ attn_out,
    FitqAct128* __restrict__ xq_out,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64,
    bool vtq_adapair,
    const BatchSeqDesc* __restrict__ seqs,
    const int32_t* __restrict__ tok_seq_id,
    int block_table_stride,
    int kv_slot_stride,
    const int32_t* __restrict__ batch_slot_ids,
    int single_slot_id) {
  constexpr int kWarps = 8;
  constexpr int kCodeB = xq_kv2_code_bytes_128(BITS);
  __shared__ float4 s_qr4[4][32];
  __shared__ float4 s_sq4[4][32];
  __shared__ float s_qmu[4];
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ float s_out[kWarps][128];

  const int gqa = n_head / n_head_kv;
  const int groups_per_kv = (gqa + 3) >> 2;
  const int grp = static_cast<int>(blockIdx.x);
  const int hkv = grp / groups_per_kv;
  const int sub = grp - hkv * groups_per_kv;
  const int h0 = hkv * gqa + sub * 4;
  const int g_cnt = min(4, (hkv + 1) * gqa - h0);
  const int sp = static_cast<int>(blockIdx.y);
  const int m = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);

  const bool use_paged = (block_table_stride > 0 && block_tables != nullptr);
  const int eff_pref = (seqs == nullptr && batch_slot_ids == nullptr && prefix_len_ptr != nullptr)
                           ? prefix_len_ptr[0]
                           : prefix_len;
  BatchSeqDesc sd;
  int mu_slot = single_slot_id;
  if (batch_slot_ids != nullptr) {
    const int sid = batch_slot_ids[m];
    const int p_m = positions[m];
    mu_slot = sid;
    const int kv_b = use_paged ? sid : (sid * kv_slot_stride);
    sd = BatchSeqDesc{m, 1, kv_b, p_m};
  } else if (seqs != nullptr) {
    sd = seqs[tok_seq_id[m]];
    mu_slot = use_paged ? sd.kv_base : (kv_slot_stride > 0 ? (sd.kv_base / kv_slot_stride) : 0);
  } else {
    const int kv_b = use_paged ? single_slot_id : 0;
    sd = BatchSeqDesc{0, M, kv_b, eff_pref};
  }
  const int m_local = m - sd.tok_offset;

  const int pos_m = positions ? positions[m] : (sd.prefix_len + m_local);
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(sd.prefix_len, pos_m + 1);
  const int hist_len = max(0, hist_end - hist_begin);
  const int chunk = (hist_len + n_splits - 1) / n_splits;
  const int sp_begin = hist_begin + sp * chunk;
  const int sp_end = min(hist_end, sp_begin + chunk);

  if (n_splits > 1 && sp > 0 && sp_begin >= sp_end) {
    if (tid < g_cnt) {
      const size_t part_idx = (static_cast<size_t>(m) * n_head + (h0 + tid)) * n_splits + sp;
      d_part_ml[part_idx] = make_float2(-1e30f, 0.0f);
    }
    return;
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float c_lut = (lane < (1 << BITS)) ? xq::kv::sphere_lloyd_centroid(BITS, static_cast<uint8_t>(lane)) : 0.0f;
  const float* muk = mu_k ? (mu_k + (static_cast<size_t>(mu_slot) * n_head_kv + hkv) * 128) : nullptr;
  const float* muv = mu_v ? (mu_v + (static_cast<size_t>(mu_slot) * n_head_kv + hkv) * 128) : nullptr;

  if (warp < g_cnt) {
    const int h = h0 + warp;
    const float* q_src = q + (static_cast<size_t>(m) * n_head + h) * 128;
    const bool need_qmu = (softcap > 0.0f && muk != nullptr);
    float qr[4];
    float sq[4];
    float q_mu0 = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int idx = w * 32 + lane;
      const float qv = __ldg(&q_src[idx]);
      qr[w] = qv;
      if (need_qmu) q_mu0 = __fmaf_rn(qv, __ldg(&muk[idx]), q_mu0);
    }
    if (need_qmu) {
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) q_mu0 += __shfl_xor_sync(0xFFFFFFFFu, q_mu0, s);
    }
    if (lane == 0) s_qmu[warp] = q_mu0;
    xq_kv2_rot128_fwd_warp(qr, lane);
    s_qr4[warp][lane] = make_float4(qr[0], qr[1], qr[2], qr[3]);
#pragma unroll
    for (int w = 0; w < 4; ++w) sq[w] = qr[w] * xq::kv::qjl_rademacher(w * 32 + lane);
    xq_kv2_fwht128_warp(sq, lane);
    s_sq4[warp][lane] = make_float4(sq[0], sq[1], sq[2], sq[3]);
  } else if (warp < 4 && lane == 0) {
    s_qmu[warp] = 0.0f;
  }
  __syncthreads();

  float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float or_acc[4][4] = {};

  auto attend_slot = [&](int slot) {
    const size_t h_off = static_cast<size_t>(slot) * n_head_kv + hkv;
    const uint8_t* kc = k_codes + h_off * kCodeB;
    const uint32_t* kq = k_qjl5 + h_off * 5;
    const uint8_t* vc = v_codes + h_off * kCodeB;
    const uint16_t vu_h = __ldg(&v_unit[h_off]);

    const uint32_t qjl_lane = (lane < 5) ? __ldg(&kq[lane]) : 0u;
    const uint32_t meta = __shfl_sync(0xFFFFFFFFu, qjl_lane, 4);
    const float eff_ku = xq::f16_to_f32(static_cast<uint16_t>(meta & 0xFFFFu));
    const float rn_c = xq::f16_to_f32(static_cast<uint16_t>(meta >> 16));

    float dot_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (eff_ku > 0.0f || rn_c > 0.0f) {
      uint8_t kq4[4];
      xq_kv2_load_unpack_4<BITS>(kc, lane, kq4);
      float ck[4];
      float qs[4];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        ck[w] = eff_ku * __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(kq4[w]));
        const uint32_t bits_w = __shfl_sync(0xFFFFFFFFu, qjl_lane, w);
        qs[w] = ((bits_w >> lane) & 1u) ? rn_c : -rn_c;
      }
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        if (g < g_cnt) {
          const float4 qrv = s_qr4[g][lane];
          const float4 sqv = s_sq4[g][lane];
          float d = __fmaf_rn(qrv.x, ck[0], __fmaf_rn(qrv.y, ck[1], __fmaf_rn(qrv.z, ck[2], qrv.w * ck[3])));
          d = __fmaf_rn(sqv.x, qs[0], __fmaf_rn(sqv.y, qs[1], __fmaf_rn(sqv.z, qs[2], __fmaf_rn(sqv.w, qs[3], d))));
#pragma unroll
          for (int s = 16; s > 0; s >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, s);
          dot_g[g] = d;
        }
      }
    }

    const float eff_vu = xq::f16_to_f32(vu_h);
    float cv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (eff_vu > 0.0f) {
      uint8_t vq4[4];
      xq_kv2_load_unpack_4<BITS>(vc, lane, vq4);
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        cv[w] = eff_vu * __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(vq4[w]));
      }
    }

#pragma unroll
    for (int g = 0; g < 4; ++g) {
      if (g < g_cnt) {
        float dot = (s_qmu[g] + dot_g[g]) * attn_scale;
        if (softcap > 0.0f) dot = softcap * fast_tanhf(dot / softcap);
        const float m_new = fmaxf(m_max[g], dot);
        const float alpha = __expf(m_max[g] - m_new);
        const float beta = __expf(dot - m_new);
        l_sum[g] = l_sum[g] * alpha + beta;
        or_acc[g][0] = __fmaf_rn(beta, cv[0], or_acc[g][0] * alpha);
        or_acc[g][1] = __fmaf_rn(beta, cv[1], or_acc[g][1] * alpha);
        or_acc[g][2] = __fmaf_rn(beta, cv[2], or_acc[g][2] * alpha);
        or_acc[g][3] = __fmaf_rn(beta, cv[3], or_acc[g][3] * alpha);
        m_max[g] = m_new;
      }
    }
  };

  for (int t = sp_begin + warp; t < sp_end; t += kWarps) {
    int slot = sd.kv_base + (is_sliding ? (t % kv_ring_cap) : t);
    if (use_paged) {
      const int bid = block_tables[sd.kv_base * block_table_stride + (t >> 4)];
      if (bid < 0) continue;
      slot = (bid << 4) + (t & 15);
    }
    attend_slot(slot);
  }

  if (sp == 0) {
    const uint32_t mask_m = tree_mask ? tree_mask[m] : 0u;
    for (int j = warp; j < sd.tok_count; j += kWarps) {
      const int pos_j = positions ? positions[sd.tok_offset + j] : (sd.prefix_len + j);
      const bool visible = tree_mask ? ((j < 32) && (((mask_m >> j) & 1u) != 0u) && (pos_j >= min_pos))
                                     : ((j <= m_local) && (pos_j >= min_pos));
      if (visible) {
        int slot = -1;
        if (kv_slots != nullptr) {
          slot = kv_slots[sd.tok_offset + j];
        } else if (use_paged) {
          const int bid = block_tables[sd.kv_base * block_table_stride + (pos_j >> 4)];
          if (bid >= 0) slot = (bid << 4) + (pos_j & 15);
        } else {
          slot = sd.kv_base + (is_sliding ? (pos_j % kv_ring_cap) : pos_j);
        }
        if (slot >= 0) attend_slot(slot);
      }
    }
  }

#pragma unroll
  for (int g = 0; g < 4; ++g) {
    if (g < g_cnt) {
      if (lane == 0) {
        s_max[warp] = m_max[g];
        s_sum[warp] = l_sum[g];
      }
#pragma unroll
      for (int w = 0; w < 4; ++w) s_out[warp][w * 32 + lane] = or_acc[g][w];
      __syncthreads();
      if (warp == 0) {
        float g_max = -1e30f;
#pragma unroll
        for (int wp = 0; wp < kWarps; ++wp) if (s_sum[wp] > 0.0f) g_max = fmaxf(g_max, s_max[wp]);
        float g_sum = 0.0f;
        float w_scale[kWarps];
#pragma unroll
        for (int wp = 0; wp < kWarps; ++wp) {
          w_scale[wp] = (s_sum[wp] > 0.0f) ? __expf(s_max[wp] - g_max) : 0.0f;
          g_sum += s_sum[wp] * w_scale[wp];
        }
        const int h = h0 + g;
        if (n_splits == 1) {
          const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
          float val[4];
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            float acc = 0.0f;
#pragma unroll
            for (int wp = 0; wp < kWarps; ++wp) acc = __fmaf_rn(s_out[wp][w * 32 + lane], w_scale[wp], acc);
            val[w] = acc * inv_sum;
          }
          xq_kv2_rot128_inv_warp(val, lane);
          const bool has_muv = (g_sum > 0.0f && muv != nullptr);
          if (m == 0 && (xq_out != nullptr || x_rot_fp32 != nullptr || x_rot_f16 != nullptr)) {
#pragma unroll
            for (int w = 0; w < 4; ++w) {
              const int idx = w * 32 + lane;
              s_out[0][idx] = val[w] + (has_muv ? __ldg(&muv[idx]) : 0.0f);
            }
            __syncwarp();
            const float v0 = s_out[0][lane * 4 + 0];
            const float v1 = s_out[0][lane * 4 + 1];
            const float v2 = s_out[0][lane * 4 + 2];
            const float v3 = s_out[0][lane * 4 + 3];
            if (attn_out != nullptr) {
              float* dst = attn_out + static_cast<size_t>(h) * 128 + lane * 4;
              dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
            }
            store_rot128_outputs(v0, v1, v2, v3, /*r=*/0, /*b=*/h, /*nb=*/n_head, lane,
                                 xq_out, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, nullptr, vtq_adapair);
          } else if (attn_out != nullptr) {
            float* dst = attn_out + (static_cast<size_t>(m) * n_head + h) * 128;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
              const int idx = w * 32 + lane;
              dst[idx] = val[w] + (has_muv ? __ldg(&muv[idx]) : 0.0f);
            }
          }
        } else {
          const size_t part_idx = (static_cast<size_t>(m) * n_head + h) * n_splits + sp;
          if (lane == 0) d_part_ml[part_idx] = make_float2(g_max, g_sum);
          float* pdst = d_part_out + part_idx * 128;
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            float acc = 0.0f;
#pragma unroll
            for (int wp = 0; wp < kWarps; ++wp) acc = __fmaf_rn(s_out[wp][w * 32 + lane], w_scale[wp], acc);
            pdst[w * 32 + lane] = acc;
          }
        }
      }
      __syncthreads();
    }
  }
}

static __global__ void __launch_bounds__(32) k_xq_kv2_split_combine(
    const float* __restrict__ d_part_out,
    const float2* __restrict__ d_part_ml,
    const float* __restrict__ mu_v,
    int n_head, int n_head_kv, int n_splits,
    float* __restrict__ attn_out,
    FitqAct128* __restrict__ xq_out,
    float* __restrict__ x_rot_fp32,
    float* __restrict__ x_sum_fp32,
    __half* __restrict__ x_rot_f16,
    bool vtq_r64,
    bool vtq_adapair,
    const BatchSeqDesc* __restrict__ seqs,
    const int32_t* __restrict__ tok_seq_id,
    bool use_paged,
    int kv_slot_stride,
    const int32_t* __restrict__ batch_slot_ids,
    int single_slot_id) {
  __shared__ float s_tmp[128];
  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int hkv = (h * n_head_kv) / n_head;
  const size_t base_sp = (static_cast<size_t>(m) * n_head + h) * n_splits;

  const float2 ml = (lane < n_splits) ? __ldg(&d_part_ml[base_sp + lane]) : make_float2(-1e30f, 0.0f);
  const float sp_sum = ml.y;
  const float sp_max = (sp_sum > 0.0f) ? ml.x : -1e30f;

  float g_max = sp_max;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) g_max = fmaxf(g_max, __shfl_xor_sync(0xFFFFFFFFu, g_max, off));
  const float ws_raw = (sp_sum > 0.0f) ? __expf(sp_max - g_max) : 0.0f;
  float g_sum = sp_sum * ws_raw;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) g_sum += __shfl_xor_sync(0xFFFFFFFFu, g_sum, off);
  const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
  const float w_sp = ws_raw * inv_sum;

  uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, sp_sum > 0.0f);
  float val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  while (active_mask != 0u) {
    const int sp = __ffs(static_cast<int>(active_mask)) - 1;
    active_mask &= (active_mask - 1u);
    const float ws = __shfl_sync(0xFFFFFFFFu, w_sp, sp);
    const float* psrc = d_part_out + (base_sp + sp) * 128;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      val[w] = __fmaf_rn(__ldg(&psrc[w * 32 + lane]), ws, val[w]);
    }
  }

  xq_kv2_rot128_inv_warp(val, lane);
  int mu_slot = single_slot_id;
  if (batch_slot_ids != nullptr) {
    mu_slot = batch_slot_ids[m];
  } else if (seqs != nullptr) {
    const int kv_b = seqs[tok_seq_id[m]].kv_base;
    mu_slot = use_paged ? kv_b : (kv_slot_stride > 0 ? (kv_b / kv_slot_stride) : 0);
  }
  const float* muv = mu_v ? (mu_v + (static_cast<size_t>(mu_slot) * n_head_kv + hkv) * 128) : nullptr;
  const bool has_muv = (g_sum > 0.0f && muv != nullptr);
  if (m == 0 && (xq_out != nullptr || x_rot_fp32 != nullptr || x_rot_f16 != nullptr)) {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int idx = w * 32 + lane;
      s_tmp[idx] = val[w] + (has_muv ? __ldg(&muv[idx]) : 0.0f);
    }
    __syncwarp();
    const float v0 = s_tmp[lane * 4 + 0];
    const float v1 = s_tmp[lane * 4 + 1];
    const float v2 = s_tmp[lane * 4 + 2];
    const float v3 = s_tmp[lane * 4 + 3];
    if (attn_out != nullptr) {
      float* dst = attn_out + static_cast<size_t>(h) * 128 + lane * 4;
      dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
    }
    store_rot128_outputs(v0, v1, v2, v3, /*r=*/0, /*b=*/h, /*nb=*/n_head, lane,
                         xq_out, x_rot_fp32, x_sum_fp32, x_rot_f16, vtq_r64, nullptr, vtq_adapair);
  } else if (attn_out != nullptr) {
    float* dst = attn_out + (static_cast<size_t>(m) * n_head + h) * 128;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int idx = w * 32 + lane;
      dst[idx] = val[w] + (has_muv ? __ldg(&muv[idx]) : 0.0f);
    }
  }
}

inline bool launch_flash_attention_xq_kv2_gqa4_split(
    cudaStream_t stream, int bits,
    const float* d_q,
    const uint8_t* d_k_codes, const uint32_t* d_k_qjl5,
    const uint8_t* d_v_codes, const uint16_t* d_v_unit,
    const float* d_mu_k, const float* d_mu_v,
    int M, int prefix_len, int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* d_positions, const int32_t* d_kv_slots,
    const uint32_t* d_tree_mask, float* d_attn_out,
    const int32_t* d_block_tables, const int32_t* d_prefix_len_ptr,
    void* scratch, size_t scratch_bytes,
    FitqAct128* d_xq_out = nullptr, float* d_x_rot_fp32 = nullptr,
    float* d_x_sum_fp32 = nullptr, __half* d_x_rot_f16 = nullptr,
    bool vtq_r64 = false, bool vtq_adapair = false,
    int force_splits = 0,
    const BatchSeqDesc* d_seqs = nullptr,
    const int32_t* d_tok_seq_id = nullptr,
    int block_table_stride = 0,
    int kv_slot_stride = 0,
    const int32_t* d_batch_slot_ids = nullptr,
    int single_slot_id = 0) {
  static const bool disable_split_env = []() {
    const char* s = std::getenv("VX_XQ_KV2_NO_SPLIT_DECODE");
    return (s != nullptr && s[0] == '1');
  }();
  if (disable_split_env || M <= 0 || n_head <= 0 || n_head_kv <= 0 || (n_head % n_head_kv) != 0) {
    return false;
  }
  if ((d_seqs != nullptr && d_tok_seq_id == nullptr) ||
      (d_batch_slot_ids != nullptr && d_positions == nullptr)) {
    return false;
  }
  const int eff_bt_stride =
      (d_block_tables != nullptr && block_table_stride == 0 &&
       d_seqs == nullptr && d_batch_slot_ids == nullptr && single_slot_id == 0)
          ? 1
          : block_table_stride;
  const bool use_paged = (eff_bt_stride > 0 && d_block_tables != nullptr);
  const int gqa = n_head / n_head_kv;
  const int groups_per_kv = (gqa + 3) >> 2;
  const int n_groups = n_head_kv * groups_per_kv;
  const AxdGpuDevInfo ginfo = axd_current_gpu_info(nullptr, stream);
  const int sm_cnt = (ginfo.sms > 0) ? ginfo.sms : 80;
  const int base_ctas = n_groups * M;
  int want_splits = (force_splits > 0) ? force_splits : ((sm_cnt * 3 + base_ctas - 1) / base_ctas);
  if (want_splits < 1) want_splits = 1;
  if (want_splits > 32) want_splits = 32;
  if (force_splits <= 0 && d_prefix_len_ptr == nullptr) {
    if (d_batch_slot_ids == nullptr || prefix_len > 0) {
      const int eff_hist = (is_sliding && sliding_window > 0 && prefix_len > sliding_window)
                               ? sliding_window
                               : prefix_len;
      const int hist_splits = (eff_hist >= 256) ? ((eff_hist + 127) / 128) : 1;
      if (want_splits > hist_splits) want_splits = hist_splits;
    } else if (is_sliding && sliding_window > 0) {
      const int hist_splits = (sliding_window >= 256) ? ((sliding_window + 127) / 128) : 1;
      if (want_splits > hist_splits) want_splits = hist_splits;
    }
  }

  int n_splits = 1;
  float* d_part_out = nullptr;
  float2* d_part_ml = nullptr;
  if (want_splits > 1 && scratch != nullptr && scratch_bytes > 512ull) {
    const size_t mh = static_cast<size_t>(M) * static_cast<size_t>(n_head);
    const size_t bytes_per_split = mh * (128ull * sizeof(float) + sizeof(float2));
    if (bytes_per_split > 0) {
      const size_t fit = (scratch_bytes - 512ull) / bytes_per_split;
      n_splits = static_cast<int>((fit < static_cast<size_t>(want_splits)) ? fit : static_cast<size_t>(want_splits));
      if (n_splits < 1) n_splits = 1;
      if (n_splits > 1) {
        const size_t out_bytes = (mh * static_cast<size_t>(n_splits) * 128ull * sizeof(float) + 255ull) & ~size_t(255);
        d_part_out = reinterpret_cast<float*>(scratch);
        d_part_ml = reinterpret_cast<float2*>(static_cast<uint8_t*>(scratch) + out_bytes);
      }
    }
  }

  // Short-KV small-batch under-occupancy guard:
  // When short history (<256) caps `want_splits == 1` and GQA grouping leaves SMs idle (`base_ctas < sm_cnt`),
  // fall back to full-occupancy `n_head * M` CTAs (L2-resident KV). Never skip fused M=1 rot128 epilogues.
  if (force_splits <= 0 && want_splits == 1 && n_splits == 1 &&
      n_groups < n_head && base_ctas < sm_cnt &&
      d_prefix_len_ptr == nullptr &&
      (d_batch_slot_ids == nullptr || prefix_len > 0) &&
      d_xq_out == nullptr && d_x_rot_fp32 == nullptr && d_x_rot_f16 == nullptr) {
    return false;
  }

  const dim3 grid(static_cast<unsigned>(n_groups), static_cast<unsigned>(n_splits), static_cast<unsigned>(M));
  if (bits == 2) {
    k_flash_attention_xq_kv2_gqa4_split<2><<<grid, 256, 0, stream>>>(
        d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
        M, prefix_len, n_head, n_head_kv, n_splits,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_block_tables, d_prefix_len_ptr,
        d_part_out, d_part_ml, d_attn_out,
        d_xq_out, d_x_rot_fp32, d_x_sum_fp32, d_x_rot_f16, vtq_r64, vtq_adapair,
        d_seqs, d_tok_seq_id, eff_bt_stride, kv_slot_stride, d_batch_slot_ids, single_slot_id);
  } else if (bits == 3) {
    k_flash_attention_xq_kv2_gqa4_split<3><<<grid, 256, 0, stream>>>(
        d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
        M, prefix_len, n_head, n_head_kv, n_splits,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_block_tables, d_prefix_len_ptr,
        d_part_out, d_part_ml, d_attn_out,
        d_xq_out, d_x_rot_fp32, d_x_sum_fp32, d_x_rot_f16, vtq_r64, vtq_adapair,
        d_seqs, d_tok_seq_id, eff_bt_stride, kv_slot_stride, d_batch_slot_ids, single_slot_id);
  } else {
    k_flash_attention_xq_kv2_gqa4_split<4><<<grid, 256, 0, stream>>>(
        d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
        M, prefix_len, n_head, n_head_kv, n_splits,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_block_tables, d_prefix_len_ptr,
        d_part_out, d_part_ml, d_attn_out,
        d_xq_out, d_x_rot_fp32, d_x_sum_fp32, d_x_rot_f16, vtq_r64, vtq_adapair,
        d_seqs, d_tok_seq_id, eff_bt_stride, kv_slot_stride, d_batch_slot_ids, single_slot_id);
  }
  if (n_splits > 1) {
    const dim3 cgrid(static_cast<unsigned>(n_head), static_cast<unsigned>(M));
    k_xq_kv2_split_combine<<<cgrid, 32, 0, stream>>>(
        d_part_out, d_part_ml, d_mu_v, n_head, n_head_kv, n_splits,
        d_attn_out, d_xq_out, d_x_rot_fp32, d_x_sum_fp32, d_x_rot_f16, vtq_r64, vtq_adapair,
        d_seqs, d_tok_seq_id, use_paged, kv_slot_stride, d_batch_slot_ids, single_slot_id);
  }
  return true;
}

// ---- Roofline 0-Spill Multi-Block GQA-Shared + Split-KV XQ-KV v2 Kernel (`head_dim == 256 | 512`, Gemma-4) ----
// Keeps `GQA_G * B <= 8` (`(B=2, GQA_G=2/4)` for D=256 and `(B=4, GQA_G=2)` for D=512):
//   - Register accumulators `or_acc[GQA_G][B][4]` (16 or 32 regs, strictly constant-indexed -> 0 B local spills!)
//   - Compact SMEM staging: `s_qr4[GQA_G][B][32]` + `s_sq4[GQA_G][B][32]` + `s_out[8][128]` = `8.1 KiB` or `12.1 KiB`
//     (fits in default 48 KiB SMEM on every arch sm_70..sm_90a with >= 2 CTAs/SM!)
//   - Supports single-seq decode/tree AND `C > 1` continuous batching (`d_seqs` / `d_batch_slot_ids`, linear or paged KV).
template <int BITS, int B, int GQA_G>
static __global__ void __launch_bounds__(256, 2) k_flash_attention_xq_kv2_multi_gqa_split(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_codes,
    const uint32_t* __restrict__ k_qjl5,
    const uint8_t* __restrict__ v_codes,
    const uint16_t* __restrict__ v_unit,
    const float* __restrict__ mu_k,
    const float* __restrict__ mu_v,
    int M, int prefix_len,
    int n_head, int n_head_kv, int n_splits,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    const uint32_t* __restrict__ tree_mask,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ prefix_len_ptr,
    float* __restrict__ d_part_out,
    float2* __restrict__ d_part_ml,
    float* __restrict__ attn_out,
    const BatchSeqDesc* __restrict__ seqs,
    const int32_t* __restrict__ tok_seq_id,
    int block_table_stride,
    int kv_slot_stride,
    const int32_t* __restrict__ batch_slot_ids,
    int single_slot_id) {
  static_assert(B == 2 || B == 4, "k_flash_attention_xq_kv2_multi_gqa_split supports B in {2, 4}");
  static_assert(GQA_G >= 1 && GQA_G <= 4 && (GQA_G * B) <= 8,
                "GQA_G * B <= 8 keeps SMEM <= 12.2 KiB and 0 local spills");
  constexpr int kWarps = 8;
  constexpr int kD = B * 128;
  constexpr int kCodeB = xq_kv2_code_bytes_128(BITS);
  __shared__ float4 s_qr4[GQA_G][B][32];
  __shared__ float4 s_sq4[GQA_G][B][32];
  __shared__ float s_qmu[GQA_G];
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ float s_wscale[kWarps];
  __shared__ float s_out[kWarps][128];
  __shared__ float s_inv_sum;
  __shared__ float s_gsum;

  const int gqa = n_head / n_head_kv;
  const int groups_per_kv = (gqa + GQA_G - 1) / GQA_G;
  const int grp = static_cast<int>(blockIdx.x);
  const int hkv = grp / groups_per_kv;
  const int sub = grp - hkv * groups_per_kv;
  const int h0 = hkv * gqa + sub * GQA_G;
  const int g_cnt = min(GQA_G, (hkv + 1) * gqa - h0);
  const int sp = static_cast<int>(blockIdx.y);
  const int m = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);

  const bool use_paged = (block_table_stride > 0 && block_tables != nullptr);
  const int eff_pref = (seqs == nullptr && batch_slot_ids == nullptr && prefix_len_ptr != nullptr)
                           ? prefix_len_ptr[0]
                           : prefix_len;
  BatchSeqDesc sd;
  int mu_slot = single_slot_id;
  if (batch_slot_ids != nullptr) {
    const int sid = batch_slot_ids[m];
    const int p_m = positions[m];
    mu_slot = sid;
    const int kv_b = use_paged ? sid : (sid * kv_slot_stride);
    sd = BatchSeqDesc{m, 1, kv_b, p_m};
  } else if (seqs != nullptr) {
    sd = seqs[tok_seq_id[m]];
    mu_slot = use_paged ? sd.kv_base : (kv_slot_stride > 0 ? (sd.kv_base / kv_slot_stride) : 0);
  } else {
    const int kv_b = use_paged ? single_slot_id : 0;
    sd = BatchSeqDesc{0, M, kv_b, eff_pref};
  }
  const int m_local = m - sd.tok_offset;

  const int pos_m = positions ? positions[m] : (sd.prefix_len + m_local);
  const int min_pos = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_begin = max(0, min_pos);
  const int hist_end = min(sd.prefix_len, pos_m + 1);
  const int hist_len = max(0, hist_end - hist_begin);
  const int chunk = (hist_len + n_splits - 1) / n_splits;
  const int sp_begin = hist_begin + sp * chunk;
  const int sp_end = min(hist_end, sp_begin + chunk);

  if (n_splits > 1 && sp > 0 && sp_begin >= sp_end) {
    if (tid < g_cnt) {
      const size_t part_idx = (static_cast<size_t>(m) * n_head + (h0 + tid)) * n_splits + sp;
      d_part_ml[part_idx] = make_float2(-1e30f, 0.0f);
    }
    return;
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_sub_kv = n_head_kv * B;
  const float c_lut = (lane < (1 << BITS)) ? xq::kv::sphere_lloyd_centroid(BITS, static_cast<uint8_t>(lane)) : 0.0f;
  const float* muk = mu_k ? (mu_k + (static_cast<size_t>(mu_slot) * n_sub_kv + static_cast<size_t>(hkv) * B) * 128) : nullptr;
  const float* muv = mu_v ? (mu_v + (static_cast<size_t>(mu_slot) * n_sub_kv + static_cast<size_t>(hkv) * B) * 128) : nullptr;

  if (warp < g_cnt) {
    const int h = h0 + warp;
    const float* q_src = q + (static_cast<size_t>(m) * n_head + h) * kD;
    const bool need_qmu = (softcap > 0.0f && muk != nullptr);
    float q_mu0 = 0.0f;
#pragma unroll 1
    for (int b = 0; b < B; ++b) {
      float qr[4];
      float sq[4];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int idx = w * 32 + lane;
        const float qv = __ldg(&q_src[b * 128 + idx]);
        qr[w] = qv;
        if (need_qmu) q_mu0 = __fmaf_rn(qv, __ldg(&muk[b * 128 + idx]), q_mu0);
      }
      xq_kv2_rot128_fwd_warp(qr, lane);
      s_qr4[warp][b][lane] = make_float4(qr[0], qr[1], qr[2], qr[3]);
#pragma unroll
      for (int w = 0; w < 4; ++w) sq[w] = qr[w] * xq::kv::qjl_rademacher(w * 32 + lane);
      xq_kv2_fwht128_warp(sq, lane);
      s_sq4[warp][b][lane] = make_float4(sq[0], sq[1], sq[2], sq[3]);
    }
    if (need_qmu) {
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) q_mu0 += __shfl_xor_sync(0xFFFFFFFFu, q_mu0, s);
    }
    if (lane == 0) s_qmu[warp] = q_mu0;
  } else if (warp < GQA_G && lane == 0) {
    s_qmu[warp] = 0.0f;
  }
  __syncthreads();

  float m_max[GQA_G];
  float l_sum[GQA_G];
  float or_acc[GQA_G][B][4];
#pragma unroll
  for (int g = 0; g < GQA_G; ++g) {
    m_max[g] = -1e30f;
    l_sum[g] = 0.0f;
#pragma unroll
    for (int b = 0; b < B; ++b) {
      or_acc[g][b][0] = 0.0f;
      or_acc[g][b][1] = 0.0f;
      or_acc[g][b][2] = 0.0f;
      or_acc[g][b][3] = 0.0f;
    }
  }

  const int n_hist_sp = max(0, sp_end - sp_begin);
  const int n_cur_sp = (sp == 0) ? max(0, sd.tok_count) : 0;
  const int total_steps = n_hist_sp + n_cur_sp;
  const uint32_t mask_m = (sp == 0 && tree_mask != nullptr) ? tree_mask[m] : 0u;

  for (int step = warp; step < total_steps; step += kWarps) {
    int slot = -1;
    if (step < n_hist_sp) {
      const int t = sp_begin + step;
      if (use_paged) {
        const int bid = block_tables[sd.kv_base * block_table_stride + (t >> 4)];
        if (bid >= 0) slot = (bid << 4) + (t & 15);
      } else {
        slot = sd.kv_base + (is_sliding ? (t % kv_ring_cap) : t);
      }
    } else {
      const int j = step - n_hist_sp;
      const int pos_j = positions ? positions[sd.tok_offset + j] : (sd.prefix_len + j);
      const bool visible = tree_mask ? ((j < 32) && (((mask_m >> j) & 1u) != 0u) && (pos_j >= min_pos))
                                     : ((j <= m_local) && (pos_j >= min_pos));
      if (visible) {
        if (kv_slots != nullptr) {
          slot = kv_slots[sd.tok_offset + j];
        } else if (use_paged) {
          const int bid = block_tables[sd.kv_base * block_table_stride + (pos_j >> 4)];
          if (bid >= 0) slot = (bid << 4) + (pos_j & 15);
        } else {
          slot = sd.kv_base + (is_sliding ? (pos_j % kv_ring_cap) : pos_j);
        }
      }
    }
    if (slot < 0) continue;

    const size_t base_sh = static_cast<size_t>(slot) * n_sub_kv + static_cast<size_t>(hkv) * B;
    float dot_g[GQA_G];
#pragma unroll
    for (int g = 0; g < GQA_G; ++g) dot_g[g] = 0.0f;

#pragma unroll 1
    for (int b = 0; b < B; ++b) {
      const size_t h_off = base_sh + static_cast<size_t>(b);
      const uint32_t* kq = k_qjl5 + h_off * 5;
      const uint32_t qjl_lane = (lane < 5) ? __ldg(&kq[lane]) : 0u;
      const uint32_t meta = __shfl_sync(0xFFFFFFFFu, qjl_lane, 4);
      const float eff_ku = xq::f16_to_f32(static_cast<uint16_t>(meta & 0xFFFFu));
      const float rn_c = xq::f16_to_f32(static_cast<uint16_t>(meta >> 16));
      if (eff_ku > 0.0f || rn_c > 0.0f) {
        uint8_t kq4[4];
        xq_kv2_load_unpack_4<BITS>(k_codes + h_off * kCodeB, lane, kq4);
        float ck[4];
        float qs[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          ck[w] = eff_ku * __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(kq4[w]));
          const uint32_t bits_w = __shfl_sync(0xFFFFFFFFu, qjl_lane, w);
          qs[w] = ((bits_w >> lane) & 1u) ? rn_c : -rn_c;
        }
#pragma unroll
        for (int g = 0; g < GQA_G; ++g) {
          if (g < g_cnt) {
            const float4 qrv = s_qr4[g][b][lane];
            const float4 sqv = s_sq4[g][b][lane];
            float d = __fmaf_rn(qrv.x, ck[0], __fmaf_rn(qrv.y, ck[1], __fmaf_rn(qrv.z, ck[2], qrv.w * ck[3])));
            d = __fmaf_rn(sqv.x, qs[0], __fmaf_rn(sqv.y, qs[1], __fmaf_rn(sqv.z, qs[2], __fmaf_rn(sqv.w, qs[3], d))));
            dot_g[g] += d;
          }
        }
      }
    }

    float alpha_g[GQA_G];
    float beta_g[GQA_G];
#pragma unroll
    for (int g = 0; g < GQA_G; ++g) {
      if (g < g_cnt) {
        float dg = dot_g[g];
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) dg += __shfl_xor_sync(0xFFFFFFFFu, dg, s);
        float dot = (s_qmu[g] + dg) * attn_scale;
        if (softcap > 0.0f) dot = softcap * fast_tanhf(dot / softcap);
        const float m_new = fmaxf(m_max[g], dot);
        const float alpha = __expf(m_max[g] - m_new);
        const float beta = __expf(dot - m_new);
        l_sum[g] = l_sum[g] * alpha + beta;
        m_max[g] = m_new;
        alpha_g[g] = alpha;
        beta_g[g] = beta;
      } else {
        alpha_g[g] = 1.0f;
        beta_g[g] = 0.0f;
      }
    }

#pragma unroll
    for (int b = 0; b < B; ++b) {
      const size_t h_off = base_sh + static_cast<size_t>(b);
      const float eff_vu = xq::f16_to_f32(__ldg(&v_unit[h_off]));
      float cv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (eff_vu > 0.0f) {
        uint8_t vq4[4];
        xq_kv2_load_unpack_4<BITS>(v_codes + h_off * kCodeB, lane, vq4);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          cv[w] = eff_vu * __shfl_sync(0xFFFFFFFFu, c_lut, static_cast<int>(vq4[w]));
        }
      }
#pragma unroll
      for (int g = 0; g < GQA_G; ++g) {
        if (g < g_cnt) {
          const float ag = alpha_g[g];
          const float bg = beta_g[g];
          or_acc[g][b][0] = __fmaf_rn(bg, cv[0], or_acc[g][b][0] * ag);
          or_acc[g][b][1] = __fmaf_rn(bg, cv[1], or_acc[g][b][1] * ag);
          or_acc[g][b][2] = __fmaf_rn(bg, cv[2], or_acc[g][b][2] * ag);
          or_acc[g][b][3] = __fmaf_rn(bg, cv[3], or_acc[g][b][3] * ag);
        }
      }
    }
  }

#pragma unroll
  for (int g = 0; g < GQA_G; ++g) {
    if (g < g_cnt) {
      if (lane == 0) {
        s_max[warp] = m_max[g];
        s_sum[warp] = l_sum[g];
      }
      __syncthreads();
      const int h = h0 + g;
      const size_t part_idx = (static_cast<size_t>(m) * n_head + h) * n_splits + sp;
      if (tid == 0) {
        float g_max = -1e30f;
#pragma unroll
        for (int wp = 0; wp < kWarps; ++wp) {
          if (s_sum[wp] > 0.0f) g_max = fmaxf(g_max, s_max[wp]);
        }
        float g_sum = 0.0f;
#pragma unroll
        for (int wp = 0; wp < kWarps; ++wp) {
          const float ws = (s_sum[wp] > 0.0f) ? __expf(s_max[wp] - g_max) : 0.0f;
          s_wscale[wp] = ws;
          g_sum += s_sum[wp] * ws;
        }
        s_gsum = g_sum;
        s_inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        if (n_splits > 1) {
          d_part_ml[part_idx] = make_float2(g_max, g_sum);
        }
      }
      __syncthreads();

      float* dst_head = (n_splits == 1)
                            ? (attn_out + (static_cast<size_t>(m) * n_head + h) * kD)
                            : (d_part_out + part_idx * kD);
      const float inv_sum = s_inv_sum;
      const bool has_muv = (s_gsum > 0.0f && muv != nullptr);

#pragma unroll
      for (int b = 0; b < B; ++b) {
#pragma unroll
        for (int w = 0; w < 4; ++w) s_out[warp][w * 32 + lane] = or_acc[g][b][w];
        __syncthreads();
        if (warp == 0) {
          float val[4];
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            float acc = 0.0f;
#pragma unroll
            for (int wp = 0; wp < kWarps; ++wp) acc = __fmaf_rn(s_out[wp][w * 32 + lane], s_wscale[wp], acc);
            val[w] = (n_splits == 1) ? (acc * inv_sum) : acc;
          }
          if (n_splits == 1) {
            xq_kv2_rot128_inv_warp(val, lane);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
              const int idx = w * 32 + lane;
              dst_head[b * 128 + idx] = val[w] + (has_muv ? __ldg(&muv[b * 128 + idx]) : 0.0f);
            }
          } else {
#pragma unroll
            for (int w = 0; w < 4; ++w) {
              dst_head[b * 128 + w * 32 + lane] = val[w];
            }
          }
        }
        __syncthreads();
      }
    }
  }
}

template <int B>
static __global__ void __launch_bounds__(32 * B) k_xq_kv2_multi_split_combine(
    const float* __restrict__ d_part_out,
    const float2* __restrict__ d_part_ml,
    const float* __restrict__ mu_v,
    int n_head, int n_head_kv, int n_splits,
    float* __restrict__ attn_out,
    const BatchSeqDesc* __restrict__ seqs,
    const int32_t* __restrict__ tok_seq_id,
    bool use_paged,
    int kv_slot_stride,
    const int32_t* __restrict__ batch_slot_ids,
    int single_slot_id) {
  static_assert(B == 2 || B == 4, "k_xq_kv2_multi_split_combine supports B in {2, 4}");
  constexpr int kD = B * 128;
  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int b = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;
  const int n_sub_kv = n_head_kv * B;
  const size_t base_sp = (static_cast<size_t>(m) * n_head + h) * n_splits;

  const float2 ml = (lane < n_splits) ? __ldg(&d_part_ml[base_sp + lane]) : make_float2(-1e30f, 0.0f);
  const float sp_sum = ml.y;
  const float sp_max = (sp_sum > 0.0f) ? ml.x : -1e30f;

  float g_max = sp_max;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) g_max = fmaxf(g_max, __shfl_xor_sync(0xFFFFFFFFu, g_max, off));
  const float ws_raw = (sp_sum > 0.0f) ? __expf(sp_max - g_max) : 0.0f;
  float g_sum = sp_sum * ws_raw;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) g_sum += __shfl_xor_sync(0xFFFFFFFFu, g_sum, off);
  const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
  const float w_sp = ws_raw * inv_sum;

  uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, sp_sum > 0.0f);
  float val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  while (active_mask != 0u) {
    const int sp = __ffs(static_cast<int>(active_mask)) - 1;
    active_mask &= (active_mask - 1u);
    const float ws = __shfl_sync(0xFFFFFFFFu, w_sp, sp);
    const float* psrc = d_part_out + (base_sp + sp) * kD + b * 128;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      val[w] = __fmaf_rn(__ldg(&psrc[w * 32 + lane]), ws, val[w]);
    }
  }

  xq_kv2_rot128_inv_warp(val, lane);
  int mu_slot = single_slot_id;
  if (batch_slot_ids != nullptr) {
    mu_slot = batch_slot_ids[m];
  } else if (seqs != nullptr) {
    const int kv_b = seqs[tok_seq_id[m]].kv_base;
    mu_slot = use_paged ? kv_b : (kv_slot_stride > 0 ? (kv_b / kv_slot_stride) : 0);
  }
  const float* muv =
      mu_v ? (mu_v + (static_cast<size_t>(mu_slot) * n_sub_kv + static_cast<size_t>(hkv) * B + b) * 128) : nullptr;
  const bool has_muv = (g_sum > 0.0f && muv != nullptr);
  float* dst = attn_out + (static_cast<size_t>(m) * n_head + h) * kD + b * 128;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const int idx = w * 32 + lane;
    dst[idx] = val[w] + (has_muv ? __ldg(&muv[idx]) : 0.0f);
  }
}

inline bool launch_flash_attention_xq_kv2_multi_gqa_split(
    cudaStream_t stream, int bits,
    const float* d_q,
    const uint8_t* d_k_codes, const uint32_t* d_k_qjl5,
    const uint8_t* d_v_codes, const uint16_t* d_v_unit,
    const float* d_mu_k, const float* d_mu_v,
    int M, int prefix_len, int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* d_positions, const int32_t* d_kv_slots,
    const uint32_t* d_tree_mask, float* d_attn_out,
    const int32_t* d_block_tables, int block_table_stride,
    const int32_t* d_prefix_len_ptr,
    void* scratch, size_t scratch_bytes,
    const BatchSeqDesc* d_seqs = nullptr,
    const int32_t* d_tok_seq_id = nullptr,
    int kv_slot_stride = 0,
    const int32_t* d_batch_slot_ids = nullptr,
    int single_slot_id = 0,
    int force_splits = 0) {
  static const bool disable_split_env = []() {
    const char* s = std::getenv("VX_XQ_KV2_NO_SPLIT_DECODE");
    return (s != nullptr && s[0] == '1');
  }();
  if (disable_split_env || M <= 0 || n_head <= 0 || n_head_kv <= 0 || (n_head % n_head_kv) != 0 ||
      (head_dim != 256 && head_dim != 512) || d_attn_out == nullptr) {
    return false;
  }
  if ((d_seqs != nullptr && d_tok_seq_id == nullptr) ||
      (d_batch_slot_ids != nullptr && d_positions == nullptr)) {
    return false;
  }
  const int eff_bt_stride =
      (d_block_tables != nullptr && block_table_stride == 0 &&
       d_seqs == nullptr && d_batch_slot_ids == nullptr && single_slot_id == 0)
          ? 1
          : block_table_stride;
  const bool use_paged = (eff_bt_stride > 0 && d_block_tables != nullptr);
  const int gqa = n_head / n_head_kv;
  const int gqa_g = (head_dim == 256) ? ((gqa <= 2) ? 2 : 4) : 2;
  const int groups_per_kv = (gqa + gqa_g - 1) / gqa_g;
  const int n_groups = n_head_kv * groups_per_kv;
  const AxdGpuDevInfo ginfo = axd_current_gpu_info(nullptr, stream);
  const int sm_cnt = (ginfo.sms > 0) ? ginfo.sms : 80;
  const int base_ctas = n_groups * M;
  int want_splits = (force_splits > 0) ? force_splits : ((sm_cnt * 3 + base_ctas - 1) / base_ctas);
  if (want_splits < 1) want_splits = 1;
  if (want_splits > 32) want_splits = 32;
  if (force_splits <= 0 && d_prefix_len_ptr == nullptr) {
    if (d_batch_slot_ids == nullptr || prefix_len > 0) {
      const int eff_hist = (is_sliding && sliding_window > 0 && prefix_len > sliding_window)
                               ? sliding_window
                               : prefix_len;
      const int hist_splits = (eff_hist >= 256) ? ((eff_hist + 127) / 128) : 1;
      if (want_splits > hist_splits) want_splits = hist_splits;
    } else if (is_sliding && sliding_window > 0) {
      const int hist_splits = (sliding_window >= 256) ? ((sliding_window + 127) / 128) : 1;
      if (want_splits > hist_splits) want_splits = hist_splits;
    }
  }

  int n_splits = 1;
  float* d_part_out = nullptr;
  float2* d_part_ml = nullptr;
  if (want_splits > 1 && scratch != nullptr && scratch_bytes > 512ull) {
    const size_t mh = static_cast<size_t>(M) * static_cast<size_t>(n_head);
    const size_t hd_sz = static_cast<size_t>(head_dim);
    const size_t bytes_per_split = mh * (hd_sz * sizeof(float) + sizeof(float2));
    if (bytes_per_split > 0) {
      const size_t fit = (scratch_bytes - 512ull) / bytes_per_split;
      n_splits = static_cast<int>((fit < static_cast<size_t>(want_splits)) ? fit : static_cast<size_t>(want_splits));
      if (n_splits < 1) n_splits = 1;
      if (n_splits > 1) {
        const size_t out_bytes = (mh * static_cast<size_t>(n_splits) * hd_sz * sizeof(float) + 255ull) & ~size_t(255);
        d_part_out = reinterpret_cast<float*>(scratch);
        d_part_ml = reinterpret_cast<float2*>(static_cast<uint8_t*>(scratch) + out_bytes);
      }
    }
  }

  // Short-KV small-batch under-occupancy guard:
  // When short history (<256) caps `want_splits == 1` and GQA grouping leaves SMs idle (`base_ctas < sm_cnt`),
  // fall back to full-occupancy `n_head * M` CTAs (L2-resident KV).
  if (force_splits <= 0 && want_splits == 1 && n_splits == 1 &&
      n_groups < n_head && base_ctas < sm_cnt &&
      d_prefix_len_ptr == nullptr &&
      (d_batch_slot_ids == nullptr || prefix_len > 0)) {
    return false;
  }

  const dim3 grid(static_cast<unsigned>(n_groups), static_cast<unsigned>(n_splits), static_cast<unsigned>(M));
  auto dispatch_b_g = [&]<int B_T, int G_T>() {
    if (bits == 2) {
      k_flash_attention_xq_kv2_multi_gqa_split<2, B_T, G_T><<<grid, 256, 0, stream>>>(
          d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
          M, prefix_len, n_head, n_head_kv, n_splits,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_positions, d_kv_slots, d_tree_mask, d_block_tables, d_prefix_len_ptr,
          d_part_out, d_part_ml, d_attn_out,
          d_seqs, d_tok_seq_id, eff_bt_stride, kv_slot_stride, d_batch_slot_ids, single_slot_id);
    } else if (bits == 3) {
      k_flash_attention_xq_kv2_multi_gqa_split<3, B_T, G_T><<<grid, 256, 0, stream>>>(
          d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
          M, prefix_len, n_head, n_head_kv, n_splits,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_positions, d_kv_slots, d_tree_mask, d_block_tables, d_prefix_len_ptr,
          d_part_out, d_part_ml, d_attn_out,
          d_seqs, d_tok_seq_id, eff_bt_stride, kv_slot_stride, d_batch_slot_ids, single_slot_id);
    } else {
      k_flash_attention_xq_kv2_multi_gqa_split<4, B_T, G_T><<<grid, 256, 0, stream>>>(
          d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
          M, prefix_len, n_head, n_head_kv, n_splits,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_positions, d_kv_slots, d_tree_mask, d_block_tables, d_prefix_len_ptr,
          d_part_out, d_part_ml, d_attn_out,
          d_seqs, d_tok_seq_id, eff_bt_stride, kv_slot_stride, d_batch_slot_ids, single_slot_id);
    }
    if (n_splits > 1) {
      const dim3 cgrid(static_cast<unsigned>(n_head), static_cast<unsigned>(M));
      k_xq_kv2_multi_split_combine<B_T><<<cgrid, 32 * B_T, 0, stream>>>(
          d_part_out, d_part_ml, d_mu_v, n_head, n_head_kv, n_splits,
          d_attn_out, d_seqs, d_tok_seq_id, use_paged, kv_slot_stride, d_batch_slot_ids, single_slot_id);
    }
  };
  if (head_dim == 256) {
    if (gqa_g == 2) dispatch_b_g.template operator()<2, 2>();
    else dispatch_b_g.template operator()<2, 4>();
  } else {
    dispatch_b_g.template operator()<4, 2>();
  }
  return true;
}

inline void launch_flash_attention_xq_kv2_rot128_m1(
    cudaStream_t stream, int bits,
    const float* d_q,
    const uint8_t* d_k_codes, const uint32_t* d_k_qjl5,
    const uint8_t* d_v_codes, const uint16_t* d_v_unit,
    const float* d_mu_k, const float* d_mu_v,
    int prefix_len, int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* d_positions, const int32_t* d_kv_slots,
    const uint32_t* d_tree_mask, float* d_attn_out,
    const int32_t* d_block_table, const int32_t* d_prefix_len_ptr,
    FitqAct128* d_xq_out, float* d_x_rot_fp32, float* d_x_sum_fp32, __half* d_x_rot_f16,
    bool vtq_r64, bool vtq_adapair,
    void* scratch = nullptr, size_t scratch_bytes = 0) {
  if (n_head <= 0) return;
  if (launch_flash_attention_xq_kv2_gqa4_split(
          stream, bits, d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
          /*M=*/1, prefix_len, n_head, n_head_kv,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_block_table, d_prefix_len_ptr,
          scratch, scratch_bytes, d_xq_out, d_x_rot_fp32, d_x_sum_fp32, d_x_rot_f16,
          vtq_r64, vtq_adapair)) {
    return;
  }
  const unsigned grid = static_cast<unsigned>(n_head);
  if (bits == 2) {
    k_flash_attention_xq_kv2_rot128_m1<2><<<grid, 1024, 0, stream>>>(
        d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
        prefix_len, n_head, n_head_kv, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_block_table, d_prefix_len_ptr,
        d_xq_out, d_x_rot_fp32, d_x_sum_fp32, d_x_rot_f16, vtq_r64, vtq_adapair);
  } else if (bits == 3) {
    k_flash_attention_xq_kv2_rot128_m1<3><<<grid, 1024, 0, stream>>>(
        d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
        prefix_len, n_head, n_head_kv, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_block_table, d_prefix_len_ptr,
        d_xq_out, d_x_rot_fp32, d_x_sum_fp32, d_x_rot_f16, vtq_r64, vtq_adapair);
  } else {
    k_flash_attention_xq_kv2_rot128_m1<4><<<grid, 1024, 0, stream>>>(
        d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
        prefix_len, n_head, n_head_kv, attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out, d_block_table, d_prefix_len_ptr,
        d_xq_out, d_x_rot_fp32, d_x_sum_fp32, d_x_rot_f16, vtq_r64, vtq_adapair);
  }
}

inline bool xq_kv2_wmma_supported(int bits) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
  static int8_t wmma_cap_per_dev[64] = {};
  if (dev < 64 && wmma_cap_per_dev[dev] != 0) return wmma_cap_per_dev[dev] > 0;
  int maj = 0, minr = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    return false;
  }
  bool ok = (maj * 10 + minr) >= 70;
  if (ok) {
    cudaFuncAttributes fa{};
    const cudaError_t err =
        (bits == 2) ? cudaFuncGetAttributes(&fa, k_flash_prefill_xq_kv2_wmma<2>)
        : (bits == 3) ? cudaFuncGetAttributes(&fa, k_flash_prefill_xq_kv2_wmma<3>)
                      : cudaFuncGetAttributes(&fa, k_flash_prefill_xq_kv2_wmma<4>);
    ok = (err == cudaSuccess) && (fa.binaryVersion >= 70) &&
         (fa.ptxVersion == 0 || fa.ptxVersion >= 70);
  }
  if (dev < 64) wmma_cap_per_dev[dev] = ok ? 1 : -1;
  return ok;
}

inline void launch_flash_attention_xq_kv2(
    cudaStream_t stream, int bits,
    const float* d_q,
    const uint8_t* d_k_codes, const uint32_t* d_k_qjl5,
    const uint8_t* d_v_codes, const uint16_t* d_v_unit,
    const float* d_mu_k, const float* d_mu_v,
    const BatchSeqDesc* d_seqs, const int32_t* d_tok_seq_id,
    int M, int prefix_len, int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* d_positions, const int32_t* d_kv_slots,
    const uint32_t* d_tree_mask, float* d_attn_out,
    const int32_t* d_block_tables = nullptr, int block_table_stride = 0,
    const int32_t* d_prefix_len_ptr = nullptr,
    const int32_t* d_vision_block_id = nullptr,
    int kv_slot_stride = 0,
    bool force_scalar = false,
    int head_dim = 128,
    void* scratch = nullptr,
    size_t scratch_bytes = 0,
    const int32_t* d_batch_slot_ids = nullptr,
    int single_slot_id = 0,
    const BatchSeqDesc* h_seqs = nullptr,
    int n_seqs = 0,
    int max_seq_toks = 0) {
  if (M <= 0 || n_head <= 0) return;
  static const bool disable_wmma_env = []() {
    const char* s = std::getenv("VX_XQ_KV2_SCALAR_PREFILL");
    return (s != nullptr && s[0] == '1');
  }();

  // 0) Batched Multi-Sequence Causal Prefill (`max_seq_toks >= 16`, `d_tree_mask == nullptr`, `h_seqs != nullptr`):
  //    Dispatch each sequence through Path 1 (O(N) Decompress -> FP16 Tensor-Core FlashPrefill / Hopper FA3)
  //    or Path 2 (Inline sm_70/WMMA) for prefill seqs (`tok_count >= 16`), and Path 3/4 for any short decode seqs
  //    in a mixed batch, avoiding O(M*N) decode fallback on continuous-batching prefill.
  if (!force_scalar && !disable_wmma_env &&
      d_seqs != nullptr && h_seqs != nullptr && n_seqs > 0 && max_seq_toks >= 16 &&
      d_batch_slot_ids == nullptr && d_tree_mask == nullptr &&
      d_prefix_len_ptr == nullptr && d_vision_block_id == nullptr &&
      n_head_kv > 0 && (n_head % n_head_kv) == 0 &&
      (head_dim == 128 || head_dim == 256 || head_dim == 512) &&
      (bits == 2 || bits == 3 || bits == 4)) {
    bool all_ok = true;
    for (int s = 0; s < n_seqs; ++s) {
      const BatchSeqDesc& sd = h_seqs[s];
      if (sd.tok_count < 0 || sd.tok_offset < 0 || sd.tok_offset + sd.tok_count > M ||
          sd.prefix_len < 0 || sd.kv_base < 0) {
        all_ok = false;
        break;
      }
    }
    if (all_ok) {
      const bool use_paged = (d_block_tables != nullptr && block_table_stride > 0);
      // Fast Batched Path (0a): For multi-seq short/medium prefill (`n_seqs >= 4`, `max_seq_toks < 512`, `D == 128`,
      // non-sliding) on sm_80+, fuse all `n_seqs` into 1 Batched Decompress + 1 `k_flash_batch_prefill_m16n8k16_d128_sm86`
      // launch instead of `2 * n_seqs` serial tiny launches (`7,056 -> 108` launches on C=64!).
      if (n_seqs >= 4 && head_dim == 128 && !is_sliding &&
          scratch != nullptr && scratch_bytes > 0) {
        const AxdGpuDevInfo ginfo_b = axd_current_gpu_info(nullptr, stream);
        if (ginfo_b.cc_major >= 8) {
          size_t tot_kv = 0;
          int max_seq_kv = 0;
          int eff_max_seq_toks = 0;
          for (int s = 0; s < n_seqs; ++s) {
            const int skv = h_seqs[s].prefix_len + h_seqs[s].tok_count;
            tot_kv += static_cast<size_t>(skv);
            if (skv > max_seq_kv) max_seq_kv = skv;
            if (h_seqs[s].tok_count > eff_max_seq_toks) eff_max_seq_toks = h_seqs[s].tok_count;
          }
          const int gqa = n_head / n_head_kv;
          const int tiles_per_seq = (eff_max_seq_toks * gqa + 127) / 128;
          auto al256 = [](size_t n) -> size_t { return (n + 255ull) & ~size_t(255); };
          const size_t seq_bytes = al256(static_cast<size_t>(n_seqs) * sizeof(BatchSeqDesc));
          const size_t k_bytes = al256(tot_kv * static_cast<size_t>(n_head_kv) * 128ull * sizeof(__half));
          cudaFuncAttributes fa{};
          const bool bpf_compiled =
              (cudaFuncGetAttributes(&fa, k_flash_batch_prefill_m16n8k16_d128_sm86<false, false>) == cudaSuccess) &&
              (fa.sharedSizeBytes >= 1024u);
          if (!bpf_compiled) (void)cudaGetLastError();
          if (bpf_compiled && eff_max_seq_toks >= 16 && eff_max_seq_toks < 512 &&
              tot_kv > 0 && static_cast<size_t>(n_seqs) * static_cast<size_t>(tiles_per_seq) <= 65535ull &&
              seq_bytes + 2ull * k_bytes <= scratch_bytes) {
            uint8_t* base = static_cast<uint8_t*>(scratch);
            BatchSeqDesc* d_packed_seqs = reinterpret_cast<BatchSeqDesc*>(base);
            __half* dk_tmp = reinterpret_cast<__half*>(base + seq_bytes);
            __half* dv_tmp = reinterpret_cast<__half*>(base + seq_bytes + k_bytes);
            k_xq_kv2_pack_batch_seqs<<<1, 128, 0, stream>>>(d_seqs, n_seqs, d_packed_seqs);
            const int seq_items_max = std::max(1, max_seq_kv * n_head_kv);
            const int x_grid = std::min(256, (seq_items_max + 7) / 8);
            const dim3 dgrid(static_cast<unsigned>(x_grid), static_cast<unsigned>(n_seqs));
            if (bits == 2) {
              k_xq_kv2_decompress_batch_to_f16<2><<<dgrid, 256, 0, stream>>>(
                  d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
                  d_seqs, d_packed_seqs, n_seqs, n_head_kv, kv_slot_stride,
                  use_paged ? d_block_tables : nullptr, use_paged ? block_table_stride : 0,
                  dk_tmp, dv_tmp);
            } else if (bits == 3) {
              k_xq_kv2_decompress_batch_to_f16<3><<<dgrid, 256, 0, stream>>>(
                  d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
                  d_seqs, d_packed_seqs, n_seqs, n_head_kv, kv_slot_stride,
                  use_paged ? d_block_tables : nullptr, use_paged ? block_table_stride : 0,
                  dk_tmp, dv_tmp);
            } else {
              k_xq_kv2_decompress_batch_to_f16<4><<<dgrid, 256, 0, stream>>>(
                  d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
                  d_seqs, d_packed_seqs, n_seqs, n_head_kv, kv_slot_stride,
                  use_paged ? d_block_tables : nullptr, use_paged ? block_table_stride : 0,
                  dk_tmp, dv_tmp);
            }
            const dim3 pgrid(static_cast<unsigned>(n_head_kv), static_cast<unsigned>(n_seqs * tiles_per_seq));
            static AxdSmemAttrCache xq_bpf_attr{};
            (void)axd_configure_smem_attr(k_flash_batch_prefill_m16n8k16_d128_sm86<false, false>, 0, xq_bpf_attr, stream);
            k_flash_batch_prefill_m16n8k16_d128_sm86<false, false><<<pgrid, 256, 0, stream>>>(
                d_q, dk_tmp, dv_tmp, d_packed_seqs, n_seqs, tiles_per_seq,
                n_head, n_head_kv, attn_scale, softcap, false, sliding_window,
                static_cast<int>(tot_kv), d_attn_out, nullptr, nullptr, nullptr, 0);
            return;
          }
        }
      }
      const size_t n_sub_kv = static_cast<size_t>(n_head_kv) * static_cast<size_t>(head_dim / 128);
      const size_t code_b = static_cast<size_t>(xq_kv2_code_bytes_128(bits));
      const size_t q_dim = static_cast<size_t>(n_head) * static_cast<size_t>(head_dim);
      for (int s = 0; s < n_seqs; ++s) {
        const BatchSeqDesc& sd = h_seqs[s];
        if (sd.tok_count <= 0) continue;
        const int seq_slot_id =
            use_paged ? sd.kv_base
                      : (kv_slot_stride > 0 ? (sd.kv_base / kv_slot_stride) : 0);
        const uint8_t* seq_k_codes = d_k_codes;
        const uint32_t* seq_k_qjl5 = d_k_qjl5;
        const uint8_t* seq_v_codes = d_v_codes;
        const uint16_t* seq_v_unit = d_v_unit;
        if (!use_paged && sd.kv_base > 0) {
          const size_t row_off = static_cast<size_t>(sd.kv_base) * n_sub_kv;
          seq_k_codes += row_off * code_b;
          seq_k_qjl5 += row_off * 5ull;
          seq_v_codes += row_off * code_b;
          seq_v_unit += row_off;
        }
        const size_t q_off = static_cast<size_t>(sd.tok_offset) * q_dim;
        launch_flash_attention_xq_kv2(
            stream, bits, d_q + q_off,
            seq_k_codes, seq_k_qjl5, seq_v_codes, seq_v_unit,
            d_mu_k, d_mu_v,
            /*d_seqs=*/nullptr, /*d_tok_seq_id=*/nullptr,
            sd.tok_count, sd.prefix_len, n_head, n_head_kv,
            attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
            d_positions ? (d_positions + sd.tok_offset) : nullptr,
            /*d_kv_slots=*/nullptr, /*d_tree_mask=*/nullptr,
            d_attn_out + q_off,
            use_paged ? d_block_tables : nullptr,
            use_paged ? block_table_stride : 0,
            /*d_prefix_len_ptr=*/nullptr, /*d_vision_block_id=*/nullptr,
            /*kv_slot_stride=*/0,
            /*force_scalar=*/false, head_dim, scratch, scratch_bytes,
            /*d_batch_slot_ids=*/nullptr, /*single_slot_id=*/seq_slot_id);
      }
      return;
    }
  }

  const int32_t* bt_single =
      (block_table_stride > 0 && d_block_tables != nullptr)
          ? (d_block_tables + static_cast<size_t>(single_slot_id) * static_cast<size_t>(block_table_stride))
          : nullptr;
  const float* mu_k_single =
      (d_mu_k != nullptr && single_slot_id > 0)
          ? (d_mu_k + static_cast<size_t>(single_slot_id) * static_cast<size_t>(n_head_kv) * static_cast<size_t>(head_dim))
          : d_mu_k;
  const float* mu_v_single =
      (d_mu_v != nullptr && single_slot_id > 0)
          ? (d_mu_v + static_cast<size_t>(single_slot_id) * static_cast<size_t>(n_head_kv) * static_cast<size_t>(head_dim))
          : d_mu_v;

  // 1) Roofline O(N) Zero-VRAM Decompress -> Existing 0-Spill FP16 Tensor-Core FlashPrefill
  //    Supports `head_dim in {128, 256, 512}`, `softcap`, `is_sliding`, `Paged KV`, `vision_block_id`, `sm_70..sm_120a`!
  const bool decomp_prefill_ok =
      (!force_scalar) && (!disable_wmma_env) &&
      (d_seqs == nullptr) && (d_batch_slot_ids == nullptr) &&
      (d_tree_mask == nullptr) && (d_kv_slots == nullptr) && (d_prefix_len_ptr == nullptr) &&
      ((M >= 16) || (M >= 1 && d_vision_block_id != nullptr)) &&
      (scratch != nullptr) && (scratch_bytes > 0);
  if (decomp_prefill_ok &&
      launch_flash_prefill_xq_kv2_via_f16_scratch(
          stream, bits, d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit,
          mu_k_single, mu_v_single, M, prefix_len, n_head, n_head_kv, head_dim,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_positions, d_attn_out, bt_single, d_vision_block_id, scratch, scratch_bytes)) {
    return;
  }

  // 2) Inline Tensor-Core FlashPrefill fallback (for `head_dim == 128` when scratch unavailable or >64K single-head)
  const bool wmma_prefill_ok =
      (!force_scalar) && (!disable_wmma_env) && (head_dim == 128) &&
      (d_seqs == nullptr) && (d_batch_slot_ids == nullptr) &&
      (d_tree_mask == nullptr) && (d_kv_slots == nullptr) &&
      (d_prefix_len_ptr == nullptr) && (d_vision_block_id == nullptr) &&
      (M >= 16) && (n_head_kv > 0) && ((n_head % n_head_kv) == 0) &&
      xq_kv2_wmma_supported(bits);
  if (wmma_prefill_ok) {
    const int gqa = n_head / n_head_kv;
    const int total_q = M * gqa;
    const AxdGpuDevInfo ginfo = axd_current_gpu_info(nullptr, stream);
    const int cc_full = ginfo.cc_major * 10 + ginfo.cc_minor;
    static const bool disable_native_pf = []() {
      const char* s = std::getenv("VX_XQ_KV2_WMMA_ONLY");
      return (s != nullptr && s[0] == '1');
    }();
    // 2a) Native Volta sm_70 0-spill m8n8k4 (kBQ=128, kBK=32, 48 KiB = 2 CTAs/SM)
    if (!disable_native_pf && cc_full == 70) {
      const dim3 ngrid(static_cast<unsigned>(n_head_kv),
                       static_cast<unsigned>((total_q + 127) / 128));
      auto try_sm70 = [&]<int B>() -> bool {
        static AxdSmemAttrCache attr_c{};
        cudaFuncAttributes fa{};
        if (cudaFuncGetAttributes(&fa, k_flash_prefill_xq_kv2_m8n8k4_sm70<B>) != cudaSuccess ||
            fa.sharedSizeBytes < sizeof(FlashPrefillSm70D128Smem)) {
          (void)cudaGetLastError();
          return false;
        }
        (void)axd_configure_smem_attr(k_flash_prefill_xq_kv2_m8n8k4_sm70<B>, 0, attr_c, stream);
        k_flash_prefill_xq_kv2_m8n8k4_sm70<B><<<ngrid, 256, 0, stream>>>(
            d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, mu_k_single, mu_v_single,
            M, prefix_len, n_head, n_head_kv, attn_scale, softcap,
            is_sliding, sliding_window, kv_ring_cap, d_attn_out, bt_single);
        return true;
      };
      bool launched = false;
      if (bits == 2)      launched = try_sm70.template operator()<2>();
      else if (bits == 3) launched = try_sm70.template operator()<3>();
      else                launched = try_sm70.template operator()<4>();
      if (launched) return;
    }
    // 2b) Portable WMMA fallback (sm_70+)
    const dim3 wgrid(static_cast<unsigned>(n_head_kv),
                     static_cast<unsigned>((total_q + XqKv2WmmaSmem::kBQ - 1) / XqKv2WmmaSmem::kBQ));
    if (bits == 2) {
      k_flash_prefill_xq_kv2_wmma<2><<<wgrid, 128, 0, stream>>>(
          d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, mu_k_single, mu_v_single,
          M, prefix_len, n_head, n_head_kv, attn_scale, softcap,
          is_sliding, sliding_window, kv_ring_cap, d_attn_out, bt_single);
    } else if (bits == 3) {
      k_flash_prefill_xq_kv2_wmma<3><<<wgrid, 128, 0, stream>>>(
          d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, mu_k_single, mu_v_single,
          M, prefix_len, n_head, n_head_kv, attn_scale, softcap,
          is_sliding, sliding_window, kv_ring_cap, d_attn_out, bt_single);
    } else {
      k_flash_prefill_xq_kv2_wmma<4><<<wgrid, 128, 0, stream>>>(
          d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, mu_k_single, mu_v_single,
          M, prefix_len, n_head, n_head_kv, attn_scale, softcap,
          is_sliding, sliding_window, kv_ring_cap, d_attn_out, bt_single);
    }
    return;
  }

  // 3) Decode / SpecTree / Continuous-Batch (`head_dim == 128`): 0-Spill GQA4-Shared + Split-KV
  const bool gqa4_split_ok =
      (!force_scalar) && (head_dim == 128) &&
      (d_vision_block_id == nullptr) &&
      (n_head_kv > 0) && ((n_head % n_head_kv) == 0);
  if (gqa4_split_ok &&
      launch_flash_attention_xq_kv2_gqa4_split(
          stream, bits, d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit,
          d_mu_k, d_mu_v, M, prefix_len, n_head, n_head_kv,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_positions, d_kv_slots, d_tree_mask, d_attn_out,
          (block_table_stride > 0) ? d_block_tables : nullptr, d_prefix_len_ptr,
          scratch, scratch_bytes,
          nullptr, nullptr, nullptr, nullptr, false, false, /*force_splits=*/0,
          d_seqs, d_tok_seq_id, block_table_stride, kv_slot_stride,
          d_batch_slot_ids, single_slot_id)) {
    return;
  }

  // 3b) Decode / SpecTree / Continuous-Batch (`head_dim == 256 || head_dim == 512`, Gemma-4):
  //     0-Spill Multi-Block GQA-Shared + Split-KV
  const bool multi_gqa_split_ok =
      (!force_scalar) && (head_dim == 256 || head_dim == 512) &&
      (d_vision_block_id == nullptr) &&
      (n_head_kv > 0) && ((n_head % n_head_kv) == 0);
  if (multi_gqa_split_ok &&
      launch_flash_attention_xq_kv2_multi_gqa_split(
          stream, bits, d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit,
          d_mu_k, d_mu_v, M, prefix_len, n_head, n_head_kv, head_dim,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_positions, d_kv_slots, d_tree_mask, d_attn_out,
          (block_table_stride > 0) ? d_block_tables : nullptr, block_table_stride,
          d_prefix_len_ptr, scratch, scratch_bytes,
          d_seqs, d_tok_seq_id, kv_slot_stride, d_batch_slot_ids, single_slot_id)) {
    return;
  }

  // 4) Scalar / Batched / D=256|512 Multi-Block Attention
  const dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(M));
  if (head_dim == 256) {
    if (bits == 2) {
      k_flash_attention_xq_kv2_multi<2, 2><<<grid, 256, 0, stream>>>(
          d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
          d_seqs, d_tok_seq_id, M, prefix_len, n_head, n_head_kv,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_positions, d_kv_slots, d_tree_mask, d_attn_out,
          d_block_tables, block_table_stride, d_prefix_len_ptr, d_vision_block_id,
          kv_slot_stride, d_batch_slot_ids, single_slot_id);
    } else if (bits == 3) {
      k_flash_attention_xq_kv2_multi<3, 2><<<grid, 256, 0, stream>>>(
          d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
          d_seqs, d_tok_seq_id, M, prefix_len, n_head, n_head_kv,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_positions, d_kv_slots, d_tree_mask, d_attn_out,
          d_block_tables, block_table_stride, d_prefix_len_ptr, d_vision_block_id,
          kv_slot_stride, d_batch_slot_ids, single_slot_id);
    } else {
      k_flash_attention_xq_kv2_multi<4, 2><<<grid, 256, 0, stream>>>(
          d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
          d_seqs, d_tok_seq_id, M, prefix_len, n_head, n_head_kv,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_positions, d_kv_slots, d_tree_mask, d_attn_out,
          d_block_tables, block_table_stride, d_prefix_len_ptr, d_vision_block_id,
          kv_slot_stride, d_batch_slot_ids, single_slot_id);
    }
    return;
  }
  if (head_dim == 512) {
    if (bits == 2) {
      k_flash_attention_xq_kv2_multi<2, 4><<<grid, 256, 0, stream>>>(
          d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
          d_seqs, d_tok_seq_id, M, prefix_len, n_head, n_head_kv,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_positions, d_kv_slots, d_tree_mask, d_attn_out,
          d_block_tables, block_table_stride, d_prefix_len_ptr, d_vision_block_id,
          kv_slot_stride, d_batch_slot_ids, single_slot_id);
    } else if (bits == 3) {
      k_flash_attention_xq_kv2_multi<3, 4><<<grid, 256, 0, stream>>>(
          d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
          d_seqs, d_tok_seq_id, M, prefix_len, n_head, n_head_kv,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_positions, d_kv_slots, d_tree_mask, d_attn_out,
          d_block_tables, block_table_stride, d_prefix_len_ptr, d_vision_block_id,
          kv_slot_stride, d_batch_slot_ids, single_slot_id);
    } else {
      k_flash_attention_xq_kv2_multi<4, 4><<<grid, 256, 0, stream>>>(
          d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
          d_seqs, d_tok_seq_id, M, prefix_len, n_head, n_head_kv,
          attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
          d_positions, d_kv_slots, d_tree_mask, d_attn_out,
          d_block_tables, block_table_stride, d_prefix_len_ptr, d_vision_block_id,
          kv_slot_stride, d_batch_slot_ids, single_slot_id);
    }
    return;
  }
  if (bits == 2) {
    k_flash_attention_xq_kv2<2><<<grid, 256, 0, stream>>>(
        d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
        d_seqs, d_tok_seq_id, M, prefix_len, n_head, n_head_kv,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out,
        d_block_tables, block_table_stride, d_prefix_len_ptr, d_vision_block_id,
        kv_slot_stride, d_batch_slot_ids, single_slot_id);
  } else if (bits == 3) {
    k_flash_attention_xq_kv2<3><<<grid, 256, 0, stream>>>(
        d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
        d_seqs, d_tok_seq_id, M, prefix_len, n_head, n_head_kv,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out,
        d_block_tables, block_table_stride, d_prefix_len_ptr, d_vision_block_id,
        kv_slot_stride, d_batch_slot_ids, single_slot_id);
  } else {
    k_flash_attention_xq_kv2<4><<<grid, 256, 0, stream>>>(
        d_q, d_k_codes, d_k_qjl5, d_v_codes, d_v_unit, d_mu_k, d_mu_v,
        d_seqs, d_tok_seq_id, M, prefix_len, n_head, n_head_kv,
        attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
        d_positions, d_kv_slots, d_tree_mask, d_attn_out,
        d_block_tables, block_table_stride, d_prefix_len_ptr, d_vision_block_id,
        kv_slot_stride, d_batch_slot_ids, single_slot_id);
  }
}

}  // namespace axd::kern::gpu
