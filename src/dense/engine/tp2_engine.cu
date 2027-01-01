#include "spec/dflash_policy.h"
#include "dense/engine/tp2_engine.h"
#include "dense/engine/tp2_executor.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "core/error.h"
#include "gpu/device_ctx.cuh"
#include "kern/fitq_sp.cuh"
#include "kern/gpu_dense_ops.cuh"
#include "kern/gpu_fitq_sm86.cuh"
#include "kern/gpu_nvfp4_sm120.cuh"
#include "kern/gpu_tp2_nvlink.cuh"
#include "kern/gpu_vtq_sm70.cuh"
#include "kern/gpu_xq_kv_v2.cuh"
#include "dense/multi/collective_policy.h"
#include "dense/multi/exec_topology.h"
#include "dense/spec/paged_attn_policy.h"
#include "multi/peer_link_policy.h"
#include "probe/probe.h"
#include "quant/dequant.h"
#include "quant/fitq.h"
#include "quant/nvfp4.h"
#include "quant/vtq.h"

namespace axd::engine {

namespace {

using MultiSlotPrefillTapCallback = std::function<void(int slot_id, const uint16_t* d_taps_bf16, int start_pos, int num_tokens)>;

inline int compute_swa_ring_cap_tokens(int sliding_window, int max_context, int prefill_chunk_tokens = 512) {
  const int win = std::max(1, sliding_window);
  const int chunk = std::max(1, prefill_chunk_tokens);
  const int eff_win = (max_context > 0) ? std::min(win, max_context) : win;
  const int eff_chunk = (max_context > 0) ? std::min(chunk, max_context) : chunk;
  return std::max(1, eff_win + eff_chunk);
}

inline int compute_swa_kv_alloc_tokens(int sliding_window,
                                       int max_context,
                                       int prefill_chunk_tokens = 512,
                                       int max_spec_window = 32) {
  return compute_swa_ring_cap_tokens(sliding_window, max_context, prefill_chunk_tokens) +
         std::max(16, max_spec_window) + 8;
}

inline float* upload_raw_as_fp32(const ref::RawTensor& t) {
  if (!t.ptr() || t.nrows <= 0 || t.ncols <= 0) return nullptr;
  const size_t rb = t.row_bytes();
  const size_t n_elems = static_cast<size_t>(t.nrows) * static_cast<size_t>(t.ncols);
  std::vector<float> tmp(n_elems);
  for (int row = 0; row < t.nrows; ++row) {
    vx::quant::dequant_row_scaled(
        t.type, t.ptr() + static_cast<size_t>(row) * rb, t.ncols, t.scale2,
        tmp.data() + static_cast<size_t>(row) * static_cast<size_t>(t.ncols));
  }
  float* dp = nullptr;
  if (cudaError_t e = cudaMalloc(&dp, n_elems * sizeof(float)); e != cudaSuccess) {
    vx::fail("TP2 upload_raw_as_fp32 cudaMalloc failed: {}", cudaGetErrorString(e));
  }
  if (cudaError_t e = cudaMemcpy(dp, tmp.data(), n_elems * sizeof(float), cudaMemcpyHostToDevice); e != cudaSuccess) {
    (void)cudaFree(dp);
    vx::fail("TP2 upload_raw_as_fp32 cudaMemcpy failed: {}", cudaGetErrorString(e));
  }
  return dp;
}

inline constexpr int kKvFmtFp16 = 0;
inline constexpr int kKvFmtInt8 = 1;
inline constexpr int kKvFmtQ4Fwht = 2;
inline constexpr int kKvFmtXqKv2 = 3;

static __global__ void __launch_bounds__(256) k_tp2_scale_f32_inplace(
    float* __restrict__ d_x, int total, float scale) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    d_x[idx] *= scale;
  }
}

// Unified physical token index helper for SWA ring, contiguous Global KV, and Paged Global KV (`page_size = 16`).
__device__ __forceinline__ size_t kv_phys_token_idx(
    bool is_sliding, int kv_ring_cap, int slot_kv_stride,
    const int32_t* page_tables, int page_table_stride,
    int req_slot, int pos) {
  if (is_sliding) {
    return static_cast<size_t>(req_slot) * static_cast<size_t>(slot_kv_stride) +
           static_cast<size_t>(pos % kv_ring_cap);
  }
  if (page_tables) {
    const int pb = page_tables[static_cast<size_t>(req_slot) * static_cast<size_t>(page_table_stride) +
                               static_cast<size_t>(pos >> 4)];
    return (static_cast<size_t>(pb) << 4) | static_cast<size_t>(pos & 15);
  }
  return static_cast<size_t>(req_slot) * static_cast<size_t>(slot_kv_stride) + static_cast<size_t>(pos);
}

// Deterministic balanced 128-bit Rademacher sign pattern (64x +1, 64x -1 per 128-dim block).
// Breaks DC / periodic / Hadamard-basis spikes before FWHT (`R = H * diag(s)`, `R^T = diag(s) * H`, `R^T R = I`).
__device__ __forceinline__ float kv_rademacher_sign(int d) {
  constexpr uint32_t kMask[4] = {0x96A5C35Au, 0x695A3CA5u, 0xA5965AC3u, 0x5A69A53Cu};
  const uint32_t w = kMask[(d >> 5) & 3];
  return ((w >> (d & 31)) & 1u) ? -1.0f : 1.0f;
}

// Canonical involutory 128-point FWHT in warp registers (`v[u]` holds dim `u * 32 + lane`).
// Exact orthogonal rotation with Rademacher sign flip:
//   Forward (`INVERSE == false`): `R(x) = H_128 (s (*) x)`  -> `(R q) . (R k) == q . k`
//   Inverse (`INVERSE == true`):  `R^T(y) = s (*) (H_128 y)` -> `R^T (sum w_t R v_t) == sum w_t v_t`
template <bool INVERSE = false>
__device__ __forceinline__ void kv_fwht128_lane_strided(float (&v)[4], int lane) {
  if constexpr (!INVERSE) {
    v[0] *= kv_rademacher_sign(lane);
    v[1] *= kv_rademacher_sign(lane + 32);
    v[2] *= kv_rademacher_sign(lane + 64);
    v[3] *= kv_rademacher_sign(lane + 96);
  }
  const float a0 = v[0] + v[1], a1 = v[0] - v[1];
  const float a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2;
  v[1] = a1 + a3;
  v[2] = a0 - a2;
  v[3] = a1 - a3;
#pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const float peer = __shfl_xor_sync(0xFFFFFFFFu, v[u], mask);
      v[u] = (lane & mask) ? (peer - v[u]) : (v[u] + peer);
    }
  }
  constexpr float kInvSqrt128 = 0.08838834764831845f;
#pragma unroll
  for (int u = 0; u < 4; ++u) v[u] *= kInvSqrt128;
  if constexpr (INVERSE) {
    v[0] *= kv_rademacher_sign(lane);
    v[1] *= kv_rademacher_sign(lane + 32);
    v[2] *= kv_rademacher_sign(lane + 64);
    v[3] *= kv_rademacher_sign(lane + 96);
  }
}

template <bool INVERSE = false>
__device__ __forceinline__ float kv_fwht32_warp(float x, int lane) {
  if constexpr (!INVERSE) x *= kv_rademacher_sign(lane);
#pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
    const float peer = __shfl_xor_sync(0xFFFFFFFFu, x, mask);
    x = (lane & mask) ? (peer - x) : (x + peer);
  }
  x *= 0.1767766952966369f;  // 1 / sqrt(32)
  if constexpr (INVERSE) x *= kv_rademacher_sign(lane);
  return x;
}

// Applies canonical blockwise orthogonal Rademacher-FWHT in-place to `buf[0 .. head_dim-1]` using 1 warp.
template <bool INVERSE = false>
__device__ __forceinline__ void kv_fwht_warp_buf(float* buf, int head_dim, int lane) {
  if ((head_dim & 127) == 0) {
    for (int base = 0; base < head_dim; base += 128) {
      float v[4] = {buf[base + lane], buf[base + 32 + lane], buf[base + 64 + lane], buf[base + 96 + lane]};
      kv_fwht128_lane_strided<INVERSE>(v, lane);
      buf[base + lane]      = v[0];
      buf[base + 32 + lane] = v[1];
      buf[base + 64 + lane] = v[2];
      buf[base + 96 + lane] = v[3];
    }
  } else if ((head_dim & 31) == 0) {
    for (int base = 0; base < head_dim; base += 32) {
      buf[base + lane] = kv_fwht32_warp<INVERSE>(buf[base + lane], lane);
    }
  }
  __syncwarp();
}

// Unpacks 4 symmetric mid-riser 4-bit nibbles (`u in [0..15]` -> `q = 2*u - 15 in {-15,-13,..,-1,+1,..,+15}`)
// from `uint16_t` into 4 packed signed `int8_t` bytes for `__dp4a` and FP16 WMMA dequant (`scale = clip / 16`).
__device__ __forceinline__ int32_t unpack_q4x4_to_i8x4(uint16_t packed) {
  const int32_t n0 = static_cast<int32_t>((packed & 0xFu) << 1) - 15;
  const int32_t n1 = static_cast<int32_t>(((packed >> 4) & 0xFu) << 1) - 15;
  const int32_t n2 = static_cast<int32_t>(((packed >> 8) & 0xFu) << 1) - 15;
  const int32_t n3 = static_cast<int32_t>(((packed >> 12) & 0xFu) << 1) - 15;
  return (n0 & 0xFF) | ((n1 & 0xFF) << 8) | ((n2 & 0xFF) << 16) | ((n3 & 0xFF) << 24);
}

// Gaussian MSE-optimal 4-bit mid-riser quantizer helper (`u in [0..15]`):
// `clip = min(amax, max(2.55 * rms, 0.75 * amax))` gives ~19.9 dB SQNR (+3.1..4.5 dB over unclipped amax/7!).
__device__ __forceinline__ int q4_midriser_quant(float val, float inv_bin) {
  const int q = __float2int_rd(val * inv_bin + 8.0f);
  return max(0, min(15, q));
}

// ---- 2. Fused Bias + QK-Norm + V-Norm + RoPE / p-RoPE + SWA Ring / Paged Global / Q4-FWHT Cache Write ----
// Supports arbitrary head_dim <= 512 (1 warp per head!) across:
//   KV_FMT == 0: FP16 KV
//   KV_FMT == 1: Symmetric per-head INT8 + FP16 scale (~2x VRAM reduction)
//   KV_FMT == 2: FWHT-128 + Symmetric 4-bit packed nibbles + FP16 scale (~4x VRAM reduction vs FP16, ~2x vs INT8!)
template <int KV_FMT = 0>
static __global__ void __launch_bounds__(256) k_qkv_prep_and_cache_write(
    const float* __restrict__ q_in,         // [M, ld_q_in] (may alias `q`)
    float* __restrict__ q,                  // [M, n_head * head_dim]
    const float* __restrict__ k_raw,        // [M, ld_kv_in]
    const float* __restrict__ v_raw,        // [M, ld_kv_in] (nullptr if k_eq_v)
    const float* __restrict__ bq,
    const float* __restrict__ bk,
    const float* __restrict__ bv,
    const float* __restrict__ q_norm_w,     // [head_dim] or nullptr
    const float* __restrict__ k_norm_w,     // [head_dim] or nullptr
    int M, int n_head, int n_head_kv, int head_dim, int rope_dim,
    float rope_base, bool rope_neox, bool rope_proportional, float rms_eps, bool norm_add_unit,
    bool k_eq_v, bool has_v_norm, bool is_sliding, int kv_cap_tokens,
    const int32_t* __restrict__ positions,  // [M] logical sequence position per row
    const int32_t* __restrict__ kv_slots,   // [M] physical slot in cache per row (optional)
    void* __restrict__ k_cache_raw,         // `__half*` (FP16), `int8_t*` (INT8), or `uint8_t*` (Q4_FWHT)
    void* __restrict__ v_cache_raw,
    __half* __restrict__ k_scale_cache = nullptr,
    __half* __restrict__ v_scale_cache = nullptr,
    int ld_q_in = 0,
    int ld_kv_in = 0,
    float rope_llama3_factor = 1.0f,
    float rope_llama3_low_freq = 1.0f,
    float rope_llama3_high_freq = 4.0f,
    int rope_llama3_orig_ctx = 8192,
    const int32_t* __restrict__ batch_slot_ids = nullptr,
    int slot_kv_stride = 0,
    const int32_t* __restrict__ page_tables = nullptr,
    int page_table_stride = 0,
    int kv_slot_id = 0) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_heads = n_head + n_head_kv;
  const int work_items = M * total_heads;
  const size_t q_stride_in = (ld_q_in > 0) ? static_cast<size_t>(ld_q_in) : (static_cast<size_t>(n_head) * head_dim);
  const size_t kv_stride_in = (ld_kv_in > 0) ? static_cast<size_t>(ld_kv_in) : (static_cast<size_t>(n_head_kv) * head_dim);

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < work_items; item += static_cast<int>(gridDim.x) * 8) {
    const int m = item / total_heads;
    const int h_all = item - m * total_heads;
    const int pos = positions[m];
    const int req_slot = batch_slot_ids ? batch_slot_ids[m] : kv_slot_id;
    const size_t slot = kv_slots
                            ? (static_cast<size_t>(req_slot) * static_cast<size_t>(slot_kv_stride) +
                               static_cast<size_t>(kv_slots[m]))
                            : kv_phys_token_idx(is_sliding, kv_cap_tokens, slot_kv_stride,
                                                page_tables, page_table_stride, req_slot, pos);

    if (h_all < n_head) {
      const int h = h_all;
      const float* qh_in = q_in + static_cast<size_t>(m) * q_stride_in + static_cast<size_t>(h) * head_dim;
      float* qh = q + (static_cast<size_t>(m) * n_head + h) * head_dim;
      float vals[16];
      const int n_per_lane = head_dim >> 5;
      float sq = 0.0f;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        float v = qh_in[d] + (bq ? bq[h * head_dim + d] : 0.0f);
        vals[u] = v;
        sq += v * v;
      }
      if (q_norm_w) {
        sq = kern::gpu::warp_reduce_sum(sq);
        const float inv = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          const float nw = norm_add_unit ? (1.0f + q_norm_w[d]) : q_norm_w[d];
          vals[u] *= inv * nw;
        }
      }
      for (int u = 0; u < n_per_lane; ++u) qh[u * 32 + lane] = vals[u];
      __syncwarp();
      const int half_rope = rope_dim >> 1;
      const float rope_denom = static_cast<float>(max(1, rope_proportional ? head_dim : rope_dim));
      const int neox_stride = rope_proportional ? (head_dim >> 1) : half_rope;
      const float neg_log2_base = (half_rope > 0 && rope_base > 0.0f) ? (-log2f(rope_base) / rope_denom) : 0.0f;
      for (int pair = lane; pair < half_rope; pair += 32) {
        const float freq = kern::gpu::apply_llama3_rope_scaling(
            exp2f(static_cast<float>(2 * pair) * neg_log2_base),
            rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx);
        const float ang = static_cast<float>(pos) * freq;
        float s, c;
        __sincosf(ang, &s, &c);
        const int i0 = rope_neox ? pair : (2 * pair);
        const int i1 = rope_neox ? (pair + neox_stride) : (2 * pair + 1);
        const float x0 = qh[i0], x1 = qh[i1];
        qh[i0] = x0 * c - x1 * s;
        qh[i1] = x1 * c + x0 * s;
      }
      __syncwarp();
      if constexpr (KV_FMT == kKvFmtQ4Fwht) {
        kv_fwht_warp_buf<false>(qh, head_dim, lane);
      }
    } else {
      const int hkv = h_all - n_head;
      const float* kh_in = k_raw + static_cast<size_t>(m) * kv_stride_in + static_cast<size_t>(hkv) * head_dim;
      const float* vh_in = (!k_eq_v && v_raw)
                               ? (v_raw + static_cast<size_t>(m) * kv_stride_in + static_cast<size_t>(hkv) * head_dim)
                               : nullptr;
      const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;
      const size_t elem_off = head_idx * head_dim;

      float kvals[16];
      float vvals[16];
      const int n_per_lane = head_dim >> 5;
      float sq = 0.0f;
      for (int u = 0; u < n_per_lane; ++u) {
        const int d = u * 32 + lane;
        const float kv = kh_in[d] + (bk ? bk[hkv * head_dim + d] : 0.0f);
        kvals[u] = kv;
        sq += kv * kv;
      }
      sq = kern::gpu::warp_reduce_sum(sq);
      const float inv_k_rms = rsqrtf(sq / static_cast<float>(head_dim) + rms_eps);

      // Compute V (with weightless `v_norm` on ALL Gemma 4 layers or Global K==V!).
      if (k_eq_v) {
        for (int u = 0; u < n_per_lane; ++u) vvals[u] = kvals[u] * inv_k_rms;
      } else if (vh_in) {
        float vsq = 0.0f;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          const float vv = vh_in[d] + (bv ? bv[hkv * head_dim + d] : 0.0f);
          vvals[u] = vv;
          vsq += vv * vv;
        }
        if (has_v_norm) {
          vsq = kern::gpu::warp_reduce_sum(vsq);
          const float inv_v_rms = rsqrtf(vsq / static_cast<float>(head_dim) + rms_eps);
          for (int u = 0; u < n_per_lane; ++u) vvals[u] *= inv_v_rms;
        }
      } else {
        for (int u = 0; u < n_per_lane; ++u) vvals[u] = 0.0f;
      }

      __shared__ float kv_smem[8][512];
      if constexpr (KV_FMT == kKvFmtQ4Fwht) {
        for (int u = 0; u < n_per_lane; ++u) kv_smem[warp][u * 32 + lane] = vvals[u];
        __syncwarp();
        kv_fwht_warp_buf<false>(kv_smem[warp], head_dim, lane);
        float vamax = 0.0f;
        float vsq_r = 0.0f;
        for (int u = 0; u < n_per_lane; ++u) {
          const float rv = kv_smem[warp][u * 32 + lane];
          vamax = fmaxf(vamax, fabsf(rv));
          vsq_r += rv * rv;
        }
        vamax = kern::gpu::warp_reduce_max(vamax);
        const float vrms = sqrtf(kern::gpu::warp_reduce_sum(vsq_r) / static_cast<float>(head_dim));
        const float vclip = fminf(vamax, fmaxf(2.55f * vrms, 0.75f * vamax));
        if (lane == 0) v_scale_cache[head_idx] = __float2half_rn(vclip * (1.0f / 16.0f));
        const float v_inv = (vclip > 1e-12f) ? (8.0f / vclip) : 0.0f;
        uint8_t* vh_dst = static_cast<uint8_t*>(v_cache_raw) + head_idx * static_cast<size_t>(head_dim >> 1);
        for (int p = lane; p < (head_dim >> 1); p += 32) {
          const int q0 = q4_midriser_quant(kv_smem[warp][2 * p], v_inv);
          const int q1 = q4_midriser_quant(kv_smem[warp][2 * p + 1], v_inv);
          vh_dst[p] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
        }
        __syncwarp();
      } else if constexpr (KV_FMT == kKvFmtInt8) {
        int8_t* vh_dst = static_cast<int8_t*>(v_cache_raw) + elem_off;
        float vamax = 0.0f;
        for (int u = 0; u < n_per_lane; ++u) vamax = fmaxf(vamax, fabsf(vvals[u]));
        vamax = kern::gpu::warp_reduce_max(vamax);
        if (lane == 0) v_scale_cache[head_idx] = __float2half_rn(vamax / 127.0f);
        const float v_inv = (vamax > 1e-12f) ? (127.0f / vamax) : 0.0f;
        for (int u = 0; u < n_per_lane; ++u) {
          const int qv = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, vvals[u] * v_inv)));
          vh_dst[u * 32 + lane] = static_cast<int8_t>(qv);
        }
      } else {
        __half* vh_dst = static_cast<__half*>(v_cache_raw) + elem_off;
        for (int u = 0; u < n_per_lane; ++u) vh_dst[u * 32 + lane] = __float2half_rn(vvals[u]);
      }

      if (k_norm_w) {
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          const float nw = norm_add_unit ? (1.0f + k_norm_w[d]) : k_norm_w[d];
          kvals[u] *= inv_k_rms * nw;
        }
      }
      for (int u = 0; u < n_per_lane; ++u) kv_smem[warp][u * 32 + lane] = kvals[u];
      __syncwarp();
      const int half_rope = rope_dim >> 1;
      const float rope_denom = static_cast<float>(max(1, rope_proportional ? head_dim : rope_dim));
      const int neox_stride = rope_proportional ? (head_dim >> 1) : half_rope;
      const float neg_log2_base = (half_rope > 0 && rope_base > 0.0f) ? (-log2f(rope_base) / rope_denom) : 0.0f;
      for (int pair = lane; pair < half_rope; pair += 32) {
        const float freq = kern::gpu::apply_llama3_rope_scaling(
            exp2f(static_cast<float>(2 * pair) * neg_log2_base),
            rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx);
        const float ang = static_cast<float>(pos) * freq;
        float s, c;
        __sincosf(ang, &s, &c);
        const int i0 = rope_neox ? pair : (2 * pair);
        const int i1 = rope_neox ? (pair + neox_stride) : (2 * pair + 1);
        const float x0 = kv_smem[warp][i0], x1 = kv_smem[warp][i1];
        kv_smem[warp][i0] = x0 * c - x1 * s;
        kv_smem[warp][i1] = x1 * c + x0 * s;
      }
      __syncwarp();

      if constexpr (KV_FMT == kKvFmtQ4Fwht) {
        kv_fwht_warp_buf<false>(kv_smem[warp], head_dim, lane);
        float kamax = 0.0f;
        float ksq_r = 0.0f;
        for (int u = 0; u < n_per_lane; ++u) {
          const float rk = kv_smem[warp][u * 32 + lane];
          kamax = fmaxf(kamax, fabsf(rk));
          ksq_r += rk * rk;
        }
        kamax = kern::gpu::warp_reduce_max(kamax);
        const float krms = sqrtf(kern::gpu::warp_reduce_sum(ksq_r) / static_cast<float>(head_dim));
        const float kclip = fminf(kamax, fmaxf(2.55f * krms, 0.75f * kamax));
        if (lane == 0) k_scale_cache[head_idx] = __float2half_rn(kclip * (1.0f / 16.0f));
        const float k_inv = (kclip > 1e-12f) ? (8.0f / kclip) : 0.0f;
        uint8_t* kh_dst = static_cast<uint8_t*>(k_cache_raw) + head_idx * static_cast<size_t>(head_dim >> 1);
        for (int p = lane; p < (head_dim >> 1); p += 32) {
          const int q0 = q4_midriser_quant(kv_smem[warp][2 * p], k_inv);
          const int q1 = q4_midriser_quant(kv_smem[warp][2 * p + 1], k_inv);
          kh_dst[p] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
        }
      } else if constexpr (KV_FMT == kKvFmtInt8) {
        int8_t* kh_dst = static_cast<int8_t*>(k_cache_raw) + elem_off;
        float kamax = 0.0f;
        for (int u = 0; u < n_per_lane; ++u) kamax = fmaxf(kamax, fabsf(kv_smem[warp][u * 32 + lane]));
        kamax = kern::gpu::warp_reduce_max(kamax);
        if (lane == 0) k_scale_cache[head_idx] = __float2half_rn(kamax / 127.0f);
        const float k_inv = (kamax > 1e-12f) ? (127.0f / kamax) : 0.0f;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          const int qk = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, kv_smem[warp][d] * k_inv)));
          kh_dst[d] = static_cast<int8_t>(qk);
        }
      } else {
        __half* kh_dst = static_cast<__half*>(k_cache_raw) + elem_off;
        for (int u = 0; u < n_per_lane; ++u) {
          const int d = u * 32 + lane;
          kh_dst[d] = __float2half_rn(kv_smem[warp][d]);
        }
      }
    }
  }
}

// Fast Zero-SMEM Register-Only `HEAD_DIM = 128 / 256 / 512` QK-Norm + V-Norm + K==V + NeoX/p-RoPE + KV Cache Write!
// Zero shared memory (eliminates 16 KiB `kv_smem[8][512]` & local-memory register spills on Gemma-4 d=256/512).
// Supports FP16 (`0`), INT8 (`1`), and FWHT-128 Q4 (`2`) + SWA ring, Paged Global KV, and packed QKV strided inputs.
template <int KV_FMT = 0, int HEAD_DIM = 128>
static __global__ void __launch_bounds__(256) k_qkv_prep_fast(
    const float* __restrict__ q_in,
    float* __restrict__ q_out,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    int M, int n_head, int n_head_kv, int rope_dim,
    float neg_log2_base_over_denom, float rms_eps, bool norm_add_unit,
    bool k_eq_v, bool has_v_norm, bool is_sliding, int kv_cap_tokens,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    void* __restrict__ k_cache_raw,
    void* __restrict__ v_cache_raw,
    __half* __restrict__ k_scale_cache = nullptr,
    __half* __restrict__ v_scale_cache = nullptr,
    int ld_q_in = 0,
    int ld_kv_in = 0,
    float rope_llama3_factor = 1.0f,
    float rope_llama3_low_freq = 1.0f,
    float rope_llama3_high_freq = 4.0f,
    int rope_llama3_orig_ctx = 8192,
    const int32_t* __restrict__ batch_slot_ids = nullptr,
    int slot_kv_stride = 0,
    const int32_t* __restrict__ page_tables = nullptr,
    int page_table_stride = 0,
    int kv_slot_id = 0) {
  static_assert(HEAD_DIM == 128 || HEAD_DIM == 256 || HEAD_DIM == 512, "Unsupported HEAD_DIM");
  constexpr int kN = HEAD_DIM >> 5;
  constexpr int kHalf = kN >> 1;
  constexpr int kNBlk = HEAD_DIM >> 7;
  constexpr float kInvD = 1.0f / static_cast<float>(HEAD_DIM);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_heads = n_head + n_head_kv;
  const int work_items = M * total_heads;
  const size_t q_stride_in = (ld_q_in > 0) ? static_cast<size_t>(ld_q_in) : (static_cast<size_t>(n_head) * HEAD_DIM);
  const size_t kv_stride_in = (ld_kv_in > 0) ? static_cast<size_t>(ld_kv_in) : (static_cast<size_t>(n_head_kv) * HEAD_DIM);
  const int half_rope = rope_dim >> 1;

  float freqs[kHalf];
  if (half_rope > 0) {
#pragma unroll
    for (int u = 0; u < kHalf; ++u) {
      const int pair = u * 32 + lane;
      freqs[u] = (pair < half_rope)
                     ? kern::gpu::apply_llama3_rope_scaling(
                           exp2f(static_cast<float>(2 * pair) * neg_log2_base_over_denom),
                           rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx)
                     : 0.0f;
    }
  }

  auto apply_rope_reg = [&](float (&vec)[kN], int pos) {
    if (half_rope <= 0) return;
    const float fpos = static_cast<float>(pos);
#pragma unroll
    for (int u = 0; u < kHalf; ++u) {
      const int pair = u * 32 + lane;
      if (pair < half_rope) {
        float s, c;
        __sincosf(fpos * freqs[u], &s, &c);
        const float x0 = vec[u];
        const float x1 = vec[u + kHalf];
        vec[u] = x0 * c - x1 * s;
        vec[u + kHalf] = x1 * c + x0 * s;
      }
    }
  };

  auto apply_q4_fwht_reg = [&](float (&vec)[kN]) {
#pragma unroll
    for (int blk = 0; blk < kNBlk; ++blk) {
      float fb[4] = {vec[blk * 4 + 0], vec[blk * 4 + 1], vec[blk * 4 + 2], vec[blk * 4 + 3]};
      kv_fwht128_lane_strided<false>(fb, lane);
      vec[blk * 4 + 0] = fb[0];
      vec[blk * 4 + 1] = fb[1];
      vec[blk * 4 + 2] = fb[2];
      vec[blk * 4 + 3] = fb[3];
    }
  };

  auto write_kv_reg = [&](float (&vec)[kN], size_t head_idx, void* cache_raw, __half* scale_cache) {
    if constexpr (KV_FMT == kKvFmtQ4Fwht) {
      apply_q4_fwht_reg(vec);
      float amax = 0.0f;
      float sq_r = 0.0f;
#pragma unroll
      for (int u = 0; u < kN; ++u) {
        amax = fmaxf(amax, fabsf(vec[u]));
        sq_r = __fmaf_rn(vec[u], vec[u], sq_r);
      }
      amax = kern::gpu::warp_reduce_max(amax);
      const float rms = sqrtf(kern::gpu::warp_reduce_sum(sq_r) * kInvD);
      const float clip = fminf(amax, fmaxf(2.55f * rms, 0.75f * amax));
      if (lane == 0) scale_cache[head_idx] = __float2half_rn(clip * (1.0f / 16.0f));
      const float inv = (clip > 1e-12f) ? (8.0f / clip) : 0.0f;
      uint8_t* dst = static_cast<uint8_t*>(cache_raw) + head_idx * static_cast<size_t>(HEAD_DIM >> 1);
#pragma unroll
      for (int u = 0; u < kN; ++u) {
        const int q_me = q4_midriser_quant(vec[u], inv);
        const int q_peer = __shfl_xor_sync(0xFFFFFFFFu, q_me, 1);
        if ((lane & 1) == 0) {
          dst[u * 16 + (lane >> 1)] = static_cast<uint8_t>((q_me & 0xF) | ((q_peer & 0xF) << 4));
        }
      }
    } else if constexpr (KV_FMT == kKvFmtInt8) {
      float amax = 0.0f;
#pragma unroll
      for (int u = 0; u < kN; ++u) amax = fmaxf(amax, fabsf(vec[u]));
      amax = kern::gpu::warp_reduce_max(amax);
      if (lane == 0) scale_cache[head_idx] = __float2half_rn(amax * (1.0f / 127.0f));
      const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
      int8_t* dst = static_cast<int8_t*>(cache_raw) + head_idx * static_cast<size_t>(HEAD_DIM);
#pragma unroll
      for (int u = 0; u < kN; ++u) {
        dst[u * 32 + lane] = static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, vec[u] * inv))));
      }
    } else {
      __half* dst = static_cast<__half*>(cache_raw) + head_idx * static_cast<size_t>(HEAD_DIM);
#pragma unroll
      for (int u = 0; u < kN; ++u) dst[u * 32 + lane] = __float2half_rn(vec[u]);
    }
  };

  for (int item = static_cast<int>(blockIdx.x) * 8 + warp; item < work_items; item += static_cast<int>(gridDim.x) * 8) {
    const int m = item / total_heads;
    const int h_all = item - m * total_heads;
    const int pos = positions[m];
    const int req_slot = batch_slot_ids ? batch_slot_ids[m] : kv_slot_id;
    const size_t slot = kv_slots
                            ? (static_cast<size_t>(req_slot) * static_cast<size_t>(slot_kv_stride) +
                               static_cast<size_t>(kv_slots[m]))
                            : kv_phys_token_idx(is_sliding, kv_cap_tokens, slot_kv_stride,
                                                page_tables, page_table_stride, req_slot, pos);

    if (h_all < n_head) {
      const float* qh_in = q_in + static_cast<size_t>(m) * q_stride_in + static_cast<size_t>(h_all) * HEAD_DIM;
      float* qh_out = q_out + (static_cast<size_t>(m) * n_head + h_all) * HEAD_DIM;
      float qv[kN];
#pragma unroll
      for (int u = 0; u < kN; ++u) qv[u] = __ldg(qh_in + u * 32 + lane);
      if (q_norm_w) {
        float sq = 0.0f;
#pragma unroll
        for (int u = 0; u < kN; ++u) sq = __fmaf_rn(qv[u], qv[u], sq);
        const float inv = rsqrtf(kern::gpu::warp_reduce_sum(sq) * kInvD + rms_eps);
#pragma unroll
        for (int u = 0; u < kN; ++u) {
          const float w = __ldg(q_norm_w + u * 32 + lane);
          qv[u] *= inv * (norm_add_unit ? (1.0f + w) : w);
        }
      }
      apply_rope_reg(qv, pos);
      if constexpr (KV_FMT == kKvFmtQ4Fwht) {
        apply_q4_fwht_reg(qv);
      }
#pragma unroll
      for (int u = 0; u < kN; ++u) qh_out[u * 32 + lane] = qv[u];
    } else {
      const int hkv = h_all - n_head;
      const float* kh_in = k_raw + static_cast<size_t>(m) * kv_stride_in + static_cast<size_t>(hkv) * HEAD_DIM;
      const size_t head_idx = static_cast<size_t>(slot) * n_head_kv + hkv;

      float kv[kN];
      if (k_eq_v) {
        float sq = 0.0f;
#pragma unroll
        for (int u = 0; u < kN; ++u) {
          const float v = __ldg(kh_in + u * 32 + lane);
          kv[u] = v;
          sq = __fmaf_rn(v, v, sq);
        }
        const float inv_k_rms = rsqrtf(kern::gpu::warp_reduce_sum(sq) * kInvD + rms_eps);
        float vv[kN];
#pragma unroll
        for (int u = 0; u < kN; ++u) vv[u] = kv[u] * inv_k_rms;
        write_kv_reg(vv, head_idx, v_cache_raw, v_scale_cache);

        if (k_norm_w) {
#pragma unroll
          for (int u = 0; u < kN; ++u) {
            const float w = __ldg(k_norm_w + u * 32 + lane);
            kv[u] *= inv_k_rms * (norm_add_unit ? (1.0f + w) : w);
          }
        }
        apply_rope_reg(kv, pos);
        write_kv_reg(kv, head_idx, k_cache_raw, k_scale_cache);
      } else {
        const float* vh_in = v_raw + static_cast<size_t>(m) * kv_stride_in + static_cast<size_t>(hkv) * HEAD_DIM;
        float vsq = 0.0f;
#pragma unroll
        for (int u = 0; u < kN; ++u) {
          const float v = __ldg(vh_in + u * 32 + lane);
          kv[u] = v;
          if (has_v_norm) vsq = __fmaf_rn(v, v, vsq);
        }
        if (has_v_norm) {
          const float inv_v_rms = rsqrtf(kern::gpu::warp_reduce_sum(vsq) * kInvD + rms_eps);
#pragma unroll
          for (int u = 0; u < kN; ++u) kv[u] *= inv_v_rms;
        }
        write_kv_reg(kv, head_idx, v_cache_raw, v_scale_cache);

        float ksq = 0.0f;
#pragma unroll
        for (int u = 0; u < kN; ++u) {
          const float v = __ldg(kh_in + u * 32 + lane);
          kv[u] = v;
          if (k_norm_w) ksq = __fmaf_rn(v, v, ksq);
        }
        if (k_norm_w) {
          const float inv_k_rms = rsqrtf(kern::gpu::warp_reduce_sum(ksq) * kInvD + rms_eps);
#pragma unroll
          for (int u = 0; u < kN; ++u) {
            const float w = __ldg(k_norm_w + u * 32 + lane);
            kv[u] *= inv_k_rms * (norm_add_unit ? (1.0f + w) : w);
          }
        }
        apply_rope_reg(kv, pos);
        write_kv_reg(kv, head_idx, k_cache_raw, k_scale_cache);
      }
    }
  }
}

template <int KV_FMT = 0>
inline void tp2_launch_qkv_prep_and_cache_write(
    cudaStream_t stream, int prep_grid,
    float* q, const float* k_raw, const float* v_raw,
    const float* bq, const float* bk, const float* bv,
    const float* q_norm_w, const float* k_norm_w,
    int M, int n_head, int n_head_kv, int head_dim, int rope_dim,
    float rope_base, bool rope_neox, bool rope_proportional, float rms_eps, bool norm_add_unit,
    bool k_eq_v, bool has_v_norm, bool is_sliding, int kv_cap_tokens,
    const int32_t* positions, const int32_t* kv_slots,
    void* k_cache_raw, void* v_cache_raw,
    __half* k_scale_cache = nullptr, __half* v_scale_cache = nullptr,
    const float* q_in_override = nullptr, int ld_q_in = 0, int ld_kv_in = 0,
    float rope_llama3_factor = 1.0f, float rope_llama3_low_freq = 1.0f,
    float rope_llama3_high_freq = 4.0f, int rope_llama3_orig_ctx = 8192,
    const int32_t* batch_slot_ids = nullptr, int slot_kv_stride = 0,
    const int32_t* page_tables = nullptr, int page_table_stride = 0, int kv_slot_id = 0) {
  const bool fast_neox_ok =
      (head_dim == 128 || head_dim == 256 || head_dim == 512) &&
      rope_neox && (rope_dim == 0 || rope_dim == head_dim || rope_proportional) &&
      !bq && !bk && !bv && (k_eq_v || v_raw != nullptr);
  if (fast_neox_ok) {
    const float rope_denom = static_cast<float>(std::max(1, rope_proportional ? head_dim : rope_dim));
    const float neg_log2 = (rope_dim > 0 && rope_base > 0.0f) ? (-std::log2(rope_base) / rope_denom) : 0.0f;
    const float* q_src = q_in_override ? q_in_override : q;
    if (head_dim == 128) {
      k_qkv_prep_fast<KV_FMT, 128><<<prep_grid, 256, 0, stream>>>(
          q_src, q, k_raw, v_raw, q_norm_w, k_norm_w, M, n_head, n_head_kv, rope_dim,
          neg_log2, rms_eps, norm_add_unit, k_eq_v, has_v_norm, is_sliding, kv_cap_tokens,
          positions, kv_slots, k_cache_raw, v_cache_raw, k_scale_cache, v_scale_cache,
          ld_q_in, ld_kv_in, rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx,
          batch_slot_ids, slot_kv_stride, page_tables, page_table_stride, kv_slot_id);
      return;
    }
    if (head_dim == 256) {
      k_qkv_prep_fast<KV_FMT, 256><<<prep_grid, 256, 0, stream>>>(
          q_src, q, k_raw, v_raw, q_norm_w, k_norm_w, M, n_head, n_head_kv, rope_dim,
          neg_log2, rms_eps, norm_add_unit, k_eq_v, has_v_norm, is_sliding, kv_cap_tokens,
          positions, kv_slots, k_cache_raw, v_cache_raw, k_scale_cache, v_scale_cache,
          ld_q_in, ld_kv_in, rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx,
          batch_slot_ids, slot_kv_stride, page_tables, page_table_stride, kv_slot_id);
      return;
    }
    k_qkv_prep_fast<KV_FMT, 512><<<prep_grid, 256, 0, stream>>>(
        q_src, q, k_raw, v_raw, q_norm_w, k_norm_w, M, n_head, n_head_kv, rope_dim,
        neg_log2, rms_eps, norm_add_unit, k_eq_v, has_v_norm, is_sliding, kv_cap_tokens,
        positions, kv_slots, k_cache_raw, v_cache_raw, k_scale_cache, v_scale_cache,
        ld_q_in, ld_kv_in, rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx,
        batch_slot_ids, slot_kv_stride, page_tables, page_table_stride, kv_slot_id);
    return;
  }
  k_qkv_prep_and_cache_write<KV_FMT><<<prep_grid, 256, 0, stream>>>(
      q_in_override ? q_in_override : q, q, k_raw, v_raw, bq, bk, bv, q_norm_w, k_norm_w,
      M, n_head, n_head_kv, head_dim, rope_dim,
      rope_base, rope_neox, rope_proportional, rms_eps, norm_add_unit,
      k_eq_v, has_v_norm, is_sliding, kv_cap_tokens,
      positions, kv_slots, k_cache_raw, v_cache_raw, k_scale_cache, v_scale_cache,
      ld_q_in, ld_kv_in,
      rope_llama3_factor, rope_llama3_low_freq, rope_llama3_high_freq, rope_llama3_orig_ctx,
      batch_slot_ids, slot_kv_stride, page_tables, page_table_stride, kv_slot_id);
}


static __global__ void __launch_bounds__(256) k_copy_kv_tokens_raw(
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    __half* __restrict__ k_scale,
    __half* __restrict__ v_scale,
    size_t row_bytes, int n_head_kv,
    size_t src_tok_off, size_t dst_tok_off, int count_tokens) {
  const size_t total_b = static_cast<size_t>(count_tokens) * row_bytes;
  uint8_t* kb = static_cast<uint8_t*>(k_cache);
  uint8_t* vb = static_cast<uint8_t*>(v_cache);
  const size_t src_b = src_tok_off * row_bytes;
  const size_t dst_b = dst_tok_off * row_bytes;
  for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < total_b;
       i += static_cast<size_t>(gridDim.x) * 256) {
    kb[dst_b + i] = kb[src_b + i];
    vb[dst_b + i] = vb[src_b + i];
  }
  if (k_scale && v_scale) {
    const size_t total_sc = static_cast<size_t>(count_tokens) * static_cast<size_t>(n_head_kv);
    const size_t src_sc = src_tok_off * static_cast<size_t>(n_head_kv);
    const size_t dst_sc = dst_tok_off * static_cast<size_t>(n_head_kv);
    for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < total_sc;
         i += static_cast<size_t>(gridDim.x) * 256) {
      k_scale[dst_sc + i] = k_scale[src_sc + i];
      v_scale[dst_sc + i] = v_scale[src_sc + i];
    }
  }
}


static __global__ void __launch_bounds__(256) k_ple_proj_norm_combine(
    const float* __restrict__ proj,
    const float* __restrict__ tok_ple,
    const float* __restrict__ proj_norm_w,  // [ple_dim] or nullptr
    float* __restrict__ out,                // [M, n_layer, ple_dim]
    int total_slices, int ple_dim, float eps, bool norm_add_unit) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int slice = static_cast<int>(blockIdx.x) * 8 + warp;
  if (slice >= total_slices) return;
  const float* p_row = proj + static_cast<size_t>(slice) * static_cast<size_t>(ple_dim);
  const float* t_row = tok_ple + static_cast<size_t>(slice) * static_cast<size_t>(ple_dim);
  float* o_row = out + static_cast<size_t>(slice) * static_cast<size_t>(ple_dim);
  float sq = 0.0f;
  for (int d = lane; d < ple_dim; d += 32) {
    const float v = p_row[d];
    sq += v * v;
  }
  sq = kern::gpu::warp_reduce_sum(sq);
  const float inv = rsqrtf(sq / static_cast<float>(ple_dim) + eps);
  constexpr float kInvSqrt2 = 0.70710678118654752f;
  for (int d = lane; d < ple_dim; d += 32) {
    float nw = 1.0f;
    if (proj_norm_w) nw = norm_add_unit ? (1.0f + proj_norm_w[d]) : proj_norm_w[d];
    o_row[d] = (p_row[d] * inv * nw + t_row[d]) * kInvSqrt2;
  }
}


static __global__ void __launch_bounds__(256) k_fp32_gemm_nt(
    const float* __restrict__ X, int ldx,
    const float* __restrict__ W, int ldw,
    float* __restrict__ Y, int ldy,
    int M, int N, int K, float scale, bool accumulate) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int out_idx = static_cast<int>(blockIdx.x) * 8 + warp;
  const int total = M * N;
  if (out_idx >= total) return;
  const int m = out_idx / N;
  const int n = out_idx - m * N;
  const float* xr = X + static_cast<size_t>(m) * static_cast<size_t>(ldx);
  const float* wr = W + static_cast<size_t>(n) * static_cast<size_t>(ldw);
  float acc = 0.0f;
  for (int k = lane; k < K; k += 32) acc = __fmaf_rn(xr[k], wr[k], acc);
  acc = kern::gpu::warp_reduce_sum(acc) * scale;
  if (lane == 0) {
    float& dst = Y[static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(n)];
    dst = accumulate ? (dst + acc) : acc;
  }
}

inline void launch_fp32_gemm_nt(cudaStream_t stream,
                                const float* d_X, int ldx,
                                const float* d_W, int ldw,
                                float* d_Y, int ldy,
                                int M, int N, int K,
                                float scale = 1.0f, bool accumulate = false) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  const int grid = (M * N + 7) / 8;
  k_fp32_gemm_nt<<<grid, 256, 0, stream>>>(d_X, ldx, d_W, ldw, d_Y, ldy, M, N, K, scale, accumulate);
}


static __global__ void __launch_bounds__(256) k_mean_pool_rows(
    const float* __restrict__ x, int M, int D, float* __restrict__ out) {
  const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (d >= D) return;
  float sum = 0.0f;
  for (int m = 0; m < M; ++m) sum += x[static_cast<size_t>(m) * static_cast<size_t>(D) + static_cast<size_t>(d)];
  out[d] = (M > 0) ? (sum / static_cast<float>(M)) : 0.0f;
}


template <int KV_FMT = 0>
static __global__ void __launch_bounds__(256) k_flash_batch_decode(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap, int slot_kv_stride,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ batch_slot_ids,
    float* __restrict__ attn_out,
    const __half* __restrict__ k_scale_cache = nullptr,
    const __half* __restrict__ v_scale_cache = nullptr,
    const int32_t* __restrict__ page_tables = nullptr,
    int page_table_stride = 0) {
  constexpr bool kQuantDp4a = (KV_FMT == kKvFmtInt8 || KV_FMT == kKvFmtQ4Fwht);
  constexpr int kWarps = 8;
  __shared__ float s_q[512];
  __shared__ int8_t s_q_i8[512];
  __shared__ float s_q_scale;
  __shared__ float s_max[kWarps];
  __shared__ float s_sum[kWarps];
  __shared__ float s_out[kWarps][512];

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hkv = (h * n_head_kv) / n_head;

  const float* q_src = q + (static_cast<size_t>(m) * n_head + h) * head_dim;
  for (int d = tid; d < head_dim; d += 256) s_q[d] = q_src[d];
  __syncthreads();

  if constexpr (kQuantDp4a) {
    if (warp == 0) {
      float qmax = 0.0f;
      for (int d = lane; d < head_dim; d += 32) qmax = fmaxf(qmax, fabsf(s_q[d]));
      qmax = kern::gpu::warp_reduce_max(qmax);
      if (lane == 0) s_q_scale = (qmax > 1e-12f) ? (qmax / 127.0f) : 0.0f;
      const float q_inv = (qmax > 1e-12f) ? (127.0f / qmax) : 0.0f;
      for (int d = lane; d < head_dim; d += 32) {
        const int qi = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, s_q[d] * q_inv)));
        s_q_i8[d] = static_cast<int8_t>(qi);
      }
    }
    __syncthreads();
  }

  const int req_slot = batch_slot_ids[m];
  const size_t slot_base = static_cast<size_t>(req_slot) * static_cast<size_t>(slot_kv_stride);
  const int pos_m = positions[m];
  const int hist_begin = is_sliding ? max(0, pos_m - sliding_window + 1) : 0;
  const int hist_end = pos_m + 1;

  const int n_per_lane = head_dim >> 5;
  const bool vec_dp4a = kQuantDp4a && (head_dim == 128 || head_dim == 256 || head_dim == 512);
  int4 qp4 = make_int4(0, 0, 0, 0);
  float q_attn_scale = attn_scale;
  if constexpr (kQuantDp4a) {
    q_attn_scale = s_q_scale * attn_scale;
    if (head_dim == 512) {
      qp4 = reinterpret_cast<const int4*>(s_q_i8)[lane];
    } else if (head_dim == 256) {
      const int2 qp2 = reinterpret_cast<const int2*>(s_q_i8)[lane];
      qp4.x = qp2.x;
      qp4.y = qp2.y;
    } else if (head_dim == 128) {
      qp4.x = reinterpret_cast<const int32_t*>(s_q_i8)[lane];
    }
  }

  float o_acc[16] = {};
  float m_max = -1e30f;
  float l_sum = 0.0f;

  auto attend_slot = [&](size_t slot) {
    const size_t head_idx = slot * static_cast<size_t>(n_head_kv) + static_cast<size_t>(hkv);
    const size_t elem_off = head_idx * static_cast<size_t>(head_dim);
    float dot = 0.0f;
    if constexpr (kQuantDp4a) {
      if (vec_dp4a) {
        int32_t qk_i32 = 0;
        if constexpr (KV_FMT == kKvFmtQ4Fwht) {
          const uint8_t* kh = static_cast<const uint8_t*>(k_cache_raw) + head_idx * static_cast<size_t>(head_dim >> 1);
          if (head_dim == 512) {
            const uint2 raw8 = reinterpret_cast<const uint2*>(kh)[lane];
            qk_i32 = __dp4a(qp4.x, unpack_q4x4_to_i8x4(static_cast<uint16_t>(raw8.x & 0xFFFFu)), 0);
            qk_i32 = __dp4a(qp4.y, unpack_q4x4_to_i8x4(static_cast<uint16_t>(raw8.x >> 16)), qk_i32);
            qk_i32 = __dp4a(qp4.z, unpack_q4x4_to_i8x4(static_cast<uint16_t>(raw8.y & 0xFFFFu)), qk_i32);
            qk_i32 = __dp4a(qp4.w, unpack_q4x4_to_i8x4(static_cast<uint16_t>(raw8.y >> 16)), qk_i32);
          } else if (head_dim == 256) {
            const uint32_t raw4 = reinterpret_cast<const uint32_t*>(kh)[lane];
            qk_i32 = __dp4a(qp4.x, unpack_q4x4_to_i8x4(static_cast<uint16_t>(raw4 & 0xFFFFu)), 0);
            qk_i32 = __dp4a(qp4.y, unpack_q4x4_to_i8x4(static_cast<uint16_t>(raw4 >> 16)), qk_i32);
          } else {
            const uint16_t raw2 = reinterpret_cast<const uint16_t*>(kh)[lane];
            qk_i32 = __dp4a(qp4.x, unpack_q4x4_to_i8x4(raw2), 0);
          }
        } else {
          const int8_t* kh = static_cast<const int8_t*>(k_cache_raw) + elem_off;
          if (head_dim == 512) {
            const int4 kw = reinterpret_cast<const int4*>(kh)[lane];
            qk_i32 = __dp4a(qp4.x, kw.x, 0);
            qk_i32 = __dp4a(qp4.y, kw.y, qk_i32);
            qk_i32 = __dp4a(qp4.z, kw.z, qk_i32);
            qk_i32 = __dp4a(qp4.w, kw.w, qk_i32);
          } else if (head_dim == 256) {
            const int2 kw = reinterpret_cast<const int2*>(kh)[lane];
            qk_i32 = __dp4a(qp4.x, kw.x, 0);
            qk_i32 = __dp4a(qp4.y, kw.y, qk_i32);
          } else {
            const int32_t kw = reinterpret_cast<const int32_t*>(kh)[lane];
            qk_i32 = __dp4a(qp4.x, kw, 0);
          }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) qk_i32 += __shfl_xor_sync(0xFFFFFFFFu, qk_i32, off);
        dot = static_cast<float>(qk_i32) * (__half2float(k_scale_cache[head_idx]) * q_attn_scale);
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
        const float m_new = fmaxf(m_max, dot);
        const float alpha = expf(m_max - m_new);
        const float beta = expf(dot - m_new);
        const float beta_vs = beta * __half2float(v_scale_cache[head_idx]);
        l_sum = l_sum * alpha + beta;
        auto acc_v32 = [&](int base, int32_t vw) {
          const char4 vb = *reinterpret_cast<const char4*>(&vw);
          o_acc[base + 0] = o_acc[base + 0] * alpha + beta_vs * static_cast<float>(vb.x);
          o_acc[base + 1] = o_acc[base + 1] * alpha + beta_vs * static_cast<float>(vb.y);
          o_acc[base + 2] = o_acc[base + 2] * alpha + beta_vs * static_cast<float>(vb.z);
          o_acc[base + 3] = o_acc[base + 3] * alpha + beta_vs * static_cast<float>(vb.w);
        };
        if constexpr (KV_FMT == kKvFmtQ4Fwht) {
          const uint8_t* vh = static_cast<const uint8_t*>(v_cache_raw) + head_idx * static_cast<size_t>(head_dim >> 1);
          if (head_dim == 512) {
            const uint2 raw8 = reinterpret_cast<const uint2*>(vh)[lane];
            acc_v32(0, unpack_q4x4_to_i8x4(static_cast<uint16_t>(raw8.x & 0xFFFFu)));
            acc_v32(4, unpack_q4x4_to_i8x4(static_cast<uint16_t>(raw8.x >> 16)));
            acc_v32(8, unpack_q4x4_to_i8x4(static_cast<uint16_t>(raw8.y & 0xFFFFu)));
            acc_v32(12, unpack_q4x4_to_i8x4(static_cast<uint16_t>(raw8.y >> 16)));
          } else if (head_dim == 256) {
            const uint32_t raw4 = reinterpret_cast<const uint32_t*>(vh)[lane];
            acc_v32(0, unpack_q4x4_to_i8x4(static_cast<uint16_t>(raw4 & 0xFFFFu)));
            acc_v32(4, unpack_q4x4_to_i8x4(static_cast<uint16_t>(raw4 >> 16)));
          } else {
            const uint16_t raw2 = reinterpret_cast<const uint16_t*>(vh)[lane];
            acc_v32(0, unpack_q4x4_to_i8x4(raw2));
          }
        } else {
          const int8_t* vh = static_cast<const int8_t*>(v_cache_raw) + elem_off;
          if (head_dim == 512) {
            const int4 vw = reinterpret_cast<const int4*>(vh)[lane];
            acc_v32(0, vw.x); acc_v32(4, vw.y); acc_v32(8, vw.z); acc_v32(12, vw.w);
          } else if (head_dim == 256) {
            const int2 vw = reinterpret_cast<const int2*>(vh)[lane];
            acc_v32(0, vw.x); acc_v32(4, vw.y);
          } else {
            const int32_t vw = reinterpret_cast<const int32_t*>(vh)[lane];
            acc_v32(0, vw);
          }
        }
        m_max = m_new;
      } else {
        auto read_q = [&](const void* base_raw, int d) -> float {
          if constexpr (KV_FMT == kKvFmtQ4Fwht) {
            const uint8_t b = static_cast<const uint8_t*>(base_raw)[head_idx * static_cast<size_t>(head_dim >> 1) + (d >> 1)];
            const int nib = (d & 1) ? ((b >> 4) & 0xF) : (b & 0xF);
            return static_cast<float>((nib << 1) - 15);
          } else {
            return static_cast<float>(static_cast<const int8_t*>(base_raw)[elem_off + d]);
          }
        };
        for (int u = 0; u < n_per_lane; ++u) dot += s_q[u * 32 + lane] * read_q(k_cache_raw, u * 32 + lane);
        dot = kern::gpu::warp_reduce_sum(dot) * (__half2float(k_scale_cache[head_idx]) * attn_scale);
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
        const float m_new = fmaxf(m_max, dot);
        const float alpha = expf(m_max - m_new);
        const float beta = expf(dot - m_new);
        const float beta_vs = beta * __half2float(v_scale_cache[head_idx]);
        l_sum = l_sum * alpha + beta;
        for (int u = 0; u < n_per_lane; ++u) o_acc[u] = o_acc[u] * alpha + beta_vs * read_q(v_cache_raw, u * 32 + lane);
        m_max = m_new;
      }
    } else {
      const __half* kh = static_cast<const __half*>(k_cache_raw) + elem_off;
      const __half* vh = static_cast<const __half*>(v_cache_raw) + elem_off;
      for (int u = 0; u < n_per_lane; ++u) dot += s_q[u * 32 + lane] * __half2float(kh[u * 32 + lane]);
      dot = kern::gpu::warp_reduce_sum(dot) * attn_scale;
      if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
      const float m_new = fmaxf(m_max, dot);
      const float alpha = expf(m_max - m_new);
      const float beta = expf(dot - m_new);
      l_sum = l_sum * alpha + beta;
      for (int u = 0; u < n_per_lane; ++u) o_acc[u] = o_acc[u] * alpha + beta * __half2float(vh[u * 32 + lane]);
      m_max = m_new;
    }
  };

  if (!is_sliding && page_tables) {
    const int32_t* slot_pt = page_tables + static_cast<size_t>(req_slot) * static_cast<size_t>(page_table_stride);
    const int n_pages = (hist_end + 15) >> 4;
    for (int lb = warp; lb < n_pages; lb += kWarps) {
      const size_t pb_base = static_cast<size_t>(slot_pt[lb]) << 4;
      const int t_end = min(hist_end, (lb + 1) << 4);
      const int n_in = t_end - (lb << 4);
      for (int off = 0; off < n_in; ++off) {
        attend_slot(pb_base + static_cast<size_t>(off));
      }
    }
  } else {
    const int ring_mod = kv_ring_cap;
    for (int t = hist_begin + warp; t < hist_end; t += kWarps) {
      const int loc_slot = is_sliding ? (t % ring_mod) : t;
      attend_slot(slot_base + static_cast<size_t>(loc_slot));
    }
  }

  if (lane == 0) {
    s_max[warp] = m_max;
    s_sum[warp] = l_sum;
  }
  if (vec_dp4a) {
    for (int u = 0; u < n_per_lane; ++u) s_out[warp][lane * n_per_lane + u] = o_acc[u];
  } else {
    for (int u = 0; u < n_per_lane; ++u) s_out[warp][u * 32 + lane] = o_acc[u];
  }
  __syncthreads();

  if (warp == 0) {
    float g_max = -1e30f;
    for (int w = 0; w < kWarps; ++w) if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
    float g_sum = 0.0f;
    float w_scale[kWarps];
    for (int w = 0; w < kWarps; ++w) {
      w_scale[w] = (s_sum[w] > 0.0f) ? expf(s_max[w] - g_max) : 0.0f;
      g_sum += s_sum[w] * w_scale[w];
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    float* dst = attn_out + (static_cast<size_t>(m) * n_head + h) * head_dim;
    for (int u = 0; u < n_per_lane; ++u) {
      const int d = u * 32 + lane;
      float val = 0.0f;
      for (int w = 0; w < kWarps; ++w) val += s_out[w][d] * w_scale[w];
      dst[d] = val * inv_sum;
    }
    if constexpr (KV_FMT == kKvFmtQ4Fwht) {
      __syncwarp();
      kv_fwht_warp_buf<true>(dst, head_dim, lane);
    }
  }
}



template <int KV_FMT = 0>
inline bool tp2_launch_flash_batch_decode(
    cudaStream_t stream,
    const float* d_q,
    const void* d_k_cache,
    const void* d_v_cache,
    int M, int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap, int slot_kv_stride,
    const int32_t* d_positions,
    const int32_t* d_batch_slot_ids,
    float* d_attn_out,
    const __half* d_k_scale = nullptr,
    const __half* d_v_scale = nullptr,
    const int32_t* d_page_tables = nullptr,
    int page_table_stride = 0,
    __half* /*d_vtq_rot_f16_out*/ = nullptr,
    bool /*write_attn_out*/ = true) {
  if (M <= 0) return false;
  const dim3 attn_grid(static_cast<unsigned>(n_head), static_cast<unsigned>(M));
  k_flash_batch_decode<KV_FMT><<<attn_grid, 256, 0, stream>>>(
      d_q, d_k_cache, d_v_cache,
      n_head, n_head_kv, head_dim,
      attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap, slot_kv_stride,
      d_positions, d_batch_slot_ids, d_attn_out, d_k_scale, d_v_scale,
      d_page_tables, page_table_stride);
  return false;
}

template <int KV_FMT = 0>
inline bool tp2_launch_flash_attention(
    cudaStream_t stream,
    const float* d_q,
    const void* d_k_cache,
    const void* d_v_cache,
    int M, int prefix_len,
    int n_head, int n_head_kv, int head_dim,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    const int32_t* d_positions,
    const int32_t* d_kv_slots,
    const uint32_t* d_tree_mask,
    float* d_attn_out,
    const __half* d_k_scale = nullptr,
    const __half* d_v_scale = nullptr,
    const int32_t* d_prefix_len_ptr = nullptr,
    const int32_t* d_page_tables = nullptr,
    int page_table_stride = 0,
    int kv_slot_id = 0,
    __half* /*d_vtq_rot_f16_out*/ = nullptr,
    bool /*write_attn_out*/ = true,
    const int32_t* d_vision_block_id = nullptr) {
  const int32_t* bt_single =
      (d_page_tables && page_table_stride > 0)
          ? (d_page_tables + static_cast<size_t>(kv_slot_id) * static_cast<size_t>(page_table_stride))
          : nullptr;
  kern::gpu::launch_flash_attention<KV_FMT == kKvFmtInt8>(
      stream, d_q, d_k_cache, d_v_cache,
      M, prefix_len, n_head, n_head_kv, head_dim,
      attn_scale, softcap, is_sliding, sliding_window, kv_ring_cap,
      d_positions, d_kv_slots, d_tree_mask,
      d_attn_out, d_k_scale, d_v_scale, d_prefix_len_ptr,
      /*defer_combine=*/nullptr, bt_single, d_vision_block_id);
  return false;
}


#define AXD_TP2_CK(call)                                                                         \
  do {                                                                                           \
    cudaError_t err__ = (call);                                                                  \
    if (err__ != cudaSuccess) {                                                                  \
      vx::fail("TP2 CUDA error at {}:{}: {} ({})", __FILE__, __LINE__, cudaGetErrorString(err__),\
               static_cast<int>(err__));                                                         \
    }                                                                                            \
  } while (0)

inline constexpr bool is_vtq_type(uint32_t t) {
  return vx::quant::vtq::is_vtq(static_cast<int>(t));
}

inline constexpr bool is_trellis128_type(uint32_t t) {
  return vx::quant::fitq::is_fitq(static_cast<int>(t)) ||
         vx::quant::vtq::is_vtq(static_cast<int>(t)) ||
         vx::ggml_is_xq_v22(t);
}

inline int tp_ffn_unit(uint32_t gate_type, uint32_t down_type) {
  auto unit_of = [](uint32_t t) -> int {
    const auto ti = vx::ggml_type_info(t);
    return is_trellis128_type(t)
               ? 128
               : (vx::quant::nvfp4::is_nvfp4(static_cast<int>(t))
                      ? 64
                      : std::max(32, ti ? static_cast<int>(ti->block_elems) : 32));
  };
  return std::max(unit_of(gate_type), unit_of(down_type));
}

inline void copy_col_slice_tp2(uint32_t type, const uint8_t* src, size_t src_rb, size_t src_col_off,
                               uint8_t* dst, size_t dst_rb, int nrows) {
  if (vx::ggml_is_txq(type)) {
    const int n_st = nrows >> 4;
    const size_t dst_st = 16u * dst_rb;
    const size_t src_st = 16u * src_rb;
    const size_t off_st = 16u * src_col_off;
    for (int st = 0; st < n_st; ++st) {
      std::memcpy(dst + static_cast<size_t>(st) * dst_st,
                  src + static_cast<size_t>(st) * src_st + off_st, dst_st);
    }
  } else {
    for (int i = 0; i < nrows; ++i) {
      std::memcpy(dst + static_cast<size_t>(i) * dst_rb,
                  src + static_cast<size_t>(i) * src_rb + src_col_off, dst_rb);
    }
  }
}

struct Tp2DeviceArena {
  uint8_t* base = nullptr;
  size_t total = 0;
  size_t cursor = 0;
  int dev = -1;

  Tp2DeviceArena() = default;
  ~Tp2DeviceArena() { free_all(); }
  Tp2DeviceArena(const Tp2DeviceArena&) = delete;
  Tp2DeviceArena& operator=(const Tp2DeviceArena&) = delete;

  static inline size_t align256(size_t n) { return (n + 255ull) & ~size_t(255); }
  void reserve(size_t n) {
    if (n > 0) total += align256(n);
  }
  void alloc(bool zero_all) {
    if (total == 0) return;
    (void)cudaGetDevice(&dev);
    AXD_TP2_CK(cudaMalloc(&base, total));
    if (zero_all) AXD_TP2_CK(cudaMemset(base, 0, total));
    cursor = 0;
  }
  uint8_t* take(size_t n) {
    if (n == 0) return nullptr;
    const size_t step = align256(n);
    if (cursor + step > total) {
      vx::fail("Tp2DenseEngine DeviceArena overflow ({} + {} > {})", cursor, step, total);
    }
    uint8_t* p = base + cursor;
    cursor += step;
    return p;
  }
  void free_all() {
    if (base) {
      int prev_dev = -1;
      if (dev >= 0) {
        (void)cudaGetDevice(&prev_dev);
        if (prev_dev != dev) (void)cudaSetDevice(dev);
      }
      (void)cudaFree(base);
      if (dev >= 0 && prev_dev >= 0 && prev_dev != dev) (void)cudaSetDevice(prev_dev);
      base = nullptr;
    }
    total = cursor = 0;
    dev = -1;
  }
};

void* cuda_alloc_padded(size_t nbytes) {
  if (nbytes == 0) return nullptr;
  void* p = nullptr;
  AXD_TP2_CK(cudaMalloc(&p, nbytes + 64));
  AXD_TP2_CK(cudaMemset(static_cast<uint8_t*>(p) + nbytes, 0, 64));
  return p;
}

float* upload_fp32_slice(const std::vector<float>& v, size_t off = 0, size_t len = 0, Tp2DeviceArena* arena = nullptr) {
  if (v.empty()) return nullptr;
  const size_t n = (len > 0) ? len : (v.size() - off);
  if (n == 0 || off + n > v.size()) return nullptr;
  const size_t bytes = n * sizeof(float);
  void* d = nullptr;
  if (arena) {
    d = arena->take(bytes);
  } else {
    AXD_TP2_CK(cudaMalloc(&d, bytes));
  }
  AXD_TP2_CK(cudaMemcpy(d, v.data() + off, bytes, cudaMemcpyHostToDevice));
  return static_cast<float*>(d);
}

uint8_t* upload_raw_rows(const uint8_t* src, size_t bytes, Tp2DeviceArena* arena = nullptr) {
  if (!src || bytes == 0) return nullptr;
  uint8_t* d = nullptr;
  if (arena) {
    d = arena->take(bytes + 64);
    AXD_TP2_CK(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice));
    AXD_TP2_CK(cudaMemset(d + bytes, 0, 64));
  } else {
    d = static_cast<uint8_t*>(cuda_alloc_padded(bytes));
    AXD_TP2_CK(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice));
  }
  return d;
}

uint8_t* upload_fitq_sp_concat(uint32_t type,
                               std::span<const std::pair<const uint8_t*, int>> segs,
                               size_t src_rb,
                               int ncols,
                               bool& out_is_sp,
                               Tp2DeviceArena* arena = nullptr) {
  int total_rows = 0;
  for (const auto& sg : segs) total_rows += sg.second;
  if (total_rows <= 0 || src_rb == 0) {
    out_is_sp = false;
    return nullptr;
  }
  const size_t total_bytes = static_cast<size_t>(total_rows) * src_rb;
  std::vector<uint8_t> host_buf(total_bytes);
  if (vx::quant::fitq::is_fitq(static_cast<int>(type)) && (ncols % 128 == 0)) {
    kern::fitq_sp::pack_fitq_concat_sp(type, segs, src_rb, host_buf.data(), ncols / 128);
    out_is_sp = true;
  } else if (is_vtq_type(type) && (ncols % 128 == 0)) {
    kern::vtq_gpu::pack_vtq_concat_qp(type, segs, src_rb, host_buf.data(), ncols / 128);
    out_is_sp = true;
  } else if (vx::ggml_is_vxq2(type) && (ncols % 128 == 0)) {
    kern::xq_gpu::pack_vxq2_concat_qp(type, segs, src_rb, host_buf.data(), ncols / 128);
    out_is_sp = true;
  } else if (vx::ggml_is_atxq(type) && (ncols % 128 == 0)) {
    kern::xq_gpu::pack_atxq_concat_aligned(type, segs, src_rb, host_buf.data(), ncols / 128);
    out_is_sp = true;
  } else if (vx::ggml_is_txq(type) && (ncols % 128 == 0)) {
    size_t off = 0;
    for (const auto& sg : segs) {
      if (sg.first && sg.second > 0) {
        const size_t nb = static_cast<size_t>(sg.second) * src_rb;
        std::memcpy(host_buf.data() + off, sg.first, nb);
        off += nb;
      }
    }
    out_is_sp = true;
  } else if (vx::quant::nvfp4::is_nvfp4(static_cast<int>(type)) && (ncols % 64 == 0)) {
    kern::nvfp4_gpu::pack_nvfp4_concat_sp(segs, src_rb, host_buf.data(), ncols / 64);
    out_is_sp = true;
  } else {
    size_t off = 0;
    for (const auto& sg : segs) {
      if (sg.first && sg.second > 0) {
        const size_t nb = static_cast<size_t>(sg.second) * src_rb;
        std::memcpy(host_buf.data() + off, sg.first, nb);
        off += nb;
      }
    }
    out_is_sp = false;
  }
  return upload_raw_rows(host_buf.data(), total_bytes, arena);
}

uint8_t* upload_fitq_sp_matrix(uint32_t type,
                               const uint8_t* src,
                               int nrows,
                               size_t src_rb,
                               int ncols,
                               bool& out_is_sp,
                               Tp2DeviceArena* arena = nullptr) {
  const std::pair<const uint8_t*, int> one{src, nrows};
  return upload_fitq_sp_concat(type, std::span<const std::pair<const uint8_t*, int>>(&one, 1), src_rb, ncols, out_is_sp, arena);
}

struct alignas(16) Tp2StepMeta {
  int32_t prefix_before;
  uint32_t tp_epoch;
  int32_t pad[2];
  int32_t positions[kMaxSpecWindow];
  int32_t slots_glob[kMaxSpecWindow];
  uint32_t tree_mask[kMaxSpecWindow];
  int32_t batch_slot_ids[kMaxSpecWindow];
};

struct Tp2GraphKey {
  int M = 0;
  uint8_t has_slots_swa = 0;
  uint8_t has_slots_glob = 0;
  uint8_t has_tree_mask = 0;
  uint8_t is_batch_decode = 0;
  uint8_t last_token_logits_only = 0;
  uint8_t need_host_logits = 0;
  uint8_t want_top20 = 0;
  uint8_t has_taps = 0;
  uint8_t vtq_gpu_embd = 0;
  uint8_t skip_lm_head = 0;
  uint8_t xq_kv_bucket = 0;
  bool operator==(const Tp2GraphKey& o) const = default;
};

struct Tp2GraphEntry {
  Tp2GraphKey key;
  int seen = 0;
  cudaGraphExec_t exec = nullptr;
};

struct Tp2LayerKvCommitDesc {
  void* d_k = nullptr;
  void* d_v = nullptr;
  __half* d_ks = nullptr;
  __half* d_vs = nullptr;
  uint32_t* d_k_qjl5 = nullptr;
  uint16_t* d_v_unit = nullptr;
  int kv_dim = 0;
  int n_head_kv = 0;
  int swa_ring_cap = 0;
  int kv_cap_tokens = 0;
  int is_sliding = 0;
  int xq_code_bytes = 0;
};

struct Tp2TreeCommitPlan32 {
  int32_t src_swa_node[kMaxSpecWindow];
  int32_t src_glob[kMaxSpecWindow];
  int32_t dst_glob[kMaxSpecWindow];
  int seq_base = 0;
  int swa_slot_id = 0;
};

struct Tp2LoraGpuPair {
  float* d_a = nullptr;  // [rank, local_in_dim]
  float* d_b = nullptr;  // [local_out_dim, rank]
  int rank = 0;
  int in_dim = 0;
  int out_dim = 0;
  float scale = 1.0f;
};

inline size_t tp2_kv_row_bytes(int kv_dim, int kv_fmt, int kv_xq_bits = 0) {
  if (kv_fmt == kKvFmtXqKv2) {
    return static_cast<size_t>(kv_dim / 128) * static_cast<size_t>(kern::gpu::xq_kv2_code_bytes_128(kv_xq_bits));
  }
  if (kv_fmt == kKvFmtQ4Fwht) return static_cast<size_t>(kv_dim >> 1);
  if (kv_fmt == kKvFmtInt8) return static_cast<size_t>(kv_dim);
  return static_cast<size_t>(kv_dim) * sizeof(__half);
}

static float* upload_fp32_raw(const float* src, size_t n) {
  if (!src || n == 0) return nullptr;
  void* d = nullptr;
  AXD_TP2_CK(cudaMalloc(&d, n * sizeof(float)));
  AXD_TP2_CK(cudaMemcpy(d, src, n * sizeof(float), cudaMemcpyHostToDevice));
  return static_cast<float*>(d);
}

template <int KV_FMT>
static __global__ void __launch_bounds__(256) k_tp2_commit_kv_all_layers(
    const Tp2LayerKvCommitDesc* __restrict__ layers,
    Tp2TreeCommitPlan32 plan,
    int K) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int l = static_cast<int>(blockIdx.y);
  const Tp2LayerKvCommitDesc d = layers[l];
  const size_t swa_base =
      d.is_sliding ? (static_cast<size_t>(plan.swa_slot_id) * static_cast<size_t>(d.kv_cap_tokens)) : 0ull;

  if constexpr (KV_FMT == kKvFmtXqKv2) {
    uint8_t* kc = static_cast<uint8_t*>(d.d_k);
    uint8_t* vc = static_cast<uint8_t*>(d.d_v);
    const int code_row = d.n_head_kv * d.xq_code_bytes;
    const int qjl_row = d.n_head_kv * 5;
    for (int step = 0; step < K; ++step) {
      const size_t src_slot =
          d.is_sliding ? (swa_base + static_cast<size_t>(d.swa_ring_cap + plan.src_swa_node[step]))
                       : static_cast<size_t>(plan.src_glob[step]);
      const size_t dst_slot =
          d.is_sliding ? (swa_base + static_cast<size_t>((plan.seq_base + step) % d.swa_ring_cap))
                       : static_cast<size_t>(plan.dst_glob[step]);
      if (src_slot == dst_slot) continue;
      if (idx < code_row) {
        kc[dst_slot * code_row + idx] = kc[src_slot * code_row + idx];
        vc[dst_slot * code_row + idx] = vc[src_slot * code_row + idx];
      }
      if (idx < qjl_row) {
        d.d_k_qjl5[dst_slot * qjl_row + idx] =
            d.d_k_qjl5[src_slot * qjl_row + idx];
      }
      if (idx < d.n_head_kv) {
        d.d_v_unit[dst_slot * d.n_head_kv + idx] =
            d.d_v_unit[src_slot * d.n_head_kv + idx];
      }
    }
  } else if constexpr (KV_FMT == kKvFmtQ4Fwht) {
    const int kv_bytes = d.kv_dim >> 1;
    uint8_t* kc = static_cast<uint8_t*>(d.d_k);
    uint8_t* vc = static_cast<uint8_t*>(d.d_v);
    for (int step = 0; step < K; ++step) {
      const size_t src_slot =
          d.is_sliding ? (swa_base + static_cast<size_t>(d.swa_ring_cap + plan.src_swa_node[step]))
                       : static_cast<size_t>(plan.src_glob[step]);
      const size_t dst_slot =
          d.is_sliding ? (swa_base + static_cast<size_t>((plan.seq_base + step) % d.swa_ring_cap))
                       : static_cast<size_t>(plan.dst_glob[step]);
      if (src_slot == dst_slot) continue;
      if (idx < kv_bytes) {
        kc[dst_slot * kv_bytes + idx] = kc[src_slot * kv_bytes + idx];
        vc[dst_slot * kv_bytes + idx] = vc[src_slot * kv_bytes + idx];
      }
      if (idx < d.n_head_kv) {
        d.d_ks[dst_slot * d.n_head_kv + idx] =
            d.d_ks[src_slot * d.n_head_kv + idx];
        d.d_vs[dst_slot * d.n_head_kv + idx] =
            d.d_vs[src_slot * d.n_head_kv + idx];
      }
    }
  } else if constexpr (KV_FMT == kKvFmtInt8) {
    int8_t* kc = static_cast<int8_t*>(d.d_k);
    int8_t* vc = static_cast<int8_t*>(d.d_v);
    for (int step = 0; step < K; ++step) {
      const size_t src_slot =
          d.is_sliding ? (swa_base + static_cast<size_t>(d.swa_ring_cap + plan.src_swa_node[step]))
                       : static_cast<size_t>(plan.src_glob[step]);
      const size_t dst_slot =
          d.is_sliding ? (swa_base + static_cast<size_t>((plan.seq_base + step) % d.swa_ring_cap))
                       : static_cast<size_t>(plan.dst_glob[step]);
      if (src_slot == dst_slot) continue;
      if (idx < d.kv_dim) {
        kc[dst_slot * d.kv_dim + idx] = kc[src_slot * d.kv_dim + idx];
        vc[dst_slot * d.kv_dim + idx] = vc[src_slot * d.kv_dim + idx];
      }
      if (idx < d.n_head_kv) {
        d.d_ks[dst_slot * d.n_head_kv + idx] =
            d.d_ks[src_slot * d.n_head_kv + idx];
        d.d_vs[dst_slot * d.n_head_kv + idx] =
            d.d_vs[src_slot * d.n_head_kv + idx];
      }
    }
  } else {
    __half* kc = static_cast<__half*>(d.d_k);
    __half* vc = static_cast<__half*>(d.d_v);
    for (int step = 0; step < K; ++step) {
      const size_t src_slot =
          d.is_sliding ? (swa_base + static_cast<size_t>(d.swa_ring_cap + plan.src_swa_node[step]))
                       : static_cast<size_t>(plan.src_glob[step]);
      const size_t dst_slot =
          d.is_sliding ? (swa_base + static_cast<size_t>((plan.seq_base + step) % d.swa_ring_cap))
                       : static_cast<size_t>(plan.dst_glob[step]);
      if (src_slot == dst_slot) continue;
      if (idx < d.kv_dim) {
        kc[dst_slot * d.kv_dim + idx] = kc[src_slot * d.kv_dim + idx];
        vc[dst_slot * d.kv_dim + idx] = vc[src_slot * d.kv_dim + idx];
      }
    }
  }
}

static __global__ void __launch_bounds__(256) k_tp2_pack_layer_tap_bf16(
    const float* __restrict__ d_x, int n_embd, int M,
    int tap_slot, int num_taps, uint16_t* __restrict__ d_tap_bf16) {
  const int total = M * n_embd;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx < total) {
    const int m = idx / n_embd;
    const int c = idx - m * n_embd;
    const uint32_t u = __float_as_uint(d_x[idx]);
    const uint16_t bf = ((u & 0x7FFFFFFFu) > 0x7F800000u)
                            ? static_cast<uint16_t>((u >> 16) | 0x0040u)
                            : static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    const size_t dst_off = (static_cast<size_t>(m) * num_taps + tap_slot) * n_embd + c;
    d_tap_bf16[dst_off] = bf;
  }
}

// Multi-CTA (8 x 256 = 2048 threads) bidirectional 64-bit scalar `.relaxed.sys.u64` P2P link stress probe.
// Catches cross-root-complex BAR1 credit deadlocks cleanly within 150 ms while verifying NVLink & PIX switch P2P in <0.5 ms!
static __global__ void __launch_bounds__(256) k_tpn_u64_link_probe(
    uint64_t* __restrict__ peer_inbox,
    const uint64_t* __restrict__ my_inbox,
    uint32_t send_payload,
    uint32_t send_seq,
    uint32_t expect_payload,
    uint32_t expect_seq,
    uint32_t* __restrict__ out_ok_count) {
  const uint32_t tid = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
  kern::tp2::tp2_st_u64_rlx_sys(peer_inbox + tid, kern::tp2::tp2_pack_u64(send_payload ^ tid, send_seq));
  const unsigned long long t_end = kern::tp2::tp2_gtime() + 150ull * 1000 * 1000;  // 150 ms max probe timeout
  uint64_t rv = 0ull;
  uint32_t spins = 0;
  while (static_cast<uint32_t>((rv = kern::tp2::tp2_ld_u64_rlx_sys(my_inbox + tid)) >> 32) != expect_seq) {
    kern::tp2::tp2_nanosleep(16);
    if ((++spins & 4095u) == 0u && kern::tp2::tp2_gtime() > t_end) {
      return;
    }
  }
  if (static_cast<uint32_t>(rv) == (expect_payload ^ tid)) {
    atomicAdd(out_ok_count, 1u);
  }
}

// Parallel AVX2 + F16C canonical host bulk reducer for non-P2P `HostMailboxLl8` prefill (`W in {2, 4}`).
// Each rank reduces its disjoint row slice `[row_lo, row_hi)` in canonical global rank order `0..world-1`.
inline void host_reduce_bulk_rows_fp16(
    const void* const* src_tx_pins,
    int world,
    int n_rows,
    int D,
    int row_lo,
    int row_hi,
    void* dst_sum_pin,
    float* row_tmp) {
  auto* dst_h16 = static_cast<uint16_t*>(dst_sum_pin);
  auto* dst_sc = reinterpret_cast<float*>(dst_h16 + static_cast<size_t>(n_rows) * static_cast<size_t>(D));
  const uint16_t* src_h16[kMaxTpWorld] = {};
  const float* src_sc[kMaxTpWorld] = {};
  for (int sr = 0; sr < world; ++sr) {
    src_h16[sr] = static_cast<const uint16_t*>(src_tx_pins[sr]);
    src_sc[sr] = reinterpret_cast<const float*>(src_h16[sr] + static_cast<size_t>(n_rows) * static_cast<size_t>(D));
  }

  for (int row = row_lo; row < row_hi; ++row) {
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(D);
    float sc_r[kMaxTpWorld] = {};
#if defined(__AVX2__) && (defined(__F16C__) || defined(_MSC_VER))
    bool all_unit_sc = true;
#endif
    for (int sr = 0; sr < world; ++sr) {
      sc_r[sr] = src_sc[sr][row];
#if defined(__AVX2__) && (defined(__F16C__) || defined(_MSC_VER))
      if (sc_r[sr] != 1.0f) all_unit_sc = false;
#endif
    }
    float amax = 0.0f;
    int c = 0;
#if defined(__AVX2__) && (defined(__F16C__) || defined(_MSC_VER))
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 vmax = _mm256_setzero_ps();
    if (all_unit_sc) {
      for (; c + 8 <= D; c += 8) {
        __m256 acc = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_h16[0] + row_off + c)));
        for (int sr = 1; sr < world; ++sr) {
          const __m256 v =
              _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_h16[sr] + row_off + c)));
          acc = _mm256_add_ps(acc, v);
        }
        _mm256_storeu_ps(row_tmp + c, acc);
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, acc));
      }
    } else {
      __m256 vsc[kMaxTpWorld];
      for (int sr = 0; sr < world; ++sr) vsc[sr] = _mm256_set1_ps(sc_r[sr]);
      for (; c + 8 <= D; c += 8) {
        __m256 acc = _mm256_mul_ps(
            _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_h16[0] + row_off + c))),
            vsc[0]);
        for (int sr = 1; sr < world; ++sr) {
          const __m256 v = _mm256_mul_ps(
              _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_h16[sr] + row_off + c))),
              vsc[sr]);
          acc = _mm256_add_ps(acc, v);
        }
        _mm256_storeu_ps(row_tmp + c, acc);
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, acc));
      }
    }
    alignas(32) float max8[8];
    _mm256_store_ps(max8, vmax);
    for (int k = 0; k < 8; ++k) amax = std::max(amax, max8[k]);
#endif
    for (; c < D; ++c) {
      float acc = vx::quant::fitq::f16_to_f32(src_h16[0][row_off + c]) * sc_r[0];
      for (int sr = 1; sr < world; ++sr) {
        acc += vx::quant::fitq::f16_to_f32(src_h16[sr][row_off + c]) * sc_r[sr];
      }
      row_tmp[c] = acc;
      amax = std::max(amax, std::fabs(acc));
    }

    const float sc = (amax > 32768.0f || (amax > 0.0f && amax < 1e-2f)) ? (amax * (1.0f / 60000.0f)) : 1.0f;
    const float inv_sc = (sc == 1.0f) ? 1.0f : (1.0f / sc);
    dst_sc[row] = sc;
    uint16_t* out_row = dst_h16 + row_off;
    int k = 0;
#if defined(__AVX2__) && (defined(__F16C__) || defined(_MSC_VER))
    if (inv_sc == 1.0f) {
      for (; k + 8 <= D; k += 8) {
        const __m256 v = _mm256_loadu_ps(row_tmp + k);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_row + k),
                         _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
      }
    } else {
      const __m256 vinv = _mm256_set1_ps(inv_sc);
      for (; k + 8 <= D; k += 8) {
        const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(row_tmp + k), vinv);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_row + k),
                         _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
      }
    }
#endif
    for (; k < D; ++k) {
      const __half hv = __float2half(row_tmp[k] * inv_sc);
      uint16_t bits = 0;
      std::memcpy(&bits, &hv, sizeof(bits));
      out_row[k] = bits;
    }
  }
}

inline void host_reduce_bulk_rows_fp32(
    const void* const* src_tx_pins,
    int world,
    int D,
    int row_lo,
    int row_hi,
    void* dst_sum_pin) {
  auto* dst = static_cast<float*>(dst_sum_pin);
  const float* src[kMaxTpWorld] = {};
  for (int sr = 0; sr < world; ++sr) src[sr] = static_cast<const float*>(src_tx_pins[sr]);

  for (int row = row_lo; row < row_hi; ++row) {
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(D);
    int c = 0;
#if defined(__AVX2__)
    for (; c + 8 <= D; c += 8) {
      __m256 acc = _mm256_loadu_ps(src[0] + row_off + c);
      for (int sr = 1; sr < world; ++sr) {
        acc = _mm256_add_ps(acc, _mm256_loadu_ps(src[sr] + row_off + c));
      }
      _mm256_storeu_ps(dst + row_off + c, acc);
    }
#endif
    for (; c < D; ++c) {
      float acc = src[0][row_off + c];
      for (int sr = 1; sr < world; ++sr) acc += src[sr][row_off + c];
      dst[row_off + c] = acc;
    }
  }
}

// Persistent multi-core worker pool for TP=4 Non-P2P Host Bulk Prefill AVX2-F16C reduction.
// Unlocks 8-16 EPYC CCD cores (~80-120 GB/s DRAM bandwidth) so CPU reduction is 100% hidden behind PCIe DMA!
struct HostBulkReducePool {
  std::vector<std::thread> workers;
  std::vector<std::vector<float>> row_tmps;
  std::mutex mtx;
  std::condition_variable cv_go;
  std::condition_variable cv_done;
  std::atomic<bool> stop{false};
  uint64_t epoch = 0;
  int active_done = 0;
  int n_threads = 1;

  // Current job parameters
  const void* const* src_pins = nullptr;
  void* dst_sum = nullptr;
  int world = 0;
  int n_rows = 0;
  int D = 0;
  bool is_fp16 = true;

  void init(int num_threads, int D_embd) {
    n_threads = std::clamp(num_threads, 1, 16);
    row_tmps.resize(static_cast<size_t>(n_threads));
    for (auto& v : row_tmps) v.resize(static_cast<size_t>(D_embd));
    if (n_threads <= 1) return;
    workers.reserve(static_cast<size_t>(n_threads - 1));
    for (int tid = 1; tid < n_threads; ++tid) {
      workers.emplace_back([this, tid]() {
        uint64_t seen = 0;
        for (;;) {
          {
            std::unique_lock<std::mutex> lk(mtx);
            cv_go.wait(lk, [&]() { return epoch != seen || stop.load(std::memory_order_acquire); });
            if (stop.load(std::memory_order_acquire)) return;
            seen = epoch;
          }
          run_slice(tid);
          {
            std::lock_guard<std::mutex> lk(mtx);
            if (++active_done == n_threads - 1) cv_done.notify_one();
          }
        }
      });
    }
  }

  void run_slice(int tid) {
    const int r_lo = (tid * n_rows) / n_threads;
    const int r_hi = ((tid + 1) * n_rows) / n_threads;
    if (r_lo >= r_hi) return;
    if (is_fp16) {
      host_reduce_bulk_rows_fp16(src_pins, world, n_rows, D, r_lo, r_hi, dst_sum,
                                 row_tmps[static_cast<size_t>(tid)].data());
    } else {
      host_reduce_bulk_rows_fp32(src_pins, world, D, r_lo, r_hi, dst_sum);
    }
  }

  void reduce(const void* const* srcs, int w, int rows, int d, bool fp16, void* dst) {
    src_pins = srcs;
    dst_sum = dst;
    world = w;
    n_rows = rows;
    D = d;
    is_fp16 = fp16;
    if (n_threads <= 1 || rows < 8) {
      if (fp16) {
        host_reduce_bulk_rows_fp16(srcs, w, rows, d, 0, rows, dst, row_tmps[0].data());
      } else {
        host_reduce_bulk_rows_fp32(srcs, w, d, 0, rows, dst);
      }
      return;
    }
    {
      std::lock_guard<std::mutex> lk(mtx);
      active_done = 0;
      ++epoch;
    }
    cv_go.notify_all();
    run_slice(0);
    {
      std::unique_lock<std::mutex> lk(mtx);
      cv_done.wait(lk, [&]() { return active_done == n_threads - 1; });
    }
  }

  ~HostBulkReducePool() {
    stop.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(mtx);
      ++epoch;
    }
    cv_go.notify_all();
    for (auto& t : workers) {
      if (t.joinable()) t.join();
    }
  }
};

inline const char* tp_transport_label(TpCommTransport t, bool use_f16, bool use_cta_torq, bool use_nvlink_ll16) {
  switch (t) {
    case TpCommTransport::NvLinkTorq:
      if (use_nvlink_ll16) return use_f16 ? "NVLink-LL16-F16" : "NVLink-LL16-FP32";
      if (use_cta_torq) return use_f16 ? "NVLink-CTA-TORQ-F16" : "NVLink-CTA-TORQ-FP32";
      return use_f16 ? "NVLink-TORQ-F16" : "NVLink-TORQ-FP32";
    case TpCommTransport::PcieP2pLl8:
      if (use_cta_torq) return use_f16 ? "PCIe-P2P-TORQ-F16" : "PCIe-P2P-TORQ-FP32";
      return use_f16 ? "PCIe-P2P-LL8-F16" : "PCIe-P2P-LL8-FP32";
    case TpCommTransport::HostMailboxLl8:
    default:
      if (use_cta_torq) return use_f16 ? "Host-TORQ-F16" : "Host-TORQ-FP32";
      return use_f16 ? "Host-LL8-F16" : "Host-LL8-FP32";
  }
}

}  // namespace


namespace {

struct GgufTpState {
  struct LayerRuntime {
    float* d_attn_norm = nullptr;
    float* d_q_norm = nullptr;
    float* d_k_norm = nullptr;
    float* d_post_attn_norm = nullptr;
    float* d_ffn_norm = nullptr;
    float* d_post_ffn_norm = nullptr;
    float* d_layer_scalar = nullptr;
    float* d_bq = nullptr;
    float* d_bk = nullptr;
    float* d_bv = nullptr;

    uint32_t attn_type = 0;
    uint32_t wo_type = 0;
    size_t rb_qkv_in = 0;
    size_t rb_wo_local = 0;
    int n_head_local = 0;
    int n_head_kv_local = 0;
    int q_local = 0;
    int kv_local = 0;
    int qkvg_rows_local = 0;
    bool qkvg_is_sp = false;
    bool wo_is_sp = false;
    float qkvg_scale2[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float wo_scale2 = 1.0f;
    uint8_t* d_qkvg = nullptr;
    uint8_t* d_wo = nullptr;
    float* d_qkvg_row_scales = nullptr;
    float* d_wo_row_scales = nullptr;

    int swa_ring_cap = 0;
    int kv_cap_tokens = 0;
    int32_t* d_tree_slots_swa = nullptr;
    void* d_k_cache = nullptr;
    void* d_v_cache = nullptr;
    __half* d_k_scale = nullptr;
    __half* d_v_scale = nullptr;
    uint32_t* d_k_qjl5 = nullptr;
    uint16_t* d_v_unit = nullptr;
    float* d_xq_kv_mu_k = nullptr;
    float* d_xq_kv_mu_v = nullptr;

    uint32_t ffn_type = 0;
    uint32_t ffn_down_type = 0;
    int ff_local = 0;
    size_t rb_gu = 0;
    size_t rb_down_local = 0;
    bool gu_is_sp = false;
    bool down_is_sp = false;
    float gate_scale2 = 1.0f;
    float up_scale2 = 1.0f;
    float down_scale2 = 1.0f;
    uint8_t* d_gate_up = nullptr;
    uint8_t* d_down = nullptr;
    float* d_gu_row_scales = nullptr;
    float* d_down_row_scales = nullptr;

    // Gemma-4 Small (E2B / E4B) PLE per-layer GPU weights (replicated on both ranks):
    float* d_ple_inp_gate = nullptr;
    float* d_ple_proj = nullptr;
    float* d_ple_post_norm = nullptr;

    // Sharded Runtime GGUF LoRA adapters (col-sharded B for QKV/GateUp, row-sharded A for Wo/Down):
    std::vector<Tp2LoraGpuPair> lora_wq;
    std::vector<Tp2LoraGpuPair> lora_wk;
    std::vector<Tp2LoraGpuPair> lora_wv;
    std::vector<Tp2LoraGpuPair> lora_wgate;
    std::vector<Tp2LoraGpuPair> lora_wo;
    std::vector<Tp2LoraGpuPair> lora_ffn_gate;
    std::vector<Tp2LoraGpuPair> lora_ffn_up;
    std::vector<Tp2LoraGpuPair> lora_ffn_down;

    bool has_attn_lora() const {
      return !lora_wq.empty() || !lora_wk.empty() || !lora_wv.empty() || !lora_wgate.empty() || !lora_wo.empty();
    }
    bool has_ffn_lora() const {
      return !lora_ffn_gate.empty() || !lora_ffn_up.empty() || !lora_ffn_down.empty();
    }

    // Post-hoc Conditional Memory Engram Adapter (replicated per rank, 0 NVLink comm):
    bool has_engram_adapter = false;
    __half* d_engram_wproj_f16 = nullptr;
    float* d_engram_wm = nullptr;
    float* d_engram_wu = nullptr;
  };

  struct RankState {
    int rank = 0;
    int dev = 0;
    int sm_count = 80;
    bool use_wmma_fp16 = false;

    cudaStream_t compute_stream = nullptr;
    cudaStream_t comm_streams[kern::tp2::kMaxTpPeers] = {nullptr, nullptr, nullptr};
    cudaEvent_t ev_embd_raw_copied = nullptr;
    bool embd_raw_copy_pending = false;
    cudaEvent_t ev_pack_done[2] = {nullptr, nullptr};
    cudaEvent_t ev_reduce_done[2] = {nullptr, nullptr};
    cudaEvent_t ev_push_done[2][kern::tp2::kMaxTpPeers] = {{nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr}};
    cudaEvent_t ev_push2_done[2][kern::tp2::kMaxTpPeers] = {{nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr}};
    cudaEvent_t ev_h2d_done[2] = {nullptr, nullptr};
    cudaEvent_t ev_rx_free[2] = {nullptr, nullptr};
    bool rx_busy[2] = {false, false};
    bool tx_busy[2] = {false, false};
    bool tx2_busy[2] = {false, false};
    bool h2d_sum_busy[2] = {false, false};

    float* d_output_norm = nullptr;
    uint32_t head_type = 0;
    size_t head_rb = 0;
    bool head_is_sp = false;
    int head_vocab_off = 0;
    int head_local_rows = 0;
    int head_alloc_rows = 0;
    uint8_t* d_output_head = nullptr;
    float* d_head_row_scales = nullptr;
    bool any_xq_v22 = false;
    bool need_xq_fp32_fallback = false;

    std::vector<LayerRuntime> layers;
    Tp2DeviceArena kv_arena;
    Tp2DeviceArena w_arena;
    Tp2LayerKvCommitDesc* d_kv_commit_descs = nullptr;
    int32_t* d_all_tree_slots_swa = nullptr;

    int max_q_local = 0;
    int max_n_head_local = 0;
    int max_kv_local = 0;
    int max_ff_local = 0;

    float* d_x = nullptr;
    float* d_x_norm = nullptr;
    float* d_q = nullptr;
    float* d_attn_out = nullptr;
    float* d_k_raw = nullptr;
    float* d_v_raw = nullptr;
    __half* d_kv_f16_k_tmp = nullptr;
    __half* d_kv_f16_v_tmp = nullptr;
    int32_t* d_seq_linear_slots = nullptr;
    float* d_attn_gate = nullptr;
    float* d_split_val = nullptr;
    float* d_split_meta = nullptr;
    float* d_proj_tmp = nullptr;
    float* d_gate_buf = nullptr;
    float* d_up_buf = nullptr;
    float* d_h_buf = nullptr;
    float* d_ffn_accum = nullptr;
    float* d_logits = nullptr;
    kern::gpu::GpuSpecSamplerState gpu_sampler{};
    float head_scale2 = 1.0f;
    int32_t* d_argmax = nullptr;
    float* d_argmax_val = nullptr;
    float* d_argmax_pval = nullptr;
    int32_t* d_argmax_pidx = nullptr;
    float* d_top20_s1_val = nullptr;
    int32_t* d_top20_s1_idx = nullptr;
    float* d_top20_val = nullptr;
    int32_t* d_top20_idx = nullptr;
    int32_t* d_positions = nullptr;
    int32_t* d_slots_glob = nullptr;
    uint32_t* d_tree_mask = nullptr;
    int32_t* d_batch_slot_ids = nullptr;
    int32_t* d_page_tables = nullptr;
    int32_t* d_vision_block_id = nullptr;
    std::vector<int32_t> h_vision_block_id;

    // Gemma-4 PLE per-rank workspace (zero VRAM when unused):
    float* d_ple_model_proj = nullptr;
    float* d_ple_proj_norm = nullptr;
    float* d_ple_tok = nullptr;
    float* d_ple_all = nullptr;
    float* d_ple_gate = nullptr;
    float* h_ple_tok_pin = nullptr;
    std::vector<float> h_ple_tok_stage;

    // Runtime GGUF LoRA per-rank scratch (zero VRAM when unused):
    float* d_lora_tmp = nullptr;

    // Post-hoc Conditional Memory Engram Adapter per-rank staging (zero VRAM when unused):
    float* d_engram_c = nullptr;
    uint8_t* d_engram_active = nullptr;

    kern::gpu::FitqAct128* d_xq = nullptr;
    float* d_x_rot = nullptr;
    float* d_x_sum = nullptr;
    __half* d_x_rot_f16 = nullptr;
    void* d_w_full_f16 = nullptr;
    size_t w_full_f16_bytes = 0;
    size_t q_attn_slab_bytes = 0;
    size_t gate_up_slab_bytes = 0;

    // Multi-GPU (`W in {2, 4}`) Collective Inboxes, Deterministic Row Barriers, & Double-Buffered Bulk Prefill buffers
    uint64_t* d_comm_data[kern::tp2::kMaxTpPeers] = {nullptr, nullptr, nullptr};
    uint32_t* d_comm_flag[kern::tp2::kMaxTpPeers] = {nullptr, nullptr, nullptr};
    kern::tp2::Tp2RowBar* d_row_bars = nullptr;
    uint64_t* d_ll8_host_mapped = nullptr;
    uint32_t* d_torq_flag_host_mapped = nullptr;
    void* d_bulk_tx[2] = {nullptr, nullptr};
    void* d_bulk_rx[2][kern::tp2::kMaxTpPeers] = {{nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr}};
    void* h_bulk_tx_pin[2] = {nullptr, nullptr};
    std::vector<float> h_bulk_row_tmp;
    uint32_t* d_timeout_flag = nullptr;
    uint32_t* h_timeout_pin = nullptr;

    // Pinned host staging
    uint8_t* h_embd_raw_pin = nullptr;
    uint8_t* d_embd_raw_stage = nullptr;
    float* h_embd_stage_pin = nullptr;
    std::vector<float> h_embd_stage;
    int32_t* h_argmax_pin = nullptr;
    float* h_argmax_val_pin = nullptr;
    float* h_top20_val_pin = nullptr;
    int32_t* h_top20_idx_pin = nullptr;
    float* h_logits_pin = nullptr;
    Tp2StepMeta* h_step_meta_pin = nullptr;
    Tp2StepMeta* d_step_meta = nullptr;

    // Optional DFlash taps (replicated on BOTH Rank 0 & Rank 1 inside fused AllReduce at 0 extra NVLink cost!)
    uint16_t* d_tap_bf16 = nullptr;
    size_t d_tap_alloc_bytes = 0;

    std::vector<Tp2GraphEntry> decode_graphs;

    // Profiling events
    cudaEvent_t pf_ev0 = nullptr;
    cudaEvent_t pf_ev1 = nullptr;
    double pf_prof_ms[17] = {};
    double dec_prof_ms[17] = {};
  };

  model::DenseModelSpec spec;
  plan::SplitPlan plan;
  EngineConfig cfg;
  EngineStats stats;
  multi::ExecTopologyDesc topo_desc;
  bool last_logits_scaled = false;
  int logit_row_cap = kMaxSpecWindow;
  std::vector<std::array<double, kMaxTpWorld>> last_shard_mass;
  float embd_scale2 = 1.0f;
  float ple_table_scale2 = 1.0f;
  int world = 2;
  int kv_fmt = kKvFmtInt8;  // 0 = FP16, 1 = INT8, 2 = Q4-FWHT, 3 = XQ-KV v2
  bool kv_int8 = true;
  int kv_xq_bits = 0;
  std::vector<uint8_t> slot_mu_frozen;
  bool p2p_active = false;
  TpCommTransport transport = TpCommTransport::HostMailboxLl8;
  bool use_ll_f16 = true;
  bool use_nvlink_ll16 = false;
  bool use_cta_torq = false;
  bool use_host_cross_dma = false;
  bool use_host_bulk_prefill = false;
  bool use_hybrid_cross_dma = false;
  bool use_host_bulk_i8 = false;
  bool force_host_torq_m1 = false;
  bool force_pcie_torq_m1 = false;
  bool use_tp4_rsag = false;
  bool use_tp4_bulk_rsag = false;
  bool keep_r0_full_head = false;
  int common_sm_count = 80;
  int max_batch = kPrefillChunkSize;
  int bulk_tile_rows = kern::tp2::kTp2BulkTileRows;
  size_t bulk_buf_bytes = 0;
  size_t comm_data_slot_stride_u64 = 0;
  size_t comm_flag_slot_stride_u32 = 0;
  size_t ll8_slot_stride_u64 = 0;
  uint64_t* h_ll8_shared = nullptr;
  uint32_t* h_torq_flag_shared = nullptr;
  void* h_bulk_sum_pin[2] = {nullptr, nullptr};
  HostBulkReducePool host_reduce_pool;

  static_assert(sizeof(__half) == sizeof(uint16_t), "tp_bulk_row_bytes assumes 16-bit __half");
  size_t row_bar_bytes() const noexcept {
    return static_cast<size_t>(kMaxSpecWindow) * sizeof(kern::tp2::Tp2RowBar);
  }
  size_t comm_data_bytes() const noexcept {
    return static_cast<size_t>(kern::tp2::kTp2Slots) * comm_data_slot_stride_u64 * sizeof(uint64_t);
  }
  size_t comm_flag_bytes() const noexcept {
    return tp_comm_flag_ring_bytes(comm_flag_slot_stride_u32);
  }
  size_t host_ll8_bytes() const noexcept {
    return static_cast<size_t>(kern::tp2::kTp2Slots) * static_cast<size_t>(world) * ll8_slot_stride_u64 *
           sizeof(uint64_t);
  }
  size_t host_flag_bytes() const noexcept {
    return tp_comm_flag_ring_bytes(comm_flag_slot_stride_u32, static_cast<size_t>(world));
  }

  int num_slots = 1;
  bool any_sliding_layers = false;
  std::vector<int> slot_seq_len;
  std::vector<int> slot_max_seq_since_reset;
  std::vector<int> slot_swa_valid_from;
  std::vector<uint8_t> slot_had_mm;
  // Idle SWA prefix snapshots preserved across `release_slot_kv()` while global paged blocks drop to ref_count == 0
  // (LRU-evictable, zero pool starvation) so sequential/cross-slot SWA prefix reuse stays intact.
  std::vector<uint8_t> idle_swa_valid;
  std::vector<int> idle_swa_seq_len;
  std::vector<int> idle_swa_max_seq;
  std::vector<int> idle_swa_valid_from;
  std::vector<std::vector<int32_t>> idle_swa_global_blocks;
  std::vector<std::vector<int32_t>> idle_swa_tokens;
  int last_tree_m = 0;
  int last_tree_slot = -1;
  std::vector<int32_t> last_slots_glob;
  std::vector<int32_t> last_tree_tokens;
  uint32_t tp_epoch = 0;

  void invalidate_idle_swa(int slot_id) {
    const size_t sid = static_cast<size_t>(slot_id);
    if (sid < idle_swa_valid.size()) {
      idle_swa_valid[sid] = 0u;
      idle_swa_seq_len[sid] = 0;
      idle_swa_max_seq[sid] = 0;
      idle_swa_valid_from[sid] = 0;
      idle_swa_global_blocks[sid].clear();
      idle_swa_tokens[sid].clear();
    }
  }

  void invalidate_all_idle_swa() {
    for (int s = 0; s < num_slots; ++s) invalidate_idle_swa(s);
  }

  bool swa_window_intact(int cur_len, int max_seen, int swa_valid_from, int prefix_len) const {
    if (kv_xq_bits > 0) return false;
    if (prefix_len <= 0 || prefix_len > cur_len || prefix_len >= cfg.max_context) {
      return false;
    }
    for (int l = 0; l < spec.n_layer; ++l) {
      const auto& ls = spec.layers[l];
      if (!ls.is_sliding) continue;
      const auto& rt = rk[0].layers[static_cast<size_t>(l)];
      const int overwritten_end = std::max(swa_valid_from, max_seen - rt.swa_ring_cap);
      const int oldest_needed = std::max(0, prefix_len - ls.sliding_window + 1);
      if (overwritten_end > oldest_needed) return false;
    }
    return true;
  }

  // Dynamic Paged KV Pool (Global layers, shared across both ranks in lockstep):
  PagedKvPool kv_pool;
  int total_global_blocks = 0;
  int global_scratch_base = 0;
  int page_table_stride = 0;
  int32_t* h_page_tables_pin = nullptr;
  bool page_table_dirty = true;
  std::vector<std::pair<int32_t, int32_t>> cow_scratch;

  // Gemma-4 PLE host embedding table & LoRA flags:
  bool has_ple = false;
  uint32_t ple_table_type = 0;
  size_t ple_table_rb = 0;
  std::vector<uint8_t> h_ple_table;
  bool has_lora = false;
  int max_lora_rank = 0;

  // Post-hoc Conditional Memory Engram Adapter host state (shared across all ranks, 0 redundant CPU gather):
  std::shared_ptr<model::EngramAdapter> engram_adapter;
  bool has_engram_adapter = false;
  bool engram_step_active = false;
  int engram_concat_dim = 0;
  float engram_alpha = 0.2f;
  std::vector<float> h_engram_c_stage;
  std::vector<uint8_t> h_engram_active_stage;
  std::vector<std::vector<int32_t>> slot_tok_history;

  uint32_t embd_type = 0;
  size_t embd_rb = 0;
  std::vector<uint8_t> h_token_embd;

  std::vector<int32_t> tap_layer_ids;
  PrefillTapCallback on_prefill_tap_chunk;
  MultiSlotPrefillTapCallback on_slot_prefill_tap_chunk;
  int prefill_tap_min_pos = 0;
  std::vector<int> prefill_tap_min_pos_per_slot;

  int slot_prefill_tap_min_pos(int slot_id) const noexcept {
    if (slot_id >= 0 && static_cast<size_t>(slot_id) < prefill_tap_min_pos_per_slot.size()) {
      return prefill_tap_min_pos_per_slot[static_cast<size_t>(slot_id)];
    }
    return prefill_tap_min_pos;
  }

  bool cuda_graph_disabled = false;
  bool pf_prof_enabled = false;
  bool dec_prof_enabled = false;
  int decode_split_S = 0;  // CX_DECODE_SPLIT / VXD_DECODE_SPLIT: split-K flash-decoding split factor (>1 = enabled).
  int pf_prof_chunks = 0;
  int pf_prof_tokens = 0;
  int dec_prof_steps = 0;
  int dec_prof_last_m = 0;

  RankState rk[kMaxTpWorld];
  std::unique_ptr<DualRankExecutor> exec;

  // Exact GQA KV head slice `[kv_h0, kv_h0 + nhkv_local)` required by Rank `r`'s global Q heads
  // `[r * (n_head / world), (r + 1) * (n_head / world))` for any `world in {2, 4}` (including `n_head_kv < world`!).
  static inline void tp_kv_head_slice(int n_head, int n_head_kv, int world, int r, int& kv_h0, int& nhkv_local) {
    const int nh_l = n_head / world;
    const int gqa = std::max(1, n_head / std::max(1, n_head_kv));
    if (n_head_kv >= world && (n_head_kv % world) == 0) {
      nhkv_local = n_head_kv / world;
      kv_h0 = r * nhkv_local;
    } else {
      const int q0 = r * nh_l;
      const int q1 = q0 + nh_l - 1;
      kv_h0 = q0 / gqa;
      nhkv_local = (q1 / gqa) - kv_h0 + 1;
    }
  }

  inline int peer_global_rank(int r, int peer_idx) const {
    return (peer_idx < r) ? peer_idx : (peer_idx + 1);
  }
  inline int slot_on_peer(int sender_r, int receiver_r) const {
    return (sender_r < receiver_r) ? sender_r : (sender_r - 1);
  }

  kern::tp2::TpPeerPtrs4 build_ll_peers(int r, int slot) const {
    kern::tp2::TpPeerPtrs4 pp;
    const int n_peers = world - 1;
    if (transport == TpCommTransport::HostMailboxLl8) {
      const size_t slot_base = static_cast<size_t>(slot) * static_cast<size_t>(world);
      for (int p = 0; p < n_peers; ++p) {
        const int pr = peer_global_rank(r, p);
        pp.my_data[p] = rk[r].d_ll8_host_mapped + (slot_base + static_cast<size_t>(pr)) * ll8_slot_stride_u64;
        if (rk[r].d_torq_flag_host_mapped) {
          pp.my_flag[p] =
              rk[r].d_torq_flag_host_mapped + (slot_base + static_cast<size_t>(pr)) * comm_flag_slot_stride_u32;
        }
      }
    } else {
      const size_t data_off = static_cast<size_t>(slot) * comm_data_slot_stride_u64;
      const size_t flag_off = static_cast<size_t>(slot) * comm_flag_slot_stride_u32;
      for (int p = 0; p < n_peers; ++p) {
        const int pr = peer_global_rank(r, p);
        const int my_on_pr = slot_on_peer(r, pr);
        pp.peer_data[p] = rk[pr].d_comm_data[my_on_pr] + data_off;
        pp.my_data[p] = rk[r].d_comm_data[p] + data_off;
        if (rk[pr].d_comm_flag[my_on_pr] && rk[r].d_comm_flag[p]) {
          pp.peer_flag[p] = rk[pr].d_comm_flag[my_on_pr] + flag_off;
          pp.my_flag[p] = rk[r].d_comm_flag[p] + flag_off;
        }
      }
    }
    return pp;
  }

  GgufTpState(const ref::RawDenseWeights& rw, const plan::SplitPlan& sp, const EngineConfig& c)
      : spec(rw.spec), plan(sp), cfg(c) {
    world = static_cast<int>(cfg.devices.size());
    if (world != 2 && world != 4) {
      vx::fail("Tp2Impl: expected 2 or 4 devices in EngineConfig::tp_devices (got {})", world);
    }
    for (int r = 0; r < world; ++r) {
      for (int j = 0; j < r; ++j) {
        if (cfg.devices[static_cast<size_t>(j)] == cfg.devices[static_cast<size_t>(r)]) {
          vx::fail("Tp2Impl: duplicate device {} in tp_devices", cfg.devices[static_cast<size_t>(r)]);
        }
      }
    }
    if (spec.n_layer > 511) {
      vx::fail("Tp2Impl: n_layer={} exceeds collective sync_id limit (511)", spec.n_layer);
    }

    for (int r = 0; r < world; ++r) {
      rk[r].rank = r;
      rk[r].dev = cfg.devices[static_cast<size_t>(r)];
    }
    num_slots = std::clamp(std::max(cfg.max_slots, 1), 1, kMaxBatchSlots);
    slot_seq_len.assign(static_cast<size_t>(num_slots), 0);
    slot_max_seq_since_reset.assign(static_cast<size_t>(num_slots), 0);
    slot_swa_valid_from.assign(static_cast<size_t>(num_slots), 0);
    slot_had_mm.assign(static_cast<size_t>(num_slots), 0u);
    idle_swa_valid.assign(static_cast<size_t>(num_slots), 0u);
    idle_swa_seq_len.assign(static_cast<size_t>(num_slots), 0);
    idle_swa_max_seq.assign(static_cast<size_t>(num_slots), 0);
    idle_swa_valid_from.assign(static_cast<size_t>(num_slots), 0);
    idle_swa_global_blocks.assign(static_cast<size_t>(num_slots), {});
    idle_swa_tokens.assign(static_cast<size_t>(num_slots), {});
    slot_mu_frozen.assign(static_cast<size_t>(num_slots), 0u);
    slot_tok_history.assign(static_cast<size_t>(num_slots), {});
    prefill_tap_min_pos_per_slot.assign(static_cast<size_t>(num_slots), 0);
    for (const auto& ls : spec.layers) {
      if (ls.is_sliding) { any_sliding_layers = true; break; }
    }

    if (cfg.kv_fp4 || plan.opts.kv_fp4 || plan.opts.kv_q4_fwht) {
      vx::fail("Tp2Impl: --kv-fp4/--kv-q4 is not supported by the GGUF TP={} backend "
               "(supported on single-GPU, --pp, and FITQ TP=2); use --kv-q8, --kv-f16, or --kv-mode xq{{2,3,4}} instead",
               world);
    }
    if (cfg.kv_xq_bits != 0) {
      if (cfg.kv_xq_bits != 2 && cfg.kv_xq_bits != 3 && cfg.kv_xq_bits != 4) {
        vx::fail("Tp2Impl: --kv-mode xq{} unsupported (expected xq2, xq3, or xq4)", cfg.kv_xq_bits);
      }
      for (const auto& ls : spec.layers) {
        if (ls.head_dim != 128 && ls.head_dim != 256 && ls.head_dim != 512) {
          vx::fail("Tp2Impl: --kv-mode xq{} requires head_dim in {{128, 256, 512}} (layer {} has {})",
                   cfg.kv_xq_bits, ls.layer_idx, ls.head_dim);
        }
      }
      kv_xq_bits = cfg.kv_xq_bits;
      kv_fmt = kKvFmtXqKv2;
    } else if (cfg.kv_int8_override >= 0) {
      kv_fmt = (cfg.kv_int8_override != 0) ? kKvFmtInt8 : kKvFmtFp16;
    } else if (!cfg.exact_fp32_fitq && plan.opts.kv_fp8_or_q8) {
      kv_fmt = kKvFmtInt8;
    } else {
      kv_fmt = kKvFmtFp16;
    }
    if (kv_fmt == kKvFmtQ4Fwht) {
      for (const auto& ls : spec.layers) {
        if ((ls.head_dim % 32) != 0) {
          vx::fail("Tp2Impl: --kv-q4 (FWHT) requires head_dim divisible by 32 (layer {} has head_dim={})",
                   ls.layer_idx, ls.head_dim);
        }
      }
    }
    kv_int8 = (kv_fmt == kKvFmtInt8);

    // Initialize Dynamic Paged KV Pool for Global layers (`page_size = 16`):
    {
      const int target_pool_toks = std::max(
          cfg.max_context,
          (cfg.paged_kv_pool_tokens > 0)
              ? cfg.paged_kv_pool_tokens
              : ((plan.kv_pool_tokens > 0) ? plan.kv_pool_tokens : (cfg.max_context * num_slots)));
      total_global_blocks = (target_pool_toks + kKvPageSize - 1) / kKvPageSize;
      global_scratch_base = total_global_blocks * kKvPageSize;
      kv_pool.init(num_slots, cfg.max_context, total_global_blocks);
      page_table_stride = kv_pool.max_blocks_per_slot();
      AXD_TP2_CK(cudaSetDevice(rk[0].dev));
      const size_t pt_bytes = static_cast<size_t>(num_slots) * static_cast<size_t>(page_table_stride) * sizeof(int32_t);
      AXD_TP2_CK(cudaHostAlloc(&h_page_tables_pin, pt_bytes, cudaHostAllocPortable));
      std::memset(h_page_tables_pin, 0, pt_bytes);
      page_table_dirty = true;
    }

    has_ple = (spec.ple_dim > 0) && (rw.ple_table.ptr() != nullptr) && (rw.ple_model_proj.ptr() != nullptr && rw.ple_model_proj.nrows > 0);
    if (has_ple) {
      ple_table_type = rw.ple_table.type;
      ple_table_scale2 = rw.ple_table.scale2;
      ple_table_rb = rw.ple_table.row_bytes();
      const size_t ple_tot = static_cast<size_t>(spec.n_vocab) * ple_table_rb;
      h_ple_table.resize(ple_tot);
      std::memcpy(h_ple_table.data(), rw.ple_table.ptr(), ple_tot);
    }
    for (const auto& ad : cfg.lora_adapters) {
      for (const auto& lp : ad.pairs) {
        has_lora = true;
        max_lora_rank = std::max(max_lora_rank, std::max(1, lp.rank));
      }
    }
    if (cfg.engram_adapter) {
      if (cfg.engram_adapter->hidden_size != spec.n_embd) {
        vx::fail("Tp2Impl: Engram adapter hidden_size {} != model n_embd {}",
                 cfg.engram_adapter->hidden_size, spec.n_embd);
      }
      engram_adapter = cfg.engram_adapter;
      engram_concat_dim = engram_adapter->concat_dim;
      engram_alpha = engram_adapter->alpha;
      has_engram_adapter = !engram_adapter->layers.empty();
    }

    // Validate TP=W Full-VRAM plan & tensor uniformity/bounds BEFORE touching GPU memory.
    if (plan.attn_layers_in_vram < spec.n_layer || plan.host_pinned_dma_bytes > 0 || plan.host_avx2_ram_bytes > 0) {
      vx::fail("Tp2Impl: TP={} requires 100% Full-VRAM per GPU, but split plan requested host offload "
               "(attn_in_vram={}/{}, dma={:.2f} GiB, cpu={:.2f} GiB)",
               world, plan.attn_layers_in_vram, spec.n_layer,
               plan.host_pinned_dma_bytes / 1073741824.0,
               plan.host_avx2_ram_bytes / 1073741824.0);
    }
    if (!rw.output_head.ptr() || rw.output_head.nrows < spec.n_vocab || rw.output_head.ncols != spec.n_embd ||
        (!rw.output_head.data && rw.output_head.owned.size() < static_cast<size_t>(spec.n_vocab) * rw.output_head.row_bytes())) {
      vx::fail("Tp2Impl: output_head tensor missing or shape mismatch (nrows={} vs {}, ncols={} vs {})",
               rw.output_head.nrows, spec.n_vocab, rw.output_head.ncols, spec.n_embd);
    }
    for (int l = 0; l < spec.n_layer; ++l) {
      const auto& ls = spec.layers[l];
      const auto& lw = rw.layers[l];
      if (ls.n_head < world || (ls.n_head % world) != 0) {
        vx::fail("Tp2Impl: layer {} n_head={} must be divisible by TP={}", l, ls.n_head, world);
      }
      {
        const int nh_l = ls.n_head / world;
        const int gqa = (ls.n_head_kv > 0) ? (ls.n_head / ls.n_head_kv) : 0;
        const bool kv_even = (ls.n_head_kv >= world) && ((ls.n_head_kv % world) == 0);
        if (ls.n_head_kv < 1 || (ls.n_head % ls.n_head_kv) != 0 ||
            (!kv_even && (nh_l % gqa) != 0 && (gqa % nh_l) != 0)) {
          vx::fail("Tp2Impl: layer {} unsupported GQA KV sharding (n_head={}, n_head_kv={}, TP={})",
                   l, ls.n_head, ls.n_head_kv, world);
        }
      }
      const int q_local = (ls.n_head / world) * ls.head_dim;
      const auto ati = vx::ggml_type_info(lw.wo.type);
      const int wo_be = is_trellis128_type(lw.wo.type)
                            ? 128
                            : (vx::quant::nvfp4::is_nvfp4(static_cast<int>(lw.wo.type))
                                   ? 64
                                   : (ati ? static_cast<int>(ati->block_elems) : 32));
      if (wo_be > 0 && (q_local % wo_be) != 0) {
        vx::fail("Tp2Impl: layer {} q_local={} must be multiple of {} for {} Wo sharding (TP={})",
                 l, q_local, wo_be, vx::ggml_type_name(lw.wo.type), world);
      }
      const int ffn_unit = tp_ffn_unit(lw.ffn_gate.type, lw.ffn_down.type);
      if (ls.n_ff < world * ffn_unit || (ls.n_ff % ffn_unit) != 0) {
        vx::fail("Tp2Impl: layer {} n_ff={} must be >= {} and divisible by {} for TP={}",
                 l, ls.n_ff, world * ffn_unit, ffn_unit, world);
      }
      const uint32_t at = lw.wq.type;
      auto check_mat = [&](const char* tname, const ref::RawTensor& t, uint32_t exp_t, int exp_rows, int exp_cols) {
        const size_t exp_rb = vx::quant::row_bytes(exp_t, exp_cols);
        const size_t exp_b = static_cast<size_t>(exp_rows) * exp_rb;
        if (!t.ptr()) {
          vx::fail("Tp2Impl: layer {} missing required tensor '{}'", l, tname);
        }
        if (t.type != exp_t) {
          vx::fail("Tp2Impl: layer {} mixed quantization types are not supported in TP={} ('{}' is {} != expected {})",
                   l, world, tname, vx::ggml_type_name(t.type), vx::ggml_type_name(exp_t));
        }
        if (t.nrows != exp_rows || t.ncols != exp_cols || t.row_bytes() != exp_rb ||
            (!t.data && t.owned.size() < exp_b)) {
          vx::fail("Tp2Impl: layer {} tensor '{}' shape/size mismatch (shape={}x{} vs {}x{}, row_bytes={} vs {})",
                   l, tname, t.nrows, t.ncols, exp_rows, exp_cols, t.row_bytes(), exp_rb);
        }
      };
      check_mat("attn_q", lw.wq, at, ls.q_dim(), spec.n_embd);
      check_mat("attn_k", lw.wk, at, ls.kv_dim(), spec.n_embd);
      if (!ls.k_eq_v) {
        check_mat("attn_v", lw.wv, at, ls.kv_dim(), spec.n_embd);
      }
      if (ls.has_attn_gate && lw.wgate.ptr()) {
        check_mat("attn_gate", lw.wgate, at, ls.q_dim(), spec.n_embd);
      }
      check_mat("attn_output", lw.wo, lw.wo.type, spec.n_embd, ls.q_dim());

      const uint32_t ft = lw.ffn_gate.type;
      check_mat("ffn_gate", lw.ffn_gate, ft, ls.n_ff, spec.n_embd);
      check_mat("ffn_up", lw.ffn_up, ft, ls.n_ff, spec.n_embd);
      check_mat("ffn_down", lw.ffn_down, lw.ffn_down.type, spec.n_embd, ls.n_ff);
    }

    // Resolve effective TP link mode & activate all-pairs bidirectional P2P (`NvLinkTorq` / `PcieP2pLl8` / `HostMailboxLl8`).
    plan::TpLinkMode eff_link = cfg.tp_link_mode;
    if ((cfg.tp_link_mode == plan::TpLinkMode::Host)) {
      eff_link = plan::TpLinkMode::Host;
    }
    p2p_active = prepare_tp_p2p(cfg.devices, eff_link, &transport);
    keep_r0_full_head = cfg.tp_keep_full_head_on_rank0 || (false && !p2p_active);

    const bool force_ll_fp32 =
        kern::tp2::tp_env_flag("VXD_TP_LL16_FP32") || kern::tp2::tp_env_flag("VXD_TP_LL8_FP32");
    use_ll_f16 = (!cfg.exact_fp32_fitq) && (!force_ll_fp32);
    if (transport == TpCommTransport::HostMailboxLl8) {
      use_cta_torq = !kern::tp2::tp_env_flag("VXD_TP_HOST_LL8");
      force_host_torq_m1 = kern::tp2::tp_env_flag("VXD_TP_HOST_FORCE_TORQ");
      // For TP=2 Non-P2P Host Bulk Prefill: Zero-CPU Async Cross-DMA eliminates 100% of CPU reduction
      // & host sync stalls (identical PCIe bytes as Host-Reduce, zero double-FP16 rounding!).
      use_host_cross_dma = (world == 2) && !kern::tp2::tp_env_flag("VXD_TP_HOST_CPU_REDUCE");
      use_host_bulk_i8 = (world == 2) && kern::tp2::tp_env_flag("VXD_TP_HOST_BULK_INT8");
    } else if (transport == TpCommTransport::PcieP2pLl8) {
      use_cta_torq = !kern::tp2::tp_env_flag("VXD_TP_PCIE_LL8");
      force_pcie_torq_m1 = kern::tp2::tp_env_flag("VXD_TP_PCIE_FORCE_TORQ");
      // Hybrid mode: keep 128-bit PCIe P2P for low-latency decode (`M <= 32`) while offloading
      // bulk prefill (`M > 32`) to pinned host RAM + AVX2/F16C CPU reduction pool (0 extra VRAM).
      use_host_bulk_prefill = (world == 2) && kern::tp2::tp_env_flag("VXD_TP_HYBRID_HOST_PREFILL");
      use_hybrid_cross_dma = (world == 2) && kern::tp2::tp_env_flag("VXD_TP_HYBRID_CROSS_DMA");
      use_host_bulk_i8 = (world == 2) && kern::tp2::tp_env_flag("VXD_TP_HOST_BULK_INT8");
      if (use_host_bulk_prefill && use_hybrid_cross_dma) use_host_cross_dma = true;
    } else {
      // Zero-Fence 128-bit NVLink LL16 (`st/ld.volatile.global.v4.u32`) eliminates MEMBAR.SYS & flag RTT on sm_70!
      if (kern::tp2::tp_env_flag("VXD_TP_NVLINK_CTA_TORQ")) {
        use_nvlink_ll16 = false;
        use_cta_torq = true;
      } else if (kern::tp2::tp_env_flag("VXD_TP_NVLINK_THREAD_TORQ")) {
        use_nvlink_ll16 = false;
        use_cta_torq = false;
      } else {
        use_nvlink_ll16 = true;
        use_cta_torq = false;
      }
    }
    if (world == 4) {
      const char* rsag_env = std::getenv("VXD_TP4_RSAG");
      if (rsag_env && rsag_env[0] != '\0') {
        use_tp4_rsag = (rsag_env[0] == '1');
      } else {
        // Row-sharded 2-phase RS-AG wins across ALL TP=4 transports (+2.8% NVLink LL16, +28% PCIe PIX, +23% Host)!
        use_tp4_rsag = true;
      }
      const char* brsag_env = std::getenv("VXD_TP4_BULK_RSAG");
      if (brsag_env && brsag_env[0] != '\0') {
        use_tp4_bulk_rsag = p2p_active && (brsag_env[0] == '1');
      } else {
        // 2-Step Bulk RS-AG yields 1.80x speedup on PCIe 4-GPU PIX switch; 1-hop All-to-All wins on 150 GB/s NVLink.
        use_tp4_bulk_rsag = (transport == TpCommTransport::PcieP2pLl8);
      }
    }

    if (const char* pfe = std::getenv("VXD_PROFILE_PREFILL"); pfe && pfe[0] == '1') {
      pf_prof_enabled = true;
    }
    if (const char* dpe = std::getenv("VXD_PROFILE_DECODE"); dpe && dpe[0] == '1') {
      dec_prof_enabled = true;
      cuda_graph_disabled = true;
    }
    if (const char* dg = std::getenv("VXD_DISABLE_CUDA_GRAPH"); dg && dg[0] == '1') {
      cuda_graph_disabled = true;
    }
    decode_split_S = spec::parse_decode_split_env();
    topo_desc.world = world;
    topo_desc.sm_count = common_sm_count;
    topo_desc.min_clique_sm_count = common_sm_count;
    topo_desc.link_kind = (transport == TpCommTransport::NvLinkTorq)
                              ? multi::CommLinkKind::NvLinkMesh
                              : (p2p_active ? multi::CommLinkKind::PcieP2P : multi::CommLinkKind::HostMailbox);

    // Copy host token embedding table once (shared by both ranks).
    embd_type = rw.token_embd.type;
    embd_scale2 = rw.token_embd.scale2;
    last_shard_mass.assign(static_cast<size_t>(kMaxSpecWindow), {});
    embd_rb = rw.token_embd.row_bytes();
    const size_t embd_total = static_cast<size_t>(spec.n_vocab) * embd_rb;
    h_token_embd.resize(embd_total);
    std::memcpy(h_token_embd.data(), rw.token_embd.ptr(), embd_total);

    // Choose prefill chunk size `max_batch` from the tighter GPU's spare VRAM (respecting VXD_MAX_BATCH).
    int max_batch_cap = 4096;
    const char* mb_env = std::getenv("VXD_MAX_BATCH");
    if (!mb_env || mb_env[0] == '\0') mb_env = std::getenv("AXD_MAX_BATCH");
    if (mb_env && mb_env[0] != '\0') {
      errno = 0;
      char* endp = nullptr;
      const long v = std::strtol(mb_env, &endp, 10);
      if (errno != ERANGE && endp && endp != mb_env && *endp == '\0' && v > 0) {
        max_batch_cap = static_cast<int>(std::clamp<long>(v, 256, 4096));
      }
    }
    max_batch = std::min(kPrefillChunkSize, max_batch_cap);
    {
      const uint64_t plan_spare = (plan.usable_vram_budget > plan.total_vram_used_bytes)
                                      ? (plan.usable_vram_budget - plan.total_vram_used_bytes)
                                      : 0ull;
      uint64_t live_spare = plan_spare;
      for (int r = 0; r < world; ++r) {
        AXD_TP2_CK(cudaSetDevice(rk[r].dev));
        size_t live_free_b = 0, live_total_b = 0;
        if (cudaMemGetInfo(&live_free_b, &live_total_b) == cudaSuccess) {
          const uint64_t r_spare = (static_cast<uint64_t>(live_free_b) > plan.total_vram_used_bytes)
                                       ? (static_cast<uint64_t>(live_free_b) - plan.total_vram_used_bytes)
                                       : 0ull;
          live_spare = std::min(live_spare, r_spare);
        }
      }
      const uint64_t raw_spare = std::min(plan_spare, live_spare);
      const uint64_t extra_post_reserve =
          (cfg.reserved_vram_after_engine > plan.mmproj_vram_bytes)
              ? (cfg.reserved_vram_after_engine - plan.mmproj_vram_bytes)
              : 0ull;
      const uint64_t spare_vram = (raw_spare > extra_post_reserve) ? (raw_spare - extra_post_reserve) : 0ull;

      int pre_max_q = 0, pre_max_kv = 0, pre_max_ff = 0;
      bool pre_any_gate = false;
      for (const auto& ls : spec.layers) {
        const int ql = (ls.n_head / world) * ls.head_dim;
        int kv_h0_tmp = 0, nhkv_l = 0;
        tp_kv_head_slice(ls.n_head, ls.n_head_kv, world, 0, kv_h0_tmp, nhkv_l);
        const int kvl = nhkv_l * ls.head_dim;
        const int ffl = (((ls.n_ff / 128) + world - 1) / world) * 128;
        pre_max_q = std::max(pre_max_q, ql);
        pre_max_kv = std::max(pre_max_kv, kvl);
        pre_max_ff = std::max(pre_max_ff, ffl);
        if (ls.has_attn_gate) pre_any_gate = true;
      }
      AXD_TP2_CK(cudaSetDevice(rk[0].dev));
      const bool wmma_preview = (!cfg.exact_fp32_fitq) && cfg.allow_imma &&
                                (cfg.force_wmma_fp16 || kern::gpu::device_prefers_wmma_fp16());
      const int pre_max_k = std::max({spec.n_embd, pre_max_q, pre_max_ff});
      const int pre_max_nb128 = (pre_max_k + 127) / 128;
      uint64_t act_bytes_per_tok =
          4ull * static_cast<uint64_t>(spec.n_embd) * sizeof(float) +
          2ull * static_cast<uint64_t>(pre_max_q) * sizeof(float) +
          2ull * static_cast<uint64_t>(pre_max_kv) * sizeof(float) +
          (pre_any_gate ? (static_cast<uint64_t>(pre_max_q) * sizeof(float)) : 0ull) +
          2ull * static_cast<uint64_t>(pre_max_ff) * sizeof(float) +
          2ull * sizeof(int32_t);
      if (wmma_preview) act_bytes_per_tok += static_cast<uint64_t>(pre_max_nb128) * 128ull * sizeof(__half);
      if (is_vtq_type(embd_type) && (spec.n_embd % 128 == 0)) act_bytes_per_tok += embd_rb;
      if (spec.ple_dim > 0 && rw.ple_table.ptr() != nullptr && (rw.ple_model_proj.ptr() != nullptr && rw.ple_model_proj.nrows > 0)) {
        act_bytes_per_tok += (2ull * static_cast<uint64_t>(spec.n_layer) * static_cast<uint64_t>(spec.ple_dim) +
                              static_cast<uint64_t>(spec.ple_dim)) * sizeof(float);
      }
      if (has_lora) {
        act_bytes_per_tok += static_cast<uint64_t>(std::max(1, max_lora_rank)) * sizeof(float);
      }
      if (cfg.engram_adapter) {
        act_bytes_per_tok += static_cast<uint64_t>(cfg.engram_adapter->concat_dim) * sizeof(float) + sizeof(uint8_t);
      }
      const uint64_t tap_bytes_per_tok =
          (plan.drafter_vram_bytes > 0) ? (8ull * static_cast<uint64_t>(spec.n_embd) * sizeof(uint16_t)) : 0ull;
      const uint64_t extra_wmma_unpack =
          wmma_preview ? (static_cast<uint64_t>(pre_max_ff) * static_cast<uint64_t>(spec.n_embd) * sizeof(__half)) : 0ull;
      // `OPT-7` Tp2DeviceArena eliminates per-layer 2 MiB VMM rounding; 256 MiB cushion preserves full 4096 promotion.
      constexpr uint64_t kPromoteSafetyCushion = 256ull * 1024 * 1024;
      for (int cand : {4096, 2048, 1024}) {
        const int eff_cand = std::min({cand, max_batch_cap, std::max(kPrefillChunkSize, cfg.max_context)});
        if (eff_cand <= max_batch) continue;
        const uint64_t extra_toks = static_cast<uint64_t>(eff_cand - kPrefillChunkSize);
        uint64_t swa_extra_bytes = 0;
        for (const auto& ls : spec.layers) {
          if (!ls.is_sliding) continue;
          const int cur_alloc = compute_swa_kv_alloc_tokens(ls.sliding_window, cfg.max_context, kPrefillChunkSize, kMaxSpecWindow);
          const int new_alloc = compute_swa_kv_alloc_tokens(ls.sliding_window, cfg.max_context, eff_cand, kMaxSpecWindow);
          if (new_alloc > cur_alloc) {
            int kv_h0_tmp = 0, nhkv_l = 0;
            tp_kv_head_slice(ls.n_head, ls.n_head_kv, world, 0, kv_h0_tmp, nhkv_l);
            const int kvl = nhkv_l * ls.head_dim;
            if (kv_fmt == kKvFmtXqKv2) {
              const size_t n_sub_l = static_cast<size_t>(nhkv_l) * static_cast<size_t>(ls.head_dim / 128);
              const size_t per_tok_b =
                  n_sub_l * static_cast<size_t>(kern::gpu::xq_kv2_k_bytes_per_head(kv_xq_bits) +
                                                kern::gpu::xq_kv2_v_bytes_per_head(kv_xq_bits));
              swa_extra_bytes += static_cast<uint64_t>(new_alloc - cur_alloc) * static_cast<uint64_t>(num_slots) * per_tok_b;
            } else {
              const size_t row_b = tp2_kv_row_bytes(kvl, kv_fmt, kv_xq_bits);
              const size_t sc_b = (kv_fmt == kKvFmtFp16) ? 0ull
                                                         : (static_cast<size_t>(nhkv_l) * sizeof(__half));
              swa_extra_bytes += static_cast<uint64_t>(new_alloc - cur_alloc) * static_cast<uint64_t>(num_slots) * 2ull * (row_b + sc_b);
            }
          }
        }
        const uint64_t need =
            swa_extra_bytes + extra_toks * (act_bytes_per_tok + tap_bytes_per_tok) +
            extra_wmma_unpack + kPromoteSafetyCushion;
        if (spare_vram >= need) {
          max_batch = eff_cand;
          break;
        }
      }
    }
    const int def_host_tile = (max_batch >= 1024) ? 512 : 256;
    const int host_bulk_tile = kern::tp2::tp_env_int("VXD_TP_HOST_BULK_TILE", def_host_tile, 32, kern::tp2::kTp2BulkTileRows);
    const int p2p_bulk_tile = kern::tp2::tp_env_int("VXD_TP_P2P_BULK_TILE", 256, 64, kern::tp2::kTp2BulkTileRows);
    bulk_tile_rows = std::min(
        max_batch,
        (transport == TpCommTransport::HostMailboxLl8 || use_host_bulk_prefill) ? host_bulk_tile : p2p_bulk_tile);
    const size_t bulk_fp32_bytes = tp_bulk_flat_bytes(bulk_tile_rows, spec.n_embd, /*peer_fp16=*/false);
    const size_t bulk_fp16_bytes = tp_bulk_flat_bytes(bulk_tile_rows, spec.n_embd, /*peer_fp16=*/true);
    const size_t bulk_tx_bytes = tp_bulk_tx_alloc_bytes(bulk_tile_rows, spec.n_embd);
    bulk_buf_bytes = tp_bulk_rx_buf_bytes(bulk_tile_rows, spec.n_embd, cfg.exact_fp32_fitq);

    // Size per-slot communication rings (`NvLink-LL16/TORQ`, `PcieP2p-TORQ/LL8`, or `Host-TORQ/LL8`).
    const size_t max_ll_elems = static_cast<size_t>(kMaxSpecWindow) * static_cast<size_t>(spec.n_embd);
    const size_t nb128_ll = static_cast<size_t>((spec.n_embd + 127) / 128);
    const size_t ll16_pkts_blk = use_ll_f16 ? static_cast<size_t>(kern::tp2::kTp2Ll16Bf16PktsPerBlk128)
                                            : static_cast<size_t>(kern::tp2::kTp2Ll16Fp32PktsPerBlk128);
    const size_t ll16_u64 = static_cast<size_t>(kMaxSpecWindow) * nb128_ll * ll16_pkts_blk * 2ull;
    const size_t torq_u64 = use_ll_f16 ? ((max_ll_elems + 3ull) / 4ull) : ((max_ll_elems + 1ull) / 2ull);
    const size_t ll8_u64 = use_ll_f16 ? ((max_ll_elems + 1ull) / 2ull) : max_ll_elems;
    comm_data_slot_stride_u64 =
        (std::max({ll16_u64, ll8_u64, torq_u64}) + 31ull) & ~size_t(15);
    comm_flag_slot_stride_u32 = tp_comm_flag_slot_stride_u32(transport);
    ll8_slot_stride_u64 = (ll8_u64 + 31ull) & ~size_t(15);
    if (transport == TpCommTransport::HostMailboxLl8) {
      const size_t ll8_bytes = host_ll8_bytes();
      const size_t flag_bytes = host_flag_bytes();
      const unsigned int host_map_flags =
          cudaHostAllocMapped | cudaHostAllocPortable |
          (kern::tp2::tp_env_flag("VXD_TP_HOST_WC") ? cudaHostAllocWriteCombined : 0u);
      AXD_TP2_CK(cudaSetDevice(rk[0].dev));
      AXD_TP2_CK(cudaHostAlloc(&h_ll8_shared, ll8_bytes, host_map_flags));
      std::memset(h_ll8_shared, 0, ll8_bytes);
      AXD_TP2_CK(cudaHostAlloc(&h_torq_flag_shared, flag_bytes, host_map_flags));
      std::memset(h_torq_flag_shared, 0, flag_bytes);
    }
    if (transport == TpCommTransport::HostMailboxLl8 || use_host_bulk_prefill) {
      AXD_TP2_CK(cudaSetDevice(rk[0].dev));
      for (int b = 0; b < 2; ++b) {
        AXD_TP2_CK(cudaHostAlloc(&h_bulk_sum_pin[b], std::max(bulk_fp32_bytes, bulk_fp16_bytes) + 64,
                                 cudaHostAllocPortable));
      }
      if (!use_host_cross_dma) {
        const int hw_t = static_cast<int>(std::thread::hardware_concurrency());
        const int def_pool = std::clamp(hw_t > 0 ? (hw_t / 2) : 8, 4, 16);
        const int n_pool = kern::tp2::tp_env_int("VXD_TP_HOST_REDUCE_THREADS", def_pool, 1, 16);
        host_reduce_pool.init(n_pool, spec.n_embd);
      }
    }

    exec = std::make_unique<DualRankExecutor>(cfg.devices);

    // Parallel initialization & weight upload across all `world` GPUs!
    // Align every vocab shard boundary to 64 (divisible by TXQ=16, VXQ/FITQ=8, and 64-bit grammar bitmask words)
    // so `rs.head_vocab_off % 64 == 0` holds for every rank (eliminating 32-token bitmask shifts on TP=2/4).
    const int base_align_v = vx::ggml_is_txq(rw.output_head.type) ? 16 : 8;
    const int align_v = (base_align_v <= 64 && (64 % base_align_v) == 0) ? 64 : (base_align_v * 64);
    auto vocab_shard = [&](int r, int& out_off, int& out_rows) {
      auto bound = [&](int k) {
        if (k <= 0) return 0;
        if (k >= world) return spec.n_vocab;
        const int64_t raw = (static_cast<int64_t>(k) * static_cast<int64_t>(spec.n_vocab)) / world;
        const int aligned = static_cast<int>(((raw + (align_v - 1)) / align_v) * align_v);
        return std::min(spec.n_vocab, aligned);
      };
      out_off = bound(r);
      out_rows = std::max(0, bound(r + 1) - out_off);
      if (out_rows == 0) out_off = 0;
    };

    const int n_peers = world - 1;
    exec->run_all([&](int r) {
      auto& rs = rk[r];
      AXD_TP2_CK(cudaDeviceGetAttribute(&rs.sm_count, cudaDevAttrMultiProcessorCount, rs.dev));
      if (rs.sm_count <= 0) rs.sm_count = 80;
      AXD_TP2_CK(cudaStreamCreateWithFlags(&rs.compute_stream, cudaStreamNonBlocking));
      const int n_comm_streams = std::max(n_peers, 2);  // >= 2 so Host Full-Duplex has dedicated D2H + H2D streams!
      for (int p = 0; p < n_comm_streams; ++p) {
        AXD_TP2_CK(cudaStreamCreateWithFlags(&rs.comm_streams[p], cudaStreamNonBlocking));
      }
      AXD_TP2_CK(cudaEventCreateWithFlags(&rs.ev_embd_raw_copied, cudaEventDisableTiming));
      for (int b = 0; b < 2; ++b) {
        AXD_TP2_CK(cudaEventCreateWithFlags(&rs.ev_pack_done[b], cudaEventDisableTiming));
        AXD_TP2_CK(cudaEventCreateWithFlags(&rs.ev_reduce_done[b], cudaEventDisableTiming));
        AXD_TP2_CK(cudaEventCreateWithFlags(&rs.ev_h2d_done[b], cudaEventDisableTiming));
        AXD_TP2_CK(cudaEventCreateWithFlags(&rs.ev_rx_free[b], cudaEventDisableTiming));
        for (int p = 0; p < n_peers; ++p) {
          AXD_TP2_CK(cudaEventCreateWithFlags(&rs.ev_push_done[b][p], cudaEventDisableTiming));
          AXD_TP2_CK(cudaEventCreateWithFlags(&rs.ev_push2_done[b][p], cudaEventDisableTiming));
        }
      }
      if (pf_prof_enabled || dec_prof_enabled) {
        AXD_TP2_CK(cudaEventCreate(&rs.pf_ev0));
        AXD_TP2_CK(cudaEventCreate(&rs.pf_ev1));
      }

      rs.use_wmma_fp16 = (!cfg.exact_fp32_fitq) && cfg.allow_imma &&
                         (cfg.force_wmma_fp16 || kern::gpu::device_prefers_wmma_fp16());

      // Output norm & vocab-sharded LM head (`Rank 0` keeps full head when needed for single-GPU DFlash sharing!)
      auto note_xq_fp32_need = [&](uint32_t t, int nrows, bool is_sp) {
        if (vx::ggml_is_xq_v22(t)) rs.any_xq_v22 = true;
        if (vx::ggml_is_vxq2(t) || vx::ggml_is_atxq(t)) {
          if (!is_sp || (nrows & 7) != 0) rs.need_xq_fp32_fallback = true;
        } else if (vx::ggml_is_txq(t)) {
          if (!is_sp || (nrows & 15) != 0) rs.need_xq_fp32_fallback = true;
        }
      };
      rs.d_output_norm = upload_fp32_slice(rw.output_norm);
      rs.head_type = rw.output_head.type;
      rs.head_scale2 = rw.output_head.scale2;
      rs.head_rb = rw.output_head.row_bytes();
      vocab_shard(r, rs.head_vocab_off, rs.head_local_rows);
      rs.head_alloc_rows = (r == 0 && keep_r0_full_head) ? spec.n_vocab : rs.head_local_rows;
      if (rs.head_alloc_rows > 0) {
        rs.d_output_head = upload_fitq_sp_matrix(
            rs.head_type,
            rw.output_head.ptr() + static_cast<size_t>(rs.head_vocab_off) * rs.head_rb,
            rs.head_alloc_rows, rs.head_rb, spec.n_embd, rs.head_is_sp);
        note_xq_fp32_need(rs.head_type, rs.head_local_rows, rs.head_is_sp);
        note_xq_fp32_need(rs.head_type, rs.head_alloc_rows, rs.head_is_sp);
        if (vx::ggml_is_txq(rs.head_type) &&
            static_cast<int>(rw.output_head.row_scales.size()) >= rs.head_vocab_off + rs.head_alloc_rows) {
          rs.d_head_row_scales = upload_fp32_slice(
              rw.output_head.row_scales, static_cast<size_t>(rs.head_vocab_off),
              static_cast<size_t>(rs.head_alloc_rows));
        }
      }

      // Single-Slab Zero-VMM-Fragmentation Pre-Pass (`OPT-7`) per TP rank:
      for (int l = 0; l < spec.n_layer; ++l) {
        const auto& ls = spec.layers[l];
        const auto& lw = rw.layers[l];
        const int nh_l = ls.n_head / world;
        int kv_h0 = 0, nhkv_l = 0;
        tp_kv_head_slice(ls.n_head, ls.n_head_kv, world, r, kv_h0, nhkv_l);
        const int ql = nh_l * ls.head_dim;
        const int kvl = nhkv_l * ls.head_dim;

        auto res_f32 = [&](const std::vector<float>& v, size_t off = 0, size_t len = 0) {
          if (v.empty()) return;
          const size_t n = (len > 0) ? len : (v.size() - off);
          if (n > 0 && off + n <= v.size()) rs.w_arena.reserve(n * sizeof(float));
        };
        res_f32(lw.attn_norm);
        res_f32(lw.q_norm);
        res_f32(lw.k_norm);
        res_f32(lw.post_attn_norm);
        res_f32(lw.ffn_norm);
        res_f32(lw.post_ffn_norm);
        if (lw.has_layer_scalar) rs.w_arena.reserve(sizeof(float));
        const size_t q_off_s = static_cast<size_t>(r * ql);
        const size_t kv_off_s = static_cast<size_t>(kv_h0 * ls.head_dim);
        if (!lw.bq.empty()) res_f32(lw.bq, q_off_s, static_cast<size_t>(ql));
        if (!lw.bk.empty()) res_f32(lw.bk, kv_off_s, static_cast<size_t>(kvl));
        if (!lw.bv.empty()) res_f32(lw.bv, kv_off_s, static_cast<size_t>(kvl));

        int qkvg_r = ql + kvl;
        if (!ls.k_eq_v) qkvg_r += kvl;
        if (ls.has_attn_gate && lw.wgate.ptr()) qkvg_r += ql;
        if (qkvg_r > 0 && lw.wq.row_bytes() > 0) {
          rs.w_arena.reserve(static_cast<size_t>(qkvg_r) * lw.wq.row_bytes() + 64);
          if (vx::ggml_is_txq(lw.wq.type)) rs.w_arena.reserve(static_cast<size_t>(qkvg_r) * sizeof(float));
        }
        const size_t rb_wo_l = vx::quant::row_bytes(lw.wo.type, ql);
        if (spec.n_embd > 0 && rb_wo_l > 0) {
          rs.w_arena.reserve(static_cast<size_t>(spec.n_embd) * rb_wo_l + 64);
          if (vx::ggml_is_txq(lw.wo.type) && !lw.wo.row_scales.empty()) {
            rs.w_arena.reserve(static_cast<size_t>(spec.n_embd) * sizeof(float));
          }
        }

        const int kv_cap_l = ls.is_sliding
                                 ? compute_swa_kv_alloc_tokens(ls.sliding_window, cfg.max_context, max_batch, kMaxSpecWindow)
                                 : (global_scratch_base + kMaxSpecWindow + 8);
        const size_t total_kv_toks = ls.is_sliding
                                         ? (static_cast<size_t>(kv_cap_l) * static_cast<size_t>(num_slots))
                                         : static_cast<size_t>(kv_cap_l);
        const size_t kv_bytes = total_kv_toks * tp2_kv_row_bytes(kvl, kv_fmt, kv_xq_bits);
        rs.kv_arena.reserve(kv_bytes);
        rs.kv_arena.reserve(kv_bytes);
        if (kv_fmt == kKvFmtXqKv2) {
          const size_t n_sub_l = static_cast<size_t>(nhkv_l) * static_cast<size_t>(ls.head_dim / 128);
          rs.kv_arena.reserve(total_kv_toks * n_sub_l * 5ull * sizeof(uint32_t));
          rs.kv_arena.reserve(total_kv_toks * n_sub_l * sizeof(uint16_t));
          const size_t mu_bytes = static_cast<size_t>(num_slots) * n_sub_l * 128ull * sizeof(float);
          rs.kv_arena.reserve(mu_bytes);
          rs.kv_arena.reserve(mu_bytes);
        } else if (kv_fmt != kKvFmtFp16) {
          const size_t sc_bytes = total_kv_toks * static_cast<size_t>(nhkv_l) * sizeof(__half);
          rs.kv_arena.reserve(sc_bytes);
          rs.kv_arena.reserve(sc_bytes);
        }

        const uint32_t ft = lw.ffn_gate.type;
        const uint32_t dnt = lw.ffn_down.type;
        const int ffn_unit = tp_ffn_unit(ft, dnt);
        const int tot_blks = ls.n_ff / ffn_unit;
        const int fb0 = (r * tot_blks) / world;
        const int fb1 = ((r + 1) * tot_blks) / world;
        const int ff_l = (fb1 - fb0) * ffn_unit;
        if (ff_l > 0 && lw.ffn_gate.row_bytes() > 0) {
          rs.w_arena.reserve(static_cast<size_t>(2 * ff_l) * lw.ffn_gate.row_bytes() + 64);
          if (vx::ggml_is_txq(ft)) rs.w_arena.reserve(static_cast<size_t>(2 * ff_l) * sizeof(float));
        }
        const size_t rb_dn_l = vx::quant::row_bytes(dnt, ff_l);
        if (spec.n_embd > 0 && rb_dn_l > 0) {
          rs.w_arena.reserve(static_cast<size_t>(spec.n_embd) * rb_dn_l + 64);
          if (vx::ggml_is_txq(dnt) && !lw.ffn_down.row_scales.empty()) {
            rs.w_arena.reserve(static_cast<size_t>(spec.n_embd) * sizeof(float));
          }
        }
      }
      rs.kv_arena.alloc(/*zero_all=*/true);
      rs.w_arena.alloc(/*zero_all=*/false);

      // Shard and upload all transformer layers
      rs.layers.resize(static_cast<size_t>(spec.n_layer));
      bool any_attn_gate = false;
      for (int l = 0; l < spec.n_layer; ++l) {
        const auto& ls = spec.layers[l];
        const auto& lw = rw.layers[l];
        auto& rt = rs.layers[static_cast<size_t>(l)];

        rt.n_head_local = ls.n_head / world;
        int kv_h0 = 0;
        tp_kv_head_slice(ls.n_head, ls.n_head_kv, world, r, kv_h0, rt.n_head_kv_local);
        rt.q_local = rt.n_head_local * ls.head_dim;
        rt.kv_local = rt.n_head_kv_local * ls.head_dim;
        const int q_off = r * rt.q_local;
        const int kv_off = kv_h0 * ls.head_dim;

        rs.max_q_local = std::max(rs.max_q_local, rt.q_local);
        rs.max_n_head_local = std::max(rs.max_n_head_local, rt.n_head_local);
        rs.max_kv_local = std::max(rs.max_kv_local, rt.kv_local);
        if (ls.has_attn_gate) any_attn_gate = true;

        rt.d_attn_norm = upload_fp32_slice(lw.attn_norm, 0, 0, &rs.w_arena);
        rt.d_q_norm = upload_fp32_slice(lw.q_norm, 0, 0, &rs.w_arena);
        rt.d_k_norm = upload_fp32_slice(lw.k_norm, 0, 0, &rs.w_arena);
        rt.d_post_attn_norm = upload_fp32_slice(lw.post_attn_norm, 0, 0, &rs.w_arena);
        rt.d_ffn_norm = upload_fp32_slice(lw.ffn_norm, 0, 0, &rs.w_arena);
        rt.d_post_ffn_norm = upload_fp32_slice(lw.post_ffn_norm, 0, 0, &rs.w_arena);
        if (lw.has_layer_scalar) {
          rt.d_layer_scalar = upload_fp32_slice({lw.layer_scalar}, 0, 0, &rs.w_arena);
        }
        if (!lw.bq.empty()) rt.d_bq = upload_fp32_slice(lw.bq, static_cast<size_t>(q_off), static_cast<size_t>(rt.q_local), &rs.w_arena);
        if (!lw.bk.empty()) rt.d_bk = upload_fp32_slice(lw.bk, static_cast<size_t>(kv_off), static_cast<size_t>(rt.kv_local), &rs.w_arena);
        if (!lw.bv.empty()) rt.d_bv = upload_fp32_slice(lw.bv, static_cast<size_t>(kv_off), static_cast<size_t>(rt.kv_local), &rs.w_arena);

        rt.attn_type = lw.wq.type;
        rt.rb_qkv_in = lw.wq.row_bytes();
        {
          std::vector<std::pair<const uint8_t*, int>> qkvg_segs;
          std::vector<float> qkvg_rs;
          const bool is_txq_attn = vx::ggml_is_txq(rt.attn_type);
          int s2i = 0;
          qkvg_segs.emplace_back(lw.wq.ptr() + static_cast<size_t>(q_off) * rt.rb_qkv_in, rt.q_local);
          rt.qkvg_scale2[s2i++] = lw.wq.scale2;
          if (is_txq_attn) {
            qkvg_rs.insert(qkvg_rs.end(), lw.wq.row_scales.begin() + q_off, lw.wq.row_scales.begin() + q_off + rt.q_local);
          }
          qkvg_segs.emplace_back(lw.wk.ptr() + static_cast<size_t>(kv_off) * rt.rb_qkv_in, rt.kv_local);
          rt.qkvg_scale2[s2i++] = lw.wk.scale2;
          if (is_txq_attn) {
            qkvg_rs.insert(qkvg_rs.end(), lw.wk.row_scales.begin() + kv_off, lw.wk.row_scales.begin() + kv_off + rt.kv_local);
          }
          if (!ls.k_eq_v) {
            qkvg_segs.emplace_back(lw.wv.ptr() + static_cast<size_t>(kv_off) * rt.rb_qkv_in, rt.kv_local);
            rt.qkvg_scale2[s2i++] = lw.wv.scale2;
            if (is_txq_attn) {
              qkvg_rs.insert(qkvg_rs.end(), lw.wv.row_scales.begin() + kv_off, lw.wv.row_scales.begin() + kv_off + rt.kv_local);
            }
          }
          if (ls.has_attn_gate && lw.wgate.ptr()) {
            qkvg_segs.emplace_back(lw.wgate.ptr() + static_cast<size_t>(q_off) * rt.rb_qkv_in, rt.q_local);
            rt.qkvg_scale2[s2i++] = lw.wgate.scale2;
            if (is_txq_attn) {
              qkvg_rs.insert(qkvg_rs.end(), lw.wgate.row_scales.begin() + q_off, lw.wgate.row_scales.begin() + q_off + rt.q_local);
            }
          }
          rt.qkvg_rows_local = 0;
          for (const auto& sg : qkvg_segs) rt.qkvg_rows_local += sg.second;
          rt.d_qkvg = upload_fitq_sp_concat(rt.attn_type, qkvg_segs, rt.rb_qkv_in, spec.n_embd, rt.qkvg_is_sp, &rs.w_arena);
          note_xq_fp32_need(rt.attn_type, rt.qkvg_rows_local, rt.qkvg_is_sp);
          if (is_txq_attn && !qkvg_rs.empty()) {
            rt.d_qkvg_row_scales = upload_fp32_slice(qkvg_rs, 0, 0, &rs.w_arena);
          }
        }
        rt.wo_type = lw.wo.type;
        rt.wo_scale2 = lw.wo.scale2;

        // Row-parallel Wo column slice `[q_off, q_off + q_local)`
        const size_t full_wo_rb = lw.wo.row_bytes();
        const size_t wo_col_off_b = (q_off > 0) ? vx::quant::row_bytes(rt.wo_type, q_off) : 0;
        rt.rb_wo_local = vx::quant::row_bytes(rt.wo_type, rt.q_local);
        {
          std::vector<uint8_t> wo_tmp(static_cast<size_t>(spec.n_embd) * rt.rb_wo_local);
          copy_col_slice_tp2(rt.wo_type, lw.wo.ptr(), full_wo_rb, wo_col_off_b,
                             wo_tmp.data(), rt.rb_wo_local, spec.n_embd);
          rt.d_wo = upload_fitq_sp_matrix(rt.wo_type, wo_tmp.data(), spec.n_embd, rt.rb_wo_local, rt.q_local, rt.wo_is_sp, &rs.w_arena);
          note_xq_fp32_need(rt.wo_type, spec.n_embd, rt.wo_is_sp);
          if (vx::ggml_is_txq(rt.wo_type) && !lw.wo.row_scales.empty()) {
            rt.d_wo_row_scales = upload_fp32_slice(lw.wo.row_scales, 0, 0, &rs.w_arena);
          }
        }

        // Slice pre-zeroed `rs.kv_arena` for per-slot SWA rings + unified Paged Global KV Pool:
        rt.swa_ring_cap = ls.is_sliding
                              ? compute_swa_ring_cap_tokens(ls.sliding_window, cfg.max_context, max_batch)
                              : 0;
        rt.kv_cap_tokens = ls.is_sliding
                               ? compute_swa_kv_alloc_tokens(ls.sliding_window, cfg.max_context, max_batch, kMaxSpecWindow)
                               : (global_scratch_base + kMaxSpecWindow + 8);
        const size_t total_kv_toks = ls.is_sliding
                                         ? (static_cast<size_t>(rt.kv_cap_tokens) * static_cast<size_t>(num_slots))
                                         : static_cast<size_t>(rt.kv_cap_tokens);
        const size_t kv_bytes = total_kv_toks * tp2_kv_row_bytes(rt.kv_local, kv_fmt, kv_xq_bits);
        rt.d_k_cache = rs.kv_arena.take(kv_bytes);
        rt.d_v_cache = rs.kv_arena.take(kv_bytes);
        if (kv_fmt == kKvFmtXqKv2) {
          const size_t n_sub_l = static_cast<size_t>(rt.n_head_kv_local) * static_cast<size_t>(ls.head_dim / 128);
          rt.d_k_qjl5 = reinterpret_cast<uint32_t*>(rs.kv_arena.take(total_kv_toks * n_sub_l * 5ull * sizeof(uint32_t)));
          rt.d_v_unit = reinterpret_cast<uint16_t*>(rs.kv_arena.take(total_kv_toks * n_sub_l * sizeof(uint16_t)));
          const size_t mu_bytes = static_cast<size_t>(num_slots) * n_sub_l * 128ull * sizeof(float);
          rt.d_xq_kv_mu_k = reinterpret_cast<float*>(rs.kv_arena.take(mu_bytes));
          rt.d_xq_kv_mu_v = reinterpret_cast<float*>(rs.kv_arena.take(mu_bytes));
        } else if (kv_fmt != kKvFmtFp16) {
          const size_t sc_bytes = total_kv_toks * static_cast<size_t>(rt.n_head_kv_local) * sizeof(__half);
          rt.d_k_scale = reinterpret_cast<__half*>(rs.kv_arena.take(sc_bytes));
          rt.d_v_scale = reinterpret_cast<__half*>(rs.kv_arena.take(sc_bytes));
        }

        // Column-parallel Gate+Up & Row-parallel Down FFN sharding (`W in {2, 4}`)
        rt.ffn_type = lw.ffn_gate.type;
        rt.ffn_down_type = lw.ffn_down.type;
        rt.gate_scale2 = lw.ffn_gate.scale2;
        rt.up_scale2 = lw.ffn_up.scale2;
        rt.down_scale2 = lw.ffn_down.scale2;
        const int ffn_unit = tp_ffn_unit(rt.ffn_type, rt.ffn_down_type);
        const int tot_blks = ls.n_ff / ffn_unit;
        const int fb0 = (r * tot_blks) / world;
        const int fb1 = ((r + 1) * tot_blks) / world;
        const int ff_off = fb0 * ffn_unit;
        rt.ff_local = (fb1 - fb0) * ffn_unit;
        rs.max_ff_local = std::max(rs.max_ff_local, rt.ff_local);

        rt.rb_gu = lw.ffn_gate.row_bytes();
        const std::pair<const uint8_t*, int> gu_segs[2] = {
            {lw.ffn_gate.ptr() + static_cast<size_t>(ff_off) * rt.rb_gu, rt.ff_local},
            {lw.ffn_up.ptr() + static_cast<size_t>(ff_off) * rt.rb_gu, rt.ff_local},
        };
        rt.d_gate_up = upload_fitq_sp_concat(
            rt.ffn_type, std::span<const std::pair<const uint8_t*, int>>(gu_segs, 2),
            rt.rb_gu, spec.n_embd, rt.gu_is_sp, &rs.w_arena);
        note_xq_fp32_need(rt.ffn_type, 2 * rt.ff_local, rt.gu_is_sp);
        if (vx::ggml_is_txq(rt.ffn_type) &&
            static_cast<int>(lw.ffn_gate.row_scales.size()) >= ff_off + rt.ff_local &&
            static_cast<int>(lw.ffn_up.row_scales.size()) >= ff_off + rt.ff_local) {
          std::vector<float> gu_rs;
          gu_rs.reserve(static_cast<size_t>(2 * rt.ff_local));
          gu_rs.insert(gu_rs.end(), lw.ffn_gate.row_scales.begin() + ff_off, lw.ffn_gate.row_scales.begin() + ff_off + rt.ff_local);
          gu_rs.insert(gu_rs.end(), lw.ffn_up.row_scales.begin() + ff_off, lw.ffn_up.row_scales.begin() + ff_off + rt.ff_local);
          rt.d_gu_row_scales = upload_fp32_slice(gu_rs, 0, 0, &rs.w_arena);
        }

        const size_t full_down_rb = lw.ffn_down.row_bytes();
        const size_t dn_col_off_b = (ff_off > 0) ? vx::quant::row_bytes(rt.ffn_down_type, ff_off) : 0;
        rt.rb_down_local = vx::quant::row_bytes(rt.ffn_down_type, rt.ff_local);
        {
          std::vector<uint8_t> down_tmp(static_cast<size_t>(spec.n_embd) * rt.rb_down_local);
          copy_col_slice_tp2(rt.ffn_down_type, lw.ffn_down.ptr(), full_down_rb, dn_col_off_b,
                             down_tmp.data(), rt.rb_down_local, spec.n_embd);
          rt.d_down = upload_fitq_sp_matrix(
              rt.ffn_down_type, down_tmp.data(), spec.n_embd, rt.rb_down_local, rt.ff_local, rt.down_is_sp, &rs.w_arena);
          note_xq_fp32_need(rt.ffn_down_type, spec.n_embd, rt.down_is_sp);
          if (vx::ggml_is_txq(rt.ffn_down_type) && !lw.ffn_down.row_scales.empty()) {
            rt.d_down_row_scales = upload_fp32_slice(lw.ffn_down.row_scales, 0, 0, &rs.w_arena);
          }
        }

        // Gemma-4 PLE per-layer weights (replicated on both ranks):
        if (has_ple && lw.ple_gate.ptr() != nullptr && lw.ple_gate.nrows > 0 && lw.ple_proj.ptr() != nullptr && lw.ple_proj.nrows > 0) {
          rt.d_ple_inp_gate = upload_raw_as_fp32(lw.ple_gate);
          rt.d_ple_proj = upload_raw_as_fp32(lw.ple_proj);
          rt.d_ple_post_norm = upload_fp32_slice(lw.ple_post_norm);
        }

        // Runtime GGUF LoRA TP=2 sharded upload:
        //   - Col-parallel (`wq`, `wk`, `wv`, `wgate`, `ffn_gate`, `ffn_up`): full `A`, row-sliced `B[off..off+local)`.
        //   - Row-parallel (`wo`, `ffn_down`): col-sliced `A[:, off..off+local)`, full `B` -> exact sum via existing AllReduce!
        if (has_lora) {
          auto upload_col_par = [&](const model::LoraPair& p, int out_off, int local_out,
                                    std::vector<Tp2LoraGpuPair>& dst) {
            Tp2LoraGpuPair gp;
            gp.rank = p.rank;
            gp.in_dim = p.in_dim;
            gp.out_dim = local_out;
            gp.scale = p.scale;
            gp.d_a = upload_fp32_raw(p.a_f32.data(), p.a_f32.size());
            gp.d_b = upload_fp32_raw(p.b_f32.data() + static_cast<size_t>(out_off) * static_cast<size_t>(p.rank),
                                     static_cast<size_t>(local_out) * static_cast<size_t>(p.rank));
            dst.push_back(gp);
          };
          auto upload_row_par = [&](const model::LoraPair& p, int in_off, int local_in,
                                    std::vector<Tp2LoraGpuPair>& dst) {
            std::vector<float> a_slice(static_cast<size_t>(p.rank) * static_cast<size_t>(local_in));
            for (int rr = 0; rr < p.rank; ++rr) {
              std::memcpy(a_slice.data() + static_cast<size_t>(rr) * static_cast<size_t>(local_in),
                          p.a_f32.data() + static_cast<size_t>(rr) * static_cast<size_t>(p.in_dim) + static_cast<size_t>(in_off),
                          static_cast<size_t>(local_in) * sizeof(float));
            }
            Tp2LoraGpuPair gp;
            gp.rank = p.rank;
            gp.in_dim = local_in;
            gp.out_dim = p.out_dim;
            gp.scale = p.scale;
            gp.d_a = upload_fp32_raw(a_slice.data(), a_slice.size());
            gp.d_b = upload_fp32_raw(p.b_f32.data(), p.b_f32.size());
            dst.push_back(gp);
          };
          for (const auto& ad : cfg.lora_adapters) {
            for (const auto& p : ad.pairs) {
              if (p.layer != l) continue;
              switch (p.target) {
                case model::LoraTarget::AttnQ: upload_col_par(p, q_off, rt.q_local, rt.lora_wq); break;
                case model::LoraTarget::AttnK: upload_col_par(p, kv_off, rt.kv_local, rt.lora_wk); break;
                case model::LoraTarget::AttnV: if (!ls.k_eq_v) upload_col_par(p, kv_off, rt.kv_local, rt.lora_wv); break;
                case model::LoraTarget::AttnO: upload_row_par(p, q_off, rt.q_local, rt.lora_wo); break;
                case model::LoraTarget::FfnGate: upload_col_par(p, ff_off, rt.ff_local, rt.lora_ffn_gate); break;
                case model::LoraTarget::FfnUp: upload_col_par(p, ff_off, rt.ff_local, rt.lora_ffn_up); break;
                case model::LoraTarget::FfnDown: upload_row_par(p, ff_off, rt.ff_local, rt.lora_ffn_down); break;
                default: break;
              }
            }
          }
        }

        if (has_engram_adapter && engram_adapter) {
          if (const auto* ew = engram_adapter->find_layer(l)) {
            const size_t wp_bytes = ew->w_proj_fp16.size() * sizeof(uint16_t);
            AXD_TP2_CK(cudaMalloc(&rt.d_engram_wproj_f16, wp_bytes));
            AXD_TP2_CK(cudaMemcpy(rt.d_engram_wproj_f16, ew->w_proj_fp16.data(), wp_bytes, cudaMemcpyHostToDevice));
            rt.d_engram_wm = upload_fp32_slice(ew->w_m_f32);
            rt.d_engram_wu = upload_fp32_slice(ew->w_u_f32);
            rt.has_engram_adapter = true;
          }
        }
      }
      if (rs.kv_arena.cursor != rs.kv_arena.total || rs.w_arena.cursor != rs.w_arena.total) {
        vx::fail("Tp2DenseEngine: rank {} DeviceArena size mismatch (kv {}/{}, w {}/{})",
                 r, rs.kv_arena.cursor, rs.kv_arena.total, rs.w_arena.cursor, rs.w_arena.total);
      }

      // Per-layer KV commit descriptors & SWA tree scratch slots
      {
        std::vector<Tp2LayerKvCommitDesc> h_kvd(static_cast<size_t>(spec.n_layer));
        std::vector<int32_t> h_tree_swa(static_cast<size_t>(spec.n_layer) * kMaxSpecWindow, 0);
        for (int l = 0; l < spec.n_layer; ++l) {
          const auto& rt = rs.layers[static_cast<size_t>(l)];
          h_kvd[static_cast<size_t>(l)].d_k = rt.d_k_cache;
          h_kvd[static_cast<size_t>(l)].d_v = rt.d_v_cache;
          h_kvd[static_cast<size_t>(l)].d_ks = rt.d_k_scale;
          h_kvd[static_cast<size_t>(l)].d_vs = rt.d_v_scale;
          h_kvd[static_cast<size_t>(l)].d_k_qjl5 = rt.d_k_qjl5;
          h_kvd[static_cast<size_t>(l)].d_v_unit = rt.d_v_unit;
          h_kvd[static_cast<size_t>(l)].kv_dim = rt.kv_local;
          h_kvd[static_cast<size_t>(l)].n_head_kv =
              (kv_xq_bits > 0) ? (rt.n_head_kv_local * (spec.layers[l].head_dim / 128))
                               : rt.n_head_kv_local;
          h_kvd[static_cast<size_t>(l)].swa_ring_cap = rt.swa_ring_cap;
          h_kvd[static_cast<size_t>(l)].kv_cap_tokens = rt.kv_cap_tokens;
          h_kvd[static_cast<size_t>(l)].is_sliding = spec.layers[l].is_sliding ? 1 : 0;
          h_kvd[static_cast<size_t>(l)].xq_code_bytes =
              (kv_xq_bits > 0) ? kern::gpu::xq_kv2_code_bytes_128(kv_xq_bits) : 0;
          if (spec.layers[l].is_sliding) {
            for (int m = 0; m < kMaxSpecWindow; ++m) {
              h_tree_swa[static_cast<size_t>(l) * kMaxSpecWindow + static_cast<size_t>(m)] = rt.swa_ring_cap + m;
            }
          }
        }
        AXD_TP2_CK(cudaMalloc(&rs.d_kv_commit_descs, h_kvd.size() * sizeof(Tp2LayerKvCommitDesc)));
        AXD_TP2_CK(cudaMemcpy(rs.d_kv_commit_descs, h_kvd.data(),
                              h_kvd.size() * sizeof(Tp2LayerKvCommitDesc), cudaMemcpyHostToDevice));
        AXD_TP2_CK(cudaMalloc(&rs.d_all_tree_slots_swa, h_tree_swa.size() * sizeof(int32_t)));
        AXD_TP2_CK(cudaMemcpy(rs.d_all_tree_slots_swa, h_tree_swa.data(),
                              h_tree_swa.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        for (int l = 0; l < spec.n_layer; ++l) {
          if (spec.layers[l].is_sliding) {
            rs.layers[static_cast<size_t>(l)].d_tree_slots_swa =
                rs.d_all_tree_slots_swa + static_cast<size_t>(l) * kMaxSpecWindow;
          }
        }
      }

      // Activation workspace
      const size_t mb = static_cast<size_t>(max_batch);
      const int max_k_dim = std::max({spec.n_embd, rs.max_q_local, rs.max_ff_local});
      AXD_TP2_CK(cudaMalloc(&rs.d_x, mb * spec.n_embd * sizeof(float)));
      AXD_TP2_CK(cudaMalloc(&rs.d_x_norm, mb * spec.n_embd * sizeof(float)));
      rs.q_attn_slab_bytes = 2ull * mb * rs.max_q_local * sizeof(float);
      AXD_TP2_CK(cudaMalloc(&rs.d_q, rs.q_attn_slab_bytes));
      rs.d_attn_out = rs.d_q + mb * rs.max_q_local;
      AXD_TP2_CK(cudaMalloc(&rs.d_k_raw, mb * rs.max_kv_local * sizeof(float)));
      AXD_TP2_CK(cudaMalloc(&rs.d_v_raw, mb * rs.max_kv_local * sizeof(float)));
      if (kv_xq_bits > 0) {
        AXD_TP2_CK(cudaMalloc(&rs.d_kv_f16_k_tmp, mb * rs.max_kv_local * sizeof(__half)));
        AXD_TP2_CK(cudaMalloc(&rs.d_kv_f16_v_tmp, mb * rs.max_kv_local * sizeof(__half)));
        std::vector<int32_t> lin(mb);
        for (size_t i = 0; i < mb; ++i) lin[i] = static_cast<int32_t>(i);
        AXD_TP2_CK(cudaMalloc(&rs.d_seq_linear_slots, mb * sizeof(int32_t)));
        AXD_TP2_CK(cudaMemcpy(rs.d_seq_linear_slots, lin.data(), mb * sizeof(int32_t), cudaMemcpyHostToDevice));
      }
      if (any_attn_gate) {
        AXD_TP2_CK(cudaMalloc(&rs.d_attn_gate, mb * rs.max_q_local * sizeof(float)));
      }
      if (decode_split_S > 1 && rs.max_n_head_local > 0 && rs.max_q_local > 0) {
        const size_t split_m_max = static_cast<size_t>(kMaxSpecWindow);
        AXD_TP2_CK(cudaMalloc(&rs.d_split_val, static_cast<size_t>(decode_split_S) * split_m_max *
                                                   static_cast<size_t>(rs.max_q_local) * sizeof(float)));
        AXD_TP2_CK(cudaMalloc(&rs.d_split_meta, static_cast<size_t>(decode_split_S) * split_m_max *
                                                    static_cast<size_t>(rs.max_n_head_local) * 2u * sizeof(float)));
      }
      // Pre-allocate FlashSpecScratch before any CUDA Graph capture so sm_70/sm_86 Split-KV stays active in graphs.
      (void)kern::gpu::get_flash_spec_scratch(rs.compute_stream);
      AXD_TP2_CK(cudaMalloc(&rs.d_proj_tmp, mb * spec.n_embd * sizeof(float)));
      rs.gate_up_slab_bytes = 2ull * mb * rs.max_ff_local * sizeof(float);
      AXD_TP2_CK(cudaMalloc(&rs.d_gate_buf, rs.gate_up_slab_bytes));
      rs.d_up_buf = rs.d_gate_buf + mb * rs.max_ff_local;
      rs.d_h_buf = rs.d_gate_buf;
      AXD_TP2_CK(cudaMalloc(&rs.d_ffn_accum, mb * spec.n_embd * sizeof(float)));

      const int logit_cols = std::max(1, rs.head_local_rows);
      AXD_TP2_CK(cudaMalloc(&rs.d_logits, static_cast<size_t>(kMaxSpecWindow) * logit_cols * sizeof(float)));
      AXD_TP2_CK(rs.gpu_sampler.init());
      AXD_TP2_CK(cudaMalloc(&rs.d_argmax, static_cast<size_t>(kMaxSpecWindow) * sizeof(int32_t)));
      AXD_TP2_CK(cudaMalloc(&rs.d_argmax_val, static_cast<size_t>(kMaxSpecWindow) * sizeof(float)));
      AXD_TP2_CK(cudaMalloc(&rs.d_argmax_pval,
                            static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kFastArgmaxChunks * sizeof(float)));
      AXD_TP2_CK(cudaMalloc(&rs.d_argmax_pidx,
                            static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kFastArgmaxChunks * sizeof(int32_t)));
      AXD_TP2_CK(cudaMalloc(&rs.d_top20_s1_val,
                            static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(float)));
      AXD_TP2_CK(cudaMalloc(&rs.d_top20_s1_idx,
                            static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20Chunks * kern::gpu::kTopK20 * sizeof(int32_t)));
      AXD_TP2_CK(cudaMalloc(&rs.d_top20_val, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(float)));
      AXD_TP2_CK(cudaMalloc(&rs.d_top20_idx, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(int32_t)));
      AXD_TP2_CK(cudaMalloc(&rs.d_positions, mb * sizeof(int32_t)));
      AXD_TP2_CK(cudaMalloc(&rs.d_slots_glob, mb * sizeof(int32_t)));
      AXD_TP2_CK(cudaMalloc(&rs.d_tree_mask, static_cast<size_t>(kMaxSpecWindow) * sizeof(uint32_t)));
      AXD_TP2_CK(cudaMalloc(&rs.d_batch_slot_ids, static_cast<size_t>(kMaxBatchSlots) * sizeof(int32_t)));
      if (spec.family == model::Family::Gemma4) {
        AXD_TP2_CK(cudaMalloc(&rs.d_vision_block_id, mb * sizeof(int32_t)));
        rs.h_vision_block_id.assign(mb, -1);
      }
      {
        const size_t pt_bytes = static_cast<size_t>(num_slots) * static_cast<size_t>(page_table_stride) * sizeof(int32_t);
        AXD_TP2_CK(cudaMalloc(&rs.d_page_tables, pt_bytes));
        AXD_TP2_CK(cudaMemset(rs.d_page_tables, 0, pt_bytes));
      }
      if (has_ple) {
        rs.d_ple_model_proj = upload_raw_as_fp32(rw.ple_model_proj);
        rs.d_ple_proj_norm = upload_fp32_slice(rw.ple_proj_norm);
        const size_t ple_row = static_cast<size_t>(spec.n_layer) * static_cast<size_t>(spec.ple_dim);
        AXD_TP2_CK(cudaMalloc(&rs.d_ple_tok, mb * ple_row * sizeof(float)));
        AXD_TP2_CK(cudaMalloc(&rs.d_ple_all, mb * ple_row * sizeof(float)));
        AXD_TP2_CK(cudaMalloc(&rs.d_ple_gate, mb * static_cast<size_t>(spec.ple_dim) * sizeof(float)));
        AXD_TP2_CK(cudaMallocHost(&rs.h_ple_tok_pin, static_cast<size_t>(kMaxSpecWindow) * ple_row * sizeof(float)));
        rs.h_ple_tok_stage.resize(mb * ple_row);
      }
      if (has_lora) {
        AXD_TP2_CK(cudaMalloc(&rs.d_lora_tmp, mb * static_cast<size_t>(max_lora_rank) * sizeof(float)));
      }
      if (has_engram_adapter && engram_concat_dim > 0) {
        AXD_TP2_CK(cudaMalloc(&rs.d_engram_c, mb * static_cast<size_t>(engram_concat_dim) * sizeof(float)));
        AXD_TP2_CK(cudaMalloc(&rs.d_engram_active, mb * sizeof(uint8_t)));
        if (r == 0) {
          h_engram_c_stage.resize(mb * static_cast<size_t>(engram_concat_dim));
          h_engram_active_stage.resize(mb);
        }
      }

      // Multi-GPU collective inboxes, deterministic row barriers (used by ALL 3 fused transports!),
      // and double-buffered bulk prefill staging buffers.
      {
        const size_t bar_bytes = row_bar_bytes();
        AXD_TP2_CK(cudaMalloc(&rs.d_row_bars, bar_bytes));
        AXD_TP2_CK(cudaMemset(rs.d_row_bars, 0, bar_bytes));
      }
      if (transport != TpCommTransport::HostMailboxLl8) {
        const size_t data_bytes = comm_data_bytes();
        const size_t flag_bytes = comm_flag_bytes();
        for (int p = 0; p < n_peers; ++p) {
          AXD_TP2_CK(cudaMalloc(&rs.d_comm_data[p], data_bytes));
          AXD_TP2_CK(cudaMemset(rs.d_comm_data[p], 0, data_bytes));
          AXD_TP2_CK(cudaMalloc(&rs.d_comm_flag[p], flag_bytes));
          AXD_TP2_CK(cudaMemset(rs.d_comm_flag[p], 0, flag_bytes));
        }
      } else {
        AXD_TP2_CK(cudaHostGetDevicePointer(&rs.d_ll8_host_mapped, h_ll8_shared, 0));
        AXD_TP2_CK(cudaHostGetDevicePointer(&rs.d_torq_flag_host_mapped, h_torq_flag_shared, 0));
      }
      for (int b = 0; b < 2; ++b) {
        AXD_TP2_CK(cudaMalloc(&rs.d_bulk_tx[b], bulk_tx_bytes));
        const int rx_cnt = (transport == TpCommTransport::HostMailboxLl8) ? 1 : n_peers;
        for (int p = 0; p < rx_cnt; ++p) {
          AXD_TP2_CK(cudaMalloc(&rs.d_bulk_rx[b][p], bulk_buf_bytes + 64));
        }
      }
      if (transport == TpCommTransport::HostMailboxLl8 || use_host_bulk_prefill) {
        for (int b = 0; b < 2; ++b) {
          AXD_TP2_CK(cudaMallocHost(&rs.h_bulk_tx_pin[b], std::max(bulk_fp32_bytes, bulk_fp16_bytes) + 64));
        }
        rs.h_bulk_row_tmp.resize(static_cast<size_t>(spec.n_embd));
      }
      AXD_TP2_CK(cudaMalloc(&rs.d_timeout_flag, sizeof(uint32_t)));
      AXD_TP2_CK(cudaMemset(rs.d_timeout_flag, 0, sizeof(uint32_t)));
      AXD_TP2_CK(cudaMallocHost(&rs.h_timeout_pin, sizeof(uint32_t)));
      *rs.h_timeout_pin = 0u;

      const int max_nb128 = (max_k_dim + 127) / 128;
      if (!(rs.use_wmma_fp16 && !cfg.exact_fp32_fitq && !rs.any_xq_v22)) {
        AXD_TP2_CK(cudaMalloc(&rs.d_xq, mb * max_nb128 * sizeof(kern::gpu::FitqAct128)));
      }
      if (cfg.exact_fp32_fitq || rs.need_xq_fp32_fallback) {
        AXD_TP2_CK(cudaMalloc(&rs.d_x_rot, mb * max_nb128 * 128 * sizeof(float)));
        AXD_TP2_CK(cudaMalloc(&rs.d_x_sum, mb * max_nb128 * sizeof(float)));
      }
      if (rs.use_wmma_fp16) {
        AXD_TP2_CK(cudaMalloc(&rs.d_x_rot_f16, mb * max_nb128 * 128 * sizeof(__half)));
        if (rs.max_ff_local > 0) {
          size_t free_b = 0, total_b = 0;
          if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const uint64_t post_init_reserve =
                (r == 0) ? (plan.drafter_vram_bytes + std::max(plan.mmproj_vram_bytes, cfg.reserved_vram_after_engine)) : 0ull;
            const uint64_t avail_after = (static_cast<uint64_t>(free_b) > post_init_reserve)
                                             ? (static_cast<uint64_t>(free_b) - post_init_reserve)
                                             : 0ull;
            // Prefer 2x max_ff_local scratch (~254 MiB) when ample VRAM is free so Gate+Up runs in 2 strips
            // and Down runs in 1 single cuBLAS HMMA.884 GEMM during Prefill!
            const size_t full_2x = 2ull * static_cast<size_t>(rs.max_ff_local) * spec.n_embd * sizeof(__half);
            const size_t full_1x = static_cast<size_t>(rs.max_ff_local) * spec.n_embd * sizeof(__half);
            const size_t cap_b = (max_batch >= 1024 && avail_after > static_cast<uint64_t>(full_2x) + (256ull << 20))
                                     ? full_2x
                                     : ((max_batch >= 1024) ? full_1x : std::min<size_t>(full_1x, 160ull << 20));
            constexpr uint64_t kHeadroom = 64ull << 20;
            const size_t min_scratch = std::min<size_t>(cap_b, 32ull << 20);
            if (min_scratch > 0 && avail_after > kHeadroom + min_scratch) {
              const uint64_t avail_net = avail_after - kHeadroom;
              const uint64_t max_safe =
                  (avail_net >= (16ull << 20)) ? (avail_net & ~((16ull << 20) - 1ull)) : avail_net;
              size_t try_b = std::min<size_t>(cap_b, static_cast<size_t>(max_safe));
              while (try_b >= min_scratch) {
                if (cudaMalloc(&rs.d_w_full_f16, try_b) == cudaSuccess) {
                  rs.w_full_f16_bytes = try_b;
                  break;
                }
                (void)cudaGetLastError();
                rs.d_w_full_f16 = nullptr;
                rs.w_full_f16_bytes = 0;
                const size_t next_b = (try_b >= (32ull << 20)) ? ((try_b / 2) & ~((16ull << 20) - 1ull)) : 0;
                if (next_b >= try_b) break;
                try_b = next_b;
              }
            }
          }
        }
      }

      rs.h_embd_stage.resize(mb * spec.n_embd);
      AXD_TP2_CK(cudaMallocHost(&rs.h_embd_stage_pin, static_cast<size_t>(kMaxSpecWindow) * spec.n_embd * sizeof(float)));
      AXD_TP2_CK(cudaMallocHost(&rs.h_argmax_pin, static_cast<size_t>(kMaxSpecWindow) * sizeof(int32_t)));
      AXD_TP2_CK(cudaMallocHost(&rs.h_argmax_val_pin, static_cast<size_t>(kMaxSpecWindow) * sizeof(float)));
      AXD_TP2_CK(cudaMallocHost(&rs.h_top20_val_pin, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(float)));
      AXD_TP2_CK(cudaMallocHost(&rs.h_top20_idx_pin, static_cast<size_t>(kMaxSpecWindow) * kern::gpu::kTopK20 * sizeof(int32_t)));
      if (rs.head_local_rows > 0) {
        AXD_TP2_CK(cudaMallocHost(&rs.h_logits_pin,
                                  static_cast<size_t>(kMaxSpecWindow) * rs.head_local_rows * sizeof(float)));
      }
      AXD_TP2_CK(cudaMallocHost(&rs.h_step_meta_pin, sizeof(Tp2StepMeta)));
      AXD_TP2_CK(cudaMalloc(&rs.d_step_meta, sizeof(Tp2StepMeta)));
      if (is_vtq_type(embd_type) && (spec.n_embd % 128 == 0) && embd_rb > 0) {
        const size_t raw_stage_b = mb * embd_rb;
        AXD_TP2_CK(cudaMallocHost(&rs.h_embd_raw_pin, raw_stage_b));
        AXD_TP2_CK(cudaMalloc(&rs.d_embd_raw_stage, raw_stage_b + 64));
      }
#if defined(CX_ARCH_PACK_HOPPER)
      vx::arch::hopper::prealloc_hopper_fa3_splitkv_scratch(rs.dev, rs.compute_stream);
#endif
    });

    common_sm_count = rk[0].sm_count;
    for (int r = 1; r < world; ++r) common_sm_count = std::min(common_sm_count, rk[r].sm_count);
    common_sm_count = std::max(1, common_sm_count);

    cudaDeviceProp p0{};
    (void)cudaGetDeviceProperties(&p0, rk[0].dev);
    std::string dev_list, head_list;
    for (int r = 0; r < world; ++r) {
      if (r > 0) { dev_list += ","; head_list += ", "; }
      dev_list += std::to_string(rk[r].dev);
      head_list += std::to_string(rk[r].head_local_rows);
    }
    const char* kv_str = (kv_fmt == kKvFmtXqKv2)
                             ? ((kv_xq_bits == 2) ? "XQ-KV2" : ((kv_xq_bits == 3) ? "XQ-KV3" : "XQ-KV4"))
                             : ((kv_fmt == kKvFmtQ4Fwht) ? "Q4-FWHT" : (kv_int8 ? "INT8" : "FP16"));
    std::printf("[TP=%d] devs=[%s] (%s) | link=%s | max_batch=%d (tile=%d%s) | slots=%d | kv=%s (paged pool=%d tok) | head_shard=[%s]%s%s%s\n",
                world, dev_list.c_str(), p0.name,
                tp_transport_label(transport, use_ll_f16, use_cta_torq, use_nvlink_ll16),
                max_batch, bulk_tile_rows,
                (transport == TpCommTransport::HostMailboxLl8)
                    ? (use_host_cross_dma ? (use_host_bulk_i8 ? ",cross-dma+i8" : ",cross-dma") : ",cpu-pool")
                    : (use_host_bulk_prefill
                           ? (use_hybrid_cross_dma ? (use_host_bulk_i8 ? ",hybrid-cross-dma+i8" : ",hybrid-cross-dma")
                                                   : ",hybrid-host-cpu-pool")
                           : ""),
                num_slots, kv_str, total_global_blocks * kKvPageSize,
                head_list.c_str(),
                keep_r0_full_head ? " (rank0 full head for DFlash)" : "",
                has_ple ? " | PLE" : "",
                has_lora ? " | LoRA" : "");
  }

  void clear_decode_graphs() {
    exec->run_all([&](int r) {
      for (auto& g : rk[r].decode_graphs) {
        if (g.exec) (void)cudaGraphExecDestroy(g.exec);
      }
      rk[r].decode_graphs.clear();
    });
  }

  ~GgufTpState() {
    if (dec_prof_enabled && dec_prof_steps > 0) {
      const char* names[17] = {
          "Embed", "AttnNorm+Rot", "QKV+Gate_Lin", "QKVPrep+KVWr",
          "FlashAttn_SWA", "FlashAttn_Glob", "AttnGate+Rot", "Wo_Lin",
          "TP_AR_Attn", "PostNorm+Res", "FFNNorm+Rot", "GateUp_Lin",
          "SwiGLU+Rot", "Down_Lin", "TP_AR_FFN", "LMHead_Lin", "Argmax/Top20"};
      double sum_ms = 0.0;
      for (int i = 0; i < 17; ++i) sum_ms += rk[0].dec_prof_ms[i];
      std::fprintf(stderr, "[TP%d-DEC-PROF] steps=%d last_M=%d rank0_avg=%.3f ms/step (sum=%.1f ms):\n",
                   world, dec_prof_steps, dec_prof_last_m, sum_ms / dec_prof_steps, sum_ms);
      for (int i = 0; i < 17; ++i) {
        std::fprintf(stderr, "  %-15s %7.3f ms/step (%5.1f%%)\n", names[i],
                     rk[0].dec_prof_ms[i] / dec_prof_steps,
                     sum_ms > 0.0 ? (100.0 * rk[0].dec_prof_ms[i] / sum_ms) : 0.0);
      }
    }

    if (exec) {
      clear_decode_graphs();
      exec->run_all([&](int r) {
        auto& rs = rk[r];
        if (rs.compute_stream) (void)cudaStreamSynchronize(rs.compute_stream);
        for (int p = 0; p < kern::tp2::kMaxTpPeers; ++p) {
          if (rs.comm_streams[p]) (void)cudaStreamSynchronize(rs.comm_streams[p]);
        }
        auto cf = [](void* p) { if (p) (void)cudaFree(p); };
        auto chf = [](void* p) { if (p) (void)cudaFreeHost(p); };
        for (auto& rt : rs.layers) {
          cf(rt.d_ple_inp_gate); cf(rt.d_ple_proj); cf(rt.d_ple_post_norm);
          cf(rt.d_engram_wproj_f16); cf(rt.d_engram_wm); cf(rt.d_engram_wu);
          auto free_lora = [&](std::vector<Tp2LoraGpuPair>& vec) {
            for (auto& gp : vec) { cf(gp.d_a); cf(gp.d_b); }
          };
          free_lora(rt.lora_wq); free_lora(rt.lora_wk); free_lora(rt.lora_wv);
          free_lora(rt.lora_wgate); free_lora(rt.lora_wo);
          free_lora(rt.lora_ffn_gate); free_lora(rt.lora_ffn_up); free_lora(rt.lora_ffn_down);
        }
        rs.kv_arena.free_all();
        rs.w_arena.free_all();
        cf(rs.d_output_norm); cf(rs.d_output_head); cf(rs.d_head_row_scales);
        cf(rs.d_kv_commit_descs); cf(rs.d_all_tree_slots_swa);
        cf(rs.d_x); cf(rs.d_x_norm); cf(rs.d_q); cf(rs.d_k_raw); cf(rs.d_v_raw);
        cf(rs.d_kv_f16_k_tmp); cf(rs.d_kv_f16_v_tmp); cf(rs.d_seq_linear_slots); cf(rs.d_attn_gate);
        cf(rs.d_split_val); cf(rs.d_split_meta);
        cf(rs.d_proj_tmp); cf(rs.d_gate_buf); cf(rs.d_ffn_accum); cf(rs.d_logits);
        rs.gpu_sampler.free_all();
        cf(rs.d_argmax); cf(rs.d_argmax_val); cf(rs.d_argmax_pval); cf(rs.d_argmax_pidx);
        cf(rs.d_top20_s1_val); cf(rs.d_top20_s1_idx); cf(rs.d_top20_val); cf(rs.d_top20_idx);
        cf(rs.d_positions); cf(rs.d_slots_glob); cf(rs.d_tree_mask); cf(rs.d_batch_slot_ids); cf(rs.d_page_tables);
        cf(rs.d_vision_block_id); rs.h_vision_block_id.clear();
        cf(rs.d_ple_model_proj); cf(rs.d_ple_proj_norm); cf(rs.d_ple_tok); cf(rs.d_ple_all); cf(rs.d_ple_gate);
        chf(rs.h_ple_tok_pin);
        cf(rs.d_lora_tmp);
        cf(rs.d_engram_c); cf(rs.d_engram_active);
        cf(rs.d_xq); cf(rs.d_x_rot); cf(rs.d_x_sum); cf(rs.d_x_rot_f16); cf(rs.d_w_full_f16);
        for (int p = 0; p < kern::tp2::kMaxTpPeers; ++p) {
          cf(rs.d_comm_data[p]);
          cf(rs.d_comm_flag[p]);
          cf(rs.d_bulk_rx[0][p]);
          cf(rs.d_bulk_rx[1][p]);
        }
        cf(rs.d_row_bars); cf(rs.d_bulk_tx[0]); cf(rs.d_bulk_tx[1]); cf(rs.d_timeout_flag);
        cf(rs.d_tap_bf16); cf(rs.d_embd_raw_stage); cf(rs.d_step_meta);
        chf(rs.h_bulk_tx_pin[0]); chf(rs.h_bulk_tx_pin[1]);
        chf(rs.h_timeout_pin); chf(rs.h_embd_raw_pin); chf(rs.h_embd_stage_pin);
        chf(rs.h_argmax_pin); chf(rs.h_argmax_val_pin);
        chf(rs.h_top20_val_pin); chf(rs.h_top20_idx_pin); chf(rs.h_logits_pin); chf(rs.h_step_meta_pin);
        if (rs.ev_embd_raw_copied) (void)cudaEventDestroy(rs.ev_embd_raw_copied);
        for (int b = 0; b < 2; ++b) {
          if (rs.ev_pack_done[b]) (void)cudaEventDestroy(rs.ev_pack_done[b]);
          if (rs.ev_reduce_done[b]) (void)cudaEventDestroy(rs.ev_reduce_done[b]);
          if (rs.ev_h2d_done[b]) (void)cudaEventDestroy(rs.ev_h2d_done[b]);
          if (rs.ev_rx_free[b]) (void)cudaEventDestroy(rs.ev_rx_free[b]);
          for (int p = 0; p < kern::tp2::kMaxTpPeers; ++p) {
            if (rs.ev_push_done[b][p]) (void)cudaEventDestroy(rs.ev_push_done[b][p]);
            if (rs.ev_push2_done[b][p]) (void)cudaEventDestroy(rs.ev_push2_done[b][p]);
          }
        }
        if (rs.pf_ev0) (void)cudaEventDestroy(rs.pf_ev0);
        if (rs.pf_ev1) (void)cudaEventDestroy(rs.pf_ev1);
        for (int p = 0; p < kern::tp2::kMaxTpPeers; ++p) {
          if (rs.comm_streams[p]) (void)cudaStreamDestroy(rs.comm_streams[p]);
        }
        if (rs.compute_stream) {
#if defined(CX_ARCH_PACK_HOPPER)
          vx::arch::hopper::release_hopper_fa3_splitkv_scratch(rs.dev, rs.compute_stream);
#endif
          (void)cudaStreamDestroy(rs.compute_stream);
        }
      });
      exec.reset();
    }
    if (h_page_tables_pin) {
      (void)cudaSetDevice(rk[0].dev);
      (void)cudaFreeHost(h_page_tables_pin);
      h_page_tables_pin = nullptr;
    }
    for (int b = 0; b < 2; ++b) {
      if (h_bulk_sum_pin[b]) {
        (void)cudaSetDevice(rk[0].dev);
        (void)cudaFreeHost(h_bulk_sum_pin[b]);
        h_bulk_sum_pin[b] = nullptr;
      }
    }
    if (h_torq_flag_shared) {
      (void)cudaSetDevice(rk[0].dev);
      (void)cudaFreeHost(h_torq_flag_shared);
      h_torq_flag_shared = nullptr;
    }
    if (h_ll8_shared) {
      (void)cudaSetDevice(rk[0].dev);
      (void)cudaFreeHost(h_ll8_shared);
      h_ll8_shared = nullptr;
    }
  }

  void stage_ple_tokens_h2d(int r, const int32_t* tokens, int M) {
    if (!has_ple) return;
    auto& rs = rk[r];
    const int total_ple = spec.n_layer * spec.ple_dim;
    const float tok_sc = std::sqrt(static_cast<float>(spec.ple_dim));
    const bool use_pinned = (M <= kMaxSpecWindow && rs.h_ple_tok_pin != nullptr);
    float* dst_base = use_pinned ? rs.h_ple_tok_pin : rs.h_ple_tok_stage.data();
    for (int m = 0; m < M; ++m) {
      const int32_t tid = tokens[m];
      float* dst = dst_base + static_cast<size_t>(m) * static_cast<size_t>(total_ple);
      vx::quant::dequant_row_scaled(ple_table_type, h_ple_table.data() + static_cast<size_t>(tid) * ple_table_rb,
                                    total_ple, ple_table_scale2, dst);
      for (int i = 0; i < total_ple; ++i) dst[i] *= tok_sc;
    }
    AXD_TP2_CK(cudaMemcpyAsync(rs.d_ple_tok, dst_base,
                               static_cast<size_t>(M) * static_cast<size_t>(total_ple) * sizeof(float),
                               cudaMemcpyHostToDevice, rs.compute_stream));
  }

  void apply_lora_gpu(int r, const std::vector<Tp2LoraGpuPair>& pairs,
                      const float* d_in, int ldin,
                      float* d_out, int ldout, int M) const {
    const auto& rs = rk[r];
    if (pairs.empty() || !rs.d_lora_tmp) return;
    for (const auto& gp : pairs) {
      launch_fp32_gemm_nt(rs.compute_stream, d_in, ldin, gp.d_a, gp.in_dim,
                                     rs.d_lora_tmp, gp.rank, M, gp.rank, gp.in_dim, 1.0f, /*accumulate=*/false);
      launch_fp32_gemm_nt(rs.compute_stream, rs.d_lora_tmp, gp.rank, gp.d_b, gp.rank,
                                     d_out, ldout, M, gp.out_dim, gp.rank, gp.scale, /*accumulate=*/true);
    }
  }

  void exec_cow_copies_both(const std::vector<std::pair<int32_t, int32_t>>& copies) {
    if (copies.empty()) return;
    exec->run_both([&](int r) {
      auto& rs = rk[r];
      for (int l = 0; l < spec.n_layer; ++l) {
        const auto& ls = spec.layers[l];
        if (ls.is_sliding) continue;
        const auto& rt = rs.layers[static_cast<size_t>(l)];
        const size_t row_b = tp2_kv_row_bytes(rt.kv_local, kv_fmt);
        const size_t tot_b = static_cast<size_t>(kKvPageSize) * row_b;
        const int grid = std::max(1, std::min(256, static_cast<int>((tot_b + 255) / 256)));
        for (const auto& [dst_pb, src_pb] : copies) {
          k_copy_kv_tokens_raw<<<grid, 256, 0, rs.compute_stream>>>(
              rt.d_k_cache, rt.d_v_cache, rt.d_k_scale, rt.d_v_scale,
              row_b, rt.n_head_kv_local,
              static_cast<size_t>(src_pb) << kKvPage16Shift,
              static_cast<size_t>(dst_pb) << kKvPage16Shift,
              kKvPageSize);
        }
      }
    });
  }

  void copy_swa_window_from_donor_both(int donor_slot, int dst_slot, int prefix_len, int& out_valid_from) {
    out_valid_from = 0;
    if (donor_slot == dst_slot || prefix_len <= 0 || !any_sliding_layers) return;
    int max_copy_start = 0;
    for (int l = 0; l < spec.n_layer; ++l) {
      const auto& ls = spec.layers[l];
      if (!ls.is_sliding) continue;
      max_copy_start = std::max(max_copy_start, std::max(0, prefix_len - ls.sliding_window + 1));
    }
    exec->run_both([&](int r) {
      auto& rs = rk[r];
      for (int l = 0; l < spec.n_layer; ++l) {
        const auto& ls = spec.layers[l];
        if (!ls.is_sliding) continue;
        const auto& rt = rs.layers[static_cast<size_t>(l)];
        const int copy_start = std::max(0, prefix_len - ls.sliding_window + 1);
        const int count = prefix_len - copy_start;
        if (count <= 0) continue;
        const size_t row_b = tp2_kv_row_bytes(rt.kv_local, kv_fmt);
        const size_t donor_base = static_cast<size_t>(donor_slot) * static_cast<size_t>(rt.kv_cap_tokens);
        const size_t dst_base = static_cast<size_t>(dst_slot) * static_cast<size_t>(rt.kv_cap_tokens);
        const int r0 = copy_start % rt.swa_ring_cap;
        const int n1 = std::min(count, rt.swa_ring_cap - r0);
        const int n2 = count - n1;
        auto launch_copy = [&](int ring_off, int n_tok) {
          if (n_tok <= 0) return;
          const size_t tot_b = static_cast<size_t>(n_tok) * row_b;
          const int grid = std::max(1, std::min(512, static_cast<int>((tot_b + 255) / 256)));
          k_copy_kv_tokens_raw<<<grid, 256, 0, rs.compute_stream>>>(
              rt.d_k_cache, rt.d_v_cache, rt.d_k_scale, rt.d_v_scale,
              row_b, rt.n_head_kv_local,
              donor_base + static_cast<size_t>(ring_off),
              dst_base + static_cast<size_t>(ring_off),
              n_tok);
        };
        launch_copy(r0, n1);
        if (n2 > 0) launch_copy(0, n2);
      }
    });
    out_valid_from = max_copy_start;
  }

  bool can_gpu_dequant_vtq_embd(int r) const {
    return is_vtq_type(embd_type) && (spec.n_embd % 128 == 0) &&
           rk[r].h_embd_raw_pin != nullptr && rk[r].d_embd_raw_stage != nullptr;
  }

  void stage_embeddings_h2d_only(int r, const int32_t* tokens, int M, bool& out_gpu_vtq_deq) {
    auto& rs = rk[r];
    out_gpu_vtq_deq = can_gpu_dequant_vtq_embd(r);
    if (out_gpu_vtq_deq) {
      if (rs.embd_raw_copy_pending) {
        AXD_TP2_CK(cudaEventSynchronize(rs.ev_embd_raw_copied));
        rs.embd_raw_copy_pending = false;
      }
      for (int m = 0; m < M; ++m) {
        const int32_t tid = tokens[m];
        if (tid < 0 || tid >= spec.n_vocab) vx::fail("Tp2Impl: token_id {} out of range [0, {})", tid, spec.n_vocab);
        std::memcpy(rs.h_embd_raw_pin + static_cast<size_t>(m) * embd_rb,
                    h_token_embd.data() + static_cast<size_t>(tid) * embd_rb,
                    embd_rb);
      }
      AXD_TP2_CK(cudaMemcpyAsync(rs.d_embd_raw_stage, rs.h_embd_raw_pin,
                                 static_cast<size_t>(M) * embd_rb,
                                 cudaMemcpyHostToDevice, rs.compute_stream));
      stage_ple_tokens_h2d(r, tokens, M);
      AXD_TP2_CK(cudaEventRecord(rs.ev_embd_raw_copied, rs.compute_stream));
      rs.embd_raw_copy_pending = true;
      return;
    }
    const bool use_pinned = (M <= kMaxSpecWindow && rs.h_embd_stage_pin != nullptr);
    if (use_pinned && rs.embd_raw_copy_pending) {
      AXD_TP2_CK(cudaEventSynchronize(rs.ev_embd_raw_copied));
      rs.embd_raw_copy_pending = false;
    }
    float* dst_base = use_pinned ? rs.h_embd_stage_pin : rs.h_embd_stage.data();
    for (int m = 0; m < M; ++m) {
      const int32_t tid = tokens[m];
      if (tid < 0 || tid >= spec.n_vocab) vx::fail("Tp2Impl: token_id {} out of range [0, {})", tid, spec.n_vocab);
      float* dst = dst_base + static_cast<size_t>(m) * spec.n_embd;
      vx::quant::dequant_row_scaled(embd_type, h_token_embd.data() + static_cast<size_t>(tid) * embd_rb,
                                    spec.n_embd, embd_scale2, dst);
      if (!spec.has_embed_norm && spec.embd_scale != 1.0f) {
        for (int i = 0; i < spec.n_embd; ++i) dst[i] *= spec.embd_scale;
      }
    }
    AXD_TP2_CK(cudaMemcpyAsync(rs.d_x, dst_base,
                               static_cast<size_t>(M) * spec.n_embd * sizeof(float),
                               cudaMemcpyHostToDevice, rs.compute_stream));
    stage_ple_tokens_h2d(r, tokens, M);
    if (use_pinned) {
      AXD_TP2_CK(cudaEventRecord(rs.ev_embd_raw_copied, rs.compute_stream));
      rs.embd_raw_copy_pending = true;
    }
  }

  void run_embedding_gpu_ops(int r, int M, bool gpu_vtq_deq) {
    auto& rs = rk[r];
    if (gpu_vtq_deq) {
      const float pre_sc = spec.has_embed_norm ? 1.0f : spec.embd_scale;
      (void)kern::vtq_gpu::launch_dequant_vtq_rows_f32(
          rs.compute_stream, embd_type, rs.d_embd_raw_stage, M, spec.n_embd, pre_sc, rs.d_x);
    }
    if (spec.has_embed_norm) {
      kern::gpu::k_rmsnorm_rows<<<M, 256, 0, rs.compute_stream>>>(
          rs.d_x, spec.n_embd, nullptr, spec.n_embd, spec.rms_eps, /*add_unit_offset=*/false,
          rs.d_x, spec.n_embd);
      if (spec.embd_scale != 1.0f) {
        const int tot = M * spec.n_embd;
        k_tp2_scale_f32_inplace<<<(tot + 255) / 256, 256, 0, rs.compute_stream>>>(rs.d_x, tot, spec.embd_scale);
      }
    }
  }

  bool skip_int8_xq(int r) const {
    return rk[r].use_wmma_fp16 && !cfg.exact_fp32_fitq && !rk[r].any_xq_v22;
  }

  void quant_fitq_act(int r, const float* d_in, int ld, int M, int K, bool vtq_r64 = false) {
    auto& rs = rk[r];
    const bool f16_rot = rs.use_wmma_fp16;
    const bool skip_i8 = skip_int8_xq(r);
    kern::gpu::launch_quantize_fitq_act(rs.compute_stream, d_in, ld, M, K,
                                        skip_i8 ? nullptr : rs.d_xq,
                                        rs.d_x_rot,
                                        rs.d_x_sum,
                                        f16_rot ? rs.d_x_rot_f16 : nullptr,
                                        vtq_r64);
  }

  void resolve_unpack_scratch(int r, bool in_ffn_phase, void*& scratch_ptr, size_t& scratch_b) const {
    const auto& rs = rk[r];
    scratch_ptr = nullptr;
    scratch_b = 0;
    if (!cfg.exact_fp32_fitq && cfg.allow_imma) {
      if (rs.d_w_full_f16 != nullptr && rs.w_full_f16_bytes > 0) {
        scratch_ptr = rs.d_w_full_f16;
        scratch_b = rs.w_full_f16_bytes;
      } else {
        scratch_ptr = in_ffn_phase ? static_cast<void*>(rs.d_q) : static_cast<void*>(rs.d_gate_buf);
        scratch_b = in_ffn_phase ? rs.q_attn_slab_bytes : rs.gate_up_slab_bytes;
      }
    }
  }

  void linear_gpu_segs(int r, uint32_t type, const uint8_t* d_w, size_t rb, int N, int K,
                       const float* d_in, int ld, int M, const kern::gpu::OutSeg4& out_segs,
                       bool accumulate, bool in_ffn_phase, bool fitq_sp) {
    auto& rs = rk[r];
    void* scratch_ptr = nullptr;
    size_t scratch_b = 0;
    resolve_unpack_scratch(r, in_ffn_phase, scratch_ptr, scratch_b);
    const bool pass_rot_f16 = rs.use_wmma_fp16 && is_trellis128_type(type);
    kern::gpu::launch_dense_linear_segs_cuda(
        rs.compute_stream, type, d_w, rb, N, K,
        d_in, ld, rs.d_xq, rs.d_x_rot, rs.d_x_sum, M, out_segs,
        accumulate, cfg.exact_fp32_fitq, cfg.allow_imma,
        pass_rot_f16 ? rs.d_x_rot_f16 : nullptr,
        cfg.force_wmma_fp16, scratch_ptr, scratch_b, fitq_sp,
        false, false, true, false, false, false,
        kv_fmt == kKvFmtFp16 || (kv_int8 && axd::spec::dflash2::volta_q4k_mmq(true)));
  }

  void linear_gpu(int r, uint32_t type, const uint8_t* d_w, size_t rb, int N, int K,
                  const float* d_in, int ld, int M, float* d_out, int ldy, bool accumulate,
                  bool in_ffn_phase = false, bool fitq_sp = false, float out_scale = 1.0f,
                  const float* row_scales = nullptr) {
    linear_gpu_segs(r, type, d_w, rb, N, K, d_in, ld, M, kern::gpu::OutSeg4::single(d_out, N, ldy, out_scale, row_scales),
                    accumulate, in_ffn_phase, fitq_sp);
  }

  void maybe_prefetch_vtq_strip0(int r, uint32_t type, const uint8_t* d_w, int N_total, int K,
                                 int first_seg_rows, bool is_qp, bool is_prefill_chunk, int M) {
    const auto& rs = rk[r];
    if (!is_prefill_chunk || !is_vtq_type(type) || !rs.use_wmma_fp16 || cfg.exact_fp32_fitq || !cfg.allow_imma) return;
    if (M < kern::gpu::vtq_unpack_min_m_for_device(is_qp)) return;
    if (rs.d_w_full_f16 == nullptr || rs.w_full_f16_bytes == 0) return;
    kern::gpu::prefetch_vtq_strip0_cuda(rs.compute_stream, type, d_w, N_total, K, first_seg_rows,
                                        rs.d_w_full_f16, rs.w_full_f16_bytes, is_qp);
  }

  // Symmetric W-GPU (`W in {2, 4}`) AllReduce called from inside `exec->run_all`:
  //   - Decode / SpecTree (`M <= kMaxSpecWindow` & `use_ll`): NVLink TORQ, PCIe P2P LL8, or Mapped Host LL8 (100% CUDA Graph safe!)
  //   - Bulk Prefill (`M > kMaxSpecWindow` or `!use_ll`): Multi-stream P2P DMA or parallel AVX2 host reduction.
  void allreduce_tp2(int r, float* d_buf, float* d_res_x_opt, int M, int sync_id, bool use_ll) {
    auto& rs = rk[r];
    const int n_peers = world - 1;
    const int total = M * spec.n_embd;
    if (use_ll) {
      const int slot = sync_id & (kern::tp2::kTp2Slots - 1);
      const auto peers = build_ll_peers(r, slot);
      const bool eff_cta_torq =
          use_cta_torq &&
          (transport == TpCommTransport::NvLinkTorq ||
           (transport == TpCommTransport::HostMailboxLl8 && (M >= 2 || force_host_torq_m1)) ||
           (transport == TpCommTransport::PcieP2pLl8 && (M >= 2 || force_pcie_torq_m1)));
      if (transport == TpCommTransport::NvLinkTorq && use_nvlink_ll16) {
        kern::tp2::launch_tpn_ll16_allreduce(
            rs.compute_stream, use_ll_f16, world, r,
            d_buf, d_res_x_opt, total, peers,
            &rs.d_step_meta->tp_epoch, sync_id, common_sm_count, rs.d_timeout_flag);
      } else if (transport == TpCommTransport::NvLinkTorq && !eff_cta_torq) {
        kern::tp2::launch_tpn_torq_allreduce(
            rs.compute_stream, use_ll_f16, world, r,
            d_buf, d_res_x_opt, total, peers,
            &rs.d_step_meta->tp_epoch, sync_id, common_sm_count, rs.d_timeout_flag);
      } else if (eff_cta_torq) {
        const bool is_host = (transport == TpCommTransport::HostMailboxLl8);
        const bool is_nvlink = (transport == TpCommTransport::NvLinkTorq);
        const size_t my_idx = static_cast<size_t>(slot) * static_cast<size_t>(world) + static_cast<size_t>(r);
        uint64_t* my_tx = is_host ? (rs.d_ll8_host_mapped + my_idx * ll8_slot_stride_u64) : nullptr;
        uint32_t* my_tx_flag = is_host ? (rs.d_torq_flag_host_mapped + my_idx * comm_flag_slot_stride_u32) : nullptr;
        kern::tp2::launch_tpn_cta_torq_allreduce(
            rs.compute_stream, use_ll_f16, is_host, world, r,
            d_buf, d_res_x_opt, total, my_tx, my_tx_flag, peers,
            &rs.d_step_meta->tp_epoch, sync_id, common_sm_count, rs.d_timeout_flag, is_nvlink);
      } else {
        const bool is_host = (transport == TpCommTransport::HostMailboxLl8);
        uint64_t* my_tx = is_host
                              ? (rs.d_ll8_host_mapped +
                                 (static_cast<size_t>(slot) * static_cast<size_t>(world) + static_cast<size_t>(r)) *
                                     ll8_slot_stride_u64)
                              : nullptr;
        kern::tp2::launch_tpn_ll8_allreduce(
            rs.compute_stream, use_ll_f16, is_host, world, r,
            d_buf, d_res_x_opt, total, my_tx, peers,
            &rs.d_step_meta->tp_epoch, sync_id, common_sm_count, rs.d_timeout_flag);
      }
      return;
    }

    const int fp32_tile_rows = std::max(
        1, std::min(bulk_tile_rows, static_cast<int>(bulk_buf_bytes / (static_cast<size_t>(spec.n_embd) * sizeof(float)))));
    if (transport == TpCommTransport::HostMailboxLl8) {
      for (int b = 0; b < 2; ++b) {
        if (rs.h2d_sum_busy[b]) {
          AXD_TP2_CK(cudaEventSynchronize(rs.ev_h2d_done[b]));
          rs.h2d_sum_busy[b] = false;
        }
      }
      exec->host_barrier(r);
      for (int row0 = 0; row0 < M; row0 += fp32_tile_rows) {
        const int n_rows = std::min(fp32_tile_rows, M - row0);
        const size_t elem_off = static_cast<size_t>(row0) * static_cast<size_t>(spec.n_embd);
        const int elems = n_rows * spec.n_embd;
        const size_t bytes = static_cast<size_t>(elems) * sizeof(float);
        AXD_TP2_CK(cudaMemcpyAsync(rs.h_bulk_tx_pin[0], d_buf + elem_off, bytes, cudaMemcpyDeviceToHost, rs.compute_stream));
        AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
        exec->host_barrier(r);

        const void* src_pins[kMaxTpWorld] = {};
        for (int sr = 0; sr < world; ++sr) src_pins[sr] = rk[sr].h_bulk_tx_pin[0];
        const int r_lo = (r * n_rows) / world;
        const int r_hi = ((r + 1) * n_rows) / world;
        host_reduce_bulk_rows_fp32(src_pins, world, spec.n_embd, r_lo, r_hi, h_bulk_sum_pin[0]);
        exec->host_barrier(r);

        if (d_res_x_opt != nullptr) {
          AXD_TP2_CK(cudaMemcpyAsync(rs.d_bulk_rx[0][0], h_bulk_sum_pin[0], bytes, cudaMemcpyHostToDevice, rs.compute_stream));
          kern::tp2::launch_tpn_vec_add_single_f32(
              rs.compute_stream, d_res_x_opt + elem_off, static_cast<const float*>(rs.d_bulk_rx[0][0]), elems);
        } else {
          AXD_TP2_CK(cudaMemcpyAsync(d_buf + elem_off, h_bulk_sum_pin[0], bytes, cudaMemcpyHostToDevice, rs.compute_stream));
        }
        AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
        exec->host_barrier(r);
      }
      return;
    }

    // P2P unfused bulk fallback: race-free multi-peer push protocol using slot 0.
    for (int row0 = 0; row0 < M; row0 += fp32_tile_rows) {
      const int n_rows = std::min(fp32_tile_rows, M - row0);
      const size_t elem_off = static_cast<size_t>(row0) * static_cast<size_t>(spec.n_embd);
      const int elems = n_rows * spec.n_embd;
      const size_t bytes = static_cast<size_t>(elems) * sizeof(float);

      AXD_TP2_CK(cudaEventRecord(rs.ev_pack_done[0], rs.compute_stream));
      for (int p = 0; p < n_peers; ++p) {
        auto& pr = rk[peer_global_rank(r, p)];
        const int my_on_pr = slot_on_peer(r, pr.rank);
        AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[p], rs.ev_pack_done[0], 0));
        if (pr.rx_busy[0]) {
          AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[p], pr.ev_rx_free[0], 0));
        }
        AXD_TP2_CK(cudaMemcpyPeerAsync(pr.d_bulk_rx[0][my_on_pr], pr.dev, d_buf + elem_off, rs.dev, bytes, rs.comm_streams[p]));
        AXD_TP2_CK(cudaEventRecord(rs.ev_push_done[0][p], rs.comm_streams[p]));
      }
      exec->host_barrier(r);

      kern::tp2::TpPeerPtrs4 peers_bulk;
      for (int p = 0; p < n_peers; ++p) {
        auto& pr = rk[peer_global_rank(r, p)];
        const int pr_stream_for_me = slot_on_peer(r, pr.rank);
        AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, pr.ev_push_done[0][pr_stream_for_me], 0));
        peers_bulk.peer_bulk[p] = rs.d_bulk_rx[0][p];
      }
      // Wait for OUR outbound peer pushes reading `d_buf + elem_off` to complete BEFORE any
      // in-place reduction write (`d_res_x_opt == nullptr`) or subsequent caller reuse of `d_buf`.
      for (int p = 0; p < n_peers; ++p) {
        AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push_done[0][p], 0));
      }
      kern::tp2::launch_tpn_vec_add_f32(
          rs.compute_stream, world, r, d_buf + elem_off, peers_bulk,
          d_res_x_opt ? (d_res_x_opt + elem_off) : nullptr, elems);
      AXD_TP2_CK(cudaEventRecord(rs.ev_rx_free[0], rs.compute_stream));
      rs.rx_busy[0] = true;
      exec->host_barrier(r);
    }
  }

  // FUSED W-GPU (`W in {2, 4}`) AllReduce + PostNorm + Residual + Optional BF16 Tap + NextRMSNorm + FWHT-128/2x64
  // across ALL 3 transports (`NvLinkTorq`, `PcieP2pLl8`, AND `HostMailboxLl8`) for both Decode/Verify & Bulk Prefill!
  bool can_fuse_allreduce(int /*r*/, int M, bool use_ll) const {
    if ((spec.n_embd % 128 != 0) || spec.n_embd > kern::tp2::kTp2MaxFusedSmemDim) return false;
    if (use_ll && M > common_sm_count) return false;
    return true;
  }

  void allreduce_fused_tp2(int r, const float* d_sub, int M, int sync_id, bool use_ll,
                           const float* post_w, float post_eps, const float* layer_scalar,
                           bool do_next_rot, const float* next_w, float next_eps, bool next_vtq_r64,
                           uint16_t* d_tap_bf16_opt = nullptr, int tap_slot = -1, int num_taps = 0) {
    auto& rs = rk[r];
    const int n_peers = world - 1;
    const int D = spec.n_embd;
    const bool need_xq = !skip_int8_xq(r);
    auto* xq_ptr = need_xq ? rs.d_xq : nullptr;
    auto* xrot_ptr = rs.d_x_rot;
    auto* xsum_ptr = rs.d_x_sum;
    auto* xf16_ptr = rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr;

    if (use_ll) {
      const int slot = sync_id & (kern::tp2::kTp2Slots - 1);
      const auto peers = build_ll_peers(r, slot);
      // Hybrid PCIe P2P / Host dispatch: 1-hop scalar-u64 LL8 wins at M==1 (zero MEMBAR.SYS + flag RTT on 10 KB),
      // while Zero-Tag CTA-TORQ dominates at M>=2 (+17% to +40% on DFlash-2!), and Row-Sharded 2-Phase RS-AG
      // cuts TP=4 wire traffic by 2.0x for M>=4!
      const bool eff_cta_torq =
          use_cta_torq &&
          (transport == TpCommTransport::NvLinkTorq ||
           (transport == TpCommTransport::HostMailboxLl8 && (M >= 2 || force_host_torq_m1)) ||
           (transport == TpCommTransport::PcieP2pLl8 && (M >= 2 || force_pcie_torq_m1)));
      if (transport == TpCommTransport::NvLinkTorq && use_nvlink_ll16) {
        if (world == 4 && use_tp4_rsag && M >= 4) {
          kern::tp2::launch_tp4_rsag_ll16_fused_norm_rot128(
              rs.compute_stream, use_ll_f16, r,
              d_sub, rs.d_x, M, D, common_sm_count, peers, rs.d_row_bars,
              &rs.d_step_meta->tp_epoch, sync_id, rs.d_timeout_flag,
              post_w, post_eps, layer_scalar,
              do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
              xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
              d_tap_bf16_opt, tap_slot, num_taps);
        } else {
          kern::tp2::launch_tpn_ll16_multi_cta_fused_norm_rot128(
              rs.compute_stream, use_ll_f16, world, r,
              d_sub, rs.d_x, M, D, common_sm_count, peers, rs.d_row_bars,
              &rs.d_step_meta->tp_epoch, sync_id, rs.d_timeout_flag,
              post_w, post_eps, layer_scalar,
              do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
              xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
              d_tap_bf16_opt, tap_slot, num_taps);
        }
      } else if (transport == TpCommTransport::NvLinkTorq && !eff_cta_torq) {
        kern::tp2::launch_tpn_torq_multi_cta_fused_norm_rot128(
            rs.compute_stream, use_ll_f16, world, r,
            d_sub, rs.d_x, M, D, common_sm_count, peers, rs.d_row_bars,
            &rs.d_step_meta->tp_epoch, sync_id, rs.d_timeout_flag,
            post_w, post_eps, layer_scalar,
            do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
            xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
            d_tap_bf16_opt, tap_slot, num_taps);
      } else if (eff_cta_torq) {
        const bool is_host = (transport == TpCommTransport::HostMailboxLl8);
        const bool is_nvlink = (transport == TpCommTransport::NvLinkTorq);
        const size_t my_idx = static_cast<size_t>(slot) * static_cast<size_t>(world) + static_cast<size_t>(r);
        uint64_t* my_tx = is_host ? (rs.d_ll8_host_mapped + my_idx * ll8_slot_stride_u64) : nullptr;
        uint32_t* my_tx_flag = is_host ? (rs.d_torq_flag_host_mapped + my_idx * comm_flag_slot_stride_u32) : nullptr;
        if (world == 4 && use_tp4_rsag && M >= 4) {
          kern::tp2::launch_tp4_rsag_cta_torq_fused_norm_rot128(
              rs.compute_stream, use_ll_f16, is_host, r,
              d_sub, rs.d_x, M, D, common_sm_count, my_tx, my_tx_flag, peers, rs.d_row_bars,
              &rs.d_step_meta->tp_epoch, sync_id, rs.d_timeout_flag,
              post_w, post_eps, layer_scalar,
              do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
              xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
              d_tap_bf16_opt, tap_slot, num_taps, is_nvlink);
        } else {
          kern::tp2::launch_tpn_cta_torq_fused_norm_rot128(
              rs.compute_stream, use_ll_f16, is_host, world, r,
              d_sub, rs.d_x, M, D, common_sm_count, my_tx, my_tx_flag, peers, rs.d_row_bars,
              &rs.d_step_meta->tp_epoch, sync_id, rs.d_timeout_flag,
              post_w, post_eps, layer_scalar,
              do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
              xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
              d_tap_bf16_opt, tap_slot, num_taps, is_nvlink);
        }
      } else {
        const bool is_host = (transport == TpCommTransport::HostMailboxLl8);
        uint64_t* my_tx = is_host
                              ? (rs.d_ll8_host_mapped +
                                 (static_cast<size_t>(slot) * static_cast<size_t>(world) + static_cast<size_t>(r)) *
                                     ll8_slot_stride_u64)
                              : nullptr;
        kern::tp2::launch_tpn_ll8_fused_norm_rot128(
            rs.compute_stream, use_ll_f16, is_host, world, r,
            d_sub, rs.d_x, M, D, common_sm_count, my_tx, peers, rs.d_row_bars,
            &rs.d_step_meta->tp_epoch, sync_id, rs.d_timeout_flag,
            post_w, post_eps, layer_scalar,
            do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
            xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
            d_tap_bf16_opt, tap_slot, num_taps);
      }
      return;
    }

    // Bulk Prefill (`M > 32`):
    const bool peer_fp16 = !cfg.exact_fp32_fitq;
    const int n_tiles = (M + bulk_tile_rows - 1) / bulk_tile_rows;

    if ((transport == TpCommTransport::HostMailboxLl8 || (use_host_bulk_prefill && use_hybrid_cross_dma)) &&
        use_host_cross_dma) {
      // TP=2 ZERO-CPU Full-Duplex Async Cross-DMA Prefill (`0` CPU reduction, `0` cudaEventSynchronize!):
      // Supports both FP16 (default) and Group-128 INT8 (`VXD_TP_HOST_BULK_INT8=1`, 1.94x less PCIe bytes!).
      const bool use_i8 = use_host_bulk_i8 && peer_fp16 && ((D & 127) == 0);
      const int pr = 1 - r;
      auto tile_copy_bytes = [&](int n_rows) -> size_t {
        if (use_i8) return static_cast<size_t>(n_rows) * (static_cast<size_t>(D) + static_cast<size_t>(D >> 7) * sizeof(float));
        if (peer_fp16) return static_cast<size_t>(n_rows) * (static_cast<size_t>(D) * sizeof(__half) + sizeof(float));
        return static_cast<size_t>(n_rows) * static_cast<size_t>(D) * sizeof(float);
      };
      auto enqueue_cross_pack_d2h = [&](int t) {
        const int pp = t & 1;
        const int row0 = t * bulk_tile_rows;
        const int n_rows = std::min(bulk_tile_rows, M - row0);
        const float* sub_tile = d_sub + static_cast<size_t>(row0) * D;
        const size_t copy_bytes = tile_copy_bytes(n_rows);
        const void* d_src = sub_tile;
        if (peer_fp16) {
          if (rs.tx_busy[pp]) {
            AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push_done[pp][0], 0));
          }
          if (use_i8) {
            int8_t* tx_i8 = static_cast<int8_t*>(rs.d_bulk_tx[pp]);
            float* tx_sc = reinterpret_cast<float*>(tx_i8 + static_cast<size_t>(n_rows) * D);
            kern::tp2::launch_tp2_pack_row_i8_g128(rs.compute_stream, sub_tile, n_rows, D, tx_i8, tx_sc);
          } else {
            __half* tx_h16 = static_cast<__half*>(rs.d_bulk_tx[pp]);
            float* tx_sc = reinterpret_cast<float*>(tx_h16 + static_cast<size_t>(n_rows) * D);
            kern::tp2::launch_tp2_pack_row_fp16(rs.compute_stream, sub_tile, n_rows, D, tx_h16, tx_sc);
          }
          d_src = rs.d_bulk_tx[pp];
        }
        AXD_TP2_CK(cudaEventRecord(rs.ev_pack_done[pp], rs.compute_stream));
        AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[0], rs.ev_pack_done[pp], 0));
        if (rk[pr].h2d_sum_busy[pp]) {
          AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[0], rk[pr].ev_h2d_done[pp], 0));
        }
        AXD_TP2_CK(cudaMemcpyAsync(rs.h_bulk_tx_pin[pp], d_src, copy_bytes, cudaMemcpyDeviceToHost, rs.comm_streams[0]));
        AXD_TP2_CK(cudaEventRecord(rs.ev_push_done[pp][0], rs.comm_streams[0]));
        rs.tx_busy[pp] = true;
      };

      enqueue_cross_pack_d2h(0);
      exec->host_barrier(r);

      for (int t = 0; t < n_tiles; ++t) {
        const int pp = t & 1;
        const int row0 = t * bulk_tile_rows;
        const int n_rows = std::min(bulk_tile_rows, M - row0);
        const size_t copy_bytes = tile_copy_bytes(n_rows);

        if (t + 1 < n_tiles) {
          enqueue_cross_pack_d2h(t + 1);
        }

        AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[1], rk[pr].ev_push_done[pp][0], 0));
        if (rs.rx_busy[pp]) {
          AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[1], rs.ev_rx_free[pp], 0));
        }
        AXD_TP2_CK(cudaMemcpyAsync(rs.d_bulk_rx[pp][0], rk[pr].h_bulk_tx_pin[pp], copy_bytes, cudaMemcpyHostToDevice,
                                   rs.comm_streams[1]));
        AXD_TP2_CK(cudaEventRecord(rs.ev_h2d_done[pp], rs.comm_streams[1]));
        rs.h2d_sum_busy[pp] = true;

        AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_h2d_done[pp], 0));
        kern::tp2::TpPeerPtrs4 peers_bulk;
        peers_bulk.peer_bulk[0] = rs.d_bulk_rx[pp][0];
        if (use_i8) {
          peers_bulk.peer_bulk_scales[0] = reinterpret_cast<const float*>(
              static_cast<const int8_t*>(rs.d_bulk_rx[pp][0]) + static_cast<size_t>(n_rows) * D);
        } else if (peer_fp16) {
          peers_bulk.peer_bulk_scales[0] = reinterpret_cast<const float*>(
              static_cast<const __half*>(rs.d_bulk_rx[pp][0]) + static_cast<size_t>(n_rows) * D);
        }
        const void* local_tile = peer_fp16
                                     ? rs.d_bulk_tx[pp]
                                     : static_cast<const void*>(d_sub + static_cast<size_t>(row0) * D);
        const float* local_sc = use_i8
                                    ? reinterpret_cast<const float*>(
                                          static_cast<const int8_t*>(rs.d_bulk_tx[pp]) + static_cast<size_t>(n_rows) * D)
                                    : (peer_fp16
                                           ? reinterpret_cast<const float*>(
                                                 static_cast<const __half*>(rs.d_bulk_tx[pp]) + static_cast<size_t>(n_rows) * D)
                                           : nullptr);
        kern::tp2::launch_tpn_bulk_add_fused_norm_rot128(
            rs.compute_stream, peer_fp16, 2, r,
            local_tile, local_sc, peers_bulk,
            rs.d_x + static_cast<size_t>(row0) * D, row0, n_rows, D,
            post_w, post_eps, layer_scalar,
            do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
            xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
            d_tap_bf16_opt, tap_slot, num_taps, use_i8);
        AXD_TP2_CK(cudaEventRecord(rs.ev_rx_free[pp], rs.compute_stream));
        rs.rx_busy[pp] = true;
        if (!peer_fp16) {
          AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push_done[pp][0], 0));
        }
        exec->host_barrier(r);
      }
      return;
    }

    if (transport == TpCommTransport::HostMailboxLl8 || use_host_bulk_prefill) {
      // TP=4 Multi-Core (`HostBulkReducePool`) Full-Duplex 3-Stage Pipelined Host Bulk Prefill:
      //   - 3x LESS H2D PCIe traffic than cross-DMA on TP=4 (`1x D2H + 1x H2D` broadcast)!
      //   - 8-16 EPYC CCD cores run AVX2-F16C canonical sum 100% hidden behind Full-Duplex D2H/H2D!
      auto enqueue_host_pack_d2h = [&](int t) {
        const int pp = t & 1;
        const int row0 = t * bulk_tile_rows;
        const int n_rows = std::min(bulk_tile_rows, M - row0);
        const float* sub_tile = d_sub + static_cast<size_t>(row0) * D;
        const size_t copy_bytes = peer_fp16
                                      ? (static_cast<size_t>(n_rows) * (static_cast<size_t>(D) * sizeof(__half) + sizeof(float)))
                                      : (static_cast<size_t>(n_rows) * static_cast<size_t>(D) * sizeof(float));
        const void* d_src = sub_tile;
        if (peer_fp16) {
          __half* tx_h16 = static_cast<__half*>(rs.d_bulk_tx[pp]);
          float* tx_sc = reinterpret_cast<float*>(tx_h16 + static_cast<size_t>(n_rows) * D);
          kern::tp2::launch_tp2_pack_row_fp16(rs.compute_stream, sub_tile, n_rows, D, tx_h16, tx_sc);
          d_src = rs.d_bulk_tx[pp];
        }
        AXD_TP2_CK(cudaEventRecord(rs.ev_pack_done[pp], rs.compute_stream));
        AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[0], rs.ev_pack_done[pp], 0));
        AXD_TP2_CK(cudaMemcpyAsync(rs.h_bulk_tx_pin[pp], d_src, copy_bytes, cudaMemcpyDeviceToHost, rs.comm_streams[0]));
        AXD_TP2_CK(cudaEventRecord(rs.ev_push_done[pp][0], rs.comm_streams[0]));
      };

      enqueue_host_pack_d2h(0);
      if (n_tiles > 1) enqueue_host_pack_d2h(1);

      for (int t = 0; t < n_tiles; ++t) {
        const int pp = t & 1;
        const int row0 = t * bulk_tile_rows;
        const int n_rows = std::min(bulk_tile_rows, M - row0);
        const size_t copy_bytes = peer_fp16
                                      ? (static_cast<size_t>(n_rows) * (static_cast<size_t>(D) * sizeof(__half) + sizeof(float)))
                                      : (static_cast<size_t>(n_rows) * static_cast<size_t>(D) * sizeof(float));

        AXD_TP2_CK(cudaEventSynchronize(rs.ev_push_done[pp][0]));
        if (rs.h2d_sum_busy[pp]) {
          AXD_TP2_CK(cudaEventSynchronize(rs.ev_h2d_done[pp]));
          rs.h2d_sum_busy[pp] = false;
        }
        exec->host_barrier(r);

        if (r == 0) {
          const void* src_pins[kMaxTpWorld] = {};
          for (int sr = 0; sr < world; ++sr) src_pins[sr] = rk[sr].h_bulk_tx_pin[pp];
          host_reduce_pool.reduce(src_pins, world, n_rows, D, peer_fp16, h_bulk_sum_pin[pp]);
        }
        exec->host_barrier(r);

        if (rs.rx_busy[pp]) {
          AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[1], rs.ev_rx_free[pp], 0));
        }
        AXD_TP2_CK(cudaMemcpyAsync(rs.d_bulk_rx[pp][0], h_bulk_sum_pin[pp], copy_bytes, cudaMemcpyHostToDevice,
                                   rs.comm_streams[1]));
        AXD_TP2_CK(cudaEventRecord(rs.ev_h2d_done[pp], rs.comm_streams[1]));
        rs.h2d_sum_busy[pp] = true;

        if (t + 2 < n_tiles) {
          enqueue_host_pack_d2h(t + 2);
        }

        AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_h2d_done[pp], 0));
        const float* sum_sc = peer_fp16
                                  ? reinterpret_cast<const float*>(
                                        static_cast<const __half*>(rs.d_bulk_rx[pp][0]) + static_cast<size_t>(n_rows) * D)
                                  : nullptr;
        kern::tp2::launch_tpn_bulk_unpack_fused_norm_rot128(
            rs.compute_stream, peer_fp16,
            rs.d_bulk_rx[pp][0], sum_sc,
            rs.d_x + static_cast<size_t>(row0) * D, row0, n_rows, D,
            post_w, post_eps, layer_scalar,
            do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
            xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
            d_tap_bf16_opt, tap_slot, num_taps);
        AXD_TP2_CK(cudaEventRecord(rs.ev_rx_free[pp], rs.compute_stream));
        rs.rx_busy[pp] = true;
      }
      return;
    }

    // TP=4 P2P 2-Step Reduce-Scatter + All-Gather Bulk Prefill (`2.0x` LESS NVLink / PCIe P2P bytes!):
    if (world == 4 && use_tp4_bulk_rsag && M >= 4) {
      for (int t = 0; t < n_tiles; ++t) {
        const int pp = t & 1;
        const int row0 = t * bulk_tile_rows;
        const int n_rows = std::min(bulk_tile_rows, M - row0);
        if (n_rows < 4) {
          // Rare tail tile < 4 rows: fall back to direct All-to-All peer push below by breaking? Handle inline cleanly!
          const float* sub_tile = d_sub + static_cast<size_t>(row0) * D;
          const void* tx_src = sub_tile;
          size_t bytes = static_cast<size_t>(n_rows) * static_cast<size_t>(D) * sizeof(float);
          if (peer_fp16) {
            if (rs.tx_busy[pp]) {
              for (int p = 0; p < 3; ++p) AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push_done[pp][p], 0));
            }
            if (rs.tx2_busy[pp]) {
              for (int p = 0; p < 3; ++p) AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push2_done[pp][p], 0));
            }
            __half* tx_h16 = static_cast<__half*>(rs.d_bulk_tx[pp]);
            float* tx_sc = reinterpret_cast<float*>(tx_h16 + static_cast<size_t>(n_rows) * D);
            kern::tp2::launch_tp2_pack_row_fp16(rs.compute_stream, sub_tile, n_rows, D, tx_h16, tx_sc);
            tx_src = rs.d_bulk_tx[pp];
            bytes = static_cast<size_t>(n_rows) * (static_cast<size_t>(D) * sizeof(__half) + sizeof(float));
          }
          AXD_TP2_CK(cudaEventRecord(rs.ev_pack_done[pp], rs.compute_stream));
          for (int p = 0; p < 3; ++p) {
            auto& pr = rk[peer_global_rank(r, p)];
            const int my_on_pr = slot_on_peer(r, pr.rank);
            AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[p], rs.ev_pack_done[pp], 0));
            if (pr.rx_busy[pp]) AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[p], pr.ev_rx_free[pp], 0));
            AXD_TP2_CK(cudaMemcpyPeerAsync(pr.d_bulk_rx[pp][my_on_pr], pr.dev, tx_src, rs.dev, bytes, rs.comm_streams[p]));
            AXD_TP2_CK(cudaEventRecord(rs.ev_push_done[pp][p], rs.comm_streams[p]));
          }
          rs.tx_busy[pp] = true;
          exec->host_barrier(r);
          kern::tp2::TpPeerPtrs4 peers_bulk;
          for (int p = 0; p < 3; ++p) {
            auto& pr = rk[peer_global_rank(r, p)];
            AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, pr.ev_push_done[pp][slot_on_peer(r, pr.rank)], 0));
            peers_bulk.peer_bulk[p] = rs.d_bulk_rx[pp][p];
            if (peer_fp16) {
              peers_bulk.peer_bulk_scales[p] = reinterpret_cast<const float*>(
                  static_cast<const __half*>(rs.d_bulk_rx[pp][p]) + static_cast<size_t>(n_rows) * D);
            }
          }
          const void* local_tile = peer_fp16 ? rs.d_bulk_tx[pp] : static_cast<const void*>(sub_tile);
          const float* local_sc = peer_fp16 ? reinterpret_cast<const float*>(
                                                  static_cast<const __half*>(rs.d_bulk_tx[pp]) + static_cast<size_t>(n_rows) * D)
                                            : nullptr;
          kern::tp2::launch_tpn_bulk_add_fused_norm_rot128(
              rs.compute_stream, peer_fp16, 4, r, local_tile, local_sc, peers_bulk,
              rs.d_x + static_cast<size_t>(row0) * D, row0, n_rows, D,
              post_w, post_eps, layer_scalar, do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
              xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64, d_tap_bf16_opt, tap_slot, num_taps);
          AXD_TP2_CK(cudaEventRecord(rs.ev_rx_free[pp], rs.compute_stream));
          rs.rx_busy[pp] = true;
          if (!peer_fp16) {
            for (int p = 0; p < 3; ++p) AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push_done[pp][p], 0));
          }
          exec->host_barrier(r);
          continue;
        }

        int q_off[5];
        for (int k = 0; k <= 4; ++k) q_off[k] = (k * n_rows) / 4;
        int q_len[4];
        for (int k = 0; k < 4; ++k) {
          q_len[k] = q_off[k + 1] - q_off[k];
        }
        const size_t q_stride_bytes = tp4_bulk_quarter_stride_bytes(n_rows, D, peer_fp16);
        auto q_bytes_for = [&](int k) -> size_t {
          return tp_bulk_flat_bytes(q_len[k], D, peer_fp16);
        };

        const float* sub_tile = d_sub + static_cast<size_t>(row0) * D;
        if (rs.tx_busy[pp]) {
          for (int p = 0; p < 3; ++p) AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push_done[pp][p], 0));
        }
        if (rs.tx2_busy[pp]) {
          for (int p = 0; p < 3; ++p) AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push2_done[pp][p], 0));
        }
        if (peer_fp16) {
          kern::tp2::launch_tp4_pack_row_fp16_4q(rs.compute_stream, sub_tile, n_rows, D, rs.d_bulk_tx[pp], q_stride_bytes);
        }
        AXD_TP2_CK(cudaEventRecord(rs.ev_pack_done[pp], rs.compute_stream));

        // Phase 1 (Reduce-Scatter): Push ONLY quarter `pr.rank` (1/4 of tile!) to each peer `pr`.
        for (int p = 0; p < 3; ++p) {
          auto& pr = rk[peer_global_rank(r, p)];
          const int my_on_pr = slot_on_peer(r, pr.rank);
          const void* src_q = peer_fp16
                                  ? static_cast<const void*>(static_cast<const uint8_t*>(rs.d_bulk_tx[pp]) +
                                                             static_cast<size_t>(pr.rank) * q_stride_bytes)
                                  : static_cast<const void*>(sub_tile + static_cast<size_t>(q_off[pr.rank]) * D);
          AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[p], rs.ev_pack_done[pp], 0));
          if (pr.rx_busy[pp]) {
            AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[p], pr.ev_rx_free[pp], 0));
          }
          AXD_TP2_CK(cudaMemcpyPeerAsync(pr.d_bulk_rx[pp][my_on_pr], pr.dev, src_q, rs.dev, q_bytes_for(pr.rank),
                                         rs.comm_streams[p]));
          AXD_TP2_CK(cudaEventRecord(rs.ev_push_done[pp][p], rs.comm_streams[p]));
        }
        rs.tx_busy[pp] = true;
        exec->host_barrier(r);

        // Owner Reduce: Rank `r` sums ONLY its own `1/4` quarter `r` in canonical `0->1->2->3` order!
        kern::tp2::TpPeerPtrs4 peers_q;
        for (int p = 0; p < 3; ++p) {
          auto& pr = rk[peer_global_rank(r, p)];
          AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, pr.ev_push_done[pp][slot_on_peer(r, pr.rank)], 0));
          peers_q.peer_bulk[p] = rs.d_bulk_rx[pp][p];
        }
        const void* loc_q_in = peer_fp16
                                   ? static_cast<const void*>(static_cast<const uint8_t*>(rs.d_bulk_tx[pp]) +
                                                              static_cast<size_t>(r) * q_stride_bytes)
                                   : static_cast<const void*>(sub_tile + static_cast<size_t>(q_off[r]) * D);
        void* loc_q_out = peer_fp16
                              ? static_cast<void*>(static_cast<uint8_t*>(rs.d_bulk_tx[pp]) +
                                                   static_cast<size_t>(r) * q_stride_bytes)
                              : rs.d_bulk_tx[pp];
        kern::tp2::launch_tp4_bulk_reduce_slice(rs.compute_stream, peer_fp16, r, loc_q_in, peers_q, q_len[r], D, loc_q_out);
        AXD_TP2_CK(cudaEventRecord(rs.ev_reduce_done[pp], rs.compute_stream));
        exec->host_barrier(r);

        // Phase 2 (All-Gather): Broadcast ONLY own reduced `1/4` quarter `r` to the 3 peers!
        for (int p = 0; p < 3; ++p) {
          auto& pr = rk[peer_global_rank(r, p)];
          const int my_on_pr = slot_on_peer(r, pr.rank);
          AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[p], rs.ev_reduce_done[pp], 0));
          AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[p], pr.ev_reduce_done[pp], 0));
          AXD_TP2_CK(cudaMemcpyPeerAsync(pr.d_bulk_rx[pp][my_on_pr], pr.dev, loc_q_out, rs.dev, q_bytes_for(r),
                                         rs.comm_streams[p]));
          AXD_TP2_CK(cudaEventRecord(rs.ev_push2_done[pp][p], rs.comm_streams[p]));
        }
        rs.tx2_busy[pp] = true;
        exec->host_barrier(r);

        // Fused Consumer: Unpack all 4 assembled quarters -> PostNorm -> Res -> Tap -> NextNorm -> FWHT!
        kern::tp2::Tp4QuarterLayout qlay{};
        for (int k = 0; k < 4; ++k) {
          qlay.q_off[k] = q_off[k];
          qlay.q_len[k] = q_len[k];
        }
        qlay.q_ptr[r] = loc_q_out;
        for (int p = 0; p < 3; ++p) {
          auto& pr = rk[peer_global_rank(r, p)];
          AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, pr.ev_push2_done[pp][slot_on_peer(r, pr.rank)], 0));
          qlay.q_ptr[pr.rank] = rs.d_bulk_rx[pp][p];
        }
        kern::tp2::launch_tp4_bulk_unpack_4q_fused_norm_rot128(
            rs.compute_stream, peer_fp16, qlay,
            rs.d_x + static_cast<size_t>(row0) * D, row0, n_rows, D,
            post_w, post_eps, layer_scalar,
            do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
            xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
            d_tap_bf16_opt, tap_slot, num_taps);
        AXD_TP2_CK(cudaEventRecord(rs.ev_rx_free[pp], rs.compute_stream));
        rs.rx_busy[pp] = true;
        if (!peer_fp16) {
          for (int p = 0; p < 3; ++p) {
            AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push_done[pp][p], 0));
            AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push2_done[pp][p], 0));
          }
        }
        exec->host_barrier(r);
      }
      return;
    }

    // P2P (`NvLinkTorq` / `PcieP2pLl8`) Multi-Stream Double-Buffered Parallel Peer Push + Fused Multi-Peer Consumer:
    auto enqueue_pack_and_push = [&](int t) {
      const int pp = t & 1;
      const int row0 = t * bulk_tile_rows;
      const int n_rows = std::min(bulk_tile_rows, M - row0);
      const float* sub_tile = d_sub + static_cast<size_t>(row0) * D;
      const void* tx_src = nullptr;
      size_t bytes = 0;
      if (peer_fp16) {
        if (rs.tx_busy[pp]) {
          for (int p = 0; p < n_peers; ++p) {
            AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push_done[pp][p], 0));
          }
        }
        if (rs.tx2_busy[pp]) {
          for (int p = 0; p < n_peers; ++p) {
            AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push2_done[pp][p], 0));
          }
        }
        __half* tx_h16 = static_cast<__half*>(rs.d_bulk_tx[pp]);
        float* tx_sc = reinterpret_cast<float*>(tx_h16 + static_cast<size_t>(n_rows) * D);
        kern::tp2::launch_tp2_pack_row_fp16(rs.compute_stream, sub_tile, n_rows, D, tx_h16, tx_sc);
        tx_src = rs.d_bulk_tx[pp];
        bytes = static_cast<size_t>(n_rows) * (static_cast<size_t>(D) * sizeof(__half) + sizeof(float));
      } else {
        tx_src = sub_tile;
        bytes = static_cast<size_t>(n_rows) * static_cast<size_t>(D) * sizeof(float);
      }
      AXD_TP2_CK(cudaEventRecord(rs.ev_pack_done[pp], rs.compute_stream));
      for (int p = 0; p < n_peers; ++p) {
        auto& pr = rk[peer_global_rank(r, p)];
        const int my_on_pr = slot_on_peer(r, pr.rank);
        AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[p], rs.ev_pack_done[pp], 0));
        if (pr.rx_busy[pp]) {
          AXD_TP2_CK(cudaStreamWaitEvent(rs.comm_streams[p], pr.ev_rx_free[pp], 0));
        }
        AXD_TP2_CK(cudaMemcpyPeerAsync(pr.d_bulk_rx[pp][my_on_pr], pr.dev, tx_src, rs.dev, bytes, rs.comm_streams[p]));
        AXD_TP2_CK(cudaEventRecord(rs.ev_push_done[pp][p], rs.comm_streams[p]));
      }
      rs.tx_busy[pp] = true;
    };

    enqueue_pack_and_push(0);

    for (int t = 0; t < n_tiles; ++t) {
      const int pp = t & 1;
      const int row0 = t * bulk_tile_rows;
      const int n_rows = std::min(bulk_tile_rows, M - row0);

      exec->host_barrier(r);
      if (t + 1 < n_tiles) {
        enqueue_pack_and_push(t + 1);
      }

      kern::tp2::TpPeerPtrs4 peers_bulk;
      for (int p = 0; p < n_peers; ++p) {
        auto& pr = rk[peer_global_rank(r, p)];
        const int pr_stream_for_me = slot_on_peer(r, pr.rank);
        AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, pr.ev_push_done[pp][pr_stream_for_me], 0));
        peers_bulk.peer_bulk[p] = rs.d_bulk_rx[pp][p];
        if (peer_fp16) {
          peers_bulk.peer_bulk_scales[p] = reinterpret_cast<const float*>(
              static_cast<const __half*>(rs.d_bulk_rx[pp][p]) + static_cast<size_t>(n_rows) * D);
        }
      }
      const void* local_tile = peer_fp16
                                   ? rs.d_bulk_tx[pp]
                                   : static_cast<const void*>(d_sub + static_cast<size_t>(row0) * D);
      const float* local_sc = peer_fp16
                                  ? reinterpret_cast<const float*>(
                                        static_cast<const __half*>(rs.d_bulk_tx[pp]) + static_cast<size_t>(n_rows) * D)
                                  : nullptr;
      kern::tp2::launch_tpn_bulk_add_fused_norm_rot128(
          rs.compute_stream, peer_fp16, world, r,
          local_tile, local_sc, peers_bulk,
          rs.d_x + static_cast<size_t>(row0) * D, row0, n_rows, D,
          post_w, post_eps, layer_scalar,
          do_next_rot, next_w, next_eps, spec.norm_add_unit_offset,
          xq_ptr, xrot_ptr, xsum_ptr, xf16_ptr, next_vtq_r64,
          d_tap_bf16_opt, tap_slot, num_taps);
      AXD_TP2_CK(cudaEventRecord(rs.ev_rx_free[pp], rs.compute_stream));
      rs.rx_busy[pp] = true;
      if (!peer_fp16) {
        for (int p = 0; p < n_peers; ++p) {
          AXD_TP2_CK(cudaStreamWaitEvent(rs.compute_stream, rs.ev_push_done[pp][p], 0));
        }
      }
      exec->host_barrier(r);
    }
  }

  struct Tp2FetchOut {
    bool sync = false;
    bool fetch_argmax = false;
    bool fetch_top20 = false;
    float* logits_out = nullptr;
    int logit_rows = 0;
  };

  void check_kv_capacity(int needed_end_seq, const char* caller) const {
    if (needed_end_seq < 0) {
      vx::fail("Tp2Impl::{}: invalid target seq_len {}", caller, needed_end_seq);
    }
    if (needed_end_seq > cfg.max_context) {
      vx::fail("Tp2Impl::{}: context overflow (need {} > max_context={}; increase --ctx)",
               caller, needed_end_seq, cfg.max_context);
    }
  }

  void validate_slot_id(int slot_id, const char* caller) const {
    if (slot_id < 0 || slot_id >= num_slots) {
      vx::fail("Tp2Impl::{}: slot_id {} out of [0, {})", caller, slot_id, num_slots);
    }
  }

  void forward_body(const int32_t* tokens, int M, int prefix_before,
                    const int32_t* h_positions,
                    bool use_tree_swa_slots,
                    const int32_t* h_slots_glob,
                    const uint32_t* h_tree_mask,
                    bool is_prefill_chunk,
                    bool last_token_logits_only,
                    bool need_host_logits,
                    bool want_top20,
                    bool skip_lm_head,
                    std::span<const MultimodalEmbedSpan> chunk_mm_spans,
                    const Tp2FetchOut& fetch,
                    const int32_t* h_batch_slot_ids = nullptr,
                    int kv_slot_id = 0,
                    bool force_capture_taps = false) {
    const bool is_batch_decode = (h_batch_slot_ids != nullptr);
    int max_batch_pos = 0;
    if (is_batch_decode && h_positions != nullptr) {
      for (int i = 0; i < M; ++i) {
        if (h_positions[i] > max_batch_pos) max_batch_pos = h_positions[i];
      }
    }
    const bool init_mu_this_step =
        (kv_xq_bits > 0) && (!is_batch_decode) && (prefix_before == 0) &&
        (kv_slot_id >= 0) && (kv_slot_id < num_slots) &&
        (slot_mu_frozen[static_cast<size_t>(kv_slot_id)] == 0u);
    const bool allow_taps = (rk[0].d_tap_bf16 != nullptr) && (!tap_layer_ids.empty()) &&
                            (force_capture_taps || is_batch_decode || kv_slot_id >= 0);
    const bool use_ll16 = (!is_prefill_chunk) && chunk_mm_spans.empty() &&
                          (M >= 1 && M <= kMaxSpecWindow);
    const bool can_graph = use_ll16 && (!cuda_graph_disabled) && (!engram_step_active) &&
                           (!init_mu_this_step) && (kv_slot_id == 0);

    // Ensure all sharded argmax ranks compute values in the exact same scale (raw vs scaled/softcapped).
    bool all_v_mult4 = true;
    for (int r = 0; r < world; ++r) {
      if ((rk[r].head_local_rows & 3) != 0) all_v_mult4 = false;
    }
    const bool need_scaled_logits = need_host_logits || !all_v_mult4;
    const bool logits_written_scaled = want_top20 ? need_host_logits : need_scaled_logits;
    if (!skip_lm_head) {
      last_logits_scaled = logits_written_scaled;
    }

    ++tp_epoch;
    if ((tp_epoch & 0x3FFFFFu) == 0u) tp_epoch = 1u;
    const uint32_t cur_epoch = tp_epoch;

    bool gpu_vtq_deq_global = true;
    for (int r = 0; r < world; ++r) {
      if (!can_gpu_dequant_vtq_embd(r)) gpu_vtq_deq_global = false;
    }

    Tp2GraphKey gkey{};
    gkey.M = M;
    gkey.has_slots_swa = use_tree_swa_slots ? 1 : 0;
    gkey.has_slots_glob = h_slots_glob ? 1 : 0;
    gkey.has_tree_mask = h_tree_mask ? 1 : 0;
    gkey.is_batch_decode = is_batch_decode ? 1 : 0;
    gkey.last_token_logits_only = last_token_logits_only ? 1 : 0;
    gkey.need_host_logits = logits_written_scaled ? 1 : 0;
    gkey.want_top20 = want_top20 ? 1 : 0;
    gkey.has_taps = allow_taps ? 1 : 0;
    gkey.vtq_gpu_embd = gpu_vtq_deq_global ? 1 : 0;
    gkey.skip_lm_head = skip_lm_head ? 1 : 0;
    gkey.xq_kv_bucket = (is_batch_decode && kv_xq_bits > 0)
                            ? static_cast<uint8_t>((max_batch_pos < 256) ? 0
                                                   : ((max_batch_pos < 512) ? 1
                                                      : ((max_batch_pos < 1024) ? 2 : 3)))
                            : 0u;

    // Decide graph action ONCE before parallel launch so ALL `world` ranks ALWAYS take the identical path!
    enum class GraphAction { Eager, Replay, CaptureAndLaunch };
    GraphAction action = GraphAction::Eager;
    int graph_idx = -1;
    if (can_graph) {
      for (size_t i = 0; i < rk[0].decode_graphs.size(); ++i) {
        if (rk[0].decode_graphs[i].key == gkey) {
          graph_idx = static_cast<int>(i);
          break;
        }
      }
      if (graph_idx < 0 && rk[0].decode_graphs.size() < 64) {
        for (int r = 0; r < world; ++r) rk[r].decode_graphs.push_back(Tp2GraphEntry{gkey, 0, nullptr});
        graph_idx = static_cast<int>(rk[0].decode_graphs.size() - 1);
      }
      if (graph_idx >= 0) {
        bool all_exec = true;
        for (int r = 0; r < world; ++r) {
          if (rk[r].decode_graphs[static_cast<size_t>(graph_idx)].exec == nullptr) all_exec = false;
        }
        if (all_exec) {
          action = GraphAction::Replay;
        } else if (rk[0].decode_graphs[static_cast<size_t>(graph_idx)].seen == 0) {
          for (int r = 0; r < world; ++r) rk[r].decode_graphs[static_cast<size_t>(graph_idx)].seen = 1;
          action = GraphAction::Eager;
        } else {
          action = GraphAction::CaptureAndLaunch;
        }
      }
    }

    std::atomic<bool> capture_failed{false};
    std::array<cudaError_t, kMaxTpWorld> rank_launch_err{};
    rank_launch_err.fill(cudaSuccess);
    // Pipelined Token-Ring D2H for 4-GPU sharded full-vocab logits (`T > 0` / Grammar-Guided):
    // Prevents 4-way simultaneous PCIe switch/root DMA arbitration thrashing (`13.6-17.3 ms` -> `~1.1 ms` on 4x V100)
    // while overlapping rank `r`'s host `std::memcpy` with rank `r+1`'s PCIe D2H transfer (TP=2 stays parallel, faster by ~2.5%).
    const bool serial_logits_d2h =
        fetch.sync && !skip_lm_head && (fetch.logits_out != nullptr) && !keep_r0_full_head && (world > 2);
    std::atomic<int> logits_d2h_turn{0};
    std::atomic<bool> logits_d2h_abort{false};

    // Prepare flat Paged KV table ONCE on host before launching both GPU ranks in parallel!
    const bool need_pt_sync = page_table_dirty && (h_page_tables_pin != nullptr);
    const size_t pt_bytes =
        static_cast<size_t>(num_slots) * static_cast<size_t>(page_table_stride) * sizeof(int32_t);
    if (need_pt_sync) {
      kv_pool.fill_flat_page_table(h_page_tables_pin, page_table_stride);
      page_table_dirty = false;
    }

    // Build Gemma 4 bidirectional intra-image SWA block IDs when multimodal spans are present.
    bool has_vision_blocks = false;
    if (M >= 1 && spec.family == model::Family::Gemma4 && !chunk_mm_spans.empty() &&
        M <= static_cast<int>(rk[0].h_vision_block_id.size())) {
      auto& h_bid = rk[0].h_vision_block_id;
      std::fill_n(h_bid.data(), M, -1);
      int next_bid = 0;
      for (const auto& sp : chunk_mm_spans) {
        if (sp.num_tokens > 0 && sp.embeds_f32 != nullptr &&
            sp.token_offset >= 0 && sp.token_offset + sp.num_tokens <= M) {
          std::fill_n(h_bid.data() + sp.token_offset, sp.num_tokens, next_bid++);
        }
      }
      has_vision_blocks = (next_bid > 0);
    }

    exec->run_both([&](int r) {
      auto& rs = rk[r];
      bool gpu_vtq_deq = false;
      stage_embeddings_h2d_only(r, tokens, M, gpu_vtq_deq);
      if (engram_step_active && rs.d_engram_c != nullptr && rs.d_engram_active != nullptr) {
        AXD_TP2_CK(cudaMemcpyAsync(rs.d_engram_c, h_engram_c_stage.data(),
                                   static_cast<size_t>(M) * static_cast<size_t>(engram_concat_dim) * sizeof(float),
                                   cudaMemcpyHostToDevice, rs.compute_stream));
        AXD_TP2_CK(cudaMemcpyAsync(rs.d_engram_active, h_engram_active_stage.data(),
                                   static_cast<size_t>(M) * sizeof(uint8_t),
                                   cudaMemcpyHostToDevice, rs.compute_stream));
      }
      if (need_pt_sync && rs.d_page_tables != nullptr) {
        AXD_TP2_CK(cudaMemcpyAsync(rs.d_page_tables, h_page_tables_pin, pt_bytes,
                                   cudaMemcpyHostToDevice, rs.compute_stream));
      }
      const int32_t* eff_d_vision_block_id = nullptr;
      if (has_vision_blocks && rs.d_vision_block_id != nullptr) {
        AXD_TP2_CK(cudaMemcpyAsync(rs.d_vision_block_id, rk[0].h_vision_block_id.data(),
                                   static_cast<size_t>(M) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, rs.compute_stream));
        eff_d_vision_block_id = rs.d_vision_block_id;
      }

      const int32_t* eff_d_positions = rs.d_positions;
      const int32_t* eff_d_slots_glob = h_slots_glob ? rs.d_slots_glob : nullptr;
      const uint32_t* eff_d_tree_mask = h_tree_mask ? rs.d_tree_mask : nullptr;
      const int32_t* eff_d_batch_slots = is_batch_decode ? rs.d_batch_slot_ids : nullptr;
      const int32_t* eff_d_prefix_ptr = nullptr;

      if (use_ll16) {
        rs.h_step_meta_pin->prefix_before = prefix_before;
        rs.h_step_meta_pin->tp_epoch = cur_epoch;
        std::memcpy(rs.h_step_meta_pin->positions, h_positions, static_cast<size_t>(M) * sizeof(int32_t));
        if (h_slots_glob) std::memcpy(rs.h_step_meta_pin->slots_glob, h_slots_glob, static_cast<size_t>(M) * sizeof(int32_t));
        if (h_tree_mask) std::memcpy(rs.h_step_meta_pin->tree_mask, h_tree_mask, static_cast<size_t>(M) * sizeof(uint32_t));
        if (is_batch_decode) std::memcpy(rs.h_step_meta_pin->batch_slot_ids, h_batch_slot_ids, static_cast<size_t>(M) * sizeof(int32_t));
        AXD_TP2_CK(cudaMemcpyAsync(rs.d_step_meta, rs.h_step_meta_pin, sizeof(Tp2StepMeta),
                                   cudaMemcpyHostToDevice, rs.compute_stream));
        eff_d_positions = rs.d_step_meta->positions;
        eff_d_slots_glob = h_slots_glob ? rs.d_step_meta->slots_glob : nullptr;
        eff_d_tree_mask = h_tree_mask ? rs.d_step_meta->tree_mask : nullptr;
        eff_d_batch_slots = is_batch_decode ? rs.d_step_meta->batch_slot_ids : nullptr;
        eff_d_prefix_ptr = &rs.d_step_meta->prefix_before;
      } else {
        AXD_TP2_CK(cudaMemcpyAsync(rs.d_positions, h_positions, static_cast<size_t>(M) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, rs.compute_stream));
        if (h_slots_glob) {
          AXD_TP2_CK(cudaMemcpyAsync(rs.d_slots_glob, h_slots_glob, static_cast<size_t>(M) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, rs.compute_stream));
        }
        if (h_tree_mask) {
          AXD_TP2_CK(cudaMemcpyAsync(rs.d_tree_mask, h_tree_mask, static_cast<size_t>(M) * sizeof(uint32_t),
                                     cudaMemcpyHostToDevice, rs.compute_stream));
        }
        if (is_batch_decode) {
          AXD_TP2_CK(cudaMemcpyAsync(rs.d_batch_slot_ids, h_batch_slot_ids, static_cast<size_t>(M) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, rs.compute_stream));
        }
      }

      auto emit_gpu_forward = [&]() {
        const bool prof_now = ((pf_prof_enabled && is_prefill_chunk) || (dec_prof_enabled && !is_prefill_chunk));
        auto pt0 = [&]() {
          if (prof_now && r == 0) AXD_TP2_CK(cudaEventRecord(rs.pf_ev0, rs.compute_stream));
        };
        auto pt1 = [&](int bucket) {
          if (prof_now && r == 0) {
            AXD_TP2_CK(cudaEventRecord(rs.pf_ev1, rs.compute_stream));
            AXD_TP2_CK(cudaEventSynchronize(rs.pf_ev1));
            float dt = 0.0f;
            (void)cudaEventElapsedTime(&dt, rs.pf_ev0, rs.pf_ev1);
            if (is_prefill_chunk) rs.pf_prof_ms[bucket] += static_cast<double>(dt);
            else rs.dec_prof_ms[bucket] += static_cast<double>(dt);
          }
        };

        pt0();
        run_embedding_gpu_ops(r, M, gpu_vtq_deq);
        for (const auto& sp : chunk_mm_spans) {
          if (sp.num_tokens > 0 && sp.embeds_f32 != nullptr &&
              sp.token_offset >= 0 && sp.token_offset + sp.num_tokens <= M) {
            AXD_TP2_CK(cudaMemcpyAsync(
                rs.d_x + static_cast<size_t>(sp.token_offset) * spec.n_embd,
                sp.embeds_f32,
                static_cast<size_t>(sp.num_tokens) * spec.n_embd * sizeof(float),
                cudaMemcpyHostToDevice, rs.compute_stream));
          }
        }
        if (has_ple) {
          const int total_ple = spec.n_layer * spec.ple_dim;
          const float proj_inv_sc = 1.0f / std::sqrt(static_cast<float>(spec.n_embd));
          launch_fp32_gemm_nt(rs.compute_stream, rs.d_x, spec.n_embd, rs.d_ple_model_proj, spec.n_embd,
                                         rs.d_ple_all, total_ple, M, total_ple, spec.n_embd, proj_inv_sc, false);
          const int total_slices = M * spec.n_layer;
          k_ple_proj_norm_combine<<<(total_slices + 7) / 8, 256, 0, rs.compute_stream>>>(
              rs.d_ple_all, rs.d_ple_tok, rs.d_ple_proj_norm, rs.d_ple_all, total_slices, spec.ple_dim,
              spec.rms_eps, spec.norm_add_unit_offset);
        }
        pt1(0);  // Embed + PLE precompute

        bool next_attn_pre_rotated = false;
        bool final_pre_rotated = false;

        for (int l = 0; l < spec.n_layer; ++l) {
          const auto& ls = spec.layers[l];
          const auto& rt = rs.layers[static_cast<size_t>(l)];
          const bool layer_attn_lora = rt.has_attn_lora();
          const bool layer_ffn_lora = rt.has_ffn_lora();
          const bool layer_has_ple = has_ple && rt.d_ple_inp_gate != nullptr && rt.d_ple_proj != nullptr;

          // ---- 0. Post-Hoc Conditional Memory Engram Adapter (replicated per rank, 0 NVLink comm) ----
          if (engram_step_active && rt.has_engram_adapter) {
            kern::gpu::launch_engram_adapter_inject(
                rs.compute_stream, rs.d_x, spec.n_embd,
                rs.d_engram_c, rs.d_engram_active,
                rt.d_engram_wproj_f16, rt.d_engram_wm, rt.d_engram_wu,
                rs.d_proj_tmp, M, spec.n_embd, engram_concat_dim, engram_alpha);
          }

          // ---- 1. Attention Sub-Layer (Sharded Q/K/V/Gate + Local FlashAttn + Row-Parallel Wo) ----
          const int qkvg_nseg = 2 + (ls.k_eq_v ? 0 : 1) + (ls.has_attn_gate ? 1 : 0);
          bool qkvg_uniform_scale2 = true;
          for (int s2i = 1; s2i < qkvg_nseg; ++s2i) {
            if (rt.qkvg_scale2[s2i] != rt.qkvg_scale2[0]) qkvg_uniform_scale2 = false;
          }
          const bool packed_qkvg = is_prefill_chunk && (M >= 32) && (rs.d_w_full_f16 != nullptr) &&
                                   (rs.d_gate_buf != nullptr) && (rt.qkvg_rows_local <= 2 * rs.max_ff_local) &&
                                   !layer_attn_lora && qkvg_uniform_scale2 &&
                                   (!ls.has_attn_gate || (is_trellis128_type(rt.wo_type) && (rt.q_local % 128 == 0)));
          if (l == 0) {
            maybe_prefetch_vtq_strip0(r, rt.attn_type, rt.d_qkvg, rt.qkvg_rows_local, spec.n_embd,
                                      packed_qkvg ? rt.qkvg_rows_local : rt.q_local,
                                      rt.qkvg_is_sp, is_prefill_chunk, M);
          }

          const bool attn_fq = is_trellis128_type(rt.attn_type);
          const bool attn_vtq = is_vtq_type(rt.attn_type);
          if (!next_attn_pre_rotated) {
            pt0();
            if (attn_fq && (spec.n_embd % 128 == 0)) {
              const bool need_xq = !skip_int8_xq(r);
              kern::gpu::launch_rmsnorm_and_fitq_act(
                  rs.compute_stream, rs.d_x, spec.n_embd, rt.d_attn_norm, spec.n_embd, M,
                  spec.rms_eps, spec.norm_add_unit_offset,
                  layer_attn_lora ? rs.d_x_norm : nullptr, spec.n_embd, nullptr, 0,
                  need_xq ? rs.d_xq : nullptr,
                  rs.d_x_rot,
                  rs.d_x_sum,
                  rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
                  attn_vtq);
            } else {
              kern::gpu::k_rmsnorm_rows<<<M, 256, 0, rs.compute_stream>>>(
                  rs.d_x, spec.n_embd, rt.d_attn_norm, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset,
                  rs.d_x_norm, spec.n_embd);
              if (attn_fq) quant_fitq_act(r, rs.d_x_norm, spec.n_embd, M, spec.n_embd, attn_vtq);
            }
            pt1(1);  // AttnNorm+Rot
          }
          next_attn_pre_rotated = false;

          pt0();
          if (packed_qkvg) {
            linear_gpu(r, rt.attn_type, rt.d_qkvg, rt.rb_qkv_in, rt.qkvg_rows_local, spec.n_embd,
                       rs.d_x_norm, spec.n_embd, M, rs.d_gate_buf, rt.qkvg_rows_local, false, false, rt.qkvg_is_sp,
                       rt.qkvg_scale2[0], rt.d_qkvg_row_scales);
          } else {
            kern::gpu::OutSeg4 qkvg_segs;
            int cur_end = 0;
            int si = 0;
            qkvg_segs.y[si] = rs.d_q;
            cur_end += rt.q_local;
            qkvg_segs.end_row[si] = cur_end;
            qkvg_segs.ldy[si] = rt.q_local;
            qkvg_segs.scale[si] = rt.qkvg_scale2[si];
            ++si;

            qkvg_segs.y[si] = rs.d_k_raw;
            cur_end += rt.kv_local;
            qkvg_segs.end_row[si] = cur_end;
            qkvg_segs.ldy[si] = rt.kv_local;
            qkvg_segs.scale[si] = rt.qkvg_scale2[si];
            ++si;

            if (!ls.k_eq_v) {
              qkvg_segs.y[si] = rs.d_v_raw;
              cur_end += rt.kv_local;
              qkvg_segs.end_row[si] = cur_end;
              qkvg_segs.ldy[si] = rt.kv_local;
              qkvg_segs.scale[si] = rt.qkvg_scale2[si];
              ++si;
            }
            if (ls.has_attn_gate) {
              qkvg_segs.y[si] = rs.d_attn_gate;
              cur_end += rt.q_local;
              qkvg_segs.end_row[si] = cur_end;
              qkvg_segs.ldy[si] = rt.q_local;
              qkvg_segs.scale[si] = rt.qkvg_scale2[si];
              ++si;
            }
            qkvg_segs.row_scales = rt.d_qkvg_row_scales;
            qkvg_segs.nseg = si;
            linear_gpu_segs(r, rt.attn_type, rt.d_qkvg, rt.rb_qkv_in, rt.qkvg_rows_local, spec.n_embd,
                            rs.d_x_norm, spec.n_embd, M, qkvg_segs, false, false, rt.qkvg_is_sp);
            if (layer_attn_lora) {
              apply_lora_gpu(r, rt.lora_wq, rs.d_x_norm, spec.n_embd, rs.d_q, rt.q_local, M);
              apply_lora_gpu(r, rt.lora_wk, rs.d_x_norm, spec.n_embd, rs.d_k_raw, rt.kv_local, M);
              if (!ls.k_eq_v) apply_lora_gpu(r, rt.lora_wv, rs.d_x_norm, spec.n_embd, rs.d_v_raw, rt.kv_local, M);
              if (ls.has_attn_gate) apply_lora_gpu(r, rt.lora_wgate, rs.d_x_norm, spec.n_embd, rs.d_attn_gate, rt.q_local, M);
            }
          }
          pt1(2);  // QKV+Gate_Lin

          maybe_prefetch_vtq_strip0(r, rt.wo_type, rt.d_wo, spec.n_embd, rt.q_local,
                                    spec.n_embd, rt.wo_is_sp, is_prefill_chunk, M);

          const float* q_prep_in = packed_qkvg ? rs.d_gate_buf : nullptr;
          const float* k_prep_in = packed_qkvg ? (rs.d_gate_buf + rt.q_local) : rs.d_k_raw;
          const float* v_prep_in =
              ls.k_eq_v ? nullptr : (packed_qkvg ? (rs.d_gate_buf + rt.q_local + rt.kv_local) : rs.d_v_raw);
          const int ld_qkv_in = packed_qkvg ? rt.qkvg_rows_local : 0;

          const int32_t* d_layer_slots =
              is_batch_decode ? nullptr
                              : (ls.is_sliding ? (use_tree_swa_slots ? rt.d_tree_slots_swa : nullptr) : eff_d_slots_glob);
          const int ring_or_cap = ls.is_sliding ? rt.swa_ring_cap : rt.kv_cap_tokens;
          const bool use_paged_layer = !ls.is_sliding;
          const int32_t* layer_pt = use_paged_layer ? rs.d_page_tables : nullptr;
          const int layer_pt_stride = use_paged_layer ? page_table_stride : 0;
          const int layer_kv_slot_id = use_paged_layer ? kv_slot_id : 0;
          const int layer_slot_stride = (ls.is_sliding && is_batch_decode) ? rt.kv_cap_tokens : 0;
          const size_t slot_tok_off = (ls.is_sliding && !is_batch_decode && kv_slot_id > 0)
                                          ? (static_cast<size_t>(kv_slot_id) * static_cast<size_t>(rt.kv_cap_tokens))
                                          : 0ull;
          const size_t kv_row_b = tp2_kv_row_bytes(rt.kv_local, kv_fmt, kv_xq_bits);
          void* layer_k_cache = (slot_tok_off == 0ull)
                                    ? rt.d_k_cache
                                    : static_cast<void*>(static_cast<uint8_t*>(rt.d_k_cache) + slot_tok_off * kv_row_b);
          void* layer_v_cache = (slot_tok_off == 0ull)
                                    ? rt.d_v_cache
                                    : static_cast<void*>(static_cast<uint8_t*>(rt.d_v_cache) + slot_tok_off * kv_row_b);
          __half* layer_k_scale = (rt.d_k_scale && slot_tok_off > 0ull)
                                      ? (rt.d_k_scale + slot_tok_off * static_cast<size_t>(rt.n_head_kv_local))
                                      : rt.d_k_scale;
          __half* layer_v_scale = (rt.d_v_scale && slot_tok_off > 0ull)
                                      ? (rt.d_v_scale + slot_tok_off * static_cast<size_t>(rt.n_head_kv_local))
                                      : rt.d_v_scale;
          const int prep_items = M * (rt.n_head_local + rt.n_head_kv_local);
          const int prep_grid = std::min(1024, (prep_items + 7) / 8);

          const bool wo_fq = is_trellis128_type(rt.wo_type);
          const bool wo_vtq = is_vtq_type(rt.wo_type);
          const bool need_attn_out_for_lora = !rt.lora_wo.empty();
          const bool can_fuse_attn_vtq =
              (!ls.has_attn_gate) && wo_vtq && rt.wo_is_sp &&
              (!need_attn_out_for_lora) && (!cfg.exact_fp32_fitq) && cfg.allow_imma &&
              rs.use_wmma_fp16 && (rs.d_x_rot_f16 != nullptr) &&
              (ls.head_dim == 128 || ls.head_dim == 256 || ls.head_dim == 512);
          __half* attn_vtq_rot_dst = can_fuse_attn_vtq ? rs.d_x_rot_f16 : nullptr;
          bool attn_vtq_fused = false;

          auto dispatch_attn_kv = [&]<int KVF>() {
            pt0();
            tp2_launch_qkv_prep_and_cache_write<KVF>(
                rs.compute_stream, prep_grid,
                rs.d_q, k_prep_in, v_prep_in,
                rt.d_bq, rt.d_bk, rt.d_bv, rt.d_q_norm, rt.d_k_norm,
                M, rt.n_head_local, rt.n_head_kv_local, ls.head_dim, ls.rope_dim,
                ls.rope_base, spec.rope_neox, ls.rope_proportional, spec.rms_eps, spec.norm_add_unit_offset,
                ls.k_eq_v, ls.has_v_norm, ls.is_sliding, ring_or_cap,
                eff_d_positions, d_layer_slots, layer_k_cache, layer_v_cache, layer_k_scale, layer_v_scale,
                q_prep_in, ld_qkv_in, ld_qkv_in,
                ls.rope_llama3_factor, ls.rope_llama3_low_freq, ls.rope_llama3_high_freq, ls.rope_llama3_orig_ctx,
                eff_d_batch_slots, layer_slot_stride,
                layer_pt, layer_pt_stride, layer_kv_slot_id);
            pt1(3);  // QKVPrep+KVWr

            pt0();
            if (is_batch_decode) {
              attn_vtq_fused = tp2_launch_flash_batch_decode<KVF>(
                  rs.compute_stream, rs.d_q, rt.d_k_cache, rt.d_v_cache,
                  M, rt.n_head_local, rt.n_head_kv_local, ls.head_dim,
                  ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap, rt.kv_cap_tokens,
                  eff_d_positions, eff_d_batch_slots, rs.d_attn_out, rt.d_k_scale, rt.d_v_scale,
                  layer_pt, layer_pt_stride, attn_vtq_rot_dst, /*write_attn_out=*/!can_fuse_attn_vtq);
            } else {
              bool did_split = false;
              if constexpr (KVF == kKvFmtInt8) {
                const bool split_ok = (decode_split_S > 1) && !is_prefill_chunk && !ls.is_sliding &&
                                      (M > 0 && M <= kMaxSpecWindow) && ls.head_dim == 128 &&
                                      rs.d_split_val != nullptr && rs.d_split_meta != nullptr;
                if (split_ok) {
                  did_split = kern::gpu::launch_flash_decode_split(
                      rs.compute_stream, rs.d_q, layer_k_cache, layer_v_cache,
                      M, prefix_before, rt.n_head_local, rt.n_head_kv_local, ls.head_dim,
                      ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                      eff_d_positions, d_layer_slots, eff_d_tree_mask, eff_d_prefix_ptr,
                      layer_pt, layer_pt_stride, layer_kv_slot_id,
                      layer_k_scale, layer_v_scale,
                      decode_split_S, rs.d_split_val, rs.d_split_meta, rs.d_attn_out);
                }
              }
              if (!did_split) {
                attn_vtq_fused = tp2_launch_flash_attention<KVF>(
                    rs.compute_stream, rs.d_q, layer_k_cache, layer_v_cache,
                    M, prefix_before, rt.n_head_local, rt.n_head_kv_local, ls.head_dim,
                    ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                    eff_d_positions, d_layer_slots, eff_d_tree_mask,
                    rs.d_attn_out, layer_k_scale, layer_v_scale, eff_d_prefix_ptr,
                    layer_pt, layer_pt_stride, layer_kv_slot_id,
                    attn_vtq_rot_dst, /*write_attn_out=*/!can_fuse_attn_vtq,
                    ls.is_sliding ? eff_d_vision_block_id : nullptr);
              }
            }
            pt1(ls.is_sliding ? 4 : 5);
          };
          if (kv_fmt == kKvFmtXqKv2) {
            pt0();
            kern::gpu::launch_qkv_prep_and_cache_write<false>(
                rs.compute_stream, prep_grid,
                rs.d_q, k_prep_in, v_prep_in,
                rt.d_bq, rt.d_bk, rt.d_bv, rt.d_q_norm, rt.d_k_norm,
                M, rt.n_head_local, rt.n_head_kv_local, ls.head_dim, ls.rope_dim,
                ls.rope_base, spec.rope_neox, ls.rope_proportional, spec.rms_eps, spec.norm_add_unit_offset,
                ls.k_eq_v, ls.has_v_norm, false, max_batch,
                eff_d_positions, rs.d_seq_linear_slots, rs.d_kv_f16_k_tmp, rs.d_kv_f16_v_tmp,
                nullptr, nullptr, q_prep_in, ld_qkv_in, ld_qkv_in,
                ls.rope_llama3_factor, ls.rope_llama3_low_freq, ls.rope_llama3_high_freq, ls.rope_llama3_orig_ctx);
            const int xq_n_sub = rt.n_head_kv_local * (ls.head_dim / 128);
            const size_t mu_slot_off =
                (!is_batch_decode && kv_slot_id > 0)
                    ? (static_cast<size_t>(kv_slot_id) * static_cast<size_t>(xq_n_sub) * 128ull)
                    : 0ull;
            float* layer_mu_k = rt.d_xq_kv_mu_k + mu_slot_off;
            float* layer_mu_v = rt.d_xq_kv_mu_v + mu_slot_off;
            uint32_t* layer_k_qjl5 =
                (slot_tok_off > 0ull) ? (rt.d_k_qjl5 + slot_tok_off * static_cast<size_t>(xq_n_sub) * 5ull)
                                      : rt.d_k_qjl5;
            uint16_t* layer_v_unit =
                (slot_tok_off > 0ull) ? (rt.d_v_unit + slot_tok_off * static_cast<size_t>(xq_n_sub))
                                      : rt.d_v_unit;
            if (init_mu_this_step) {
              kern::gpu::launch_xq_kv2_compute_head_means(
                  rs.compute_stream, rs.d_kv_f16_k_tmp, rs.d_kv_f16_v_tmp, M, xq_n_sub, layer_mu_k, layer_mu_v);
            }
            kern::gpu::launch_xq_kv2_quantize_write(
                rs.compute_stream, kv_xq_bits,
                rs.d_kv_f16_k_tmp, rs.d_kv_f16_v_tmp,
                (is_batch_decode || use_paged_layer) ? rt.d_xq_kv_mu_k : layer_mu_k,
                (is_batch_decode || use_paged_layer) ? rt.d_xq_kv_mu_v : layer_mu_v,
                M, rt.n_head_kv_local, ls.is_sliding, ring_or_cap,
                eff_d_positions, d_layer_slots,
                static_cast<uint8_t*>(is_batch_decode ? rt.d_k_cache : layer_k_cache),
                is_batch_decode ? rt.d_k_qjl5 : layer_k_qjl5,
                static_cast<uint8_t*>(is_batch_decode ? rt.d_v_cache : layer_v_cache),
                is_batch_decode ? rt.d_v_unit : layer_v_unit,
                nullptr, nullptr, layer_slot_stride, use_paged_layer, ls.head_dim,
                layer_pt, layer_pt_stride, eff_d_batch_slots,
                is_batch_decode ? 0 : layer_kv_slot_id);
            pt1(3);

            pt0();
            const int32_t* bt_slot =
                (layer_pt != nullptr && layer_pt_stride > 0)
                    ? (layer_pt + static_cast<size_t>(layer_kv_slot_id) * static_cast<size_t>(layer_pt_stride))
                    : nullptr;
            const int32_t* d_xq_attn_slots =
                (!is_batch_decode && bt_slot != nullptr && eff_d_tree_mask == nullptr)
                    ? nullptr
                    : d_layer_slots;
            void* xq_scratch = nullptr;
            size_t xq_scratch_bytes = 0;
            if (rs.d_gate_buf != nullptr && rs.gate_up_slab_bytes > 0) {
              const size_t gate_used_b =
                  (packed_qkvg && ls.has_attn_gate)
                      ? (((static_cast<size_t>(M) * static_cast<size_t>(rt.qkvg_rows_local) * sizeof(float)) + 255ull) & ~size_t(255))
                      : 0ull;
              if (rs.gate_up_slab_bytes > gate_used_b) {
                xq_scratch = reinterpret_cast<uint8_t*>(rs.d_gate_buf) + gate_used_b;
                xq_scratch_bytes = rs.gate_up_slab_bytes - gate_used_b;
              }
            }
            if (is_batch_decode) {
              kern::gpu::launch_flash_attention_xq_kv2(
                  rs.compute_stream, kv_xq_bits, rs.d_q,
                  static_cast<const uint8_t*>(rt.d_k_cache), rt.d_k_qjl5,
                  static_cast<const uint8_t*>(rt.d_v_cache), rt.d_v_unit,
                  rt.d_xq_kv_mu_k, rt.d_xq_kv_mu_v,
                  nullptr, nullptr, M, max_batch_pos,
                  rt.n_head_local, rt.n_head_kv_local,
                  ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                  eff_d_positions, nullptr, nullptr, rs.d_attn_out,
                  layer_pt, layer_pt_stride, nullptr, nullptr, layer_slot_stride,
                  /*force_scalar=*/false, ls.head_dim, xq_scratch, xq_scratch_bytes, eff_d_batch_slots, 0);
            } else if (M == 1 && ls.head_dim == 128 && (!ls.is_sliding || eff_d_vision_block_id == nullptr)) {
              const bool fuse_m1_rot =
                  can_fuse_attn_vtq && (rt.q_local % 128 == 0);
              kern::gpu::launch_flash_attention_xq_kv2_rot128_m1(
                  rs.compute_stream, kv_xq_bits, rs.d_q,
                  static_cast<const uint8_t*>(layer_k_cache), layer_k_qjl5,
                  static_cast<const uint8_t*>(layer_v_cache), layer_v_unit,
                  layer_mu_k, layer_mu_v,
                  prefix_before, rt.n_head_local, rt.n_head_kv_local,
                  ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                  eff_d_positions, d_xq_attn_slots, eff_d_tree_mask,
                  fuse_m1_rot ? nullptr : rs.d_attn_out,
                  bt_slot, eff_d_prefix_ptr,
                  (fuse_m1_rot && !skip_int8_xq(r)) ? rs.d_xq : nullptr,
                  fuse_m1_rot ? rs.d_x_rot : nullptr,
                  fuse_m1_rot ? rs.d_x_sum : nullptr,
                  fuse_m1_rot ? attn_vtq_rot_dst : nullptr,
                  wo_vtq, /*vtq_adapair=*/false, xq_scratch, xq_scratch_bytes);
              attn_vtq_fused = fuse_m1_rot;
            } else {
              kern::gpu::launch_flash_attention_xq_kv2(
                  rs.compute_stream, kv_xq_bits, rs.d_q,
                  static_cast<const uint8_t*>(layer_k_cache), layer_k_qjl5,
                  static_cast<const uint8_t*>(layer_v_cache), layer_v_unit,
                  layer_mu_k, layer_mu_v,
                  nullptr, nullptr, M, prefix_before,
                  rt.n_head_local, rt.n_head_kv_local,
                  ls.attn_scale, ls.attn_softcap, ls.is_sliding, ls.sliding_window, ring_or_cap,
                  eff_d_positions, d_xq_attn_slots, eff_d_tree_mask, rs.d_attn_out,
                  bt_slot, bt_slot ? 1 : 0, eff_d_prefix_ptr,
                  ls.is_sliding ? eff_d_vision_block_id : nullptr, 0,
                  /*force_scalar=*/false, ls.head_dim, xq_scratch, xq_scratch_bytes,
                  nullptr, /*single_slot_id=*/0);
            }
            pt1(ls.is_sliding ? 4 : 5);
          } else if (kv_fmt == kKvFmtQ4Fwht) {
            dispatch_attn_kv.template operator()<kKvFmtQ4Fwht>();
          } else if (kv_fmt == kKvFmtInt8) {
            dispatch_attn_kv.template operator()<kKvFmtInt8>();
          } else {
            dispatch_attn_kv.template operator()<kKvFmtFp16>();
          }

          pt0();
          if (ls.has_attn_gate) {
            const float* gate_src =
                packed_qkvg ? (rs.d_gate_buf + rt.q_local + (ls.k_eq_v ? 1 : 2) * rt.kv_local) : rs.d_attn_gate;
            const int gate_ld = packed_qkvg ? rt.qkvg_rows_local : 0;
            if (wo_fq && (rt.q_local % 128 == 0)) {
              const bool need_xq = !skip_int8_xq(r);
              kern::gpu::launch_sigmoid_gate_and_fitq_act(
                  rs.compute_stream, rs.d_attn_out, gate_src, M, rt.q_local, /*write_attn_out=*/need_attn_out_for_lora,
                  need_xq ? rs.d_xq : nullptr,
                  rs.d_x_rot,
                  rs.d_x_sum,
                  rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
                  wo_vtq, gate_ld);
            } else {
              const int gtot = M * rt.q_local;
              kern::gpu::k_sigmoid_gate_mul_inplace<<<(gtot + 255) / 256, 256, 0, rs.compute_stream>>>(
                  rs.d_attn_out, rs.d_attn_gate, gtot);
              if (wo_fq) quant_fitq_act(r, rs.d_attn_out, rt.q_local, M, rt.q_local, wo_vtq);
            }
          } else if (wo_fq && !attn_vtq_fused) {
            quant_fitq_act(r, rs.d_attn_out, rt.q_local, M, rt.q_local, wo_vtq);
          }
          pt1(6);  // AttnGate+Rot

          // Row-parallel Wo partial -> d_proj_tmp (+ local row-parallel LoRA partial before NVLink AllReduce!)
          pt0();
          linear_gpu(r, rt.wo_type, rt.d_wo, rt.rb_wo_local, spec.n_embd, rt.q_local,
                     rs.d_attn_out, rt.q_local, M, rs.d_proj_tmp, spec.n_embd,
                     /*accumulate=*/false, false, rt.wo_is_sp, rt.wo_scale2, rt.d_wo_row_scales);
          if (need_attn_out_for_lora) {
            apply_lora_gpu(r, rt.lora_wo, rs.d_attn_out, rt.q_local, rs.d_proj_tmp, spec.n_embd, M);
          }
          pt1(7);  // Wo_Lin

          // Prefetch Gate+Up strip-0 on `unpack_stream` BEFORE AllReduce+Norm so it overlaps with BOTH NVLink DMA & Norm+Rot!
          maybe_prefetch_vtq_strip0(r, rt.ffn_type, rt.d_gate_up, 2 * rt.ff_local, spec.n_embd,
                                    rt.ff_local, rt.gu_is_sp, is_prefill_chunk, M);

          const float post_eps = spec.effective_post_rms_eps();
          const bool ffn_fq = is_trellis128_type(rt.ffn_type);
          const bool ffn_vtq = is_vtq_type(rt.ffn_type);
          bool ffn_pre_rotated = false;

          // NVLink AllReduce #1: fuse PostAttnNorm + Residual + FFNNorm + FWHT-128/2x64 directly into 1 kernel!
          if (can_fuse_allreduce(r, M, use_ll16) && ffn_fq && !layer_ffn_lora) {
            pt0();
            allreduce_fused_tp2(r, rs.d_proj_tmp, M, 2 * l, use_ll16,
                                ls.has_post_attn_norm ? rt.d_post_attn_norm : nullptr, post_eps,
                                /*layer_scalar=*/nullptr,
                                /*do_next_rot=*/true, rt.d_ffn_norm, spec.rms_eps, ffn_vtq);
            ffn_pre_rotated = true;
            pt1(8);  // Fused NVLink_AR_Attn + PostAttnNorm + Res + FFNNorm + Rot
          } else {
            const bool direct_attn_res = !ls.has_post_attn_norm;
            pt0();
            allreduce_tp2(r, rs.d_proj_tmp, direct_attn_res ? rs.d_x : nullptr, M, 2 * l, use_ll16);
            pt1(8);  // NVLink_AR_Attn

            if (!direct_attn_res && ffn_fq && (spec.n_embd % 128 == 0)) {
              pt0();
              const bool need_xq = !skip_int8_xq(r);
              kern::gpu::launch_postnorm_res_and_fitq_act(
                  rs.compute_stream, rs.d_x, spec.n_embd, rs.d_proj_tmp, spec.n_embd,
                  rt.d_post_attn_norm, post_eps, /*d_layer_scalar=*/nullptr,
                  rt.d_ffn_norm, spec.rms_eps, M, spec.n_embd, spec.norm_add_unit_offset,
                  layer_ffn_lora ? rs.d_x_norm : nullptr, spec.n_embd,
                  need_xq ? rs.d_xq : nullptr,
                  rs.d_x_rot,
                  rs.d_x_sum,
                  rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
                  ffn_vtq);
              ffn_pre_rotated = true;
              pt1(10);  // Fused PostAttnNorm+Res+FFNNorm+Rot
            } else {
              if (!direct_attn_res) {
                pt0();
                kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, rs.compute_stream>>>(
                    rs.d_x, spec.n_embd, rs.d_proj_tmp, spec.n_embd, nullptr, 0,
                    rt.d_post_attn_norm, nullptr, spec.n_embd, post_eps, spec.norm_add_unit_offset);
                pt1(9);  // PostNorm+Res
              }
              pt0();
              if (ffn_fq && (spec.n_embd % 128 == 0)) {
                const bool need_xq = !skip_int8_xq(r);
                kern::gpu::launch_rmsnorm_and_fitq_act(
                    rs.compute_stream, rs.d_x, spec.n_embd, rt.d_ffn_norm, spec.n_embd, M,
                    spec.rms_eps, spec.norm_add_unit_offset,
                    layer_ffn_lora ? rs.d_x_norm : nullptr, spec.n_embd, nullptr, 0,
                    need_xq ? rs.d_xq : nullptr,
                    rs.d_x_rot,
                    rs.d_x_sum,
                    rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
                    ffn_vtq);
                ffn_pre_rotated = true;
              } else {
                kern::gpu::k_rmsnorm_rows<<<M, 256, 0, rs.compute_stream>>>(
                    rs.d_x, spec.n_embd, rt.d_ffn_norm, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset,
                    rs.d_x_norm, spec.n_embd);
              }
              pt1(10);  // FFNNorm+Rot
            }
          }

          // ---- 2. FFN Sub-Layer (Column-Parallel Gate+Up + Local GLU + Row-Parallel Down) ----
          if (ffn_fq && !ffn_pre_rotated) {
            quant_fitq_act(r, rs.d_x_norm, spec.n_embd, M, spec.n_embd, ffn_vtq);
          }
          pt0();
          {
            kern::gpu::OutSeg4 gu_segs;
            gu_segs.y[0] = rs.d_gate_buf; gu_segs.end_row[0] = rt.ff_local; gu_segs.ldy[0] = rt.ff_local; gu_segs.scale[0] = rt.gate_scale2;
            gu_segs.y[1] = rs.d_up_buf;   gu_segs.end_row[1] = 2 * rt.ff_local; gu_segs.ldy[1] = rt.ff_local; gu_segs.scale[1] = rt.up_scale2;
            gu_segs.row_scales = rt.d_gu_row_scales;
            gu_segs.nseg = 2;
            linear_gpu_segs(r, rt.ffn_type, rt.d_gate_up, rt.rb_gu, 2 * rt.ff_local, spec.n_embd,
                            rs.d_x_norm, spec.n_embd, M, gu_segs, false, true, rt.gu_is_sp);
            if (layer_ffn_lora) {
              apply_lora_gpu(r, rt.lora_ffn_gate, rs.d_x_norm, spec.n_embd, rs.d_gate_buf, rt.ff_local, M);
              apply_lora_gpu(r, rt.lora_ffn_up, rs.d_x_norm, spec.n_embd, rs.d_up_buf, rt.ff_local, M);
            }
          }
          pt1(11);  // GateUp_Lin

          const bool down_fq = is_trellis128_type(rt.ffn_down_type);
          const bool down_vtq = is_vtq_type(rt.ffn_down_type);
          maybe_prefetch_vtq_strip0(r, rt.ffn_down_type, rt.d_down, spec.n_embd, rt.ff_local,
                                    spec.n_embd, rt.down_is_sp, is_prefill_chunk, M);

          pt0();
          const bool need_h_for_lora = !rt.lora_ffn_down.empty();
          if (down_fq && (rt.ff_local % 128 == 0) && !need_h_for_lora) {
            const bool need_xq = !skip_int8_xq(r);
            kern::gpu::launch_glu_and_fitq_act(
                rs.compute_stream, rs.d_gate_buf, rs.d_up_buf, M, rt.ff_local, spec.act == model::ActKind::GeGLU,
                nullptr, need_xq ? rs.d_xq : nullptr,
                rs.d_x_rot,
                rs.d_x_sum,
                rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
                down_vtq);
          } else {
            const int tot = M * rt.ff_local;
            kern::gpu::k_glu_activate<<<(tot + 255) / 256, 256, 0, rs.compute_stream>>>(
                rs.d_gate_buf, rs.d_up_buf, tot, spec.act == model::ActKind::GeGLU, rs.d_h_buf);
            if (down_fq) quant_fitq_act(r, rs.d_h_buf, rt.ff_local, M, rt.ff_local, down_vtq);
          }
          pt1(12);  // SwiGLU+Rot

          pt0();
          linear_gpu(r, rt.ffn_down_type, rt.d_down, rt.rb_down_local, spec.n_embd, rt.ff_local,
                     rs.d_h_buf, rt.ff_local, M, rs.d_ffn_accum, spec.n_embd,
                     /*accumulate=*/false, true, rt.down_is_sp, rt.down_scale2, rt.d_down_row_scales);
          if (need_h_for_lora) {
            apply_lora_gpu(r, rt.lora_ffn_down, rs.d_h_buf, rt.ff_local, rs.d_ffn_accum, spec.n_embd, M);
          }
          pt1(13);  // Down_Lin

          // Prefetch next layer's QKV+Gate strip-0 on `unpack_stream` BEFORE AllReduce+Norm for triple overlap!
          if (l + 1 < spec.n_layer) {
            const auto& nxt = rs.layers[static_cast<size_t>(l + 1)];
            const auto& nls = spec.layers[l + 1];
            const bool nxt_packed = is_prefill_chunk && (M >= 32) && (rs.d_w_full_f16 != nullptr) &&
                                    (rs.d_gate_buf != nullptr) && (nxt.qkvg_rows_local <= 2 * rs.max_ff_local) &&
                                    !nxt.has_attn_lora() &&
                                    (!nls.has_attn_gate || (is_trellis128_type(nxt.wo_type) && (nxt.q_local % 128 == 0)));
            maybe_prefetch_vtq_strip0(r, nxt.attn_type, nxt.d_qkvg, nxt.qkvg_rows_local, spec.n_embd,
                                      nxt_packed ? nxt.qkvg_rows_local : nxt.q_local,
                                      nxt.qkvg_is_sp, is_prefill_chunk, M);
          }

          int fused_tap_slot = -1;
          int num_taps = 0;
          if (allow_taps) {
            num_taps = static_cast<int>(tap_layer_ids.size());
            for (int ts = 0; ts < num_taps; ++ts) {
              if (tap_layer_ids[static_cast<size_t>(ts)] == l) {
                fused_tap_slot = ts;
                break;
              }
            }
          }

          const bool nxt_has_attn_lora = (l + 1 < spec.n_layer) && rs.layers[static_cast<size_t>(l + 1)].has_attn_lora();
          const bool nxt_has_engram =
              engram_step_active && (l + 1 < spec.n_layer) && rs.layers[static_cast<size_t>(l + 1)].has_engram_adapter;
          const bool can_fuse_next_attn =
              (!layer_has_ple) && (!nxt_has_attn_lora) && (!nxt_has_engram) && (l + 1 < spec.n_layer) &&
              is_trellis128_type(rs.layers[static_cast<size_t>(l + 1)].attn_type) &&
              (spec.n_embd % 128 == 0);
          const bool can_fuse_final =
              (!layer_has_ple) && (l + 1 == spec.n_layer) && (!skip_lm_head) && (!last_token_logits_only) &&
              is_trellis128_type(rs.head_type) && (spec.n_embd % 128 == 0);
          bool tap_already_captured = false;

          // NVLink AllReduce #2: fuse PostFFNNorm + Residual + LayerScalar + BF16 Tap + NextAttn/Final RMSNorm + FWHT!
          if (can_fuse_allreduce(r, M, use_ll16)) {
            const bool do_rot = can_fuse_next_attn || can_fuse_final;
            const float* next_w = can_fuse_next_attn ? rs.layers[static_cast<size_t>(l + 1)].d_attn_norm
                                                     : (can_fuse_final ? rs.d_output_norm : nullptr);
            const bool next_vtq = can_fuse_next_attn ? is_vtq_type(rs.layers[static_cast<size_t>(l + 1)].attn_type)
                                                     : (can_fuse_final ? is_vtq_type(rs.head_type) : false);
            pt0();
            allreduce_fused_tp2(r, rs.d_ffn_accum, M, 2 * l + 1, use_ll16,
                                ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr, post_eps,
                                layer_has_ple ? nullptr : rt.d_layer_scalar,
                                do_rot, next_w, spec.rms_eps, next_vtq,
                                (!layer_has_ple && fused_tap_slot >= 0) ? rs.d_tap_bf16 : nullptr,
                                layer_has_ple ? -1 : fused_tap_slot, num_taps);
            if (can_fuse_next_attn) next_attn_pre_rotated = true;
            if (can_fuse_final) final_pre_rotated = true;
            if (!layer_has_ple && fused_tap_slot >= 0) tap_already_captured = true;
            pt1(14);  // Fused NVLink_AR_FFN + PostFFNNorm + Res + Tap + NextAttnNorm + Rot
          } else {
            const bool direct_ffn_res = (!ls.has_post_ffn_norm) && (rt.d_layer_scalar == nullptr || layer_has_ple);
            pt0();
            allreduce_tp2(r, rs.d_ffn_accum, direct_ffn_res ? rs.d_x : nullptr, M, 2 * l + 1, use_ll16);
            pt1(14);  // NVLink_AR_FFN

            if (!direct_ffn_res) {
              if (can_fuse_next_attn) {
                pt0();
                const bool need_xq = !skip_int8_xq(r);
                kern::gpu::launch_postnorm_res_and_fitq_act(
                    rs.compute_stream, rs.d_x, spec.n_embd, rs.d_ffn_accum, spec.n_embd,
                    ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr, post_eps, rt.d_layer_scalar,
                    rs.layers[static_cast<size_t>(l + 1)].d_attn_norm, spec.rms_eps, M, spec.n_embd, spec.norm_add_unit_offset,
                    nullptr, spec.n_embd,
                    need_xq ? rs.d_xq : nullptr,
                    rs.d_x_rot,
                    rs.d_x_sum,
                    rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
                    is_vtq_type(rs.layers[static_cast<size_t>(l + 1)].attn_type));
                next_attn_pre_rotated = true;
                pt1(1);  // Fused PostFFNNorm+Res+NextAttnNorm+Rot
              } else if (can_fuse_final) {
                pt0();
                const bool need_xq = !skip_int8_xq(r);
                kern::gpu::launch_postnorm_res_and_fitq_act(
                    rs.compute_stream, rs.d_x, spec.n_embd, rs.d_ffn_accum, spec.n_embd,
                    ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr, post_eps, rt.d_layer_scalar,
                    rs.d_output_norm, spec.rms_eps, M, spec.n_embd, spec.norm_add_unit_offset,
                    nullptr, spec.n_embd,
                    need_xq ? rs.d_xq : nullptr,
                    rs.d_x_rot,
                    rs.d_x_sum,
                    rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
                    is_vtq_type(rs.head_type));
                final_pre_rotated = true;
                pt1(9);
              } else {
                pt0();
                kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, rs.compute_stream>>>(
                    rs.d_x, spec.n_embd, rs.d_ffn_accum, spec.n_embd, nullptr, 0,
                    ls.has_post_ffn_norm ? rt.d_post_ffn_norm : nullptr,
                    layer_has_ple ? nullptr : rt.d_layer_scalar, spec.n_embd, post_eps, spec.norm_add_unit_offset);
                pt1(9);
              }
            }
          }

          // Gemma-4 Small (E2B / E4B) Per-Layer Embedding Injection (replicated on both ranks, 0 extra NVLink comm!):
          if (layer_has_ple) {
            launch_fp32_gemm_nt(rs.compute_stream, rs.d_x, spec.n_embd, rt.d_ple_inp_gate, spec.n_embd,
                                           rs.d_ple_gate, spec.ple_dim, M, spec.ple_dim, spec.n_embd, 1.0f, false);
            const int ptot = M * spec.ple_dim;
            kern::gpu::k_ple_gelu_mul_slice<<<(ptot + 255) / 256, 256, 0, rs.compute_stream>>>(rs.d_ple_gate, rs.d_ple_all, M, spec.n_layer, l, spec.ple_dim);
            launch_fp32_gemm_nt(rs.compute_stream, rs.d_ple_gate, spec.ple_dim, rt.d_ple_proj, spec.ple_dim,
                                           rs.d_proj_tmp, spec.n_embd, M, spec.n_embd, spec.ple_dim, 1.0f, false);
            kern::gpu::k_sublayer_postnorm_residual<<<M, 256, 0, rs.compute_stream>>>(
                rs.d_x, spec.n_embd, rs.d_proj_tmp, spec.n_embd, nullptr, 0,
                rt.d_ple_post_norm, rt.d_layer_scalar, spec.n_embd, post_eps, spec.norm_add_unit_offset);
          }

          // Capture any unfused target taps on BOTH ranks (e.g. non-P2P host link or duplicate tap slots)
          if (allow_taps) {
            const int tap_tot = M * spec.n_embd;
            for (int ts = 0; ts < num_taps; ++ts) {
              if (tap_layer_ids[static_cast<size_t>(ts)] == l) {
                if (tap_already_captured && ts == fused_tap_slot) continue;
                k_tp2_pack_layer_tap_bf16<<<(tap_tot + 255) / 256, 256, 0, rs.compute_stream>>>(
                    rs.d_x, spec.n_embd, M, ts, num_taps, rs.d_tap_bf16);
              }
            }
          }
        }

        // ---- 3. Final Norm + Vocab-Sharded LM Head ----
        pt0();
        if (!skip_lm_head && rs.head_local_rows > 0) {
          const int logit_rows = last_token_logits_only ? 1 : M;
          const float* d_final_in = last_token_logits_only ? (rs.d_x + static_cast<size_t>(M - 1) * spec.n_embd) : rs.d_x;
          const bool head_fq = is_trellis128_type(rs.head_type);
          const bool head_vtq = is_vtq_type(rs.head_type);
          if (!final_pre_rotated) {
            if (head_fq && (spec.n_embd % 128 == 0)) {
              const bool need_xq = !skip_int8_xq(r);
              kern::gpu::launch_rmsnorm_and_fitq_act(
                  rs.compute_stream, d_final_in, spec.n_embd, rs.d_output_norm, spec.n_embd, logit_rows,
                  spec.rms_eps, spec.norm_add_unit_offset,
                  nullptr, spec.n_embd, nullptr, 0,
                  need_xq ? rs.d_xq : nullptr,
                  rs.d_x_rot,
                  rs.d_x_sum,
                  rs.use_wmma_fp16 ? rs.d_x_rot_f16 : nullptr,
                  head_vtq);
            } else {
              kern::gpu::k_rmsnorm_rows<<<logit_rows, 256, 0, rs.compute_stream>>>(
                  d_final_in, spec.n_embd, rs.d_output_norm, spec.n_embd, spec.rms_eps, spec.norm_add_unit_offset,
                  rs.d_x_norm, spec.n_embd);
              if (head_fq) quant_fitq_act(r, rs.d_x_norm, spec.n_embd, logit_rows, spec.n_embd, head_vtq);
            }
          }
          linear_gpu(r, rs.head_type, rs.d_output_head, rs.head_rb, rs.head_local_rows, spec.n_embd,
                     rs.d_x_norm, spec.n_embd, logit_rows, rs.d_logits, rs.head_local_rows, false, false, rs.head_is_sp,
                     rs.head_scale2, rs.d_head_row_scales);
          pt1(15);  // LMHead_Lin

          pt0();
          if (want_top20) {
            kern::gpu::launch_logit_softcap_and_topk20(
                rs.compute_stream, rs.d_logits, logit_rows, rs.head_local_rows,
                spec.final_logit_softcap, spec.output_multiplier,
                need_host_logits, rs.d_top20_s1_val, rs.d_top20_s1_idx,
                rs.d_top20_val, rs.d_top20_idx, rs.d_argmax);
          } else {
            kern::gpu::launch_logit_softcap_and_argmax(
                rs.compute_stream, rs.d_logits, logit_rows, rs.head_local_rows,
                spec.final_logit_softcap, rs.d_argmax, spec.output_multiplier,
                need_scaled_logits, rs.d_argmax_pval, rs.d_argmax_pidx, rs.d_argmax_val);
          }
          pt1(16);  // Argmax/Top20
        } else {
          pt1(15);
        }

        if (r == 0) {
          if (!is_prefill_chunk) {
            if (prof_now) {
              dec_prof_steps += 1;
              dec_prof_last_m = M;
            }
          } else if (prof_now) {
            pf_prof_chunks += 1;
            pf_prof_tokens += M;
          }
        }
      };

      if (action == GraphAction::Replay) {
        rank_launch_err[r] = cudaGraphLaunch(rs.decode_graphs[static_cast<size_t>(graph_idx)].exec, rs.compute_stream);
        if (rank_launch_err[r] != cudaSuccess) (void)cudaGetLastError();
        exec->host_barrier(r);
        cudaError_t fatal_err = cudaSuccess;
        bool any_oom = false;
        for (int k = 0; k < world; ++k) {
          if (rank_launch_err[k] == cudaErrorMemoryAllocation) any_oom = true;
          else if (rank_launch_err[k] != cudaSuccess && fatal_err == cudaSuccess) fatal_err = rank_launch_err[k];
        }
        if (fatal_err != cudaSuccess) {
          AXD_TP2_CK(fatal_err);
        }
        if (any_oom) {
          if (rank_launch_err[r] == cudaErrorMemoryAllocation) emit_gpu_forward();
          AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
          for (auto& g : rs.decode_graphs) {
            if (g.exec) (void)cudaGraphExecDestroy(g.exec);
          }
          rs.decode_graphs.clear();
          if (r == 0) cuda_graph_disabled = true;
          exec->host_barrier(r);
        }
      } else if (action == GraphAction::CaptureAndLaunch) {
#if defined(CX_ARCH_PACK_HOPPER)
        vx::arch::hopper::prealloc_hopper_fa3_splitkv_scratch(rs.dev, rs.compute_stream);
#endif
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t gexec = nullptr;
        {
          vx::gpu::ScopedStreamCapture cap(rs.compute_stream);
          if (cap.active) {
            bool body_ok = false;
            try {
              emit_gpu_forward();
              body_ok = true;
            } catch (...) {
              body_ok = false;
            }
            const cudaError_t cap_end = cap.end(&graph);
            if (body_ok && cap_end == cudaSuccess && graph != nullptr) {
              if (cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0) != cudaSuccess) {
                gexec = nullptr;
              }
            }
            if (graph != nullptr) (void)cudaGraphDestroy(graph);
          }
        }
        if (!gexec) {
          (void)cudaGetLastError();
          capture_failed.store(true, std::memory_order_release);
        }
        exec->host_barrier(r);
        if (!capture_failed.load(std::memory_order_acquire)) {
          rank_launch_err[r] = cudaGraphLaunch(gexec, rs.compute_stream);
          if (rank_launch_err[r] != cudaSuccess) (void)cudaGetLastError();
          exec->host_barrier(r);
          cudaError_t fatal_err = cudaSuccess;
          bool any_oom = false;
          for (int k = 0; k < world; ++k) {
            if (rank_launch_err[k] == cudaErrorMemoryAllocation) any_oom = true;
            else if (rank_launch_err[k] != cudaSuccess && fatal_err == cudaSuccess) fatal_err = rank_launch_err[k];
          }
          if (fatal_err != cudaSuccess) {
            (void)cudaGraphExecDestroy(gexec);
            AXD_TP2_CK(fatal_err);
          }
          if (any_oom) {
            if (rank_launch_err[r] == cudaErrorMemoryAllocation) emit_gpu_forward();
            AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
            (void)cudaGraphExecDestroy(gexec);
            for (auto& g : rs.decode_graphs) {
              if (g.exec) (void)cudaGraphExecDestroy(g.exec);
            }
            rs.decode_graphs.clear();
            if (r == 0) cuda_graph_disabled = true;
            exec->host_barrier(r);
          } else {
            rs.decode_graphs[static_cast<size_t>(graph_idx)].exec = gexec;
          }
        } else {
          if (gexec) (void)cudaGraphExecDestroy(gexec);
          AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
          for (auto& g : rs.decode_graphs) {
            if (g.exec) (void)cudaGraphExecDestroy(g.exec);
          }
          rs.decode_graphs.clear();
          if (r == 0) cuda_graph_disabled = true;
          exec->host_barrier(r);
          emit_gpu_forward();
        }
      } else {
        emit_gpu_forward();
      }

      // 1-Trip fused D2H + StreamSync + parallel pinned-to-host logits copy (eliminates extra run_both & pageable D2H!)
      if (fetch.sync) {
        if (!skip_lm_head && rs.head_local_rows > 0) {
          const int lr = (fetch.logit_rows > 0) ? fetch.logit_rows : (last_token_logits_only ? 1 : M);
          if (fetch.fetch_top20) {
            const size_t k_cnt = static_cast<size_t>(lr) * kern::gpu::kTopK20;
            AXD_TP2_CK(cudaMemcpyAsync(rs.h_top20_val_pin, rs.d_top20_val,
                                       k_cnt * sizeof(float), cudaMemcpyDeviceToHost, rs.compute_stream));
            AXD_TP2_CK(cudaMemcpyAsync(rs.h_top20_idx_pin, rs.d_top20_idx,
                                       k_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, rs.compute_stream));
          } else if (fetch.fetch_argmax) {
            AXD_TP2_CK(cudaMemcpyAsync(rs.h_argmax_pin, rs.d_argmax,
                                       static_cast<size_t>(lr) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, rs.compute_stream));
            AXD_TP2_CK(cudaMemcpyAsync(rs.h_argmax_val_pin, rs.d_argmax_val,
                                       static_cast<size_t>(lr) * sizeof(float),
                                       cudaMemcpyDeviceToHost, rs.compute_stream));
          }
          if (!serial_logits_d2h && fetch.logits_out && rs.h_logits_pin) {
            AXD_TP2_CK(cudaMemcpyAsync(rs.h_logits_pin, rs.d_logits,
                                       static_cast<size_t>(lr) * static_cast<size_t>(rs.head_local_rows) * sizeof(float),
                                       cudaMemcpyDeviceToHost, rs.compute_stream));
          }
        }
        if (rs.d_timeout_flag && rs.h_timeout_pin) {
          AXD_TP2_CK(cudaMemcpyAsync(rs.h_timeout_pin, rs.d_timeout_flag, sizeof(uint32_t),
                                     cudaMemcpyDeviceToHost, rs.compute_stream));
        }
        AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
        rs.embd_raw_copy_pending = false;
        const bool timed_out_r = (rs.h_timeout_pin && *rs.h_timeout_pin != 0u);
        if (serial_logits_d2h) {
          struct TurnGuard {
            std::atomic<int>& turn;
            std::atomic<bool>& abort;
            int my_rank;
            bool released = false;
            void release() {
              if (!released) {
                released = true;
                turn.store(my_rank + 1, std::memory_order_release);
              }
            }
            ~TurnGuard() {
              if (!released) {
                abort.store(true, std::memory_order_release);
                turn.store(my_rank + 1, std::memory_order_release);
              }
            }
          } turn_guard{logits_d2h_turn, logits_d2h_abort, r};

          while (logits_d2h_turn.load(std::memory_order_acquire) < r) {
            if (logits_d2h_abort.load(std::memory_order_acquire) || exec->aborted()) break;
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
          }
          if (!logits_d2h_abort.load(std::memory_order_acquire) && !exec->aborted() &&
              !timed_out_r && rs.h_logits_pin && rs.head_local_rows > 0) {
            const int lr = (fetch.logit_rows > 0) ? fetch.logit_rows : (last_token_logits_only ? 1 : M);
            AXD_TP2_CK(cudaMemcpyAsync(rs.h_logits_pin, rs.d_logits,
                                       static_cast<size_t>(lr) * static_cast<size_t>(rs.head_local_rows) * sizeof(float),
                                       cudaMemcpyDeviceToHost, rs.compute_stream));
            AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
          }
          turn_guard.release();
        }
        if (!timed_out_r && !logits_d2h_abort.load(std::memory_order_acquire) && !exec->aborted() &&
            !skip_lm_head && fetch.logits_out && rs.h_logits_pin && rs.head_local_rows > 0) {
          const int lr = (fetch.logit_rows > 0) ? fetch.logit_rows : (last_token_logits_only ? 1 : M);
          const size_t row_b = static_cast<size_t>(rs.head_local_rows) * sizeof(float);
          for (int m = 0; m < lr; ++m) {
            std::memcpy(fetch.logits_out + static_cast<size_t>(m) * spec.n_vocab + rs.head_vocab_off,
                        rs.h_logits_pin + static_cast<size_t>(m) * rs.head_local_rows,
                        row_b);
          }
        }
      }
    });

    if (fetch.sync) {
      check_and_handle_timeout("forward_body");
    }
  }

  void check_and_handle_timeout(const char* caller) {
    bool any_timeout = false;
    std::string flags_str;
    for (int r = 0; r < world; ++r) {
      const uint32_t tr = rk[r].h_timeout_pin ? *rk[r].h_timeout_pin : 0u;
      if (tr != 0u) any_timeout = true;
      if (r > 0) flags_str += ", ";
      flags_str += "r" + std::to_string(r) + "=" + std::to_string(tr);
    }
    if (!any_timeout) return;
    const int n_peers = world - 1;
    std::array<cudaError_t, kMaxTpWorld> rank_err = {};
    rank_err.fill(cudaSuccess);
    auto record_err = [](cudaError_t& slot, cudaError_t e) {
      if (e != cudaSuccess && slot == cudaSuccess) slot = e;
    };
    exec->run_all([&](int r) {
      if (rk[r].compute_stream) record_err(rank_err[r], cudaStreamSynchronize(rk[r].compute_stream));
      for (int p = 0; p < n_peers; ++p) {
        if (rk[r].comm_streams[p]) record_err(rank_err[r], cudaStreamSynchronize(rk[r].comm_streams[p]));
      }
    });
    clear_decode_graphs();
    if (h_ll8_shared != nullptr) {
      std::memset(h_ll8_shared, 0, host_ll8_bytes());
    }
    if (h_torq_flag_shared != nullptr) {
      std::memset(h_torq_flag_shared, 0, host_flag_bytes());
    }
    exec->run_all([&](int r) {
      auto& rs = rk[r];
      if (rs.d_row_bars) {
        record_err(rank_err[r], cudaMemsetAsync(rs.d_row_bars, 0, row_bar_bytes(), rs.compute_stream));
      }
      for (int p = 0; p < n_peers; ++p) {
        if (rs.d_comm_data[p]) {
          record_err(rank_err[r], cudaMemsetAsync(rs.d_comm_data[p], 0, comm_data_bytes(), rs.compute_stream));
        }
        if (rs.d_comm_flag[p]) {
          record_err(rank_err[r], cudaMemsetAsync(rs.d_comm_flag[p], 0, comm_flag_bytes(), rs.compute_stream));
        }
      }
      if (rs.d_timeout_flag) {
        record_err(rank_err[r], cudaMemsetAsync(rs.d_timeout_flag, 0, sizeof(uint32_t), rs.compute_stream));
      }
      if (rs.compute_stream) record_err(rank_err[r], cudaStreamSynchronize(rs.compute_stream));
      if (rs.h_timeout_pin) *rs.h_timeout_pin = 0u;
      rs.embd_raw_copy_pending = false;
    });
    std::string cleanup_err;
    for (int r = 0; r < world; ++r) {
      if (rank_err[r] != cudaSuccess) {
        if (!cleanup_err.empty()) cleanup_err += ", ";
        cleanup_err += "r" + std::to_string(r) + "=" + cudaGetErrorString(rank_err[r]);
      }
    }
    std::fill(slot_seq_len.begin(), slot_seq_len.end(), 0);
    std::fill(slot_max_seq_since_reset.begin(), slot_max_seq_since_reset.end(), 0);
    std::fill(slot_swa_valid_from.begin(), slot_swa_valid_from.end(), 0);
    std::fill(slot_had_mm.begin(), slot_had_mm.end(), 0u);
    invalidate_all_idle_swa();
    kv_pool.reset_all();
    page_table_dirty = true;
    last_tree_m = 0;
    last_tree_slot = -1;
    if (!cleanup_err.empty()) {
      vx::fail_kv_invalidated("Tp2Impl::{}: TP={} collective peer wait timed out ({}); "
                              "recovery CUDA error(s): {}",
                              caller, world, flags_str, cleanup_err);
    }
    vx::fail_kv_invalidated("Tp2Impl::{}: TP={} collective peer wait timed out ({}); "
                            "row barriers, inboxes, KV state, and decode graphs reset",
                            caller, world, flags_str);
  }

  void merge_sharded_argmax(int M, int32_t* out_argmax) const {
    for (int m = 0; m < M; ++m) {
      float best_val = -std::numeric_limits<float>::infinity();
      int32_t best_id = 0;
      bool have = false;
      for (int r = 0; r < world; ++r) {
        if (rk[r].head_local_rows <= 0) continue;
        const float vr = rk[r].h_argmax_val_pin[m];
        const int32_t idr = rk[r].head_vocab_off + rk[r].h_argmax_pin[m];
        if (!have || vr > best_val || (vr == best_val && idr < best_id)) {
          best_val = vr;
          best_id = idr;
          have = true;
        }
      }
      out_argmax[m] = best_id;
    }
  }

  void merge_sharded_top20(int M, Top20Row* top20_out, int32_t* argmax_out) const {
    constexpr int K = Top20Row::kK;
    for (int m = 0; m < M; ++m) {
      int ptr[kMaxTpWorld] = {0, 0, 0, 0};
      for (int k = 0; k < K; ++k) {
        int best_r = -1;
        float best_val = -1e38f;
        int32_t best_id = -1;
        for (int r = 0; r < world; ++r) {
          if (rk[r].head_local_rows <= 0 || ptr[r] >= K) continue;
          const int32_t loc_id = rk[r].h_top20_idx_pin[static_cast<size_t>(m) * K + ptr[r]];
          if (loc_id < 0) continue;
          const float vr = rk[r].h_top20_val_pin[static_cast<size_t>(m) * K + ptr[r]];
          const int32_t gid = rk[r].head_vocab_off + loc_id;
          if (best_r < 0 || vr > best_val || (vr == best_val && gid < best_id)) {
            best_r = r;
            best_val = vr;
            best_id = gid;
          }
        }
        if (best_r >= 0) {
          top20_out[m].vals[k] = best_val;
          top20_out[m].ids[k] = best_id;
          ++ptr[best_r];
        } else {
          top20_out[m].vals[k] = -1e38f;
          top20_out[m].ids[k] = -1;
        }
      }
      if (argmax_out) {
        argmax_out[m] = (top20_out[m].ids[0] >= 0) ? top20_out[m].ids[0] : 0;
      }
    }
  }
};



class GgufTpEngineBackend final : public EngineBackend {
 public:
  GgufTpEngineBackend(const ref::RawDenseWeights& weights,
                      const plan::SplitPlan& split_plan,
                      const EngineConfig& cfg)
      : st_(std::make_unique<GgufTpState>(weights, split_plan, cfg)) {}

  ~GgufTpEngineBackend() override = default;

  void reset_kv() override { reset_slot_kv(0); }
  void truncate_kv(int new_seq_len) override { truncate_slot_kv(0, new_seq_len); }
  bool can_reuse_kv_prefix(int prefix_len) const override { return can_reuse_slot_kv_prefix(0, prefix_len); }
  int seq_len() const override { return slot_seq_len(0); }
  int max_slots() const override { return st_->num_slots; }

  void reset_slot_mu(int slot_id) {
    if (st_->kv_xq_bits <= 0) return;
    st_->slot_mu_frozen[static_cast<size_t>(slot_id)] = 0u;
    st_->exec->run_all([&](int r) {
      auto& rs = st_->rk[r];
      for (int l = 0; l < st_->spec.n_layer; ++l) {
        const auto& rt = rs.layers[static_cast<size_t>(l)];
        const size_t kv_d = static_cast<size_t>(rt.kv_local);
        const size_t off = static_cast<size_t>(slot_id) * kv_d;
        const size_t nb = kv_d * sizeof(float);
        if (rt.d_xq_kv_mu_k) AXD_TP2_CK(cudaMemsetAsync(rt.d_xq_kv_mu_k + off, 0, nb, rs.compute_stream));
        if (rt.d_xq_kv_mu_v) AXD_TP2_CK(cudaMemsetAsync(rt.d_xq_kv_mu_v + off, 0, nb, rs.compute_stream));
      }
    });
  }

  void commit_slot_kv_tokens(int slot_id, int start_pos,
                             std::span<const int32_t> toks,
                             std::span<const uint64_t> mm_tags = {}) {
    if (st_->kv_xq_bits > 0 || st_->slot_had_mm[static_cast<size_t>(slot_id)] != 0u) {
      // XQ-KV v2 stores per-request mean-centered keys/values, and multimodal requests inject
      // image embeddings over identical `<image_pad>` token IDs (`mm_tag = 0`); never seal or
      // deduplicate physical pages across requests.
      st_->kv_pool.advance_seq_len_unhashed(slot_id, start_pos + static_cast<int>(toks.size()));
    } else {
      st_->kv_pool.commit_tokens(slot_id, start_pos, toks, mm_tags);
    }
  }

  void reset_slot_kv(int slot_id) override {
    st_->validate_slot_id(slot_id, "reset_slot_kv");
    st_->slot_seq_len[static_cast<size_t>(slot_id)] = 0;
    st_->slot_max_seq_since_reset[static_cast<size_t>(slot_id)] = 0;
    st_->slot_swa_valid_from[static_cast<size_t>(slot_id)] = 0;
    st_->slot_had_mm[static_cast<size_t>(slot_id)] = 0u;
    if (static_cast<size_t>(slot_id) < st_->prefill_tap_min_pos_per_slot.size()) {
      st_->prefill_tap_min_pos_per_slot[static_cast<size_t>(slot_id)] = st_->prefill_tap_min_pos;
    }
    st_->invalidate_idle_swa(slot_id);
    reset_slot_mu(slot_id);
    if (st_->has_engram_adapter || st_->any_sliding_layers) {
      st_->slot_tok_history[static_cast<size_t>(slot_id)].clear();
    }
    st_->kv_pool.release_slot(slot_id);
    st_->page_table_dirty = true;
    if (st_->last_tree_slot == slot_id) {
      st_->last_tree_m = 0;
      st_->last_tree_slot = -1;
    }
    if (last_batch_tree_slot_ == slot_id) {
      last_batch_tree_slot_ = -1;
    }
  }

  void truncate_slot_kv(int slot_id, int new_seq_len) override {
    st_->validate_slot_id(slot_id, "truncate_slot_kv");
    int& sl = st_->slot_seq_len[static_cast<size_t>(slot_id)];
    sl = std::clamp(new_seq_len, 0, sl);
    if (sl == 0) {
      reset_slot_mu(slot_id);
      st_->slot_had_mm[static_cast<size_t>(slot_id)] = 0u;
    }
    st_->invalidate_idle_swa(slot_id);
    if (st_->has_engram_adapter || st_->any_sliding_layers) {
      auto& hist = st_->slot_tok_history[static_cast<size_t>(slot_id)];
      if (hist.size() > static_cast<size_t>(sl)) hist.resize(static_cast<size_t>(sl));
    }
    st_->kv_pool.truncate_slot(slot_id, sl);
    st_->page_table_dirty = true;
    if (st_->last_tree_slot == slot_id) {
      st_->last_tree_m = 0;
      st_->last_tree_slot = -1;
    }
    if (last_batch_tree_slot_ == slot_id) {
      last_batch_tree_slot_ = -1;
    }
  }

  bool can_reuse_slot_kv_prefix(int slot_id, int prefix_len) const override {
    st_->validate_slot_id(slot_id, "can_reuse_slot_kv_prefix");
    const size_t sid = static_cast<size_t>(slot_id);
    if (st_->slot_had_mm[sid] != 0u) return false;
    return st_->swa_window_intact(st_->slot_seq_len[sid], st_->slot_max_seq_since_reset[sid],
                                  st_->slot_swa_valid_from[sid], prefix_len);
  }

  int slot_seq_len(int slot_id) const override {
    st_->validate_slot_id(slot_id, "slot_seq_len");
    return st_->slot_seq_len[static_cast<size_t>(slot_id)];
  }

  int max_logit_rows() const override { return st_->logit_row_cap; }
  int max_eval_batch_tokens() const override { return kMaxSpecWindow; }
  int device() const override { return st_->rk[0].dev; }
  bool uses_int8_kv() const override { return st_->kv_int8; }
  bool uses_fp4_kv() const override { return false; }
  int kv_xq_bits() const override { return st_->kv_xq_bits; }
  bool uses_paged_kv() const override { return st_->num_slots > 1; }

  PagedKvStats paged_kv_stats() const override {
    const auto ps = st_->kv_pool.stats();
    PagedKvStats out{};
    out.blocks_total = ps.total_blocks;
    out.blocks_active = ps.allocated_blocks;
    out.blocks_cached = ps.cached_free_blocks;
    out.blocks_free = std::max(0, ps.total_blocks - ps.allocated_blocks - ps.cached_free_blocks);
    out.prefix_hit_blocks = ps.prefix_hit_blocks;
    out.prefix_hit_tokens = ps.prefix_hit_blocks * static_cast<uint64_t>(ps.block_size);
    out.block_allocs = ps.prefix_miss_blocks;
    return out;
  }

  int slot_allocated_kv_blocks(int slot_id) const override {
    st_->validate_slot_id(slot_id, "slot_allocated_kv_blocks");
    return (st_->num_slots > 1) ? st_->kv_pool.slot_num_blocks(slot_id) : 0;
  }

  int prepare_slot_prefix(int slot_id, std::span<const int32_t> prompt_tokens, bool allow_prefix_share) override {
    st_->validate_slot_id(slot_id, "prepare_slot_prefix");
    const size_t sid = static_cast<size_t>(slot_id);
    if (st_->kv_xq_bits > 0 || st_->slot_had_mm[sid] != 0u) allow_prefix_share = false;
    if (!allow_prefix_share || prompt_tokens.size() <= static_cast<size_t>(kKvPageSize)) {
      reset_slot_kv(slot_id);
      return 0;
    }
    std::vector<int32_t> matched_blocks;
    int matched_toks = st_->kv_pool.match_shared_prefix(prompt_tokens, {}, matched_blocks);
    if (matched_toks <= 0) {
      reset_slot_kv(slot_id);
      return 0;
    }
    int reused_valid_from = 0;
    int reused_max_seq = matched_toks;
    if (st_->any_sliding_layers) {
      auto live_slot_matches = [&](int s) -> bool {
        const size_t su = static_cast<size_t>(s);
        if (st_->slot_had_mm[su] != 0u) return false;
        if (st_->slot_seq_len[su] < matched_toks) return false;
        if (!can_reuse_slot_kv_prefix(s, matched_toks)) return false;
        const auto& hist = st_->slot_tok_history[su];
        if (hist.size() < static_cast<size_t>(matched_toks) ||
            !std::equal(prompt_tokens.begin(), prompt_tokens.begin() + matched_toks, hist.begin())) {
          return false;
        }
        for (size_t b = 0; b < matched_blocks.size(); ++b) {
          if (st_->kv_pool.phys_block(s, static_cast<int>(b)) != matched_blocks[b]) return false;
        }
        return true;
      };
      auto idle_slot_matches = [&](int s) -> bool {
        const size_t su = static_cast<size_t>(s);
        if (st_->idle_swa_valid[su] == 0u) return false;
        if (st_->idle_swa_seq_len[su] < matched_toks) return false;
        if (!st_->swa_window_intact(st_->idle_swa_seq_len[su], st_->idle_swa_max_seq[su],
                                    st_->idle_swa_valid_from[su], matched_toks)) {
          return false;
        }
        const auto& gblks = st_->idle_swa_global_blocks[su];
        if (gblks.size() < matched_blocks.size() ||
            !std::equal(matched_blocks.begin(), matched_blocks.end(), gblks.begin())) {
          return false;
        }
        const auto& toks = st_->idle_swa_tokens[su];
        if (toks.size() < static_cast<size_t>(matched_toks) ||
            !std::equal(prompt_tokens.begin(), prompt_tokens.begin() + matched_toks, toks.begin())) {
          return false;
        }
        return true;
      };

      // Check `slot_id` itself FIRST for zero-D2D-copy SWA reuse (idle snapshot or live slot).
      if (idle_slot_matches(slot_id)) {
        reused_valid_from = st_->idle_swa_valid_from[sid];
        reused_max_seq = std::max(st_->idle_swa_max_seq[sid], matched_toks);
      } else if (live_slot_matches(slot_id)) {
        reused_valid_from = st_->slot_swa_valid_from[sid];
        reused_max_seq = std::max(st_->slot_max_seq_since_reset[sid], matched_toks);
      } else {
        int donor_slot = -1;
        for (int s = 0; s < st_->num_slots; ++s) {
          if (s == slot_id) continue;
          if (live_slot_matches(s)) {
            donor_slot = s;
            break;
          }
        }
        if (donor_slot < 0) {
          for (int s = 0; s < st_->num_slots; ++s) {
            if (s == slot_id) continue;
            if (idle_slot_matches(s)) {
              donor_slot = s;
              break;
            }
          }
        }
        if (donor_slot < 0) {
          reset_slot_kv(slot_id);
          return 0;
        }
        st_->copy_swa_window_from_donor_both(donor_slot, slot_id, matched_toks, reused_valid_from);
        reused_max_seq = matched_toks;
      }
    }
    st_->invalidate_idle_swa(slot_id);
    st_->slot_had_mm[sid] = 0u;
    st_->kv_pool.attach_prefix_blocks(slot_id, matched_blocks, prompt_tokens, {});
    st_->slot_seq_len[sid] = matched_toks;
    st_->slot_max_seq_since_reset[sid] = reused_max_seq;
    st_->slot_swa_valid_from[sid] = reused_valid_from;
    if (st_->has_engram_adapter || st_->any_sliding_layers) {
      auto& hist = st_->slot_tok_history[sid];
      const size_t keep = std::min<size_t>(static_cast<size_t>(matched_toks), prompt_tokens.size());
      hist.assign(prompt_tokens.begin(), prompt_tokens.begin() + static_cast<std::ptrdiff_t>(keep));
    }
    st_->page_table_dirty = true;
    if (st_->last_tree_slot == slot_id) {
      st_->last_tree_m = 0;
      st_->last_tree_slot = -1;
    }
    if (last_batch_tree_slot_ == slot_id) {
      last_batch_tree_slot_ = -1;
    }
    return matched_toks;
  }

  void commit_slot_prefix_tokens(int slot_id, std::span<const int32_t> /*tokens*/, bool cacheable) override {
    st_->validate_slot_id(slot_id, "commit_slot_prefix_tokens");
    if (!cacheable) {
      st_->slot_had_mm[static_cast<size_t>(slot_id)] = 1u;
    }
    // Full 16-token pages are already committed and sealed during prefill_slot / decode
    // unless XQ-KV v2 or multimodal/uncacheable slots (`slot_had_mm`) disabled prefix hashing.
  }

  void release_slot_kv(int slot_id) override {
    st_->validate_slot_id(slot_id, "release_slot_kv");
    const size_t sid = static_cast<size_t>(slot_id);
    const bool keep_idle_swa =
        st_->any_sliding_layers && (st_->kv_xq_bits == 0) && (st_->slot_had_mm[sid] == 0u) &&
        (st_->slot_seq_len[sid] > 0);
    int snap_seq = 0;
    int snap_max_seq = 0;
    int snap_valid_from = 0;
    std::vector<int32_t> snap_blocks;
    std::vector<int32_t> snap_tokens;
    if (keep_idle_swa) {
      snap_seq = st_->slot_seq_len[sid];
      snap_max_seq = st_->slot_max_seq_since_reset[sid];
      snap_valid_from = st_->slot_swa_valid_from[sid];
      snap_blocks = st_->kv_pool.get_slot_pages(slot_id);
      snap_tokens = st_->slot_tok_history[sid];
    }
    reset_slot_kv(slot_id);
    if (keep_idle_swa && !snap_blocks.empty() && snap_tokens.size() >= static_cast<size_t>(snap_seq)) {
      st_->idle_swa_valid[sid] = 1u;
      st_->idle_swa_seq_len[sid] = snap_seq;
      st_->idle_swa_max_seq[sid] = snap_max_seq;
      st_->idle_swa_valid_from[sid] = snap_valid_from;
      st_->idle_swa_global_blocks[sid] = std::move(snap_blocks);
      st_->idle_swa_tokens[sid] = std::move(snap_tokens);
    }
  }

  const model::DenseModelSpec& spec() const override { return st_->spec; }
  const plan::SplitPlan& split_plan() const override { return st_->plan; }
  const EngineStats& stats() const override { return st_->stats; }
  int max_batch_tokens() const override { return st_->max_batch; }

  int tp_world() const override { return st_->world; }
  int tp_device(int rank) const override {
    return (rank >= 0 && rank < st_->world) ? st_->rk[rank].dev : -1;
  }
  bool tp_p2p_active() const override { return st_->p2p_active; }
  std::string tp_link_label() const override {
    switch (st_->transport) {
      case TpCommTransport::NvLinkTorq: return "nvlink-torq";
      case TpCommTransport::PcieP2pLl8: return "pcie-p2p-ll8";
      case TpCommTransport::HostMailboxLl8: return "host-mailbox-ll8";
    }
    return "host-mailbox-ll8";
  }
  DualRankExecutor* tp2_executor() const override { return st_->exec.get(); }
  bool supports_dflash() const override { return true; }

  SharedHeadView shared_output_head() const override {
    if (st_->rk[0].head_alloc_rows != st_->spec.n_vocab) {
      vx::fail("GgufTpEngineBackend::shared_output_head: rank 0 only allocated {} / {} head rows "
               "(set EngineConfig::tp_keep_full_head_on_rank0=true)",
               st_->rk[0].head_alloc_rows, st_->spec.n_vocab);
    }
    SharedHeadView v;
    v.device = st_->rk[0].dev;
    v.d_weight = st_->rk[0].d_output_head;
    v.type = st_->rk[0].head_type;
    v.row_bytes = st_->rk[0].head_rb;
    v.n_vocab = st_->spec.n_vocab;
    v.n_embd = st_->spec.n_embd;
    v.fitq_sp = st_->rk[0].head_is_sp;
    v.scale2 = st_->rk[0].head_scale2;
    v.d_row_scales = st_->rk[0].d_head_row_scales;
    return v;
  }

  SharedHeadView shared_output_head_rank(int rank) const override {
    if (rank == 0 && st_->rk[0].head_alloc_rows == st_->spec.n_vocab) {
      return shared_output_head();
    }
    return shared_output_head_shard(rank, nullptr);
  }

  SharedHeadView shared_output_head_shard(int rank, int* out_v0 = nullptr) const override {
    if (rank < 0 || rank >= st_->world) {
      if (out_v0) *out_v0 = 0;
      return SharedHeadView{};
    }
    const auto& rs = st_->rk[rank];
    if (out_v0) *out_v0 = rs.head_vocab_off;
    SharedHeadView v;
    v.device = rs.dev;
    v.d_weight = rs.d_output_head;
    v.type = rs.head_type;
    v.row_bytes = rs.head_rb;
    v.n_vocab = rs.head_local_rows;
    v.n_embd = st_->spec.n_embd;
    v.fitq_sp = rs.head_is_sp;
    v.scale2 = rs.head_scale2;
    v.d_row_scales = rs.d_head_row_scales;
    return v;
  }

  void dequant_token_embedding(int32_t token_id, float* out_f32, float scale) const override {
    if (token_id < 0 || token_id >= st_->spec.n_vocab) {
      vx::fail("GgufTpEngineBackend::dequant_token_embedding: token_id {} out of [0, {})",
               token_id, st_->spec.n_vocab);
    }
    vx::quant::dequant_row_scaled(
        st_->embd_type,
        st_->h_token_embd.data() + static_cast<size_t>(token_id) * st_->embd_rb,
        st_->spec.n_embd, st_->embd_scale2, out_f32);
    if (scale != 1.0f) {
      for (int i = 0; i < st_->spec.n_embd; ++i) out_f32[i] *= scale;
    }
  }

  void prefetch_layer0_dma() override {}

  void configure_target_taps(std::span<const int32_t> layer_ids,
                             PrefillTapCallback on_prefill_chunk,
                             int min_prefill_tap_pos = 0) override {
    const bool same_layers =
        (layer_ids.size() == st_->tap_layer_ids.size()) &&
        std::equal(layer_ids.begin(), layer_ids.end(), st_->tap_layer_ids.begin());
    st_->on_prefill_tap_chunk = std::move(on_prefill_chunk);
    st_->on_slot_prefill_tap_chunk = nullptr;
    st_->prefill_tap_min_pos = std::max(0, min_prefill_tap_pos);
    st_->prefill_tap_min_pos_per_slot.assign(
        static_cast<size_t>(st_->num_slots), st_->prefill_tap_min_pos);
    bool all_taps_ready = true;
    for (int r = 0; r < st_->world; ++r) {
      if (st_->rk[r].d_tap_bf16 == nullptr) all_taps_ready = false;
    }
    if (same_layers && (layer_ids.empty() || all_taps_ready)) return;
    st_->clear_decode_graphs();
    st_->tap_layer_ids.assign(layer_ids.begin(), layer_ids.end());
    if (st_->tap_layer_ids.empty()) return;
    for (int32_t lid : st_->tap_layer_ids) {
      if (lid < 0 || lid >= st_->spec.n_layer) {
        vx::fail("GgufTpEngineBackend::configure_target_taps: layer_id {} out of [0, {})",
                 lid, st_->spec.n_layer);
      }
    }
    const size_t need_bytes = static_cast<size_t>(st_->max_batch) *
                              st_->tap_layer_ids.size() *
                              static_cast<size_t>(st_->spec.n_embd) *
                              sizeof(uint16_t);
    st_->exec->run_both([&](int r) {
      auto& rs = st_->rk[r];
      if (need_bytes > rs.d_tap_alloc_bytes) {
        if (rs.d_tap_bf16) AXD_TP2_CK(cudaFree(rs.d_tap_bf16));
        rs.d_tap_bf16 = nullptr;
        AXD_TP2_CK(cudaMalloc(&rs.d_tap_bf16, need_bytes));
        rs.d_tap_alloc_bytes = need_bytes;
      }
    });
  }

  void set_slot_prefill_tap_callback(SlotPrefillTapCallback on_slot_prefill_chunk) override {
    st_->on_slot_prefill_tap_chunk = std::move(on_slot_prefill_chunk);
    if (st_->on_slot_prefill_tap_chunk) st_->on_prefill_tap_chunk = nullptr;
  }

  void set_slot_prefill_tap_min_pos(int slot_id, int min_prefill_tap_pos) override {
    st_->validate_slot_id(slot_id, "set_slot_prefill_tap_min_pos");
    if (static_cast<size_t>(slot_id) >= st_->prefill_tap_min_pos_per_slot.size()) {
      st_->prefill_tap_min_pos_per_slot.resize(static_cast<size_t>(st_->num_slots), st_->prefill_tap_min_pos);
    }
    st_->prefill_tap_min_pos_per_slot[static_cast<size_t>(slot_id)] = std::max(0, min_prefill_tap_pos);
  }

  const uint16_t* tap_buffer_bf16() const override { return st_->rk[0].d_tap_bf16; }
  const uint16_t* tap_buffer_bf16_rank(int rank) const override {
    return (rank >= 0 && rank < st_->world) ? st_->rk[rank].d_tap_bf16 : nullptr;
  }
  int tap_concat_dim() const override {
    return static_cast<int>(st_->tap_layer_ids.size()) * st_->spec.n_embd;
  }

  void extract_embedding(std::span<const int32_t> tokens,
                         float* out_embd,
                         bool mean_pool,
                         bool l2_normalize) override {
    if (tokens.empty() || !out_embd) vx::fail("GgufTpEngineBackend::extract_embedding: invalid args");
    reset_slot_kv(0);
    const int D = st_->spec.n_embd;
    std::vector<float> accum(static_cast<size_t>(D), 0.0f);
    std::vector<float> chunk_buf(static_cast<size_t>(D), 0.0f);
    const size_t total = tokens.size();
    st_->check_kv_capacity(static_cast<int>(total), "extract_embedding");
    const size_t cap = static_cast<size_t>(st_->max_batch);
    int cur_seq = 0;
    for (size_t off = 0; off < total; off += cap) {
      const int chunk = static_cast<int>(std::min<size_t>(cap, total - off));
      const bool is_last = (off + chunk == total);
      std::vector<int32_t> pos(static_cast<size_t>(chunk));
      for (int i = 0; i < chunk; ++i) pos[static_cast<size_t>(i)] = cur_seq + i;
      st_->kv_pool.prepare_write_range(0, cur_seq, chunk, st_->cow_scratch);
      st_->exec_cow_copies_both(st_->cow_scratch);
      st_->page_table_dirty = true;
      GgufTpState::Tp2FetchOut fetch{};
      fetch.sync = true;
      if (st_->has_engram_adapter && st_->engram_adapter) {
        const int n_act = st_->engram_adapter->gather_linear(
            st_->slot_tok_history[0], tokens.data() + off, chunk,
            st_->h_engram_c_stage.data(), st_->h_engram_active_stage.data());
        st_->engram_step_active = (n_act > 0);
      } else {
        st_->engram_step_active = false;
      }
      st_->forward_body(tokens.data() + off, chunk, cur_seq,
                        pos.data(), /*use_tree_swa_slots=*/false, nullptr, nullptr,
                        /*is_prefill_chunk=*/(chunk > 16),
                        /*last_token_logits_only=*/false,
                        /*need_host_logits=*/false,
                        /*want_top20=*/false,
                        /*skip_lm_head=*/true,
                        {}, fetch, nullptr, 0);
      st_->kv_pool.advance_seq_len_unhashed(0, cur_seq + chunk);
      if (st_->has_engram_adapter) {
        auto& hist = st_->slot_tok_history[0];
        hist.insert(hist.end(), tokens.data() + off, tokens.data() + off + chunk);
      }
      cur_seq += chunk;
      if (mean_pool || is_last) {
        AXD_TP2_CK(cudaSetDevice(st_->rk[0].dev));
        auto& r0 = st_->rk[0];
        if (mean_pool) {
          kern::gpu::k_rmsnorm_rows<<<chunk, 256, 0, r0.compute_stream>>>(
              r0.d_x, D, r0.d_output_norm, D, st_->spec.rms_eps, st_->spec.norm_add_unit_offset,
              r0.d_x_norm, D);
          k_mean_pool_rows<<<(D + 255) / 256, 256, 0, r0.compute_stream>>>(
              r0.d_x_norm, chunk, D, r0.d_proj_tmp);
          AXD_TP2_CK(cudaMemcpyAsync(chunk_buf.data(), r0.d_proj_tmp,
                                     static_cast<size_t>(D) * sizeof(float),
                                     cudaMemcpyDeviceToHost, r0.compute_stream));
          AXD_TP2_CK(cudaStreamSynchronize(r0.compute_stream));
          const float w = static_cast<float>(chunk) / static_cast<float>(total);
          for (int i = 0; i < D; ++i) accum[static_cast<size_t>(i)] += chunk_buf[static_cast<size_t>(i)] * w;
        } else {
          const float* last_row = r0.d_x + static_cast<size_t>(chunk - 1) * static_cast<size_t>(D);
          kern::gpu::k_rmsnorm_rows<<<1, 256, 0, r0.compute_stream>>>(
              last_row, D, r0.d_output_norm, D, st_->spec.rms_eps, st_->spec.norm_add_unit_offset,
              r0.d_x_norm, D);
          AXD_TP2_CK(cudaMemcpyAsync(accum.data(), r0.d_x_norm,
                                     static_cast<size_t>(D) * sizeof(float),
                                     cudaMemcpyDeviceToHost, r0.compute_stream));
          AXD_TP2_CK(cudaStreamSynchronize(r0.compute_stream));
        }
      }
    }
    reset_slot_kv(0);
    if (l2_normalize) {
      double sq = 0.0;
      for (float v : accum) sq += static_cast<double>(v) * static_cast<double>(v);
      const float inv = (sq > 1e-24) ? static_cast<float>(1.0 / std::sqrt(sq)) : 0.0f;
      for (float& v : accum) v *= inv;
    }
    std::memcpy(out_embd, accum.data(), static_cast<size_t>(D) * sizeof(float));
  }

  int32_t prefill(std::span<const int32_t> prompt_tokens,
                  float* last_logits_out,
                  std::span<const MultimodalEmbedSpan> mm_spans,
                  bool keep_device_logits) override {
    return prefill_slot(0, prompt_tokens, last_logits_out, mm_spans, keep_device_logits);
  }

  int32_t prefill_slot(int slot_id,
                       std::span<const int32_t> prompt_tokens,
                       float* last_logits_out,
                       std::span<const MultimodalEmbedSpan> mm_spans,
                       bool /*keep_device_logits*/) override {
    st_->validate_slot_id(slot_id, "prefill_slot");
    if (prompt_tokens.empty()) vx::fail("GgufTpEngineBackend::prefill_slot: empty prompt");
    st_->invalidate_idle_swa(slot_id);
    if (!mm_spans.empty()) st_->slot_had_mm[static_cast<size_t>(slot_id)] = 1u;
    if (last_batch_tree_slot_ == slot_id) last_batch_tree_slot_ = -1;
    const auto t0 = std::chrono::steady_clock::now();
    int& cur_seq = st_->slot_seq_len[static_cast<size_t>(slot_id)];
    int& cur_max_seq = st_->slot_max_seq_since_reset[static_cast<size_t>(slot_id)];
    const size_t total = prompt_tokens.size();
    st_->check_kv_capacity(cur_seq + static_cast<int>(total), "prefill_slot");

    const size_t pf_chunk_cap = static_cast<size_t>(st_->max_batch);
    validate_prefill_mm_spans(st_->spec.family, st_->spec.n_embd, total, pf_chunk_cap, mm_spans);
    std::vector<MultimodalEmbedSpan> chunk_spans;
    for (size_t off = 0; off < total;) {
      const size_t chunk_sz = plan_prefill_chunk_size(
          st_->spec.family, off, total, cur_seq, pf_chunk_cap, /*l2_adaptive_pf_chunk=*/false, mm_spans);
      const int chunk = static_cast<int>(chunk_sz);
      st_->check_kv_capacity(cur_seq + chunk, "prefill_slot");
      const bool is_last = (off + chunk_sz == total);
      std::vector<int32_t> pos(static_cast<size_t>(chunk));
      for (int i = 0; i < chunk; ++i) pos[static_cast<size_t>(i)] = cur_seq + i;

      st_->kv_pool.prepare_write_range(slot_id, cur_seq, chunk, st_->cow_scratch);
      st_->exec_cow_copies_both(st_->cow_scratch);
      st_->page_table_dirty = true;

      chunk_spans.clear();
      const int c_lo = static_cast<int>(off);
      const int c_hi = c_lo + chunk;
      for (const auto& sp : mm_spans) {
        if (sp.num_tokens <= 0 || !sp.embeds_f32) continue;
        const int s_lo = std::max(c_lo, sp.token_offset);
        const int s_hi = std::min(c_hi, sp.token_offset + sp.num_tokens);
        if (s_lo < s_hi) {
          const size_t row_skip = static_cast<size_t>(s_lo - sp.token_offset);
          chunk_spans.push_back(MultimodalEmbedSpan{
              s_lo - c_lo,
              s_hi - s_lo,
              sp.embeds_f32 + row_skip * static_cast<size_t>(st_->spec.n_embd),
              st_->spec.n_embd,
              static_cast<size_t>(s_hi - s_lo) * static_cast<size_t>(st_->spec.n_embd),
          });
        }
      }

      const int chunk_start_pos = cur_seq;
      const int min_tap_pos = st_->slot_prefill_tap_min_pos(slot_id);
      const bool want_slot_taps =
          (st_->rk[0].d_tap_bf16 != nullptr) &&
          ((st_->on_slot_prefill_tap_chunk != nullptr) || (st_->on_prefill_tap_chunk != nullptr)) &&
          (min_tap_pos <= 0 || (chunk_start_pos + chunk > min_tap_pos));
      GgufTpState::Tp2FetchOut fetch{};
      if (is_last) {
        fetch.sync = true;
        fetch.fetch_argmax = true;
        fetch.logits_out = last_logits_out;
        fetch.logit_rows = 1;
      }
      if (st_->has_engram_adapter && st_->engram_adapter) {
        const int n_act = st_->engram_adapter->gather_linear(
            st_->slot_tok_history[static_cast<size_t>(slot_id)], prompt_tokens.data() + off, chunk,
            st_->h_engram_c_stage.data(), st_->h_engram_active_stage.data());
        st_->engram_step_active = (n_act > 0);
      } else {
        st_->engram_step_active = false;
      }
      st_->forward_body(prompt_tokens.data() + off, chunk, cur_seq,
                        pos.data(), /*use_tree_swa_slots=*/false, nullptr, nullptr,
                        /*is_prefill_chunk=*/(chunk > 16),
                        /*last_token_logits_only=*/true,
                        /*need_host_logits=*/(is_last && last_logits_out != nullptr),
                        /*want_top20=*/false,
                        /*skip_lm_head=*/(!is_last),
                        chunk_spans, fetch,
                        /*h_batch_slot_ids=*/nullptr,
                        /*kv_slot_id=*/slot_id,
                        /*force_capture_taps=*/want_slot_taps);
      commit_slot_kv_tokens(slot_id, chunk_start_pos, prompt_tokens.subspan(off, static_cast<size_t>(chunk)), {});
      if (st_->kv_xq_bits > 0) st_->slot_mu_frozen[static_cast<size_t>(slot_id)] = 1u;
      st_->page_table_dirty = true;
      cur_seq += chunk;
      cur_max_seq = std::max(cur_max_seq, cur_seq);
      if (st_->has_engram_adapter || st_->any_sliding_layers) {
        auto& hist = st_->slot_tok_history[static_cast<size_t>(slot_id)];
        hist.insert(hist.end(), prompt_tokens.data() + off, prompt_tokens.data() + off + chunk);
      }

      if (want_slot_taps) {
        if (!fetch.sync) {
          st_->exec->run_both([&](int r) {
            auto& rs = st_->rk[r];
            if (rs.d_timeout_flag && rs.h_timeout_pin) {
              AXD_TP2_CK(cudaMemcpyAsync(rs.h_timeout_pin, rs.d_timeout_flag, sizeof(uint32_t),
                                         cudaMemcpyDeviceToHost, rs.compute_stream));
            }
            AXD_TP2_CK(cudaStreamSynchronize(rs.compute_stream));
            rs.embd_raw_copy_pending = false;
          });
          st_->check_and_handle_timeout("prefill_chunk");
        }
        const size_t tap_row_elems = st_->tap_layer_ids.size() * static_cast<size_t>(st_->spec.n_embd);
        const int start_sub = (min_tap_pos > chunk_start_pos) ? (min_tap_pos - chunk_start_pos) : 0;
        for (int sub = start_sub; sub < chunk; sub += kPrefillChunkSize) {
          const int n_sub = std::min(kPrefillChunkSize, chunk - sub);
          const uint16_t* tap_ptr = st_->rk[0].d_tap_bf16 + static_cast<size_t>(sub) * tap_row_elems;
          if (st_->on_slot_prefill_tap_chunk) {
            st_->on_slot_prefill_tap_chunk(slot_id, tap_ptr, chunk_start_pos + sub, n_sub);
          } else if (st_->on_prefill_tap_chunk) {
            st_->on_prefill_tap_chunk(tap_ptr, chunk_start_pos + sub, n_sub);
          }
        }
      }
      off += chunk_sz;
    }

    int32_t next_tok = 0;
    st_->merge_sharded_argmax(1, &next_tok);
    const auto t1 = std::chrono::steady_clock::now();
    st_->stats.prefill_tokens += total;
    st_->stats.prefill_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return next_tok;
  }

  int32_t decode_one(int32_t token_id, float* logits_out, bool /*keep_device_logits*/) override {
    st_->invalidate_idle_swa(0);
    int& cur_seq = st_->slot_seq_len[0];
    st_->check_kv_capacity(cur_seq + 1, "decode_one");
    const auto t0 = std::chrono::steady_clock::now();
    st_->kv_pool.prepare_write_range(0, cur_seq, 1, st_->cow_scratch);
    st_->exec_cow_copies_both(st_->cow_scratch);
    st_->page_table_dirty = true;

    const int32_t pos = cur_seq;
    GgufTpState::Tp2FetchOut fetch{};
    fetch.sync = true;
    fetch.fetch_argmax = true;
    fetch.logits_out = logits_out;
    fetch.logit_rows = 1;
    if (st_->has_engram_adapter && st_->engram_adapter) {
      const int n_act = st_->engram_adapter->gather_linear(
          st_->slot_tok_history[0], &token_id, 1,
          st_->h_engram_c_stage.data(), st_->h_engram_active_stage.data());
      st_->engram_step_active = (n_act > 0);
    } else {
      st_->engram_step_active = false;
    }
    st_->forward_body(&token_id, 1, cur_seq, &pos, /*use_tree_swa_slots=*/false, nullptr, nullptr,
                      /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                      /*need_host_logits=*/(logits_out != nullptr),
                      /*want_top20=*/false, /*skip_lm_head=*/false, {}, fetch);

    int32_t next_tok = 0;
    st_->merge_sharded_argmax(1, &next_tok);
    commit_slot_kv_tokens(0, cur_seq, std::span<const int32_t>(&token_id, 1));
    if (st_->kv_xq_bits > 0) st_->slot_mu_frozen[0] = 1u;
    st_->page_table_dirty = true;
    cur_seq += 1;
    if (st_->has_engram_adapter || st_->any_sliding_layers) {
      st_->slot_tok_history[0].push_back(token_id);
    }
    st_->slot_max_seq_since_reset[0] = std::max(st_->slot_max_seq_since_reset[0], cur_seq);

    const auto t1 = std::chrono::steady_clock::now();
    st_->stats.decode_steps += 1;
    st_->stats.decode_tokens += 1;
    st_->stats.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return next_tok;
  }

  void evaluate_tree_slot(int slot_id,
                          const TreeWindow& tree,
                          int32_t* argmax_per_node,
                          float* logits_out,
                          Top20Row* top20_out,
                          bool keep_device_logits) {
    (void)keep_device_logits;
    st_->validate_slot_id(slot_id, "evaluate_tree_slot");
    st_->invalidate_idle_swa(slot_id);
    const int M = static_cast<int>(tree.tokens.size());
    if (M <= 0 || M > kMaxSpecWindow) {
      vx::fail("GgufTpEngineBackend::evaluate_tree_slot: M={} out of [1, {}]", M, kMaxSpecWindow);
    }
    if (static_cast<int>(tree.parent.size()) != M) {
      vx::fail("GgufTpEngineBackend::evaluate_tree_slot: parent.size() != tokens.size()");
    }
    const size_t sid = static_cast<size_t>(slot_id);
    const int cur_seq = st_->slot_seq_len[sid];
    st_->check_kv_capacity(cur_seq + M, "evaluate_tree_slot");
    for (int l = 0; l < st_->spec.n_layer; ++l) {
      const auto& ls = st_->spec.layers[l];
      const auto& rt = st_->rk[0].layers[static_cast<size_t>(l)];
      if (ls.is_sliding && (rt.swa_ring_cap + M > rt.kv_cap_tokens)) {
        vx::fail("GgufTpEngineBackend::evaluate_tree_slot: SWA scratch overflow on layer {}", l);
      }
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> depth(static_cast<size_t>(M), 0);
    std::vector<int32_t> pos(static_cast<size_t>(M), 0);
    std::vector<uint32_t> mask(static_cast<size_t>(M), 0u);
    st_->last_slots_glob.resize(static_cast<size_t>(M));
    st_->last_tree_tokens.assign(tree.tokens.begin(), tree.tokens.end());
    for (int m = 0; m < M; ++m) {
      if (m == 0) {
        depth[0] = 0;
        mask[0] = 1u;
      } else {
        const int p = tree.parent[static_cast<size_t>(m)];
        if (p < 0 || p >= m) vx::fail("GgufTpEngineBackend::evaluate_tree_slot: invalid parent[{}] = {}", m, p);
        depth[static_cast<size_t>(m)] = depth[static_cast<size_t>(p)] + 1;
        mask[static_cast<size_t>(m)] = mask[static_cast<size_t>(p)] | (1u << m);
      }
      pos[static_cast<size_t>(m)] = cur_seq + depth[static_cast<size_t>(m)];
      st_->last_slots_glob[static_cast<size_t>(m)] = st_->global_scratch_base + m;
    }
    st_->last_tree_m = M;
    st_->last_tree_slot = slot_id;

    const bool want_top20 = (top20_out != nullptr);
    GgufTpState::Tp2FetchOut fetch{};
    fetch.sync = true;
    fetch.fetch_argmax = (!want_top20 && argmax_per_node != nullptr);
    fetch.fetch_top20 = want_top20;
    fetch.logits_out = logits_out;
    fetch.logit_rows = M;
    if (st_->has_engram_adapter && st_->engram_adapter) {
      const int n_act = st_->engram_adapter->gather_tree(
          st_->slot_tok_history[sid], tree.tokens.data(), tree.parent.data(), M,
          st_->h_engram_c_stage.data(), st_->h_engram_active_stage.data());
      st_->engram_step_active = (n_act > 0);
    } else {
      st_->engram_step_active = false;
    }
    st_->forward_body(tree.tokens.data(), M, cur_seq,
                      pos.data(), /*use_tree_swa_slots=*/true, st_->last_slots_glob.data(),
                      mask.data(), /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                      /*need_host_logits=*/(logits_out != nullptr),
                      want_top20, /*skip_lm_head=*/false, {}, fetch,
                      /*h_batch_slot_ids=*/nullptr,
                      /*kv_slot_id=*/slot_id,
                      /*force_capture_taps=*/true);
    if (st_->kv_xq_bits > 0) st_->slot_mu_frozen[sid] = 1u;

    if (want_top20) {
      st_->merge_sharded_top20(M, top20_out, argmax_per_node);
    } else if (argmax_per_node) {
      st_->merge_sharded_argmax(M, argmax_per_node);
    }
    const auto t1 = std::chrono::steady_clock::now();
    st_->stats.decode_steps += 1;
    st_->stats.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  }

  void commit_tree_path_slot(int slot_id, std::span<const int32_t> accepted_nodes) {
    st_->validate_slot_id(slot_id, "commit_tree_path_slot");
    if (accepted_nodes.empty()) return;
    if (st_->last_tree_slot != slot_id) {
      vx::fail("GgufTpEngineBackend::commit_tree_path_slot: slot {} does not match last evaluated tree slot {}",
               slot_id, st_->last_tree_slot);
    }
    st_->invalidate_idle_swa(slot_id);
    const int K = static_cast<int>(accepted_nodes.size());
    if (K > kMaxSpecWindow) vx::fail("GgufTpEngineBackend::commit_tree_path_slot: K={} > {}", K, kMaxSpecWindow);
    const size_t sid = static_cast<size_t>(slot_id);
    int& cur_seq = st_->slot_seq_len[sid];
    st_->check_kv_capacity(cur_seq + K, "commit_tree_path_slot");
    st_->kv_pool.prepare_write_range(slot_id, cur_seq, K, st_->cow_scratch);
    st_->exec_cow_copies_both(st_->cow_scratch);

    Tp2TreeCommitPlan32 cplan{};
    cplan.seq_base = cur_seq;
    cplan.swa_slot_id = slot_id;
    int32_t accepted_toks[kMaxSpecWindow];
    for (int step = 0; step < K; ++step) {
      const int node = accepted_nodes[static_cast<size_t>(step)];
      if (node < 0 || node >= st_->last_tree_m) {
        vx::fail("GgufTpEngineBackend::commit_tree_path_slot: node {} out of range", node);
      }
      const int src_glob = st_->last_slots_glob[static_cast<size_t>(node)];
      const int log_pos = cur_seq + step;
      const int32_t pb = st_->kv_pool.phys_block(slot_id, log_pos >> kKvPage16Shift);
      cplan.src_swa_node[step] = node;
      cplan.src_glob[step] = src_glob;
      cplan.dst_glob[step] = (pb << kKvPage16Shift) | (log_pos & kKvPage16Mask);
      accepted_toks[step] = (static_cast<size_t>(node) < st_->last_tree_tokens.size())
                                ? st_->last_tree_tokens[static_cast<size_t>(node)]
                                : 0;
    }

    st_->exec->run_both([&](int r) {
      auto& rs = st_->rk[r];
      const int max_kv_blocks = (rs.max_kv_local + 255) / 256;
      const dim3 grid(static_cast<unsigned>(std::max(1, max_kv_blocks)),
                      static_cast<unsigned>(st_->spec.n_layer));
      if (st_->kv_fmt == kKvFmtXqKv2) {
        k_tp2_commit_kv_all_layers<kKvFmtXqKv2><<<grid, 256, 0, rs.compute_stream>>>(rs.d_kv_commit_descs, cplan, K);
      } else if (st_->kv_fmt == kKvFmtQ4Fwht) {
        k_tp2_commit_kv_all_layers<kKvFmtQ4Fwht><<<grid, 256, 0, rs.compute_stream>>>(rs.d_kv_commit_descs, cplan, K);
      } else if (st_->kv_fmt == kKvFmtInt8) {
        k_tp2_commit_kv_all_layers<kKvFmtInt8><<<grid, 256, 0, rs.compute_stream>>>(rs.d_kv_commit_descs, cplan, K);
      } else {
        k_tp2_commit_kv_all_layers<kKvFmtFp16><<<grid, 256, 0, rs.compute_stream>>>(rs.d_kv_commit_descs, cplan, K);
      }
    });

    commit_slot_kv_tokens(slot_id, cur_seq, std::span<const int32_t>(accepted_toks, static_cast<size_t>(K)));
    if (st_->has_engram_adapter || st_->any_sliding_layers) {
      auto& hist = st_->slot_tok_history[sid];
      if (hist.size() > static_cast<size_t>(cur_seq)) hist.resize(static_cast<size_t>(cur_seq));
      hist.insert(hist.end(), accepted_toks, accepted_toks + K);
    }
    st_->page_table_dirty = true;
    cur_seq += K;
    st_->slot_max_seq_since_reset[sid] = std::max(st_->slot_max_seq_since_reset[sid], cur_seq);
    st_->stats.decode_tokens += accepted_nodes.size();
  }

  void evaluate_tree(const TreeWindow& tree,
                     int32_t* argmax_per_node,
                     float* logits_out,
                     Top20Row* top20_out,
                     bool keep_device_logits) override {
    evaluate_tree_slot(0, tree, argmax_per_node, logits_out, top20_out, keep_device_logits);
  }

  void commit_tree_path(std::span<const int32_t> accepted_nodes) override {
    commit_tree_path_slot(0, accepted_nodes);
  }

  void evaluate_batch(std::span<const BatchSeqWindow> windows,
                      int32_t* argmax_out,
                      bool keep_device_logits) override {
    if (windows.empty()) vx::fail("GgufTpEngineBackend::evaluate_batch: empty windows");
    bool any_nonlinear_tree = false;
    for (const auto& w : windows) {
      if (!w.parent.empty()) {
        if (w.parent.size() != w.tokens.size()) {
          vx::fail("GgufTpEngineBackend::evaluate_batch: slot {} parent.size()={} != tokens.size()={}",
                   w.slot_id, w.parent.size(), w.tokens.size());
        }
        for (size_t j = 1; j < w.parent.size(); ++j) {
          if (w.parent[j] != static_cast<int32_t>(j - 1)) {
            any_nonlinear_tree = true;
            break;
          }
        }
      }
      if (any_nonlinear_tree) break;
    }
    if (any_nonlinear_tree) {
      if (windows.size() > 1) {
        vx::fail("GgufTpEngineBackend::evaluate_batch: non-linear tree parent masks are unsupported across {} concurrent windows",
                 windows.size());
      }
      const auto& w = windows[0];
      last_batch_windows_.clear();
      TreeWindow tw{};
      tw.tokens = w.tokens;
      tw.parent = w.parent;
      evaluate_tree_slot(w.slot_id, tw, argmax_out, /*logits_out=*/nullptr, /*top20_out=*/nullptr,
                         keep_device_logits);
      last_batch_tree_slot_ = w.slot_id;
      return;
    }
    (void)keep_device_logits;
    last_batch_tree_slot_ = -1;

    int32_t tokens[kMaxSpecWindow];
    int32_t positions[kMaxSpecWindow];
    int32_t slot_ids[kMaxSpecWindow];
    uint8_t seen_slots[kMaxBatchSlots] = {};
    std::vector<std::pair<int32_t, int32_t>> all_cows;
    last_batch_windows_.clear();
    int M = 0;
    for (const auto& w : windows) {
      st_->validate_slot_id(w.slot_id, "evaluate_batch");
      st_->invalidate_idle_swa(w.slot_id);
      const int cnt = static_cast<int>(w.tokens.size());
      if (cnt <= 0) vx::fail("GgufTpEngineBackend::evaluate_batch: empty window for slot {}", w.slot_id);
      if (M + cnt > kMaxSpecWindow) {
        vx::fail("GgufTpEngineBackend::evaluate_batch: total tokens {} > {}", M + cnt, kMaxSpecWindow);
      }
      if (seen_slots[static_cast<size_t>(w.slot_id)] != 0u) {
        vx::fail("GgufTpEngineBackend::evaluate_batch: duplicate slot_id {}", w.slot_id);
      }
      seen_slots[static_cast<size_t>(w.slot_id)] = 1u;
      const int base_pos = st_->slot_seq_len[static_cast<size_t>(w.slot_id)];
      st_->check_kv_capacity(base_pos + cnt, "evaluate_batch");
      st_->kv_pool.prepare_write_range(w.slot_id, base_pos, cnt, st_->cow_scratch);
      for (const auto& c : st_->cow_scratch) all_cows.push_back(c);
      for (int j = 0; j < cnt; ++j) {
        tokens[M] = w.tokens[static_cast<size_t>(j)];
        positions[M] = base_pos + j;
        slot_ids[M] = w.slot_id;
        ++M;
      }
      st_->slot_max_seq_since_reset[static_cast<size_t>(w.slot_id)] =
          std::max(st_->slot_max_seq_since_reset[static_cast<size_t>(w.slot_id)], base_pos + cnt);
      last_batch_windows_.push_back(LastBatchWin{w.slot_id, w.tokens});
    }
    st_->exec_cow_copies_both(all_cows);
    st_->page_table_dirty = true;

    const auto t0 = std::chrono::steady_clock::now();
    GgufTpState::Tp2FetchOut fetch{};
    fetch.sync = true;
    fetch.fetch_argmax = (argmax_out != nullptr);
    fetch.logit_rows = M;
    if (st_->has_engram_adapter && st_->engram_adapter) {
      int n_act = 0;
      int off_m = 0;
      for (const auto& w : windows) {
        const int cnt = static_cast<int>(w.tokens.size());
        float* c_dst =
            st_->h_engram_c_stage.data() + static_cast<size_t>(off_m) * static_cast<size_t>(st_->engram_concat_dim);
        uint8_t* a_dst = st_->h_engram_active_stage.data() + off_m;
        const auto& hist = st_->slot_tok_history[static_cast<size_t>(w.slot_id)];
        if (w.parent.empty()) {
          n_act += st_->engram_adapter->gather_linear(hist, w.tokens.data(), cnt, c_dst, a_dst);
        } else {
          n_act += st_->engram_adapter->gather_tree(hist, w.tokens.data(), w.parent.data(), cnt, c_dst, a_dst);
        }
        off_m += cnt;
      }
      st_->engram_step_active = (n_act > 0);
    } else {
      st_->engram_step_active = false;
    }
    st_->forward_body(tokens, M, /*prefix_before=*/0,
                      positions, /*use_tree_swa_slots=*/false, nullptr, nullptr,
                      /*is_prefill_chunk=*/false, /*last_token_logits_only=*/false,
                      /*need_host_logits=*/false, /*want_top20=*/false, /*skip_lm_head=*/false,
                      {}, fetch, slot_ids, /*kv_slot_id=*/0, /*force_capture_taps=*/true);
    if (st_->kv_xq_bits > 0) {
      for (const auto& w : windows) st_->slot_mu_frozen[static_cast<size_t>(w.slot_id)] = 1u;
    }
    if (argmax_out) {
      st_->merge_sharded_argmax(M, argmax_out);
    }
    const auto t1 = std::chrono::steady_clock::now();
    st_->stats.decode_steps += 1;
    st_->stats.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  }

  void commit_batch_paths(std::span<const BatchSlotCommit> commits) override {
    if (last_batch_tree_slot_ >= 0) {
      const int tree_slot = last_batch_tree_slot_;
      last_batch_tree_slot_ = -1;
      if (commits.empty()) return;
      if (commits.size() != 1 || commits[0].slot_id != tree_slot) {
        vx::fail("GgufTpEngineBackend::commit_batch_paths: expected single tree commit for slot {} (got {} commits)",
                 tree_slot, commits.size());
      }
      commit_tree_path_slot(commits[0].slot_id, commits[0].accepted_nodes);
      return;
    }
    for (const auto& c : commits) {
      st_->validate_slot_id(c.slot_id, "commit_batch_paths");
      const int base_pos = st_->slot_seq_len[static_cast<size_t>(c.slot_id)];
      const int acc = static_cast<int>(c.accepted_nodes.size());
      const LastBatchWin* win = nullptr;
      for (const auto& bw : last_batch_windows_) {
        if (bw.slot_id == c.slot_id) {
          win = &bw;
          break;
        }
      }
      if (acc > 0 && win != nullptr) {
        std::vector<int32_t> acc_toks(static_cast<size_t>(acc), 0);
        for (int k = 0; k < acc; ++k) {
          const int node = c.accepted_nodes[static_cast<size_t>(k)];
          if (node >= 0 && node < static_cast<int>(win->tokens.size())) {
            acc_toks[static_cast<size_t>(k)] = win->tokens[static_cast<size_t>(node)];
          }
        }
        commit_slot_kv_tokens(c.slot_id, base_pos, acc_toks);
        if (st_->has_engram_adapter || st_->any_sliding_layers) {
          auto& hist = st_->slot_tok_history[static_cast<size_t>(c.slot_id)];
          if (hist.size() > static_cast<size_t>(base_pos)) hist.resize(static_cast<size_t>(base_pos));
          hist.insert(hist.end(), acc_toks.begin(), acc_toks.end());
        }
      }
      st_->kv_pool.truncate_slot(c.slot_id, base_pos + acc);
      st_->slot_seq_len[static_cast<size_t>(c.slot_id)] = base_pos + acc;
      st_->slot_max_seq_since_reset[static_cast<size_t>(c.slot_id)] =
          std::max(st_->slot_max_seq_since_reset[static_cast<size_t>(c.slot_id)], base_pos + acc);
      st_->stats.decode_tokens += static_cast<uint64_t>(acc);
    }
    st_->page_table_dirty = true;
  }

  void copy_logit_row(int row, float* dst_host) override {
    if (row < 0 || row >= st_->logit_row_cap || !dst_host) {
      vx::fail("GgufTpEngineBackend::copy_logit_row: invalid row {}", row);
    }
    const float eff_mult = st_->last_logits_scaled ? 1.0f : st_->spec.output_multiplier;
    const float eff_cap = st_->last_logits_scaled ? 0.0f : st_->spec.final_logit_softcap;
    st_->exec->run_all([&](int r) {
      auto& rs = st_->rk[r];
      if (rs.head_local_rows <= 0) return;
      AXD_TP2_CK(kern::gpu::gpu_copy_logit_row(
          rs.compute_stream, rs.gpu_sampler, rs.d_logits, row, rs.head_local_rows,
          eff_mult, eff_cap, dst_host + rs.head_vocab_off));
    });
  }

  RowLogprobsResult query_gpu_row_top_logprobs(int row, int32_t chosen_tok, int top_k) override {
    if (row < 0 || row >= st_->logit_row_cap) {
      vx::fail("GgufTpEngineBackend::query_gpu_row_top_logprobs: invalid row {}", row);
    }
    const float eff_mult = st_->last_logits_scaled ? 1.0f : st_->spec.output_multiplier;
    const float eff_cap = st_->last_logits_scaled ? 0.0f : st_->spec.final_logit_softcap;
    const int k_req = std::clamp(top_k, 0, kern::gpu::kTopK20);
    const int W = st_->world;

    std::array<float, kMaxTpWorld> sh_max; sh_max.fill(-1e38f);
    std::array<double, kMaxTpWorld> sh_Z; sh_Z.fill(0.0);
    std::array<float, kMaxTpWorld> sh_chosen_lp; sh_chosen_lp.fill(-100.0f);
    std::array<std::array<int32_t, kern::gpu::kTopK20>, kMaxTpWorld> sh_ids{};
    std::array<std::array<float, kern::gpu::kTopK20>, kMaxTpWorld> sh_lps{};
    std::array<int, kMaxTpWorld> sh_cnt{};

    st_->exec->run_all([&](int r) {
      auto& rs = st_->rk[r];
      if (rs.head_local_rows <= 0) return;
      kern::gpu::DevEdgeQuery64 empty_q{};
      float dummy_e[1] = {};
      AXD_TP2_CK(kern::gpu::gpu_query_tree_probs(
          rs.compute_stream, rs.gpu_sampler,
          rs.d_logits + static_cast<size_t>(row) * static_cast<size_t>(rs.head_local_rows),
          1, rs.head_local_rows, eff_mult, eff_cap, 1.0f, 0.0f, empty_q,
          &sh_max[static_cast<size_t>(r)], &sh_Z[static_cast<size_t>(r)], dummy_e, nullptr, 0));
      const int32_t local_chosen =
          (chosen_tok >= rs.head_vocab_off && chosen_tok < rs.head_vocab_off + rs.head_local_rows)
              ? (chosen_tok - rs.head_vocab_off) : 0;
      AXD_TP2_CK(kern::gpu::gpu_query_row_top_logprobs(
          rs.compute_stream, rs.gpu_sampler, rs.d_logits, row, rs.head_local_rows,
          eff_mult, eff_cap, local_chosen, k_req,
          sh_chosen_lp[static_cast<size_t>(r)],
          sh_ids[static_cast<size_t>(r)].data(),
          sh_lps[static_cast<size_t>(r)].data(),
          sh_cnt[static_cast<size_t>(r)]));
    });

    std::array<double, kMaxTpWorld> lse; lse.fill(-1e30);
    double lse_hi = -1e30;
    for (int r = 0; r < W; ++r) {
      if (sh_Z[static_cast<size_t>(r)] > 0.0) {
        lse[static_cast<size_t>(r)] = static_cast<double>(sh_max[static_cast<size_t>(r)]) + std::log(sh_Z[static_cast<size_t>(r)]);
        lse_hi = std::max(lse_hi, lse[static_cast<size_t>(r)]);
      }
    }
    double sum_exp = 0.0;
    for (int r = 0; r < W; ++r) {
      if (sh_Z[static_cast<size_t>(r)] > 0.0) sum_exp += std::exp(lse[static_cast<size_t>(r)] - lse_hi);
    }
    const double lse_glob = (sum_exp > 0.0) ? (lse_hi + std::log(sum_exp)) : -1e30;

    RowLogprobsResult res;
    res.chosen_logprob = -100.0f;
    for (int r = 0; r < W; ++r) {
      const auto& rs = st_->rk[r];
      if (chosen_tok >= rs.head_vocab_off && chosen_tok < rs.head_vocab_off + rs.head_local_rows) {
        res.chosen_logprob = static_cast<float>(static_cast<double>(sh_chosen_lp[static_cast<size_t>(r)]) +
                                                (lse[static_cast<size_t>(r)] - lse_glob));
        break;
      }
    }
    std::vector<TopLogprobItem> merged;
    for (int r = 0; r < W; ++r) {
      const double adj = lse[static_cast<size_t>(r)] - lse_glob;
      for (int i = 0; i < sh_cnt[static_cast<size_t>(r)]; ++i) {
        merged.push_back(TopLogprobItem{
            st_->rk[r].head_vocab_off + sh_ids[static_cast<size_t>(r)][static_cast<size_t>(i)],
            static_cast<float>(static_cast<double>(sh_lps[static_cast<size_t>(r)][static_cast<size_t>(i)]) + adj)});
      }
    }
    std::sort(merged.begin(), merged.end(), [](const TopLogprobItem& a, const TopLogprobItem& b) {
      if (a.logprob != b.logprob) return a.logprob > b.logprob;
      return a.id < b.id;
    });
    if (static_cast<int>(merged.size()) > k_req) merged.resize(static_cast<size_t>(k_req));
    res.top = std::move(merged);
    return res;
  }

  void query_gpu_tree_probs(int M, float temperature, float min_p,
                            const GpuLogitQuery& q, GpuRowProbStats& out,
                            const uint64_t* const* row_masks, int mask_words) override {
    query_gpu_tree_probs_offset(0, M, temperature, min_p, q, out, row_masks, mask_words);
  }

  void query_gpu_tree_probs_offset(int row_offset, int M, float temperature, float min_p,
                                   const GpuLogitQuery& q, GpuRowProbStats& out,
                                   const uint64_t* const* row_masks, int mask_words) override {
    if (row_offset < 0 || M <= 0 || M > kMaxSpecWindow || row_offset + M > st_->logit_row_cap ||
        q.count < 0 || q.count > GpuLogitQuery::kMaxEdges) {
      vx::fail("GgufTpEngineBackend::query_gpu_tree_probs_offset: invalid off={} M={} cap={}",
               row_offset, M, st_->logit_row_cap);
    }
    const float eff_mult = st_->last_logits_scaled ? 1.0f : st_->spec.output_multiplier;
    const float eff_cap = st_->last_logits_scaled ? 0.0f : st_->spec.final_logit_softcap;
    const int W = st_->world;
    const bool has_masks = (row_masks != nullptr && mask_words > 0);
    const bool use_min_p = (min_p > 0.0f && min_p < 1.0f);

    std::array<kern::gpu::DevEdgeQuery64, kMaxTpWorld> dq{};
    int edge_owner[GpuLogitQuery::kMaxEdges] = {};
    int edge_slot[GpuLogitQuery::kMaxEdges] = {};
    for (int i = 0; i < q.count; ++i) {
      const int tk = q.tok[i];
      edge_owner[i] = -1;
      edge_slot[i] = -1;
      for (int r = 0; r < W; ++r) {
        const auto& rs = st_->rk[r];
        if (tk >= rs.head_vocab_off && tk < rs.head_vocab_off + rs.head_local_rows) {
          edge_owner[i] = r;
          edge_slot[i] = dq[static_cast<size_t>(r)].count;
          dq[static_cast<size_t>(r)].row[dq[static_cast<size_t>(r)].count] = q.row[i];
          dq[static_cast<size_t>(r)].tok[dq[static_cast<size_t>(r)].count] = tk - rs.head_vocab_off;
          dq[static_cast<size_t>(r)].count++;
          break;
        }
      }
    }

    std::array<std::array<float, kMaxSpecWindow>, kMaxTpWorld> sh_max{};
    std::array<std::array<double, kMaxSpecWindow>, kMaxTpWorld> sh_Z{};
    std::array<std::array<float, GpuLogitQuery::kMaxEdges>, kMaxTpWorld> sh_edge{};

    std::array<std::array<const uint64_t*, kMaxSpecWindow>, kMaxTpWorld> masks_r{};
    std::array<int, kMaxTpWorld> mw_r{};
    if (has_masks) {
      for (int r = 0; r < W; ++r) {
        const auto& rs = st_->rk[r];
        const int word_off = rs.head_vocab_off / 64;
        const int words_local = (rs.head_local_rows + 63) / 64;
        mw_r[static_cast<size_t>(r)] = std::max(0, std::min(mask_words - word_off, words_local));
        for (int m = 0; m < M; ++m) {
          const uint64_t* mp = row_masks[m];
          masks_r[static_cast<size_t>(r)][static_cast<size_t>(m)] =
              (mp && mask_words > word_off) ? (mp + word_off) : nullptr;
        }
      }
    }

    st_->exec->run_all([&](int r) {
      auto& rs = st_->rk[r];
      if (rs.head_local_rows <= 0) return;
      AXD_TP2_CK(kern::gpu::gpu_query_tree_probs(
          rs.compute_stream, rs.gpu_sampler,
          rs.d_logits + static_cast<size_t>(row_offset) * static_cast<size_t>(rs.head_local_rows),
          M, rs.head_local_rows, eff_mult, eff_cap, temperature, use_min_p ? min_p : 0.0f,
          dq[static_cast<size_t>(r)],
          sh_max[static_cast<size_t>(r)].data(),
          sh_Z[static_cast<size_t>(r)].data(),
          sh_edge[static_cast<size_t>(r)].data(),
          has_masks ? masks_r[static_cast<size_t>(r)].data() : nullptr,
          has_masks ? mw_r[static_cast<size_t>(r)] : 0));
    });

    if (use_min_p) {
      for (int m = 0; m < M; ++m) {
        float gm = -1e38f;
        for (int r = 0; r < W; ++r) {
          if (sh_Z[static_cast<size_t>(r)][static_cast<size_t>(m)] > 0.0) {
            gm = std::max(gm, sh_max[static_cast<size_t>(r)][static_cast<size_t>(m)]);
          }
        }
        for (int r = 0; r < W; ++r) {
          if (sh_Z[static_cast<size_t>(r)][static_cast<size_t>(m)] <= 0.0 ||
              sh_max[static_cast<size_t>(r)][static_cast<size_t>(m)] >= gm - 1e-7f) continue;
          const double adj_mp = static_cast<double>(min_p) *
                                std::exp(static_cast<double>(gm - sh_max[static_cast<size_t>(r)][static_cast<size_t>(m)]));
          if (adj_mp >= 1.0) {
            sh_Z[static_cast<size_t>(r)][static_cast<size_t>(m)] = 0.0;
            for (int i = 0; i < dq[static_cast<size_t>(r)].count; ++i) {
              if (dq[static_cast<size_t>(r)].row[i] == m) sh_edge[static_cast<size_t>(r)][static_cast<size_t>(i)] = 0.0f;
            }
          } else {
            auto& rs = st_->rk[r];
            AXD_TP2_CK(cudaSetDevice(rs.dev));
            kern::gpu::DevEdgeQuery64 rq{};
            int back_map[GpuLogitQuery::kMaxEdges] = {};
            for (int i = 0; i < dq[static_cast<size_t>(r)].count; ++i) {
              if (dq[static_cast<size_t>(r)].row[i] == m) {
                back_map[rq.count] = i;
                rq.row[rq.count] = 0;
                rq.tok[rq.count] = dq[static_cast<size_t>(r)].tok[i];
                rq.count++;
              }
            }
            const uint64_t* m1 = has_masks ? masks_r[static_cast<size_t>(r)][static_cast<size_t>(m)] : nullptr;
            float rm_tmp = 0.0f;
            double rz_tmp = 0.0;
            float re_tmp[GpuLogitQuery::kMaxEdges] = {};
            AXD_TP2_CK(kern::gpu::gpu_query_tree_probs(
                rs.compute_stream, rs.gpu_sampler,
                rs.d_logits + static_cast<size_t>(row_offset + m) * static_cast<size_t>(rs.head_local_rows),
                1, rs.head_local_rows, eff_mult, eff_cap, temperature, static_cast<float>(adj_mp),
                rq, &rm_tmp, &rz_tmp, re_tmp, m1 ? &m1 : nullptr, has_masks ? mw_r[static_cast<size_t>(r)] : 0));
            sh_max[static_cast<size_t>(r)][static_cast<size_t>(m)] = rm_tmp;
            sh_Z[static_cast<size_t>(r)][static_cast<size_t>(m)] = rz_tmp;
            for (int k = 0; k < rq.count; ++k) sh_edge[static_cast<size_t>(r)][static_cast<size_t>(back_map[k])] = re_tmp[k];
          }
        }
      }
    }

    for (int m = 0; m < M; ++m) {
      float gm = -1e38f;
      bool any_ok = false;
      for (int r = 0; r < W; ++r) {
        if (sh_Z[static_cast<size_t>(r)][static_cast<size_t>(m)] > 0.0) {
          gm = any_ok ? std::max(gm, sh_max[static_cast<size_t>(r)][static_cast<size_t>(m)])
                      : sh_max[static_cast<size_t>(r)][static_cast<size_t>(m)];
          any_ok = true;
        }
      }
      double gz = 0.0;
      std::array<double, kMaxTpWorld> zr{};
      if (any_ok) {
        for (int r = 0; r < W; ++r) {
          if (sh_Z[static_cast<size_t>(r)][static_cast<size_t>(m)] > 0.0) {
            zr[static_cast<size_t>(r)] = sh_Z[static_cast<size_t>(r)][static_cast<size_t>(m)] *
                                         std::exp(static_cast<double>(sh_max[static_cast<size_t>(r)][static_cast<size_t>(m)] - gm));
            gz += zr[static_cast<size_t>(r)];
          }
        }
      } else {
        gm = 0.0f;
      }
      out.row_max[m] = gm;
      out.row_Z[m] = gz;
      const int g_row = row_offset + m;
      if (g_row >= 0 && g_row < static_cast<int>(st_->last_shard_mass.size())) {
        for (int r = 0; r < W; ++r) {
          st_->last_shard_mass[static_cast<size_t>(g_row)][static_cast<size_t>(r)] =
              (gz > 1e-30) ? (zr[static_cast<size_t>(r)] / gz) : 0.0;
        }
      }
    }

    for (int i = 0; i < q.count; ++i) {
      const int r = edge_owner[i];
      if (r < 0) { out.edge_prob[i] = 0.0f; continue; }
      const int m = q.row[i];
      const double gz = out.row_Z[m];
      if (gz <= 1e-30 || sh_Z[static_cast<size_t>(r)][static_cast<size_t>(m)] <= 1e-30) {
        out.edge_prob[i] = 0.0f;
      } else {
        const double zr = sh_Z[static_cast<size_t>(r)][static_cast<size_t>(m)] *
                          std::exp(static_cast<double>(sh_max[static_cast<size_t>(r)][static_cast<size_t>(m)] - out.row_max[m]));
        out.edge_prob[i] = static_cast<float>(
            static_cast<double>(sh_edge[static_cast<size_t>(r)][static_cast<size_t>(edge_slot[i])]) * (zr / gz));
      }
    }
  }

  void query_gpu_row_tok_probs(int row, float temperature, float min_p,
                               float row_max, double row_Z,
                               const int32_t* tok_ids, int n_toks, float* probs_out,
                               const uint64_t* row_mask, int mask_words) override {
    if (row < 0 || row >= st_->logit_row_cap || n_toks < 0 || n_toks > GpuLogitQuery::kMaxEdges) {
      vx::fail("GgufTpEngineBackend::query_gpu_row_tok_probs: invalid args");
    }
    if (n_toks == 0) return;
    const float eff_mult = st_->last_logits_scaled ? 1.0f : st_->spec.output_multiplier;
    const float eff_cap = st_->last_logits_scaled ? 0.0f : st_->spec.final_logit_softcap;
    const int W = st_->world;

    std::array<kern::gpu::DevTokList64, kMaxTpWorld> dl{};
    int owner[GpuLogitQuery::kMaxEdges] = {};
    int slot[GpuLogitQuery::kMaxEdges] = {};
    for (int i = 0; i < n_toks; ++i) {
      const int32_t tk = tok_ids[i];
      owner[i] = -1;
      slot[i] = -1;
      for (int r = 0; r < W; ++r) {
        const auto& rs = st_->rk[r];
        if (tk >= rs.head_vocab_off && tk < rs.head_vocab_off + rs.head_local_rows) {
          owner[i] = r;
          slot[i] = dl[static_cast<size_t>(r)].count;
          dl[static_cast<size_t>(r)].ids[dl[static_cast<size_t>(r)].count++] = tk - rs.head_vocab_off;
          break;
        }
      }
    }
    std::array<std::array<float, GpuLogitQuery::kMaxEdges>, kMaxTpWorld> p_sh{};
    st_->exec->run_all([&](int r) {
      if (dl[static_cast<size_t>(r)].count == 0) return;
      auto& rs = st_->rk[r];
      const int word_off = rs.head_vocab_off / 64;
      const int words_local = (rs.head_local_rows + 63) / 64;
      const uint64_t* mp = (row_mask && mask_words > word_off) ? (row_mask + word_off) : nullptr;
      const int mw = (row_mask && mask_words > word_off) ? std::min(mask_words - word_off, words_local) : 0;
      AXD_TP2_CK(kern::gpu::gpu_query_row_tok_probs(
          rs.compute_stream, rs.gpu_sampler, rs.d_logits, row, rs.head_local_rows,
          eff_mult, eff_cap, temperature, min_p, row_max, row_Z,
          dl[static_cast<size_t>(r)], p_sh[static_cast<size_t>(r)].data(), mp, mw));
    });
    for (int i = 0; i < n_toks; ++i) {
      probs_out[i] = (owner[i] >= 0) ? p_sh[static_cast<size_t>(owner[i])][static_cast<size_t>(slot[i])] : 0.0f;
    }
  }

  int32_t sample_gpu_residual_row(int row, float temperature, float min_p,
                                  float row_max, double row_Z,
                                  const GpuSparseSub& sub, double u_rand,
                                  const uint64_t* row_mask, int mask_words) override {
    if (row < 0 || row >= st_->logit_row_cap || sub.count < 0 || sub.count > GpuSparseSub::kMaxEntries) {
      vx::fail("GgufTpEngineBackend::sample_gpu_residual_row: invalid args");
    }
    const float eff_mult = st_->last_logits_scaled ? 1.0f : st_->spec.output_multiplier;
    const float eff_cap = st_->last_logits_scaled ? 0.0f : st_->spec.final_logit_softcap;
    const int W = st_->world;

    double mass_sum = 0.0;
    for (int r = 0; r < W; ++r) mass_sum += st_->last_shard_mass[static_cast<size_t>(row)][static_cast<size_t>(r)];
    if (mass_sum <= 1e-12) {
      GpuLogitQuery eq{};
      GpuRowProbStats st{};
      const uint64_t* rm_arr[1] = {row_mask};
      query_gpu_tree_probs_offset(row, 1, temperature, min_p, eq, st, row_mask ? rm_arr : nullptr, mask_words);
    }

    std::array<kern::gpu::DevSparseSub64, kMaxTpWorld> dsub{};
    std::array<double, kMaxTpWorld> sub_removed{};
    if (sub.count > 0) {
      float p_sub[GpuSparseSub::kMaxEntries] = {};
      query_gpu_row_tok_probs(row, temperature, min_p, row_max, row_Z,
                              sub.ids, sub.count, p_sub, row_mask, mask_words);
      for (int i = 0; i < sub.count; ++i) {
        const int32_t id = sub.ids[i];
        const float sp = sub.probs[i];
        for (int r = 0; r < W; ++r) {
          const auto& rs = st_->rk[r];
          if (id >= rs.head_vocab_off && id < rs.head_vocab_off + rs.head_local_rows) {
            auto& ds = dsub[static_cast<size_t>(r)];
            ds.ids[ds.count] = id - rs.head_vocab_off;
            ds.probs[ds.count] = sp;
            ds.count++;
            sub_removed[static_cast<size_t>(r)] += static_cast<double>(std::min(p_sub[i], sp));
            break;
          }
        }
      }
    }

    std::array<double, kMaxTpWorld> rem_m{};
    double rem_tot = 0.0;
    for (int r = 0; r < W; ++r) {
      rem_m[static_cast<size_t>(r)] =
          std::max(0.0, st_->last_shard_mass[static_cast<size_t>(row)][static_cast<size_t>(r)] - sub_removed[static_cast<size_t>(r)]);
      rem_tot += rem_m[static_cast<size_t>(r)];
    }
    const bool use_rem = (rem_tot > 1e-12);
    double wtot = 0.0;
    std::array<double, kMaxTpWorld> w{};
    for (int r = 0; r < W; ++r) {
      w[static_cast<size_t>(r)] = use_rem ? rem_m[static_cast<size_t>(r)]
                                          : st_->last_shard_mass[static_cast<size_t>(row)][static_cast<size_t>(r)];
      wtot += w[static_cast<size_t>(r)];
    }
    const double target = std::clamp(u_rand, 0.0, 1.0) * wtot;
    int chosen_r = W - 1;
    double local_u = 0.0;
    double acc = 0.0;
    for (int r = 0; r < W; ++r) {
      if (w[static_cast<size_t>(r)] > 0.0 && (target < acc + w[static_cast<size_t>(r)] || r == W - 1)) {
        chosen_r = r;
        local_u = std::clamp((target - acc) / w[static_cast<size_t>(r)], 0.0, 1.0);
        break;
      }
      acc += w[static_cast<size_t>(r)];
    }
    auto& rs = st_->rk[chosen_r];
    AXD_TP2_CK(cudaSetDevice(rs.dev));
    const int word_off = rs.head_vocab_off / 64;
    const int words_local = (rs.head_local_rows + 63) / 64;
    const uint64_t* mp = (row_mask && mask_words > word_off) ? (row_mask + word_off) : nullptr;
    const int mw = (row_mask && mask_words > word_off) ? std::min(mask_words - word_off, words_local) : 0;
    kern::gpu::DevSparseSub64 empty_sub{};
    int32_t local_tok = 0;
    AXD_TP2_CK(kern::gpu::gpu_sample_residual_row(
        rs.compute_stream, rs.gpu_sampler, rs.d_logits, row, rs.head_local_rows,
        eff_mult, eff_cap, temperature, min_p, row_max, row_Z,
        use_rem ? dsub[static_cast<size_t>(chosen_r)] : empty_sub, local_u, local_tok, mp, mw));
    return rs.head_vocab_off + local_tok;
  }

 private:
  struct LastBatchWin {
    int slot_id = 0;
    std::vector<int32_t> tokens;
  };
  std::unique_ptr<GgufTpState> st_;
  std::vector<LastBatchWin> last_batch_windows_;
  int last_batch_tree_slot_ = -1;
};

}  // namespace

bool can_use_gguf_tp(const ref::RawDenseWeights& weights,
                     const plan::SplitPlan& split_plan,
                     const EngineConfig& cfg,
                     std::string* why_not) {
  auto reject = [&](const std::string& r) {
    if (why_not) *why_not = r;
    return false;
  };
  const int world = static_cast<int>(cfg.devices.size());
  if (world != 2 && world != 4) {
    return reject("TP requires 2 or 4 CUDA devices");
  }
  for (int i = 0; i < world; ++i) {
    for (int j = 0; j < i; ++j) {
      if (cfg.devices[static_cast<size_t>(j)] == cfg.devices[static_cast<size_t>(i)]) {
        return reject("duplicate CUDA device " + std::to_string(cfg.devices[static_cast<size_t>(i)]));
      }
    }
  }
  if (split_plan.tp_world <= 1) {
    return reject("SplitPlan selected non-TP mode (single-GPU or PipelineParallel)");
  }
  const auto& spec = weights.spec;
  if (spec.n_layer <= 0 || spec.n_embd <= 0 || spec.n_layer > 511 ||
      static_cast<int>(weights.layers.size()) < spec.n_layer) {
    return reject("invalid DenseModelSpec or n_layer > 511");
  }
  if (split_plan.attn_layers_in_vram < spec.n_layer ||
      split_plan.host_pinned_dma_bytes > 0 ||
      split_plan.host_avx2_ram_bytes > 0) {
    return reject("TP requires 100% Full-VRAM residency per GPU without host DMA/CPU offload");
  }
  if (!weights.output_head.ptr() || weights.output_head.nrows < spec.n_vocab ||
      weights.output_head.ncols != spec.n_embd) {
    return reject("output_head tensor missing or shape mismatch");
  }
  if (vx::ggml_is_txq(weights.output_head.type) &&
      ((spec.n_vocab % 16) != 0 || (spec.n_embd % 128) != 0 || spec.n_vocab < 16 * world)) {
    return reject("TXQ output_head requires n_vocab % 16 == 0, n_embd % 128 == 0, and n_vocab >= 16 * TP world");
  }
  for (int l = 0; l < spec.n_layer; ++l) {
    const auto& ls = spec.layers[static_cast<size_t>(l)];
    const auto& lw = weights.layers[static_cast<size_t>(l)];
    if (ls.n_head < world || (ls.n_head % world) != 0) {
      return reject("layer " + std::to_string(l) + " n_head=" + std::to_string(ls.n_head) +
                    " not divisible by TP world=" + std::to_string(world));
    }
    const int nh_l = ls.n_head / world;
    const int gqa = (ls.n_head_kv > 0) ? (ls.n_head / ls.n_head_kv) : 0;
    const bool kv_even = (ls.n_head_kv >= world) && ((ls.n_head_kv % world) == 0);
    if (ls.n_head_kv < 1 || (ls.n_head % ls.n_head_kv) != 0 ||
        (!kv_even && (nh_l % gqa) != 0 && (gqa % nh_l) != 0)) {
      return reject("layer " + std::to_string(l) + " unsupported GQA KV sharding (n_head=" +
                    std::to_string(ls.n_head) + ", n_head_kv=" + std::to_string(ls.n_head_kv) +
                    ", TP=" + std::to_string(world) + ")");
    }
    if (!ls.has_ffn_gate || !lw.ffn_gate.ptr()) {
      return reject("layer " + std::to_string(l) + " non-gated FFN (has_ffn_gate=false) is not supported in GGUF TP");
    }
    if (!lw.wq.ptr() || !lw.wk.ptr() || (!ls.k_eq_v && !lw.wv.ptr()) || !lw.wo.ptr() ||
        !lw.ffn_up.ptr() || !lw.ffn_down.ptr()) {
      return reject("layer " + std::to_string(l) + " missing required attention/FFN projection tensor");
    }
    const uint32_t at = lw.wq.type;
    if (vx::ggml_is_txq(at)) {
      const int ql_chk = nh_l * ls.head_dim;
      int kh0_chk = 0, nhkv_chk = 0;
      GgufTpState::tp_kv_head_slice(ls.n_head, ls.n_head_kv, world, 0, kh0_chk, nhkv_chk);
      const int kvl_chk = nhkv_chk * ls.head_dim;
      if ((ql_chk % 16) != 0 || (kvl_chk % 16) != 0 || (spec.n_embd % 128) != 0) {
        return reject("layer " + std::to_string(l) +
                      " TXQ attention shard dims must satisfy q_local%16==0, kv_local%16==0, n_embd%128==0");
      }
    }
    if (lw.wk.type != at ||
        (!ls.k_eq_v && lw.wv.type != at) ||
        (ls.has_attn_gate && lw.wgate.ptr() && lw.wgate.type != at)) {
      return reject("layer " + std::to_string(l) + " has mixed Q/K/V/Gate attention quantization types (attn_q=" +
                    std::string(vx::ggml_type_name(at)) + ", attn_k=" + std::string(vx::ggml_type_name(lw.wk.type)) +
                    (!ls.k_eq_v ? (", attn_v=" + std::string(vx::ggml_type_name(lw.wv.type))) : "") + ")");
    }
    const uint32_t wot = lw.wo.type;
    const uint32_t ft = lw.ffn_gate.type;
    const uint32_t dnt = lw.ffn_down.type;
    if (lw.ffn_up.type != ft) {
      return reject("layer " + std::to_string(l) + " has mixed Gate/Up FFN quantization types (ffn_gate=" +
                    std::string(vx::ggml_type_name(ft)) + ", ffn_up=" + std::string(vx::ggml_type_name(lw.ffn_up.type)) + ")");
    }
    const int q_local = nh_l * ls.head_dim;
    if (vx::ggml_is_txq(wot) && ((spec.n_embd % 16) != 0 || (q_local % 128) != 0)) {
      return reject("layer " + std::to_string(l) + " TXQ Wo shard dims must satisfy n_embd%16==0 and q_local%128==0");
    }
    const auto woti = vx::ggml_type_info(wot);
    const int wo_be = is_trellis128_type(wot)
                          ? 128
                          : (vx::quant::nvfp4::is_nvfp4(static_cast<int>(wot))
                                 ? 64
                                 : (woti ? static_cast<int>(woti->block_elems) : 32));
    if (wo_be > 0 && (q_local % wo_be) != 0) {
      return reject("layer " + std::to_string(l) + " q_local=" + std::to_string(q_local) +
                    " not divisible by " + std::to_string(wo_be) + " for " +
                    std::string(vx::ggml_type_name(wot)) + " Wo sharding");
    }
    const int ffn_unit = tp_ffn_unit(ft, dnt);
    if (ls.n_ff < world * ffn_unit || (ls.n_ff % ffn_unit) != 0) {
      return reject("layer " + std::to_string(l) + " n_ff=" + std::to_string(ls.n_ff) +
                    " not divisible by " + std::to_string(ffn_unit) + " (min " +
                    std::to_string(world * ffn_unit) + ")");
    }
    if (vx::ggml_is_txq(ft) && ((spec.n_embd % 128) != 0)) {
      return reject("layer " + std::to_string(l) + " TXQ Gate+Up requires n_embd%128==0");
    }
    if (vx::ggml_is_txq(dnt) && ((spec.n_embd % 16) != 0)) {
      return reject("layer " + std::to_string(l) + " TXQ Down requires n_embd%16==0");
    }
  }
  return true;
}

std::unique_ptr<EngineBackend> make_gguf_tp_engine_backend(const ref::RawDenseWeights& weights,
                                                           const plan::SplitPlan& split_plan,
                                                           const EngineConfig& cfg) {
  return std::make_unique<GgufTpEngineBackend>(weights, split_plan, cfg);
}

bool prepare_tp_p2p(std::span<const int> devices, plan::TpLinkMode link_mode, TpCommTransport* out_transport) {
  if (out_transport) *out_transport = TpCommTransport::HostMailboxLl8;
  plan::TpLinkMode eff = link_mode;
  if (eff == plan::TpLinkMode::Auto) {
    if (const char* env_link = (std::getenv("CX_TP_LINK") ? std::getenv("CX_TP_LINK") : std::getenv("VXD_TP_LINK")); env_link && env_link[0] != '\0') {
      if (std::strcmp(env_link, "host") == 0) eff = plan::TpLinkMode::Host;
      else if (std::strcmp(env_link, "p2p") == 0) eff = plan::TpLinkMode::P2P;
      else if (std::strcmp(env_link, "pcie") == 0) eff = plan::TpLinkMode::PcieP2P;
    }
  }
  const int w = static_cast<int>(devices.size());
  const bool require_p2p = (eff == plan::TpLinkMode::P2P || eff == plan::TpLinkMode::PcieP2P);
  if (eff == plan::TpLinkMode::Host) return false;
  if (w != 2 && w != 4) {
    if (require_p2p) {
      vx::fail("TP: --tp-link {} requires 2 or 4 valid CUDA devices (got {})",
               (eff == plan::TpLinkMode::PcieP2P) ? "pcie" : "p2p", w);
    }
    return false;
  }
  for (int i = 0; i < w; ++i) {
    if (devices[static_cast<size_t>(i)] < 0) {
      if (require_p2p) vx::fail("TP: invalid CUDA device {}", devices[static_cast<size_t>(i)]);
      return false;
    }
    for (int j = 0; j < i; ++j) {
      if (devices[static_cast<size_t>(j)] == devices[static_cast<size_t>(i)]) {
        if (require_p2p) vx::fail("TP: duplicate CUDA device {}", devices[static_cast<size_t>(i)]);
        return false;
      }
    }
  }

  int orig_dev = 0;
  const bool have_orig = (cudaGetDevice(&orig_dev) == cudaSuccess);
  if (!have_orig) (void)cudaGetLastError();

  bool all_can_access = true;
  bool all_native_atomic = true;
  for (int i = 0; i < w && all_can_access; ++i) {
    for (int j = i + 1; j < w; ++j) {
      const int da = devices[static_cast<size_t>(i)];
      const int db = devices[static_cast<size_t>(j)];
      int can_ab = 0, can_ba = 0;
      if (cudaDeviceCanAccessPeer(&can_ab, da, db) != cudaSuccess ||
          cudaDeviceCanAccessPeer(&can_ba, db, da) != cudaSuccess ||
          can_ab == 0 || can_ba == 0) {
        (void)cudaGetLastError();
        all_can_access = false;
        all_native_atomic = false;
        break;
      }
      int nat_ab = 0, nat_ba = 0;
      if (cudaDeviceGetP2PAttribute(&nat_ab, cudaDevP2PAttrNativeAtomicSupported, da, db) != cudaSuccess ||
          cudaDeviceGetP2PAttribute(&nat_ba, cudaDevP2PAttrNativeAtomicSupported, db, da) != cudaSuccess ||
          nat_ab == 0 || nat_ba == 0) {
        (void)cudaGetLastError();
        all_native_atomic = false;
      }
    }
  }

  std::vector<int> dev_vec(devices.begin(), devices.end());
  bool all_same_arch = true;
  {
    int base_maj = -1, base_min = -1;
    for (int d : dev_vec) {
      int maj = 0, min = 0;
      if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
          cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess) {
        if (base_maj < 0) { base_maj = maj; base_min = min; }
        else if (maj != base_maj || min != base_min) { all_same_arch = false; }
      }
    }
  }
  const bool all_same_arch_atomic = all_native_atomic && all_same_arch;
  const bool all_nvlink = all_can_access && all_same_arch_atomic && vx::probe::all_pairs_nvlink(dev_vec);
  const bool all_pix = all_can_access && !all_nvlink && all_same_arch_atomic;

  // In Auto mode:
  //   - All-pairs same-arch NVLink (`all_nvlink`) -> probe & activate `NvLinkTorq`!
  //   - All-pairs same-arch native-atomic PCIe switch (`all_pix`) -> probe & activate `PcieP2pLl8`!
  //   - Heterogeneous (`!all_same_arch`) or cross-root-complex PCIe (`NODE`/`SYS` without native atomics) -> skip BAR1 MMIO and use `HostMailboxLl8` cleanly.
  const bool allow_p2p_probe =
      all_can_access && all_same_arch && (require_p2p || all_nvlink || all_same_arch_atomic || all_pix);

  bool p2p_active = false;
  if (allow_p2p_probe) {
    std::vector<std::pair<int, int>> newly_enabled;
    auto disable_newly_enabled = [&]() {
      for (const auto& [src, dst] : newly_enabled) {
        if (cudaSetDevice(src) == cudaSuccess) (void)cudaDeviceDisablePeerAccess(dst);
      }
      (void)cudaGetLastError();
    };

    bool enable_ok = true;
    for (int i = 0; i < w && enable_ok; ++i) {
      for (int j = 0; j < w; ++j) {
        if (i == j) continue;
        const int src = devices[static_cast<size_t>(i)];
        const int dst = devices[static_cast<size_t>(j)];
        if (cudaSetDevice(src) != cudaSuccess) {
          (void)cudaGetLastError();
          enable_ok = false;
          break;
        }
        const cudaError_t st = cudaDeviceEnablePeerAccess(dst, 0);
        if (st == cudaSuccess) {
          newly_enabled.emplace_back(src, dst);
        } else if (st == cudaErrorPeerAccessAlreadyEnabled) {
          (void)cudaGetLastError();
        } else {
          (void)cudaGetLastError();
          enable_ok = false;
          break;
        }
      }
    }

    auto probe_u64_pair = [](int d0, int d1) -> bool {
      static std::mutex cache_mu;
      static std::vector<std::tuple<int, int, bool>> cache;
      {
        std::lock_guard<std::mutex> lk(cache_mu);
        for (const auto& [a, b, res] : cache) {
          if ((a == d0 && b == d1) || (a == d1 && b == d0)) return res;
        }
      }
      constexpr int kProbeCtas = 8;
      constexpr uint32_t kProbeThreads = static_cast<uint32_t>(kProbeCtas) * 256u;
      const size_t buf_bytes = static_cast<size_t>(kProbeThreads) * sizeof(uint64_t);
      uint64_t* in0 = nullptr;
      uint64_t* in1 = nullptr;
      uint32_t* ok0 = nullptr;
      uint32_t* ok1 = nullptr;
      cudaStream_t s0 = nullptr, s1 = nullptr;
      auto cleanup = [&]() {
        if (s0) { (void)cudaSetDevice(d0); (void)cudaStreamDestroy(s0); s0 = nullptr; }
        if (s1) { (void)cudaSetDevice(d1); (void)cudaStreamDestroy(s1); s1 = nullptr; }
        if (in0) { (void)cudaSetDevice(d0); (void)cudaFree(in0); in0 = nullptr; }
        if (ok0) { (void)cudaSetDevice(d0); (void)cudaFree(ok0); ok0 = nullptr; }
        if (in1) { (void)cudaSetDevice(d1); (void)cudaFree(in1); in1 = nullptr; }
        if (ok1) { (void)cudaSetDevice(d1); (void)cudaFree(ok1); ok1 = nullptr; }
        (void)cudaGetLastError();
      };
      bool verified = false;
      if (cudaSetDevice(d0) == cudaSuccess &&
          cudaMalloc(&in0, buf_bytes) == cudaSuccess &&
          cudaMalloc(&ok0, sizeof(uint32_t)) == cudaSuccess &&
          cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking) == cudaSuccess &&
          cudaMemsetAsync(in0, 0, buf_bytes, s0) == cudaSuccess &&
          cudaMemsetAsync(ok0, 0, sizeof(uint32_t), s0) == cudaSuccess &&
          cudaStreamSynchronize(s0) == cudaSuccess &&
          cudaSetDevice(d1) == cudaSuccess &&
          cudaMalloc(&in1, buf_bytes) == cudaSuccess &&
          cudaMalloc(&ok1, sizeof(uint32_t)) == cudaSuccess &&
          cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking) == cudaSuccess &&
          cudaMemsetAsync(in1, 0, buf_bytes, s1) == cudaSuccess &&
          cudaMemsetAsync(ok1, 0, sizeof(uint32_t), s1) == cudaSuccess &&
          cudaStreamSynchronize(s1) == cudaSuccess) {
        const uint32_t p01 = 0x13579BDFu, seq01 = 0x56584401u;
        const uint32_t p10 = 0x2468ACE0u, seq10 = 0x56584402u;
        (void)cudaSetDevice(d0);
        k_tpn_u64_link_probe<<<kProbeCtas, 256, 0, s0>>>(in1, in0, p01, seq01, p10, seq10, ok0);
        (void)cudaSetDevice(d1);
        k_tpn_u64_link_probe<<<kProbeCtas, 256, 0, s1>>>(in0, in1, p10, seq10, p01, seq01, ok1);
        uint32_t h_ok0 = 0u, h_ok1 = 0u;
        const bool sync0 = (cudaSetDevice(d0) == cudaSuccess && cudaStreamSynchronize(s0) == cudaSuccess &&
                            cudaMemcpy(&h_ok0, ok0, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        const bool sync1 = (cudaSetDevice(d1) == cudaSuccess && cudaStreamSynchronize(s1) == cudaSuccess &&
                            cudaMemcpy(&h_ok1, ok1, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        verified = sync0 && sync1 && (h_ok0 == kProbeThreads) && (h_ok1 == kProbeThreads);
      }
      cleanup();
      {
        std::lock_guard<std::mutex> lk(cache_mu);
        cache.emplace_back(d0, d1, verified);
      }
      return verified;
    };

    if (enable_ok) {
      bool all_probed = true;
      for (int i = 0; i < w && all_probed; ++i) {
        for (int j = i + 1; j < w; ++j) {
          if (!probe_u64_pair(devices[static_cast<size_t>(i)], devices[static_cast<size_t>(j)])) {
            all_probed = false;
            break;
          }
        }
      }
      if (all_probed) {
        p2p_active = true;
      } else {
        disable_newly_enabled();
      }
    } else {
      disable_newly_enabled();
    }
  }

  if (have_orig) {
    (void)cudaSetDevice(orig_dev);
    (void)cudaGetLastError();
  }

  if (require_p2p && !p2p_active) {
    vx::fail("TP={}: --tp-link {} requested, but all-pairs CUDA P2P could not be enabled/verified (all_can_access={}, all_same_arch={})",
             w, (eff == plan::TpLinkMode::PcieP2P) ? "pcie" : "p2p", all_can_access ? 1 : 0, all_same_arch ? 1 : 0);
  }
  if (p2p_active && out_transport) {
    if (eff == plan::TpLinkMode::PcieP2P) {
      *out_transport = TpCommTransport::PcieP2pLl8;
    } else if (all_nvlink) {
      *out_transport = TpCommTransport::NvLinkTorq;
    } else {
      *out_transport = TpCommTransport::PcieP2pLl8;
    }
  }
  return p2p_active;
}

bool prepare_tp2_p2p(int dev0, int dev1, plan::TpLinkMode link_mode) {
  const std::array<int, 2> devs{dev0, dev1};
  return prepare_tp_p2p(devs, link_mode, nullptr);
}

}  // namespace axd::engine
