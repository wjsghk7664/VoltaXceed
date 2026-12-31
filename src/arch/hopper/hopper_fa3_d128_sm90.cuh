#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/hopper_fa3_d128_sm90.cuh
// Native Hopper (sm_90a) 2-CTA/SM Cooperative 2-Warpgroup Double-Buffered FlashAttention-3 (`D = 128`)
// with Split-KV SM Saturation for Dense Prefill:
//   - `kBQ = 128` (2 WGs x 64 Q-rows = 256 threads), `kBK = 64`, `kD = 128`, `97 KiB` SMEM (`Q[32K]+2*K[32K]+2*V[32K]+slots`):
//     fits **2 CTAs/SM** (`194 KiB <= 227 KiB`, `<= 128 regs`, STRICT `0 B` spills -> `4 WGs/SM`, `512` KV-dequant threads/SM!)
//   - **4x higher KV-dequant throughput/SM** vs 1-CTA/128T warp-specialized producer (all 256T/CTA x 2 CTAs/SM
//     cooperatively load & dequant KV in ONLY 4 `uint4`s/thread, with ZERO `bar.sync 2/3` artificial serialization!)
//   - **100% Async WGMMA + KV Load/Dequant Overlap**:
//     - `V[cur]` load+dequant runs overlapped BEHIND `Q * K[cur]^T` SS WGMMA (`8x HGMMA.64x64x16.F32`)
//     - `K[nxt]` load+dequant runs overlapped BEHIND `P * V[cur]` RS WGMMA (`8x HGMMA.64x64x16.F32`)
//     - `2 CTAs/SM` hides Online Softmax (`MUFU.EX2`) of CTA 0 behind WGMMA of CTA 1 with only 2 hardware `__syncthreads()`!
//   - Compile-time `<KV_INT8, HAS_SOFTCAP, SPLIT_KV>` specialization + Split-KV + PDL combine!
//   - Full parity: GQA, causal + `prefix_len`, SWA circular ring, attention logit `softcap`, 16-token paged KV.

#include <cstdint>

#include "arch/hopper/hopper_pdl.cuh"
#include "arch/hopper/hopper_tma.cuh"
#include "arch/hopper/hopper_wgmma.cuh"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace vx::arch::hopper {

__device__ __forceinline__ uint4 hop_int8x8_to_half8_scaled(uint2 q_u2, __half sc_h) {
  const __half2 sc_h2 = __half2half2(sc_h);
  const uint32_t u0 = q_u2.x ^ 0x80808080u;
  const uint32_t u1 = q_u2.y ^ 0x80808080u;
  const uint32_t exp64 = 0x64006400u;
  const uint32_t nb_u = 0xE480E480u;
  const __half2 neg_bias = *reinterpret_cast<const __half2*>(&nb_u);
  const uint32_t p0 = __byte_perm(u0, exp64, 0x5150u);
  const uint32_t p1 = __byte_perm(u0, exp64, 0x5352u);
  const uint32_t p2 = __byte_perm(u1, exp64, 0x5150u);
  const uint32_t p3 = __byte_perm(u1, exp64, 0x5352u);
  union { uint4 u4; __half2 h2[4]; } out;
  out.h2[0] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p0), neg_bias), sc_h2);
  out.h2[1] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p1), neg_bias), sc_h2);
  out.h2[2] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p2), neg_bias), sc_h2);
  out.h2[3] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p3), neg_bias), sc_h2);
  return out.u4;
}

__device__ __forceinline__ float hop_fast_tanhf(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#else
  return tanhf(x);
#endif
}

__device__ __forceinline__ float hop_fast_exp2f(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#else
  return exp2f(x);
#endif
}

template <bool KV_INT8, bool HAS_SOFTCAP = false, bool SPLIT_KV = false>
__global__ void __launch_bounds__(256, 2) k_hopper_fa3_d128_wgmma_sm90(
    const float* CX_PDL_RESTRICT q,
    const void* CX_PDL_RESTRICT k_cache_raw,
    const void* CX_PDL_RESTRICT v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* CX_PDL_RESTRICT attn_out,
    const __half* CX_PDL_RESTRICT k_scale_cache,
    const __half* CX_PDL_RESTRICT v_scale_cache,
    const int32_t* __restrict__ block_table,
    int n_splits,
    float* CX_PDL_RESTRICT part_o,
    float* CX_PDL_RESTRICT part_m,
    float* CX_PDL_RESTRICT part_l) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  constexpr int kBQ = 128;
  constexpr int kBK = 64;
  constexpr int kD = 128;
  constexpr float kLog2e = 1.4426950408889634f;
  constexpr float kNegInf = -1e30f;

  // 97 KiB SMEM -> 2 CTAs/SM = 194 KiB <= 227 KiB on H100/H200!
  // Precomputing `kv_slot[2][64]` in SMEM eliminates live slot arrays & descriptor registers -> 0 B spill @ <=128 regs!
  struct alignas(1024) Fa3D128Smem2Wg {
    alignas(1024) __half  Q[2][2][64 * 64];  // 32 KiB: [wg 0..1][d_sl 0..1][64 rows x 64 half]
    alignas(1024) __half  K[2][2][64 * 64];  // 32 KiB: [stage 0..1][d_sl 0..1][64 rows x 64 half]
    alignas(1024) __half  V[2][2][64 * 64];  // 32 KiB: [stage 0..1][d_sl 0..1][64 rows x 64 half]
    alignas(16)   int32_t kv_slot[2][64];    // 512 B: double-buffered precomputed KV row slots
    alignas(16)   int32_t meta[8];           // 32 B: CTA-uniform bounds (keeps 8/8 variants 0 B spill!)
  };
  extern __shared__ uint8_t raw_smem[];
  Fa3D128Smem2Wg& sm = *reinterpret_cast<Fa3D128Smem2Wg*>(raw_smem);

  const int hkv = static_cast<int>(blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  const int rev_by = static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y);
  const int base_flat_q = rev_by * kBQ;
  if (base_flat_q >= total_q) return;

  const int sp = SPLIT_KV ? static_cast<int>(blockIdx.z) : 0;
  const int first_pos = prefix_len + (base_flat_q / gqa);
  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int last_pos = prefix_len + (last_flat_q / gqa);
  const int cta_t_start = is_sliding ? max(0, first_pos - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, last_pos + 1);
  const int cta_full_min_t = is_sliding ? max(0, last_pos - sliding_window + 1) : 0;
  const int t_begin_all = (cta_t_start / kBK) * kBK;
  const int total_tiles_all = (cta_t_end > t_begin_all) ? ((cta_t_end - t_begin_all + kBK - 1) / kBK) : 0;

  int tile_beg = 0;
  int tile_end = total_tiles_all;
  if constexpr (SPLIT_KV) {
    const int tiles_per_sp = (total_tiles_all + n_splits - 1) / n_splits;
    tile_beg = sp * tiles_per_sp;
    tile_end = min(total_tiles_all, tile_beg + tiles_per_sp);
  }
  const int n_tiles = tile_end - tile_beg;
  const int tid = static_cast<int>(threadIdx.x);  // 0..255 (2 WGs)

  if (n_tiles <= 0) {
    if constexpr (SPLIT_KV) {
      if (tid < kBQ) {
        const int fq = base_flat_q + tid;
        if (fq < total_q) {
          const int q_m = fq / gqa;
          const int q_h = hkv * gqa + (fq - q_m * gqa);
          const size_t ml_idx = static_cast<size_t>(q_m * n_head + q_h) * static_cast<size_t>(n_splits) + sp;
          part_m[ml_idx] = kNegInf;
          part_l[ml_idx] = 0.0f;
        }
      }
    } else {
      for (int idx = tid; idx < kBQ * (kD / 4); idx += 256) {
        const int rq = idx >> 5;
        const int c4 = (idx & 31) << 2;
        const int fq = base_flat_q + rq;
        if (fq < total_q) {
          const int q_m = fq / gqa;
          const int q_h = hkv * gqa + (fq - q_m * gqa);
          *reinterpret_cast<float4*>(attn_out + (static_cast<size_t>(q_m) * n_head + q_h) * kD + c4) =
              make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      }
    }
    pdl_launch_dependents();
    return;
  }

  pdl_wait();

  const int t_begin = t_begin_all + tile_beg * kBK;
  const int wg = tid >> 7;      // 0 or 1
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = (warp << 4) + g;
  const int r1 = r0 + 8;

  // 1) All 256 threads cooperatively load Q[0..127, 0..127] -> 128B-swizzled sm.Q[wg][d_sl]
  {
    const float q_scale = HAS_SOFTCAP ? attn_scale : (attn_scale * kLog2e);
    const int c8 = tid & 15;
    const int d8 = c8 << 3;
    const int d_sl = c8 >> 3;
    const uint32_t col_b = static_cast<uint32_t>((c8 & 7) << 4);
    const int rq_base = tid >> 4;
#pragma unroll 1
    for (int u = 0; u < 8; ++u) {
      const int rq = rq_base + (u << 4);
      const int fq = base_flat_q + rq;
      uint4 qh4 = make_uint4(0u, 0u, 0u, 0u);
      if (fq < total_q) {
        const int q_m = fq / gqa;
        const int q_h = hkv * gqa + (fq - q_m * gqa);
        const float* qp = q + (static_cast<size_t>(q_m) * n_head + q_h) * kD + d8;
        const float4 f0 = __ldg(reinterpret_cast<const float4*>(qp));
        const float4 f1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
        const __half2 h0 = __floats2half2_rn(f0.x * q_scale, f0.y * q_scale);
        const __half2 h1 = __floats2half2_rn(f0.z * q_scale, f0.w * q_scale);
        const __half2 h2 = __floats2half2_rn(f1.x * q_scale, f1.y * q_scale);
        const __half2 h3 = __floats2half2_rn(f1.z * q_scale, f1.w * q_scale);
        qh4 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                         *reinterpret_cast<const uint32_t*>(&h1),
                         *reinterpret_cast<const uint32_t*>(&h2),
                         *reinterpret_cast<const uint32_t*>(&h3));
      }
      *reinterpret_cast<uint4*>(
          reinterpret_cast<uint8_t*>(sm.Q[rq >> 6][d_sl]) +
          gmma_sw128_2d_byte_offset(static_cast<uint32_t>(rq & 63), col_b)) = qh4;
    }
  }

  auto resolve_slot_one = [&](int t) -> int {
    if (t < cta_t_start || t >= cta_t_end) return -1;
    if (block_table != nullptr) {
      const int bid = __ldg(block_table + (t >> 4));
      return (bid >= 0) ? ((bid << 4) + (t & 15)) : -1;
    }
    if (is_sliding && kv_ring_cap > 0) {
      return t % kv_ring_cap;
    }
    return t;
  };

  // Precompute slots for jt=0 into sm.kv_slot[0] (64 threads in parallel) + store CTA-uniform meta
  if (tid < kBK) {
    sm.kv_slot[0][tid] = resolve_slot_one(t_begin + tid);
  }
  if (tid == 0) {
    sm.meta[0] = cta_t_start;
    sm.meta[1] = cta_t_end;
    sm.meta[2] = cta_full_min_t;
    sm.meta[3] = base_flat_q;
    sm.meta[4] = total_q;
    sm.meta[5] = gqa;
    sm.meta[6] = t_begin;
    sm.meta[7] = n_tiles;
  }
  __syncthreads();

  auto load_kv_tile = [&](int st, bool is_v) {
    const int kv_c8 = tid & 15;
    const int kv_d8 = kv_c8 << 3;
    const int kv_sl = kv_c8 >> 3;
    const uint32_t kv_col_b = static_cast<uint32_t>((kv_c8 & 7) << 4);
    const int kv_r_base = tid >> 4;
    const void* raw = is_v ? v_cache_raw : k_cache_raw;
    const __half* sc_cache = is_v ? v_scale_cache : k_scale_cache;
    __half* dst_base = is_v ? sm.V[st][kv_sl] : sm.K[st][kv_sl];
#pragma unroll 1
    for (int u = 0; u < 4; ++u) {
      const int k_row = kv_r_base + (u << 4);
      const int slot = sm.kv_slot[st][k_row];
      uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const size_t head_idx = static_cast<size_t>(slot) * static_cast<size_t>(n_head_kv) + hkv;
        if constexpr (KV_INT8) {
          const __half sc = __ldg(&sc_cache[head_idx]);
          const uint2 q_u2 = __ldg(reinterpret_cast<const uint2*>(
              static_cast<const int8_t*>(raw) + head_idx * kD + kv_d8));
          kv4 = hop_int8x8_to_half8_scaled(q_u2, sc);
        } else {
          kv4 = __ldg(reinterpret_cast<const uint4*>(
              static_cast<const __half*>(raw) + head_idx * kD + kv_d8));
        }
      }
      *reinterpret_cast<uint4*>(
          reinterpret_cast<uint8_t*>(dst_base) +
          gmma_sw128_2d_byte_offset(static_cast<uint32_t>(k_row), kv_col_b)) = kv4;
    }
  };

  // Preload K[0]
  load_kv_tile(0, /*is_v=*/false);
  fence_proxy_async_shared_cta();
  __syncthreads();

  float o_acc[2][32];
#pragma unroll
  for (int vsl = 0; vsl < 2; ++vsl) {
#pragma unroll
    for (int i = 0; i < 32; ++i) o_acc[vsl][i] = 0.0f;
  }
  float m_row0 = kNegInf;
  float m_row1 = kNegInf;
  float l_row0 = 0.0f;
  float l_row1 = 0.0f;

  for (int jt = 0; jt < sm.meta[7]; ++jt) {
    const int cur = jt & 1;
    const int nxt = cur ^ 1;
    const int t0 = sm.meta[6] + jt * kBK;

    // ---- Phase 1: Issue 8x SS FP16 WGMMA `S = Q * K[cur]^T` (async; scoped descs -> 0 live regs in softmax!) ----
    float s_acc[32];
    {
      const uint64_t dq0 = make_gmma_desc_sw128(sm.Q[wg][0], 1024u, 16u);
      const uint64_t dq1 = dq0 + 512ull;
      const uint64_t dk0 = make_gmma_desc_sw128(sm.K[cur][0], 1024u, 16u);
      const uint64_t dk1 = dk0 + 512ull;
      wgmma_fence();
      wgmma_m64n64k16_f32_f16_ss<0, 0, 0>(s_acc, dq0 + 0ull, dk0 + 0ull);
      wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, dq0 + 2ull, dk0 + 2ull);
      wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, dq0 + 4ull, dk0 + 4ull);
      wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, dq0 + 6ull, dk0 + 6ull);
      wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, dq1 + 0ull, dk1 + 0ull);
      wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, dq1 + 2ull, dk1 + 2ull);
      wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, dq1 + 4ull, dk1 + 4ull);
      wgmma_m64n64k16_f32_f16_ss<1, 0, 0>(s_acc, dq1 + 6ull, dk1 + 6ull);
      wgmma_commit_group();
    }

    // OVERLAPPED behind Q*K^T WGMMA: load V[cur] + precompute slots for jt+1!
    load_kv_tile(cur, /*is_v=*/true);
    if (jt + 1 < sm.meta[7] && tid < kBK) {
      const int t_n = t0 + kBK + tid;
      int sl_n = -1;
      if (t_n >= sm.meta[0] && t_n < sm.meta[1]) {
        if (block_table != nullptr) {
          const int bid = __ldg(block_table + (t_n >> 4));
          sl_n = (bid >= 0) ? ((bid << 4) + (t_n & 15)) : -1;
        } else if (is_sliding && kv_ring_cap > 0) {
          sl_n = t_n % kv_ring_cap;
        } else {
          sl_n = t_n;
        }
      }
      sm.kv_slot[nxt][tid] = sl_n;
    }
    fence_proxy_async_shared_cta();
    wgmma_wait_group<0>();
    __syncthreads();

    // ---- Phase 2: Online Softmax + Conditional O Rescale + In-Place P_reg Pack (0 extra regs!) ----
    if constexpr (HAS_SOFTCAP) {
      const float inv_softcap = 1.0f / softcap;
      const float softcap_log2e = softcap * kLog2e;
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        s_acc[i] = softcap_log2e * hop_fast_tanhf(s_acc[i] * inv_softcap);
      }
    }

    const int m_base_q = sm.meta[3];
    const int m_total_q = sm.meta[4];
    const int m_gqa = sm.meta[5];
    const int m_t_end = sm.meta[1];
    const int fq0 = m_base_q + (wg << 6) + r0;
    const int fq1 = m_base_q + (wg << 6) + r1;
    const bool vq0 = (fq0 < m_total_q);
    const bool vq1 = (fq1 < m_total_q);
    const int q_pos0 = vq0 ? (prefix_len + (fq0 / m_gqa)) : -1;
    const int q_pos1 = vq1 ? (prefix_len + (fq1 / m_gqa)) : -1;

    float local_max0 = kNegInf;
    float local_max1 = kNegInf;
    const bool full_valid = vq0 && vq1 && (t0 >= sm.meta[2]) &&
                            ((t0 + kBK - 1) <= min(q_pos0, q_pos1)) && (t0 + kBK <= m_t_end);
    if (full_valid) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        local_max0 = fmaxf(local_max0, fmaxf(s_acc[4 * i + 0], s_acc[4 * i + 1]));
        local_max1 = fmaxf(local_max1, fmaxf(s_acc[4 * i + 2], s_acc[4 * i + 3]));
      }
    } else {
      const int min_t0 = (vq0 && is_sliding) ? max(0, q_pos0 - sliding_window + 1) : 0;
      const int min_t1 = (vq1 && is_sliding) ? max(0, q_pos1 - sliding_window + 1) : 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c0 = t0 + (i << 3) + (t4 << 1);
        const int c1 = c0 + 1;
        if (!(vq0 && (c0 >= min_t0) && (c0 <= q_pos0) && (c0 < m_t_end))) s_acc[4 * i + 0] = kNegInf;
        if (!(vq0 && (c1 >= min_t0) && (c1 <= q_pos0) && (c1 < m_t_end))) s_acc[4 * i + 1] = kNegInf;
        if (!(vq1 && (c0 >= min_t1) && (c0 <= q_pos1) && (c0 < m_t_end))) s_acc[4 * i + 2] = kNegInf;
        if (!(vq1 && (c1 >= min_t1) && (c1 <= q_pos1) && (c1 < m_t_end))) s_acc[4 * i + 3] = kNegInf;
        local_max0 = fmaxf(local_max0, fmaxf(s_acc[4 * i + 0], s_acc[4 * i + 1]));
        local_max1 = fmaxf(local_max1, fmaxf(s_acc[4 * i + 2], s_acc[4 * i + 3]));
      }
    }
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xFFFFFFFFu, local_max0, 1));
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xFFFFFFFFu, local_max0, 2));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xFFFFFFFFu, local_max1, 1));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xFFFFFFFFu, local_max1, 2));

    const float new_m0 = fmaxf(m_row0, local_max0);
    const float new_m1 = fmaxf(m_row1, local_max1);
    const float alpha0 = (new_m0 > m_row0 && l_row0 > 0.0f) ? hop_fast_exp2f(m_row0 - new_m0) : 1.0f;
    const float alpha1 = (new_m1 > m_row1 && l_row1 > 0.0f) ? hop_fast_exp2f(m_row1 - new_m1) : 1.0f;

    if (jt > 0 && (alpha0 != 1.0f || alpha1 != 1.0f)) {
#pragma unroll
      for (int vsl = 0; vsl < 2; ++vsl) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          o_acc[vsl][4 * i + 0] *= alpha0;
          o_acc[vsl][4 * i + 1] *= alpha0;
          o_acc[vsl][4 * i + 2] *= alpha1;
          o_acc[vsl][4 * i + 3] *= alpha1;
        }
      }
    }

    // Pack P[64x64] directly into the lower 16 words of `s_acc` (disjoint order: ks reads 8*ks..8*ks+7, writes 4*ks..4*ks+3)!
    float local_sum0 = 0.0f;
    float local_sum1 = 0.0f;
    const bool nm0_ok = full_valid || (new_m0 > -1e29f);
    const bool nm1_ok = full_valid || (new_m1 > -1e29f);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int i0 = ks << 1;
      const int i1 = i0 + 1;
      const float p00 = (full_valid || (nm0_ok && s_acc[4 * i0 + 0] > -1e29f)) ? hop_fast_exp2f(s_acc[4 * i0 + 0] - new_m0) : 0.0f;
      const float p01 = (full_valid || (nm0_ok && s_acc[4 * i0 + 1] > -1e29f)) ? hop_fast_exp2f(s_acc[4 * i0 + 1] - new_m0) : 0.0f;
      const float p10 = (full_valid || (nm1_ok && s_acc[4 * i0 + 2] > -1e29f)) ? hop_fast_exp2f(s_acc[4 * i0 + 2] - new_m1) : 0.0f;
      const float p11 = (full_valid || (nm1_ok && s_acc[4 * i0 + 3] > -1e29f)) ? hop_fast_exp2f(s_acc[4 * i0 + 3] - new_m1) : 0.0f;
      const float p02 = (full_valid || (nm0_ok && s_acc[4 * i1 + 0] > -1e29f)) ? hop_fast_exp2f(s_acc[4 * i1 + 0] - new_m0) : 0.0f;
      const float p03 = (full_valid || (nm0_ok && s_acc[4 * i1 + 1] > -1e29f)) ? hop_fast_exp2f(s_acc[4 * i1 + 1] - new_m0) : 0.0f;
      const float p12 = (full_valid || (nm1_ok && s_acc[4 * i1 + 2] > -1e29f)) ? hop_fast_exp2f(s_acc[4 * i1 + 2] - new_m1) : 0.0f;
      const float p13 = (full_valid || (nm1_ok && s_acc[4 * i1 + 3] > -1e29f)) ? hop_fast_exp2f(s_acc[4 * i1 + 3] - new_m1) : 0.0f;
      local_sum0 += (p00 + p01) + (p02 + p03);
      local_sum1 += (p10 + p11) + (p12 + p13);
      const __half2 h0 = __floats2half2_rn(p00, p01);
      const __half2 h1 = __floats2half2_rn(p10, p11);
      const __half2 h2 = __floats2half2_rn(p02, p03);
      const __half2 h3 = __floats2half2_rn(p12, p13);
      s_acc[4 * ks + 0] = __uint_as_float(*reinterpret_cast<const uint32_t*>(&h0));
      s_acc[4 * ks + 1] = __uint_as_float(*reinterpret_cast<const uint32_t*>(&h1));
      s_acc[4 * ks + 2] = __uint_as_float(*reinterpret_cast<const uint32_t*>(&h2));
      s_acc[4 * ks + 3] = __uint_as_float(*reinterpret_cast<const uint32_t*>(&h3));
    }
    local_sum0 += __shfl_xor_sync(0xFFFFFFFFu, local_sum0, 1);
    local_sum0 += __shfl_xor_sync(0xFFFFFFFFu, local_sum0, 2);
    local_sum1 += __shfl_xor_sync(0xFFFFFFFFu, local_sum1, 1);
    local_sum1 += __shfl_xor_sync(0xFFFFFFFFu, local_sum1, 2);

    l_row0 = fmaf(l_row0, alpha0, local_sum0);
    l_row1 = fmaf(l_row1, alpha1, local_sum1);
    m_row0 = new_m0;
    m_row1 = new_m1;

    // ---- Phase 3: Issue 8x RS FP16 WGMMA `O += P * V[cur]` (async) ----
    {
      const uint64_t dv0 = make_gmma_desc_sw128(sm.V[cur][0], 1024u, 16u);
      const uint64_t dv1 = dv0 + 512ull;
      const uint32_t p00 = __float_as_uint(s_acc[0]),  p01 = __float_as_uint(s_acc[1]),
                     p02 = __float_as_uint(s_acc[2]),  p03 = __float_as_uint(s_acc[3]);
      const uint32_t p10 = __float_as_uint(s_acc[4]),  p11 = __float_as_uint(s_acc[5]),
                     p12 = __float_as_uint(s_acc[6]),  p13 = __float_as_uint(s_acc[7]);
      const uint32_t p20 = __float_as_uint(s_acc[8]),  p21 = __float_as_uint(s_acc[9]),
                     p22 = __float_as_uint(s_acc[10]), p23 = __float_as_uint(s_acc[11]);
      const uint32_t p30 = __float_as_uint(s_acc[12]), p31 = __float_as_uint(s_acc[13]),
                     p32 = __float_as_uint(s_acc[14]), p33 = __float_as_uint(s_acc[15]);
      wgmma_fence();
      wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[0], p00, p01, p02, p03, dv0 + 0ull);
      wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[0], p10, p11, p12, p13, dv0 + 128ull);
      wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[0], p20, p21, p22, p23, dv0 + 256ull);
      wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[0], p30, p31, p32, p33, dv0 + 384ull);

      wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[1], p00, p01, p02, p03, dv1 + 0ull);
      wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[1], p10, p11, p12, p13, dv1 + 128ull);
      wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[1], p20, p21, p22, p23, dv1 + 256ull);
      wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[1], p30, p31, p32, p33, dv1 + 384ull);
      wgmma_commit_group();
    }

    // OVERLAPPED behind P*V WGMMA: all 256 threads cooperatively prefetch & dequant K[nxt]!
    if (jt + 1 < sm.meta[7]) {
      load_kv_tile(nxt, /*is_v=*/false);
      fence_proxy_async_shared_cta();
    }
    wgmma_wait_group<0>();
    if (jt + 1 < sm.meta[7]) {
      __syncthreads();
    }
  }

  pdl_launch_dependents();

  // Final output write (reload CTA-uniform bounds from SMEM so 0 live scalar regs cross main loop)
  const int f_base_q = sm.meta[3];
  const int f_total_q = sm.meta[4];
  const int f_gqa = sm.meta[5];
  const int fq0 = f_base_q + (wg << 6) + r0;
  const int fq1 = f_base_q + (wg << 6) + r1;
  const bool vq0 = (fq0 < f_total_q);
  const bool vq1 = (fq1 < f_total_q);
  const int q_m0 = vq0 ? (fq0 / f_gqa) : 0;
  const int q_h0 = vq0 ? (hkv * f_gqa + (fq0 - q_m0 * f_gqa)) : 0;
  const int q_m1 = vq1 ? (fq1 / f_gqa) : 0;
  const int q_h1 = vq1 ? (hkv * f_gqa + (fq1 - q_m1 * f_gqa)) : 0;
  if constexpr (!SPLIT_KV) {
    const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    float* out0 = vq0 ? (attn_out + (static_cast<size_t>(q_m0) * n_head + q_h0) * kD) : nullptr;
    float* out1 = vq1 ? (attn_out + (static_cast<size_t>(q_m1) * n_head + q_h1) * kD) : nullptr;
#pragma unroll
    for (int vsl = 0; vsl < 2; ++vsl) {
      const int d_base = vsl << 6;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int d0 = d_base + (i << 3) + (t4 << 1);
        if (vq0) {
          *reinterpret_cast<float2*>(out0 + d0) =
              make_float2(o_acc[vsl][4 * i + 0] * inv_l0, o_acc[vsl][4 * i + 1] * inv_l0);
        }
        if (vq1) {
          *reinterpret_cast<float2*>(out1 + d0) =
              make_float2(o_acc[vsl][4 * i + 2] * inv_l1, o_acc[vsl][4 * i + 3] * inv_l1);
        }
      }
    }
  } else {
    const size_t ml0 = vq0 ? (static_cast<size_t>(q_m0 * n_head + q_h0) * static_cast<size_t>(n_splits) + sp) : 0u;
    const size_t ml1 = vq1 ? (static_cast<size_t>(q_m1 * n_head + q_h1) * static_cast<size_t>(n_splits) + sp) : 0u;
    float* po0 = vq0 ? (part_o + ml0 * kD) : nullptr;
    float* po1 = vq1 ? (part_o + ml1 * kD) : nullptr;
#pragma unroll
    for (int vsl = 0; vsl < 2; ++vsl) {
      const int d_base = vsl << 6;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int d0 = d_base + (i << 3) + (t4 << 1);
        if (vq0) {
          *reinterpret_cast<float2*>(po0 + d0) = make_float2(o_acc[vsl][4 * i + 0], o_acc[vsl][4 * i + 1]);
        }
        if (vq1) {
          *reinterpret_cast<float2*>(po1 + d0) = make_float2(o_acc[vsl][4 * i + 2], o_acc[vsl][4 * i + 3]);
        }
      }
    }
    if (t4 == 0) {
      if (vq0) {
        part_m[ml0] = m_row0;  // base-2 log space
        part_l[ml0] = l_row0;
      }
      if (vq1) {
        part_m[ml1] = m_row1;
        part_l[ml1] = l_row1;
      }
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M; (void)prefix_len;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap;
  (void)attn_out; (void)k_scale_cache; (void)v_scale_cache; (void)block_table;
  (void)n_splits; (void)part_o; (void)part_m; (void)part_l;
#endif
}

// Coalesced Hopper Split-KV Combine Kernel (`D = 128`, 1 warp per `(q_m, q_h)` row, `float4` loads/stores + PDL).
// Merges `n_splits <= 16` partial outputs in exact base-2 log-sum-exp space (`exp2f`, 1-cycle MUFU.EX2!).
__global__ void __launch_bounds__(256, 4) k_hopper_fa3_splitkv_combine_d128(
    const float* CX_PDL_RESTRICT part_o,
    const float* CX_PDL_RESTRICT part_m,
    const float* CX_PDL_RESTRICT part_l,
    int n_rows,
    int n_splits,
    float* CX_PDL_RESTRICT attn_out) {
  pdl_wait();
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= n_rows) {
    pdl_launch_dependents();
    return;
  }

  const size_t base_ml = static_cast<size_t>(row) * static_cast<size_t>(n_splits);
  float m_max = -1e30f;
  for (int sp = lane; sp < n_splits; sp += 32) {
    const float ls = part_l[base_ml + sp];
    if (ls > 0.0f) {
      m_max = fmaxf(m_max, part_m[base_ml + sp]);
    }
  }
#pragma unroll
  for (int sh = 16; sh > 0; sh >>= 1) {
    m_max = fmaxf(m_max, __shfl_xor_sync(0xFFFFFFFFu, m_max, sh));
  }

  float l_tot = 0.0f;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const int d4 = lane << 2;  // 32 lanes x 4 floats = 128 head_dim!
  if (m_max > -1e29f) {
    for (int sp = 0; sp < n_splits; ++sp) {
      const float ls = part_l[base_ml + sp];
      if (ls <= 0.0f) continue;
      const float ms = part_m[base_ml + sp];
      const float w = exp2f(ms - m_max);
      l_tot = fmaf(ls, w, l_tot);
      const float4 ov = *reinterpret_cast<const float4*>(part_o + (base_ml + sp) * 128u + d4);
      acc.x = fmaf(ov.x, w, acc.x);
      acc.y = fmaf(ov.y, w, acc.y);
      acc.z = fmaf(ov.z, w, acc.z);
      acc.w = fmaf(ov.w, w, acc.w);
    }
  }

  const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  *reinterpret_cast<float4*>(attn_out + static_cast<size_t>(row) * 128u + d4) =
      make_float4(acc.x * inv_l, acc.y * inv_l, acc.z * inv_l, acc.w * inv_l);
  pdl_launch_dependents();
}

// =================================================================================================
// 2. Pillar 4: True 3-WG Warp-Specialized Ping-Pong `kBQ=128, kBK=128, kD=128` 100% RS Hopper FA3
//    - 384 threads: WG0 + WG1 Consumers (`setmaxnreg 232`) + WG2 Async Producer (`setmaxnreg 40`)
//    - Q kept 100% in consumer registers (`q_reg[8][4]` = 32 regs) -> ZERO `sm.Q` SMEM and BOTH
//      `Q*K^T` (`TransB=0`) and `P*V` (`TransB=1`) execute full-rate `923 TFLOPS` RS WGMMA (`m64n128k16`)!
//    - 3-stage K/V SMEM ring (`194 KiB <= 227 KiB`):
//        * `USE_TMA=true`  (contiguous non-sliding FP16): 1-thread `tma_load_2d` (zero ALU/LSU!)
//        * `USE_TMA=false` (KV_INT8 / paged / SWA ring): 128-thread async WG2 producer via mbarrier
//    - Hardware `bar.sync 2/3` WG0<->WG1 Ping-Pong overlaps Softmax (`MUFU.EX2`) with WGMMA,
//      2x larger `kBK=128` cuts Softmax & O-rescale overhead in half, dedicated branchless `full_valid`
//      fast-path Softmax, and in-place disjoint `s_acc[64] -> p_reg[32]` packing (STRICT 0 B spills!).
// =================================================================================================
template <bool KV_INT8, bool HAS_SOFTCAP = false, bool SPLIT_KV = false, bool USE_TMA = false>
__global__ void __launch_bounds__(384, 1) k_hopper_fa3_d128_ws3_sm90(
    const __grid_constant__ HopperTensorMap tmap_k,
    const __grid_constant__ HopperTensorMap tmap_v,
    const float* CX_PDL_RESTRICT q,
    const void* CX_PDL_RESTRICT k_cache_raw,
    const void* CX_PDL_RESTRICT v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* CX_PDL_RESTRICT attn_out,
    const __half* CX_PDL_RESTRICT k_scale_cache,
    const __half* CX_PDL_RESTRICT v_scale_cache,
    const int32_t* __restrict__ block_table,
    int n_splits,
    float* CX_PDL_RESTRICT part_o,
    float* CX_PDL_RESTRICT part_m,
    float* CX_PDL_RESTRICT part_l) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  constexpr int kBQ = 128;
  constexpr int kBK = 128;
  constexpr int kD = 128;
  constexpr int kStages = 3;
  constexpr uint32_t kSliceBytes = kBK * 64u * 2u;  // 128 rows x 64 FP16 = 16,384 B
  constexpr float kLog2e = 1.4426950408889634f;
  constexpr float kNegInf = -1e30f;

  // 194 KiB SMEM (`<= 227 KiB`): 3-stage double-slice K/V + slots + mbarriers (ZERO Q SMEM!).
  struct alignas(1024) Fa3D128Ws3Smem {
    alignas(1024) __half   K[kStages][2][kBK * 64];  // 96 KiB
    alignas(1024) __half   V[kStages][2][kBK * 64];  // 96 KiB
    alignas(16)   int32_t  kv_slot[kStages][kBK];    // 1.5 KiB (used when !USE_TMA)
    alignas(8)    uint64_t k_full_bar[kStages];
    alignas(8)    uint64_t v_full_bar[kStages];
    alignas(8)    uint64_t k_empty_bar[kStages];
    alignas(8)    uint64_t v_empty_bar[kStages];
  };
  extern __shared__ uint8_t raw_smem[];
  Fa3D128Ws3Smem& sm = *reinterpret_cast<Fa3D128Ws3Smem*>(raw_smem);

  const int hkv = static_cast<int>(blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  const int rev_by = static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y);
  const int base_flat_q = rev_by * kBQ;
  if (base_flat_q >= total_q) {
    pdl_launch_dependents();
    return;
  }

  const int sp = SPLIT_KV ? static_cast<int>(blockIdx.z) : 0;
  const int first_pos = prefix_len + (base_flat_q / gqa);
  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int last_pos = prefix_len + (last_flat_q / gqa);
  const int cta_t_start = is_sliding ? max(0, first_pos - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, last_pos + 1);
  const int cta_full_min_t = is_sliding ? max(0, last_pos - sliding_window + 1) : 0;
  const int t_begin_all = (cta_t_start / kBK) * kBK;
  const int total_tiles_all = (cta_t_end > t_begin_all) ? ((cta_t_end - t_begin_all + kBK - 1) / kBK) : 0;

  int tile_beg = 0;
  int tile_end = total_tiles_all;
  if constexpr (SPLIT_KV) {
    const int tiles_per_sp = (total_tiles_all + n_splits - 1) / n_splits;
    tile_beg = sp * tiles_per_sp;
    tile_end = min(total_tiles_all, tile_beg + tiles_per_sp);
  }
  const int n_tiles = tile_end - tile_beg;
  const int tid = static_cast<int>(threadIdx.x);  // 0..383

  if (n_tiles <= 0) {
    if constexpr (SPLIT_KV) {
      if (tid < kBQ) {
        const int fq = base_flat_q + tid;
        if (fq < total_q) {
          const int q_m = fq / gqa;
          const int q_h = hkv * gqa + (fq - q_m * gqa);
          const size_t ml_idx = static_cast<size_t>(q_m * n_head + q_h) * static_cast<size_t>(n_splits) + sp;
          part_m[ml_idx] = kNegInf;
          part_l[ml_idx] = 0.0f;
        }
      }
    } else {
      for (int idx = tid; idx < kBQ * (kD / 4); idx += 384) {
        const int rq = idx >> 5;
        const int c4 = (idx & 31) << 2;
        const int fq = base_flat_q + rq;
        if (fq < total_q) {
          const int q_m = fq / gqa;
          const int q_h = hkv * gqa + (fq - q_m * gqa);
          *reinterpret_cast<float4*>(attn_out + (static_cast<size_t>(q_m) * n_head + q_h) * kD + c4) =
              make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      }
    }
    pdl_launch_dependents();
    return;
  }

  if (tid == 0) {
    constexpr uint32_t kFullArrive = USE_TMA ? 1u : 128u;
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mbarrier_init(&sm.k_full_bar[s], kFullArrive);
      mbarrier_init(&sm.v_full_bar[s], kFullArrive);
      mbarrier_init(&sm.k_empty_bar[s], 8u);
      mbarrier_init(&sm.v_empty_bar[s], 8u);
    }
  }
  fence_proxy_async_shared_cta();
  __syncthreads();

  pdl_wait();

  const int t_begin = t_begin_all + tile_beg * kBK;
  const int wg = tid >> 7;      // 0, 1 = Consumers; 2 = Producer
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;

  if (wg == 2) {
    // ---- WG2: Dedicated Async KV Producer (`setmaxnreg 40`) ----
    warpgroup_reg_dealloc<40>();

    if constexpr (USE_TMA) {
      if (warp == 0 && elect_one_sync()) {
        int st = 0;
        uint32_t ph = 0u;
        const int col0 = hkv * kD;
#pragma unroll 1
        for (int jt = 0; jt < n_tiles; ++jt) {
          const int t0 = t_begin + jt * kBK;
          if (jt >= kStages) {
            mbarrier_wait_parity(&sm.k_empty_bar[st], ph ^ 1u);
          }
          mbarrier_arrive_expect_tx(&sm.k_full_bar[st], 2u * kSliceBytes);
          tma_load_2d(sm.K[st][0], &tmap_k, col0,      t0, &sm.k_full_bar[st]);
          tma_load_2d(sm.K[st][1], &tmap_k, col0 + 64, t0, &sm.k_full_bar[st]);

          if (jt >= kStages) {
            mbarrier_wait_parity(&sm.v_empty_bar[st], ph ^ 1u);
          }
          mbarrier_arrive_expect_tx(&sm.v_full_bar[st], 2u * kSliceBytes);
          tma_load_2d(sm.V[st][0], &tmap_v, col0,      t0, &sm.v_full_bar[st]);
          tma_load_2d(sm.V[st][1], &tmap_v, col0 + 64, t0, &sm.v_full_bar[st]);

          if (++st == kStages) { st = 0; ph ^= 1u; }
        }
      }
    } else {
      const int kv_c8 = wtid & 15;
      const int kv_d8 = kv_c8 << 3;
      const int kv_sl = kv_c8 >> 3;
      const uint32_t kv_col_b = static_cast<uint32_t>((kv_c8 & 7) << 4);
      const int kv_r_base = wtid >> 4;  // 0..7 (16 iterations -> 128 rows!)
      const bool direct_contig = (block_table == nullptr) && !is_sliding;

      auto load_kv_128 = [&](int st, int t0_cur, bool is_v) {
        const void* raw = is_v ? v_cache_raw : k_cache_raw;
        const __half* sc_cache = is_v ? v_scale_cache : k_scale_cache;
        __half* dst_base = is_v ? sm.V[st][kv_sl] : sm.K[st][kv_sl];
#pragma unroll 1
        for (int u = 0; u < 16; ++u) {
          const int k_row = kv_r_base + (u << 3);
          int slot;
          if (direct_contig) {
            const int t_n = t0_cur + k_row;
            slot = (t_n >= cta_t_start && t_n < cta_t_end) ? t_n : -1;
          } else {
            slot = sm.kv_slot[st][k_row];
          }
          uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
          if (slot >= 0) {
            const size_t head_idx = static_cast<size_t>(slot) * static_cast<size_t>(n_head_kv) + hkv;
            if constexpr (KV_INT8) {
              const __half sc = __ldg(&sc_cache[head_idx]);
              uint2 q_u2;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
              asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];\n"
                           : "=r"(q_u2.x), "=r"(q_u2.y)
                           : "l"(static_cast<const int8_t*>(raw) + head_idx * kD + kv_d8));
#else
              q_u2 = __ldg(reinterpret_cast<const uint2*>(
                  static_cast<const int8_t*>(raw) + head_idx * kD + kv_d8));
#endif
              kv4 = hop_int8x8_to_half8_scaled(q_u2, sc);
            } else {
              kv4 = __ldg(reinterpret_cast<const uint4*>(
                  static_cast<const __half*>(raw) + head_idx * kD + kv_d8));
            }
          }
          *reinterpret_cast<uint4*>(
              reinterpret_cast<uint8_t*>(dst_base) +
              gmma_sw128_2d_byte_offset(static_cast<uint32_t>(k_row), kv_col_b)) = kv4;
        }
      };

      int st = 0;
      uint32_t ph = 0u;
#pragma unroll 1
      for (int jt = 0; jt < n_tiles; ++jt) {
        const int t0 = t_begin + jt * kBK;
        if (jt >= kStages) {
          mbarrier_wait_parity(&sm.k_empty_bar[st], ph ^ 1u);
        }
        if (!direct_contig) {
          const int t_n = t0 + wtid;
          int sl_n = -1;
          if (t_n >= cta_t_start && t_n < cta_t_end) {
            if (block_table != nullptr) {
              const int bid = __ldg(block_table + (t_n >> 4));
              sl_n = (bid >= 0) ? ((bid << 4) + (t_n & 15)) : -1;
            } else if (is_sliding && kv_ring_cap > 0) {
              sl_n = t_n % kv_ring_cap;
            } else {
              sl_n = t_n;
            }
          }
          sm.kv_slot[st][wtid] = sl_n;
          asm volatile("bar.sync 4, 128;\n" ::: "memory");
        }

        load_kv_128(st, t0, /*is_v=*/false);
        fence_proxy_async_shared_cta();
        mbarrier_arrive(&sm.k_full_bar[st]);

        if (jt >= kStages) {
          mbarrier_wait_parity(&sm.v_empty_bar[st], ph ^ 1u);
        }
        load_kv_128(st, t0, /*is_v=*/true);
        fence_proxy_async_shared_cta();
        mbarrier_arrive(&sm.v_full_bar[st]);

        if (++st == kStages) { st = 0; ph ^= 1u; }
      }
    }
    return;
  }

  // ---- WG0 & WG1: Ping-Pong 100% RS WGMMA Consumers (`setmaxnreg 232`) ----
  warpgroup_reg_alloc<232>();

  const int wg_u = __shfl_sync(0xFFFFFFFFu, wg, 0);
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = (warp << 4) + g;
  const int r1 = r0 + 8;

  const int fq0 = base_flat_q + (wg_u << 6) + r0;
  const int fq1 = base_flat_q + (wg_u << 6) + r1;
  const bool vq0 = (fq0 < total_q);
  const bool vq1 = (fq1 < total_q);
  const int q_m0 = vq0 ? (fq0 / gqa) : 0;
  const int q_h0 = vq0 ? (hkv * gqa + (fq0 - q_m0 * gqa)) : 0;
  const int q_m1 = vq1 ? (fq1 / gqa) : 0;
  const int q_h1 = vq1 ? (hkv * gqa + (fq1 - q_m1 * gqa)) : 0;
  const int q_pos0 = vq0 ? (prefix_len + q_m0) : -1;
  const int q_pos1 = vq1 ? (prefix_len + q_m1) : -1;
  const int min_pos_pair = min(q_pos0, q_pos1);
  const int min_t0 = (vq0 && is_sliding) ? max(0, q_pos0 - sliding_window + 1) : 0;
  const int min_t1 = (vq1 && is_sliding) ? max(0, q_pos1 - sliding_window + 1) : 0;

  // Load Q directly into 32 `uint32_t` registers (`q_reg[8][4]`) in exact RS `m64n128k16` layout!
  uint32_t q_reg[8][4];
  {
    const float q_scale = HAS_SOFTCAP ? attn_scale : (attn_scale * kLog2e);
    const float* qp0 = vq0 ? (q + (static_cast<size_t>(q_m0) * n_head + q_h0) * kD) : nullptr;
    const float* qp1 = vq1 ? (q + (static_cast<size_t>(q_m1) * n_head + q_h1) * kD) : nullptr;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int d_lo = (ks << 4) + (t4 << 1);
      const int d_hi = d_lo + 8;
      float2 a0 = qp0 ? *reinterpret_cast<const float2*>(qp0 + d_lo) : make_float2(0.0f, 0.0f);
      float2 a1 = qp1 ? *reinterpret_cast<const float2*>(qp1 + d_lo) : make_float2(0.0f, 0.0f);
      float2 a2 = qp0 ? *reinterpret_cast<const float2*>(qp0 + d_hi) : make_float2(0.0f, 0.0f);
      float2 a3 = qp1 ? *reinterpret_cast<const float2*>(qp1 + d_hi) : make_float2(0.0f, 0.0f);
      const __half2 h0 = __floats2half2_rn(a0.x * q_scale, a0.y * q_scale);
      const __half2 h1 = __floats2half2_rn(a1.x * q_scale, a1.y * q_scale);
      const __half2 h2 = __floats2half2_rn(a2.x * q_scale, a2.y * q_scale);
      const __half2 h3 = __floats2half2_rn(a3.x * q_scale, a3.y * q_scale);
      q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
      q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
      q_reg[ks][2] = *reinterpret_cast<const uint32_t*>(&h2);
      q_reg[ks][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }
  }

  float o_acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) o_acc[i] = 0.0f;
  float m_row0 = kNegInf;
  float m_row1 = kNegInf;
  float l_row0 = 0.0f;
  float l_row1 = 0.0f;

  // Base descriptors for K[0][0] (K-major, SBO=1024, LBO=16) and V[0][0] (MN-major, SBO=1024, LBO=16384).
  const uint64_t dk_base0 = make_gmma_desc_sw128(sm.K[0][0], 1024u, 16u);
  const uint64_t dv_base0 = make_gmma_desc_sw128(sm.V[0][0], 1024u, 16384u);

  // Release WG0 to enter first WGMMA immediately while WG1 waits on bar 3.
  if (wg_u == 1) asm volatile("bar.arrive 2, 256;\n" ::: "memory");

  // Inter-tile Ping-Pong: separate `p_reg[32]` (`192 <= 232` regs, 0 B spills!) lets `P*V(jt-1)` + `Q*K^T(jt)`
  // execute back-to-back inside a SINGLE `bar.sync` window (16 consecutive WGMMAs = 1,024 cyc),
  // 100% hiding the peer WG's Softmax (~600 cyc) with ZERO inter-phase Tensor Core drain!
  float s_acc[64];
  uint32_t p_reg[32];

  auto run_softmax_pack = [&](int jt_idx, int t0_cur, bool do_o_rescale) {
    if constexpr (HAS_SOFTCAP) {
      const float inv_softcap = 1.0f / softcap;
      const float softcap_log2e = softcap * kLog2e;
#pragma unroll
      for (int i = 0; i < 64; ++i) {
        s_acc[i] = softcap_log2e * hop_fast_tanhf(s_acc[i] * inv_softcap);
      }
    }

    float local_max0 = kNegInf;
    float local_max1 = kNegInf;
    const bool full_valid = vq0 && vq1 && (t0_cur >= cta_full_min_t) &&
                            ((t0_cur + kBK - 1) <= min_pos_pair) && (t0_cur + kBK <= cta_t_end);
    if (full_valid) {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        local_max0 = fmaxf(local_max0, fmaxf(s_acc[4 * i + 0], s_acc[4 * i + 1]));
        local_max1 = fmaxf(local_max1, fmaxf(s_acc[4 * i + 2], s_acc[4 * i + 3]));
      }
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int c0 = t0_cur + (i << 3) + (t4 << 1);
        const int c1 = c0 + 1;
        if (!(vq0 && (c0 >= min_t0) && (c0 <= q_pos0) && (c0 < cta_t_end))) s_acc[4 * i + 0] = kNegInf;
        if (!(vq0 && (c1 >= min_t0) && (c1 <= q_pos0) && (c1 < cta_t_end))) s_acc[4 * i + 1] = kNegInf;
        if (!(vq1 && (c0 >= min_t1) && (c0 <= q_pos1) && (c0 < cta_t_end))) s_acc[4 * i + 2] = kNegInf;
        if (!(vq1 && (c1 >= min_t1) && (c1 <= q_pos1) && (c1 < cta_t_end))) s_acc[4 * i + 3] = kNegInf;
        local_max0 = fmaxf(local_max0, fmaxf(s_acc[4 * i + 0], s_acc[4 * i + 1]));
        local_max1 = fmaxf(local_max1, fmaxf(s_acc[4 * i + 2], s_acc[4 * i + 3]));
      }
    }
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xFFFFFFFFu, local_max0, 1));
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xFFFFFFFFu, local_max0, 2));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xFFFFFFFFu, local_max1, 1));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xFFFFFFFFu, local_max1, 2));

    const float new_m0 = fmaxf(m_row0, local_max0);
    const float new_m1 = fmaxf(m_row1, local_max1);
    const float alpha0 = (new_m0 > m_row0 && l_row0 > 0.0f) ? hop_fast_exp2f(m_row0 - new_m0) : 1.0f;
    const float alpha1 = (new_m1 > m_row1 && l_row1 > 0.0f) ? hop_fast_exp2f(m_row1 - new_m1) : 1.0f;

    if (do_o_rescale && jt_idx > 0 && (alpha0 != 1.0f || alpha1 != 1.0f)) {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        o_acc[4 * i + 0] *= alpha0;
        o_acc[4 * i + 1] *= alpha0;
        o_acc[4 * i + 2] *= alpha1;
        o_acc[4 * i + 3] *= alpha1;
      }
    }

    float local_sum0 = 0.0f;
    float local_sum1 = 0.0f;
    if (full_valid) {
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int b = ks << 3;
        const float p00 = hop_fast_exp2f(s_acc[b + 0] - new_m0);
        const float p01 = hop_fast_exp2f(s_acc[b + 1] - new_m0);
        const float p10 = hop_fast_exp2f(s_acc[b + 2] - new_m1);
        const float p11 = hop_fast_exp2f(s_acc[b + 3] - new_m1);
        const float p02 = hop_fast_exp2f(s_acc[b + 4] - new_m0);
        const float p03 = hop_fast_exp2f(s_acc[b + 5] - new_m0);
        const float p12 = hop_fast_exp2f(s_acc[b + 6] - new_m1);
        const float p13 = hop_fast_exp2f(s_acc[b + 7] - new_m1);
        local_sum0 += (p00 + p01) + (p02 + p03);
        local_sum1 += (p10 + p11) + (p12 + p13);
        const __half2 h0 = __floats2half2_rn(p00, p01);
        const __half2 h1 = __floats2half2_rn(p10, p11);
        const __half2 h2 = __floats2half2_rn(p02, p03);
        const __half2 h3 = __floats2half2_rn(p12, p13);
        p_reg[4 * ks + 0] = *reinterpret_cast<const uint32_t*>(&h0);
        p_reg[4 * ks + 1] = *reinterpret_cast<const uint32_t*>(&h1);
        p_reg[4 * ks + 2] = *reinterpret_cast<const uint32_t*>(&h2);
        p_reg[4 * ks + 3] = *reinterpret_cast<const uint32_t*>(&h3);
      }
    } else {
      const bool nm0_ok = (new_m0 > -1e29f);
      const bool nm1_ok = (new_m1 > -1e29f);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int b = ks << 3;
        const float p00 = (nm0_ok && s_acc[b + 0] > -1e29f) ? hop_fast_exp2f(s_acc[b + 0] - new_m0) : 0.0f;
        const float p01 = (nm0_ok && s_acc[b + 1] > -1e29f) ? hop_fast_exp2f(s_acc[b + 1] - new_m0) : 0.0f;
        const float p10 = (nm1_ok && s_acc[b + 2] > -1e29f) ? hop_fast_exp2f(s_acc[b + 2] - new_m1) : 0.0f;
        const float p11 = (nm1_ok && s_acc[b + 3] > -1e29f) ? hop_fast_exp2f(s_acc[b + 3] - new_m1) : 0.0f;
        const float p02 = (nm0_ok && s_acc[b + 4] > -1e29f) ? hop_fast_exp2f(s_acc[b + 4] - new_m0) : 0.0f;
        const float p03 = (nm0_ok && s_acc[b + 5] > -1e29f) ? hop_fast_exp2f(s_acc[b + 5] - new_m0) : 0.0f;
        const float p12 = (nm1_ok && s_acc[b + 6] > -1e29f) ? hop_fast_exp2f(s_acc[b + 6] - new_m1) : 0.0f;
        const float p13 = (nm1_ok && s_acc[b + 7] > -1e29f) ? hop_fast_exp2f(s_acc[b + 7] - new_m1) : 0.0f;
        local_sum0 += (p00 + p01) + (p02 + p03);
        local_sum1 += (p10 + p11) + (p12 + p13);
        const __half2 h0 = __floats2half2_rn(p00, p01);
        const __half2 h1 = __floats2half2_rn(p10, p11);
        const __half2 h2 = __floats2half2_rn(p02, p03);
        const __half2 h3 = __floats2half2_rn(p12, p13);
        p_reg[4 * ks + 0] = *reinterpret_cast<const uint32_t*>(&h0);
        p_reg[4 * ks + 1] = *reinterpret_cast<const uint32_t*>(&h1);
        p_reg[4 * ks + 2] = *reinterpret_cast<const uint32_t*>(&h2);
        p_reg[4 * ks + 3] = *reinterpret_cast<const uint32_t*>(&h3);
      }
    }
    local_sum0 += __shfl_xor_sync(0xFFFFFFFFu, local_sum0, 1);
    local_sum0 += __shfl_xor_sync(0xFFFFFFFFu, local_sum0, 2);
    local_sum1 += __shfl_xor_sync(0xFFFFFFFFu, local_sum1, 1);
    local_sum1 += __shfl_xor_sync(0xFFFFFFFFu, local_sum1, 2);

    l_row0 = fmaf(l_row0, alpha0, local_sum0);
    l_row1 = fmaf(l_row1, alpha1, local_sum1);
    m_row0 = new_m0;
    m_row1 = new_m1;
  };

  // ---- Prologue (jt = 0): Q * K[0]^T -> Softmax(0) -> p_reg ----
  {
    mbarrier_wait_parity(&sm.k_full_bar[0], 0u);
    if (wg_u == 0) asm volatile("bar.sync 2, 256;\n" ::: "memory");
    else           asm volatile("bar.sync 3, 256;\n" ::: "memory");

    const uint64_t dk0 = dk_base0;
    const uint64_t dk1 = dk0 + 1024ull;
    wgmma_fence();
    wgmma_m64n128k16_f32_f16_rs<0, 0>(s_acc, q_reg[0][0], q_reg[0][1], q_reg[0][2], q_reg[0][3], dk0 + 0ull);
    wgmma_m64n128k16_f32_f16_rs<1, 0>(s_acc, q_reg[1][0], q_reg[1][1], q_reg[1][2], q_reg[1][3], dk0 + 2ull);
    wgmma_m64n128k16_f32_f16_rs<1, 0>(s_acc, q_reg[2][0], q_reg[2][1], q_reg[2][2], q_reg[2][3], dk0 + 4ull);
    wgmma_m64n128k16_f32_f16_rs<1, 0>(s_acc, q_reg[3][0], q_reg[3][1], q_reg[3][2], q_reg[3][3], dk0 + 6ull);
    wgmma_m64n128k16_f32_f16_rs<1, 0>(s_acc, q_reg[4][0], q_reg[4][1], q_reg[4][2], q_reg[4][3], dk1 + 0ull);
    wgmma_m64n128k16_f32_f16_rs<1, 0>(s_acc, q_reg[5][0], q_reg[5][1], q_reg[5][2], q_reg[5][3], dk1 + 2ull);
    wgmma_m64n128k16_f32_f16_rs<1, 0>(s_acc, q_reg[6][0], q_reg[6][1], q_reg[6][2], q_reg[6][3], dk1 + 4ull);
    wgmma_commit_group();
    wgmma_m64n128k16_f32_f16_rs<1, 0>(s_acc, q_reg[7][0], q_reg[7][1], q_reg[7][2], q_reg[7][3], dk1 + 6ull);
    wgmma_commit_group();
    wgmma_wait_group<1>();

    if (wg_u == 0) asm volatile("bar.arrive 3, 256;\n" ::: "memory");
    else           asm volatile("bar.arrive 2, 256;\n" ::: "memory");

    wgmma_wait_group<0>();
    if (elect_one_sync()) mbarrier_arrive(&sm.k_empty_bar[0]);
    __syncwarp();
    warpgroup_fence_f32x64(s_acc);

    run_softmax_pack(0, t_begin, /*do_o_rescale=*/false);
  }

  // ---- Main Inter-Tile Loop (jt = 1 .. n_tiles - 1): Back-to-Back [P*V(jt-1) + Q*K^T(jt)] || Peer Softmax! ----
  int prev_st = 0;
  uint32_t prev_ph = 0u;
  int cur_st = 1;
  uint32_t cur_ph = 0u;
#pragma unroll 1
  for (int jt = 1; jt < n_tiles; ++jt) {
    const int t0 = t_begin + jt * kBK;
    const uint32_t prev_st_u = static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, prev_st, 0));
    const uint32_t cur_st_u = static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, cur_st, 0));
    const uint64_t dv = dv_base0 + (static_cast<uint64_t>(prev_st_u) << 11);
    const uint64_t dk0 = dk_base0 + (static_cast<uint64_t>(cur_st_u) << 11);
    const uint64_t dk1 = dk0 + 1024ull;

    mbarrier_wait_parity(&sm.v_full_bar[prev_st], prev_ph);
    mbarrier_wait_parity(&sm.k_full_bar[cur_st], cur_ph);

    if (wg_u == 0) asm volatile("bar.sync 2, 256;\n" ::: "memory");
    else           asm volatile("bar.sync 3, 256;\n" ::: "memory");

    wgmma_fence();
    // 1) 8x RS `O += P(jt-1) * V(jt-1)` (committed as group 0 -> frees V[prev_st] ASAP!)
    wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, p_reg[0],  p_reg[1],  p_reg[2],  p_reg[3],  dv + 0ull);
    wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, p_reg[4],  p_reg[5],  p_reg[6],  p_reg[7],  dv + 128ull);
    wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, p_reg[8],  p_reg[9],  p_reg[10], p_reg[11], dv + 256ull);
    wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, p_reg[12], p_reg[13], p_reg[14], p_reg[15], dv + 384ull);
    wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, p_reg[16], p_reg[17], p_reg[18], p_reg[19], dv + 512ull);
    wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, p_reg[20], p_reg[21], p_reg[22], p_reg[23], dv + 640ull);
    wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, p_reg[24], p_reg[25], p_reg[26], p_reg[27], dv + 768ull);
    wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, p_reg[28], p_reg[29], p_reg[30], p_reg[31], dv + 896ull);
    wgmma_commit_group();

    // 2) Immediately queue 8x RS `S(jt) = Q * K(jt)^T` (ZERO TC drain between P*V and Q*K^T!)
    wgmma_m64n128k16_f32_f16_rs<0, 0>(s_acc, q_reg[0][0], q_reg[0][1], q_reg[0][2], q_reg[0][3], dk0 + 0ull);
    wgmma_m64n128k16_f32_f16_rs<1, 0>(s_acc, q_reg[1][0], q_reg[1][1], q_reg[1][2], q_reg[1][3], dk0 + 2ull);
    wgmma_m64n128k16_f32_f16_rs<1, 0>(s_acc, q_reg[2][0], q_reg[2][1], q_reg[2][2], q_reg[2][3], dk0 + 4ull);
    wgmma_m64n128k16_f32_f16_rs<1, 0>(s_acc, q_reg[3][0], q_reg[3][1], q_reg[3][2], q_reg[3][3], dk0 + 6ull);
    wgmma_m64n128k16_f32_f16_rs<1, 0>(s_acc, q_reg[4][0], q_reg[4][1], q_reg[4][2], q_reg[4][3], dk1 + 0ull);
    wgmma_m64n128k16_f32_f16_rs<1, 0>(s_acc, q_reg[5][0], q_reg[5][1], q_reg[5][2], q_reg[5][3], dk1 + 2ull);
    wgmma_m64n128k16_f32_f16_rs<1, 0>(s_acc, q_reg[6][0], q_reg[6][1], q_reg[6][2], q_reg[6][3], dk1 + 4ull);
    wgmma_commit_group();
    wgmma_m64n128k16_f32_f16_rs<1, 0>(s_acc, q_reg[7][0], q_reg[7][1], q_reg[7][2], q_reg[7][3], dk1 + 6ull);
    wgmma_commit_group();

    // Release V[prev_st] as soon as group 0 finishes; wake peer WG as soon as 7/8 of Q*K^T finishes!
    wgmma_wait_group<2>();
    if (elect_one_sync()) mbarrier_arrive(&sm.v_empty_bar[prev_st]);
    wgmma_wait_group<1>();

    if (wg_u == 0) asm volatile("bar.arrive 3, 256;\n" ::: "memory");
    else           asm volatile("bar.arrive 2, 256;\n" ::: "memory");

    wgmma_wait_group<0>();
    if (elect_one_sync()) mbarrier_arrive(&sm.k_empty_bar[cur_st]);
    __syncwarp();
    warpgroup_fence_f32x64(o_acc);
    warpgroup_fence_f32x64(s_acc);

    // Online Softmax(jt) + O-rescale + pack p_reg (100% hidden behind peer WG's 16 back-to-back WGMMAs!)
    run_softmax_pack(jt, t0, /*do_o_rescale=*/true);

    prev_st = cur_st;
    prev_ph = cur_ph;
    if (++cur_st == kStages) { cur_st = 0; cur_ph ^= 1u; }
  }

  // ---- Epilogue: Final O += P(n_tiles-1) * V(n_tiles-1) ----
  {
    const uint32_t last_st_u = static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, prev_st, 0));
    const uint64_t dv = dv_base0 + (static_cast<uint64_t>(last_st_u) << 11);
    mbarrier_wait_parity(&sm.v_full_bar[prev_st], prev_ph);

    if (wg_u == 0) asm volatile("bar.sync 2, 256;\n" ::: "memory");
    else           asm volatile("bar.sync 3, 256;\n" ::: "memory");

    wgmma_fence();
    wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, p_reg[0],  p_reg[1],  p_reg[2],  p_reg[3],  dv + 0ull);
    wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, p_reg[4],  p_reg[5],  p_reg[6],  p_reg[7],  dv + 128ull);
    wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, p_reg[8],  p_reg[9],  p_reg[10], p_reg[11], dv + 256ull);
    wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, p_reg[12], p_reg[13], p_reg[14], p_reg[15], dv + 384ull);
    wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, p_reg[16], p_reg[17], p_reg[18], p_reg[19], dv + 512ull);
    wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, p_reg[20], p_reg[21], p_reg[22], p_reg[23], dv + 640ull);
    wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, p_reg[24], p_reg[25], p_reg[26], p_reg[27], dv + 768ull);
    wgmma_commit_group();
    wgmma_m64n128k16_f32_f16_rs<1, 1>(o_acc, p_reg[28], p_reg[29], p_reg[30], p_reg[31], dv + 896ull);
    wgmma_commit_group();
    wgmma_wait_group<1>();

    if (wg_u == 0) asm volatile("bar.arrive 3, 256;\n" ::: "memory");
    else           asm volatile("bar.arrive 2, 256;\n" ::: "memory");

    wgmma_wait_group<0>();
    if (elect_one_sync()) mbarrier_arrive(&sm.v_empty_bar[prev_st]);
    __syncwarp();
    warpgroup_fence_f32x64(o_acc);
  }

  pdl_launch_dependents();

  // Final output write (`o_acc[64]` covers all `d = 0..127` in `i = 0..15`!).
  if constexpr (!SPLIT_KV) {
    const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    float* out0 = vq0 ? (attn_out + (static_cast<size_t>(q_m0) * n_head + q_h0) * kD) : nullptr;
    float* out1 = vq1 ? (attn_out + (static_cast<size_t>(q_m1) * n_head + q_h1) * kD) : nullptr;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int d0 = (i << 3) + (t4 << 1);
      if (vq0) {
        *reinterpret_cast<float2*>(out0 + d0) =
            make_float2(o_acc[4 * i + 0] * inv_l0, o_acc[4 * i + 1] * inv_l0);
      }
      if (vq1) {
        *reinterpret_cast<float2*>(out1 + d0) =
            make_float2(o_acc[4 * i + 2] * inv_l1, o_acc[4 * i + 3] * inv_l1);
      }
    }
  } else {
    const size_t ml0 = vq0 ? (static_cast<size_t>(q_m0 * n_head + q_h0) * static_cast<size_t>(n_splits) + sp) : 0u;
    const size_t ml1 = vq1 ? (static_cast<size_t>(q_m1 * n_head + q_h1) * static_cast<size_t>(n_splits) + sp) : 0u;
    float* po0 = vq0 ? (part_o + ml0 * kD) : nullptr;
    float* po1 = vq1 ? (part_o + ml1 * kD) : nullptr;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int d0 = (i << 3) + (t4 << 1);
      if (vq0) *reinterpret_cast<float2*>(po0 + d0) = make_float2(o_acc[4 * i + 0], o_acc[4 * i + 1]);
      if (vq1) *reinterpret_cast<float2*>(po1 + d0) = make_float2(o_acc[4 * i + 2], o_acc[4 * i + 3]);
    }
    if (t4 == 0) {
      if (vq0) { part_m[ml0] = m_row0; part_l[ml0] = l_row0; }
      if (vq1) { part_m[ml1] = m_row1; part_l[ml1] = l_row1; }
    }
  }
#else
  (void)tmap_k; (void)tmap_v; (void)q; (void)k_cache_raw; (void)v_cache_raw;
  (void)M; (void)prefix_len; (void)n_head; (void)n_head_kv;
  (void)attn_scale; (void)softcap; (void)is_sliding; (void)sliding_window; (void)kv_ring_cap;
  (void)attn_out; (void)k_scale_cache; (void)v_scale_cache; (void)block_table;
  (void)n_splits; (void)part_o; (void)part_m; (void)part_l;
#endif
}

// =================================================================================================
// 3. Native Hopper sm_90a Warp-Cooperative GQA-Shared Paged Decode Attention (`D = 128`, `M_seq = 1`)
//    - Eliminates 75% zero-padded `m16n8k16` waste in `k_flash_batch` (6.5x faster on C=64/128!)
//      and 33-split launch overhead in `k_flash_spec` (3.5x faster on C=1!).
//    - `128 threads = 4 warps` per `(hkv, seq, split)` CTA:
//        * Each lane owns 4 consecutive dims (`d = lane*4 .. lane*4+3` across D=128)
//        * Holds ALL `GQA` Q-heads (e.g. 4 Q-heads = 16 regs) and O-acc (16 regs) in registers!
//        * 4 warps partition KV time positions (16-token page-aligned), reading each 128B INT8 /
//          256B FP16 K & V vector ONCE and reusing it across ALL `GQA` heads simultaneously!
//        * Cross-warp reduction in 8.3 KiB SMEM + base-2 log-sum-exp Split-KV + Hopper PDL!
// =================================================================================================
struct HopperDecodeSeqDesc {
  int32_t tok_offset;
  int32_t tok_count;
  int32_t kv_base;
  int32_t prefix_len;
};

__device__ __forceinline__ uint32_t hop_gqa_ld_nc_l1na_u32(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
  return v;
#else
  return __ldg(reinterpret_cast<const uint32_t*>(ptr));
#endif
}

__device__ __forceinline__ uint2 hop_gqa_ld_nc_l1na_u2(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];\n"
               : "=r"(v.x), "=r"(v.y) : "l"(ptr));
  return v;
#else
  return __ldg(reinterpret_cast<const uint2*>(ptr));
#endif
}

template <bool KV_INT8, bool HAS_SOFTCAP, bool SPLIT_KV, int GQA_FIXED>
__global__ void __launch_bounds__(128, 4) k_hopper_paged_decode_gqa_sm90(
    const float* CX_PDL_RESTRICT q,
    const void* CX_PDL_RESTRICT k_cache_raw,
    const void* CX_PDL_RESTRICT v_cache_raw,
    const HopperDecodeSeqDesc* __restrict__ seqs,  // nullptr => single-seq M=1 mode
    int n_seqs,
    int prefix_len_single,
    const int32_t* __restrict__ d_prefix_len_ptr,
    int n_head,
    int n_head_kv,
    float attn_scale,
    float softcap,
    bool is_sliding,
    int sliding_window,
    int kv_ring_cap,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ kv_slots,
    float* CX_PDL_RESTRICT attn_out,
    const __half* CX_PDL_RESTRICT k_scale_cache,
    const __half* CX_PDL_RESTRICT v_scale_cache,
    const int32_t* __restrict__ block_tables,
    int block_table_stride,
    int n_splits,
    float* CX_PDL_RESTRICT part_o,
    float* CX_PDL_RESTRICT part_m,
    float* CX_PDL_RESTRICT part_l) {
  static_assert(GQA_FIXED == 1 || GQA_FIXED == 2 || GQA_FIXED == 4 || GQA_FIXED == 8,
                "GQA_FIXED must be 1, 2, 4, or 8");
  constexpr int kD = 128;
  constexpr int kWarps = 4;
  constexpr float kLog2e = 1.4426950408889634f;
  constexpr float kNegInf = -1e30f;

  const int hkv = static_cast<int>(blockIdx.x);
  const int seq = static_cast<int>(blockIdx.y);
  const int sp = SPLIT_KV ? static_cast<int>(blockIdx.z) : 0;
  if (hkv >= n_head_kv || seq >= n_seqs) {
    pdl_launch_dependents();
    return;
  }

  int m0 = 0;
  int kv_base = 0;
  int eff_prefix = 0;
  if (seqs != nullptr) {
    const HopperDecodeSeqDesc sd = seqs[seq];
    if (sd.tok_count <= 0) {
      pdl_launch_dependents();
      return;
    }
    m0 = sd.tok_offset;
    kv_base = sd.kv_base;
    eff_prefix = sd.prefix_len;
  } else {
    eff_prefix = (d_prefix_len_ptr != nullptr) ? (*d_prefix_len_ptr) : prefix_len_single;
  }

  const int pos = (positions != nullptr) ? positions[m0] : eff_prefix;
  const int min_t = (is_sliding && sliding_window > 0) ? max(0, pos - sliding_window + 1) : 0;
  const int hist_end = min(eff_prefix, pos + 1);
  const bool has_cur_tok = (pos >= eff_prefix) && (pos >= min_t);
  const int n_hist = max(0, hist_end - min_t);

  int h_beg = min_t;
  int h_end = hist_end;
  if constexpr (SPLIT_KV) {
    const int per_sp = (n_hist + n_splits - 1) / n_splits;
    h_beg = min(hist_end, min_t + sp * per_sp);
    h_end = min(hist_end, h_beg + per_sp);
  }
  const bool do_cur = (!SPLIT_KV || sp == 0) && has_cur_tok;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d4 = lane << 2;

  if (h_beg >= h_end && !do_cur) {
    if constexpr (SPLIT_KV) {
      if (tid < GQA_FIXED) {
        const int qh = hkv * GQA_FIXED + tid;
        const size_t ml_idx = static_cast<size_t>(m0 * n_head + qh) * static_cast<size_t>(n_splits) + sp;
        part_m[ml_idx] = kNegInf;
        part_l[ml_idx] = 0.0f;
      }
    } else if (warp < GQA_FIXED) {
      const int qh = hkv * GQA_FIXED + warp;
      *reinterpret_cast<float4*>(attn_out + (static_cast<size_t>(m0) * n_head + qh) * kD + d4) =
          make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    pdl_launch_dependents();
    return;
  }

  pdl_wait();

  const float q_pre = HAS_SOFTCAP ? attn_scale : (attn_scale * kLog2e);
  float4 q_r[GQA_FIXED];
  float4 o_r[GQA_FIXED];
  float m_r[GQA_FIXED];
  float l_r[GQA_FIXED];
#pragma unroll
  for (int h = 0; h < GQA_FIXED; ++h) {
    const int qh = hkv * GQA_FIXED + h;
    const float4 qv = *reinterpret_cast<const float4*>(q + (static_cast<size_t>(m0) * n_head + qh) * kD + d4);
    q_r[h] = make_float4(qv.x * q_pre, qv.y * q_pre, qv.z * q_pre, qv.w * q_pre);
    o_r[h] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    m_r[h] = kNegInf;
    l_r[h] = 0.0f;
  }

  const int32_t* const bt_row =
      (block_tables != nullptr)
          ? (block_tables + ((seqs != nullptr && block_table_stride > 0)
                                 ? (static_cast<size_t>(kv_base) * static_cast<size_t>(block_table_stride))
                                 : 0u))
          : nullptr;
  const float inv_softcap = HAS_SOFTCAP ? (1.0f / softcap) : 0.0f;
  const float softcap_log2e = HAS_SOFTCAP ? (softcap * kLog2e) : 0.0f;

  auto attend_slot = [&](int slot) {
    if (slot < 0) return;
    const size_t head_idx = static_cast<size_t>(slot) * static_cast<size_t>(n_head_kv) + static_cast<size_t>(hkv);
    float4 kf, vf;
    float ks = 1.0f, vs = 1.0f;
    if constexpr (KV_INT8) {
      ks = __half2float(k_scale_cache[head_idx]);
      vs = __half2float(v_scale_cache[head_idx]);
      const uint32_t k_u32 = *reinterpret_cast<const uint32_t*>(
          static_cast<const int8_t*>(k_cache_raw) + head_idx * kD + d4);
      const uint32_t v_u32 = *reinterpret_cast<const uint32_t*>(
          static_cast<const int8_t*>(v_cache_raw) + head_idx * kD + d4);
      kf = make_float4(
          static_cast<float>(static_cast<int8_t>(k_u32 & 0xFFu)),
          static_cast<float>(static_cast<int8_t>((k_u32 >> 8) & 0xFFu)),
          static_cast<float>(static_cast<int8_t>((k_u32 >> 16) & 0xFFu)),
          static_cast<float>(static_cast<int8_t>((k_u32 >> 24) & 0xFFu)));
      vf = make_float4(
          static_cast<float>(static_cast<int8_t>(v_u32 & 0xFFu)),
          static_cast<float>(static_cast<int8_t>((v_u32 >> 8) & 0xFFu)),
          static_cast<float>(static_cast<int8_t>((v_u32 >> 16) & 0xFFu)),
          static_cast<float>(static_cast<int8_t>((v_u32 >> 24) & 0xFFu)));
    } else {
      const uint2 k_u2 = *reinterpret_cast<const uint2*>(
          static_cast<const __half*>(k_cache_raw) + head_idx * kD + d4);
      const uint2 v_u2 = *reinterpret_cast<const uint2*>(
          static_cast<const __half*>(v_cache_raw) + head_idx * kD + d4);
      const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&k_u2.x));
      const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&k_u2.y));
      const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&v_u2.x));
      const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&v_u2.y));
      kf = make_float4(k01.x, k01.y, k23.x, k23.y);
      vf = make_float4(v01.x, v01.y, v23.x, v23.y);
    }

#pragma unroll
    for (int h = 0; h < GQA_FIXED; ++h) {
      float s = q_r[h].x * kf.x + q_r[h].y * kf.y + q_r[h].z * kf.z + q_r[h].w * kf.w;
#pragma unroll
      for (int sh = 16; sh > 0; sh >>= 1) {
        s += __shfl_xor_sync(0xFFFFFFFFu, s, sh);
      }
      if constexpr (KV_INT8) s *= ks;
      if constexpr (HAS_SOFTCAP) s = softcap_log2e * hop_fast_tanhf(s * inv_softcap);

      const float new_m = fmaxf(m_r[h], s);
      const float alpha = (l_r[h] > 0.0f && new_m > m_r[h]) ? hop_fast_exp2f(m_r[h] - new_m) : 1.0f;
      const float p = hop_fast_exp2f(s - new_m);
      const float pv = KV_INT8 ? (p * vs) : p;
      o_r[h].x = fmaf(o_r[h].x, alpha, pv * vf.x);
      o_r[h].y = fmaf(o_r[h].y, alpha, pv * vf.y);
      o_r[h].z = fmaf(o_r[h].z, alpha, pv * vf.z);
      o_r[h].w = fmaf(o_r[h].w, alpha, pv * vf.w);
      l_r[h] = fmaf(l_r[h], alpha, p);
      m_r[h] = new_m;
    }
  };

  auto attend_4slots = [&](int sl0, int sl1, int sl2, int sl3) {
    const size_t h0 = static_cast<size_t>(sl0) * static_cast<size_t>(n_head_kv) + static_cast<size_t>(hkv);
    const size_t h1 = static_cast<size_t>(sl1) * static_cast<size_t>(n_head_kv) + static_cast<size_t>(hkv);
    const size_t h2 = static_cast<size_t>(sl2) * static_cast<size_t>(n_head_kv) + static_cast<size_t>(hkv);
    const size_t h3 = static_cast<size_t>(sl3) * static_cast<size_t>(n_head_kv) + static_cast<size_t>(hkv);

    // Keep raw packed K/V in registers (8 regs INT8, 16 regs FP16) instead of 32 unpacked floats -> 0 B spill!
    auto unpack_i8 = [](uint32_t u) -> float4 {
      const uint32_t wu = u ^ 0x80808080u;
      return make_float4(
          __uint_as_float(__byte_perm(wu, 0x4B000000u, 0x7650u)) - 8388736.0f,
          __uint_as_float(__byte_perm(wu, 0x4B000000u, 0x7651u)) - 8388736.0f,
          __uint_as_float(__byte_perm(wu, 0x4B000000u, 0x7652u)) - 8388736.0f,
          __uint_as_float(__byte_perm(wu, 0x4B000000u, 0x7653u)) - 8388736.0f);
    };
    auto unpack_f16 = [](uint2 u) -> float4 {
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
      return make_float4(a.x, a.y, b.x, b.y);
    };

    if constexpr (KV_INT8) {
      const int8_t* kp = static_cast<const int8_t*>(k_cache_raw);
      const int8_t* vp = static_cast<const int8_t*>(v_cache_raw);
      const uint32_t k0 = hop_gqa_ld_nc_l1na_u32(kp + h0 * kD + d4);
      const uint32_t k1 = hop_gqa_ld_nc_l1na_u32(kp + h1 * kD + d4);
      const uint32_t k2 = hop_gqa_ld_nc_l1na_u32(kp + h2 * kD + d4);
      const uint32_t k3 = hop_gqa_ld_nc_l1na_u32(kp + h3 * kD + d4);
      const uint32_t v0 = hop_gqa_ld_nc_l1na_u32(vp + h0 * kD + d4);
      const uint32_t v1 = hop_gqa_ld_nc_l1na_u32(vp + h1 * kD + d4);
      const uint32_t v2 = hop_gqa_ld_nc_l1na_u32(vp + h2 * kD + d4);
      const uint32_t v3 = hop_gqa_ld_nc_l1na_u32(vp + h3 * kD + d4);
      const float ks0 = __half2float(__ldg(k_scale_cache + h0));
      const float ks1 = __half2float(__ldg(k_scale_cache + h1));
      const float ks2 = __half2float(__ldg(k_scale_cache + h2));
      const float ks3 = __half2float(__ldg(k_scale_cache + h3));
      const float vs0 = __half2float(__ldg(v_scale_cache + h0));
      const float vs1 = __half2float(__ldg(v_scale_cache + h1));
      const float vs2 = __half2float(__ldg(v_scale_cache + h2));
      const float vs3 = __half2float(__ldg(v_scale_cache + h3));

      float sc0[GQA_FIXED], sc1[GQA_FIXED], sc2[GQA_FIXED], sc3[GQA_FIXED];
      {
        const float4 kf0 = unpack_i8(k0);
#pragma unroll
        for (int h = 0; h < GQA_FIXED; ++h)
          sc0[h] = q_r[h].x * kf0.x + q_r[h].y * kf0.y + q_r[h].z * kf0.z + q_r[h].w * kf0.w;
      }
      {
        const float4 kf1 = unpack_i8(k1);
#pragma unroll
        for (int h = 0; h < GQA_FIXED; ++h)
          sc1[h] = q_r[h].x * kf1.x + q_r[h].y * kf1.y + q_r[h].z * kf1.z + q_r[h].w * kf1.w;
      }
      {
        const float4 kf2 = unpack_i8(k2);
#pragma unroll
        for (int h = 0; h < GQA_FIXED; ++h)
          sc2[h] = q_r[h].x * kf2.x + q_r[h].y * kf2.y + q_r[h].z * kf2.z + q_r[h].w * kf2.w;
      }
      {
        const float4 kf3 = unpack_i8(k3);
#pragma unroll
        for (int h = 0; h < GQA_FIXED; ++h)
          sc3[h] = q_r[h].x * kf3.x + q_r[h].y * kf3.y + q_r[h].z * kf3.z + q_r[h].w * kf3.w;
      }

      float p0_arr[GQA_FIXED], p1_arr[GQA_FIXED], p2_arr[GQA_FIXED], p3_arr[GQA_FIXED];
#pragma unroll
      for (int h = 0; h < GQA_FIXED; ++h) {
        float s0 = sc0[h], s1 = sc1[h], s2 = sc2[h], s3 = sc3[h];
#pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) {
          s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, sh);
          s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, sh);
          s2 += __shfl_xor_sync(0xFFFFFFFFu, s2, sh);
          s3 += __shfl_xor_sync(0xFFFFFFFFu, s3, sh);
        }
        s0 *= ks0; s1 *= ks1; s2 *= ks2; s3 *= ks3;
        if constexpr (HAS_SOFTCAP) {
          s0 = softcap_log2e * hop_fast_tanhf(s0 * inv_softcap);
          s1 = softcap_log2e * hop_fast_tanhf(s1 * inv_softcap);
          s2 = softcap_log2e * hop_fast_tanhf(s2 * inv_softcap);
          s3 = softcap_log2e * hop_fast_tanhf(s3 * inv_softcap);
        }
        const float m4 = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        const float new_m = fmaxf(m_r[h], m4);
        const float alpha = (l_r[h] > 0.0f && new_m > m_r[h]) ? hop_fast_exp2f(m_r[h] - new_m) : 1.0f;
        const float p0 = hop_fast_exp2f(s0 - new_m);
        const float p1 = hop_fast_exp2f(s1 - new_m);
        const float p2 = hop_fast_exp2f(s2 - new_m);
        const float p3 = hop_fast_exp2f(s3 - new_m);
        o_r[h].x *= alpha; o_r[h].y *= alpha; o_r[h].z *= alpha; o_r[h].w *= alpha;
        l_r[h] = fmaf(l_r[h], alpha, (p0 + p1) + (p2 + p3));
        m_r[h] = new_m;
        p0_arr[h] = p0 * vs0; p1_arr[h] = p1 * vs1; p2_arr[h] = p2 * vs2; p3_arr[h] = p3 * vs3;
      }
      {
        const float4 vf0 = unpack_i8(v0);
#pragma unroll
        for (int h = 0; h < GQA_FIXED; ++h) {
          o_r[h].x = fmaf(p0_arr[h], vf0.x, o_r[h].x); o_r[h].y = fmaf(p0_arr[h], vf0.y, o_r[h].y);
          o_r[h].z = fmaf(p0_arr[h], vf0.z, o_r[h].z); o_r[h].w = fmaf(p0_arr[h], vf0.w, o_r[h].w);
        }
      }
      {
        const float4 vf1 = unpack_i8(v1);
#pragma unroll
        for (int h = 0; h < GQA_FIXED; ++h) {
          o_r[h].x = fmaf(p1_arr[h], vf1.x, o_r[h].x); o_r[h].y = fmaf(p1_arr[h], vf1.y, o_r[h].y);
          o_r[h].z = fmaf(p1_arr[h], vf1.z, o_r[h].z); o_r[h].w = fmaf(p1_arr[h], vf1.w, o_r[h].w);
        }
      }
      {
        const float4 vf2 = unpack_i8(v2);
#pragma unroll
        for (int h = 0; h < GQA_FIXED; ++h) {
          o_r[h].x = fmaf(p2_arr[h], vf2.x, o_r[h].x); o_r[h].y = fmaf(p2_arr[h], vf2.y, o_r[h].y);
          o_r[h].z = fmaf(p2_arr[h], vf2.z, o_r[h].z); o_r[h].w = fmaf(p2_arr[h], vf2.w, o_r[h].w);
        }
      }
      {
        const float4 vf3 = unpack_i8(v3);
#pragma unroll
        for (int h = 0; h < GQA_FIXED; ++h) {
          o_r[h].x = fmaf(p3_arr[h], vf3.x, o_r[h].x); o_r[h].y = fmaf(p3_arr[h], vf3.y, o_r[h].y);
          o_r[h].z = fmaf(p3_arr[h], vf3.z, o_r[h].z); o_r[h].w = fmaf(p3_arr[h], vf3.w, o_r[h].w);
        }
      }
    } else {
      const __half* kp = static_cast<const __half*>(k_cache_raw);
      const __half* vp = static_cast<const __half*>(v_cache_raw);
      const uint2 k0 = hop_gqa_ld_nc_l1na_u2(kp + h0 * kD + d4);
      const uint2 k1 = hop_gqa_ld_nc_l1na_u2(kp + h1 * kD + d4);
      const uint2 k2 = hop_gqa_ld_nc_l1na_u2(kp + h2 * kD + d4);
      const uint2 k3 = hop_gqa_ld_nc_l1na_u2(kp + h3 * kD + d4);
      const uint2 v0 = hop_gqa_ld_nc_l1na_u2(vp + h0 * kD + d4);
      const uint2 v1 = hop_gqa_ld_nc_l1na_u2(vp + h1 * kD + d4);
      const uint2 v2 = hop_gqa_ld_nc_l1na_u2(vp + h2 * kD + d4);
      const uint2 v3 = hop_gqa_ld_nc_l1na_u2(vp + h3 * kD + d4);

      float sc0[GQA_FIXED], sc1[GQA_FIXED], sc2[GQA_FIXED], sc3[GQA_FIXED];
      {
        const float4 kf0 = unpack_f16(k0);
#pragma unroll
        for (int h = 0; h < GQA_FIXED; ++h)
          sc0[h] = q_r[h].x * kf0.x + q_r[h].y * kf0.y + q_r[h].z * kf0.z + q_r[h].w * kf0.w;
      }
      {
        const float4 kf1 = unpack_f16(k1);
#pragma unroll
        for (int h = 0; h < GQA_FIXED; ++h)
          sc1[h] = q_r[h].x * kf1.x + q_r[h].y * kf1.y + q_r[h].z * kf1.z + q_r[h].w * kf1.w;
      }
      {
        const float4 kf2 = unpack_f16(k2);
#pragma unroll
        for (int h = 0; h < GQA_FIXED; ++h)
          sc2[h] = q_r[h].x * kf2.x + q_r[h].y * kf2.y + q_r[h].z * kf2.z + q_r[h].w * kf2.w;
      }
      {
        const float4 kf3 = unpack_f16(k3);
#pragma unroll
        for (int h = 0; h < GQA_FIXED; ++h)
          sc3[h] = q_r[h].x * kf3.x + q_r[h].y * kf3.y + q_r[h].z * kf3.z + q_r[h].w * kf3.w;
      }

      float p0_arr[GQA_FIXED], p1_arr[GQA_FIXED], p2_arr[GQA_FIXED], p3_arr[GQA_FIXED];
#pragma unroll
      for (int h = 0; h < GQA_FIXED; ++h) {
        float s0 = sc0[h], s1 = sc1[h], s2 = sc2[h], s3 = sc3[h];
#pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) {
          s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, sh);
          s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, sh);
          s2 += __shfl_xor_sync(0xFFFFFFFFu, s2, sh);
          s3 += __shfl_xor_sync(0xFFFFFFFFu, s3, sh);
        }
        if constexpr (HAS_SOFTCAP) {
          s0 = softcap_log2e * hop_fast_tanhf(s0 * inv_softcap);
          s1 = softcap_log2e * hop_fast_tanhf(s1 * inv_softcap);
          s2 = softcap_log2e * hop_fast_tanhf(s2 * inv_softcap);
          s3 = softcap_log2e * hop_fast_tanhf(s3 * inv_softcap);
        }
        const float m4 = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        const float new_m = fmaxf(m_r[h], m4);
        const float alpha = (l_r[h] > 0.0f && new_m > m_r[h]) ? hop_fast_exp2f(m_r[h] - new_m) : 1.0f;
        const float p0 = hop_fast_exp2f(s0 - new_m);
        const float p1 = hop_fast_exp2f(s1 - new_m);
        const float p2 = hop_fast_exp2f(s2 - new_m);
        const float p3 = hop_fast_exp2f(s3 - new_m);
        o_r[h].x *= alpha; o_r[h].y *= alpha; o_r[h].z *= alpha; o_r[h].w *= alpha;
        l_r[h] = fmaf(l_r[h], alpha, (p0 + p1) + (p2 + p3));
        m_r[h] = new_m;
        p0_arr[h] = p0; p1_arr[h] = p1; p2_arr[h] = p2; p3_arr[h] = p3;
      }
      {
        const float4 vf0 = unpack_f16(v0);
#pragma unroll
        for (int h = 0; h < GQA_FIXED; ++h) {
          o_r[h].x = fmaf(p0_arr[h], vf0.x, o_r[h].x); o_r[h].y = fmaf(p0_arr[h], vf0.y, o_r[h].y);
          o_r[h].z = fmaf(p0_arr[h], vf0.z, o_r[h].z); o_r[h].w = fmaf(p0_arr[h], vf0.w, o_r[h].w);
        }
      }
      {
        const float4 vf1 = unpack_f16(v1);
#pragma unroll
        for (int h = 0; h < GQA_FIXED; ++h) {
          o_r[h].x = fmaf(p1_arr[h], vf1.x, o_r[h].x); o_r[h].y = fmaf(p1_arr[h], vf1.y, o_r[h].y);
          o_r[h].z = fmaf(p1_arr[h], vf1.z, o_r[h].z); o_r[h].w = fmaf(p1_arr[h], vf1.w, o_r[h].w);
        }
      }
      {
        const float4 vf2 = unpack_f16(v2);
#pragma unroll
        for (int h = 0; h < GQA_FIXED; ++h) {
          o_r[h].x = fmaf(p2_arr[h], vf2.x, o_r[h].x); o_r[h].y = fmaf(p2_arr[h], vf2.y, o_r[h].y);
          o_r[h].z = fmaf(p2_arr[h], vf2.z, o_r[h].z); o_r[h].w = fmaf(p2_arr[h], vf2.w, o_r[h].w);
        }
      }
      {
        const float4 vf3 = unpack_f16(v3);
#pragma unroll
        for (int h = 0; h < GQA_FIXED; ++h) {
          o_r[h].x = fmaf(p3_arr[h], vf3.x, o_r[h].x); o_r[h].y = fmaf(p3_arr[h], vf3.y, o_r[h].y);
          o_r[h].z = fmaf(p3_arr[h], vf3.z, o_r[h].z); o_r[h].w = fmaf(p3_arr[h], vf3.w, o_r[h].w);
        }
      }
    }
  };

  if (bt_row != nullptr) {
    // Page-aligned (16-token) loop: 1 block_table lookup per 16 tokens, 4-token vector preload per full page!
    const int p_beg = h_beg >> 4;
    const int p_end = (h_end + 15) >> 4;
#pragma unroll 1
    for (int pg = p_beg; pg < p_end; ++pg) {
      const int bid = __ldg(bt_row + pg);
      if (bid < 0) continue;
      const int t_pg0 = pg << 4;
      const int slot_pg0 = bid << 4;
      if constexpr (GQA_FIXED <= 4) {
        if (t_pg0 >= h_beg && t_pg0 + 16 <= h_end) {
          attend_4slots(slot_pg0 + warp, slot_pg0 + 4 + warp, slot_pg0 + 8 + warp, slot_pg0 + 12 + warp);
          continue;
        }
      }
#pragma unroll 1
      for (int u = 0; u < 4; ++u) {
        const int t_loc = (u << 2) + warp;
        const int t = t_pg0 + t_loc;
        if (t >= h_beg && t < h_end) {
          attend_slot(slot_pg0 + t_loc);
        }
      }
    }
  } else {
    int t = h_beg + warp;
    if constexpr (GQA_FIXED <= 4) {
      if (!(is_sliding && kv_ring_cap > 0)) {
#pragma unroll 1
        for (; t + 12 < h_end; t += 16) {
          attend_4slots(kv_base + t, kv_base + t + 4, kv_base + t + 8, kv_base + t + 12);
        }
      }
    }
#pragma unroll 1
    for (; t < h_end; t += kWarps) {
      const int sl = kv_base + (is_sliding && kv_ring_cap > 0 ? (t % kv_ring_cap) : t);
      attend_slot(sl);
    }
  }

  // Current decode token (assigned strictly to warp 0 of split 0).
  if (do_cur && warp == 0) {
    int cur_slot = -1;
    if (kv_slots != nullptr) {
      cur_slot = kv_slots[m0];
    } else if (bt_row != nullptr) {
      const int bid = __ldg(bt_row + (pos >> 4));
      cur_slot = (bid >= 0) ? ((bid << 4) + (pos & 15)) : -1;
    } else {
      cur_slot = kv_base + (is_sliding && kv_ring_cap > 0 ? (pos % kv_ring_cap) : pos);
    }
    attend_slot(cur_slot);
  }

  // Cross-warp reduction in tiny SMEM (`4 warps x GQA_FIXED x 128 floats + m/l`).
  __shared__ float sm_o[kWarps][GQA_FIXED][kD];
  __shared__ float sm_m[kWarps][GQA_FIXED];
  __shared__ float sm_l[kWarps][GQA_FIXED];

#pragma unroll
  for (int h = 0; h < GQA_FIXED; ++h) {
    *reinterpret_cast<float4*>(&sm_o[warp][h][d4]) = o_r[h];
    if (lane == 0) {
      sm_m[warp][h] = m_r[h];
      sm_l[warp][h] = l_r[h];
    }
  }
  __syncthreads();

  for (int h = warp; h < GQA_FIXED; h += kWarps) {
    float m_max = kNegInf;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (sm_l[w][h] > 0.0f) m_max = fmaxf(m_max, sm_m[w][h]);
    }
    float l_tot = 0.0f;
    float4 o_tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (m_max > -1e29f) {
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        const float lw = sm_l[w][h];
        if (lw <= 0.0f) continue;
        const float sc = hop_fast_exp2f(sm_m[w][h] - m_max);
        l_tot = fmaf(lw, sc, l_tot);
        const float4 ov = *reinterpret_cast<const float4*>(&sm_o[w][h][d4]);
        o_tot.x = fmaf(ov.x, sc, o_tot.x);
        o_tot.y = fmaf(ov.y, sc, o_tot.y);
        o_tot.z = fmaf(ov.z, sc, o_tot.z);
        o_tot.w = fmaf(ov.w, sc, o_tot.w);
      }
    }

    const int qh = hkv * GQA_FIXED + h;
    if constexpr (SPLIT_KV) {
      const size_t ml_idx = static_cast<size_t>(m0 * n_head + qh) * static_cast<size_t>(n_splits) + sp;
      *reinterpret_cast<float4*>(part_o + ml_idx * kD + d4) = o_tot;
      if (lane == 0) {
        part_m[ml_idx] = m_max;
        part_l[ml_idx] = l_tot;
      }
    } else {
      const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
      *reinterpret_cast<float4*>(attn_out + (static_cast<size_t>(m0) * n_head + qh) * kD + d4) =
          make_float4(o_tot.x * inv_l, o_tot.y * inv_l, o_tot.z * inv_l, o_tot.w * inv_l);
    }
  }
  pdl_launch_dependents();
}

}  // namespace vx::arch::hopper

#endif  // defined(__CUDACC__)
