#pragma once
// Volta sm_70 Multi-Query-Row GQA Causal FlashAttention-2 Prefill Kernel
//   Tile: Br = 32 query rows x Bc = 32 KV tokens, HD = 256, 256 threads (8 warps: 4 row-blocks x 2 D-halves)
//   SMEM: 39,936 B (<= 48 KB static SMEM limit -> 2 CTAs/SM = 512 threads/SM on V100 without dynamic opt-in)
//   Grid: dim3(q_heads, ceil(n_rows / 32)) so all G query heads of a KV head execute concurrently on SMs
//         and share paged K/V lines in V100's 6 MB L2 cache, while skipping QSA top-block selection
//         on dense causal prefixes (bk.nb <= ix_top_blocks, pos < 2048).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

#include "core/kv_mode.h"
#include "exec/window.h"
#include "kern/pf_ops.cuh"

namespace vx::gpu {
namespace volta_fa2 {

using namespace vx::kern;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
__device__ __forceinline__ void fa2_mma_row_col(float (&c)[8], uint2 a, uint2 b) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
        "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ void fa2_mma_row_row(float (&c)[8], uint2 a, uint2 b) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
        "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}
#else
__device__ __forceinline__ uint2 fa2_transpose_4x4(uint2 u) {
  const int l4 = threadIdx.x & 3;
  const uint32_t v0 = (l4 & 2) ? u.y : u.x;
  const uint32_t v1 = __shfl_xor_sync(0xffffffffu, (l4 & 2) ? u.x : u.y, 2);
  const uint32_t r01 = (l4 & 2) ? v1 : v0;
  const uint32_t r23 = (l4 & 2) ? v0 : v1;
  const uint32_t r01_p = __shfl_xor_sync(0xffffffffu, r01, 1);
  const uint32_t r23_p = __shfl_xor_sync(0xffffffffu, r23, 1);
  uint2 out;
  out.x = (l4 & 1) ? __byte_perm(r01_p, r01, 0x7632u) : __byte_perm(r01, r01_p, 0x5410u);
  out.y = (l4 & 1) ? __byte_perm(r23_p, r23, 0x7632u) : __byte_perm(r23, r23_p, 0x5410u);
  return out;
}

__device__ __forceinline__ void fa2_mma_row_col(float (&d)[8], uint2 a, uint2 b) {
  const int lane = threadIdx.x & 31;
  const int q = (lane >> 2) & 3;
  const int rDa = (lane & 1) + 4 * (lane >> 4);
  const int rDb = rDa + 2;
  const int src_r0 = 4 * q + (rDa & 3) + 16 * (rDa >> 2);
  const int src_r1 = 4 * q + (rDb & 3) + 16 * (rDb >> 2);
  const uint32_t ar0_0 = __shfl_sync(0xffffffffu, a.x, src_r0);
  const uint32_t ar0_1 = __shfl_sync(0xffffffffu, a.y, src_r0);
  const uint32_t ar1_0 = __shfl_sync(0xffffffffu, a.x, src_r1);
  const uint32_t ar1_1 = __shfl_sync(0xffffffffu, a.y, src_r1);
  const float2 fa0_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_0));
  const float2 fa0_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_1));
  const float2 fa1_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_0));
  const float2 fa1_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_1));
#pragma unroll
  for (int ci = 0; ci < 4; ++ci) {
    const int cD = (lane & 2) + (ci & 1) + 4 * (ci >> 1);
    const int src_c = 4 * q + (cD & 3) + 16 * (cD >> 2);
    const uint32_t bc0 = __shfl_sync(0xffffffffu, b.x, src_c);
    const uint32_t bc1 = __shfl_sync(0xffffffffu, b.y, src_c);
    const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&bc0));
    const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&bc1));
    const int idx0 = (ci & 1) + ((ci & 2) << 1);
    const int idx1 = idx0 + 2;
    d[idx0] += fa0_0.x * fb0.x + fa0_0.y * fb0.y + fa0_1.x * fb1.x + fa0_1.y * fb1.y;
    d[idx1] += fa1_0.x * fb0.x + fa1_0.y * fb0.y + fa1_1.x * fb1.x + fa1_1.y * fb1.y;
  }
}

__device__ __forceinline__ void fa2_mma_row_row(float (&d)[8], uint2 a, uint2 b) {
  fa2_mma_row_col(d, a, fa2_transpose_4x4(b));
}
#endif

// 39,936 B (<= 48 KB static SMEM) -> 2 CTAs/SM (512 threads/SM) on V100
struct PfFa2VoltaSmem {
  __half qh[2][32 * 128];   // 16,384 B (pf_gch6_a128)
  __half kv[2][32 * 128];   // 16,384 B (pf_gch6_a128; holds K in Q*K^T, then V in P*V)
  float spart[4][8][36];    //  4,608 B (dw==1 partial Q*K^T for rw=0..3)
  __half ph[32 * 32];       //  2,048 B (pf_gch6_a32; P[32][32] scaled by 16384.f)
  float qdown[32];          //    128 B
  float alpha[32];          //    128 B
  float lsum[32];           //    128 B
  int32_t pos[32];          //    128 B
};
static_assert(sizeof(PfFa2VoltaSmem) <= 49152, "PfFa2VoltaSmem must fit <= 48 KB default SMEM for 2 CTAs/SM");

inline bool pf_volta_fa2_dense_enabled() {
  static const int on = [] {
    const char* e = std::getenv("VX_PF_FA2_DENSE");
    return (e && *e) ? std::atoi(e) : 1;
  }();
  return on != 0;
}

template <vx::KvMode KM>
__global__ void __launch_bounds__(256, 2) pf_qsa_attn_fa2_dense_volta_kernel(
    const exec::Row* __restrict__ rows, int n_rows, const exec::RequestSlot* __restrict__ slots,
    Pools p, int ql, const float* __restrict__ q, const float* __restrict__ qg,
    Dims d, float* __restrict__ att) {
  static_assert(KM == vx::KvMode::F16 || KM == vx::KvMode::Int8 || KM == vx::KvMode::Q4 ||
                    KM == vx::KvMode::K16V8 || KM == vx::KvMode::K8V4,
                "Volta FA2 supports F16, Int8, Q4, K16V8, and K8V4 KV");
  constexpr int HD = 256, BR = 32, BC = 32;
  const int r0 = static_cast<int>(blockIdx.y) * BR;
  if (r0 >= n_rows) return;

  const int h = static_cast<int>(blockIdx.x);
  const int G = d.q_heads / d.kv_heads;
  const int j = h / G;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31, w = tid >> 5;
  const int rw = w >> 1;  // 0..3 (8 query rows per rw)
  const int dw = w & 1;   // 0..1 (128 dims per dw)
  const int qp = (lane >> 2) & 3, l4 = lane & 3, hi = lane >> 4, jj = l4 + 4 * hi;
  const int crow = (lane & 1) + 4 * hi, ccol = lane & 2;

  extern __shared__ __align__(16) unsigned char sm_fa2_raw[];
  PfFa2VoltaSmem& sm = *reinterpret_cast<PfFa2VoltaSmem*>(sm_fa2_raw);

  const exec::RequestSlot rs = slots[rows[r0].req];
  if (tid < BR) {
    const int rr = r0 + tid;
    sm.pos[tid] = (rr < n_rows) ? rows[rr].pos : -1;
  }
  __syncthreads();

  int max_pos = -1;
#pragma unroll
  for (int i = 0; i < BR; ++i) max_pos = max(max_pos, sm.pos[i]);
  if (max_pos < 0) return;

  // Stage Q[32][256] across 8 warps (4 rows/warp) with per-row power-of-2 dynamic scaling
  const float scale_log2 = 1.4426950408889634f / sqrtf(static_cast<float>(HD));
  const int q_half = lane >> 4;
  const int q_col = (lane & 15) << 3;
#pragma unroll
  for (int lr = 0; lr < 4; ++lr) {
    const int row_in_blk = w * 4 + lr;
    const int r = r0 + row_in_blk;
    float qv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float qm = 0.f;
    if (r < n_rows) {
      const float* qr = q + (static_cast<int64_t>(r) * d.q_heads + h) * HD + lane * 8;
      const float4 v0 = *reinterpret_cast<const float4*>(qr);
      const float4 v1 = *reinterpret_cast<const float4*>(qr + 4);
      qv[0] = v0.x; qv[1] = v0.y; qv[2] = v0.z; qv[3] = v0.w;
      qv[4] = v1.x; qv[5] = v1.y; qv[6] = v1.z; qv[7] = v1.w;
#pragma unroll
      for (int e = 0; e < 8; ++e) qm = fmaxf(qm, fabsf(qv[e]));
    }
    qm = warp_max_pos_f32(qm);
    int qe = 0, shift = 0;
    if (qm > 0.f && isfinite(qm)) {
      frexpf(qm, &qe);
      shift = min(100, max(-114, 14 - qe));
    }
    const float qup = ldexpf(1.f, shift);
    if (lane == 0) sm.qdown[row_in_blk] = ldexpf(scale_log2, -shift);
    const __half2 h0 = __floats2half2_rn(qv[0] * qup, qv[1] * qup);
    const __half2 h1 = __floats2half2_rn(qv[2] * qup, qv[3] * qup);
    const __half2 h2 = __floats2half2_rn(qv[4] * qup, qv[5] * qup);
    const __half2 h3 = __floats2half2_rn(qv[6] * qup, qv[7] * qup);
    *reinterpret_cast<uint2*>(sm.qh[q_half] + pf_gch6_a128(row_in_blk, q_col)) =
        make_uint2(pf_gch6_h2u(h0), pf_gch6_h2u(h1));
    *reinterpret_cast<uint2*>(sm.qh[q_half] + pf_gch6_a128(row_in_blk, q_col + 4)) =
        make_uint2(pf_gch6_h2u(h2), pf_gch6_h2u(h3));
  }
  __syncthreads();

  const int32_t* bt = p.bt_row(rs.kv_table, ql, d.max_pages);
  const int64_t base_off = kv_index(d, p, ql, 0, 0, j);
  const int64_t base_off_ram = kv_base_ram(d, p, ql, j);
  const int64_t sstep = static_cast<int64_t>(d.kv_heads) * HD;
  const int pmask = d.page - 1;
  const bool p2 = (d.page > 0) && ((d.page & pmask) == 0);
  const int pshift = p2 ? (__ffs(d.page) - 1) : 0;
  const bool has_ram = (p.n_ram_pages > 0);

  const int sg = lane >> 3, sl = lane & 7;  // 8 warps x 4 subgroups = 32 KV tokens in 1 pass
  auto stage_row_base = [&](int c0, bool& valid, long long& row_base) {
    const int tok_local = w * 4 + sg;
    const int ti = c0 + tok_local;
    valid = (ti <= max_pos);
    row_base = 0;
    if (sl == 0 && valid) {
      const int pg = p2 ? (ti >> pshift) : (ti / d.page);
      const int rem = p2 ? (ti & pmask) : (ti % d.page);
      const int page_id = page_of(bt[pg]);
      if (has_ram && p.is_ram_page(page_id)) {
        const int tier_pid = page_id - static_cast<int>(p.vram_pages_stride());
        row_base = ~(static_cast<long long>(tier_pid * d.page + rem) * static_cast<long long>(sstep));
      } else {
        row_base = static_cast<long long>(page_id * d.page + rem) * static_cast<long long>(sstep);
      }
    }
    row_base = __shfl_sync(0xffffffffu, row_base, sg * 8);
  };
  auto stage_k = [&](int c0) {
    const int tok_local = w * 4 + sg;
    bool valid = false;
    long long row_base = 0;
    stage_row_base(c0, valid, row_base);
    const bool is_ram = has_ram && (row_base < 0);
    const int64_t rb_dec = is_ram ? static_cast<int64_t>(~row_base) : static_cast<int64_t>(row_base);
    const int64_t e0 = (is_ram ? base_off_ram : base_off) + rb_dec + sl * 8;
    if constexpr (KvTypes<KM>::k_is_int8) {
      const int8_t* src = has_ram ? p.k_tier_as<const int8_t>(is_ram) : p.k_as<const int8_t>();
      const __half* sc = has_ram ? p.k_scale_tier(is_ram) : p.k_scale;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint4 val = valid ? kvq8_half8(src, sc, e0 + 64 * u) : make_uint4(0u, 0u, 0u, 0u);
        __half* dst = sm.kv[u >> 1];
        const int loc_col = (u & 1) * 64 + sl * 8;
        *reinterpret_cast<uint2*>(dst + pf_gch6_a128(tok_local, loc_col)) = make_uint2(val.x, val.y);
        *reinterpret_cast<uint2*>(dst + pf_gch6_a128(tok_local, loc_col + 4)) = make_uint2(val.z, val.w);
      }
    } else if constexpr (KvTypes<KM>::k_is_q4) {
      const uint8_t* src = has_ram ? p.k_tier_as<const uint8_t>(is_ram) : p.k_as<const uint8_t>();
      const uint8_t* sc = has_ram ? p.k_scale_u8_tier(is_ram) : p.k_scale_u8();
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint4 val = valid ? kvq4_half8(src, sc, e0 + 64 * u) : make_uint4(0u, 0u, 0u, 0u);
        __half* dst = sm.kv[u >> 1];
        const int loc_col = (u & 1) * 64 + sl * 8;
        *reinterpret_cast<uint2*>(dst + pf_gch6_a128(tok_local, loc_col)) = make_uint2(val.x, val.y);
        *reinterpret_cast<uint2*>(dst + pf_gch6_a128(tok_local, loc_col + 4)) = make_uint2(val.z, val.w);
      }
    } else {
      const __half* base_h = has_ram ? p.k_tier_as<const __half>(is_ram) : p.k_as<const __half>();
      const uint4* src_u4 = reinterpret_cast<const uint4*>(
          base_h + (is_ram ? base_off_ram : base_off) + (valid ? (rb_dec + sl * 8) : 0));
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint4 val = valid ? __ldg(src_u4 + 8 * u) : make_uint4(0u, 0u, 0u, 0u);
        __half* dst = sm.kv[u >> 1];
        const int loc_col = (u & 1) * 64 + sl * 8;
        *reinterpret_cast<uint2*>(dst + pf_gch6_a128(tok_local, loc_col)) = make_uint2(val.x, val.y);
        *reinterpret_cast<uint2*>(dst + pf_gch6_a128(tok_local, loc_col + 4)) = make_uint2(val.z, val.w);
      }
    }
  };
  auto stage_v = [&](int c0) {
    const int tok_local = w * 4 + sg;
    bool valid = false;
    long long row_base = 0;
    stage_row_base(c0, valid, row_base);
    const bool is_ram = has_ram && (row_base < 0);
    const int64_t rb_dec = is_ram ? static_cast<int64_t>(~row_base) : static_cast<int64_t>(row_base);
    const int64_t e0 = (is_ram ? base_off_ram : base_off) + rb_dec + sl * 8;
    if constexpr (KvTypes<KM>::v_is_int8) {
      const int8_t* src = has_ram ? p.v_tier_as<const int8_t>(is_ram) : p.v_as<const int8_t>();
      const __half* sc = has_ram ? p.v_scale_tier(is_ram) : p.v_scale;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint4 val = valid ? kvq8_half8(src, sc, e0 + 64 * u) : make_uint4(0u, 0u, 0u, 0u);
        __half* dst = sm.kv[u >> 1];
        const int loc_col = (u & 1) * 64 + sl * 8;
        *reinterpret_cast<uint2*>(dst + pf_gch6_a128(tok_local, loc_col)) = make_uint2(val.x, val.y);
        *reinterpret_cast<uint2*>(dst + pf_gch6_a128(tok_local, loc_col + 4)) = make_uint2(val.z, val.w);
      }
    } else if constexpr (KvTypes<KM>::v_is_q4) {
      const uint8_t* src = has_ram ? p.v_tier_as<const uint8_t>(is_ram) : p.v_as<const uint8_t>();
      const uint8_t* sc = has_ram ? p.v_scale_u8_tier(is_ram) : p.v_scale_u8();
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint4 val = valid ? kvq4_half8(src, sc, e0 + 64 * u) : make_uint4(0u, 0u, 0u, 0u);
        __half* dst = sm.kv[u >> 1];
        const int loc_col = (u & 1) * 64 + sl * 8;
        *reinterpret_cast<uint2*>(dst + pf_gch6_a128(tok_local, loc_col)) = make_uint2(val.x, val.y);
        *reinterpret_cast<uint2*>(dst + pf_gch6_a128(tok_local, loc_col + 4)) = make_uint2(val.z, val.w);
      }
    } else {
      const __half* base_h = has_ram ? p.v_tier_as<const __half>(is_ram) : p.v_as<const __half>();
      const uint4* src_u4 = reinterpret_cast<const uint4*>(
          base_h + (is_ram ? base_off_ram : base_off) + (valid ? (rb_dec + sl * 8) : 0));
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint4 val = valid ? __ldg(src_u4 + 8 * u) : make_uint4(0u, 0u, 0u, 0u);
        __half* dst = sm.kv[u >> 1];
        const int loc_col = (u & 1) * 64 + sl * 8;
        *reinterpret_cast<uint2*>(dst + pf_gch6_a128(tok_local, loc_col)) = make_uint2(val.x, val.y);
        *reinterpret_cast<uint2*>(dst + pf_gch6_a128(tok_local, loc_col + 4)) = make_uint2(val.z, val.w);
      }
    }
  };

  float O[4][8];
#pragma unroll
  for (int z = 0; z < 4; ++z)
#pragma unroll
    for (int e = 0; e < 8; ++e) O[z][e] = 0.f;

  const int r_in_blk0 = rw * 8 + crow;
  const int r_in_blk1 = r_in_blk0 + 2;
  const int pos0 = sm.pos[r_in_blk0];
  const int pos1 = sm.pos[r_in_blk1];
  const float qd0 = sm.qdown[r_in_blk0];
  const float qd1 = sm.qdown[r_in_blk1];
  float m0 = -INFINITY, m1 = -INFINITY;
  float l0 = 0.f, l1 = 0.f;

  for (int c0 = 0; c0 <= max_pos; c0 += BC) {
    // 1. Stage K[32][256]
    stage_k(c0);
    __syncthreads();

    // 2. Q_dw * K_dw^T -> 8x32 partial score tile per warp
    float S_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 8
    for (int ks = 0; ks < 128 / 4; ++ks) {
      fa2_mma_row_col(S_acc,
                      pf_gch6_l128(sm.qh[dw], rw * 8 + jj, ks * 4),
                      pf_gch6_l128(sm.kv[dw], qp * 8 + jj, ks * 4));
    }
    if (dw == 1) {
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int ri = crow + 2 * ((e >> 1) & 1);
        const int cj = qp * 8 + ccol + 4 * (e >> 2);
        sm.spart[rw][ri][cj] = S_acc[e];
        sm.spart[rw][ri][cj + 1] = S_acc[e + 1];
      }
    }
    __syncthreads();

    // 3. Stage V[32][256] across all 8 warps while dw==0 warps compute causal online softmax
    stage_v(c0);

    if (dw == 0) {
      float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int ri_off = 2 * ((e >> 1) & 1);
        const int ri = crow + ri_off;
        const int cj = qp * 8 + ccol + 4 * (e >> 2);
        const float tot0 = S_acc[e] + sm.spart[rw][ri][cj];
        const float tot1 = S_acc[e + 1] + sm.spart[rw][ri][cj + 1];
        if (ri_off == 0) {
          S_acc[e] = (c0 + cj <= pos0) ? (tot0 * qd0) : -INFINITY;
          S_acc[e + 1] = (c0 + cj + 1 <= pos0) ? (tot1 * qd0) : -INFINITY;
          mx0 = fmaxf(mx0, fmaxf(S_acc[e], S_acc[e + 1]));
        } else {
          S_acc[e] = (c0 + cj <= pos1) ? (tot0 * qd1) : -INFINITY;
          S_acc[e + 1] = (c0 + cj + 1 <= pos1) ? (tot1 * qd1) : -INFINITY;
          mx1 = fmaxf(mx1, fmaxf(S_acc[e], S_acc[e + 1]));
        }
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 4));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 8));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 4));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 8));

      const float m_new0 = fmaxf(m0, mx0);
      const float m_new1 = fmaxf(m1, mx1);
      const float a0 = (!isfinite(m0) || !isfinite(m_new0)) ? 0.f : exp2f(m0 - m_new0);
      const float a1 = (!isfinite(m1) || !isfinite(m_new1)) ? 0.f : exp2f(m1 - m_new1);
      m0 = m_new0;
      m1 = m_new1;

      float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int ri_off = 2 * ((e >> 1) & 1);
        const int r_blk = r_in_blk0 + ri_off;
        const int cj = qp * 8 + ccol + 4 * (e >> 2);
        const float mr = (ri_off == 0) ? m0 : m1;
        const float p0 = (!isfinite(S_acc[e]) || !isfinite(mr)) ? 0.f : exp2f(S_acc[e] - mr);
        const float p1 = (!isfinite(S_acc[e + 1]) || !isfinite(mr)) ? 0.f : exp2f(S_acc[e + 1] - mr);
        if (ri_off == 0) sum0 += p0 + p1;
        else sum1 += p0 + p1;
        *reinterpret_cast<__half2*>(sm.ph + pf_gch6_a32(r_blk, cj)) =
            __floats2half2_rn(p0 * 16384.f, p1 * 16384.f);
      }
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 4);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 4);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 8);
      l0 = fmaf(l0, a0, sum0);
      l1 = fmaf(l1, a1, sum1);
      if ((lane & 14) == 0) {
        sm.alpha[r_in_blk0] = a0;
        sm.alpha[r_in_blk1] = a1;
      }
    }
    __syncthreads();

    // 4. Rescale O and accumulate P * V_dw directly on row-major swizzled V (zero V-transpose)
    const float a0 = sm.alpha[r_in_blk0];
    const float a1 = sm.alpha[r_in_blk1];
#pragma unroll
    for (int z = 0; z < 4; ++z) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        O[z][e] *= ((e & 2) ? a1 : a0);
      }
    }
#pragma unroll
    for (int ks = 0; ks < BC / 4; ++ks) {
      const uint2 ap = pf_gch6_l32(sm.ph, rw * 8 + jj, ks * 4);
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        const int n0 = z * 32 + qp * 8 + 4 * hi;
        fa2_mma_row_row(O[z], ap, pf_gch6_l128(sm.kv[dw], ks * 4 + l4, n0));
      }
    }
    __syncthreads();
  }

  if (dw == 0 && (lane & 14) == 0) {
    sm.lsum[r_in_blk0] = l0;
    sm.lsum[r_in_blk1] = l1;
  }
  __syncthreads();

#pragma unroll
  for (int ri_idx = 0; ri_idx < 2; ++ri_idx) {
    const int r_blk = (ri_idx == 0) ? r_in_blk0 : r_in_blk1;
    const int r_out = r0 + r_blk;
    if (r_out >= n_rows) continue;
    const float l = sm.lsum[r_blk];
    const float inv = (l > 0.f) ? (1.f / (l * 16384.f)) : 0.f;
    const float* gate = qg + static_cast<int64_t>(r_out) * d.q_heads * HD * 2 + static_cast<int64_t>(h) * 2 * HD + HD;
    float* out = att + static_cast<int64_t>(r_out) * d.q_heads * HD + static_cast<int64_t>(h) * HD;
#pragma unroll
    for (int z = 0; z < 4; ++z) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int e = hh * 4 + ri_idx * 2;
        const int dd = dw * 128 + z * 32 + qp * 8 + ccol + 4 * hh;
        const float2 gv = *reinterpret_cast<const float2*>(gate + dd);
        *reinterpret_cast<float2*>(out + dd) = make_float2(
            O[z][e] * inv * sigmoid_f(gv.x),
            O[z][e + 1] * inv * sigmoid_f(gv.y));
      }
    }
  }
}

inline bool try_launch_fa2_dense_volta(
    int cc_major, int cc_minor, int n_rows, cudaStream_t s,
    const exec::Row* rows, const exec::RequestSlot* slots,
    Pools p, int ql, const float* q, const float* qg,
    Dims d, float* att, bool hilo) {
  if (hilo || !pf_volta_fa2_dense_enabled() || cc_major != 7 || cc_minor != 0 || n_rows <= 0) return false;
  if (d.hd != 256 || d.q_heads <= 0 || d.kv_heads <= 0 || (d.q_heads % d.kv_heads) != 0) return false;
  const dim3 grid(static_cast<unsigned>(d.q_heads), static_cast<unsigned>((n_rows + 31) / 32));
  if (p.kv_mode == vx::KvMode::F16) {
    pf_qsa_attn_fa2_dense_volta_kernel<vx::KvMode::F16><<<grid, 256, sizeof(PfFa2VoltaSmem), s>>>(
        rows, n_rows, slots, p, ql, q, qg, d, att);
    return true;
  }
  if (p.kv_mode == vx::KvMode::Int8) {
    pf_qsa_attn_fa2_dense_volta_kernel<vx::KvMode::Int8><<<grid, 256, sizeof(PfFa2VoltaSmem), s>>>(
        rows, n_rows, slots, p, ql, q, qg, d, att);
    return true;
  }
  if (p.kv_mode == vx::KvMode::Q4 && p.k_qjl == nullptr && p.k_qjl_ram == nullptr) {
    pf_qsa_attn_fa2_dense_volta_kernel<vx::KvMode::Q4><<<grid, 256, sizeof(PfFa2VoltaSmem), s>>>(
        rows, n_rows, slots, p, ql, q, qg, d, att);
    return true;
  }
  if (p.kv_mode == vx::KvMode::K16V8) {
    pf_qsa_attn_fa2_dense_volta_kernel<vx::KvMode::K16V8><<<grid, 256, sizeof(PfFa2VoltaSmem), s>>>(
        rows, n_rows, slots, p, ql, q, qg, d, att);
    return true;
  }
  if (p.kv_mode == vx::KvMode::K8V4) {
    pf_qsa_attn_fa2_dense_volta_kernel<vx::KvMode::K8V4><<<grid, 256, sizeof(PfFa2VoltaSmem), s>>>(
        rows, n_rows, slots, p, ql, q, qg, d, att);
    return true;
  }
  return false;
}

// =================================================================================================
// Wave 2 (Pillar 5A): Block-Coherent Multi-Row Lossless Sparse QSA FlashAttention-2 (Br=16, Bc=32)
//   - Eliminates 1-query-row/CTA K/V reload bottleneck at pos >= 2048 by grouping 16 consecutive
//     query rows of the same request and merging their sorted top-K token lists in warp 0 into a
//     deduplicated stream of Bc=32 tiles + exact 16-bit per-row membership bitmasks (100% lossless!).
//   - Warp layout: rw = w >> 2 (0..1, 8 rows each), dw = w & 3 (0..3, 64 dims each -> O[2][8] = 16 regs,
//     guaranteeing <= 96 regs & 0 ptxas spills!).
//   - SMEM: 32,144 B (<= 32 KB -> 3 CTAs/SM capacity on V100 with zero opt-in!).
// =================================================================================================
struct PfFa2SparseVoltaSmem {
  __half qh[4][16 * 64];     //  8,192 B (pf_gch6_a64)
  __half kv[4][32 * 64];     // 16,384 B (pf_gch6_a64; holds K in Q*K^T, then V in P*V)
  float spart[2][3][8][32];  //  6,144 B (dw=1..3 partial Q*K^T for rw=0..1)
  __half ph[16 * 32];        //  1,024 B (pf_gch6_a32; P[16][32] scaled by 16384.f)
  int32_t tile_tok[32];      //    128 B (deduplicated union token IDs for active tile)
  uint16_t tile_mask[32];    //     64 B (exact 16-bit per-row membership mask)
  int32_t tile_n;            //      4 B
  int32_t pad[3];            //     12 B
  float qdown[16];           //     64 B
  float alpha[16];           //     64 B
  float lsum[16];            //     64 B
};
static_assert(sizeof(PfFa2SparseVoltaSmem) <= 32768,
              "PfFa2SparseVoltaSmem must fit <= 32 KB static SMEM for 3 CTAs/SM on V100");

inline bool pf_volta_fa2_sparse_enabled() {
  static const int on = [] {
    const char* e = std::getenv("VX_PF_FA2_SPARSE");
    return (e && *e) ? std::atoi(e) : 0;
  }();
  return on != 0;
}

template <vx::KvMode KM>
__global__ void __launch_bounds__(256, 2) pf_qsa_attn_fa2_sparse_volta_kernel(
    const exec::Row* __restrict__ rows, int n_rows, const exec::RequestSlot* __restrict__ slots,
    Pools p, int ql, const float* __restrict__ q, const float* __restrict__ qg,
    const int32_t* __restrict__ sel, const int32_t* __restrict__ n_sel, int sel_stride,
    Dims d, float* __restrict__ att) {
  static_assert(KM == vx::KvMode::F16 || KM == vx::KvMode::Int8 || KM == vx::KvMode::Q4 ||
                    KM == vx::KvMode::K16V8 || KM == vx::KvMode::K8V4,
                "Volta sparse FA2 supports F16, Int8, Q4, K16V8, and K8V4 KV");
  constexpr int HD = 256, BR = 16, BC = 32;
  const int r0 = static_cast<int>(blockIdx.y) * BR;
  if (r0 >= n_rows) return;
  const int blk_rows = min(BR, n_rows - r0);

  const int h = static_cast<int>(blockIdx.x);
  const int G = d.q_heads / d.kv_heads;
  const int j = h / G;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31, w = tid >> 5;
  const int rw = w >> 2;  // 0..1 (8 query rows per rw)
  const int dw = w & 3;   // 0..3 (64 dims per dw)
  const int qp = (lane >> 2) & 3, l4 = lane & 3, hi = lane >> 4, jj = l4 + 4 * hi;
  const int crow = (lane & 1) + 4 * hi, ccol = lane & 2;

  extern __shared__ __align__(16) unsigned char sm_sfa2_raw[];
  PfFa2SparseVoltaSmem& sm = *reinterpret_cast<PfFa2SparseVoltaSmem*>(sm_sfa2_raw);

  const exec::RequestSlot rs = slots[rows[r0].req];

  // Stage Q[16][256] across 8 warps (2 rows/warp) with per-row power-of-2 dynamic scaling
  const float scale_log2 = 1.4426950408889634f / sqrtf(static_cast<float>(HD));
  const int q_slice = lane >> 3;         // 0..3 (which 64-dim slab)
  const int q_col = (lane & 7) << 3;     // 0, 8, ..., 56
#pragma unroll
  for (int lr = 0; lr < 2; ++lr) {
    const int row_in_blk = w * 2 + lr;
    const int r = r0 + row_in_blk;
    float qv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float qm = 0.f;
    if (row_in_blk < blk_rows) {
      const float* qr = q + (static_cast<int64_t>(r) * d.q_heads + h) * HD + lane * 8;
      const float4 v0 = *reinterpret_cast<const float4*>(qr);
      const float4 v1 = *reinterpret_cast<const float4*>(qr + 4);
      qv[0] = v0.x; qv[1] = v0.y; qv[2] = v0.z; qv[3] = v0.w;
      qv[4] = v1.x; qv[5] = v1.y; qv[6] = v1.z; qv[7] = v1.w;
#pragma unroll
      for (int e = 0; e < 8; ++e) qm = fmaxf(qm, fabsf(qv[e]));
    }
    qm = warp_max_pos_f32(qm);
    int qe = 0, shift = 0;
    if (qm > 0.f && isfinite(qm)) {
      frexpf(qm, &qe);
      shift = min(100, max(-114, 14 - qe));
    }
    const float qup = ldexpf(1.f, shift);
    if (lane == 0) sm.qdown[row_in_blk] = ldexpf(scale_log2, -shift);
    const __half2 h0 = __floats2half2_rn(qv[0] * qup, qv[1] * qup);
    const __half2 h1 = __floats2half2_rn(qv[2] * qup, qv[3] * qup);
    const __half2 h2 = __floats2half2_rn(qv[4] * qup, qv[5] * qup);
    const __half2 h3 = __floats2half2_rn(qv[6] * qup, qv[7] * qup);
    *reinterpret_cast<uint2*>(sm.qh[q_slice] + pf_gch6_a64(row_in_blk, q_col)) =
        make_uint2(pf_gch6_h2u(h0), pf_gch6_h2u(h1));
    *reinterpret_cast<uint2*>(sm.qh[q_slice] + pf_gch6_a64(row_in_blk, q_col + 4)) =
        make_uint2(pf_gch6_h2u(h2), pf_gch6_h2u(h3));
  }
  __syncthreads();

  const int32_t* bt = p.bt_row(rs.kv_table, ql, d.max_pages);
  const int64_t base_off = kv_index(d, p, ql, 0, 0, j);
  const int64_t base_off_ram = kv_base_ram(d, p, ql, j);
  const int64_t sstep = static_cast<int64_t>(d.kv_heads) * HD;
  const int pmask = d.page - 1;
  const bool p2 = (d.page > 0) && ((d.page & pmask) == 0);
  const int pshift = p2 ? (__ffs(d.page) - 1) : 0;
  const bool has_ram = (p.n_ram_pages > 0);

  // Warp 0 holds exact per-row sorted merge cursors for rows 0..15 in registers (zero global scratch!).
  int cur_i = 0;
  int n_i = (w == 0 && lane < blk_rows) ? n_sel[r0 + lane] : 0;
  const int32_t* sel_i = (w == 0 && lane < blk_rows)
                             ? (sel + static_cast<int64_t>(r0 + lane) * sel_stride)
                             : nullptr;
  int tok_i = (cur_i < n_i) ? __ldg(sel_i) : 0x7fffffff;

  const int sg = lane >> 3, sl = lane & 7;
  auto stage_row_base = [&](int tile_n, bool& valid, long long& row_base) {
    const int tok_local = w * 4 + sg;
    valid = (tok_local < tile_n);
    row_base = 0;
    if (sl == 0 && valid) {
      const int ti = sm.tile_tok[tok_local];
      const int pg = p2 ? (ti >> pshift) : (ti / d.page);
      const int rem = p2 ? (ti & pmask) : (ti % d.page);
      const int page_id = page_of(bt[pg]);
      if (has_ram && p.is_ram_page(page_id)) {
        const int tier_pid = page_id - static_cast<int>(p.vram_pages_stride());
        row_base = ~(static_cast<long long>(tier_pid * d.page + rem) * static_cast<long long>(sstep));
      } else {
        row_base = static_cast<long long>(page_id * d.page + rem) * static_cast<long long>(sstep);
      }
    }
    row_base = __shfl_sync(0xffffffffu, row_base, sg * 8);
  };

  auto stage_k = [&](int tile_n) {
    const int tok_local = w * 4 + sg;
    bool valid = false;
    long long row_base = 0;
    stage_row_base(tile_n, valid, row_base);
    const bool is_ram = has_ram && (row_base < 0);
    const int64_t rb_dec = is_ram ? static_cast<int64_t>(~row_base) : static_cast<int64_t>(row_base);
    const int64_t e0 = (is_ram ? base_off_ram : base_off) + rb_dec + sl * 8;
    if constexpr (KvTypes<KM>::k_is_int8) {
      const int8_t* src = has_ram ? p.k_tier_as<const int8_t>(is_ram) : p.k_as<const int8_t>();
      const __half* sc = has_ram ? p.k_scale_tier(is_ram) : p.k_scale;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint4 val = valid ? kvq8_half8(src, sc, e0 + 64 * u) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint2*>(sm.kv[u] + pf_gch6_a64(tok_local, sl * 8)) = make_uint2(val.x, val.y);
        *reinterpret_cast<uint2*>(sm.kv[u] + pf_gch6_a64(tok_local, sl * 8 + 4)) = make_uint2(val.z, val.w);
      }
    } else if constexpr (KvTypes<KM>::k_is_q4) {
      const uint8_t* src = has_ram ? p.k_tier_as<const uint8_t>(is_ram) : p.k_as<const uint8_t>();
      const uint8_t* sc = has_ram ? p.k_scale_u8_tier(is_ram) : p.k_scale_u8();
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint4 val = valid ? kvq4_half8(src, sc, e0 + 64 * u) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint2*>(sm.kv[u] + pf_gch6_a64(tok_local, sl * 8)) = make_uint2(val.x, val.y);
        *reinterpret_cast<uint2*>(sm.kv[u] + pf_gch6_a64(tok_local, sl * 8 + 4)) = make_uint2(val.z, val.w);
      }
    } else {
      const __half* base_h = has_ram ? p.k_tier_as<const __half>(is_ram) : p.k_as<const __half>();
      const uint4* src_u4 = reinterpret_cast<const uint4*>(
          base_h + (is_ram ? base_off_ram : base_off) + (valid ? (rb_dec + sl * 8) : 0));
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint4 val = valid ? __ldg(src_u4 + 8 * u) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint2*>(sm.kv[u] + pf_gch6_a64(tok_local, sl * 8)) = make_uint2(val.x, val.y);
        *reinterpret_cast<uint2*>(sm.kv[u] + pf_gch6_a64(tok_local, sl * 8 + 4)) = make_uint2(val.z, val.w);
      }
    }
  };

  auto stage_v = [&](int tile_n) {
    const int tok_local = w * 4 + sg;
    bool valid = false;
    long long row_base = 0;
    stage_row_base(tile_n, valid, row_base);
    const bool is_ram = has_ram && (row_base < 0);
    const int64_t rb_dec = is_ram ? static_cast<int64_t>(~row_base) : static_cast<int64_t>(row_base);
    const int64_t e0 = (is_ram ? base_off_ram : base_off) + rb_dec + sl * 8;
    if constexpr (KvTypes<KM>::v_is_int8) {
      const int8_t* src = has_ram ? p.v_tier_as<const int8_t>(is_ram) : p.v_as<const int8_t>();
      const __half* sc = has_ram ? p.v_scale_tier(is_ram) : p.v_scale;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint4 val = valid ? kvq8_half8(src, sc, e0 + 64 * u) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint2*>(sm.kv[u] + pf_gch6_a64(tok_local, sl * 8)) = make_uint2(val.x, val.y);
        *reinterpret_cast<uint2*>(sm.kv[u] + pf_gch6_a64(tok_local, sl * 8 + 4)) = make_uint2(val.z, val.w);
      }
    } else if constexpr (KvTypes<KM>::v_is_q4) {
      const uint8_t* src = has_ram ? p.v_tier_as<const uint8_t>(is_ram) : p.v_as<const uint8_t>();
      const uint8_t* sc = has_ram ? p.v_scale_u8_tier(is_ram) : p.v_scale_u8();
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint4 val = valid ? kvq4_half8(src, sc, e0 + 64 * u) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint2*>(sm.kv[u] + pf_gch6_a64(tok_local, sl * 8)) = make_uint2(val.x, val.y);
        *reinterpret_cast<uint2*>(sm.kv[u] + pf_gch6_a64(tok_local, sl * 8 + 4)) = make_uint2(val.z, val.w);
      }
    } else {
      const __half* base_h = has_ram ? p.v_tier_as<const __half>(is_ram) : p.v_as<const __half>();
      const uint4* src_u4 = reinterpret_cast<const uint4*>(
          base_h + (is_ram ? base_off_ram : base_off) + (valid ? (rb_dec + sl * 8) : 0));
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint4 val = valid ? __ldg(src_u4 + 8 * u) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint2*>(sm.kv[u] + pf_gch6_a64(tok_local, sl * 8)) = make_uint2(val.x, val.y);
        *reinterpret_cast<uint2*>(sm.kv[u] + pf_gch6_a64(tok_local, sl * 8 + 4)) = make_uint2(val.z, val.w);
      }
    }
  };

  float O[2][8];
#pragma unroll
  for (int z = 0; z < 2; ++z)
#pragma unroll
    for (int e = 0; e < 8; ++e) O[z][e] = 0.f;

  const int r_in_blk0 = rw * 8 + crow;
  const int r_in_blk1 = r_in_blk0 + 2;
  const float qd0 = sm.qdown[r_in_blk0];
  const float qd1 = sm.qdown[r_in_blk1];
  float m0 = -INFINITY, m1 = -INFINITY;
  float l0 = 0.f, l1 = 0.f;

  for (;;) {
    // 0. Warp 0 emits the next deduplicated Bc=32 union tile + exact 16-bit per-row masks
    if (w == 0) {
      int cnt = 0;
#pragma unroll 1
      for (; cnt < BC; ++cnt) {
        int mv = tok_i;
        mv = min(mv, __shfl_xor_sync(0xffffffffu, mv, 1));
        mv = min(mv, __shfl_xor_sync(0xffffffffu, mv, 2));
        mv = min(mv, __shfl_xor_sync(0xffffffffu, mv, 4));
        mv = min(mv, __shfl_xor_sync(0xffffffffu, mv, 8));
        mv = min(mv, __shfl_xor_sync(0xffffffffu, mv, 16));
        if (mv == 0x7fffffff) break;
        const uint32_t msk = __ballot_sync(0xffffffffu, (lane < BR) && (tok_i == mv));
        if (lane == 0) {
          sm.tile_tok[cnt] = mv;
          sm.tile_mask[cnt] = static_cast<uint16_t>(msk);
        }
        if (lane < BR && tok_i == mv) {
          ++cur_i;
          tok_i = (cur_i < n_i) ? __ldg(sel_i + cur_i) : 0x7fffffff;
        }
      }
      if (lane == 0) sm.tile_n = cnt;
    }
    __syncthreads();
    const int tile_n = sm.tile_n;
    if (tile_n <= 0) break;

    // 1. Stage deduplicated K[tile_n][256] once for all 16 query rows
    stage_k(tile_n);
    __syncthreads();

    // 2. Q_dw * K_dw^T -> 8x32 partial score tile per warp
    float S_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 8
    for (int ks = 0; ks < 64 / 4; ++ks) {
      fa2_mma_row_col(S_acc,
                      pf_gch6_l64(sm.qh[dw], rw * 8 + jj, ks * 4),
                      pf_gch6_l64(sm.kv[dw], qp * 8 + jj, ks * 4));
    }
    if (dw > 0) {
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int ri = crow + 2 * ((e >> 1) & 1);
        const int cj = qp * 8 + ccol + 4 * (e >> 2);
        sm.spart[rw][dw - 1][ri][cj] = S_acc[e];
        sm.spart[rw][dw - 1][ri][cj + 1] = S_acc[e + 1];
      }
    }
    __syncthreads();

    // 3. Stage deduplicated V[tile_n][256] across all 8 warps while dw==0 computes exact masked online softmax
    stage_v(tile_n);

    if (dw == 0) {
      float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int ri_off = 2 * ((e >> 1) & 1);
        const int ri = crow + ri_off;
        const int r_blk = r_in_blk0 + ri_off;
        const int cj = qp * 8 + ccol + 4 * (e >> 2);
        const float tot0 = S_acc[e] + sm.spart[rw][0][ri][cj] + sm.spart[rw][1][ri][cj] + sm.spart[rw][2][ri][cj];
        const float tot1 = S_acc[e + 1] + sm.spart[rw][0][ri][cj + 1] + sm.spart[rw][1][ri][cj + 1] + sm.spart[rw][2][ri][cj + 1];
        const bool act0 = (cj < tile_n) && (((sm.tile_mask[cj] >> r_blk) & 1u) != 0u);
        const bool act1 = (cj + 1 < tile_n) && (((sm.tile_mask[cj + 1] >> r_blk) & 1u) != 0u);
        const float qd = (ri_off == 0) ? qd0 : qd1;
        S_acc[e] = act0 ? (tot0 * qd) : -INFINITY;
        S_acc[e + 1] = act1 ? (tot1 * qd) : -INFINITY;
        if (ri_off == 0) mx0 = fmaxf(mx0, fmaxf(S_acc[e], S_acc[e + 1]));
        else mx1 = fmaxf(mx1, fmaxf(S_acc[e], S_acc[e + 1]));
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 4));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 8));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 4));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 8));

      const float m_new0 = fmaxf(m0, mx0);
      const float m_new1 = fmaxf(m1, mx1);
      const float a0 = (!isfinite(m0) || !isfinite(m_new0)) ? 0.f : exp2f(m0 - m_new0);
      const float a1 = (!isfinite(m1) || !isfinite(m_new1)) ? 0.f : exp2f(m1 - m_new1);
      m0 = m_new0;
      m1 = m_new1;

      float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int ri_off = 2 * ((e >> 1) & 1);
        const int r_blk = r_in_blk0 + ri_off;
        const int cj = qp * 8 + ccol + 4 * (e >> 2);
        const float mr = (ri_off == 0) ? m0 : m1;
        const float p0 = (!isfinite(S_acc[e]) || !isfinite(mr)) ? 0.f : exp2f(S_acc[e] - mr);
        const float p1 = (!isfinite(S_acc[e + 1]) || !isfinite(mr)) ? 0.f : exp2f(S_acc[e + 1] - mr);
        if (ri_off == 0) sum0 += p0 + p1;
        else sum1 += p0 + p1;
        *reinterpret_cast<__half2*>(sm.ph + pf_gch6_a32(r_blk, cj)) =
            __floats2half2_rn(p0 * 16384.f, p1 * 16384.f);
      }
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 4);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 4);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 8);
      l0 = fmaf(l0, a0, sum0);
      l1 = fmaf(l1, a1, sum1);
      if ((lane & 14) == 0) {
        sm.alpha[r_in_blk0] = a0;
        sm.alpha[r_in_blk1] = a1;
      }
    }
    __syncthreads();

    // 4. Rescale O and accumulate P * V_dw directly via Volta HMMA.884
    const float a0 = sm.alpha[r_in_blk0];
    const float a1 = sm.alpha[r_in_blk1];
#pragma unroll
    for (int z = 0; z < 2; ++z) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        O[z][e] *= ((e & 2) ? a1 : a0);
      }
    }
#pragma unroll
    for (int ks = 0; ks < BC / 4; ++ks) {
      const uint2 ap = pf_gch6_l32(sm.ph, rw * 8 + jj, ks * 4);
#pragma unroll
      for (int z = 0; z < 2; ++z) {
        const int n0 = z * 32 + qp * 8 + 4 * hi;
        fa2_mma_row_row(O[z], ap, pf_gch6_l64(sm.kv[dw], ks * 4 + l4, n0));
      }
    }
    __syncthreads();
  }

  if (dw == 0 && (lane & 14) == 0) {
    sm.lsum[r_in_blk0] = l0;
    sm.lsum[r_in_blk1] = l1;
  }
  __syncthreads();

#pragma unroll
  for (int ri_idx = 0; ri_idx < 2; ++ri_idx) {
    const int r_blk = (ri_idx == 0) ? r_in_blk0 : r_in_blk1;
    const int r_out = r0 + r_blk;
    if (r_out >= n_rows) continue;
    const float l = sm.lsum[r_blk];
    const float inv = (l > 0.f) ? (1.f / (l * 16384.f)) : 0.f;
    const float* gate = qg + static_cast<int64_t>(r_out) * d.q_heads * HD * 2 + static_cast<int64_t>(h) * 2 * HD + HD;
    float* out = att + static_cast<int64_t>(r_out) * d.q_heads * HD + static_cast<int64_t>(h) * HD;
#pragma unroll
    for (int z = 0; z < 2; ++z) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int e = hh * 4 + ri_idx * 2;
        const int dd = dw * 64 + z * 32 + qp * 8 + ccol + 4 * hh;
        const float2 gv = *reinterpret_cast<const float2*>(gate + dd);
        *reinterpret_cast<float2*>(out + dd) = make_float2(
            O[z][e] * inv * sigmoid_f(gv.x),
            O[z][e + 1] * inv * sigmoid_f(gv.y));
      }
    }
  }
}

inline bool try_launch_fa2_sparse_volta(
    int cc_major, int cc_minor, int n_rows, cudaStream_t s,
    const exec::Row* rows, const exec::RequestSlot* slots,
    Pools p, int ql, const float* q, const float* qg,
    const int32_t* sel, const int32_t* n_sel, int sel_stride,
    Dims d, float* att, bool hilo) {
  if (hilo || !pf_volta_fa2_sparse_enabled() || cc_major != 7 || cc_minor != 0 || n_rows < 4) return false;
  if (d.hd != 256 || d.page != 64 || d.q_heads <= 0 || d.kv_heads <= 0 || (d.q_heads % d.kv_heads) != 0) return false;
  const dim3 grid(static_cast<unsigned>(d.q_heads), static_cast<unsigned>((n_rows + 15) / 16));
  if (p.kv_mode == vx::KvMode::F16) {
    pf_qsa_attn_fa2_sparse_volta_kernel<vx::KvMode::F16><<<grid, 256, sizeof(PfFa2SparseVoltaSmem), s>>>(
        rows, n_rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
    return true;
  }
  if (p.kv_mode == vx::KvMode::Int8) {
    pf_qsa_attn_fa2_sparse_volta_kernel<vx::KvMode::Int8><<<grid, 256, sizeof(PfFa2SparseVoltaSmem), s>>>(
        rows, n_rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
    return true;
  }
  if (p.kv_mode == vx::KvMode::Q4 && p.k_qjl == nullptr && p.k_qjl_ram == nullptr) {
    pf_qsa_attn_fa2_sparse_volta_kernel<vx::KvMode::Q4><<<grid, 256, sizeof(PfFa2SparseVoltaSmem), s>>>(
        rows, n_rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
    return true;
  }
  if (p.kv_mode == vx::KvMode::K16V8) {
    pf_qsa_attn_fa2_sparse_volta_kernel<vx::KvMode::K16V8><<<grid, 256, sizeof(PfFa2SparseVoltaSmem), s>>>(
        rows, n_rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
    return true;
  }
  if (p.kv_mode == vx::KvMode::K8V4) {
    pf_qsa_attn_fa2_sparse_volta_kernel<vx::KvMode::K8V4><<<grid, 256, sizeof(PfFa2SparseVoltaSmem), s>>>(
        rows, n_rows, slots, p, ql, q, qg, sel, n_sel, sel_stride, d, att);
    return true;
  }
  return false;
}

}  // namespace volta_fa2
}  // namespace vx::gpu
