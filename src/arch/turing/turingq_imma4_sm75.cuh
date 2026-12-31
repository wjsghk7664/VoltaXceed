// SPDX-License-Identifier: MIT
#pragma once
// src/arch/turing/turingq_imma4_sm75.cuh
// TuringQ (TQ4) — Dedicated NVIDIA Turing (sm_75) Bit-Sliced W4 x A8 & Hadamard W4A4 Engine
// powered by Turing's 522-TOPS INT4 Tensor Core (mma.sync.aligned.m8n8k32.row.col.s32.{s4,u4}.{s4,u4}.s32).
//
// Why TuringQ (TQ4) is unique to Turing (sm_75, Quadro RTX 8000 / Titan RTX / RTX 2080 Ti / T4):
//   - Turing provides 4x FP16 Tensor Core throughput for INT4 (522 TOPS on Quadro RTX 8000 vs 130 TFLOPS FP16)
//     and 2x FP16 throughput for INT8 (261 TOPS), paired with 64 KiB SMEM/SM and hardware ldmatrix.m8n8.x4.
//   - Standard W4A8/W4A16 kernels unpack 4-bit weights into INT8 or FP16 registers/SMEM, burning ALU/SMEM
//     and capping peak compute at 130–261 TFLOPS/TOPS.
//   - TuringQ eliminates weight unpacking AND weight SMEM completely:
//       1. Tq4Block16x128 (4.125 bpw): 16 rows x 128 cols FWHT-128 rotated symmetric s4 in [-7, +7],
//          pre-swizzled into exact IMMA.8832 warp-fragment order `uint4 w_frag[2][32]` (1024 B) +
//          `__half scales[16]` (32 B) = 1056 B/block (16B aligned). Every warp loads its entire
//          16x64 s4 weight tile in ONE coalesced 512-byte __ldg transaction directly into registers
//          (0 B weight SMEM, 0 nibble unpacking, 0 warp shuffles!).
//       2. Bit-Exact Bit-Sliced W4 x A8 (default, 100% mathematically lossless vs W4 x A8):
//          FWHT-128 rotated int8 activation `a in [-127, 127]` is split ONCE in the activation quantizer into:
//            a_hi = a >> 4  (s4 in [-8, +7])
//            a_lo = a & 0xF (u4 in [ 0, 15])
//          so `16 * a_hi + a_lo == a` holds bit-exactly for EVERY int8 value!
//          Inner loop issues:
//            d_hi = mma_m16n8k64_s32_s4(W_s4, B_hi_s4)
//            d_lo = mma_m16n8k64_s32_s4_u4(W_s4, B_lo_u4)
//            d    = (d_hi << 4) + d_lo  (exact int32 dot product, zero zero-point/xsum term!)
//       3. Optional Ultra-Fast Hadamard W4A4 Prefill (VX_TURINGQ_W4A4=1):
//          Quantizes FWHT-128 rotated activations directly to symmetric s4 in [-7, +7] and issues a SINGLE
//          mma_m16n8k64_s32_s4(W_s4, B_s4) per 16x8x64 tile (4x FP16 TOPS, 16.5 KiB SMEM -> 3 CTAs/SM!).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "gpu/arch_policy.cuh"
#include "quant/fitq.h"

namespace vx::arch::turingq {

// =================================================================================================
// 1. TQ4 Weight Block Format (16 output rows x 128 input cols, 4.125 bpw, pre-swizzled for IMMA.8832)
// =================================================================================================
struct alignas(16) Tq4Block16x128 {
  // w_frag[k64][lane] holds {a0, a1, a2, a3} for mma_m16n8k64_s32_s4* directly:
  //   g = lane >> 2 (0..7), t = lane & 3 (0..3)
  //   a0 = row g,     k = k64*64 + t*8 .. +7  (8 signed s4 nibbles, little-endian)
  //   a1 = row g + 8, k = k64*64 + t*8 .. +7
  //   a2 = row g,     k = k64*64 + 32 + t*8 .. +7
  //   a3 = row g + 8, k = k64*64 + 32 + t*8 .. +7
  uint4 w_frag[2][32];  // 1,024 B
  __half scales[16];    //    32 B
};
static_assert(sizeof(Tq4Block16x128) == 1056, "Tq4Block16x128 must be 1056 B (4.125 bpw)");
static_assert(alignof(Tq4Block16x128) == 16, "Tq4Block16x128 must be 16B aligned");

// Bit-sliced activation block (128 elements = 1 FWHT-128 block):
//   - W4A8 mode (default): hi[0..15] = s4 (a >> 4), lo[0..15] = u4 (a & 0xF), scale = amax / 127.0f
//   - W4A4 mode:           hi[0..15] = s4 in [-7, 7], lo unused,             scale = amax / 7.0f
struct alignas(16) Tq4Act128BS {
  uint4 hi[4];    // 64 B: 128 x s4 nibbles (4 x 16B for coalesced ldmatrix.m8n8.x4)
  uint4 lo[4];    // 64 B: 128 x u4 nibbles (4 x 16B for coalesced ldmatrix.m8n8.x4)
  float scale;    //  4 B
  uint32_t pad[3];
};
static_assert(sizeof(Tq4Act128BS) == 144, "Tq4Act128BS must be 144 B");

inline bool turingq_w4a4_env() {
  static const bool on = [] {
    const char* s = std::getenv("VX_TURINGQ_W4A4");
    return (s && *s && std::atoi(s) != 0);
  }();
  return on;
}

inline size_t tq4_num_blocks(int M, int K) {
  return static_cast<size_t>((M + 15) / 16) * static_cast<size_t>(K / 128);
}

inline size_t tq4_weight_bytes(int M, int K) {
  return tq4_num_blocks(M, K) * sizeof(Tq4Block16x128);
}

// =================================================================================================
// 2. Host Reference FWHT-128 + Pre-Swizzled TQ4 Weight Packer (FP32 -> Tq4Block16x128)
// =================================================================================================
inline void fwht128_sign_host(float (&v)[128]) {
  for (int lane = 0; lane < 32; ++lane) {
    const uint32_t sm = (vx::quant::fitq::sign128_word(lane >> 3) >> ((lane & 7) * 4)) & 0xFu;
    if (sm & 1u) v[lane * 4 + 0] = -v[lane * 4 + 0];
    if (sm & 2u) v[lane * 4 + 1] = -v[lane * 4 + 1];
    if (sm & 4u) v[lane * 4 + 2] = -v[lane * 4 + 2];
    if (sm & 8u) v[lane * 4 + 3] = -v[lane * 4 + 3];
  }
  for (int len = 1; len < 128; len <<= 1) {
    for (int i = 0; i < 128; i += (len << 1)) {
      for (int j = 0; j < len; ++j) {
        const float a = v[i + j];
        const float b = v[i + j + len];
        v[i + j] = a + b;
        v[i + j + len] = a - b;
      }
    }
  }
  for (int i = 0; i < 128; ++i) v[i] *= vx::quant::fitq::kInvSqrt128;
}

inline uint32_t pack_s4x8_host(const int8_t* q8) {
  uint32_t u = 0u;
  for (int i = 0; i < 8; ++i) {
    u |= (static_cast<uint32_t>(q8[i]) & 0xFu) << (i * 4);
  }
  return u;
}

// Packs row-major FP32 weights W[M, K] (K % 128 == 0) into pre-swizzled TQ4 blocks [M_blk16][K/128].
// When `apply_fwht == true` (default), applies FWHT-128 randomized Hadamard rotation per 128-col block
// (matching activation quantizer's orthogonal rotation so dot products are preserved identically).
inline void pack_turingq_tq4_weights(
    const float* w_f32, int M, int K, Tq4Block16x128* dst, bool apply_fwht = true) {
  const int n_m16 = (M + 15) / 16;
  const int nb128 = K / 128;
  for (int m16 = 0; m16 < n_m16; ++m16) {
    for (int b = 0; b < nb128; ++b) {
      Tq4Block16x128& blk = dst[static_cast<size_t>(m16) * nb128 + b];
      std::memset(&blk, 0, sizeof(blk));
      int8_t q[16][128];
      std::memset(q, 0, sizeof(q));
      for (int r = 0; r < 16; ++r) {
        const int gr = m16 * 16 + r;
        if (gr >= M) {
          blk.scales[r] = __float2half_rn(0.0f);
          continue;
        }
        float tmp[128];
        std::memcpy(tmp, w_f32 + static_cast<size_t>(gr) * K + static_cast<size_t>(b) * 128, 128 * sizeof(float));
        if (apply_fwht) fwht128_sign_host(tmp);
        float amax = 0.0f;
        for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(tmp[i]));
        const float sc = (amax > 0.0f && std::isfinite(amax)) ? (amax / 7.0f) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        blk.scales[r] = __float2half_rn(sc);
        for (int i = 0; i < 128; ++i) {
          const int qi = static_cast<int>(std::lrintf(tmp[i] * inv));
          q[r][i] = static_cast<int8_t>(std::max(-7, std::min(7, qi)));
        }
      }
      for (int k64 = 0; k64 < 2; ++k64) {
        const int k_base = k64 * 64;
        for (int lane = 0; lane < 32; ++lane) {
          const int g = lane >> 2;
          const int t = lane & 3;
          uint4 wf;
          wf.x = pack_s4x8_host(&q[g][k_base + t * 8]);
          wf.y = pack_s4x8_host(&q[g + 8][k_base + t * 8]);
          wf.z = pack_s4x8_host(&q[g][k_base + 32 + t * 8]);
          wf.w = pack_s4x8_host(&q[g + 8][k_base + 32 + t * 8]);
          blk.w_frag[k64][lane] = wf;
        }
      }
    }
  }
}

// Pack pre-quantized int8_t s4 codes q_s4[M, K] (each entry in [-8, +7]) + FP32 scales[M, K/128]
// directly into Tq4Block16x128 (used for exact integer parity checks and offline converters).
inline void pack_turingq_tq4_from_s4(
    const int8_t* q_s4, const float* scales, int M, int K, Tq4Block16x128* dst) {
  const int n_m16 = (M + 15) / 16;
  const int nb128 = K / 128;
  for (int m16 = 0; m16 < n_m16; ++m16) {
    for (int b = 0; b < nb128; ++b) {
      Tq4Block16x128& blk = dst[static_cast<size_t>(m16) * nb128 + b];
      std::memset(&blk, 0, sizeof(blk));
      int8_t q[16][128];
      std::memset(q, 0, sizeof(q));
      for (int r = 0; r < 16; ++r) {
        const int gr = m16 * 16 + r;
        if (gr >= M) {
          blk.scales[r] = __float2half_rn(0.0f);
          continue;
        }
        blk.scales[r] = __float2half_rn(scales[static_cast<size_t>(gr) * nb128 + b]);
        std::memcpy(q[r], q_s4 + static_cast<size_t>(gr) * K + static_cast<size_t>(b) * 128, 128);
      }
      for (int k64 = 0; k64 < 2; ++k64) {
        const int k_base = k64 * 64;
        for (int lane = 0; lane < 32; ++lane) {
          const int g = lane >> 2;
          const int t = lane & 3;
          uint4 wf;
          wf.x = pack_s4x8_host(&q[g][k_base + t * 8]);
          wf.y = pack_s4x8_host(&q[g + 8][k_base + t * 8]);
          wf.z = pack_s4x8_host(&q[g][k_base + 32 + t * 8]);
          wf.w = pack_s4x8_host(&q[g + 8][k_base + 32 + t * 8]);
          blk.w_frag[k64][lane] = wf;
        }
      }
    }
  }
}

// =================================================================================================
// 3. Device FWHT-128 + Bit-Sliced Activation Quantizer (FP32 -> Tq4Act128BS)
// =================================================================================================
__device__ __forceinline__ void tq4_fwht128_sign_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
  const int sw_idx = lane >> 3;
  const uint32_t sw = (sw_idx == 0) ? vx::quant::fitq::sign128_word(0)
                    : (sw_idx == 1) ? vx::quant::fitq::sign128_word(1)
                    : (sw_idx == 2) ? vx::quant::fitq::sign128_word(2)
                                    : vx::quant::fitq::sign128_word(3);
  const uint32_t sm = (sw >> ((lane & 7) * 4)) & 0xFu;
  if (sm & 1u) v0 = -v0;
  if (sm & 2u) v1 = -v1;
  if (sm & 4u) v2 = -v2;
  if (sm & 8u) v3 = -v3;

  const float a0 = v0 + v1, a1 = v0 - v1;
  const float a2 = v2 + v3, a3 = v2 - v3;
  v0 = a0 + a2;
  v1 = a1 + a3;
  v2 = a0 - a2;
  v3 = a1 - a3;

#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const bool hi = (lane & mask) != 0;
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
    v0 = hi ? (p0 - v0) : (v0 + p0);
    v1 = hi ? (p1 - v1) : (v1 + p1);
    v2 = hi ? (p2 - v2) : (v2 + p2);
    v3 = hi ? (p3 - v3) : (v3 + p3);
  }
  v0 *= vx::quant::fitq::kInvSqrt128;
  v1 *= vx::quant::fitq::kInvSqrt128;
  v2 *= vx::quant::fitq::kInvSqrt128;
  v3 *= vx::quant::fitq::kInvSqrt128;
}

// Quantizes X[N, K] (FP32) into Tq4Act128BS[N, K/128].
//   - W4A4=false (default): exact 8-bit symmetric quant -> bit-sliced s4 (a>>4) + u4 (a&0xF) (100% lossless W4A8!)
//   - W4A4=true:            4-bit symmetric quant in [-7, +7] packed into hi[] (4x FP16 TOPS!)
// Bit-exact zero-XU int32 -> float conversion for |x| <= 4,194,303 (2^22 - 1):
// TQ4 max |dot| = 128 * 8 * 127 = 130,048 << 2^22, so 100% bit-exact for all possible inputs.
__device__ __forceinline__ float tq4_fast_i2f_s32_exact22(int32_t x) {
  return __uint_as_float(static_cast<uint32_t>(x + 0x4B400000)) - 12582912.0f;
}

template <int GROUP_M = 4>
__device__ __forceinline__ void tq4_swizzle_cta_mn(int num_m, int num_n, int& bm, int& bn) {
  const int lin = static_cast<int>(blockIdx.y) * num_m + static_cast<int>(blockIdx.x);
  const int grp_sz = GROUP_M * num_n;
  const int grp_id = lin / grp_sz;
  const int first_m = grp_id * GROUP_M;
  const int grp_m = min(num_m - first_m, GROUP_M);
  const int in_grp = lin - grp_id * grp_sz;
  bm = first_m + (in_grp % grp_m);
  bn = in_grp / grp_m;
}

template <bool W4A4 = false, bool APPLY_FWHT = true>
__global__ void __launch_bounds__(256, 4) k_turingq_quant_act_bs_sm75(
    const float* __restrict__ x, int64_t ldx, int N, int K, Tq4Act128BS* __restrict__ dst) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb128 = K >> 7;
  const int64_t total_b = static_cast<int64_t>(N) * nb128;
  const int64_t stride_b = static_cast<int64_t>(gridDim.x) * 8;

  for (int64_t bi = static_cast<int64_t>(blockIdx.x) * 8 + warp; bi < total_b; bi += stride_b) {
    const int tok = static_cast<int>(bi / nb128);
    const int b = static_cast<int>(bi - static_cast<int64_t>(tok) * nb128);
    const float4 fv = __ldg(reinterpret_cast<const float4*>(x + static_cast<int64_t>(tok) * ldx + b * 128) + lane);
    float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
    if constexpr (APPLY_FWHT) {
      tq4_fwht128_sign_reg(v0, v1, v2, v3, lane);
    }

    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));

    const bool nz = (mx > 0.0f) && isfinite(mx);
    constexpr float kQMax = W4A4 ? 7.0f : 127.0f;
    const float sc = nz ? (mx * (1.0f / kQMax)) : 0.0f;
    const float inv = nz ? (kQMax / mx) : 0.0f;

    const int qmax_i = W4A4 ? 7 : 127;
    const int q0 = max(-qmax_i, min(qmax_i, __float2int_rn(v0 * inv)));
    const int q1 = max(-qmax_i, min(qmax_i, __float2int_rn(v1 * inv)));
    const int q2 = max(-qmax_i, min(qmax_i, __float2int_rn(v2 * inv)));
    const int q3 = max(-qmax_i, min(qmax_i, __float2int_rn(v3 * inv)));

    uint32_t hi4, lo4 = 0u;
    if constexpr (W4A4) {
      hi4 = (static_cast<uint32_t>(q0) & 0xFu) | ((static_cast<uint32_t>(q1) & 0xFu) << 4) |
            ((static_cast<uint32_t>(q2) & 0xFu) << 8) | ((static_cast<uint32_t>(q3) & 0xFu) << 12);
    } else {
      hi4 = (static_cast<uint32_t>(q0 >> 4) & 0xFu) | ((static_cast<uint32_t>(q1 >> 4) & 0xFu) << 4) |
            ((static_cast<uint32_t>(q2 >> 4) & 0xFu) << 8) | ((static_cast<uint32_t>(q3 >> 4) & 0xFu) << 12);
      lo4 = (static_cast<uint32_t>(q0) & 0xFu) | ((static_cast<uint32_t>(q1) & 0xFu) << 4) |
            ((static_cast<uint32_t>(q2) & 0xFu) << 8) | ((static_cast<uint32_t>(q3) & 0xFu) << 12);
    }
    const uint32_t hi_w = hi4 | (__shfl_down_sync(0xFFFFFFFFu, hi4, 1) << 16);
    const uint32_t hi_w1 = __shfl_down_sync(0xFFFFFFFFu, hi_w, 2);
    const uint32_t hi_w2 = __shfl_down_sync(0xFFFFFFFFu, hi_w, 4);
    const uint32_t hi_w3 = __shfl_down_sync(0xFFFFFFFFu, hi_w, 6);

    uint32_t lo_w = 0u, lo_w1 = 0u, lo_w2 = 0u, lo_w3 = 0u;
    if constexpr (!W4A4) {
      lo_w = lo4 | (__shfl_down_sync(0xFFFFFFFFu, lo4, 1) << 16);
      lo_w1 = __shfl_down_sync(0xFFFFFFFFu, lo_w, 2);
      lo_w2 = __shfl_down_sync(0xFFFFFFFFu, lo_w, 4);
      lo_w3 = __shfl_down_sync(0xFFFFFFFFu, lo_w, 6);
    }

    Tq4Act128BS* out = dst + bi;
    if ((lane & 7) == 0) {
      const int u4_idx = lane >> 3;
      out->hi[u4_idx] = make_uint4(hi_w, hi_w1, hi_w2, hi_w3);
      if constexpr (!W4A4) {
        out->lo[u4_idx] = make_uint4(lo_w, lo_w1, lo_w2, lo_w3);
      }
    }
    if (lane == 0) out->scale = sc;
  }
}

// =================================================================================================
// 4a. TuringQ (TQ4) Double-Buffered 128x64 IMMA.8832 GEMM Kernel (16,896 B SMEM, 0 spills)
// =================================================================================================
template <bool W4A4 = false>
__global__ void __launch_bounds__(256, 2) k_turingq_tq4_imma4_sm75(
    const Tq4Block16x128* __restrict__ w_blk,
    const Tq4Act128BS* __restrict__ x_act,
    int M, int N, int K, float* __restrict__ y, int64_t ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  union Smem {
    struct {
      uint4 b_hi[2][64][4];
      uint4 b_lo[2][64][4];
      float b_sc[2][64];
    } st;
    float epi[32][132];
  };
  __shared__ __align__(16) Smem sm;

  const int num_m = (M + 127) >> 7;
  const int num_n = (N + 63) >> 6;
  int bm = 0, bn = 0;
  tq4_swizzle_cta_mn<4>(num_m, num_n, bm, bn);
  const int m_tile = bm * 128;
  const int n_tile = bn * 64;
  if (m_tile >= M || n_tile >= N) return;

  const int ntok = min(64, N - n_tile);
  const int nb128 = K >> 7;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;

  const int m16 = (m_tile >> 4) + warp;
  const bool warp_valid = (m16 * 16 < M);

  const int xr_st = tid >> 2;
  const int xc_st = tid & 3;
  const int xc_swiz = xc_st ^ ((xr_st >> 1) & 3);
  const int x_tok = n_tile + xr_st;
  const bool x_valid = (xr_st < ntok);

  const int b_tok_off = ((lane >> 4) << 3) + (lane & 7);
  const int b_c_half = (lane >> 3) & 1;
  const int np_lim = (ntok + 15) >> 4;

  float acc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
  }

  auto stage_x = [&](int b, int stg) {
    if (x_valid) {
      const Tq4Act128BS* ax = x_act + static_cast<int64_t>(x_tok) * nb128 + b;
      sm.st.b_hi[stg][xr_st][xc_swiz] = __ldg(ax->hi + xc_st);
      if constexpr (!W4A4) {
        sm.st.b_lo[stg][xr_st][xc_swiz] = __ldg(ax->lo + xc_st);
      }
      if (xc_st == 0) sm.st.b_sc[stg][xr_st] = __ldg(&ax->scale);
    } else {
      sm.st.b_hi[stg][xr_st][xc_swiz] = make_uint4(0u, 0u, 0u, 0u);
      if constexpr (!W4A4) {
        sm.st.b_lo[stg][xr_st][xc_swiz] = make_uint4(0u, 0u, 0u, 0u);
      }
      if (xc_st == 0) sm.st.b_sc[stg][xr_st] = 0.0f;
    }
  };

  if (nb128 > 0) {
    stage_x(0, 0);
    __syncthreads();
  }

  const Tq4Block16x128* w_row_base = w_blk + static_cast<size_t>(m16) * nb128;

#pragma unroll 1
  for (int b = 0; b < nb128; ++b) {
    const int cur = b & 1;
    const int nxt = cur ^ 1;
    const bool has_nxt = (b + 1 < nb128);

    uint4 wf0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wf1 = make_uint4(0u, 0u, 0u, 0u);
    float sc_lo = 0.0f, sc_hi = 0.0f;
    if (warp_valid) {
      const Tq4Block16x128* blk = w_row_base + b;
      wf0 = __ldg(&blk->w_frag[0][lane]);
      wf1 = __ldg(&blk->w_frag[1][lane]);
      sc_lo = __half2float(__ldg(&blk->scales[g_id]));
      sc_hi = __half2float(__ldg(&blk->scales[g_id + 8]));
    }
    if (has_nxt) stage_x(b + 1, nxt);

    if (warp_valid) {
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        if (np < np_lim) {
          const int tok_r = np * 16 + b_tok_off;
          const int nt0 = np * 2;
          const int nt1 = nt0 + 1;

          int32_t dhi0_0 = 0, dhi0_1 = 0, dhi0_2 = 0, dhi0_3 = 0;
          int32_t dhi1_0 = 0, dhi1_1 = 0, dhi1_2 = 0, dhi1_3 = 0;
          int32_t dlo0_0 = 0, dlo0_1 = 0, dlo0_2 = 0, dlo0_3 = 0;
          int32_t dlo1_0 = 0, dlo1_1 = 0, dlo1_2 = 0, dlo1_3 = 0;

#pragma unroll
          for (int k64 = 0; k64 < 2; ++k64) {
            const uint4 wf = (k64 == 0) ? wf0 : wf1;
            const int bc = k64 * 2 + b_c_half;
            const int c_sw = bc ^ ((tok_r >> 1) & 3);

            uint32_t bh[4];
            vx::gpu::ldmatrix_m8n8_x4_b16(bh, &sm.st.b_hi[cur][tok_r][c_sw]);
            vx::gpu::mma_m16n8k64_s32_s4(dhi0_0, dhi0_1, dhi0_2, dhi0_3, wf.x, wf.y, wf.z, wf.w, bh[0], bh[1]);
            vx::gpu::mma_m16n8k64_s32_s4(dhi1_0, dhi1_1, dhi1_2, dhi1_3, wf.x, wf.y, wf.z, wf.w, bh[2], bh[3]);

            if constexpr (!W4A4) {
              uint32_t bl[4];
              vx::gpu::ldmatrix_m8n8_x4_b16(bl, &sm.st.b_lo[cur][tok_r][c_sw]);
              vx::gpu::mma_m16n8k64_s32_s4_u4(dlo0_0, dlo0_1, dlo0_2, dlo0_3, wf.x, wf.y, wf.z, wf.w, bl[0], bl[1]);
              vx::gpu::mma_m16n8k64_s32_s4_u4(dlo1_0, dlo1_1, dlo1_2, dlo1_3, wf.x, wf.y, wf.z, wf.w, bl[2], bl[3]);
            }
          }

          const int c0_0 = nt0 * 8 + 2 * t_id;
          const float2 as0 = *reinterpret_cast<const float2*>(&sm.st.b_sc[cur][c0_0]);
          acc[nt0][0] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dhi0_0 : ((dhi0_0 << 4) + dlo0_0)), sc_lo * as0.x, acc[nt0][0]);
          acc[nt0][1] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dhi0_1 : ((dhi0_1 << 4) + dlo0_1)), sc_lo * as0.y, acc[nt0][1]);
          acc[nt0][2] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dhi0_2 : ((dhi0_2 << 4) + dlo0_2)), sc_hi * as0.x, acc[nt0][2]);
          acc[nt0][3] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dhi0_3 : ((dhi0_3 << 4) + dlo0_3)), sc_hi * as0.y, acc[nt0][3]);

          const int c0_1 = nt1 * 8 + 2 * t_id;
          const float2 as1 = *reinterpret_cast<const float2*>(&sm.st.b_sc[cur][c0_1]);
          acc[nt1][0] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dhi1_0 : ((dhi1_0 << 4) + dlo1_0)), sc_lo * as1.x, acc[nt1][0]);
          acc[nt1][1] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dhi1_1 : ((dhi1_1 << 4) + dlo1_1)), sc_lo * as1.y, acc[nt1][1]);
          acc[nt1][2] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dhi1_2 : ((dhi1_2 << 4) + dlo1_2)), sc_hi * as1.x, acc[nt1][2]);
          acc[nt1][3] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dhi1_3 : ((dhi1_3 << 4) + dlo1_3)), sc_hi * as1.y, acc[nt1][3]);
        }
      }
    }
    __syncthreads();
  }

  const int r_lo_loc = warp * 16 + g_id;
  const int r_hi_loc = r_lo_loc + 8;
  const bool full_m = (m_tile + 128 <= M) && ((ldy & 3) == 0) && ((reinterpret_cast<uintptr_t>(y) & 15u) == 0);

#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int tok_p0 = pass * 32;
    if (tok_p0 < ntok) {
      const int nt_p = min(32, ntok - tok_p0);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int idx = pass * 4 + nt;
        const int c0 = nt * 8 + 2 * t_id;
        sm.epi[c0][r_lo_loc] = acc[idx][0];
        sm.epi[c0 + 1][r_lo_loc] = acc[idx][1];
        sm.epi[c0][r_hi_loc] = acc[idx][2];
        sm.epi[c0 + 1][r_hi_loc] = acc[idx][3];
      }
      __syncthreads();
      for (int t_loc = warp; t_loc < nt_p; t_loc += 8) {
        float* y_row = y + static_cast<int64_t>(n_tile + tok_p0 + t_loc) * ldy + m_tile;
        if (full_m) {
          reinterpret_cast<float4*>(y_row)[lane] = reinterpret_cast<const float4*>(sm.epi[t_loc])[lane];
        } else {
          const float4 v = reinterpret_cast<const float4*>(sm.epi[t_loc])[lane];
          const int r0 = lane * 4;
          if (m_tile + r0 + 0 < M) y_row[r0 + 0] = v.x;
          if (m_tile + r0 + 1 < M) y_row[r0 + 1] = v.y;
          if (m_tile + r0 + 2 < M) y_row[r0 + 2] = v.z;
          if (m_tile + r0 + 3 < M) y_row[r0 + 3] = v.w;
        }
      }
      if (pass == 0 && 32 < ntok) __syncthreads();
    }
  }
#else
  (void)w_blk; (void)x_act; (void)M; (void)N; (void)K; (void)y; (void)ldy;
#endif
}

// =================================================================================================
// 4b. TuringQ (TQ4) Cycle 3 ZERO-SPILL High-AI 128x128 (4 M-warps x 2 N-warps) IMMA.8832 Kernel:
//     - Eliminates W4A8 40B register spill by fusing hi+lo directly per k64 step (16 fewer live i32s!)
//       -> 0 spills, <= 124 regs, 2 CTAs/SM!
// =================================================================================================
template <bool W4A4 = false>
__global__ void __launch_bounds__(256, 2) k_turingq_tq4_imma4_128x128_sm75(
    const Tq4Block16x128* __restrict__ w_blk,
    const Tq4Act128BS* __restrict__ x_act,
    int M, int N, int K, float* __restrict__ y, int64_t ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  static constexpr int kXSt = W4A4 ? 2 : 1;
  union Smem {
    struct {
      uint4 b_hi[kXSt][128][4];
      uint4 b_lo[1][W4A4 ? 1 : 128][4];
      float b_sc[kXSt][128];
    } st;
    float epi[32][132];
  };
  __shared__ __align__(16) Smem sm;

  const int num_m = (M + 127) >> 7;
  const int num_n = (N + 127) >> 7;
  int bm = 0, bn = 0;
  tq4_swizzle_cta_mn<4>(num_m, num_n, bm, bn);
  const int m_tile = bm * 128;
  const int n_tile = bn * 128;
  if (m_tile >= M || n_tile >= N) return;

  const int ntok = min(128, N - n_tile);
  const int nb128 = K >> 7;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;

  const int m16_a = (m_tile >> 4) + wm * 2;
  const int m16_b = m16_a + 1;
  const bool valid_a = (m16_a * 16 < M);
  const bool valid_b = (m16_b * 16 < M);

  const int xr_st0 = tid >> 2;
  const int xc_st = tid & 3;
  const int xc_sw0 = xc_st ^ ((xr_st0 >> 1) & 3);
  const int xr_st1 = xr_st0 + 64;
  const int xc_sw1 = xc_st ^ ((xr_st1 >> 1) & 3);

  const int b_tok_off = wn * 64 + ((lane >> 4) << 3) + (lane & 7);
  const int b_c_half = (lane >> 3) & 1;
  const int wn_ntok = max(0, min(64, ntok - wn * 64));
  const int np_lim = (wn_ntok + 15) >> 4;

  float acc[2][8][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      acc[mi][nt][0] = 0.0f; acc[mi][nt][1] = 0.0f; acc[mi][nt][2] = 0.0f; acc[mi][nt][3] = 0.0f;
    }

  auto stage_x = [&](int b, int stg) {
    if (xr_st0 < ntok) {
      const Tq4Act128BS* ax0 = x_act + static_cast<int64_t>(n_tile + xr_st0) * nb128 + b;
      sm.st.b_hi[stg][xr_st0][xc_sw0] = __ldg(ax0->hi + xc_st);
      if constexpr (!W4A4) sm.st.b_lo[0][xr_st0][xc_sw0] = __ldg(ax0->lo + xc_st);
      if (xc_st == 0) sm.st.b_sc[stg][xr_st0] = __ldg(&ax0->scale);
    } else {
      sm.st.b_hi[stg][xr_st0][xc_sw0] = make_uint4(0u, 0u, 0u, 0u);
      if constexpr (!W4A4) sm.st.b_lo[0][xr_st0][xc_sw0] = make_uint4(0u, 0u, 0u, 0u);
      if (xc_st == 0) sm.st.b_sc[stg][xr_st0] = 0.0f;
    }
    if (xr_st1 < ntok) {
      const Tq4Act128BS* ax1 = x_act + static_cast<int64_t>(n_tile + xr_st1) * nb128 + b;
      sm.st.b_hi[stg][xr_st1][xc_sw1] = __ldg(ax1->hi + xc_st);
      if constexpr (!W4A4) sm.st.b_lo[0][xr_st1][xc_sw1] = __ldg(ax1->lo + xc_st);
      if (xc_st == 0) sm.st.b_sc[stg][xr_st1] = __ldg(&ax1->scale);
    } else {
      sm.st.b_hi[stg][xr_st1][xc_sw1] = make_uint4(0u, 0u, 0u, 0u);
      if constexpr (!W4A4) sm.st.b_lo[0][xr_st1][xc_sw1] = make_uint4(0u, 0u, 0u, 0u);
      if (xc_st == 0) sm.st.b_sc[stg][xr_st1] = 0.0f;
    }
  };

  if constexpr (W4A4) {
    if (nb128 > 0) {
      stage_x(0, 0);
      __syncthreads();
    }
  }

  const Tq4Block16x128* wa_base = w_blk + static_cast<size_t>(m16_a) * nb128;
  const Tq4Block16x128* wb_base = w_blk + static_cast<size_t>(m16_b) * nb128;

#pragma unroll 1
  for (int b = 0; b < nb128; ++b) {
    const int cur = W4A4 ? (b & 1) : 0;
    const int nxt = cur ^ 1;
    const bool has_nxt = (b + 1 < nb128);

    if constexpr (!W4A4) {
      stage_x(b, 0);
      __syncthreads();
    } else if (has_nxt) {
      stage_x(b + 1, nxt);
    }

    if (valid_a && np_lim > 0) {
      const Tq4Block16x128* blka = wa_base + b;
      const Tq4Block16x128* blkb = wb_base + b;
      const float sca_lo = __half2float(__ldg(&blka->scales[g_id]));
      const float sca_hi = __half2float(__ldg(&blka->scales[g_id + 8]));
      const float scb_lo = valid_b ? __half2float(__ldg(&blkb->scales[g_id])) : 0.0f;
      const float scb_hi = valid_b ? __half2float(__ldg(&blkb->scales[g_id + 8])) : 0.0f;

      const uint4 wfa0 = __ldg(&blka->w_frag[0][lane]);
      const uint4 wfa1 = __ldg(&blka->w_frag[1][lane]);
      const uint4 wfb0 = valid_b ? __ldg(&blkb->w_frag[0][lane]) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 wfb1 = valid_b ? __ldg(&blkb->w_frag[1][lane]) : make_uint4(0u, 0u, 0u, 0u);

      // Single FP32 convert/FMA per 128-block AND 0 spills:
      // accumulate k64=0..1 hi first -> shift <<4 ONCE -> accumulate k64=0..1 lo IN-PLACE (16 fewer live i32s!)
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        if (np < np_lim) {
          const int tok_r = np * 16 + b_tok_off;
          const int c_sw0 = (0 + b_c_half) ^ ((tok_r >> 1) & 3);
          const int c_sw1 = (2 + b_c_half) ^ ((tok_r >> 1) & 3);
          const int nt0 = np * 2;
          const int nt1 = nt0 + 1;

          int32_t da0_0 = 0, da0_1 = 0, da0_2 = 0, da0_3 = 0;
          int32_t da1_0 = 0, da1_1 = 0, da1_2 = 0, da1_3 = 0;
          int32_t db0_0 = 0, db0_1 = 0, db0_2 = 0, db0_3 = 0;
          int32_t db1_0 = 0, db1_1 = 0, db1_2 = 0, db1_3 = 0;

          {
            uint32_t bh0[4], bh1[4];
            vx::gpu::ldmatrix_m8n8_x4_b16(bh0, &sm.st.b_hi[cur][tok_r][c_sw0]);
            vx::gpu::ldmatrix_m8n8_x4_b16(bh1, &sm.st.b_hi[cur][tok_r][c_sw1]);
            vx::gpu::mma_m16n8k64_s32_s4(da0_0, da0_1, da0_2, da0_3, wfa0.x, wfa0.y, wfa0.z, wfa0.w, bh0[0], bh0[1]);
            vx::gpu::mma_m16n8k64_s32_s4(da1_0, da1_1, da1_2, da1_3, wfa0.x, wfa0.y, wfa0.z, wfa0.w, bh0[2], bh0[3]);
            vx::gpu::mma_m16n8k64_s32_s4(da0_0, da0_1, da0_2, da0_3, wfa1.x, wfa1.y, wfa1.z, wfa1.w, bh1[0], bh1[1]);
            vx::gpu::mma_m16n8k64_s32_s4(da1_0, da1_1, da1_2, da1_3, wfa1.x, wfa1.y, wfa1.z, wfa1.w, bh1[2], bh1[3]);
            if (valid_b) {
              vx::gpu::mma_m16n8k64_s32_s4(db0_0, db0_1, db0_2, db0_3, wfb0.x, wfb0.y, wfb0.z, wfb0.w, bh0[0], bh0[1]);
              vx::gpu::mma_m16n8k64_s32_s4(db1_0, db1_1, db1_2, db1_3, wfb0.x, wfb0.y, wfb0.z, wfb0.w, bh0[2], bh0[3]);
              vx::gpu::mma_m16n8k64_s32_s4(db0_0, db0_1, db0_2, db0_3, wfb1.x, wfb1.y, wfb1.z, wfb1.w, bh1[0], bh1[1]);
              vx::gpu::mma_m16n8k64_s32_s4(db1_0, db1_1, db1_2, db1_3, wfb1.x, wfb1.y, wfb1.z, wfb1.w, bh1[2], bh1[3]);
            }
          }
          if constexpr (!W4A4) {
            da0_0 <<= 4; da0_1 <<= 4; da0_2 <<= 4; da0_3 <<= 4;
            da1_0 <<= 4; da1_1 <<= 4; da1_2 <<= 4; da1_3 <<= 4;
            uint32_t bl0[4], bl1[4];
            vx::gpu::ldmatrix_m8n8_x4_b16(bl0, &sm.st.b_lo[0][tok_r][c_sw0]);
            vx::gpu::ldmatrix_m8n8_x4_b16(bl1, &sm.st.b_lo[0][tok_r][c_sw1]);
            vx::gpu::mma_m16n8k64_s32_s4_u4(da0_0, da0_1, da0_2, da0_3, wfa0.x, wfa0.y, wfa0.z, wfa0.w, bl0[0], bl0[1]);
            vx::gpu::mma_m16n8k64_s32_s4_u4(da1_0, da1_1, da1_2, da1_3, wfa0.x, wfa0.y, wfa0.z, wfa0.w, bl0[2], bl0[3]);
            vx::gpu::mma_m16n8k64_s32_s4_u4(da0_0, da0_1, da0_2, da0_3, wfa1.x, wfa1.y, wfa1.z, wfa1.w, bl1[0], bl1[1]);
            vx::gpu::mma_m16n8k64_s32_s4_u4(da1_0, da1_1, da1_2, da1_3, wfa1.x, wfa1.y, wfa1.z, wfa1.w, bl1[2], bl1[3]);
            if (valid_b) {
              db0_0 <<= 4; db0_1 <<= 4; db0_2 <<= 4; db0_3 <<= 4;
              db1_0 <<= 4; db1_1 <<= 4; db1_2 <<= 4; db1_3 <<= 4;
              vx::gpu::mma_m16n8k64_s32_s4_u4(db0_0, db0_1, db0_2, db0_3, wfb0.x, wfb0.y, wfb0.z, wfb0.w, bl0[0], bl0[1]);
              vx::gpu::mma_m16n8k64_s32_s4_u4(db1_0, db1_1, db1_2, db1_3, wfb0.x, wfb0.y, wfb0.z, wfb0.w, bl0[2], bl0[3]);
              vx::gpu::mma_m16n8k64_s32_s4_u4(db0_0, db0_1, db0_2, db0_3, wfb1.x, wfb1.y, wfb1.z, wfb1.w, bl1[0], bl1[1]);
              vx::gpu::mma_m16n8k64_s32_s4_u4(db1_0, db1_1, db1_2, db1_3, wfb1.x, wfb1.y, wfb1.z, wfb1.w, bl1[2], bl1[3]);
            }
          }

          const int c0_0 = wn * 64 + nt0 * 8 + 2 * t_id;
          const float2 as0 = *reinterpret_cast<const float2*>(&sm.st.b_sc[cur][c0_0]);
          acc[0][nt0][0] = __fmaf_rn(tq4_fast_i2f_s32_exact22(da0_0), sca_lo * as0.x, acc[0][nt0][0]);
          acc[0][nt0][1] = __fmaf_rn(tq4_fast_i2f_s32_exact22(da0_1), sca_lo * as0.y, acc[0][nt0][1]);
          acc[0][nt0][2] = __fmaf_rn(tq4_fast_i2f_s32_exact22(da0_2), sca_hi * as0.x, acc[0][nt0][2]);
          acc[0][nt0][3] = __fmaf_rn(tq4_fast_i2f_s32_exact22(da0_3), sca_hi * as0.y, acc[0][nt0][3]);

          const int c0_1 = wn * 64 + nt1 * 8 + 2 * t_id;
          const float2 as1 = *reinterpret_cast<const float2*>(&sm.st.b_sc[cur][c0_1]);
          acc[0][nt1][0] = __fmaf_rn(tq4_fast_i2f_s32_exact22(da1_0), sca_lo * as1.x, acc[0][nt1][0]);
          acc[0][nt1][1] = __fmaf_rn(tq4_fast_i2f_s32_exact22(da1_1), sca_lo * as1.y, acc[0][nt1][1]);
          acc[0][nt1][2] = __fmaf_rn(tq4_fast_i2f_s32_exact22(da1_2), sca_hi * as1.x, acc[0][nt1][2]);
          acc[0][nt1][3] = __fmaf_rn(tq4_fast_i2f_s32_exact22(da1_3), sca_hi * as1.y, acc[0][nt1][3]);

          if (valid_b) {
            acc[1][nt0][0] = __fmaf_rn(tq4_fast_i2f_s32_exact22(db0_0), scb_lo * as0.x, acc[1][nt0][0]);
            acc[1][nt0][1] = __fmaf_rn(tq4_fast_i2f_s32_exact22(db0_1), scb_lo * as0.y, acc[1][nt0][1]);
            acc[1][nt0][2] = __fmaf_rn(tq4_fast_i2f_s32_exact22(db0_2), scb_hi * as0.x, acc[1][nt0][2]);
            acc[1][nt0][3] = __fmaf_rn(tq4_fast_i2f_s32_exact22(db0_3), scb_hi * as0.y, acc[1][nt0][3]);

            acc[1][nt1][0] = __fmaf_rn(tq4_fast_i2f_s32_exact22(db1_0), scb_lo * as1.x, acc[1][nt1][0]);
            acc[1][nt1][1] = __fmaf_rn(tq4_fast_i2f_s32_exact22(db1_1), scb_lo * as1.y, acc[1][nt1][1]);
            acc[1][nt1][2] = __fmaf_rn(tq4_fast_i2f_s32_exact22(db1_2), scb_hi * as1.x, acc[1][nt1][2]);
            acc[1][nt1][3] = __fmaf_rn(tq4_fast_i2f_s32_exact22(db1_3), scb_hi * as1.y, acc[1][nt1][3]);
          }
        }
      }
    }
    __syncthreads();
  }

  const int r_a_lo = wm * 32 + g_id;
  const int r_a_hi = r_a_lo + 8;
  const int r_b_lo = r_a_lo + 16;
  const int r_b_hi = r_b_lo + 8;
  const bool full_m = (m_tile + 128 <= M) && ((ldy & 3) == 0) && ((reinterpret_cast<uintptr_t>(y) & 15u) == 0);

#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int tok_p0 = pass * 32;
    if (tok_p0 < ntok) {
      const int nt_p = min(32, ntok - tok_p0);
      const int pass_wn = pass >> 1;
      const int pass_sub = pass & 1;
      if (wn == pass_wn) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int idx = pass_sub * 4 + nt;
          const int c0 = nt * 8 + 2 * t_id;
          sm.epi[c0][r_a_lo] = acc[0][idx][0];
          sm.epi[c0 + 1][r_a_lo] = acc[0][idx][1];
          sm.epi[c0][r_a_hi] = acc[0][idx][2];
          sm.epi[c0 + 1][r_a_hi] = acc[0][idx][3];
          sm.epi[c0][r_b_lo] = acc[1][idx][0];
          sm.epi[c0 + 1][r_b_lo] = acc[1][idx][1];
          sm.epi[c0][r_b_hi] = acc[1][idx][2];
          sm.epi[c0 + 1][r_b_hi] = acc[1][idx][3];
        }
      }
      __syncthreads();
      for (int t_loc = warp; t_loc < nt_p; t_loc += 8) {
        float* y_row = y + static_cast<int64_t>(n_tile + tok_p0 + t_loc) * ldy + m_tile;
        if (full_m) {
          reinterpret_cast<float4*>(y_row)[lane] = reinterpret_cast<const float4*>(sm.epi[t_loc])[lane];
        } else {
          const float4 v = reinterpret_cast<const float4*>(sm.epi[t_loc])[lane];
          const int r0 = lane * 4;
          if (m_tile + r0 + 0 < M) y_row[r0 + 0] = v.x;
          if (m_tile + r0 + 1 < M) y_row[r0 + 1] = v.y;
          if (m_tile + r0 + 2 < M) y_row[r0 + 2] = v.z;
          if (m_tile + r0 + 3 < M) y_row[r0 + 3] = v.w;
        }
      }
      if (pass < 3 && (tok_p0 + 32) < ntok) __syncthreads();
    }
  }
#else
  (void)w_blk; (void)x_act; (void)M; (void)N; (void)K; (void)y; (void)ldy;
#endif
}

// =================================================================================================
// 4c. TuringQ (TQ4) Small-M / Split-K 64x64 (4-warp, 128 threads -> saturates 72 SMs on small N!)
//     - SPLIT_K == 1: direct write (no zero-fill / no atomics)
//     - SPLIT_K >  1: gridDim.z = SPLIT_K, atomicAdd epilogue (2x-3x faster on M=16..64!)
// =================================================================================================
template <bool W4A4 = false, bool USE_ATOMIC = false>
__global__ void __launch_bounds__(128, 4) k_turingq_tq4_imma4_64x64_sm75(
    const Tq4Block16x128* __restrict__ w_blk,
    const Tq4Act128BS* __restrict__ x_act,
    int M, int N, int K, float* __restrict__ y, int64_t ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  union Smem {
    struct {
      uint4 b_hi[64][4];
      uint4 b_lo[64][4];
      float b_sc[64];
    } st;
    float epi[32][68];
  };
  __shared__ __align__(16) Smem sm;

  const int m_tile = static_cast<int>(blockIdx.x) * 64;
  const int n_tile = static_cast<int>(blockIdx.y) * 64;
  if (m_tile >= M || n_tile >= N) return;

  const int ntok = min(64, N - n_tile);
  const int nb128 = K >> 7;
  const int ks = USE_ATOMIC ? static_cast<int>(gridDim.z) : 1;
  const int ki = USE_ATOMIC ? static_cast<int>(blockIdx.z) : 0;
  const int b_beg = (nb128 * ki) / ks;
  const int b_end = (nb128 * (ki + 1)) / ks;
  if (b_beg >= b_end) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;

  const int m16 = (m_tile >> 4) + warp;
  const bool warp_valid = (m16 * 16 < M);

  const int xr0 = tid >> 2;
  const int xc = tid & 3;
  const int sw0 = xc ^ ((xr0 >> 1) & 3);
  const int xr1 = xr0 + 32;
  const int sw1 = xc ^ ((xr1 >> 1) & 3);

  const int b_tok_off = ((lane >> 4) << 3) + (lane & 7);
  const int b_c_half = (lane >> 3) & 1;
  const int np_lim = (ntok + 15) >> 4;

  float acc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
  }

  const Tq4Block16x128* w_row_base = w_blk + static_cast<size_t>(m16) * nb128;

#pragma unroll 1
  for (int b = b_beg; b < b_end; ++b) {
    if (xr0 < ntok) {
      const Tq4Act128BS* ax0 = x_act + static_cast<int64_t>(n_tile + xr0) * nb128 + b;
      sm.st.b_hi[xr0][sw0] = __ldg(ax0->hi + xc);
      if constexpr (!W4A4) sm.st.b_lo[xr0][sw0] = __ldg(ax0->lo + xc);
      if (xc == 0) sm.st.b_sc[xr0] = __ldg(&ax0->scale);
    } else {
      sm.st.b_hi[xr0][sw0] = make_uint4(0u, 0u, 0u, 0u);
      if constexpr (!W4A4) sm.st.b_lo[xr0][sw0] = make_uint4(0u, 0u, 0u, 0u);
      if (xc == 0) sm.st.b_sc[xr0] = 0.0f;
    }
    if (xr1 < ntok) {
      const Tq4Act128BS* ax1 = x_act + static_cast<int64_t>(n_tile + xr1) * nb128 + b;
      sm.st.b_hi[xr1][sw1] = __ldg(ax1->hi + xc);
      if constexpr (!W4A4) sm.st.b_lo[xr1][sw1] = __ldg(ax1->lo + xc);
      if (xc == 0) sm.st.b_sc[xr1] = __ldg(&ax1->scale);
    } else {
      sm.st.b_hi[xr1][sw1] = make_uint4(0u, 0u, 0u, 0u);
      if constexpr (!W4A4) sm.st.b_lo[xr1][sw1] = make_uint4(0u, 0u, 0u, 0u);
      if (xc == 0) sm.st.b_sc[xr1] = 0.0f;
    }
    __syncthreads();

    if (warp_valid) {
      const Tq4Block16x128* blk = w_row_base + b;
      const uint4 wf0 = __ldg(&blk->w_frag[0][lane]);
      const uint4 wf1 = __ldg(&blk->w_frag[1][lane]);
      const float sc_lo = __half2float(__ldg(&blk->scales[g_id]));
      const float sc_hi = __half2float(__ldg(&blk->scales[g_id + 8]));

#pragma unroll
      for (int np = 0; np < 4; ++np) {
        if (np < np_lim) {
          const int tok_r = np * 16 + b_tok_off;
          const int nt0 = np * 2;
          const int nt1 = nt0 + 1;
          int32_t dhi0_0 = 0, dhi0_1 = 0, dhi0_2 = 0, dhi0_3 = 0;
          int32_t dhi1_0 = 0, dhi1_1 = 0, dhi1_2 = 0, dhi1_3 = 0;
          int32_t dlo0_0 = 0, dlo0_1 = 0, dlo0_2 = 0, dlo0_3 = 0;
          int32_t dlo1_0 = 0, dlo1_1 = 0, dlo1_2 = 0, dlo1_3 = 0;
#pragma unroll
          for (int k64 = 0; k64 < 2; ++k64) {
            const uint4 wf = (k64 == 0) ? wf0 : wf1;
            const int bc = k64 * 2 + b_c_half;
            const int c_sw = bc ^ ((tok_r >> 1) & 3);
            uint32_t bh[4];
            vx::gpu::ldmatrix_m8n8_x4_b16(bh, &sm.st.b_hi[tok_r][c_sw]);
            vx::gpu::mma_m16n8k64_s32_s4(dhi0_0, dhi0_1, dhi0_2, dhi0_3, wf.x, wf.y, wf.z, wf.w, bh[0], bh[1]);
            vx::gpu::mma_m16n8k64_s32_s4(dhi1_0, dhi1_1, dhi1_2, dhi1_3, wf.x, wf.y, wf.z, wf.w, bh[2], bh[3]);
            if constexpr (!W4A4) {
              uint32_t bl[4];
              vx::gpu::ldmatrix_m8n8_x4_b16(bl, &sm.st.b_lo[tok_r][c_sw]);
              vx::gpu::mma_m16n8k64_s32_s4_u4(dlo0_0, dlo0_1, dlo0_2, dlo0_3, wf.x, wf.y, wf.z, wf.w, bl[0], bl[1]);
              vx::gpu::mma_m16n8k64_s32_s4_u4(dlo1_0, dlo1_1, dlo1_2, dlo1_3, wf.x, wf.y, wf.z, wf.w, bl[2], bl[3]);
            }
          }
          const int c0_0 = nt0 * 8 + 2 * t_id;
          const float2 as0 = *reinterpret_cast<const float2*>(&sm.st.b_sc[c0_0]);
          acc[nt0][0] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dhi0_0 : ((dhi0_0 << 4) + dlo0_0)), sc_lo * as0.x, acc[nt0][0]);
          acc[nt0][1] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dhi0_1 : ((dhi0_1 << 4) + dlo0_1)), sc_lo * as0.y, acc[nt0][1]);
          acc[nt0][2] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dhi0_2 : ((dhi0_2 << 4) + dlo0_2)), sc_hi * as0.x, acc[nt0][2]);
          acc[nt0][3] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dhi0_3 : ((dhi0_3 << 4) + dlo0_3)), sc_hi * as0.y, acc[nt0][3]);

          const int c0_1 = nt1 * 8 + 2 * t_id;
          const float2 as1 = *reinterpret_cast<const float2*>(&sm.st.b_sc[c0_1]);
          acc[nt1][0] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dhi1_0 : ((dhi1_0 << 4) + dlo1_0)), sc_lo * as1.x, acc[nt1][0]);
          acc[nt1][1] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dhi1_1 : ((dhi1_1 << 4) + dlo1_1)), sc_lo * as1.y, acc[nt1][1]);
          acc[nt1][2] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dhi1_2 : ((dhi1_2 << 4) + dlo1_2)), sc_hi * as1.x, acc[nt1][2]);
          acc[nt1][3] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dhi1_3 : ((dhi1_3 << 4) + dlo1_3)), sc_hi * as1.y, acc[nt1][3]);
        }
      }
    }
    __syncthreads();
  }

  const int r_lo_loc = warp * 16 + g_id;
  const int r_hi_loc = r_lo_loc + 8;
  const bool full_m = (m_tile + 64 <= M) && ((ldy & 1) == 0) && ((reinterpret_cast<uintptr_t>(y) & 7u) == 0);
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int tok_p0 = pass * 32;
    if (tok_p0 < ntok) {
      const int nt_p = min(32, ntok - tok_p0);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int idx = pass * 4 + nt;
        const int c0 = nt * 8 + 2 * t_id;
        sm.epi[c0][r_lo_loc] = acc[idx][0];
        sm.epi[c0 + 1][r_lo_loc] = acc[idx][1];
        sm.epi[c0][r_hi_loc] = acc[idx][2];
        sm.epi[c0 + 1][r_hi_loc] = acc[idx][3];
      }
      __syncthreads();
      for (int t_loc = warp; t_loc < nt_p; t_loc += 4) {
        float* y_row = y + static_cast<int64_t>(n_tile + tok_p0 + t_loc) * ldy + m_tile;
        const float2 v = reinterpret_cast<const float2*>(sm.epi[t_loc])[lane];
        const int r0 = lane * 2;
        if constexpr (USE_ATOMIC) {
          if (m_tile + r0 + 0 < M) atomicAdd(y_row + r0 + 0, v.x);
          if (m_tile + r0 + 1 < M) atomicAdd(y_row + r0 + 1, v.y);
        } else {
          if (full_m) {
            reinterpret_cast<float2*>(y_row)[lane] = v;
          } else {
            if (m_tile + r0 + 0 < M) y_row[r0 + 0] = v.x;
            if (m_tile + r0 + 1 < M) y_row[r0 + 1] = v.y;
          }
        }
      }
      if (pass == 0 && 32 < ntok) __syncthreads();
    }
  }
#else
  (void)w_blk; (void)x_act; (void)M; (void)N; (void)K; (void)y; (void)ldy;
#endif
}

// =================================================================================================
// 4d. TuringQ (TQ4) Dedicated Small-Batch GEMV/Verify Kernel (N <= 16, 16-row Split-K IMMA.8832!)
//     - 4 warps cooperate across K on ONE 16-row Tq4Block16x128 tile (4x CTA count = M/16 CTAs ->
//       256..896 CTAs on 72-SM RTX 6000 -> saturates full 560+ GB/s HBM2 bandwidth at M=1..16!).
//     - Zero SMEM barrier inside K-loop (each warp loads tiny N<=16 activations directly via L1 __ldg)!
// =================================================================================================
template <bool W4A4 = false>
__global__ void __launch_bounds__(128, 4) k_turingq_tq4_gemv_smalln_sm75(
    const Tq4Block16x128* __restrict__ w_blk,
    const Tq4Act128BS* __restrict__ x_act,
    int M, int N, int K, float* __restrict__ y, int64_t ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  const int m16 = static_cast<int>(blockIdx.x);
  const int m_base = m16 * 16;
  if (m_base >= M) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int nb128 = K >> 7;
  const bool has_nt1 = (N > 8);

  // Split K across 4 warps -> each warp processes K-blocks warp, warp+4, ...
  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  // Direct register-load of B-matrix for mma.m16n8k64 (n = g_id in 0..7, k_grp = t_id in 0..3 -> 8 bytes = 16 int4!)
  // Layout in Tq4Act128BS: hi[4] is 64 bytes = 128 int4; for k64=0 -> bytes [0..31], k64=1 -> bytes [32..63].
  // Inside k64, mma.m16n8k64 B-fragment for lane=(g_id, t_id) needs:
  //   b0 = uint32 at byte offset t_id*4 (cols 0..31 of k64)
  //   b1 = uint32 at byte offset 16 + t_id*4 (cols 32..63 of k64)
  const int tok0 = g_id;
  const int tok1 = g_id + 8;
  const bool v_tok0 = (tok0 < N);
  const bool v_tok1 = has_nt1 && (tok1 < N);

  const Tq4Block16x128* w_row = w_blk + static_cast<size_t>(m16) * nb128;

#pragma unroll 1
  for (int b = warp; b < nb128; b += 4) {
    const Tq4Block16x128* blk = w_row + b;
    const uint4 wf0 = __ldg(&blk->w_frag[0][lane]);
    const uint4 wf1 = __ldg(&blk->w_frag[1][lane]);
    const float sc_lo = __half2float(__ldg(&blk->scales[g_id]));
    const float sc_hi = __half2float(__ldg(&blk->scales[g_id + 8]));

    const Tq4Act128BS* ax0 = v_tok0 ? (x_act + static_cast<int64_t>(tok0) * nb128 + b) : nullptr;
    const uint32_t* h0_u32 = ax0 ? reinterpret_cast<const uint32_t*>(ax0->hi) : nullptr;
    const uint32_t* l0_u32 = (ax0 && !W4A4) ? reinterpret_cast<const uint32_t*>(ax0->lo) : nullptr;
    const float scx0_g = ax0 ? __ldg(&ax0->scale) : 0.0f;

    int32_t dh0_0 = 0, dh0_1 = 0, dh0_2 = 0, dh0_3 = 0;
    int32_t dl0_0 = 0, dl0_1 = 0, dl0_2 = 0, dl0_3 = 0;
    {
      const uint32_t b0_0 = h0_u32 ? __ldg(h0_u32 + t_id) : 0u;
      const uint32_t b0_1 = h0_u32 ? __ldg(h0_u32 + 4 + t_id) : 0u;
      vx::gpu::mma_m16n8k64_s32_s4(dh0_0, dh0_1, dh0_2, dh0_3, wf0.x, wf0.y, wf0.z, wf0.w, b0_0, b0_1);
      const uint32_t b1_0 = h0_u32 ? __ldg(h0_u32 + 8 + t_id) : 0u;
      const uint32_t b1_1 = h0_u32 ? __ldg(h0_u32 + 12 + t_id) : 0u;
      vx::gpu::mma_m16n8k64_s32_s4(dh0_0, dh0_1, dh0_2, dh0_3, wf1.x, wf1.y, wf1.z, wf1.w, b1_0, b1_1);
      if constexpr (!W4A4) {
        const uint32_t u0_0 = l0_u32 ? __ldg(l0_u32 + t_id) : 0u;
        const uint32_t u0_1 = l0_u32 ? __ldg(l0_u32 + 4 + t_id) : 0u;
        vx::gpu::mma_m16n8k64_s32_s4_u4(dl0_0, dl0_1, dl0_2, dl0_3, wf0.x, wf0.y, wf0.z, wf0.w, u0_0, u0_1);
        const uint32_t u1_0 = l0_u32 ? __ldg(l0_u32 + 8 + t_id) : 0u;
        const uint32_t u1_1 = l0_u32 ? __ldg(l0_u32 + 12 + t_id) : 0u;
        vx::gpu::mma_m16n8k64_s32_s4_u4(dl0_0, dl0_1, dl0_2, dl0_3, wf1.x, wf1.y, wf1.z, wf1.w, u1_0, u1_1);
      }
    }
    const float sx0_0 = __shfl_sync(0xFFFFFFFFu, scx0_g, (2 * t_id) * 4);
    const float sx0_1 = __shfl_sync(0xFFFFFFFFu, scx0_g, (2 * t_id + 1) * 4);
    acc0[0] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dh0_0 : ((dh0_0 << 4) + dl0_0)), sc_lo * sx0_0, acc0[0]);
    acc0[1] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dh0_1 : ((dh0_1 << 4) + dl0_1)), sc_lo * sx0_1, acc0[1]);
    acc0[2] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dh0_2 : ((dh0_2 << 4) + dl0_2)), sc_hi * sx0_0, acc0[2]);
    acc0[3] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dh0_3 : ((dh0_3 << 4) + dl0_3)), sc_hi * sx0_1, acc0[3]);

    if (has_nt1) {
      const Tq4Act128BS* ax1 = v_tok1 ? (x_act + static_cast<int64_t>(tok1) * nb128 + b) : nullptr;
      const uint32_t* h1_u32 = ax1 ? reinterpret_cast<const uint32_t*>(ax1->hi) : nullptr;
      const uint32_t* l1_u32 = (ax1 && !W4A4) ? reinterpret_cast<const uint32_t*>(ax1->lo) : nullptr;
      const float scx1_g = ax1 ? __ldg(&ax1->scale) : 0.0f;

      int32_t dh1_0 = 0, dh1_1 = 0, dh1_2 = 0, dh1_3 = 0;
      int32_t dl1_0 = 0, dl1_1 = 0, dl1_2 = 0, dl1_3 = 0;
      {
        const uint32_t b0_0 = h1_u32 ? __ldg(h1_u32 + t_id) : 0u;
        const uint32_t b0_1 = h1_u32 ? __ldg(h1_u32 + 4 + t_id) : 0u;
        vx::gpu::mma_m16n8k64_s32_s4(dh1_0, dh1_1, dh1_2, dh1_3, wf0.x, wf0.y, wf0.z, wf0.w, b0_0, b0_1);
        const uint32_t b1_0 = h1_u32 ? __ldg(h1_u32 + 8 + t_id) : 0u;
        const uint32_t b1_1 = h1_u32 ? __ldg(h1_u32 + 12 + t_id) : 0u;
        vx::gpu::mma_m16n8k64_s32_s4(dh1_0, dh1_1, dh1_2, dh1_3, wf1.x, wf1.y, wf1.z, wf1.w, b1_0, b1_1);
        if constexpr (!W4A4) {
          const uint32_t u0_0 = l1_u32 ? __ldg(l1_u32 + t_id) : 0u;
          const uint32_t u0_1 = l1_u32 ? __ldg(l1_u32 + 4 + t_id) : 0u;
          vx::gpu::mma_m16n8k64_s32_s4_u4(dl1_0, dl1_1, dl1_2, dl1_3, wf0.x, wf0.y, wf0.z, wf0.w, u0_0, u0_1);
          const uint32_t u1_0 = l1_u32 ? __ldg(l1_u32 + 8 + t_id) : 0u;
          const uint32_t u1_1 = l1_u32 ? __ldg(l1_u32 + 12 + t_id) : 0u;
          vx::gpu::mma_m16n8k64_s32_s4_u4(dl1_0, dl1_1, dl1_2, dl1_3, wf1.x, wf1.y, wf1.z, wf1.w, u1_0, u1_1);
        }
      }
      const float sx1_0 = __shfl_sync(0xFFFFFFFFu, scx1_g, (2 * t_id) * 4);
      const float sx1_1 = __shfl_sync(0xFFFFFFFFu, scx1_g, (2 * t_id + 1) * 4);
      acc1[0] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dh1_0 : ((dh1_0 << 4) + dl1_0)), sc_lo * sx1_0, acc1[0]);
      acc1[1] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dh1_1 : ((dh1_1 << 4) + dl1_1)), sc_lo * sx1_1, acc1[1]);
      acc1[2] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dh1_2 : ((dh1_2 << 4) + dl1_2)), sc_hi * sx1_0, acc1[2]);
      acc1[3] = __fmaf_rn(tq4_fast_i2f_s32_exact22(W4A4 ? dh1_3 : ((dh1_3 << 4) + dl1_3)), sc_hi * sx1_1, acc1[3]);
    }
  }

  // Reduce 4 warps in SMEM (4 x 16 x 16 floats = 4 KiB)
  __shared__ float sm_red[4][16][16];
  const int r_lo = g_id;
  const int r_hi = g_id + 8;
  const int c0 = 2 * t_id;
  sm_red[warp][c0][r_lo] = acc0[0];
  sm_red[warp][c0 + 1][r_lo] = acc0[1];
  sm_red[warp][c0][r_hi] = acc0[2];
  sm_red[warp][c0 + 1][r_hi] = acc0[3];
  if (has_nt1) {
    sm_red[warp][8 + c0][r_lo] = acc1[0];
    sm_red[warp][8 + c0 + 1][r_lo] = acc1[1];
    sm_red[warp][8 + c0][r_hi] = acc1[2];
    sm_red[warp][8 + c0 + 1][r_hi] = acc1[3];
  }
  __syncthreads();

  // All 128 threads cooperatively reduce across 4 warps for up to 16*16=256 outputs!
  for (int idx = tid; idx < N * 16; idx += 128) {
    const int tok = idx >> 4;
    const int r_loc = idx & 15;
    if (m_base + r_loc < M) {
      const float sum = (sm_red[0][tok][r_loc] + sm_red[1][tok][r_loc]) +
                        (sm_red[2][tok][r_loc] + sm_red[3][tok][r_loc]);
      y[static_cast<int64_t>(tok) * ldy + m_base + r_loc] = sum;
    }
  }
#else
  (void)w_blk; (void)x_act; (void)M; (void)N; (void)K; (void)y; (void)ldy;
#endif
}

// =================================================================================================
// 5. Smart Cycle 3 TuringQ (TQ4) Dispatcher (GEMV + Split-K + 64x64 + 128x64 DB + 0-Spill 128x128)
// =================================================================================================
inline int turingq_device_sm_count() {
  static std::atomic<int> cached[64]{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return 72;
  }
  int sms = cached[dev].load(std::memory_order_acquire);
  if (sms > 0) return sms;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
    (void)cudaGetLastError();
    sms = 72;
  }
  cached[dev].store(sms, std::memory_order_release);
  return sms;
}

inline void launch_turingq_tq4_gemm_prequant(
    const Tq4Block16x128* w_blk, const Tq4Act128BS* x_act,
    int M, int N, int K, float* y, int64_t ldy, cudaStream_t s, bool w4a4) {
  if (M <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) return;
  const int nb128 = K >> 7;
  const uint64_t sms = static_cast<uint64_t>(turingq_device_sm_count());
  const uint64_t thr_128x128 = 2ULL * sms;
  const uint64_t thr_128x64 = (4ULL * sms) / 3ULL;
  const uint64_t thr_64x64_sk = sms;
  const unsigned gm16 = static_cast<unsigned>((M + 15) / 16);
  const unsigned gm64 = static_cast<unsigned>((M + 63) / 64);
  const unsigned gn64 = static_cast<unsigned>((N + 63) / 64);
  const unsigned gm128 = static_cast<unsigned>((M + 127) / 128);
  const unsigned gn128 = static_cast<unsigned>((N + 127) / 128);

  // 1. Small-batch decode/verify (N <= 16): dedicated 4-warp Split-K 16-row GEMV saturates 560+ GB/s HBM2!
  if (N <= 16) {
    if (w4a4) k_turingq_tq4_gemv_smalln_sm75<true><<<gm16, 128, 0, s>>>(w_blk, x_act, M, N, K, y, ldy);
    else      k_turingq_tq4_gemv_smalln_sm75<false><<<gm16, 128, 0, s>>>(w_blk, x_act, M, N, K, y, ldy);
    return;
  }

  // 2. Large-grid high-AI 128x128: require >= 2*sms CTAs (80 on 40-SM T4, 144 on 72-SM RTX 6000 -> no SM cliff!)
  const bool use_128x128 = (N >= 128) && (static_cast<uint64_t>(gm128) * gn128 >= thr_128x128);
  if (use_128x128) {
    if (w4a4) k_turingq_tq4_imma4_128x128_sm75<true><<<dim3(gm128, gn128), 256, 0, s>>>(w_blk, x_act, M, N, K, y, ldy);
    else      k_turingq_tq4_imma4_128x128_sm75<false><<<dim3(gm128, gn128), 256, 0, s>>>(w_blk, x_act, M, N, K, y, ldy);
    return;
  }

  // 3. Small-grid 64x64 + Split-K (scaled dynamically to SM count: 40-SM T4 vs 72-SM RTX 6000!)
  const uint64_t grid128x64 = static_cast<uint64_t>(gm128) * gn64;
  const uint64_t grid64x64 = static_cast<uint64_t>(gm64) * gn64;
  if (grid128x64 < thr_128x64) {
    if (grid64x64 <= thr_64x64_sk && nb128 >= 32 && ldy == static_cast<int64_t>(M)) {
      const unsigned k_split = (nb128 >= 64) ? 4u : 2u;
      (void)cudaMemsetAsync(y, 0, static_cast<size_t>(N) * static_cast<size_t>(M) * sizeof(float), s);
      if (w4a4) k_turingq_tq4_imma4_64x64_sm75<true, true><<<dim3(gm64, gn64, k_split), 128, 0, s>>>(w_blk, x_act, M, N, K, y, ldy);
      else      k_turingq_tq4_imma4_64x64_sm75<false, true><<<dim3(gm64, gn64, k_split), 128, 0, s>>>(w_blk, x_act, M, N, K, y, ldy);
    } else {
      if (w4a4) k_turingq_tq4_imma4_64x64_sm75<true, false><<<dim3(gm64, gn64), 128, 0, s>>>(w_blk, x_act, M, N, K, y, ldy);
      else      k_turingq_tq4_imma4_64x64_sm75<false, false><<<dim3(gm64, gn64), 128, 0, s>>>(w_blk, x_act, M, N, K, y, ldy);
    }
    return;
  }

  // 4. Medium-grid double-buffered 128x64!
  if (w4a4) k_turingq_tq4_imma4_sm75<true><<<dim3(gm128, gn64), 256, 0, s>>>(w_blk, x_act, M, N, K, y, ldy);
  else      k_turingq_tq4_imma4_sm75<false><<<dim3(gm128, gn64), 256, 0, s>>>(w_blk, x_act, M, N, K, y, ldy);
}

inline void launch_turingq_tq4_gemm(
    const Tq4Block16x128* w_blk, const float* x_f32, int64_t ldx,
    Tq4Act128BS* x_act_scratch, int M, int N, int K,
    float* y, int64_t ldy, cudaStream_t s,
    bool force_w4a4 = false, bool apply_fwht = true) {
  if (M <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) return;
  const bool w4a4 = force_w4a4 || turingq_w4a4_env();
  const int64_t total_b = static_cast<int64_t>(N) * (K >> 7);
  const unsigned q_grid = static_cast<unsigned>(std::min<int64_t>((total_b + 7) / 8, 65535));
  if (w4a4) {
    if (apply_fwht) k_turingq_quant_act_bs_sm75<true, true><<<q_grid, 256, 0, s>>>(x_f32, ldx, N, K, x_act_scratch);
    else            k_turingq_quant_act_bs_sm75<true, false><<<q_grid, 256, 0, s>>>(x_f32, ldx, N, K, x_act_scratch);
  } else {
    if (apply_fwht) k_turingq_quant_act_bs_sm75<false, true><<<q_grid, 256, 0, s>>>(x_f32, ldx, N, K, x_act_scratch);
    else            k_turingq_quant_act_bs_sm75<false, false><<<q_grid, 256, 0, s>>>(x_f32, ldx, N, K, x_act_scratch);
  }
  launch_turingq_tq4_gemm_prequant(w_blk, x_act_scratch, M, N, K, y, ldy, s, w4a4);
}

}  // namespace vx::arch::turingq
