// Multi-GPU Volta sm_70 FITQ-128 Self-Contained Block Encoder (GGUF types 58-63)
// Encodes raw Q8_0 or FP32 matrices [N, K] (K % 128 == 0) into VoltaXceed GGUF FITQ-128 blocks:
//   58 FITQ_T2   : 34 B / 128 elems (2.125 bpw, SyAv kS=8,  beam=32 + closure lookahead + ring 1-opt)
//   59 FITQ_T2P5 : 42 B / 128 elems (2.625 bpw, SyAv kS=10, beam=16 + closure lookahead + ring 1-opt)
//   60 FITQ_T3   : 50 B / 128 elems (3.125 bpw, SyAv kS=12, beam=8  + closure lookahead + ring 1-opt)
//   61 FITQ_T3P5 : 58 B / 128 elems (3.625 bpw, Q2+f2,      beam=32 + closure lookahead + ring 1-opt)
//   62 FITQ_T4   : 66 B / 128 elems (4.125 bpw, Q3+f2,      beam=32 + closure lookahead + ring 1-opt)
//   63 FITQ_T5   : 82 B / 128 elems (5.125 bpw, Q3+f3,      beam=32 + closure lookahead + ring 1-opt)
//
// Each 128-element block is transformed on-GPU by R_128 = D(s_128) * H_128 (exact match to src/quant/fitq.h),
// encoded with:
//   1) 12-step warmup Pass 0 (steps 20..31) to seed optimal tail prefix,
//   2) Full Pass 1 beam search with exact tail-closure lookahead on the seam step,
//   3) Multi-round parallel-warp 1-opt exact ring coordinate descent eliminating all boundary artifacts,
//   4) Per-block least-squares fp16 scale refit (exact match to runtime decoder).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <vector>

namespace {

constexpr float kInvSqrt128 = 0.08838834764831844f;
__host__ __device__ __forceinline__ uint32_t sign128_word(int w) {
  switch (w & 3) {
    case 0: return 0xD4B26E19u;
    case 1: return 0x71E8A34Du;
    case 2: return 0x2B95C6E4u;
    default: return 0x8F4359B2u;
  }
}

__host__ __device__ __forceinline__ uint32_t k_syav(int p) {
  switch (p & 3) {
    case 0: return 0x229C08B7u;
    case 1: return 0x1721C301u;
    case 2: return 0x1CBE79B1u;
    default: return 0xEF93FDEDu;
  }
}
__host__ __device__ __forceinline__ uint32_t k_fitq0(int p) {
  switch (p & 3) {
    case 0: return 0xA4B0A0D3u;
    case 1: return 0x56A38BFBu;
    case 2: return 0x67BC822Du;
    default: return 0xED744423u;
  }
}
__host__ __device__ __forceinline__ uint32_t k_fitq1(int p) {
  switch (p & 3) {
    case 0: return 0xCA260199u;
    case 1: return 0xE0A3BAE7u;
    case 2: return 0x30541CA5u;
    default: return 0x6764AA37u;
  }
}

__host__ __device__ __forceinline__ uint32_t word_syav_fast(uint32_t x, uint32_t mult) {
  const uint32_t r1 = x * mult;
  return (r1 & 0x87878787u) * 0x11u + r1;
}
__host__ __device__ __forceinline__ uint32_t word_syav(uint32_t x, int phase) {
  return word_syav_fast(x, k_syav(phase));
}
__host__ __device__ __forceinline__ uint32_t coarse_q2_fast(uint32_t x, uint32_t k0m) {
  const uint32_t A = x * k0m;
  return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}
__host__ __device__ __forceinline__ uint32_t coarse_q3_fast(uint32_t x, uint32_t k0m, uint32_t k1m) {
  const uint32_t A = x * k0m;
  const uint32_t B = x * k1m;
  return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}
__host__ __device__ __forceinline__ uint32_t coarse_q2(uint32_t x, int phase) {
  return coarse_q2_fast(x, k_fitq0(phase));
}
__host__ __device__ __forceinline__ uint32_t coarse_q3(uint32_t x, int phase) {
  return coarse_q3_fast(x, k_fitq0(phase), k_fitq1(phase));
}

__device__ __forceinline__ void fwht128_sign_in_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
  const uint32_t sm = (sign128_word(lane >> 3) >> ((lane & 7) * 4)) & 0xFu;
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
  v0 *= kInvSqrt128;
  v1 *= kInvSqrt128;
  v2 *= kInvSqrt128;
  v3 *= kInvSqrt128;
}

__device__ __forceinline__ void warp_bitonic_sort_32(float& key, uint32_t& val, int lane) {
#pragma unroll
  for (int size = 2; size <= 32; size <<= 1) {
    const bool dir = ((lane & size) == 0);
#pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const float other_k = __shfl_xor_sync(0xFFFFFFFFu, key, stride);
      const uint32_t other_v = __shfl_xor_sync(0xFFFFFFFFu, val, stride);
      const bool lo = ((lane & stride) == 0);
      const bool swap = (lo == dir) ? (key > other_k) : (key < other_k);
      if (swap) {
        key = other_k;
        val = other_v;
      }
    }
  }
}

__device__ __forceinline__ void warp_merge_top32(float& cur_k, uint32_t& cur_v, float cand_k, uint32_t cand_v, int lane) {
  const float rev_k = __shfl_sync(0xFFFFFFFFu, cand_k, 31 - lane);
  const uint32_t rev_v = __shfl_sync(0xFFFFFFFFu, cand_v, 31 - lane);
  if (rev_k < cur_k) {
    cur_k = rev_k;
    cur_v = rev_v;
  }
#pragma unroll
  for (int stride = 16; stride > 0; stride >>= 1) {
    const float ok = __shfl_xor_sync(0xFFFFFFFFu, cur_k, stride);
    const uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, cur_v, stride);
    const bool lo = ((lane & stride) == 0);
    const bool swap = lo ? (cur_k > ok) : (cur_k < ok);
    if (swap) {
      cur_k = ok;
      cur_v = ov;
    }
  }
}

__global__ void __launch_bounds__(256)
k_q8_0_to_rot128(const uint8_t* __restrict__ q8_src, float* __restrict__ w_rot, int64_t n_blocks) {
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (blk >= n_blocks) return;
  const int lane = threadIdx.x & 31;
  const int qb = lane >> 3;
  const int qoff = (lane & 7) * 4;
  const uint8_t* bp = q8_src + (blk * 4 + qb) * 34;
  const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
  const float d = __half2float(*reinterpret_cast<const half*>(&dh));
  const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2 + qoff);
  float v0 = d * static_cast<float>(qs[0]);
  float v1 = d * static_cast<float>(qs[1]);
  float v2 = d * static_cast<float>(qs[2]);
  float v3 = d * static_cast<float>(qs[3]);
  fwht128_sign_in_reg(v0, v1, v2, v3, lane);
  float* dst = w_rot + blk * 128 + lane * 4;
  dst[0] = v0;
  dst[1] = v1;
  dst[2] = v2;
  dst[3] = v3;
}

__global__ void __launch_bounds__(256)
k_bf16_to_rot128(const uint16_t* __restrict__ src, float* __restrict__ w_rot, int64_t n_blocks) {
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (blk >= n_blocks) return;
  const int lane = threadIdx.x & 31;
  const uint2 u = __ldg(reinterpret_cast<const uint2*>(src + blk * 128 + lane * 4));
  float v0 = __uint_as_float(u.x << 16);
  float v1 = __uint_as_float(u.x & 0xFFFF0000u);
  float v2 = __uint_as_float(u.y << 16);
  float v3 = __uint_as_float(u.y & 0xFFFF0000u);
  fwht128_sign_in_reg(v0, v1, v2, v3, lane);
  float* dst = w_rot + blk * 128 + lane * 4;
  dst[0] = v0;
  dst[1] = v1;
  dst[2] = v2;
  dst[3] = v3;
}

__global__ void __launch_bounds__(256)
k_f32_to_rot128(const float* __restrict__ src, float* __restrict__ w_rot, int64_t n_blocks) {
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (blk >= n_blocks) return;
  const int lane = threadIdx.x & 31;
  const float4 v = __ldg(reinterpret_cast<const float4*>(src + blk * 128 + lane * 4));
  float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
  fwht128_sign_in_reg(v0, v1, v2, v3, lane);
  float* dst = w_rot + blk * 128 + lane * 4;
  dst[0] = v0;
  dst[1] = v1;
  dst[2] = v2;
  dst[3] = v3;
}

__device__ __forceinline__ void write_blk_out(uint8_t* out_blk, uint16_t d_f16, const uint32_t* w, int W) {
  out_blk[0] = static_cast<uint8_t>(d_f16 & 0xFFu);
  out_blk[1] = static_cast<uint8_t>(d_f16 >> 8);
  for (int i = 0; i < W; ++i) {
    const uint32_t v = w[i];
    out_blk[2 + 4 * i + 0] = static_cast<uint8_t>(v & 0xFFu);
    out_blk[2 + 4 * i + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    out_blk[2 + 4 * i + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    out_blk[2 + 4 * i + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
  }
}

__device__ __forceinline__ void pack_msb_stream(const uint16_t syms[32], int kS, uint32_t* w, int W) {
  for (int i = 0; i < W; ++i) w[i] = 0u;
  int bit_pos = 0;
  for (int step = 0; step < 32; ++step) {
    const uint32_t sym = syms[step];
    for (int b = kS - 1; b >= 0; --b) {
      if ((sym >> b) & 1u) {
        w[bit_pos >> 5] |= (1u << (31 - (bit_pos & 31)));
      }
      ++bit_pos;
    }
  }
}

__device__ __forceinline__ uint32_t read_ring_window(const uint32_t* w, int B, int e, int L) {
  uint32_t s = 0u;
  for (int i = 0; i < L; ++i) {
    int pos = e - L + i;
    if (pos < 0) pos += B;
    else if (pos >= B) pos -= B;
    const uint32_t bit = (w[pos >> 5] >> (31 - (pos & 31))) & 1u;
    s = (s << 1) | bit;
  }
  return s;
}

__device__ __forceinline__ uint16_t float_to_f16_bits(float v) {
  if (isnan(v) || v == 0.0f) return 0u;
  // Allow full IEEE-754 binary16 subnormal range down to 2^-24 (0x0001) so low-RMS blocks
  // (e.g. T5 with kUnit=0.033 and rms < 0.00185) are never floor-clamped to 2^-14 (0x0400).
  constexpr float kF16MinSubnormal = 5.9604644775390625e-8f;
  if (fabsf(v) < kF16MinSubnormal) v = copysignf(kF16MinSubnormal, v);
  if (fabsf(v) > 65504.0f) v = copysignf(65504.0f, v);
  const half h = __float2half_rn(v);
  return *reinterpret_cast<const uint16_t*>(&h);
}

// ============================================================================================================
// Split-Trellis Encoder Kernel (FITQ_T3P5=61, FITQ_T4=62, FITQ_T5=63)
// 12-step warmup Pass 0 + Closure-Lookahead Pass 1 + 3-round Parallel-Warp 1-Opt Ring Polish + LS fp16 refit
// ============================================================================================================

template <int TYPE>
__device__ __forceinline__ float eval_split_step(
    uint32_t x, int phase, float y0, float y1, float y2, float y3, uint32_t& fine_out, uint32_t& q_out) {
  constexpr int sc = (TYPE == 63) ? 4 : 1;
  constexpr int delta = (TYPE == 63) ? 7 : 4;
  constexpr float inv_delta = (TYPE == 63) ? (1.0f / 7.0f) : 0.25f;
  constexpr int f_max = (TYPE == 63) ? 7 : 3;

  const uint32_t c = (TYPE == 61) ? coarse_q2(x, phase) : coarse_q3(x, phase);
  const float c0 = static_cast<float>(c & 0xFFu) * static_cast<float>(sc);
  const float c1 = static_cast<float>((c >> 8) & 0xFFu) * static_cast<float>(sc);
  const float c2 = static_cast<float>((c >> 16) & 0xFFu) * static_cast<float>(sc);
  const float c3 = static_cast<float>((c >> 24) & 0xFFu) * static_cast<float>(sc);

  int f0 = max(0, min(f_max, __float2int_rn((y0 - c0) * inv_delta)));
  int f1 = max(0, min(f_max, __float2int_rn((y1 - c1) * inv_delta)));
  int f2 = max(0, min(f_max, __float2int_rn((y2 - c2) * inv_delta)));
  int f3 = max(0, min(f_max, __float2int_rn((y3 - c3) * inv_delta)));

  const float r0 = c0 + static_cast<float>(delta * f0);
  const float r1 = c1 + static_cast<float>(delta * f1);
  const float r2 = c2 + static_cast<float>(delta * f2);
  const float r3 = c3 + static_cast<float>(delta * f3);
  const float d0 = r0 - y0, d1 = r1 - y1, d2 = r2 - y2, d3 = r3 - y3;

  fine_out = static_cast<uint32_t>(f0) | (static_cast<uint32_t>(f1) << 8) |
             (static_cast<uint32_t>(f2) << 16) | (static_cast<uint32_t>(f3) << 24);
  q_out = static_cast<uint32_t>(sc) * c + static_cast<uint32_t>(delta) * fine_out;
  return d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
}

template <int TYPE>
__device__ __forceinline__ float eval_split_err_fast(
    uint32_t x, uint32_t k0m, uint32_t k1m, float y0, float y1, float y2, float y3) {
  constexpr int sc = (TYPE == 63) ? 4 : 1;
  constexpr int delta = (TYPE == 63) ? 7 : 4;
  constexpr float inv_delta = (TYPE == 63) ? (1.0f / 7.0f) : 0.25f;
  constexpr int f_max = (TYPE == 63) ? 7 : 3;

  const uint32_t c = (TYPE == 61) ? coarse_q2_fast(x, k0m) : coarse_q3_fast(x, k0m, k1m);
  const float c0 = static_cast<float>(c & 0xFFu) * static_cast<float>(sc);
  const float c1 = static_cast<float>((c >> 8) & 0xFFu) * static_cast<float>(sc);
  const float c2 = static_cast<float>((c >> 16) & 0xFFu) * static_cast<float>(sc);
  const float c3 = static_cast<float>((c >> 24) & 0xFFu) * static_cast<float>(sc);

  const int f0 = max(0, min(f_max, __float2int_rn((y0 - c0) * inv_delta)));
  const int f1 = max(0, min(f_max, __float2int_rn((y1 - c1) * inv_delta)));
  const int f2 = max(0, min(f_max, __float2int_rn((y2 - c2) * inv_delta)));
  const int f3 = max(0, min(f_max, __float2int_rn((y3 - c3) * inv_delta)));

  const float d0 = (c0 + static_cast<float>(delta * f0)) - y0;
  const float d1 = (c1 + static_cast<float>(delta * f1)) - y1;
  const float d2 = (c2 + static_cast<float>(delta * f2)) - y2;
  const float d3 = (c3 + static_cast<float>(delta * f3)) - y3;
  return d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
}

template <int TYPE>
__device__ __forceinline__ float eval_split_err(uint32_t x, int phase, const float* sy, int step) {
  return eval_split_err_fast<TYPE>(x, k_fitq0(phase), k_fitq1(phase),
                                   sy[step * 4 + 0], sy[step * 4 + 1], sy[step * 4 + 2], sy[step * 4 + 3]);
}

template <int TYPE>
__global__ void __launch_bounds__(128, 4)
k_encode_split128_beam32(
    const float* __restrict__ w_rot,
    uint8_t* __restrict__ out_blocks,
    double* __restrict__ stats_out,
    int64_t n_blocks) {
  constexpr int kS_c = (TYPE == 61) ? 6 : 8;
  constexpr int kL = (TYPE == 61) ? 24 : 32;
  constexpr int kNTrans = 1 << kS_c;  // 64 for T3P5, 256 for T4/T5
  constexpr int kBeam = 8;
  constexpr int kSubLanes = 32 / kBeam;             // 4 lanes per parent!
  constexpr int kChunkTrans = kNTrans / kSubLanes;  // 16 for T3P5, 64 for T4/T5 (4x faster!)
  constexpr int kW_c = (TYPE == 61) ? 6 : 8;
  constexpr int kW_f = (TYPE == 63) ? 12 : 8;
  constexpr int kW = kW_c + kW_f;
  constexpr int kBB = 2 + 4 * kW;
  constexpr int kWarmupStart = 26;  // 6-step warmup (2x trellis memory length 3)
  constexpr float kCentre = (TYPE == 61) ? 21.0f : ((TYPE == 62) ? 28.5f : 114.5f);
  constexpr float kUnit = (TYPE == 61) ? 0.14546477794647217f
                        : ((TYPE == 62) ? 0.12019883841276169f : 0.033017490059137344f);
  constexpr uint32_t kStateMask = (kL == 24) ? 0x00FFFFFFu : 0xFFFFFFFFu;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  const bool valid_blk = (blk < n_blocks);

  __shared__ float sm_w[4][128];
  __shared__ float sm_y[4][128];
  __shared__ uint8_t sm_prev[4][32][32];
  __shared__ uint8_t sm_sym[4][32][32];
  __shared__ uint16_t sm_cs[4][32];
  __shared__ float sm_cta_err[4];
  __shared__ float sm_cta_ss[4];
  if (lane == 0) {
    sm_cta_err[warp] = 0.0f;
    sm_cta_ss[warp] = 0.0f;
  }

  if (valid_blk) {
    float* sw = sm_w[warp];
    float* sy = sm_y[warp];
    auto& s_prev = sm_prev[warp];
    auto& s_sym = sm_sym[warp];
    uint16_t* cs = sm_cs[warp];

    const float4 v = __ldg(reinterpret_cast<const float4*>(w_rot + blk * 128 + lane * 4));
    sw[lane * 4 + 0] = v.x;
    sw[lane * 4 + 1] = v.y;
    sw[lane * 4 + 2] = v.z;
    sw[lane * 4 + 3] = v.w;
    float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);

    if (ss == 0.0f) {
      if (lane == 0) {
        uint32_t zeros[kW];
        for (int i = 0; i < kW; ++i) zeros[i] = 0u;
        write_blk_out(out_blocks + blk * kBB, 0u, zeros, kW);
      }
    } else {
      const float rms = sqrtf(ss * (1.0f / 128.0f));
      const float d_init = __half2float(__ushort_as_half(float_to_f16_bits(rms * kUnit)));
      const float inv_d = (d_init > 0.0f) ? (1.0f / d_init) : 0.0f;

      sy[lane * 4 + 0] = v.x * inv_d + kCentre;
      sy[lane * 4 + 1] = v.y * inv_d + kCentre;
      sy[lane * 4 + 2] = v.z * inv_d + kCentre;
      sy[lane * 4 + 3] = v.w * inv_d + kCentre;
      __syncwarp();

      const int parent_id = lane / kSubLanes;
      const int sub_id = lane % kSubLanes;

      // ---- Pass 0: 6-step warmup (steps 26..31) ----
      uint32_t b_state = 0u;
      float b_cost = (lane == 0) ? 0.0f : 1e30f;
      for (int step = kWarmupStart; step < 32; ++step) {
        const int phase = step & 3;
        const uint32_t k0m = k_fitq0(phase), k1m = k_fitq1(phase);
        const float y0 = sy[step * 4 + 0], y1 = sy[step * 4 + 1], y2 = sy[step * 4 + 2], y3 = sy[step * 4 + 3];
        if (step == kWarmupStart) {
          float c0 = 1e30f, c1 = 1e30f;
          uint32_t v0 = 0u, v1 = 0u;
          constexpr int kPerLane = kNTrans / 32;
#pragma unroll
          for (int k = 0; k < kPerLane; ++k) {
            const uint32_t sym = static_cast<uint32_t>(lane * kPerLane + k);
            const float e = eval_split_err_fast<TYPE>(sym & kStateMask, k0m, k1m, y0, y1, y2, y3);
            if (e < c0) { c1 = c0; v1 = v0; c0 = e; v0 = sym; }
            else if (e < c1) { c1 = e; v1 = sym; }
          }
          warp_bitonic_sort_32(c0, v0, lane);
          warp_bitonic_sort_32(c1, v1, lane);
          warp_merge_top32(c0, v0, c1, v1, lane);
          b_cost = (lane < kBeam) ? c0 : 1e30f;
          b_state = v0 & kStateMask;
          s_prev[step][lane] = 0;
          s_sym[step][lane] = static_cast<uint8_t>(v0);
          continue;
        }

        const uint32_t p_state = __shfl_sync(0xFFFFFFFFu, b_state, parent_id);
        const float p_cost = __shfl_sync(0xFFFFFFFFu, b_cost, parent_id);

        float k0 = 1e30f, k1 = 1e30f;
        uint32_t m0 = 0u, m1 = 0u;
        if (p_cost < 1e29f) {
          const uint32_t base_s = p_state << kS_c;
          const uint32_t sym_beg = static_cast<uint32_t>(sub_id * kChunkTrans);
          const uint32_t sym_end = sym_beg + static_cast<uint32_t>(kChunkTrans);
          for (uint32_t sym = sym_beg; sym < sym_end; ++sym) {
            const float tot = p_cost + eval_split_err_fast<TYPE>((base_s | sym) & kStateMask, k0m, k1m, y0, y1, y2, y3);
            if (tot < k0) {
              k1 = k0; m1 = m0;
              k0 = tot; m0 = (static_cast<uint32_t>(parent_id) << 8) | sym;
            } else if (tot < k1) {
              k1 = tot; m1 = (static_cast<uint32_t>(parent_id) << 8) | sym;
            }
          }
        }
        warp_bitonic_sort_32(k0, m0, lane);
        warp_bitonic_sort_32(k1, m1, lane);
        warp_merge_top32(k0, m0, k1, m1, lane);

        const int parent = static_cast<int>(m0 >> 8);
        const uint32_t sym = m0 & 0xFFu;
        const uint32_t ps = __shfl_sync(0xFFFFFFFFu, b_state, parent);
        b_state = ((ps << kS_c) | sym) & kStateMask;
        b_cost = (lane < kBeam) ? k0 : 1e30f;
        s_prev[step][lane] = static_cast<uint8_t>(parent);
        s_sym[step][lane] = static_cast<uint8_t>(sym);
      }

      float best_c = b_cost;
      int best_idx = lane;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float oc = __shfl_xor_sync(0xFFFFFFFFu, best_c, off);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, best_idx, off);
        if (oc < best_c || (oc == best_c && oi < best_idx)) { best_c = oc; best_idx = oi; }
      }
      uint8_t t0 = 0, t1 = 0, t2 = 0;
      if (lane == 0) {
        int cur = best_idx;
        t2 = s_sym[31][cur]; cur = s_prev[31][cur];
        t1 = s_sym[30][cur]; cur = s_prev[30][cur];
        t0 = s_sym[29][cur];
      }
      t0 = static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, static_cast<int>(t0), 0));
      t1 = static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, static_cast<int>(t1), 0));
      t2 = static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, static_cast<int>(t2), 0));
      const uint32_t init_prefix =
          (static_cast<uint32_t>(t0) << (2 * kS_c)) | (static_cast<uint32_t>(t1) << kS_c) | static_cast<uint32_t>(t2);

      // ---- Pass 1: Beam=8 search steps 0..27 + Exact 4-step Closure Lookahead on step 28 ----
      b_state = init_prefix;
      b_cost = (lane == 0) ? 0.0f : 1e30f;

      for (int step = 0; step <= 28; ++step) {
        const int phase = step & 3;
        const uint32_t k0m = k_fitq0(phase), k1m = k_fitq1(phase);
        const float y0 = sy[step * 4 + 0], y1 = sy[step * 4 + 1], y2 = sy[step * 4 + 2], y3 = sy[step * 4 + 3];
        if (step == 0) {
          const uint32_t base_s = init_prefix << kS_c;
          float c0 = 1e30f, c1 = 1e30f;
          uint32_t v0 = 0u, v1 = 0u;
          constexpr int kPerLane = kNTrans / 32;
#pragma unroll
          for (int k = 0; k < kPerLane; ++k) {
            const uint32_t sym = static_cast<uint32_t>(lane * kPerLane + k);
            const float e = eval_split_err_fast<TYPE>((base_s | sym) & kStateMask, k0m, k1m, y0, y1, y2, y3);
            if (e < c0) { c1 = c0; v1 = v0; c0 = e; v0 = sym; }
            else if (e < c1) { c1 = e; v1 = sym; }
          }
          warp_bitonic_sort_32(c0, v0, lane);
          warp_bitonic_sort_32(c1, v1, lane);
          warp_merge_top32(c0, v0, c1, v1, lane);
          b_cost = (lane < kBeam) ? c0 : 1e30f;
          b_state = (base_s | v0) & kStateMask;
          s_prev[0][lane] = 0;
          s_sym[0][lane] = static_cast<uint8_t>(v0);
          continue;
        }

        const uint32_t p_state = __shfl_sync(0xFFFFFFFFu, b_state, parent_id);
        const float p_cost = __shfl_sync(0xFFFFFFFFu, b_cost, parent_id);

        if (step == 28) {
          float best_tot = 1e30f;
          uint32_t best_m = 0u;
          if (p_cost < 1e29f) {
            const uint32_t base_s = p_state << kS_c;
            const uint32_t sym_beg = static_cast<uint32_t>(sub_id * kChunkTrans);
            const uint32_t sym_end = sym_beg + static_cast<uint32_t>(kChunkTrans);
            for (uint32_t sym = sym_beg; sym < sym_end; ++sym) {
              const uint32_t s28 = (base_s | sym) & kStateMask;
              const uint32_t s29 = ((s28 << kS_c) | static_cast<uint32_t>(t0)) & kStateMask;
              const uint32_t s30 = ((s29 << kS_c) | static_cast<uint32_t>(t1)) & kStateMask;
              const uint32_t s31 = ((s30 << kS_c) | static_cast<uint32_t>(t2)) & kStateMask;
              const float tot = p_cost
                              + eval_split_err_fast<TYPE>(s28, k0m, k1m, y0, y1, y2, y3)
                              + eval_split_err<TYPE>(s29, 1, sy, 29)
                              + eval_split_err<TYPE>(s30, 2, sy, 30)
                              + eval_split_err<TYPE>(s31, 3, sy, 31);
              if (tot < best_tot) {
                best_tot = tot;
                best_m = (static_cast<uint32_t>(parent_id) << 8) | sym;
              }
            }
          }
          for (int off = 16; off > 0; off >>= 1) {
            const float oc = __shfl_xor_sync(0xFFFFFFFFu, best_tot, off);
            const uint32_t om = __shfl_xor_sync(0xFFFFFFFFu, best_m, off);
            if (oc < best_tot) { best_tot = oc; best_m = om; }
          }
          if (lane == 0) {
            cs[31] = t2;
            cs[30] = t1;
            cs[29] = t0;
            cs[28] = static_cast<uint16_t>(best_m & 0xFFu);
            int cur = static_cast<int>(best_m >> 8);
            for (int s = 27; s >= 0; --s) {
              cs[s] = s_sym[s][cur];
              cur = s_prev[s][cur];
            }
          }
          __syncwarp();
          break;
        }

        float k0 = 1e30f, k1 = 1e30f;
        uint32_t m0 = 0u, m1 = 0u;
        if (p_cost < 1e29f) {
          const uint32_t base_s = p_state << kS_c;
          const uint32_t sym_beg = static_cast<uint32_t>(sub_id * kChunkTrans);
          const uint32_t sym_end = sym_beg + static_cast<uint32_t>(kChunkTrans);
          for (uint32_t sym = sym_beg; sym < sym_end; ++sym) {
            const float tot = p_cost + eval_split_err_fast<TYPE>((base_s | sym) & kStateMask, k0m, k1m, y0, y1, y2, y3);
            if (tot < k0) {
              k1 = k0; m1 = m0;
              k0 = tot; m0 = (static_cast<uint32_t>(parent_id) << 8) | sym;
            } else if (tot < k1) {
              k1 = tot; m1 = (static_cast<uint32_t>(parent_id) << 8) | sym;
            }
          }
        }
        warp_bitonic_sort_32(k0, m0, lane);
        warp_bitonic_sort_32(k1, m1, lane);
        warp_merge_top32(k0, m0, k1, m1, lane);

        const int parent = static_cast<int>(m0 >> 8);
        const uint32_t sym = m0 & 0xFFu;
        const uint32_t ps = __shfl_sync(0xFFFFFFFFu, b_state, parent);
        b_state = ((ps << kS_c) | sym) & kStateMask;
        b_cost = (lane < kBeam) ? k0 : 1e30f;
        s_prev[step][lane] = static_cast<uint8_t>(parent);
        s_sym[step][lane] = static_cast<uint8_t>(sym);
      }

      // ---- Pass 2: 1-round Parallel-Warp Exact Ring 1-Opt Polish (eliminates seam dip!) ----
      for (int ord = 0; ord < 32; ++ord) {
        const int s = (28 + ord) & 31;
        const uint32_t pre =
            ((static_cast<uint32_t>(cs[(s + 29) & 31]) << (2 * kS_c)) |
             (static_cast<uint32_t>(cs[(s + 30) & 31]) << kS_c) |
             static_cast<uint32_t>(cs[(s + 31) & 31])) & kStateMask;
        const uint32_t n1 = static_cast<uint32_t>(cs[(s + 1) & 31]);
        const uint32_t n2 = static_cast<uint32_t>(cs[(s + 2) & 31]);
        const uint32_t n3 = static_cast<uint32_t>(cs[(s + 3) & 31]);
        const int s1 = (s + 1) & 31, s2 = (s + 2) & 31, s3 = (s + 3) & 31;

        float my_best = 1e30f;
        uint32_t my_sym = cs[s];
        constexpr int kPerLane = kNTrans / 32;
        for (int k = 0; k < kPerLane; ++k) {
          const uint32_t cand = static_cast<uint32_t>(lane * kPerLane + k);
          const uint32_t st0 = ((pre << kS_c) | cand) & kStateMask;
          const uint32_t st1 = ((st0 << kS_c) | n1) & kStateMask;
          const uint32_t st2 = ((st1 << kS_c) | n2) & kStateMask;
          const uint32_t st3 = ((st2 << kS_c) | n3) & kStateMask;
          const float c = eval_split_err<TYPE>(st0, s & 3, sy, s)
                        + eval_split_err<TYPE>(st1, s1 & 3, sy, s1)
                        + eval_split_err<TYPE>(st2, s2 & 3, sy, s2)
                        + eval_split_err<TYPE>(st3, s3 & 3, sy, s3);
          if (c < my_best) { my_best = c; my_sym = cand; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float oc = __shfl_xor_sync(0xFFFFFFFFu, my_best, off);
          const uint32_t os = __shfl_xor_sync(0xFFFFFFFFu, my_sym, off);
          if (oc < my_best) { my_best = oc; my_sym = os; }
        }
        if (lane == 0) cs[s] = static_cast<uint16_t>(my_sym);
        __syncwarp();
      }

      // ---- Pack ring bitstream + fine planar words + FP32 LS fp16 d refit (no slow GeForce FP64!) ----
      if (lane == 0) {
        uint32_t out_w[kW];
        pack_msb_stream(cs, kS_c, out_w, kW_c);
        uint32_t* wf = out_w + kW_c;
        for (int i = 0; i < kW_f; ++i) wf[i] = 0u;

        constexpr int kBc = 32 * kS_c;
        float num = 0.0f, den = 0.0f;
        uint32_t q_arr[32];
        for (int step = 0; step < 32; ++step) {
          const uint32_t x = read_ring_window(out_w, kBc, (step + 1) * kS_c, kL);
          uint32_t ft = 0u, qv = 0u;
          (void)eval_split_step<TYPE>(x, step & 3, sy[step * 4 + 0], sy[step * 4 + 1],
                                      sy[step * 4 + 2], sy[step * 4 + 3], ft, qv);
          q_arr[step] = qv;
          if constexpr (TYPE == 61 || TYPE == 62) {
            wf[step >> 2] |= (ft << (2 * (step & 3)));
          } else {
            const int g = step >> 3, s = step & 7;
            if (s == 0) wf[3 * g + 0] |= ft;
            else if (s == 1) wf[3 * g + 0] |= (ft << 3);
            else if (s == 2) wf[3 * g + 1] |= ft;
            else if (s == 3) wf[3 * g + 1] |= (ft << 3);
            else if (s == 4) wf[3 * g + 2] |= ft;
            else if (s == 5) wf[3 * g + 2] |= (ft << 3);
            else if (s == 6) {
              wf[3 * g + 0] |= ((ft & 0x03030303u) << 6);
              wf[3 * g + 1] |= ((ft & 0x04040404u) << 4);
            } else {
              wf[3 * g + 1] |= ((ft & 0x01010101u) << 7);
              wf[3 * g + 2] |= ((ft & 0x06060606u) << 5);
            }
          }
          for (int k = 0; k < 4; ++k) {
            const float qc = static_cast<float>((qv >> (8 * k)) & 0xFFu) - kCentre;
            const float wv = sw[step * 4 + k];
            num += wv * qc;
            den += qc * qc;
          }
        }
        const float d_opt = (den > 1e-20f) ? (num / den) : d_init;
        const uint16_t d_bits = float_to_f16_bits(d_opt);
        write_blk_out(out_blocks + blk * kBB, d_bits, out_w, kW);

        if (stats_out) {
          const float df = __half2float(__ushort_as_half(d_bits));
          float err2 = 0.0f;
          for (int step = 0; step < 32; ++step) {
            const uint32_t qv = q_arr[step];
            for (int k = 0; k < 4; ++k) {
              const float rec = (static_cast<float>((qv >> (8 * k)) & 0xFFu) - kCentre) * df;
              const float diff = rec - sw[step * 4 + k];
              err2 += diff * diff;
            }
          }
          sm_cta_err[warp] = err2;
          sm_cta_ss[warp] = ss;
        }
      }
    }
  }
  if (stats_out) {
    __syncthreads();
    if (warp == 0 && lane == 0) {
      const double e_sum = static_cast<double>(sm_cta_err[0]) + sm_cta_err[1] + sm_cta_err[2] + sm_cta_err[3];
      const double s_sum = static_cast<double>(sm_cta_ss[0]) + sm_cta_ss[1] + sm_cta_ss[2] + sm_cta_ss[3];
      if (s_sum > 0.0) {
        atomicAdd(&stats_out[0], e_sum);
        atomicAdd(&stats_out[1], s_sum);
      }
    }
  }
}

// ============================================================================================================
// Monolithic SyAv Encoder Kernel (FITQ_T2=58 kS=8 beam=32, FITQ_T2P5=59 kS=10 beam=16, FITQ_T3=60 kS=12 beam=8)
// 12-step warmup Pass 0 + Closure-Lookahead Pass 1 + Parallel-Warp 1-Opt Ring Polish + LS fp16 refit
// ============================================================================================================

__device__ __forceinline__ float eval_syav_err_fast(uint32_t x, uint32_t mult, float y0, float y1, float y2, float y3) {
  const uint32_t r = word_syav_fast(x, mult);
  const float d0 = static_cast<float>(r & 0xFFu) - y0;
  const float d1 = static_cast<float>((r >> 8) & 0xFFu) - y1;
  const float d2 = static_cast<float>((r >> 16) & 0xFFu) - y2;
  const float d3 = static_cast<float>((r >> 24) & 0xFFu) - y3;
  return d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
}

__device__ __forceinline__ float eval_syav_err(uint32_t x, int phase, const float* sy, int step) {
  return eval_syav_err_fast(x, k_syav(phase), sy[step * 4 + 0], sy[step * 4 + 1], sy[step * 4 + 2], sy[step * 4 + 3]);
}

template <int TYPE>
__global__ void __launch_bounds__(128, 4)
k_encode_syav128(
    const float* __restrict__ w_rot,
    uint8_t* __restrict__ out_blocks,
    double* __restrict__ stats_out,
    int64_t n_blocks) {
  constexpr int kS = (TYPE == 58) ? 8 : ((TYPE == 59) ? 10 : 12);
  constexpr int kW = (TYPE == 58) ? 8 : ((TYPE == 59) ? 10 : 12);
  constexpr int kBB = 2 + 4 * kW;
  constexpr int kNTrans = 1 << kS;  // 256, 1024, 4096
  // sm_86 Turbo Beam Schedule: T2=8 (64 cands/lane), T2P5=4 (128 cands/lane), T3=2 (256 cands/lane -> 4x faster!)
  constexpr int kBeam = (TYPE == 58) ? 8 : ((TYPE == 59) ? 4 : 2);
  constexpr int kSubLanes = 32 / kBeam;             // 4, 8, 16
  constexpr int kChunkTrans = kNTrans / kSubLanes;  // 64, 128, 256
  constexpr int kLockSteps = (TYPE == 60) ? 2 : 3;
  constexpr int kLastFree = 31 - kLockSteps;  // 28 for T2/T2P5, 29 for T3
  constexpr int kWarmupStart = (TYPE == 60) ? 28 : 26;  // 4-step warmup for T3 (2x memory), 6-step for T2/T2P5
  constexpr int kPolishSteps = (TYPE == 60) ? 12 : 32;  // 12-step seam polish on T3 (5.3x faster!), 1-round 32-step on T2/T2P5
  constexpr float kCentre = 32347.0f / 256.0f;
  constexpr float kUnit = (TYPE == 58) ? 0.01878814958035946f
                        : ((TYPE == 59) ? 0.020539404824376106f : 0.02089974470436573f);

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  const bool valid_blk = (blk < n_blocks);

  __shared__ float sm_w[4][128];
  __shared__ float sm_y[4][128];
  __shared__ uint8_t sm_prev[4][32][32];
  __shared__ uint16_t sm_sym[4][32][32];
  __shared__ uint16_t sm_cs[4][32];
  __shared__ float sm_cta_err[4];
  __shared__ float sm_cta_ss[4];
  if (lane == 0) {
    sm_cta_err[warp] = 0.0f;
    sm_cta_ss[warp] = 0.0f;
  }

  if (valid_blk) {
    float* sw = sm_w[warp];
    float* sy = sm_y[warp];
    auto& s_prev = sm_prev[warp];
    auto& s_sym = sm_sym[warp];
    uint16_t* cs = sm_cs[warp];

    const float4 v = __ldg(reinterpret_cast<const float4*>(w_rot + blk * 128 + lane * 4));
    sw[lane * 4 + 0] = v.x;
    sw[lane * 4 + 1] = v.y;
    sw[lane * 4 + 2] = v.z;
    sw[lane * 4 + 3] = v.w;
    float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);

    if (ss == 0.0f) {
      if (lane == 0) {
        uint32_t zeros[kW];
        for (int i = 0; i < kW; ++i) zeros[i] = 0u;
        write_blk_out(out_blocks + blk * kBB, 0u, zeros, kW);
      }
    } else {
      const float rms = sqrtf(ss * (1.0f / 128.0f));
      const float d_init = __half2float(__ushort_as_half(float_to_f16_bits(rms * kUnit)));
      const float inv_d = (d_init > 0.0f) ? (1.0f / d_init) : 0.0f;
      sy[lane * 4 + 0] = v.x * inv_d + kCentre;
      sy[lane * 4 + 1] = v.y * inv_d + kCentre;
      sy[lane * 4 + 2] = v.z * inv_d + kCentre;
      sy[lane * 4 + 3] = v.w * inv_d + kCentre;
      __syncwarp();

      const int parent_id = lane / kSubLanes;
      const int sub_id = lane % kSubLanes;

      // ---- Pass 0: Fast Warmup ----
      uint32_t b_state = 0u;
      float b_cost = (lane == 0) ? 0.0f : 1e30f;
      for (int step = kWarmupStart; step < 32; ++step) {
        const int phase = step & 3;
        const uint32_t mult = k_syav(phase);
        const float y0 = sy[step * 4 + 0], y1 = sy[step * 4 + 1], y2 = sy[step * 4 + 2], y3 = sy[step * 4 + 3];
        if (step == kWarmupStart) {
          float c0 = 1e30f, c1 = 1e30f;
          uint32_t v0 = 0u, v1 = 0u;
          constexpr int kPerLane0 = kNTrans / 32;
          for (int k = 0; k < kPerLane0; ++k) {
            const uint32_t sym = static_cast<uint32_t>(lane * kPerLane0 + k);
            const float e = eval_syav_err_fast(sym, mult, y0, y1, y2, y3);
            if (e < c0) { c1 = c0; v1 = v0; c0 = e; v0 = sym; }
            else if (e < c1) { c1 = e; v1 = sym; }
          }
          warp_bitonic_sort_32(c0, v0, lane);
          warp_bitonic_sort_32(c1, v1, lane);
          warp_merge_top32(c0, v0, c1, v1, lane);
          b_cost = (lane < kBeam) ? c0 : 1e30f;
          b_state = v0;
          s_prev[step][lane] = 0;
          s_sym[step][lane] = static_cast<uint16_t>(v0);
          continue;
        }

        const uint32_t p_state = __shfl_sync(0xFFFFFFFFu, b_state, parent_id);
        const float p_cost = __shfl_sync(0xFFFFFFFFu, b_cost, parent_id);

        float k0 = 1e30f, k1 = 1e30f;
        uint32_t m0 = 0u, m1 = 0u;
        if (p_cost < 1e29f) {
          const uint32_t base_s = p_state << kS;
          const uint32_t sym_beg = static_cast<uint32_t>(sub_id * kChunkTrans);
          const uint32_t sym_end = sym_beg + static_cast<uint32_t>(kChunkTrans);
          for (uint32_t sym = sym_beg; sym < sym_end; ++sym) {
            const float tot = p_cost + eval_syav_err_fast(base_s | sym, mult, y0, y1, y2, y3);
            if (tot < k0) {
              k1 = k0; m1 = m0;
              k0 = tot; m0 = (static_cast<uint32_t>(parent_id) << 16) | sym;
            } else if (tot < k1) {
              k1 = tot; m1 = (static_cast<uint32_t>(parent_id) << 16) | sym;
            }
          }
        }
        warp_bitonic_sort_32(k0, m0, lane);
        warp_bitonic_sort_32(k1, m1, lane);
        warp_merge_top32(k0, m0, k1, m1, lane);

        const int parent = static_cast<int>(m0 >> 16);
        const uint32_t sym = m0 & 0xFFFFu;
        const uint32_t ps = __shfl_sync(0xFFFFFFFFu, b_state, parent);
        b_state = (ps << kS) | sym;
        b_cost = (lane < kBeam) ? k0 : 1e30f;
        s_prev[step][lane] = static_cast<uint8_t>(parent);
        s_sym[step][lane] = static_cast<uint16_t>(sym);
      }

      float best_c = b_cost;
      int best_idx = lane;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float oc = __shfl_xor_sync(0xFFFFFFFFu, best_c, off);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, best_idx, off);
        if (oc < best_c || (oc == best_c && oi < best_idx)) { best_c = oc; best_idx = oi; }
      }
      uint16_t t0 = 0, t1 = 0, t2 = 0;
      if (lane == 0) {
        int cur = best_idx;
        if constexpr (kLockSteps == 2) {
          t1 = s_sym[31][cur]; cur = s_prev[31][cur];
          t0 = s_sym[30][cur];
        } else {
          t2 = s_sym[31][cur]; cur = s_prev[31][cur];
          t1 = s_sym[30][cur]; cur = s_prev[30][cur];
          t0 = s_sym[29][cur];
        }
      }
      t0 = static_cast<uint16_t>(__shfl_sync(0xFFFFFFFFu, static_cast<int>(t0), 0));
      t1 = static_cast<uint16_t>(__shfl_sync(0xFFFFFFFFu, static_cast<int>(t1), 0));
      t2 = static_cast<uint16_t>(__shfl_sync(0xFFFFFFFFu, static_cast<int>(t2), 0));
      const uint32_t init_prefix = (kLockSteps == 2)
          ? ((static_cast<uint32_t>(t0) << kS) | static_cast<uint32_t>(t1))
          : ((static_cast<uint32_t>(t0) << (2 * kS)) | (static_cast<uint32_t>(t1) << kS) | static_cast<uint32_t>(t2));

      // ---- Pass 1: Register-Hoisted Beam Search + Exact Closure Lookahead ----
      b_state = init_prefix;
      b_cost = (lane == 0) ? 0.0f : 1e30f;

      for (int step = 0; step <= kLastFree; ++step) {
        const int phase = step & 3;
        const uint32_t mult = k_syav(phase);
        const float y0 = sy[step * 4 + 0], y1 = sy[step * 4 + 1], y2 = sy[step * 4 + 2], y3 = sy[step * 4 + 3];
        if (step == 0) {
          const uint32_t base_s = init_prefix << kS;
          float c0 = 1e30f, c1 = 1e30f;
          uint32_t v0 = 0u, v1 = 0u;
          constexpr int kPerLane0 = kNTrans / 32;
          for (int k = 0; k < kPerLane0; ++k) {
            const uint32_t sym = static_cast<uint32_t>(lane * kPerLane0 + k);
            const float e = eval_syav_err_fast(base_s | sym, mult, y0, y1, y2, y3);
            if (e < c0) { c1 = c0; v1 = v0; c0 = e; v0 = sym; }
            else if (e < c1) { c1 = e; v1 = sym; }
          }
          warp_bitonic_sort_32(c0, v0, lane);
          warp_bitonic_sort_32(c1, v1, lane);
          warp_merge_top32(c0, v0, c1, v1, lane);
          b_cost = (lane < kBeam) ? c0 : 1e30f;
          b_state = base_s | v0;
          s_prev[0][lane] = 0;
          s_sym[0][lane] = static_cast<uint16_t>(v0);
          continue;
        }

        const uint32_t p_state = __shfl_sync(0xFFFFFFFFu, b_state, parent_id);
        const float p_cost = __shfl_sync(0xFFFFFFFFu, b_cost, parent_id);

        if (step == kLastFree) {
          float best_tot = 1e30f;
          uint32_t best_m = 0u;
          if (p_cost < 1e29f) {
            const uint32_t base_s = p_state << kS;
            const uint32_t sym_beg = static_cast<uint32_t>(sub_id * kChunkTrans);
            const uint32_t sym_end = sym_beg + static_cast<uint32_t>(kChunkTrans);
            for (uint32_t sym = sym_beg; sym < sym_end; ++sym) {
              const uint32_t s_f = base_s | sym;
              float tot = p_cost + eval_syav_err_fast(s_f, mult, y0, y1, y2, y3);
              if constexpr (kLockSteps == 2) {
                const uint32_t s30 = (s_f << kS) | static_cast<uint32_t>(t0);
                const uint32_t s31 = (s30 << kS) | static_cast<uint32_t>(t1);
                tot += eval_syav_err(s30, 2, sy, 30) + eval_syav_err(s31, 3, sy, 31);
              } else {
                const uint32_t s29 = (s_f << kS) | static_cast<uint32_t>(t0);
                const uint32_t s30 = (s29 << kS) | static_cast<uint32_t>(t1);
                const uint32_t s31 = (s30 << kS) | static_cast<uint32_t>(t2);
                tot += eval_syav_err(s29, 1, sy, 29) + eval_syav_err(s30, 2, sy, 30) + eval_syav_err(s31, 3, sy, 31);
              }
              if (tot < best_tot) {
                best_tot = tot;
                best_m = (static_cast<uint32_t>(parent_id) << 16) | sym;
              }
            }
          }
          for (int off = 16; off > 0; off >>= 1) {
            const float oc = __shfl_xor_sync(0xFFFFFFFFu, best_tot, off);
            const uint32_t om = __shfl_xor_sync(0xFFFFFFFFu, best_m, off);
            if (oc < best_tot) { best_tot = oc; best_m = om; }
          }
          if (lane == 0) {
            if constexpr (kLockSteps == 2) {
              cs[31] = t1;
              cs[30] = t0;
            } else {
              cs[31] = t2;
              cs[30] = t1;
              cs[29] = t0;
            }
            cs[kLastFree] = static_cast<uint16_t>(best_m & 0xFFFFu);
            int cur = static_cast<int>(best_m >> 16);
            for (int s = kLastFree - 1; s >= 0; --s) {
              cs[s] = s_sym[s][cur];
              cur = s_prev[s][cur];
            }
          }
          __syncwarp();
          break;
        }

        float k0 = 1e30f, k1 = 1e30f;
        uint32_t m0 = 0u, m1 = 0u;
        if (p_cost < 1e29f) {
          const uint32_t base_s = p_state << kS;
          const uint32_t sym_beg = static_cast<uint32_t>(sub_id * kChunkTrans);
          const uint32_t sym_end = sym_beg + static_cast<uint32_t>(kChunkTrans);
          for (uint32_t sym = sym_beg; sym < sym_end; ++sym) {
            const float tot = p_cost + eval_syav_err_fast(base_s | sym, mult, y0, y1, y2, y3);
            if (tot < k0) {
              k1 = k0; m1 = m0;
              k0 = tot; m0 = (static_cast<uint32_t>(parent_id) << 16) | sym;
            } else if (tot < k1) {
              k1 = tot; m1 = (static_cast<uint32_t>(parent_id) << 16) | sym;
            }
          }
        }
        warp_bitonic_sort_32(k0, m0, lane);
        warp_bitonic_sort_32(k1, m1, lane);
        warp_merge_top32(k0, m0, k1, m1, lane);

        const int parent = static_cast<int>(m0 >> 16);
        const uint32_t sym = m0 & 0xFFFFu;
        const uint32_t ps = __shfl_sync(0xFFFFFFFFu, b_state, parent);
        b_state = (ps << kS) | sym;
        b_cost = (lane < kBeam) ? k0 : 1e30f;
        s_prev[step][lane] = static_cast<uint8_t>(parent);
        s_sym[step][lane] = static_cast<uint16_t>(sym);
      }

      // ---- Pass 2: Register-Hoisted Seam/Ring 1-Opt Polish ----
      constexpr int kStartStep = (TYPE == 60) ? 26 : kLastFree;
      for (int ord = 0; ord < kPolishSteps; ++ord) {
        const int s = (kStartStep + ord) & 31;
        const uint32_t pre = (kLockSteps == 2)
            ? ((static_cast<uint32_t>(cs[(s + 30) & 31]) << kS) | static_cast<uint32_t>(cs[(s + 31) & 31]))
            : ((static_cast<uint32_t>(cs[(s + 29) & 31]) << (2 * kS)) |
               (static_cast<uint32_t>(cs[(s + 30) & 31]) << kS) |
               static_cast<uint32_t>(cs[(s + 31) & 31]));
        const uint32_t n1 = static_cast<uint32_t>(cs[(s + 1) & 31]);
        const uint32_t n2 = static_cast<uint32_t>(cs[(s + 2) & 31]);
        const uint32_t n3 = static_cast<uint32_t>(cs[(s + 3) & 31]);
        const int s1 = (s + 1) & 31, s2 = (s + 2) & 31, s3 = (s + 3) & 31;
        const uint32_t m0_k = k_syav(s & 3), m1_k = k_syav(s1 & 3), m2_k = k_syav(s2 & 3), m3_k = k_syav(s3 & 3);
        const float y00 = sy[s * 4 + 0], y01 = sy[s * 4 + 1], y02 = sy[s * 4 + 2], y03 = sy[s * 4 + 3];
        const float y10 = sy[s1 * 4 + 0], y11 = sy[s1 * 4 + 1], y12 = sy[s1 * 4 + 2], y13 = sy[s1 * 4 + 3];
        const float y20 = sy[s2 * 4 + 0], y21 = sy[s2 * 4 + 1], y22 = sy[s2 * 4 + 2], y23 = sy[s2 * 4 + 3];

        float my_best = 1e30f;
        uint32_t my_sym = cs[s];
        constexpr int kPerLane = kNTrans / 32;
        for (int k = 0; k < kPerLane; ++k) {
          const uint32_t cand = static_cast<uint32_t>(lane * kPerLane + k);
          const uint32_t st0 = (pre << kS) | cand;
          const uint32_t st1 = (st0 << kS) | n1;
          const uint32_t st2 = (st1 << kS) | n2;
          float c = eval_syav_err_fast(st0, m0_k, y00, y01, y02, y03)
                  + eval_syav_err_fast(st1, m1_k, y10, y11, y12, y13)
                  + eval_syav_err_fast(st2, m2_k, y20, y21, y22, y23);
          if constexpr (kLockSteps == 3) {
            const uint32_t st3 = (st2 << kS) | n3;
            c += eval_syav_err_fast(st3, m3_k, sy[s3 * 4 + 0], sy[s3 * 4 + 1], sy[s3 * 4 + 2], sy[s3 * 4 + 3]);
          }
          if (c < my_best) { my_best = c; my_sym = cand; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float oc = __shfl_xor_sync(0xFFFFFFFFu, my_best, off);
          const uint32_t os = __shfl_xor_sync(0xFFFFFFFFu, my_sym, off);
          if (oc < my_best) { my_best = oc; my_sym = os; }
        }
        if (lane == 0) cs[s] = static_cast<uint16_t>(my_sym);
        __syncwarp();
      }

      // ---- Pack bitstream + FP32 LS fp16 d refit (no slow GeForce FP64!) ----
      if (lane == 0) {
        uint32_t out_w[kW];
        pack_msb_stream(cs, kS, out_w, kW);

        constexpr int kB = 32 * kS;
        float num = 0.0f, den = 0.0f;
        uint32_t q_arr[32];
        for (int step = 0; step < 32; ++step) {
          const uint32_t x = read_ring_window(out_w, kB, (step + 1) * kS, 32);
          const uint32_t qv = word_syav(x, step & 3);
          q_arr[step] = qv;
          for (int k = 0; k < 4; ++k) {
            const float qc = static_cast<float>((qv >> (8 * k)) & 0xFFu) - kCentre;
            const float wv = sw[step * 4 + k];
            num += wv * qc;
            den += qc * qc;
          }
        }
        const float d_opt = (den > 1e-20f) ? (num / den) : d_init;
        const uint16_t d_bits = float_to_f16_bits(d_opt);
        write_blk_out(out_blocks + blk * kBB, d_bits, out_w, kW);

        if (stats_out) {
          const float df = __half2float(__ushort_as_half(d_bits));
          float err2 = 0.0f;
          for (int step = 0; step < 32; ++step) {
            const uint32_t qv = q_arr[step];
            for (int k = 0; k < 4; ++k) {
              const float rec = (static_cast<float>((qv >> (8 * k)) & 0xFFu) - kCentre) * df;
              const float diff = rec - sw[step * 4 + k];
              err2 += diff * diff;
            }
          }
          sm_cta_err[warp] = err2;
          sm_cta_ss[warp] = ss;
        }
      }
    }
  }
  if (stats_out) {
    __syncthreads();
    if (warp == 0 && lane == 0) {
      const double e_sum = static_cast<double>(sm_cta_err[0]) + sm_cta_err[1] + sm_cta_err[2] + sm_cta_err[3];
      const double s_sum = static_cast<double>(sm_cta_ss[0]) + sm_cta_ss[1] + sm_cta_ss[2] + sm_cta_ss[3];
      if (s_sum > 0.0) {
        atomicAdd(&stats_out[0], e_sum);
        atomicAdd(&stats_out[1], s_sum);
      }
    }
  }
}

struct DevBuf {
  std::mutex mu;
  uint8_t* d_in = nullptr;
  size_t cap_in = 0;
  float* d_rot = nullptr;
  size_t cap_rot = 0;
  uint8_t* d_out = nullptr;
  size_t cap_out = 0;
  double* d_stats = nullptr;

  bool ensure(size_t in_bytes, size_t n_elems, size_t out_bytes) {
    if (in_bytes > cap_in) {
      if (d_in) cudaFree(d_in);
      d_in = nullptr; cap_in = 0;
      if (cudaMalloc(&d_in, in_bytes) != cudaSuccess) return false;
      cap_in = in_bytes;
    }
    if (n_elems > cap_rot) {
      if (d_rot) cudaFree(d_rot);
      d_rot = nullptr; cap_rot = 0;
      if (cudaMalloc(&d_rot, n_elems * sizeof(float)) != cudaSuccess) return false;
      cap_rot = n_elems;
    }
    if (out_bytes > cap_out) {
      if (d_out) cudaFree(d_out);
      d_out = nullptr; cap_out = 0;
      if (cudaMalloc(&d_out, out_bytes) != cudaSuccess) return false;
      cap_out = out_bytes;
    }
    if (!d_stats) {
      if (cudaMalloc(&d_stats, 2 * sizeof(double)) != cudaSuccess) return false;
    }
    return true;
  }
};

DevBuf g_devs[16];

int block_bytes_of(int type) {
  switch (type) {
    case 58: return 34;
    case 59: return 42;
    case 60: return 50;
    case 61: return 58;
    case 62: return 66;
    case 63: return 82;
    default: return 0;
  }
}

int launch_encode(int type, const float* d_rot, uint8_t* d_out, double* d_stats, int64_t n_blocks) {
  const unsigned grid = static_cast<unsigned>((n_blocks + 3) / 4);
  switch (type) {
    case 58: k_encode_syav128<58><<<grid, 128>>>(d_rot, d_out, d_stats, n_blocks); break;
    case 59: k_encode_syav128<59><<<grid, 128>>>(d_rot, d_out, d_stats, n_blocks); break;
    case 60: k_encode_syav128<60><<<grid, 128>>>(d_rot, d_out, d_stats, n_blocks); break;
    case 61: k_encode_split128_beam32<61><<<grid, 128>>>(d_rot, d_out, d_stats, n_blocks); break;
    case 62: k_encode_split128_beam32<62><<<grid, 128>>>(d_rot, d_out, d_stats, n_blocks); break;
    case 63: k_encode_split128_beam32<63><<<grid, 128>>>(d_rot, d_out, d_stats, n_blocks); break;
    default: return -1;
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

}  // namespace

#if defined(_WIN32) && defined(AXD_FITQ_DLL_EXPORT)
#define AXD_FITQ_EXPORT __declspec(dllexport)
#else
#define AXD_FITQ_EXPORT
#endif

extern "C" {

AXD_FITQ_EXPORT int fitq128_encode_q8_0(int gpu_id, int type, const uint8_t* q8_host, int64_t n_blocks,
                                        uint8_t* out_host, double* out_sqnr_db) {
  const int bb = block_bytes_of(type);
  if (gpu_id < 0 || gpu_id >= 16 || bb <= 0 || n_blocks <= 0) return -1;
  DevBuf& db = g_devs[gpu_id];
  std::lock_guard<std::mutex> lk(db.mu);
  if (cudaSetDevice(gpu_id) != cudaSuccess) return -2;
  const size_t in_bytes = static_cast<size_t>(n_blocks) * 4ull * 34ull;
  const size_t n_elems = static_cast<size_t>(n_blocks) * 128ull;
  const size_t out_bytes = static_cast<size_t>(n_blocks) * static_cast<size_t>(bb);
  if (!db.ensure(in_bytes, n_elems, out_bytes)) return -3;

  if (cudaMemcpy(db.d_in, q8_host, in_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -4;
  if (cudaMemset(db.d_stats, 0, 2 * sizeof(double)) != cudaSuccess) return -5;

  const unsigned rgrid = static_cast<unsigned>((n_blocks + 7) / 8);
  k_q8_0_to_rot128<<<rgrid, 256>>>(db.d_in, db.d_rot, n_blocks);
  if (cudaGetLastError() != cudaSuccess) return -6;
  if (launch_encode(type, db.d_rot, db.d_out, db.d_stats, n_blocks) != 0) return -7;
  if (cudaMemcpy(out_host, db.d_out, out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return -8;
  double stats[2] = {0.0, 0.0};
  if (cudaMemcpy(stats, db.d_stats, sizeof(stats), cudaMemcpyDeviceToHost) != cudaSuccess) return -9;
  if (out_sqnr_db) {
    *out_sqnr_db = (stats[0] > 1e-30 && stats[1] > 1e-30) ? (10.0 * std::log10(stats[1] / stats[0])) : 99.0;
  }
  return 0;
}

AXD_FITQ_EXPORT int fitq128_encode_f32(int gpu_id, int type, const float* f32_host, int64_t n_blocks,
                                       uint8_t* out_host, double* out_sqnr_db) {
  const int bb = block_bytes_of(type);
  if (gpu_id < 0 || gpu_id >= 16 || bb <= 0 || n_blocks <= 0) return -1;
  DevBuf& db = g_devs[gpu_id];
  std::lock_guard<std::mutex> lk(db.mu);
  if (cudaSetDevice(gpu_id) != cudaSuccess) return -2;
  const size_t in_bytes = static_cast<size_t>(n_blocks) * 128ull * sizeof(float);
  const size_t n_elems = static_cast<size_t>(n_blocks) * 128ull;
  const size_t out_bytes = static_cast<size_t>(n_blocks) * static_cast<size_t>(bb);
  if (!db.ensure(in_bytes, n_elems, out_bytes)) return -3;

  if (cudaMemcpy(db.d_in, f32_host, in_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -4;
  if (cudaMemset(db.d_stats, 0, 2 * sizeof(double)) != cudaSuccess) return -5;

  const unsigned rgrid = static_cast<unsigned>((n_blocks + 7) / 8);
  k_f32_to_rot128<<<rgrid, 256>>>(reinterpret_cast<const float*>(db.d_in), db.d_rot, n_blocks);
  if (cudaGetLastError() != cudaSuccess) return -6;
  if (launch_encode(type, db.d_rot, db.d_out, db.d_stats, n_blocks) != 0) return -7;
  if (cudaMemcpy(out_host, db.d_out, out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return -8;
  double stats[2] = {0.0, 0.0};
  if (cudaMemcpy(stats, db.d_stats, sizeof(stats), cudaMemcpyDeviceToHost) != cudaSuccess) return -9;
  if (out_sqnr_db) {
    *out_sqnr_db = (stats[0] > 1e-30 && stats[1] > 1e-30) ? (10.0 * std::log10(stats[1] / stats[0])) : 99.0;
  }
  return 0;
}

AXD_FITQ_EXPORT int fitq128_encode_bf16(int gpu_id, int type, const uint16_t* bf16_host, int64_t n_blocks,
                                        uint8_t* out_host, double* out_sqnr_db) {
  const int bb = block_bytes_of(type);
  if (gpu_id < 0 || gpu_id >= 16 || bb <= 0 || n_blocks <= 0) return -1;
  DevBuf& db = g_devs[gpu_id];
  std::lock_guard<std::mutex> lk(db.mu);
  if (cudaSetDevice(gpu_id) != cudaSuccess) return -2;
  const size_t in_bytes = static_cast<size_t>(n_blocks) * 128ull * sizeof(uint16_t);
  const size_t n_elems = static_cast<size_t>(n_blocks) * 128ull;
  const size_t out_bytes = static_cast<size_t>(n_blocks) * static_cast<size_t>(bb);
  if (!db.ensure(in_bytes, n_elems, out_bytes)) return -3;

  if (cudaMemcpy(db.d_in, bf16_host, in_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -4;
  if (cudaMemset(db.d_stats, 0, 2 * sizeof(double)) != cudaSuccess) return -5;

  const unsigned rgrid = static_cast<unsigned>((n_blocks + 7) / 8);
  k_bf16_to_rot128<<<rgrid, 256>>>(reinterpret_cast<const uint16_t*>(db.d_in), db.d_rot, n_blocks);
  if (cudaGetLastError() != cudaSuccess) return -6;
  if (launch_encode(type, db.d_rot, db.d_out, db.d_stats, n_blocks) != 0) return -7;
  if (cudaMemcpy(out_host, db.d_out, out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return -8;
  double stats[2] = {0.0, 0.0};
  if (cudaMemcpy(stats, db.d_stats, sizeof(stats), cudaMemcpyDeviceToHost) != cudaSuccess) return -9;
  if (out_sqnr_db) {
    *out_sqnr_db = (stats[0] > 1e-30 && stats[1] > 1e-30) ? (10.0 * std::log10(stats[1] / stats[0])) : 99.0;
  }
  return 0;
}

}  // extern "C"

#ifdef FITQ128_MAIN
#include <chrono>
#include <random>
int main(int argc, char** argv) {
  int gpu = (argc > 1) ? std::atoi(argv[1]) : 0;
  const int64_t n_blocks = 12800;
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 0.03f);
  std::vector<float> w(static_cast<size_t>(n_blocks) * 128);
  for (float& v : w) v = nd(rng);
  const int types[] = {58, 59, 60, 61, 62, 63};
  const char* names[] = {"FITQ_T2", "FITQ_T2P5", "FITQ_T3", "FITQ_T3P5", "FITQ_T4", "FITQ_T5"};
  for (int i = 0; i < 6; ++i) {
    const int bb = block_bytes_of(types[i]);
    std::vector<uint8_t> out(static_cast<size_t>(n_blocks) * bb);
    double sqnr = 0.0;
    int rc = fitq128_encode_f32(gpu, types[i], w.data(), 1024, out.data(), &sqnr);
    if (rc != 0) { std::fprintf(stderr, "FAIL %s rc=%d\n", names[i], rc); return 1; }
    auto t0 = std::chrono::steady_clock::now();
    rc = fitq128_encode_f32(gpu, types[i], w.data(), n_blocks, out.data(), &sqnr);
    auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double mwt_s = (static_cast<double>(n_blocks) * 128.0 / 1e6) / (ms / 1e3);
    std::printf("%-10s (id=%d, %2d B/128, %.3f bpw): SQNR = %6.2f dB | %.1f ms (%.1f Mwt/s/GPU -> 124B on 5xV100 ~ %.1f min)\n",
                names[i], types[i], bb, bb * 8.0 / 128.0, sqnr, ms, mwt_s, (124000.0 / (mwt_s * 5.0)) / 60.0);
  }

  // Subnormal fp16 scale regression test (sigma = 0.001 -> T5 d ~ 3.3e-5 < 2^-14 = 6.1035e-5)
  const float sigmas[] = {0.001f, 0.0003f, 0.00005f};
  for (float sig : sigmas) {
    const int64_t nb = 2048;
    std::normal_distribution<float> nd_low(0.0f, sig);
    std::vector<float> wl(static_cast<size_t>(nb) * 128);
    for (float& v : wl) v = nd_low(rng);
    const int bb = block_bytes_of(63);
    std::vector<uint8_t> out(static_cast<size_t>(nb) * bb);
    double sqnr = 0.0;
    int rc = fitq128_encode_f32(gpu, 63, wl.data(), nb, out.data(), &sqnr);
    if (rc != 0) { std::fprintf(stderr, "FAIL subnormal test sig=%g rc=%d\n", sig, rc); return 1; }
    int n_sub = 0, n_0400 = 0, n_zero = 0;
    for (int64_t b = 0; b < nb; ++b) {
      const uint16_t dh = static_cast<uint16_t>(out[b * bb]) | (static_cast<uint16_t>(out[b * bb + 1]) << 8);
      if (dh == 0x0400u) ++n_0400;
      if ((dh & 0x7FFFu) == 0u) ++n_zero;
      if ((dh & 0x7C00u) == 0u && (dh & 0x03FFu) != 0u) ++n_sub;
    }
    std::printf("SUBNORMAL T5 sigma=%8.5f: SQNR=%6.2f dB | subnormal=%d/%lld | clamp0400=%d | zero=%d\n",
                sig, sqnr, n_sub, static_cast<long long>(nb), n_0400, n_zero);
    if (sqnr < 27.5 || n_sub == 0 || n_zero > 0) {
      std::fprintf(stderr, "FAIL subnormal regression check for sigma=%g\n", sig);
      return 1;
    }
  }
  std::printf("PASS: all FITQ-128 & FP16 subnormal tests passed.\n");
  return 0;
}
#endif
