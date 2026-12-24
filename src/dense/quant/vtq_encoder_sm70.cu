// Multi-GPU Volta sm_70 Native VTQ 1.0 Encoder (Canonical GGUF Types 64..69: VTQ_T2 .. VTQ_T5)
//
// Encodes BF16, FP16, FP32, or Q8_0 matrices [N, K] (K % 128 == 0) into all-topology canonical 128-element VTQ blocks:
//   64 VTQ_T2   : 34 B / 128 elems (2.125 bpw, 4-State Coupled Companded-E8 B=2)
//   65 VTQ_T2P5 : 42 B / 128 elems (2.625 bpw, 4-State Coupled Companded-E8 B=3/2)
//   66 VTQ_T3   : 50 B / 128 elems (3.125 bpw, 4-State Coupled Companded-E8 B=3)
//   67 VTQ_T3P5 : 58 B / 128 elems (3.625 bpw, 4-State Coupled Companded-E8 B=4/3)
//   68 VTQ_T4   : 66 B / 128 elems (4.125 bpw, 4-State Coupled Companded-E8 B=4)
//   69 VTQ_T5   : 82 B / 128 elems (5.125 bpw, 4-State Coupled Companded-E8 B=5)
//
// Features:
//   - 6-candidate multi-scale grid + 2-pass monotonic least-squares FP16 scale selector
//   - Direct BF16 (`vtq128_encode_bf16`), FP16 (`vtq128_encode_f16`), FP32 (`vtq128_encode_f32`),
//     and Q8_0 (`vtq128_encode_q8_0`) GPU encoders
//   - Activation-aware causal Cholesky LDLQ Hessian feedback GPU encoder (`vtq128_encode_f32_ldlq`)
//
// Copyright 2026 VTQ Contributors
// SPDX-License-Identifier: Apache-2.0

#include "quant/vtq.h"
#include "quant/vtq_encoder_sm70.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <vector>

namespace {

using namespace vx::quant::vtq;

__device__ __forceinline__ uint16_t float_to_f16_subnormal_safe(float v) {
  if (isnan(v) || v == 0.0f) return 0u;
  constexpr float kF16MinSubnormal = 5.9604644775390625e-8f;  // 2^-24 (0x0001)
  if (fabsf(v) < kF16MinSubnormal) v = copysignf(kF16MinSubnormal, v);
  if (fabsf(v) > 65504.0f) v = copysignf(65504.0f, v);
  const __half h = __float2half_rn(v);
  return *reinterpret_cast<const uint16_t*>(&h);
}

template <int TYPE>
__host__ __device__ constexpr float tier_vmax() {
  if constexpr (TYPE == kVTQ_T2) return 40.5f;
  else if constexpr (TYPE == kVTQ_T2P5) return 45.5f;
  else if constexpr (TYPE == kVTQ_T3) return 51.0f;
  else if constexpr (TYPE == kVTQ_T3P5) return 56.0f;
  else if constexpr (TYPE == kVTQ_T4) return 58.0f;
  else return 61.5f;
}

// Constant-memory byte tables for zero-spill 1-cycle Volta constant-cache lookup + O(B) binary search in encoder:
__constant__ uint8_t c_vtq_b2[8][4] = {
    {0x46, 0x6C, 0x87, 0xA4}, {0x5C, 0x79, 0x94, 0xBA}, {0x3F, 0x69, 0x87, 0xA9}, {0x57, 0x79, 0x97, 0xC1},
    {0x37, 0x66, 0x88, 0xAE}, {0x52, 0x78, 0x9A, 0xC9}, {0x2F, 0x63, 0x89, 0xB3}, {0x4D, 0x77, 0x9D, 0xD1},
};
__constant__ uint8_t c_vtq_b3[8][8] = {
    {0x35, 0x53, 0x66, 0x75, 0x84, 0x92, 0xA3, 0xB9}, {0x47, 0x5D, 0x6E, 0x7C, 0x8B, 0x9A, 0xAD, 0xCB},
    {0x2D, 0x4E, 0x63, 0x74, 0x84, 0x94, 0xA7, 0xC0}, {0x40, 0x59, 0x6C, 0x7C, 0x8C, 0x9D, 0xB2, 0xD3},
    {0x24, 0x49, 0x60, 0x73, 0x84, 0x97, 0xAB, 0xC6}, {0x3A, 0x55, 0x69, 0x7C, 0x8D, 0xA0, 0xB7, 0xDC},
    {0x1A, 0x43, 0x5C, 0x71, 0x85, 0x99, 0xAF, 0xCE}, {0x32, 0x51, 0x67, 0x7B, 0x8F, 0xA4, 0xBD, 0xE6},
};
__constant__ uint8_t c_vtq_b4[8][16] = {
    {0x29, 0x41, 0x50, 0x5B, 0x64, 0x6C, 0x74, 0x7B, 0x82, 0x89, 0x90, 0x98, 0xA1, 0xAB, 0xB7, 0xC8},
    {0x38, 0x49, 0x55, 0x5F, 0x68, 0x70, 0x77, 0x7E, 0x85, 0x8C, 0x94, 0x9C, 0xA5, 0xB0, 0xBF, 0xD7},
    {0x20, 0x3B, 0x4A, 0x57, 0x61, 0x6A, 0x72, 0x7A, 0x82, 0x8A, 0x92, 0x9B, 0xA4, 0xAF, 0xBD, 0xD0},
    {0x30, 0x43, 0x51, 0x5C, 0x65, 0x6E, 0x76, 0x7E, 0x86, 0x8E, 0x96, 0x9F, 0xA9, 0xB6, 0xC5, 0xE0},
    {0x17, 0x34, 0x45, 0x52, 0x5E, 0x68, 0x71, 0x7A, 0x82, 0x8B, 0x94, 0x9D, 0xA8, 0xB4, 0xC3, 0xD8},
    {0x28, 0x3D, 0x4C, 0x58, 0x63, 0x6C, 0x75, 0x7E, 0x86, 0x8F, 0x98, 0xA2, 0xAE, 0xBB, 0xCC, 0xE9},
    {0x0C, 0x2C, 0x3F, 0x4E, 0x5A, 0x65, 0x6F, 0x79, 0x82, 0x8C, 0x95, 0xA0, 0xAC, 0xB9, 0xC9, 0xE1},
    {0x1F, 0x37, 0x47, 0x54, 0x60, 0x6B, 0x74, 0x7E, 0x87, 0x91, 0x9B, 0xA6, 0xB2, 0xC1, 0xD4, 0xF4},
};
__constant__ uint8_t c_vtq_b5[8][32] = {
    {0x21, 0x34, 0x3F, 0x48, 0x4F, 0x55, 0x5A, 0x5F, 0x63, 0x67, 0x6B, 0x6F, 0x73, 0x76, 0x7A, 0x7D, 0x81, 0x84, 0x88, 0x8B, 0x8F, 0x93, 0x97, 0x9B, 0x9F, 0xA3, 0xA8, 0xAE, 0xB5, 0xBC, 0xC6, 0xD3},
    {0x2D, 0x3A, 0x44, 0x4B, 0x52, 0x58, 0x5D, 0x61, 0x65, 0x69, 0x6D, 0x71, 0x75, 0x78, 0x7C, 0x7F, 0x83, 0x86, 0x8A, 0x8D, 0x91, 0x95, 0x99, 0x9D, 0xA1, 0xA6, 0xAB, 0xB1, 0xB8, 0xC1, 0xCC, 0xDF},
    {0x18, 0x2D, 0x39, 0x42, 0x4A, 0x51, 0x56, 0x5C, 0x61, 0x65, 0x69, 0x6E, 0x72, 0x75, 0x79, 0x7D, 0x81, 0x85, 0x89, 0x8C, 0x90, 0x95, 0x99, 0x9D, 0xA2, 0xA7, 0xAC, 0xB3, 0xBA, 0xC2, 0xCC, 0xDB},
    {0x25, 0x34, 0x3E, 0x46, 0x4D, 0x54, 0x59, 0x5E, 0x63, 0x67, 0x6B, 0x70, 0x74, 0x77, 0x7B, 0x7F, 0x83, 0x87, 0x8B, 0x8E, 0x92, 0x97, 0x9B, 0x9F, 0xA4, 0xAA, 0xAF, 0xB6, 0xBE, 0xC7, 0xD3, 0xE8},
    {0x0F, 0x26, 0x33, 0x3D, 0x45, 0x4C, 0x53, 0x58, 0x5E, 0x63, 0x67, 0x6C, 0x70, 0x75, 0x79, 0x7D, 0x81, 0x85, 0x89, 0x8E, 0x92, 0x96, 0x9B, 0xA0, 0xA5, 0xAA, 0xB0, 0xB7, 0xBF, 0xC8, 0xD3, 0xE3},
    {0x1D, 0x2D, 0x38, 0x41, 0x49, 0x50, 0x56, 0x5B, 0x60, 0x65, 0x6A, 0x6E, 0x72, 0x77, 0x7B, 0x7F, 0x83, 0x87, 0x8B, 0x90, 0x94, 0x99, 0x9D, 0xA2, 0xA8, 0xAD, 0xB4, 0xBB, 0xC3, 0xCD, 0xDA, 0xF1},
    {0x05, 0x1E, 0x2C, 0x37, 0x40, 0x48, 0x4F, 0x55, 0x5B, 0x60, 0x65, 0x6A, 0x6F, 0x73, 0x78, 0x7D, 0x81, 0x86, 0x8A, 0x8F, 0x94, 0x98, 0x9D, 0xA3, 0xA8, 0xAE, 0xB5, 0xBC, 0xC4, 0xCE, 0xDB, 0xEC},
    {0x14, 0x25, 0x32, 0x3C, 0x44, 0x4B, 0x52, 0x58, 0x5D, 0x63, 0x68, 0x6C, 0x71, 0x76, 0x7A, 0x7F, 0x83, 0x88, 0x8D, 0x91, 0x96, 0x9B, 0xA0, 0xA5, 0xAB, 0xB1, 0xB8, 0xC0, 0xC9, 0xD4, 0xE2, 0xFB},
};

template <int B>
__device__ __forceinline__ float level_val(int bank, int idx) {
  uint8_t m = 128u;
  if constexpr (B == 2) m = c_vtq_b2[bank & 7][idx & 3];
  else if constexpr (B == 3) m = c_vtq_b3[bank & 7][idx & 7];
  else if constexpr (B == 4) m = c_vtq_b4[bank & 7][idx & 15];
  else m = c_vtq_b5[bank & 7][idx & 31];
  return 0.5f * static_cast<float>(static_cast<int>(m) - 128);
}

// O(B) branchless binary search for best even index (u % 2 == 0) and best odd index (u % 2 == 1) in monotone bank:
template <int B>
__device__ __forceinline__ void best_even_odd_1d(
    float x, float w_metric, int bank, uint8_t& ie, float& de, uint8_t& io, float& do_err) {
  constexpr int HALF_M = 1 << (B - 1);
  const float t2m = 4.0f * x + 256.0f;
  const uint8_t* row = (B == 2) ? c_vtq_b2[bank & 7]
                     : ((B == 3) ? c_vtq_b3[bank & 7]
                     : ((B == 4) ? c_vtq_b4[bank & 7] : c_vtq_b5[bank & 7]));

  int ke = 0, ko = 0;
#pragma unroll
  for (int step = HALF_M >> 1; step > 0; step >>= 1) {
    const int ce = ke + step;
    const float mid_e = static_cast<float>(static_cast<int>(row[2 * (ce - 1)]) + static_cast<int>(row[2 * ce]));
    if (t2m > mid_e) ke = ce;
    const int co = ko + step;
    const float mid_o = static_cast<float>(static_cast<int>(row[2 * (co - 1) + 1]) + static_cast<int>(row[2 * co + 1]));
    if (t2m > mid_o) ko = co;
  }
  ie = static_cast<uint8_t>(2 * ke);
  io = static_cast<uint8_t>(2 * ko + 1);
  const float ve = 0.5f * static_cast<float>(static_cast<int>(row[ie]) - 128);
  const float vo = 0.5f * static_cast<float>(static_cast<int>(row[io]) - 128);
  de = w_metric * (x - ve) * (x - ve);
  do_err = w_metric * (x - vo) * (x - vo);
}

// Exact O(8) Closed-Form Conway-Sloane solver for all 4 outgoing states out_s = (u0&1) | ((u1&1)<<1):
template <int B_HI, int B_LO>
__device__ __forceinline__ void solve_step_4out_w(
    const float (&x)[8], const float (&wm)[8], int bank, float (&out_err)[4], uint8_t (&out_u)[4][8]) {
  uint8_t ie[8], io[8];
  float de[8], od[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) best_even_odd_1d<B_HI>(x[i], wm[i], bank, ie[i], de[i], io[i], od[i]);
#pragma unroll
  for (int i = 4; i < 8; ++i) best_even_odd_1d<B_LO>(x[i], wm[i], bank, ie[i], de[i], io[i], od[i]);

  uint8_t u_tb[6], u_ta[6];
  float tail_sum = 0.0f;
  int tail_par = 0;
  float min_pen = 1e30f;
  int fix_col = 0;

#pragma unroll
  for (int t = 0; t < 6; ++t) {
    const int i = t + 2;
    const bool pick_o = od[i] < de[i];
    u_tb[t] = pick_o ? io[i] : ie[i];
    u_ta[t] = pick_o ? ie[i] : io[i];
    const float db = pick_o ? od[i] : de[i];
    const float da = pick_o ? de[i] : od[i];
    tail_sum += db;
    tail_par ^= static_cast<int>(u_tb[t] & 1u);
    const float pen = da - db;
    if (pen < min_pen) {
      min_pen = pen;
      fix_col = t;
    }
  }

#pragma unroll
  for (int os = 0; os < 4; ++os) {
    const int p0 = os & 1;
    const int p1 = (os >> 1) & 1;
    out_u[os][0] = p0 ? io[0] : ie[0];
    out_u[os][1] = p1 ? io[1] : ie[1];
    const float d01 = (p0 ? od[0] : de[0]) + (p1 ? od[1] : de[1]);
    const bool mismatch = (tail_par != (p0 ^ p1));
    out_err[os] = d01 + tail_sum + (mismatch ? min_pen : 0.0f);
#pragma unroll
    for (int t = 0; t < 6; ++t) {
      out_u[os][t + 2] = (mismatch && t == fix_col) ? u_ta[t] : u_tb[t];
    }
  }
}

template <int B_HI, int B_LO>
__device__ __forceinline__ bool viterbi4_slice32_w(
    const float (&raw_x)[4][8], const float (&wm)[4][8], float inv_d,
    uint8_t (&best_c)[4], uint8_t (&best_u)[4][8], float (&best_y)[4][8]) {
  if (!isfinite(inv_d)) return false;
  float dp[4] = {0.0f, 1e30f, 1e30f, 1e30f};
  uint8_t bp_prev[4][4] = {};
  uint8_t bp_c[4][4] = {};
  uint8_t bp_u[4][4][8] = {};

  for (int st = 0; st < 4; ++st) {
    float xs[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      xs[i] = raw_x[st][i] * inv_d;
      if (!isfinite(xs[i]) || !isfinite(wm[st][i]) || wm[st][i] < 0.0f) return false;
    }

    float next_dp[4] = {1e30f, 1e30f, 1e30f, 1e30f};
    for (int s = 0; s < 4; ++s) {
      if (dp[s] >= 1e29f) continue;
      float e0[4], e1[4];
      uint8_t u0[4][8], u1[4][8];
      solve_step_4out_w<B_HI, B_LO>(xs, wm[st], 2 * s + 0, e0, u0);
      solve_step_4out_w<B_HI, B_LO>(xs, wm[st], 2 * s + 1, e1, u1);
#pragma unroll
      for (int os = 0; os < 4; ++os) {
        const bool win1 = e1[os] < e0[os];
        const float cand = dp[s] + (win1 ? e1[os] : e0[os]);
        if (cand < next_dp[os]) {
          next_dp[os] = cand;
          bp_prev[st][os] = static_cast<uint8_t>(s);
          bp_c[st][os] = win1 ? 1u : 0u;
#pragma unroll
          for (int i = 0; i < 8; ++i) bp_u[st][os][i] = win1 ? u1[os][i] : u0[os][i];
        }
      }
    }
#pragma unroll
    for (int os = 0; os < 4; ++os) dp[os] = next_dp[os];
  }

  int cur_s = 0;
  float best_final = dp[0];
  for (int s = 1; s < 4; ++s) {
    if (dp[s] < best_final) { best_final = dp[s]; cur_s = s; }
  }
  if (!(best_final < 1e29f)) return false;
  for (int st = 3; st >= 0; --st) {
    best_c[st] = bp_c[st][cur_s];
#pragma unroll
    for (int i = 0; i < 8; ++i) best_u[st][i] = bp_u[st][cur_s][i];
    cur_s = bp_prev[st][cur_s] & 3u;
  }

  int st_fwd = 0;
  for (int st = 0; st < 4; ++st) {
    const int bank = (st_fwd << 1) | static_cast<int>(best_c[st]);
#pragma unroll
    for (int i = 0; i < 4; ++i) best_y[st][i] = level_val<B_HI>(bank, best_u[st][i]);
#pragma unroll
    for (int i = 4; i < 8; ++i) best_y[st][i] = level_val<B_LO>(bank, best_u[st][i]);
    st_fwd = static_cast<int>((best_u[st][0] & 1u) | ((best_u[st][1] & 1u) << 1));
  }
  return true;
}

template <int B_HI, int B_LO>
__device__ __forceinline__ bool viterbi4_slice32(
    const float (&raw_x)[4][8], float inv_d,
    uint8_t (&best_c)[4], uint8_t (&best_u)[4][8], float (&best_y)[4][8]) {
  const float unit_w[4][8] = {
      {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f},
      {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f},
      {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f},
      {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f},
  };
  return viterbi4_slice32_w<B_HI, B_LO>(raw_x, unit_w, inv_d, best_c, best_u, best_y);
}

__global__ void __launch_bounds__(256)
k_q8_0_to_rot2x64(const uint8_t* __restrict__ q8_src, float* __restrict__ w_rot, int64_t n_blocks) {
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (blk >= n_blocks) return;
  const int lane = threadIdx.x & 31;
  const int qb = lane >> 3;
  const int qoff = (lane & 7) * 4;
  const uint8_t* bp = q8_src + (blk * 4 + qb) * 34;
  const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
  const float d = __half2float(*reinterpret_cast<const __half*>(&dh));
  const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2 + qoff);
  float v0 = d * static_cast<float>(qs[0]);
  float v1 = d * static_cast<float>(qs[1]);
  float v2 = d * static_cast<float>(qs[2]);
  float v3 = d * static_cast<float>(qs[3]);
  rot128_2x64_in_reg(v0, v1, v2, v3, lane);
  float* dst = w_rot + blk * 128 + lane * 4;
  dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
}

__global__ void __launch_bounds__(256)
k_f32_to_rot2x64(const float* __restrict__ src, float* __restrict__ w_rot, int64_t n_blocks) {
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (blk >= n_blocks) return;
  const int lane = threadIdx.x & 31;
  const float4 v = __ldg(reinterpret_cast<const float4*>(src + blk * 128 + lane * 4));
  float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
  rot128_2x64_in_reg(v0, v1, v2, v3, lane);
  float* dst = w_rot + blk * 128 + lane * 4;
  dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
}

__global__ void __launch_bounds__(256)
k_bf16_to_rot2x64(const uint16_t* __restrict__ src, float* __restrict__ w_rot, int64_t n_blocks) {
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (blk >= n_blocks) return;
  const int lane = threadIdx.x & 31;
  const uint2 p = __ldg(reinterpret_cast<const uint2*>(src + blk * 128 + lane * 4));
  float v0 = __uint_as_float((p.x & 0xFFFFu) << 16);
  float v1 = __uint_as_float(p.x & 0xFFFF0000u);
  float v2 = __uint_as_float((p.y & 0xFFFFu) << 16);
  float v3 = __uint_as_float(p.y & 0xFFFF0000u);
  rot128_2x64_in_reg(v0, v1, v2, v3, lane);
  float* dst = w_rot + blk * 128 + lane * 4;
  dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
}

__global__ void __launch_bounds__(256)
k_f16_to_rot2x64(const uint16_t* __restrict__ src, float* __restrict__ w_rot, int64_t n_blocks) {
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (blk >= n_blocks) return;
  const int lane = threadIdx.x & 31;
  const uint2 p = __ldg(reinterpret_cast<const uint2*>(src + blk * 128 + lane * 4));
  const uint16_t h0 = static_cast<uint16_t>(p.x & 0xFFFFu);
  const uint16_t h1 = static_cast<uint16_t>(p.x >> 16);
  const uint16_t h2 = static_cast<uint16_t>(p.y & 0xFFFFu);
  const uint16_t h3 = static_cast<uint16_t>(p.y >> 16);
  float v0 = __half2float(*reinterpret_cast<const __half*>(&h0));
  float v1 = __half2float(*reinterpret_cast<const __half*>(&h1));
  float v2 = __half2float(*reinterpret_cast<const __half*>(&h2));
  float v3 = __half2float(*reinterpret_cast<const __half*>(&h3));
  rot128_2x64_in_reg(v0, v1, v2, v3, lane);
  float* dst = w_rot + blk * 128 + lane * 4;
  dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
}

template <int TYPE>
__device__ __forceinline__ void write_canonical_slice(
    uint8_t* pay, int q, const uint8_t (&c)[4], const uint8_t (&u)[4][8]) {
  auto wr16 = [](uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>(v >> 8);
  };
  auto wr32 = [](uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
  };

  if constexpr (TYPE == kVTQ_T2) {
    for (int st = 0; st < 4; ++st) {
      const uint16_t w16 = static_cast<uint16_t>(
          (c[st] & 1u) | ((u[st][0] & 3u) << 1) | ((u[st][1] & 3u) << 3) | ((u[st][2] & 3u) << 5) |
          ((u[st][3] & 3u) << 7) | ((u[st][4] & 3u) << 9) | ((u[st][5] & 3u) << 11) |
          ((u[st][6] & 3u) << 13) | (((u[st][7] >> 1) & 1u) << 15));
      wr16(pay + q * 8 + 2 * st, w16);
    }
  } else if constexpr (TYPE == kVTQ_T2P5) {
    uint16_t hi16 = 0u;
    for (int st = 0; st < 4; ++st) {
      const uint16_t w16 = static_cast<uint16_t>(
          (c[st] & 1u) | ((u[st][0] & 3u) << 1) | ((u[st][1] & 3u) << 3) | ((u[st][2] & 3u) << 5) |
          ((u[st][3] & 3u) << 7) | ((u[st][4] & 3u) << 9) | ((u[st][5] & 3u) << 11) |
          ((u[st][6] & 3u) << 13) | (((u[st][7] >> 1) & 1u) << 15));
      wr16(pay + q * 8 + 2 * st, w16);
      const uint16_t nib = static_cast<uint16_t>(
          ((u[st][0] >> 2) & 1u) | (((u[st][1] >> 2) & 1u) << 1) |
          (((u[st][2] >> 2) & 1u) << 2) | (((u[st][3] >> 2) & 1u) << 3));
      hi16 |= static_cast<uint16_t>(nib << (4 * st));
    }
    wr16(pay + 32 + q * 2, hi16);
  } else if constexpr (TYPE == kVTQ_T3) {
    uint32_t hi32 = 0u;
    for (int st = 0; st < 4; ++st) {
      const uint32_t w24 =
          (static_cast<uint32_t>(c[st] & 1u)) | (static_cast<uint32_t>(u[st][0] & 7u) << 1) |
          (static_cast<uint32_t>(u[st][1] & 7u) << 4) | (static_cast<uint32_t>(u[st][2] & 7u) << 7) |
          (static_cast<uint32_t>(u[st][3] & 7u) << 10) | (static_cast<uint32_t>(u[st][4] & 7u) << 13) |
          (static_cast<uint32_t>(u[st][5] & 7u) << 16) | (static_cast<uint32_t>(u[st][6] & 7u) << 19) |
          (static_cast<uint32_t>((u[st][7] >> 1) & 3u) << 22);
      wr16(pay + q * 8 + 2 * st, static_cast<uint16_t>(w24 & 0xFFFFu));
      hi32 |= ((w24 >> 16) & 0xFFu) << (8 * st);
    }
    wr32(pay + 32 + q * 4, hi32);
  } else if constexpr (TYPE == kVTQ_T3P5) {
    uint32_t mid32 = 0u;
    uint16_t hi16 = 0u;
    for (int st = 0; st < 4; ++st) {
      const uint32_t w24 =
          (static_cast<uint32_t>(c[st] & 1u)) | (static_cast<uint32_t>(u[st][0] & 7u) << 1) |
          (static_cast<uint32_t>(u[st][1] & 7u) << 4) | (static_cast<uint32_t>(u[st][2] & 7u) << 7) |
          (static_cast<uint32_t>(u[st][3] & 7u) << 10) | (static_cast<uint32_t>(u[st][4] & 7u) << 13) |
          (static_cast<uint32_t>(u[st][5] & 7u) << 16) | (static_cast<uint32_t>(u[st][6] & 7u) << 19) |
          (static_cast<uint32_t>((u[st][7] >> 1) & 3u) << 22);
      wr16(pay + q * 8 + 2 * st, static_cast<uint16_t>(w24 & 0xFFFFu));
      mid32 |= ((w24 >> 16) & 0xFFu) << (8 * st);
      const uint16_t nib = static_cast<uint16_t>(
          ((u[st][0] >> 3) & 1u) | (((u[st][1] >> 3) & 1u) << 1) |
          (((u[st][2] >> 3) & 1u) << 2) | (((u[st][3] >> 3) & 1u) << 3));
      hi16 |= static_cast<uint16_t>(nib << (4 * st));
    }
    wr32(pay + 32 + q * 4, mid32);
    wr16(pay + 48 + q * 2, hi16);
  } else if constexpr (TYPE == kVTQ_T4) {
    for (int st = 0; st < 4; ++st) {
      const uint32_t w32 =
          (static_cast<uint32_t>(c[st] & 1u)) | (static_cast<uint32_t>(u[st][0] & 15u) << 1) |
          (static_cast<uint32_t>(u[st][1] & 15u) << 5) | (static_cast<uint32_t>(u[st][2] & 15u) << 9) |
          (static_cast<uint32_t>(u[st][3] & 15u) << 13) | (static_cast<uint32_t>(u[st][4] & 15u) << 17) |
          (static_cast<uint32_t>(u[st][5] & 15u) << 21) | (static_cast<uint32_t>(u[st][6] & 15u) << 25) |
          (static_cast<uint32_t>((u[st][7] >> 1) & 7u) << 29);
      wr32(pay + q * 16 + 4 * st, w32);
    }
  } else {
    uint32_t hi32 = 0u;
    for (int st = 0; st < 4; ++st) {
      const uint64_t w40 =
          (static_cast<uint64_t>(c[st] & 1u)) | (static_cast<uint64_t>(u[st][0] & 31u) << 1) |
          (static_cast<uint64_t>(u[st][1] & 31u) << 6) | (static_cast<uint64_t>(u[st][2] & 31u) << 11) |
          (static_cast<uint64_t>(u[st][3] & 31u) << 16) | (static_cast<uint64_t>(u[st][4] & 31u) << 21) |
          (static_cast<uint64_t>(u[st][5] & 31u) << 26) | (static_cast<uint64_t>(u[st][6] & 31u) << 31) |
          (static_cast<uint64_t>((u[st][7] >> 1) & 15u) << 36);
      wr32(pay + q * 16 + 4 * st, static_cast<uint32_t>(w40 & 0xFFFFFFFFull));
      hi32 |= static_cast<uint32_t>((w40 >> 32) & 0xFFull) << (8 * st);
    }
    wr32(pay + 64 + q * 4, hi32);
  }
}

// 4 threads (q = 0..3) cooperate on 1 canonical 128-element block -> 32 blocks per 128-thread CTA!
template <int TYPE>
__global__ void __launch_bounds__(128, 3)
k_encode_vtq128(const float* __restrict__ w_rot, uint8_t* __restrict__ out_blocks,
                double* __restrict__ stats_out, int* __restrict__ bad_out, int64_t n_blocks) {
  constexpr int BB = Traits<TYPE>::kBlockBytes;
  constexpr int B_HI = (TYPE == kVTQ_T2) ? 2 : ((TYPE == kVTQ_T2P5 || TYPE == kVTQ_T3) ? 3 : ((TYPE == kVTQ_T5) ? 5 : 4));
  constexpr int B_LO = (TYPE == kVTQ_T2 || TYPE == kVTQ_T2P5) ? 2 : ((TYPE == kVTQ_T3 || TYPE == kVTQ_T3P5) ? 3 : ((TYPE == kVTQ_T4) ? 4 : 5));
  constexpr float kVmax = tier_vmax<TYPE>();

  const int tid = threadIdx.x;
  const int q = tid & 3;
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 32 + (tid >> 2);
  if (blk >= n_blocks) return;
  const uint32_t qmask = 0xFu << (tid & 28);

  const float* wb = w_rot + blk * 128;
  float rx[4][8];
  float ss = 0.0f;
  float amax = 0.0f;
  bool nonfinite_local = false;
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    const int col = (st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2));
    const float4 v0 = __ldg(reinterpret_cast<const float4*>(wb + col));
    const float4 v1 = __ldg(reinterpret_cast<const float4*>(wb + col + 4));
    rx[st][0] = v0.x; rx[st][1] = v0.y; rx[st][2] = v0.z; rx[st][3] = v0.w;
    rx[st][4] = v1.x; rx[st][5] = v1.y; rx[st][6] = v1.z; rx[st][7] = v1.w;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (!isfinite(rx[st][i])) nonfinite_local = true;
      const float av = fabsf(rx[st][i]);
      ss += av * av;
      if (av > amax) amax = av;
    }
  }
  ss += __shfl_xor_sync(qmask, ss, 1);
  ss += __shfl_xor_sync(qmask, ss, 2);
  amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));

  uint8_t* dst = out_blocks + blk * BB;
  if (__any_sync(qmask, nonfinite_local || !isfinite(ss) || !isfinite(amax))) {
    if (q == 0) {
      for (int i = 0; i < BB; ++i) dst[i] = 0u;
      if (bad_out) atomicExch(bad_out, 1);
    }
    return;
  }
  if (amax == 0.0f) {
    if (q == 0) {
      for (int i = 0; i < BB; ++i) dst[i] = 0u;
    }
    return;
  }

  const float rms = sqrtf(ss * (1.0f / 128.0f));
  const uint16_t init_bits[6] = {
      float_to_f16_subnormal_safe(rms * (0.82f / 16.0f)),
      float_to_f16_subnormal_safe(rms * (0.90f / 16.0f)),
      float_to_f16_subnormal_safe(rms * (0.96f / 16.0f)),
      float_to_f16_subnormal_safe(rms * (1.04f / 16.0f)),
      float_to_f16_subnormal_safe(rms * (1.16f / 16.0f)),
      float_to_f16_subnormal_safe(amax * (1.0f / kVmax)),
  };

  float best_err2 = 1e38f;
  uint16_t best_d_bits = init_bits[2];
  uint8_t best_c[4] = {};
  uint8_t best_u[4][8] = {};

  for (int ci = 0; ci < 6; ++ci) {
    uint16_t d_bits = init_bits[ci];
    if (ci > 0 && d_bits == init_bits[ci - 1]) continue;
    float d_val = f16_to_f32(d_bits);

    for (int pass = 0; pass < 2; ++pass) {
      uint8_t cur_c[4] = {};
      uint8_t cur_u[4][8] = {};
      float cur_y[4][8] = {};
      const float inv_d = (d_val > 0.0f) ? (1.0f / d_val) : 0.0f;
      const bool ok_vit = viterbi4_slice32<B_HI, B_LO>(rx, inv_d, cur_c, cur_u, cur_y);
      if (__any_sync(qmask, !ok_vit)) {
        if (q == 0 && bad_out) atomicExch(bad_out, 1);
        return;
      }

      float num = 0.0f, den = 0.0f;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          num += rx[st][i] * cur_y[st][i];
          den += cur_y[st][i] * cur_y[st][i];
        }
      }
      num += __shfl_xor_sync(qmask, num, 1);
      num += __shfl_xor_sync(qmask, num, 2);
      den += __shfl_xor_sync(qmask, den, 1);
      den += __shfl_xor_sync(qmask, den, 2);
      d_bits = (den > 0.0f) ? float_to_f16_subnormal_safe(num / den) : 0u;
      d_val = f16_to_f32(d_bits);

      float err2 = 0.0f;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float df = rx[st][i] - cur_y[st][i] * d_val;
          err2 += df * df;
        }
      }
      err2 += __shfl_xor_sync(qmask, err2, 1);
      err2 += __shfl_xor_sync(qmask, err2, 2);

      if (err2 < best_err2) {
        best_err2 = err2;
        best_d_bits = d_bits;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          best_c[st] = cur_c[st];
#pragma unroll
          for (int i = 0; i < 8; ++i) best_u[st][i] = cur_u[st][i];
        }
      }
    }
  }

  if (best_err2 >= 1e37f) {
    if (q == 0 && bad_out) atomicExch(bad_out, 1);
    return;
  }
  if (q == 0) {
    dst[0] = static_cast<uint8_t>(best_d_bits & 0xFFu);
    dst[1] = static_cast<uint8_t>(best_d_bits >> 8);
  }
  write_canonical_slice<TYPE>(dst + 2, q, best_c, best_u);

  if (stats_out && q == 0) {
    atomicAdd(&stats_out[0], static_cast<double>(best_err2));
    atomicAdd(&stats_out[1], static_cast<double>(ss));
  }
}

__host__ __device__ __forceinline__ int perm128_col(int idx128) {
  const int q = idx128 >> 5;
  const int st = (idx128 >> 3) & 3;
  const int i = idx128 & 7;
  return ((st < 2) ? (16 * q + 8 * st) : (64 + 16 * q + 8 * (st - 2))) + i;
}

__global__ void __launch_bounds__(256)
k_rot_to_causal_perm(const float* __restrict__ w_rot, float* __restrict__ w_perm, int m_rows, int k_cols) {
  const int64_t total = static_cast<int64_t>(m_rows) * k_cols;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / k_cols);
  const int c = static_cast<int>(idx - static_cast<int64_t>(r) * k_cols);
  const int b = c >> 7;
  const int sub = c & 127;
  w_perm[idx] = w_rot[static_cast<int64_t>(r) * k_cols + b * 128 + perm128_col(sub)];
}

// 1 warp (32 threads) encodes 1 full row [k_cols] with exact causal Cholesky LDLQ feedback across blocks & slices:
template <int TYPE>
__global__ void __launch_bounds__(128, 2)
k_encode_vtq128_ldlq_row(const float* __restrict__ w_perm, const float* __restrict__ f_low,
                         const float* __restrict__ d_diag, float* __restrict__ err_buf,
                         uint8_t* __restrict__ out_blocks, double* __restrict__ stats_out,
                         int* __restrict__ bad_out, int m_rows, int k_cols) {
  constexpr int BB = Traits<TYPE>::kBlockBytes;
  constexpr int B_HI = (TYPE == kVTQ_T2) ? 2 : ((TYPE == kVTQ_T2P5 || TYPE == kVTQ_T3) ? 3 : ((TYPE == kVTQ_T5) ? 5 : 4));
  constexpr int B_LO = (TYPE == kVTQ_T2 || TYPE == kVTQ_T2P5) ? 2 : ((TYPE == kVTQ_T3 || TYPE == kVTQ_T3P5) ? 3 : ((TYPE == kVTQ_T4) ? 4 : 5));
  constexpr float kVmax = tier_vmax<TYPE>();

  const int row = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  if (row >= m_rows) return;
  const int lane = threadIdx.x & 31;
  const int nb = k_cols >> 7;

  const float* wr = w_perm + static_cast<int64_t>(row) * k_cols;
  float* er = err_buf + static_cast<int64_t>(row) * k_cols;

  for (int b = 0; b < nb; ++b) {
    const int c0 = b * 128;
    // 1. Cross-block causal feedback into the 128 elements of block b (each lane computes 4 elements: 4*lane + 0..3):
    float t4[4], m4[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int sub = lane * 4 + k;
      const int col = c0 + sub;
      float fb = 0.0f;
      const float* f_row = f_low + static_cast<int64_t>(col) * k_cols;
      for (int p = 0; p < c0; ++p) fb += er[p] * f_row[p];
      t4[k] = wr[col] + fb;
      m4[k] = d_diag[col];
    }

    float d_mean = m4[0] + m4[1] + m4[2] + m4[3];
    for (int m = 16; m >= 1; m >>= 1) d_mean += __shfl_xor_sync(0xFFFFFFFFu, d_mean, m);
    const float inv_d_mean = (d_mean > 1e-20f) ? (128.0f / d_mean) : 1.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) m4[k] *= inv_d_mean;

    float ss = 0.0f, amax = 0.0f;
    bool bad_lane = (!isfinite(d_mean) || !isfinite(inv_d_mean));
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (!isfinite(t4[k]) || !isfinite(m4[k]) || m4[k] < 0.0f) bad_lane = true;
      const float av = fabsf(t4[k]);
      ss += av * av;
      if (av > amax) amax = av;
    }
    for (int m = 16; m >= 1; m >>= 1) {
      ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
    }

    uint8_t* dst = out_blocks + (static_cast<int64_t>(row) * nb + b) * BB;
    if (__any_sync(0xFFFFFFFFu, bad_lane || !isfinite(ss) || !isfinite(amax))) {
      for (int i = lane; i < BB; i += 32) dst[i] = 0u;
      if (lane == 0 && bad_out) atomicExch(bad_out, 1);
      return;
    }
    if (amax == 0.0f) {
      for (int i = lane; i < BB; i += 32) dst[i] = 0u;
      for (int k = 0; k < 4; ++k) er[c0 + lane * 4 + k] = wr[c0 + lane * 4 + k];
      __syncwarp();
      continue;
    }

    // Gather slice q = (lane & 3) into lanes 0..3 for multi-scale FP16 block-scale optimization:
    float rx_q[4][8], wm_q[4][8];
#pragma unroll
    for (int src_lane = 0; src_lane < 32; ++src_lane) {
      const int sq = src_lane >> 3;
      const int idx32 = (src_lane & 7) * 4;
      const float tv0 = __shfl_sync(0xFFFFFFFFu, t4[0], src_lane);
      const float tv1 = __shfl_sync(0xFFFFFFFFu, t4[1], src_lane);
      const float tv2 = __shfl_sync(0xFFFFFFFFu, t4[2], src_lane);
      const float tv3 = __shfl_sync(0xFFFFFFFFu, t4[3], src_lane);
      const float mv0 = __shfl_sync(0xFFFFFFFFu, m4[0], src_lane);
      const float mv1 = __shfl_sync(0xFFFFFFFFu, m4[1], src_lane);
      const float mv2 = __shfl_sync(0xFFFFFFFFu, m4[2], src_lane);
      const float mv3 = __shfl_sync(0xFFFFFFFFu, m4[3], src_lane);
      if (lane == sq) {
        const int st = idx32 >> 3;
        const int off = idx32 & 7;
        rx_q[st][off + 0] = tv0; rx_q[st][off + 1] = tv1; rx_q[st][off + 2] = tv2; rx_q[st][off + 3] = tv3;
        wm_q[st][off + 0] = mv0; wm_q[st][off + 1] = mv1; wm_q[st][off + 2] = mv2; wm_q[st][off + 3] = mv3;
      }
    }

    const float rms = sqrtf(ss * (1.0f / 128.0f));
    const uint16_t init_bits[5] = {
        float_to_f16_subnormal_safe(rms * (0.84f / 16.0f)),
        float_to_f16_subnormal_safe(rms * (0.96f / 16.0f)),
        float_to_f16_subnormal_safe(rms * (1.08f / 16.0f)),
        float_to_f16_subnormal_safe(rms * (1.22f / 16.0f)),
        float_to_f16_subnormal_safe(amax * (1.0f / kVmax)),
    };

    float best_e = 1e38f;
    uint16_t best_d_bits = init_bits[1];
    for (int ci = 0; ci < 5; ++ci) {
      uint16_t d_bits = init_bits[ci];
      if (ci > 0 && d_bits == init_bits[ci - 1]) continue;
      float d_val = f16_to_f32(d_bits);
      for (int pass = 0; pass < 2; ++pass) {
        uint8_t tc[4] = {};
        uint8_t tu[4][8] = {};
        float ty[4][8] = {};
        float num = 0.0f, den = 0.0f;
        bool ok_vit = true;
        if (lane < 4) {
          const float inv_d = (d_val > 0.0f) ? (1.0f / d_val) : 0.0f;
          ok_vit = viterbi4_slice32_w<B_HI, B_LO>(rx_q, wm_q, inv_d, tc, tu, ty);
#pragma unroll
          for (int st = 0; st < 4; ++st) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              num += wm_q[st][i] * rx_q[st][i] * ty[st][i];
              den += wm_q[st][i] * ty[st][i] * ty[st][i];
            }
          }
        }
        if (__any_sync(0xFFFFFFFFu, !ok_vit)) {
          if (lane == 0 && bad_out) atomicExch(bad_out, 1);
          return;
        }
        num += __shfl_xor_sync(0xFFFFFFFFu, num, 1);
        num += __shfl_xor_sync(0xFFFFFFFFu, num, 2);
        den += __shfl_xor_sync(0xFFFFFFFFu, den, 1);
        den += __shfl_xor_sync(0xFFFFFFFFu, den, 2);
        d_bits = __shfl_sync(0xFFFFFFFFu, (den > 0.0f) ? float_to_f16_subnormal_safe(num / den) : 0u, 0);
        d_val = f16_to_f32(d_bits);

        float e = 0.0f;
        if (lane < 4) {
#pragma unroll
          for (int st = 0; st < 4; ++st) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const float df = rx_q[st][i] - ty[st][i] * d_val;
              e += wm_q[st][i] * df * df;
            }
          }
        }
        e += __shfl_xor_sync(0xFFFFFFFFu, e, 1);
        e += __shfl_xor_sync(0xFFFFFFFFu, e, 2);
        e = __shfl_sync(0xFFFFFFFFu, e, 0);
        if (e < best_e) {
          best_e = e;
          best_d_bits = d_bits;
        }
      }
    }

    if (lane == 0) {
      dst[0] = static_cast<uint8_t>(best_d_bits & 0xFFu);
      dst[1] = static_cast<uint8_t>(best_d_bits >> 8);
    }
    const float d_final = f16_to_f32(best_d_bits);
    const float inv_d_final = (d_final > 0.0f) ? (1.0f / d_final) : 0.0f;

    // 2. Sequential slice-by-slice (q = 0..3, 32 weights each) causal intra-block LDLQ feedback:
    for (int q = 0; q < 4; ++q) {
      const int s0 = c0 + q * 32;
      const int col = s0 + lane;
      float fb_el = 0.0f;
      const float* f_row = f_low + static_cast<int64_t>(col) * k_cols;
      for (int p = 0; p < s0; ++p) fb_el += er[p] * f_row[p];
      const float target_el = wr[col] + fb_el;
      const float wm_el = d_diag[col] * inv_d_mean;

      float sl_x[4][8], sl_w[4][8];
      for (int sl = 0; sl < 32; ++sl) {
        const float tx = __shfl_sync(0xFFFFFFFFu, target_el, sl);
        const float tw = __shfl_sync(0xFFFFFFFFu, wm_el, sl);
        sl_x[sl >> 3][sl & 7] = tx;
        sl_w[sl >> 3][sl & 7] = tw;
      }

      uint8_t qc[4] = {};
      uint8_t qu[4][8] = {};
      float qy[4][8] = {};
      bool ok_q = true;
      if (lane == 0) {
        ok_q = viterbi4_slice32_w<B_HI, B_LO>(sl_x, sl_w, inv_d_final, qc, qu, qy);
        if (ok_q) write_canonical_slice<TYPE>(dst + 2, q, qc, qu);
      }
      if (__any_sync(0xFFFFFFFFu, !ok_q)) {
        if (lane == 0 && bad_out) atomicExch(bad_out, 1);
        return;
      }
      float rec_lane = 0.0f;
      for (int sl = 0; sl < 32; ++sl) {
        const float yv = __shfl_sync(0xFFFFFFFFu, qy[sl >> 3][sl & 7], 0);
        if (lane == sl) rec_lane = yv * d_final;
      }
      er[col] = wr[col] - rec_lane;
      __syncwarp();
    }
  }

  // Exact Hessian-weighted output SQNR accumulation: ||D^{1/2} U w||^2 / ||D^{1/2} U (w - q)||^2
  // Using U_SS (x_S + U_SS^{-1} U_SP x_P) = U_SS x_S + U_SP x_P across each 32-weight slice S:
  if (stats_out) {
    double row_err = 0.0, row_sig = 0.0;
    for (int s0 = 0; s0 < k_cols; s0 += 32) {
      const int col = s0 + lane;
      const float* f_row = f_low + static_cast<int64_t>(col) * k_cols;
      double vw = wr[col], ve = er[col];
      for (int p = 0; p < s0; ++p) {
        const double fp = f_row[p];
        vw += fp * wr[p];
        ve += fp * er[p];
      }
      double uw = vw, ue = ve;
      for (int m = 0; m < 32; ++m) {
        const double vw_m = __shfl_sync(0xFFFFFFFFu, vw, m);
        const double ve_m = __shfl_sync(0xFFFFFFFFu, ve, m);
        if (m < lane) {
          const double u_lm = f_row[s0 + m];
          uw += u_lm * vw_m;
          ue += u_lm * ve_m;
        }
      }
      const double dv = d_diag[col];
      row_sig += dv * uw * uw;
      row_err += dv * ue * ue;
    }
    for (int m = 16; m >= 1; m >>= 1) {
      row_err += __shfl_xor_sync(0xFFFFFFFFu, row_err, m);
      row_sig += __shfl_xor_sync(0xFFFFFFFFu, row_sig, m);
    }
    if (lane == 0) {
      atomicAdd(&stats_out[0], row_err);
      atomicAdd(&stats_out[1], row_sig);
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
  int* d_bad = nullptr;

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
    if (!d_bad) {
      if (cudaMalloc(&d_bad, sizeof(int)) != cudaSuccess) return false;
    }
    return true;
  }
};

DevBuf g_devs[16];

int launch_encode(int type, const float* d_rot, uint8_t* d_out, double* d_stats, int* d_bad, int64_t n_blocks) {
  const unsigned grid = static_cast<unsigned>((n_blocks + 31) / 32);
  switch (type) {
    case kVTQ_T2:   k_encode_vtq128<kVTQ_T2><<<grid, 128>>>(d_rot, d_out, d_stats, d_bad, n_blocks); break;
    case kVTQ_T2P5: k_encode_vtq128<kVTQ_T2P5><<<grid, 128>>>(d_rot, d_out, d_stats, d_bad, n_blocks); break;
    case kVTQ_T3:   k_encode_vtq128<kVTQ_T3><<<grid, 128>>>(d_rot, d_out, d_stats, d_bad, n_blocks); break;
    case kVTQ_T3P5: k_encode_vtq128<kVTQ_T3P5><<<grid, 128>>>(d_rot, d_out, d_stats, d_bad, n_blocks); break;
    case kVTQ_T4:   k_encode_vtq128<kVTQ_T4><<<grid, 128>>>(d_rot, d_out, d_stats, d_bad, n_blocks); break;
    case kVTQ_T5:   k_encode_vtq128<kVTQ_T5><<<grid, 128>>>(d_rot, d_out, d_stats, d_bad, n_blocks); break;
    default: return -1;
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int launch_encode_ldlq(int type, const float* d_w_perm, const float* d_f_low, const float* d_diag,
                       float* d_err, uint8_t* d_out, double* d_stats, int* d_bad, int m_rows, int k_cols) {
  const unsigned grid = static_cast<unsigned>((m_rows + 3) / 4);
  switch (type) {
    case kVTQ_T2:   k_encode_vtq128_ldlq_row<kVTQ_T2><<<grid, 128>>>(d_w_perm, d_f_low, d_diag, d_err, d_out, d_stats, d_bad, m_rows, k_cols); break;
    case kVTQ_T2P5: k_encode_vtq128_ldlq_row<kVTQ_T2P5><<<grid, 128>>>(d_w_perm, d_f_low, d_diag, d_err, d_out, d_stats, d_bad, m_rows, k_cols); break;
    case kVTQ_T3:   k_encode_vtq128_ldlq_row<kVTQ_T3><<<grid, 128>>>(d_w_perm, d_f_low, d_diag, d_err, d_out, d_stats, d_bad, m_rows, k_cols); break;
    case kVTQ_T3P5: k_encode_vtq128_ldlq_row<kVTQ_T3P5><<<grid, 128>>>(d_w_perm, d_f_low, d_diag, d_err, d_out, d_stats, d_bad, m_rows, k_cols); break;
    case kVTQ_T4:   k_encode_vtq128_ldlq_row<kVTQ_T4><<<grid, 128>>>(d_w_perm, d_f_low, d_diag, d_err, d_out, d_stats, d_bad, m_rows, k_cols); break;
    case kVTQ_T5:   k_encode_vtq128_ldlq_row<kVTQ_T5><<<grid, 128>>>(d_w_perm, d_f_low, d_diag, d_err, d_out, d_stats, d_bad, m_rows, k_cols); break;
    default: return -1;
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

void apply_sign64_inplace_f64(double v[64]) {
  for (int w = 0; w < 2; ++w) {
    const uint32_t mask = sign64_word(w);
    for (int b = 0; b < 32; ++b) {
      if ((mask >> b) & 1u) v[w * 32 + b] = -v[w * 32 + b];
    }
  }
}

void fwht64_inplace_f64(double v[64]) {
  for (int stride = 1; stride < 64; stride <<= 1) {
    const int step = stride << 1;
    for (int base = 0; base < 64; base += step) {
      for (int i = 0; i < stride; ++i) {
        const double a = v[base + i];
        const double b = v[base + i + stride];
        v[base + i] = a + b;
        v[base + i + stride] = a - b;
      }
    }
  }
  for (int i = 0; i < 64; ++i) v[i] *= 0.125;
}

void rot128_2x64_fwd_f64(double v[128]) {
  apply_sign64_inplace_f64(&v[0]);
  fwht64_inplace_f64(&v[0]);
  apply_sign64_inplace_f64(&v[64]);
  fwht64_inplace_f64(&v[64]);
}

bool compute_rotated_ldlq_factors_host(const float* hessian_host, int k_cols, float damping,
                                       std::vector<float>& f_low_out, std::vector<float>& d_diag_out) {
  if (!std::isfinite(damping) || damping < 0.0f || k_cols <= 0 || (k_cols % 128) != 0) return false;
  const int nb = k_cols / 128;
  const size_t kk = static_cast<size_t>(k_cols) * static_cast<size_t>(k_cols);
  std::vector<double> hr(kk);
  double diag_sum = 0.0;
  for (int i = 0; i < k_cols; ++i) {
    for (int j = 0; j < k_cols; ++j) {
      const float hij = hessian_host[static_cast<size_t>(i) * k_cols + j];
      const float hji = hessian_host[static_cast<size_t>(j) * k_cols + i];
      if (!std::isfinite(hij) || !std::isfinite(hji)) return false;
      const double v = 0.5 * (static_cast<double>(hij) + static_cast<double>(hji));
      if (!std::isfinite(v)) return false;
      hr[static_cast<size_t>(i) * k_cols + j] = v;
    }
    diag_sum += hr[static_cast<size_t>(i) * k_cols + i];
  }
  if (!std::isfinite(diag_sum)) return false;
  const double reg_d = std::max(static_cast<double>(damping) * (diag_sum / std::max(1, k_cols)), 1e-8);
  if (!std::isfinite(reg_d)) return false;
  for (int i = 0; i < k_cols; ++i) hr[static_cast<size_t>(i) * k_cols + i] += reg_d;

  // Rotate rows and columns of H by R_64 blockwise in double precision:
  for (int i = 0; i < k_cols; ++i) {
    double* row = hr.data() + static_cast<size_t>(i) * k_cols;
    for (int b = 0; b < nb; ++b) rot128_2x64_fwd_f64(row + b * 128);
  }
  std::vector<double> col_buf(128);
  for (int j = 0; j < k_cols; ++j) {
    for (int b = 0; b < nb; ++b) {
      for (int t = 0; t < 128; ++t) col_buf[t] = hr[static_cast<size_t>(b * 128 + t) * k_cols + j];
      rot128_2x64_fwd_f64(col_buf.data());
      for (int t = 0; t < 128; ++t) hr[static_cast<size_t>(b * 128 + t) * k_cols + j] = col_buf[t];
    }
  }

  // Permute into causal [b, q, st, i] order and symmetrize in double precision:
  std::vector<int> full_perm(k_cols);
  for (int b = 0; b < nb; ++b) {
    for (int s = 0; s < 128; ++s) full_perm[b * 128 + s] = b * 128 + perm128_col(s);
  }
  std::vector<double> h_rev(kk);
  for (int i = 0; i < k_cols; ++i) {
    const int pi = full_perm[k_cols - 1 - i];
    for (int j = 0; j <= i; ++j) {
      const int pj = full_perm[k_cols - 1 - j];
      const double hij = 0.5 * (hr[static_cast<size_t>(pi) * k_cols + pj] +
                                hr[static_cast<size_t>(pj) * k_cols + pi]);
      if (!std::isfinite(hij)) return false;
      h_rev[static_cast<size_t>(i) * k_cols + j] = hij;
      h_rev[static_cast<size_t>(j) * k_cols + i] = hij;
    }
  }

  // In-place lower-triangular Cholesky on reversed H_perm: h_rev = L L^T
  for (int i = 0; i < k_cols; ++i) {
    for (int j = 0; j <= i; ++j) {
      double s = h_rev[static_cast<size_t>(i) * k_cols + j];
      for (int p = 0; p < j; ++p) {
        s -= h_rev[static_cast<size_t>(i) * k_cols + p] * h_rev[static_cast<size_t>(j) * k_cols + p];
      }
      if (i == j) {
        if (!std::isfinite(s) || !(s > 0.0)) return false;
        h_rev[static_cast<size_t>(i) * k_cols + i] = std::sqrt(s);
      } else {
        const double v = s / h_rev[static_cast<size_t>(j) * k_cols + j];
        if (!std::isfinite(v)) return false;
        h_rev[static_cast<size_t>(i) * k_cols + j] = v;
      }
    }
  }

  std::vector<double> u_f64(kk, 0.0);
  d_diag_out.assign(k_cols, 1.0f);
  for (int j_rev = 0; j_rev < k_cols; ++j_rev) {
    const double l_jj = h_rev[static_cast<size_t>(j_rev) * k_cols + j_rev];
    const int r_orig = k_cols - 1 - j_rev;
    const double d_sq = std::max(l_jj * l_jj, static_cast<double>(std::numeric_limits<float>::min()));
    const float d_val = static_cast<float>(d_sq);
    if (!std::isfinite(d_val) || !(d_val > 0.0f)) return false;
    d_diag_out[r_orig] = d_val;
    for (int i_rev = j_rev + 1; i_rev < k_cols; ++i_rev) {
      const int c_orig = k_cols - 1 - i_rev;  // c_orig < r_orig (strictly lower-triangular!)
      const double u_val = h_rev[static_cast<size_t>(i_rev) * k_cols + j_rev] / l_jj;
      if (!std::isfinite(u_val)) return false;
      u_f64[static_cast<size_t>(r_orig) * k_cols + c_orig] = u_val;
    }
  }

  // Solve U_SS * B_SP = U_SP in FP64 via forward substitution on each 32-weight slice S = [s0 : s0+32)
  // while preserving intra-slice U_SS entries in columns [s0 : s0+i):
  for (int s0 = 32; s0 < k_cols; s0 += 32) {
    for (int i = 1; i < 32; ++i) {
      const size_t row_i = static_cast<size_t>(s0 + i) * k_cols;
      for (int m = 0; m < i; ++m) {
        const double u_im = u_f64[row_i + static_cast<size_t>(s0 + m)];
        const size_t row_m = static_cast<size_t>(s0 + m) * k_cols;
        for (int p = 0; p < s0; ++p) {
          u_f64[row_i + p] -= u_im * u_f64[row_m + p];
        }
      }
    }
  }

  f_low_out.assign(kk, 0.0f);
  for (size_t idx = 0; idx < kk; ++idx) {
    const float f_val = static_cast<float>(u_f64[idx]);
    if (!std::isfinite(f_val)) return false;
    f_low_out[idx] = f_val;
  }
  return true;
}

template <typename KernelFn>
int encode_common_blocks(int gpu_id, int type, const void* src_host, size_t in_block_bytes, int64_t n_blocks,
                         uint8_t* out_host, double* out_sqnr_db, KernelFn launch_rot) {
  const int bb = block_bytes(type);
  if (gpu_id < 0 || gpu_id >= 16 || bb <= 0 || in_block_bytes == 0 || n_blocks <= 0 || !src_host || !out_host) {
    return -1;
  }
  // Stream in <= 131,072-block (16M-weight, <= 139 MiB VRAM) chunks so multi-GiB MoE tensors fit easily on 16 GiB V100:
  constexpr int64_t kMaxChunkBlocks = 131072;
  const int64_t cap_blocks = std::min<int64_t>(n_blocks, kMaxChunkBlocks);

  DevBuf& db = g_devs[gpu_id];
  std::lock_guard<std::mutex> lk(db.mu);
  if (cudaSetDevice(gpu_id) != cudaSuccess) return -2;

  const size_t cap_in_bytes = static_cast<size_t>(cap_blocks) * in_block_bytes;
  const size_t cap_elems = static_cast<size_t>(cap_blocks) * 128ull;
  const size_t cap_out_bytes = static_cast<size_t>(cap_blocks) * static_cast<size_t>(bb);
  if (!db.ensure(cap_in_bytes, cap_elems, cap_out_bytes)) return -3;
  if (cudaMemset(db.d_stats, 0, 2 * sizeof(double)) != cudaSuccess ||
      cudaMemset(db.d_bad, 0, sizeof(int)) != cudaSuccess) {
    return -5;
  }

  const uint8_t* src_bytes = static_cast<const uint8_t*>(src_host);
  for (int64_t blk_off = 0; blk_off < n_blocks; blk_off += kMaxChunkBlocks) {
    const int64_t cur_blocks = std::min<int64_t>(kMaxChunkBlocks, n_blocks - blk_off);
    const size_t cur_in_bytes = static_cast<size_t>(cur_blocks) * in_block_bytes;
    const size_t cur_out_bytes = static_cast<size_t>(cur_blocks) * static_cast<size_t>(bb);

    if (cudaMemcpy(db.d_in, src_bytes + static_cast<size_t>(blk_off) * in_block_bytes,
                   cur_in_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
      return -4;
    }
    const unsigned rgrid = static_cast<unsigned>((cur_blocks + 7) / 8);
    launch_rot(rgrid, db.d_in, db.d_rot, cur_blocks);
    if (cudaGetLastError() != cudaSuccess) return -6;
    if (launch_encode(type, db.d_rot, db.d_out, db.d_stats, db.d_bad, cur_blocks) != 0) return -7;
    int h_bad = 0;
    if (cudaMemcpy(&h_bad, db.d_bad, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) return -9;
    if (h_bad != 0) return -11;
    if (cudaMemcpy(out_host + static_cast<size_t>(blk_off) * static_cast<size_t>(bb),
                   db.d_out, cur_out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
      return -8;
    }
  }

  double stats[2] = {0.0, 0.0};
  if (cudaMemcpy(stats, db.d_stats, sizeof(stats), cudaMemcpyDeviceToHost) != cudaSuccess) return -9;
  if (out_sqnr_db) {
    *out_sqnr_db = (stats[0] > 1e-30 && stats[1] > 1e-30) ? (10.0 * std::log10(stats[1] / stats[0])) : 99.0;
  }
  return 0;
}

}  // namespace

#define VTQ_ENC_API AXD_VTQ_API

extern "C" {

VTQ_ENC_API int vtq128_encode_q8_0(int gpu_id, int type, const uint8_t* q8_host, int64_t n_blocks,
                                   uint8_t* out_host, double* out_sqnr_db) {
  try {
    return encode_common_blocks(gpu_id, type, q8_host, 4ull * 34ull, n_blocks, out_host, out_sqnr_db,
                                [](unsigned rgrid, const uint8_t* d_in, float* d_rot, int64_t cur_blocks) {
                                  k_q8_0_to_rot2x64<<<rgrid, 256>>>(d_in, d_rot, cur_blocks);
                                });
  } catch (const std::bad_alloc&) {
    return -3;
  } catch (...) {
    return -12;
  }
}

VTQ_ENC_API int vtq128_encode_f32(int gpu_id, int type, const float* f32_host, int64_t n_blocks,
                                  uint8_t* out_host, double* out_sqnr_db) {
  try {
    return encode_common_blocks(gpu_id, type, f32_host, 128ull * sizeof(float), n_blocks, out_host, out_sqnr_db,
                                [](unsigned rgrid, const uint8_t* d_in, float* d_rot, int64_t cur_blocks) {
                                  k_f32_to_rot2x64<<<rgrid, 256>>>(reinterpret_cast<const float*>(d_in), d_rot, cur_blocks);
                                });
  } catch (const std::bad_alloc&) {
    return -3;
  } catch (...) {
    return -12;
  }
}

VTQ_ENC_API int vtq128_encode_bf16(int gpu_id, int type, const uint16_t* bf16_host, int64_t n_blocks,
                                   uint8_t* out_host, double* out_sqnr_db) {
  try {
    return encode_common_blocks(gpu_id, type, bf16_host, 128ull * sizeof(uint16_t), n_blocks, out_host, out_sqnr_db,
                                [](unsigned rgrid, const uint8_t* d_in, float* d_rot, int64_t cur_blocks) {
                                  k_bf16_to_rot2x64<<<rgrid, 256>>>(reinterpret_cast<const uint16_t*>(d_in), d_rot, cur_blocks);
                                });
  } catch (const std::bad_alloc&) {
    return -3;
  } catch (...) {
    return -12;
  }
}

VTQ_ENC_API int vtq128_encode_f16(int gpu_id, int type, const uint16_t* f16_host, int64_t n_blocks,
                                  uint8_t* out_host, double* out_sqnr_db) {
  try {
    return encode_common_blocks(gpu_id, type, f16_host, 128ull * sizeof(uint16_t), n_blocks, out_host, out_sqnr_db,
                                [](unsigned rgrid, const uint8_t* d_in, float* d_rot, int64_t cur_blocks) {
                                  k_f16_to_rot2x64<<<rgrid, 256>>>(reinterpret_cast<const uint16_t*>(d_in), d_rot, cur_blocks);
                                });
  } catch (const std::bad_alloc&) {
    return -3;
  } catch (...) {
    return -12;
  }
}

VTQ_ENC_API int vtq128_encode_f32_ldlq(int gpu_id, int type, const float* f32_host, int m_rows, int k_cols,
                                       const float* hessian_host, float damping,
                                       uint8_t* out_host, double* out_sqnr_db) {
  try {
    const int bb = block_bytes(type);
    if (gpu_id < 0 || gpu_id >= 16 || bb <= 0 || m_rows <= 0 || k_cols <= 0 || (k_cols % 128) != 0 ||
        !f32_host || !hessian_host || !out_host) {
      return -1;
    }

    std::vector<float> f_low, d_diag;
    if (!compute_rotated_ldlq_factors_host(hessian_host, k_cols, damping, f_low, d_diag)) return -10;

    DevBuf& db = g_devs[gpu_id];
    std::lock_guard<std::mutex> lk(db.mu);
    if (cudaSetDevice(gpu_id) != cudaSuccess) return -2;

    const int64_t n_blocks = static_cast<int64_t>(m_rows) * (k_cols / 128);
    const size_t n_elems = static_cast<size_t>(m_rows) * static_cast<size_t>(k_cols);
    const size_t in_bytes = n_elems * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(n_blocks) * static_cast<size_t>(bb);
    if (!db.ensure(in_bytes, n_elems, out_bytes)) return -3;

    float* d_w_perm = nullptr;
    float* d_err = nullptr;
    float* d_f_low = nullptr;
    float* d_d_diag = nullptr;
    auto cleanup = [&]() {
      if (d_w_perm) cudaFree(d_w_perm);
      if (d_err) cudaFree(d_err);
      if (d_f_low) cudaFree(d_f_low);
      if (d_d_diag) cudaFree(d_d_diag);
    };

    if (cudaMalloc(&d_w_perm, in_bytes) != cudaSuccess ||
        cudaMalloc(&d_err, in_bytes) != cudaSuccess ||
        cudaMalloc(&d_f_low, f_low.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_d_diag, d_diag.size() * sizeof(float)) != cudaSuccess) {
      cleanup();
      return -3;
    }

    int rc = 0;
    if (cudaMemcpy(db.d_in, f32_host, in_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_f_low, f_low.data(), f_low.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_d_diag, d_diag.data(), d_diag.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(db.d_stats, 0, 2 * sizeof(double)) != cudaSuccess ||
        cudaMemset(db.d_bad, 0, sizeof(int)) != cudaSuccess) {
      cleanup();
      return -4;
    }

    const unsigned rgrid = static_cast<unsigned>((n_blocks + 7) / 8);
    k_f32_to_rot2x64<<<rgrid, 256>>>(reinterpret_cast<const float*>(db.d_in), db.d_rot, n_blocks);
    const unsigned pgrid = static_cast<unsigned>((n_elems + 255) / 256);
    k_rot_to_causal_perm<<<pgrid, 256>>>(db.d_rot, d_w_perm, m_rows, k_cols);
    if (cudaGetLastError() != cudaSuccess) {
      cleanup();
      return -6;
    }
    if (launch_encode_ldlq(type, d_w_perm, d_f_low, d_d_diag, d_err, db.d_out, db.d_stats, db.d_bad, m_rows, k_cols) != 0) {
      cleanup();
      return -7;
    }
    int h_bad = 0;
    if (cudaMemcpy(&h_bad, db.d_bad, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) rc = -9;
    if (rc == 0 && h_bad != 0) rc = -11;
    if (rc == 0 && cudaMemcpy(out_host, db.d_out, out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) rc = -8;
    double stats[2] = {0.0, 0.0};
    if (rc == 0 && cudaMemcpy(stats, db.d_stats, sizeof(stats), cudaMemcpyDeviceToHost) != cudaSuccess) rc = -9;
    cleanup();
    if (rc != 0) return rc;
    if (out_sqnr_db) {
      *out_sqnr_db = (stats[0] > 1e-30 && stats[1] > 1e-30) ? (10.0 * std::log10(stats[1] / stats[0])) : 99.0;
    }
    return 0;
  } catch (const std::bad_alloc&) {
    return -3;
  } catch (...) {
    return -12;
  }
}

}  // extern "C"

#ifdef VTQ_ENC_MAIN
#include <chrono>
#include <random>
int main(int argc, char** argv) {
  int gpu = (argc > 1) ? std::atoi(argv[1]) : 0;
  const int64_t n_blocks = 32768;  // 4.19M weights
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 0.03f);
  std::vector<float> w(static_cast<size_t>(n_blocks) * 128);
  for (float& v : w) v = nd(rng);

  const int types[6] = {kVTQ_T2, kVTQ_T2P5, kVTQ_T3, kVTQ_T3P5, kVTQ_T4, kVTQ_T5};
  const char* names[6] = {"VTQ_T2", "VTQ_T2P5", "VTQ_T3", "VTQ_T3P5", "VTQ_T4", "VTQ_T5"};
  const double min_db[6] = {10.0, 12.6, 15.9, 18.6, 22.0, 28.0};

  for (int i = 0; i < 6; ++i) {
    const int bb = block_bytes(types[i]);
    std::vector<uint8_t> out(static_cast<size_t>(n_blocks) * bb);
    double sqnr = 0.0;
    if (vtq128_encode_f32(gpu, types[i], w.data(), 1024, out.data(), &sqnr) != 0) return 1;
    auto t0 = std::chrono::steady_clock::now();
    if (vtq128_encode_f32(gpu, types[i], w.data(), n_blocks, out.data(), &sqnr) != 0) return 1;
    auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double mwt_s = (static_cast<double>(n_blocks) * 128.0 / 1e6) / (ms / 1e3);

    double host_err = 0.0, host_sig = 0.0;
    for (int b = 0; b < 64; ++b) {
      float dec[128];
      switch (types[i]) {
        case kVTQ_T2:   dequant_block_vtq_t2(out.data() + b * bb, dec); break;
        case kVTQ_T2P5: dequant_block_vtq_t2p5(out.data() + b * bb, dec); break;
        case kVTQ_T3:   dequant_block_vtq_t3(out.data() + b * bb, dec); break;
        case kVTQ_T3P5: dequant_block_vtq_t3p5(out.data() + b * bb, dec); break;
        case kVTQ_T4:   dequant_block_vtq_t4(out.data() + b * bb, dec); break;
        default:        dequant_block_vtq_t5(out.data() + b * bb, dec); break;
      }
      for (int k = 0; k < 128; ++k) {
        const double r = w[b * 128 + k];
        const double d = r - dec[k];
        host_sig += r * r;
        host_err += d * d;
      }
    }
    const double host_db = 10.0 * std::log10(host_sig / host_err);

    // Test M=19 (includes M % 8 != 0 tail!) x nb=2 swizzle roundtrip:
    std::vector<uint8_t> qp(19 * 2 * bb);
    pack_vtq_matrix_qp(types[i], out.data(), 2 * bb, qp.data(), 19, 2);
    for (int r = 0; r < 19; ++r) {
      std::vector<uint8_t> unp(2 * bb);
      unpack_vtq_row_qp(types[i], qp.data(), 19, 2, r, unp.data());
      if (std::memcmp(unp.data(), out.data() + r * 2 * bb, 2 * bb) != 0) {
        std::fprintf(stderr, "FAIL swizzle roundtrip on %s row=%d\n", names[i], r);
        return 1;
      }
    }

    std::printf("%-9s (id=%d, %2d B/128, %.3f bpw): GPU SQNR=%6.3f dB | Host Unrot SQNR=%6.3f dB | %5.1f ms (%7.1f Mwt/s)\n",
                names[i], types[i], bb, bb * 8.0 / 128.0, sqnr, host_db, ms, mwt_s);
    if (sqnr < min_db[i] || std::fabs(sqnr - host_db) > 0.25) {
      std::fprintf(stderr, "FAIL SQNR check on %s\n", names[i]);
      return 1;
    }

    // Tail-warp (n_blocks = 19, 19 % 8 != 0) + mixed zero/non-zero block check under Volta ITS:
    std::vector<float> w_tail(19 * 128);
    std::memcpy(w_tail.data(), w.data(), 19 * 128 * sizeof(float));
    std::memset(w_tail.data() + 17 * 128, 0, 128 * sizeof(float));  // zero block inside tail warp (blocks 16..18)
    std::vector<uint8_t> out_tail(19 * bb, 0xA5u);
    double sqnr_tail = 0.0;
    if (vtq128_encode_f32(gpu, types[i], w_tail.data(), 19, out_tail.data(), &sqnr_tail) != 0) {
      std::fprintf(stderr, "FAIL tail-warp encode on %s\n", names[i]);
      return 1;
    }
    for (int b_chk : {16, 17, 18}) {
      if (b_chk != 17 && std::memcmp(out_tail.data() + b_chk * bb, out.data() + b_chk * bb, bb) != 0) {
        std::fprintf(stderr, "FAIL tail-warp parity on %s block=%d\n", names[i], b_chk);
        return 1;
      }
      if (b_chk == 17) {
        for (int bi = 0; bi < bb; ++bi) {
          if (out_tail[17 * bb + bi] != 0u) {
            std::fprintf(stderr, "FAIL zero-block encode in tail warp on %s\n", names[i]);
            return 1;
          }
        }
      }
    }
  }

  // Verify direct BF16 & FP16 encoders:
  std::vector<uint16_t> w_bf16(1024 * 128), w_f16(1024 * 128);
  for (size_t idx = 0; idx < w_bf16.size(); ++idx) {
    uint32_t fb;
    std::memcpy(&fb, &w[idx], 4);
    w_bf16[idx] = static_cast<uint16_t>((fb + 0x7FFFu + ((fb >> 16) & 1u)) >> 16);
    const __half hf = __float2half_rn(w[idx]);
    std::memcpy(&w_f16[idx], &hf, 2);
  }
  std::vector<uint8_t> out_bf16(1024 * 82), out_f16(1024 * 82);
  double db_bf16 = 0.0, db_f16 = 0.0;
  if (vtq128_encode_bf16(gpu, kVTQ_T5, w_bf16.data(), 1024, out_bf16.data(), &db_bf16) != 0 || db_bf16 < 28.0) {
    std::fprintf(stderr, "FAIL BF16 encoder check (db=%.3f)\n", db_bf16);
    return 1;
  }
  if (vtq128_encode_f16(gpu, kVTQ_T5, w_f16.data(), 1024, out_f16.data(), &db_f16) != 0 || db_f16 < 28.0) {
    std::fprintf(stderr, "FAIL FP16 encoder check (db=%.3f)\n", db_f16);
    return 1;
  }
  std::printf("Direct BF16/FP16 VTQ_T5 SQNR: BF16=%.3f dB, FP16=%.3f dB [PASS]\n", db_bf16, db_f16);

  // Direct Q8_0 encoder byte-exact parity against unpacked FP32 across all 6 tiers:
  {
    constexpr int kQ8Blocks128 = 256;
    std::vector<uint8_t> w_q8(kQ8Blocks128 * 4 * 34);
    std::vector<float> w_q8_f32(kQ8Blocks128 * 128);
    for (int sub = 0; sub < kQ8Blocks128 * 4; ++sub) {
      float amax = 0.0f;
      for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(w[sub * 32 + j]));
      const __half hd = __float2half_rn(amax > 0.0f ? (amax / 127.0f) : 0.0f);
      const float fd = __half2float(hd);
      uint8_t* dst_q8 = w_q8.data() + sub * 34;
      std::memcpy(dst_q8, &hd, 2);
      for (int j = 0; j < 32; ++j) {
        const int qv = (fd > 0.0f)
                           ? std::max(-127, std::min(127, static_cast<int>(std::nearbyint(w[sub * 32 + j] / fd))))
                           : 0;
        const int8_t qi = static_cast<int8_t>(qv);
        std::memcpy(dst_q8 + 2 + j, &qi, 1);
        w_q8_f32[sub * 32 + j] = fd * static_cast<float>(qi);
      }
    }
    const int tier_ids[6] = {kVTQ_T2, kVTQ_T2P5, kVTQ_T3, kVTQ_T3P5, kVTQ_T4, kVTQ_T5};
    const size_t tier_bb[6] = {34, 42, 50, 58, 66, 82};
    for (int ti = 0; ti < 6; ++ti) {
      std::vector<uint8_t> o_q8(kQ8Blocks128 * tier_bb[ti]), o_f32(kQ8Blocks128 * tier_bb[ti]);
      double sq_q8 = 0.0, sq_f32 = 0.0;
      if (vtq128_encode_q8_0(gpu, tier_ids[ti], w_q8.data(), kQ8Blocks128, o_q8.data(), &sq_q8) != 0 ||
          vtq128_encode_f32(gpu, tier_ids[ti], w_q8_f32.data(), kQ8Blocks128, o_f32.data(), &sq_f32) != 0 ||
          o_q8 != o_f32) {
        std::fprintf(stderr, "FAIL Q8_0 vs FP32 parity check on tier %d\n", tier_ids[ti]);
        return 1;
      }
    }
    std::printf("Direct Q8_0 6-tier byte-exact parity against FP32 [PASS]\n");
  }

  // Verify GPU LDLQ Hessian feedback gain on correlated activations [64 x 256] + NaN rejection:
  constexpr int kM = 64, kK = 256, kSamples = 512;
  std::vector<float> x_cal(kSamples * kK);
  for (int s = 0; s < kSamples; ++s) {
    float prev = 0.0f;
    for (int c = 0; c < kK; ++c) {
      const float z = nd(rng) * 33.0f;
      prev = (c == 0) ? z : (0.82f * prev + std::sqrt(1.0f - 0.82f * 0.82f) * z);
      const float gain = std::exp(-1.2f + 3.0f * static_cast<float>(c) / (kK - 1));
      x_cal[s * kK + c] = prev * gain;
    }
  }
  std::vector<float> hess(kK * kK, 0.0f);
  for (int s = 0; s < kSamples; ++s) {
    const float* xs = x_cal.data() + s * kK;
    for (int i = 0; i < kK; ++i) {
      for (int j = 0; j < kK; ++j) hess[i * kK + j] += xs[i] * xs[j] / kSamples;
    }
  }
  std::vector<uint8_t> out_plain(kM * 2 * 34), out_ldlq(kM * 2 * 34);
  double db_p = 0.0, db_l = 0.0;
  if (vtq128_encode_f32(gpu, kVTQ_T2, w.data(), kM * 2, out_plain.data(), &db_p) != 0) return 1;
  if (vtq128_encode_f32_ldlq(gpu, kVTQ_T2, w.data(), kM, kK, hess.data(), 1e-2f, out_ldlq.data(), &db_l) != 0) return 1;

  auto eval_wx_sqnr = [&](const std::vector<uint8_t>& blob) {
    std::vector<float> w_dec(kM * kK);
    for (int b = 0; b < kM * 2; ++b) dequant_block_vtq_t2(blob.data() + b * 34, w_dec.data() + b * 128);
    double sig = 0.0, err = 0.0;
    for (int r = 0; r < kM; ++r) {
      for (int s = 0; s < kSamples; ++s) {
        double yr = 0.0, yq = 0.0;
        for (int c = 0; c < kK; ++c) {
          yr += static_cast<double>(w[r * kK + c]) * x_cal[s * kK + c];
          yq += static_cast<double>(w_dec[r * kK + c]) * x_cal[s * kK + c];
        }
        sig += yr * yr;
        err += (yr - yq) * (yr - yq);
      }
    }
    return 10.0 * std::log10(sig / err);
  };
  const double wx_plain = eval_wx_sqnr(out_plain);
  const double wx_ldlq = eval_wx_sqnr(out_ldlq);
  if (wx_ldlq - wx_plain < 1.5) {
    std::fprintf(stderr, "FAIL GPU LDLQ gain check (plain=%.2f, ldlq=%.2f)\n", wx_plain, wx_ldlq);
    return 1;
  }
  std::printf("GPU LDLQ Check (VTQ_T2 2.125 bpw): Plain WX=%.2f dB -> LDLQ WX=%.2f dB (+%.2f dB) [PASS]\n",
              wx_plain, wx_ldlq, wx_ldlq - wx_plain);

  // Non-finite input & Hessian rejection check:
  std::vector<float> w_nan(128, 0.0f);
  w_nan[7] = std::numeric_limits<float>::quiet_NaN();
  std::vector<uint8_t> out_nan(68);
  if (vtq128_encode_f32(gpu, kVTQ_T2, w_nan.data(), 1, out_nan.data(), nullptr) == 0) {
    std::fprintf(stderr, "FAIL expected non-zero error on NaN input\n");
    return 1;
  }
  std::vector<float> hess_nan = hess;
  hess_nan[0] = std::numeric_limits<float>::quiet_NaN();
  if (vtq128_encode_f32_ldlq(gpu, kVTQ_T2, w.data(), 1, kK, hess_nan.data(), 1e-2f, out_nan.data(), nullptr) == 0) {
    std::fprintf(stderr, "FAIL expected non-zero error on NaN Hessian\n");
    return 1;
  }

  // Multi-chunk streaming boundary check (> 131,072 blocks with non-multiple-of-8 tail):
  {
    const int64_t n_big = 131072 + 19;
    std::vector<uint16_t> bf_big(static_cast<size_t>(n_big) * 128ull, 0x3F80u);
    for (size_t idx = 0; idx < 128ull * 19ull; ++idx) {
      bf_big[131072ull * 128ull + idx] = w_bf16[idx];
    }
    std::vector<uint8_t> out_big(static_cast<size_t>(n_big) * 82ull);
    std::vector<uint8_t> out_tail(19ull * 82ull);
    double sq_big = 0.0, sq_tail = 0.0;
    if (vtq128_encode_bf16(gpu, kVTQ_T5, bf_big.data(), n_big, out_big.data(), &sq_big) != 0 ||
        vtq128_encode_bf16(gpu, kVTQ_T5, w_bf16.data(), 19, out_tail.data(), &sq_tail) != 0 ||
        std::memcmp(out_big.data() + 131072ull * 82ull, out_tail.data(), out_tail.size()) != 0 ||
        !std::isfinite(sq_big)) {
      std::fprintf(stderr, "FAIL multi-chunk streaming parity check\n");
      return 1;
    }
  }

  std::printf("PASS: all 6 VTQ-128 CUDA encoders (F32/BF16/F16/Q8_0/LDLQ), host dequant & Quadpair swizzle checks passed.\n");
  return 0;
}
#endif
