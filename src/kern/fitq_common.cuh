#pragma once
// Volta sm_70+ FITQ 128-element rotated trellis kernels (GGUF types 58-63: FITQ_T2 .. FITQ_T5).
//
// Zero-stack-spill (STACK:0) SMEM-direct 4-step vectorized decoding across all 6 formats:
//   1. Register-only warp-shuffle R_128 = D(s_128) * H_128 forward transform + per-128-block INT8 quantizer
//      (FitqAct128 = 144 B = 4 * sizeof(block_q8_1), zero extra VRAM allocation in hc3::Scratch).
//   2. decode_4steps_smem<FTYPE>: loads 2-5 u32 words ONCE per 16 weights (8x fewer SMEM reads), eliminates
//      modulo/division, hoists block alignment, and turns k_syav/k_fitq0/k_fitq1 into compile-time immediates.
//   3. Batch-invariant dense GEMV kernels (exact rotated FP32 + Default-mode dp4a.u32.s32) supporting
//      multi-segment GemvArgs and EpStore / EpInject / EpCombine fused output stages with 128-bit vector loads.
//   4. Exact rotated FP32 routed-expert kernels (dense2 track: Mode::Exact / Mode::Reproducible / kcheck).
//   5. Grouped dp4a.u32.s32 routed-expert kernels (hc3 track: 2*n_ff split gate/up + fused SiLU*Mul+FWHT128+INT8
//      + down, specialized nc==1 fast path, 128-bit int4 activation loads, streaming ld.global.cs.nc.u32).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "exec/window.h"
#include "kern/deq.cuh"
#include "kern/fitq_smem_dec.cuh"
#include "kern/fitq_sp.cuh"
#include "kern/gemv.cuh"
#include "quant/fitq.h"

namespace vx::kern::fitq_k {

// 128-element rotated INT8 activation block: 144 B == 4 * sizeof(block_q8_1), 16-byte aligned qs[32].
struct alignas(16) FitqAct128 {
  float scale;
  float sum_a;
  uint32_t pad[2];
  int32_t qs[32];
};
static_assert(sizeof(FitqAct128) == 144, "FitqAct128 must match 4 x block_q8_1 (144 bytes)");

int& fitq_disable_dense_dp4a_tls();

struct ScopedDenseDp4aDisable {
  bool active = false;
  explicit ScopedDenseDp4aDisable(bool disable) : active(disable) {
    if (active) ++fitq_disable_dense_dp4a_tls();
  }
  ~ScopedDenseDp4aDisable() {
    if (active) --fitq_disable_dense_dp4a_tls();
  }
};

inline bool dense_dp4a_enabled() {
  if (fitq_disable_dense_dp4a_tls() > 0) return false;
  static const bool flag = [] {
    const char* s = std::getenv("VX_FITQ_DENSE_DP4A");
    return (s && *s) ? (std::atoi(s) != 0) : true;
  }();
  return flag;
}

__device__ __forceinline__ int32_t dp4a_u8s8(uint32_t a_u8, int32_t b_s8, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  int32_t d;
  asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a_u8), "r"(static_cast<uint32_t>(b_s8)), "r"(c));
  return d;
#else
  int32_t acc = c;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int32_t av = static_cast<int32_t>((a_u8 >> (8 * k)) & 0xFFu);
    const int32_t bv = static_cast<int32_t>(static_cast<int8_t>((static_cast<uint32_t>(b_s8) >> (8 * k)) & 0xFFu));
    acc += av * bv;
  }
  return acc;
#endif
}

__device__ __forceinline__ int32_t pack_s8x4(int q0, int q1, int q2, int q3) {
  const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
  return static_cast<int32_t>(u);
}

// 100%-in-register R_128 = D(s_128) * H_128 forward transform across one warp (32 lanes x 4 floats = 128 elems).
__device__ __forceinline__ void fwht128_sign_in_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
  const uint32_t sm = (quant::fitq::sign128_word(lane >> 3) >> ((lane & 7) * 4)) & 0xFu;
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
  v0 *= quant::fitq::kInvSqrt128;
  v1 *= quant::fitq::kInvSqrt128;
  v2 *= quant::fitq::kInvSqrt128;
  v3 *= quant::fitq::kInvSqrt128;
}

// Quantize one warp's 128 floats -> FitqAct128 (in-register R_128 + per-128 amax/sum_a, zero SMEM).
__device__ __forceinline__ void quant_act128_in_reg(float v0, float v1, float v2, float v3, int lane, FitqAct128* dst) {
  fwht128_sign_in_reg(v0, v1, v2, v3, lane);
  float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
  const float scale = (mx > 0.0f && isfinite(mx)) ? (mx * (1.0f / 127.0f)) : 0.0f;
  const float inv_s = (mx > 0.0f && isfinite(mx)) ? (127.0f / mx) : 0.0f;
  const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
  const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
  const int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
  const int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
  dst->qs[lane] = pack_s8x4(q0, q1, q2, q3);
  int32_t lsum = q0 + q1 + q2 + q3;
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
  if (lane == 0) {
    dst->scale = scale;
    dst->sum_a = static_cast<float>(lsum);
  }
}

// Evict-first streaming global load for MoE weights (preserves L2 for dense weights & activations).
__device__ __forceinline__ uint32_t wld_cs_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__)
  uint32_t v;
  asm("ld.global.cs.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
#else
  return *p;
#endif
}

// Warp-cooperative coalesced load of nbytes (2-byte aligned) into sm_u32 with zero global over-read.
// STREAM_CS=true uses ld.global.cs.nc.u32 (MoE); STREAM_CS=false uses wld (dense L2-cached).
template <bool STREAM_CS = false>
__device__ __forceinline__ int stage_fitq_bytes_warp(const uint8_t* src, int nbytes, int lane, uint32_t* sm_u32) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  const int lead = static_cast<int>(addr & 3u);
  const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
  const int total = lead + nbytes;
  const int nw_full = total >> 2;
  const int first_full = lead ? 1 : 0;
  if (lead && lane == 0) {
    sm_u32[0] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(src))) << 16;
  }
  for (int i = first_full + lane; i < nw_full; i += 32) {
    sm_u32[i] = STREAM_CS ? wld_cs_u32(s4 + i) : wld(s4 + i);
  }
  if ((total & 2) != 0 && lane == 0) {
    sm_u32[nw_full] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s4 + nw_full)));
  }
  return lead;
}


}  // namespace vx::kern::fitq_k
