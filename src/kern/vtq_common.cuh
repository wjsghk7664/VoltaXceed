#pragma once
// Volta sm_70 Native VTQ 1.0 Kernels (GGUF types 64..69: VTQ_T2 .. VTQ_T5).
//
// Engineered specifically for NVIDIA Volta (sm_70):
//   1. Half-Warp Dual-Block R_64 = (1/8) * H_64 * D(s_64) in-register rotation (4 shuffles, 2 blocks/warp)
//      packing directly into 144-byte Quadpair-ordered VtqAct128 (reusing hc3::Scratch::xq / hq with 0 extra VRAM!).
//   2. Pre-Swizzled [M=8 x K=128] Volta Quadpair Super-Tile execution (ZERO weight SMEM, ZERO __syncwarp, ZERO IMUL):
//      - nc == 1 fast path: 1 warp decodes 8 rows simultaneously in registers and executes 8x dp4a + 2x xor-shuffles!
//      - nc == 2..8 Tensor Core path: 1 warp feeds 0x6000 exact zero-residual half2 A-fragments and 0x6480 zero-centered
//        half2 B-fragments directly into Volta `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32` (125 TFLOPS HMMA!),
//        computing 8 rows x up to 8 tokens in a SINGLE weight load pass!
//   3. 1-Wave 32-rows/CTA (64 CTAs for H=2048 <= 80 SMs) SMEM-cached down kernel eliminating Wave-2 tail stalls.
//   4. Batch-invariant dense GEMV & Exact FP32 dense2 routed-expert fallback kernels (supporting both canonical & QP).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "exec/window.h"
#include "kern/deq.cuh"
#include "kern/gemv.cuh"
#include "quant/vtq.h"

namespace vx::kern::vtq_k {

// 128-element (2 x R_64) Quadpair-ordered activation block: 144 B == 4 * sizeof(hc3::block_q8_1) == sizeof(FitqAct128).
struct alignas(16) VtqAct128 {
  float scale;
  int16_t sum_q[4];
  uint32_t pad;
  int32_t qs[4][8];  // qs[q][2*st + h] matches lane slice q in 0..3, step st in 0..3!
};
static_assert(sizeof(VtqAct128) == 144, "VtqAct128 must be 144 bytes");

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

// Convert packed s8x4 -> two zero-centered half2 words (-127.0 .. +127.0) via 0x6400 - 1152.0 (0x6480):
__device__ __forceinline__ void s8x4_to_half2x2(int32_t s8x4, uint32_t& b01, uint32_t& b23) {
  const uint32_t u = static_cast<uint32_t>(s8x4) ^ 0x80808080u;
  constexpr uint32_t kExp6400 = 0x64006400u;
  constexpr uint32_t kBias1152 = 0x64806480u;
  const uint32_t r01 = __byte_perm(u, kExp6400, 0x5150u);
  const uint32_t r23 = __byte_perm(u, kExp6400, 0x5352u);
  const __half2 bias = *reinterpret_cast<const __half2*>(&kBias1152);
  *reinterpret_cast<__half2*>(&b01) = __hsub2(*reinterpret_cast<const __half2*>(&r01), bias);
  *reinterpret_cast<__half2*>(&b23) = __hsub2(*reinterpret_cast<const __half2*>(&r23), bias);
}

// Bit-exact zero-XU int32 -> float conversion for |x| <= 4,194,303 (2^22 - 1):
__device__ __forceinline__ float vtq_fast_i2f_s32_exact22(int32_t x) {
  return __uint_as_float(static_cast<uint32_t>(x + 0x4B400000)) - 12582912.0f;
}

// Native Turing sm_75+ mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 (130.5 TFLOPS FP16/FP32 TC):
__device__ __forceinline__ void vtq_mma_m16n8k8_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(b0));
#else
  (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)b0;
#endif
}

// Native Turing sm_75+ mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 (261 TOPS INT8 TC!):
__device__ __forceinline__ void vtq_imma_m8n8k16_u8s8(
    int32_t& d0, int32_t& d1, uint32_t a_u8, uint32_t b_s8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  asm volatile(
      "mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 "
      "{%0,%1}, {%2}, {%3}, {%0,%1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a_u8), "r"(b_s8));
#else
  (void)d0; (void)d1; (void)a_u8; (void)b_s8;
#endif
}

// Turing sm_75+ 8x8x128 VTQ-block IMMA.8816 (u8 x s8 -> s32) accumulation directly on VtqAct128 + decoded mw[8]:
// Replaces 8x scalar-emulated vtq_mma_m8n8k4 + 16x f16 conversions + quadpair reduction with 8 hardware IMMA.8816!
// Output ownership: lane owns row r = lane >> 2, cols c0 = 2*(lane & 3) -> acc0, c1 = c0 + 1 -> acc1.
__device__ __forceinline__ void vtq_accum_block_imma8816_sm75(
    float& acc0, float& acc1,
    const uint32_t (&mw)[8], float d_row,
    const VtqAct128* ax, int lane, int q) {
  const int r = lane >> 2;
  const int k4 = lane & 3;
  const int src_lane = (k4 << 2) + (r & 3) + ((r >> 2) << 4);
  int32_t id0 = 0, id1 = 0;
  int32_t pk[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float sx = 0.0f;
  int32_t bias_j = 0;
  if (ax) {
    const int4 p = __ldg(reinterpret_cast<const int4*>(ax->qs[q]));
    const int4 t = __ldg(reinterpret_cast<const int4*>(ax->qs[q]) + 1);
    pk[0] = p.x; pk[1] = p.y; pk[2] = p.z; pk[3] = p.w;
    pk[4] = t.x; pk[5] = t.y; pk[6] = t.z; pk[7] = t.w;
    sx = __ldg(&ax->scale);
    const uint32_t* sq = reinterpret_cast<const uint32_t*>(ax->sum_q);
    const uint32_t sq0 = __ldg(sq + 0);
    const uint32_t sq1 = __ldg(sq + 1);
    const int32_t s01 = static_cast<int16_t>(sq0 & 0xFFFFu) + static_cast<int16_t>(sq0 >> 16);
    const int32_t s23 = static_cast<int16_t>(sq1 & 0xFFFFu) + static_cast<int16_t>(sq1 >> 16);
    bias_j = (s01 + s23) << 7;
  }
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const uint32_t a_u8 = __shfl_sync(0xFFFFFFFFu, mw[z], src_lane);
    const uint32_t b_s8 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(pk[z]), src_lane);
    vtq_imma_m8n8k16_u8s8(id0, id1, a_u8, b_s8);
  }
  const int c0 = k4 * 2;
  const int c1 = c0 + 1;
  const float d_r = 0.5f * __shfl_sync(0xFFFFFFFFu, d_row, (r & 3) + ((r >> 2) << 4));
  const int l_c0 = (c0 & 3) + ((c0 >> 2) << 4);
  const int l_c1 = (c1 & 3) + ((c1 >> 2) << 4);
  const float sx0 = __shfl_sync(0xFFFFFFFFu, sx, l_c0);
  const float sx1 = __shfl_sync(0xFFFFFFFFu, sx, l_c1);
  const int32_t bs0 = __shfl_sync(0xFFFFFFFFu, bias_j, l_c0);
  const int32_t bs1 = __shfl_sync(0xFFFFFFFFu, bias_j, l_c1);
  acc0 = __fmaf_rn(vtq_fast_i2f_s32_exact22(id0 - bs0), d_r * sx0, acc0);
  acc1 = __fmaf_rn(vtq_fast_i2f_s32_exact22(id1 - bs1), d_r * sx1, acc1);
}

// Native Volta sm_70 mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 (with portable fallback on sm_75+):
__device__ __forceinline__ void vtq_mma_m8n8k4(
    float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
  const int lane = threadIdx.x & 31;
  const int q = (lane >> 2) & 3;
  const int rDa = (lane & 1) + 4 * (lane >> 4);
  const int rDb = rDa + 2;
  const int src_r0 = 4 * q + (rDa & 3) + 16 * (rDa >> 2);
  const int src_r1 = 4 * q + (rDb & 3) + 16 * (rDb >> 2);
  const uint32_t ar0_0 = __shfl_sync(0xffffffffu, a0, src_r0);
  const uint32_t ar0_1 = __shfl_sync(0xffffffffu, a1, src_r0);
  const uint32_t ar1_0 = __shfl_sync(0xffffffffu, a0, src_r1);
  const uint32_t ar1_1 = __shfl_sync(0xffffffffu, a1, src_r1);
  const float2 fa0_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_0));
  const float2 fa0_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar0_1));
  const float2 fa1_0 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_0));
  const float2 fa1_1 = __half22float2(*reinterpret_cast<const __half2*>(&ar1_1));
#pragma unroll
  for (int ci = 0; ci < 4; ++ci) {
    const int cD = (lane & 2) + (ci & 1) + 4 * (ci >> 1);
    const int src_c = 4 * q + (cD & 3) + 16 * (cD >> 2);
    const uint32_t bc0 = __shfl_sync(0xffffffffu, b0, src_c);
    const uint32_t bc1 = __shfl_sync(0xffffffffu, b1, src_c);
    const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&bc0));
    const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&bc1));
    const int idx0 = (ci & 1) + ((ci & 2) << 1);
    const int idx1 = idx0 + 2;
    d[idx0] += fa0_0.x * fb0.x + fa0_0.y * fb0.y + fa0_1.x * fb1.x + fa0_1.y * fb1.y;
    d[idx1] += fa1_0.x * fb0.x + fa1_0.y * fb0.y + fa1_1.x * fb1.x + fa1_1.y * fb1.y;
  }
#endif
}

// Quantize one warp's 128 floats -> Quadpair-ordered VtqAct128 (Half-warp dual R_64 in registers, ZERO SMEM!)
__device__ __forceinline__ void quant_vtq_act128_in_reg(
    float v0, float v1, float v2, float v3, int lane, VtqAct128* dst) {
  quant::vtq::rot128_2x64_in_reg(v0, v1, v2, v3, lane);
  float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
  const float scale = (mx > 0.0f && isfinite(mx)) ? (mx * (1.0f / 127.0f)) : 0.0f;
  const float inv_s = (mx > 0.0f && isfinite(mx)) ? (127.0f / mx) : 0.0f;
  const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
  const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
  const int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
  const int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));

  const int q_dst = (lane >> 2) & 3;
  const int w_dst = ((lane >> 4) << 2) | (lane & 3);
  dst->qs[q_dst][w_dst] = pack_s8x4(q0, q1, q2, q3);

  int32_t s_slice = q0 + q1 + q2 + q3;
  s_slice += __shfl_xor_sync(0xFFFFFFFFu, s_slice, 1);
  s_slice += __shfl_xor_sync(0xFFFFFFFFu, s_slice, 2);
  s_slice += __shfl_xor_sync(0xFFFFFFFFu, s_slice, 16);
  if ((lane & 19) == 0) {
    dst->sum_q[q_dst] = static_cast<int16_t>(s_slice);
  }
  if (lane == 0) {
    dst->scale = scale;
    dst->pad = 0u;
  }
}


}  // namespace vx::kern::vtq_k
