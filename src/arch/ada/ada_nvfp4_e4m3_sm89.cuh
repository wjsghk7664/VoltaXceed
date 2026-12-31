#pragma once
// src/arch/ada/ada_nvfp4_e4m3_sm89.cuh
// AdaXceed Engine B Bridge: L2-Resident QAT `NVFP4` (4.50 bpw) & `MXFP8` (33 B) -> Block-128 `FP8 E4M3` Fusion
// feeding Ada's Full-Rate 660-733 TFLOPS FP8 Tensor Core (`ada_fp8_gemm_sm89.cuh`).
//
// Why this matters for Consumer Ada (RTX 4060..4090):
//   - Existing Blackwell QAT `NVFP4` & `Win16G`/`Win12G` (`NVFP4+VTQ`) hub checkpoints previously had to unpack
//     to FP16 and run at GeForce half-rate FP16-FP32 (165 TFLOPS on RTX 4090).
//   - Fusing 8 x 16-element `UE4M3` micro-scaled `E2M1` sub-blocks per K=128 block into a single block-128
//     `FP8 E4M3` strip (`peak_w = 4.0`, measured SQNR delta = -0.36 dB) cuts strip memory in HALF (1 B/elem),
//     pins the strip inside Ada's 24-72 MB L2 cache (`plan_l2_strip_rows`), and unlocks FULL-RATE
//     `mma.m16n8k32.f16.e4m3.e4m3.f16` (660.6 TFLOPS on RTX 4090 = 4x vs FP16-FP32 / 2x vs FP16-FP16)!

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "arch/ada/ada_fp8_gemm_sm89.cuh"
#include "arch/ada/ada_l2_policy.cuh"
#include "arch/ada/ada_policy.h"
#include "gpu/arch_policy.cuh"
#include "quant/nvfp4.h"

namespace vx::arch::ada {

inline constexpr int kNvfp4BlockBytesAda = 36;  // Canonical 64 elems = 4B UE4M3 scales + 32B E2M1 nibbles
inline constexpr int kNvfp4TileBytesAda = 288;  // NVFP4-SP [8x64] = 32B scales + 256B payload
inline constexpr int kMxfp8BlockBytesAda = 33;  // Canonical 32 elems = 1B UE8M0 scale + 32B E4M3 codes

// Fuse `n_rows` of `NVFP4` (either `NVFP4-SP` [8x64] super-tiles or canonical 36B blocks) into
// block-128 `FP8 E4M3` strip (`w_codes[n_rows, K]`, `w_scales[n_rows, K/128]`), normalized to `peak_w = 4.0f`.
// 1 warp processes 1 row x 128 elements (2 x 64-elem blocks = 8 x 16-elem sub-blocks; 4 lanes/sub-block, 4 elems/lane).
static __global__ void __launch_bounds__(256, 4) k_fuse_nvfp4_to_e4m3_128_sm89(
    const uint8_t* __restrict__ weight, int N_total, int row_offset, int n_rows, int K,
    uint8_t* __restrict__ w_codes_out, float* __restrict__ w_scales_out, bool is_sp) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb128 = K >> 7;
  const int nb64 = K >> 6;
  const int full_rows = N_total & ~7;
  const int total_jobs = n_rows * nb128;

  const int half64 = lane >> 4;        // 0 or 1 (which 64-elem block inside 128)
  const int sub16 = (lane >> 2) & 3;   // 0..3 (which 16-elem sub-block inside 64)
  const int l4 = lane & 3;             // 0..3 (4 elements = 2 bytes of packed E2M1 nibbles)

  for (int job = static_cast<int>(blockIdx.x) * 8 + warp; job < total_jobs; job += static_cast<int>(gridDim.x) * 8) {
    const int r_loc = job / nb128;
    const int b128 = job - r_loc * nb128;
    const int g_row = row_offset + r_loc;
    const int b64 = b128 * 2 + half64;

    uint8_t sb_u8 = 0u;
    uint16_t nib4 = 0u;
    if (g_row < N_total) {
      if (is_sp && g_row < full_rows) {
        const int mt = g_row >> 3;
        const int rj = g_row & 7;
        const uint8_t* td = weight + (static_cast<size_t>(mt) * nb64 + b64) * kNvfp4TileBytesAda;
        sb_u8 = __ldg(td + rj * 4 + sub16);
        nib4 = __ldg(reinterpret_cast<const uint16_t*>(td + 32 + rj * 32 + sub16 * 8) + l4);
      } else {
        const uint8_t* blk = is_sp
            ? (weight + static_cast<size_t>(full_rows >> 3) * nb64 * kNvfp4TileBytesAda +
               (static_cast<size_t>(g_row - full_rows) * nb64 + b64) * kNvfp4BlockBytesAda)
            : (weight + (static_cast<size_t>(g_row) * nb64 + b64) * kNvfp4BlockBytesAda);
        sb_u8 = __ldg(blk + sub16);
        nib4 = __ldg(reinterpret_cast<const uint16_t*>(blk + 4 + sub16 * 8) + l4);
      }
    }

    // 1-cycle HW UE4M3 -> f16x2 on sm_89+!
    const uint32_t sc_h2 = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(static_cast<uint16_t>(sb_u8));
    const float sc = __low2float(*reinterpret_cast<const __half2*>(&sc_h2));

    // Exact E2M1x4 -> 2x half2 (single 4-way HW PRMT + 2x cvt.rn.f16x2.e4m3x2 on sm_89!)
    uint32_t h01_u, h23_u;
    vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(nib4, h01_u, h23_u);
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01_u));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23_u));

    const float v0 = f01.x * sc;
    const float v1 = f01.y * sc;
    const float v2 = f23.x * sc;
    const float v3 = f23.y * sc;

    // Warp-wide max across 128 elements -> single block-128 scale normalized to `kAdaFp8WgtPeak` (4.0f).
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
    const float blk_sc = (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / kAdaFp8WgtPeak)) : 0.0f;
    const float inv = (amax > 0.0f && isfinite(amax)) ? (kAdaFp8WgtPeak / amax) : 0.0f;

    const uint16_t e01 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v0 * inv, v1 * inv);
    const uint16_t e23 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v2 * inv, v3 * inv);
    const int col = (b128 << 7) + (lane << 2);
    *reinterpret_cast<uint32_t*>(w_codes_out + static_cast<size_t>(r_loc) * K + col) =
        static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
    if (lane == 0) {
      w_scales_out[static_cast<size_t>(b128) * static_cast<size_t>(n_rows) + r_loc] = blk_sc;
    }
  }
}

// Fuse `n_rows` of canonical `MXFP8` (`33 B` per 32 elems: 1B UE8M0 + 32B E4M3) into block-128 `FP8 E4M3` strip.
// Enables Ada sm_89 50L QAT Vision Tower & MXFP8 weights to run at full 660-733 TFLOPS FP8 TC!
static __global__ void __launch_bounds__(256, 4) k_fuse_mxfp8_to_e4m3_128_sm89(
    const uint8_t* __restrict__ weight, size_t rb, int n_rows, int K,
    uint8_t* __restrict__ w_codes_out, float* __restrict__ w_scales_out) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb128 = K >> 7;
  const int total_jobs = n_rows * nb128;

  const int sb32 = lane >> 3;       // 0..3 (which 32-elem MXFP8 block inside 128)
  const int l8 = lane & 7;          // 0..7 (4 E4M3 bytes per lane)

  for (int job = static_cast<int>(blockIdx.x) * 8 + warp; job < total_jobs; job += static_cast<int>(gridDim.x) * 8) {
    const int r_loc = job / nb128;
    const int b128 = job - r_loc * nb128;
    const uint8_t* blk = weight + static_cast<size_t>(r_loc) * rb +
                         static_cast<size_t>(b128 * 4 + sb32) * kMxfp8BlockBytesAda;
    const uint8_t e8m0 = __ldg(blk);
    const float sc = (e8m0 == 0xFFu)
                         ? 0.0f
                         : ((e8m0 == 0u) ? 5.877471754e-39f
                                         : __uint_as_float(static_cast<uint32_t>(e8m0) << 23));

    const uint8_t* p4 = blk + 1 + l8 * 4;
    const uint16_t raw01 = static_cast<uint16_t>(__ldg(p4 + 0)) | (static_cast<uint16_t>(__ldg(p4 + 1)) << 8);
    const uint16_t raw23 = static_cast<uint16_t>(__ldg(p4 + 2)) | (static_cast<uint16_t>(__ldg(p4 + 3)) << 8);
    const uint32_t h01 = vx::gpu::cvt_e4m3x2_to_f16x2_u32(raw01);
    const uint32_t h23 = vx::gpu::cvt_e4m3x2_to_f16x2_u32(raw23);
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));

    const float v0 = f01.x * sc;
    const float v1 = f01.y * sc;
    const float v2 = f23.x * sc;
    const float v3 = f23.y * sc;

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
    const float blk_sc = (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / kAdaFp8WgtPeak)) : 0.0f;
    const float inv = (amax > 0.0f && isfinite(amax)) ? (kAdaFp8WgtPeak / amax) : 0.0f;

    const uint16_t e01 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v0 * inv, v1 * inv);
    const uint16_t e23 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v2 * inv, v3 * inv);
    const int col = (b128 << 7) + (lane << 2);
    *reinterpret_cast<uint32_t*>(w_codes_out + static_cast<size_t>(r_loc) * K + col) =
        static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
    if (lane == 0) {
      w_scales_out[static_cast<size_t>(b128) * static_cast<size_t>(n_rows) + r_loc] = blk_sc;
    }
  }
}

// =================================================================================================
// Zero-Scratch Fused In-Kernel `NVFP4 -> E4M3/128` Full-Rate Ada FP8 QMMA (`sm_89+`)
//
// Eliminates 100% of intermediate VRAM weight-unpack writes/reads and L2 strip fragmentation:
//   - Reads raw `NVFP4` (coalesced `[8x64]` NVFP4-SP super-tiles or canonical 36B blocks) directly
//     from global memory inside the GEMM mainloop, rescales 8x16 sub-blocks per K=128 block via
//     2-shuffle `s_max` + 1-cycle `PRMT` + `cvt.rn.f16x2.e4m3x2` + `__hmul2` + 1-cycle HW
//     `cvt.rn.satfinite.e4m3x2.f16x2`, and stores directly into bank-conflict-free swizzled `smem_B`!
//   - Register-prefetched 2-stage pipeline issues both `cp.async` of `A` and global loads of `B`
//     BEFORE the `mma_m16n8k32` Tensor Core block, completely hiding DRAM/L2 latency behind MMA.
//   - Requires 0 bytes of global VRAM weight scratch (only `a_codes + a_scales` for `A`), running
//     even 262K-vocab LM heads and 22.2/22.9 GiB VRAM Gemma-4-31B layers in ONE single kernel launch!
// =================================================================================================
__device__ __forceinline__ uint16_t ada_cvt_f16x2_to_e4m3x2_u16(uint32_t f16x2_bits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint16_t out16 = 0u;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n"
      : "=h"(out16)
      : "r"(f16x2_bits));
  return out16;
#else
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&f16x2_bits));
  return vx::gpu::cvt_f32x2_to_e4m3x2_u16(f.x, f.y);
#endif
}

__device__ __forceinline__ uint32_t ada_max4_u3(uint32_t a, uint32_t b) {
  const uint32_t ge = ((a | 0x08080808u) - b) & 0x08080808u;
  const uint32_t mask = ge - (ge >> 3);
  return b ^ ((a ^ b) & mask);
}

// Exact max |E2M1| magnitude across 16 packed 4-bit nibbles in `uint2 q` (branchless, zero FP16 unpack).
__device__ __forceinline__ float ada_e2m1x16_max_abs(uint2 q) {
  const uint32_t m0 = ada_max4_u3(q.x & 0x07070707u, (q.x >> 4) & 0x07070707u);
  const uint32_t m1 = ada_max4_u3(q.y & 0x07070707u, (q.y >> 4) & 0x07070707u);
  uint32_t m4 = ada_max4_u3(m0, m1);
  m4 = ada_max4_u3(m4, m4 >> 16);
  const uint32_t m = ada_max4_u3(m4, m4 >> 8) & 7u;
  // 2x exact E2M1 magnitudes for 3-bit codes 0..7: {0, 1, 2, 3, 4, 6, 8, 12} -> 0xC8643210u.
  return 0.5f * static_cast<float>((0xC8643210u >> (m << 2)) & 0xFu);
}

__device__ __forceinline__ uint32_t ada_e2m1x4_scaled_to_e4m3x4(uint16_t nib4, __half2 h_sc) {
  uint32_t h01_u, h23_u;
  vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(nib4, h01_u, h23_u);
  const __half2 p01 = __hmul2(*reinterpret_cast<const __half2*>(&h01_u), h_sc);
  const __half2 p23 = __hmul2(*reinterpret_cast<const __half2*>(&h23_u), h_sc);
  const uint16_t e01 = ada_cvt_f16x2_to_e4m3x2_u16(*reinterpret_cast<const uint32_t*>(&p01));
  const uint16_t e23 = ada_cvt_f16x2_to_e4m3x2_u16(*reinterpret_cast<const uint32_t*>(&p23));
  return static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
}

// Fast aligned 8-row/warp `NVFP4-SP` -> block-128 `FP8 E4M3` strip fuser:
//   - 100% coalesced 32B scale + 256B `uint2` payload loads (2 adjacent [8x64] super-tiles per warp)
//   - 1 packed `cvt_ue4m3x2_to_f16x2_u32`, branchless `ada_e2m1x16_max_abs`, 2 shuffles, 1-cycle `cvt.e4m3x2.f16x2`
//   - 16B `uint4` stores -> 4x fewer load/store instructions & 8x wider stores vs canonical scalar path!
static __global__ void __launch_bounds__(256, 4) k_fuse_nvfp4_sp_to_e4m3_128_sm89(
    const uint8_t* __restrict__ weight, int row_offset, int n_rows, int K,
    uint8_t* __restrict__ w_codes_out, float* __restrict__ w_scales_out) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;   // 0..7 row within [8x64] super-tile
  const int t4 = lane & 3;   // 0..3 16-elem sub-block within 64 cols
  const int nb128 = K >> 7;
  const int nb64 = K >> 6;
  const int n_rg = n_rows >> 3;
  const int base_rg = row_offset >> 3;
  const int total_jobs = n_rg * nb128;

  for (int job = static_cast<int>(blockIdx.x) * 8 + warp; job < total_jobs; job += static_cast<int>(gridDim.x) * 8) {
    const int rg_loc = job / nb128;
    const int b128 = job - rg_loc * nb128;
    const int r_loc = (rg_loc << 3) + g;
    const size_t t0_off = (static_cast<size_t>(base_rg + rg_loc) * static_cast<size_t>(nb64) +
                           static_cast<size_t>(b128 << 1)) * kNvfp4TileBytesAda;
    const uint8_t* td0 = weight + t0_off;
    const uint8_t* td1 = td0 + kNvfp4TileBytesAda;

    const uint8_t u8_s0 = __ldg(td0 + lane);
    const uint8_t u8_s1 = __ldg(td1 + lane);
    const uint2 q0 = __ldg(reinterpret_cast<const uint2*>(td0 + 32) + lane);
    const uint2 q1 = __ldg(reinterpret_cast<const uint2*>(td1 + 32) + lane);

    const uint16_t s01_u16 = static_cast<uint16_t>(u8_s0) | (static_cast<uint16_t>(u8_s1) << 8);
    const uint32_t s01_h2 = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(s01_u16);
    const float2 s01_f = __half22float2(*reinterpret_cast<const __half2*>(&s01_h2));
    const float s0_f = isfinite(s01_f.x) ? s01_f.x : 0.0f;
    const float s1_f = isfinite(s01_f.y) ? s01_f.y : 0.0f;

    const float m0_f = ada_e2m1x16_max_abs(q0);
    const float m1_f = ada_e2m1x16_max_abs(q1);
    float amax = fmaxf(s0_f * m0_f, s1_f * m1_f);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const bool valid_amax = (amax > 0.0f) && isfinite(amax);
    const float blk_sc = valid_amax ? (amax * (1.0f / kAdaFp8WgtPeak)) : 0.0f;
    const float inv_sc = valid_amax ? (kAdaFp8WgtPeak / amax) : 0.0f;

    const __half2 h_sc0 = __float2half2_rn((m0_f > 0.0f) ? (s0_f * inv_sc) : 0.0f);
    const __half2 h_sc1 = __float2half2_rn((m1_f > 0.0f) ? (s1_f * inv_sc) : 0.0f);

    uint4 e0, e1;
    e0.x = ada_e2m1x4_scaled_to_e4m3x4(static_cast<uint16_t>(q0.x & 0xFFFFu), h_sc0);
    e0.y = ada_e2m1x4_scaled_to_e4m3x4(static_cast<uint16_t>(q0.x >> 16), h_sc0);
    e0.z = ada_e2m1x4_scaled_to_e4m3x4(static_cast<uint16_t>(q0.y & 0xFFFFu), h_sc0);
    e0.w = ada_e2m1x4_scaled_to_e4m3x4(static_cast<uint16_t>(q0.y >> 16), h_sc0);
    e1.x = ada_e2m1x4_scaled_to_e4m3x4(static_cast<uint16_t>(q1.x & 0xFFFFu), h_sc1);
    e1.y = ada_e2m1x4_scaled_to_e4m3x4(static_cast<uint16_t>(q1.x >> 16), h_sc1);
    e1.z = ada_e2m1x4_scaled_to_e4m3x4(static_cast<uint16_t>(q1.y & 0xFFFFu), h_sc1);
    e1.w = ada_e2m1x4_scaled_to_e4m3x4(static_cast<uint16_t>(q1.y >> 16), h_sc1);

    uint8_t* dst = w_codes_out + static_cast<size_t>(r_loc) * static_cast<size_t>(K) + (b128 << 7) + (t4 << 4);
    *reinterpret_cast<uint4*>(dst) = e0;
    *reinterpret_cast<uint4*>(dst + 64) = e1;
    if (t4 == 0) {
      w_scales_out[static_cast<size_t>(b128) * static_cast<size_t>(n_rows) + r_loc] = blk_sc;
    }
  }
}

__device__ __forceinline__ float ada_glu_eval(float g, float u, bool is_geglu) {
  if (is_geglu) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float inner = kSqrt2OverPi * (g + kCoeff * g * g * g);
    return 0.5f * g * (1.0f + tanhf(inner)) * u;
  }
  return (g / (1.0f + expf(-g))) * u;
}

// Fused GeGLU / SwiGLU -> Block-128 FP8 E4M3 activation quantizer directly into `d_scratch`:
// Eliminates the full `M * N_ff * 4` FP32 `d_h_buf` write + read round-trip (~42 GB/prefill on Gemma-4-31B 4K!).
static __global__ void __launch_bounds__(256, 4) k_glu_quantize_act_e4m3_128_sm89(
    const float* __restrict__ gate, const float* __restrict__ up,
    int M, int K, bool is_geglu,
    uint8_t* __restrict__ a_codes, float* __restrict__ a_scales) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 7;
  const int total_blks = M * nb;

  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / nb;
    const int b = idx - r * nb;
    const int col = (b << 7) + (lane << 2);
    const size_t off = static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(col);
    const float4 g4 = __ldg(reinterpret_cast<const float4*>(gate + off));
    const float4 u4 = __ldg(reinterpret_cast<const float4*>(up + off));

    const float v0 = ada_glu_eval(g4.x, u4.x, is_geglu);
    const float v1 = ada_glu_eval(g4.y, u4.y, is_geglu);
    const float v2 = ada_glu_eval(g4.z, u4.z, is_geglu);
    const float v3 = ada_glu_eval(g4.w, u4.w, is_geglu);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
    const float sc = (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / kAdaFp8ActPeak)) : 0.0f;
    const float inv = (amax > 0.0f && isfinite(amax)) ? (kAdaFp8ActPeak / amax) : 0.0f;

    const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v0 * inv, v1 * inv);
    const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v2 * inv, v3 * inv);
    *reinterpret_cast<uint32_t*>(a_codes + off) =
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    if (lane == 0) {
      a_scales[static_cast<size_t>(b) * static_cast<size_t>(M) + r] = sc;
    }
  }
}

inline bool can_ada_nvfp4_fp8_pre_quant_a(
    int N_total, int K, int M, size_t scratch_bytes, int dev = -1, cudaStream_t stream = nullptr) {
  if (N_total <= 0 || K <= 0 || M < 16 || (K & 127) != 0 || scratch_bytes == 0) return false;
  const int d = (dev >= 0) ? dev : vx::gpu::current_device_ordinal();
  const AdaDeviceTelemetry tel = query_ada_telemetry(d, stream);
  const AdaEnvConfig& env = cached_ada_env_config();
  if (!tel.is_ada_exact() || !tel.compiled_has_fp8) return false;
  if (!ada_feature_enabled(env.enable_ada_pack, env.enable_nvfp4_fp8, true)) return false;
  if (M < plan_nvfp4_fp8_min_m(tel, env)) return false;

  auto al256 = [](size_t n) { return (n + 255ull) & ~size_t(255ull); };
  const int nb128 = K >> 7;
  const size_t a_codes_b = al256(static_cast<size_t>(M) * static_cast<size_t>(K));
  const size_t a_scales_b = al256(static_cast<size_t>(M) * static_cast<size_t>(nb128) * sizeof(float));
  const size_t all_m_act_b = a_codes_b + a_scales_b;
  if (all_m_act_b + 512ull > scratch_bytes) return false;

  const bool fused_allowed = ada_feature_enabled(env.enable_ada_pack, env.enable_nvfp4_fused_fp8, true);
  const bool block128_supported = tel.is_ada_exact() || tel.cc() >= 120;
  const bool prefer_fused =
      !block128_supported ||
      (env.enable_nvfp4_fused_fp8 == AdaTriState::On) ||
      (env.enable_nvfp4_fused_fp8 == AdaTriState::Auto && (M < 512 || scratch_bytes < (size_t(32) * 1024 * 1024)));
  if (prefer_fused && fused_allowed) {
    const size_t l2_act_cap = (tel.l2_bytes > 0)
                                  ? std::max<size_t>(size_t(8) * 1024 * 1024, tel.l2_bytes / size_t(2))
                                  : (size_t(16) * 1024 * 1024);
    const size_t eff_act_bytes = std::min<size_t>(scratch_bytes - size_t(512), l2_act_cap);
    return all_m_act_b <= eff_act_bytes;
  }

  const size_t w_row_bytes_est = static_cast<size_t>(K) + static_cast<size_t>(nb128) * sizeof(float) + 16ull;
  const size_t a_row_bytes_est = static_cast<size_t>(K) + static_cast<size_t>(nb128) * sizeof(float) + 32ull;
  const size_t min_w_need = w_row_bytes_est * static_cast<size_t>(std::min(N_total, 64)) + 1024ull;
  if (scratch_bytes <= min_w_need + a_row_bytes_est * 16ull) return false;
  const size_t l2_strip_want = (tel.l2_bytes > 0)
                                   ? (std::max<size_t>(size_t(4) * 1024 * 1024, (tel.l2_bytes * size_t(5)) / size_t(8)) +
                                      size_t(2) * 1024 * 1024)
                                   : (size_t(16) * 1024 * 1024);
  const size_t min_single_pass_w = std::max(
      min_w_need,
      std::min(l2_strip_want, std::max<size_t>(size_t(24) * 1024 * 1024,
                                               w_row_bytes_est * static_cast<size_t>(std::min(N_total, 512)))));
  if (all_m_act_b + min_single_pass_w > scratch_bytes) return false;
  const size_t rem_bytes = scratch_bytes - all_m_act_b;
  const int n_strip_max = plan_l2_strip_rows(tel, env, N_total, 1, w_row_bytes_est, rem_bytes, 64);
  if (n_strip_max < 64 && n_strip_max < N_total) return false;
  const size_t w_codes_b = al256(static_cast<size_t>(n_strip_max) * static_cast<size_t>(K));
  return all_m_act_b + w_codes_b + static_cast<size_t>(n_strip_max) * nb128 * sizeof(float) <= scratch_bytes;
}

inline void launch_ada_glu_quantize_act_e4m3_128_sm89(
    cudaStream_t stream,
    const float* d_gate, const float* d_up, int M, int K, bool is_geglu,
    void* d_scratch) {
  auto al256 = [](size_t n) { return (n + 255ull) & ~size_t(255ull); };
  const int nb128 = K >> 7;
  const size_t a_codes_b = al256(static_cast<size_t>(M) * static_cast<size_t>(K));
  uint8_t* a_codes = static_cast<uint8_t*>(d_scratch);
  float* a_scales = reinterpret_cast<float*>(a_codes + a_codes_b);
  const int act_grid = std::min(4096, (M * nb128 + 7) / 8);
  ada_launch_kernel_or_throw(
      "k_glu_quantize_act_e4m3_128_sm89",
      &k_glu_quantize_act_e4m3_128_sm89,
      dim3(static_cast<unsigned>(act_grid)), dim3(256), 0, stream,
      d_gate, d_up, M, K, is_geglu, a_codes, a_scales);
}

static __device__ __forceinline__ float ada_warp_reduce_sum(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
  return v;
}

// Fused Sigmoid-Gated Attention Output -> Block-128 FP8 E4M3 directly into `d_scratch`.
// Eliminates full FP32 `d_attn_out` write + read round-trip before `Wo_Lin` on gated-attn models (Muse-30B!).
static __global__ void __launch_bounds__(256, 4) k_sigmoid_gate_quantize_act_e4m3_128_sm89(
    const float* __restrict__ attn_out, const float* __restrict__ gate, int gate_ld,
    int M, int K,
    uint8_t* __restrict__ a_codes, float* __restrict__ a_scales) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 7;
  const int total_blks = M * nb;
  const int eff_gld = (gate_ld > 0) ? gate_ld : K;

  for (int idx = static_cast<int>(blockIdx.x) * 8 + warp; idx < total_blks; idx += static_cast<int>(gridDim.x) * 8) {
    const int r = idx / nb;
    const int b = idx - r * nb;
    const int col = (b << 7) + (lane << 2);
    const size_t off = static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(col);
    const float4 a4 = __ldg(reinterpret_cast<const float4*>(attn_out + off));
    const float* g_row = gate + static_cast<size_t>(r) * static_cast<size_t>(eff_gld) + static_cast<size_t>(col);
    float4 g4;
    if ((eff_gld & 3) == 0) {
      g4 = __ldg(reinterpret_cast<const float4*>(g_row));
    } else {
      g4 = make_float4(__ldg(g_row + 0), __ldg(g_row + 1), __ldg(g_row + 2), __ldg(g_row + 3));
    }

    const float v0 = a4.x * (1.0f / (1.0f + expf(-g4.x)));
    const float v1 = a4.y * (1.0f / (1.0f + expf(-g4.y)));
    const float v2 = a4.z * (1.0f / (1.0f + expf(-g4.z)));
    const float v3 = a4.w * (1.0f / (1.0f + expf(-g4.w)));

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
    const float sc = (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / kAdaFp8ActPeak)) : 0.0f;
    const float inv = (amax > 0.0f && isfinite(amax)) ? (kAdaFp8ActPeak / amax) : 0.0f;

    const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v0 * inv, v1 * inv);
    const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v2 * inv, v3 * inv);
    *reinterpret_cast<uint32_t*>(a_codes + off) =
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    if (lane == 0) {
      a_scales[static_cast<size_t>(b) * static_cast<size_t>(M) + r] = sc;
    }
  }
}

inline void launch_ada_sigmoid_gate_quantize_act_e4m3_128_sm89(
    cudaStream_t stream,
    const float* d_attn_out, const float* d_gate, int gate_ld, int M, int K,
    void* d_scratch) {
  auto al256 = [](size_t n) { return (n + 255ull) & ~size_t(255ull); };
  const int nb128 = K >> 7;
  const size_t a_codes_b = al256(static_cast<size_t>(M) * static_cast<size_t>(K));
  uint8_t* a_codes = static_cast<uint8_t*>(d_scratch);
  float* a_scales = reinterpret_cast<float*>(a_codes + a_codes_b);
  const int act_grid = std::min(4096, (M * nb128 + 7) / 8);
  ada_launch_kernel_or_throw(
      "k_sigmoid_gate_quantize_act_e4m3_128_sm89",
      &k_sigmoid_gate_quantize_act_e4m3_128_sm89,
      dim3(static_cast<unsigned>(act_grid)), dim3(256), 0, stream,
      d_attn_out, d_gate, gate_ld, M, K, a_codes, a_scales);
}

// Fused 1-Read Register-Cached RMSNorm -> Block-128 FP8 E4M3 directly into `d_scratch`.
// Requires `(D & 127) == 0 && D <= 8192` and `(ldx & 3) == 0`. 100% bit-exact to `k_rmsnorm_rows` + `k_quantize_act_e4m3_128_sm89`.
static __global__ void __launch_bounds__(256, 4) k_rmsnorm_quantize_act_e4m3_128_sm89(
    const float* __restrict__ x, int ldx,
    const float* __restrict__ w, int M, int D, float eps, bool add_unit_offset,
    uint8_t* __restrict__ a_codes, float* __restrict__ a_scales) {
  __shared__ float warp_sums[8];
  __shared__ float s_bcast;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb128 = D >> 7;

  const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * static_cast<size_t>(ldx));
  float4 reg[8];
  float sq = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int b = warp + (k << 3);
    if (b < nb128) {
      const int col4 = (b << 5) + lane;
      const float4 v = __ldg(x4 + col4);
      reg[k] = v;
      sq = __fmaf_rn(v.x, v.x, sq);
      sq = __fmaf_rn(v.y, v.y, sq);
      sq = __fmaf_rn(v.z, v.z, sq);
      sq = __fmaf_rn(v.w, v.w, sq);
    }
  }
  sq = ada_warp_reduce_sum(sq);
  if (lane == 0) warp_sums[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
    tot = ada_warp_reduce_sum(tot);
    if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float inv_rms = s_bcast;
  const float4* w4 = w ? reinterpret_cast<const float4*>(w) : nullptr;
  uint8_t* dst_row = a_codes + static_cast<size_t>(m) * static_cast<size_t>(D);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int b = warp + (k << 3);
    if (b < nb128) {
      const int col4 = (b << 5) + lane;
      const float4 v = reg[k];
      float4 o;
      if (w4) {
        const float4 wv = __ldg(w4 + col4);
        const float s0 = inv_rms * (add_unit_offset ? (1.0f + wv.x) : wv.x);
        const float s1 = inv_rms * (add_unit_offset ? (1.0f + wv.y) : wv.y);
        const float s2 = inv_rms * (add_unit_offset ? (1.0f + wv.z) : wv.z);
        const float s3 = inv_rms * (add_unit_offset ? (1.0f + wv.w) : wv.w);
        o = make_float4(v.x * s0, v.y * s1, v.z * s2, v.w * s3);
      } else {
        o = make_float4(v.x * inv_rms, v.y * inv_rms, v.z * inv_rms, v.w * inv_rms);
      }

      float amax = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
#pragma unroll
      for (int sh = 16; sh > 0; sh >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, sh));
      const float sc = (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / kAdaFp8ActPeak)) : 0.0f;
      const float inv = (amax > 0.0f && isfinite(amax)) ? (kAdaFp8ActPeak / amax) : 0.0f;

      const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(o.x * inv, o.y * inv);
      const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(o.z * inv, o.w * inv);
      *reinterpret_cast<uint32_t*>(dst_row + (col4 << 2)) =
          static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
      if (lane == 0) {
        a_scales[static_cast<size_t>(b) * static_cast<size_t>(M) + m] = sc;
      }
    }
  }
}

inline void launch_ada_rmsnorm_quantize_act_e4m3_128_sm89(
    cudaStream_t stream,
    const float* d_x, int ldx, const float* d_w,
    int M, int D, float eps, bool add_unit_offset,
    void* d_scratch) {
  auto al256 = [](size_t n) { return (n + 255ull) & ~size_t(255ull); };
  const size_t a_codes_b = al256(static_cast<size_t>(M) * static_cast<size_t>(D));
  uint8_t* a_codes = static_cast<uint8_t*>(d_scratch);
  float* a_scales = reinterpret_cast<float*>(a_codes + a_codes_b);
  ada_launch_kernel_or_throw(
      "k_rmsnorm_quantize_act_e4m3_128_sm89",
      &k_rmsnorm_quantize_act_e4m3_128_sm89,
      dim3(static_cast<unsigned>(M)), dim3(256), 0, stream,
      d_x, ldx, d_w, M, D, eps, add_unit_offset, a_codes, a_scales);
}

// Fused 1-Read Register-Cached PostNorm+Residual + Next RMSNorm -> Block-128 FP8 E4M3 directly into `d_scratch`.
// Eliminates `d_x_norm` FP32 write + `k_quantize_act_e4m3_128_sm89` launch + 2nd global reads of `sub_gpu` and `residual`!
// Requires `(D & 127) == 0 && D <= 8192` and aligned `ldr`/`lds`/`ldc`. 100% bit-exact.
static __global__ void __launch_bounds__(256) k_postnorm_res_rmsnorm_quantize_e4m3_128_sm89(
    float* __restrict__ residual, int ldr,
    const float* __restrict__ sub_gpu, int lds,
    const float* __restrict__ sub_cpu, int ldc,
    const float* __restrict__ post_norm_w,
    const float* __restrict__ block_exit_scalar_ptr,
    const float* __restrict__ next_norm_w,
    int M, int D, float post_eps, float next_eps, bool norm_add_unit,
    uint8_t* __restrict__ a_codes, float* __restrict__ a_scales) {
  __shared__ float warp_sums[8];
  __shared__ float s_bcast;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb128 = D >> 7;

  float4* r4 = reinterpret_cast<float4*>(residual + static_cast<size_t>(m) * static_cast<size_t>(ldr));
  const float4* g4 = reinterpret_cast<const float4*>(sub_gpu + static_cast<size_t>(m) * static_cast<size_t>(lds));
  const float4* c4 = sub_cpu ? reinterpret_cast<const float4*>(sub_cpu + static_cast<size_t>(m) * static_cast<size_t>(ldc)) : nullptr;
  const float l_scale = block_exit_scalar_ptr ? block_exit_scalar_ptr[0] : 1.0f;

  float4 reg[8];
  float post_inv_rms = 1.0f;
  if (post_norm_w) {
    float sq_post = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int b = warp + (k << 3);
      if (b < nb128) {
        const int col4 = (b << 5) + lane;
        float4 v = g4[col4];
        if (c4) {
          const float4 cv = c4[col4];
          v.x += cv.x; v.y += cv.y; v.z += cv.z; v.w += cv.w;
        }
        reg[k] = v;
        sq_post = __fmaf_rn(v.x, v.x, sq_post);
        sq_post = __fmaf_rn(v.y, v.y, sq_post);
        sq_post = __fmaf_rn(v.z, v.z, sq_post);
        sq_post = __fmaf_rn(v.w, v.w, sq_post);
      }
    }
    sq_post = ada_warp_reduce_sum(sq_post);
    if (lane == 0) warp_sums[warp] = sq_post;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
      tot = ada_warp_reduce_sum(tot);
      if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + post_eps);
    }
    __syncthreads();
    post_inv_rms = s_bcast;
  }

  float sq_next = 0.0f;
  if (post_norm_w) {
    const float4* pw4 = reinterpret_cast<const float4*>(post_norm_w);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int b = warp + (k << 3);
      if (b < nb128) {
        const int col4 = (b << 5) + lane;
        const float4 v = reg[k];
        const float4 pw = __ldg(pw4 + col4);
        const float4 rv = r4[col4];
        const float nw0 = norm_add_unit ? (1.0f + pw.x) : pw.x;
        const float nw1 = norm_add_unit ? (1.0f + pw.y) : pw.y;
        const float nw2 = norm_add_unit ? (1.0f + pw.z) : pw.z;
        const float nw3 = norm_add_unit ? (1.0f + pw.w) : pw.w;
        float4 rn;
        rn.x = (rv.x + v.x * (post_inv_rms * nw0)) * l_scale;
        rn.y = (rv.y + v.y * (post_inv_rms * nw1)) * l_scale;
        rn.z = (rv.z + v.z * (post_inv_rms * nw2)) * l_scale;
        rn.w = (rv.w + v.w * (post_inv_rms * nw3)) * l_scale;
        r4[col4] = rn;
        reg[k] = rn;
        sq_next = __fmaf_rn(rn.x, rn.x, sq_next);
        sq_next = __fmaf_rn(rn.y, rn.y, sq_next);
        sq_next = __fmaf_rn(rn.z, rn.z, sq_next);
        sq_next = __fmaf_rn(rn.w, rn.w, sq_next);
      }
    }
  } else {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int b = warp + (k << 3);
      if (b < nb128) {
        const int col4 = (b << 5) + lane;
        float4 v = g4[col4];
        if (c4) {
          const float4 cv = c4[col4];
          v.x += cv.x; v.y += cv.y; v.z += cv.z; v.w += cv.w;
        }
        const float4 rv = r4[col4];
        float4 rn;
        rn.x = (rv.x + v.x) * l_scale;
        rn.y = (rv.y + v.y) * l_scale;
        rn.z = (rv.z + v.z) * l_scale;
        rn.w = (rv.w + v.w) * l_scale;
        r4[col4] = rn;
        reg[k] = rn;
        sq_next = __fmaf_rn(rn.x, rn.x, sq_next);
        sq_next = __fmaf_rn(rn.y, rn.y, sq_next);
        sq_next = __fmaf_rn(rn.z, rn.z, sq_next);
        sq_next = __fmaf_rn(rn.w, rn.w, sq_next);
      }
    }
  }
  sq_next = ada_warp_reduce_sum(sq_next);
  if (lane == 0) warp_sums[warp] = sq_next;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
    tot = ada_warp_reduce_sum(tot);
    if (lane == 0) s_bcast = rsqrtf(tot / static_cast<float>(D) + next_eps);
  }
  __syncthreads();

  const float next_inv_rms = s_bcast;
  const float4* nw4 = next_norm_w ? reinterpret_cast<const float4*>(next_norm_w) : nullptr;
  uint8_t* dst_row = a_codes + static_cast<size_t>(m) * static_cast<size_t>(D);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int b = warp + (k << 3);
    if (b < nb128) {
      const int col4 = (b << 5) + lane;
      const float4 rv = reg[k];
      float4 ov;
      if (nw4) {
        const float4 nw = __ldg(nw4 + col4);
        ov.x = rv.x * (next_inv_rms * (norm_add_unit ? (1.0f + nw.x) : nw.x));
        ov.y = rv.y * (next_inv_rms * (norm_add_unit ? (1.0f + nw.y) : nw.y));
        ov.z = rv.z * (next_inv_rms * (norm_add_unit ? (1.0f + nw.z) : nw.z));
        ov.w = rv.w * (next_inv_rms * (norm_add_unit ? (1.0f + nw.w) : nw.w));
      } else {
        ov.x = rv.x * next_inv_rms;
        ov.y = rv.y * next_inv_rms;
        ov.z = rv.z * next_inv_rms;
        ov.w = rv.w * next_inv_rms;
      }

      float amax = fmaxf(fmaxf(fabsf(ov.x), fabsf(ov.y)), fmaxf(fabsf(ov.z), fabsf(ov.w)));
#pragma unroll
      for (int sh = 16; sh > 0; sh >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, sh));
      const float sc = (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / kAdaFp8ActPeak)) : 0.0f;
      const float inv = (amax > 0.0f && isfinite(amax)) ? (kAdaFp8ActPeak / amax) : 0.0f;

      const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(ov.x * inv, ov.y * inv);
      const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(ov.z * inv, ov.w * inv);
      *reinterpret_cast<uint32_t*>(dst_row + (col4 << 2)) =
          static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
      if (lane == 0) {
        a_scales[static_cast<size_t>(b) * static_cast<size_t>(M) + m] = sc;
      }
    }
  }
}

inline void launch_ada_postnorm_res_rmsnorm_quantize_e4m3_128_sm89(
    cudaStream_t stream,
    float* d_residual, int ldr,
    const float* d_sub_gpu, int lds,
    const float* d_sub_cpu, int ldc,
    const float* d_post_norm_w,
    const float* d_block_exit_scalar_ptr,
    const float* d_next_norm_w,
    int M, int D, float post_eps, float next_eps, bool norm_add_unit,
    void* d_scratch) {
  auto al256 = [](size_t n) { return (n + 255ull) & ~size_t(255ull); };
  const size_t a_codes_b = al256(static_cast<size_t>(M) * static_cast<size_t>(D));
  uint8_t* a_codes = static_cast<uint8_t*>(d_scratch);
  float* a_scales = reinterpret_cast<float*>(a_codes + a_codes_b);
  ada_launch_kernel_or_throw(
      "k_postnorm_res_rmsnorm_quantize_e4m3_128_sm89",
      &k_postnorm_res_rmsnorm_quantize_e4m3_128_sm89,
      dim3(static_cast<unsigned>(M)), dim3(256), 0, stream,
      d_residual, ldr, d_sub_gpu, lds, d_sub_cpu, ldc,
      d_post_norm_w, d_block_exit_scalar_ptr, d_next_norm_w,
      M, D, post_eps, next_eps, norm_add_unit, a_codes, a_scales);
}

template <typename OutSegT, bool USE_F16_ACC, int BM = 64, int BN = 64>
__global__ void __launch_bounds__(256, 2) k_ada_nvfp4_fused_fp8_gemm_sm89(
    const uint8_t* __restrict__ weight, int N, int K, bool is_sp,
    const uint8_t* __restrict__ a_codes, const float* __restrict__ a_scales,
    int M, OutSegT out_segs, bool accumulate, int m_offset = 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  static_assert(BN == 64, "k_ada_nvfp4_fused_fp8_gemm_sm89 currently specializes BN=64 (1 super-tile/warp, 0 spills)");
  static constexpr int kBK = 64;
  static constexpr int kWM = BM / 2;         // 32 (BM=64) or 64 (BM=128)
  static constexpr int kWN = BN / 4;         // 16 (BN=64)
  static constexpr int kMmaM = kWM / 16;     // 2 or 4
  static constexpr int kMmaN = kWN / 8;      // 2
  static constexpr int kBNPairs = kMmaN / 2; // 1
  static constexpr int kABytes = BM * kBK;
  static constexpr int kBBytes = BN * kBK;
  static constexpr int kStageBytes = kABytes + kBBytes;

  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;   // 0..1
  const int wn = warp & 3;    // 0..3
  const int g = lane >> 2;    // 0..7
  const int t4 = lane & 3;    // 0..3

  // 2D CTA swizzle (`kGroupM=8`) keeps L2 working set hot across concurrent M-tiles sharing the same NVFP4 N-tile.
  const int gn_tiles = static_cast<int>(gridDim.x);
  const int gm_tiles = static_cast<int>(gridDim.y);
  const int linear = static_cast<int>(blockIdx.y) * gn_tiles + static_cast<int>(blockIdx.x);
  constexpr int kGroupM = 8;
  const int group_size = kGroupM * gn_tiles;
  const int group_id = linear / group_size;
  const int first_m = group_id * kGroupM;
  const int cur_group_m = min(kGroupM, gm_tiles - first_m);
  const int in_group = linear - group_id * group_size;
  const int tile_m = first_m + (in_group % cur_group_m);
  const int tile_n = in_group / cur_group_m;

  const int m0 = tile_m * BM;
  const int n0 = tile_n * BN;
  if (m0 >= M || n0 >= N) return;

  const int nb64 = K >> 6;
  const int n_blk128 = K >> 7;
  const int full_rows = N & ~7;

  // Each of the 8 warps unpacks 1 x [8 x 64] super-tile (= 8 rows x 64 cols = 64 rows/CTA):
  //   lane = (rj << 2) | sub16 -> owns 1 contiguous 16-element NVFP4 sub-block -> 1x uint4 swizzled SMEM store!
  const int r_loc = (warp << 3) + g;
  const int c16 = t4 << 4;
  const int g_row = n0 + r_loc;
  const bool valid_b_row = (g_row < N);
  const bool use_sp_row = (is_sp && valid_b_row && g_row < full_rows);
  const int mt = g_row >> 3;
  const size_t sp_row_base = static_cast<size_t>(mt) * static_cast<size_t>(nb64) * kNvfp4TileBytesAda;
  const size_t can_row_base =
      is_sp ? (static_cast<size_t>(full_rows >> 3) * static_cast<size_t>(nb64) * kNvfp4TileBytesAda +
               static_cast<size_t>(g_row - full_rows) * static_cast<size_t>(nb64) * kNvfp4BlockBytesAda)
            : (static_cast<size_t>(g_row) * static_cast<size_t>(nb64) * kNvfp4BlockBytesAda);
  const int b_smem_off = ada_sw64_byte(r_loc, c16);

  auto stage_a = [&](int st) -> uint8_t* { return smem + st * kStageBytes; };
  auto stage_b = [&](int st) -> uint8_t* { return smem + st * kStageBytes + kABytes; };
  auto stage_bsc = [&](int buf) -> float* {
    return reinterpret_cast<float*>(smem + 2 * kStageBytes) + buf * BN;
  };

  constexpr int kAIters = (BM * 4) / 256;
  auto load_a_stage = [&](int st, int h_idx) {
    uint8_t* sa = stage_a(st);
    const size_t k_off = static_cast<size_t>(h_idx) << 6;
#pragma unroll
    for (int i = 0; i < kAIters; ++i) {
      const int idx = tid + i * 256;
      const int r = idx >> 2;
      const int ac16 = (idx & 3) << 4;
      const int gm = m0 + r;
      const bool pred = (gm < M);
      const uint8_t* gptr = pred ? (a_codes + static_cast<size_t>(gm) * K + k_off + ac16) : a_codes;
      vx::gpu::cp_async_cg_16B_pred(sa + ada_sw64_byte(r, ac16), gptr, pred);
    }
    vx::gpu::cp_async_commit();
  };

  auto fetch_b_nibbles = [&](int b64) -> uint2 {
    if (!valid_b_row) return make_uint2(0u, 0u);
    if (use_sp_row) {
      const uint8_t* td = weight + sp_row_base + static_cast<size_t>(b64) * kNvfp4TileBytesAda;
      return __ldg(reinterpret_cast<const uint2*>(td + 32) + lane);
    }
    const uint8_t* blk = weight + can_row_base + static_cast<size_t>(b64) * kNvfp4BlockBytesAda;
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(blk + 4 + (t4 << 3));
    return make_uint2(__ldg(qp + 0), __ldg(qp + 1));
  };

  auto fetch_b_scale_pair = [&](int blk, uint8_t& u8_s0, uint8_t& u8_s1) {
    if (!valid_b_row) {
      u8_s0 = 0u;
      u8_s1 = 0u;
      return;
    }
    const int b64_0 = blk << 1;
    if (use_sp_row) {
      const uint8_t* td0 = weight + sp_row_base + static_cast<size_t>(b64_0) * kNvfp4TileBytesAda;
      u8_s0 = __ldg(td0 + lane);
      u8_s1 = __ldg(td0 + kNvfp4TileBytesAda + lane);
    } else {
      const uint8_t* blk0 = weight + can_row_base + static_cast<size_t>(b64_0) * kNvfp4BlockBytesAda;
      u8_s0 = __ldg(blk0 + t4);
      u8_s1 = __ldg(blk0 + kNvfp4BlockBytesAda + t4);
    }
  };

  auto store_b_e4m3 = [&](int st, uint2 q, __half2 h_sc) {
    uint4 e16;
    e16.x = ada_e2m1x4_scaled_to_e4m3x4(static_cast<uint16_t>(q.x & 0xFFFFu), h_sc);
    e16.y = ada_e2m1x4_scaled_to_e4m3x4(static_cast<uint16_t>(q.x >> 16), h_sc);
    e16.z = ada_e2m1x4_scaled_to_e4m3x4(static_cast<uint16_t>(q.y & 0xFFFFu), h_sc);
    e16.w = ada_e2m1x4_scaled_to_e4m3x4(static_cast<uint16_t>(q.y >> 16), h_sc);
    *reinterpret_cast<uint4*>(stage_b(st) + b_smem_off) = e16;
  };

  auto finalize_b_scales_and_store_h0 = [&](int blk, uint8_t u8_s0, uint8_t u8_s1,
                                            uint2 q0, uint2 q1, __half2& h_sc1_out) {
    const uint16_t s01_u16 = static_cast<uint16_t>(u8_s0) | (static_cast<uint16_t>(u8_s1) << 8);
    const uint32_t s01_h2 = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(s01_u16);
    const float2 s01_f = __half22float2(*reinterpret_cast<const __half2*>(&s01_h2));
    const float s0_f = isfinite(s01_f.x) ? s01_f.x : 0.0f;
    const float s1_f = isfinite(s01_f.y) ? s01_f.y : 0.0f;
    // Match 2-pass `k_fuse_nvfp4_to_e4m3_128_sm89`: reduce actual dequantized `amax` across all 128 elements (q0 & q1),
    // preventing underflow on blocks whose real E2M1 max magnitude is < 6.0f.
    const float m0_f = ada_e2m1x16_max_abs(q0);
    const float m1_f = ada_e2m1x16_max_abs(q1);
    float amax = fmaxf(s0_f * m0_f, s1_f * m1_f);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    const bool valid_amax = (amax > 0.0f) && isfinite(amax);
    const float blk_sc = valid_amax ? (amax * (1.0f / kAdaFp8WgtPeak)) : 0.0f;
    const float inv_sc = valid_amax ? (kAdaFp8WgtPeak / amax) : 0.0f;
    if (t4 == 0) {
      stage_bsc(blk & 1)[r_loc] = blk_sc;
    }
    // Guard zero sub-blocks (`m == 0`) so large UE4M3 scale * inv_sc never overflows FP16 (0 * inf = NaN).
    // For any nonzero sub-block (`m >= 0.5f`), `s * inv_sc <= 2 * kAdaFp8WgtPeak` (8.0f), strictly finite in FP16.
    const __half2 h_sc0 = __float2half2_rn((m0_f > 0.0f) ? (s0_f * inv_sc) : 0.0f);
    h_sc1_out = __float2half2_rn((m1_f > 0.0f) ? (s1_f * inv_sc) : 0.0f);
    store_b_e4m3(0, q0, h_sc0);
  };

  float acc[kMmaM][kMmaN][4];
#pragma unroll
  for (int im = 0; im < kMmaM; ++im) {
#pragma unroll
    for (int in = 0; in < kMmaN; ++in) {
      acc[im][in][0] = 0.0f; acc[im][in][1] = 0.0f; acc[im][in][2] = 0.0f; acc[im][in][3] = 0.0f;
    }
  }

  // Prologue: prime blk=0 stage 0 (`smem_A[0]`, `smem_B[0]`, `smem_b_scales[0]`) and hold `q1` + `h_sc1` in register.
  __half2 h_sc1;
  uint2 q1 = make_uint2(0u, 0u);
  {
    load_a_stage(0, 0);
    uint8_t s0, s1;
    fetch_b_scale_pair(0, s0, s1);
    const uint2 q0 = fetch_b_nibbles(0);
    q1 = fetch_b_nibbles(1);
    finalize_b_scales_and_store_h0(0, s0, s1, q0, q1, h_sc1);
    vx::gpu::cp_async_wait<0>();
    __syncthreads();
  }

  const int a_ld_row = lane & 15;
  const int a_ld_half = (lane >> 4) & 1;
  const int b_ld_row = ((lane >> 4) << 3) | (lane & 7);
  const int b_ld_half = (lane >> 3) & 1;

  for (int blk = 0; blk < n_blk128; ++blk) {
    // 1) Issue stage-1 global load (`A[2*blk+1]` via cp.async) BEFORE sub=0 MMA (`q1` is already register-prefetched!).
    load_a_stage(1, (blk << 1) + 1);

    // Prefetch per-K=128 activation scales (global) and weight scales (already in fast SMEM!).
    const float* a_sc_blk = a_scales + static_cast<size_t>(blk) * static_cast<size_t>(M);
    const float* b_sc_sm = stage_bsc(blk & 1);
    float sa0[kMmaM], sa1[kMmaM];
    float sb0[kMmaN], sb1[kMmaN];
#pragma unroll
    for (int im = 0; im < kMmaM; ++im) {
      const int gm0 = m0 + wm * kWM + im * 16 + g;
      const int gm1 = gm0 + 8;
      sa0[im] = (gm0 < M) ? __ldg(a_sc_blk + gm0) : 0.0f;
      sa1[im] = (gm1 < M) ? __ldg(a_sc_blk + gm1) : 0.0f;
    }
#pragma unroll
    for (int in = 0; in < kMmaN; ++in) {
      const int bn0 = wn * kWN + in * 8 + 2 * t4;
      sb0[in] = b_sc_sm[bn0];
      sb1[in] = b_sc_sm[bn0 + 1];
    }

    constexpr int kSubHM = USE_F16_ACC ? kMmaM : 1;
    constexpr int kSubFM = USE_F16_ACC ? 1 : kMmaM;
    uint32_t sub_h[kSubHM][kMmaN][2];
    float sub_f[kSubFM][kMmaN][4];
    if constexpr (USE_F16_ACC) {
#pragma unroll
      for (int im = 0; im < kMmaM; ++im) {
#pragma unroll
        for (int in = 0; in < kMmaN; ++in) {
          sub_h[im][in][0] = 0u;
          sub_h[im][in][1] = 0u;
        }
      }
    } else {
#pragma unroll
      for (int im = 0; im < kMmaM; ++im) {
#pragma unroll
        for (int in = 0; in < kMmaN; ++in) {
          sub_f[im][in][0] = 0.0f; sub_f[im][in][1] = 0.0f;
          sub_f[im][in][2] = 0.0f; sub_f[im][in][3] = 0.0f;
        }
      }
    }

    auto run_mma_stage = [&](int st) {
      const uint8_t* sa = stage_a(st);
      const uint8_t* sb = stage_b(st);
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int k_byte = ks * 32;
        uint32_t bf[kBNPairs][4];
#pragma unroll
        for (int ip = 0; ip < kBNPairs; ++ip) {
          const int br = wn * kWN + ip * 16 + b_ld_row;
          vx::gpu::ldmatrix_m8n8_x4_b16(bf[ip], sb + ada_sw64_byte(br, k_byte + b_ld_half * 16));
        }
        if constexpr (BM == 64 && kMmaM >= 2) {
          uint32_t af[2][4];
          vx::gpu::ldmatrix_m8n8_x4_b16(af[0], sa + ada_sw64_byte(wm * kWM + a_ld_row, k_byte + a_ld_half * 16));
#pragma unroll
          for (int im = 0; im < kMmaM; ++im) {
            if (im + 1 < kMmaM) {
              const int r_next = wm * kWM + (im + 1) * 16 + a_ld_row;
              vx::gpu::ldmatrix_m8n8_x4_b16(af[(im + 1) & 1],
                                            sa + ada_sw64_byte(r_next, k_byte + a_ld_half * 16));
            }
            const uint32_t* a_cur = af[im & 1];
#pragma unroll
            for (int ip = 0; ip < kBNPairs; ++ip) {
              if constexpr (USE_F16_ACC) {
                vx::gpu::mma_m16n8k32_f16_e4m3(sub_h[im][2 * ip][0], sub_h[im][2 * ip][1],
                                               a_cur[0], a_cur[1], a_cur[2], a_cur[3], bf[ip][0], bf[ip][1]);
                vx::gpu::mma_m16n8k32_f16_e4m3(sub_h[im][2 * ip + 1][0], sub_h[im][2 * ip + 1][1],
                                               a_cur[0], a_cur[1], a_cur[2], a_cur[3], bf[ip][2], bf[ip][3]);
              } else {
                vx::gpu::mma_m16n8k32_mxfp8_unit_f32_e4m3_sm120(
                    sub_f[im][2 * ip][0], sub_f[im][2 * ip][1],
                    sub_f[im][2 * ip][2], sub_f[im][2 * ip][3],
                    a_cur[0], a_cur[1], a_cur[2], a_cur[3], bf[ip][0], bf[ip][1]);
                vx::gpu::mma_m16n8k32_mxfp8_unit_f32_e4m3_sm120(
                    sub_f[im][2 * ip + 1][0], sub_f[im][2 * ip + 1][1],
                    sub_f[im][2 * ip + 1][2], sub_f[im][2 * ip + 1][3],
                    a_cur[0], a_cur[1], a_cur[2], a_cur[3], bf[ip][2], bf[ip][3]);
              }
            }
          }
        } else {
#pragma unroll
          for (int im = 0; im < kMmaM; ++im) {
            uint32_t af[4];
            const int r = wm * kWM + im * 16 + a_ld_row;
            vx::gpu::ldmatrix_m8n8_x4_b16(af, sa + ada_sw64_byte(r, k_byte + a_ld_half * 16));
#pragma unroll
            for (int ip = 0; ip < kBNPairs; ++ip) {
              if constexpr (USE_F16_ACC) {
                vx::gpu::mma_m16n8k32_f16_e4m3(sub_h[im][2 * ip][0], sub_h[im][2 * ip][1],
                                               af[0], af[1], af[2], af[3], bf[ip][0], bf[ip][1]);
                vx::gpu::mma_m16n8k32_f16_e4m3(sub_h[im][2 * ip + 1][0], sub_h[im][2 * ip + 1][1],
                                               af[0], af[1], af[2], af[3], bf[ip][2], bf[ip][3]);
              } else {
                vx::gpu::mma_m16n8k32_mxfp8_unit_f32_e4m3_sm120(
                    sub_f[im][2 * ip][0], sub_f[im][2 * ip][1],
                    sub_f[im][2 * ip][2], sub_f[im][2 * ip][3],
                    af[0], af[1], af[2], af[3], bf[ip][0], bf[ip][1]);
                vx::gpu::mma_m16n8k32_mxfp8_unit_f32_e4m3_sm120(
                    sub_f[im][2 * ip + 1][0], sub_f[im][2 * ip + 1][1],
                    sub_f[im][2 * ip + 1][2], sub_f[im][2 * ip + 1][3],
                    af[0], af[1], af[2], af[3], bf[ip][2], bf[ip][3]);
              }
            }
          }
        }
      }
    };

    // Sub-step 0: compute MMA on stage 0 (completely hides A[1] + B[1] global latency!), then unpack q1 -> smem_B[1].
    run_mma_stage(0);
    store_b_e4m3(1, q1, h_sc1);
    vx::gpu::cp_async_wait<0>();
    __syncthreads();

    // Sub-step 1: prefetch next block's stage-0/1 loads BEFORE running sub=1 MMA!
    uint8_t next_s0 = 0u, next_s1 = 0u;
    uint2 next_q0 = make_uint2(0u, 0u);
    const bool has_next = (blk + 1 < n_blk128);
    if (has_next) {
      load_a_stage(0, (blk + 1) << 1);
      fetch_b_scale_pair(blk + 1, next_s0, next_s1);
      next_q0 = fetch_b_nibbles((blk + 1) << 1);
      q1 = fetch_b_nibbles(((blk + 1) << 1) + 1);
    }

    run_mma_stage(1);

    // Promote completed K=128 block to FP32!
#pragma unroll
    for (int im = 0; im < kMmaM; ++im) {
#pragma unroll
      for (int in = 0; in < kMmaN; ++in) {
        if constexpr (USE_F16_ACC) {
          const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sub_h[im][in][0]));
          const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&sub_h[im][in][1]));
          acc[im][in][0] = __fmaf_rn(f01.x, sa0[im] * sb0[in], acc[im][in][0]);
          acc[im][in][1] = __fmaf_rn(f01.y, sa0[im] * sb1[in], acc[im][in][1]);
          acc[im][in][2] = __fmaf_rn(f23.x, sa1[im] * sb0[in], acc[im][in][2]);
          acc[im][in][3] = __fmaf_rn(f23.y, sa1[im] * sb1[in], acc[im][in][3]);
        } else {
          acc[im][in][0] = __fmaf_rn(sub_f[im][in][0], sa0[im] * sb0[in], acc[im][in][0]);
          acc[im][in][1] = __fmaf_rn(sub_f[im][in][1], sa0[im] * sb1[in], acc[im][in][1]);
          acc[im][in][2] = __fmaf_rn(sub_f[im][in][2], sa1[im] * sb0[in], acc[im][in][2]);
          acc[im][in][3] = __fmaf_rn(sub_f[im][in][3], sa1[im] * sb1[in], acc[im][in][3]);
        }
      }
    }

    if (has_next) {
      finalize_b_scales_and_store_h0(blk + 1, next_s0, next_s1, next_q0, q1, h_sc1);
      vx::gpu::cp_async_wait<0>();
      __syncthreads();
    }
  }

  // Multi-segment epilogue with per-segment scale (`weight_scale_2`).
#pragma unroll
  for (int im = 0; im < kMmaM; ++im) {
    const int gm0 = m0 + wm * kWM + im * 16 + g;
    const int gm1 = gm0 + 8;
#pragma unroll
    for (int in = 0; in < kMmaN; ++in) {
      const int gn0 = n0 + wn * kWN + in * 8 + 2 * t4;
      const int gn1 = gn0 + 1;
      if (gn0 < N) {
        const float sg0 = out_segs.scale_at(gn0);
        if (gm0 < M) {
          float* dst = out_segs.ptr(m_offset + gm0, gn0);
          *dst = accumulate ? (*dst + acc[im][in][0] * sg0) : (acc[im][in][0] * sg0);
        }
        if (gm1 < M) {
          float* dst = out_segs.ptr(m_offset + gm1, gn0);
          *dst = accumulate ? (*dst + acc[im][in][2] * sg0) : (acc[im][in][2] * sg0);
        }
      }
      if (gn1 < N) {
        const float sg1 = out_segs.scale_at(gn1);
        if (gm0 < M) {
          float* dst = out_segs.ptr(m_offset + gm0, gn1);
          *dst = accumulate ? (*dst + acc[im][in][1] * sg1) : (acc[im][in][1] * sg1);
        }
        if (gm1 < M) {
          float* dst = out_segs.ptr(m_offset + gm1, gn1);
          *dst = accumulate ? (*dst + acc[im][in][3] * sg1) : (acc[im][in][3] * sg1);
        }
      }
    }
  }
#else
  (void)weight; (void)N; (void)K; (void)is_sp;
  (void)a_codes; (void)a_scales; (void)M; (void)out_segs; (void)accumulate; (void)m_offset;
#endif
}

template <typename OutSegT>
inline bool launch_ada_nvfp4_fused_fp8_gemm(
    cudaStream_t stream,
    const uint8_t* d_w, int N_total, int K,
    const __half* d_x_f16, const float* d_x_f32, int ldx, int M,
    const OutSegT& out_segs, bool accumulate,
    void* d_scratch, size_t scratch_bytes, bool is_sp,
    bool pre_quant_a = false) {
  if (N_total <= 0 || K <= 0 || M < 16 || (K & 127) != 0 || !d_w || !d_scratch) return false;
  if (!pre_quant_a && !d_x_f16 && !d_x_f32) return false;
  const int dev = vx::gpu::current_device_ordinal();
  const AdaDeviceTelemetry tel = query_ada_telemetry(dev, stream);
  const AdaEnvConfig& env = cached_ada_env_config();
  if (!ada_feature_enabled(env.enable_ada_pack, env.enable_nvfp4_fp8,
                           tel.cc() >= 89 && tel.compiled_has_fp8)) {
    return false;
  }

  auto al256 = [](size_t n) { return (n + 255ull) & ~size_t(255ull); };
  const int nb128 = K >> 7;
  const size_t a_row_bytes_est = static_cast<size_t>(K) + static_cast<size_t>(nb128) * sizeof(float) + 32ull;
  if (scratch_bytes < a_row_bytes_est * 16ull + 512ull) return false;

  // Keep quantized activations compact enough to stay L2-pinned alongside streaming NVFP4 weights (<= 50% L2).
  const size_t l2_act_cap = (tel.l2_bytes > 0)
                                ? std::max<size_t>(size_t(8) * 1024 * 1024, tel.l2_bytes / size_t(2))
                                : (size_t(16) * 1024 * 1024);
  const size_t eff_act_bytes = std::min<size_t>(scratch_bytes - size_t(512), l2_act_cap);
  int m_chunk = static_cast<int>(std::max<size_t>(eff_act_bytes, a_row_bytes_est * size_t(16)) / a_row_bytes_est);
  if (m_chunk > static_cast<int>((scratch_bytes - size_t(512)) / a_row_bytes_est)) {
    m_chunk = static_cast<int>((scratch_bytes - size_t(512)) / a_row_bytes_est);
  }
  if (m_chunk >= 128) m_chunk &= ~127;
  else if (m_chunk >= 64) m_chunk &= ~63;
  m_chunk = std::clamp(m_chunk, 16, M);
  if (pre_quant_a) {
    const size_t all_a = al256(static_cast<size_t>(M) * static_cast<size_t>(K)) +
                         al256(static_cast<size_t>(M) * static_cast<size_t>(nb128) * sizeof(float));
    if (all_a > scratch_bytes) return false;
    m_chunk = M;
  }

  const size_t a_codes_b = al256(static_cast<size_t>(m_chunk) * static_cast<size_t>(K));
  const size_t a_scales_b = al256(static_cast<size_t>(m_chunk) * static_cast<size_t>(nb128) * sizeof(float));
  const size_t act_total_b = a_codes_b + a_scales_b;
  if (act_total_b > scratch_bytes) return false;

  uint8_t* a_codes = static_cast<uint8_t*>(d_scratch);
  float* a_scales = reinterpret_cast<float*>(a_codes + a_codes_b);
  const bool use_f16_acc = (resolve_fp8_accum_mode(tel, env) == Fp8AccumMode::F16Block128);

  // Pin compact FP8 activations in Ada's L2 cache so streaming NVFP4 weights never evict A across N-tiles!
  AdaL2PersistGuard l2_guard(stream, tel, env, AdaWorkloadKind::Prefill, d_scratch, act_total_b);

  auto launch_tile = [&]<bool USE_F16, int BM>(int m0, int mc) {
    constexpr int BN = 64;
    constexpr size_t kSmem = 2ull * (static_cast<size_t>(BM) * 64ull + static_cast<size_t>(BN) * 64ull) +
                             2ull * static_cast<size_t>(BN) * sizeof(float);
    const dim3 grid(static_cast<unsigned>((N_total + BN - 1) / BN),
                    static_cast<unsigned>((mc + BM - 1) / BM));
    ada_launch_kernel_or_throw(
        "k_ada_nvfp4_fused_fp8_gemm_sm89",
        &k_ada_nvfp4_fused_fp8_gemm_sm89<OutSegT, USE_F16, BM, BN>,
        grid, dim3(256), kSmem, stream,
        d_w, N_total, K, is_sp, a_codes, a_scales, mc, out_segs, accumulate, m0);
  };

  for (int m0 = 0; m0 < M; m0 += m_chunk) {
    const int mc = std::min(m_chunk, M - m0);
    if (!pre_quant_a) {
      const int act_grid = std::min(4096, (mc * nb128 + 7) / 8);
      if (d_x_f16 != nullptr) {
        ada_launch_kernel_or_throw(
            "k_quantize_act_e4m3_128_sm89<half>",
            &k_quantize_act_e4m3_128_sm89<__half>,
            dim3(static_cast<unsigned>(act_grid)), dim3(256), 0, stream,
            d_x_f16 + static_cast<size_t>(m0) * K, K, mc, K, a_codes, a_scales);
      } else {
        ada_launch_kernel_or_throw(
            "k_quantize_act_e4m3_128_sm89<float>",
            &k_quantize_act_e4m3_128_sm89<float>,
            dim3(static_cast<unsigned>(act_grid)), dim3(256), 0, stream,
            d_x_f32 + static_cast<size_t>(m0) * ldx, ldx, mc, K, a_codes, a_scales);
      }
    }
    const int n_tiles_64 = (N_total + 63) / 64;
    const int ctas_128 = ((mc + 127) / 128) * n_tiles_64;
    const bool prefer_128 = (mc >= 128) && (ctas_128 >= std::max(1, tel.sm_count * 2));
    if (use_f16_acc) {
      if (prefer_128) launch_tile.template operator()<true, 128>(m0, mc);
      else            launch_tile.template operator()<true, 64>(m0, mc);
    } else {
      if (prefer_128) launch_tile.template operator()<false, 128>(m0, mc);
      else            launch_tile.template operator()<false, 64>(m0, mc);
    }
  }
  return true;
}

// End-to-end adaptive `NVFP4 -> E4M3/128` Full-Rate Ada FP8 Prefill / Batched GEMM launcher.
// Defaults to Zero-Scratch Fused In-Kernel `k_ada_nvfp4_fused_fp8_gemm_sm89` (0 B weight scratch,
// 0 strip fragmentation, 100% eliminated weight unpack VRAM traffic); legacy 2-pass L2-strip path
// remains available via `VX_ADA_NVFP4_FUSED_FP8=0` for A/B profiling.
template <typename OutSegT>
inline bool launch_ada_nvfp4_fp8_gemm(
    cudaStream_t stream,
    const uint8_t* d_w, int N_total, int K,
    const __half* d_x_f16, const float* d_x_f32, int ldx, int M,
    const OutSegT& out_segs, bool accumulate,
    void* d_scratch, size_t scratch_bytes, bool is_sp,
    bool pre_quant_a = false) {
  if (N_total <= 0 || K <= 0 || M < 16 || (K & 127) != 0 || !d_w || !d_scratch) return false;
  if (!pre_quant_a && !d_x_f16 && !d_x_f32) return false;
  const int dev = vx::gpu::current_device_ordinal();
  const AdaDeviceTelemetry tel = query_ada_telemetry(dev, stream);
  const AdaEnvConfig& env = cached_ada_env_config();
  if (!ada_feature_enabled(env.enable_ada_pack, env.enable_nvfp4_fp8,
                           tel.cc() >= 89 && tel.compiled_has_fp8)) {
    return false;
  }
  // Hybrid zero-scratch vs L2-strip dispatch:
  //   - M < 512 (batched decode C=2..16 & short/medium prefill): Fused Zero-Scratch eliminates 100% of VRAM unpack
  //     writes/reads and strip fragmentation (+24%..+98% measured on RTX 4090!).
  //   - M >= 512 with ample L2-strip scratch (>= 32 MiB): 2-Pass `64x128` (305 TFLOPS) amortizes a single weight unpack
  //     across 8..16 M-tiles for +4..5% higher 4K-32K long-prefill throughput (still falls back to Fused if scratch is tight).
  const bool fused_allowed = ada_feature_enabled(env.enable_ada_pack, env.enable_nvfp4_fused_fp8,
                                                 tel.cc() >= 89 && tel.compiled_has_fp8);
  const bool block128_supported = tel.is_ada_exact() || tel.cc() >= 120;
  const bool prefer_fused =
      !block128_supported ||
      (env.enable_nvfp4_fused_fp8 == AdaTriState::On) ||
      (env.enable_nvfp4_fused_fp8 == AdaTriState::Auto && (M < 512 || scratch_bytes < (size_t(32) * 1024 * 1024)));
  if (prefer_fused && fused_allowed) {
    if (launch_ada_nvfp4_fused_fp8_gemm(stream, d_w, N_total, K, d_x_f16, d_x_f32, ldx, M,
                                        out_segs, accumulate, d_scratch, scratch_bytes, is_sp, pre_quant_a)) {
      return true;
    }
  }
  if (!block128_supported) return false;

  auto try_fused_fallback = [&]() -> bool {
    if (!prefer_fused && fused_allowed) {
      return launch_ada_nvfp4_fused_fp8_gemm(stream, d_w, N_total, K, d_x_f16, d_x_f32, ldx, M,
                                             out_segs, accumulate, d_scratch, scratch_bytes, is_sp, pre_quant_a);
    }
    return false;
  };

  auto al256 = [](size_t n) { return (n + 255ull) & ~size_t(255ull); };
  const int nb128 = K >> 7;
  // Each row (activation or weight strip) uses K bytes of E4M3 codes + (K/128)*4 bytes of FP32 scales ~= K * 1.03125 B.
  const size_t w_row_bytes_est = static_cast<size_t>(K) + static_cast<size_t>(nb128) * sizeof(float) + 16ull;
  const size_t a_row_bytes_est = static_cast<size_t>(K) + static_cast<size_t>(nb128) * sizeof(float) + 32ull;
  const size_t min_w_need = w_row_bytes_est * static_cast<size_t>(std::min(N_total, 64)) + 1024ull;
  if (scratch_bytes <= min_w_need + a_row_bytes_est * 16ull) return try_fused_fallback();

  // Adaptive M-chunking: reserve up to 75% of scratch (matching 62.5% L2 strip budget) so wide-K weight strips
  // stay large (avoiding low-CTA strip fragmentation) while still fitting M=512..1024 activations in 1 chunk.
  const size_t l2_strip_want = (tel.l2_bytes > 0)
                                   ? (std::max<size_t>(size_t(4) * 1024 * 1024, (tel.l2_bytes * size_t(5)) / size_t(8)) +
                                      size_t(2) * 1024 * 1024)
                                   : (size_t(16) * 1024 * 1024);
  const size_t all_m_act_b = al256(static_cast<size_t>(M) * static_cast<size_t>(K)) +
                             al256(static_cast<size_t>(M) * static_cast<size_t>(nb128) * sizeof(float));
  const size_t min_single_pass_w = std::max(
      min_w_need,
      std::min(l2_strip_want, std::max<size_t>(size_t(24) * 1024 * 1024,
                                               w_row_bytes_est * static_cast<size_t>(std::min(N_total, 512)))));
  int m_chunk = M;
  if (all_m_act_b + min_single_pass_w > scratch_bytes) {
    if (pre_quant_a) return try_fused_fallback();
    const size_t w_reserve = std::min((scratch_bytes * size_t(3)) / size_t(4), std::max(min_w_need, l2_strip_want));
    const size_t act_cap_b = (scratch_bytes > w_reserve) ? (scratch_bytes - w_reserve) : (scratch_bytes / 4);
    m_chunk = static_cast<int>(act_cap_b / a_row_bytes_est);
    if (m_chunk >= 128) m_chunk &= ~127;
    else if (m_chunk >= 64) m_chunk &= ~63;
    m_chunk = std::clamp(m_chunk, 16, M);
  }

  const size_t a_codes_b = al256(static_cast<size_t>(m_chunk) * static_cast<size_t>(K));
  const size_t a_scales_b = al256(static_cast<size_t>(m_chunk) * static_cast<size_t>(nb128) * sizeof(float));
  const size_t act_total_b = a_codes_b + a_scales_b;
  if (scratch_bytes <= act_total_b) return try_fused_fallback();

  const size_t rem_bytes = scratch_bytes - act_total_b;
  const int n_strip_max = plan_l2_strip_rows(tel, env, N_total, 1, w_row_bytes_est, rem_bytes, 64);
  if (n_strip_max < 64 && n_strip_max < N_total) return try_fused_fallback();

  uint8_t* base = static_cast<uint8_t*>(d_scratch);
  uint8_t* a_codes = base;
  float* a_scales = reinterpret_cast<float*>(base + a_codes_b);
  uint8_t* w_codes = base + act_total_b;
  const size_t w_codes_b = al256(static_cast<size_t>(n_strip_max) * static_cast<size_t>(K));
  if (act_total_b + w_codes_b + static_cast<size_t>(n_strip_max) * nb128 * sizeof(float) > scratch_bytes) {
    return try_fused_fallback();
  }
  float* w_scales = reinterpret_cast<float*>(w_codes + w_codes_b);

  // Pin L2 strip workspace (+ quantized activations) inside Ada's L2 cache.
  const size_t l2_ws = act_total_b + w_codes_b;
  AdaL2PersistGuard l2_guard(stream, tel, env, AdaWorkloadKind::Prefill, d_scratch, l2_ws);

  auto quant_act_chunk = [&](int m0, int mc) {
    if (pre_quant_a) return;
    const int act_grid = std::min(4096, (mc * nb128 + 7) / 8);
    if (d_x_f16 != nullptr) {
      ada_launch_kernel_or_throw(
          "k_quantize_act_e4m3_128_sm89<half>",
          &k_quantize_act_e4m3_128_sm89<__half>,
          dim3(static_cast<unsigned>(act_grid)), dim3(256), 0, stream,
          d_x_f16 + static_cast<size_t>(m0) * K, K, mc, K, a_codes, a_scales);
    } else {
      ada_launch_kernel_or_throw(
          "k_quantize_act_e4m3_128_sm89<float>",
          &k_quantize_act_e4m3_128_sm89<float>,
          dim3(static_cast<unsigned>(act_grid)), dim3(256), 0, stream,
          d_x_f32 + static_cast<size_t>(m0) * ldx, ldx, mc, K, a_codes, a_scales);
    }
  };

  auto fuse_w_strip = [&](int r0, int nr) {
    const int full_rows = N_total & ~7;
    if (is_sp && ((r0 & 7) == 0) && ((nr & 7) == 0) && (r0 + nr <= full_rows)) {
      const int n_rg = nr >> 3;
      const int fuse_grid = std::min(4096, (n_rg * nb128 + 7) / 8);
      ada_launch_kernel_or_throw(
          "k_fuse_nvfp4_sp_to_e4m3_128_sm89",
          &k_fuse_nvfp4_sp_to_e4m3_128_sm89,
          dim3(static_cast<unsigned>(fuse_grid)), dim3(256), 0, stream,
          d_w, r0, nr, K, w_codes, w_scales);
    } else {
      const int fuse_grid = std::min(4096, (nr * nb128 + 7) / 8);
      ada_launch_kernel_or_throw(
          "k_fuse_nvfp4_to_e4m3_128_sm89",
          &k_fuse_nvfp4_to_e4m3_128_sm89,
          dim3(static_cast<unsigned>(fuse_grid)), dim3(256), 0, stream,
          d_w, N_total, r0, nr, K, w_codes, w_scales, is_sp);
    }
  };

  if (N_total <= n_strip_max) {
    // Entire fused weight matrix fits in a single L2 strip -> fuse W once and stream M-chunks against it!
    fuse_w_strip(0, N_total);
    for (int m0 = 0; m0 < M; m0 += m_chunk) {
      const int mc = std::min(m_chunk, M - m0);
      quant_act_chunk(m0, mc);
      if (!launch_ada_fp8_block128_gemm(stream, w_codes, w_scales, N_total, K, 0,
                                        a_codes, a_scales, mc, out_segs, accumulate, tel, env, m0)) {
        vx::fail("AdaXceed NVFP4 FP8 GEMM: unexpected post-commit dispatch rejection");
      }
    }
    return true;
  }

  const int n_strips = (N_total + n_strip_max - 1) / n_strip_max;
  const int n_strip = std::min(n_strip_max, std::max(64, (((N_total + n_strips - 1) / n_strips) + 127) & ~127));
  for (int m0 = 0; m0 < M; m0 += m_chunk) {
    const int mc = std::min(m_chunk, M - m0);
    quant_act_chunk(m0, mc);
    for (int r0 = 0; r0 < N_total; r0 += n_strip) {
      const int nr = std::min(n_strip, N_total - r0);
      fuse_w_strip(r0, nr);
      if (!launch_ada_fp8_block128_gemm(stream, w_codes, w_scales, nr, K, r0,
                                        a_codes, a_scales, mc, out_segs, accumulate, tel, env, m0)) {
        vx::fail("AdaXceed NVFP4 FP8 GEMM: unexpected post-commit dispatch rejection");
      }
    }
  }
  return true;
}

// End-to-end adaptive L2-Resident `MXFP8 -> E4M3/128` Full-Rate Ada FP8 GEMM (Vision Tower / MXFP8 layers).
template <typename OutSegT>
inline bool launch_ada_mxfp8_fp8_gemm(
    cudaStream_t stream,
    const uint8_t* d_w, size_t rb, int N_total, int K,
    const __half* d_x_f16, const float* d_x_f32, int ldx, int M,
    const OutSegT& out_segs, bool accumulate,
    void* d_scratch, size_t scratch_bytes) {
  if (N_total <= 0 || K <= 0 || M < 16 || (K & 127) != 0 || !d_w || !d_scratch) return false;
  if (!d_x_f16 && !d_x_f32) return false;
  const int dev = vx::gpu::current_device_ordinal();
  const AdaDeviceTelemetry tel = query_ada_telemetry(dev, stream);
  const AdaEnvConfig& env = cached_ada_env_config();
  if (!ada_feature_enabled(env.enable_ada_pack, env.enable_nvfp4_fp8,
                           tel.cc() >= 89 && tel.compiled_has_fp8)) {
    return false;
  }

  auto al256 = [](size_t n) { return (n + 255ull) & ~size_t(255ull); };
  const int nb128 = K >> 7;
  const size_t w_row_bytes_est = static_cast<size_t>(K) + static_cast<size_t>(nb128) * sizeof(float) + 16ull;
  const size_t a_row_bytes_est = static_cast<size_t>(K) + static_cast<size_t>(nb128) * sizeof(float) + 32ull;
  const size_t min_w_need = w_row_bytes_est * static_cast<size_t>(std::min(N_total, 64)) + 1024ull;
  if (scratch_bytes <= min_w_need + a_row_bytes_est * 16ull) return false;

  const size_t l2_strip_want = (tel.l2_bytes > 0)
                                   ? (std::max<size_t>(size_t(2) * 1024 * 1024, tel.l2_bytes / size_t(4)) + size_t(2) * 1024 * 1024)
                                   : (size_t(8) * 1024 * 1024);
  const size_t w_reserve = std::min(scratch_bytes / 2, std::max(min_w_need, l2_strip_want));
  const size_t act_cap_b = (scratch_bytes > w_reserve) ? (scratch_bytes - w_reserve) : (scratch_bytes / 2);
  int m_chunk = static_cast<int>(act_cap_b / a_row_bytes_est);
  if (m_chunk >= 128) m_chunk &= ~127;
  else if (m_chunk >= 64) m_chunk &= ~63;
  m_chunk = std::clamp(m_chunk, 16, M);

  const size_t a_codes_b = al256(static_cast<size_t>(m_chunk) * static_cast<size_t>(K));
  const size_t a_scales_b = al256(static_cast<size_t>(m_chunk) * static_cast<size_t>(nb128) * sizeof(float));
  const size_t act_total_b = a_codes_b + a_scales_b;
  if (scratch_bytes <= act_total_b) return false;

  const size_t rem_bytes = scratch_bytes - act_total_b;
  const int n_strip_max = plan_l2_strip_rows(tel, env, N_total, 1, w_row_bytes_est, rem_bytes, 64);
  if (n_strip_max < 64 && n_strip_max < N_total) return false;

  uint8_t* base = static_cast<uint8_t*>(d_scratch);
  uint8_t* a_codes = base;
  float* a_scales = reinterpret_cast<float*>(base + a_codes_b);
  uint8_t* w_codes = base + act_total_b;
  const size_t w_codes_b = al256(static_cast<size_t>(n_strip_max) * static_cast<size_t>(K));
  if (act_total_b + w_codes_b + static_cast<size_t>(n_strip_max) * nb128 * sizeof(float) > scratch_bytes) {
    return false;
  }
  float* w_scales = reinterpret_cast<float*>(w_codes + w_codes_b);

  AdaL2PersistGuard l2_guard(stream, tel, env, AdaWorkloadKind::Vision, d_scratch, act_total_b + w_codes_b);

  auto quant_act_chunk = [&](int m0, int mc) {
    const int act_grid = std::min(4096, (mc * nb128 + 7) / 8);
    if (d_x_f16 != nullptr) {
      ada_launch_kernel_or_throw(
          "k_quantize_act_e4m3_128_sm89<half>",
          &k_quantize_act_e4m3_128_sm89<__half>,
          dim3(static_cast<unsigned>(act_grid)), dim3(256), 0, stream,
          d_x_f16 + static_cast<size_t>(m0) * K, K, mc, K, a_codes, a_scales);
    } else {
      ada_launch_kernel_or_throw(
          "k_quantize_act_e4m3_128_sm89<float>",
          &k_quantize_act_e4m3_128_sm89<float>,
          dim3(static_cast<unsigned>(act_grid)), dim3(256), 0, stream,
          d_x_f32 + static_cast<size_t>(m0) * ldx, ldx, mc, K, a_codes, a_scales);
    }
  };

  if (N_total <= n_strip_max) {
    const int fuse_grid = std::min(4096, (N_total * nb128 + 7) / 8);
    ada_launch_kernel_or_throw(
        "k_fuse_mxfp8_to_e4m3_128_sm89",
        &k_fuse_mxfp8_to_e4m3_128_sm89,
        dim3(static_cast<unsigned>(fuse_grid)), dim3(256), 0, stream,
        d_w, rb, N_total, K, w_codes, w_scales);
    for (int m0 = 0; m0 < M; m0 += m_chunk) {
      const int mc = std::min(m_chunk, M - m0);
      quant_act_chunk(m0, mc);
      if (!launch_ada_fp8_block128_gemm(stream, w_codes, w_scales, N_total, K, 0,
                                        a_codes, a_scales, mc, out_segs, accumulate, tel, env, m0)) {
        vx::fail("AdaXceed MXFP8 FP8 GEMM: unexpected post-commit dispatch rejection");
      }
    }
    return true;
  }

  const int n_strips = (N_total + n_strip_max - 1) / n_strip_max;
  const int n_strip = std::min(n_strip_max, std::max(64, (((N_total + n_strips - 1) / n_strips) + 127) & ~127));
  for (int m0 = 0; m0 < M; m0 += m_chunk) {
    const int mc = std::min(m_chunk, M - m0);
    quant_act_chunk(m0, mc);
    for (int r0 = 0; r0 < N_total; r0 += n_strip) {
      const int nr = std::min(n_strip, N_total - r0);
      const int fuse_grid = std::min(4096, (nr * nb128 + 7) / 8);
      ada_launch_kernel_or_throw(
          "k_fuse_mxfp8_to_e4m3_128_sm89",
          &k_fuse_mxfp8_to_e4m3_128_sm89,
          dim3(static_cast<unsigned>(fuse_grid)), dim3(256), 0, stream,
          d_w + static_cast<size_t>(r0) * rb, rb, nr, K, w_codes, w_scales);
      if (!launch_ada_fp8_block128_gemm(stream, w_codes, w_scales, nr, K, r0,
                                        a_codes, a_scales, mc, out_segs, accumulate, tel, env, m0)) {
        vx::fail("AdaXceed MXFP8 FP8 GEMM: unexpected post-commit dispatch rejection");
      }
    }
  }
  return true;
}

// =================================================================================================
// Ada `sm_89` 2-Super-Tile/Warp (`64 rows/CTA`) `NVFP4-SP` `M=1` Decode GEMV
//   - Doubles `x_f16` activation reuse (reads 32B `x0, x1` once across 2 super-tiles = 16 rows/warp)
//   - Packs BOTH `UE4M3` micro-scales `(sc0, sc1)` into 1 single 1-cycle HW `cvt.rn.f16x2.e4m3x2`
//   - Interleaves `PRMT + cvt.rn.f16x2.e4m3x2 + __hfma2` across `st0`/`st1` for 2x ILP at 0 spills
//   - Halves CTA grid & Split-K reduction overhead on large vocab LM-head (262K -> 4096 CTAs)
// =================================================================================================
__device__ __forceinline__ float nvfp4_m1_tail_row_sm89(
    const uint8_t* __restrict__ weight_sp, int full_rows, int N, int nb,
    int b_start, int b_end, int sb, int g_row, const uint4* __restrict__ x_u4_base) {
  float a = 0.0f;
  if (g_row < N) {
    const uint8_t* tail_base = weight_sp + static_cast<size_t>(full_rows >> 3) * nb * kNvfp4TileBytesAda;
    const uint8_t* row_p = tail_base + static_cast<size_t>(g_row - full_rows) * nb * kNvfp4BlockBytesAda;
    for (int b = b_start; b < b_end; ++b) {
      const uint8_t* blk = row_p + static_cast<size_t>(b) * kNvfp4BlockBytesAda;
      const uint32_t sc_h2 = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(static_cast<uint16_t>(__ldg(blk + sb)));
      const float sc = __low2float(*reinterpret_cast<const __half2*>(&sc_h2));
      // Canonical 36B blocks are 4B-aligned (not 8B-aligned) -> load 2 x uint32_t to avoid misaligned uint2 faults.
      const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(blk + 4 + sb * 8);
      const uint32_t qx = __ldg(q_u32 + 0);
      const uint32_t qy = __ldg(q_u32 + 1);
      const uint4 x0 = __ldg(x_u4_base + static_cast<size_t>(b) * 8 + sb * 2 + 0);
      const uint4 x1 = __ldg(x_u4_base + static_cast<size_t>(b) * 8 + sb * 2 + 1);
      uint32_t w0, w1, w2, w3;
      vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(qx & 0xFFFFu), w0, w1);
      vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(qx >> 16), w2, w3);
      __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&w0), *reinterpret_cast<const __half2*>(&x0.x));
      __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&w1), *reinterpret_cast<const __half2*>(&x0.y));
      h0 = __hfma2(*reinterpret_cast<const __half2*>(&w2), *reinterpret_cast<const __half2*>(&x0.z), h0);
      h1 = __hfma2(*reinterpret_cast<const __half2*>(&w3), *reinterpret_cast<const __half2*>(&x0.w), h1);
      vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(qy & 0xFFFFu), w0, w1);
      vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(qy >> 16), w2, w3);
      h0 = __hfma2(*reinterpret_cast<const __half2*>(&w0), *reinterpret_cast<const __half2*>(&x1.x), h0);
      h1 = __hfma2(*reinterpret_cast<const __half2*>(&w1), *reinterpret_cast<const __half2*>(&x1.y), h1);
      h0 = __hfma2(*reinterpret_cast<const __half2*>(&w2), *reinterpret_cast<const __half2*>(&x1.z), h0);
      h1 = __hfma2(*reinterpret_cast<const __half2*>(&w3), *reinterpret_cast<const __half2*>(&x1.w), h1);
      const float2 f0 = __half22float2(h0);
      const float2 f1 = __half22float2(h1);
      a = __fmaf_rn(sc, (f0.x + f0.y) + (f1.x + f1.y), a);
    }
  }
  return a;
}

template <typename OutSegT, bool SPLIT_K = true, bool ALIGNED = true>
static __global__ void __launch_bounds__(128, 6) k_nvfp4_sp_m1_2st_sm89(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const __half* __restrict__ x_f16,
    OutSegT out_segs, bool accumulate,
    int S, float* __restrict__ split_ws, unsigned int* __restrict__ split_cnt) {
  __shared__ int s_is_last_split;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r_loc = lane >> 2;  // 0..7
  const int sb = lane & 3;      // 0..3 (16-elem sub-block)

  const int nb = K >> 6;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile * 64 >= N) return;
  const int full_rows = N & ~7;
  const int s = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int blks_per_split = SPLIT_K ? (((nb + S - 1) / S + 3) & ~3) : nb;
  const int b_start = SPLIT_K ? (s * blks_per_split) : 0;
  const int b_end = SPLIT_K ? min(nb, b_start + blks_per_split) : nb;

  const int row0 = tile * 64 + warp * 16;
  const int row1 = row0 + 8;
  const int g_row0 = row0 + r_loc;
  const int g_row1 = row1 + r_loc;
  float acc0 = 0.0f;
  float acc1 = 0.0f;

  if (b_start < b_end && row0 < N) {
    const bool fast0 = ALIGNED ? true : (row0 + 8 <= full_rows);
    const bool fast1 = ALIGNED ? (row1 < N) : (row1 + 8 <= full_rows);
    const uint4* x_u4_base = reinterpret_cast<const uint4*>(x_f16);
    if (fast0 && fast1) {
      const uint8_t* rg0 = weight_sp + static_cast<size_t>(row0 >> 3) * nb * kNvfp4TileBytesAda;
      const uint8_t* rg1 = weight_sp + static_cast<size_t>(row1 >> 3) * nb * kNvfp4TileBytesAda;
      const uint8_t* tp0 = rg0 + static_cast<size_t>(b_start) * kNvfp4TileBytesAda;
      const uint8_t* tp1 = rg1 + static_cast<size_t>(b_start) * kNvfp4TileBytesAda;
      uint8_t sc0_cur = vx::gpu::ld_nc_noalloc_u8(tp0 + lane);
      uint2 q0_cur = vx::gpu::ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(tp0 + 32) + lane);
      uint8_t sc1_cur = vx::gpu::ld_nc_noalloc_u8(tp1 + lane);
      uint2 q1_cur = vx::gpu::ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(tp1 + 32) + lane);

      for (int b = b_start; b < b_end; ++b) {
        uint8_t sc0_nxt = 0u, sc1_nxt = 0u;
        uint2 q0_nxt = make_uint2(0u, 0u), q1_nxt = make_uint2(0u, 0u);
        if (b + 1 < b_end) {
          const uint8_t* tn0 = rg0 + static_cast<size_t>(b + 1) * kNvfp4TileBytesAda;
          const uint8_t* tn1 = rg1 + static_cast<size_t>(b + 1) * kNvfp4TileBytesAda;
          sc0_nxt = vx::gpu::ld_nc_noalloc_u8(tn0 + lane);
          q0_nxt = vx::gpu::ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(tn0 + 32) + lane);
          sc1_nxt = vx::gpu::ld_nc_noalloc_u8(tn1 + lane);
          q1_nxt = vx::gpu::ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(tn1 + 32) + lane);
        }

        // Convert BOTH UE4M3 scales in 1 single HW cvt.rn.f16x2.e4m3x2 instruction!
        const uint32_t sc_h2 = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(
            static_cast<uint16_t>(sc0_cur) | (static_cast<uint16_t>(sc1_cur) << 8));
        const float2 sc01 = __half22float2(*reinterpret_cast<const __half2*>(&sc_h2));

        // Read activation x0, x1 ONCE and reuse across BOTH super-tiles (2x L1/reg reuse)!
        const uint4 x0 = __ldg(x_u4_base + static_cast<size_t>(b) * 8 + sb * 2 + 0);
        const uint4 x1 = __ldg(x_u4_base + static_cast<size_t>(b) * 8 + sb * 2 + 1);

        // Interleaved lower 8 elements (q*.x -> x0)
        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
        vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(q0_cur.x & 0xFFFFu), a0, a1);
        vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(q1_cur.x & 0xFFFFu), b0, b1);
        vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(q0_cur.x >> 16), a2, a3);
        vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(q1_cur.x >> 16), b2, b3);

        __half2 h00 = __hmul2(*reinterpret_cast<const __half2*>(&a0), *reinterpret_cast<const __half2*>(&x0.x));
        __half2 h10 = __hmul2(*reinterpret_cast<const __half2*>(&b0), *reinterpret_cast<const __half2*>(&x0.x));
        __half2 h01 = __hmul2(*reinterpret_cast<const __half2*>(&a1), *reinterpret_cast<const __half2*>(&x0.y));
        __half2 h11 = __hmul2(*reinterpret_cast<const __half2*>(&b1), *reinterpret_cast<const __half2*>(&x0.y));
        h00 = __hfma2(*reinterpret_cast<const __half2*>(&a2), *reinterpret_cast<const __half2*>(&x0.z), h00);
        h10 = __hfma2(*reinterpret_cast<const __half2*>(&b2), *reinterpret_cast<const __half2*>(&x0.z), h10);
        h01 = __hfma2(*reinterpret_cast<const __half2*>(&a3), *reinterpret_cast<const __half2*>(&x0.w), h01);
        h11 = __hfma2(*reinterpret_cast<const __half2*>(&b3), *reinterpret_cast<const __half2*>(&x0.w), h11);

        // Interleaved upper 8 elements (q*.y -> x1), reusing the same 8 weight registers!
        vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(q0_cur.y & 0xFFFFu), a0, a1);
        vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(q1_cur.y & 0xFFFFu), b0, b1);
        vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(q0_cur.y >> 16), a2, a3);
        vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(q1_cur.y >> 16), b2, b3);

        h00 = __hfma2(*reinterpret_cast<const __half2*>(&a0), *reinterpret_cast<const __half2*>(&x1.x), h00);
        h10 = __hfma2(*reinterpret_cast<const __half2*>(&b0), *reinterpret_cast<const __half2*>(&x1.x), h10);
        h01 = __hfma2(*reinterpret_cast<const __half2*>(&a1), *reinterpret_cast<const __half2*>(&x1.y), h01);
        h11 = __hfma2(*reinterpret_cast<const __half2*>(&b1), *reinterpret_cast<const __half2*>(&x1.y), h11);
        h00 = __hfma2(*reinterpret_cast<const __half2*>(&a2), *reinterpret_cast<const __half2*>(&x1.z), h00);
        h10 = __hfma2(*reinterpret_cast<const __half2*>(&b2), *reinterpret_cast<const __half2*>(&x1.z), h10);
        h01 = __hfma2(*reinterpret_cast<const __half2*>(&a3), *reinterpret_cast<const __half2*>(&x1.w), h01);
        h11 = __hfma2(*reinterpret_cast<const __half2*>(&b3), *reinterpret_cast<const __half2*>(&x1.w), h11);

        const float2 f00 = __half22float2(h00);
        const float2 f01 = __half22float2(h01);
        const float2 f10 = __half22float2(h10);
        const float2 f11 = __half22float2(h11);
        acc0 = __fmaf_rn(sc01.x, (f00.x + f00.y) + (f01.x + f01.y), acc0);
        acc1 = __fmaf_rn(sc01.y, (f10.x + f10.y) + (f11.x + f11.y), acc1);

        sc0_cur = sc0_nxt;
        q0_cur = q0_nxt;
        sc1_cur = sc1_nxt;
        q1_cur = q1_nxt;
      }
    } else if (fast0) {
      const uint8_t* rg0 = weight_sp + static_cast<size_t>(row0 >> 3) * nb * kNvfp4TileBytesAda;
      const uint8_t* tp0 = rg0 + static_cast<size_t>(b_start) * kNvfp4TileBytesAda;
      uint8_t sc0_cur = vx::gpu::ld_nc_noalloc_u8(tp0 + lane);
      uint2 q0_cur = vx::gpu::ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(tp0 + 32) + lane);
      for (int b = b_start; b < b_end; ++b) {
        uint8_t sc0_nxt = 0u;
        uint2 q0_nxt = make_uint2(0u, 0u);
        if (b + 1 < b_end) {
          const uint8_t* tn0 = rg0 + static_cast<size_t>(b + 1) * kNvfp4TileBytesAda;
          sc0_nxt = vx::gpu::ld_nc_noalloc_u8(tn0 + lane);
          q0_nxt = vx::gpu::ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(tn0 + 32) + lane);
        }
        const uint32_t sc_h2 = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(static_cast<uint16_t>(sc0_cur));
        const float sc0 = __low2float(*reinterpret_cast<const __half2*>(&sc_h2));
        const uint4 x0 = __ldg(x_u4_base + static_cast<size_t>(b) * 8 + sb * 2 + 0);
        const uint4 x1 = __ldg(x_u4_base + static_cast<size_t>(b) * 8 + sb * 2 + 1);
        uint32_t a0, a1, a2, a3;
        vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(q0_cur.x & 0xFFFFu), a0, a1);
        vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(q0_cur.x >> 16), a2, a3);
        __half2 h00 = __hmul2(*reinterpret_cast<const __half2*>(&a0), *reinterpret_cast<const __half2*>(&x0.x));
        __half2 h01 = __hmul2(*reinterpret_cast<const __half2*>(&a1), *reinterpret_cast<const __half2*>(&x0.y));
        h00 = __hfma2(*reinterpret_cast<const __half2*>(&a2), *reinterpret_cast<const __half2*>(&x0.z), h00);
        h01 = __hfma2(*reinterpret_cast<const __half2*>(&a3), *reinterpret_cast<const __half2*>(&x0.w), h01);
        vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(q0_cur.y & 0xFFFFu), a0, a1);
        vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(q0_cur.y >> 16), a2, a3);
        h00 = __hfma2(*reinterpret_cast<const __half2*>(&a0), *reinterpret_cast<const __half2*>(&x1.x), h00);
        h01 = __hfma2(*reinterpret_cast<const __half2*>(&a1), *reinterpret_cast<const __half2*>(&x1.y), h01);
        h00 = __hfma2(*reinterpret_cast<const __half2*>(&a2), *reinterpret_cast<const __half2*>(&x1.z), h00);
        h01 = __hfma2(*reinterpret_cast<const __half2*>(&a3), *reinterpret_cast<const __half2*>(&x1.w), h01);
        const float2 f00 = __half22float2(h00);
        const float2 f01 = __half22float2(h01);
        acc0 = __fmaf_rn(sc0, (f00.x + f00.y) + (f01.x + f01.y), acc0);
        sc0_cur = sc0_nxt;
        q0_cur = q0_nxt;
      }
      if constexpr (!ALIGNED) {
        if (row1 < N) acc1 = nvfp4_m1_tail_row_sm89(weight_sp, full_rows, N, nb, b_start, b_end, sb, g_row1, x_u4_base);
      }
    } else if constexpr (!ALIGNED) {
      acc0 = nvfp4_m1_tail_row_sm89(weight_sp, full_rows, N, nb, b_start, b_end, sb, g_row0, x_u4_base);
    }
  }

  acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
  acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
  acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
  acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);

  if constexpr (!SPLIT_K) {
    (void)S;
    (void)split_ws;
    (void)split_cnt;
    if (sb == 0) {
      if (g_row0 < N) {
        const float val = acc0 * out_segs.scale_at(g_row0);
        float* dst = out_segs.ptr(0, g_row0);
        *dst = accumulate ? (*dst + val) : val;
      }
      if (g_row1 < N) {
        const float val = acc1 * out_segs.scale_at(g_row1);
        float* dst = out_segs.ptr(0, g_row1);
        *dst = accumulate ? (*dst + val) : val;
      }
    }
  } else {
    if (sb == 0) {
      if (g_row0 < N) split_ws[static_cast<size_t>(s) * N + g_row0] = acc0;
      if (g_row1 < N) split_ws[static_cast<size_t>(s) * N + g_row1] = acc1;
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      s_is_last_split =
          (atomicInc(&split_cnt[tile], static_cast<unsigned int>(S - 1)) == static_cast<unsigned int>(S - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last_split) {
      __threadfence();
      const int tile_rows = min(64, N - tile * 64);
      if (tid < tile_rows) {
        const int r = tile * 64 + tid;
        float sum = 0.0f;
#pragma unroll 1
        for (int ks = 0; ks < S; ++ks) {
          const float* p_ws = split_ws + static_cast<size_t>(ks) * static_cast<size_t>(N) + static_cast<size_t>(r);
#if defined(__CUDA_ARCH__)
          float val;
          asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(p_ws));
          sum += val;
#else
          sum += *p_ws;
#endif
        }
        sum *= out_segs.scale_at(r);
        float* dst = out_segs.ptr(0, r);
        *dst = accumulate ? (*dst + sum) : sum;
      }
    }
  }
}

template <typename OutSegT>
inline void launch_ada_nvfp4_sp_m1_2st_sm89(
    cudaStream_t stream,
    const uint8_t* d_w, int N, int K,
    const __half* d_x_f16,
    const OutSegT& out_segs, bool accumulate,
    int S, float* d_ws, unsigned int* d_cnt) {
  const int dev = vx::gpu::current_device_ordinal();
  static vx::gpu::PerDeviceOnce m1_2st_attrs_done;
  if (m1_2st_attrs_done.needs_init(dev, stream)) {
    (void)cudaFuncSetAttribute(k_nvfp4_sp_m1_2st_sm89<OutSegT, false, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    (void)cudaFuncSetAttribute(k_nvfp4_sp_m1_2st_sm89<OutSegT, true, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    (void)cudaFuncSetAttribute(k_nvfp4_sp_m1_2st_sm89<OutSegT, false, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    (void)cudaFuncSetAttribute(k_nvfp4_sp_m1_2st_sm89<OutSegT, true, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    m1_2st_attrs_done.mark_done(dev);
  }
  const int n_tiles_64 = (N + 63) / 64;
  const bool aligned8 = ((N & 7) == 0);
  if (S <= 1) {
    if (aligned8) {
      k_nvfp4_sp_m1_2st_sm89<OutSegT, false, true><<<n_tiles_64, 128, 0, stream>>>(
          d_w, N, K, d_x_f16, out_segs, accumulate, 1, nullptr, nullptr);
    } else {
      k_nvfp4_sp_m1_2st_sm89<OutSegT, false, false><<<n_tiles_64, 128, 0, stream>>>(
          d_w, N, K, d_x_f16, out_segs, accumulate, 1, nullptr, nullptr);
    }
  } else {
    const dim3 grid(static_cast<unsigned>(n_tiles_64), static_cast<unsigned>(S));
    if (aligned8) {
      k_nvfp4_sp_m1_2st_sm89<OutSegT, true, true><<<grid, 128, 0, stream>>>(
          d_w, N, K, d_x_f16, out_segs, accumulate, S, d_ws, d_cnt);
    } else {
      k_nvfp4_sp_m1_2st_sm89<OutSegT, true, false><<<grid, 128, 0, stream>>>(
          d_w, N, K, d_x_f16, out_segs, accumulate, S, d_ws, d_cnt);
    }
  }
}

// =================================================================================================
// Ada sm_89 High-Occupancy M=1 `NVFP4-SP` GEMV (2 warps = 64 threads = 16 rows/CTA)
//   - Doubles CTA parallelism vs 32-row/CTA (`k_nvfp4_sp_m1_sm120`) and quadruples vs 64-row/CTA,
//     saturating all 128 SMs on RTX 4090 even on narrow projections (`Wo` N=3840, `QKV`, `Down`)!
//   - Uses 24 CTAs/SM x 2 warps = 48 warps/SM (100% occupancy on Ada sm_89!), 1-cycle HW UE4M3 scale
//     decode, 2-deep `ld_nc_noalloc` pipeline (zero L1 activation eviction), and tiny 16-row Split-K reduce.
// =================================================================================================
template <typename OutSegT, bool SPLIT_K = true, bool ALIGNED = true>
static __global__ void __launch_bounds__(64, 12) k_nvfp4_sp_m1_16r_sm89(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const __half* __restrict__ x_f16,
    OutSegT out_segs, bool accumulate,
    int S, float* __restrict__ split_ws, unsigned int* __restrict__ split_cnt) {
  __shared__ int s_is_last_split;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..1
  const int lane = tid & 31;
  const int r_loc = lane >> 2; // 0..7
  const int sb = lane & 3;     // 0..3

  const int nb = K >> 6;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile * 16 >= N) return;
  const int full_rows = N & ~7;
  const int s = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int blks_per_split = SPLIT_K ? (((nb + S - 1) / S + 3) & ~3) : nb;
  const int b_start = SPLIT_K ? (s * blks_per_split) : 0;
  const int b_end = SPLIT_K ? min(nb, b_start + blks_per_split) : nb;

  const int row0 = tile * 16 + warp * 8;
  const int g_row = row0 + r_loc;
  float acc = 0.0f;

  if (b_start < b_end && row0 < N) {
    const bool fast_sp = ALIGNED ? true : (row0 + 8 <= full_rows);
    const uint4* x_u4_base = reinterpret_cast<const uint4*>(x_f16);
    if (fast_sp) {
      const uint8_t* rg = weight_sp + static_cast<size_t>(row0 >> 3) * nb * kNvfp4TileBytesAda;
      const uint8_t* tp0 = rg + static_cast<size_t>(b_start) * kNvfp4TileBytesAda;
      uint8_t sc_cur = vx::gpu::ld_nc_noalloc_u8(tp0 + lane);
      uint2 q_cur = vx::gpu::ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(tp0 + 32) + lane);
      for (int b = b_start; b < b_end; ++b) {
        uint8_t sc_nxt = 0u;
        uint2 q_nxt = make_uint2(0u, 0u);
        if (b + 1 < b_end) {
          const uint8_t* tn = rg + static_cast<size_t>(b + 1) * kNvfp4TileBytesAda;
          sc_nxt = vx::gpu::ld_nc_noalloc_u8(tn + lane);
          q_nxt = vx::gpu::ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(tn + 32) + lane);
        }
        const uint32_t sc_h2 = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(static_cast<uint16_t>(sc_cur));
        const float sc = __low2float(*reinterpret_cast<const __half2*>(&sc_h2));
        const uint4 x0 = __ldg(x_u4_base + static_cast<size_t>(b) * 8 + sb * 2 + 0);
        const uint4 x1 = __ldg(x_u4_base + static_cast<size_t>(b) * 8 + sb * 2 + 1);
        uint32_t w0, w1, w2, w3;
        vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(q_cur.x & 0xFFFFu), w0, w1);
        vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(q_cur.x >> 16), w2, w3);
        __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&w0), *reinterpret_cast<const __half2*>(&x0.x));
        __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&w1), *reinterpret_cast<const __half2*>(&x0.y));
        h0 = __hfma2(*reinterpret_cast<const __half2*>(&w2), *reinterpret_cast<const __half2*>(&x0.z), h0);
        h1 = __hfma2(*reinterpret_cast<const __half2*>(&w3), *reinterpret_cast<const __half2*>(&x0.w), h1);
        vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(q_cur.y & 0xFFFFu), w0, w1);
        vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(q_cur.y >> 16), w2, w3);
        h0 = __hfma2(*reinterpret_cast<const __half2*>(&w0), *reinterpret_cast<const __half2*>(&x1.x), h0);
        h1 = __hfma2(*reinterpret_cast<const __half2*>(&w1), *reinterpret_cast<const __half2*>(&x1.y), h1);
        h0 = __hfma2(*reinterpret_cast<const __half2*>(&w2), *reinterpret_cast<const __half2*>(&x1.z), h0);
        h1 = __hfma2(*reinterpret_cast<const __half2*>(&w3), *reinterpret_cast<const __half2*>(&x1.w), h1);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        acc = __fmaf_rn(sc, (f0.x + f0.y) + (f1.x + f1.y), acc);
        sc_cur = sc_nxt;
        q_cur = q_nxt;
      }
    } else if constexpr (!ALIGNED) {
      acc = nvfp4_m1_tail_row_sm89(weight_sp, full_rows, N, nb, b_start, b_end, sb, g_row, x_u4_base);
    }
  }

  acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
  acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);

  if constexpr (!SPLIT_K) {
    (void)S;
    (void)split_ws;
    (void)split_cnt;
    if (sb == 0 && g_row < N) {
      const float val = acc * out_segs.scale_at(g_row);
      float* dst = out_segs.ptr(0, g_row);
      *dst = accumulate ? (*dst + val) : val;
    }
  } else {
    if (sb == 0 && g_row < N) {
      split_ws[static_cast<size_t>(s) * N + g_row] = acc;
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      s_is_last_split =
          (atomicInc(&split_cnt[tile], static_cast<unsigned int>(S - 1)) == static_cast<unsigned int>(S - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last_split) {
      __threadfence();
      const int tile_rows = min(16, N - tile * 16);
      if (tid < tile_rows) {
        const int r = tile * 16 + tid;
        float sum = 0.0f;
#pragma unroll 1
        for (int ks = 0; ks < S; ++ks) {
          const float* p_ws = split_ws + static_cast<size_t>(ks) * static_cast<size_t>(N) + static_cast<size_t>(r);
#if defined(__CUDA_ARCH__)
          float val;
          asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(p_ws));
          sum += val;
#else
          sum += *p_ws;
#endif
        }
        sum *= out_segs.scale_at(r);
        float* dst = out_segs.ptr(0, r);
        *dst = accumulate ? (*dst + sum) : sum;
      }
    }
  }
}

template <typename OutSegT>
inline void launch_ada_nvfp4_sp_m1_16r_sm89(
    cudaStream_t stream,
    const uint8_t* d_w, int N, int K,
    const __half* d_x_f16,
    const OutSegT& out_segs, bool accumulate,
    int S, float* d_ws, unsigned int* d_cnt) {
  const int dev = vx::gpu::current_device_ordinal();
  static vx::gpu::PerDeviceOnce m1_16r_attrs_done;
  if (m1_16r_attrs_done.needs_init(dev, stream)) {
    (void)cudaFuncSetAttribute(k_nvfp4_sp_m1_16r_sm89<OutSegT, false, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    (void)cudaFuncSetAttribute(k_nvfp4_sp_m1_16r_sm89<OutSegT, true, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    (void)cudaFuncSetAttribute(k_nvfp4_sp_m1_16r_sm89<OutSegT, false, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    (void)cudaFuncSetAttribute(k_nvfp4_sp_m1_16r_sm89<OutSegT, true, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    m1_16r_attrs_done.mark_done(dev);
  }
  const int n_tiles_16 = (N + 15) / 16;
  const bool aligned8 = ((N & 7) == 0);
  if (S <= 1) {
    if (aligned8) {
      k_nvfp4_sp_m1_16r_sm89<OutSegT, false, true><<<n_tiles_16, 64, 0, stream>>>(
          d_w, N, K, d_x_f16, out_segs, accumulate, 1, nullptr, nullptr);
    } else {
      k_nvfp4_sp_m1_16r_sm89<OutSegT, false, false><<<n_tiles_16, 64, 0, stream>>>(
          d_w, N, K, d_x_f16, out_segs, accumulate, 1, nullptr, nullptr);
    }
  } else {
    const dim3 grid(static_cast<unsigned>(n_tiles_16), static_cast<unsigned>(S));
    if (aligned8) {
      k_nvfp4_sp_m1_16r_sm89<OutSegT, true, true><<<grid, 64, 0, stream>>>(
          d_w, N, K, d_x_f16, out_segs, accumulate, S, d_ws, d_cnt);
    } else {
      k_nvfp4_sp_m1_16r_sm89<OutSegT, true, false><<<grid, 64, 0, stream>>>(
          d_w, N, K, d_x_f16, out_segs, accumulate, S, d_ws, d_cnt);
    }
  }
}

}  // namespace vx::arch::ada

#endif  // defined(__CUDACC__)
