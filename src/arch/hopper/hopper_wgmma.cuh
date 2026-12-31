#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/hopper_wgmma.cuh
// Real NVIDIA Hopper (sm_90a) Warp-Group Matrix Multiply-Accumulate (WGMMA) PTX primitives.
//
// Implements:
//   - `wgmma.fence.sync.aligned`, `wgmma.commit_group.sync.aligned`, `wgmma.wait_group.sync.aligned`
//   - 128B / 64B swizzled SMEM descriptor constructors (`make_gmma_desc_sw128`, `make_gmma_desc_sw64`)
//   - FP16 WGMMA: `wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16` (SS & RS forms)
//   - FP8  WGMMA: `wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3` & `m64n128k32.f32.e4m3.e4m3` (SS)
//   - INT8 WGMMA: `wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8` & `m64n32k32.s32.s8.s8` (SS)
//   - Warp-specialized register reallocation helpers (`setmaxnreg.inc` / `setmaxnreg.dec`)
//
// Accumulator Register Layout (128-thread warp-group: `warp = (tid >> 5) & 3`, `lane = tid & 31`,
// `g = lane >> 2`, `t4 = lane & 3`):
//   For sub-tile `i = 0 .. (N/8 - 1)` (4 registers `d[4*i + 0..3]`):
//     d[4*i + 0] = (row = warp*16 + g,     col = 8*i + 2*t4 + 0)
//     d[4*i + 1] = (row = warp*16 + g,     col = 8*i + 2*t4 + 1)
//     d[4*i + 2] = (row = warp*16 + g + 8, col = 8*i + 2*t4 + 0)
//     d[4*i + 3] = (row = warp*16 + g + 8, col = 8*i + 2*t4 + 1)

#include <cstdint>

#include "arch/hopper/hopper_policy.h"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace vx::arch::hopper {

// =================================================================================================
// 1. WGMMA Synchronization, Fencing, & SMEM Descriptor Builders
// =================================================================================================
__device__ __forceinline__ void wgmma_fence() {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void wgmma_commit_group() {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}

template <int KeepGroups>
__device__ __forceinline__ void wgmma_wait_group() {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(KeepGroups) : "memory");
#endif
}

template <int NRegs>
__device__ __forceinline__ void warpgroup_reg_alloc() {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(NRegs));
#endif
}

template <int NRegs>
__device__ __forceinline__ void warpgroup_reg_dealloc() {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(NRegs));
#endif
}

__device__ __forceinline__ void warpgroup_fence_f32(float& reg) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile("" : "+f"(reg) :: "memory");
#else
  (void)reg;
#endif
}

__device__ __forceinline__ void warpgroup_fence_s32(int32_t& reg) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile("" : "+r"(reg) :: "memory");
#else
  (void)reg;
#endif
}

// Anchors all 64 accumulator registers of an m64n128k32 tile across a scheduling barrier so
// `ptxas` never hoists promotion math above `WARPGROUP.DEPBAR` or `BAR.ARV`.
__device__ __forceinline__ void warpgroup_fence_f32x64(float (&acc)[64]) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(""
               : "+f"(acc[0]),  "+f"(acc[1]),  "+f"(acc[2]),  "+f"(acc[3]),
                 "+f"(acc[4]),  "+f"(acc[5]),  "+f"(acc[6]),  "+f"(acc[7]),
                 "+f"(acc[8]),  "+f"(acc[9]),  "+f"(acc[10]), "+f"(acc[11]),
                 "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]),
                 "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]),
                 "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]),
                 "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]),
                 "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]),
                 "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]),
                 "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]),
                 "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]),
                 "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]),
                 "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]),
                 "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]),
                 "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]),
                 "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63])
               :: "memory");
#else
  (void)acc;
#endif
}

__device__ __forceinline__ void warpgroup_fence_s32x4(int32_t (&acc)[4]) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(""
               : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3])
               :: "memory");
#else
  (void)acc;
#endif
}

__device__ __forceinline__ void warpgroup_fence_s32x8(int32_t (&acc)[8]) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(""
               : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3]),
                 "+r"(acc[4]), "+r"(acc[5]), "+r"(acc[6]), "+r"(acc[7])
               :: "memory");
#else
  (void)acc;
#endif
}

__device__ __forceinline__ void warpgroup_fence_s32x16(int32_t (&acc)[16]) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(""
               : "+r"(acc[0]),  "+r"(acc[1]),  "+r"(acc[2]),  "+r"(acc[3]),
                 "+r"(acc[4]),  "+r"(acc[5]),  "+r"(acc[6]),  "+r"(acc[7]),
                 "+r"(acc[8]),  "+r"(acc[9]),  "+r"(acc[10]), "+r"(acc[11]),
                 "+r"(acc[12]), "+r"(acc[13]), "+r"(acc[14]), "+r"(acc[15])
               :: "memory");
#else
  (void)acc;
#endif
}

__device__ __forceinline__ void warpgroup_fence_s32x32(int32_t (&acc)[32]) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(""
               : "+r"(acc[0]),  "+r"(acc[1]),  "+r"(acc[2]),  "+r"(acc[3]),
                 "+r"(acc[4]),  "+r"(acc[5]),  "+r"(acc[6]),  "+r"(acc[7]),
                 "+r"(acc[8]),  "+r"(acc[9]),  "+r"(acc[10]), "+r"(acc[11]),
                 "+r"(acc[12]), "+r"(acc[13]), "+r"(acc[14]), "+r"(acc[15]),
                 "+r"(acc[16]), "+r"(acc[17]), "+r"(acc[18]), "+r"(acc[19]),
                 "+r"(acc[20]), "+r"(acc[21]), "+r"(acc[22]), "+r"(acc[23]),
                 "+r"(acc[24]), "+r"(acc[25]), "+r"(acc[26]), "+r"(acc[27]),
                 "+r"(acc[28]), "+r"(acc[29]), "+r"(acc[30]), "+r"(acc[31])
               :: "memory");
#else
  (void)acc;
#endif
}

__device__ __forceinline__ void warpgroup_fence_s32x64(int32_t (&acc)[64]) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(""
               : "+r"(acc[0]),  "+r"(acc[1]),  "+r"(acc[2]),  "+r"(acc[3]),
                 "+r"(acc[4]),  "+r"(acc[5]),  "+r"(acc[6]),  "+r"(acc[7]),
                 "+r"(acc[8]),  "+r"(acc[9]),  "+r"(acc[10]), "+r"(acc[11]),
                 "+r"(acc[12]), "+r"(acc[13]), "+r"(acc[14]), "+r"(acc[15]),
                 "+r"(acc[16]), "+r"(acc[17]), "+r"(acc[18]), "+r"(acc[19]),
                 "+r"(acc[20]), "+r"(acc[21]), "+r"(acc[22]), "+r"(acc[23]),
                 "+r"(acc[24]), "+r"(acc[25]), "+r"(acc[26]), "+r"(acc[27]),
                 "+r"(acc[28]), "+r"(acc[29]), "+r"(acc[30]), "+r"(acc[31]),
                 "+r"(acc[32]), "+r"(acc[33]), "+r"(acc[34]), "+r"(acc[35]),
                 "+r"(acc[36]), "+r"(acc[37]), "+r"(acc[38]), "+r"(acc[39]),
                 "+r"(acc[40]), "+r"(acc[41]), "+r"(acc[42]), "+r"(acc[43]),
                 "+r"(acc[44]), "+r"(acc[45]), "+r"(acc[46]), "+r"(acc[47]),
                 "+r"(acc[48]), "+r"(acc[49]), "+r"(acc[50]), "+r"(acc[51]),
                 "+r"(acc[52]), "+r"(acc[53]), "+r"(acc[54]), "+r"(acc[55]),
                 "+r"(acc[56]), "+r"(acc[57]), "+r"(acc[58]), "+r"(acc[59]),
                 "+r"(acc[60]), "+r"(acc[61]), "+r"(acc[62]), "+r"(acc[63])
               :: "memory");
#else
  (void)acc;
#endif
}

// Bit-exact IEEE-754 signed int32 -> float conversion for all x in [-4,194,304, +4,194,303].
// Covers every K=128 INT8 dot product (max |sum| = 128*128*128 = 2,097,152) with 2x headroom,
// executing on Hopper's full-rate INT32 + 32-wide FP32 pipes (`IADD3` + `FADD`) instead of the
// narrow XU/conversion pipe (`I2FP.F32.S32`), eliminating the Cycle 7 W1 promote bottleneck.
__device__ __forceinline__ float hop_s32_to_f32_exact22(int32_t x) {
  const uint32_t bits = static_cast<uint32_t>(x) + 0x4B400000u;  // 12,582,912.0f + x (exact int)
  return __fsub_rn(__uint_as_float(bits), 12582912.0f);
}

// Builds a 128B-swizzled WGMMA SMEM descriptor (`8 rows x 128 B = 1024 B` atom, `SBO = 1024`, `LBO = 16`).
__device__ __forceinline__ uint64_t make_gmma_desc_sw128(
    const void* smem_ptr, uint32_t sbo_bytes = 1024u, uint32_t lbo_bytes = 16u) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  return encode_gmma_desc_sw128(addr, sbo_bytes, lbo_bytes);
}

// Builds a 64B-swizzled WGMMA SMEM descriptor (`8 rows x 64 B = 512 B` atom, `SBO = 512`, `LBO = 16`).
__device__ __forceinline__ uint64_t make_gmma_desc_sw64(
    const void* smem_ptr, uint32_t sbo_bytes = 512u, uint32_t lbo_bytes = 16u) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const uint32_t mbo = gmma_swizzle_base_offset(addr, GmmaSwizzleMode::Swizzle64B);
  return encode_gmma_descriptor(addr, lbo_bytes, sbo_bytes, GmmaSwizzleMode::Swizzle64B, mbo);
}

// =================================================================================================
// 2. FP16 WGMMA (`m64n64k16.f32.f16.f16` SS & RS — FlashAttention-3 / MLA / FP16 GEMM)
// =================================================================================================
template <int TransA = 0, int TransB = 0>
__device__ __forceinline__ void wgmma_m64n64k16_f32_f16_ss_dyn(
    float (&d)[32], uint64_t desc_a, uint64_t desc_b, int scale_d) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %34, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
      " %8,  %9,  %10, %11, %12, %13, %14, %15, "
      " %16, %17, %18, %19, %20, %21, %22, %23, "
      " %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1, %35, %36;\n\t"
      "}\n"
      : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
        "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
        "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(desc_a), "l"(desc_b), "r"(scale_d),
        "n"(TransA), "n"(TransB));
#else
  (void)d; (void)desc_a; (void)desc_b; (void)scale_d;
#endif
}

template <int ScaleD = 1, int TransA = 0, int TransB = 0>
__device__ __forceinline__ void wgmma_m64n64k16_f32_f16_ss(
    float (&d)[32], uint64_t desc_a, uint64_t desc_b) {
  wgmma_m64n64k16_f32_f16_ss_dyn<TransA, TransB>(d, desc_a, desc_b, ScaleD);
}

// RS form: Operand A in 4 packed `__half2` registers (`a0..a3` matching m16n8k16 fragment layout),
// Operand B from SMEM descriptor (`TransB = 1` for N-major `V[Bc, D]` in FlashAttention-3 / MLA!).
template <int ScaleD = 1, int TransB = 1>
__device__ __forceinline__ void wgmma_m64n64k16_f32_f16_rs(
    float (&d)[32],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint64_t desc_b) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %37, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
      " %8,  %9,  %10, %11, %12, %13, %14, %15, "
      " %16, %17, %18, %19, %20, %21, %22, %23, "
      " %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1, %38;\n\t"
      "}\n"
      : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
        "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
        "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "l"(desc_b), "r"(static_cast<int>(ScaleD)), "n"(TransB));
#else
  (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)desc_b;
#endif
}

// FP16 WGMMA `m64n128k16.f32.f16.f16` (SS & RS — 2x N-width for 3-WG Ping-Pong FlashAttention-3!).
template <int ScaleD = 1, int TransA = 0, int TransB = 0>
__device__ __forceinline__ void wgmma_m64n128k16_f32_f16_ss(
    float (&d)[64], uint64_t desc_a, uint64_t desc_b) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %66, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
      " %8,  %9,  %10, %11, %12, %13, %14, %15, "
      " %16, %17, %18, %19, %20, %21, %22, %23, "
      " %24, %25, %26, %27, %28, %29, %30, %31, "
      " %32, %33, %34, %35, %36, %37, %38, %39, "
      " %40, %41, %42, %43, %44, %45, %46, %47, "
      " %48, %49, %50, %51, %52, %53, %54, %55, "
      " %56, %57, %58, %59, %60, %61, %62, %63}, "
      "%64, %65, p, 1, 1, %67, %68;\n\t"
      "}\n"
      : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
        "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
        "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
        "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
        "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
        "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
        "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(desc_a), "l"(desc_b), "r"(static_cast<int>(ScaleD)),
        "n"(TransA), "n"(TransB));
#else
  (void)d; (void)desc_a; (void)desc_b;
#endif
}

template <int ScaleD = 1, int TransB = 0>
__device__ __forceinline__ void wgmma_m64n128k16_f32_f16_rs(
    float (&d)[64],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint64_t desc_b) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %69, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
      " %8,  %9,  %10, %11, %12, %13, %14, %15, "
      " %16, %17, %18, %19, %20, %21, %22, %23, "
      " %24, %25, %26, %27, %28, %29, %30, %31, "
      " %32, %33, %34, %35, %36, %37, %38, %39, "
      " %40, %41, %42, %43, %44, %45, %46, %47, "
      " %48, %49, %50, %51, %52, %53, %54, %55, "
      " %56, %57, %58, %59, %60, %61, %62, %63}, "
      "{%64, %65, %66, %67}, %68, p, 1, 1, %70;\n\t"
      "}\n"
      : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
        "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
        "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
        "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
        "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
        "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
        "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "l"(desc_b), "r"(static_cast<int>(ScaleD)), "n"(TransB));
#else
  (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)desc_b;
#endif
}

// =================================================================================================
// 3. FP8 E4M3 WGMMA (`m64n64k32.f32.e4m3.e4m3` & `m64n128k32.f32.e4m3.e4m3`, K-major SS)
// =================================================================================================
__device__ __forceinline__ void wgmma_m64n64k32_f32_e4m3_ss_dyn(
    float (&d)[32], uint64_t desc_a, uint64_t desc_b, int scale_d) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %34, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
      " %8,  %9,  %10, %11, %12, %13, %14, %15, "
      " %16, %17, %18, %19, %20, %21, %22, %23, "
      " %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n\t"
      "}\n"
      : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
        "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
        "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(desc_a), "l"(desc_b), "r"(scale_d));
#else
  (void)d; (void)desc_a; (void)desc_b; (void)scale_d;
#endif
}

template <int ScaleD = 1>
__device__ __forceinline__ void wgmma_m64n64k32_f32_e4m3_ss(
    float (&d)[32], uint64_t desc_a, uint64_t desc_b) {
  wgmma_m64n64k32_f32_e4m3_ss_dyn(d, desc_a, desc_b, ScaleD);
}

template <int ScaleD = 1>
__device__ __forceinline__ void wgmma_m64n128k32_f32_e4m3_ss(
    float (&d)[64], uint64_t desc_a, uint64_t desc_b) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %66, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
      " %8,  %9,  %10, %11, %12, %13, %14, %15, "
      " %16, %17, %18, %19, %20, %21, %22, %23, "
      " %24, %25, %26, %27, %28, %29, %30, %31, "
      " %32, %33, %34, %35, %36, %37, %38, %39, "
      " %40, %41, %42, %43, %44, %45, %46, %47, "
      " %48, %49, %50, %51, %52, %53, %54, %55, "
      " %56, %57, %58, %59, %60, %61, %62, %63}, "
      "%64, %65, p, 1, 1;\n\t"
      "}\n"
      : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
        "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
        "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
        "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
        "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
        "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
        "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(desc_a), "l"(desc_b), "r"(static_cast<int>(ScaleD)));
#else
  (void)d; (void)desc_a; (void)desc_b;
#endif
}

// =================================================================================================
// 4. INT8 WGMMA (`m64n64k32.s32.s8.s8` & `m64n32k32.s32.s8.s8`, K-major SS — FITQ 2.0 Prefill)
// =================================================================================================
template <int ScaleD = 1>
__device__ __forceinline__ void wgmma_m64n64k32_s32_s8_ss(
    int32_t (&d)[32], uint64_t desc_a, uint64_t desc_b) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %34, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 "
      "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
      " %8,  %9,  %10, %11, %12, %13, %14, %15, "
      " %16, %17, %18, %19, %20, %21, %22, %23, "
      " %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p;\n\t"
      "}\n"
      : "+r"(d[0]),  "+r"(d[1]),  "+r"(d[2]),  "+r"(d[3]),
        "+r"(d[4]),  "+r"(d[5]),  "+r"(d[6]),  "+r"(d[7]),
        "+r"(d[8]),  "+r"(d[9]),  "+r"(d[10]), "+r"(d[11]),
        "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
        "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]),
        "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
        "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]),
        "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
      : "l"(desc_a), "l"(desc_b), "r"(static_cast<int>(ScaleD)));
#else
  (void)d; (void)desc_a; (void)desc_b;
#endif
}

template <int ScaleD = 1>
__device__ __forceinline__ void wgmma_m64n128k32_s32_s8_ss(
    int32_t (&d)[64], uint64_t desc_a, uint64_t desc_b) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %66, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 "
      "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
      " %8,  %9,  %10, %11, %12, %13, %14, %15, "
      " %16, %17, %18, %19, %20, %21, %22, %23, "
      " %24, %25, %26, %27, %28, %29, %30, %31, "
      " %32, %33, %34, %35, %36, %37, %38, %39, "
      " %40, %41, %42, %43, %44, %45, %46, %47, "
      " %48, %49, %50, %51, %52, %53, %54, %55, "
      " %56, %57, %58, %59, %60, %61, %62, %63}, "
      "%64, %65, p;\n\t"
      "}\n"
      : "+r"(d[0]),  "+r"(d[1]),  "+r"(d[2]),  "+r"(d[3]),
        "+r"(d[4]),  "+r"(d[5]),  "+r"(d[6]),  "+r"(d[7]),
        "+r"(d[8]),  "+r"(d[9]),  "+r"(d[10]), "+r"(d[11]),
        "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
        "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]),
        "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
        "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]),
        "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]),
        "+r"(d[32]), "+r"(d[33]), "+r"(d[34]), "+r"(d[35]),
        "+r"(d[36]), "+r"(d[37]), "+r"(d[38]), "+r"(d[39]),
        "+r"(d[40]), "+r"(d[41]), "+r"(d[42]), "+r"(d[43]),
        "+r"(d[44]), "+r"(d[45]), "+r"(d[46]), "+r"(d[47]),
        "+r"(d[48]), "+r"(d[49]), "+r"(d[50]), "+r"(d[51]),
        "+r"(d[52]), "+r"(d[53]), "+r"(d[54]), "+r"(d[55]),
        "+r"(d[56]), "+r"(d[57]), "+r"(d[58]), "+r"(d[59]),
        "+r"(d[60]), "+r"(d[61]), "+r"(d[62]), "+r"(d[63])
      : "l"(desc_a), "l"(desc_b), "r"(static_cast<int>(ScaleD)));
#else
  (void)d; (void)desc_a; (void)desc_b;
#endif
}

template <int ScaleD = 1>
__device__ __forceinline__ void wgmma_m64n32k32_s32_s8_ss(
    int32_t (&d)[16], uint64_t desc_a, uint64_t desc_b) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %18, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n32k32.s32.s8.s8 "
      "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
      " %8,  %9,  %10, %11, %12, %13, %14, %15}, "
      "%16, %17, p;\n\t"
      "}\n"
      : "+r"(d[0]),  "+r"(d[1]),  "+r"(d[2]),  "+r"(d[3]),
        "+r"(d[4]),  "+r"(d[5]),  "+r"(d[6]),  "+r"(d[7]),
        "+r"(d[8]),  "+r"(d[9]),  "+r"(d[10]), "+r"(d[11]),
        "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "l"(desc_a), "l"(desc_b), "r"(static_cast<int>(ScaleD)));
#else
  (void)d; (void)desc_a; (void)desc_b;
#endif
}

template <int ScaleD = 1>
__device__ __forceinline__ void wgmma_m64n16k32_s32_s8_ss(
    int32_t (&d)[8], uint64_t desc_a, uint64_t desc_b) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %10, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n16k32.s32.s8.s8 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, "
      "%8, %9, p;\n\t"
      "}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]),
        "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
      : "l"(desc_a), "l"(desc_b), "r"(static_cast<int>(ScaleD)));
#else
  (void)d; (void)desc_a; (void)desc_b;
#endif
}

template <int ScaleD = 1>
__device__ __forceinline__ void wgmma_m64n8k32_s32_s8_ss(
    int32_t (&d)[4], uint64_t desc_a, uint64_t desc_b) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %6, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n8k32.s32.s8.s8 "
      "{%0, %1, %2, %3}, "
      "%4, %5, p;\n\t"
      "}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "l"(desc_a), "l"(desc_b), "r"(static_cast<int>(ScaleD)));
#else
  (void)d; (void)desc_a; (void)desc_b;
#endif
}

}  // namespace vx::arch::hopper

#endif  // defined(__CUDACC__)
