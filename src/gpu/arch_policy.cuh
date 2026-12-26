#pragma once
#ifndef VX_GPU_ARCH_POLICY_CUH_INCLUDED
#define VX_GPU_ARCH_POLICY_CUH_INCLUDED
// src/gpu/arch_policy.cuh
// Compile-time per-architecture hardware traits, architecture family classification, and PTX intrinsic wrappers.
//
// Supported Architecture Tiers:
//   - sm_61  (Pascal: Tesla P40 24GB, GTX 1080 Ti)
//       * No Tensor Cores; GP102/GP104 have 1:64 FP16 throughput (`avoid_fp16_alu = true`).
//       * Uses 4-way INT8 dot-product (`__dp4a` / `dp4a.s32.s32`) + FP32 accumulation and a 48 KB per-CTA shared memory cap.
//   - sm_70  (Volta: Tesla V100 16GB / 32GB — Primary SASS Optimization Target)
//       * 1st-gen Tensor Cores (`mma.sync.aligned.m8n8k4.f32.f16.f16.f32` / SASS `HMMA.884.F32.F32`) + DP4A.
//       * 96 KB shared memory per SM enables shared-memory LUT staging for 2~4 bpw i-quant/K-quant tables.
//       * Sub-partition scheduling & register budgets (<= 168 regs/thread for 3 CTAs = 12 warps/SM, >= 2 MMA warps
//         per SM sub-partition) and SASS-guided C++/PTX patterns (LOP3, PRMT, evict-first `LDG.E.EF`) are tuned here first.
//   - sm_75  (Turing: Tesla T4 16GB, RTX 2080 Ti)
//       * 2nd-gen Tensor Cores (`mma.sync.aligned.m16n8k8` FP16 and `m8n8k16` INT8) + `ldmatrix.sync.aligned.m8n8.x4.shared.b16` (`LDSM`).
//       * 64 KB max shared memory per SM -> <= 32 KB per CTA recommended to maintain >= 2 CTAs/SM occupancy.
//   - sm_80  (Ampere Datacenter GA100: A100 40GB/80GB, CMP 170HX 64GB)
//       * 3rd-gen Tensor Cores (`mma.sync.aligned.m16n8k16` FP16/BF16 and `m16n8k32` INT8) at full datacenter rate.
//       * Hardware asynchronous global-to-shared copy (`cp.async.ca` / `cp.async.cg`, 3-stage pipeline) + 164 KB smem/SM + 40 MB L2.
//   - sm_86  (Ampere GeForce / Workstation GA10x: RTX 3060 ~ 3090, RTX A6000)
//       * Same `m16n8k16` / `m16n8k32` ISA and `cp.async` (2-stage pipeline, 100 KB smem/SM).
//       * Full-rate INT8 Tensor Core (`prefer_imma_over_hmma_f32 = true`) avoids GeForce FP16-with-FP32-accumulate halving.
//   - sm_89  (Ada Lovelace: RTX 4060 ~ 4090, L40S, RTX 6000 Ada)
//       * 4th-gen Tensor Cores adding native FP8 (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`) + 32~72 MB L2 persistence.
//   - sm_90  (Hopper: H100 / H200 / GH200 — PTX Forward-Compatible + Native `sm_90` Support)
//       * 228 KB smem/SM, 3-stage async pipeline, full-rate FP16/BF16/FP8 Tensor Cores, and TMA (`cp.async.bulk`).
//   - sm_120 / sm_120a (Blackwell: RTX 5050 ~ 5090, RTX PRO 6000 Blackwell)
//       * 5th-gen Tensor Cores with native FP4 (`e2m1`) and hardware block-scaled MXFP4 (`ue8m0`) / NVFP4 (`ue4m3`)
//         (`mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale...` enabled under `sm_120a` / `__CUDA_ARCH_FEAT_SM120_ALL`),
//         TMA bulk async copies, 128 KB smem/SM, and PCIe Gen5 streaming.
//
// Note on Current Usage vs Extension Hooks:
//   - Active in production today: `recommended_pull_ctas(sm_count)`, `mma_m16n8k16_f32_f16` (`dense_tc2_16816.cuh`
//     native `sm_80+` decode GEMV), `mma_m16n8k64_mxfp4_ue8m0`, `mma_m16n8k64_nvfp4_ue4m3`, and direct
//     `#if defined(__CUDA_ARCH__)` guards inside `src/kern/*.cuh`.
//   - Extension scaffolding for future per-SM kernel specializations: `ArchTraits` and `ArchFamily` provide compile-time
//     reference traits for contributors adding Turing/Ampere/Ada/Hopper/Blackwell specialized kernels.
// Contributor Guide: Adding or Tuning an Architecture-Specific Kernel Specialization:
//   1. Compile-Time Device Dispatch (`ArchFamily` & `ArchTraits`):
//      Inside a `__device__` or `__global__` kernel, query `constexpr auto traits = vx::gpu::device_arch_traits();`
//      or `constexpr auto fam = vx::gpu::device_arch_family();` (or branch on `__CUDA_ARCH__`) to select the optimal
//      MMA instruction wrapper below (`cp_async_*`, `ldmatrix_*`, `mma_m16n8k16_f32_f16`, `mma_m16n8k64_nvfp4_ue4m3`, etc.)
//      and adjust shared-memory staging size (`traits.recommended_cta_smem_bytes`).
//   2. Host-Side Registry & Compatibility Matching (`kern::CardMatch`):
//      In `src/kern/registry.h`, each kernel `Entry` declares a `kern::CardMatch{cc_major, cc_minor, vram_min, vram_max, min_cc}`.
//      - Generic fallback or cross-arch entries set `cc_major = 7, cc_minor = 0` (matches all `cc_major >= 6`).
//      - Capability-floor entries set `cc_major = -1, cc_minor = -1, min_cc = 80` (matches all `sm_80+` GPUs).
//      - Architecture-specialized entries set exact `cc_major` / `cc_minor` (e.g., `{8, 9}` for Ada FP8 or `{12, 0}`
//        for Blackwell NVFP4) and register their measured `kern::Cost` and `kern::Verdict` reference check result.
//   3. Verification (`--kcheck` & Reference Gate):
//      Every new or tuned specialization must pass `--kcheck` on the target GPU and meet the 28-segment evaluation reference gate
//      (`mean TF KL <= 0.001` + greedy match on the 4 check prompts for `Precision::Exact`, or be explicitly graded
//      under `Precision::Lossy`).

#include <cstdint>
#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace vx::gpu {

// High-level GPU architecture family identifier for compile-time and host-side dispatch.
enum class ArchFamily : int {
  Pascal = 610,              // sm_61 (GP102/GP104: Tesla P40, GTX 1080 Ti)
  Volta = 700,               // sm_70 (GV100: Tesla V100 16GB/32GB)
  Turing = 750,              // sm_75 (TU102/TU104: Tesla T4, RTX 2080 Ti)
  AmpereDatacenter = 800,    // sm_80 (GA100: A100, CMP 170HX)
  AmpereConsumer = 860,      // sm_86 (GA102/GA104/GA106: RTX 3060 ~ 3090, RTX A6000)
  Ada = 890,                 // sm_89 (AD102/AD103/AD104: RTX 4060 ~ 4090, L40S)
  Hopper = 900,              // sm_90 / sm_90a (GH100: H100, H200)
  BlackwellDatacenter = 1000,// sm_100 (GB100/GB200: B100, B200)
  BlackwellConsumer = 1200   // sm_120 / sm_120a (GB202/GB203/GB205/GB206/GB207: RTX 5050 ~ 5090, PRO 6000)
};

#if defined(__CUDACC__)
#define VX_ARCH_POLICY_HD __host__ __device__
#else
#define VX_ARCH_POLICY_HD
#endif

VX_ARCH_POLICY_HD constexpr ArchFamily arch_family_for(int cc_code) {
  if (cc_code >= 1200) return ArchFamily::BlackwellConsumer;
  if (cc_code >= 1000) return ArchFamily::BlackwellDatacenter;
  if (cc_code >= 900) return ArchFamily::Hopper;
  if (cc_code >= 890) return ArchFamily::Ada;
  if (cc_code >= 860) return ArchFamily::AmpereConsumer;
  if (cc_code >= 800) return ArchFamily::AmpereDatacenter;
  if (cc_code >= 750) return ArchFamily::Turing;
  if (cc_code >= 700) return ArchFamily::Volta;
  return ArchFamily::Pascal;
}

#if defined(__CUDACC__)
__device__ __forceinline__ constexpr ArchFamily device_arch_family() {
#if defined(__CUDA_ARCH__)
  return arch_family_for(__CUDA_ARCH__);
#else
  return ArchFamily::Volta;
#endif
}
#endif

struct ArchTraits {
  int arch;                        // __CUDA_ARCH__ (e.g. 610, 700, 750, 800, 860, 890, 1200)
  int sm_max_smem_bytes;           // Total shared memory per SM
  int recommended_cta_smem_bytes;  // Recommended max smem per CTA for >= 2 CTAs/SM occupancy
  int cp_async_stages;             // 0 = LDG->STS, 2 = 2-stage cp.async, 3 = 3-stage cp.async (GA100/Blackwell)
  bool avoid_fp16_alu;             // true on sm_61 (P40 1:64 FP16 rate)
  bool has_dp4a;                   // __dp4a (sm_61+)
  bool has_cp_async;               // cp.async.ca / cg.shared.global (sm_80+)
  bool has_ldmatrix;               // ldmatrix.sync.aligned (sm_75+)
  bool has_hmma_884;               // Volta mma.sync.aligned.m8n8k4.f32.f16.f16.f32 (sm_70)
  bool has_hmma_16816;             // Ampere+ mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (sm_80+)
  bool has_imma_8816;              // Turing mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 (sm_75)
  bool has_imma_16832;             // Ampere+ mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (sm_80+)
  bool prefer_imma_over_hmma_f32;  // true on GeForce sm_86/sm_89/sm_120 where INT8 TC runs at full rate without FP16-FP32 nerf
  bool has_fp8_e4m3;               // Ada sm_89+ / Blackwell sm_120+ hardware e4m3 conversion & mma.m16n8k32.f32.e4m3.e4m3.f32
  bool has_tma_bulk;               // Blackwell sm_120+ cp.async.bulk
  bool has_block_scale_fp4;        // Blackwell sm_120+ 5th-gen block-scaled FP4/FP8 Tensor Core
  int cc;                          // Compute capability major*10 + minor (e.g. 61, 70, 75, 80, 86, 89, 90, 100, 120)
  int mma_k_fp16;                  // Native FP16 Tensor Core MMA K dimension (0 on sm_61, 4 on sm_70, 8 on sm_75, 16 on sm_80+)
};

VX_ARCH_POLICY_HD constexpr ArchTraits arch_traits_for(int cc_code) {
  const int cc = cc_code / 10;
  if (cc_code >= 1200) {
    // Blackwell GeForce / Workstation (sm_120 / sm_120a: RTX 5050 ~ 5090, RTX PRO 6000 Blackwell): 99KB opt-in smem/SM
    return {cc_code, 101376, 49152, 3, false, true, true, true, false, true, false, true, true, true, true, true, cc, 16};
  } else if (cc_code >= 1000) {
    // Blackwell Datacenter (sm_100: B100 / B200 / GB200): 228KB smem/SM, full datacenter FP16/BF16/FP8/FP4 TC + TMA
    return {cc_code, 233472, 114688, 3, false, true, true, true, false, true, false, true, false, true, true, true, cc, 16};
  } else if (cc_code >= 900) {
    // Hopper Datacenter (sm_90 / sm_90a: H100 / H200 / GH200): 228KB smem/SM, full datacenter FP16/BF16/FP8 TC + TMA
    return {cc_code, 233472, 114688, 3, false, true, true, true, false, true, false, true, false, true, true, false, cc, 16};
  } else if (cc_code >= 890) {
    // Ada Lovelace (sm_89: RTX 4060 ~ 4090, L40S, RTX 6000 Ada): 100KB smem/SM, 2-stage cp.async, FP8 e4m3 + INT8/FP16 TC
    return {cc_code, 102400, 49152, 2, false, true, true, true, false, true, false, true, true, true, false, false, cc, 16};
  } else if (cc_code == 870) {
    // Ampere Jetson Orin (sm_87: GA10B AGX Orin): 164KB smem/SM, 3-stage cp.async, full-rate INT8/FP16 TC
    return {cc_code, 167936, 81920, 3, false, true, true, true, false, true, false, true, true, false, false, false, cc, 16};
  } else if (cc_code >= 860) {
    // Ampere Consumer / Workstation (sm_86: RTX 3060 ~ 3090, RTX A6000): 100KB smem/SM, 2-stage cp.async, full-rate INT8 TC
    return {cc_code, 102400, 49152, 2, false, true, true, true, false, true, false, true, true, false, false, false, cc, 16};
  } else if (cc_code >= 800) {
    // Ampere Datacenter (sm_80: A100 40GB/80GB, CMP 170HX 64GB): 164KB smem/SM, 3-stage cp.async, full-rate FP16/BF16/INT8 TC
    return {cc_code, 167936, 81920, 3, false, true, true, true, false, true, false, true, false, false, false, false, cc, 16};
  } else if (cc_code >= 750) {
    // Turing (sm_75: Tesla T4 16GB, RTX 2080 Ti): 64KB smem/SM (<=32KB CTA for >=2 CTAs/SM), ldmatrix (LDSM) + m16n8k8/m8n8k16 TC
    return {cc_code, 65536, 32768, 0, false, true, false, true, false, false, true, false, true, false, false, false, cc, 8};
  } else if (cc_code >= 700) {
    // Volta (sm_70: Tesla V100 16GB/32GB): 96KB smem/SM, m8n8k4 FP16 Tensor Core (HMMA.884) + DP4A
    return {cc_code, 98304, 49152, 0, false, true, false, false, true, false, false, false, false, false, false, false, cc, 4};
  } else {
    // Pascal (sm_61: Tesla P40 24GB, GTX 1080 Ti): 96KB smem/SM (48KB/CTA cap), DP4A + FP32 (avoid 1:64 FP16 ALU)
    return {cc_code, 98304, 32768, 0, true, true, false, false, false, false, false, false, false, false, false, false, cc, 0};
  }
}

#if defined(__CUDACC__)
__device__ __forceinline__ constexpr ArchTraits device_arch_traits() {
#if defined(__CUDA_ARCH__)
  return arch_traits_for(__CUDA_ARCH__);
#else
  return arch_traits_for(700);
#endif
}
#endif

// Recommended CTA count for asynchronous PCIe DMA pull kernel (k_pull), scaled to device SM count
// so small GPUs do not starve main-stream HBM kernels on non-tier RAM-only S3.
inline constexpr int recommended_pull_ctas(int sm_count) {
  return sm_count <= 0 ? 8 : (sm_count / 8 < 2 ? 2 : (sm_count / 8 > 8 ? 8 : sm_count / 8));
}

// Architecture-aware variant for PCIe Gen5 Blackwell (sm_120a RTX 5090/PRO 6000: 170-188 SMs, 50-64 GB/s)
// and DGX Spark GB10 (sm_121a UMA: 48 SMs, 227 GB/s LPDDR5X).
inline constexpr int recommended_pull_ctas_for_cc(int sm_count, int cc) {
  if (cc == 121) return sm_count >= 32 ? 8 : 4;
  if (cc == 120) {
    if (sm_count >= 128) return 16;  // RTX 5090 (170 SMs) / RTX PRO 6000 (188 SMs) over PCIe Gen5
    if (sm_count >= 64) return 12;   // RTX 5070 Ti (70 SMs) / RTX 5080 (84 SMs)
    return 6;                        // RTX 5060 / 5060 Ti / 5070
  }
  return recommended_pull_ctas(sm_count);
}

#if defined(__CUDACC__)

inline ArchTraits device_arch_traits(int dev) {
  if (dev < 0) {
    dev = 0;
    (void)cudaGetDevice(&dev);
  }
  int maj = 7, minr = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj <= 0) maj = 7;
  if (cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess || minr < 0) minr = 0;
  return arch_traits_for(maj * 100 + minr * 10);
}

// Asynchronous 16-byte global -> shared copy bypassing L1 (sm_80+)
__device__ __forceinline__ void cp_async_cg_16B(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_addr), "l"(gmem_src));
#else
  *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

// Predicated 16-byte global -> shared copy bypassing L1, zero-filling smem when !pred (sm_80+)
__device__ __forceinline__ void cp_async_cg_16B_pred(void* smem_dst, const void* gmem_src, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  const int src_sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst_addr), "l"(gmem_src), "r"(src_sz));
#else
  *reinterpret_cast<uint4*>(smem_dst) = pred ? *reinterpret_cast<const uint4*>(gmem_src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

// Asynchronous 16-byte global -> shared copy cached in L1 (sm_80+)
__device__ __forceinline__ void cp_async_ca_16B(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst_addr), "l"(gmem_src));
#else
  *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

// Predicated 16-byte global -> shared copy cached in L1, zero-filling smem when !pred (sm_80+)
__device__ __forceinline__ void cp_async_ca_16B_pred(void* smem_dst, const void* gmem_src, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  const int src_sz = pred ? 16 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst_addr), "l"(gmem_src), "r"(src_sz));
#else
  *reinterpret_cast<uint4*>(smem_dst) = pred ? *reinterpret_cast<const uint4*>(gmem_src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

// Asynchronous 4-byte global -> shared copy cached in L1 (sm_80+)
__device__ __forceinline__ void cp_async_ca_4B(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst_addr), "l"(gmem_src));
#else
  *reinterpret_cast<uint32_t*>(smem_dst) = *reinterpret_cast<const uint32_t*>(gmem_src);
#endif
}

// Predicated 4-byte global -> shared copy cached in L1, zero-filling smem when !pred (sm_80+)
__device__ __forceinline__ void cp_async_ca_4B_pred(void* smem_dst, const void* gmem_src, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  const int src_sz = pred ? 4 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst_addr), "l"(gmem_src), "r"(src_sz));
#else
  *reinterpret_cast<uint32_t*>(smem_dst) = pred ? *reinterpret_cast<const uint32_t*>(gmem_src) : 0u;
#endif
}

// Predicated 8-byte global -> shared copy cached in L1, zero-filling smem when !pred (sm_80+)
__device__ __forceinline__ void cp_async_ca_8B_pred(void* smem_dst, const void* gmem_src, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  const int src_sz = pred ? 8 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(dst_addr), "l"(gmem_src), "r"(src_sz));
#else
  *reinterpret_cast<uint2*>(smem_dst) = pred ? *reinterpret_cast<const uint2*>(gmem_src) : make_uint2(0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int KeepStages>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(KeepStages) : "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
#endif
}

// Native shared-memory matrix loads ldmatrix.sync.aligned.m8n8.{x2,x4}[.trans].shared.b16 (sm_75+)
__device__ __forceinline__ void ldmatrix_m8n8_x2_b16(uint32_t (&r)[2], const void* smem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_src));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(addr));
#else
  (void)r;
  (void)smem_src;
#endif
}

__device__ __forceinline__ void ldmatrix_m8n8_x2_trans_b16(uint32_t (&r)[2], const void* smem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_src));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(addr));
#else
  (void)r;
  (void)smem_src;
#endif
}

__device__ __forceinline__ void ldmatrix_m8n8_x4_b16(uint32_t (&r)[4], const void* smem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_src));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
#else
  (void)r;
  (void)smem_src;
#endif
}

__device__ __forceinline__ void ldmatrix_m8n8_x4_trans_b16(uint32_t (&r)[4], const void* smem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_src));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
#else
  (void)r;
  (void)smem_src;
#endif
}

// Full-rate Ampere / Ada / Blackwell INT8 Tensor Core mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (sm_80+),
// plus Turing sm_75 native 4x mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 (bit-identical register/lane layout).
__device__ __forceinline__ void mma_m16n8k32_s32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    int32_t a0, int32_t a1, int32_t a2, int32_t a3,
    int32_t b0, int32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile(
      "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%4}, {%8}, {%0, %1};\n"
      "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%2, %3}, {%5}, {%8}, {%2, %3};\n"
      "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%6}, {%9}, {%0, %1};\n"
      "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%2, %3}, {%7}, {%9}, {%2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

// Full-rate Ampere / Ada / Blackwell mixed-sign UINT8 x INT8 Tensor Core (ideal for FITQ-128 unsigned codes x s8 acts),
// plus Turing sm_75 native 4x mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 (bit-identical register/lane layout).
__device__ __forceinline__ void mma_m16n8k32_s32_u8_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    int32_t b0, int32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile(
      "mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0, %1}, {%4}, {%8}, {%0, %1};\n"
      "mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%2, %3}, {%5}, {%8}, {%2, %3};\n"
      "mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0, %1}, {%6}, {%9}, {%0, %1};\n"
      "mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%2, %3}, {%7}, {%9}, {%2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

// Full-rate Ampere / Ada / Blackwell INT4 Tensor Core (m16n8k64.s4.s4),
// plus Turing sm_75 native 4x mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 (IMMA.8832: 4x FP16 TOPS!).
__device__ __forceinline__ void mma_m16n8k64_s32_s4(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile(
      "mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 {%0, %1}, {%4}, {%8}, {%0, %1};\n"
      "mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 {%2, %3}, {%5}, {%8}, {%2, %3};\n"
      "mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 {%0, %1}, {%6}, {%9}, {%0, %1};\n"
      "mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 {%2, %3}, {%7}, {%9}, {%2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

// Mixed-sign INT4 Tensor Core: signed A (s4) x unsigned B (u4) -> s32 (TuringQ bit-sliced W4 x A8_lo).
__device__ __forceinline__ void mma_m16n8k64_s32_s4_u4(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile(
      "mma.sync.aligned.m8n8k32.row.col.s32.s4.u4.s32 {%0, %1}, {%4}, {%8}, {%0, %1};\n"
      "mma.sync.aligned.m8n8k32.row.col.s32.s4.u4.s32 {%2, %3}, {%5}, {%8}, {%2, %3};\n"
      "mma.sync.aligned.m8n8k32.row.col.s32.s4.u4.s32 {%0, %1}, {%6}, {%9}, {%0, %1};\n"
      "mma.sync.aligned.m8n8k32.row.col.s32.s4.u4.s32 {%2, %3}, {%7}, {%9}, {%2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

// Mixed-sign INT4 Tensor Core: unsigned A (u4) x signed B (s4) -> s32.
__device__ __forceinline__ void mma_m16n8k64_s32_u4_s4(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile(
      "mma.sync.aligned.m8n8k32.row.col.s32.u4.s4.s32 {%0, %1}, {%4}, {%8}, {%0, %1};\n"
      "mma.sync.aligned.m8n8k32.row.col.s32.u4.s4.s32 {%2, %3}, {%5}, {%8}, {%2, %3};\n"
      "mma.sync.aligned.m8n8k32.row.col.s32.u4.s4.s32 {%0, %1}, {%6}, {%9}, {%0, %1};\n"
      "mma.sync.aligned.m8n8k32.row.col.s32.u4.s4.s32 {%2, %3}, {%7}, {%9}, {%2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

// Native Ampere / Ada / Hopper / Blackwell BF16 Tensor Core mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (sm_80+)
__device__ __forceinline__ void mma_m16n8k16_f32_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

// Native Ampere / Ada / Hopper / Blackwell FP16 Tensor Core mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (sm_80+),
// plus Turing sm_75 native 2x mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 (identical lane/fragment layout).
// PTX ISA 9.7.13.4.8 lane mapping (lane = 0..31, groupID = lane >> 2, t4 = lane & 3):
//   A (16x16 row-major f16): a0 = (row groupID, cols 2*t4..+1), a1 = (row groupID+8, cols 2*t4..+1),
//                            a2 = (row groupID, cols 2*t4+8..+9), a3 = (row groupID+8, cols 2*t4+8..+9)
//   B (16x8 col-major f16):  b0 = (col groupID, rows 2*t4..+1), b1 = (col groupID, rows 2*t4+8..+9)
//   D (16x8 row-major f32):  d0 = (groupID, 2*t4), d1 = (groupID, 2*t4+1),
//                            d2 = (groupID+8, 2*t4), d3 = (groupID+8, 2*t4+1)
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%7, %8}, {%9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(b0), "r"(a2), "r"(a3), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

// Full-rate GeForce Ampere / Ada / Blackwell FP16->FP16 Tensor Core `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16`,
// plus Turing sm_75 native 2x `mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16` (2x faster than FP32-acc on TU102/TU104!).
// `d0` packs (row g, cols 2*t4..+1), `d1` packs (row g+8, cols 2*t4..+1) as `__half2`.
__device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
      "{%0, %1}, {%2, %3}, {%4}, {%0, %1};\n"
      "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
      "{%0, %1}, {%5, %6}, {%7}, {%0, %1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(b0), "r"(a2), "r"(a3), "r"(b1));
#else
  (void)d0; (void)d1;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

// Native Ada / Blackwell FP8 (e4m3) Tensor Core mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 (sm_89+)
__device__ __forceinline__ void mma_m16n8k32_f32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

// Full-rate GeForce Ada (sm_89) FP8 (e4m3) -> FP16 Tensor Core `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16`
// (2x faster than FP32-accum on consumer GeForce RTX 40xx: 660.6 vs 330.3 TFLOPS on RTX 4090!).
// `d0` packs (row g, cols 2*t4..+1), `d1` packs (row g+8, cols 2*t4..+1) as `__half2`.
__device__ __forceinline__ void mma_m16n8k32_f16_e4m3(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

// Blackwell architecture-accelerated FP4 feature guards (sm_100a, sm_120a, sm_121a):
// - VX_ARCH_HAS_HW_FP4_CVT: hardware cvt.rn.f16x2.e2m1x2 & cvt.rn.satfinite.e2m1x2.f32 on sm_100a, sm_120a, sm_121a.
// - VX_ARCH_HAS_MMA_SM120_FP4: warp-level mma.sync...kind::f8f6f4 / kind::mxf4nvf4.block_scale on sm_120a & sm_121a.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && ( \
    defined(__CUDA_ARCH_FEAT_SM100_ALL) || \
    defined(__CUDA_ARCH_FEAT_SM120_ALL) || \
    defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && ( \
      (__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1000 && __CUDA_ARCH_FAMILY_SPECIFIC__ < 1100) || \
      (__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200 && __CUDA_ARCH_FAMILY_SPECIFIC__ < 1300))))
#define VX_ARCH_HAS_HW_FP4_CVT 1
#else
#define VX_ARCH_HAS_HW_FP4_CVT 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && ( \
    defined(__CUDA_ARCH_FEAT_SM120_ALL) || \
    defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200 && __CUDA_ARCH_FAMILY_SPECIFIC__ < 1300))
#define VX_ARCH_HAS_MMA_SM120_FP4 1
#else
#define VX_ARCH_HAS_MMA_SM120_FP4 0
#endif

// Exact 2x FP4 (e2m1x2) -> packed __half2 (uint32_t: low half = nibble 0, high half = nibble 1).
// - sm_100a / sm_120a / sm_121a: 1-cycle native PTX `cvt.rn.f16x2.e2m1x2`.
// - Ada sm_89+: 5-instruction HW `PRMT` (E2M1 -> exact E4M3 LUT) + 1-cycle `cvt.rn.f16x2.e4m3x2` (0 ULP, 4.5x faster!).
// - Older GPUs: exact IEEE-754 bit math.
__device__ __forceinline__ uint32_t cvt_e2m1x2_to_f16x2_u32(uint8_t packed_e2m1x2) {
#if VX_ARCH_HAS_HW_FP4_CVT
  uint32_t out;
  const uint16_t tmp = static_cast<uint16_t>(packed_e2m1x2);
  asm("{ .reg .b8 __vx_fp4, __vx_z;\n"
      "  mov.b16 {__vx_fp4, __vx_z}, %1;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, __vx_fp4; }\n"
      : "=r"(out)
      : "h"(tmp));
  return out;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  // All 16 E2M1 values map bit-exactly to E4M3: mag 0..7 -> {0x00,0x30,0x38,0x3C,0x40,0x44,0x48,0x4C}, sign -> 0x80.
  const uint32_t q = static_cast<uint32_t>(packed_e2m1x2);
  const uint32_t mag = __byte_perm(0x3C383000u, 0x4C484440u, q & 0x77u);
  const uint32_t sgn = ((q & 0x08u) << 4) | ((q & 0x80u) << 8);
  const uint16_t e4m3x2 = static_cast<uint16_t>(mag | sgn);
  uint32_t out;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(out) : "h"(e4m3x2));
  return out;
#else
  const uint32_t n0 = packed_e2m1x2 & 0xfu;
  const uint32_t n1 = (packed_e2m1x2 >> 4) & 0xfu;
  const uint32_t m0 = n0 & 7u, m1 = n1 & 7u;
  const uint32_t h0 = ((n0 & 8u) << 12) | (m0 == 0u ? 0u : (m0 == 1u ? 0x3800u : (0x3800u + (m0 << 9))));
  const uint32_t h1 = ((n1 & 8u) << 12) | (m1 == 0u ? 0u : (m1 == 1u ? 0x3800u : (0x3800u + (m1 << 9))));
  return h0 | (h1 << 16);
#endif
}

// Exact 4x FP4 (packed in uint16_t) -> 2x packed __half2 (6.3x fewer ALU ops on Ada sm_89 via single 4-way PRMT!).
__device__ __forceinline__ void cvt_e2m1x4_to_f16x4_u32x2(uint16_t packed_e2m1x4,
                                                           uint32_t& out_lo, uint32_t& out_hi) {
#if !VX_ARCH_HAS_HW_FP4_CVT && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const uint32_t q = static_cast<uint32_t>(packed_e2m1x4);
  const uint32_t mag = __byte_perm(0x3C383000u, 0x4C484440u, q & 0x7777u);
  const uint32_t sgn = ((q & 0x0008u) << 4) | ((q & 0x0080u) << 8) |
                       ((q & 0x0800u) << 12) | ((q & 0x8000u) << 16);
  const uint32_t e4m3x4 = mag | sgn;
  const uint16_t lo16 = static_cast<uint16_t>(e4m3x4 & 0xFFFFu);
  const uint16_t hi16 = static_cast<uint16_t>(e4m3x4 >> 16);
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(out_lo) : "h"(lo16));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(out_hi) : "h"(hi16));
#else
  out_lo = cvt_e2m1x2_to_f16x2_u32(static_cast<uint8_t>(packed_e2m1x4 & 0xFFu));
  out_hi = cvt_e2m1x2_to_f16x2_u32(static_cast<uint8_t>(packed_e2m1x4 >> 8));
#endif
}

// Native Blackwell 5th-gen FP4 (e2m1 x e2m1) Tensor Core mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e2m1.e2m1.f32 (sm_120a/121a)
__device__ __forceinline__ void mma_m16n8k32_f32_e2m1(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e2m1.e2m1.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
#endif
}

// Native Blackwell 5th-gen Block-Scaled MXFP4 Tensor Core mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 (sm_120a/121a)
__device__ __forceinline__ void mma_m16n8k64_mxfp4_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  constexpr uint16_t kId = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
      "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "h"(kId), "h"(kId), "r"(sfb), "h"(kId), "h"(kId));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

// Native Blackwell 5th-gen Block-Scaled NVFP4 Tensor Core mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 (sm_120a/121a)
__device__ __forceinline__ void mma_m16n8k64_nvfp4_ue4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  constexpr uint16_t kId = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
      "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "h"(kId), "h"(kId), "r"(sfb), "h"(kId), "h"(kId));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

// Native Blackwell 5th-gen FULL-RATE FP8 Tensor Core (`mxf8f6f4.block_scale.scale_vec::1X`, avoids GeForce sm_120 plain-FP8 FP32-accum halving!).
// `KS` in 0..3 selects byte `KS` of the packed 4x UE8M0 registers `sfa` and `sfb`.
template <int KS = 0>
__device__ __forceinline__ void mma_m16n8k32_mxfp8_ue8m0_sel(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  constexpr uint16_t kBid = static_cast<uint16_t>(KS);
  constexpr uint16_t kTid = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
      "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  (void)sfa; (void)sfb;
  mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ void mma_m16n8k32_mxfp8_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
  mma_m16n8k32_mxfp8_ue8m0_sel<0>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
}

// Hardware 2x FP32 -> packed FP8 E4M3x2 (`lo` -> low byte [7:0], `hi` -> high byte [15:8]; 1-cycle HW PTX on sm_89+).
__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2_u16(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint16_t out16 = 0u;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n"
      : "=h"(out16)
      : "f"(lo), "f"(hi));
  return out16;
#else
  auto q_e4m3 = [](float v) -> uint8_t {
    if (isnan(v)) return 0u;
    const uint8_t sign = (v < 0.0f) ? 0x80u : 0u;
    float a = fabsf(v);
    if (a >= 448.0f) return sign | 0x7Eu;
    if (a < 0.0009765625f) return sign;
    const uint32_t bits = __float_as_uint(a);
    const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    if (exp < -6) {
      const int mant = __float2int_rn(a * 512.0f);
      return sign | static_cast<uint8_t>(min(7, max(0, mant)));
    }
    const int e4 = exp + 7;
    const uint32_t mant23 = bits & 0x7FFFFFu;
    const uint32_t r = mant23 + 0x7FFFFu + ((mant23 >> 20) & 1u);
    int e_out = e4;
    int mant = static_cast<int>((r >> 20) & 7u);
    if (r & 0x800000u) {
      mant = 0;
      ++e_out;
    }
    if (e_out > 15 || (e_out == 15 && mant >= 7)) return sign | 0x7Eu;
    return sign | static_cast<uint8_t>((e_out << 3) | mant);
  };
  return static_cast<uint16_t>(q_e4m3(lo)) | (static_cast<uint16_t>(q_e4m3(hi)) << 8);
#endif
}

// Native Blackwell 2x FP32 -> packed FP4 E2M1x2 (`lo` -> low nibble, `hi` -> high nibble; 1-cycle HW PTX on sm_100a/sm_120a).
__device__ __forceinline__ uint8_t cvt_f32x2_to_e2m1x2_u8(float lo, float hi) {
#if VX_ARCH_HAS_HW_FP4_CVT
  uint16_t out16 = 0u;
  asm("{ .reg .b8 __vx_p;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 __vx_p, %2, %1;\n"
      "  mov.b16 %0, {__vx_p, __vx_p}; }\n"
      : "=h"(out16)
      : "f"(lo), "f"(hi));
  return static_cast<uint8_t>(out16 & 0xFFu);
#else
  auto q1 = [](float v) -> uint8_t {
    if (isnan(v)) return 0u;
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint8_t mag = 0u;
    if (a <= 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a <= 2.50f) mag = 4u;
    else if (a < 3.50f) mag = 5u;
    else if (a <= 5.00f) mag = 6u;
    else mag = 7u;
    return sign | mag;
  };
  return static_cast<uint8_t>(q1(lo) | (q1(hi) << 4));
#endif
}

// Branch-free 2x signed E4M3 (packed in `uint16_t`) -> packed `__half2` (`uint32_t`), 1-cycle HW PTX on sm_89+.
__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2_u32(uint16_t raw_pair) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint32_t out;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(out) : "h"(raw_pair));
  return out;
#else
  auto dec = [](uint8_t b) -> float {
    const float s = (b & 0x80u) ? -1.0f : 1.0f;
    const uint8_t u = b & 0x7Fu;
    if (u == 0x7Fu) return 0.0f;
    const int exp = (u >> 3) & 0xF;
    const int mant = u & 7;
    if (exp == 0) return s * static_cast<float>(mant) * (1.0f / 512.0f);
    return s * ldexpf(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
  };
  const __half2 h2 = __floats2half2_rn(dec(static_cast<uint8_t>(raw_pair & 0xFFu)),
                                       dec(static_cast<uint8_t>(raw_pair >> 8)));
  return *reinterpret_cast<const uint32_t*>(&h2);
#endif
}

// Branch-free 2x UE4M3 (packed in `uint16_t`) -> packed `__half2` (`uint32_t`), mapping 0x7F NaN cleanly to 0.0.
__device__ __forceinline__ uint32_t cvt_ue4m3x2_to_f16x2_u32(uint16_t raw_pair) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint32_t out;
  const uint16_t masked = static_cast<uint16_t>(raw_pair & 0x7F7Fu);
  const uint32_t zero = 0u;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n"
      "max.f16x2 %0, %0, %2;\n"
      : "=r"(out)
      : "h"(masked), "r"(zero));
  return out;
#else
  const uint8_t b0 = static_cast<uint8_t>(raw_pair & 0x7Fu);
  const uint8_t b1 = static_cast<uint8_t>((raw_pair >> 8) & 0x7Fu);
  auto dec = [](uint8_t u) -> float {
    if (u == 0x7Fu) return 0.0f;
    const int exp = (u >> 3) & 0xF;
    const int mant = u & 7;
    if (exp == 0) return static_cast<float>(mant) * (1.0f / 512.0f);
    return ldexpf(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
  };
  const __half2 h2 = __floats2half2_rn(dec(b0), dec(b1));
  return *reinterpret_cast<const uint32_t*>(&h2);
#endif
}

// Streaming read-only loads (`ld.global.nc.L1::no_allocate` on sm_80+) for read-once weight streaming without L1 activation eviction.
__device__ __forceinline__ uint8_t ld_nc_noalloc_u8(const uint8_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t v;
  asm("ld.global.nc.L1::no_allocate.u8 %0, [%1];" : "=r"(v) : "l"(p));
  return static_cast<uint8_t>(v);
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint16_t ld_nc_noalloc_u16(const uint16_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint16_t v;
  asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint32_t ld_nc_noalloc_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t v;
  asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint2 ld_nc_noalloc_u2(const uint2* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint2 v;
  asm("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint4 ld_nc_noalloc_u4(const uint4* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ void prefetch_global_l2(const void* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
#else
  (void)p;
#endif
}

// Runtime verification that the actually compiled cubin/PTX for the active GPU includes
// Blackwell architecture-accelerated block-scaled MMA (`VX_ARCH_HAS_MMA_SM120_FP4 == 1`, i.e. sm_120a/sm_121a).
// Uses pure-host `cudaFuncGetAttributes` on static shared-memory size (0 allocations/launches -> 100% CUDA Graph safe).
static __global__ void k_probe_compiled_sm120a_fp4(int* out) {
#if VX_ARCH_HAS_MMA_SM120_FP4
  __shared__ int s_sm120a_fp4_marker[4];
  const unsigned idx = threadIdx.x & 3u;
  s_sm120a_fp4_marker[idx] = out ? out[idx] : 1;
  __syncthreads();
  if (out) *out = s_sm120a_fp4_marker[(idx + 1u) & 3u];
#else
  if (out) *out = 0;
#endif
}

static inline bool compiled_binary_has_sm120a_fp4(cudaStream_t /*stream*/ = nullptr) {
  static int8_t cached[64] = {};  // 0=unprobed, 1=supported, -1=unsupported
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
  if (dev < 64 && cached[dev] != 0) return cached[dev] > 0;
  int maj = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj < 12) {
    if (dev < 64) cached[dev] = -1;
    return false;
  }
  cudaFuncAttributes attr{};
  const bool ok =
      (cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(k_probe_compiled_sm120a_fp4)) == cudaSuccess) &&
      (attr.sharedSizeBytes >= sizeof(int) * 4);
  if (!ok) (void)cudaGetLastError();
  if (dev < 64) cached[dev] = ok ? 1 : -1;
  return ok;
}

#endif  // defined(__CUDACC__)

}  // namespace vx::gpu
#endif  // VX_GPU_ARCH_POLICY_CUH_INCLUDED
