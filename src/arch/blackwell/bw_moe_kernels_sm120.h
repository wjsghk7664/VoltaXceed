#pragma once
// src/arch/blackwell/bw_moe_kernels_sm120.h
// Lightweight host-callable dispatch declarations for BlackwellXceed sm_120a/121a MoE kernels.
// All heavy __global__ template instantiations live in bw_moe_kernels_sm120.cu (compiled ONLY for sm_120a/121a).

#include <cuda_runtime.h>
#include <cstdint>

#include "kern/hc3_expert.cuh"
#include "kern/pf_gemm.cuh"

namespace vx::arch::blackwell {

// Returns true when active GPU is Blackwell sm_120a / sm_121a and VX_BW_FP4_HC3 != 0.
bool bw_hc3_fp4_active();

// Returns true when `type` is natively supported by Blackwell hc3 grouped decode (NVFP4/MXFP4/VX_NVFP4 or VTQ_T2..T5).
inline bool bw_hc3_is_native_type(int type) {
  return type == 39 /* MXFP4 */ || type == 40 /* GGML_NVFP4 */ || type == 54 /* NVFP4 */ ||
         (type >= 64 && type <= 69 /* VTQ_T2..T5 */);
}

// Invalidate per-device cached quantized activation buffer (call whenever raw_x / MoE tile buffers change).
void bw_fp4_invalidate_cache_dev(int dev);

// 5th-Gen Block-Scaled FP4 (GGML_NVFP4=40, MXFP4=39, VX_NVFP4=54) & MXFP8 (70) prefill GEMM dispatcher.
bool bw_try_launch_pf_ggml(int type, bool hilo, bool l4,
                           const vx::kern::PfGemmArgs& a, dim3 grid, cudaStream_t s, int cc, bool is_t64);

// Full-Rate MXFP8 VTQ 1.0 (VTQ_T2..T5, ids 64..69) prefill GEMM dispatcher.
bool bw_try_launch_pf_vtq(int vtype, bool hilo,
                          const vx::kern::PfGemmArgs& a, dim3 grid, cudaStream_t s, int cc, bool is_t64);

// Standalone gpu-kcheck T64 MoE prefill verification entry point.
bool bw_try_launch_pf_kcheck_t64(uint32_t type, const vx::kern::PfGemmArgs& a, dim3 grid, cudaStream_t s, int cc);

// 1-Cycle cvt.rn.f16x2.e2m1x2 grouped FP4 MoE decode/SpecTree (M=1..32) full Gate+Up+SwiGLU + Down.
bool bw_try_launch_hc3_fp4_decode(
    int gu_type, int down_type,
    const vx::kern::hc3::Groups* G,
    const float* x, const vx::kern::Dims& d,
    int64_t slab, int64_t down_row,
    float* hbuf, float* dbuf, int cells,
    cudaStream_t s, int cc, float swiglu_limit = 0.0f);

// 1-Cycle cvt.rn.f16x2.e2m1x2 grouped FP4 MoE decode/SpecTree Gate+Up+SwiGLU only (to hbuf).
bool bw_try_launch_hc3_fp4_gu(
    int gu_type,
    const vx::kern::hc3::Groups* G,
    const float* x, const vx::kern::Dims& d,
    int64_t slab, float* hbuf, int cells,
    cudaStream_t s, int cc, float swiglu_limit = 0.0f);

}  // namespace vx::arch::blackwell
