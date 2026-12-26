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

// Bind/protect pre-budgeted S4 prefill workspace (`ext_q8_ws`) for zero-cudaMalloc Blackwell MXFP8 dense prefill.
void bw_mxfp8_bind_ext_ws(int dev, void* base, size_t bytes);
void bw_mxfp8_set_ext_protected(int dev, bool protect);
void bw_mxfp8_invalidate_x(int dev);
void bw_mxfp8_clear_x_if_aliased(int dev, const void* y_dst);

// 5th-Gen Block-Scaled FP4 (GGML_NVFP4=40, MXFP4=39, VX_NVFP4=54) & MXFP8 (70) prefill GEMM dispatcher.
bool bw_try_launch_pf_ggml(int type, bool hilo, bool l4,
                           const vx::kern::PfGemmArgs& a, dim3 grid, cudaStream_t s, int cc, bool is_t64);

// Pack #6A: Full-Rate 838 TFLOPS Blackwell MXFP8 Dense Prefill (Q8_0 / BF16 / F16), runs BEFORE Ampere HMMA/IMMA!
bool bw_try_launch_pf_dense_mxfp8(int type, const vx::kern::PfGemmArgs& a, const void* ext_f16, cudaStream_t s, int cc);

// Pack #6B: Full-Rate 838 TFLOPS Blackwell MXFP8 HC Q8S Prefill (down + K=256 up), runs BEFORE Ampere HMMA/IMMA!
bool bw_try_launch_pf_hc_q8s_mxfp8(const vx::kern::PfGemmArgs& a, bool is_up, const void* ext_f16, cudaStream_t s, int cc);

// Full-Rate MXFP8 VTQ 1.0 (VTQ_T2..T5, ids 64..69) prefill GEMM dispatcher.
bool bw_try_launch_pf_vtq(int vtype, bool hilo,
                          const vx::kern::PfGemmArgs& a, dim3 grid, cudaStream_t s, int cc, bool is_t64);

// Unified Zero-Gather L2-Resident Blackwell MXFP8 VTQ MoE Prefill Runner (aliases PG.h/PB.h -> 0 extra VRAM!).
// Performs 1x rot+quant(X) -> fused Gate+Up+SwiGLU -> 1x rot+quant(H) -> Down -> yfx.
bool bw_try_run_vtq_moe_prefill(
    int gu_type, int down_type,
    const float* raw_x,
    const vx::kern::PfTile* tiles, const int32_t* n_tiles, const int32_t* order,
    const float* wts,
    void* pg_h_alias, void* pb_h_alias, float* hbuf,
    unsigned long long* yfx, unsigned int* d_flags,
    int64_t slab_gu, int64_t down_row,
    int n_f, int H, int ff, int k_keep, int npos, unsigned max_tiles_gy,
    cudaStream_t s, int cc, int n_experts = 512, bool f32_out = false);

// Standalone gpu-kcheck T64 MoE prefill verification entry point.
bool bw_try_launch_pf_kcheck_t64(uint32_t type, const vx::kern::PfGemmArgs& a, dim3 grid, cudaStream_t s, int cc);

// 1-Cycle cvt.rn.f16x2.e2m1x2 grouped FP4 / VTQ MoE decode/SpecTree (M=1..64) full Gate+Up+SwiGLU + Down.
bool bw_try_launch_hc3_fp4_decode(
    int gu_type, int down_type,
    const vx::kern::hc3::Groups* G,
    const float* x, const vx::kern::Dims& d,
    int64_t slab, int64_t down_row,
    float* hbuf, float* dbuf, int cells,
    cudaStream_t s, int cc, float swiglu_limit = 0.0f,
    void* scratch_x_rot = nullptr, void* scratch_h_rot = nullptr);

// 1-Cycle cvt.rn.f16x2.e2m1x2 grouped FP4 / VTQ MoE decode/SpecTree Gate+Up+SwiGLU only (to hbuf).
bool bw_try_launch_hc3_fp4_gu(
    int gu_type,
    const vx::kern::hc3::Groups* G,
    const float* x, const vx::kern::Dims& d,
    int64_t slab, float* hbuf, int cells,
    cudaStream_t s, int cc, float swiglu_limit = 0.0f,
    void* scratch_x_rot = nullptr);

}  // namespace vx::arch::blackwell
