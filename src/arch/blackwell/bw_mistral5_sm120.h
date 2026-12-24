#pragma once
// src/arch/blackwell/bw_mistral5_sm120.h
// BlackwellXceed sm_120a / sm_121a native 5th-gen FP4 (NVFP4/MXFP4) & MXFP8 kernels for
// Mistral 5 Nano (95B, D_lat=768, uniform exp_ff=4096) & Mistral 5 Flash (422B, D_lat=1536, ragged per-expert exp_ff).

#include <cuda_runtime.h>
#include <cstdint>

namespace vx::arch::blackwell {

// Returns true when active GPU is Blackwell sm_120a/121a and w_type uses native FP4 (bypassing q8_1 quantize).
bool bw_m5_fp4_native_active(uint32_t w_type);

// Dense / Attention / Shared / Latent (`routed_down`, `routed_up`) linear projection:
// Y[R, M] = (+= if add_to_y) X[R, K] @ W^T.
// Supports GGML_NVFP4 (40), MXFP4 (39), VX_NVFP4 (54), MXFP8 (70) natively on Blackwell sm_120a/121a.
bool bw_m5_try_linear(uint32_t w_type, const void* W, const float* X, float* Y,
                      int R, int M, int K, int ld_x, int ld_y,
                      bool add_to_y, bool exact_mode, bool det_mode, cudaStream_t s);

// Grouped Latent MoE Up projection (`[R, D_lat] -> [cells, exp_ff]`) with optional per-expert ragged `exp_ff_opt[g]`.
// Handles both Nano-95B (uniform exp_ff=4096, D_lat=768) and Flash-422B (ragged exp_ff_opt, D_lat=1536).
// Uses 5th-gen `mma.m16n8k64` Tensor Cores for prefill (`R_hint >= 32`) and 1-cycle `e2m1x2` GEMV for decode/SpecTree.
bool bw_m5_try_moe_up(uint32_t w_type, int ng_max, int K, int M_max, bool exact_mode,
                      const uint64_t* ptr_up, const int* starts, const int* cell_row,
                      const int* exp_ff_opt, const float* x_f32, float* h_out, int h_stride,
                      cudaStream_t s, const int* d_counts, int R_hint = 1);

// Grouped Latent MoE Down projection (`[cells, exp_ff] -> [R, D_lat]`) with optional per-expert ragged `exp_ff_opt[g]`.
// When `atomic_out == true`, accumulates `cell_w[e] * dot` directly into `z_out[cell_row[e], :]`;
// when `atomic_out == false`, writes per-cell `cell_w[e] * dot` to `z_out[e, :]` for deterministic reduce.
bool bw_m5_try_moe_down(uint32_t w_type, int ng_max, int K_max, int M, bool exact_mode, bool atomic_out,
                        const uint64_t* ptr_down, const int* starts,
                        const int* cell_row, const float* cell_w,
                        const int* exp_ff_opt, const float* h_f32, int h_stride, float* z_out,
                        cudaStream_t s, const int* d_counts, int R_hint = 1);

}  // namespace vx::arch::blackwell
