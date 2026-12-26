#pragma once
// src/arch/blackwell/bw_mistral5_sm120.h
// BlackwellXceed sm_120a / sm_121a native 5th-gen FP4 (NVFP4/MXFP4) & MXFP8 kernels for
// Mistral 5 Nano (95B, D_lat=768, uniform exp_ff=4096) & Mistral 5 Flash (422B, D_lat=1536, ragged per-expert exp_ff).

#include <cuda_runtime.h>
#include <cstdint>

namespace vx::arch::blackwell {

// Returns true when active GPU is Blackwell sm_120a/121a and w_type uses native FP4 (bypassing q8_1 quantize).
bool bw_m5_fp4_native_active(uint32_t w_type);

// Pack #5F: Returns true when Q8_0 prefill (R >= 64, K % 128 == 0, non-det) should route to Blackwell MXFP8 TC GEMM.
bool bw_m5_q8_mxfp8_prefill_active(uint32_t w_type, int R, int K, bool det);

// Dense / Attention / Shared / Latent (`routed_down`, `routed_up`) linear projection:
// Y[R, M] = (+= if add_to_y) X[R, K] @ W^T.
// Supports GGML_NVFP4 (40), MXFP4 (39), VX_NVFP4 (54), MXFP8 (70), VTQ (64..69), and Q8_0 (8, prefill R>=64) on sm_120a/121a.
bool bw_m5_try_linear(uint32_t w_type, const void* W, const float* X, float* Y,
                      int R, int M, int K, int ld_x, int ld_y,
                      bool add_to_y, bool exact_mode, bool det_mode, cudaStream_t s);

// Grouped Latent MoE Up projection (`[R, D_lat] -> [cells, exp_ff]`) with optional per-expert ragged `exp_ff_opt[g]`.
// Handles both Nano-95B (uniform exp_ff=4096, D_lat=768) and Flash-422B (ragged exp_ff_opt, D_lat=1536).
// Uses 5th-gen `mma.m16n8k64` Tensor Cores for prefill (`R_hint >= 32`) and 1-cycle `e2m1x2` GEMV for decode/SpecTree.
bool bw_m5_try_moe_up(uint32_t w_type, int ng_max, int K, int M_max, bool exact_mode,
                      const uint64_t* ptr_up, const int* starts, const int* cell_row,
                      const int* exp_ff_opt, const float* x_f32, float* h_out, int h_stride,
                      cudaStream_t s, const int* d_counts, int R_hint = 1, int n_cells_hint = 0);

// Grouped Latent MoE Down projection (`[cells, exp_ff] -> [R, D_lat]`) with optional per-expert ragged `exp_ff_opt[g]`.
// When `atomic_out == true`, accumulates `cell_w[e] * dot` directly into `z_out[cell_row[e], :]`;
// when `atomic_out == false`, writes per-cell `cell_w[e] * dot` to `z_out[e, :]` for deterministic reduce.
// When `fuse_relu2 == true`, applies `clamped_relu2(h, clamp_c)` inside the MXFP8/MXFP4 quantizer (returns false if cannot fuse).
bool bw_m5_try_moe_down(uint32_t w_type, int ng_max, int K_max, int M, bool exact_mode, bool atomic_out,
                        const uint64_t* ptr_down, const int* starts,
                        const int* cell_row, const float* cell_w,
                        const int* exp_ff_opt, const float* h_f32, int h_stride, float* z_out,
                        cudaStream_t s, const int* d_counts, int R_hint = 1, int n_cells_hint = 0,
                        bool fuse_relu2 = false, float clamp_c = 0.0f);

// Scoped pre-quantization of invariant MoE layer input x_f32 [R, K] into dedicated L2 scratch
// so multi-batch super-chunk MoE Up (VTQ MXFP8 & MXFP4 FP4) quantizes x_f32 ONCE per layer.
void bw_m5_prequant_moe_up_x(uint32_t w_type, const float* x_f32, int R, int K, cudaStream_t s);
void bw_m5_clear_moe_up_x();

// Pack #5J-A: Fast 32x32 SMEM-tiled MXFP4 transpose `src [rows, cols] -> dst [cols, rows]` (17 B / 32).
//   - Load time: `W_dn [D_lat, eff_ff] -> W_dn_nm [eff_ff, D_lat]` + optional squared col-norm accum `out_col_ss[cols]`.
//   - Prefill/GPU staging: `d_stage_down [eff_ff, D_lat] -> d_stage_down_row [D_lat, eff_ff]` in GDDR7 (~0.05 ms!).
// Direct Neuron-Major MXFP4 [eff_ff, D_lat] GPU Down projection with fused ReLU^2 + warp-ballot ZeroSkip.
// Eliminates runtime transpose_nm completely on non-promoted decode/MTP/C=16 GPU misses (`R_hint < 32`)!
bool bw_m5_try_moe_nm_down(int ng_max, int K_max, int M, bool exact_mode, bool atomic_out,
                           const uint64_t* ptr_down_nm, const int* starts,
                           const int* cell_row, const float* cell_w,
                           const int* exp_ff_opt, const float* h_f32, int h_stride, float* z_out,
                           cudaStream_t s, int R_hint = 1, bool fuse_relu2 = true, float clamp_c = 0.0f);

void bw_m5_mxfp4_transpose_nm(const uint8_t* d_src, int rows, int cols, uint8_t* d_dst,
                              float* d_out_col_ss, cudaStream_t s);

// Pack #5J-B: On-GPU Blackwell MXFP4 -> Canonical VTQ_T2 / VTQ_T2P5 + unrotated Q2opt_g128 residual converter.
// Uses caller-provided scratch buffers `d_w_f32 [rows*cols]` and `d_w_rot [rows*cols]` (reused across chunks).
void bw_m5_mxfp4_to_vtq_q2opt(const uint8_t* d_src_mxfp4, int rows, int cols, int vtq_type,
                              uint8_t* d_dst_vtq, uint8_t* d_dst_q2opt,
                              float* d_w_f32, float* d_w_rot, cudaStream_t s);

}  // namespace vx::arch::blackwell
