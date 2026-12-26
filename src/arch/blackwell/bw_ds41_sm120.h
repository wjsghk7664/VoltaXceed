#pragma once
// src/arch/blackwell/bw_ds41_sm120.h
// BlackwellXceed sm_120a / sm_121a Native 5th-Gen MXFP8 (m16n8k32.mxf8f6f4) & MXFP4 (m16n8k64.mxf4nvf4)
// kernels for DeepSeek-V4.1-Flash-1214 (552B = 40L CED + Engram + 3L DSpark).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "ds41/ds41_kernels.cuh"

namespace vx::arch::blackwell {

// Raw HF FP8 E4M3 [N, K] + UE8M0 [ceil(N/32), ceil(K/32)] 32x32 block-scaled linear projection:
//   - Prefill (M >= 16, K%128==0, N%32==0): full-rate 5th-gen mma.m16n8k32.kind::mxf8f6f4.scale_vec::1X!
//   - Decode / SpecTree (M = 1..15, K%32==0): 1-cycle cvt.rn.f16x2.e4m3x2 + ld.nc.L1::no_allocate GEMV!
// Exactly one of `C_f16` or `C_f32` must be non-null.
bool bw_ds41_try_linear_fp8(const __half* A, const uint8_t* W_fp8, const uint8_t* S_e8m0,
                            __half* C_f16, float* C_f32, int M, int N, int K, cudaStream_t stream);

// Pack #DS1: VTQ GGUF planar Q8P_BLK32 (`int8_t [N, K]` + `__half [N, K/32]`) dense prefill projection:
//   - Prefill (M >= 32, N >= 64, K%128==0): L2-hot strip Q8P->MXFP8 + full-rate 838-TFLOPS m16n8k32.mxf8f6f4!
// Replaces 209-TFLOPS cuBLAS FP16 / emulated Volta HMMA.884 on Blackwell sm_120a/121a.
bool bw_ds41_try_linear_q8p(const __half* A, const int8_t* W_i8, const __half* S_f16,
                            __half* C_f16, float* C_f32, int M, int N, int K, cudaStream_t stream);

// Fused Shared-Expert FP8 Gate + Up + DS4.1 Clamped SwiGLU (M = 1..16, K%32==0) using 1-cycle e4m3x2.
bool bw_ds41_try_fused_gate_up_swiglu_fp8(const __half* A,
                                          const uint8_t* W_gate, const uint8_t* S_gate,
                                          const uint8_t* W_up, const uint8_t* S_up,
                                          __half* out, int M, int N, int K, float limit,
                                          cudaStream_t stream);

// Record `x_all` for Blackwell MXFP4 experts (skips Volta Q8/Q14 scratch quantization completely on sm_120a/121a!).
bool bw_ds41_cache_prequant_x(const __half* x_all, int M, int dim, vx::ds41::DType expert_dtype,
                              bool skip_blackwell = false);

// Single MXFP4_BLK32 expert (`w1 | w3 | w2`, 17 B / 32 elems, SplitHalf32):
//   - n_tok < 16: 1-cycle cvt.rn.f16x2.e2m1x2 (0 Q8/Q14 quantize launches, FP16 activations)
//   - n_tok >= 16: 5th-gen mma.m16n8k64.kind::mxf4nvf4.scale_vec::2X.ue8m0 Tensor Cores!
bool bw_ds41_try_moe_mxfp4_single(const __half* x_all, const int32_t* tok_ids, const float* tok_weights,
                                  int n_tok, const uint8_t* packed_slab, vx::ds41::DType expert_dtype,
                                  float* y_accum, float* scratch_inter,
                                  int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                                  bool skip_blackwell = false);

bool bw_ds41_try_moe_mxfp4_prequant(const int32_t* tok_ids, const float* tok_weights,
                                    int n_tok, const uint8_t* packed_slab, vx::ds41::DType expert_dtype,
                                    float* y_accum, float* scratch_inter,
                                    int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                                    bool skip_blackwell = false);

// Batched hot MXFP4_BLK32 experts (`HotExpertTask[]`) using 1-cycle e2m1x2 (<16) or 5th-gen m16n8k64 (>=16).
bool bw_ds41_try_moe_mxfp4_batched(const __half* x_all, const int32_t* tok_ids, const float* tok_weights,
                                   const vx::ds41::kern::HotExpertTask* tasks_dev, int n_tasks, int max_n_tok,
                                   vx::ds41::DType expert_dtype, float* y_accum, float* scratch_inter,
                                   int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                                   bool skip_blackwell = false);

}  // namespace vx::arch::blackwell
