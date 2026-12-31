#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/hopper_kernels.h
// Host-callable dispatch declarations for the Hopper (sm_90a) architecture optimization pack.
// All heavy __global__ template instantiations live in `hopper_kernels.cu` (compiled ONLY for
// `CX_HOPPER_CUDA_ARCHS` = `90a-real` so non-Hopper builds pay zero compile cost).

#include <cstddef>
#include <cstdint>

#include "arch/hopper/hopper_policy.h"

#if defined(__CUDACC__) || defined(VX_HAVE_CUDA) || defined(AXD_HAVE_CUDA)
#include <cuda_runtime.h>

namespace vx::arch::hopper {

struct HopperMoeGroupTileDesc {
  int32_t expert_id;
  int32_t tok_start;
  int32_t tok_count;
  int32_t n_tile_off;
};

// Hopper sm_90a FITQ 2.0 Prefill WGMMA INT8 (`m64n64k32.s32.s8.s8` + TMA 2D + PDL).
// Returns true if dispatched on sm_90a, false if shape/device should use generic fallback.
bool hopper_launch_fitq2_prefill_wgmma(
    uint8_t code_v2,
    const uint32_t* streams,
    const float* s_row,
    float unit,
    const int8_t* x_i8,
    const float* x_scale,
    const int32_t* x_sum,
    const float* x_wsum,
    float* y_out,
    int R,
    int N,
    int K,
    int ld_y,
    bool add_to_y,
    cudaStream_t stream);

// Hopper sm_90a FITQ 2.0 High-Throughput Strip-Unpack + 3-WG 128x128 INT8 WGMMA (`1,979 TOPS`),
// supporting multi-segment outputs (`HopperOutSeg4`) and fused `inv_rot128` + `out_signs`.
bool hopper_launch_fitq2_prefill_wgmma_ex(
    uint8_t code_v2,
    const uint32_t* streams,
    const float* s_row,
    const uint32_t* out_signs,
    float unit,
    bool fuse_rot128,
    const int8_t* x_i8,
    const float* x_scale,
    const int32_t* x_sum,
    const float* x_wsum,
    const HopperOutSeg4& out_segs,
    int R,
    int N,
    int K,
    bool add_to_y,
    cudaStream_t stream);

// Hopper sm_90a FITQ 2.0 Decode HBM3 (3.35 TB/s) + PDL GEMV (`M = 1..16`).
bool hopper_launch_fitq2_decode_hbm3(
    uint8_t code_v2,
    const uint32_t* streams,
    const float* s_row,
    float unit,
    const int8_t* x_i8,
    const float* x_scale,
    const int32_t* x_sum,
    const float* x_wsum,
    float* y_out,
    int R,
    int N,
    int K,
    int ld_y,
    bool add_to_y,
    cudaStream_t stream);

// Hopper sm_90a Warp-Specialized FP8 E4M3 WGMMA GEMM (`A[M, K] * B[N, K]^T`) + TMA 2D + L2 Persist + PDL.
bool hopper_launch_fp8_wgmma_gemm(
    const uint8_t* a_e4m3,
    const uint8_t* b_e4m3,
    const float* sfa_blk128,
    const float* sfb_blk128,
    float scale_ab,
    float* c_out,
    int M,
    int N,
    int K,
    int ldc,
    bool use_block_scale_128,
    cudaStream_t stream);

// Hopper sm_90a Warp-Specialized FlashAttention-3 (`D_qk=128, D_v=128`) & MLA (`D_qk=192, D_v=128`)
// leveraging 228 KiB SMEM + 3-stage TMA 2D + WGMMA FP16 SS/RS + PDL.
bool hopper_launch_fa3_mla_wgmma(
    const void* q_f16,
    const void* k_f16,
    const void* v_f16,
    float* o_out_f32,
    int seq_q,
    int seq_kv,
    int n_heads_q,
    int n_heads_kv,
    int d_qk,
    int d_v,
    int q_pos_offset,
    float softmax_scale,
    bool causal,
    cudaStream_t stream);

// Hopper sm_90a MoE Grouped FP8 E4M3 WGMMA (+ fused SwiGLU option) + TMA Expert Slabs + 50 MiB L2 + PDL.
bool hopper_launch_moe_grouped_fp8(
    const uint8_t* x_e4m3,
    int total_tokens,
    const uint8_t* w_gate_slab_e4m3,
    const uint8_t* w_up_slab_e4m3,
    int n_experts,
    const HopperMoeGroupTileDesc* d_tiles,
    int n_tiles,
    const float* expert_scale_gate,
    const float* expert_scale_up,
    float* y_out,
    int N,
    int K,
    int ldy,
    bool fuse_swiglu,
    cudaStream_t stream);

// Hopper sm_90a Warp-Specialized FP8 E4M3 KV FlashAttention-3 (`D_qk=128, D_v=128`) &
// MLA (`D_qk=192, D_v=128`) supporting contiguous OR paged KV (`page_table != nullptr`) +
// per-head / per-block K/V scales + 228 KiB SMEM + TMA 2D + `QGMMA.64x64x32.E4M3` + PDL.
bool hopper_launch_fa3_mla_fp8kv_wgmma(
    const uint8_t* q_e4m3,
    const uint8_t* k_e4m3,
    const uint8_t* v_e4m3,
    const int32_t* page_table,
    int page_size,
    int total_kv_rows,
    const float* q_scales,
    const float* k_scales,
    const float* v_scales,
    int kv_scale_stride,
    int scale_block_tokens,
    float* o_out_f32,
    int seq_q,
    int seq_kv,
    int n_heads_q,
    int n_heads_kv,
    int d_qk,
    int d_v,
    int q_pos_offset,
    float softmax_scale,
    bool causal,
    cudaStream_t stream);

// Hopper sm_90a Native W4A8-FP8 Linear for existing NVFP4 (`GGML_NVFP4` canonical 36 B or `NVFP4-SP` 288 B):
//   - Prefill / Batched (`M >= 16`): TMA 2D + register E2M1->E4M3 unpack + `QGMMA.64x64x32.E4M3` + PDL
//   - Decode (`M = 1..8`): HBM3 (3.35 TB/s) coalesced 4-bit GEMV + block-16 UE4M3 scale + PDL
bool hopper_launch_nvfp4_w4a8_linear(
    const uint8_t* d_w,
    size_t row_stride_bytes,
    int N,
    int K,
    const float* d_x_f32,
    int ldx,
    const void* d_x_f16,
    int M,
    const HopperOutSeg4& out_segs,
    bool accumulate,
    bool is_sp,
    void* d_scratch,
    size_t scratch_bytes,
    cudaStream_t stream);

// Hopper sm_90a Native W4A8-FP8 Linear for existing MXFP4 (17 B: 1 B UE8M0 + 16 B split-half E2M1):
//   - Prefill / Batched (`M >= 16`): TMA 2D + exact 2-op integer-shift E2M1->E4M3 + `QGMMA.64x64x32.E4M3` + PDL
//   - Decode (`M = 1..8`): HBM3 (3.35 TB/s) coalesced 4-bit GEMV + block-32 UE8M0 scale + PDL
bool hopper_launch_mxfp4_w4a8_linear(
    const uint8_t* d_w,
    size_t row_stride_bytes,
    int N,
    int K,
    const float* d_x_f32,
    int ldx,
    const void* d_x_f16,
    int M,
    const HopperOutSeg4& out_segs,
    bool accumulate,
    void* d_scratch,
    size_t scratch_bytes,
    cudaStream_t stream);

// Hopper sm_90a Native FP8 E4M3 WGMMA (`128x256 V2` / `128x128 V2` + TMA + PDL) for `GgmlType::MXFP8`
// (33 B per 32 elems: 1 B UE8M0 + 32 B E4M3FN -> exact exponent-shift Block-128 E4M3 strip).
// Toggleable via `VX_HOPPER_MXFP8_WGMMA=0` (default ON).
bool hopper_launch_mxfp8_linear(
    const uint8_t* d_w,
    size_t row_stride_bytes,
    int N,
    int K,
    const float* d_x_f32,
    int ldx,
    const void* d_x_f16,
    int M,
    const HopperOutSeg4& out_segs,
    bool accumulate,
    void* d_scratch,
    size_t scratch_bytes,
    cudaStream_t stream);

// Hopper sm_90a Native FP8 E4M3 WGMMA (`128x256 V2` / `128x128 V2` + TMA + PDL) for `GgmlType::Q8_0`
// (34 B per 32 elems: 2 B FP16 d + 32 B int8 qs -> Block-128 E4M3 strip + `d_sfb_t`).
// Toggleable via `VX_HOPPER_Q8_FP8_WGMMA=0` (default ON for `M >= 32`).
bool hopper_launch_q8_0_linear(
    const uint8_t* d_w,
    size_t row_stride_bytes,
    int N,
    int K,
    const float* d_x_f32,
    int ldx,
    const void* d_x_f16,
    int M,
    const HopperOutSeg4& out_segs,
    bool accumulate,
    void* d_scratch,
    size_t scratch_bytes,
    cudaStream_t stream);

// Hopper sm_90a Exact Lossless Split-Q8S (`Q8_0` Planar Layout) helpers & full-range dispatcher:
//   - Toggleable via `VX_HOPPER_Q8S=0` (default ON on Hopper cc==90).
//   - `M = 1..4`: HBM3 streaming L1::no_allocate.L2::256B + in-CTA Q8_1 + PDL GEMV (`0` extra quant launch)
//   - `M = 5..128` (or up to `VX_HOPPER_Q8S_DIRECT_MAX_M`): Zero-strip direct INT8 WGMMA (`W x X^T`) + TMA 2D + Split-K + PDL
//   - `M >= 129`: Coalesced 128-bit Q8S -> Block-128 E4M3 strip -> Persistent 128x256 / 128x128 V2 QGMMA
//   - `exact_fp32 || !allow_tc || force_wmma_fp16`: Exact FP32 Q8S GEMV (never falls through to raw 34B Q8_0!)
bool hopper_q8s_enabled();
size_t hopper_q8s_total_bytes(int nrows, int ncols);
void hopper_pack_q8_0_concat_q8s(
    const uint8_t* const* seg_ptrs,
    const int* seg_rows,
    int n_segs,
    size_t src_rb,
    uint8_t* dst,
    int ncols);

// Native Hopper sm_90a Warp-Cooperative GQA-Shared Paged Decode Attention (`D = 128`, `M_seq = 1`,
// single-seq `C=1` or multi-seq batched `C=1..128`, INT8/FP16 KV, Paged/Contig, SWA, Softcap, Split-KV, PDL).
// `d_seqs_raw`: nullptr for single-seq `M=1` mode, or `const BatchSeqDesc*` (`4 x int32_t`) for batched mode.
bool hopper_launch_paged_decode_gqa_d128(
    bool kv_int8,
    const float* d_q,
    const void* d_k_cache,
    const void* d_v_cache,
    const void* d_seqs_raw,
    int n_seqs,
    int total_M,
    int prefix_len_single,
    const int32_t* d_prefix_len_ptr,
    int n_head,
    int n_head_kv,
    float attn_scale,
    float softcap,
    bool is_sliding,
    int sliding_window,
    int kv_ring_cap,
    const int32_t* d_positions,
    const int32_t* d_kv_slots,
    float* d_attn_out,
    const void* d_k_scale,
    const void* d_v_scale,
    const int32_t* d_block_tables,
    int block_table_stride,
    cudaStream_t stream);

bool hopper_launch_q8s_linear(
    const uint8_t* d_w_q8s,
    int N,
    int K,
    const float* d_x_f32,
    int ldx,
    int M,
    const HopperOutSeg4& out_segs,
    bool accumulate,
    bool exact_fp32,
    bool allow_tc,
    void* d_scratch,
    size_t scratch_bytes,
    cudaStream_t stream);

// Returns true on Hopper (`cc == 90`) when `ggml_type` (NVFP4 / MXFP4 / MXFP8 / Q8_0) is guaranteed to enter
// Hopper's direct-from-FP32 FP8 WGMMA path (`k_hopper_quantize_act_e4m3_128_sm90<false>`) so callers
// can safely omit redundant `F32 -> F16` activation casts (`VX_HOPPER_SKIP_F16_CAST=0` disables).
// Preserves `F16` activations for `M = 1..64` on `NVFP4-SP` (`k_hopper_nvfp4_sp_m1_sm90` / `sp_tc_sm90`).
bool hopper_can_skip_f16_cast(
    uint32_t ggml_type,
    int M,
    int K,
    size_t scratch_bytes,
    bool is_sp_known_false,
    cudaStream_t stream);

// Hopper sm_90a MoE Grouped W4A8-FP8 (`NVFP4` or `MXFP4`) WGMMA (+ fused SwiGLU option) + TMA + 50 MiB L2 + PDL.
bool hopper_launch_moe_grouped_w4a8(
    bool is_mxfp4,
    const uint8_t* x_e4m3,
    const float* sfa_blk128,
    int total_tokens,
    const uint8_t* w_gate_slab,
    const uint8_t* w_up_slab,
    size_t row_stride_bytes,
    int n_experts,
    const HopperMoeGroupTileDesc* d_tiles,
    int n_tiles,
    const float* expert_scale_gate,
    const float* expert_scale_up,
    float* y_out,
    int N,
    int K,
    int ldy,
    bool fuse_swiglu,
    cudaStream_t stream);

// Hopper sm_90a MoE Routed Decode (`M = 1..8`, `top_k`) W4A8 HBM3 + PDL for NVFP4 & MXFP4.
bool hopper_launch_moe_decode_w4a8(
    bool is_mxfp4,
    const uint8_t* w_slab,
    size_t row_stride_bytes,
    const float* x_f32,
    int ldx,
    const int32_t* expert_ids,
    const float* expert_scales,
    int n_routed_pairs,
    int top_k,
    int n_experts,
    int N,
    int K,
    float* y_out,
    int ldy,
    cudaStream_t stream);

// Hopper sm_90a Dense Prefill FlashAttention-3 (`D = 128`, 3-WG `wgmma.m64n64k16.rs`, KV_INT8 & KV_F16, SWA, softcap, paged).
bool hopper_launch_fa3_d128_prefill(
    bool kv_int8,
    const float* d_q,
    const void* d_k_cache,
    const void* d_v_cache,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* d_attn_out,
    const void* d_k_scale,
    const void* d_v_scale,
    const int32_t* d_block_table,
    cudaStream_t stream);

// Hopper sm_90a Mistral-5 / NemoChonk-95B Grouped MXFP4 MoE Up & Down (`QGMMA.e4m3` kBN=128, pre-quantized E4M3 + fused ReLU^2).
bool hopper_launch_m5_moe_mxfp4_up(
    int ng_max, int K, int M,
    const uint64_t* ptr_up, const int* starts, const int* cell_row,
    const int* exp_ff_opt, const float* x_f32, void* act_q_scratch, float* h_out, int h_stride,
    cudaStream_t stream, const int* d_counts, int R_hint, int n_cells_hint);

bool hopper_launch_m5_moe_mxfp4_down(
    int ng_max, int K, int M, bool atomic_out,
    const uint64_t* ptr_down, const int* starts, const int* cell_row, const float* cell_w,
    const int* exp_ff_opt, const float* h_f32, void* act_q_scratch, int h_stride, float* z_out,
    cudaStream_t stream, const int* d_counts, int R_hint, int n_cells_hint,
    bool fuse_relu2, float clamp_c);

// Comprehensive synthetic parity verification suite for Hopper sm_90a (`vx dense kcheck` &
// `vx gpu-kcheck --synthetic`). Guarded to execute on `cc == 90`; safely skips on non-Hopper GPUs.
int run_hopper_sm90_kcheck(int device);

}  // namespace vx::arch::hopper

#endif
