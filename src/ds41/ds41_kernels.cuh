#pragma once
// Volta (sm_70) dedicated CUDA kernel declarations for DeepSeek-V4.1-Flash (deepseek_v41).
// Supports both VTQ GGUF v3 (VTQ_T2..T5 + Q8P_BLK32) and 0-conversion Raw HF Safetensors / .vxds (MXFP4/NVFP3 + FP8 E4M3/UE8M0).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "ds41/ds41_config.h"
#include "ds41/vxds_format.h"

namespace vx::ds41::kern {

// ---- Basic norms, RoPE & activations ----
void launch_rmsnorm_f16(const __half* x, const float* w, __half* y,
                        int M, int D, float eps, cudaStream_t stream);

void launch_rmsnorm_f32_to_f16(const float* x, const float* w, __half* y,
                               int M, int D, float eps, cudaStream_t stream);

// Precompute [max_seq, rope_dim/2] cos/sin tables on GPU (YaRN when orig_seq > 0)
void launch_precompute_rope(float* cos_tbl, float* sin_tbl, int max_seq, int rope_dim,
                            int orig_seq, float base_theta, float factor,
                            float beta_fast, float beta_slow, cudaStream_t stream);

// Apply adjacent-pair RoPE in-place to the LAST `rope_dim` elements of each [M, H, head_dim] vector.
// When `use_pos_offs` is true, token m (0..15) uses offset ((pos_offs_packed >> (4*m)) & 0xF) instead of m (Tree Spec!).
void launch_apply_rope_f16(__half* x, const float* cos_tbl, const float* sin_tbl,
                           int M, int H, int head_dim, int rope_dim,
                           int start_pos, int pos_stride, bool inverse, cudaStream_t stream,
                           uint64_t pos_offs_packed = 0, bool use_pos_offs = false);

void launch_apply_rope_f16_dev(__half* x, const float* cos_tbl, const float* sin_tbl,
                               int M, int H, int head_dim, int rope_dim,
                               const int* d_start_pos, int start_pos_add, int pos_stride, bool inverse,
                               cudaStream_t stream, const uint64_t* d_pos_offs_packed = nullptr,
                               bool use_pos_offs = false, const int* d_active_m = nullptr);

// Simulated FP8 / FP4 activation quant-dequant in-place (exact match to training/reference KV & indexer)
void launch_act_quant_fp8_inplace(__half* x, int M, int N, cudaStream_t stream);
void launch_act_quant_fp4_inplace(__half* x, int M, int N, int block_size, bool use_e4m3_scale, cudaStream_t stream);

// Fused RoPE + FP8 activation quant-dequant in-place (1 kernel instead of 2; uses warp shfl_xor(1)!)
void launch_rope_act_quant_fp8_f16(__half* x, const float* cos_tbl, const float* sin_tbl,
                                   int M, int H, int head_dim, int rope_dim,
                                   int start_pos, int pos_stride, bool inverse, cudaStream_t stream,
                                   uint64_t pos_offs_packed = 0, bool use_pos_offs = false);

void launch_rope_act_quant_fp8_f16_dev(__half* x, const float* cos_tbl, const float* sin_tbl,
                                       int M, int H, int head_dim, int rope_dim,
                                       const int* d_start_pos, int start_pos_add, int pos_stride, bool inverse,
                                       cudaStream_t stream, const uint64_t* d_pos_offs_packed = nullptr,
                                       bool use_pos_offs = false);

// Wave 5B: Fused KV RMSNorm + RoPE + FP8 activation quant-dequant in-place (1 kernel instead of 2/3; bit-exact for D=512!)
void launch_rmsnorm_rope_act_quant_fp8_f16(__half* x, const float* norm_w,
                                           const float* cos_tbl, const float* sin_tbl,
                                           int M, int head_dim, int rope_dim, float eps,
                                           int start_pos, int pos_stride, bool inverse, cudaStream_t stream,
                                           uint64_t pos_offs_packed = 0, bool use_pos_offs = false);

void launch_rmsnorm_rope_act_quant_fp8_f16_dev(__half* x, const float* norm_w,
                                               const float* cos_tbl, const float* sin_tbl,
                                               int M, int head_dim, int rope_dim, float eps,
                                               const int* d_start_pos, int start_pos_add, int pos_stride,
                                               bool inverse, cudaStream_t stream,
                                               const uint64_t* d_pos_offs_packed = nullptr,
                                               bool use_pos_offs = false);

// Fused mHC pre-mix + RMSNorm (1 kernel instead of 2; zero d_x HBM2 roundtrip!)
void launch_mhc_pre_rmsnorm_f16(const __half* h4, const float* pre_mix, const float* norm_w,
                                __half* y, int M, int D, float eps, cudaStream_t stream);

// ---- Manifold-Constrained Hyper-Connections (mHC, hc_mult=4, 20-iter Sinkhorn) ----
// x: [M, 4, D] (FP16), hc_fn: [24, 4*D] (F32), hc_scale: [3] (F32), hc_base: [24] (F32)
// Outputs: pre[M, 4], post[M, 4], comb[M, 4, 4] (all FP32); scratch_f32: [M * 25] temp floats
void launch_mhc_mix_sinkhorn(const __half* x, const float* hc_fn, const float* hc_scale,
                             const float* hc_base, float* out_pre, float* out_post, float* out_comb,
                             float* scratch_f32, int M, int D, cudaStream_t stream);

// y[m, d] = sum_{c=0..3} pre_mix[m, c] * x[m, c, d]
void launch_mhc_pre(const __half* x, const float* pre_mix, __half* y,
                    int M, int D, cudaStream_t stream);

// y[m, j, d] = post[m, j] * sub[m, d] + sum_{i=0..3} comb[m, i, j] * residual[m, i, d]
void launch_mhc_post(const __half* sub, const __half* residual,
                     const float* post, const float* comb, __half* y,
                     int M, int D, cudaStream_t stream);
void launch_mhc_post_f32(const float* sub, const __half* residual,
                         const float* post, const float* comb, __half* y,
                         int M, int D, cudaStream_t stream);

// Broadcast [M, D] -> [M, 4, D] and initialize identity pre_mix = [1, 0, 0, 0]
void launch_mhc_expand_init(const __half* x, __half* h4, float* pre_mix,
                            int M, int D, cudaStream_t stream);

// Mean across 4 HC streams: out[m, d] = 0.25 * sum_c h4[m, c, d] (for DSpark target layers 37..39)
void launch_mhc_mean(const __half* h4, __half* out, int M, int D, cudaStream_t stream);

// ---- Dense Linear GEMV/GEMM (FP8 E4M3 + UE8M0 32x32, Q8P_BLK32, FP16, F32, 8-group block-diagonal wo_a) ----
// C[M, N] = A[M, K] @ W_fp8[N, K]^T with block-32x32 UE8M0 scales S[N/32, K/32]
void launch_linear_fp8_sm70(const __half* A, const uint8_t* W_fp8, const uint8_t* S_e8m0,
                            __half* C, int M, int N, int K, cudaStream_t stream,
                            bool allow_cublas = true, bool* cublas_failed_out = nullptr);

// C[M, N] (FP32) = A[M, K] (FP16) @ W_f16[N, K]^T (used for lm_head, markov_head, etc.)
void launch_linear_f16_to_f32_sm70(const __half* A, const __half* W, float* C,
                                   int M, int N, int K, cudaStream_t stream);

// C[M, N] (FP32) = A[M, K] (FP16) @ W_fp8[N, K]^T with block-32x32 UE8M0 scales (2x faster FP8 lm_head!)
void launch_linear_fp8_to_f32_sm70(const __half* A, const uint8_t* W_fp8, const uint8_t* S_e8m0,
                                   float* C, int M, int N, int K, cudaStream_t stream,
                                   bool allow_cublas = true, bool* cublas_failed_out = nullptr);

// Wave 8A: Fused shared-expert gate+up+SwiGLU in ONE Volta HMMA.884 kernel (reads A once, 0 intermediate HBM writes!)
// Falls back to tmp_g/tmp_u + swiglu_clamp when M > 16 (prefill).
void launch_fused_gate_up_swiglu_fp8_sm70(const __half* A,
                                          const uint8_t* W_gate, const uint8_t* S_gate,
                                          const uint8_t* W_up, const uint8_t* S_up,
                                          __half* out, __half* tmp_g, __half* tmp_u,
                                          int M, int N, int K, float limit, cudaStream_t stream,
                                          bool allow_cublas = true, bool* cublas_failed_out = nullptr);

// Volta sm_70 Q8P_BLK32 (Planar GGUF_Q8_0: int8 W[N, K] + FP16 S[N, K/32]) Zero-SMEM 0x6400 HMMA.884 / uint4 GEMV!
void launch_linear_q8p_sm70(const __half* A, const int8_t* W_i8, const __half* S_f16,
                            __half* C, int M, int N, int K, cudaStream_t stream,
                            bool allow_cublas = true, bool* cublas_failed_out = nullptr);

void launch_linear_q8p_to_f32_sm70(const __half* A, const int8_t* W_i8, const __half* S_f16,
                                   float* C, int M, int N, int K, cudaStream_t stream,
                                   bool allow_cublas = true, bool* cublas_failed_out = nullptr);

void launch_fused_gate_up_swiglu_q8p_sm70(const __half* A,
                                          const int8_t* W_gate, const __half* S_gate,
                                          const int8_t* W_up, const __half* S_up,
                                          __half* out, __half* tmp_g, __half* tmp_u,
                                          int M, int N, int K, float limit, cudaStream_t stream,
                                          bool allow_cublas = true, bool* cublas_failed_out = nullptr);

// On-the-fly V100 GPU quantizer: [N, K] FP16 -> FP8 E4M3 + block-32x32 UE8M0 scales (N%32==0, K%32==0)
void launch_quantize_f16_to_fp8_blk32(const __half* src_f16, uint8_t* dst_fp8, uint8_t* dst_e8m0,
                                      int N, int K, cudaStream_t stream);

void launch_linear_f16_sm70(const __half* A, const __half* W, const float* bias, __half* C,
                            int M, int N, int K, cudaStream_t stream);

void launch_linear_f32_sm70(const __half* A, const float* W, float* C,
                            int M, int N, int K, cudaStream_t stream,
                            bool allow_cublas = true, bool* cublas_failed_out = nullptr);

// Block-diagonal wo_a: o[M, n_groups, grp_in] @ wo_a[n_groups, o_lora_rank, grp_in]^T -> out[M, n_groups, o_lora_rank]
void launch_blockdiag_woa_f16_sm70(const __half* o, const __half* wo_a, __half* out,
                                   int M, int n_groups, int o_lora_rank, int grp_in, cudaStream_t stream,
                                   bool allow_cublas = true, bool* cublas_failed_out = nullptr);

// Wave 6C Lever 3: Native Q8P_BLK32 block-diagonal wo_a (100% lossless on GGUF Q8_0 weights; 2x less HBM2 traffic!).
void launch_blockdiag_woa_q8p_sm70(const __half* o, const int8_t* wo_a_i8, const __half* wo_a_s, __half* out,
                                   int M, int n_groups, int o_lora_rank, int grp_in, cudaStream_t stream,
                                   bool allow_cublas = true, bool* cublas_failed_out = nullptr);

// Runtime dlopen("libcublas.so.12") FP16 Tensor-Core prefill GEMM helper for block-diagonal wo_a (M >= 64).
bool ds41_try_cublas_blockdiag_woa_f16(const __half* o, const __half* wo_a, __half* out,
                                       int M, int n_groups, int o_lora_rank, int grp_in, cudaStream_t stream);

// Runtime dlopen("libcublas.so.12") FP16 Tensor-Core prefill GEMM for raw FP8 E4M3 + UE8M0 (32x32) (M > 16).
bool ds41_try_cublas_linear_fp8(const __half* A, const uint8_t* W_fp8, const uint8_t* S_e8m0,
                                __half* C, int M, int N, int K, cudaStream_t stream);
bool ds41_try_cublas_linear_fp8_to_f32(const __half* A, const uint8_t* W_fp8, const uint8_t* S_e8m0,
                                       float* C, int M, int N, int K, cudaStream_t stream);

// Runtime dlopen("libcublas.so.12") exact FP32 SGEMM for MoE router prefill (M >= 16, reads w_gate once).
bool ds41_try_cublas_moe_router_f32(const __half* x, const float* w_gate, float* raw_logits_out,
                                    int M, int D, int n_experts, cudaStream_t stream);

// Wave C.2: Runtime dlopen("libcublas.so.12") exact FP32 SGEMM for [M, K] FP16 @ [N, K]^T FP32 -> [M, N] FP32 (M >= 8).
bool ds41_try_cublas_linear_f32(const __half* A, const float* W, float* C,
                                int M, int N, int K, cudaStream_t stream);

// ---- CSA2 Compressed Sparse Attention 2 ----
struct TreeIndexerMeta {
  uint16_t comp_vis_mask[Config::kMaxSpecWindow];
  int8_t depth[Config::kMaxSpecWindow];
  int prev_comp;
  int n_new_comp;
};
void launch_window_kv_gather_and_idxs(const __half* kv_in, const __half* window_kv_cache,
                                      __half* win_cat, int32_t* window_idxs,
                                      int seqlen, int start_pos, int window_size, int head_dim,
                                      cudaStream_t stream, int old_cnt_override = -1);

void launch_window_kv_commit_with_backup(const __half* kv_in, __half* window_kv_cache,
                                         __half* win_backup, int seqlen, int start_pos,
                                         int window_size, int head_dim, cudaStream_t stream);

void launch_window_kv_gather_commit_sm70(const __half* kv_in, __half* window_kv_cache,
                                         __half* win_backup, __half* win_cat, int32_t* window_idxs,
                                         int seqlen, int start_pos, int window_size, int head_dim,
                                         cudaStream_t stream, int old_cnt_override = -1);

void launch_window_kv_gather_commit_sm70_dev(const __half* kv_in, __half* window_kv_cache,
                                             __half* win_backup, __half* win_cat, int32_t* window_idxs,
                                             int seqlen, const int* d_start_pos, int window_size, int head_dim,
                                             cudaStream_t stream, int old_cnt_override = -1);

void launch_window_kv_rollback(__half* window_kv_cache, const __half* win_backup,
                               int start_pos, int seqlen, int n_accepted,
                               int window_size, int head_dim, cudaStream_t stream);

void launch_window_kv_update(const __half* kv_in, __half* window_kv_cache,
                             int32_t* window_idxs, int seqlen, int start_pos,
                             int window_size, int head_dim, cudaStream_t stream);

void launch_window_kv_update_dev(const __half* kv_in, __half* window_kv_cache,
                                 int32_t* window_idxs, int seqlen, const int* d_start_pos,
                                 int window_size, int head_dim, cudaStream_t stream,
                                 const int* d_seqlen = nullptr);

void launch_csa2_compress_r2_pool(const float* kv_f32, const float* sc_f32, const float* norm_w,
                                  float* kv_state, float* score_state,
                                  float* kv_hist, float* sc_hist,
                                  __half* out_latent,
                                  int seqlen, int start_pos, int head_dim,
                                  float norm_eps, cudaStream_t stream);

void launch_csa2_compress_r2_pool_dev(const float* kv_f32, const float* sc_f32, const float* norm_w,
                                      float* kv_state, float* score_state,
                                      float* kv_hist, float* sc_hist,
                                      __half* out_latent,
                                      int seqlen, const int* d_start_pos, int head_dim,
                                      float norm_eps, cudaStream_t stream);

void launch_copy_rows_f16_dst_off_dev(const __half* src, __half* dst_base,
                                      int max_rows, const int* d_n_rows, const int* d_dst_row_off,
                                      int row_elems, cudaStream_t stream);

void launch_reduce_moe_slots_f32(const float* det_y_slots, float* y_accum,
                                 int M, int topk, int dim, cudaStream_t stream);

void launch_csa2_indexer_score(const __half* q_idx, const __half* k_cache, const float* weights,
                               const uint8_t* candidate_mask, float* scores_out,
                               int seqlen, int start_pos, int compress_len, int compress_ratio,
                               int n_local_heads, int head_dim, cudaStream_t stream);

void launch_csa2_select_candidates(const float* scores, uint8_t* candidate_mask,
                                   int seqlen, int start_pos, int compress_len, int compress_ratio,
                                   int topk_blocks, int block_size, cudaStream_t stream,
                                   bool use_tree = false, TreeIndexerMeta tree_meta = {});

void launch_csa2_indexer_topk(const float* scores, int32_t* topk_idxs,
                              int seqlen, int start_pos, int compress_len, int compress_ratio,
                              int topk, int offset, cudaStream_t stream);

void launch_csa2_sparse_attn_sm70(const __half* q, const __half* window_kv, int win_len,
                                  const __half* compress_kv, int comp_len,
                                  const float* attn_sink, const int32_t* topk_idxs,
                                  __half* out, int M, int H, int head_dim, int total_topk,
                                  float softmax_scale, cudaStream_t stream);

// Compute the deterministic Split-K factor used by launch_csa2_sparse_attn_sm70 (used for graph bucket keys).
int csa2_sparse_attn_splitk(int M, int H, int total_topk);

void launch_csa2_sparse_attn_sm70_dev(const __half* q, const __half* window_kv,
                                      const int* d_win_len, int fixed_win_len,
                                      const __half* compress_kv, const int* d_comp_len, int fixed_comp_len,
                                      const float* attn_sink, const int32_t* topk_idxs,
                                      __half* out, int M, int H, int head_dim,
                                      const int* d_total_topk, int fixed_sk,
                                      float softmax_scale, cudaStream_t stream);

// ---- MoE Router & SwiGLU Experts (MXFP4_BLK32, NVFP3_BLK32, and VTQ_T2..T5 Pre-Swizzled Quadpair) ----
void launch_moe_router_sm70(const __half* x, const float* w_gate,
                            const float* bias_text, const float* bias_vl,
                            const uint8_t* image_mask,
                            int32_t* out_indices, float* out_weights,
                            float* scores_scratch,
                            int M, int D, int n_experts, int topk,
                            float route_scale, cudaStream_t stream,
                            bool allow_cublas = true, bool* cublas_failed_out = nullptr);

bool launch_moe_expert_sm70(const __half* x_all, const int32_t* tok_ids, const float* tok_weights,
                            int n_tok, const uint8_t* packed_slab, DType expert_dtype,
                            float* y_accum, float* scratch_inter,
                            int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                            int layer_M, bool strict_lossless);

bool launch_moe_prequant_x_sm70(const __half* x_all, int M, int dim, DType expert_dtype, cudaStream_t stream,
                                int vtq_prefill_f16_override, bool strict_lossless, bool need_f16_scratch,
                                bool skip_blackwell = false);

bool launch_moe_expert_prequant_sm70(const int32_t* tok_ids, const float* tok_weights,
                                     int n_tok, const uint8_t* packed_slab, DType expert_dtype,
                                     float* y_accum, float* scratch_inter,
                                     int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                                     int layer_M, bool strict_lossless,
                                     const int32_t* down_tok_ids = nullptr);

struct HotExpertTask {
  const uint8_t* slab;
  int32_t tok_off;
  int32_t n_tok;
  int32_t inter_off;
};

bool launch_moe_experts_batched_sm70(const __half* x_all, const int32_t* tok_ids, const float* tok_weights,
                                     const HotExpertTask* tasks_dev, int n_tasks, int max_n_tok, DType expert_dtype,
                                     float* y_accum, float* scratch_inter,
                                     int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                                     int total_inter_rows, int M_prequant,
                                     int w2_q8_override, int layer_M,
                                     int vtq_prefill_f16_override, bool strict_lossless,
                                     const int32_t* down_tok_ids = nullptr);

// Native Volta sm_70 VTQ_T2..T5 (Pre-Swizzled [M=8 x K=128] Quadpair, dp4a + 0x6000 HMMA.884) expert dispatchers:
bool launch_moe_prequant_x_vtq_sm70(const __half* x_all, int M, int dim, cudaStream_t stream,
                                    int vtq_prefill_f16_override, bool strict_lossless,
                                    bool need_f16_scratch);

bool launch_moe_expert_vtq_sm70(const __half* x_all, const int32_t* tok_ids, const float* tok_weights,
                                int n_tok, const uint8_t* packed_slab, DType expert_dtype,
                                float* y_accum, float* scratch_inter,
                                int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                                int layer_M, int vtq_cublas_min_override,
                                int vtq_prefill_f16_override, bool strict_lossless);

bool launch_moe_expert_prequant_vtq_sm70(const int32_t* tok_ids, const float* tok_weights,
                                         int n_tok, const uint8_t* packed_slab, DType expert_dtype,
                                         float* y_accum, float* scratch_inter,
                                         int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                                         int layer_M, int vtq_cublas_min_override,
                                         int vtq_prefill_f16_override, bool strict_lossless,
                                         const int32_t* down_tok_ids = nullptr);

bool launch_moe_experts_batched_vtq_sm70(const __half* x_all, const int32_t* tok_ids, const float* tok_weights,
                                         const HotExpertTask* tasks_dev, int n_tasks, int max_n_tok,
                                         DType expert_dtype, float* y_accum, float* scratch_inter,
                                         int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                                         int total_inter_rows, int M_prequant, int layer_M,
                                         int vtq_prefill_f16_override, bool strict_lossless,
                                         const int32_t* down_tok_ids = nullptr);

// Minimum token count per VTQ expert (`nt`) to accelerate via VTQ -> FP16 -> cublasGemmEx Tensor Core (0 disables).
int vtq_cublas_min_nt();

// Whether VTQ FP16 prefill rotated activation path (`VXDS_VTQ_PREFILL_F16`, default 1) is enabled.
bool vtq_prefill_f16_enabled();

// P0-4: Per-device monotonic scratch allocation generations (bumped whenever DevQ8Scratch / DevVtqScratch reallocates).
uint64_t dev_q8_scratch_generation(int dev);
uint64_t dev_vtq_scratch_generation(int dev);

// Codex R8 P0-1 + R9 P0-2/P0-3: Pre-reserve Q8/Attn/Argmax, VTQ/FP16/Top2, & cuBLAS leases BEFORE
// submitting gated TP4 collectives, plus per-device uncommitted-gate active guard forbidding
// cudaDeviceSynchronize(), cudaMalloc(), cublasCreate(), or cublasDestroy() under a live gate!
void ds41_coll_gate_active_begin(int dev);
void ds41_coll_gate_active_end(int dev);
bool ds41_coll_gate_is_active_on_dev(int dev);
bool preallocate_dev_q8_scratch_for_step(int dev, size_t need_x_blks, size_t need_mid_blks,
                                         size_t need_attn_rows, bool need_argmax,
                                         bool strict_attn_required);
bool preallocate_dev_vtq_scratch_for_step(int dev, size_t need_x_blks, size_t need_mid_blks,
                                          size_t need_x_f16_blks, size_t need_mid_f16_blks,
                                          bool need_top2, bool strict_f16_required);
bool preallocate_ds41_cublas_lease(int dev, cudaStream_t stream, bool need_w_scratch,
                                   bool small_w_scratch = false);
bool ds41_cublas_available();
// Codex R10 P0-2 + R11 P2: Force eager CUDA 12.9 module loading (`cudaFuncGetAttributes`) of all gated
// LL8/LL16/LL128 collective kernels on `dev` at init time, returning first non-cudaSuccess error if any.
cudaError_t preload_ds41_coll_kernels(int dev);

// GPU-side [M=8 x K=128] Quadpair super-tile swizzler for cold VTQ experts (`w1 | w3 | w2`, ~25 us on V100 HBM2)
void launch_vtq_canon_to_qp_expert_sm70(DType expert_dtype, const uint8_t* src_canon, uint8_t* dst_qp,
                                        int dim, int inter_dim, cudaStream_t stream);

void launch_swiglu_clamp_f16(const __half* gate, const __half* up, __half* out,
                             int M, int inter_dim, float limit, cudaStream_t stream);

void launch_add_f32_f16_to_f16(const float* a_f32, const __half* b_f16, __half* out_f16,
                               int n, cudaStream_t stream);

// ---- Engram Gated Residual (GPU side after host-RAM gather + wkv) ----
void launch_engram_gate_add_sm70(__half* h, const __half* kv,
                                 const float* q_weight, const float* k_weight,
                                 const uint8_t* token_mask, int M, int D,
                                 float eps, float clamp_val, cudaStream_t stream);

// ---- DSpark Speculative Drafter Helpers ----
void launch_dspark_build_idxs(int32_t* topk_idxs, int start_pos, int window_size,
                              int block_size, cudaStream_t stream);

void launch_dspark_build_idxs_dev(int32_t* topk_idxs, const int* d_start_pos, int window_size,
                                  int block_size, cudaStream_t stream);

void launch_vec_add_f32(float* dst, const float* src, int n, cudaStream_t stream);
void launch_argmax_f32(const float* logits, int32_t* out_id, int vocab_size, cudaStream_t stream);

[[nodiscard]] bool launch_verify_relaxed_sm70(const float* logits, const int32_t* draft_next_dev,
                                              int32_t* out_tok_dev, int n_eval, int vocab_size,
                                              float relax_r, int32_t special_lo, int32_t special_hi,
                                              cudaStream_t stream);

void launch_dspark_confidence_dot(const __half* x_f16, const __half* markov_f16, const float* conf_w,
                                  float* out_conf, int dim, int markov_rank, cudaStream_t stream);

[[nodiscard]] bool launch_dspark_moe_gpu_sm70(const __half* x_dev, const int32_t* router_idx_dev, const float* router_w_dev,
                                              const uint8_t* const* expert_ptrs_dev, int n_experts,
                                              int B, int K, DType expert_dtype,
                                              float* y_accum, float* scratch_inter,
                                              HotExpertTask* tasks_dev, int32_t* tok_ids_dev, float* tok_wts_dev,
                                              int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                                              bool strict_lossless,
                                              float* det_y_slots_dev = nullptr,
                                              int32_t* tok_slots_dev = nullptr,
                                              uint8_t* slot_mask_dev = nullptr,
                                              uint8_t* task_tiers_dev = nullptr,
                                              int32_t* moe_counts_dev = nullptr);

// Wave B.6 + Wave 6B P0-1: Single-pass unified persistent mixed-tier VTQ All-VRAM GPU MoE dispatch
// (e.g. VTQ_T3 hot + VTQ_T2 cold) with dynamic nt<=2 dp4a vs nt>=3 HMMA specialization and zero-memset deterministic
// direct-store reduction (`det_y_slots_dev`) when supplied.
[[nodiscard]] bool launch_dspark_moe_gpu_mixed_sm70(const __half* x_dev, const int32_t* router_idx_dev, const float* router_w_dev,
                                                    const uint8_t* const* expert_ptrs_dev, const uint8_t* expert_tier_dev,
                                                    int n_experts, int B, int K, DType dtype_tier0, DType dtype_tier1,
                                                    float* y_accum, float* scratch_inter,
                                                    HotExpertTask* tasks_dev, int32_t* tok_ids_dev, float* tok_wts_dev,
                                                    int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
                                                    bool strict_lossless,
                                                    float* det_y_slots_dev = nullptr,
                                                    int32_t* tok_slots_dev = nullptr,
                                                    uint8_t* slot_mask_dev = nullptr,
                                                    uint8_t* task_tiers_dev = nullptr,
                                                    int32_t* moe_counts_dev = nullptr);

[[nodiscard]] bool launch_dspark_moe_gpu_unified_vtq_sm70(
    const __half* x_dev, const int32_t* tok_ids_dev, const float* tok_wts_dev,
    const HotExpertTask* tasks_dev, const uint8_t* task_tiers_dev,
    const int32_t* moe_counts_dev,
    int B, int K, DType dtype_tier0, DType dtype_tier1,
    float* y_accum, float* scratch_inter,
    int dim, int inter_dim, float swiglu_limit, cudaStream_t stream,
    bool strict_lossless,
    float* det_y_slots_dev = nullptr,
    const int32_t* tok_slots_dev = nullptr,
    const uint8_t* slot_mask_dev = nullptr);

void launch_dspark_markov_add_fp8_sm70(const int32_t* d_prev_tok, const __half* markov_embed,
                                       const uint8_t* w_fp8, const uint8_t* s_e8m0,
                                       float* logits_in_out, int vocab_size, int markov_rank,
                                       cudaStream_t stream);

[[nodiscard]] bool launch_dspark_markov_argmax_fp8_sm70(const int32_t* d_prev_tok, const __half* markov_embed,
                                                        const uint8_t* w_fp8, const uint8_t* s_e8m0,
                                                        const float* logits_in, int32_t* out_id,
                                                        int vocab_size, int markov_rank,
                                                        cudaStream_t stream);

void launch_dspark_markov_add_q8p_sm70(const int32_t* d_prev_tok, const __half* markov_embed,
                                       const int8_t* w_i8, const __half* s_f16,
                                       float* logits_in_out, int vocab_size, int markov_rank,
                                       cudaStream_t stream);

[[nodiscard]] bool launch_dspark_markov_argmax_q8p_sm70(const int32_t* d_prev_tok, const __half* markov_embed,
                                                        const int8_t* w_i8, const __half* s_f16,
                                                        const float* logits_in, int32_t* out_id,
                                                        int vocab_size, int markov_rank,
                                                        cudaStream_t stream);

void launch_dspark_markov_add_f16_sm70(const int32_t* d_prev_tok, const __half* markov_embed,
                                       const __half* w_f16, float* logits_in_out,
                                       int vocab_size, int markov_rank, cudaStream_t stream);

void launch_dspark_confidence_dot_indirect(const __half* x_f16, const int32_t* d_prev_tok,
                                           const __half* markov_embed, const float* conf_w,
                                           float* out_conf, int dim, int markov_rank,
                                           cudaStream_t stream);

void launch_requant_mxfp4_to_nvfp3(const uint8_t* src_mxfp4, uint8_t* dst_nvfp3,
                                   int64_t n_blocks, cudaStream_t stream);

void launch_requant_mxfp4_to_nvfp3_imatrix(const uint8_t* src_mxfp4, uint8_t* dst_nvfp3,
                                           const float* imp_cols_dev, int k_blks,
                                           int64_t n_blocks, cudaStream_t stream);

void launch_accum_sq_f16(const __half* x, double* imp_out, int M, int D, cudaStream_t stream);
void launch_accum_sq_f32(const float* x, double* imp_out, int M, int D, cudaStream_t stream);

// ---- 32L ViT Vision Tower + 3x3 Aligner ----
void launch_vit_2d_rope_f16(__half* qk, int n_h, int n_w, int n_heads, int head_dim,
                            float theta, cudaStream_t stream);

void launch_vit_sdpa_f16(const __half* qkv, __half* out, int n_tokens, int n_heads,
                         int head_dim, cudaStream_t stream);

void launch_vit_swiglu_f16(const __half* gate_up, __half* out, int n_tokens, int inter_dim,
                           cudaStream_t stream);

void launch_vit_aligner_unfold_f16(const __half* x, __half* out, int n_h, int n_w,
                                   int vision_dim, int downsample, cudaStream_t stream);

void launch_gelu_f16(__half* x, int n, cudaStream_t stream);

void launch_add_f16_inplace(__half* dst, const __half* src, int n, cudaStream_t stream);

// ---- NVLink 2.0 4-GPU P2P AllReduce (TP+EP-4) & PIX 2-GPU P2P AllReduce (TP+EP-2) ----
struct ExtraF32Ptrs {
  const float* p[5] = {};
  int n = 0;
};

void launch_p2p_allreduce_f16_4(const __half* src0, const __half* src1,
                                const __half* src2, const __half* src3,
                                __half* dst, int n, cudaStream_t stream);

void launch_p2p_allreduce_f32_to_f16_4(const float* src0, const float* src1,
                                       const float* src2, const float* src3,
                                       __half* dst, int n, cudaStream_t stream);

void launch_p2p_allreduce_f16_4_mhc_post(const __half* src0, const __half* src1,
                                         const __half* src2, const __half* src3,
                                         const __half* residual, const float* post, const float* comb,
                                         __half* y, int M, int D, cudaStream_t stream);

void launch_p2p_allreduce_f32_4_mhc_post(const float* src0, const float* src1,
                                         const float* src2, const float* src3,
                                         const __half* residual, const float* post, const float* comb,
                                         __half* y, int M, int D, cudaStream_t stream,
                                         const float* extra_f32 = nullptr,
                                         ExtraF32Ptrs extra_multi = {});

void launch_p2p_allreduce_f16_2_mhc_post(const __half* src0, const __half* src1,
                                         const __half* residual, const float* post, const float* comb,
                                         __half* y, int M, int D, cudaStream_t stream);

void launch_p2p_allreduce_f32_2_mhc_post(const float* src0, const float* src1,
                                         const __half* residual, const float* post, const float* comb,
                                         __half* y, int M, int D, cudaStream_t stream,
                                         const float* extra_f32 = nullptr,
                                         ExtraF32Ptrs extra_multi = {});

// ---- Wave 3B / B.4: Zero-Fence Direct-PUSH LL8 & LL128_BF16 NVLink 2.0 4-GPU Fused AllReduce + mHC Post-Update ----
inline constexpr int kLl8Slots = 4;

void launch_ll8_allreduce_f16_4_mhc_post(
    int my_rank, const __half* local_src, uint2* const peer_ll8[4],
    int slot_idx, uint32_t flag_val,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const uint64_t* d_coll_gate = nullptr, uint32_t coll_gen = 0u);

void launch_ll8_allreduce_f32_4_mhc_post(
    int my_rank, const float* local_src, uint2* const peer_ll8[4],
    int slot_idx, uint32_t flag_val,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32 = nullptr,
    ExtraF32Ptrs extra_multi = {},
    const uint64_t* d_coll_gate = nullptr, uint32_t coll_gen = 0u);

// Wave B.4: 128 B NVLink cacheline LL128 protocol (120 B payload = 60 FP16/BF16 elems + 8 B dual-sector flag).
// Reuses existing `d_ll8_buf` storage (2.80 MiB <= 10.48 MiB) for 3.75x less NVLink FFN AR traffic vs LL8 FP32!
void launch_ll128_allreduce_f16_4_mhc_post(
    int my_rank, const __half* local_src, uint4* const peer_ll128[4],
    int slot_idx, uint32_t flag_val,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const uint64_t* d_coll_gate = nullptr, uint32_t coll_gen = 0u);

void launch_ll128_allreduce_f32_4_mhc_post(
    int my_rank, const float* local_src, uint4* const peer_ll128[4],
    int slot_idx, uint32_t flag_val, bool use_bf16,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32 = nullptr,
    ExtraF32Ptrs extra_multi = {},
    const uint64_t* d_coll_gate = nullptr, uint32_t coll_gen = 0u);

// ---- Extreme Squeeze: Bit-Exact 0-ULP Lossless LL16 Tile-Release-Acquire NVLink 2.0 4-GPU Collective ----
// Pushes full 128-bit `uint4` raw FP16/FP32 tiles via `st.global.wt.v4.u32` + `fence.acq_rel.sys` +
// `st.release.sys.global.u32` (1 flag per 512 B warp tile = 0.78% overhead vs 100% in LL8, 2.0x less wire traffic)
// with `ld.acquire.sys.global.u32` + `ld.global.cg.v4.u32` and strict canonical r=0..3 FP32 accumulation (0-ULP).
// Fits inside existing `d_ll8_buf` allocation (330 KiB/plane <= 655 KiB/plane).
void launch_ll16_allreduce_f16_4_mhc_post(
    int my_rank, const __half* local_src, uint4* const peer_ll16[4],
    int slot_idx, uint32_t flag_val,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const uint64_t* d_coll_gate = nullptr, uint32_t coll_gen = 0u);

void launch_ll16_allreduce_f32_4_mhc_post(
    int my_rank, const float* local_src, uint4* const peer_ll16[4],
    int slot_idx, uint32_t flag_val,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32 = nullptr,
    ExtraF32Ptrs extra_multi = {},
    const uint64_t* d_coll_gate = nullptr, uint32_t coll_gen = 0u);

// Device-side flag variants for zero-recapture CUDA Graph replay (reads `*d_flag + flag_add` & derives slot `(flag-1)&3`).
void launch_ll16_allreduce_f16_4_mhc_post_devflag(
    int my_rank, const __half* local_src, uint4* const peer_ll16[4],
    const uint32_t* d_flag_val, uint32_t flag_add,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const uint64_t* d_coll_gate = nullptr, const uint32_t* d_coll_gen = nullptr);

void launch_ll16_allreduce_f32_4_mhc_post_devflag(
    int my_rank, const float* local_src, uint4* const peer_ll16[4],
    const uint32_t* d_flag_val, uint32_t flag_add,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32 = nullptr,
    ExtraF32Ptrs extra_multi = {},
    const uint64_t* d_coll_gate = nullptr, const uint32_t* d_coll_gen = nullptr);

// Clean-Room MIT 128-bit Lamport Zero-Barrier Sentinel 4-GPU NVLink AllReduce (0-ULP IEEE-754 lossless):
// Reuses existing `d_ll8_buf` (7.50 MiB <= 10.0 MiB, ZERO extra VRAM!), 100% wire efficiency (4x FP32 / 8x FP16
// per 16B uint4), single STG.E.128 / LDG.E.128 NVLink ops, immediate consumer-side sentinel reset (0 extra barriers!).
void launch_lamport_init_4(uint4* buf, cudaStream_t stream);

void launch_lamport_allreduce_f16_4_mhc_post(
    int my_rank, const __half* local_src, uint4* const peer_buf[4],
    int slot_idx, uint32_t flag_val,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const uint64_t* d_coll_gate = nullptr, uint32_t coll_gen = 0u);

void launch_lamport_allreduce_f32_4_mhc_post(
    int my_rank, const float* local_src, uint4* const peer_buf[4],
    int slot_idx, uint32_t flag_val,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32 = nullptr,
    ExtraF32Ptrs extra_multi = {},
    const uint64_t* d_coll_gate = nullptr, uint32_t coll_gen = 0u);

void launch_lamport_allreduce_f16_4_mhc_post_devflag(
    int my_rank, const __half* local_src, uint4* const peer_buf[4],
    const uint32_t* d_flag_val, uint32_t flag_add,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const uint64_t* d_coll_gate = nullptr, const uint32_t* d_coll_gen = nullptr);

void launch_lamport_allreduce_f32_4_mhc_post_devflag(
    int my_rank, const float* local_src, uint4* const peer_buf[4],
    const uint32_t* d_flag_val, uint32_t flag_add,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32 = nullptr,
    ExtraF32Ptrs extra_multi = {},
    const uint64_t* d_coll_gate = nullptr, const uint32_t* d_coll_gen = nullptr);

// Wave 6A: 2-Rank Bit-Exact 0-ULP LL16 Dual-u64 Collective for PreTp2 (L0..7) CUDA Graphs (strict IOMMU P2P-guarded).
void launch_ll16_allreduce_f16_2_mhc_post(
    int my_rank, const __half* local_src, uint4* const peer_ll16[2],
    int slot_idx, uint32_t flag_val,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const uint64_t* d_coll_gate = nullptr, uint32_t coll_gen = 0u);

void launch_ll16_allreduce_f32_2_mhc_post(
    int my_rank, const float* local_src, uint4* const peer_ll16[2],
    int slot_idx, uint32_t flag_val,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32 = nullptr,
    ExtraF32Ptrs extra_multi = {},
    const uint64_t* d_coll_gate = nullptr, uint32_t coll_gen = 0u);

void launch_ll16_allreduce_f16_2_mhc_post_devflag(
    int my_rank, const __half* local_src, uint4* const peer_ll16[2],
    const uint32_t* d_flag_val, uint32_t flag_add,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const uint64_t* d_coll_gate = nullptr, const uint32_t* d_coll_gen = nullptr);

void launch_ll16_allreduce_f32_2_mhc_post_devflag(
    int my_rank, const float* local_src, uint4* const peer_ll16[2],
    const uint32_t* d_flag_val, uint32_t flag_add,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32 = nullptr,
    ExtraF32Ptrs extra_multi = {},
    const uint64_t* d_coll_gate = nullptr, const uint32_t* d_coll_gen = nullptr);

void launch_ll128_allreduce_f32_2_mhc_post(
    int my_rank, const float* local_src, uint4* const peer_ll128[2],
    int slot_idx, uint32_t flag_val, bool use_bf16,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32 = nullptr,
    ExtraF32Ptrs extra_multi = {},
    const uint64_t* d_coll_gate = nullptr, uint32_t coll_gen = 0u);

void launch_ll128_allreduce_f32_2_mhc_post_devflag(
    int my_rank, const float* local_src, uint4* const peer_ll128[2],
    const uint32_t* d_flag_val, uint32_t flag_add, bool use_bf16,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32 = nullptr,
    ExtraF32Ptrs extra_multi = {},
    const uint64_t* d_coll_gate = nullptr, const uint32_t* d_coll_gen = nullptr);

void launch_ll8_allreduce_f16_4_mhc_post_devflag(
    int my_rank, const __half* local_src, uint2* const peer_ll8[4],
    const uint32_t* d_flag_val, uint32_t flag_add,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const uint64_t* d_coll_gate = nullptr, const uint32_t* d_coll_gen = nullptr);

void launch_ll8_allreduce_f32_4_mhc_post_devflag(
    int my_rank, const float* local_src, uint2* const peer_ll8[4],
    const uint32_t* d_flag_val, uint32_t flag_add,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32 = nullptr,
    ExtraF32Ptrs extra_multi = {},
    const uint64_t* d_coll_gate = nullptr, const uint32_t* d_coll_gen = nullptr);

void launch_ll128_allreduce_f16_4_mhc_post_devflag(
    int my_rank, const __half* local_src, uint4* const peer_ll128[4],
    const uint32_t* d_flag_val, uint32_t flag_add,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const uint64_t* d_coll_gate = nullptr, const uint32_t* d_coll_gen = nullptr);

void launch_ll128_allreduce_f32_4_mhc_post_devflag(
    int my_rank, const float* local_src, uint4* const peer_ll128[4],
    const uint32_t* d_flag_val, uint32_t flag_add, bool use_bf16,
    const __half* residual, const float* post, const float* comb,
    __half* y, int M, int D, cudaStream_t stream,
    const float* extra_f32 = nullptr,
    ExtraF32Ptrs extra_multi = {},
    const uint64_t* d_coll_gate = nullptr, const uint32_t* d_coll_gen = nullptr);

// ---- Wave 7B / A.1-A.2: M<=16 Training-Free TreeSpark (arXiv:2609.22098) & General Tree Kernels ----
struct TreeWindowMeta {
  int8_t depth[Config::kMaxSpecWindow];
  uint16_t anc_mask[Config::kMaxSpecWindow];
};

struct TreeCompR2Meta {
  int8_t pair_a[Config::kMaxSpecWindow];
  int8_t pair_b[Config::kMaxSpecWindow];
  int n_pairs;
};

struct TreeCommitMeta {
  int8_t src_idx[Config::kMaxSpecWindow];
  int count;
};

struct Top2Out {
  int32_t id1;
  int32_t id2;
  float val1;
  float val2;
};

struct Top4ZOut {
  int32_t id[4];
  float val[4];
  float max_val;
  float lse_sum;  // sum_v exp((logit[v] - max_val) * inv_temp)
};

// Top-32 local/global logits candidate packet for Zero-Sync GPU T > 0.0f nucleus sampling (eliminates 517 KB D2H loop!)
struct Top32SampleOut {
  int32_t id[32];
  float val[32];
};

// On-GPU Best-First TreeSpark (arXiv:2609.22098) state (1.2 KiB, zero host sync during tree expansion!)
struct GpuTreeSparkState {
  int32_t tok[Config::kMaxSpecWindow];
  int8_t parent[Config::kMaxSpecWindow];
  int8_t depth[Config::kMaxSpecWindow];
  float log_prob[Config::kMaxSpecWindow];
  float conf[Config::kMaxSpecWindow];
  int32_t M;
  int32_t cand_tok[64];
  int8_t cand_parent[64];
  int8_t cand_depth[64];
  float cand_score[64];
  int32_t n_cand;
  int32_t exp_tok;
  int32_t exp_depth;
  int32_t exp_node_idx;
  int32_t prim_count;
};

struct GpuTreeSparkResult {
  int32_t tok[Config::kMaxSpecWindow];
  int8_t parent[Config::kMaxSpecWindow];
  float conf[Config::kMaxSpecWindow];
  float log_prob[Config::kMaxSpecWindow];
  int32_t M;
};

struct TreeChildrenMeta {
  int32_t child[Config::kMaxSpecWindow][Config::kMaxSpecWindow];
  int8_t n_child[Config::kMaxSpecWindow];
};

// Device-side parameter packets for zero-recapture CUDA Graph replay across decode/verify steps.
struct DsparkGraphArgs {
  int32_t last_token_id;
  int32_t last_pos;
  int32_t actual_seed_pos;
  int32_t total_k;
  int32_t seed_take;
  uint32_t ll_attn_flags[Config::kNumMtpLayers];
  uint32_t ll_ffn_flags[Config::kNumMtpLayers];
  uint32_t top4z_flag_base;
  uint32_t top2_flag_base;
  uint32_t coll_gen;
};

struct BackboneLayerGraphArgs {
  int32_t start_pos;
  int32_t win_len;
  int32_t win_cols;
  int32_t comp_len;
  int32_t topk_k;
  int32_t total_topk;
  int32_t topk_delta;
  int32_t max_depth;
  int32_t prev_comp;
  int32_t prev_comp_pos;
  int32_t new_comp;
  uint32_t ll_attn_flag;
  uint32_t ll_ffn_flag;  // Keep adjacent to `coll_gen` for single 8-byte Zero-Cold H2D copy!
  uint32_t coll_gen;
  uint64_t pos_offs_packed;
  uint64_t comp_rope_offs;
  TreeWindowMeta twm;
  TreeIndexerMeta idxm;
  TreeCompR2Meta r2m;
};

void launch_window_kv_gather_and_idxs_tree(const __half* kv_in, const __half* window_kv_cache,
                                           __half* win_spec_kv, __half* win_cat, int32_t* window_idxs,
                                           TreeWindowMeta meta, int M, int max_depth, int start_pos,
                                           int window_size, int head_dim, cudaStream_t stream);

void launch_window_kv_gather_and_idxs_tree_dev(const __half* kv_in, const __half* window_kv_cache,
                                               __half* win_spec_kv, __half* win_cat, int32_t* window_idxs,
                                               const BackboneLayerGraphArgs* d_args, int M,
                                               int window_size, int head_dim, cudaStream_t stream);

void launch_window_kv_commit_tree(const __half* win_spec_kv, __half* window_kv_cache,
                                  TreeCommitMeta meta, int start_pos, int window_size, int head_dim,
                                  cudaStream_t stream);

void launch_csa2_compress_r2_tree(const float* kv_f32, const float* sc_f32, const float* norm_w,
                                  const float* kv_state, const float* score_state,
                                  float* comp_spec_kv, float* comp_spec_sc,
                                  __half* out_latent, TreeCompR2Meta meta,
                                  int M, int head_dim, float norm_eps, cudaStream_t stream);

void launch_csa2_compress_r2_tree_dev(const float* kv_f32, const float* sc_f32, const float* norm_w,
                                      const float* kv_state, const float* score_state,
                                      float* comp_spec_kv, float* comp_spec_sc,
                                      __half* out_latent, const BackboneLayerGraphArgs* d_args,
                                      int M, int head_dim, float norm_eps, cudaStream_t stream);

void launch_csa2_select_candidates_dev(const float* scores, uint8_t* candidate_mask,
                                       int seqlen, const BackboneLayerGraphArgs* d_args,
                                       int compress_ratio, int topk_blocks, int block_size,
                                       bool use_tree, cudaStream_t stream);

void launch_csa2_commit_tree_kv(__half* compress_kv, __half* index_k,
                                TreeCommitMeta kv_meta, int prev_comp, int head_dim, int idx_dim,
                                const float* comp_spec_kv, const float* comp_spec_sc,
                                float* kv_state, float* score_state, int carry_node,
                                cudaStream_t stream);

void launch_csa2_indexer_score_tree(const __half* q_idx, const __half* k_cache, const float* weights,
                                    const uint8_t* candidate_mask, float* scores_out,
                                    TreeIndexerMeta meta, int M, int compress_len,
                                    int n_local_heads, int head_dim, cudaStream_t stream);

void launch_csa2_indexer_topk_tree(const float* scores, int32_t* topk_idxs,
                                   int M, int compress_len, int topk, int offset, cudaStream_t stream);

// Extreme Squeeze Pillar 3: Device-arg CUDA Graph variants for Index-Source layers (L24, L28, L32, L36).
void launch_csa2_indexer_score_dev(const __half* q_idx, const __half* k_cache, const float* weights,
                                   const uint8_t* candidate_mask, float* scores_out,
                                   int seqlen, const BackboneLayerGraphArgs* d_args, int comp_cap_bucket,
                                   bool use_tc, int compress_ratio, int n_local_heads, int head_dim,
                                   cudaStream_t stream);

void launch_csa2_indexer_score_tree_dev(const __half* q_idx, const __half* k_cache, const float* weights,
                                        const uint8_t* candidate_mask, float* scores_out,
                                        int M, const BackboneLayerGraphArgs* d_args, int comp_cap_bucket,
                                        bool use_tc, int n_local_heads, int head_dim, cudaStream_t stream);

void launch_csa2_indexer_topk_dev(const float* scores, int32_t* topk_idxs,
                                  int seqlen, const BackboneLayerGraphArgs* d_args,
                                  int compress_ratio, cudaStream_t stream);

void launch_csa2_indexer_topk_tree_dev(const float* scores, int32_t* topk_idxs,
                                       int M, const BackboneLayerGraphArgs* d_args, cudaStream_t stream);

[[nodiscard]] bool launch_dspark_markov_top2_fp8_sm70(const int32_t* d_prev_tok, const __half* markov_embed,
                                                      const uint8_t* w_fp8, const uint8_t* s_e8m0,
                                                      const float* logits_in, Top2Out* out_top2, int32_t* out_id1,
                                                      int vocab_size, int markov_rank, cudaStream_t stream,
                                                      int vocab_offset = 0);

[[nodiscard]] bool launch_dspark_markov_top2_f16_sm70(const int32_t* d_prev_tok, const __half* markov_embed,
                                                      const __half* w_f16,
                                                      const float* logits_in, Top2Out* out_top2, int32_t* out_id1,
                                                      int vocab_size, int markov_rank, cudaStream_t stream,
                                                      int vocab_offset = 0);

[[nodiscard]] bool launch_dspark_markov_top2_q8p_sm70(const int32_t* d_prev_tok, const __half* markov_embed,
                                                      const int8_t* w_i8, const __half* s_f16,
                                                      const float* logits_in, Top2Out* out_top2, int32_t* out_id1,
                                                      int vocab_size, int markov_rank, cudaStream_t stream,
                                                      int vocab_offset = 0);

void launch_p2p_merge_top2_4(const Top2Out* p0, const Top2Out* p1,
                             const Top2Out* p2, const Top2Out* p3,
                             Top2Out* out_top2, int32_t* out_id1, cudaStream_t stream);

// Wave 5B: Zero-Fence Direct-Push LL8 NVLink 2.0 4-GPU Top-2 Merge (32 slots * 4 ranks * 4 uint2 = 4 KB/GPU!)
inline constexpr int kTop2Ll8Slots = 32;

void launch_ll8_merge_top2_4(int my_rank, const Top2Out* local_top2,
                             uint2* const peer_top2_ll8[4],
                             int slot_idx, uint32_t flag_val,
                             Top2Out* out_top2, int32_t* out_id1, cudaStream_t stream,
                             const uint64_t* d_coll_gate = nullptr, uint32_t coll_gen = 0u);

void launch_ll8_merge_top2_4_devflag(int my_rank, const Top2Out* local_top2,
                                     uint2* const peer_top2_ll8[4],
                                     const uint32_t* d_flag_base, uint32_t flag_add,
                                     Top2Out* out_top2, int32_t* out_id1, cudaStream_t stream,
                                     const uint64_t* d_coll_gate = nullptr, const uint32_t* d_coll_gen = nullptr);

// Wave A.2: Training-Free TreeSpark (arXiv:2609.22098) Zero-Sync GPU Best-First Expansion & Zero-Sync T>0 Sampling
inline constexpr int kTop4ZLl8Slots = 32;
inline constexpr int kTop4ZWords = 10;  // 4 ids + 4 vals + max_val + lse_sum

void launch_treespark_init(GpuTreeSparkState* st, int32_t seed_tok, cudaStream_t stream);
void launch_treespark_init_dev(GpuTreeSparkState* st, const int32_t* d_seed_tok, cudaStream_t stream);

[[nodiscard]] bool launch_dspark_markov_top4z_fp8_sm70(const GpuTreeSparkState* st, const __half* markov_embed,
                                                       const uint8_t* w_fp8, const uint8_t* s_e8m0,
                                                       const float* logits_all, Top4ZOut* out_top4z,
                                                       int vocab_size, int markov_rank, float inv_temp,
                                                       cudaStream_t stream, int vocab_offset = 0);

[[nodiscard]] bool launch_dspark_markov_top4z_f16_sm70(const GpuTreeSparkState* st, const __half* markov_embed,
                                                       const __half* w_f16,
                                                       const float* logits_all, Top4ZOut* out_top4z,
                                                       int vocab_size, int markov_rank, float inv_temp,
                                                       cudaStream_t stream, int vocab_offset = 0);

[[nodiscard]] bool launch_dspark_markov_top4z_q8p_sm70(const GpuTreeSparkState* st, const __half* markov_embed,
                                                       const int8_t* w_i8, const __half* s_f16,
                                                       const float* logits_all, Top4ZOut* out_top4z,
                                                       int vocab_size, int markov_rank, float inv_temp,
                                                       cudaStream_t stream, int vocab_offset = 0);

void launch_p2p_merge_top4z_4(const Top4ZOut* p0, const Top4ZOut* p1,
                              const Top4ZOut* p2, const Top4ZOut* p3,
                              Top4ZOut* out_top4z, cudaStream_t stream);

void launch_ll8_merge_top4z_4(int my_rank, const Top4ZOut* local_top4z,
                              uint2* const peer_top4z_ll8[4],
                              int slot_idx, uint32_t flag_val,
                              Top4ZOut* out_top4z, cudaStream_t stream,
                              const uint64_t* d_coll_gate = nullptr, uint32_t coll_gen = 0u);

void launch_ll8_merge_top4z_4_devflag(int my_rank, const Top4ZOut* local_top4z,
                                      uint2* const peer_top4z_ll8[4],
                                      const uint32_t* d_flag_base, uint32_t flag_add,
                                      Top4ZOut* out_top4z, cudaStream_t stream,
                                      const uint64_t* d_coll_gate = nullptr, const uint32_t* d_coll_gen = nullptr);

void launch_treespark_step(GpuTreeSparkState* st, const Top4ZOut* top4z,
                           const __half* x_norm_all, const __half* markov_embed, const float* conf_w,
                           int B, int M_budget, int dim, int markov_rank, float inv_temp,
                           int32_t eos_id, float min_log_prob, cudaStream_t stream, int min_m = 3);

void launch_treespark_finalize(GpuTreeSparkState* st, GpuTreeSparkResult* out_res,
                               int M_budget, float min_log_prob, cudaStream_t stream, int min_m = 3);

// Zero-Sync GPU T > 0.0f Linear Drafting (Top-32 exact nucleus/top-p sampling on GPU; 0 D2H syncs per step!)
[[nodiscard]] bool launch_dspark_markov_top32_fp8_sm70(const int32_t* d_prev_tok, const __half* markov_embed,
                                                       const uint8_t* w_fp8, const uint8_t* s_e8m0,
                                                       const float* logits_in, Top32SampleOut* out_top32,
                                                       int vocab_size, int markov_rank, cudaStream_t stream,
                                                       int vocab_offset = 0);

[[nodiscard]] bool launch_dspark_markov_top32_f16_sm70(const int32_t* d_prev_tok, const __half* markov_embed,
                                                       const __half* w_f16,
                                                       const float* logits_in, Top32SampleOut* out_top32,
                                                       int vocab_size, int markov_rank, cudaStream_t stream,
                                                       int vocab_offset = 0);

[[nodiscard]] bool launch_dspark_markov_top32_q8p_sm70(const int32_t* d_prev_tok, const __half* markov_embed,
                                                       const int8_t* w_i8, const __half* s_f16,
                                                       const float* logits_in, Top32SampleOut* out_top32,
                                                       int vocab_size, int markov_rank, cudaStream_t stream,
                                                       int vocab_offset = 0);

void launch_sample_top32_gpu(const Top32SampleOut* top32, int32_t* out_id,
                             float temperature, float top_p, uint64_t seed, cudaStream_t stream);

void launch_p2p_merge_sample_top32_4(const Top32SampleOut* p0, const Top32SampleOut* p1,
                                     const Top32SampleOut* p2, const Top32SampleOut* p3,
                                     int32_t* out_id, float temperature, float top_p,
                                     uint64_t seed, cudaStream_t stream);

[[nodiscard]] bool launch_verify_tree_relaxed_sm70(const float* logits, TreeChildrenMeta meta,
                                                   int32_t* out_tok_dev, int n_eval, int vocab_size,
                                                   float relax_r, int32_t special_lo, int32_t special_hi,
                                                   cudaStream_t stream);

struct VerifyShardPart {
  float max_val;
  int32_t max_idx;
  int32_t cnt[Config::kMaxSpecWindow];
  float cand_zt[Config::kMaxSpecWindow];
};

[[nodiscard]] bool launch_verify_tree_relaxed_shard_sm70(const float* logits0, const float* logits1,
                                                         const float* logits2, const float* logits3,
                                                         int my_rank, int v_shard, int vocab_total,
                                                         TreeChildrenMeta meta, VerifyShardPart* out_part_dev,
                                                         int n_eval, float relax_r,
                                                         int32_t special_lo, int32_t special_hi,
                                                         cudaStream_t stream);

void launch_verify_tree_relaxed_p2p4_merge_sm70(const VerifyShardPart* p0, const VerifyShardPart* p1,
                                                const VerifyShardPart* p2, const VerifyShardPart* p3,
                                                TreeChildrenMeta meta, int32_t* out_tok_dev,
                                                int n_eval, int vocab_total, float relax_r,
                                                int32_t special_lo, int32_t special_hi,
                                                cudaStream_t stream);

void launch_compact_rows_f16(__half* buf, TreeCommitMeta meta, int row_elems, cudaStream_t stream);

void launch_concat_attn_idxs(const int32_t* win_idxs, int win_cols,
                             const int32_t* topk_idxs, int topk_k,
                             int32_t* full_idxs, int seqlen, cudaStream_t stream,
                             int topk_idx_delta = 0);

void launch_concat_attn_idxs_dev(const int32_t* win_idxs, const int32_t* topk_idxs,
                                 int32_t* full_idxs, int seqlen,
                                 const BackboneLayerGraphArgs* d_args, cudaStream_t stream);

void launch_add_f16_to_f32_inplace(float* dst_f32, const __half* src_f16, int n, cudaStream_t stream);

// Wave 6B P0-1 / P1-2: Zero-memset masked & compacted-index deterministic MoE slot reducers (strict canonical k=0..topk-1 order).
void launch_reduce_moe_slots_masked_f32(const float* det_y_slots, const uint8_t* slot_mask,
                                        float* y_accum, int M, int topk, int dim, cudaStream_t stream);

void launch_reduce_moe_slots_indexed_f32(const float* det_y_slots, const int32_t* slot_to_row,
                                         float* y_accum, int M, int topk, int dim, cudaStream_t stream);

// Wave 6C Fix 2B: Zero-P2P local-shard FP32 argmax for 2..4 GPU serial-PP sharded Target FP16 lm_head (epyc2).
[[nodiscard]] bool launch_sharded_argmax_local_f32(const float* local_logits, int row_begin, int local_rows,
                                                   int n_eval, Ds41ShardedArgmaxPart* out_parts_dev,
                                                   cudaStream_t stream);

}  // namespace vx::ds41::kern
