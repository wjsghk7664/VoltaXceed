// SPDX-License-Identifier: MIT
#pragma once
// Hy4.1-flash (`hy_v4_flash`) Multi-Architecture CUDA Kernel Interface.
// Native optimized across ALL 5 architectures:
//   - Volta     (sm_70):  HMMA.884 + DirectRegBook VTQ + Q8P_BLK32 + Split-K Absorbed MLA
//   - Turing    (sm_75):  IMMA.8816 (m8n8k16.s8) + HMMA.1688 (m16n8k8) (<= 32 KiB SMEM/CTA)
//   - Ampere    (sm_80/86): IMMA.16832 + HMMA.16816 + FITQ 1.0 + VTQ
//   - Ada       (sm_89):  IMMA.16832 + FP8 E4M3 prefill + 17.7 MiB SWA L2 Persistence Pinning
//   - Blackwell (sm_120a): IMMA.16832 / HMMA.16816 + 5th-Gen MXFP8 VTQ + FITQ 1.0
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace vx::hy4::kern {

// ---- 1. iHC (4-Stream Identity Hyper-Connections — NO Sinkhorn) ----
// Broadcast [M, D] FP16 embeddings identically to all 4 streams h4[M, 4, D] FP32.
void launch_ihc_broadcast(const __half* emb_f16, float* h4_f32, int M, int D, cudaStream_t stream);

// Compute flat_norm = rms_norm(h4 [M, 4*D], eps) -> mix = flat_norm @ hc_fn^T -> pre[M, 4] & post[M, 4],
// collapse x = sum_c pre[c] * h4[c], RMSNorm(x, norm_w, eps) -> out_x_f16 [M, D].
void launch_ihc_pre_rmsnorm(const float* h4_f32,
                            const float* hc_fn_8x4D,
                            const float* hc_base_8,
                            const float* hc_scale_2,
                            const float* norm_w_D,
                            __half* out_x_f16,
                            float* out_post_Mx4,
                            float* scratch_pre_Mx4,
                            int M, int D, float eps, cudaStream_t stream,
                            float* scratch_part_f32 = nullptr);
// Fused iHC pre + RMSNorm + Q8P activation quantization (eliminates 84 quant launches/tok on M==1!).
void launch_ihc_pre_rmsnorm_q8p(const float* h4_f32,
                                const float* hc_fn_8x4D,
                                const float* hc_base_8,
                                const float* hc_scale_2,
                                const float* norm_w_D,
                                __half* out_x_f16,
                                float* out_post_Mx4,
                                float* scratch_pre_Mx4,
                                int M, int D, float eps, cudaStream_t stream);

// Redistribute sublayer output into 4 streams: h4[m, c, d] += post[m, c] * sub[m, d].
void launch_ihc_post_add_f16(float* h4_f32, const __half* sub_f16, const float* post_Mx4,
                             int M, int D, cudaStream_t stream);

// Fused post-norm RMSNorm + iHC 4-stream post-add (eliminates 84 kernel launches & HBM round-trips/step!)
void launch_rmsnorm_ihc_post_add_f16(float* h4_Mx4xD, const __half* sub_MxD,
                                     const float* norm_w_D, const float* post_Mx4,
                                     int M, int D, float eps, cudaStream_t stream);
void launch_ihc_post_add_f32(float* h4_f32, const float* sub_f32, const float* post_Mx4,
                             int M, int D, cudaStream_t stream);
// Fused post-sublayer RMSNorm + 4-stream iHC post add (eliminates intermediate write/read & 84 launches/tok!).

// Final collapse + output_norm: h4 [M, 4, D] -> output_hc_{fn[4,4D],base[4],scale[1]} -> output_norm -> out_h_f16 [M, D].
void launch_ihc_final_head(const float* h4_f32,
                           const float* hc_fn_4x4D,
                           const float* hc_base_4,
                           const float* hc_scale_1,
                           const float* output_norm_D,
                           __half* out_h_f16,
                           float* scratch_pre_Mx4,
                           int M, int D, float eps, cudaStream_t stream,
                           float* scratch_part_f32 = nullptr);

// ---- 2. 0-VRAM Engram GPU Post-Gather Kernels (ENGRAM_EPS = 1.1920929e-7f) ----
// Per-head RMSNorm(ENGRAM_EPS) * lookup_norm[16, 96], zeroed if valid[m] == 0 -> out_r_f16 [M, 1536].
void launch_engram_lookup_norm(const float* raw_rows_f32,
                               const float* lookup_norm_16x96,
                               const float* valid_M,
                               __half* out_r_f16,
                               int M, cudaStream_t stream);

// Fused bias add + 4-stream norm/dot/gate + value norm/gamma + per-channel hc_scale + zero-dead-AFTER-bias -> h4 += delta.
void launch_engram_gate_delta(float* h4_f32,
                              const __half* kv_f16_Mx5xD,
                              const float* kv_b_5xD,
                              const float* egate_4xD,
                              const float* pre_gamma_D,
                              const float* hc_scale_4xD,
                              const float* valid_M,
                              int M, int D, cudaStream_t stream);

// ---- 3. Basic Norms, Activations & Consecutive-Pair Trailing-64 RoPE ----
void launch_rmsnorm_f16(const __half* x, const float* w, __half* y, int M, int D, float eps, cudaStream_t stream);
void launch_rmsnorm_f16_inplace(__half* x, const float* w, int M, int D, float eps, cudaStream_t stream);
// Fused in-place RMSNorm + Q8P activation quantization (eliminates 42 quant launches/tok on attn_q_a_norm!).
void launch_rmsnorm_f16_inplace_q8p(__half* x, const float* w, int M, int D, float eps, cudaStream_t stream);
void launch_rmsnorm_kv_split(const __half* kv_a_Mx576, const float* kv_norm_512,
                             __half* out_kv_Mx576, int M, int kv_lora, int rope_dim, float eps,
                             cudaStream_t stream);

// Consecutive-pair (GPTJ-style) RoPE applied in-place to trailing `rope_dim` (64) dims of [M, H, head_dim].
// `positions_dev` has length M (per-row token position).
void launch_rope_trailing64_f16(__half* x, const int32_t* positions_dev,
                                int M, int H, int head_dim, int rope_dim,
                                float theta, cudaStream_t stream);

// Elementwise gate: o[m, j] = o[m, j] * sigmoid(g[m, j]).
void launch_apply_sigmoid_gate_f16(__half* o, const __half* g, int total_elems, cudaStream_t stream);

// SwiGLU activation: out[i] = silu(g[i]) * u[i], optionally clamped (g=min(g,lim), u=clamp(u,-lim,lim)).
void launch_swiglu_f16(const __half* gate, const __half* up, __half* out,
                       int total_elems, float limit, cudaStream_t stream);

void launch_add_f16(__half* dst, const __half* a, const __half* b, int total_elems, cudaStream_t stream);
void launch_add_f32_to_f16(const float* a_f32, const __half* b_f16, __half* out_f16, int total_elems, cudaStream_t stream);
void launch_f16_to_f32(const __half* src, float* dst, int total_elems, cudaStream_t stream);
void launch_f32_to_f16(const float* src, __half* dst, int total_elems, cudaStream_t stream);

// ---- 4. All-5-Arch Linear Projections (Q8P_BLK32, BF16, F32, Q4_K, Batched Head GEMM) ----
// Planar Q8_0 (int8 W[N, K], __half S[N, K/32]):
//   sm_70 -> Volta HMMA.884 / uint4 GEMV; sm_75 -> Turing IMMA.8816 (<=32KB SMEM);
//   sm_80/86/89/120a -> Ampere/Ada/Blackwell IMMA.16832 + dp4a GEMV.
void launch_linear_q8p(const __half* A, const int8_t* W_i8, const __half* S_f16,
                       __half* C, int M, int N, int K, int cc, cudaStream_t stream);

// Shared-activation pre-quantize + pre-quantized Q8P GEMV/GEMM (avoids re-quantizing shared sc_x / sc_qr!).
void launch_quant_act_q8p(const __half* A, int M, int K, cudaStream_t stream);
void launch_linear_q8p_prequant(const __half* A_fallback, const int8_t* W_i8, const __half* S_f16,
                                __half* C, int M, int N, int K, int cc, cudaStream_t stream);

struct Q8PMultiTarget {
  const int8_t* w_i8;
  const __half* s_f16;
  __half* c_out;
  int N;
};
// Fused multi-matrix M<=16 pre-quantized Q8P GEMV/IMMA (reads shared A ONCE across up to 4 projections!).
void launch_linear_q8p_m1_multi(const __half* A_fallback, const Q8PMultiTarget* targets, int n_targets,
                                int K, int cc, cudaStream_t stream);
void launch_linear_q8p_multi(const __half* A_fallback, const Q8PMultiTarget* targets, int n_targets,
                             int M, int K, int cc, cudaStream_t stream);

void launch_linear_q8p_to_f32(const __half* A, const int8_t* W_i8, const __half* S_f16,
                              float* C, int M, int N, int K, int cc, cudaStream_t stream);
// Fused Q8P GEMV + FP32 base vector add (for DFly2.1 rank-128 logit correction: dst = base + A @ W^T).
void launch_linear_q8p_add_f32(const __half* A, const int8_t* W_i8, const __half* S_f16,
                               const float* base_f32, float* dst_f32,
                               int N, int K, int cc, cudaStream_t stream);

// Batched per-head Q8P GEMM for MLA k_b / v_b:
//   A: [M, H, K], W_i8: [H, N, K], S_f16: [H, N, K/32] -> C: [M, H, N]
void launch_batched_head_q8p(const __half* A, const int8_t* W_i8, const __half* S_f16,
                             __half* C, int M, int H, int N, int K, int cc, cudaStream_t stream);

// BF16 weights [N, K] -> FP32 output [M, N] (exact FP32 accum for lm_head output.weight [120832, 3072]).
void launch_linear_bf16_to_f32(const __half* A, const uint16_t* W_bf16, float* C_f32,
                               int M, int N, int K, cudaStream_t stream);

// FP16 weights [N, K] -> FP32 output [M, N] (Volta sm_70 HMMA.884 TC / uint4 GEMV for lm_head).
void launch_linear_f16_to_f32(const __half* A, const __half* W_f16, float* C_f32,
                              int M, int N, int K, int cc, cudaStream_t stream);

// Fused Q8P Gate + Up + SwiGLU (sm_70 fused kernel / TC fallback).
void launch_fused_gate_up_swiglu_q8p(const __half* A,
                                     const int8_t* W_gate, const __half* S_gate,
                                     const int8_t* W_up, const __half* S_up,
                                     __half* out, __half* tmp_g, __half* tmp_u,
                                     int M, int N, int K, float limit, int cc, cudaStream_t stream);

// F32 weights [N, K] -> FP32 or FP16 output [M, N] (for router, indexer.proj, indexer_compressor_{v,g}).
// Exact bit-for-bit sharded row-wise argmax over [M, v_local] (global id = v_begin + local_i, smallest id wins ties).
void launch_sharded_argmax_rows_f32(const float* logits_MxVloc, int M, int v_local, int v_begin,
                                    float* out_val_M, int32_t* out_idx_M, cudaStream_t stream);

void launch_linear_f32(const __half* A, const float* W_f32, float* C_f32,
                       int M, int N, int K, cudaStream_t stream);

// Standard GGUF Q4_K linear: A [M, K] (FP16) @ W_q4k [N, K]^T -> C [M, N] (FP16).
void launch_linear_q4k(const __half* A, const uint8_t* W_q4k, __half* C,
                       int M, int N, int K, cudaStream_t stream);

// ---- 5. LatentMoE Router + GPU Expert Kernels ----
// Sigmoid router + exp_probs_b bias -> Top-16 (lowest-index tie-break) -> norm_topk_prob -> * scale (3.998f).
void launch_latent_moe_router(const float* logits_MxE, const float* bias_E,
                              int32_t* out_idx_MxK, float* out_w_MxK,
                              int M, int E, int topk, float scale, bool norm_topk,
                              cudaStream_t stream);

// Standard GGUF Q4_K / Q8P / BF16 single-expert GPU MoE accumulate with clamped SwiGLU (10.0f).
// (VTQ_T2..T5 delegates to ds41_kernels_vtq on sm_70/80+/120a + Turing IMMA.8816 path below!)
void launch_hy4_q8p_expert_accum(const __half* x_all, const int32_t* tok_ids, const float* tok_wts, int n_tok,
                                 const int8_t* wg_i8, const __half* wg_s,
                                 const int8_t* wu_i8, const __half* wu_s,
                                 const int8_t* wd_i8, const __half* wd_s,
                                 float* y_accum, __half* mid_scratch,
                                 int dim, int inter_dim, float swiglu_limit, int cc, cudaStream_t stream);

void launch_hy4_q4k_expert_accum(const __half* x_all, const int32_t* tok_ids, const float* tok_wts, int n_tok,
                                 const uint8_t* wg_q4k, const uint8_t* wu_q4k, const uint8_t* wd_q4k,
                                 float* y_accum, __half* mid_scratch,
                                 int dim, int inter_dim, float swiglu_limit, cudaStream_t stream);

// Native Turing sm_75 (and portable fallback when CX_ENABLE_DS41=OFF) VTQ_T2..T5 Quadpair expert execution!
void launch_hy4_vtq_expert_accum(const __half* x_all, const int32_t* tok_ids, const float* tok_wts, int n_tok,
                                 const uint8_t* packed_qp_slab, uint32_t vtq_ggml_type,
                                 float* y_accum, __half* mid_scratch,
                                 int dim, int inter_dim, float swiglu_limit, int cc, cudaStream_t stream);

// Byte size of one VtqAct128 block (used to size GPU-side pre-quantized MoE activation scratch).
size_t hy4_vtq_act128_sizeof();

// GPU-driven ZERO-SYNC grouped & bucketed VTQ MoE for all-VRAM resident experts on a rank [exp_e0 .. exp_e0+exp_cnt).
// - M <= 16: direct GPU-grouped decode/verify (zero host sync, 100% CUDA-Graph capturable).
// - M > 16:  GPU-side counting-sort bucketing + 8-token register-tiled weight reuse (8x less HBM weight traffic).
void launch_hy4_vtq_moe_grouped(const __half* x_all,
                                const int32_t* topk_idx,
                                const float* topk_w,
                                int M, int topk,
                                const uint8_t* exp_slab_base,
                                int exp_e0, int exp_cnt,
                                size_t exp_slab_bytes,
                                uint32_t vtq_ggml_type,
                                float* y_accum,
                                __half* mid_scratch,
                                void* lat_act128_scratch,
                                void* mid_act128_scratch,
                                int32_t* exp_counts_scratch,
                                int32_t* exp_offsets_scratch,
                                int32_t* flat_toks_scratch,
                                float* flat_wts_scratch,
                                int dim, int inter_dim, float swiglu_limit,
                                cudaStream_t stream);

// Pre-initialize per-device scratch buffers before any CUDA Graph stream capture!
void warmup_dev_scratch();

// GPU-direct P2P AllReduce helpers (NVLink/P2P direct peer-read sum -> 100% multi-GPU CUDA Graph capturable!).
void launch_p2p_add_f16(__half* dst_local, const __half* peer_src, int total_elems, cudaStream_t stream);
void launch_p2p_add_f32(float* dst_local, const float* peer_src, int total_elems, cudaStream_t stream);
void launch_p2p_sum_to_buf_f16(__half* dst_buf, const __half* local_src, const __half* peer_src,
                               int total_elems, cudaStream_t stream);
void launch_p2p_sum_to_buf_f32(float* dst_buf, const float* local_src, const float* peer_src,
                               int total_elems, cudaStream_t stream);
// Zero-event one-shot NVLink dual-GPU AllReduce (8 rotating slots, PTX sys release/acquire, CUDA-Graph safe!).
void launch_nvlink_ar2_f16(__half* dst, __half* peer_stage, const __half* my_stage,
                           uint32_t* my_seq, uint32_t* my_flags, uint32_t* peer_flags,
                           int slot_stride_elems, int total_elems, cudaStream_t stream);
void launch_nvlink_ar2_f32(float* dst, float* peer_stage, const float* my_stage,
                           uint32_t* my_seq, uint32_t* my_flags, uint32_t* peer_flags,
                           int slot_stride_elems, int total_elems, cudaStream_t stream);
// Lamport zero-fence sentinel NVLink AllReduce (initializes sentinel, fuses AR2 + RMSNorm for M==1!).
void launch_nvlink_ar2_init_sentinel(void* stage_buf, size_t bytes, cudaStream_t stream);
void launch_nvlink_ar2_lamport_f16(__half* dst, __half* peer_stage, __half* my_stage,
                                   uint32_t* my_seq, int slot_stride_elems, int total_elems,
                                   cudaStream_t stream);
void launch_nvlink_ar2_lamport_rmsnorm_f16(__half* dst, __half* peer_stage, __half* my_stage,
                                           uint32_t* my_seq, const float* norm_w,
                                           int slot_stride_elems, int M, int D, float eps,
                                           cudaStream_t stream);

// GPU row-wise argmax for zero-D2H greedy decode/verify & GPU-resident FP16 embedding gather.
void launch_argmax_rows_f32(const float* logits_MxV, int32_t* out_ids_M, int M, int V, cudaStream_t stream);
void launch_argmax_rows_val_idx_f32(const float* logits_MxV, float* out_vals_M, int32_t* out_ids_M,
                                    int M, int V, int id_offset, cudaStream_t stream);
void launch_gather_emb_f16(const __half* emb_table_VxD, const int32_t* tok_ids_M, __half* out_MxD,
                           int M, int D, int V, cudaStream_t stream);

// GPU-side exact lossless sampling & Leviathan/Chen speculative verification (T > 0, CUDA-Graph safe!).
struct GpuSampleParams {
  float inv_temp;
  float top_p;
  float min_p;
  int32_t top_k;
  uint64_t seed;
  int32_t anchor_pos;
  int32_t pad;
};
// Sample 1 draft row j from logits[V] on GPU (CUDA-Graph safe: reads params from device memory!).
void launch_sample_row_f32_gpu(const float* logits_V, const GpuSampleParams* params_dev,
                               int slot_j, int32_t* out_id_dev, int V, cudaStream_t stream);
// Exact GPU Leviathan/Chen rejection sampling for K draft tokens (or K==0 plain temp sampling!).
// Writes out_pair_dev[2] = {n_acc, bonus_tok}, or {-1, -1} if rare >512-candidate host fallback needed.
void launch_verify_spec_temp_gpu(const float* target_logits_Kp1xV,
                                 const float* draft_logits_KxV,
                                 const int32_t* draft_toks_K,
                                 int K, int V,
                                 float temperature, float top_p, float min_p, int top_k,
                                 uint64_t seed, int32_t start_pos,
                                 int32_t* out_pair_dev, cudaStream_t stream);


// ---- 5B. Zero-Sync On-GPU Grouped VTQ MoE (M <= 16) + Volta TC Batched Prefill VTQ MoE ----
struct Hy4GpuMoeScratch {
  void* d_x_vtq = nullptr;          // VtqAct128[16 * 12]
  __half* d_mid_f16 = nullptr;      // [256 * 1536]
  void* d_mid_vtq = nullptr;        // VtqAct128[256 * 12]
  int32_t* d_n_active_e = nullptr;  // [1]
  int32_t* d_total_pairs = nullptr; // [1]
  int32_t* d_active_local_e = nullptr; // [256]
  int32_t* d_e_tok_off = nullptr;   // [256]
  int32_t* d_e_tok_cnt = nullptr;   // [256]
  int32_t* d_pair_tok = nullptr;    // [256]
  float* d_pair_wt = nullptr;       // [256]
};

size_t hy4_vtq_act128_bytes();

void launch_hy4_vtq_moe_gpu_grouped(
    const __half* x_lat_in,
    const int32_t* topk_idx,
    const float* topk_w,
    int M, int topk,
    int e_begin, int e_end,
    const uint8_t* pool_base,
    size_t exp_slab_bytes,
    uint32_t vtq_ggml_type,
    float* y_accum,
    const Hy4GpuMoeScratch& scr,
    int dim, int inter_dim, float swiglu_limit,
    cudaStream_t stream);


struct Hy4BatchedExpertTask {
  const uint8_t* slab;
  int32_t tok_off;
  int32_t n_tok;
  int32_t inter_off;
};

// Returns true iff the Volta sm_70 batched VTQ MoE path is compiled in (CX_ENABLE_DS41) and supports vtq_ggml_type.
bool hy4_vtq_moe_batched_sm70_supported(uint32_t vtq_ggml_type);

// Volta sm_70 Batched/Tensor-Core VTQ MoE for Prefill (delegates to ds41_kernels_vtq).
// Returns false if unavailable (caller falls back to per-expert path).
bool launch_hy4_vtq_moe_batched_sm70(
    const __half* x_all,
    const int32_t* tok_ids,
    const float* tok_wts,
    const Hy4BatchedExpertTask* tasks_dev,
    int n_tasks, int max_n_tok, int total_inter_rows, int M,
    uint32_t vtq_ggml_type,
    float* y_accum,
    float* scratch_inter_f32,
    int dim, int inter_dim, float swiglu_limit,
    cudaStream_t stream);

// Zero-Sync On-GPU MoE Token Bucketing for Prefill (eliminates 164 host syncs/4K!)
void launch_hy4_prefill_moe_bucket_gpu(
    const int32_t* topk_idx_MxK,
    const float* topk_w_MxK,
    int M,
    int K,
    int exp_begin,
    int exp_end,
    const uint8_t* layer_exp_pool,
    size_t exp_slab_bytes,
    int32_t* d_counts_512,
    int32_t* d_cur_512,
    int32_t* d_tok_ids,
    float* d_tok_wts,
    Hy4BatchedExpertTask* d_tasks,
    cudaStream_t stream);

// ---- 5C. 128-bit Deadlock-Free Multi-GPU P2P Lamport AllReduce (W = 2..8, F16 & F32) ----
inline constexpr int kHy4LamportSlots = 4;
inline constexpr int kHy4LamportMaxRanks = 8;
inline constexpr int kHy4LamportChunkCtas = 64;
inline constexpr int kHy4LamportChunkPkts = kHy4LamportChunkCtas * 256;  // 16384 uint4 = 256 KiB/plane

struct Hy4PeerBufs {
  uint4* ptr[kHy4LamportMaxRanks] = {};
};

inline size_t hy4_lamport_plane_buf_bytes(int world_size) {
  return static_cast<size_t>(kHy4LamportSlots) * static_cast<size_t>(world_size) *
         static_cast<size_t>(kHy4LamportChunkPkts) * sizeof(uint4);
}

inline uint64_t hy4_lamport_chunks_f16(int elems) {
  const uint64_t pkts = (static_cast<uint64_t>(elems) + 7ULL) >> 3;
  return (pkts + static_cast<uint64_t>(kHy4LamportChunkPkts) - 1ULL) /
         static_cast<uint64_t>(kHy4LamportChunkPkts);
}

inline uint64_t hy4_lamport_chunks_f32(int elems) {
  const uint64_t pkts = (static_cast<uint64_t>(elems) + 3ULL) >> 2;
  return (pkts + static_cast<uint64_t>(kHy4LamportChunkPkts) - 1ULL) /
         static_cast<uint64_t>(kHy4LamportChunkPkts);
}

void launch_hy4_lamport_init(uint4* f16_buf, uint4* f32_buf, int world_size, cudaStream_t stream);

void launch_hy4_lamport_allreduce_f16(int my_rank, int world_size,
                                      const __half* src, __half* dst,
                                      const Hy4PeerBufs& peers,
                                      int elems, uint64_t seq_base,
                                      cudaStream_t stream);

void launch_hy4_lamport_allreduce_f32(int my_rank, int world_size,
                                      const float* src, float* dst,
                                      const Hy4PeerBufs& peers,
                                      int elems, uint64_t seq_base,
                                      cudaStream_t stream);

// Packed Dual-Buffer Lamport AllReduce (F32 lat_out + F16 shexp_out in ONE 6-GPU barrier!)
void launch_hy4_lamport_allreduce_dual_f32_f16(
    int my_rank, int world_size,
    const float* src_f32, float* dst_f32, const Hy4PeerBufs& peers_f32, int elems_f32, uint64_t seq_f32,
    const __half* src_f16, __half* dst_f16, const Hy4PeerBufs& peers_f16, int elems_f16, uint64_t seq_f16,
    cudaStream_t stream);

// Fast elementwise reduce helpers for 3-Stage Hierarchical DMA AllReduce (M >= 32 Prefill)
void launch_reduce4_f16(const __half* a0, const __half* a1, const __half* a2, const __half* a3,
                        __half* dst, int elems, cudaStream_t stream);
void launch_reduce4_f32(const float* a0, const float* a1, const float* a2, const float* a3,
                        float* dst, int elems, cudaStream_t stream);

// ---- 6. Hybrid Gated-MLA + Compressed DSA Indexer + SWA-512 (implemented in hy4_mla.cu) ----
void launch_split_q_nope_pe(const __half* q_all, __half* q_nope, __half* q_pe,
                            int M, int H, int nope, int rope, cudaStream_t stream);
void launch_scatter_idx_iv_ig(const float* iv_in, const float* ig_in,
                              float* iv_ring, float* ig_ring,
                              const int32_t* positions_dev, int M, int ring_mod,
                              cudaStream_t stream);
void launch_scale_f32(float* x, float scale, int total_elems, cudaStream_t stream);
void launch_add_f32_inplace(float* dst, const float* src, int total_elems, cudaStream_t stream);

// Write newly computed compressed KV [M, 576] into KV cache (DSA linear [max_ctx, 576] or SWA ring [win_cap, 576]).
void launch_kv_cache_write(const __half* kv_in_Mx576, __half* kv_cache_base,
                           const int32_t* positions_dev, int M, int kv_dim, int ring_mod,
                           cudaStream_t stream);

// Compressed DSA Indexer: store raw (iv, ig) [M, 128] and pool any completed 4-token groups into pooled_k [max_groups, 128].
// For each completed group g: softmax(ig[4g+r] + comp_ape[r]) weighted sum of iv -> RMSNorm(comp_norm) -> RoPE(4*g, 1e7).
void launch_indexer_pool_groups(const float* iv_ring, const float* ig_ring,
                                const float* comp_ape_4x128, const float* comp_norm_128,
                                __half* pooled_k_cache,
                                int g_begin, int g_end, int ring_mod,
                                float eps, float theta, cudaStream_t stream);

void launch_indexer_pool_groups_from_pos(const float* iv_ring, const float* ig_ring,
                                         const float* comp_ape_4x128, const float* comp_norm_128,
                                         __half* pooled_k_cache,
                                         const int32_t* positions_dev, int M, int ring_mod,
                                         float eps, float theta, cudaStream_t stream);

// Compressed DSA Indexer scoring & top-511 prior group selection:
//   iq: [M, 16, 128] (already RoPE'd at pos[m]), w: [M, 16] (already / sqrt(2048)),
//   pooled_k: [max_groups, 128].
//   Writes sel_groups[M, 511] (int32 group indices) and n_sel[M] (<= 511).
void launch_indexer_score_topk(const __half* iq_Mx16x128, const float* w_Mx16,
                               const __half* pooled_k_cache, const int32_t* positions_dev,
                               float* score_scratch, int max_groups,
                               int32_t* sel_groups_Mx511, int32_t* n_sel_M,
                               int M, cudaStream_t stream);

// CUDA-Graph-capturable device-driven DSA Indexer launchers (reads g_begin/g_end/max_groups from device memory!)
void launch_indexer_pool_groups_dev(const float* iv_ring, const float* ig_ring,
                                    const float* comp_ape_4x128, const float* comp_norm_128,
                                    __half* pooled_k_cache,
                                    const int32_t* g_range_dev, int max_new_groups, int ring_mod,
                                    float eps, float theta, cudaStream_t stream);

void launch_indexer_score_topk_dev(const __half* iq_Mx16x128, const float* w_Mx16,
                                   const __half* pooled_k_cache, const int32_t* positions_dev,
                                   float* score_scratch, const int32_t* max_groups_dev, int score_stride,
                                   int32_t* sel_groups_Mx511, int32_t* n_sel_M,
                                   int M, cudaStream_t stream);

// Hybrid Gated-MLA Absorbed Split-K FlashMLA (works for BOTH 30 SWA-512 layers AND 12 DSA layers!):
//   q_abs: [M, H, 512], q_pe: [M, H, 64], kv_cache: [cap, 576], attn_sinks: [H] (RAW logit space, denom only!).
//   - If `is_swa`: attends to causal window [max(0, pos - win + 1) .. pos] indexed via `t % ring_mod`.
//   - If `!is_swa` (DSA): attends to all 4 tokens in `sel_groups[m, 0..n_sel[m]-1]` PLUS causal own group [4*(pos/4) .. pos].
//   - On Ada sm_89 with `is_swa`, automatically pins the SWA ring working set in L2 via AdaL2PersistGuard!
//   Outputs `o_lat [M, H, 512]`.
void launch_absorbed_mla_attn(const __half* q_abs_MxHx512,
                              const __half* q_pe_MxHx64,
                              const __half* kv_cache,
                              const float* attn_sinks_H,
                              const int32_t* positions_dev,
                              const int32_t* sel_groups_Mx511,
                              const int32_t* n_sel_M,
                              __half* o_lat_MxHx512,
                              float* split_scratch,
                              int M, int H, int kv_lora, int rope_dim,
                              float attn_scale, bool is_swa, int swa_window, int ring_mod,
                              int dev, int cc, cudaStream_t stream,
                              int start_pos_host = -1);

// ---- 7. DFly2.1 Schema v1 + v2 Fusion & Logit Correction Kernels (implemented in hy4_dfly.cu) ----
// Schema v2 fuse012 + Schema v1 slot0 fusion into DFly hidden input [B, D]:
//   For slot 0: base = RMSNorm(e_anchor, enorm) || RMSNorm(h_t, hnorm) -> eh_proj -> gate0 * eh + e_anchor (or direct).
//   For slots 1, 2: additive gate1 / gate2 fusion delta when schema_v2 fuse012 is active!
void launch_dfly_fuse_input(const __half* h_t_D, const __half* emb_BxD,
                            const float* enorm_D, const float* hnorm_D,
                            const __half* eh_out_D,
                            const float* gate0, const float* gate1, const float* gate2,
                            __half* out_BxD, int B, int D, bool fuse012,
                            float eps, cudaStream_t stream);

// Schema v2 rank-128 logit correction input concat: [RMSNorm(h_d, hnorm), RMSNorm(e_prev, enorm)] -> [6144].
void launch_dfly_corr_concat(const __half* h_d_D, const __half* e_prev_D,
                             const float* hnorm_D, const float* enorm_D,
                             __half* out_2D, int D, float eps, cudaStream_t stream);

// Scale 128-dim lc_z by slot_scale[slot_idx] and add corr_out [V] into base_logits [V] (FP32).
void launch_dfly_scale_f16(__half* lc_z_128, float scale, int rank, cudaStream_t stream);
void launch_dfly_add_logits_f32(float* dst_logits, const float* base_logits, const float* corr_logits,
                                int V, cudaStream_t stream);

// Confidence head: sigmoid(dot(h_d [3072], w_h [3072]) + dot(lc_z [128], w_lc [128]) + bias) -> out_prob [1].
void launch_dfly_confidence(const __half* h_d_D, const __half* lc_z_R,
                            const float* conf_w, const float* conf_b,
                            float* out_prob, int D, int R, cudaStream_t stream);

// ---- 8. Synthetic End-to-End Parity Verification Suite (`hy4-synth` in `vx gpu-kcheck --synthetic`) ----
// Tests ALL Hy4.1-flash kernels + DFly2.1 v1/v2 against CPU FP32 reference (cos >= 0.9999, 0 failures).
int run_synthetic_kcheck(int device);

}  // namespace vx::hy4::kern
