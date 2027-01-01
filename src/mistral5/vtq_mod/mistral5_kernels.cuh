#pragma once
// Volta sm_70 CUDA kernel launchers for Mistral 5 / NemoChonk (src/mistral5/mistral5_kernels.cu).
// Compiled in its own translation unit to keep mistral5_engine.cu fast to compile and clean.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "core/kv_mode.h"
#include "kern/vtq_common.cuh"
#include "prefill/tpep_cublas_policy.h"

namespace vx::mistral5::vtq_mod::kern {

using VtqAct128 = vx::kern::vtq_k::VtqAct128;

// Per-device dynamic cuBLAS state (loaded via vx::gpu::dlopen_cublas, zero link-time dependency).
struct CublasCtx {
  int dev = 0;
  bool tried = false;
  bool usable = false;
  void* handle = nullptr;
  vx::gpu::CublasStreamBindState<cudaStream_t> ws_bind;
  __half* w_f16 = nullptr;
  size_t w_cap = 0;  // in __half elements
  __half* x_f16 = nullptr;
  size_t x_cap = 0;  // in __half elements
  float* split_y_f32 = nullptr;
  size_t split_y_cap = 0;  // in float elements (scratch for fused split4 cuBLAS GEMM)
  float* moe_out_f32 = nullptr;
  size_t moe_out_cap = 0;  // in float elements (scratch for cuBLAS VTQ Down scatter-add)
  int32_t* d_fallback_starts = nullptr;  // [2] device pair for exact partial-tile HMMA fallback [c0+done, c0+nc)
};

void cublas_init(CublasCtx& ctx, int dev, cudaStream_t s);
void cublas_destroy(CublasCtx& ctx);

// Internal runtime-only 32B-aligned Row-Planar split-Q8_0 layout (0 B extra VRAM, bit-exact weights):
// [K bytes int8 qs][K/16 bytes K/32 x fp16 d].
constexpr uint32_t kM5TypeQ8S = 1008u;
// Internal runtime-only Row-Planar Q4S layout for private drafter lm_head (cols % 256 == 0):
// [K/2 bytes packed uint8 nibbles (+8 bias)][K/16 bytes K/32 x fp16 d].
constexpr uint32_t kM5TypeQ4S = 1004u;

// ---- Dense Linear Projections (Q8S, Q8_0, BF16, F16, F32) ----
// Computes Y [R, M] = X [R, K] @ W^T [K, M] (optional + Y if add_to_y).
// Uses Volta 892 GB/s coalesced Q8S FP32-act GEMV (R < 16), M-tiled dequant-to-FP16 + cuBLAS HMMA
// Tensor Core GEMM (R >= 16), and exact FP32 dequant GEMV when exact_mode == true.
// When det_mode == true (reproducible/exact), cuBLAS and R-dependent Split-K are bypassed so per-row
// FP32 accumulation order is bit-identical across all batch sizes R.
// `q8_x_scratch` must hold at least R * (K / 32) * 36 bytes when type == Q8_0 && !exact_mode && (det_mode || R < 16).
void launch_m5_linear(CublasCtx* cb, uint32_t w_type, const void* W, const float* X, float* Y,
                      int R, int M, int K, int ld_x, int ld_y, bool add_to_y, bool exact_mode,
                      bool det_mode, void* q8_x_scratch, cudaStream_t s,
                      bool force_hilo_dp4a = false);

// Multi-output row-split descriptor for fused Q8S/float GEMVs (up to 4 disjoint output slices).
struct M5SplitOut4 {
  float* y[4] = {};
  int ld[4] = {};
  int end_m[4] = {};  // cumulative row bounds: slice s covers [end_m[s-1], end_m[s])
};

// Direct entry point for Wave 6C-1 Volta sm_70 HMMA.884 Q8S GEMM (used by gpu-kcheck Subtest 12).
void launch_m5_gemm_q8s_hmma_direct(const void* W_q8s, const float* X, const M5SplitOut4& outs,
                                    int R, int M, int K, int ld_x, bool add_to_y, int force_ks,
                                    cudaStream_t s);

// Dual-output linear projection: writes rows [0, split_m) -> Y1 (stride ld_y1) and [split_m, M) -> Y2 (stride ld_y2).
// Used to fuse GDP (qkv + attn_gate) and (ssm_alpha + ssm_beta) into single HBM passes!
void launch_m5_linear_split2(CublasCtx* cb, uint32_t w_type, const void* W, const float* X,
                             float* Y1, int ld_y1, float* Y2, int ld_y2,
                             int R, int split_m, int M, int K, int ld_x,
                             bool exact_mode, bool det_mode, void* q8_x_scratch, cudaStream_t s);

// Up-to-4-output linear projection (e.g. MQA q+k+v+idx_k or GDP qkv+gate+alpha+beta in 1 HBM pass!).
void launch_m5_linear_split4(CublasCtx* cb, uint32_t w_type, const void* W, const float* X,
                             const M5SplitOut4& outs, int n_splits,
                             int R, int M, int K, int ld_x,
                             bool exact_mode, bool det_mode, void* q8_x_scratch, cudaStream_t s);

// Mixed-dtype single-launch dual GEMV on the SAME input X [R, K]:
// Runs a primary Q8S matrix (W_q, M_q rows -> outs_q) and a small companion F32/F16/BF16 matrix
// (W_f, M_f rows -> outs_f) in ONE grid launch for decode/verify (R < 16, !det), eliminating extra
// kernel launch & X reread overhead on GDP (qkv_gate + ab_w) and MQA (qkv + idx_k)!
void launch_m5_linear_q8s_plus_float(CublasCtx* cb,
                                     const void* W_q, int M_q, const M5SplitOut4& outs_q, int n_q_splits,
                                     uint32_t f_type, const void* W_f, int M_f, const M5SplitOut4& outs_f, int n_f_splits,
                                     const float* X, int R, int K, int ld_x,
                                     bool exact_mode, bool det_mode, void* q8_x_scratch, cudaStream_t s);

// Runtime LoRA GPU delta (`y += (alpha_scale * d_scales[adapter_idx]) * B @ (A @ x)`), CUDA-Graph safe.
struct M5LoraBinding {
  const float* a = nullptr;  // [rank, in_dim] row-major on GPU
  const float* b = nullptr;  // [out_dim, rank] row-major on GPU
  int rank = 0;
  int in_dim = 0;
  int out_dim = 0;
  int adapter_idx = 0;
  float alpha_scale = 1.0f;
};
void launch_m5_lora_add(const M5LoraBinding& bind, const float* x, int ldx,
                        float* y, int ldy, int R, float* tmp_buf,
                        const float* d_scales, cudaStream_t s);

// Fused vocab-sharded Q8S LM head + 2-stage Argmax (ZERO global d_logits write/read when !want_logits!).
// Optional `mask_words` ([R, mask_stride_words], bit (v0+row) == 1 => allowed) skips masked weight rows completely!
// `blk_val_scratch` and `blk_idx_scratch` hold at least R * 1024 floats / int32s (used for block reduction).
// Optional `q8_x_scratch` enables opt-in (`VX_M5_HILO_DP4A=1`) 15-bit Hi+Lo dp4a GEMV when R in [2..16] && !det_mode.
// Returns true if handled natively (w_type == kM5TypeQ8S && R <= 16); caller falls back to linear+argmax otherwise.
bool launch_m5_lm_head_q8s_argmax(const void* W, const float* X, int R, int V_local, int v0, int K,
                                  float* blk_val_scratch, int32_t* blk_idx_scratch,
                                  float* max_val_out, int32_t* argmax_out, cudaStream_t s,
                                  const uint32_t* mask_words = nullptr, int mask_stride_words = 0,
                                  float* blk_zsum_scratch = nullptr, float* zsum_out = nullptr,
                                  void* q8_x_scratch = nullptr, bool det_mode = false);

// Quantizes Row-Planar Q8S [rows, K] -> private Row-Planar Q4S [rows, K] on GPU (< 0.5 ms, K % 256 == 0).
void launch_m5_quant_q8s_to_q4s(const void* W_q8s, void* W_q4s, int rows, int K, cudaStream_t s);

// Fused vocab-sharded Q4S private drafter LM head + 2-stage Argmax (ZERO d_logits, 1.89x faster bandwidth!).
bool launch_m5_lm_head_q4s_argmax(const void* W_q4s, const float* X, int R, int V_local, int v0, int K,
                                  float* blk_val_scratch, int32_t* blk_idx_scratch,
                                  float* max_val_out, int32_t* argmax_out, cudaStream_t s,
                                  const uint32_t* mask_words = nullptr, int mask_stride_words = 0,
                                  float* blk_zsum_scratch = nullptr, float* zsum_out = nullptr);

// ---- Wide Residual & Normalization ----
void launch_m5_init_streams(const float* emb, float* streams, int R, int D, cudaStream_t s);
void launch_m5_wide_res_read_rmsnorm(const float* streams, float r0, float r1, float r2,
                                     const float* norm_w, float eps, float* out, int R, int D,
                                     cudaStream_t s);
void launch_m5_wide_res_dual_read_rmsnorm(const float* streams,
                                          float r0_a, float r1_a, float r2_a, const float* nw_a,
                                          float r0_b, float r1_b, float r2_b, const float* nw_b,
                                          float eps, float* out_a, float* out_b, int R, int D,
                                          cudaStream_t s);
void launch_m5_wide_res_write(float* streams, float ret0, float ret1, float ret2,
                              float wr0, float wr1, float wr2,
                              const float* u1, const float* u2, int R, int D, cudaStream_t s);
// Bit-exact fused WideResWrite(u1 [+ u2]) + next WideRes[Dual]Read_RMSNorm (eliminates 1 launch + 3*R*D read!).
void launch_m5_wide_res_write_read_rmsnorm(float* streams,
                                           float ret0, float ret1, float ret2,
                                           float wr0, float wr1, float wr2,
                                           const float* u1, const float* u2,
                                           float r0, float r1, float r2, const float* norm_w,
                                           float eps, float* out, int R, int D, cudaStream_t s);
void launch_m5_wide_res_write_dual_read_rmsnorm(float* streams,
                                                float ret0, float ret1, float ret2,
                                                float wr0, float wr1, float wr2,
                                                const float* u1, const float* u2,
                                                float r0_a, float r1_a, float r2_a, const float* nw_a,
                                                float r0_b, float r1_b, float r2_b, const float* nw_b,
                                                float eps, float* out_a, float* out_b, int R, int D,
                                                cudaStream_t s);
void launch_m5_rmsnorm(const float* x, const float* norm_w, float eps, float* out, int R, int D,
                       cudaStream_t s);
void launch_m5_rmsnorm_concat2(const float* a, const float* nw_a, const float* b, const float* nw_b,
                               float eps, float* out_2d, int R, int D, cudaStream_t s);
void launch_m5_layernorm(const float* x, const float* w, const float* b, float eps, float* out,
                         int R, int D, cudaStream_t s);
void launch_m5_clamped_relu2_inplace(float* x, int64_t n, float clamp_c, cudaStream_t s);
void launch_m5_add2(float* dst, const float* a, const float* b, const float* c_opt, int64_t n,
                    cudaStream_t s);

// ---- GDP (Gated Delta Product, H_l local heads, P=3, Dk=128, Dv=64, conv_K=4) ----
// Single-token batched decode conv1d+SiLU: updates conv_state[slot] in place.
void launch_m5_gdp_conv_decode(const float* qkv_in, const float* conv_w, float* conv_state_pool,
                               const int32_t* slot_ids, int n_gdp_layers, int gdp_l,
                               int R, int conv_C, float* qkv_out, cudaStream_t s);
// Speculative chain verify conv1d+SiLU: reads committed conv_state[slot], writes conv_ver[ci, t]
// without modifying conv_state[slot].
void launch_m5_gdp_conv_verify(const float* qkv_in, const float* conv_w,
                               const float* conv_state_pool, float* conv_ver_pool,
                               const int32_t* chain_slots, const int32_t* chain_offs,
                               const int32_t* chain_lens, int n_chains, int max_chain_len,
                               int n_gdp_layers, int gdp_l, int conv_C, float* qkv_out,
                               cudaStream_t s);
// Prefill conv1d+SiLU for one slot of T tokens: updates conv_state[slot] to end of T tokens.
void launch_m5_gdp_conv_prefill(const float* qkv_in, const float* conv_w, float* conv_state_slot,
                                int T, int conv_C, float* qkv_out, cudaStream_t s);

// Self-resetting per-(row, head) barrier fusing 8-CTA Dv-split GDP recurrence + deterministic RMSNorm into 1 launch.
// 64B-aligned (2x Volta 32B sectors) so adjacent (row, head) barriers never false-share a cache sector.
struct alignas(64) M5GdpNormBar {
  float partial_ss[8];
  uint32_t cnt;
  uint32_t pad[7];
};
static_assert(sizeof(M5GdpNormBar) == 64 && alignof(M5GdpNormBar) == 64,
              "M5GdpNormBar must be 64B aligned to avoid cross-head sector false sharing");

// Fused register-resident GDP recurrence + Mamba2 gated per-head RMSNorm (gate BEFORE norm):
// Handles normal decode (chain_len=1, write_live=true), speculative chain verify (chain_len=1..4,
// write_live=false, S_ver_pool != nullptr), and exact-mode sequential prefill (1 chain of length T).
// When `d_norm_bar != nullptr` (sized >= R_total * H_l), fuses RMSNorm directly into the 48/64-CTA
// Dv-split kernel (1 launch instead of 2, deterministic fixed 0..7 sum order, CUDA-Graph safe!).
void launch_m5_gdp_chain_fused(const float* qkv_conv, const float* z_in,
                               const float* a_in, const float* b_in,
                               const float* ssm_a, const float* dt_bias, const float* ssm_norm,
                               float rms_eps, float decay_min, int H_l,
                               float* S_live_pool, float* S_ver_pool,
                               const int32_t* chain_slots, const int32_t* chain_offs,
                               const int32_t* chain_lens, int n_chains, int max_chain_len,
                               int n_gdp_layers, int gdp_l, bool write_live,
                               float* u_out, cudaStream_t s, int R_total = 0,
                               M5GdpNormBar* d_norm_bar = nullptr);

// Wave 6A Rank #6: Bit-exact Fused GDP Conv1d+SiLU + Dv-Split Recurrence + Inline RMSNorm!
// Eliminates separate m5_gdp_conv_{decode,verify} launch, d_qkv_conv global round-trip, AND 3x conv_ver writes
// (saving compact 1x raw qkv_in to `qkv_ver_pool` for verify commit reconstruction).
void launch_m5_gdp_conv_chain_fused(const float* qkv_in, const float* conv_w,
                                    float* conv_state_pool, float* qkv_ver_pool,
                                    const float* z_in, const float* a_in, const float* b_in,
                                    const float* ssm_a, const float* dt_bias, const float* ssm_norm,
                                    float rms_eps, float decay_min, int H_l,
                                    float* S_live_pool, float* S_ver_pool,
                                    const int32_t* chain_slots, const int32_t* chain_offs,
                                    const int32_t* chain_lens, int n_chains, int max_chain_len,
                                    int n_gdp_layers, int gdp_l, bool write_live,
                                    float* u_out, cudaStream_t s, int R_total,
                                    M5GdpNormBar* d_norm_bar);

// Wave 6A Rank #6: Single-launch commit reconstruction of 3-frame GDP conv history across ALL n_gdp layers
// from compact 1x flat-row `qkv_ver_pool` (replaces n_gdp separate cudaMemcpyAsync calls!).
void launch_m5_gdp_conv_commit_all(float* conv_state_pool, const float* qkv_ver_pool,
                                   int slot, int row_off, int n_acc,
                                   int n_gdp_layers, int conv_C, cudaStream_t s);

// Fast Volta chunked parallel WY prefill for GDP (M=16 tokens, C=48 substeps, exact FP32 state S).
// Workspace needs at least ceil(T/16) * H_l * 18208 floats.
size_t m5_gdp_wy_workspace_floats(int T, int H_l);
void launch_m5_gdp_prefill_wy(const float* qkv_conv, const float* z_in,
                              const float* a_in, const float* b_in,
                              const float* ssm_a, const float* dt_bias, const float* ssm_norm,
                              float rms_eps, float decay_min, int T, int H_l,
                              float* S_live_slot, float* workspace, float* u_out, cudaStream_t s);

// ---- Sparse MQA (16Q / 1KV, D=256, NoPE) + DSA Indexer (4H x 128D, topk=2048) ----
// Supports KvMode::F16, KvMode::F32, KvMode::Int8 (per-64-elem FP16 scale), and KvMode::K16V8
// across legacy flat VRAM and Paged Hybrid VRAM + Zero-Copy Mapped Pinned RAM pools.
constexpr int kM5KvPage = 64;
constexpr int kM5KvPageShift = 6;
constexpr int kM5KvPageMask = 63;

struct M5KvPoolView {
  void* k_vram = nullptr;
  void* v_vram = nullptr;
  __half* ks_vram = nullptr;
  __half* vs_vram = nullptr;
  void* idx_vram = nullptr;

  void* k_ram = nullptr;
  void* v_ram = nullptr;
  __half* ks_ram = nullptr;
  __half* vs_ram = nullptr;
  void* idx_ram = nullptr;  // nullptr => idx_vram holds all n_vram_pages + n_ram_pages pages (or flat mode)

  const int32_t* block_table = nullptr;  // [max_req, max_pages], nullptr => legacy flat [slot, kv_l, pos]
  int32_t n_vram_pages = 0;
  int32_t n_ram_pages = 0;
  int32_t n_idx_vram_pages = 0;
  int32_t max_pages = 0;
  int32_t n_kv_layers = 0;
  int32_t kv_l = 0;
  int32_t max_ctx = 0;

  static inline M5KvPoolView make_flat(void* k, void* v, __half* ks, __half* vs, void* idx,
                                       int32_t n_kv_layers_in, int32_t kv_l_in, int32_t max_ctx_in) noexcept {
    M5KvPoolView vw{};
    vw.k_vram = k;
    vw.v_vram = v;
    vw.ks_vram = ks;
    vw.vs_vram = vs;
    vw.idx_vram = idx;
    vw.block_table = nullptr;
    vw.n_kv_layers = n_kv_layers_in;
    vw.kv_l = kv_l_in;
    vw.max_ctx = max_ctx_in;
    return vw;
  }
};

void launch_m5_kv_append(const float* k_in, const float* v_in, const float* k_idx_in,
                         const M5KvPoolView& kv_view,
                         const int32_t* slot_ids, const int32_t* pos_ids,
                         int R, KvMode kv_mode, cudaStream_t s);

// Computes DSA scores and selects exact top-k positions for rows with pos + 1 > topk.
// `scores_scratch` holds R * (scores_stride > 0 ? scores_stride : kv_view.max_ctx) floats; `idx_out` holds R * topk int32s.
void launch_m5_dsa_topk(const float* q_idx, const float* w_idx, const M5KvPoolView& kv_view,
                        const int32_t* slot_ids, const int32_t* pos_ids,
                        int R, int idx_H, int idx_D, int topk, bool idx_is_f32,
                        float* scores_scratch, int32_t* idx_out, cudaStream_t s,
                        bool det_mode = false, bool single_slot_prefill = false, int max_kv_len = 0,
                        int scores_stride = 0);

// Split-KV FlashDecoding for MQA (decode/verify, R <= 64).
// `split_scratch` holds R * max_splits * Q_l * (256 + 2) floats.
// `fixed_splits > 0` forces a fixed split count (for CUDA-Graph capture!).
void launch_m5_mqa_decode(const float* q_in, const M5KvPoolView& kv_view,
                          const int32_t* slot_ids, const int32_t* pos_ids,
                          const int32_t* sparse_idx, int topk,
                          int R, int Q_l, int max_kv_len, KvMode kv_mode,
                          float* split_scratch, float* attn_out, cudaStream_t s,
                          int fixed_splits = 0);

// Prefill MQA FlashAttention for 1 slot of T tokens starting at pos0.
void launch_m5_mqa_prefill(const float* q_in, const M5KvPoolView& kv_view, int slot,
                           const int32_t* sparse_idx, int topk,
                           int T, int pos0, int Q_l, KvMode kv_mode,
                           float* attn_out, cudaStream_t s);

// Backwards-compatible flat-VRAM convenience wrappers (used by synthetic kcheck subtests).
inline void launch_m5_kv_append(const float* k_in, const float* v_in, const float* k_idx_in,
                                void* kv_k_pool, void* kv_v_pool, void* idx_k_pool,
                                __half* kv_k_scale_pool, __half* kv_v_scale_pool,
                                const int32_t* slot_ids, const int32_t* pos_ids,
                                int R, int max_ctx, int n_kv_layers, int kv_l,
                                KvMode kv_mode, cudaStream_t s) {
  const M5KvPoolView vw =
      M5KvPoolView::make_flat(kv_k_pool, kv_v_pool, kv_k_scale_pool, kv_v_scale_pool, idx_k_pool,
                              n_kv_layers, kv_l, max_ctx);
  launch_m5_kv_append(k_in, v_in, k_idx_in, vw, slot_ids, pos_ids, R, kv_mode, s);
}

inline void launch_m5_dsa_topk(const float* q_idx, const float* w_idx, const void* idx_k_pool,
                               const int32_t* slot_ids, const int32_t* pos_ids,
                               int R, int max_ctx, int n_kv_layers, int kv_l,
                               int idx_H, int idx_D, int topk, bool idx_is_f32,
                               float* scores_scratch, int32_t* idx_out, cudaStream_t s,
                               bool det_mode = false, bool single_slot_prefill = false, int max_kv_len = 0) {
  const M5KvPoolView vw =
      M5KvPoolView::make_flat(nullptr, nullptr, nullptr, nullptr, const_cast<void*>(idx_k_pool),
                              n_kv_layers, kv_l, max_ctx);
  launch_m5_dsa_topk(q_idx, w_idx, vw, slot_ids, pos_ids, R, idx_H, idx_D, topk, idx_is_f32,
                     scores_scratch, idx_out, s, det_mode, single_slot_prefill, max_kv_len);
}

inline void launch_m5_mqa_decode(const float* q_in, const void* kv_k_pool, const void* kv_v_pool,
                                 const __half* kv_k_scale_pool, const __half* kv_v_scale_pool,
                                 const int32_t* slot_ids, const int32_t* pos_ids,
                                 const int32_t* sparse_idx, int topk,
                                 int R, int Q_l, int max_ctx, int n_kv_layers, int kv_l,
                                 int max_kv_len, KvMode kv_mode,
                                 float* split_scratch, float* attn_out, cudaStream_t s,
                                 int fixed_splits = 0) {
  const M5KvPoolView vw = M5KvPoolView::make_flat(
      const_cast<void*>(kv_k_pool), const_cast<void*>(kv_v_pool),
      const_cast<__half*>(kv_k_scale_pool), const_cast<__half*>(kv_v_scale_pool),
      nullptr, n_kv_layers, kv_l, max_ctx);
  launch_m5_mqa_decode(q_in, vw, slot_ids, pos_ids, sparse_idx, topk, R, Q_l, max_kv_len, kv_mode,
                       split_scratch, attn_out, s, fixed_splits);
}

inline void launch_m5_mqa_prefill(const float* q_in, const void* kv_k_slot, const void* kv_v_slot,
                                  const __half* kv_k_scale_slot, const __half* kv_v_scale_slot,
                                  const int32_t* sparse_idx, int topk,
                                  int T, int pos0, int Q_l, KvMode kv_mode,
                                  float* attn_out, cudaStream_t s) {
  const M5KvPoolView vw = M5KvPoolView::make_flat(
      const_cast<void*>(kv_k_slot), const_cast<void*>(kv_v_slot),
      const_cast<__half*>(kv_k_scale_slot), const_cast<__half*>(kv_v_scale_slot),
      nullptr, 1, 0, pos0 + T);
  launch_m5_mqa_prefill(q_in, vw, 0, sparse_idx, topk, T, pos0, Q_l, kv_mode, attn_out, s);
}

// ---- MoE Routing, VTQ Grouped Projection Wrappers, and Combine ----
void launch_m5_router_topk(const float* router_logits, const float* exp_bias,
                           int R, int n_exp, int K_top, bool bias_in_logits,
                           bool weights_norm, float routed_scale,
                           int32_t* top_ids, float* top_w, cudaStream_t s);

// 100% GPU-side resident expert bucketing (ZERO host sync, ZERO H2D copies, CUDA-Graph safe!).
// Writes d_counts[0] = ng, d_counts[1] = n_cells, plus ptrs_up/down, starts, cell_row, cell_w.
// Optional ragged tables (`d_exp_ff_loc`, `d_vram_up_off`, `d_vram_dn_off`) skip dead experts (ff <= 0)
// and populate `d_g_ff` / `d_cell_nb` on-device.
void launch_m5_moe_bucket_resident(const int32_t* top_ids, const float* top_w,
                                   int R, int K_top, int e0, int E_l,
                                   const uint8_t* d_up_slab, size_t up_exp_bytes,
                                   const uint8_t* d_down_slab, size_t down_exp_bytes,
                                   uint64_t* d_ptrs_up, uint64_t* d_ptrs_down,
                                   int32_t* d_starts, int32_t* d_cell_row, float* d_cell_w,
                                   int32_t* d_counts, cudaStream_t s,
                                   const int32_t* d_exp_ff_loc = nullptr,
                                   const uint64_t* d_vram_up_off = nullptr,
                                   const uint64_t* d_vram_dn_off = nullptr,
                                   int32_t* d_g_ff = nullptr,
                                   int32_t* d_cell_nb = nullptr,
                                   const uint64_t* d_static_up_ptr = nullptr,
                                   const uint64_t* d_static_dn_ptr = nullptr);

// Fused Router Top-K + 100% GPU-side resident expert bucketing + zeroing d_ar_buf[0..R*D_lat)!
// Eliminates 28 bucket launches + 28 cudaMemsetAsync + keeps 512 router scores in registers!
void launch_m5_router_topk_bucket_resident(const float* router_logits, const float* exp_bias,
                                           int R, int n_exp, int K_top, bool bias_in_logits,
                                           bool weights_norm, float routed_scale,
                                           int e0, int E_l, int D_lat,
                                           const uint8_t* d_up_slab, size_t up_exp_bytes,
                                           const uint8_t* d_down_slab, size_t down_exp_bytes,
                                           int32_t* top_ids, float* top_w,
                                           uint64_t* d_ptrs_up, uint64_t* d_ptrs_down,
                                           int32_t* d_starts, int32_t* d_cell_row, float* d_cell_w,
                                           int32_t* d_counts, float* d_ar_buf_zero, cudaStream_t s,
                                           const int32_t* d_exp_ff_loc = nullptr,
                                           const uint64_t* d_vram_up_off = nullptr,
                                           const uint64_t* d_vram_dn_off = nullptr,
                                           int32_t* d_g_ff = nullptr,
                                           int32_t* d_cell_nb = nullptr,
                                           const uint64_t* d_static_up_ptr = nullptr,
                                           const uint64_t* d_static_dn_ptr = nullptr);

void launch_m5_moe_vtq_quant_act(const float* x, VtqAct128* dst, int n_rows, int K, cudaStream_t s);
void launch_m5_moe_vtq_relu2_quant_act(const float* h, VtqAct128* dst, int n_cells, int K,
                                       float clamp_c, cudaStream_t s, const int* d_counts = nullptr,
                                       const int32_t* cell_nb = nullptr);
void launch_m5_moe_vtq_rot_f32(const float* x, float* dst_qp, int n_rows, int K,
                               bool apply_relu2, float clamp_c, cudaStream_t s,
                               const int* d_counts = nullptr, const int32_t* cell_nb = nullptr);
void launch_m5_moe_vtq_rot_f16(const float* x, __half* dst_qp_f16, int n_rows, int K,
                               bool apply_relu2, float clamp_c, cudaStream_t s,
                               const int* d_counts = nullptr, const int32_t* cell_nb = nullptr);
void launch_m5_moe_vtq_up(int vtype, int ng_max, int K, int M, bool exact_mode,
                          const uint64_t* ptr_up, const int* starts, const int* cell_row,
                          const void* act_in, float* h_out, cudaStream_t s,
                          const int* d_counts = nullptr, bool decode_fast = false,
                          const int32_t* g_ff = nullptr);
void launch_m5_moe_vtq_down(int vtype, int ng_max, int K, int M, bool exact_mode, bool atomic_out,
                            const uint64_t* ptr_down, const int* starts,
                            const int* cell_row, const float* cell_w,
                            const void* act_in, float* z_out, cudaStream_t s,
                            const int* d_counts = nullptr, bool decode_fast = false,
                            const int32_t* g_ff = nullptr);
// Wave 6C-2: Neuron-Major VTQ_NM W_dn fused ReLU^2 + 50% zero-skip sparse Down kernel (operates directly on FP32 h_in!).
void launch_m5_moe_vtq_nm_down(int vtype, int ng_max, int K, int M, float clamp_c, bool atomic_out,
                               const uint64_t* ptr_down, const int* starts,
                               const int* cell_row, const float* cell_w,
                               const float* h_in, float* z_out, cudaStream_t s,
                               const int* d_counts = nullptr, bool decode_fast = false,
                               const int32_t* g_ff = nullptr);
// Prefill fast path: VTQ_NM HMMA down consuming pre-activated contiguous FP16 h_in (2x less HBM + VRAM!).
void launch_m5_moe_vtq_nm_down_f16(int vtype, int ng_max, int K, int M,
                                   const uint64_t* ptr_down, const int* starts,
                                   const int* cell_row, const float* cell_w,
                                   const __half* h_in_f16, float* z_out, cudaStream_t s,
                                   const int* d_counts = nullptr, const int32_t* g_ff = nullptr);
void launch_m5_moe_vtq_quant_act_from_f16(const __half* x_f16, VtqAct128* dst, int n_rows, int K, cudaStream_t s);
void launch_m5_moe_vtq_rot_f16_from_f16(const __half* x_f16, __half* dst_qp_f16, int n_rows, int K, cudaStream_t s);
// Threshold nc >= min_nc for Volta Tensor Core cuBLAS VTQ prefill (env VX_M5_VTQ_CUBLAS_MIN_NC, default 48; 0 disables).
int m5_vtq_cublas_min_nc();
// Wave 6C-2.1: Optional opt-in threshold nc >= min_nc for Neuron-Major VTQ_NM W_dn cuBLAS prefill
// (env VX_M5_VTQ_NM_CUBLAS_MIN_NC, default 0 = disabled, uses fused NM_QP HMMA; set >= 2 to opt in).
int m5_vtq_nm_cublas_min_nc();
// Volta Tensor Core cuBLAS VTQ Up/Down GEMM for ragged pad128 hot experts (zero extra weight VRAM; returns false on fallback).
bool launch_m5_moe_vtq_cublas_up_f16(CublasCtx* cb, int vtype, const uint8_t* w_qp, int ff_e, int D_lat,
                                     const __half* z_rot_f16, const int32_t* d_cell_row_seg, int nc,
                                     float* d_exp_h_seg, int ld_h, cudaStream_t s);
bool launch_m5_moe_vtq_cublas_down_f16(CublasCtx* cb, int vtype, const uint8_t* w_qp, int ff_e, int D_lat,
                                       const __half* h_rot_f16_seg, int ld_h,
                                       const int32_t* d_cell_row_seg, const float* d_cell_w_seg, int nc,
                                       float* d_z_out, cudaStream_t s, int* out_done_cells = nullptr);
// Wave 6C-2: Volta Tensor Core cuBLAS VTQ_NM Down GEMM for hot prefill experts (dequants W_dn_nm once + inv-rot scatter!).
bool launch_m5_moe_vtq_nm_cublas_down_f16(CublasCtx* cb, int vtype, const uint8_t* w_nm, int ff_e, int D_lat,
                                          const float* h_f32_seg, int ld_h, float clamp_c,
                                          const int32_t* d_cell_row_seg, const float* d_cell_w_seg, int nc,
                                          float* d_z_out, cudaStream_t s, int* out_done_cells = nullptr);
// Wave 1C-1: Sorted-Bucket StridedBatched cuBLAS VTQ Up+Down (batches up to 8 same-ff experts in 7 launches!).
struct M5VtqCublasBatchItem {
  uint64_t w_up;
  uint64_t w_dn;
  int32_t c_off;
  int32_t nc;
  int32_t ff_e = 0;  // 0 => uniform ff_pad; >0 (mult of 128 <= ff_pad) => ragged per-expert ff (VTQ_NM)
};
bool launch_m5_moe_vtq_cublas_batched_up_down_f16(
    CublasCtx* cb, int vtype_up, int vtype_dn, bool w_dn_nm,
    const M5VtqCublasBatchItem* items, int g_cnt, int n_pad, int ff_e, int D_lat, float clamp_c,
    const __half* z_rot_f16, const int32_t* d_cell_row, const float* d_cell_w,
    float* d_exp_h_scratch, __half* d_exp_h_rot_f16_scratch, float* d_z_out, cudaStream_t s);
// Stream-ordered 2-int write for partial cuBLAS Down fallback start/end bounds (0 sync, 0 host lifetime dependency).
void launch_m5_set_i32_pair(int32_t* d_pair, int32_t a, int32_t b, cudaStream_t s);
// Overflow-checked GPU FP32 -> FP16 conversion (sets *d_overflow_flag = 1 if any element is non-finite or |v| > 32768).
void launch_m5_f32_to_f16_checked(const float* src, __half* dst, uint32_t* d_overflow_flag, int64_t n, cudaStream_t s);
void launch_m5_f16_to_f32(const __half* src, float* dst, int64_t n, cudaStream_t s);
void launch_m5_moe_vtq_up_f16(int vtype, int ng_max, int K, int M,
                              const uint64_t* ptr_up, const int* starts, const int* cell_row,
                              const __half* act_f16, float* h_out, cudaStream_t s,
                              const int* d_counts = nullptr, const int32_t* g_ff = nullptr);
bool m5_vtq_bm64_enabled();
void launch_m5_moe_vtq_up_f16_relu2_rot(int vtype, int ng_max, int K, int M, float clamp_c,
                                        const uint64_t* ptr_up, const int* starts, const int* cell_row,
                                        const __half* act_f16, __half* h_rot_f16_out, cudaStream_t s,
                                        const int* d_counts = nullptr);
void launch_m5_moe_vtq_up_f16_relu2_f16(int vtype, int ng_max, int K, int M, float clamp_c,
                                        const uint64_t* ptr_up, const int* starts, const int* cell_row,
                                        const __half* act_f16, __half* h_f16_out, cudaStream_t s,
                                        const int* d_counts = nullptr, const int32_t* g_ff = nullptr);
void launch_m5_moe_vtq_down_f16(int vtype, int ng_max, int K, int M, bool atomic_out,
                                const uint64_t* ptr_down, const int* starts,
                                const int* cell_row, const float* cell_w,
                                const __half* act_f16, float* z_out, cudaStream_t s,
                                const int* d_counts = nullptr, const int32_t* g_ff = nullptr);
void launch_m5_moe_reduce_cells(const float* cell_out, const int* cell_row, int n_cells,
                                int R, int D_lat, float* z_out, cudaStream_t s,
                                const int* d_counts = nullptr);
void launch_m5_moe_vtq_swizzle_raw_to_qp(int vtype, const uint8_t* d_raw, uint8_t* d_qp,
                                         int M, int K, cudaStream_t s);
void launch_m5_moe_vtq_swizzle_nm_row(int vtype, const uint8_t* d_raw, uint8_t* d_nm_qp,
                                      int n_rows, int D_lat, cudaStream_t s);
void launch_m5_add_inplace(float* dst, const float* src, int64_t n, cudaStream_t s);
void launch_m5_add_f16_inplace(float* dst, const __half* src, int64_t n, cudaStream_t s);

// Zero-fence CUDA-Graph Direct-PUSH ring for Asymmetric TP4-NVLink + EP5-Asym (PCIe GPU 0 MoE Co-Processor):
// Pushes [top_ids | top_w | VtqAct128] from NVLink lead -> PCIe aux (~7.5 KB for R=4) and returns z_out (~24 KB FP32 / 12 KB BF16)!
void launch_m5_ep_aux_push_in(uint2* dst_ring, const uint32_t* d_epoch, int sync_id, size_t slot_stride,
                              const int32_t* top_ids, const float* top_w, const void* z_xq,
                              int n_cells, int n_xq_u32, cudaStream_t s);
void launch_m5_ep_aux_recv_in(const uint2* src_ring, bool is_host_ring, const uint32_t* d_epoch, int sync_id,
                              size_t slot_stride, int32_t* top_ids, float* top_w, void* z_xq,
                              int n_cells, int n_xq_u32, float* ar_buf_zero, int n_ar_zero, cudaStream_t s);
void launch_m5_ep_aux_push_out(uint2* dst_ring, const uint32_t* d_epoch, int sync_id, size_t slot_stride,
                               const float* z_out, int n_elems, bool pack_bf16, cudaStream_t s);
void launch_m5_ep_aux_recv_add(const uint2* src_ring, bool is_host_ring, const uint32_t* d_epoch, int sync_id,
                               size_t slot_stride, float* dst_ar_buf, int n_elems, bool pack_bf16, cudaStream_t s);

// ---- Multi-GPU Zero-Fence LL8 Direct-PUSH & P2P AllReduce + Row Gather/Scatter ----
struct PeerPtrs8 {
  const void* ptr[8] = {};
};

struct Ll8Peers8 {
  uint2* ptr[8] = {};
  int n_bridge = 0;         // > 0 => Warp-striped Hierarchical NVLink-Bridge LL8 (4x-8x less PCIe traffic!)
  uint8_t bridges[8] = {};  // Rank indices forming the NVLink bridge clique
};

constexpr size_t kM5Ll8WrapBarBytes = 256ULL;  // trailing [arrive[8], cleared[8], wrap_gen] barrier block

// Increments *d_epoch by 1 (CUDA-Graph-safe monotonic 32-bit epoch for EP-Aux rings).
void launch_m5_bump_epoch(uint32_t* d_epoch, cudaStream_t s);

// Increments *d_ll8_epoch by 1 (CUDA-Graph-safe) and on every 255-epoch LL16 ep8 wrap boundary
// (255->256, 510->511, ..., 0x00FFFFFF->1) runs a 2-phase all-rank barrier + full LL16 upper-ring
// invalidation so variable-R stale seq16 tags can never collide across wrap boundaries.
void launch_m5_bump_ll8_epoch(Ll8Peers8 peers, int rank, int world, bool is_host_ring,
                              uint32_t* d_epoch, size_t ll8_stride, cudaStream_t s);

// Zero-fence LL8 Direct-PUSH AllReduce (NVLink P2P, Striped Hierarchical NVLink+PCIe, or Mapped Host-RAM ring).
// pack_mode: 0 = exact FP32, 1 = FP16 pair, 2 = warp-scaled INT16 Q16, 3 = BF16 pair (FP32 exponent, zero overflow!).
void launch_m5_ll8_allreduce(Ll8Peers8 peers, int rank, int world, bool is_host_ring,
                             const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
                             float* ar_buf, int64_t n, cudaStream_t s, int pack_mode = 0);

// Fused LL8 AllReduce + Wide Residual Write (eliminates 44 kernel launches + 44 d_ar_buf round-trips!).
void launch_m5_ll8_allreduce_wide_res_write(Ll8Peers8 peers, int rank, int world, bool is_host_ring,
                                            const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
                                            const float* ar_buf, float* streams,
                                            float ret0, float ret1, float ret2,
                                            float wr0, float wr1, float wr2,
                                            int R, int D, cudaStream_t s, int pack_mode = 0);

// Self-resetting deterministic multi-CTA row reduction barrier (0 cudaMemset, CUDA-Graph safe, bit-exact across ranks).
// 128B-aligned and padded to 256B (2 full L1/L2 cache lines per row): line 0 holds partial_a/b[16], line 1 holds
// cnt/seq/inv_a/inv_b so adjacent rows never false-share cache lines on Volta sm_70.
struct alignas(128) M5RowBar {
  float partial_a[16];
  float partial_b[16];
  uint32_t cnt;
  uint32_t seq;
  float inv_a;
  float inv_b;
  uint32_t pad[28];
};
static_assert(sizeof(M5RowBar) == 256 && alignof(M5RowBar) == 128,
              "M5RowBar must be 128B-aligned and 256B per row to prevent cross-row false sharing");
static_assert(sizeof(M5RowBar::partial_a) / sizeof(float) >= 16 &&
                  sizeof(M5RowBar::partial_b) / sizeof(float) >= 16,
              "M5RowBar partial arrays must accommodate kM5RowBarMaxCtas (16) CTAs");

// Pillar 2C: Full Fused LL16-BF16 (NVLink 16B uint4 = 6xBF16+seq) / Tear-Free LL8-BF16 (PCIe P2P 8B uint2)
// AllReduce + WideResWrite + [Dual]ReadRMSNorm using deterministic self-resetting M5RowBar.
void launch_m5_ll16_bf16_ar_wide_res_rmsnorm(
    Ll8Peers8 peers, int rank, int world, bool use_ll16,
    const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
    M5RowBar* d_row_bars, int ctas_per_row,
    const float* ar_buf, float* streams,
    float ret0, float ret1, float ret2,
    float wr0, float wr1, float wr2,
    float r0a, float r1a, float r2a, const float* nwa, float* out_a,
    float r0b, float r1b, float r2b, const float* nwb, float* out_b,
    float eps, int R, int D, cudaStream_t s);

// Pillar 2C: Fused MoE AllReduce([z_out (R*D_lat) | u_sh (R*D)]) + routed_norm(z_out -> d_z_norm).
// Eliminates 28 m5_rmsnorm_kernel launches + d_ar_buf[0..R*D_lat) HBM round-trip!
void launch_m5_ll16_bf16_ar_moe_routed_norm(
    Ll8Peers8 peers, int rank, int world, bool use_ll16,
    const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
    int u_ctas_per_row,
    float* ar_buf, const float* routed_norm_w, float eps, float* z_norm_out,
    int R, int D_lat, int D, cudaStream_t s);

// Pillar 2C: Fused MTP AllReduce(d_ar_buf) + add2(d_mtp_x -> d_mtp_res) + RMSNorm(ffn_norm -> d_x_ffn, sc_norm -> d_x_sc).
// Collapses 4 launches into 1 per MTP step!
void launch_m5_ll16_bf16_ar_add2_rmsnorm(
    Ll8Peers8 peers, int rank, int world, bool use_ll16,
    const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
    M5RowBar* d_row_bars, int ctas_per_row,
    const float* ar_buf, const float* mtp_x, float* mtp_res,
    const float* ffn_norm_w, float* x_ffn_out,
    const float* sc_norm_w, float* x_sc_out,
    float eps, int R, int D, cudaStream_t s);

// Wave 6A Rank #2: Fused TP-4 mtp.proj AllReduce(d_ar_buf) -> d_mtp_x + RMSNorm(attn_norm -> d_x_mix) in 1 launch!
void launch_m5_ll16_bf16_ar_copy_rmsnorm(
    Ll8Peers8 peers, int rank, int world, bool use_ll16,
    const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
    M5RowBar* d_row_bars, int ctas_per_row,
    const float* ar_buf, float* mtp_x_out,
    const float* norm_w, float* x_norm_out,
    float eps, int R, int D, cudaStream_t s);

// Wave 6A Rank #3: Exact FP32 NVLink LL8 AllGather of TP-sharded SegRoute (router_logits [R,E] + z_in [R,D_lat]).
void launch_m5_ll8_allgather_route_f32(Ll8Peers8 peers, int rank, int world, bool is_host_ring,
                                       const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
                                       float* router_logits, int E, float* z_in, int D_lat,
                                       int R, cudaStream_t s);

// Wave 6A Rank #3: Exact FP32 P2P AllGather of TP-sharded SegRoute for prefill (R > 16).
void launch_m5_p2p_allgather_route_f32(PeerPtrs8 peer_rl, PeerPtrs8 peer_z, int rank, int world,
                                       float* router_logits, int E, float* z_in, int D_lat,
                                       int R, cudaStream_t s);

// Wave 6A Rank #2: 1-CTA zero-copy GPU root token embedding dequant (eliminates host gather_embeddings_to_gpus!).
void launch_m5_dequant_tok_embd(const int32_t* d_tok_ptr, int B,
                                const uint8_t* d_tok_embd, uint32_t tok_embd_type,
                                size_t tok_embd_row_bytes, int V, int D,
                                float* d_emb_out, float* d_emb_ver_base, int ver_stride_rows,
                                cudaStream_t s);

// Wave 6A Rank #2: Single-Graph T>0 GPU Philox Top-128 MTP Sampled Bridge (100% lossless via exact stored Dist!).
struct M5TopKStats;
void launch_m5_ll8_mtp_sampled_bridge(Ll8Peers8 peers, int rank, int world, bool is_host_ring,
                                      const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
                                      const float* d_topk_vals, const int32_t* d_topk_ids,
                                      const int32_t* d_topk_cnt, const M5TopKStats* d_topk_stats,
                                      int local_k, int depth, int step_s, bool advance_pos,
                                      const int32_t* d_root_pos, const uint64_t* d_seed,
                                      const float* d_samp_params,  // [4]: {inv_t, top_k_f, top_p, min_p}
                                      int32_t* d_chain_toks, int32_t* d_sampled_n,
                                      int32_t* d_sampled_toks, double* d_sampled_probs,
                                      int32_t* d_mtp_pos,
                                      const uint8_t* d_tok_embd, uint32_t tok_embd_type,
                                      size_t tok_embd_row_bytes, int V, int D,
                                      float* d_emb_next, float* d_emb_ver_base,
                                      cudaStream_t s);

// Fused 1-block GPU inter-step MTP bridge (100% CUDA-Graph safe, ZERO CPU sync between MTP steps!):
// Exchanges B * 24 bytes (max_val, argmax_idx, zsum for B = 1..8 concurrent slots) across all ranks via LL8,
// writes global winning (tok, prob) to d_chain_toks[b * depth + step_s] / d_chain_probs[b * depth + step_s],
// optionally advances d_mtp_pos[0..B-1] += 1, and cooperatively dequants winning token rows from mapped-pinned
// d_tok_embd into d_emb_next[b * D] and/or d_emb_ver_base[(b * (depth + 1) + step_s + 1) * D].
void launch_m5_ll8_mtp_step_bridge(Ll8Peers8 peers, int rank, int world, bool is_host_ring,
                                   const uint32_t* d_epoch, int sync_id, size_t ll8_stride,
                                   const float* d_argmax_val, const int32_t* d_argmax_idx,
                                   const float* d_argmax_zsum,
                                   int B, int depth, int step_s, bool advance_pos,
                                   int32_t* d_chain_toks, float* d_chain_probs,
                                   int32_t* d_mtp_pos,
                                   const uint8_t* d_tok_embd, uint32_t tok_embd_type,
                                   size_t tok_embd_row_bytes, int V, int D,
                                   float* d_emb_next, float* d_emb_ver_base,
                                   cudaStream_t s);

// Slot-indexed row gather/scatter for CUDA-Graph-safe d_slot_h_final / d_slot_h_mtp updates.
void launch_m5_gather_rows(const float* pool, const int32_t* slot_ids, float* dst, int R, int D, cudaStream_t s);
void launch_m5_scatter_rows(const float* src, const int32_t* slot_ids, float* pool, int R, int D, cudaStream_t s);

void launch_m5_f32_to_f16(const float* src, __half* dst, int64_t n, cudaStream_t s);
void launch_m5_p2p_allreduce_f16(PeerPtrs8 peers, int rank, int world, float* dst, int64_t n, cudaStream_t s);
// Wave 6B Rank #9: 2-Stage NVLink Reduce-Scatter + AllGather FP16 AllReduce (2x less NVLink traffic in prefill!).
void launch_m5_p2p_rs_f16(PeerPtrs8 peers_in_f16, int rank, int world, float* dst_f32, __half* rs_out_f16,
                          int64_t n, cudaStream_t s);
void launch_m5_p2p_ag_f16(PeerPtrs8 peers_rs_f16, int rank, int world, float* dst_f32,
                          int64_t n, cudaStream_t s);
// Sequence-Parallel Prefill Fused RS (or local u1+u2) + WideResWrite + [Dual]ReadRMSNorm on 1/world rows -> FP16 rs_out!
void launch_m5_p2p_rs_wide_res_rmsnorm_f16(
    bool has_ar, PeerPtrs8 peers_in_f16, int rank, int world,
    const float* u1_local, const float* u2_local,
    float* streams,
    float ret0, float ret1, float ret2,
    float wr0, float wr1, float wr2,
    float r0a, float r1a, float r2a, const float* nwa, float* out_a, __half* rs_out_a,
    float r0b, float r1b, float r2b, const float* nwb, float* out_b, __half* rs_out_b,
    float eps, int R, int D, cudaStream_t s);
// 1-Root FP16 P2P reduce + round-back: writes FP16 broadcast into `bcast_f16` and the exact
// FP16-rounded FP32 values into `dst_f32` so Root and all non-root ranks stay bit-exact identical.
void launch_m5_p2p_allreduce_f16_root(PeerPtrs8 peers, int world, float* dst_f32, __half* bcast_f16,
                                      int64_t n, cudaStream_t s);
void launch_m5_p2p_allreduce_f32(PeerPtrs8 peers, int rank, int world, float* dst, int64_t n, cudaStream_t s);

// Per-row GPU penalty descriptor (matches spec::apply_mask_and_penalties for penalty_last_n <= 64).
struct M5PenaltyDesc {
  int32_t n = 0;
  float repeat_penalty = 1.0f;
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  int32_t ids[64] = {};
  int32_t cnts[64] = {};
};

// Applies repeat/presence/frequency penalties in-place to local vocab shard logits [R, V_local].
void launch_m5_apply_logit_penalties(float* logits, int R, int V_local, int v0,
                                     const M5PenaltyDesc* pen_descs, cudaStream_t s);

// Computes per-row (max_val, global_argmax[, softmax_zsum]) over local vocab shard [v0, v0 + V_local) with optional bitmask.
void launch_m5_argmax(const float* logits, int R, int V_local, int v0,
                      float* max_val_out, int32_t* argmax_out, cudaStream_t s,
                      const uint32_t* mask_words = nullptr, int mask_stride_words = 0,
                      float* zsum_out = nullptr);

// Per-rank per-row exact FP64 softmax reduction summary emitted by m5_logits_topk_kernel.
// Binary-identical to vx::mistral5::M5TopKShardStats (24 bytes, 8-byte aligned).
struct alignas(8) M5TopKStats {
  double z_sum;
  float max_scaled;
  float max_raw;
  int32_t total_valid;
  uint32_t flags;  // bit 0: scaled_inf, bit 1: z_sum computed
};

constexpr int kM5TopKParts = 32;

// Optional 2-stage 32-CTA parallel scratch for launch_m5_logits_topk (~526 KB per TP rank for R <= 16).
// Distributes the 65,536-elem vocab scan and FP64 ::exp() Z_sum reduction across 32 SMs (~22x faster!).
struct M5TopKScratch {
  float* part_vals = nullptr;       // [R_cap * kM5TopKParts * 128]
  int32_t* part_ids = nullptr;      // [R_cap * kM5TopKParts * 128]
  int32_t* part_cnt = nullptr;      // [R_cap * kM5TopKParts]
  M5TopKStats* part_stats = nullptr; // [R_cap * kM5TopKParts]
  bool valid() const {
    return part_vals != nullptr && part_ids != nullptr && part_cnt != nullptr && part_stats != nullptr;
  }
};

// Extracts exact local Top-K (1 <= K_req <= 128) finite allowed (val, global_id) pairs per row
// using 3-pass 11-11-10 radix histogram (deterministic lowest-id tie-break, zero full-vocab D2H).
// When `row_inv_t != nullptr && stats_out != nullptr` and `row_inv_t[r] > 0`, also computes exact
// per-shard (max_scaled, FP64 Z_sum, total_valid) inside Pass 1/Pass 2 with ZERO extra HBM passes!
// When `scratch != nullptr && scratch->valid() && V_local > 4096`, runs 2-stage 32-CTA parallel reduction.
void launch_m5_logits_topk(const float* logits, int R, int V_local, int v0, int K_req,
                           const uint32_t* mask_words, int mask_stride_words,
                           float* topk_vals_out, int32_t* topk_ids_out, int32_t* topk_cnt_out,
                           cudaStream_t s,
                           const float* row_inv_t = nullptr,
                           M5TopKStats* stats_out = nullptr,
                           const M5TopKScratch* scratch = nullptr);

// Trace helper: computes L2 norm of 3 streams + copies s0[0..3] for row 0.
void launch_m5_stream_trace(const float* streams, int D, float* out7, cudaStream_t s);

// DFlash2 / D2TAP02 Wide-Residual readout tap (CUDA-Graph safe):
// Computes v = r0*s0 + r1*s1 + r2*s2 and writes FP16 into tap_buf[(r * row_layers + tap_slot) * D + d].
void launch_m5_tap_readout_f16(const float* streams, float r0, float r1, float r2,
                               void* tap_buf_f16, int tap_slot, int row_layers, int R, int D, cudaStream_t s);
void launch_m5_tap_copy_f16(const float* h_final, void* tap_buf_f16, int tap_slot, int row_layers,
                            int R, int D, cudaStream_t s);

}  // namespace vx::mistral5::vtq_mod::kern
