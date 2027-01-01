#pragma once
// Native Ampere sm_80/sm_86 CUDA kernel launchers for Gemma 4 MoE (26B-A4B) and DFlash drafter.
// Supports ALL 30+ GGML quant formats via vx::kern::deq32<T> + cuBLAS Tensor Core FP16 GEMM prefill.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "core/kv_mode.h"
#include "spec/dsampler.h"

namespace vx::gemma4::kern {

// Per-device dynamic cuBLAS state (loaded via vx::gpu::dlopen_cublas, zero link-time dependency).
struct CublasCtx {
  int dev = 0;
  bool tried = false;
  bool usable = false;
  void* handle = nullptr;
  void* ws = nullptr;
  __half* w_f16 = nullptr;
  size_t w_cap = 0;
  __half* x_f16 = nullptr;
  size_t x_cap = 0;
};

void cublas_init(CublasCtx& ctx, int dev, cudaStream_t s);
void cublas_destroy(CublasCtx& ctx);

// ---- Universal GGML Linear Projection (ALL 30+ GGML formats) ----
// Y [R, M] = X [R, K] @ W^T [K, M] (optional + Y if add_to_y).
// Handles arbitrary K divisible by the format's block size (including Gemma 4 K=704, 2112, 2816, 4096, 8192).
// - R < 16 or det_mode or exact_mode: warp-parallel exact deq32<T> GEMV (or fast dp4a for Q8_0 when !exact_mode).
// - R >= 16 && !det_mode && !exact_mode && cb->usable: dequant W -> FP16 + cuBLAS Tensor Core GEMM (FP32 accum).
void launch_g4_linear(CublasCtx* cb, uint32_t w_type, const void* W, size_t row_bytes,
                      const float* X, float* Y,
                      int R, int M, int K, int ld_x, int ld_y,
                      bool add_to_y, bool exact_mode, bool det_mode, cudaStream_t s);

// Token embedding lookup + Gemma 4 sqrt(n_embd) scaling (supports ALL GGML formats on GPU).
void launch_g4_embed_lookup(uint32_t w_type, const void* W, size_t row_bytes,
                            const int32_t* token_ids, int R, int n_embd, int n_vocab,
                            float embd_scale, float* out, cudaStream_t s);

// FITQ 1.0 Int8Row token embedding lookup + Gemma 4 sqrt(n_embd) scaling:
// out[r, c] = __half2float(d_scale_f16[tid]) * (float(d_u8[tid * H + c]) - 128.0f) * embd_scale
void launch_g4_embed_lookup_fitq1_int8row(const uint8_t* d_u8, const uint16_t* d_scale_f16,
                                          const int32_t* d_tok_ids, int R, int H, int V,
                                          float embd_scale, float* d_x, cudaStream_t s);

// Row-wise absolute maximum over FP32 X [R, K] -> row_amax[R] (for TP-shared FITQ 1.0 A8 scaling).
void launch_g4_row_amax_f32(const float* X, float* row_amax, int R, int K, cudaStream_t s);

// Quantize pre-rotated FP32 activations X [R, K] to INT8 using a shared per-row amax[R]:
//   amax = max(row_amax[r], 1e-8f), dst_i8[r, c] = clamp(rint(X[r, c] * (127.0f / amax)), -127, 127),
//   x_scale[r] = amax / 127.0f, x_sum[r] = sum_c dst_i8[r, c].
// Safe when `row_amax == x_scale` (read completes across CTA before final write).
void launch_g4_quantize_a8_with_amax(const float* X, const float* row_amax,
                                     int8_t* dst_i8, float* x_scale, int32_t* x_sum,
                                     int R, int K, cudaStream_t s);

// ---- Normalization, Activations & Residuals ----
// Direct RMSNorm: out = (x / rms(x)) * (w ? w : 1.0f), NO +1 offset.
void launch_g4_rmsnorm(const float* x, const float* w_opt, float eps, float* out,
                       int R, int D, cudaStream_t s);

// Router input preparation: out = rms_norm_noweight(x, eps) * inv_sqrt_d * (scale_opt ? scale_opt : 1.0f).
void launch_g4_router_input_norm(const float* x, const float* scale_opt, float eps,
                                 float inv_sqrt_d, float* out, int R, int D, cudaStream_t s);

// GeGLU: out[i] = gelu_pytorch_tanh(gate[i]) * up[i]
void launch_g4_geglu(const float* gate, const float* up, float* out, int64_t n, cudaStream_t s);

// Per-cell GeGLU for fused FITQ 1.0 routed-expert gate_up output [nc, 2*exp_ff] -> [nc, exp_ff].
void launch_g4_geglu_fused_cells(const float* d_gate_up, float* d_act, int nc, int exp_ff, cudaStream_t s,
                                 const int32_t* d_counts = nullptr);

// Per-cell GeGLU for split FITQ 1.0 routed-expert gate [nc, exp_ff] + up [nc, exp_ff] -> [nc, exp_ff].
void launch_g4_geglu_split_cells(const float* d_gate, const float* d_up, float* d_act, int nc, int exp_ff,
                                 cudaStream_t s, const int32_t* d_counts = nullptr);

// SwiGLU (for DFlash Qwen3 backbone): out[i] = silu(gate[i]) * up[i]
void launch_g4_swiglu(const float* gate, const float* up, float* out, int64_t n, cudaStream_t s);

// Residual + optional RMSNorm on sublayer output: dst[r,d] = base[r,d] + rms_norm(sub[r,d], norm_w, eps)
// Optional scalar multiplier `layer_scale` applied to final result (pass 1.0f if absent).
void launch_g4_residual_postnorm(const float* base, const float* sub, const float* norm_w_opt,
                                 float eps, float layer_scale, float* dst,
                                 int R, int D, cudaStream_t s);

// Add two tensors elementwise: dst[i] = a[i] + b[i]
void launch_g4_add2(const float* a, const float* b, float* dst, int64_t n, cudaStream_t s);

// In-place logit softcapping: logits[i] = softcap * tanhf(logits[i] / softcap)
void launch_g4_softcap_inplace(float* logits, int64_t n, float softcap, cudaStream_t s);

// Pack FP32 [R, D] into BF16 [R, total_taps * D] at tap slot `tap_idx` (for DFlash context taps).
void launch_g4_pack_tap_bf16(const float* x_f32, uint16_t* dst_bf16,
                             int R, int D, int tap_idx, int n_taps, cudaStream_t s);

// ---- Gemma 4 QKV Prep, Proportional NeoX RoPE, K==V, Weightless V-Norm & KV Cache Write ----
// Supports both SWA (hd=256, 16Q/8KV, full NeoX RoPE, sliding ring) and Global (hd=512, 16Q/2KV, p-RoPE 25%, K==V),
// as well as DFlash (hd=128, 32Q/8KV, full NeoX RoPE, no V-norm).
// - When `v_in == nullptr` (`k_eq_v`): uses raw `k_in` BEFORE k_norm/RoPE as V input!
// - When `v_norm_noweight == true`: applies weightless RMSNorm to every V head!
// - `rope_freqs_opt` (length `head_dim / 2`): optional per-pair inverse frequency divisor (Llama/Gemma4 rope_freqs.weight).
//   If `rope_freqs_opt == nullptr`, computes exact `pow(rope_base, -2*p / (use_prop_base ? head_dim : rope_dim))`.
// - Supports all 7 KvModes (F16, K32V16, F32, Int8, Q4, K16V8, K8V4).
// - KV cache layout per layer: `[max_slots, kv_cap, n_head_kv, head_dim]` where `kv_cap = is_swa ? swa_cap : max_ctx`.
void launch_g4_qkv_prep_and_kv_write(
    float* q_io,                  // [R, n_head_q * head_dim] in/out
    const float* k_in,            // [R, n_head_kv * head_dim]
    const float* v_in_opt,        // [R, n_head_kv * head_dim] or nullptr if K == V
    const float* q_norm_w_opt,    // [head_dim]
    const float* k_norm_w_opt,    // [head_dim]
    const float* rope_freqs_opt,  // [head_dim / 2] or nullptr
    const int32_t* slot_ids,      // [R]
    const int32_t* pos_ids,       // [R]
    int R, int n_head_q, int n_head_kv, int head_dim, int half_rope,
    float rope_base, bool prop_rope_denom, float rms_eps,
    bool v_norm_noweight, bool is_swa, int kv_cap,
    KvMode kv_mode,
    void* kv_k_pool, void* kv_v_pool,
    void* kv_k_scale_pool, void* kv_v_scale_pool,
    cudaStream_t s);

// ---- Gemma 4 Attention (scale = 1.0f for Gemma 4, 1/sqrt(hd) for DFlash) ----
// Supports hd=128, 256, 512; SWA ring wrap (`sliding_window > 0`) and Global causal (`sliding_window == 0`);
// optional chain/bidirectional mask (`bidir_len > 0` for DFlash draft block or per-row `img_bidir_end_opt` for
// Gemma 4 multimodal image spans preserving SWA window bounds); all 7 KvModes (with 256-pt FWHT on Q4/K8V4).
// Uses Split-KV Flash-Decoding for long contexts when `split_scratch != nullptr` and `max_kv_len >= 128`.
void launch_g4_attention(
    const float* q_in,            // [R, n_head_q * head_dim]
    const void* kv_k_pool,        // [max_slots, kv_cap, n_head_kv, head_dim]
    const void* kv_v_pool,
    const void* kv_k_scale_pool,
    const void* kv_v_scale_pool,
    const int32_t* slot_ids,      // [R]
    const int32_t* pos_ids,       // [R]
    int R, int n_head_q, int n_head_kv, int head_dim,
    float attn_scale, bool is_swa, int sliding_window, int kv_cap,
    int max_kv_len, KvMode kv_mode,
    float* split_scratch, size_t split_scratch_floats,
    float* attn_out,              // [R, n_head_q * head_dim]
    cudaStream_t s,
    bool bidirectional_block = false, int block_start_pos = 0, int block_len = 0,
    bool det_mode = false,
    const int32_t* img_bidir_end_opt = nullptr,
    int contig_slot = -1, int contig_pos0 = 0);

// ---- Gemma 4 Router Top-K + L1 Renorm + Per-Expert Down Scale ----
// router_logits: [R, n_exp] FP32
// per_exp_scale_opt: [n_exp] FP32 (`ffn_down_exps.scale`), multiplied after L1 renorm
// Outputs top_ids [R, K_top] and top_w [R, K_top].
void launch_g4_router_topk(const float* router_logits, const float* per_exp_scale_opt,
                           int R, int n_exp, int K_top,
                           int32_t* top_ids, float* top_w, cudaStream_t s);

// Build sorted-ascending GPU MoE groups directly on-device when all local experts live in a contiguous static slab.
// Eliminates per-layer host cudaStreamSynchronize + D2H top_ids/top_w + 6x H2D pointer/index copies!
void launch_g4_build_moe_groups(
    const int32_t* top_ids, const float* top_w,
    int R, int K_top, int E_l, int e0, int ng_launch,
    uint64_t static_slab_base, size_t one_tot, size_t off_up, size_t off_down,
    uint64_t* d_ptrs_gate, uint64_t* d_ptrs_up, uint64_t* d_ptrs_down,
    int32_t* d_starts, int32_t* d_cell_row, float* d_cell_w, cudaStream_t s,
    bool det_mode = true);

// ---- Gemma 4 Grouped MoE (All GGML Formats, Fused gate_up OR Split gate+up) ----
// Each group g in [0, ng) owns cells [starts[g], starts[g+1]).
// `d_ptrs_gate[g]`, `d_ptrs_up[g]`, `d_ptrs_down[g]` point to device weights for expert g:
// - If `fused_gate_up`: `d_ptrs_gate[g]` points to `[2*exp_ff, H]`, rows `[0..exp_ff)` = gate, `[exp_ff..2*exp_ff)` = up
//   (so `d_ptrs_up[g] = d_ptrs_gate[g] + exp_ff * gate_row_bytes`).
// Computes h_act[cell, exp_ff] = GeGLU(e_in[cell_row[cell]] @ W_gate^T, e_in[cell_row[cell]] @ W_up^T).
void launch_g4_moe_gate_up_geglu(
    uint32_t gate_type, size_t gate_row_bytes,
    uint32_t up_type, size_t up_row_bytes,
    int ng, int n_cells, int H, int exp_ff,
    const uint64_t* d_ptrs_gate, const uint64_t* d_ptrs_up,
    const int32_t* d_starts, const int32_t* d_cell_row,
    const float* e_in, float* h_act_out, cudaStream_t s,
    float* tmp_up_scratch = nullptr, bool det_mode = false);

// Computes z_out[cell_row[cell], :] += cell_w[cell] * (h_act[cell] @ W_down[g]^T).
// When `atomic_out == false`, writes weighted per-cell output into `cell_out[cell, H]` for deterministic reduction.
void launch_g4_moe_down(
    uint32_t down_type, size_t down_row_bytes,
    int ng, int n_cells, int exp_ff, int H,
    bool atomic_out,
    const uint64_t* d_ptrs_down,
    const int32_t* d_starts, const int32_t* d_cell_row, const float* d_cell_w,
    const float* h_act, float* cell_out_opt, float* z_out, cudaStream_t s);

// Deterministic cell reduction: z_out[r, d] += sum_{c: cell_row[c] == r} cell_out[c, d]
void launch_g4_moe_reduce_cells(const float* cell_out, const int32_t* cell_row,
                                int n_cells, int R, int H, float* z_out, cudaStream_t s);

// ---- Helper: Unpack BF16 taps -> FP32 (for DFlash ingest) ----
void launch_g4_unpack_bf16(const uint16_t* src_bf16, int64_t n, float* dst_f32, cudaStream_t s);

// ---- Helper: Fill repeated mask token embedding into rows [1..q_len-1] ----
void launch_g4_fill_rows(const float* row_vec, int n_rows, int D, float* dst, cudaStream_t s);

// ---- Helper: Stream-ordered GPU fill for contiguous (slot, pos) metadata (eliminates async H2D pinned races) ----
void launch_g4_fill_slot_pos(int32_t* d_slots, int32_t* d_pos, int32_t slot, int32_t start_pos, int n,
                             cudaStream_t s, int32_t* d_tok0_opt = nullptr, int32_t tok0 = 0);

// ---- Helper: Copy specific KV slot/range for snapshot/restore ----
void launch_g4_argmax_simple(const float* logits, int R, int V, int32_t* argmax_out, cudaStream_t s);


// ---- GPU Device Sampler (Lossless T>0 RAW + DFlash Verification) ----
struct G4DsBuildJob {
  int32_t row;
  int32_t mask;
  int32_t pen_off;
  int32_t pen_n;
  int32_t param;
  int32_t drafter;
  int32_t out;
  int32_t reserved;
};

struct G4DsPlainDrawJob {
  int32_t q;
  int32_t pos;
  int32_t param;
  int32_t out;
};

struct G4DsDraftDrawJob {
  int32_t q;
  int32_t pos;
  int32_t node;
  int32_t param;
  int32_t out;
  int32_t reserved;
};

void launch_g4_ds_build(
    const G4DsBuildJob* jobs, int n_jobs, const vx::spec::ds::Params* params,
    float* rows, int V, const uint32_t* masks, const int32_t* pen_tok, const int32_t* pen_cnt,
    vx::spec::ds::RowDist* dists, int32_t* list_ids, double* list_e, int cap, cudaStream_t s);

void launch_g4_ds_draw_plain(
    const G4DsPlainDrawJob* jobs, int n_jobs, const vx::spec::ds::Params* params,
    const vx::spec::ds::RowDist* dists, const float* rows, const int32_t* ids, const double* e,
    int cap, int V, int32_t* out_tok, cudaStream_t s);

void launch_g4_ds_draw_draft(
    const G4DsDraftDrawJob* jobs, int n_jobs, const vx::spec::ds::Params* params,
    const vx::spec::ds::RowDist* dists, const float* rows, const int32_t* ids, const double* e,
    int cap, int V, int32_t* out_tok, cudaStream_t s);

void launch_g4_ds_walk_chain(
    const vx::spec::ds::WNode* nodes, const int32_t* cand,
    const vx::spec::ds::Params* param, int root_pos, int V, int cap,
    const vx::spec::ds::RowDist* tgt_dists, const float* tgt_rows, const int32_t* tgt_ids, const double* tgt_e,
    const vx::spec::ds::RowDist* q_dists, const float* q_rows, const int32_t* q_ids, const double* q_e,
    vx::spec::ds::WalkOut* out, cudaStream_t s);

}  // namespace vx::gemma4::kern
