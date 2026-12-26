#pragma once
// Native Ampere sm_80/sm_86 CUDA kernels for Morrowmake FITQ 1.0 (.fitq) containers:
//   - Input rotation R_in(x) = had_b(sigma_in * x) + A8 quantization (x_i8, x_scale, x_sum) for rot_in in [1..4096]
//   - Output inverse rotation R_out^-1(y~) = sigma_out * had_b(y~) for rot_out in [1..128]
//   - All 7 FITQ 1.0 packed trellis codes (t2, t2p5, t3, t3p5, t4, t5, t6) on 16x16 tiles:
//       * Exact FP32 rotated mode (--mode exact)
//       * Fast Decode/Verify dp4a.u32.s32 (16 rows/warp, 1-shuffle row reduction, R_tile=4)
//       * Fast Prefill Ampere INT8 Tensor Core mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 (zero sm_q transpose!)
//   - Plain8 (u8[M, K], s_row[M]) Dense Linear + Prefill IMMA + Fused 2-Stage Masked LM Head Argmax
//   - Mixed-code Grouped MoE Up & Down (supports heterogeneous codes per expert within one layer & CUDA graphs)
#include <cuda_runtime.h>

#include <cstdint>

namespace vx::mistral5::fitq1 {

// Matches vx::fitq::CodeType enum values (1..7) without requiring host-only fitq_file.h in CUDA headers.
enum CodeId : uint8_t {
  kCodeNone = 0,
  kCodeT2 = 1,
  kCodeT2P5 = 2,
  kCodeT3 = 3,
  kCodeT3P5 = 4,
  kCodeT4 = 5,
  kCodeT5 = 6,
  kCodeT6 = 7,
};

// Compact 48-byte device descriptor for one FITQ 1.0 packed matrix or routed expert.
struct alignas(8) Fitq1ExpertDesc {
  const uint32_t* streams = nullptr;    // [(M/16)*(K/16)*W] u32
  const uint16_t* s_row = nullptr;      // [M] fp16 row scales
  const uint32_t* out_signs = nullptr;  // [ceil(M/32)] u32 (nullptr if rot_out == 1)
  const uint32_t* sign_in = nullptr;    // [ceil(K/32)] u32 (nullptr if rot_in == 1)
  float unit = 0.0f;
  int32_t c256 = 0;
  uint8_t code = kCodeNone;
  uint8_t pad_[3] = {};
  uint16_t rot_in = 1;
  uint16_t rot_out = 1;
};

// Scratch pointers for rotated A8 / FP32 activations (allocated once per RankCtx).
struct Fitq1ActScratch {
  int8_t* x_i8 = nullptr;       // [max_rows, max_K]
  float* x_scale = nullptr;     // [max_rows]
  int32_t* x_sum = nullptr;     // [max_rows]
  float* x_rot_f32 = nullptr;   // [max_rows, max_K] (used when exact_mode || K > 4096)
  float* y_tmp = nullptr;       // [max_rows, max_M] (used when rot_out > 1 && add_to_y, or split staging)
};

// ---- Input Rotation + A8 Quantization / Exact FP32 Rotation ----

// Computes x_rot = R_in(x) (with optional fused clamped_relu2), then A8-quantizes into (x_i8, x_scale, x_sum).
// When K > 4096, `f32_tmp` must hold at least R * K floats; when K <= 4096, runs 100% in registers + smem.
void launch_m5_fitq1_rot_a8(const float* x, const uint32_t* sign_in, int R, int K, int rot_in,
                            bool apply_relu2, float clamp_c,
                            int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out,
                            float* f32_tmp, cudaStream_t s);

// Exact FP32 input rotation x_rot = R_in(x) (with optional fused clamped_relu2) for --mode exact.
void launch_m5_fitq1_rot_f32(const float* x, const uint32_t* sign_in, int R, int K, int rot_in,
                             bool apply_relu2, float clamp_c,
                             float* x_rot_out, cudaStream_t s);

// Grouped per-expert input rotation + fused clamped_relu2 + A8 quant for MoE down (each expert has its own sign_in!).
// Supports CUDA-Graph live counts via `d_counts` (`d_counts[0] = ng`, `d_counts[1] = n_cells`).
// Optional `known_rot_in` (e.g. 256/512/1024 when uniform across layer experts) trims dynamic SMEM for higher occupancy.
void launch_m5_fitq1_moe_rot_a8(const float* h_in, const Fitq1ExpertDesc* dn_descs,
                                const int32_t* starts, int ng_max, int cells_max, int K,
                                bool apply_relu2, float clamp_c,
                                int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out,
                                float* f32_tmp, cudaStream_t s, const int32_t* d_counts = nullptr,
                                int known_rot_in = 0,
                                const Fitq1ExpertDesc* up_descs_invrot = nullptr);

void launch_m5_fitq1_moe_rot_f32(const float* h_in, const Fitq1ExpertDesc* dn_descs,
                                 const int32_t* starts, int ng_max, int cells_max, int K,
                                 bool apply_relu2, float clamp_c,
                                 float* x_rot_out, cudaStream_t s, const int32_t* d_counts = nullptr);

// ---- Output Inverse Rotation R_out^-1(y~) = sigma_out * had_b(y~) ----

// Applies inverse output rotation in-place (dst == src) or out-of-place, with optional add_to_y.
void launch_m5_fitq1_inv_rot_out(const float* y_tilde, const uint32_t* out_signs,
                                 int R, int M, int ld_in, int ld_out, int rot_out,
                                 bool add_to_y, float* y_out, cudaStream_t s);

// ---- Dense Linear Projections (Packed T2..T6 & Plain8) ----

// Packed matrix Y [R, M] = R_out^-1(W~ * R_in(X)) using pre-rotated activations (x_i8/x_scale/x_sum or x_rot_f32).
void launch_m5_fitq1_packed_linear(uint8_t code, const uint32_t* streams, const uint16_t* s_row,
                                   const uint32_t* out_signs, float unit, int32_t c256, int rot_out,
                                   const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                   const float* x_rot_f32,
                                   int R, int M, int K, int ld_y, bool add_to_y,
                                   bool exact_mode, bool det_mode,
                                   float* y_out, float* y_tmp, cudaStream_t s);

// Fused split-output packed matrix: rows [0..split_m) -> y1 [R, ld_y1], rows [split_m..M) -> y2 [R, ld_y2].
// Requires (split_m % rot_out) == 0 and (M % rot_out) == 0 when rot_out > 1 (zero temp buffer, 2 launches instead of 8!).
void launch_m5_fitq1_packed_linear_split2(uint8_t code, const uint32_t* streams, const uint16_t* s_row,
                                          const uint32_t* out_signs, float unit, int32_t c256, int rot_out,
                                          const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                          const float* x_rot_f32,
                                          int R, int split_m, int M, int K,
                                          float* y1, int ld_y1, float* y2, int ld_y2,
                                          bool exact_mode, bool det_mode, cudaStream_t s);

// Plain8 matrix Y [R, M] = R_out^-1(W~ * R_in(X)) using pre-rotated activations.
void launch_m5_fitq1_plain8_linear(const uint8_t* u8_w, const uint16_t* s_row,
                                   const uint32_t* out_signs, int rot_out,
                                   const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                   const float* x_rot_f32,
                                   int R, int M, int K, int ld_y, bool add_to_y,
                                   bool exact_mode, bool det_mode,
                                   float* y_out, float* y_tmp, cudaStream_t s);

// Fused split-output Plain8 matrix: rows [0..split_m) -> y1 [R, ld_y1], rows [split_m..M) -> y2 [R, ld_y2].
void launch_m5_fitq1_plain8_linear_split2(const uint8_t* u8_w, const uint16_t* s_row,
                                          const uint32_t* out_signs, int rot_out,
                                          const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                          const float* x_rot_f32,
                                          int R, int split_m, int M, int K,
                                          float* y1, int ld_y1, float* y2, int ld_y2,
                                          bool exact_mode, bool det_mode, cudaStream_t s);

// Fused vocab-sharded Plain8 LM head (rot_out == 1) + 2-stage Argmax (zero global d_logits traffic!).
// Returns true if handled natively (R <= 16 && (K & 15) == 0 && rot_out == 1).
bool launch_m5_fitq1_plain8_lm_argmax(const uint8_t* u8_w, const uint16_t* s_row,
                                      const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                      const float* x_rot_f32,
                                      int R, int V_local, int v0, int K, bool exact_mode,
                                      float* blk_val_scratch, int32_t* blk_idx_scratch,
                                      float* max_val_out, int32_t* argmax_out, cudaStream_t s,
                                      const uint32_t* mask_words = nullptr, int mask_stride_words = 0,
                                      float* blk_lse_scratch = nullptr, float* sum_exp_out = nullptr);

// ---- Draft-Only Compact Group-32 Q4 Shortlist LM Head (MTP drafting only; target verify stays full!) ----

// Quantizes `V_draft` rows of `u8_w` (indexed by `d_ids[i] - v0`) into group-32 symmetric 4-bit nibbles + FP16 scales.
// Entries with `d_ids[i] < 0` are skipped (unused dynamic tail slots).
void launch_m5_fitq1_build_q4_draft_lm(const uint8_t* u8_w, const uint16_t* s_row,
                                       const int32_t* d_ids, int V_draft, int v0, int K,
                                       uint8_t* q4_out, uint16_t* sblk_out, cudaStream_t s);

// Quantizes `V_draft` rows of GGML `Q8_0` LM head (34 B per 32 elems, indexed by `d_ids[i] - v0`)
// into the exact same group-32 symmetric 4-bit format (`q4_out` + `sblk_out`) for MTP Q4 draft speedup!
void launch_m5_q8_0_build_q4_draft_lm(const uint8_t* q8_w,
                                      const int32_t* d_ids, int V_draft, int v0, int K,
                                      uint8_t* q4_out, uint16_t* sblk_out, cudaStream_t s);

// Direct row-wise symmetric FP32 -> INT8 activation quantizer (rot_in == 1, arbitrary K) for Q8_0-backed Q4 draft LM.
void launch_m5_q4_draft_quant_x(const float* x, int R, int K,
                                int8_t* x_i8_out, float* x_scale_out, cudaStream_t s);

// Fused Q4 Draft LM Head + 2-stage Masked Argmax (outputs global token IDs from `d_ids`; skips `d_ids[i] < 0`).
// Handles V_draft == 0 cleanly (emits -FLT_MAX / -1 on ranks without shortlist rows).
bool launch_m5_fitq1_q4_draft_lm_argmax(const uint8_t* q4_w, const uint16_t* s_blk, const int32_t* d_ids,
                                        const int8_t* x_i8, const float* x_scale,
                                        int R, int V_draft, int K,
                                        float* blk_val_scratch, int32_t* blk_idx_scratch,
                                        float* max_val_out, int32_t* argmax_out, cudaStream_t s,
                                        const uint32_t* mask_words = nullptr, int mask_stride_words = 0,
                                        float* blk_lse_scratch = nullptr, float* sum_exp_out = nullptr);

// Q4 Draft LM Head mapped logits [R, V_draft] for GPU Top-K sampling / grammar-guided drafting (emits -INF for d_ids[i] < 0).
bool launch_m5_fitq1_q4_draft_lm_logits(const uint8_t* q4_w, const uint16_t* s_blk, const int32_t* d_ids,
                                        const int8_t* x_i8, const float* x_scale,
                                        int R, int V_draft, int K,
                                        float* logits_out, cudaStream_t s);

// ---- Grouped MoE FITQ 1.0 Up & Down (Mixed-Code + CUDA-Graph Safe) ----

// Fused Router Top-K + GPU-side Resident FITQ 1.0 Expert Bucketing (zero host sync, CUDA-Graph safe!).
void launch_m5_fitq1_router_topk_bucket_resident(
    const float* router_logits, const float* exp_bias,
    int R, int n_exp, int K_top, bool bias_in_logits,
    bool weights_norm, float routed_scale,
    int e0, int E_l, int D_lat,
    const Fitq1ExpertDesc* d_all_up_descs, const Fitq1ExpertDesc* d_all_dn_descs,
    int32_t* top_ids, float* top_w,
    Fitq1ExpertDesc* d_active_up_descs, Fitq1ExpertDesc* d_active_dn_descs,
    int32_t* d_starts, int32_t* d_cell_row, float* d_cell_w,
    int32_t* d_counts, float* d_ar_buf_zero, cudaStream_t s);

// Grouped MoE Up: h_out [cell, M] = R_out^-1(W~_up[g] * z_in_rot[cell_row[cell]])
// When `skip_inv_rot` is true on decode_fast (dp4a_ks4), leaves raw y~ in `h_out` so
// `launch_m5_fitq1_moe_rot_a8(..., up_descs_invrot)` fuses R_out^-1 + ReLU^2 + R_in + A8 in 1 pass.
void launch_m5_fitq1_moe_up(int ng_max, int cells_max, int K, int M,
                            bool exact_mode, bool det_mode, bool decode_fast,
                            const Fitq1ExpertDesc* d_up_descs, const int32_t* d_starts,
                            const int32_t* d_cell_row,
                            const int8_t* z_i8, const float* z_scale, const int32_t* z_sum,
                            const float* z_rot_f32,
                            float* h_out, cudaStream_t s, const int32_t* d_counts = nullptr,
                            int est_cells_per_exp = 0, bool skip_inv_rot = false,
                            const Fitq1ExpertDesc* h_up_descs = nullptr,
                            const int32_t* h_starts = nullptr);

// Grouped MoE Down: z_out += cell_w[cell] * R_out^-1(W~_dn[g] * h_rot[cell])
// `cell_tmp` must hold at least `cells_max * M` floats (used for intermediate y~ before R_out^-1 + weighted scatter).
// When `R_reduce > 0` and `!atomic_out`, fuses R_out^-1 + cell_w + deterministic row reduction straight into `z_out`
// and sets `*fused_reduced_out = true` (eliminating `d_exp_cell_out` traffic and `launch_m5_moe_reduce_cells`).
void launch_m5_fitq1_moe_down(int ng_max, int cells_max, int K, int M,
                              bool exact_mode, bool det_mode, bool atomic_out, bool decode_fast,
                              const Fitq1ExpertDesc* d_dn_descs, const int32_t* d_starts,
                              const int32_t* d_cell_row, const float* d_cell_w,
                              const int8_t* h_i8, const float* h_scale, const int32_t* h_sum,
                              const float* h_rot_f32,
                              float* cell_tmp, float* z_out, cudaStream_t s,
                              const int32_t* d_counts = nullptr,
                              int est_cells_per_exp = 0, int R_reduce = 0,
                              bool* fused_reduced_out = nullptr,
                              const Fitq1ExpertDesc* h_dn_descs = nullptr,
                              const int32_t* h_starts = nullptr);

// Synthetic Ampere GPU verification for all FITQ 1.0 kernels (returns 0 on pass).
int run_fitq1_synthetic_kcheck(int dev);

// Pre-allocate & zero per-(device, stream) bit-exact int32 Grid-Z Split-K scratch BEFORE CUDA Graph capture.
void prewarm_splitk_scratch(cudaStream_t s);

}  // namespace vx::mistral5::fitq1
