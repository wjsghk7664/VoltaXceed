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

namespace vx::dense_fitq1 {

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

// Multi-segment row-partitioned output descriptor for fused projections (e.g. [wq; wk; wv; wgate] or [gate; up]).
// Segment s owns output rows [start_s, end_row[s]) where start_s = (s == 0 ? 0 : end_row[s-1]), written to y[s] with stride ldy[s].
struct Fitq1OutSeg4 {
  float* y[4] = {nullptr, nullptr, nullptr, nullptr};
  int end_row[4] = {0, 0, 0, 0};
  int ldy[4] = {0, 0, 0, 0};
  int nseg = 0;
};

// ---- Input Rotation + A8 Quantization / Exact FP32 Rotation ----

// Computes x_rot = R_in(x) (with optional fused clamped_relu2), then A8-quantizes into (x_i8, x_scale, x_sum).
// When K > 4096, `f32_tmp` must hold at least R * K floats; when K <= 4096, runs 100% in registers + smem.
void launch_m5_fitq1_rot_a8(const float* x, const uint32_t* sign_in, int R, int K, int rot_in,
                            bool apply_relu2, float clamp_c,
                            int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out,
                            float* f32_tmp, cudaStream_t s);

// Fused SwiGLU / GeGLU activation + Input Rotation R_in(act(gate) * up) + A8 quantization in ONE launch!
// Eliminates intermediate global GLU buffer write/read; supports `f32_tmp == gate` or `f32_tmp == up` safely.
void launch_m5_fitq1_glu_rot_a8(const float* gate, const float* up, const uint32_t* sign_in,
                                int R, int K, int rot_in, bool is_geglu,
                                int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out,
                                float* f32_tmp, cudaStream_t s);

// Fused RMSNorm + Input Rotation R_in(rmsnorm(x)) + A8 quantization in ONE 0-SMEM register-resident launch!
// Supports both `rot_in == 512` (Muse/Qwen3/Llama, K<=8192) and `rot_in == 256` (Gemma 4 31B K=5376 / 12B K=3840).
// Optional `x_norm_out` writes normalized floats if non-null; returns true if fused natively.
bool launch_m5_fitq1_rmsnorm_rot_a8(const float* x, const float* norm_w, float rms_eps, bool add_unit_offset,
                                    const uint32_t* sign_in, int R, int K, int rot_in,
                                    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out,
                                    float* x_norm_out, cudaStream_t s);

// Fused Sigmoid Attention Gate `x * sigmoid(gate)` + Input Rotation R_in + A8 quantization in ONE launch!
// Supports `rot_in == 4096 (K == 4096)`, `rot_in == 512 (K <= 8192)`, and `rot_in == 256 (K <= 8192)`.
bool launch_m5_fitq1_sigmoid_gate_rot_a8(const float* x, const float* gate, const uint32_t* sign_in,
                                         int R, int K, int rot_in,
                                         int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out,
                                         cudaStream_t s);

// Fused 4-Norm Post-Sublayer RMSNorm + Residual Update (`x_res = (x_res + norm(proj_a [+ proj_b])) * layer_scalar`)
// + Next Sublayer Pre-RMSNorm + FWHT-(256|512) + A8 Quantization in ONE 0-SMEM launch!
// Eliminates 100+ kernel launches and full `x_res` DRAM reads per step across Muse-Glimmer AND Gemma 4 31B/12B!
bool launch_m5_fitq1_postnorm_res_rmsnorm_rot_a8(
    float* x_res, const float* proj_a, const float* proj_b,
    const float* post_norm_w, const float* layer_scalar_ptr, float post_eps,
    const float* next_norm_w, float next_eps, bool add_unit_offset,
    const uint32_t* sign_in, int R, int K, int rot_in,
    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out,
    cudaStream_t s);

// Fused Split-KV FlashAttention Combine (`n_splits <= 16`, `head_dim == 128`, `n_head == 32`, `K == 4096`)
// + Sigmoid Attention Gate + FWHT-4096 + A8 Quantization in ONE launch!
bool launch_m5_fitq1_flash_combine_sigmoid_rot4096_a8(
    const float* part_o, const float* part_m, const float* part_l, int n_splits,
    const float* gate, const uint32_t* sign_in,
    int R, int K, int rot_in,
    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out,
    cudaStream_t s);

// Universal Zero-SMEM Fused Split-KV FlashAttention Combine (`n_splits <= 16`, `head_dim` in {128,256,512}, `K <= 8192`)
// + Optional Sigmoid Gate (`gate` may be nullptr!) + FWHT-(256|512|4096) + A8 Quantization directly into `o_proj`!
// Eliminates Split-KV combine + `d_attn_out_` DRAM round-trip across Gemma 4 31B/12B, Qwen3-32B, Llama-3.3-70B & Muse!
bool launch_m5_fitq1_flash_combine_rot_a8(
    const float* part_o, const float* part_m, const float* part_l, int n_splits,
    int n_head, int head_dim, const float* gate, const uint32_t* sign_in,
    int R, int K, int rot_in,
    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out,
    cudaStream_t s);

// Exact FP32 input rotation x_rot = R_in(x) (with optional fused clamped_relu2) for --mode exact.
void launch_m5_fitq1_rot_f32(const float* x, const uint32_t* sign_in, int R, int K, int rot_in,
                             bool apply_relu2, float clamp_c,
                             float* x_rot_out, cudaStream_t s);

// Grouped per-expert input rotation + fused clamped_relu2 + A8 quant for MoE down (each expert has its own sign_in!).
// Supports CUDA-Graph live counts via `d_counts` (`d_counts[0] = ng`, `d_counts[1] = n_cells`).
void launch_m5_fitq1_moe_rot_a8(const float* h_in, const Fitq1ExpertDesc* dn_descs,
                                const int32_t* starts, int ng_max, int cells_max, int K,
                                bool apply_relu2, float clamp_c,
                                int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out,
                                float* f32_tmp, cudaStream_t s, const int32_t* d_counts = nullptr);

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

// Thread-local diagnostic snapshot of the most recent `launch_m5_fitq1_packed_linear(_segs)` dispatch.
struct Fitq1DispatchDiag {
  bool used_imma4 = false;
  int tile_m = 0;
  int tile_r = 0;
  int split_z = 1;
};

// Active `AXD_IMMA4_MODE` setting (0=off, 1=FFN prefill, 2=FFN+Attn prefill default, 3=force).
int fitq1_imma4_mode_active();
Fitq1DispatchDiag fitq1_last_packed_dispatch();

// Pre-allocate stream-owned Split-K/Z + Ampere IMMA4 s4 activation scratch during engine init
// (eliminates lazy WDDM oversubscription, pins buffer addresses for CUDA Graph lifetime, and isolates
// concurrent streams on the same GPU). Must be paired with `release_m5_fitq1_scratch(s)` before stream destroy.
void prealloc_m5_fitq1_imma4_scratch(int max_R, int max_K, cudaStream_t s = nullptr,
                                     bool alloc_imma4 = true, bool large_splitk = true);
void release_m5_fitq1_scratch(cudaStream_t s = nullptr);

// Packed matrix Y [R, M] = R_out^-1(W~ * R_in(X)) using pre-rotated activations (x_i8/x_scale/x_sum or x_rot_f32).
// When `allow_imma4` is true (e.g., Prefill FFN on Ampere sm_80/sm_86 with R >= 65 and K % 128 == 0), uses
// native 569-TOP/s INT4 Tensor Core (`mma.m16n8k64.s4.s4`) over Hadamard-rotated per-128-block s4 activations.
void launch_m5_fitq1_packed_linear(uint8_t code, const uint32_t* streams, const uint16_t* s_row,
                                   const uint32_t* out_signs, float unit, int32_t c256, int rot_out,
                                   const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                   const float* x_rot_f32,
                                   int R, int M, int K, int ld_y, bool add_to_y,
                                   bool exact_mode, bool det_mode,
                                   float* y_out, float* y_tmp, cudaStream_t s,
                                   bool allow_imma4 = false);

// Fused split-output packed matrix: rows [0..split_m) -> y1 [R, ld_y1], rows [split_m..M) -> y2 [R, ld_y2].
// Requires (split_m % rot_out) == 0 and (M % rot_out) == 0 when rot_out > 1 (zero temp buffer, 2 launches instead of 8!).
void launch_m5_fitq1_packed_linear_split2(uint8_t code, const uint32_t* streams, const uint16_t* s_row,
                                          const uint32_t* out_signs, float unit, int32_t c256, int rot_out,
                                          const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                          const float* x_rot_f32,
                                          int R, int split_m, int M, int K,
                                          float* y1, int ld_y1, float* y2, int ld_y2,
                                          bool exact_mode, bool det_mode, cudaStream_t s);

// Fused multi-segment (1..4 outputs) packed matrix: writes directly to each segment in `segs` (zero copy!).
// All segment boundaries must be aligned to 16 rows (and aligned to `rot_out` when `rot_out > 1`).
void launch_m5_fitq1_packed_linear_segs(uint8_t code, const uint32_t* streams, const uint16_t* s_row,
                                        const uint32_t* out_signs, float unit, int32_t c256, int rot_out,
                                        const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                        const float* x_rot_f32,
                                        int R, int M, int K, const Fitq1OutSeg4& segs,
                                        bool add_to_y, bool exact_mode, bool det_mode, cudaStream_t s,
                                        bool allow_imma4 = false);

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

// Returns true if the current CUDA device supports scaled Plain8 GPU-unpack kernels (Ampere sm_80+).
bool fitq1_plain8_scaled_supported();

// Bit-exact GPU unpack of a FITQ 1.0 packed trellis matrix (t2..t6) into row-major uint8_t[M, K].
// Requires (M % 16) == 0 and (K % 16) == 0.
void launch_m5_fitq1_unpack_to_u8(uint8_t code, const uint32_t* streams, int M, int K,
                                  uint8_t* u8_out, cudaStream_t s);

// Scaled Plain8 linear with full FITQ 1.0 epilogue (unit, c256, fused rot_out=128 + out_signs, Fitq1OutSeg4).
// Bit-exact equivalent of launch_m5_fitq1_packed_linear_segs on GPU-unpacked u8 weights (zero trellis decode).
// Requires Ampere sm_80+ (`fitq1_plain8_scaled_supported()`).
void launch_m5_fitq1_plain8_scaled_linear_segs(const uint8_t* u8_w, const uint16_t* s_row,
                                               const uint32_t* out_signs, float unit, int32_t c256, int rot_out,
                                               const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                               int R, int M, int K, const Fitq1OutSeg4& segs,
                                               bool add_to_y, cudaStream_t s);

void launch_m5_fitq1_plain8_scaled_linear(const uint8_t* u8_w, const uint16_t* s_row,
                                          const uint32_t* out_signs, float unit, int32_t c256, int rot_out,
                                          const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                          int R, int M, int K, int ld_y, bool add_to_y,
                                          float* y_out, float* y_tmp, cudaStream_t s);

// Fused vocab-sharded Plain8 LM head (rot_out == 1) + 2-stage Argmax (zero global d_logits traffic!).
// Returns true if handled natively (R <= 16 && (K & 15) == 0 && rot_out == 1).
bool launch_m5_fitq1_plain8_lm_argmax(const uint8_t* u8_w, const uint16_t* s_row,
                                      const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                      const float* x_rot_f32,
                                      int R, int V_local, int v0, int K, bool exact_mode,
                                      float* blk_val_scratch, int32_t* blk_idx_scratch,
                                      float* max_val_out, int32_t* argmax_out, cudaStream_t s,
                                      const uint32_t* mask_words = nullptr, int mask_stride_words = 0);

// Ampere IMMA Plain8 LM head (rot_out == 1) + fused in-CTA 2-stage Argmax (`R >= 2`: persistent 64x32 for R<=32,
// 128x128 for R>=33). Eliminates 100% of `R * V_local * 4 B` global d_logits write/read HBM traffic!
// `blk_val_scratch` and `blk_idx_scratch` must each hold at least `R * max(1024, (V_local + 127) >> 7)` elements.
bool launch_m5_fitq1_plain8_imma_lm_argmax(const uint8_t* u8_w, const uint16_t* s_row,
                                           const int8_t* x_i8, const float* x_scale, const int32_t* x_sum,
                                           int R, int V_local, int v0, int K,
                                           float* blk_val_scratch, int32_t* blk_idx_scratch,
                                           float* max_val_out, int32_t* argmax_out, cudaStream_t s);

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
void launch_m5_fitq1_moe_up(int ng_max, int cells_max, int K, int M,
                            bool exact_mode, bool det_mode, bool decode_fast,
                            const Fitq1ExpertDesc* d_up_descs, const int32_t* d_starts,
                            const int32_t* d_cell_row,
                            const int8_t* z_i8, const float* z_scale, const int32_t* z_sum,
                            const float* z_rot_f32,
                            float* h_out, cudaStream_t s, const int32_t* d_counts = nullptr);

// Grouped MoE Down: z_out += cell_w[cell] * R_out^-1(W~_dn[g] * h_rot[cell])
// `cell_tmp` must hold at least `cells_max * M` floats (used for intermediate y~ before R_out^-1 + weighted scatter).
void launch_m5_fitq1_moe_down(int ng_max, int cells_max, int K, int M,
                              bool exact_mode, bool det_mode, bool atomic_out, bool decode_fast,
                              const Fitq1ExpertDesc* d_dn_descs, const int32_t* d_starts,
                              const int32_t* d_cell_row, const float* d_cell_w,
                              const int8_t* h_i8, const float* h_scale, const int32_t* h_sum,
                              const float* h_rot_f32,
                              float* cell_tmp, float* z_out, cudaStream_t s,
                              const int32_t* d_counts = nullptr);

// Synthetic Ampere GPU verification for all FITQ 1.0 kernels (returns 0 on pass).
int run_fitq1_synthetic_kcheck(int dev);

}  // namespace vx::dense_fitq1
